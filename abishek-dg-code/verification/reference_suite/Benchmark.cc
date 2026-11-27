// Reproducible reference comparisons. No Ihme spatial options are configured.
#include "TimeIntegrator.h"
#include "Limiter.h"
#include <deal.II/base/quadrature_lib.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <sstream>

using namespace reactive;
namespace {
using Vector=DGOperator::Vector;
using Clock=std::chrono::steady_clock;
double seconds(Clock::time_point t) { return std::chrono::duration<double>(Clock::now()-t).count(); }
std::vector<std::string> split(const std::string &s) {
  std::stringstream in(s); std::vector<std::string> r; std::string v;
  while(std::getline(in,v,',')) { if(!v.empty() && v.back()=='\r') v.pop_back(); r.push_back(v); }
  return r;
}
struct Profile {
  State x; std::vector<State> rows; const Physics &gas; bool mole_interpolation;
  const std::string test_case;
  Profile(const std::string &path,const Mechanism &m,const Physics &g,bool mole,const std::string &name)
    :gas(g),mole_interpolation(mole),test_case(name) {
    std::ifstream f(path); std::string line;
    if(!std::getline(f,line)) throw std::runtime_error("Cannot read profile "+path);
    const auto names=split(line);
    if(names.size()!=5+m.n_species() || names[0]!="x" || names[1]!="rho" || names[2]!="u" || names[3]!="T" || names[4]!="p")
      throw std::runtime_error("Expected x,rho,u,T,p,species... (SI, mass fractions)");
    for(unsigned k=0;k<m.n_species();++k)
      if(names[5+k]!=m.all_species()[k].name) throw std::runtime_error("Profile species order mismatch");
    while(std::getline(f,line)) {
      if(line.empty()) continue;
      const auto c=split(line);
      if(c.size()!=names.size()) throw std::runtime_error("Invalid profile row");
      State row; for(unsigned k=1;k<c.size();++k) row.push_back(std::stod(c[k]));
      const double z=std::stod(c[0]);
      if(!std::isfinite(z) || (!x.empty() && z<x.back())) throw std::runtime_error("Unordered profile");
      for(double v:row) if(!std::isfinite(v)) throw std::runtime_error("Nonfinite profile");
      const auto v=gas.primitive(state(row));
      if(std::abs(v.rho-row[0])>1e-7*row[0]) throw std::runtime_error("Profile density inconsistent with EOS");
      x.push_back(z); rows.push_back(row);
    }
    if(x.size()<2 || !(x.back()>x.front())) throw std::runtime_error("Empty profile domain");
  }
  State state(const State &r) const {
    State Y(r.begin()+4,r.end()); double R=0;
    for(unsigned k=0;k<Y.size();++k) R+=Y[k]*gas.species_gas_constant(k);
    return gas.conservative(r[3]/(R*r[2]),r[1],r[2],Y);
  }
  State at(double z) const {
    if(test_case=="advection" || test_case=="tracer") {
      State row=rows.front();
      const double wave=std::sin(2*std::acos(-1.)*(z-x.front())/(x.back()-x.front()));
      if(test_case=="advection") row[2]/=1+.1*wave;
      else {
        if(row.size()!=6) throw std::runtime_error("Tracer check requires two identical gas species");
        row[4]=.5+.1*wave; row[5]=1-row[4];
      }
      return state(row);
    }
    if(z<=x.front()) return state(rows.front());
    if(z>=x.back()) return state(rows.back());
    const unsigned j=std::upper_bound(x.begin(),x.end(),z)-x.begin()-1;
    const double a=(z-x[j])/(x[j+1]-x[j]); State row(rows[j].size());
    for(unsigned k=0;k<row.size();++k) row[k]=(1-a)*rows[j][k]+a*rows[j+1][k];
    if(mole_interpolation) {
      // PeleC PMF interpolates mole fractions. Interpolating Y directly would
      // define a slightly different continuous initial condition between rows.
      double R0=0,R1=0,total=0;
      for(unsigned k=4;k<row.size();++k) {
        R0+=rows[j][k]*gas.species_gas_constant(k-4);
        R1+=rows[j+1][k]*gas.species_gas_constant(k-4);
      }
      for(unsigned k=4;k<row.size();++k) {
        row[k]=(1-a)*rows[j][k]/R0+a*rows[j+1][k]/R1;
        total+=row[k];
      }
      for(unsigned k=4;k<row.size();++k) row[k]/=total;
    }
    return state(row);
  }
};
void project(const DGOperator &op,Vector &u,const Profile &p,InitialProjection method) {
  if(method==InitialProjection::nodal) {
    op.project_initial(u,[&](double x){return p.at(x);},method);
    return;
  }
  u.reinit(op.n_dofs()); const dealii::QGauss<1> rule(op.degree()+3);
  parallel::collective([&] {
    for(unsigned j=0;j<op.n_cells();++j) {
      const double a=op.x_left(j),b=op.x_right(j),h=b-a; State cuts{a,b};
      for(double x:p.x) if(x>a && x<b) cuts.push_back(x);
      std::sort(cuts.begin(),cuts.end()); cuts.erase(std::unique(cuts.begin(),cuts.end()),cuts.end());
      std::vector<dealii::Point<1>> points; State weights; std::vector<State> values;
      for(unsigned s=1;s<cuts.size();++s) for(unsigned q=0;q<rule.size();++q) {
        const double x=cuts[s-1]+(cuts[s]-cuts[s-1])*rule.point(q)[0];
        points.emplace_back((x-a)/h); weights.push_back((cuts[s]-cuts[s-1])/h*rule.weight(q)); values.push_back(p.at(x));
      }
      op.project_cell(u,j,dealii::Quadrature<1>(points,weights),values,false);
    }
  });
}
struct Sample { double Tlo=1e100,Thi=-1e100,plo=1e100,phi=-1e100,ymin=1,invalid=0,x_hot=0; };
Sample sample(const DGOperator &op,const Vector &u,const Mechanism &m,const std::filesystem::path &file,bool nodes_only=false) {
  const auto field=op.gather_solution(u); Sample d;
  parallel::collective([&] {
    if(parallel::rank()) return;
    std::ofstream out(file); if(!out) throw std::runtime_error("Cannot write "+file.string());
    out<<std::setprecision(17)<<"cell,xi,x,rho,u,T,p,rhoE,raw_Y_min,invalid";
    for(const auto &s:m.all_species()) out<<",Y_"<<s.name;
    out<<'\n'; State points;
    if(nodes_only) {
      const dealii::Quadrature<1> nodes=op.degree()==0?dealii::Quadrature<1>(dealii::QGauss<1>(1)):
        dealii::Quadrature<1>(dealii::QGaussLobatto<1>(op.degree()+1));
      for(const auto &point:nodes.get_points()) points.push_back(point[0]);
    } else {
      const unsigned sub=std::max(12u,4*op.degree()+4);
      for(unsigned q=0;q<=sub;++q) points.push_back(double(q)/sub);
    }
    for(unsigned j=0;j<op.global_n_cells();++j) for(double xi:points) {
      const auto U=op.sample_global_raw(field,j,xi);
      State Y(m.n_species()); double sum=0;
      for(unsigned k=0;k+1<Y.size();++k) { Y[k]=U[3+k]/U[0]; sum+=Y[k]; } Y.back()=1-sum;
      const double ymin=*std::min_element(Y.begin(),Y.end()); d.ymin=std::min(d.ymin,ymin);
      Primitive v; bool good=true;
      try { v=op.gas().primitive(U); } catch(const std::exception &) { good=false; ++d.invalid; }
      const double nan=std::numeric_limits<double>::quiet_NaN();
      if(good) {
        d.Tlo=std::min(d.Tlo,v.T);
        if(v.T>d.Thi) { d.Thi=v.T; d.x_hot=op.global_x_left(j)+xi*op.min_h(); }
        d.plo=std::min(d.plo,v.p); d.phi=std::max(d.phi,v.p);
      }
      out<<j<<','<<xi<<','<<op.global_x_left(j)+xi*op.min_h()<<','<<U[0]<<','<<U[1]/U[0]<<','
         <<(good?v.T:nan)<<','<<(good?v.p:nan)<<','<<U[2]<<','<<ymin<<','<<!good;
      for(double y:Y) out<<','<<y;
      out<<'\n';
    }
  }); return d;
}
State inventory(const DGOperator &op,const Vector &u) {
  State r(op.n_components(),0);
  for(unsigned j=0;j<op.n_cells();++j) { const auto a=op.mean(u,j); for(unsigned k=0;k<r.size();++k) r[k]+=op.min_h()*a[k]; }
  for(double &a:r) a=parallel::sum(a);
  return r;
}
}
int main(int argc,char **argv) {
  parallel::Session session(argc,argv);
  try {
    std::map<std::string,std::string> a;
    for(int i=1;i<argc;++i) {
      const std::string key=argv[i]; if(key=="--initialize-only") a[key]="1";
      else { if(i+1==argc) throw std::runtime_error("Missing value for "+key); a[key]=argv[++i]; }
    }
    const auto get=[&](std::string k,std::string d="") { return a.count(k)?a.at(k):d; };
    const auto num=[&](std::string k,std::string d) { return std::stod(get(k,d)); };
    const std::string name=get("--case"); const bool ignition=name=="ignition",flame=name=="flame",det=name=="detonation";
    const bool wave=name=="advection",decay=name=="diffusion",tracer=name=="tracer",hot=name=="hotspot";
    if(!ignition && !flame && !det && !wave && !decay && !tracer && !hot) throw std::runtime_error("Unknown case");
    const bool reacting=ignition || flame || det || hot;
    const bool viscous=flame || decay || tracer || hot;
    const bool periodic=ignition || wave || decay || tracer || hot;
    const unsigned cells=num("--cells","256"),degree=num("--degree","2"),max_steps=num("--max-steps","2000000"),progress=num("--progress-every","100");
    const unsigned smoke_steps=num("--smoke-steps","0");
    const unsigned snapshots=num("--snapshots","0");
    if(smoke_steps!=0 && smoke_steps!=5) throw std::runtime_error("smoke-steps must be five");
    const bool adaptive=get("--dt-mode",a.count("--fixed-dt")?"fixed":"adaptive")=="adaptive";
    if(get("--dt-mode","adaptive")!="adaptive" && get("--dt-mode")!="fixed") throw std::runtime_error("dt-mode must be adaptive or fixed");
    const double end=num("--final-time","1e-5"),fixed=num("--fixed-dt","0"),cfl=num("--cfl",".15"),hist=num("--history-dt","1e-7");
    const double dt_max=num("--dt-max","inf"),growth=num("--dt-growth","1.25"),
      diffusion_cfl=num("--diffusion-cfl",".5"),chemistry_cfl=num("--chemistry-cfl",".5");
    const auto estimator=parse_chemistry_estimator(get("--chemistry-estimator","cantera_bound"));
    const auto projection=parse_initial_projection(get("--projection","l2"));
    // At p=0 the volume gradients vanish. The BR2 face lifting gives
    // G_hat=(eta/2) B_avg (Z_R-Z_L)/h on a uniform grid, so eta=2
    // recovers the physical two-point flux and the half-cell boundary flux.
    const double br2_eta=num("--br2-eta",degree==0?"2":"4");
    if(cells<parallel::size() || degree>8 || !(end>0 && hist>0 && cfl>0 &&
       br2_eta>0 && std::isfinite(br2_eta) &&
       std::isfinite(end) && std::isfinite(hist) && std::isfinite(cfl) && dt_max>0 &&
       growth>=1 && std::isfinite(growth) && diffusion_cfl>0 && diffusion_cfl<=1 && chemistry_cfl>0 && chemistry_cfl<=1) ||
       (!adaptive && !(fixed>0 && std::isfinite(fixed))) || (adaptive && fixed>0)) throw std::runtime_error("Invalid mesh/time arguments");
    const std::filesystem::path dir=get("--output"); if(dir.empty()) throw std::runtime_error("--output required");
    parallel::collective([&] { if(!parallel::rank()) std::filesystem::create_directories(dir); });
    Mechanism m; parallel::collective([&] { m.load(get("--mechanism")); }); Physics gas(m,reacting);
    const Profile profile(get("--initial"),m,gas,flame || decay || hot,name);
    // PMF uses prescribed exterior states at both ends. Stationary ZND uses
    // prescribed fresh inflow and product reservoir. Ignition is periodic.
    CharacteristicBoundary bc(gas,profile.state(profile.rows.front()),profile.state(profile.rows.back()),BoundaryMode::prescribed);
    Transport transport(m,gas);
    const auto correction=positivity::parse_method(get("--correction","aswin"));
    DGOperator op(gas,bc,degree,cells,profile.x.front(),profile.x.back(),FluxType::hllc,.05,10,periodic,
      viscous?&transport:nullptr,viscous?ViscousMethod::br2:ViscousMethod::none,
      TransportBoundary::prescribed,8,br2_eta,correction,MassMatrixType::exact,
      num("--fluid-gauss-points","0"));
    op.set_chemistry_quadrature(num("--chemistry-gauss-points","0"),get("--chemistry-quadrature","gauss")=="gauss");
    // Smooth tests use no WENO. The shock test uses the original compact
    // subcell WENO option, not Ihme's whole-polynomial limiter.
    Limiter limiter(op,det && num("--limiter","1")!=0,.15,LimiterMethod::compact_subcell);
    const auto method=parse_time_method(get("--integrator","lserk2"));
    const auto implicit_split=parse_implicit_split(get("--implicit-split","chemistry"));
    ChemistryIntegrationSettings chemistry_settings;
    chemistry_settings.bdf_relative_tolerance=num("--bdf-rtol","1e-10");
    chemistry_settings.bdf_absolute_tolerance=num("--bdf-atol","1e-15");
    chemistry_settings.bdf_max_steps=num("--bdf-max-steps","20000");
    chemistry_settings.bdf_step_statistics=num("--bdf-step-statistics","0")!=0;
    chemistry_settings.explicit_max_substeps=num("--chemistry-max-substeps","1000000");
    TimeIntegrator rk(op,limiter,method,implicit_split,estimator,chemistry_settings);
    Vector u; project(op,u,profile,projection);
    sample(op,u,m,dir/"initial_uncorrected.csv");
    sample(op,u,m,dir/"projection_nodes.csv",true);
    parallel::collective([&] { op.enforce_positivity(u); });
    const double initial_repairs=parallel::sum(op.positivity_statistics().species_cells);
    const auto d0=sample(op,u,m,dir/"initial.csv");
    const State initial=inventory(op,u); const auto start=Clock::now();
    std::ofstream history,timestep_log,solver_log;
    double integration_wall=0,preconditioner_wall=0,chemistry_wall=0,source_estimation_wall=0,implicit_solve_wall=0;
    unsigned long long newton_iterations=0,gmres_iterations=0,preconditioner_builds=0,
      chemistry_substeps=0,bdf_steps=0,bdf_rhs=0,bdf_systems=0,chemistry_cache_hits=0,
      bdf_restarts=0,bdf_continuations=0;
    if(!parallel::rank()) {
      history.open(dir/"history.csv"); history<<std::setprecision(17)<<"step,time,dt,wall,T_min,T_max,p_min,p_max,Y_min,invalid_samples,mass,energy,mass_change,energy_change,correction_cells,limiter_cells";
      for(const auto &s:m.all_species()) history<<",mean_Y_"<<s.name;
      history<<",dt_advection,dt_diffusion,dt_chemistry,dt_estimation_wall,chemistry_estimation_wall,retries,x_T_max\n";
      timestep_log.open(dir/"timesteps.csv"); timestep_log<<std::setprecision(17)
        <<"step,time,dt,advection,diffusion,chemistry,combined,estimation_wall,chemistry_estimation_wall,retries\n";
      solver_log.open(dir/"solver_steps.csv");solver_log<<std::setprecision(17)
        <<"step,time,dt,integration_wall,newton,gmres,preconditioner_builds,preconditioner_wall,chemistry_wall,chemistry_substeps,bdf_steps,bdf_rhs_evaluations,bdf_systems,source_estimation_wall,bdf_restarts,bdf_continuations,bdf_last_order\n";
      std::cout<<"REFERENCE "<<name<<" cells="<<cells<<" degree="<<degree<<" ranks="<<parallel::size()
        <<" HLLC/LF fallback, "<<(viscous?"BR2":"inviscid")<<", reacting="<<reacting<<", periodic="<<periodic<<", full mass, Aswin, conservative reconstruction, "
        <<get("--integrator","lserk2")<<", WENO="<<(det?"original":"off")
        <<", br2_eta="<<br2_eta
        <<", projection="<<initial_projection_name(projection)
        <<", implicit_split="<<(is_strang(method)?"Strang fluid/source":implicit_split_name(implicit_split))
        <<", fluid_points="<<op.fluid_volume_quadrature().size()
        <<", chemistry_points="<<op.chemistry_volume_quadrature().size()
        <<", dt_mode="<<(adaptive?"adaptive minimum":"fixed")<<", chemistry_estimator="<<chemistry_estimator_name(estimator)<<std::endl;
    }
    double time=0,dt=0,next=hist,previous_accepted_limit=0; unsigned steps=0;
    TimeStepLimits limits;
    double estimate_seconds=0,total_estimate_seconds=0,total_chemistry_estimate_seconds=0;
    double min_dt=std::numeric_limits<double>::infinity(),max_dt=0;
    unsigned retries=0,total_retries=0;
    const auto estimate=[&] {
      const auto tick=Clock::now();
      limits=rk.timestep_limits(u,cfl,diffusion_cfl,chemistry_cfl);
      estimate_seconds=seconds(tick); total_estimate_seconds+=estimate_seconds;
      total_chemistry_estimate_seconds+=limits.chemistry_seconds;
    };
    const auto record=[&](const Sample &d) {
      const auto totals=inventory(op,u);
      const double repairs=parallel::sum(op.positivity_statistics().species_cells),limited=parallel::sum(limiter.statistics().troubled_cells);
      if(!parallel::rank()) {
        history<<steps<<','<<time<<','<<dt<<','<<seconds(start)<<','<<d.Tlo<<','<<d.Thi<<','<<d.plo<<','<<d.phi<<','<<d.ymin<<','<<d.invalid<<','
          <<totals[0]<<','<<totals[2]<<','<<totals[0]-initial[0]<<','<<totals[2]-initial[2]<<','<<repairs<<','<<limited;
        double sum=0; for(unsigned k=0;k+1<m.n_species();++k) { const double y=totals[3+k]/totals[0]; sum+=y; history<<','<<y; }
        history<<','<<1-sum<<','<<limits.advection<<','<<limits.diffusion<<','<<limits.chemistry
          <<','<<total_estimate_seconds<<','<<total_chemistry_estimate_seconds<<','<<total_retries<<','<<d.x_hot<<'\n'; history.flush();
      }
    };
    record(d0);
    // Fixed-step mode remains available for temporal refinement/timing.
    // Its chemistry stability is the user's responsibility, as before.
    if(!a.count("--initialize-only")) {
      if(adaptive) estimate();
      else {
        limits.advection=cfl*op.min_h()/((2*degree+1)*op.max_wave_speed(u));
        limits.diffusion=viscous?op.explicit_diffusion_timestep(u,diffusion_cfl):std::numeric_limits<double>::infinity();
        limits.combined=std::min(limits.advection,limits.diffusion);
        if(fixed>limits.combined) throw std::runtime_error("Fixed dt exceeds initial fluid stability estimate");
      }
      std::cout<<"INITIAL LIMITS advection="<<limits.advection<<" diffusion="<<limits.diffusion
        <<" chemistry="<<limits.chemistry<<" minimum="<<limits.combined<<" dt_max="<<dt_max<<std::endl;
    }
    unsigned next_snapshot=1;
    while(!a.count("--initialize-only") && time<end && steps<max_steps && (!smoke_steps || steps<smoke_steps)) {
      const auto tick=Clock::now();
      if(adaptive && steps>0) estimate();
      const double proposed=adaptive?std::min({limits.combined,dt_max,steps?growth*previous_accepted_limit:dt_max}):fixed;
      if(!(proposed>0 && std::isfinite(proposed))) throw std::runtime_error("Invalid proposed timestep");
      dt=std::min(proposed,end-time);
      const double target=snapshots && next_snapshot<snapshots ? end*next_snapshot/snapshots : end;
      dt=std::min(dt,target-time);
      if(end-time<=32*std::numeric_limits<double>::epsilon()*end) { time=end; break; }
      retries=0;
      if(adaptive) {
        for(;;) {
          Vector trial=u;
          try { rk.step(trial,time,dt); u=trial; break; }
          catch(const std::exception &e) {
            if(++retries>12) throw;
            ++total_retries; dt*=.5;
            if(!(dt>0) || time+dt==time) throw std::runtime_error("Adaptive timestep underflow");
            if(!parallel::rank()) std::cout<<"RETRY step="<<steps+1<<" dt="<<dt<<" reason="<<e.what()<<std::endl;
          }
        }
      } else rk.step(u,time,dt);
      const auto &s=rk.last_step_statistics();
      integration_wall+=s.total_seconds;preconditioner_wall+=s.implicit.preconditioner_seconds;
      chemistry_wall+=s.chemistry_seconds;source_estimation_wall+=s.chemistry_estimator_seconds;
      implicit_solve_wall+=s.implicit.solve_seconds;
      newton_iterations+=s.implicit.newton_iterations;gmres_iterations+=s.implicit.gmres_iterations;
      preconditioner_builds+=s.implicit.preconditioner_builds;chemistry_substeps+=s.chemistry_substeps;
      bdf_steps+=s.bdf_steps;bdf_rhs+=s.bdf_rhs_evaluations;
      bdf_systems+=s.bdf_systems;chemistry_cache_hits+=s.chemistry_cache_hits;
      bdf_restarts+=s.bdf_restarts;bdf_continuations+=s.bdf_continuations;
      min_dt=std::min(min_dt,dt); max_dt=std::max(max_dt,dt);
      // A shortened output-alignment step alone need not constrain the next CFL step.
      previous_accepted_limit=(snapshots && !retries)?proposed:dt;
      time+=dt; ++steps;
      if(snapshots && next_snapshot<snapshots && target-time<=8*std::numeric_limits<double>::epsilon()*target) {
        time=target;
        sample(op,u,m,dir/("snapshot_"+std::to_string(next_snapshot)+".csv")); ++next_snapshot;
      }
      if(progress && (steps%progress==0 || steps==1 || time>=end || steps==smoke_steps))
        std::cout<<"STEP "<<steps<<" t="<<time<<" dt="<<dt<<" step_wall="<<parallel::maximum(seconds(tick))
          <<" adv="<<limits.advection<<" diff="<<limits.diffusion<<" chem="<<limits.chemistry
          <<" chem_est_wall="<<limits.chemistry_seconds<<" retries="<<retries
          <<" Newton="<<s.implicit.newton_iterations<<" GMRES="<<s.implicit.gmres_iterations
          <<" PC="<<s.implicit.preconditioner_builds<<" chem_substeps="<<s.chemistry_substeps
          <<" BDF_systems="<<s.bdf_systems
          <<" BDF_restart="<<s.bdf_restarts<<" BDF_continue="<<s.bdf_continuations
          <<" BDF_steps="<<(s.bdf_systems && !s.bdf_step_statistics?"off":std::to_string(s.bdf_steps))
          <<" wall="<<seconds(start)<<" eta="<<seconds(start)*(end-time)/time<<std::endl;
      if(!parallel::rank() && (steps==1 || time>=end || steps==smoke_steps || (progress && steps%progress==0))) {
        timestep_log<<steps<<','<<time<<','<<dt<<','<<limits.advection<<','<<limits.diffusion<<','<<limits.chemistry
          <<','<<limits.combined<<','<<estimate_seconds<<','<<limits.chemistry_seconds<<','<<retries<<'\n'; timestep_log.flush();
        solver_log<<steps<<','<<time<<','<<dt<<','<<s.total_seconds<<','<<s.implicit.newton_iterations
          <<','<<s.implicit.gmres_iterations<<','<<s.implicit.preconditioner_builds<<','<<s.implicit.preconditioner_seconds
          <<','<<s.chemistry_seconds<<','<<s.chemistry_substeps<<','
          <<(s.bdf_systems && !s.bdf_step_statistics?"nan":std::to_string(s.bdf_steps))<<','<<s.bdf_rhs_evaluations
          <<','<<s.bdf_systems<<','<<s.chemistry_estimator_seconds
          <<','<<s.bdf_restarts<<','<<s.bdf_continuations<<','<<s.bdf_last_order<<'\n';solver_log.flush();
      }
      if(time>=next || time>=end || steps==max_steps || steps==smoke_steps) {
        const auto d=sample(op,u,m,dir/"latest.csv"); record(d);
        while(next<=time) next+=hist;
      }
    }
    sample(op,u,m,dir/"final.csv");
    total_estimate_seconds=parallel::maximum(total_estimate_seconds);
    total_chemistry_estimate_seconds=parallel::maximum(total_chemistry_estimate_seconds);
    integration_wall=parallel::maximum(integration_wall);preconditioner_wall=parallel::maximum(preconditioner_wall);
    chemistry_wall=parallel::maximum(chemistry_wall);source_estimation_wall=parallel::maximum(source_estimation_wall);
    implicit_solve_wall=parallel::maximum(implicit_solve_wall);
    if(!parallel::rank()) {
      std::ofstream status(dir/"status.json"); status<<std::setprecision(17)<<"{\"completed\":"<<(time>=end?"true":"false")
        <<",\"initialize_only\":"<<(a.count("--initialize-only")?"true":"false")<<",\"steps\":"<<steps<<",\"time_s\":"<<time
        <<",\"wall_s\":"<<seconds(start)<<",\"initial_correction_cells\":"<<initial_repairs
        <<",\"projection\":\""<<initial_projection_name(projection)<<"\""
        <<",\"time_integrator\":\""<<time_method_name(method)<<"\",\"implicit_split\":\""<<implicit_split_name(implicit_split)<<"\""
        <<",\"fluid_points\":"<<op.fluid_volume_quadrature().size()<<",\"chemistry_points\":"<<op.chemistry_volume_quadrature().size()
        <<",\"integration_wall_s\":"<<integration_wall<<",\"preconditioner_wall_s\":"<<preconditioner_wall
        <<",\"chemistry_wall_s\":"<<chemistry_wall<<",\"source_estimation_wall_s\":"<<source_estimation_wall
        <<",\"implicit_solve_wall_s\":"<<implicit_solve_wall
        <<",\"rank0_newton_iterations\":"<<newton_iterations<<",\"rank0_gmres_iterations\":"<<gmres_iterations
        <<",\"rank0_preconditioner_builds\":"<<preconditioner_builds<<",\"rank0_chemistry_substeps\":"<<chemistry_substeps
        <<",\"bdf_step_statistics\":"<<(chemistry_settings.bdf_step_statistics?"true":"false")
        <<",\"rank0_bdf_steps\":"<<(!chemistry_settings.bdf_step_statistics && bdf_rhs>0?"null":std::to_string(bdf_steps))
        <<",\"rank0_bdf_rhs_evaluations\":"<<bdf_rhs
        <<",\"rank0_bdf_systems\":"<<bdf_systems<<",\"rank0_chemistry_cache_hits\":"<<chemistry_cache_hits
        <<",\"rank0_bdf_restarts\":"<<bdf_restarts<<",\"rank0_bdf_continuations\":"<<bdf_continuations
        <<",\"dt_mode\":\""<<(adaptive?"adaptive":"fixed")<<"\",\"chemistry_estimator\":\""<<chemistry_estimator_name(estimator)
        <<"\",\"dt_min_s\":"<<(steps?min_dt:0)<<",\"dt_max_s\":"<<max_dt
        <<",\"dt_estimation_wall_s\":"<<total_estimate_seconds<<",\"chemistry_estimation_wall_s\":"<<total_chemistry_estimate_seconds
        <<",\"retries\":"<<total_retries<<",\"smoke_only\":"<<(smoke_steps?"true":"false")<<"}\n";
    }
    if(!a.count("--initialize-only") && time<end && !(smoke_steps && steps==smoke_steps)) throw std::runtime_error("Maximum steps reached");
  } catch(const std::exception &e) { std::cerr<<"REFERENCE FAILED: "<<e.what()<<std::endl; return 1; }
}
