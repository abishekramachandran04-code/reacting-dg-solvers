// Lv & Ihme (JCP 270, 2014), cases 8 and 6. Our conservative DG numerics.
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
#include <sstream>

using namespace reactive;
namespace {
using Clock=std::chrono::steady_clock;
using Vector=DGOperator::Vector;
double seconds(Clock::time_point a) { return std::chrono::duration<double>(Clock::now()-a).count(); }
std::vector<std::string> split(const std::string &line) {
  std::vector<std::string> result; std::stringstream stream(line); std::string value;
  while(std::getline(stream,value,',')) { if(!value.empty() && value.back()=='\r') value.pop_back(); result.push_back(value); }
  return result;
}
struct Profile {
  std::vector<double> x;
  std::vector<State> rows; // rho,u,T,p,Y...
  const Physics &gas;
  Profile(const std::string &path,const Mechanism &mechanism,const Physics &gas):gas(gas) {
    std::ifstream stream(path); std::string line;
    if(!std::getline(stream,line)) throw std::runtime_error("Cannot read initial profile: "+path);
    const auto header=split(line);
    if(header.size()!=5+mechanism.n_species() || header[0]!="x" || header[3]!="T" || header[4]!="p")
      throw std::runtime_error("Unexpected profile columns");
    for(unsigned k=0;k<mechanism.n_species();++k)
      if(header[k+5]!=mechanism.all_species()[k].name) throw std::runtime_error("Profile species order mismatch");
    while(std::getline(stream,line)) {
      if(line.empty()) continue;
      const auto columns=split(line);
      if(columns.size()!=header.size()) throw std::runtime_error("Incomplete initial profile row");
      State row; for(unsigned i=1;i<columns.size();++i) row.push_back(std::stod(columns[i]));
      const double position=std::stod(columns[0]);
      if(!x.empty() && position<=x.back()) throw std::runtime_error("Profile grid is not strictly increasing");
      for(double value:row) if(!std::isfinite(value)) throw std::runtime_error("Nonfinite initial data");
      State Y(row.begin()+4,row.end());
      const auto v=gas.primitive(gas.conservative(row[0],row[1],row[2],Y));
      if(std::abs(v.p-row[3])>1e-6*row[3]) throw std::runtime_error("Initial density/pressure EOS mismatch");
      x.push_back(position); rows.push_back(row);
    }
    if(x.size()<2) throw std::runtime_error("Profile needs at least two rows");
  }
  State state(const State &row) const {
    const State Y(row.begin()+4,row.end());
    // Interpolate primitive T,p,u,Y; recompute density from the ideal-mixture EOS.
    // This avoids conservative interpolation creating an unintended pressure wave.
    double R=0; for(unsigned k=0;k<Y.size();++k) R+=Y[k]*gas.species_gas_constant(k);
    return gas.conservative(row[3]/(R*row[2]),row[1],row[2],Y);
  }
  State at(double position) const {
    if(position<=x.front()) return state(rows.front());
    if(position>=x.back()) return state(rows.back());
    const unsigned j=std::upper_bound(x.begin(),x.end(),position)-x.begin()-1;
    const double f=(position-x[j])/(x[j+1]-x[j]); State row(rows[j].size());
    for(unsigned k=0;k<row.size();++k) row[k]=(1-f)*rows[j][k]+f*rows[j+1][k];
    return state(row);
  }
};
void project(const DGOperator &op,Vector &u,const Profile &profile,bool step,double front) {
  u.reinit(op.n_dofs()); const dealii::QGauss<1> rule(op.degree()+3);
  parallel::collective([&] {
    for(unsigned j=0;j<op.n_cells();++j) {
      const double a=op.x_left(j),b=op.x_right(j),h=b-a;
      std::vector<double> cuts{a,b};
      if(step) { if(front>a && front<b) cuts.push_back(front); }
      else for(double x:profile.x) if(x>a && x<b) cuts.push_back(x);
      std::sort(cuts.begin(),cuts.end());
      std::vector<dealii::Point<1>> points; std::vector<double> weights; std::vector<State> values;
      for(unsigned s=1;s<cuts.size();++s) for(unsigned q=0;q<rule.size();++q) {
        const double position=cuts[s-1]+(cuts[s]-cuts[s-1])*rule.point(q)[0];
        points.emplace_back((position-a)/h);
        weights.push_back((cuts[s]-cuts[s-1])/h*rule.weight(q));
        values.push_back(step?profile.state(position<front?profile.rows.front():profile.rows.back()):profile.at(position));
      }
      op.project_cell(u,j,dealii::Quadrature<1>(points,weights),values,false);
    }
  });
}
struct Diagnostics {
  double front=std::numeric_limits<double>::quiet_NaN(),p_peak=0,T_at_p_peak=0;
  double T_min=1e100,T_max=-1e100,p_min=1e100,p_max=-1e100,Y_min=1,invalid=0,u_left=0;
};
Diagnostics sample(const DGOperator &op,const Vector &u,const Mechanism &mechanism,
                   bool flame,double threshold,const std::filesystem::path &file) {
  const auto field=op.gather_solution(u); Diagnostics d;
  parallel::collective([&] {
  if(parallel::rank()!=0) return;
  std::ofstream out;
  if(!file.empty()) {
    out.open(file); if(!out) throw std::runtime_error("Cannot write "+file.string());
    out<<std::setprecision(17)<<"x,rho,u,T,p,raw_Y_min,invalid";
    for(const auto &s:mechanism.all_species()) out<<",Y_"<<s.name;
    out<<'\n';
  }
  struct Point { double x,T,p; }; std::vector<Point> points;
  const unsigned subdivisions=std::max(12u,4*op.degree()+4);
  double previous_x=0,previous_value=0; bool previous_valid=false;
  for(unsigned j=0;j<op.global_n_cells();++j) for(unsigned n=0;n<=subdivisions;++n) {
    const double xi=double(n)/subdivisions;
    const double x=op.global_x_left(j)+xi*op.min_h();
    const auto U=op.sample_global_raw(field,j,xi);
    State raw(mechanism.n_species()); double sum=0;
    for(unsigned k=0;k+1<raw.size();++k) { raw[k]=U[3+k]/U[0]; sum+=raw[k]; }
    raw.back()=1-sum; const double ymin=*std::min_element(raw.begin(),raw.end());
    d.Y_min=std::min(d.Y_min,ymin);
    Primitive v; bool valid=true;
    try { v=op.gas().primitive(op.sample_global(field,j,xi)); }
    catch(const std::exception &) { valid=false; ++d.invalid; }
    const double nan=std::numeric_limits<double>::quiet_NaN();
    if(out) {
      out<<x<<','<<U[0]<<','<<U[1]/U[0]<<','<<(valid?v.T:nan)<<','<<(valid?v.p:nan)<<','<<ymin<<','<<!valid;
      for(double y:raw) out<<','<<y;
      out<<'\n';
    }
    if(!valid) { previous_valid=false; continue; }
    if(j==0 && n==0) d.u_left=v.u;
    points.push_back({x,v.T,v.p});
    d.T_min=std::min(d.T_min,v.T); d.T_max=std::max(d.T_max,v.T);
    d.p_min=std::min(d.p_min,v.p); d.p_max=std::max(d.p_max,v.p);
    const double value=(flame?v.T:v.p)-threshold;
    const bool crossing=previous_valid && (flame?(previous_value<0 && value>=0):(previous_value>0 && value<=0));
    if(crossing) {
      if(flame && n>0) {
        // Match the paper's T=400 K definition using the DG polynomial,
        // rather than fitting a straight line through visualization samples.
        double lo=double(n-1)/subdivisions,hi=xi;
        bool usable=true;
        for(unsigned iteration=0;iteration<36;++iteration) {
          const double mid=.5*(lo+hi);
          try {
            const double T=op.gas().primitive(op.sample_global(field,j,mid)).T;
            if(T<threshold) lo=mid; else hi=mid;
          } catch(const std::exception &) { usable=false; break; }
        }
        d.front=usable?op.global_x_left(j)+.5*(lo+hi)*op.min_h():std::numeric_limits<double>::quiet_NaN();
      } else d.front=previous_x+(x-previous_x)*(-previous_value)/(value-previous_value);
    }
    previous_x=x; previous_value=value; previous_valid=true;
  }
  if(std::isfinite(d.front)) for(const auto &point:points)
    if(point.x>d.front-std::max(8*op.min_h(),.0028) && point.x<d.front+2*op.min_h() && point.p>d.p_peak)
      { d.p_peak=point.p; d.T_at_p_peak=point.T; }
  });
  return d;
}
State inventory(const DGOperator &op,const Vector &u) {
  State result(op.n_components(),0);
  for(unsigned j=0;j<op.n_cells();++j) { const auto v=op.mean(u,j);
    for(unsigned k=0;k<result.size();++k) result[k]+=(op.x_right(j)-op.x_left(j))*v[k]; }
  for(double &v:result) v=parallel::sum(v);
  return result;
}
State boundary_rate(const DGOperator &op,const Vector &u,double t) {
  State rate(op.n_components(),0);
  parallel::collective([&] {
    for(unsigned side=0;side<2;++side) if(op.owns_boundary(side)) {
      const auto inside=op.sample(u,side?op.n_cells()-1:0,side?1:0),ghost=op.boundary_ghost(u,side,t);
      const auto flux=op.gas().numerical_flux(side?inside:ghost,side?ghost:inside,FluxType::hllc,.05,10);
      for(unsigned k=0;k<rate.size();++k) rate[k]+=(side?-1:1)*flux[k];
    }
  });
  for(double &v:rate) v=parallel::sum(v);
  return rate;
}
}
int main(int argc,char **argv) {
  parallel::Session mpi(argc,argv);
  try {
    std::map<std::string,std::string> args;
    for(int i=1;i<argc;++i) {
      const std::string key=argv[i];
      if(key=="--initialize-only") args[key]="1";
      else { if(i+1>=argc) throw std::runtime_error("Missing value for "+key); args[key]=argv[++i]; }
    }
    const auto get=[&](std::string key,std::string fallback="") { return args.count(key)?args.at(key):fallback; };
    const auto number=[&](std::string key,std::string fallback) { return std::stod(get(key,fallback)); };
    const std::string name=get("--case"),initialization=get("--initialization","paper_step");
    if(name!="premixed" && name!="detonation") throw std::runtime_error("Select --case premixed or detonation");
    const bool flame=name=="premixed",step=!flame || initialization=="paper_step";
    const unsigned cells=number("--cells","300"),degree=number("--degree","3");
    const double length=number("--length",flame?".03":".4");
    const double front=number("--front-position",flame?".015":".01");
    const double final_time=number("--final-time","1e-6"),dt_max=number("--dt-max","1e-9");
    const double fixed_dt=number("--fixed-dt","0"),cfl=number("--cfl",".13");
    const double history_dt=number("--history-dt","1e-7"),snapshot_dt=number("--snapshot-dt","1e-5");
    const unsigned max_steps=number("--max-steps","2000000"),progress_every=number("--progress-every","1");
    if(cells<parallel::size() || degree<1 || degree>8 || !(length>0 && front>0 && front<length && dt_max>0 && final_time>0 && cfl>0 && history_dt>0 && snapshot_dt>0))
      throw std::runtime_error("Invalid mesh/time parameters");
    const std::filesystem::path output=get("--output");
    if(output.empty()) throw std::runtime_error("--output is required");
    parallel::collective([&] { if(parallel::rank()==0) std::filesystem::create_directories(output); });
    Mechanism mechanism; parallel::collective([&] { mechanism.load(get("--mechanism")); });
    const Physics gas(mechanism,true); const Profile profile(get("--initial"),mechanism,gas);
    const auto left=profile.state(profile.rows.front()),right=profile.state(profile.rows.back());
    CharacteristicBoundary boundary(gas,left,right,flame?BoundaryMode::characteristic:BoundaryMode::extrapolate,
                                  flame?BoundaryMode::pressure_outlet:BoundaryMode::extrapolate);
    Transport transport(mechanism,gas);
    const auto flux_name=get("--flux","hllc");
    const auto flux=flux_name=="lf"?FluxType::lf:flux_name=="hllc"?FluxType::hllc:
      flux_name=="hllc_lm"?FluxType::hllc_low_mach:flux_name=="ihme_hybrid"?FluxType::ihme_hybrid:
      throw std::runtime_error("Unknown benchmark flux "+flux_name);
    IhmeSettings numerical; numerical.reconstruction=parse_reconstruction(get("--reconstruction","conservative"));
    numerical.pressure_switch=number("--ihme-pressure-switch",".25");
    const auto limiter_method=parse_limiter_method(get("--limiter-method","compact_subcell"));
    DGOperator op(gas,boundary,degree,cells,0,length,flux,.05,10,false,
                  flame?&transport:nullptr,flame?ViscousMethod::br2:ViscousMethod::none,
                  TransportBoundary::zero_flux,8,4,positivity::parse_method(get("--correction","aswin")),MassMatrixType::exact);
    if(flux==FluxType::ihme_hybrid || numerical.reconstruction==Reconstruction::ihme_pressure || limiter_method==LimiterMethod::ihme_weno)
      op.configure_ihme(mechanism,numerical);
    Limiter limiter(op,number("--limiter",flame?"0":"1")!=0,number("--jump-threshold",".15"),limiter_method);
    const auto method=parse_time_method(get("--time-integrator","imex"));
    TimeIntegrator integrator(op,limiter,method,parse_implicit_split(get("--implicit-split","chemistry")));
    Vector u; project(op,u,profile,step,front);
    sample(op,u,mechanism,flame,flame?400:.5*(profile.rows.front()[3]+profile.rows.back()[3]),output/"initial_uncorrected.csv");
    parallel::collective([&] { op.enforce_positivity(u); });
    const double changed=parallel::sum(op.positivity_statistics().species_cells);
    const double threshold=flame?number("--front-temperature","400"):.5*(profile.rows.front()[3]+profile.rows.back()[3]);
    const auto start=Clock::now();
    auto d=sample(op,u,mechanism,flame,threshold,output/"initial.csv");
    const auto initial=inventory(op,u); State budget(initial.size(),0),old_rate=boundary_rate(op,u,0);
    std::ofstream history;
    if(parallel::rank()==0) {
      history.open(output/"history.csv");
      history<<std::setprecision(17)<<"step,time,dt,wall,front,p_peak,T_at_p_peak,T_min,T_max,p_min,p_max,Y_min,invalid_samples,mass,energy,mass_balance_error,energy_balance_error,dt_advection,dt_diffusion,dt_chemistry,dt_estimator_wall,newton_iterations,retries,u_left,ihme_energy_change,energy_balance_after_ihme,ihme_double_flux_faces,ihme_conservative_faces,ihme_invalid_fallback_faces,ihme_weno_cells,ihme_weno_backtracks\n";
      std::cout<<"IHME "<<name<<" cells="<<cells<<" p="<<degree<<" ranks="<<parallel::size()
        <<" flux="<<flux_name<<" reconstruction="<<get("--reconstruction","conservative")
        <<" limiter_method="<<get("--limiter-method","compact_subcell")
        <<" correction="<<get("--correction","aswin")<<" exact-mass "<<(flame?"BR2":"inviscid")<<" correction_cells="<<changed<<'\n';
    }
    double time=0,dt=0,estimate_seconds=0,ihme_energy=0; unsigned count=0,retries=0; TimeStepLimits limits;
    const auto record=[&](const Diagnostics &v) {
      const auto now=inventory(op,u);
      const auto &hs=op.ihme_statistics();const auto &ls=limiter.statistics();
      const double df=parallel::sum(hs.double_flux_faces),cf=parallel::sum(hs.conservative_faces),
        fb=parallel::sum(hs.invalid_fallback_faces),wc=parallel::sum(ls.troubled_cells),wb=parallel::sum(ls.backtracks);
      if(parallel::rank()==0) {
        history<<count<<','<<time<<','<<dt<<','<<seconds(start)<<','<<v.front<<','<<v.p_peak<<','<<v.T_at_p_peak<<','
          <<v.T_min<<','<<v.T_max<<','<<v.p_min<<','<<v.p_max<<','<<v.Y_min<<','<<v.invalid<<','<<now[0]<<','<<now[2]<<','
          <<now[0]-initial[0]-budget[0]<<','<<now[2]-initial[2]-budget[2]<<','<<limits.advection<<','<<limits.diffusion<<','
          <<limits.chemistry<<','<<estimate_seconds<<','<<integrator.last_step_statistics().implicit.newton_iterations<<','<<retries<<','<<v.u_left<<','
          <<ihme_energy<<','<<now[2]-initial[2]-budget[2]-ihme_energy<<','<<df<<','<<cf<<','<<fb<<','<<wc<<','<<wb<<'\n';
        history.flush();
      }
    };
    record(d);
    double next_history=history_dt,next_snapshot=snapshot_dt;
    while(!args.count("--initialize-only") && time<final_time && count<max_steps) {
      const auto step_start=Clock::now();
      if(fixed_dt>0) dt=std::min(fixed_dt,final_time-time);
      else {
        const auto estimator_start=Clock::now(); limits=integrator.timestep_limits(u,cfl);
        estimate_seconds+=parallel::maximum(seconds(estimator_start));
        dt=std::min({dt_max,limits.combined,final_time-time});
      }
      if(!(dt>0) || !std::isfinite(dt) || time+dt==time) throw std::runtime_error("Invalid/stalled timestep");
      const auto backup=u;
      for(unsigned attempt=0;;++attempt) {
        std::string message; bool success=true;
        try { integrator.step(u,time,dt); } catch(const std::exception &e) { message=e.what(); success=false; }
        if(parallel::all(success)) break;
        u=backup;
        if(fixed_dt>0 || attempt>=11) throw std::runtime_error("Timestep rejected: "+message);
        dt*=.5; ++retries; std::cout<<"RETRY dt="<<dt<<" reason="<<message<<std::endl;
      }
      time+=dt; ++count;
      if(flux==FluxType::ihme_hybrid)
        ihme_energy+=parallel::sum(integrator.last_step_statistics().numerical_energy_change);
      const auto rate=boundary_rate(op,u,time);
      for(unsigned k=0;k<budget.size();++k) budget[k]+=.5*dt*(rate[k]+old_rate[k]);
      old_rate=rate;
      if(progress_every && (count%progress_every==0 || time>=final_time)) {
        const double wall=parallel::maximum(seconds(step_start)),elapsed=parallel::maximum(seconds(start));
        std::cout<<"STEP "<<count<<" t="<<time<<" dt="<<dt<<" step_wall="<<wall
          <<" elapsed="<<elapsed<<" eta="<<(time>0?elapsed*(final_time-time)/time:0)<<std::endl;
      }
      const bool snapshot=time>=next_snapshot || time>=final_time || count==max_steps;
      if(time>=next_history || snapshot) {
        std::filesystem::path file;
        if(snapshot) file=output/("profile_"+std::to_string(count)+".csv");
        d=sample(op,u,mechanism,flame,threshold,file); record(d);
        while(next_history<=time) next_history+=history_dt;
        while(next_snapshot<=time) next_snapshot+=snapshot_dt;
      }
    }
    d=sample(op,u,mechanism,flame,threshold,output/"final.csv");
    if(parallel::rank()==0) {
      std::ofstream result(output/"status.json");
      result<<std::setprecision(17)<<"{\"completed\":"<<(time>=final_time?"true":"false")
        <<",\"initialize_only\":"<<(args.count("--initialize-only")?"true":"false")
        <<",\"time_s\":"<<time<<",\"steps\":"<<count<<",\"wall_s\":"<<seconds(start)
        <<",\"retries\":"<<retries<<",\"initial_species_correction_cells\":"<<changed<<"}\n";
      std::cout<<"RESULTS "<<output<<" steps="<<count<<" time="<<time<<std::endl;
    }
    if(!args.count("--initialize-only") && time<final_time) throw std::runtime_error("Maximum steps reached before requested final time");
  } catch(const std::exception &e) { std::cerr<<"IHME FAILED: "<<e.what()<<std::endl; return 1; }
}
