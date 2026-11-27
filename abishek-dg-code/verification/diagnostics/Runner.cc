#include "Profile.h"
#include "Diagnostics.h"
#include "MomentumDiagnostics.h"
#include "LSERK.h"
#include "Limiter.h"
#include <chrono>
#include <filesystem>
#include <iostream>
#include <iomanip>
#include <map>
#include <memory>

using namespace diagnosis;
namespace {
void status(const std::string &dir,bool complete,unsigned steps,double time,double wall,const std::string &error="") {
  if(parallel::rank() || dir.empty())return;
  std::ofstream out(dir+"/status.json");out<<std::setprecision(17)<<"{\"completed\":"<<(complete?"true":"false")<<",\"steps\":"<<steps<<",\"time_s\":"<<time<<",\"wall_s\":"<<wall<<",\"error\":\"";
  for(char c:error){if(c=='"' || c=='\\')out<<'\\';if(c=='\n')out<<"\\n";else out<<c;}out<<"\"}\n";
}
void save_field(const std::string &path,const DGOperator &op,const Mechanism &m,const Vector &u) {
  ThermoGuard guard(m);const auto field=op.gather_solution(u);
  parallel::collective([&]{if(parallel::rank())return;
    std::ofstream out(path);out<<std::setprecision(17)<<"cell,xi,x,rho,u,T,p,rhoE,invalid";
    for(const auto &s:m.all_species())out<<",Y_"<<s.name;
    out<<'\n';
    const unsigned count=std::max(12u,4*op.degree()+4);
    for(unsigned j=0;j<op.global_n_cells();++j)for(unsigned n=0;n<=count;++n){
      const double xi=double(n)/count;const auto U=op.sample_global_raw(field,j,xi);double T=NAN,p=NAN;unsigned invalid=0;
      try{const auto v=op.gas().primitive(U,1.,true);T=v.T;p=v.p;}catch(const std::exception &){invalid=1;}
      double sy=0;for(unsigned k=3;k<U.size();++k){if(U[k]/U[0]<-1e-12)invalid=1;sy+=U[k]/U[0];}if(1-sy<-1e-12)invalid=1;
      out<<j<<','<<xi<<','<<op.global_x_left(j)+xi*op.min_h()<<','<<U[0]<<','<<U[1]/U[0]<<','<<T<<','<<p<<','<<U[2]<<','<<invalid;
      double sum=0;for(unsigned k=3;k<U.size();++k){out<<','<<U[k]/U[0];sum+=U[k]/U[0];}out<<','<<1-sum<<'\n';
    }
  });
}
void mode_probe(const std::string &dir,const DGOperator &op,const Mechanism &m,const Vector &state,const State &uniform,bool evolve_gauss,unsigned points) {
  ThermoGuard guard(m);Vector seed=state,base,current,gauss,point;
  // Pure chemistry probe only: the perturbed state is never advanced.
  const auto q=op.degree()?dealii::Quadrature<1>(dealii::QGaussLobatto<1>(op.degree()+1)):
    dealii::Quadrature<1>(dealii::QGauss<1>(1));
  auto P=[](unsigned p,double x){double a=1,b=x;if(!p)return a;for(unsigned k=2;k<=p;++k){double c=((2*k-1)*x*b-(k-1)*a)/k;a=b;b=c;}return b;};
  for(unsigned j=0;j<op.n_cells();++j) {
    std::vector<State> nodes;
    for(const auto &x:q.get_points()){State U=uniform;U[3]+=1e-8*uniform[0]*P(op.degree(),2*x[0]-1);nodes.push_back(U);}
    op.diagnostic_set_nodes(seed,j,nodes);
  }
  Vector uniform_vector=state;op.project_initial(uniform_vector,[&](double){return uniform;},InitialProjection::nodal);
  op.diagnostic_chemistry_gll(uniform_vector,base);op.diagnostic_chemistry_gll(seed,current);
  op.diagnostic_chemistry_gauss(seed,gauss,points);
  Vector gauss_base;op.diagnostic_chemistry_gauss(uniform_vector,gauss_base,points);
  double num=0,den=0,gnum=0;
  const auto source=op.gas().chemistry(uniform);
  for(unsigned j=0;j<op.n_cells();++j)for(const auto &x:q.get_points()) {
    const auto U=op.sample(seed,j,x[0]),S=op.gas().chemistry(U);
    const auto A=op.sample(current,j,x[0]),B=op.sample(base,j,x[0]),G=op.sample(gauss,j,x[0]),H=op.sample(gauss_base,j,x[0]);
    for(unsigned k=3;k<S.size();++k){num+=(A[k]-B[k])*(A[k]-B[k]);den+=(S[k]-source[k])*(S[k]-source[k]);gnum+=(G[k]-H[k])*(G[k]-H[k]);}
  }
  num=parallel::sum(num);den=parallel::sum(den);gnum=parallel::sum(gnum);
  if(!parallel::rank()) {std::ofstream out(dir+"/mode_probe.csv");out<<std::setprecision(17)<<"degree,current_gain,gauss_gain,linear_expected_current_gain,evolution_gain,gauss_points\n"<<op.degree()<<','<<std::sqrt(num/std::max(den,1e-300))<<','<<std::sqrt(gnum/std::max(den,1e-300))<<','<<(op.degree()?double(2*op.degree()+1)/op.degree():1)<<','<<std::sqrt((evolve_gauss?gnum:num)/std::max(den,1e-300))<<','<<points<<'\n';}
}
void uniform_check(const std::string &dir,const DGOperator &op,const Mechanism &m,const Vector &u,const State &uniform,bool gauss,unsigned points) {
  ThermoGuard guard(m);Vector a,d,c;
  op.apply_explicit(u,a,0);op.apply_diffusion(u,d);
  if(gauss)op.diagnostic_chemistry_gauss(u,c,points);else op.apply_chemistry(u,c);
  const auto exact=op.gas().chemistry(uniform);
  State state_error(op.n_components(),0),source_error=state_error;
  const auto nodes=op.degree()?dealii::Quadrature<1>(dealii::QGaussLobatto<1>(op.degree()+1)):
    dealii::Quadrature<1>(dealii::QGauss<1>(1));
  for(unsigned j=0;j<op.n_cells();++j)for(const auto &x:nodes.get_points()) {
    const auto U=op.sample(u,j,x[0]),S=op.sample(c,j,x[0]);
    for(unsigned k=0;k<U.size();++k){state_error[k]=std::max(state_error[k],std::abs(U[k]-uniform[k]));source_error[k]=std::max(source_error[k],std::abs(S[k]-exact[k]));}
  }
  const double adv=a.linfty_norm(),diff=d.linfty_norm();
  for(unsigned k=0;k<exact.size();++k){state_error[k]=parallel::maximum(state_error[k]);source_error[k]=parallel::maximum(source_error[k]);}
  if(!parallel::rank()){
    std::ofstream out(dir+"/uniform_check.csv");out<<std::setprecision(17)<<"component,initial_state_max_error,chemistry_source_max_error,point_source,advection_residual_linf,diffusion_residual_linf\n";
    for(unsigned k=0;k<exact.size();++k)out<<k<<','<<state_error[k]<<','<<source_error[k]<<','<<exact[k]<<','<<adv<<','<<diff<<'\n';
  }
}
void frozen_fluid_probe(const std::string &dir,const DGOperator &op,const Mechanism &m,
                        const Vector &u,bool gauss,unsigned points) {
  ThermoGuard guard(m);Vector advection,diffusion,chemistry;
  op.apply_explicit(u,advection,0);op.apply_diffusion(u,diffusion);
  if(gauss)op.diagnostic_chemistry_gauss(u,chemistry,points);
  else op.apply_chemistry(u,chemistry);
  const auto a=op.gather_solution(advection),d=op.gather_solution(diffusion),c=op.gather_solution(chemistry);
  parallel::collective([&]{if(parallel::rank())return;
    std::ofstream out(dir+"/frozen_rhs.csv");
    out<<std::setprecision(17)<<"cell,xi,component,advection,diffusion,chemistry\n";
    const auto nodes=op.degree()?dealii::Quadrature<1>(dealii::QGaussLobatto<1>(op.degree()+1)):
      dealii::Quadrature<1>(dealii::QGauss<1>(1));
    for(unsigned j=0;j<op.global_n_cells();++j)for(const auto &x:nodes.get_points()){
      const auto A=op.sample_global_raw(a,j,x[0]),D=op.sample_global_raw(d,j,x[0]),C=op.sample_global_raw(c,j,x[0]);
      for(unsigned k=0;k<op.n_components();++k)
        out<<j<<','<<x[0]<<','<<k<<','<<A[k]<<','<<D[k]<<','<<C[k]<<'\n';
    }
  });
}
}
int main(int argc,char **argv) {
  parallel::Session session(argc,argv);
  const auto started=std::chrono::steady_clock::now();std::string dir;double time=0;unsigned step=0;
  try {
    std::map<std::string,std::string> args;
    for(int i=1;i<argc;i+=2){if(i+1>=argc)throw std::runtime_error("Every option needs a value");args[argv[i]]=argv[i+1];}
    auto get=[&](const std::string &key,const std::string &fallback=""){return args.count(key)?args.at(key):fallback;};
    dir=get("--output");const bool flame=get("--case")=="flame";
    const unsigned degree=std::stoul(get("--degree","2")),cells=std::stoul(get("--cells",flame?"1024":"8"));
    const unsigned every=std::stoul(get("--diagnostic-every",flame?"1000":"100"));
    const unsigned smoke=std::stoul(get("--smoke-steps","0"));
    const bool momentum_mode=get("--momentum-diagnostics","0")=="1";
    if(momentum_mode && !flame)throw std::runtime_error("Momentum diagnosis is configured for the premixed flame");
    const std::string chemistry_quadrature=get("--chemistry-quadrature","gauss");
    if(chemistry_quadrature!="gll" && chemistry_quadrature!="gauss")throw std::runtime_error("Chemistry quadrature must be gll or gauss");
    const bool gauss_chemistry=chemistry_quadrature=="gauss";
    const unsigned requested_points=std::stoul(get("--chemistry-gauss-points","0"));
    const unsigned chemistry_points=requested_points?requested_points:degree+1;
    if(chemistry_points<degree+1)throw std::runtime_error("Gauss chemistry needs at least degree+1 points");
    const std::string fluid_quadrature=get("--fluid-quadrature","current");
    if(fluid_quadrature!="current" && fluid_quadrature!="gauss")throw std::runtime_error("Fluid quadrature must be current or gauss");
    const unsigned requested_fluid_points=std::stoul(get("--fluid-gauss-points","0"));
    const unsigned fluid_points=requested_fluid_points?requested_fluid_points:2*degree+4;
    if(fluid_points<degree+1)throw std::runtime_error("Gauss fluid quadrature needs at least degree+1 points");
    const double end=std::stod(get("--final-time",flame?"1e-6":"2e-4")),fixed=std::stod(get("--fixed-dt",flame?"1e-10":"0"));
    if(dir.empty() || degree>3 || !every || cells<parallel::size() || !(end>0) || fixed<0 || (smoke && smoke!=5))throw std::runtime_error("Invalid diagnostic arguments");
    parallel::collective([&]{if(!parallel::rank())std::filesystem::create_directories(dir);});
    Mechanism mechanism;parallel::collective([&]{mechanism.load(get("--mechanism"));});Physics gas(mechanism,true);
    Profile profile(get("--initial"),mechanism,gas,flame);
    const State uniform=profile.state(profile.rows.front());
    CharacteristicBoundary bc(gas,uniform,profile.state(profile.rows.back()),BoundaryMode::prescribed);
    Transport transport(mechanism,gas),stress(mechanism,gas,TransportPart::stress),heat(mechanism,gas,TransportPart::heat),species(mechanism,gas,TransportPart::species);
    const auto correction=positivity::parse_method(get("--correction","aswin"));
    auto make=[&](const Transport *tr){
      auto result=std::make_unique<DGOperator>(gas,bc,degree,cells,profile.x.front(),profile.x.back(),FluxType::hllc,.05,10,!flame,
        flame?tr:nullptr,flame?ViscousMethod::br2:ViscousMethod::none,TransportBoundary::prescribed,8,degree?4:2,correction,MassMatrixType::exact,
        fluid_quadrature=="gauss"?fluid_points:0);
      result->set_chemistry_quadrature(gauss_chemistry?chemistry_points:0,gauss_chemistry);
      return result;
    };
    auto owner=make(&transport);DGOperator &op=*owner;
    if(!parallel::rank())std::cout<<"CHEMISTRY EVOLUTION quadrature="<<chemistry_quadrature
      <<" points="<<(gauss_chemistry?chemistry_points:degree+1)
      <<" full_mass=1 CFL=0.15 diffusion_safety=0.5 chemistry_safety=0.5"<<std::endl;
    if(!parallel::rank())std::cout<<"CORRECTION policy="<<positivity::method_name(correction)
      <<" chemistry_points="<<op.chemistry_volume_quadrature().size()
      <<" interior_species_repair="<<(correction==positivity::Method::aswin)<<std::endl;
    if(!parallel::rank()){
      std::cout<<"FLUID VOLUME quadrature="<<fluid_quadrature<<" points="<<op.fluid_volume_quadrature().size()
        <<" projection_unchanged=1 chemistry_unchanged=1 faces_unchanged=1"<<std::endl;
      std::ofstream out(dir+"/quadrature.json");
      out<<"{\"fluid_quadrature\":\""<<fluid_quadrature<<"\",\"fluid_points\":"<<op.fluid_volume_quadrature().size()
        <<",\"chemistry_quadrature\":\""<<chemistry_quadrature<<"\",\"chemistry_points\":"
        <<(gauss_chemistry?chemistry_points:std::max(2u,degree+1))<<"}\n";
    }
    std::unique_ptr<DGOperator> op_stress,op_heat,op_species;
    if(flame){op_stress=make(&stress);op_heat=make(&heat);op_species=make(&species);}
    Recorder recorder(dir,op,mechanism);
    std::unique_ptr<MomentumSplit> momentum_split;
    std::unique_ptr<MomentumRecorder> momentum;
    if(momentum_mode){momentum_split=std::make_unique<MomentumSplit>(op);momentum=std::make_unique<MomentumRecorder>(dir,op,mechanism);}
    const double chain_error=recorder.pressure_chain_rule_check();
    if(chain_error>1e-4)throw std::runtime_error("Pressure chain rule finite-difference check failed");
    Vector u;const auto projection=parse_initial_projection(get("--projection","l2"));
    if(!flame && projection==InitialProjection::nodal)op.project_initial(u,[&](double){return uniform;},projection);
    else project(op,u,profile,projection);
    save_field(dir+"/projected.csv",op,mechanism,u);recorder.state(0,-1,0,"projected",u);
    const auto inventory=[&](const Vector &v){State sum(op.n_components(),0);for(unsigned j=0;j<op.n_cells();++j){const auto mean=op.mean(v,j);for(unsigned k=0;k<sum.size();++k)sum[k]+=(op.x_right(j)-op.x_left(j))*mean[k];}return sum;};
    const State initial_inventory=inventory(u);State rhs_inventory_change(op.n_components(),0);
    const auto correct=[&](int stage,bool log,double stage_time){
      Vector before=u;
      try{op.enforce_positivity(u);}
      catch(const std::exception &){save_field(dir+"/failure_before_correction.csv",op,mechanism,before);recorder.state(step,stage,stage_time,"failed_correction",before);recorder.finish();throw;}
      if(momentum)momentum->correction(before,u);
      recorder.correction(step,stage,stage_time,before,u,log);if(log)recorder.state(step,stage,stage_time,"after_correction",u);
    };
    correct(-1,true,0);save_field(dir+"/initial.csv",op,mechanism,u);
    if(get("--frozen-fluid-probe","0")=="1")frozen_fluid_probe(dir,op,mechanism,u,gauss_chemistry,chemistry_points);
    if(momentum){momentum_split->self_check(u,mechanism,dir);momentum->start(u);momentum->snapshot(0,0,u,true);}
    if(!flame){uniform_check(dir,op,mechanism,u,uniform,gauss_chemistry,chemistry_points);mode_probe(dir,op,mechanism,u,uniform,gauss_chemistry,chemistry_points);}
    Limiter limiter(op,false,.15);LSERK rk(op,limiter,TimeMethod::lserk2,ChemistryEstimator::cantera_bound);
    LSERKCoefficients coefficients(TimeMethod::lserk2);
    std::ofstream checks,timesteps;
    if(!parallel::rank()){checks.open(dir+"/checks.csv");checks<<std::setprecision(17)<<"step,stage,time,pressure_chain_rule_relative_error,transport_split_relative_error,gauss_probe_valid,gauss_probe_error\n";}
    if(!parallel::rank()){timesteps.open(dir+"/timesteps.csv");timesteps<<std::setprecision(17)<<"step,time,dt,advection,diffusion,chemistry,combined\n";}
    Vector q,adv,diff,chem,rhs,convection,pressure,interface;unsigned maxsteps=3000000;
    const std::vector<double> profile_times{1e-6,2e-6,5e-6,1e-5};unsigned profile_index=0;
    for(;time<end && (!smoke || step<smoke);) {
      if(step>=maxsteps)throw std::runtime_error("Maximum diagnostic steps reached");
      double dt=fixed;
      TimeStepLimits limits;
      if(!dt){limits=rk.timestep_limits(u,.15,.5,.5);dt=limits.combined;}
      dt=std::min(dt,end-time);if(!(dt>0) || !std::isfinite(dt))throw std::runtime_error("Invalid diagnostic timestep");
      ++step;const bool log=step<=5 || step%every==0 || time+dt>=end || (smoke && step==smoke);
      if(log){
        if(fixed){ThermoGuard guard(mechanism);limits=rk.timestep_limits(u,.15,.5,.5);}
        if(!parallel::rank()){timesteps<<step<<','<<time<<','<<dt<<','<<limits.advection<<','<<limits.diffusion<<','<<limits.chemistry<<','<<limits.combined<<'\n';timesteps.flush();}
      }
      correct(-1,false,time);q.reinit(op.n_dofs());
      if(momentum)momentum->begin_step();
      for(unsigned stage=0;stage<2;++stage) {
        try{
          op.apply_explicit(u,adv,time+coefficients.c[stage]*dt);op.apply_diffusion(u,diff);
          op.apply_chemistry(u,chem);
        }
        catch(const std::exception &){save_field(dir+"/failure_rhs_state.csv",op,mechanism,u);recorder.state(step,stage,time,"failed_rhs",u);recorder.finish();throw;}
        if(momentum){
          ThermoGuard guard(mechanism);
          momentum_split->apply(u,adv,time+coefficients.c[stage]*dt,convection,pressure,interface);
          momentum->stage(coefficients.a[stage],coefficients.b[stage],dt,
            std::array<const Vector *,6>{{&adv,&diff,&chem,&convection,&pressure,&interface}});
        }
        rhs=adv;rhs+=diff;rhs+=chem;
        if(log) {
          ThermoGuard guard(mechanism);
          std::vector<std::string> names{"advection"};std::vector<Vector> terms{adv};double split_error=0;
          if(flame){Vector a,b,c;op_stress->apply_diffusion(u,a);op_heat->apply_diffusion(u,b);op_species->apply_diffusion(u,c);
            Vector delta=diff;delta-=a;delta-=b;delta-=c;split_error=delta.linfty_norm()/std::max(1.,diff.linfty_norm());
            if(split_error>1e-9)throw std::runtime_error("Split transport residual does not sum to the existing BR2 residual");
            names.insert(names.end(),{"stress","heat","species"});terms.push_back(a);terms.push_back(b);terms.push_back(c);
          } else {names.push_back("diffusion");terms.push_back(diff);}
          names.push_back("chemistry");terms.push_back(chem);
          recorder.state(step,stage,time+coefficients.c[stage]*dt,"before_rhs",u);
          if(!momentum_mode)recorder.budget(step,stage,time+coefficients.c[stage]*dt,u,names,terms);
          bool valid=true;std::string probe_error;Vector g,gll;
          try{
            if(gauss_chemistry){g=chem;op.diagnostic_chemistry_gll(u,gll);}
            else {gll=chem;op.diagnostic_chemistry_gauss(u,g,chemistry_points);}
          }catch(const std::exception &e){valid=false;probe_error=e.what();}
          if(valid && !momentum_mode){g-=gll;recorder.budget(step,stage+10,time+coefficients.c[stage]*dt,u,{"chemistry_current","chemistry_gauss_difference"},{gll,g});
            // +10 contains the original GLL source plus Gauss-minus-GLL.
            // Physical budgets above and the RK update use the selected source.
          }
          if(!parallel::rank()){checks<<step<<','<<stage<<','<<time+coefficients.c[stage]*dt<<','<<chain_error<<','<<split_error<<','<<valid<<','<<std::quoted(probe_error)<<'\n';checks.flush();}
        }
        q.sadd(coefficients.a[stage],dt,rhs);
        const auto change=inventory(q);for(unsigned k=0;k<change.size();++k)rhs_inventory_change[k]+=coefficients.b[stage]*change[k];
        u.add(coefficients.b[stage],q);
        const double stage_time=time+(stage?1:.5)*dt;
        if(log)recorder.state(step,stage,stage_time,"before_correction",u);
        correct(stage,log,stage_time);
      }
      time+=dt;
      if(momentum){
        bool profile=false;
        while(profile_index<profile_times.size() && time+1e-16>=profile_times[profile_index]){profile=true;++profile_index;}
        const bool last=time>=end || (smoke && step==smoke);
        if(log || profile || last)momentum->snapshot(step,time,u,profile || last,last);
      }
      if(!parallel::rank() && (log || step%1000==0))std::cout<<std::setprecision(12)<<"DIAG "<<(flame?"flame":"ignition")<<" p="<<degree<<" projection="<<get("--projection","l2")<<" step="<<step<<" time="<<time<<" dt="<<dt<<std::endl;
    }
    recorder.state(step,2,time,"final",u);save_field(dir+"/final.csv",op,mechanism,u);recorder.finish();
    recorder.inventory_balance(initial_inventory,inventory(u),rhs_inventory_change);
    const double wall=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();status(dir,time>=end || (smoke && step==5),step,time,wall);
    return 0;
  }catch(const std::exception &e){
    status(dir,false,step,time,std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count(),e.what());
    std::cerr<<"DIAGNOSTIC FAILED "<<e.what()<<std::endl;return 1;
  }
}
