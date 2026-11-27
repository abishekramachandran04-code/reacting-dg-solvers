#include "TimeIntegrator.h"
#include "Limiter.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <stdexcept>
using namespace reactive;
using Vector=DGOperator::Vector;
namespace {
void require(bool b,const std::string &s){if(!b)throw std::runtime_error(s);}
struct Scheme {TimeMethod method;ImplicitSplit split;const char *name;};
const Scheme schemes[]={
  {TimeMethod::lserk2,ImplicitSplit::chemistry,"lserk2"},
  {TimeMethod::ssprk3,ImplicitSplit::chemistry,"ssprk3"},
  {TimeMethod::imex,ImplicitSplit::chemistry,"imex_chemistry"},
  {TimeMethod::imex,ImplicitSplit::coupled,"imex_coupled"},
  {TimeMethod::strang_ssprk3_bdf,ImplicitSplit::chemistry,"strang_ssprk3_bdf"},
  {TimeMethod::strang_ssprk3_lserk2,ImplicitSplit::chemistry,"strang_ssprk3_lserk2"},
  {TimeMethod::strang_imex_bdf,ImplicitSplit::chemistry,"strang_imex_bdf"},
  {TimeMethod::strang_imex_lserk2,ImplicitSplit::chemistry,"strang_imex_lserk2"}};
State mixture(const Mechanism &m){
  State Y(m.n_species(),.00001);
  for(unsigned k=0;k<Y.size();++k){const auto n=m.all_species()[k].name;
    if(n=="H2")Y[k]=.02;
    if(n=="O2")Y[k]=.16;
    if(n=="H2O")Y[k]=.01;}
  double sum=0;for(unsigned k=0;k+1<Y.size();++k)sum+=Y[k];Y.back()=1-sum;return Y;
}
void forcing_orders(const Mechanism &m){
  Physics gas(m,false);const auto U=gas.conservative(.2,0,900,mixture(m));
  CharacteristicBoundary bc(gas,U,U);
  DGOperator op(gas,bc,2,8,0,.008,FluxType::hllc,.05,10,true);
  constexpr double end=1e-6,amplitude=1000;
  op.set_manufactured_forcing([&](double,double t){State s(U.size(),0);s[2]=amplitude/end*std::exp(t/end);return s;});
  Limiter limiter(op,false,.1);
  for(const auto &scheme:schemes){
    TimeIntegrator rk(op,limiter,scheme.method,scheme.split);double errors[2];unsigned level=0;
    for(unsigned steps:{8u,16u}){
      Vector u;op.project_initial(u,[&](double){return U;},InitialProjection::nodal);
      for(unsigned n=0;n<steps;++n)rk.step(u,n*end/steps,end/steps);
      double error=0;for(unsigned j=0;j<op.n_cells();++j)
        error=std::max(error,std::abs(op.mean(u,j)[2]-(U[2]+amplitude*std::expm1(1.0))));
      errors[level++]=parallel::maximum(error);
    }
    const double order=std::log2(errors[0]/errors[1]);
    require(order>(scheme.method==TimeMethod::lserk2?1.85:2.8),std::string(scheme.name)+" nonautonomous fluid order");
    if(!parallel::rank())std::cout<<scheme.name<<" fluid-only temporal order "<<order<<" PASS\n";
  }
}
void reacting_smokes(const Mechanism &m){
  Physics gas(m);const auto U=gas.conservative(.2,2,1100,mixture(m));
  CharacteristicBoundary bc(gas,U,U);Transport transport(m,gas);
  for(unsigned p:{1u,2u,3u}){
    DGOperator op(gas,bc,p,8,0,.008,FluxType::hllc,.05,10,true,&transport,ViscousMethod::br2,
      TransportBoundary::zero_flux,8,4,positivity::Method::aswin,MassMatrixType::exact);
    Limiter limiter(op,false,.1);
    for(const auto &scheme:schemes){
      Vector u;op.project_initial(u,[&](double){return U;},InitialProjection::nodal);
      TimeIntegrator rk(op,limiter,scheme.method,scheme.split);
      const auto limits=rk.timestep_limits(u,.15,.5,.5);
      if(is_strang(scheme.method) || scheme.method==TimeMethod::imex)
        require(std::isinf(limits.chemistry),"Implicit/split macrostep ran explicit chemistry estimator");
      require(limits.combined==std::min({limits.advection,limits.diffusion,limits.chemistry}),"Macrostep is not minimum");
      if(strang_implicit_diffusion(scheme.method) ||
         (scheme.method==TimeMethod::imex && scheme.split==ImplicitSplit::coupled))
        require(std::isinf(limits.diffusion),"Implicit diffusion constrained macrostep");
      const double dt=std::min(1e-10,limits.combined);
      for(unsigned n=0;n<5;++n)rk.step(u,n*dt,dt);
      const auto &s=rk.last_step_statistics();
      double lo=1e100,hi=-1e100;
      for(unsigned j=0;j<op.n_cells();++j)for(double xi:{0.0,.17,.5,.83,1.0}){
        const auto state=op.sample(u,j,xi);const auto v=gas.primitive(state);
        lo=std::min(lo,v.T);hi=std::max(hi,v.T);
        for(unsigned k=0;k<3;++k)require(std::abs(state[k]-U[k])<2e-11*std::max(1.,std::abs(U[k])),"Uniform CV chemistry changed fluid invariants");
      }
      require(parallel::maximum(hi)-parallel::minimum(lo)<1e-7,"Uniform chemistry acquired spatial structure");
      if(scheme.method==TimeMethod::imex && scheme.split==ImplicitSplit::chemistry)
        require(s.implicit.gmres_iterations==0,"Chemistry-only IMEX used global GMRES");
      if(scheme.method==TimeMethod::imex && scheme.split==ImplicitSplit::coupled)
        require(s.implicit.preconditioner_builds==1,"Coupled ARK must build one preconditioner per macrostep");
      if(strang_implicit_diffusion(scheme.method))
        require(s.implicit.preconditioner_builds==1,"Diffusion ARK must build one preconditioner after first chemistry half-step");
      if(strang_bdf(scheme.method))require(s.bdf_systems>0,"BDF path was not executed");
      if(!parallel::rank())std::cout<<scheme.name<<" p="<<p<<" five-step reacting/BR2 smoke PASS\n";
    }
  }
}
void source_consistency(const Mechanism &m){
  Physics gas(m);const auto U=gas.conservative(.2,0,1100,mixture(m));CharacteristicBoundary bc(gas,U,U);
  for(auto mass:{MassMatrixType::exact,MassMatrixType::lobatto})for(unsigned points:{3u,5u}){
    DGOperator op(gas,bc,2,8,0,.008,FluxType::hllc,.05,10,true,nullptr,ViscousMethod::none,
      TransportBoundary::zero_flux,8,4,positivity::Method::aswin,mass);op.set_chemistry_quadrature(points);
    Vector u;op.project_initial(u,[&](double x){return gas.conservative(.2,0,1100+2*std::sin(700*x),mixture(m));},InitialProjection::nodal);
    Vector reference=u;Limiter limiter(op,false,.1);
    // Compare the same nonlinear semi-discrete source with independent RK4
    // microsteps; exercise the pointwise fast path AND the coupled DG fallback.
    const double dt=1e-9;Vector k1,k2,k3,k4,v;
    for(unsigned n=0;n<16;++n){
      const double h=dt/16;op.apply_chemistry(reference,k1);v=reference;v.add(.5*h,k1);op.apply_chemistry(v,k2);
      v=reference;v.add(.5*h,k2);op.apply_chemistry(v,k3);v=reference;v.add(h,k3);op.apply_chemistry(v,k4);
      reference.add(h/6,k1);reference.add(h/3,k2);reference.add(h/3,k3);reference.add(h/6,k4);
    }
    ChemistryIntegrationSettings settings;settings.bdf_relative_tolerance=1e-11;settings.bdf_absolute_tolerance=1e-15;
    ChemistryIntegrator source(op,settings);source.step(u,dt,true);
    Vector error=u;error-=reference;
    require(error.linfty_norm()<2e-10,"BDF changed the DG source discretization");
  }
  if(!parallel::rank())std::cout<<"BDF exact/lumped mass, p+1/overintegrated chemistry consistency PASS\n";
}
void reacting_orders(const Mechanism &m){
  Physics gas(m);const auto U=gas.conservative(.2,0,1100,mixture(m));CharacteristicBoundary bc(gas,U,U);
  DGOperator op(gas,bc,0,8,0,.008,FluxType::hllc,.05,10,true);
  constexpr double end=1e-7;
  // Uniform heat forcing and real chemistry do not commute: this checks
  // Strang's order, chemistry/fluid partition and physical forcing times.
  op.set_manufactured_forcing([&](double,double t){State f(U.size(),0);f[2]=5000/end*std::exp(t/end);return f;});
  Limiter limiter(op,false,.1);Vector reference;
  op.project_initial(reference,[&](double){return U;},InitialProjection::nodal);
  TimeIntegrator fine(op,limiter,TimeMethod::lserk4);
  for(unsigned n=0;n<128;++n)fine.step(reference,n*end/128,end/128);
  ChemistryIntegrationSettings settings;settings.bdf_relative_tolerance=1e-12;settings.bdf_absolute_tolerance=1e-16;
  for(const auto &s:schemes){
    double errors[2];unsigned level=0;
    for(unsigned steps:{8u,16u}){
      Vector u;op.project_initial(u,[&](double){return U;},InitialProjection::nodal);
      TimeIntegrator rk(op,limiter,s.method,s.split,ChemistryEstimator::cantera_bound,settings);
      for(unsigned n=0;n<steps;++n)rk.step(u,n*end/steps,end/steps);
      double error=0;
      for(unsigned j=0;j<op.n_cells();++j){const auto a=op.mean(u,j),b=op.mean(reference,j);
        for(unsigned k=3;k<a.size();++k)error=std::max(error,std::abs(a[k]-b[k]));}
      errors[level++]=parallel::maximum(error);
    }
    const double order=std::log2(errors[0]/errors[1]);
    if(!parallel::rank())std::cout<<s.name<<" reacting temporal order "<<order<<" errors="<<errors[0]<<","<<errors[1]<<std::endl;
    const unsigned expected=(is_strang(s.method) || s.method==TimeMethod::lserk2)?2:3;
    require(order>expected-.4,std::string(s.name)+" reacting temporal order");
  }
}
void nonuniform_smokes(const Mechanism &m,const std::string &dump){
  Physics gas(m);const auto U=gas.conservative(.2,2,1100,mixture(m));CharacteristicBoundary bc(gas,U,U);Transport tr(m,gas);
  DGOperator op(gas,bc,2,8,0,.008,FluxType::hllc,.05,10,true,&tr,ViscousMethod::br2,
    TransportBoundary::zero_flux,8,4,positivity::Method::aswin,MassMatrixType::exact);
  Limiter limiter(op,false,.1);std::ofstream out;
  if(!parallel::rank() && !dump.empty()){out.open(dump);out<<std::setprecision(17)<<"scheme,cell,xi,component,value\n";}
  const auto inventory=[&](const Vector &u){State r(op.n_components(),0);
    for(unsigned j=0;j<op.n_cells();++j){const auto a=op.mean(u,j);for(unsigned k=0;k<r.size();++k)r[k]+=op.min_h()*a[k];}
    for(auto &v:r)v=parallel::sum(v);
    return r;};
  for(const auto &s:schemes){
    Vector u;op.project_initial(u,[&](double x){const double a=std::sin(2*3.141592653589793*x/.008);
      return gas.conservative(.2,2+.01*a,1100+3*a,mixture(m));},InitialProjection::nodal);
    const auto before=inventory(u);TimeIntegrator rk(op,limiter,s.method,s.split);
    for(unsigned n=0;n<5;++n)rk.step(u,n*1e-10,1e-10);
    const auto after=inventory(u);
    for(unsigned k=0;k<3;++k)require(std::abs(after[k]-before[k])<5e-11*std::max(1.,std::abs(before[k])),"Periodic fluid inventory drift");
    const auto global=op.gather_solution(u);
    if(!parallel::rank() && out)for(unsigned j=0;j<op.global_n_cells();++j)for(double xi:{0.,.23,.5,.77,1.}){
      const auto value=op.sample_global_raw(global,j,xi);
      for(unsigned k=0;k<value.size();++k)out<<s.name<<','<<j<<','<<xi<<','<<k<<','<<value[k]<<'\n';
    }
    if(!parallel::rank())std::cout<<s.name<<" nonuniform five-step conservation PASS\n";
  }
}
void optimized_paths(const Mechanism &m){
  Physics gas(m);const auto U=gas.conservative(.2,0,1100,mixture(m));CharacteristicBoundary bc(gas,U,U);
  DGOperator op(gas,bc,3,8,0,.008,FluxType::hllc,.05,10,true);
  Limiter limiter(op,false,.1);Vector known;
  op.project_initial(known,[&](double){return U;},InitialProjection::nodal);
  TimeIntegrator chemistry(op,limiter,TimeMethod::imex,ImplicitSplit::chemistry);
  TimeIntegrator coupled(op,limiter,TimeMethod::imex,ImplicitSplit::coupled);
  Vector a=known,b=known;
  for(unsigned n=0;n<5;++n){chemistry.step(a,n*1e-10,1e-10);coupled.step(b,n*1e-10,1e-10);}
  Vector difference=a;difference-=b;
  require(difference.linfty_norm()==0,"No-diffusion ARK selections must use identical stages/backends");
  require(coupled.last_step_statistics().implicit.preconditioner_builds==0,"No-diffusion ARK built a global preconditioner");
  LSERKCoefficients rk(TimeMethod::lserk2);
  const auto stable=[&](std::complex<double> z){return rk.chemical_step_limit(z);};
  op.explicit_chemistry_timestep(known,.5,stable);
  const auto stats=op.chemistry_estimator_statistics();
  require(stats.point_coordinates && stats.exact_cache_hits>0,"Uniform exact-state chemistry cache was not used");
  // A new state must never use a previous-call Jacobian, even at identical
  // vector addresses. Compare with the independent full DG spectral oracle.
  op.project_initial(known,[&](double x){return gas.conservative(.2,0,1300+5*x/.008,mixture(m));},InitialProjection::nodal);
  const double rate=op.explicit_chemistry_timestep(known,.5,stable);
  const double oracle=op.explicit_chemistry_timestep(known,.5,
    [](std::complex<double> z){return 1/std::abs(z);},ChemistryEstimator::finite_difference);
  require(rate<=oracle*(1+3e-5),"Chemistry cache/bound used a stale state");
  op.set_chemistry_quadrature(6);
  require(!op.chemistry_is_collocated(),"Overintegration incorrectly enabled point reactors");
  op.explicit_chemistry_timestep(known,.5,stable);
  require(!op.chemistry_estimator_statistics().point_coordinates,"Quadrature change did not invalidate point estimator");
  op.set_chemistry_quadrature();
  require(op.chemistry_is_collocated(),"Restored Gauss quadrature did not restore point reactors");
  // Counting internal BDF steps is optional; toggling it must not change the ODE.
  ChemistryIntegrationSettings light,full;full.bdf_step_statistics=true;
  ChemistryIntegrator light_bdf(op,light),full_bdf(op,full);a=known;b=known;
  gas.primitive(U);light_bdf.step(a,1e-10,true);gas.primitive(U);full_bdf.step(b,1e-10,true);
  difference=a;difference-=b;
  require(difference.linfty_norm()<2e-12,"Optional CVODE statistics changed chemistry");
  require(!light_bdf.last_step_statistics().bdf_step_statistics && full_bdf.last_step_statistics().bdf_steps>0,
    "BDF statistics availability is incorrect");
  // Stage prescriptions retain the original calls even when they are no-ops.
  for(auto method:{TimeMethod::strang_ssprk3_lserk2,TimeMethod::strang_imex_lserk2}){
    unsigned calls=0;TimeIntegrator traced(op,limiter,method),plain(op,limiter,method);
    traced.set_stage_boundary([&](Vector &){++calls;});a=known;b=known;
    traced.step(a,0,1e-11);plain.step(b,0,1e-11);difference=a;difference-=b;
    require(difference.linfty_norm()<1e-12,"Removing repeated checks changed the accepted state");
    require(calls==(strang_implicit_diffusion(method)?8u:7u),"Stage boundary callback was skipped");
  }
  if(!parallel::rank())std::cout<<"Optimized caches, ARK equivalence, callback retention and BDF counters PASS\n";
}
void bdf_history(const Mechanism &m) {
  Physics gas(m);
  const auto U=gas.conservative(.2,0,1300,mixture(m));
  CharacteristicBoundary bc(gas,U,U);
  for(auto mass:{MassMatrixType::exact,MassMatrixType::lobatto}) {
    for(unsigned points:{3u,5u}) {
      DGOperator op(gas,bc,2,8,0,.008,FluxType::hllc,.05,10,true,nullptr,ViscousMethod::none,
                    TransportBoundary::zero_flux,8,4,positivity::Method::aswin,mass);
      op.set_chemistry_quadrature(points);
      Vector u;
      const auto initial=[&](double x) {
        return gas.conservative(.2,0,1300+5*x/.008,mixture(m));
      };
      op.project_initial(u,initial,InitialProjection::nodal);
      ChemistryIntegrator source(op);
      source.step(u,1e-10,true);
      source.step(u,1e-10,true);
      require(source.last_step_statistics().bdf_continuations>0,"BDF discarded a valid source continuation");
      // Changing the transported state must reset the integrator, even at the
      // same vector address. Compare against a fresh solver on that changed IVP.
      op.project_initial(u,[&](double x) {
        return gas.conservative(.21,.1,1350+5*x/.008,mixture(m));
      },InitialProjection::nodal);
      Vector reference=u;
      ChemistryIntegrator fresh(op);
      source.step(u,1e-10,true);fresh.step(reference,1e-10,true);
      Vector error=u;error-=reference;
      require(source.last_step_statistics().bdf_continuations==0,"BDF reused history after a state change");
      require(error.linfty_norm()<2e-12,"Restarted BDF differs from a fresh state");
      source.invalidate_history();
      reference=u;ChemistryIntegrator reset(op);
      source.step(u,1e-10,true);reset.step(reference,1e-10,true);
      error=u;error-=reference;
      require(source.last_step_statistics().bdf_continuations==0,"Explicit BDF invalidation failed");
      require(error.linfty_norm()<2e-12,"Explicit BDF reset changed the source solution");
      // A quadrature change at the same degree also changes the source IVP.
      op.set_chemistry_quadrature(points==3?5:3);
      reference=u;ChemistryIntegrator changed_rule(op);
      source.step(u,1e-10,true);changed_rule.step(reference,1e-10,true);
      error=u;error-=reference;
      require(source.last_step_statistics().bdf_continuations==0,"BDF retained a changed quadrature");
      require(error.linfty_norm()<2e-12,"Changed-quadrature BDF used stale history");
    }
  }
  DGOperator op(gas,bc,0,8,0,.008,FluxType::hllc,.05,10,true);
  Limiter limiter(op,false,.1);
  Vector initial;
  op.project_initial(initial,[&](double){return U;},InitialProjection::nodal);
  ChemistryIntegrator continuous(op),pieces(op);
  Vector whole=initial,split=initial;
  continuous.step(whole,1e-7,true);
  for(unsigned n=0;n<5;++n)pieces.step(split,2e-8,true);
  Vector source_error=whole;source_error-=split;
  require(source_error.linfty_norm()<2e-10,"Continued BDF source changed the constant-volume IVP");
  require(pieces.last_step_statistics().bdf_continuations>0,"Repeated source steps lost their history");
  TimeIntegrator interrupted(op,limiter,TimeMethod::strang_ssprk3_bdf);
  Vector u=initial;unsigned calls=0;bool rejected=false;
  interrupted.set_stage_boundary([&](Vector &) {
    if(++calls==2)throw std::runtime_error("Injected rejection after chemistry");
  });
  try {interrupted.step(u,0,1e-10);} catch(const std::exception &) {rejected=true;}
  require(rejected,"BDF rollback test did not reject the trial");
  u=initial;Vector reference=initial;
  interrupted.set_stage_boundary({});
  TimeIntegrator fresh(op,limiter,TimeMethod::strang_ssprk3_bdf);
  interrupted.step(u,0,5e-11);fresh.step(reference,0,5e-11);
  Vector error=u;error-=reference;
  require(error.linfty_norm()<2e-12,"Rejected Strang step left reusable BDF history");
  if(!parallel::rank())std::cout<<"BDF continuation, state/quadrature invalidation and rollback PASS\n";
}
}
int main(int argc,char **argv){
  parallel::Session mpi(argc,argv);
  try {require(argc==2 || argc==3,"Expected mechanism YAML [fingerprint CSV]");Mechanism m;m.load(argv[1]);
    forcing_orders(m);source_consistency(m);reacting_orders(m);reacting_smokes(m);nonuniform_smokes(m,argc==3?argv[2]:"");optimized_paths(m);bdf_history(m);
    if(!parallel::rank())std::cout<<"All eight time integration combinations PASS\n";
  }catch(const std::exception &e){std::cerr<<"FAIL "<<e.what()<<std::endl;return 1;}
}
