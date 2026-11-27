#include "TimeIntegrator.h"
#include "Limiter.h"
#include <deal.II/base/time_stepping.h>
#include <cantera/thermo/ThermoPhase.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace reactive;
using Vector=DGOperator::Vector;
namespace {
void require(bool ok,const char *message) { if(!ok) throw std::runtime_error(message); }
State mixture() { return {0.02,0.001,0.001,0.21,0.001,0.01,0.001,0.001,0.001,0.754}; }
double scaled_difference(const Vector &a,const Vector &b) {
  Vector difference=a; difference-=b;
  return difference.linfty_norm()/std::max(1.0,b.linfty_norm());
}
void coefficients() {
  LSERKCoefficients midpoint(TimeMethod::lserk2);
  require(midpoint.a==State({0,-.5}) && midpoint.b==State({.5,1}) &&
          midpoint.c==State({0,.5}),"Aswin RK2 coefficients mismatch");
  for(auto method:{TimeMethod::lserk3,TimeMethod::lserk4}) {
    LSERKCoefficients ours(method);
    dealii::TimeStepping::LowStorageRungeKutta<dealii::Vector<double>> reference(
      method==TimeMethod::lserk3?dealii::TimeStepping::LOW_STORAGE_RK_STAGE3_ORDER3:
                               dealii::TimeStepping::LOW_STORAGE_RK_STAGE5_ORDER4);
    State a,b,c; reference.get_coefficients(a,b,c);
    require(ours.a==a && ours.b==b && ours.c==c,"deal.II RK coefficients mismatch");
  }
  for(auto method:{TimeMethod::lserk2,TimeMethod::lserk3,TimeMethod::lserk4}) {
    LSERKCoefficients rk(method);
    for(std::complex<double> lambda: {std::complex<double>(-2,0),{-2,1},{-20,3}}) {
      const double limit=rk.chemical_step_limit(lambda);
      require(limit>0 && std::abs(rk.amplification(.5*limit*lambda))<=1+1e-12,
              "Chemical stability radius incorrect");
      require(std::abs(rk.amplification(1.01*limit*lambda))>1,
              "Chemical stability boundary incorrect");
    }
    require(rk.chemical_step_limit({2,0})==.5,"Growing chemical mode resolution cap incorrect");
  }
  std::cout<<"Aswin/deal.II coefficients and complex chemical stability radii PASS\n";
}
void temporal_orders(const Mechanism &mechanism) {
  Physics gas(mechanism,false);
  const State U=gas.conservative(.2,0,800,mixture());
  CharacteristicBoundary bc(gas,U,U);
  DGOperator op(gas,bc,0,8,0,.008,FluxType::lf,.05,10,true);
  constexpr double end=1e-6,amplitude=1000;
  op.set_manufactured_forcing([&](double,double t) {
    State force(U.size(),0); force[2]=amplitude/end*std::exp(t/end); return force;
  });
  Limiter limiter(op,false,.1);
  for(auto method:{TimeMethod::lserk2,TimeMethod::lserk3,TimeMethod::lserk4}) {
    TimeIntegrator integrator(op,limiter,method);
    double errors[3]; unsigned level=0;
    for(unsigned steps:{8u,16u,32u}) {
      Vector state; op.project_initial(state,[&](double){return U;});
      const double dt=end/steps;
      for(unsigned i=0;i<steps;++i) integrator.step(state,i*dt,dt);
      double error=0;
      for(unsigned j=0;j<op.n_cells();++j)
        error=std::max(error,std::abs(op.mean(state,j)[2]-U[2]-amplitude*std::expm1(1.0)));
#ifdef REACTIVE_MPI_TEST
      error=parallel::maximum(error);
#endif
      errors[level++]=error;
      const auto &statistics=integrator.last_step_statistics();
      require(statistics.implicit.gmres_iterations==0 && statistics.implicit.newton_iterations==0,
              "Explicit RK called an implicit solve");
      require(statistics.rhs_evaluations==LSERKCoefficients(method).stages(),"Wrong explicit RHS stage count");
    }
    const double order=std::log(errors[1]/errors[2])/std::log(2.0);
    const unsigned expected=method==TimeMethod::lserk2?2:method==TimeMethod::lserk3?3:4;
    require(order>expected-.15 && order<expected+.15,"LSERK temporal order or stage times incorrect");
    std::cout<<time_method_name(method)<<" time-dependent forcing order="<<order<<" PASS\n";
  }
}
void reacting_and_transport(const Mechanism &mechanism,const Transport &transport) {
  Physics gas(mechanism);
  const State U=gas.conservative(.2,1,1100,mixture());
  CharacteristicBoundary bc(gas,U,U);
  for(auto mass:{MassMatrixType::exact,MassMatrixType::lobatto})
    for(auto method:{TimeMethod::lserk2,TimeMethod::lserk3,TimeMethod::lserk4}) {
      DGOperator op(gas,bc,2,8,0,.008,FluxType::hllc,.05,10,true,&transport,
        ViscousMethod::br2,TransportBoundary::zero_flux,8,4,positivity::Method::aswin,mass);
      Limiter limiter(op,false,.1); TimeIntegrator integrator(op,limiter,method);
      Vector state; op.project_initial(state,[&](double){return U;});
      const auto limits=integrator.timestep_limits(state,.15,.5,.5);
      require(limits.chemistry>0 && std::isfinite(limits.chemistry),"Missing explicit chemistry restriction");
      require(limits.combined==std::min({limits.chemistry,limits.diffusion,limits.advection}),
              "Combined timestep must be the minimum");
      const double dt=std::min(limits.combined,1e-10);
      // Independent low-step RK2 midpoint oracle checks full residual assembly.
      if(method==TimeMethod::lserk2) {
        Vector explicit_rhs,implicit_rhs,midpoint=state,reference=state;
        op.apply_explicit(state,explicit_rhs,0); op.apply_implicit(state,implicit_rhs);
        explicit_rhs+=implicit_rhs; midpoint.add(.5*dt,explicit_rhs);
        op.enforce_positivity(midpoint);
        op.apply_explicit(midpoint,explicit_rhs,.5*dt); op.apply_implicit(midpoint,implicit_rhs);
        explicit_rhs+=implicit_rhs; reference.add(dt,explicit_rhs);
        op.enforce_positivity(reference);
        Vector actual=state; integrator.step(actual,0,dt);
        require(scaled_difference(actual,reference)<1e-12,"Aswin RK2 full reacting residual mismatch");
      }
      for(unsigned i=0;i<3;++i) integrator.step(state,i*dt,dt);
      for(unsigned j=0;j<op.n_cells();++j) {
        const State mean=op.mean(state,j);
        require(gas.admissible(mean),"Explicit reacting step became inadmissible");
        for(unsigned k=0;k<3;++k)
          require(std::abs(mean[k]-U[k])<1e-10*std::max(1.0,std::abs(U[k])),
                  "Uniform reaction changed density/momentum/total energy");
      }
      // The facade must reproduce both previously available IMEX splits.
      for(auto split:{ImplicitSplit::chemistry,ImplicitSplit::coupled}) {
        TimeIntegrator selected(op,limiter,TimeMethod::imex,split);
        IMEXARK3 original(op,limiter,split);
        Vector a,b; op.project_initial(a,[&](double){return U;}); b=a;
        selected.step(a,0,1e-10); original.step(b,0,1e-10);
        require(scaled_difference(a,b)==0,"Selecting IMEX changed its solution");
        require(std::isinf(selected.timestep_limits(a,.15).chemistry),"IMEX received explicit chemistry cap");
      }
    }
  std::cout<<"Reacting/transport RHS, both masses, conserved quantities and unchanged IMEX options PASS\n";
}
void chemistry_estimators(const Mechanism &mechanism) {
  using Clock=std::chrono::steady_clock;
  Physics gas(mechanism);
  const LSERKCoefficients rk(TimeMethod::lserk2);
  LSERKCoefficients legacy_rk=rk; legacy_rk.negative_real_radius=0;
  const auto stable=[&](std::complex<double> z) {return rk.chemical_step_limit(z);};
  const auto legacy_stable=[&](std::complex<double> z) {return legacy_rk.chemical_step_limit(z);};
  double fast_seconds=0,old_seconds=0,bound_seconds=0;
  for(double T:{1100.,1800.,2800.}) {
    const State U=gas.conservative(.23,12,T,mixture());
    const unsigned ns=U.size()-3;
    const auto jac=gas.chemistry_jacobian(U);
    double error=0,scale=0;
    for(unsigned l=0;l<ns;++l) {
      const double eps=1e-6*U[3+l];
      State plus=U,minus=U; plus[3+l]+=eps; minus[3+l]-=eps;
      const auto fp=gas.chemistry(plus,true),fm=gas.chemistry(minus,true);
      for(unsigned k=0;k<ns;++k) {
        const double fd=(fp[3+k]-fm[3+k])/(2*eps);
        error=std::max(error,std::abs(jac[k*ns+l]-fd));
        scale=std::max(scale,std::abs(fd));
      }
    }
    require(error/std::max(1.,scale)<3e-5,"Cantera UV/closure chain rule disagrees with finite differences");
    CharacteristicBoundary bc(gas,U,U);
    for(unsigned degree:{0u,1u,2u,3u}) {
      double limits[2],legacy_limits[2]; unsigned mass_index=0;
      for(auto mass:{MassMatrixType::exact,MassMatrixType::lobatto}) {
        DGOperator op(gas,bc,degree,8,0,.008,FluxType::hllc,.05,10,true,nullptr,
          ViscousMethod::none,TransportBoundary::zero_flux,8,4,positivity::Method::aswin,mass);
        Vector state; op.project_initial(state,[&](double){return U;});
        require(op.chemistry_volume_quadrature().size()==degree+1,"Default chemistry is not polynomial-exact Gauss");
        limits[mass_index]=op.explicit_chemistry_timestep(state,.5,stable,ChemistryEstimator::cantera);
        op.set_chemistry_quadrature(0,false);
        legacy_limits[mass_index++]=op.explicit_chemistry_timestep(state,.5,stable,ChemistryEstimator::cantera);
        op.set_chemistry_quadrature();
        // Spatially varying chemistry: compare the entire DG block, not just
        // a pointwise eigenvalue or the special uniform tensor product.
        op.project_initial(state,[&](double x) {return gas.conservative(.23,12,T+20*x/.008,mixture());});
        const auto start=Clock::now();
        const double fast=op.explicit_chemistry_timestep(state,.5,stable,ChemistryEstimator::cantera);
        const auto middle=Clock::now();
        const double old=op.explicit_chemistry_timestep(state,.5,legacy_stable,ChemistryEstimator::finite_difference);
        fast_seconds+=std::chrono::duration<double>(middle-start).count();
        old_seconds+=std::chrono::duration<double>(Clock::now()-middle).count();
        const auto bound_start=Clock::now();
        const double bound=op.explicit_chemistry_timestep(state,.5,stable);
        bound_seconds+=std::chrono::duration<double>(Clock::now()-bound_start).count();
        require(std::abs(fast/old-1)<2e-4,"Fast and finite-difference DG chemistry limits disagree");
        require(bound>0 && bound<=fast*(1+1e-8),"Cheap chemistry bound is not conservative on the test states");
        const double magnitude=op.explicit_chemistry_timestep(state,.5,
          [](std::complex<double> z) {return 1/std::abs(z);},ChemistryEstimator::cantera);
        require(bound<=magnitude*(1+1e-10),"Weighted bound underestimated the DG spectral radius");
        const double legacy_bound=op.explicit_chemistry_timestep(state,.5,stable,ChemistryEstimator::cantera_bound_dg);
        require(legacy_bound>0 && legacy_bound<=magnitude*(1+1e-10),"Legacy DG rate bound is not conservative");
        const double required=bound/16;
        const double sufficient=op.explicit_chemistry_timestep(state,.5,stable,ChemistryEstimator::cantera_bound,required);
        require(sufficient>=required*(1-1e-10) && sufficient<=magnitude*(1+1e-10),
          "Early rate-bound termination did not certify the requested step");
      }
      const double mass_ratio=degree==0?1.0:double(degree)/(2*degree+1);
      require(std::abs(limits[0]/limits[1]-1)<1e-8,"Polynomial-exact Gauss chemistry has spurious GLL amplification");
      require(std::abs(legacy_limits[0]/legacy_limits[1]-mass_ratio)<1e-8,
              "Chemistry estimator lost full-mass/GLL high-mode amplification");
    }
  }
  // At equilibrium net production is nearly zero, but explicit relaxation
  // remains stiff. A Y/|net production| estimate would miss this case.
  gas.conservative(.23,0,900,mixture());
  auto &thermo=mechanism.thermo(); thermo.equilibrate("UV");
  State Y(mechanism.n_species()); thermo.getMassFractions(Y.data());
  const auto equilibrium=gas.conservative(thermo.density(),0,thermo.temperature(),Y);
  CharacteristicBoundary bc(gas,equilibrium,equilibrium);
  DGOperator op(gas,bc,2,8,0,.008,FluxType::hllc,.05,10,true);
  Vector state; op.project_initial(state,[&](double) {return equilibrium;});
  const double eq_bound=op.explicit_chemistry_timestep(state,.5,stable);
  require(std::isfinite(eq_bound) && eq_bound>0 && eq_bound<1e-6,
          "Fast estimator lost chemical stiffness at equilibrium");
#ifdef REACTIVE_MPI_TEST
  fast_seconds=parallel::maximum(fast_seconds); old_seconds=parallel::maximum(old_seconds);
  bound_seconds=parallel::maximum(bound_seconds);
#endif
  std::cout<<"Cantera chemistry derivatives, nonuniform DG limits, degrees 0/1/2/3 and full mass PASS"
           <<" spectral_seconds="<<fast_seconds<<" original_estimator_seconds="<<old_seconds
           <<" bound_seconds="<<bound_seconds<<" bound_speedup="<<old_seconds/bound_seconds<<'\n';
}
void degree_zero_transport(const Mechanism &mechanism,const Transport &transport) {
  Physics gas(mechanism);
  const State U=gas.conservative(.2,0,1100,mixture());
  const double rho=U[0],length=.008,h=length/8,pi=std::acos(-1.);
  CharacteristicBoundary bc(gas,U,U);
  DGOperator op(gas,bc,0,8,0,length,FluxType::hllc,.05,10,true,&transport,
    ViscousMethod::br2,TransportBoundary::zero_flux,8,2,positivity::Method::aswin);
  Vector state,rhs;
  op.project_initial(state,[&](double) {return U;});
  op.apply_chemistry(state,rhs);
  const auto point_source=gas.chemistry(U);
  for(unsigned j=0;j<op.n_cells();++j) {
    const auto source=op.mean(rhs,j);
    for(unsigned k=0;k<U.size();++k)
      require(std::abs(source[k]-point_source[k])<1e-9*std::max(1.,std::abs(point_source[k])),
              "p=0 chemistry is not the homogeneous point reactor source");
  }
  // An independent discrete Fourier eigenvalue detects a spurious factor
  // eta/2 in the p=0 viscous coefficient (eta=4 would double the decay).
  const double mu=transport.evaluate(U,State(U.size(),0.)).viscosity;
  const double lambda=-4*(4*mu/(3*rho))*std::pow(std::sin(pi/8),2)/(h*h);
  op.project_initial(state,[&](double x) {
    const double center=(std::floor(x/h)+.5)*h;
    return gas.conservative(rho,.01*std::cos(2*pi*center/length),1100,mixture());
  });
  op.apply_diffusion(state,rhs);
  State total(U.size(),0.);
  for(unsigned j=0;j<op.n_cells();++j) {
    const auto source=op.mean(rhs,j),value=op.mean(state,j);
    const double expected=lambda*value[1];
    require(std::abs(source[1]-expected)<1e-8*std::max(1.,std::abs(expected)),
            "p=0 BR2 viscous decay has the wrong physical coefficient");
    for(unsigned k=0;k<U.size();++k) total[k]+=h*source[k];
  }
  for(double value:total)
    require(std::abs(parallel::sum(value))<1e-8,"p=0 BR2 lost periodic conservation");
  // A linear velocity field has zero interior viscous divergence, including
  // the half-cell distance to a prescribed physical boundary.
  const auto right=gas.conservative(rho,.01,1100,mixture());
  CharacteristicBoundary fixed(gas,U,right,BoundaryMode::prescribed);
  DGOperator bounded(gas,fixed,0,8,0,length,FluxType::hllc,.05,10,false,&transport,
    ViscousMethod::br2,TransportBoundary::prescribed,8,2,positivity::Method::aswin);
  bounded.project_initial(state,[&](double x) {
    return gas.conservative(rho,.01*(std::floor(x/h)+.5)*h/length,1100,mixture());
  });
  bounded.apply_diffusion(state,rhs);
  for(unsigned j=0;j<bounded.n_cells();++j)
    require(std::abs(bounded.mean(rhs,j)[1])<1e-8,"p=0 prescribed viscous boundary has the wrong half-cell distance");
  std::cout<<"p=0 reactor source, physical BR2 Fourier decay, conservation and prescribed boundaries PASS\n";
}
}
int main(int argc,char **argv) {
#ifdef REACTIVE_MPI_TEST
  parallel::Session mpi(argc,argv);
#endif
  try {
    require(argc==3,"Expected mechanism and transport paths");
    Mechanism mechanism; mechanism.load(argv[1]); Physics gas(mechanism);
    Transport transport(mechanism,gas); transport.load(argv[2]);
    coefficients(); chemistry_estimators(mechanism); temporal_orders(mechanism); reacting_and_transport(mechanism,transport);
    degree_zero_transport(mechanism,transport);
    std::cout<<"LSERK tests passed\n";
  } catch(const std::exception &e) { std::cerr<<"FAIL: "<<e.what()<<'\n'; return 1; }
}
