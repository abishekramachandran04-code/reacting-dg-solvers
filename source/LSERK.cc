#include "LSERK.h"
#include "Limiter.h"
#include <deal.II/base/time_stepping.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace reactive {
LSERKCoefficients::LSERKCoefficients(TimeMethod method) {
  if(method==TimeMethod::lserk2) {
    aswin_2n=true; a={0,-0.5}; b={0.5,1}; c={0,0.5};
  } else {
    if(method!=TimeMethod::lserk3 && method!=TimeMethod::lserk4)
      throw std::runtime_error("LSERK requires lserk2, lserk3 or lserk4");
    dealii::TimeStepping::LowStorageRungeKutta<dealii::Vector<double>> rk(
      method==TimeMethod::lserk3?dealii::TimeStepping::LOW_STORAGE_RK_STAGE3_ORDER3:
                               dealii::TimeStepping::LOW_STORAGE_RK_STAGE5_ORDER4);
    rk.get_coefficients(a,b,c);
  }
}
std::complex<double> LSERKCoefficients::amplification(std::complex<double> z) const {
  std::complex<double> solution=1,stage_value=1,q=0;
  for(unsigned i=0;i<stages();++i) {
    if(aswin_2n) { q=a[i]*q+z*solution; solution+=b[i]*q; }
    else {
      const auto k=z*stage_value;
      if(i+1<stages()) stage_value=solution+a[i]*k;
      solution+=b[i]*k;
    }
  }
  return solution;
}
double LSERKCoefficients::chemical_step_limit(std::complex<double> lambda) const {
  const double rate=std::abs(lambda);
  if(rate==0) return std::numeric_limits<double>::infinity();
  // Positive chemical eigenvalues represent physical growth (e.g. ignition).
  // Bound their resolution rather than treating physical growth as instability.
  if(lambda.real()>0) return 1/rate;
  const auto direction=lambda/rate;
  double low=0,high=1;
  const auto stable=[&](double value) { return std::abs(amplification(value*direction))<=1+2e-14; };
  while(stable(high) && high<128) { low=high; high*=2; }
  for(unsigned i=0;i<60;++i) {
    const double middle=0.5*(low+high);
    if(stable(middle)) low=middle; else high=middle;
  }
  return low/rate;
}
TimeStepLimits LSERK::timestep_limits(const DGOperator::Vector &state,double cfl,
                                     double diffusion_cfl,double chemistry_cfl) const {
  if(!(cfl>0 && std::isfinite(cfl))) throw std::runtime_error("CFL must be positive and finite");
  TimeStepLimits limits;
  limits.advection=cfl*op.min_h()/((2*op.degree()+1)*op.max_wave_speed(state));
  limits.diffusion=op.explicit_diffusion_timestep(state,diffusion_cfl);
  const auto started=std::chrono::steady_clock::now();
  limits.chemistry=op.explicit_chemistry_timestep(state,chemistry_cfl,
    [&](std::complex<double> lambda) { return coefficients.chemical_step_limit(lambda); });
  limits.chemistry_seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
  limits.combined=1/(1/limits.advection+1/limits.diffusion+1/limits.chemistry);
  return limits;
}
void LSERK::step(DGOperator::Vector &solution,double time,double dt) const {
  using Clock=std::chrono::steady_clock;
  if(!(dt>0 && std::isfinite(dt))) throw std::runtime_error("LSERK timestep must be positive and finite");
  const auto started=Clock::now(); statistics={}; op.reset_implicit_statistics();
  double energy_defect=0,energy_register=0;
  const auto limited=[&](DGOperator::Vector &state,double t) {
    const auto start=Clock::now();
    op.enforce_positivity(state); limiter.apply(state,t);
    if(stage_boundary) {
#ifdef REACTIVE_WITH_MPI
      parallel::collective([&] { stage_boundary(state); });
#else
      stage_boundary(state);
#endif
    }
    statistics.limiter_seconds+=std::chrono::duration<double>(Clock::now()-start).count();
  };
  const auto residual=[&](const DGOperator::Vector &state,double t) {
    auto start=Clock::now(); op.apply_explicit(state,rhs,t);
    energy_defect=op.ihme_statistics().energy_defect_rate;
    if(op.has_diffusion()) { op.apply_diffusion(state,scratch); rhs+=scratch; }
    statistics.explicit_seconds+=std::chrono::duration<double>(Clock::now()-start).count();
    start=Clock::now(); op.apply_chemistry(state,scratch); rhs+=scratch;
    statistics.chemistry_seconds+=std::chrono::duration<double>(Clock::now()-start).count();
    ++statistics.rhs_evaluations;
  };
  limited(solution,time);
  if(coefficients.aswin_2n) {
    register_q.reinit(op.n_dofs());
    for(unsigned i=0;i<coefficients.stages();++i) {
      residual(solution,time+coefficients.c[i]*dt);
      energy_register=coefficients.a[i]*energy_register+dt*energy_defect;
      statistics.numerical_energy_change+=coefficients.b[i]*energy_register;
      register_q.sadd(coefficients.a[i],dt,rhs);
      solution.add(coefficients.b[i],register_q);
      limited(solution,time+(i+1<coefficients.stages()?coefficients.c[i+1]:1)*dt);
    }
  } else {
    stage=solution;
    for(unsigned i=0;i<coefficients.stages();++i) {
      residual(stage,time+coefficients.c[i]*dt);
      statistics.numerical_energy_change+=dt*coefficients.b[i]*energy_defect;
      if(i+1<coefficients.stages()) { stage=solution; stage.add(dt*coefficients.a[i],rhs); }
      solution.add(dt*coefficients.b[i],rhs);
      // Partial accumulated solutions can be nonphysical when weights are
      // negative. Correct only actual RHS stage states and the final solution.
      if(i+1<coefficients.stages()) limited(stage,time+coefficients.c[i+1]*dt);
      else limited(solution,time+dt);
    }
  }
  statistics.stages=coefficients.stages();
  statistics.total_seconds=std::chrono::duration<double>(Clock::now()-started).count();
}
}
