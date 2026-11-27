#include "SSPRK3.h"
#include "Limiter.h"
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace reactive {
TimeStepLimits SSPRK3::timestep_limits(const DGOperator::Vector &u,double cfl,
                                     double diffusion_cfl,double chemistry_cfl) const {
  if(!(cfl>0 && std::isfinite(cfl))) throw std::runtime_error("Invalid SSPRK3 CFL");
  TimeStepLimits r;
  r.advection=cfl*op.min_h()/((2*op.degree()+1)*op.max_wave_speed(u));
  r.diffusion=op.explicit_diffusion_timestep(u,diffusion_cfl);
  if(chemistry) {
    const auto tick=std::chrono::steady_clock::now();
    r.chemistry=op.explicit_chemistry_timestep(u,chemistry_cfl,
      [&](std::complex<double> z){return coefficients.chemical_step_limit(z);},estimator,
      std::min(r.advection,r.diffusion));
    r.chemistry_seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-tick).count();
  }
  r.combined=std::min({r.advection,r.diffusion,r.chemistry}); return r;
}
void SSPRK3::step(DGOperator::Vector &u,double time,double dt,bool initial_state_corrected) const {
  using Clock=std::chrono::steady_clock;
  if(!(dt>0 && std::isfinite(dt))) throw std::runtime_error("Invalid SSPRK3 timestep");
  const auto tick=Clock::now(); statistics={};op.reset_implicit_statistics();
  const auto limit=[&](DGOperator::Vector &v,double t) {
    const auto begin=Clock::now();op.enforce_positivity(v);limiter.apply(v,t);
    if(stage_boundary) parallel::collective([&]{stage_boundary(v);});
    statistics.limiter_seconds+=std::chrono::duration<double>(Clock::now()-begin).count();
  };
  const auto residual=[&](const DGOperator::Vector &v,double t,double weight) {
    auto begin=Clock::now();op.apply_explicit(v,rhs,t);
    statistics.numerical_energy_change+=dt*weight*op.ihme_statistics().energy_defect_rate;
    if(op.has_diffusion()){op.apply_diffusion(v,scratch);rhs+=scratch;}
    statistics.explicit_seconds+=std::chrono::duration<double>(Clock::now()-begin).count();
    if(chemistry && op.gas().has_chemistry()) {
      begin=Clock::now();op.apply_chemistry(v,scratch);rhs+=scratch;
      statistics.chemistry_seconds+=std::chrono::duration<double>(Clock::now()-begin).count();
    }
    ++statistics.rhs_evaluations;
  };
  if(!initial_state_corrected)limit(u,time);
  initial=u;
  residual(u,time,1.0/6);stage=u;stage.add(dt,rhs);limit(stage,time+dt);
  residual(stage,time+dt,1.0/6);stage.add(dt,rhs);stage.sadd(.25,.75,initial);limit(stage,time+.5*dt);
  residual(stage,time+.5*dt,2.0/3);stage.add(dt,rhs);
  u=initial;u.sadd(1.0/3,2.0/3,stage);limit(u,time+dt);
  statistics.stages=3;
  statistics.total_seconds=std::chrono::duration<double>(Clock::now()-tick).count();
}
}
