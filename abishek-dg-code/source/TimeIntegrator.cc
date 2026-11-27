#include "TimeIntegrator.h"
#include "Limiter.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace reactive {
TimeIntegrator::TimeIntegrator(const DGOperator &op,const Limiter &limiter,
    TimeMethod method,ImplicitSplit split,ChemistryEstimator estimator,
    ChemistryIntegrationSettings settings)
  : op(op),limiter(limiter),method(method),
    imex(op,limiter,is_strang(method)?ImplicitSplit::diffusion:split),
    explicit_rk(op,limiter,(method==TimeMethod::lserk3 || method==TimeMethod::lserk4)?method:TimeMethod::lserk2,estimator),
    ssp(op,limiter,!is_strang(method),estimator),chemistry(op,settings,estimator) {}

TimeStepLimits TimeIntegrator::timestep_limits(const DGOperator::Vector &u,double cfl,
                                               double diffusion_cfl,double chemistry_cfl) const {
  if(!(chemistry_cfl>0 && chemistry_cfl<=1)) throw std::runtime_error("Invalid chemistry CFL");
  chemistry_safety=chemistry_cfl;
  if(method==TimeMethod::imex || strang_implicit_diffusion(method))
    return imex.timestep_limits(u,cfl,diffusion_cfl);
  if(method==TimeMethod::ssprk3 || is_strang(method))
    return ssp.timestep_limits(u,cfl,diffusion_cfl,chemistry_cfl);
  return explicit_rk.timestep_limits(u,cfl,diffusion_cfl,chemistry_cfl);
}
void TimeIntegrator::set_stage_boundary(std::function<void(DGOperator::Vector &)> f) {
  stage_boundary=f;imex.set_stage_boundary(f);ssp.set_stage_boundary(f);explicit_rk.set_stage_boundary(std::move(f));
}
void TimeIntegrator::step(DGOperator::Vector &u,double time,double dt) const {
  if(!(dt>0 && std::isfinite(dt))) throw std::runtime_error("Invalid timestep");
  if(!is_strang(method)) {
    if(method==TimeMethod::imex){imex.step(u,time,dt);statistics=imex.last_step_statistics();}
    else if(method==TimeMethod::ssprk3){ssp.step(u,time,dt);statistics=ssp.last_step_statistics();}
    else {explicit_rk.step(u,time,dt);statistics=explicit_rk.last_step_statistics();}
    return;
  }
  const auto start=std::chrono::steady_clock::now();statistics={};
  const bool skip_repeated_checks=!limiter.is_enabled() && !stage_boundary;
  const auto limit=[&](double t,bool already_corrected=false) {
    if(already_corrected && skip_repeated_checks)return;
    const auto tick=std::chrono::steady_clock::now();
    op.enforce_positivity(u);limiter.apply(u,t);
    if(stage_boundary)parallel::collective([&]{stage_boundary(u);});
    statistics.limiter_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-tick).count();
  };
  const auto source=[&] {
    chemistry.step(u,.5*dt,strang_bdf(method),chemistry_safety);
    const auto &s=chemistry.last_step_statistics();
    statistics.chemistry_seconds+=s.chemistry_seconds;
    statistics.chemistry_estimator_seconds+=s.chemistry_estimator_seconds;
    statistics.chemistry_substeps+=s.chemistry_substeps;
    statistics.bdf_steps+=s.bdf_steps;statistics.bdf_rhs_evaluations+=s.bdf_rhs_evaluations;
    statistics.bdf_systems+=s.bdf_systems;statistics.rhs_evaluations+=s.rhs_evaluations;
    statistics.chemistry_cache_hits+=s.chemistry_cache_hits;
    statistics.bdf_restarts+=s.bdf_restarts;
    statistics.bdf_continuations+=s.bdf_continuations;
    statistics.bdf_last_order=std::max(statistics.bdf_last_order,s.bdf_last_order);
    statistics.bdf_step_statistics=s.bdf_step_statistics;
  };
  try {
    limit(time);source();limit(time,!strang_bdf(method));
    // Autonomous chemistry does not shift fluid boundary/forcing stage clocks.
    ARKStepStatistics fluid;
    if(strang_implicit_diffusion(method)){imex.step(u,time,dt,skip_repeated_checks);fluid=imex.last_step_statistics();}
    else {ssp.step(u,time,dt,skip_repeated_checks);fluid=ssp.last_step_statistics();}
    statistics.implicit=fluid.implicit;statistics.explicit_seconds=fluid.explicit_seconds;
    statistics.implicit_residual_seconds=fluid.implicit_residual_seconds;
    statistics.limiter_seconds+=fluid.limiter_seconds;statistics.stages=fluid.stages;
    statistics.rhs_evaluations+=fluid.rhs_evaluations;
    statistics.numerical_energy_change=fluid.numerical_energy_change;
    source();limit(time+dt,!strang_bdf(method));
  } catch(...) {
    chemistry.invalidate_history();
    throw;
  }
  statistics.total_seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
}
}
