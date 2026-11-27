#pragma once
#include "LSERK.h"
namespace reactive {
class TimeIntegrator {
public:
  TimeIntegrator(const DGOperator &op,const Limiter &limiter,
                 TimeMethod method=TimeMethod::imex,ImplicitSplit split=ImplicitSplit::chemistry)
    : method(method),imex(op,limiter,split),explicit_rk(op,limiter,
        method==TimeMethod::imex?TimeMethod::lserk2:method) {}
  TimeStepLimits timestep_limits(const DGOperator::Vector &state,double cfl,
                                 double diffusion_cfl=0.5,double chemistry_cfl=0.5) const {
    return method==TimeMethod::imex?imex.timestep_limits(state,cfl,diffusion_cfl):
      explicit_rk.timestep_limits(state,cfl,diffusion_cfl,chemistry_cfl);
  }
  void step(DGOperator::Vector &state,double time,double dt) const {
    if(method==TimeMethod::imex) imex.step(state,time,dt);
    else explicit_rk.step(state,time,dt);
  }
  void set_stage_boundary(std::function<void(DGOperator::Vector &)> prescription) {
    imex.set_stage_boundary(prescription); explicit_rk.set_stage_boundary(std::move(prescription));
  }
  const ARKStepStatistics &last_step_statistics() const {
    return method==TimeMethod::imex?imex.last_step_statistics():explicit_rk.last_step_statistics();
  }
private:
  TimeMethod method;
  IMEXARK3 imex;
  LSERK explicit_rk;
};
}
