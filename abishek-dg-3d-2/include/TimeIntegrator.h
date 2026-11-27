#pragma once
#include "LSERK.h"
#include "SSPRK3.h"
#include "IMEXARK3.h"
namespace reactive
{
class TimeIntegrator
{
public:
  TimeIntegrator(const DGOperator &o, TimeMethod m)
      : op(o), method(m), lserk(o), ssp(o), imex(o, m == TimeMethod::imex_c)
  {
  }
  TimeStepLimits timestep_limits(const DGOperator::Vector &, double cfl = .15,
                                 double diffusion_cfl = .5, double chemistry_cfl = .5) const;
  void step(DGOperator::Vector &, double time, double dt) const;
  const StepStatistics &last_step_statistics() const { return statistics; }

private:
  const DGOperator &op;
  TimeMethod method;
  LSERK lserk;
  SSPRK3 ssp;
  IMEXARK3 imex;
  mutable StepStatistics statistics;
};
} // namespace reactive
