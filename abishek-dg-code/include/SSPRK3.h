#pragma once
#include "LSERK.h"

namespace reactive {
// Shu--Osher SSPRK(3,3), with an optional fluid-only residual for Strang.
class SSPRK3 {
public:
  SSPRK3(const DGOperator &op,const Limiter &limiter,bool chemistry=true,
         ChemistryEstimator estimator=ChemistryEstimator::cantera_bound)
    : op(op),limiter(limiter),chemistry(chemistry),estimator(estimator),
      coefficients(TimeMethod::ssprk3) {}
  TimeStepLimits timestep_limits(const DGOperator::Vector &,double,double=.5,double=.5) const;
  void step(DGOperator::Vector &,double time,double dt,bool initial_state_corrected=false) const;
  void set_stage_boundary(std::function<void(DGOperator::Vector &)> f) {stage_boundary=std::move(f);}
  const ARKStepStatistics &last_step_statistics() const {return statistics;}
private:
  const DGOperator &op;
  const Limiter &limiter;
  bool chemistry;
  ChemistryEstimator estimator;
  LSERKCoefficients coefficients;
  mutable DGOperator::Vector initial,stage,rhs,scratch;
  mutable ARKStepStatistics statistics;
  std::function<void(DGOperator::Vector &)> stage_boundary;
};
}
