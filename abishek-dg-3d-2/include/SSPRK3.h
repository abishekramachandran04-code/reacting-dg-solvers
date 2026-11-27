#pragma once
#include "DGOperator.h"
#include "TimeMethod.h"
namespace reactive
{
class SSPRK3
{
public:
  explicit SSPRK3(const DGOperator &o) : op(o) {}
  void step(DGOperator::Vector &, double time, double dt) const;
  const StepStatistics &last_step_statistics() const { return statistics; }

private:
  const DGOperator &op;
  mutable DGOperator::Vector initial, stage, rhs, scratch;
  mutable StepStatistics statistics;
  mutable bool initial_is_validated = false;
};
} // namespace reactive
