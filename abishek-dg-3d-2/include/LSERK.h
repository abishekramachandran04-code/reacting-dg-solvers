#pragma once
#include "DGOperator.h"
#include "TimeMethod.h"
namespace reactive
{
class LSERK
{
public:
  explicit LSERK(const DGOperator &o) : op(o) {}
  void step(DGOperator::Vector &, double time, double dt) const;
  const StepStatistics &last_step_statistics() const { return statistics; }

private:
  const DGOperator &op;
  mutable DGOperator::Vector rhs, scratch, q;
  mutable StepStatistics statistics;
};
} // namespace reactive
