#pragma once
#include "DGOperator.h"

namespace reactive
{
struct LimiterStatistics {unsigned long long troubled_cells=0,backtracks=0;};
// Compact degree-generic characteristic subcell WENO. Only adjacent cells are read.
class Limiter
{
public:
  Limiter(const DGOperator &op,bool enabled,double jump_threshold,
          LimiterMethod method=LimiterMethod::compact_subcell)
    : op(op),enabled(enabled),jump_threshold(jump_threshold),method(method) {}
  void apply(DGOperator::Vector &solution,double time) const;
  bool is_enabled() const {return enabled;}
  const LimiterStatistics &statistics() const {return statistics_;}
private:
  const DGOperator &op;
  bool enabled;
  double jump_threshold;
  LimiterMethod method;
  mutable LimiterStatistics statistics_;
  void apply_ihme(DGOperator::Vector &solution,double time) const;
  bool troubled(const DGOperator::Vector &solution,unsigned int cell,
                double time) const;
};
} // namespace reactive
