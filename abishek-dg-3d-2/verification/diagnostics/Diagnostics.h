#pragma once
#include "DGOperator.h"
namespace reactive::diagnostics
{
struct Balance
{
  State rate;
  double max_scaled_rate = 0;
};
Balance periodic_balance(const DGOperator &, const DGOperator::Vector &, double time);
} // namespace reactive::diagnostics
