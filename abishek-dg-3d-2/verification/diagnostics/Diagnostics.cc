#include "Diagnostics.h"
#include <algorithm>
#include <cmath>
namespace reactive::diagnostics
{
Balance periodic_balance(const DGOperator &op, const DGOperator::Vector &u, double time)
{
  DGOperator::Vector rhs, scratch;
  op.apply_explicit(u, rhs, time);
  if (op.has_diffusion())
  {
    op.apply_diffusion(u, scratch, false, time);
    rhs += scratch;
  }
  Balance b;
  b.rate = op.integral(rhs);
  const double scale = std::max(1., rhs.linfty_norm() * op.global_n_cells() * op.grid().volume());
  for (double x : b.rate)
    b.max_scaled_rate = std::max(b.max_scaled_rate, std::abs(x) / scale);
  return b;
}
} // namespace reactive::diagnostics
