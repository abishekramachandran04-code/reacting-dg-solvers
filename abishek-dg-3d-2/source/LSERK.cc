#include "LSERK.h"
#include <chrono>
namespace reactive
{
void LSERK::step(DGOperator::Vector &u, double time, double dt) const
{
  const auto start = std::chrono::steady_clock::now();
  statistics = {};
  op.reset_implicit_statistics();
  op.enforce_positivity(u);
  constexpr double a[2] = {0, -.5}, b[2] = {.5, 1}, c[2] = {0, .5};
  q.reinit(op.n_dofs());
  for (unsigned i = 0; i < 2; ++i)
  {
    op.apply_transport_rhs(u, rhs, time + c[i] * dt);
    if (op.gas().has_chemistry())
    {
      op.apply_chemistry(u, scratch);
      rhs += scratch;
    }
    q.sadd(a[i], dt, rhs);
    u.add(b[i], q);
    op.enforce_positivity(u);
    ++statistics.rhs_evaluations;
  }
  statistics.stages = 2;
  statistics.total_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}
} // namespace reactive
