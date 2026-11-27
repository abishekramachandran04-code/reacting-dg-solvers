#include "IMEXARK3.h"
#include <chrono>
namespace reactive
{
void IMEXARK3::step(DGOperator::Vector &u, double t, double dt) const
{
  const auto start = std::chrono::steady_clock::now();
  statistics = {};
  op.enforce_positivity(u);
  stages[0] = u;
  const bool local_chemistry = chemistry_only || !op.has_diffusion();
  if (local_chemistry)
    op.reset_implicit_statistics();
  else
    op.update_implicit_preconditioner(u, dt * ARK3Tableau::implicit_a[1][1], t);
  const auto residuals = [&](unsigned i)
  {
    const double time = t + ARK3Tableau::c[i] * dt;
    if (local_chemistry)
      op.apply_transport_rhs(stages[i], explicit_rhs[i], time);
    else
      op.apply_explicit(stages[i], explicit_rhs[i], time);
    if (local_chemistry)
    {
      op.apply_chemistry(stages[i], implicit_rhs[i]);
    }
    else
      op.apply_implicit(stages[i], implicit_rhs[i], false, time);
    ++statistics.rhs_evaluations;
  };
  residuals(0);
  for (unsigned i = 1; i < 4; ++i)
  {
    known = u;
    for (unsigned j = 0; j < i; ++j)
    {
      known.add(dt * ARK3Tableau::explicit_a[i][j], explicit_rhs[j]);
      known.add(dt * ARK3Tableau::implicit_a[i][j], implicit_rhs[j]);
    }
    op.enforce_positivity(known);
    const double alpha = dt * ARK3Tableau::implicit_a[i][i];
    predictor = known;
    predictor.add(alpha, implicit_rhs[i - 1]);
    if (local_chemistry)
      op.solve_chemistry_stage(known, stages[i], alpha, &predictor);
    else
      op.solve_implicit_stage(known, stages[i], alpha, true, &predictor,
                              t + ARK3Tableau::c[i] * dt);
    op.enforce_positivity(stages[i]);
    residuals(i);
  }
  next = u;
  for (unsigned i = 0; i < 4; ++i)
  {
    next.add(dt * ARK3Tableau::b[i], explicit_rhs[i]);
    next.add(dt * ARK3Tableau::b[i], implicit_rhs[i]);
  }
  op.enforce_positivity(next);
  u = next;
  statistics.stages = 4;
  statistics.implicit = op.implicit_statistics();
  statistics.total_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}
} // namespace reactive
