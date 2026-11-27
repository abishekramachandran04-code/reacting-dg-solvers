#include "SSPRK3.h"
#include <algorithm>
#include <chrono>
namespace reactive
{
void SSPRK3::step(DGOperator::Vector &u, double t, double dt) const
{
  const auto start = std::chrono::steady_clock::now();
  statistics = {};
  op.reset_implicit_statistics();
  const auto correct = [&](DGOperator::Vector &state, const char *name, double time, bool with_rhs)
  {
    const DGOperator::CorrectionContext context{name,time,dt,
        with_rhs?&rhs:nullptr,with_rhs && op.gas().has_chemistry()?&scratch:nullptr};
    op.enforce_positivity(state,&context);
  };
  // Exact comparison also handles caller edits, rejected retries and reuse of
  // an integrator for another trajectory. Never trust a pointer/hash alone.
  if (!initial_is_validated || initial.size() != u.size() ||
      !std::equal(u.begin(), u.end(), initial.begin()))
    correct(u,"SSPRK3 input",t,false);
  initial_is_validated = false;
  initial = u;
  const auto residual = [&](const DGOperator::Vector &v, double time)
  {
    op.apply_transport_rhs(v, rhs, time);
    if (op.gas().has_chemistry())
    {
      op.apply_chemistry(v, scratch);
      rhs += scratch;
    }
    ++statistics.rhs_evaluations;
  };
  residual(u, t);
  stage = u;
  stage.add(dt, rhs);
  correct(stage,"SSPRK3 stage 1",t+dt,true);
  residual(stage, t + dt);
  stage.add(dt, rhs);
  stage.sadd(.25, .75, initial);
  correct(stage,"SSPRK3 stage 2",t+.5*dt,true);
  residual(stage, t + .5 * dt);
  stage.add(dt, rhs);
  u = initial;
  u.sadd(1. / 3, 2. / 3, stage);
  correct(u,"SSPRK3 stage 3",t+dt,true);
  initial = u;
  initial_is_validated = true;
  statistics.stages = 3;
  statistics.total_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}
} // namespace reactive
