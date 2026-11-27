#include "TimeIntegrator.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace reactive
{
TimeStepLimits TimeIntegrator::timestep_limits(const DGOperator::Vector &u, double cfl,
                                               double diffusion_cfl, double chemistry_cfl) const
{
  TimeStepLimits r;
  const auto transport =
      op.explicit_transport_timesteps(u, cfl, diffusion_cfl, method != TimeMethod::imex_cd);
  r.advection = transport.first;
  r.diffusion = transport.second;
  if (method == TimeMethod::lserk2 || method == TimeMethod::ssprk3)
    r.chemistry =
        op.explicit_chemistry_timestep(u, chemistry_cfl, std::min(r.advection, r.diffusion));
  // Explicit advection and diffusion contribute together to the RK spectrum.
  // Add their inverse-step bounds rather than assuming their separate maxima
  // can both be used simultaneously.
  r.combined = std::min(r.chemistry, 1. / (1. / r.advection + 1. / r.diffusion));
  return r;
}
void TimeIntegrator::step(DGOperator::Vector &u, double t, double dt) const
{
  if (!(dt > 0 && std::isfinite(dt)) || !std::isfinite(t))
    throw std::runtime_error("Invalid time/timestep");
  switch (method)
  {
  case TimeMethod::lserk2:
    lserk.step(u, t, dt);
    statistics = lserk.last_step_statistics();
    break;
  case TimeMethod::ssprk3:
    ssp.step(u, t, dt);
    statistics = ssp.last_step_statistics();
    break;
  case TimeMethod::imex_c:
  case TimeMethod::imex_cd:
    imex.step(u, t, dt);
    statistics = imex.last_step_statistics();
    break;
  }
}
} // namespace reactive
