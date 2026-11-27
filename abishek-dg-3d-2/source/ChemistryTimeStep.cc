#include "DGOperator.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace reactive
{
struct ChemistryEstimateWorkspace
{
  std::vector<State> previous, J;
  std::vector<bool> valid;
  State w, next, values, rates, point_bound;
  ChemistryEstimateWorkspace(unsigned ns, unsigned nb, unsigned nq)
      : previous(nq), J(nq), valid(nq, false), w(ns * nb), next(ns * nb), values(ns * nq),
        rates(ns * nq), point_bound(nq)
  {
  }
};
double DGOperator::explicit_chemistry_timestep(const Vector &v, double safety,
                                               double required) const
{
  if (!(safety > 0 && safety <= 1) || !(required > 0))
    throw std::runtime_error("Invalid chemistry timestep settings");
  chemistry_stats = {};
  if (!physics.has_chemistry())
    return std::numeric_limits<double>::infinity();
  const unsigned ns = nc - 5, nq = matrices.chemistry.size(), n = ns * nb;
  if (!chemistry_workspace)
    chemistry_workspace = std::make_shared<ChemistryEstimateWorkspace>(ns, nb, nq);
  auto &r = *chemistry_workspace;
  std::fill(r.valid.begin(), r.valid.end(), false);
  chemistry_stats.point_coordinates = chemistry_is_collocated();
  double dt = std::numeric_limits<double>::infinity();
  const auto bound = [&](unsigned size, const std::function<void()> &multiply)
  {
    std::fill(r.w.begin(), r.w.begin() + size, 1);
    double best = std::numeric_limits<double>::infinity(), shift = 0;
    for (unsigned iteration = 0; iteration < 6; ++iteration)
    {
      ++chemistry_stats.bound_iterations;
      multiply();
      double candidate = 0;
      for (unsigned i = 0; i < size; ++i)
        candidate = std::max(candidate, r.next[i] / r.w[i]);
      if (!std::isfinite(candidate))
        throw std::runtime_error("Nonfinite chemistry bound");
      best = std::min(best, candidate);
      if (best == 0 || (std::isfinite(required) && best * (1 + 1e-10) * required <= safety))
        break;
      if (iteration == 0)
        shift = best;
      double scale = 0;
      for (unsigned i = 0; i < size; ++i)
      {
        r.next[i] += shift * r.w[i];
        scale = std::max(scale, r.next[i]);
      }
      for (unsigned i = 0; i < size; ++i)
        r.w[i] = std::max(r.next[i] / scale, 1e-100);
    }
    return best * (1 + 1e-10);
  };
  parallel::collective(
      [&]
      {
        State U;
        for (unsigned c = 0; c < n_cells(); ++c)
        {
          for (unsigned q = 0; q < nq; ++q)
          {
            evaluate(v, c, matrices.chemistry[q], U);
            if (r.valid[q] && U == r.previous[q])
            {
              ++chemistry_stats.exact_cache_hits;
              continue;
            }
            ++chemistry_stats.jacobian_evaluations;
            r.J[q] = physics.chemistry_jacobian(U);
            r.previous[q] = U;
            r.valid[q] = true;
            if (chemistry_is_collocated())
              r.point_bound[q] = bound(ns,
                                       [&]
                                       {
                                         for (unsigned k = 0; k < ns; ++k)
                                         {
                                           r.next[k] = 0;
                                           for (unsigned l = 0; l < ns; ++l)
                                             r.next[k] += std::abs(r.J[q][k * ns + l]) * r.w[l];
                                         }
                                       });
          }
          if (chemistry_is_collocated())
          {
            for (double b : r.point_bound)
              if (b > 0)
                dt = std::min(dt, safety / b);
          }
          else
          {
            const double b = bound(
                n,
                [&]
                {
                  std::fill(r.values.begin(), r.values.end(), 0);
                  std::fill(r.rates.begin(), r.rates.end(), 0);
                  std::fill(r.next.begin(), r.next.end(), 0);
                  for (unsigned q = 0; q < nq; ++q)
                  {
                    for (unsigned l = 0; l < ns; ++l)
                      for (unsigned a = 0; a < nb; ++a)
                        r.values[q * ns + l] +=
                            std::abs(matrices.chemistry[q].values[a]) * r.w[l * nb + a];
                    for (unsigned k = 0; k < ns; ++k)
                      for (unsigned l = 0; l < ns; ++l)
                        r.rates[q * ns + k] += std::abs(r.J[q][k * ns + l]) * r.values[q * ns + l];
                    for (unsigned k = 0; k < ns; ++k)
                      for (unsigned a = 0; a < nb; ++a)
                        r.next[k * nb + a] +=
                            std::abs(matrices.chemistry_projection(a, q)) * r.rates[q * ns + k];
                  }
                });
            if (b > 0)
              dt = std::min(dt, safety / b);
          }
        }
      });
  return parallel::minimum(dt);
}
} // namespace reactive
