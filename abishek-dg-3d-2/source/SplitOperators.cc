#include "DGOperator.h"
#include "ChemistryStage.h"
#include <algorithm>
#include <chrono>

namespace reactive
{
void DGOperator::solve_chemistry_stage(const Vector &known, Vector &stage, double alpha,
                                       const Vector *guess) const
{
  const auto start = std::chrono::steady_clock::now();
  unsigned max_iterations = 0;
  parallel::collective(
      [&]
      {
        stage = known;
        if (alpha == 0 || !physics.has_chemistry())
          return;
        const auto &basis = matrices.chemistry_shapes;
        const auto &P = matrices.chemistry_projection;
        if (!chemistry_registers)
          chemistry_registers = std::make_shared<ChemistryStageRegisters>(
              nc, nb, basis.size(), chemistry_is_collocated());
        auto &r = *chemistry_registers;
        std::fill(r.cached.begin(), r.cached.end(), false);
        for (unsigned c = 0; c < n_cells(); ++c)
        {
          auto &nodes = r.nodes;
          for (unsigned a = 0; a < nb; ++a)
            for (unsigned k = 0; k < nc; ++k)
            {
              nodes[a][k] = known[index(c, k, a)];
              if (guess)
                r.guess_nodes[a][k] = (*guess)[index(c, k, a)];
            }
          unsigned evaluations = 0, iterations = 0;
          if (chemistry_is_collocated())
          {
            for (unsigned q = 0; q < basis.size(); ++q)
            {
              auto &point = r.point;
              std::fill(point.begin(), point.end(), 0);
              std::fill(r.point_guess[0].begin(), r.point_guess[0].end(), 0);
              for (unsigned a = 0; a < nb; ++a)
                for (unsigned k = 0; k < nc; ++k)
                {
                  point[k] += basis[q][a] * nodes[a][k];
                  if (guess)
                    r.point_guess[0][k] += basis[q][a] * r.guess_nodes[a][k];
                }
              const bool hit = r.cached[q] && point == r.cached_known[q] &&
                               (!guess || r.point_guess[0] == r.cached_guess[q]);
              if (hit)
                r.single[0] = r.cached_answer[q];
              else
              {
                r.single[0] = point;
                const unsigned used =
                    r.solver.solve(physics, r.single, r.identity_basis, r.identity, alpha,
                                   evaluations, guess ? &r.point_guess : nullptr);
                iterations = std::max(iterations, used);
                implicit_stats.chemistry_linear_solves += used;
                r.cached[q] = true;
                r.cached_known[q] = point;
                r.cached_answer[q] = r.single[0];
                if (guess)
                  r.cached_guess[q] = r.point_guess[0];
              }
              for (unsigned k = 5; k < nc; ++k)
                r.changes[q][k] = r.single[0][k] - point[k];
            }
            for (unsigned a = 0; a < nb; ++a)
              for (unsigned k = 5; k < nc; ++k)
                for (unsigned q = 0; q < basis.size(); ++q)
                  nodes[a][k] += P(a, q) * r.changes[q][k];
          }
          else
          {
            iterations = r.solver.solve(physics, nodes, basis, P, alpha, evaluations,
                                        guess ? &r.guess_nodes : nullptr);
            implicit_stats.chemistry_linear_solves += iterations;
          }
          max_iterations = std::max(max_iterations, iterations);
          ++implicit_stats.chemistry_cells;
          implicit_stats.residual_evaluations += evaluations;
          for (unsigned a = 0; a < nb; ++a)
            for (unsigned k = 5; k < nc; ++k)
              stage[index(c, k, a)] = nodes[a][k];
        }
      });
  implicit_stats.newton_iterations += parallel::maximum(max_iterations);
  implicit_stats.solve_seconds +=
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}
} // namespace reactive
