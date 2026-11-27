#include "TestSupport.h"
#include <deal.II/lac/lapack_full_matrix.h>
namespace reactive::tests
{
void implicit(const Mechanism &m)
{
  Physics p(m, false);
  Transport tr(m, p);
  Boundary b(p);
  auto s = box();
  const auto Y = mixture(m, true);
  DGOperator op(p, b, 0, s, &tr);
  DGOperator::Vector known, answer, source;
  op.project_initial(known,
                     [&](const Point &x)
                     {
                       return p.conservative(.4,
                                             {{7 + x[0] * 300, 4 + x[1] * 200, -2 + x[2] * 400}},
                                             1300 + 100 * x[0] / s.upper[0], Y);
                     });
  const double alpha = 2e-7;
  op.solve_implicit_stage(known, answer, alpha);
  op.apply_implicit(answer, source, true);
  double error = 0;
  for (unsigned i = 0; i < answer.size(); ++i)
    error = std::max(error, std::abs(answer[i] - known[i] - alpha * source[i]) /
                                std::max(1., std::abs(known[i])));
  require(parallel::maximum(error) < 3e-9, "Coupled Newton-GMRES residual");
  const auto stats = op.implicit_statistics();
  require(stats.gmres_iterations > 0 && stats.jacobian_products > 0,
          "Newton-Krylov/Jv path was not used");
  require(stats.preconditioner_builds == 1 && stats.preconditioner_applications > 0,
          "Cell-block preconditioner was not used");
  // Independent dense finite-difference Newton oracle, assembled globally only
  // in this tiny test. Production continues to use Newton-GMRES directional Jv.
  const auto global_known = parallel::all_gather(State(known.begin(), known.end()));
  const unsigned n = global_known.size();
  State scale(n);
  for (unsigned i = 0; i < n; ++i)
    scale[i] = std::max(1., std::abs(global_known[i]));
  const unsigned first = op.first_global_cell() * op.n_components() * op.basis_size();
  auto oracle = known;
  const auto residual = [&](const DGOperator::Vector &u)
  {
    DGOperator::Vector f;
    op.apply_implicit(u, f, true);
    State local(u.size());
    for (unsigned i = 0; i < u.size(); ++i)
      local[i] = (u[i] - known[i] - alpha * f[i]) / scale[first + i];
    return parallel::all_gather(local);
  };
  auto r = residual(oracle);
  double norm = 0;
  for (unsigned iteration = 0; iteration < 8; ++iteration)
  {
    norm = 0;
    for (double x : r)
      norm = std::max(norm, std::abs(x));
    if (norm < 2e-11)
      break;
    dealii::LAPACKFullMatrix<double> J(n, n);
    const double epsilon = 1e-6;
    for (unsigned col = 0; col < n; ++col)
    {
      auto probe = oracle;
      if (col >= first && col < first + oracle.size())
        probe[col - first] += epsilon * scale[col];
      const auto rp = residual(probe);
      for (unsigned row = 0; row < n; ++row)
        J(row, col) = (rp[row] - r[row]) / epsilon;
    }
    dealii::Vector<double> update(n);
    for (unsigned i = 0; i < n; ++i)
      update[i] = -r[i];
    J.compute_lu_factorization();
    J.solve(update);
    bool accepted = false;
    for (double damping = 1; damping >= 1. / 128; damping *= .5)
    {
      auto trial = oracle;
      for (unsigned i = 0; i < trial.size(); ++i)
        trial[i] += damping * scale[first + i] * update[first + i];
      auto rt = residual(trial);
      double nt = 0;
      for (double x : rt)
        nt = std::max(nt, std::abs(x));
      if (nt < norm)
      {
        oracle = trial;
        r = std::move(rt);
        accepted = true;
        break;
      }
    }
    require(accepted, "Independent dense Newton line search");
  }
  norm = 0;
  for (double x : r)
    norm = std::max(norm, std::abs(x));
  require(norm < 3e-10, "Independent dense oracle convergence");
  error = 0;
  for (unsigned i = 0; i < answer.size(); ++i)
    error = std::max(error, std::abs(answer[i] - oracle[i]) / scale[first + i]);
  require(parallel::maximum(error) < 1e-8, "Newton-GMRES disagrees with dense Newton oracle");
}
} // namespace reactive::tests
