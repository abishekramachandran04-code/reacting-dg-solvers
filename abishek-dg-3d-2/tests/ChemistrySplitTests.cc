#include "TestSupport.h"
namespace reactive::tests
{
void chemistry(const Mechanism &m)
{
  Physics p(m);
  Boundary b(p);
  const auto Y = mixture(m, true);
  const double pi = std::acos(-1.);
  for (unsigned degree = 0; degree <= 2; ++degree)
  {
    auto s = box();
    DGOperator op(p, b, degree, s);
    DGOperator::Vector known, stage, r;
    op.project_initial(
        known,
        [&](const Point &x)
        {
          return p.conservative(
              .4, {{7, -3, 11}},
              1300 + 5 * std::sin(2 * pi *
                                  (x[0] / s.upper[0] + x[1] / s.upper[1] + x[2] / s.upper[2])),
              Y);
        });
    op.reset_implicit_statistics();
    const double alpha = 1e-8;
    op.solve_chemistry_stage(known, stage, alpha);
    op.apply_chemistry(stage, r, true);
    double err = 0, change = 0;
    bool fixed = true;
    for (unsigned c = 0; c < op.n_cells(); ++c)
      for (unsigned k = 0; k < op.n_components(); ++k)
        for (unsigned a = 0; a < op.basis_size(); ++a)
        {
          const auto i = op.index(c, k, a);
          if (k < 5)
            fixed &= stage[i] == known[i];
          else
          {
            err = std::max(err, std::abs(stage[i] - known[i] - alpha * r[i]));
            change = std::max(change, std::abs(stage[i] - known[i]));
          }
        }
    require(fixed, "Local chemistry solve changed fluid coefficients");
    require(parallel::maximum(err) < 3e-11, "Projected chemistry stage residual");
    require(parallel::maximum(change) > 1e-10, "Chemistry test did not react");
    require(op.implicit_statistics().chemistry_linear_solves > 0,
            "Local Newton-LU did not execute");
    require(op.chemistry_is_collocated(), "Tensor projection coordinate identity");
  }
  Physics inert(m, false);
  DGOperator op(inert, b, 1, box());
  DGOperator::Vector v, stage;
  const auto U = inert.conservative(.4, {{1, 2, 3}}, 1300, Y);
  op.project_initial(v, [&](const Point &) { return U; });
  op.solve_chemistry_stage(v, stage, 1e-3);
  stage -= v;
  require(stage.linfty_norm() == 0, "Inactive chemistry is not identity");
}
} // namespace reactive::tests
