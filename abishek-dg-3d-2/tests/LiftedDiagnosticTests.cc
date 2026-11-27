#include "TestSupport.h"
#include "TaylorGreenDiagnostics.h"
#include "VelocityLifting.h"
#include <deal.II/base/quadrature_lib.h>

namespace reactive::tests
{
void lifted_diagnostics(const Mechanism &m)
{
  Physics gas(m, false);
  const auto Y = mixture(m, true);
  gas.use_constant_properties(1300, 2., Y);
  Transport transport(m, gas);
  Boundary boundary(gas);
  MeshSettings settings;
  settings.cells = {{4, 2, 2}};
  settings.upper = Point(1, 1, 1);
  const double cell_values[] = {0., 1., 3., 0.};
  for (bool gauss : {false, true})
    for (unsigned degree = 0; degree <= 3; ++degree)
    {
      DGOperator op(gas, boundary, degree, settings, &transport, 2., FluxType::lf,
                    ViscousGradient::conservative_chain_rule, gauss ? degree + 3 : 0);
      const unsigned nb = op.basis_size();
      DGOperator::Vector field(op.n_dofs());
      const auto fill = [&](const std::function<double(unsigned, const Point &)> &velocity)
      {
        for (unsigned c = 0; c < op.n_cells(); ++c)
          for (unsigned a = 0; a < nb; ++a)
          {
            const auto point = op.grid().point(op.first_global_cell() + c, op.element().support_points()[a]);
            const auto U = gas.conservative(2., {{0., velocity(c, point), 0.}}, 1300, Y);
            for (unsigned k = 0; k < U.size(); ++k) field[op.index(c, k, a)] = U[k];
          }
      };
      fill([&](unsigned c, const Point &) { return cell_values[(op.first_global_cell() + c) % 4]; });
      const auto lift = periodic_velocity_gradient_lifting(op, field);
      // Independent full-mass moment check against analytic central face traces,
      // integrated with a different exact quadrature than the production lift.
      dealii::QGauss<2> q(degree + 2);
      State left_integral(nb), right_integral(nb);
      for (unsigned point = 0; point < q.size(); ++point)
      {
        const auto L = op.element().evaluate(Point(0, q.point(point)[0], q.point(point)[1]));
        const auto R = op.element().evaluate(Point(1, q.point(point)[0], q.point(point)[1]));
        for (unsigned a = 0; a < nb; ++a)
        {
          left_integral[a] += q.weight(point) * L.values[a];
          right_integral[a] += q.weight(point) * R.values[a];
        }
      }
      double moment_error = 0, other_error = 0;
      for (unsigned c = 0; c < op.n_cells(); ++c)
      {
        const unsigned ix = (op.first_global_cell() + c) % 4;
        const double left_delta = .5 * (cell_values[(ix + 3) % 4] - cell_values[ix]);
        const double right_delta = .5 * (cell_values[(ix + 1) % 4] - cell_values[ix]);
        for (unsigned a = 0; a < nb; ++a)
        {
          double actual = 0;
          for (unsigned b = 0; b < nb; ++b)
            actual += op.grid().volume() * op.element().mass(a, b) * lift[(c * 9 + 1) * nb + b];
          const double expected = op.grid().face_area(0) *
              (right_delta * right_integral[a] - left_delta * left_integral[a]);
          moment_error = std::max(moment_error, std::abs(actual - expected));
          for (unsigned k = 0; k < 9; ++k)
            if (k != 1) other_error = std::max(other_error, std::abs(lift[(c * 9 + k) * nb + a]));
        }
      }
      require(parallel::maximum(moment_error) < 3e-12, "Velocity lifting full-mass weak moments");
      require(parallel::maximum(other_error) < 3e-12, "Velocity lifting spurious transverse components");
      DGOperator::Vector rhs_before, rhs_after;
      op.apply_transport_rhs(field, rhs_before);
      const auto stats = taylor_green_statistics(op, m, field);
      op.apply_transport_rhs(field, rhs_after);
      double residual_error = 0;
      for (unsigned i = 0; i < rhs_before.size(); ++i)
        residual_error = std::max(residual_error, std::abs(rhs_before[i] - rhs_after[i]));
      require(parallel::maximum(residual_error) == 0., "Diagnostics changed the transport RHS or MPI face buffers");
      close(stats.enstrophy, 0, 1e-13, "Piecewise-constant raw vorticity");
      require(stats.enstrophy_lifted > 0, "Jump-only reconstructed enstrophy missing");
      close(stats.enstrophy_lifted, stats.enstrophy_lifting_self, 2e-12, "Jump-only enstrophy self term");
      close(stats.enstrophy_lifted_density_weighted, 2 * stats.enstrophy_lifted, 2e-12,
            "Density-weighted reconstructed enstrophy");
      if (degree == 0) close(stats.enstrophy_lifted, 10., 2e-12, "Independent Q0 central-gradient enstrophy");

      if (degree > 0)
      {
        fill([](unsigned, const Point &x) { return x[0] * (1 - x[0]); });
        const auto continuous = taylor_green_statistics(op, m, field);
        close(continuous.enstrophy_lifting_self, 0., 2e-23, "Continuous velocity acquired an interface correction");
        close(continuous.enstrophy_lifted, continuous.enstrophy, 2e-12, "Zero-jump reconstruction changed enstrophy");
        if (degree >= 2) close(continuous.enstrophy_lifted, 1. / 6, 2e-12, "Analytic periodic polynomial enstrophy");
      }
      if (degree == 1)
      {
        fill([&](unsigned c, const Point &x)
             { return (x[0] - op.grid().lower(op.first_global_cell() + c)[0]) / op.grid().spacing()[0] - .5; });
        const auto saw = taylor_green_statistics(op, m, field);
        close(saw.enstrophy, 8., 2e-12, "Sawtooth raw enstrophy");
        require(saw.enstrophy_lifted < 1e-20, "Central lifting did not cancel Q1 sawtooth gradient");
        require(saw.enstrophy_lifting_cross < 0, "Signed lifting cross term was lost");
        close(saw.enstrophy_lifted, saw.enstrophy + saw.enstrophy_lifting_self + saw.enstrophy_lifting_cross,
              3e-12, "Enstrophy lifting decomposition identity");
      }
    }
}
} // namespace reactive::tests
