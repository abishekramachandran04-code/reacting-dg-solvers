#include "TestSupport.h"
namespace reactive::tests
{
void gradient_options(const Mechanism &m)
{
  const auto Y = mixture(m, true);
  Physics constant(m, false);
  constant.use_constant_properties(350, 1., Y);
  Transport fixed(m, constant);
  Boundary boundary(constant);
  MeshSettings settings;
  settings.cells = {{1, 2, 2}};
  settings.upper = Point(1, 1, 1);
  settings.periodic = {{false, true, true}};
  for (auto &face : boundary.faces)
    face.viscous = TransportBoundary::extrapolate;
  const double mu = constant.properties().viscosity;
  // Independent manufactured example: rho=1+x, momentum=1. Primitive nodal
  // interpolation gives u=1-x/2, while the conservative chain gives u_x=-1/rho^2.
  for (auto method : {ViscousGradient::conservative_chain_rule, ViscousGradient::nodal_primitive})
  {
    DGOperator op(constant, boundary, 1, settings, &fixed, 2, FluxType::lf, method);
    DGOperator::Vector state, rhs;
    op.project_initial(state,
                       [&](const Point &x)
                       {
                         const double rho = 1 + x[0];
                         auto u = constant.conservative(rho, {{1 / rho, 0, 0}}, 350, Y);
                         u[1] = 1;
                         return u;
                       });
    op.apply_diffusion(state, rhs);
    for (unsigned c = 0; c < op.n_cells(); ++c)
      for (unsigned a = 0; a < op.basis_size(); ++a)
      {
        const double expected = method == ViscousGradient::nodal_primitive ? 0. : mu;
        close(rhs[op.index(c, 1, a)], expected, 2e-10, "Selected velocity-gradient discretization");
        if (method == ViscousGradient::nodal_primitive)
          close(rhs[op.index(c, 4, a)], mu / 3, 2e-10, "Primitive gradient stress-work divergence");
      }
  }
  Physics inert(m, false), reacting(m, true);
  Transport ti(m, inert), tr(m, reacting);
  Boundary bi(inert), br(reacting);
  auto mesh = box();
  mesh.cells = {{2, 1, 2}};
  const double pi = std::acos(-1.);
  for (auto method : {ViscousGradient::conservative_chain_rule, ViscousGradient::nodal_primitive})
  {
    DGOperator a(inert, bi, 1, mesh, &ti, 2, FluxType::hllc, method);
    DGOperator b(reacting, br, 1, mesh, &tr, 2, FluxType::hllc, method);
    DGOperator::Vector u, ra, rb, separate, chem;
    a.project_initial(u,
                      [&](const Point &x)
                      {
                        State y = Y;
                        const double v = .00005 * std::cos(2 * pi * x[0] / mesh.upper[0]);
                        y[0] += v;
                        y.back() -= v;
                        return inert.conservative(
                            .6 * (1 + .01 * std::sin(2 * pi * x[2] / mesh.upper[2])),
                            {{7 + std::cos(2 * pi * x[0] / mesh.upper[0]), 3, 2}},
                            1100 + 2 * x[0] / mesh.upper[0], y);
                      });
    a.apply_transport_rhs(u, ra);
    b.apply_transport_rhs(u, rb);
    double error = 0, scale = 1;
    for (unsigned i = 0; i < ra.size(); ++i)
    {
      error = std::max(error, std::abs(ra[i] - rb[i]));
      scale = std::max(scale, std::abs(ra[i]));
    }
    require(parallel::maximum(error) / parallel::maximum(scale) < 2e-11,
            "Reacting switch changed transport physics");
    a.apply_explicit(u, separate, 0);
    a.apply_diffusion(u, rb);
    separate += rb;
    error = 0;
    for (unsigned i = 0; i < ra.size(); ++i)
      error = std::max(error, std::abs(ra[i] - separate[i]));
    require(parallel::maximum(error) / parallel::maximum(scale) < 2e-11,
            "Shared/split transport residual mismatch");
    const auto balance = a.integral(ra);
    for (double value : balance)
      require(std::abs(value) <
                  1e-10 * parallel::maximum(scale) * mesh.upper[0] * mesh.upper[1] * mesh.upper[2],
              "Selected gradient operator lost periodic conservation");
    a.apply_chemistry(u, chem);
    require(chem.linfty_norm() == 0, "Nonreacting switch enabled chemistry");
    b.apply_chemistry(u, chem);
    double chemical = 0;
    for (unsigned c = 0; c < b.n_cells(); ++c)
      for (unsigned q = 0; q < b.basis_size(); ++q)
      {
        for (unsigned k = 0; k < 5; ++k)
          require(chem[b.index(c, k, q)] == 0, "Chemistry changed fluid inventory");
        for (unsigned k = 5; k < b.n_components(); ++k)
          chemical = std::max(chemical, std::abs(chem[b.index(c, k, q)]));
      }
    require(parallel::maximum(chemical) > 0, "Reacting option lost its projected source");
    // Exercise the selected residual through the existing assembled block
    // preconditioner and Newton-GMRES/Jv machinery, at nonzero polynomial degree.
    DGOperator::Vector answer, implicit_rhs;
    a.solve_implicit_stage(u, answer, 2e-7);
    a.apply_implicit(answer, implicit_rhs, true);
    error = 0;
    for (unsigned i = 0; i < u.size(); ++i)
      error = std::max(error, std::abs(answer[i] - u[i] - 2e-7 * implicit_rhs[i]) /
                                  std::max(1., std::abs(u[i])));
    require(parallel::maximum(error) < 3e-9, "Gradient option failed coupled implicit residual");
    require(a.implicit_statistics().jacobian_products > 0, "Gradient option bypassed Jv solve");
  }
}
} // namespace reactive::tests
