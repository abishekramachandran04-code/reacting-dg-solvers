#include "TestSupport.h"
#include "Diagnostics.h"
#include <iostream>
namespace reactive::tests
{
void dg_transport(const Mechanism &m)
{
  Physics p(m, false);
  Transport tr(m, p);
  Boundary b(p);
  const auto Y = mixture(m);
  const double pi = std::acos(-1.);
  // A tensor high mode exposed the former transverse GLL/full-mass mismatch.
  // The selected step is stable for the matched operator and grossly unstable
  // for the previous operator, even on a uniform nonreacting state.
  {
    auto settings = box();
    settings.upper = Point(.001, .001, .001);
    const auto base = p.conservative(.7, Velocity{}, 1300, Y);
    const double c0 = p.primitive(base).c, eps = 1e-6 * .7 * c0;
    for (bool viscous : {false, true})
    {
      DGOperator op(p, b, 1, settings, viscous ? &tr : nullptr, 4, FluxType::lf);
      DGOperator::Vector u;
      op.project_initial(u, [&](const Point &) { return base; });
      for (unsigned cell = 0; cell < op.n_cells(); ++cell)
        for (unsigned a = 0; a < op.basis_size(); ++a)
        {
          const auto x = op.element().support_points()[a];
          u[op.index(cell, 1, a)] += eps * (2 * x[0] - 1) * (2 * x[1] - 1) * (2 * x[2] - 1);
        }
      TimeIntegrator rk(op, TimeMethod::ssprk3);
      const double dt = .8 * op.grid().spacing()[0] / (9 * c0);
      rk.step(u, 0, dt);
      double gain = 0;
      for (unsigned cell = 0; cell < op.n_cells(); ++cell)
        for (unsigned a = 0; a < op.basis_size(); ++a)
          gain = std::max(gain, std::abs(u[op.index(cell, 1, a)]) / eps);
      require(parallel::maximum(gain) < 1, "Full-mass tensor mode grows in SSPRK3");
    }
  }
  for (unsigned degree = 0; degree <= 2; ++degree)
  {
    auto s = box();
    s.upper[2] = 1e-8;
    DGOperator op(p, b, degree, s, &tr);
    const auto U = p.conservative(.7, {{11, -3, 5}}, 1300, Y);
    DGOperator::Vector v, r;
    op.project_initial(v, [&](const Point &) { return U; });
    op.apply_explicit(v, r, 0);
    std::cout << "free stream advection p=" << degree << " norm=" << r.linfty_norm() << std::endl;
    require(r.linfty_norm() < 1e-8, "Thin-slab free-stream advection");
    op.apply_diffusion(v, r);
    require(r.linfty_norm() < 1e-8, "Thin-slab free-stream diffusion");
  }
  for (unsigned degree = 0; degree <= 2; ++degree)
  {
    auto s = box();
    DGOperator op(p, b, degree, s, &tr);
    DGOperator::Vector v, r;
    op.project_initial(
        v,
        [&](const Point &x)
        {
          const double a = 2 * pi * x[0] / s.upper[0], c = 2 * pi * x[1] / s.upper[1],
                       d = 2 * pi * x[2] / s.upper[2];
          return p.conservative(.7 * (1 + .01 * std::sin(a + c + d)),
                                {{std::sin(c + d), std::cos(a + d), std::sin(a + c)}},
                                1300 + 10 * std::cos(a + c + d), Y);
        });
    for (unsigned part = 0; part < 2; ++part)
    {
      if (part == 0)
        op.apply_explicit(v, r, 0);
      else
        op.apply_diffusion(v, r);
      const auto integral = op.integral(r);
      const double scale = std::max(1., r.linfty_norm() * op.grid().volume() * op.global_n_cells());
      double error = 0;
      for (double x : integral)
        error = std::max(error, std::abs(x));
      std::cout << "conservation p=" << degree << " part=" << part << " error=" << error
                << " scale=" << scale << std::endl;
      require(error < 2e-11 * scale, "Periodic DG conservation");
    }
  }
  // Exact affine strain: Q2 total energy represents the kinetic energy exactly.
  // Exercise every cross-direction Stokes coupling with discontinuous nodal
  // velocity data. Periodic diffusion must dissipate the full-mass kinetic norm.
  for (unsigned degree : {1u, 2u})
  {
    auto settings = box();
    DGOperator op(p, b, degree, settings, &tr, 2);
    DGOperator::Vector u, r;
    op.project_initial(u, [&](const Point &) { return p.conservative(.7, Velocity{}, 1300, Y); });
    for (unsigned cell = 0; cell < op.n_cells(); ++cell)
      for (unsigned a = 0; a < op.basis_size(); ++a)
      {
        Velocity velocity;
        for (unsigned d = 0; d < 3; ++d)
          velocity[d] =
              .001 * std::sin((op.first_global_cell() + cell + 1) * (a + 2) * (d + 3) * .73);
        const auto state = p.conservative(.7, velocity, 1300, Y);
        for (unsigned k = 0; k < op.n_components(); ++k)
          u[op.index(cell, k, a)] = state[k];
      }
    op.apply_diffusion(u, r);
    double rate = 0;
    for (unsigned cell = 0; cell < op.n_cells(); ++cell)
      for (unsigned a = 0; a < op.basis_size(); ++a)
        for (unsigned q = 0; q < op.basis_size(); ++q)
          for (unsigned d = 0; d < 3; ++d)
            rate += op.grid().volume() * op.element().mass(a, q) * u[op.index(cell, 1 + d, a)] /
                    .7 * r[op.index(cell, 1 + d, q)];
    require(parallel::sum(rate) < 0, "BR2 cross-direction Stokes operator creates kinetic energy");
  }
  auto s = box();
  s.upper = Point(1, 1.2, .8);
  s.periodic = {{false, false, false}};
  const Velocity strain{{10, -4, 3}};
  const auto field = [&](const Point &x)
  { return p.conservative(.7, {{strain[0] * x[0], strain[1] * x[1], strain[2] * x[2]}}, 1300, Y); };
  for (auto &face : b.faces)
  {
    face.viscous = TransportBoundary::prescribed;
    face.data = [&](const Point &x, double) { return field(x); };
  }
  DGOperator op(p, b, 2, s, &tr);
  DGOperator::Vector v, r;
  op.project_initial(v, field);
  op.apply_diffusion(v, r);
  const auto zero = zero_gradient(op.n_components());
  const auto tp = tr.evaluate(field(Point()), zero);
  const double trace = strain[0] + strain[1] + strain[2];
  double expected = 0;
  for (double a : strain)
    expected += tp.viscosity * (2 * a - 2 * trace / 3) * a;
  double err = 0;
  for (unsigned c = 0; c < op.n_cells(); ++c)
    for (const auto &q : op.element().chemistry)
    {
      const auto rhs = op.sample(r, c, q.point);
      for (unsigned k = 0; k < 4; ++k)
        err = std::max(err, std::abs(rhs[k]));
      err = std::max(err, std::abs(rhs[4] - expected));
    }
  require(parallel::maximum(err) < 2e-7, "3D affine strain / boundary viscous consistency");
}
} // namespace reactive::tests
