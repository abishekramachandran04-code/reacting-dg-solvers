#include "TestSupport.h"
#include <iostream>

namespace reactive::tests
{
void overintegration(const Mechanism &m)
{
  for (unsigned p = 0; p <= 3; ++p)
  {
    ElementMatrices e(p, p + 2, p + 3), original(p);
    require(e.fluid.size() == (p + 2) * (p + 2) * (p + 2), "Fluid Gauss count ignored");
    require(e.chemistry.size() == (p + 3) * (p + 3) * (p + 3), "Chemistry Gauss count ignored");
    require(!e.chemistry_point_coordinates, "Overintegrated source incorrectly treated as point reactors");
    for (unsigned a = 0; a < e.size(); ++a)
      for (unsigned b = 0; b < e.size(); ++b)
      {
        close(e.mass(a, b), original.mass(a, b), 1e-14, "Quadrature changed exact mass");
        double projected = 0;
        for (unsigned q = 0; q < e.chemistry.size(); ++q)
          projected += e.chemistry_projection(a, q) * e.chemistry[q].values[b];
        close(projected, a == b ? 1. : 0., 2e-11, "Higher chemistry rule fails polynomial reproduction");
      }
    // Independent analytic weak-form check: div(x_d e_d)=1.
    for (unsigned d = 0; d < 3; ++d)
      for (unsigned a = 0; a < e.size(); ++a)
      {
        double rhs = 0;
        for (unsigned q = 0; q < e.fluid.size(); ++q)
          rhs += e.weak_volume[d](a, q) * e.fluid[q].point[d];
        for (unsigned side = 0; side < 2; ++side)
        {
          const unsigned f = 2 * d + side;
          for (unsigned q = 0; q < e.integration_faces[f].size(); ++q)
            rhs -= (side ? 1. : -1.) * e.integration_lift[f](a, q) * e.integration_faces[f][q].point[d];
        }
        close(rhs, -1, 3e-10, "Overintegrated volume/face weak-form mismatch");
      }
    State coefficients(e.size()), value, scratch;
    Gradient gradient;
    for (unsigned a = 0; a < e.size(); ++a)
    {
      const auto x = e.support_points()[a];
      coefficients[a] = p ? 2 + x[0] + 3 * x[1] + (p > 1 ? x[0] * x[0] : 0) : 2.;
    }
    for (const auto &q : e.fluid)
    {
      e.sample_tensor(coefficients.data(), 1, q, {{.7, .8, 1e-12}}, value, &gradient, scratch);
      close(value[0], p ? 2 + q.point[0] + 3 * q.point[1] + (p > 1 ? q.point[0] * q.point[0] : 0) : 2.,
            3e-13, "Tensor interpolation differs from analytic polynomial");
      close(gradient[0][0], p ? (1 + (p > 1 ? 2 * q.point[0] : 0)) / .7 : 0., 2e-12,
            "Tensor interpolation gradient");
      close(gradient[1][0], p ? 3 / .8 : 0., 2e-12, "Tensor interpolation transverse gradient");
      require(gradient[2][0] == 0, "Constant extruded direction amplified interpolation roundoff");
    }
    // Independent pointwise oracle for batched tensor-grid values/gradients,
    // including faces and exact cancellation on an extremely thin slab.
    const auto check_grid = [&](const TensorGrid &grid, const std::vector<BasisEvaluation> &points)
    {
      State values(points.size());
      Gradient gradients;
      for (auto &g : gradients) g.resize(points.size());
      e.sample_grid(coefficients.data(), 1, grid, {{.7, .8, 1e-12}}, values.data(),
          {{gradients[0].data(), gradients[1].data(), gradients[2].data()}}, scratch);
      for (unsigned q = 0; q < points.size(); ++q)
      {
        e.sample_tensor(coefficients.data(), 1, points[q], {{.7, .8, 1e-12}}, value, &gradient, scratch);
        close(values[q], value[0], 2e-14, "Batched interpolation differs from pointwise oracle");
        for (unsigned d = 0; d < 3; ++d)
          close(gradients[d][q], gradient[d][0], 2e-13, "Batched gradient differs from pointwise oracle");
        require(gradients[2][q] == 0, "Batched thin-slab cancellation lost");
      }
    };
    check_grid(e.fluid_grid, e.fluid);
    for (unsigned f = 0; f < 6; ++f) check_grid(e.integration_face_grids[f], e.integration_faces[f]);
    State checked;
    e.sample_checks(coefficients.data(), 1, checked, scratch);
    reactive::positivity::Polynomial polynomial(e.size(), State(1));
    for (unsigned a = 0; a < e.size(); ++a) polynomial[a][0] = coefficients[a];
    require(checked.size() == e.checks.size(), "Batched validation dropped check locations");
    for (unsigned q = 0; q < checked.size(); ++q)
      close(checked[q], reactive::positivity::evaluate(polynomial, e.checks[q])[0], 4e-13,
            "Batched validation differs from stored-basis oracle");
  }
  Physics inert(m, false), reacting(m, true);
  Transport transport(m, inert), reactive_transport(m, reacting);
  Boundary boundary(inert), reactive_boundary(reacting);
  const auto Y = mixture(m, true);
  const double pi = std::acos(-1.);
  for (auto method : {ViscousGradient::conservative_chain_rule, ViscousGradient::nodal_primitive})
    for (unsigned p = 0; p <= 3; ++p)
    {
      auto mesh = box();
      DGOperator op(inert, boundary, p, mesh, &transport, 2, FluxType::lf, method, p + 2, p + 2);
      DGOperator::Vector u, rhs, separate, diffusion;
      const auto uniform = inert.conservative(.6, {{7, 3, 2}}, 1300, Y);
      op.project_initial(u, [&](const Point &) { return uniform; });
      op.apply_transport_rhs(u, rhs);
      require(rhs.linfty_norm() < 1e-8, "Overintegrated uniform state is not preserved");
      op.project_initial(u, [&](const Point &x)
      {
        State y = Y;
        const double v = .00002 * std::sin(2 * pi * x[0] / mesh.upper[0]);
        y[0] += v; y.back() -= v;
        return inert.conservative(.6 * (1 + .01 * std::cos(2 * pi * x[1] / mesh.upper[1])),
            {{7 + std::sin(2 * pi * x[0] / mesh.upper[0]), 3, 2}},
            1300 + 2 * std::cos(2 * pi * x[2] / mesh.upper[2]), y);
      });
      op.apply_transport_rhs(u, rhs);
      op.apply_explicit(u, separate, 0);
      op.apply_diffusion(u, diffusion);
      separate += diffusion;
      double error = 0;
      for (unsigned i = 0; i < rhs.size(); ++i)
        error = std::max(error, std::abs(rhs[i] - separate[i]));
      const double scale = std::max(1., rhs.linfty_norm());
      require(parallel::maximum(error) / scale < 3e-10, "Split/shared Gauss transport mismatch");
      for (double balance : op.integral(rhs))
        require(std::abs(balance) < 2e-10 * scale * op.grid().volume() * op.global_n_cells(),
                "Overintegrated periodic faces lost conservation");
      const auto limits = op.explicit_transport_timesteps(u, .8, .5);
      require(limits.first > 0 && limits.second > 0 && std::isfinite(limits.first) && std::isfinite(limits.second),
              "Overintegrated timestep sampling failed");
      op.apply_transport_rhs(u, separate); // consumes fresh timestep material cache
      error = 0;
      for (unsigned i = 0; i < rhs.size(); ++i) error = std::max(error, std::abs(rhs[i] - separate[i]));
      require(parallel::maximum(error) / scale < 3e-10, "CFL/first-stage material cache changed residual");
      auto edited = u;
      for (unsigned c = 0; c < op.n_cells(); ++c) edited[op.index(c, 1, 0)] += .0001;
      op.explicit_transport_timesteps(u, .8, .5);
      op.apply_transport_rhs(edited, separate); // cache must reject edited coefficients
      op.apply_transport_rhs(edited, diffusion);
      error = 0;
      for (unsigned i = 0; i < rhs.size(); ++i) error = std::max(error, std::abs(diffusion[i] - separate[i]));
      require(parallel::maximum(error) / std::max(1., separate.linfty_norm()) < 3e-10,
              "CFL material cache reused across different conservative states");
      if (p == 1)
      {
        DGOperator same(inert, boundary, p, mesh, &transport, 2, FluxType::lf, method, p + 2, p + 4);
        same.apply_transport_rhs(u, separate);
        error = 0;
        for (unsigned i = 0; i < rhs.size(); ++i)
          error = std::max(error, std::abs(rhs[i] - separate[i]));
        require(parallel::maximum(error) / scale < 1e-13, "Chemistry quadrature changed transport");
        DGOperator chemistry(reacting, reactive_boundary, p, mesh, &reactive_transport, 2,
                             FluxType::lf, method, p + 2, p + 2);
        DGOperator chemistry_other_fluid(reacting, reactive_boundary, p, mesh, &reactive_transport, 2,
                             FluxType::lf, method, p + 3, p + 2);
        chemistry.apply_chemistry(u, rhs);
        chemistry_other_fluid.apply_chemistry(u, separate);
        require(rhs.linfty_norm() > 0, "Gauss reacting source is zero");
        error = 0;
        for (unsigned i = 0; i < rhs.size(); ++i)
          error = std::max(error, std::abs(rhs[i] - separate[i]));
        require(parallel::maximum(error) / rhs.linfty_norm() < 1e-13, "Fluid quadrature changed chemistry");
        for (unsigned c = 0; c < op.n_cells(); ++c)
          for (unsigned k = 0; k < 5; ++k)
            for (unsigned a = 0; a < op.basis_size(); ++a)
              require(rhs[op.index(c, k, a)] == 0, "Overintegrated chemistry changed fluid coefficients");
        for (auto time_method : {TimeMethod::lserk2, TimeMethod::ssprk3, TimeMethod::imex_c, TimeMethod::imex_cd})
        {
          auto evolved = u;
          const auto before = chemistry.integral(u);
          TimeIntegrator rk(chemistry, time_method);
          rk.step(evolved, 0, 1e-13);
          const auto after = chemistry.integral(evolved);
          for (unsigned k = 0; k < 5; ++k)
            close(before[k], after[k], 1e-12, "Gauss integration broke fluid inventory");
        }
        DGOperator::Vector answer, implicit_rhs;
        op.solve_implicit_stage(u, answer, 2e-7);
        op.apply_implicit(answer, implicit_rhs, true);
        error = 0;
        for (unsigned i = 0; i < u.size(); ++i)
          error = std::max(error, std::abs(answer[i] - u[i] - 2e-7 * implicit_rhs[i]) /
                                   std::max(1., std::abs(u[i])));
        require(parallel::maximum(error) < 3e-9, "Overintegrated implicit residual failed");
        require(op.implicit_statistics().jacobian_products > 0, "Overintegration bypassed Newton/Jv");
      }
    }
  // Full 3D conservative-chain-rule strain/temperature coupling with boundaries.
  auto mesh = box(); mesh.upper = Point(1, 1.2, .8); mesh.periodic = {{false, false, false}};
  const Velocity strain{{10, -4, 3}};
  const auto field = [&](const Point &x)
  { return inert.conservative(.7, {{10*x[0], -4*x[1], 3*x[2]}}, 1300, Y); };
  for (auto &face : boundary.faces)
  {
    face.viscous = TransportBoundary::prescribed;
    face.data = [&](const Point &x, double) { return field(x); };
  }
  DGOperator affine(inert, boundary, 2, mesh, &transport, 2, FluxType::lf,
                    ViscousGradient::conservative_chain_rule, 4, 4);
  DGOperator::Vector u, rhs;
  affine.project_initial(u, field); affine.apply_diffusion(u, rhs);
  const auto tp = transport.evaluate(field(Point()), zero_gradient(affine.n_components()));
  const double trace = strain[0]+strain[1]+strain[2];
  double expected = 0;
  for (double s : strain) expected += tp.viscosity*(2*s-2*trace/3)*s;
  double error = 0;
  for (unsigned c=0;c<affine.n_cells();++c)
    for (const auto &q : affine.element().fluid)
    {
      const auto value = affine.sample(rhs,c,q.point);
      for (unsigned k=0;k<4;++k) error=std::max(error,std::abs(value[k]));
      error=std::max(error,std::abs(value[4]-expected));
    }
  require(parallel::maximum(error)<3e-7,"Overintegrated BR2 strain/boundary consistency");
}
} // namespace reactive::tests
