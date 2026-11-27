#include "DGOperator.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <set>

namespace reactive
{
DGOperator::DGOperator(const Physics &p, const Boundary &b, unsigned degree, const MeshSettings &m,
                       const Transport *t, double br2_eta, FluxType selected_flux,
                       ViscousGradient gradients, unsigned fluid_points, unsigned chemistry_points,
                       positivity::Method selected_correction)
    : physics(p), boundary(b), transport(t), mesh(m), matrices(degree, fluid_points, chemistry_points), nc(p.n_components()),
      nb(matrices.size()), eta(br2_eta == 0 ? (degree == 0 ? 2 : 4) : br2_eta), flux(selected_flux),
      gradient_method(gradients), correction(selected_correction)
{
  if (!(eta > 0 && std::isfinite(eta)))
    throw std::runtime_error("BR2 eta must be positive");
  if (static_cast<unsigned long long>(n_cells()) * nc * nb > std::numeric_limits<unsigned>::max())
    throw std::runtime_error("Owned coefficient count exceeds supported index range");
  initialize_diffusion_bound();
}
void DGOperator::evaluate(const double *u, const BasisEvaluation &b, State &U, Gradient *g) const
{
  if (matrices.fluid_gauss_points || matrices.chemistry_gauss_points != degree() + 1)
  {
    matrices.sample_tensor(u, nc, b, mesh.spacing(), U, g, tensor_evaluation_scratch);
    return;
  }
  U.resize(nc);
  for (unsigned k = 0; k < nc; ++k)
  {
    if (b.node != dealii::numbers::invalid_unsigned_int)
      U[k] = u[k * nb + b.node];
    else
    {
      U[k] = u[k * nb];
      for (unsigned a = 1; a < nb; ++a)
        U[k] += (u[k * nb + a] - u[k * nb]) * b.values[a];
    }
  }
  if (g)
    for (unsigned d = 0; d < 3; ++d)
    {
      (*g)[d].assign(nc, 0);
      for (unsigned k = 0; k < nc; ++k)
      {
        if (b.node != dealii::numbers::invalid_unsigned_int)
          for (const auto &entry : matrices.derivative_rows[d][b.node])
            (*g)[d][k] += (u[k * nb + entry.first] -
                           u[k * nb + matrices.directional_anchor[d][entry.first]]) *
                          entry.second / mesh.spacing()[d];
        else
          for (unsigned a = 0; a < nb; ++a)
            (*g)[d][k] += (u[k * nb + a] - u[k * nb + matrices.directional_anchor[d][a]]) *
                          b.gradients[d][a] / mesh.spacing()[d];
      }
    }
}
State DGOperator::sample(const Vector &v, unsigned c, const Point &x) const
{
  State U;
  evaluate(v, c, matrices.evaluate(x), U);
  return U;
}
Gradient DGOperator::sample_gradient(const Vector &v, unsigned c, const Point &x) const
{
  State U;
  Gradient g;
  evaluate(v, c, matrices.evaluate(x), U, &g);
  return g;
}
State DGOperator::mean(const Vector &v, unsigned c) const
{
  State U(nc, 0);
  for (unsigned k = 0; k < nc; ++k)
    for (unsigned a = 0; a < nb; ++a)
      U[k] += matrices.mean_weights[a] * v[index(c, k, a)];
  return U;
}
State DGOperator::integral(const Vector &v) const
{
  State sum(nc, 0);
  for (unsigned c = 0; c < n_cells(); ++c)
  {
    const auto U = mean(v, c);
    for (unsigned k = 0; k < nc; ++k)
      sum[k] += mesh.volume() * U[k];
  }
  parallel::sum(sum.data(), sum.size());
  return sum;
}
void DGOperator::project_initial(Vector &v, const std::function<State(const Point &)> &data) const
{
  v.reinit(n_dofs());
  parallel::collective(
      [&]
      {
        for (unsigned c = 0; c < n_cells(); ++c)
          for (unsigned a = 0; a < nb; ++a)
          {
            auto x = mesh.point(mesh.first_cell() + c, matrices.support_points()[a]);
            // Match the campaign's inward trace convention for discontinuous initial profiles.
            const auto lo = mesh.lower(mesh.first_cell() + c);
            for (unsigned d = 0; d < 3; ++d)
              if (matrices.support_points()[a][d] == 0 || matrices.support_points()[a][d] == 1)
                x[d] = std::nextafter(x[d], lo[d] + .5 * mesh.spacing()[d]);
            const auto U = data(x);
            if (!physics.admissible(U))
              throw std::runtime_error("Inadmissible initial state");
            for (unsigned k = 0; k < nc; ++k)
              v[index(c, k, a)] = U[k];
          }
      });
}
void DGOperator::mass_inverse(const CellRHS &rhs, Vector &v, unsigned c) const
{
  for (unsigned k = 0; k < nc; ++k)
    for (unsigned a = 0; a < nb; ++a)
    {
      double entry = 0;
      for (unsigned b = 0; b < nb; ++b)
        entry += matrices.inverse_mass(a, b) * rhs[k][b];
      v[index(c, k, a)] = entry / mesh.volume();
    }
}
void DGOperator::apply_explicit(const Vector &v, Vector &r, double time) const
{
  apply_transport(v, r, true, false, false, time);
}
void DGOperator::apply_transport_rhs(const Vector &v, Vector &r, double time) const
{
  apply_transport(v, r, true, has_diffusion(), false, time);
}
void DGOperator::synchronize_fluxes(const Mesh::FaceValues &values, Vector &result,
                                    double sign) const
{
  const auto corrections = mesh.synchronize_normal_fluxes(values, nc, matrices.faces[0].size());
  parallel::collective(
      [&]
      {
        for (const auto &entry : corrections)
        {
          const unsigned left = entry.first.first, d = entry.first.second, f = 2 * d;
          const auto right = mesh.neighbor(left, f + 1);
          if (right < mesh.first_cell() || right >= mesh.first_cell() + n_cells())
            throw std::runtime_error("Partition flux recipient is not owned");
          const unsigned c = right - mesh.first_cell();
          for (unsigned q = 0; q < entry.second.size(); ++q)
          {
            for (unsigned k = 0; k < nc; ++k)
              for (const auto &coefficient : matrices.lift_columns[f][q])
                result[index(c, k, coefficient.first)] +=
                    sign * coefficient.second / mesh.spacing()[d] * entry.second[q][k];
          }
        }
      });
}
double DGOperator::explicit_advection_timestep(const Vector &v, double cfl) const
{
  return explicit_transport_timesteps(v, cfl, .5, false).first;
}
} // namespace reactive
