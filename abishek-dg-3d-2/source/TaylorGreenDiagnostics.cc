#include "TaylorGreenDiagnostics.h"
#include "VelocityLifting.h"
#include <cantera/transport/Transport.h>
#include <algorithm>
#include <cmath>
#include <limits>
namespace reactive
{
TaylorGreenStatistics taylor_green_statistics(const DGOperator &op, const Mechanism &m,
                                              const DGOperator::Vector &field)
{
  TaylorGreenStatistics out;
  double volume = 0;
  out.min_density = out.min_temperature = std::numeric_limits<double>::infinity();
  const State lifting = periodic_velocity_gradient_lifting(op, field);
  parallel::collective(
      [&]
      {
        State U, values(op.element().speed.size() * op.n_components()), scratch;
        State lifted_values(op.element().speed.size() * 9);
        Gradient gradient;
        Primitive v;
        for (auto &g : gradient) g.resize(values.size());
        for (unsigned cell = 0; cell < op.n_cells(); ++cell)
        {
          op.element().sample_grid(field.begin() + op.index(cell, 0, 0), op.n_components(),
              op.element().speed_grid, op.grid().spacing(), values.data(),
              {{gradient[0].data(), gradient[1].data(), gradient[2].data()}}, scratch);
          op.element().sample_grid(lifting.data() + static_cast<std::size_t>(cell) * 9 * op.basis_size(),
              9, op.element().speed_grid, op.grid().spacing(), lifted_values.data(),
              {{nullptr, nullptr, nullptr}}, scratch);
          for (unsigned point = 0; point < op.element().speed.size(); ++point)
          {
            const auto &q = op.element().speed[point];
            const unsigned offset = point * op.n_components();
            op.gas().primitive_into(values.data() + offset, op.n_components(), v);
            const double weight = op.grid().volume() * q.weight;
            volume += weight;
            std::array<std::array<double, 3>, 3> du{};
            for (unsigned i = 0; i < 3; ++i)
              for (unsigned j = 0; j < 3; ++j)
                du[i][j] = (gradient[j][offset + 1 + i] - v.velocity[i] * gradient[j][offset]) / v.rho;
            const double divergence = du[0][0] + du[1][1] + du[2][2];
            const Velocity curl{{du[2][1] - du[1][2], du[0][2] - du[2][0], du[1][0] - du[0][1]}};
            const double omega2 = dot(curl, curl), mu = !op.has_diffusion() ? 0
                                                        : op.gas().properties().enabled
                                                            ? op.gas().properties().viscosity
                                                            : m.transport().viscosity();
            double strain2 = 0;
            for (unsigned i = 0; i < 3; ++i)
              for (unsigned j = 0; j < 3; ++j)
                strain2 += .25 * (du[i][j] + du[j][i]) * (du[i][j] + du[j][i]);
            out.kinetic_energy += weight * .5 * v.rho * dot(v.velocity, v.velocity);
            out.enstrophy += weight * .5 * omega2;
            out.viscous_dissipation +=
                weight * mu * (2 * strain2 - 2. / 3 * divergence * divergence);
            out.solenoidal_dissipation += weight * mu * omega2;
            out.dilatational_dissipation += weight * 4. / 3 * mu * divergence * divergence;
            out.pressure_dilatation += weight * v.p * divergence;
            const double *lift = lifted_values.data() + 9 * point;
            const Velocity curl_lift{{lift[5] - lift[7], lift[6] - lift[2], lift[1] - lift[3]}};
            Velocity corrected_curl;
            for (unsigned i = 0; i < 3; ++i) corrected_curl[i] = curl[i] + curl_lift[i];
            const double corrected_omega2 = dot(corrected_curl, corrected_curl);
            out.enstrophy_lifted += weight * .5 * corrected_omega2;
            out.enstrophy_lifting_self += weight * .5 * dot(curl_lift, curl_lift);
            out.enstrophy_lifting_cross += weight * dot(curl, curl_lift);
            out.enstrophy_density_weighted += weight * .5 * v.rho * omega2;
            out.enstrophy_lifted_density_weighted += weight * .5 * v.rho * corrected_omega2;
            double corrected_divergence = 0, corrected_strain2 = 0;
            for (unsigned i = 0; i < 3; ++i)
            {
              corrected_divergence += du[i][i] + lift[3 * i + i];
              for (unsigned j = 0; j < 3; ++j)
              {
                const double strain = .5 * (du[i][j] + lift[3 * j + i] + du[j][i] + lift[3 * i + j]);
                corrected_strain2 += strain * strain;
              }
            }
            out.viscous_dissipation_lifted += weight * mu *
                (2 * corrected_strain2 - 2. / 3 * corrected_divergence * corrected_divergence);
            out.pressure_dilatation_lifted += weight * v.p * corrected_divergence;
            out.solenoidal_dissipation_lifted += weight * mu * corrected_omega2;
            out.dilatational_dissipation_lifted += weight * 4. / 3 * mu * corrected_divergence * corrected_divergence;
            out.min_density = std::min(out.min_density, v.rho);
            out.max_mach = std::max(out.max_mach, std::sqrt(dot(v.velocity, v.velocity)) / v.c);
            out.min_temperature = std::min(out.min_temperature, v.T);
            out.max_temperature = std::max(out.max_temperature, v.T);
            if (op.gas().has_chemistry())
            {
              U.assign(values.data() + offset, values.data() + offset + op.n_components());
              const auto source = op.gas().chemistry(U);
              double dependent = 0, release = 0;
              for (unsigned k = 0; k + 1 < v.Y.size(); ++k)
              {
                const double omega = source[5 + k];
                dependent -= omega;
                release -= (op.gas().species_internal_energy(k, v.T) +
                            op.gas().species_gas_constant(k) * v.T) *
                           omega;
              }
              const unsigned last = v.Y.size() - 1;
              release -= (op.gas().species_internal_energy(last, v.T) +
                          op.gas().species_gas_constant(last) * v.T) *
                         dependent;
              out.heat_release += weight * release;
            }
          }
        }
      });
  double sums[] = {volume, out.kinetic_energy, out.enstrophy, out.viscous_dissipation,
      out.pressure_dilatation, out.solenoidal_dissipation, out.dilatational_dissipation, out.heat_release,
      out.enstrophy_lifted, out.enstrophy_lifting_self, out.enstrophy_lifting_cross,
      out.enstrophy_density_weighted, out.enstrophy_lifted_density_weighted,
      out.viscous_dissipation_lifted, out.pressure_dilatation_lifted,
      out.solenoidal_dissipation_lifted, out.dilatational_dissipation_lifted};
  parallel::sum(sums, 17);
  out.kinetic_energy = sums[1] / sums[0]; out.enstrophy = sums[2] / sums[0];
  out.viscous_dissipation = sums[3] / sums[0]; out.pressure_dilatation = sums[4] / sums[0];
  out.solenoidal_dissipation = sums[5] / sums[0]; out.dilatational_dissipation = sums[6] / sums[0];
  out.heat_release = sums[7] / sums[0];
  out.enstrophy_lifted = sums[8] / sums[0]; out.enstrophy_lifting_self = sums[9] / sums[0];
  out.enstrophy_lifting_cross = sums[10] / sums[0]; out.enstrophy_density_weighted = sums[11] / sums[0];
  out.enstrophy_lifted_density_weighted = sums[12] / sums[0]; out.viscous_dissipation_lifted = sums[13] / sums[0];
  out.pressure_dilatation_lifted = sums[14] / sums[0]; out.solenoidal_dissipation_lifted = sums[15] / sums[0];
  out.dilatational_dissipation_lifted = sums[16] / sums[0];
  double minima[] = {out.min_density, out.min_temperature}, maxima[] = {out.max_mach, out.max_temperature};
  parallel::minimum(minima, 2); parallel::maximum(maxima, 2);
  out.min_density = minima[0]; out.min_temperature = minima[1];
  out.max_mach = maxima[0]; out.max_temperature = maxima[1];
  return out;
}
} // namespace reactive
