#pragma once
#include "Physics.h"
#include <algorithm>
#include <functional>

namespace reactive::positivity
{
using Polynomial = std::vector<State>;
enum class Method { aswin, ching };
Method parse_method(const std::string &);
const char *method_name(Method);
const char *implementation_name(Method);
struct Statistics
{
  unsigned long long checked_cells = 0, species_cells = 0, dependent_cells = 0;
  unsigned long long clipped_nodes = 0, thermodynamic_cells = 0, certified_cells = 0;
  unsigned long long density_cells = 0, full_state_cells = 0;
  double min_species_factor = 1, min_thermal_factor = 1, max_mass_fraction_undershoot = 0;
  double max_clip_mass_fraction_change = 0, max_post_clip_mean_error = 0;
  double min_density_factor = 1, min_full_state_factor = 1, max_precorrection_mean_error = 0;
  void add(const Statistics &s)
  {
    checked_cells += s.checked_cells;
    species_cells += s.species_cells;
    dependent_cells += s.dependent_cells;
    clipped_nodes += s.clipped_nodes;
    thermodynamic_cells += s.thermodynamic_cells;
    certified_cells += s.certified_cells;
    density_cells += s.density_cells;
    full_state_cells += s.full_state_cells;
    min_species_factor = std::min(min_species_factor, s.min_species_factor);
    min_thermal_factor = std::min(min_thermal_factor, s.min_thermal_factor);
    max_mass_fraction_undershoot = std::max(max_mass_fraction_undershoot, s.max_mass_fraction_undershoot);
    max_clip_mass_fraction_change = std::max(max_clip_mass_fraction_change, s.max_clip_mass_fraction_change);
    max_post_clip_mean_error = std::max(max_post_clip_mean_error, s.max_post_clip_mean_error);
    min_density_factor = std::min(min_density_factor, s.min_density_factor);
    min_full_state_factor = std::min(min_full_state_factor, s.min_full_state_factor);
    max_precorrection_mean_error = std::max(max_precorrection_mean_error, s.max_precorrection_mean_error);
  }
};
struct ThermalBounds
{
  State low, high;
  explicit ThermalBounds(const Physics &);
};
inline State evaluate(const Polynomial &nodes, const State &b)
{
  State U = nodes.front();
  for (unsigned a = 1; a < nodes.size(); ++a)
    for (unsigned k = 0; k < U.size(); ++k)
      U[k] += (nodes[a][k] - nodes[0][k]) * b[a];
  return U;
}
inline double dependent_species(const State &U)
{
  double q = U[0];
  for (unsigned k = 5; k < U.size(); ++k) q -= U[k];
  return q;
}
// Only the initial clip changes species means. All subsequent repairs leave
// those post-clip means and every density/momentum/total-energy DOF unchanged.
Statistics repair(Polynomial &, const Physics &, const State &mean_weights,
                  const std::vector<State> &checks,
                  const std::function<std::vector<State>(const Polynomial &)> &extrema = {},
                  bool convex_basis = false, Primitive *primitive_workspace = nullptr,
                  const std::function<void(const Polynomial &, State &)> &batch_checks = {},
                  State *check_workspace = nullptr, const ThermalBounds *bounds = nullptr);
// Ching-style conservative positivity component, adapted to rho + Ns-1 species:
// a coupled concentration scaling preserves closure and all pre-correction means.
Statistics repair_ching(Polynomial &, const Physics &, const State &mean_weights,
                        const std::vector<State> &checks,
                        const std::function<std::vector<State>(const Polynomial &)> &extrema = {},
                        bool convex_basis = false, Primitive *primitive_workspace = nullptr,
                        const std::function<void(const Polynomial &, State &)> &batch_checks = {},
                        State *check_workspace = nullptr, const ThermalBounds *bounds = nullptr);
} // namespace reactive::positivity
