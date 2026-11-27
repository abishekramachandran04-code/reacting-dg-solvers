#pragma once
#include "Types.h"

namespace reactive
{
enum class FluxType
{
  hllc,
  lf
};
const char *flux_type_name(FluxType);
struct Primitive
{
  double rho = 0, T = 0, p = 0, c = 0, R = 0, cv = 0, cp = 0;
  Velocity velocity{};
  State Y;
};
struct ConstantProperties
{
  bool enabled = false;
  double R = 0, cv = 0, cp = 0, energy_offset = 0, viscosity = 0, conductivity = 0;
  double reference_temperature = 0, reference_density = 0;
};
class Physics
{
public:
  explicit Physics(const Mechanism &m, bool reacting = true) : mechanism(m), reacting(reacting) {}
  // Calorically perfect nonreacting gas, calibrated once with Cantera.
  // Species become passive labels without molecular species diffusion.
  void use_constant_properties(double temperature, double density, const State &mass_fractions);
  const ConstantProperties &properties() const { return constant; }
  bool has_chemistry() const { return reacting && mechanism.n_reactions() > 0; }
  unsigned n_components() const { return mechanism.n_species() + 4; }
  Primitive primitive(const State &, double negative_tolerance = 1e-12,
                      bool signed_probe = false) const;
  void primitive_into(const double *, unsigned, Primitive &, double negative_tolerance = 1e-12,
                      bool signed_probe = false) const;
  void numerical_flux_into(const double *, const double *, double p_left, double c_left,
                           double p_right, double c_right, const Velocity &, FluxType, double *,
                           State &star_workspace, Primitive &check_workspace) const;
  State conservative(double rho, const Velocity &, double T, const State &Y) const;
  State conservative_from_pressure(double rho, const Velocity &, double p, const State &Y) const;
  bool admissible(const State &) const;
  State physical_flux(const State &, const Velocity &normal) const;
  State numerical_flux(const State &, const State &, const Velocity &normal,
                       FluxType = FluxType::hllc) const;
  State pressure_outlet(const State &, const State &, const Velocity &normal) const;
  State chemistry(const State &, bool jacobian_probe = false) const;
  void chemistry_into(const State &, State &, Primitive &, State &rate_workspace,
                      bool jacobian_probe = false) const;
  State chemistry_jacobian(const State &) const;
  double min_temperature() const;
  double max_temperature() const;
  double species_internal_energy(unsigned, double) const;
  double species_gas_constant(unsigned) const;
  const std::string &species_name(unsigned k) const { return mechanism.all_species().at(k).name; }

private:
  const Mechanism &mechanism;
  bool reacting;
  ConstantProperties constant;
};
} // namespace reactive
