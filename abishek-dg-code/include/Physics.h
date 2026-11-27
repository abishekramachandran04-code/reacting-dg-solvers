#pragma once
#include "Mechanism.h"

namespace reactive
{
struct Primitive
{
  double rho=0, u=0, T=0, p=0, c=0, R=0, cv=0, cp=0;
  State Y;
};

enum class FluxType { lf, hllc, hllc_low_mach, ihme_hybrid };

class Physics
{
public:
  explicit Physics(const Mechanism &mechanism,bool reacting=true)
    : mechanism(mechanism),reacting(reacting) {}
  bool has_chemistry() const { return reacting && mechanism.n_reactions()>0; }
  unsigned int n_components() const { return 2 + mechanism.n_species(); }
  Primitive primitive(const State &U,double negative_tolerance=1e-12,
                      bool signed_probe=false) const;
  State conservative(double rho, double u, double T, const State &Y) const;
  State conservative_from_pressure(double rho, double u, double p, const State &Y) const;
  bool admissible(const State &U) const;
  State pressure_outlet(const State &interior,const State &reference,double normal) const;
  State physical_flux(const State &U) const;
  State numerical_flux(const State &left, const State &right,
                       FluxType type, double mach_floor, double shock_guard) const;
  State chemistry(const State &U,bool jacobian_probe=false) const;
  State chemistry_jacobian(const State &U) const;
  double min_temperature() const;
  double max_temperature() const;
  double species_internal_energy(unsigned int k,double T) const;
  double species_gas_constant(unsigned int k) const;
private:
  const Mechanism &mechanism;
  bool reacting;
};
} // namespace reactive
