#pragma once
#include "Physics.h"
#include <string>
#include <vector>

namespace reactive
{
enum class ViscousMethod { none, sipg, br2 };
enum class TransportBoundary { inlet_outlet, zero_flux, extrapolate, prescribed };
// Diagnostic flux decomposition; ordinary Transport objects use all terms.
enum class TransportPart { all, stress, heat, species };

struct TransportPoint
{
  State Z, Zx, G;
  std::vector<State> B; // conservative flux row, transported-primitive column
  double viscosity=0, conductivity=0;
};

// Direct Cantera mixture-averaged transport, using the same per-rank Solution
// as thermodynamics and chemistry. BR2/SIPG and the conservative diffusion
// correction remain in this solver.
class Transport
{
public:
  Transport(const Mechanism &mechanism, const Physics &physics,
            TransportPart part=TransportPart::all)
    : mechanism(mechanism), physics(physics), part(part) {}
  // Optional legacy table header check; coefficients always come from Cantera.
  void load(const std::string &file="");
  TransportPoint evaluate(const State &U, const State &Ux,
                          bool jacobian_probe=false) const;
  double max_diffusivity(const State &U) const;
  unsigned int n_species() const { return mechanism.n_species(); }
private:
  const Mechanism &mechanism;
  const Physics &physics;
  TransportPart part;

};
} // namespace reactive
