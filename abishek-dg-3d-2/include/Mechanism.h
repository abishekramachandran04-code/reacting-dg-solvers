#pragma once
#include <array>
#include <memory>
#include <string>
#include <vector>

namespace Cantera
{
class Solution;
class ThermoPhase;
class Transport;
class SpeciesThermoInterpType;
} // namespace Cantera

namespace reactive
{
constexpr double R_universal = 8.31446261815324; // J/(mol K)
using State = std::vector<double>;

struct Species
{
  std::string name;
  double molecular_weight = 0; // kg/mol
  double t_low = 0, t_mid = 0, t_high = 0;
  std::array<double, 7> low{}, high{}; // NASA-7; h includes formation enthalpy
  std::shared_ptr<Cantera::SpeciesThermoInterpType> thermo_model;
  double cp(double T, bool numerical_probe = false) const;
  double h(double T, bool numerical_probe = false) const;
  double entropy(double T, bool numerical_probe = false) const;
  double internal_energy(double T, bool numerical_probe = false) const;
};

struct Reaction
{
  enum class Type
  {
    elementary,
    three_body,
    falloff
  };
  Type type = Type::elementary;
  double A = 0, beta = 0, Ea = 0; // k_f=A T^beta exp(-Ea/RT), SI molar units
  double low_A = 0, low_beta = 0, low_Ea = 0;
  double troe_A = 0, troe_T3 = 0, troe_T1 = 0, troe_T2 = 0;
  bool reversible = false;
  std::vector<int> reactants, products;
  std::vector<double> efficiencies;
};

class Mechanism
{
public:
  void load(const std::string &file);
  unsigned int n_species() const { return species.size(); }
  unsigned int n_reactions() const { return reaction_count; }
  const std::vector<Species> &all_species() const { return species; }
  // One mutable Cantera Solution per Mechanism / MPI process. The 3D solver
  // executes serially within each rank; do not share this object across threads.
  Cantera::ThermoPhase &thermo() const;
  Cantera::Transport &transport() const;
  const std::string &yaml_file() const { return source_file; }
  void set_TDY(double T, double rho, const State &Y, bool signed_probe = false) const;
  State rates(double rho, double T, const State &Y,
              bool signed_probe = false) const; // kg/(m^3 s)
  void rates_into(double rho, double T, const State &, State &, bool signed_probe = false) const;
  // Row-major d(omega_k/rho)/dY_l at fixed density and specific internal
  // energy, with the last species dependent. Cantera kinetic derivatives,
  // including third bodies/falloff and thermal/pressure feedback.
  State constant_volume_jacobian() const; // uses the current thermo state
private:
  std::shared_ptr<Cantera::Solution> solution;
  std::string source_file;
  unsigned int reaction_count = 0;
  std::vector<Species> species;
};
} // namespace reactive
