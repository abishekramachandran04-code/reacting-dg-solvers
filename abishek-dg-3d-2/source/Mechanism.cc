#include "Mechanism.h"
#include <cantera/base/Solution.h>
#include <cantera/kinetics/Kinetics.h>
#include <cantera/thermo/Species.h>
#include <cantera/thermo/SpeciesThermoInterpType.h>
#include <cantera/thermo/ThermoPhase.h>
#include <cantera/transport/Transport.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace reactive
{
namespace
{
void properties(const Species &s, double T, bool probe, double &cp_R, double &h_RT, double &s_R)
{
  const double allowance = probe ? 1e-4 : 0;
  if (!s.thermo_model || !(T >= s.t_low * (1 - allowance) && T <= s.t_high * (1 + allowance)))
    throw std::runtime_error("Temperature outside Cantera species range for " + s.name);
  s.thermo_model->updatePropertiesTemp(T, &cp_R, &h_RT, &s_R);
}

std::filesystem::path resolve_yaml(const std::string &file)
{
  std::filesystem::path path(file);
  if (path.extension() != ".mech")
    return path;
  // Legacy files now identify a YAML mechanism; their exported reaction and
  // transport coefficients are never used for runtime property calculations.
  std::ifstream input(path);
  if (!input)
    throw std::runtime_error("Cannot open mechanism: " + file);
  std::string line;
  while (std::getline(input, line))
  {
    const std::string marker = "# cantera_yaml ";
    if (line.rfind(marker, 0) == 0)
    {
      auto name = line.substr(marker.size());
      if (!name.empty() && name.back() == '\r')
        name.pop_back();
      return path.parent_path() / name;
    }
  }
  path.replace_extension(".yaml");
  if (!std::filesystem::exists(path))
  {
    path.replace_extension(".yml");
    if (!std::filesystem::exists(path))
      throw std::runtime_error(
          "Direct Cantera requires the YAML mechanism beside " + file +
          "; regenerate the preparation data or pass the original YAML directly");
  }
  return path;
}
} // namespace

double Species::cp(double T, bool probe) const
{
  double cp_R, h_RT, s_R;
  properties(*this, T, probe, cp_R, h_RT, s_R);
  return R_universal / molecular_weight * cp_R;
}
double Species::h(double T, bool probe) const
{
  double cp_R, h_RT, s_R;
  properties(*this, T, probe, cp_R, h_RT, s_R);
  return R_universal / molecular_weight * T * h_RT;
}
double Species::entropy(double T, bool probe) const
{
  double cp_R, h_RT, s_R;
  properties(*this, T, probe, cp_R, h_RT, s_R);
  return R_universal / molecular_weight * s_R;
}
double Species::internal_energy(double T, bool probe) const
{
  return h(T, probe) - R_universal * T / molecular_weight;
}

void Mechanism::load(const std::string &file)
{
  const auto path = resolve_yaml(file);
  source_file = std::filesystem::absolute(path).lexically_normal().string();
  auto candidate = Cantera::newSolution(source_file, "", "mixture-averaged");
  auto gas = candidate->thermo();
  if (gas->type() != "ideal-gas")
    throw std::runtime_error("The 1D reacting solver requires an ideal-gas Cantera phase");
  std::vector<Species> loaded;
  for (unsigned k = 0; k < gas->nSpecies(); ++k)
  {
    Species s;
    s.name = gas->speciesName(k);
    s.molecular_weight = gas->molecularWeight(k) / 1000.0; // kg/kmol -> kg/mol
    s.thermo_model = gas->species(k)->thermo;
    s.t_low = s.thermo_model->minTemp();
    s.t_high = s.thermo_model->maxTemp();
    if (s.thermo_model->nCoeffs() == 15)
    {
      std::array<double, 15> coefficients{};
      std::size_t index = 0;
      int type = 0;
      double lo, hi, pref;
      s.thermo_model->reportParameters(index, type, lo, hi, pref, coefficients.data());
      s.t_mid = coefficients[0];
      std::copy_n(coefficients.begin() + 1, 7, s.high.begin());
      std::copy_n(coefficients.begin() + 8, 7, s.low.begin());
    }
    loaded.push_back(std::move(s));
  }
  if (loaded.empty())
    throw std::runtime_error("Cantera mechanism has no species");
  // Catch a stale export resolving to a different species order before reading
  // initial-condition vectors or legacy transport-table headers.
  if (std::filesystem::path(file).extension() == ".mech")
  {
    std::ifstream input(file);
    std::string line;
    unsigned k = 0;
    while (std::getline(input, line))
    {
      std::istringstream in(line);
      std::string tag, name;
      if (in >> tag && tag == "species")
      {
        in >> name;
        if (k >= loaded.size() || loaded[k].name != name)
          throw std::runtime_error("Legacy export/YAML species-order mismatch: " + file);
        ++k;
      }
    }
    if (k != loaded.size())
      throw std::runtime_error("Legacy export/YAML species-count mismatch: " + file);
  }
  reaction_count = candidate->kinetics()->nReactions();
  species = std::move(loaded);
  solution = std::move(candidate);
}

Cantera::ThermoPhase &Mechanism::thermo() const
{
  if (!solution)
    throw std::runtime_error("Cantera mechanism is not loaded");
  return *solution->thermo();
}
Cantera::Transport &Mechanism::transport() const
{
  if (!solution)
    throw std::runtime_error("Cantera mechanism is not loaded");
  return *solution->transport();
}
void Mechanism::set_TDY(double T, double rho, const State &Y, bool probe) const
{
  if (Y.size() != n_species() || !(T > 0 && rho > 0))
    throw std::runtime_error("Invalid Cantera TDY state");
  auto &gas = thermo();
  if (probe)
    gas.setMassFractions_NoNorm(Y.data());
  else
    gas.setMassFractions(Y.data()); // Aswin's clipping/normalization semantics
  gas.setState_TD(T, rho);
}
State Mechanism::rates(double rho, double T, const State &Y, bool probe) const
{
  State omega;
  rates_into(rho, T, Y, omega, probe);
  return omega;
}
void Mechanism::rates_into(double rho, double T, const State &Y, State &omega, bool probe) const
{
  set_TDY(T, rho, Y, probe);
  omega.resize(n_species());
  solution->kinetics()->getNetProductionRates(omega.data()); // kmol/(m^3 s)
  for (unsigned k = 0; k < omega.size(); ++k)
    omega[k] *= 1000.0 * species[k].molecular_weight; // kg/(m^3 s)
}
State Mechanism::constant_volume_jacobian() const
{
  auto &gas = thermo();
  auto &kinetics = *solution->kinetics();
  const unsigned n = n_species(), ns = n - 1;
  const double rho = gas.density(), T = gas.temperature(), cv = gas.cv_mass();
  const double dp_dT = gas.pressure() / T;
  State dT(n), dP(n), energy(n), J(ns * ns);
  // These partial derivatives regard T, P and species concentrations as
  // independent. Apply the EOS/constant-energy chain rule below; do not
  // mistake the isothermal concentration derivative for the reactor Jacobian.
  kinetics.getNetProductionRates_ddT(dT.data());
  kinetics.getNetProductionRates_ddP(dP.data());
  const Eigen::MatrixXd dC = kinetics.netProductionRates_ddCi();
  gas.getPartialMolarIntEnergies(energy.data()); // J/kmol
  for (unsigned k = 0; k < n; ++k)
    energy[k] /= gas.molecularWeight(k); // J/kg
  const double Wlast = gas.molecularWeight(ns);
  for (unsigned l = 0; l < ns; ++l)
  {
    const double Wl = gas.molecularWeight(l);
    const double dT_dY = -(energy[l] - energy[ns]) / cv;
    const double dP_dY = dp_dT * dT_dY + rho * Cantera::GasConstant * T * (1 / Wl - 1 / Wlast);
    for (unsigned k = 0; k < ns; ++k)
    {
      const double value =
          gas.molecularWeight(k) / rho *
          (rho * (dC(k, l) / Wl - dC(k, ns) / Wlast) + dT[k] * dT_dY + dP[k] * dP_dY);
      if (!std::isfinite(value))
        throw std::runtime_error("Nonfinite Cantera chemistry derivative");
      J[k * ns + l] = value;
    }
  }
  return J;
}
} // namespace reactive
