#include "InitialCondition.h"
#include <cantera/thermo/ThermoPhase.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace reactive
{
namespace
{
std::vector<std::string> fields(const std::string &s)
{
  std::stringstream in(s);
  std::vector<std::string> r;
  std::string v;
  while (std::getline(in, v, ','))
  {
    if (!v.empty() && v.back() == '\r')
      v.pop_back();
    r.push_back(v);
  }
  return r;
}
} // namespace
InitialCondition::InitialCondition(const Parameters &s, const Mechanism &m, const Physics &p)
    : settings(s), physics(p)
{
  auto &gas = m.thermo();
  if (s.composition_basis == "mole")
    gas.setState_TPX(s.temperature, s.pressure, s.composition);
  else
    gas.setState_TPY(s.temperature, s.pressure, s.composition);
  Y.resize(m.n_species());
  gas.getMassFractions(Y.data());
  rho = gas.density();
  if (s.initial != "profile" && !(s.initial == "taylor_green" && s.tgv.thermodynamics == "profile"))
    return;
  std::ifstream f(s.profile);
  std::string line;
  if (!std::getline(f, line))
    throw std::runtime_error("Cannot read initial profile");
  const auto names = fields(line);
  full_velocity = names.size() == 7 + Y.size();
  const unsigned offset = full_velocity ? 7 : 5;
  const std::vector<std::string> prefix =
      full_velocity ? std::vector<std::string>{"x", "rho", "u", "v", "w", "T", "p"}
                    : std::vector<std::string>{"x", "rho", "u", "T", "p"};
  if (names.size() != offset + Y.size() || !std::equal(prefix.begin(), prefix.end(), names.begin()))
    throw std::runtime_error("Invalid initial profile header");
  for (unsigned k = 0; k < Y.size(); ++k)
    if (names[offset + k] != m.all_species()[k].name)
      throw std::runtime_error("Profile species order mismatch");
  while (std::getline(f, line))
  {
    if (line.empty())
      continue;
    const auto row = fields(line);
    if (row.size() != names.size())
      throw std::runtime_error("Invalid profile row");
    State v;
    for (const auto &field : row)
    {
      std::size_t n = 0;
      const double x = std::stod(field, &n);
      if (n != field.size() || !std::isfinite(x))
        throw std::runtime_error("Invalid profile number");
      v.push_back(x);
    }
    if (!coordinates.empty() && v[0] <= coordinates.back())
      throw std::runtime_error("Profile x must be strictly increasing");
    coordinates.push_back(v[0]);
    profile.emplace_back(v.begin() + 1, v.end());
    const auto U = profile_state(profile.back());
    const auto point = p.primitive(U);
    if (std::abs(point.rho - profile.back()[0]) > 1e-7 * point.rho)
      throw std::runtime_error("Profile density/temperature/pressure inconsistent");
  }
  if (coordinates.size() < 2)
    throw std::runtime_error("Initial profile needs two or more rows");
  if (s.initial == "taylor_green")
  {
    if (coordinates.front() > s.mesh.lower[0] || coordinates.back() < s.mesh.upper[0])
      throw std::runtime_error("TGV thermochemical profile must cover the x domain");
    const unsigned pi = full_velocity ? 5 : 3;
    for (const auto &r : profile)
      if (std::abs(r[pi] / s.pressure - 1) > 1e-8)
        throw std::runtime_error("TGV profile must have the configured uniform reference pressure");
  }
}
State InitialCondition::profile_state(const State &r) const
{
  const unsigned ns = Y.size(), offset = full_velocity ? 6 : 4;
  State y(r.begin() + offset, r.begin() + offset + ns);
  Velocity u = full_velocity ? Velocity{{r[1], r[2], r[3]}} : Velocity{{r[1], 0, 0}};
  double R = 0;
  for (unsigned k = 0; k < ns; ++k)
    R += y[k] * physics.species_gas_constant(k);
  const double T = r[full_velocity ? 4 : 2], pressure = r[full_velocity ? 5 : 3];
  return physics.conservative(pressure / (R * T), u, T, y);
}
State InitialCondition::sample_profile(double position) const
{
  if (position <= coordinates.front())
    return profile_state(profile.front());
  if (position >= coordinates.back())
    return profile_state(profile.back());
  const unsigned j =
      std::upper_bound(coordinates.begin(), coordinates.end(), position) - coordinates.begin() - 1;
  const double t = (position - coordinates[j]) / (coordinates[j + 1] - coordinates[j]);
  State r = profile[j];
  for (unsigned k = 0; k < r.size(); ++k)
    r[k] = (1 - t) * r[k] + t * profile[j + 1][k];
  // Campaign/PeleC profile convention: interpolate T, p and velocity, and
  // interpolate composition in mole-fraction coordinates before returning Y.
  const unsigned offset = full_velocity ? 6 : 4;
  double R0 = 0, R1 = 0, total = 0;
  for (unsigned k = 0; k < Y.size(); ++k)
  {
    R0 += profile[j][offset + k] * physics.species_gas_constant(k);
    R1 += profile[j + 1][offset + k] * physics.species_gas_constant(k);
  }
  for (unsigned k = 0; k < Y.size(); ++k)
  {
    r[offset + k] = (1 - t) * profile[j][offset + k] / R0 + t * profile[j + 1][offset + k] / R1;
    total += r[offset + k];
  }
  for (unsigned k = 0; k < Y.size(); ++k)
    r[offset + k] /= total;
  return profile_state(r);
}
State InitialCondition::operator()(const Point &x) const
{
  const auto &s = settings;
  if (s.initial == "profile")
    return sample_profile(x[0]);
  if (s.initial == "taylor_green")
  {
    const auto u = taylor_green_velocity(x, s.tgv);
    const double pressure = taylor_green_pressure(x, s.pressure, s.tgv);
    if (s.tgv.thermodynamics == "profile")
    {
      const auto base = physics.primitive(sample_profile(x[0]));
      return physics.conservative(base.rho * pressure / s.pressure, u, base.T, base.Y);
    }
    if (s.tgv.thermodynamics == "uniform_density")
      return physics.conservative_from_pressure(rho, u, pressure, Y);
    return physics.conservative(rho * pressure / s.pressure, u, s.temperature, Y);
  }
  const unsigned d = s.wave_direction;
  const double length = s.mesh.upper[d] - s.mesh.lower[d];
  const double wave =
      std::sin(2 * std::acos(-1.) * s.wave_number * (x[d] - s.mesh.lower[d]) / length);
  auto u = s.velocity;
  double density = rho, T = s.temperature;
  if (s.initial == "density_wave")
    density *= 1 + s.amplitude * wave;
  if (s.initial == "shear_wave")
    u[s.velocity_component] += s.amplitude * wave;
  if (s.initial == "temperature_wave")
    T *= 1 + s.amplitude * wave;
  if (s.initial == "hotspot")
  {
    double distance = 0;
    for (unsigned j = 0; j < 3; ++j)
    {
      const double dx = x[j] - .5 * (s.mesh.lower[j] + s.mesh.upper[j]);
      distance += dx * dx;
    }
    T *= 1 + s.amplitude * std::exp(-distance / (s.radius * s.radius));
  }
  if (s.initial == "density_wave")
    return physics.conservative_from_pressure(density, u, s.pressure, Y);
  return physics.conservative(density, u, T, Y);
}
} // namespace reactive
