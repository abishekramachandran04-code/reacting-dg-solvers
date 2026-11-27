#include "Physics.h"
#include <cantera/thermo/ThermoPhase.h>
#include <cantera/transport/Transport.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace reactive
{
namespace
{
State flux_from_primitive(const State &U, const Primitive &v, const Velocity &n)
{
  const double un = dot(v.velocity, n);
  State f(U.size());
  f[0] = v.rho * un;
  for (unsigned d = 0; d < 3; ++d)
    f[1 + d] = U[1 + d] * un + v.p * n[d];
  f[4] = (U[4] + v.p) * un;
  for (unsigned k = 5; k < U.size(); ++k)
    f[k] = U[k] * un;
  return f;
}
} // namespace
const char *flux_type_name(FluxType type)
{
  return type == FluxType::lf ? "lf" : "hllc";
}

void Physics::use_constant_properties(double T, double rho, const State &Y)
{
  if (reacting)
    throw std::runtime_error("Constant properties require a nonreacting gas");
  if (!(T >= min_temperature() && T <= max_temperature() && rho > 0))
    throw std::runtime_error("Invalid constant-property reference state");
  mechanism.set_TDY(T, rho, Y);
  auto &gas = mechanism.thermo();
  ConstantProperties data;
  data.R = Cantera::GasConstant / gas.meanMolecularWeight();
  data.cv = gas.cv_mass();
  data.cp = data.cv + data.R;
  data.energy_offset = gas.intEnergy_mass() - data.cv * T;
  data.viscosity = mechanism.transport().viscosity();
  data.conductivity = mechanism.transport().thermalConductivity();
  data.reference_temperature = T;
  data.reference_density = rho;
  for (double value : {data.R, data.cv, data.cp, data.viscosity, data.conductivity})
    if (!(value > 0 && std::isfinite(value)))
      throw std::runtime_error("Invalid frozen material coefficient");
  data.enabled = true;
  constant = data;
}
double Physics::min_temperature() const
{
  double t = 0;
  for (const auto &s : mechanism.all_species())
    t = std::max(t, s.t_low);
  return t;
}
double Physics::max_temperature() const
{
  double t = std::numeric_limits<double>::infinity();
  for (const auto &s : mechanism.all_species())
    t = std::min(t, s.t_high);
  return t;
}
double Physics::species_internal_energy(unsigned k, double T) const
{
  if (constant.enabled)
    return constant.energy_offset + constant.cv * T;
  return mechanism.all_species().at(k).internal_energy(T);
}
double Physics::species_gas_constant(unsigned k) const
{
  if (constant.enabled)
    return constant.R;
  return R_universal / mechanism.all_species().at(k).molecular_weight;
}
Primitive Physics::primitive(const State &U, double tol, bool probe) const
{
  Primitive v;
  primitive_into(U.data(), U.size(), v, tol, probe);
  return v;
}
void Physics::primitive_into(const double *U, unsigned size, Primitive &v, double tol,
                             bool probe) const
{
  if (size != n_components() || !(U[0] > 0))
    throw std::runtime_error("Invalid density/state size");
  for (unsigned k = 0; k < size; ++k)
    if (!std::isfinite(U[k]))
      throw std::runtime_error("Nonfinite conservative state");
  v.rho = U[0];
  for (unsigned d = 0; d < 3; ++d)
    v.velocity[d] = U[1 + d] / v.rho;
  const unsigned ns = mechanism.n_species();
  v.Y.assign(ns, 0);
  double sum = 0;
  for (unsigned k = 0; k + 1 < ns; ++k)
  {
    v.Y[k] = U[5 + k] / v.rho;
    if (v.Y[k] < -tol)
      throw std::runtime_error("Negative species density");
    sum += v.Y[k];
  }
  v.Y.back() = 1 - sum;
  if (v.Y.back() < -tol)
    throw std::runtime_error("Negative dependent species");
  if (constant.enabled)
  {
    if (!probe)
    {
      double total = 0;
      for (double &y : v.Y)
      {
        y = std::max(0., y);
        total += y;
      }
      for (double &y : v.Y)
        y /= total;
    }
    v.cv = constant.cv;
    v.cp = constant.cp;
    v.R = constant.R;
    v.T = (U[4] / v.rho - .5 * dot(v.velocity, v.velocity) - constant.energy_offset) / v.cv;
    v.p = v.rho * v.R * v.T;
    v.c = std::sqrt(v.cp / v.cv * v.R * v.T);
  }
  else
  {
    auto &gas = mechanism.thermo();
    if (probe)
      gas.setMassFractions_NoNorm(v.Y.data());
    else
    {
      gas.setMassFractions(v.Y.data());
      gas.getMassFractions(v.Y.data());
    }
    gas.setState_UV(U[4] / v.rho - .5 * dot(v.velocity, v.velocity), 1 / v.rho, 1e-14);
    v.T = gas.temperature();
    v.p = gas.pressure();
    v.cv = gas.cv_mass();
    v.cp = gas.cp_mass();
    v.R = Cantera::GasConstant / gas.meanMolecularWeight();
    v.c = gas.soundSpeed();
  }
  const double allowance = probe ? 1e-4 : 1e-9;
  if (!(v.T >= min_temperature() * (1 - allowance) && v.T <= max_temperature() * (1 + allowance) &&
        v.p > 0 && v.cv > 0 && std::isfinite(v.c)))
    throw std::runtime_error("Inadmissible thermodynamic state");
}
State Physics::conservative(double rho, const Velocity &u, double T, const State &Y) const
{
  const double lower = min_temperature(), upper = max_temperature();
  const auto eps = [](double x)
  { return 64 * std::numeric_limits<double>::epsilon() * std::max(1., std::abs(x)); };
  if (!(rho > 0) || !std::isfinite(T) || T < lower - eps(lower) || T > upper + eps(upper) ||
      Y.size() != mechanism.n_species())
    throw std::runtime_error("Invalid primitive state");
  double sum = 0;
  for (double y : Y)
  {
    if (!(y >= 0))
      throw std::runtime_error("Invalid mass fraction");
    sum += y;
  }
  if (std::abs(sum - 1) > 1e-8)
    throw std::runtime_error("Mass fractions do not sum to one");
  for (double v : u)
    if (!std::isfinite(v))
      throw std::runtime_error("Invalid velocity");
  State yn(Y.size());
  double energy;
  if (constant.enabled)
  {
    for (unsigned k = 0; k < Y.size(); ++k)
      yn[k] = Y[k] / sum;
    energy = constant.energy_offset + constant.cv * std::clamp(T, lower, upper);
  }
  else
  {
    mechanism.set_TDY(std::clamp(T, lower, upper), rho, Y);
    mechanism.thermo().getMassFractions(yn.data());
    energy = mechanism.thermo().intEnergy_mass();
  }
  State U(n_components(), 0);
  U[0] = rho;
  for (unsigned d = 0; d < 3; ++d)
    U[1 + d] = rho * u[d];
  U[4] = rho * (energy + .5 * dot(u, u));
  for (unsigned k = 0; k + 1 < yn.size(); ++k)
    U[5 + k] = rho * yn[k];
  return U;
}
State Physics::conservative_from_pressure(double rho, const Velocity &u, double p,
                                          const State &Y) const
{
  if (!(p > 0) || Y.size() != mechanism.n_species())
    throw std::runtime_error("Invalid pressure/composition");
  double R = 0;
  for (unsigned k = 0; k < Y.size(); ++k)
    R += Y[k] * species_gas_constant(k);
  return conservative(rho, u, p / (rho * R), Y);
}
bool Physics::admissible(const State &U) const
{
  try
  {
    primitive(U);
    return true;
  }
  catch (const std::exception &)
  {
    return false;
  }
}
State Physics::physical_flux(const State &U, const Velocity &n) const
{
  return flux_from_primitive(U, primitive(U), n);
}
State Physics::numerical_flux(const State &L, const State &R, const Velocity &n,
                              FluxType type) const
{
  const auto l = primitive(L), r = L == R ? l : primitive(R);
  const double ul = dot(l.velocity, n), ur = dot(r.velocity, n);
  const auto FL = flux_from_primitive(L, l, n), FR = flux_from_primitive(R, r, n);
  State f(L.size());
  if (L == R)
    return FL;
  const auto lf = [&]
  {
    const double a = std::max(std::abs(ul) + l.c, std::abs(ur) + r.c);
    for (unsigned k = 0; k < f.size(); ++k)
      f[k] = .5 * (FL[k] + FR[k] - a * (R[k] - L[k]));
    return f;
  };
  if (type == FluxType::lf)
    return lf();
  const double SL = std::min(ul - l.c, ur - r.c), SR = std::max(ul + l.c, ur + r.c);
  if (SL >= 0)
    return FL;
  if (SR <= 0)
    return FR;
  const double AL = l.rho * (ul - SL), AR = r.rho * (SR - ur);
  if (!(AL + AR > 1e-14))
    return lf();
  const double SM = (l.p - r.p + AL * ul + AR * ur) / (AL + AR);
  const double ps = (AR * l.p + AL * r.p + AL * AR * (ul - ur)) / (AL + AR);
  if (!(ps > 0 && SM > SL && SM < SR))
    return lf();
  const bool left = SM >= 0;
  const auto &U = left ? L : R;
  const auto &F = left ? FL : FR;
  const auto &v = left ? l : r;
  const double S = left ? SL : SR, un = left ? ul : ur, rs = v.rho * (S - un) / (S - SM);
  if (!(rs > 0))
    return lf();
  State star(U.size());
  star[0] = rs;
  for (unsigned d = 0; d < 3; ++d)
    star[1 + d] = rs * (v.velocity[d] + (SM - un) * n[d]);
  star[4] = ((S - un) * U[4] - v.p * un + ps * SM) / (S - SM);
  for (unsigned k = 5; k < U.size(); ++k)
    star[k] = rs * U[k] / v.rho;
  if (!admissible(star))
    return lf();
  for (unsigned k = 0; k < f.size(); ++k)
    f[k] = F[k] + S * (star[k] - U[k]);
  return f;
}
void Physics::numerical_flux_into(const double *L, const double *R, double pl, double cl, double pr,
                                  double cr, const Velocity &n, FluxType type, double *f,
                                  State &star, Primitive &check) const
{
  const unsigned nc = n_components();
  Velocity vl, vr;
  for (unsigned d = 0; d < 3; ++d)
  {
    vl[d] = L[1 + d] / L[0];
    vr[d] = R[1 + d] / R[0];
  }
  const double ul = dot(vl, n), ur = dot(vr, n);
  const auto physical = [&](const double *U, double p, double un, unsigned k)
  {
    if (k == 4)
      return (U[4] + p) * un;
    return U[k] * un + ((k >= 1 && k <= 3) ? p * n[k - 1] : 0.);
  };
  if (std::equal(L, L + nc, R))
  {
    for (unsigned k = 0; k < nc; ++k)
      f[k] = physical(L, pl, ul, k);
    return;
  }
  const auto lf = [&]
  {
    const double a = std::max(std::abs(ul) + cl, std::abs(ur) + cr);
    for (unsigned k = 0; k < nc; ++k)
      f[k] = .5 * (physical(L, pl, ul, k) + physical(R, pr, ur, k) - a * (R[k] - L[k]));
  };
  if (type == FluxType::lf)
  {
    lf();
    return;
  }
  const double SL = std::min(ul - cl, ur - cr), SR = std::max(ul + cl, ur + cr);
  if (SL >= 0)
  {
    for (unsigned k = 0; k < nc; ++k)
      f[k] = physical(L, pl, ul, k);
    return;
  }
  if (SR <= 0)
  {
    for (unsigned k = 0; k < nc; ++k)
      f[k] = physical(R, pr, ur, k);
    return;
  }
  const double AL = L[0] * (ul - SL), AR = R[0] * (SR - ur);
  if (!(AL + AR > 1e-14))
  {
    lf();
    return;
  }
  const double SM = (pl - pr + AL * ul + AR * ur) / (AL + AR);
  const double ps = (AR * pl + AL * pr + AL * AR * (ul - ur)) / (AL + AR);
  if (!(ps > 0 && SM > SL && SM < SR))
  {
    lf();
    return;
  }
  const bool left = SM >= 0;
  const double *U = left ? L : R;
  const auto &v = left ? vl : vr;
  const double S = left ? SL : SR, un = left ? ul : ur, p = left ? pl : pr;
  const double rs = U[0] * (S - un) / (S - SM);
  if (!(rs > 0))
  {
    lf();
    return;
  }
  star.resize(nc);
  star[0] = rs;
  for (unsigned d = 0; d < 3; ++d)
    star[1 + d] = rs * (v[d] + (SM - un) * n[d]);
  star[4] = ((S - un) * U[4] - p * un + ps * SM) / (S - SM);
  for (unsigned k = 5; k < nc; ++k)
    star[k] = rs * U[k] / U[0];
  try
  {
    primitive_into(star.data(), nc, check);
  }
  catch (const std::exception &)
  {
    lf();
    return;
  }
  for (unsigned k = 0; k < nc; ++k)
    f[k] = physical(U, p, un, k) + S * (star[k] - U[k]);
}

State Physics::pressure_outlet(const State &inside, const State &reference, const Velocity &n) const
{
  const auto in = primitive(inside);
  const double un = dot(in.velocity, n);
  if (un >= in.c)
    return inside;
  if (un <= -in.c)
    return reference;
  const auto ref = primitive(reference);
  const auto &base = un < 0 ? ref : in;
  if (constant.enabled)
  {
    const double gamma = constant.cp / constant.cv;
    const double density = base.rho * std::pow(ref.p / base.p, 1 / gamma);
    const double temperature = ref.p / (density * constant.R);
    const auto sound = [&](double pressure)
    { return std::sqrt(gamma * pressure / (base.rho * std::pow(pressure / base.p, 1 / gamma))); };
    const double integral = 2 * (sound(ref.p) - sound(in.p)) / (gamma - 1);
    auto u = base.velocity;
    const double base_un = dot(u, n);
    for (unsigned d = 0; d < 3; ++d)
      u[d] += (un - integral - base_un) * n[d];
    return conservative(density, u, temperature, base.Y);
  }
  mechanism.set_TDY(base.T, base.rho, base.Y);
  auto &gas = mechanism.thermo();
  const double entropy = gas.entropy_mass(), dp = ref.p - in.p;
  constexpr double x[4] = {-.8611363115940526, -.3399810435848563, .3399810435848563,
                           .8611363115940526};
  constexpr double w[4] = {.3478548451374539, .6521451548625461, .6521451548625461,
                           .3478548451374539};
  double integral = 0;
  for (unsigned q = 0; q < 4; ++q)
  {
    gas.setState_SP(entropy, in.p + .5 * (1 + x[q]) * dp, 1e-11);
    integral += .5 * dp * w[q] / (gas.density() * gas.soundSpeed());
  }
  gas.setState_SP(entropy, ref.p, 1e-11);
  auto u = base.velocity;
  const double base_un = dot(u, n);
  for (unsigned d = 0; d < 3; ++d)
    u[d] += (un - integral - base_un) * n[d];
  return conservative(gas.density(), u, gas.temperature(), base.Y);
}
State Physics::chemistry(const State &U, bool probe) const
{
  State s, rates;
  Primitive v;
  chemistry_into(U, s, v, rates, probe);
  return s;
}
void Physics::chemistry_into(const State &U, State &s, Primitive &v, State &omega, bool probe) const
{
  s.assign(U.size(), 0.);
  if (!has_chemistry())
    return;
  primitive_into(U.data(), U.size(), v, probe ? 1e-4 : 1e-12, probe);
  mechanism.rates_into(v.rho, v.T, v.Y, omega, probe);
  for (unsigned k = 0; k + 1 < omega.size(); ++k)
    s[5 + k] = omega[k];
}
State Physics::chemistry_jacobian(const State &U) const
{
  const unsigned ns = n_components() - 5;
  if (!has_chemistry())
    return State(ns * ns, 0);
  primitive(U, 1e-8, true);
  return mechanism.constant_volume_jacobian();
}
} // namespace reactive
