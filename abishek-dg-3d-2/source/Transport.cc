#include "Transport.h"
#include <cantera/thermo/ThermoPhase.h>
#include <cantera/transport/Transport.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace reactive
{
const char *viscous_gradient_name(ViscousGradient gradient)
{
  return gradient == ViscousGradient::nodal_primitive ? "nodal_primitive"
                                                      : "conservative_chain_rule";
}
ViscousGradient parse_viscous_gradient(const std::string &name)
{
  if (name == "conservative_chain_rule")
    return ViscousGradient::conservative_chain_rule;
  if (name == "nodal_primitive")
    return ViscousGradient::nodal_primitive;
  throw std::runtime_error("Unknown viscous gradient method: " + name);
}

void Transport::prepare_into(const Primitive &v, TransportView out, bool restore, bool probe) const
{
  const unsigned ns = out.ns;
  const auto &sp = mechanism.all_species();
  const auto &constant = physics.properties();
  if (constant.enabled)
  {
    out.data[0] = constant.viscosity;
    out.data[1] = constant.conductivity;
    std::fill_n(out.a(), ns, 0.);
    std::fill_n(out.h(), ns, constant.energy_offset + constant.cp * v.T);
  }
  else
  {
    if (restore)
      mechanism.set_TDY(v.T, v.rho, v.Y, probe);
    auto &gas = mechanism.thermo();
    auto &tr = mechanism.transport();
    out.data[0] = tr.viscosity();
    out.data[1] = tr.thermalConductivity();
    diffusion_workspace.resize(ns);
    tr.getMixDiffCoeffs(diffusion_workspace.data());
    gas.getPartialMolarEnthalpies(out.h());
    for (unsigned k = 0; k < ns; ++k)
      out.h()[k] /= 1000 * sp[k].molecular_weight;
  }
  double invW = 0;
  for (unsigned k = 0; k < ns; ++k)
    invW += v.Y[k] / sp[k].molecular_weight;
  const double W = 1 / invW;
  for (unsigned d = 0; d < 3; ++d)
    out.Z()[d] = v.velocity[d];
  out.Z()[3] = v.T;
  for (unsigned k = 0; k < ns; ++k)
  {
    out.Y()[k] = v.Y[k];
    if (k + 1 < ns)
      out.Z()[4 + k] = W * v.Y[k] / sp[k].molecular_weight;
    if (!constant.enabled)
      out.a()[k] = v.rho * sp[k].molecular_weight / W * diffusion_workspace[k];
  }
}

void Transport::map_gradient(const double *U, double cv, TransportView point, const double *grad,
                             double *mapped, State &dY) const
{
  const unsigned ns = point.ns, nc = ns + 4, nz = ns + 3;
  const double rho = U[0], *v = point.Z();
  const double kinetic = .5 * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]), e = U[4] / rho - kinetic;
  dY.resize(ns);
  const auto &sp = mechanism.all_species();
  const bool constant = physics.properties().enabled;
  double W = 0;
  if (!constant)
  {
    double invW = 0;
    for (unsigned k = 0; k < ns; ++k) invW += point.Y()[k] / sp[k].molecular_weight;
    W = 1 / invW;
  }
  for (unsigned j = 0; j < 3; ++j)
  {
    const double *g = grad + j * nc;
    double *z = mapped + j * nz;
    const double drho = g[0];
    for (unsigned i = 0; i < 3; ++i)
      z[i] = (g[1 + i] - v[i] * drho) / rho;
    double de = g[4] - (e - kinetic) * drho;
    for (unsigned i = 0; i < 3; ++i)
      de -= v[i] * g[1 + i];
    de /= rho;
    if (constant)
    {
      z[3] = de / cv;
      std::fill_n(z + 4, ns - 1, 0.);
      continue;
    }
    std::fill(dY.begin(), dY.end(), 0.);
    for (unsigned k = 0; k + 1 < ns; ++k)
    {
      dY[k] = (g[5 + k] - point.Y()[k] * drho) / rho;
      dY.back() -= dY[k];
    }
    double composition = 0, ds = 0;
    for (unsigned k = 0; k < ns; ++k)
    {
      composition += (point.h()[k] - physics.species_gas_constant(k) * v[3]) * dY[k];
      ds += dY[k] / sp[k].molecular_weight;
    }
    z[3] = (de - composition) / cv;
    for (unsigned k = 0; k + 1 < ns; ++k)
      z[4 + k] = W * (dY[k] / sp[k].molecular_weight - point.Z()[4 + k] * ds);
  }
}

void Transport::fluxes_into(TransportView point, const double *grad,
                            const std::array<double *, 3> &G) const
{
  const unsigned ns = point.ns, nz = ns + 3, nc = ns + 4;
  const double trace = grad[0] + grad[nz + 1] + grad[2 * nz + 2];
  for (unsigned d = 0; d < 3; ++d)
  {
    std::fill_n(G[d], nc, 0.);
    for (unsigned i = 0; i < 3; ++i)
    {
      const double stress = point.viscosity() *
                            (grad[d * nz + i] + grad[i * nz + d] - (i == d ? 2. / 3 * trace : 0.));
      G[d][1 + i] = stress;
      G[d][4] += point.Z()[i] * stress;
    }
    G[d][4] += point.conductivity() * grad[d * nz + 3];
    if (physics.properties().enabled)
      continue;
    double correction = 0;
    for (unsigned l = 0; l + 1 < ns; ++l)
      correction += (point.a()[l] - point.a()[ns - 1]) * grad[d * nz + 4 + l];
    for (unsigned k = 0; k + 1 < ns; ++k)
    {
      const double f = point.a()[k] * grad[d * nz + 4 + k] - point.Y()[k] * correction;
      G[d][5 + k] = f;
      G[d][4] += (point.h()[k] - point.h()[ns - 1]) * f;
    }
  }
}

void Transport::add_tensor_product(TransportView point, unsigned d, unsigned j, const double *z,
                                   double factor, double *result) const
{
  for (unsigned i = 0; i < 3; ++i)
  {
    const double stress =
        factor * point.viscosity() *
        ((d == j ? z[i] : 0.) + (i == j ? z[d] : 0.) - (i == d ? 2. / 3 * z[j] : 0.));
    result[1 + i] += stress;
    result[4] += point.Z()[i] * stress;
  }
  if (d != j)
    return;
  result[4] += factor * point.conductivity() * z[3];
  if (physics.properties().enabled)
    return;
  double correction = 0;
  for (unsigned l = 0; l + 1 < point.ns; ++l)
    correction += (point.a()[l] - point.a()[point.ns - 1]) * z[4 + l];
  for (unsigned k = 0; k + 1 < point.ns; ++k)
  {
    const double f = point.a()[k] * z[4 + k] - point.Y()[k] * correction;
    result[5 + k] += factor * f;
    result[4] += factor * (point.h()[k] - point.h()[point.ns - 1]) * f;
  }
}

TransportPoint Transport::evaluate(const State &U, const Gradient &grad, bool probe,
                                   const Primitive *cached_primitive, bool build_matrices) const
{
  const unsigned ns = mechanism.n_species(), nc = ns + 4, nz = ns + 3;
  for (const auto &g : grad)
    if (g.size() != nc)
      throw std::runtime_error("Transport gradient size mismatch");
  const auto v =
      cached_primitive ? *cached_primitive : physics.primitive(U, probe ? 1e-4 : 1e-12, probe);
  const auto &constant = physics.properties();
  if (cached_primitive && !constant.enabled)
    mechanism.set_TDY(v.T, v.rho, v.Y, probe);
  const auto &sp = mechanism.all_species();
  TransportPoint out;
  State D(ns), h(ns), X(ns), a(ns);
  if (constant.enabled)
  {
    out.viscosity = constant.viscosity;
    out.conductivity = constant.conductivity;
    // The constant gas carries passive composition labels; no molecular
    // species diffusion or composition-dependent energy is introduced.
    std::fill(h.begin(), h.end(), constant.energy_offset + constant.cp * v.T);
  }
  else
  {
    auto &gas = mechanism.thermo();
    auto &tr = mechanism.transport();
    out.viscosity = tr.viscosity();
    out.conductivity = tr.thermalConductivity();
    tr.getMixDiffCoeffs(D.data());
    gas.getPartialMolarEnthalpies(h.data());
    for (unsigned k = 0; k < ns; ++k)
      h[k] /= 1000 * sp[k].molecular_weight;
  }
  double invW = 0;
  for (unsigned k = 0; k < ns; ++k)
  {
    invW += v.Y[k] / sp[k].molecular_weight;
  }
  const double W = 1 / invW;
  out.mass_fractions = v.Y;
  out.Z.assign(nz, 0);
  for (unsigned d = 0; d < 3; ++d)
    out.Z[d] = v.velocity[d];
  out.Z[3] = v.T;
  for (unsigned k = 0; k < ns; ++k)
  {
    X[k] = W * v.Y[k] / sp[k].molecular_weight;
    a[k] = v.rho * sp[k].molecular_weight / W * D[k];
    if (k + 1 < ns)
      out.Z[4 + k] = X[k];
  }
  out.diffusion_a = a;
  out.enthalpy = h;
  const double kinetic = .5 * dot(v.velocity, v.velocity), e = U[4] / v.rho - kinetic;
  for (unsigned j = 0; j < 3; ++j)
  {
    out.Zgradient[j].assign(nz, 0);
    const double drho = grad[j][0];
    State dY(ns, 0);
    for (unsigned i = 0; i < 3; ++i)
      out.Zgradient[j][i] = (grad[j][1 + i] - v.velocity[i] * drho) / v.rho;
    for (unsigned k = 0; k + 1 < ns; ++k)
    {
      dY[k] = (grad[j][5 + k] - v.Y[k] * drho) / v.rho;
      dY.back() -= dY[k];
    }
    double de = grad[j][4] - (e - kinetic) * drho;
    for (unsigned i = 0; i < 3; ++i)
      de -= v.velocity[i] * grad[j][1 + i];
    de /= v.rho;
    double composition = 0, ds = 0;
    for (unsigned k = 0; k < ns; ++k)
    {
      composition += (h[k] - physics.species_gas_constant(k) * v.T) * dY[k];
      ds += dY[k] / sp[k].molecular_weight;
    }
    out.Zgradient[j][3] = (de - composition) / v.cv;
    for (unsigned k = 0; k + 1 < ns; ++k)
      out.Zgradient[j][4 + k] = W * (dY[k] / sp[k].molecular_weight - X[k] * ds);
  }
  if (build_matrices)
  {
    out.B = std::make_unique<TransportPoint::Tensor>();
    for (unsigned d = 0; d < 3; ++d)
      for (unsigned j = 0; j < 3; ++j)
      {
        auto &B = (*out.B)[d][j];
        B.reinit(nc, nz);
        for (unsigned i = 0; i < 3; ++i)
          for (unsigned l = 0; l < 3; ++l)
          {
            const double b =
                out.viscosity * ((i == l && j == d ? 1. : 0.) + (d == l && j == i ? 1. : 0.) -
                                 (i == d && j == l ? 2. / 3 : 0.));
            B(1 + i, l) = b;
            B(4, l) += v.velocity[i] * b;
          }
        if (d == j)
        {
          B(4, 3) = out.conductivity;
          for (unsigned k = 0; k + 1 < ns; ++k)
            for (unsigned l = 0; l + 1 < ns; ++l)
            {
              const double H = (k == l ? a[k] : 0) + v.Y[k] * (a.back() - a[l]);
              B(5 + k, 4 + l) = H;
              B(4, 4 + l) += (h[k] - h.back()) * H;
            }
        }
      }
  }
  for (unsigned d = 0; d < 3; ++d)
  {
    out.G[d].assign(nc, 0);
    for (unsigned j = 0; j < 3; ++j)
      add_tensor_product(out, d, j, out.Zgradient[j], 1., out.G[d]);
  }
  return out;
}

void Transport::add_tensor_product(const TransportPoint &point, unsigned d, unsigned j,
                                   const State &z, double factor, State &result) const
{
  const unsigned ns = point.mass_fractions.size();
  for (unsigned i = 0; i < 3; ++i)
  {
    const double stress =
        factor * point.viscosity *
        ((d == j ? z[i] : 0.) + (i == j ? z[d] : 0.) - (i == d ? 2. / 3. * z[j] : 0.));
    result[1 + i] += stress;
    result[4] += point.Z[i] * stress;
  }
  if (d != j)
    return;
  result[4] += factor * point.conductivity * z[3];
  for (unsigned k = 0; k + 1 < ns; ++k)
  {
    double flux = 0;
    for (unsigned l = 0; l + 1 < ns; ++l)
      flux += ((k == l ? point.diffusion_a[k] : 0.) +
               point.mass_fractions[k] * (point.diffusion_a.back() - point.diffusion_a[l])) *
              z[4 + l];
    result[5 + k] += factor * flux;
    result[4] += factor * (point.enthalpy[k] - point.enthalpy.back()) * flux;
  }
}
double Transport::max_diffusivity(const State &U) const
{
  return max_diffusivity(physics.primitive(U), false);
}
double Transport::max_diffusivity(const Primitive &v, bool restore) const
{
  const auto &constant = physics.properties();
  if (constant.enabled)
    return std::max(4 * constant.viscosity / (3 * v.rho), constant.conductivity / (v.rho * v.cv));
  const unsigned ns = mechanism.n_species();
  if (restore)
    mechanism.set_TDY(v.T, v.rho, v.Y);
  auto &tr = mechanism.transport();
  const double mu = tr.viscosity(), conductivity = tr.thermalConductivity();
  double bound = std::max(4 * mu / (3 * v.rho), conductivity / (v.rho * v.cv));
  diffusion_workspace.resize(ns);
  bound_a_workspace.resize(ns);
  bound_x_workspace.resize(ns);
  auto &D = diffusion_workspace;
  auto &a = bound_a_workspace;
  auto &X = bound_x_workspace;
  tr.getMixDiffCoeffs(D.data());
  double invW = 0;
  for (unsigned k = 0; k < ns; ++k)
    invW += v.Y[k] / mechanism.all_species()[k].molecular_weight;
  const double W = 1 / invW;
  for (unsigned k = 0; k < ns; ++k)
  {
    const double wk = mechanism.all_species()[k].molecular_weight;
    a[k] = v.rho * wk / W * D[k];
    X[k] = W * v.Y[k] / wk;
  }
  const auto H = [&](unsigned k, unsigned l)
  { return (k == l ? a[k] : 0.) + v.Y[k] * (a.back() - a[l]); };
  for (unsigned k = 0; k + 1 < ns; ++k)
  {
    double row = 0;
    for (unsigned l = 0; l + 1 < ns; ++l)
    {
      double dR = 0, sum = 0;
      for (unsigned j = 0; j + 1 < ns; ++j)
      {
        const double dY = H(j, l) / v.rho;
        dR += physics.species_gas_constant(j) * dY;
        sum += dY;
      }
      dR -= physics.species_gas_constant(ns - 1) * sum;
      row += std::abs((physics.species_gas_constant(k) * H(k, l) / v.rho - X[k] * dR) / v.R);
    }
    bound = std::max(bound, row);
  }
  if (!(bound >= 0 && std::isfinite(bound)))
    throw std::runtime_error("Invalid transport bound");
  return bound;
}
} // namespace reactive
