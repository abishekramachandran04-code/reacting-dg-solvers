#include "Boundary.h"
#include <cmath>
#include <stdexcept>

namespace reactive
{
Velocity Boundary::normal(unsigned f)
{
  Velocity n{};
  n.at(f / 2) = f % 2 ? 1 : -1;
  return n;
}
State Boundary::reference(unsigned face, const Point &x, double t) const
{
  const auto &b = faces.at(face);
  State U = b.data ? b.data(x, t) : b.state;
  if (U.empty())
    throw std::runtime_error("Boundary reference state is missing");
  return U;
}
State Boundary::ghost(const State &U, unsigned f, const Point &x, double t) const
{
  const auto type = faces.at(f).fluid;
  const auto n = normal(f);
  if (type == BoundaryType::extrapolate)
    return U;
  const auto in = physics.primitive(U);
  const double un = dot(in.velocity, n);
  if (type == BoundaryType::slip_wall)
  {
    auto V = U;
    for (unsigned d = 0; d < 3; ++d)
      V[1 + d] -= 2 * in.rho * un * n[d];
    return V;
  }
  const State ref = reference(f, x, t);
  if (type == BoundaryType::prescribed)
    return ref;
  if (type == BoundaryType::pressure_outlet)
    return physics.pressure_outlet(U, ref, n);
  const auto r = physics.primitive(ref);
  if (un >= in.c)
    return U;
  if (un <= -in.c)
    return ref;
  // Normal characteristic extension of the campaign boundary. Convected
  // entropy, composition and tangential velocity enter only under backflow.
  const double impedance = r.rho * r.c, du = un - dot(r.velocity, n);
  const double plus = (in.p - r.p) + impedance * du, minus = (in.p - r.p) - impedance * du;
  const double ap = un + in.c > 0 ? plus : 0, am = un - in.c > 0 ? minus : 0;
  const double pressure = r.p + .5 * (ap + am),
               velocity = dot(r.velocity, n) + (ap - am) / (2 * impedance);
  const auto &base = un < 0 ? r : in;
  const double entropy_density = un < 0 ? 0 : (in.rho - r.rho) - (in.p - r.p) / (r.c * r.c);
  const double rho = r.rho + entropy_density + (pressure - r.p) / (r.c * r.c);
  auto v = base.velocity;
  const double old = dot(v, n);
  for (unsigned d = 0; d < 3; ++d)
    v[d] += (velocity - old) * n[d];
  return physics.conservative_from_pressure(rho, v, pressure, base.Y);
}
} // namespace reactive
