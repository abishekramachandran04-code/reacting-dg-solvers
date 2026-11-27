#include "TestSupport.h"
namespace reactive::tests
{
void physics(const Mechanism &m)
{
  Physics p(m);
  const auto Y = mixture(m);
  const Velocity u{{31, -17, 8}}, n{{.3, .4, std::sqrt(.75)}};
  const auto U = p.conservative(.8, u, 1300, Y);
  const auto v = p.primitive(U);
  close(v.T, 1300, 2e-10, "3D kinetic energy inversion");
  for (unsigned d = 0; d < 3; ++d)
    close(v.velocity[d], u[d], 1e-14, "Velocity recovery");
  const auto f = p.physical_flux(U, n), same = p.numerical_flux(U, U, n);
  const double un = dot(u, n);
  close(f[0], U[0] * un, 1e-13, "Normal mass flux");
  for (unsigned d = 0; d < 3; ++d)
    close(f[1 + d], U[1 + d] * un + v.p * n[d], 1e-13, "Normal momentum flux");
  close(f[4], (U[4] + v.p) * un, 1e-13, "Normal energy flux");
  for (unsigned k = 0; k < U.size(); ++k)
    close(f[k], same[k], 1e-14, "HLLC consistency");
  const auto r = p.conservative(.9, {{-7, 6, -2}}, 1100, Y);
  Velocity opposite = n;
  for (auto &x : opposite)
    x = -x;
  const auto lr = p.numerical_flux(U, r, n), rl = p.numerical_flux(r, U, opposite);
  for (unsigned k = 0; k < lr.size(); ++k)
    close(lr[k], -rl[k], 2e-11, "HLLC face orientation conservation");
  for (auto flux : {FluxType::lf, FluxType::hllc})
  {
    State packed(U.size()), star;
    Primitive check;
    const auto right = p.primitive(r);
    p.numerical_flux_into(U.data(), r.data(), v.p, v.c, right.p, right.c, n, flux, packed.data(),
                          star, check);
    const auto reference = p.numerical_flux(U, r, n, flux);
    for (unsigned k = 0; k < U.size(); ++k)
      close(packed[k], reference[k], 3e-12, "Packed arbitrary-normal numerical flux");
  }
  auto bad = U;
  bad[5] = -.001;
  require(!p.admissible(bad), "Negative species accepted");
  const auto source = p.chemistry(U);
  for (unsigned k = 0; k < 5; ++k)
    require(source[k] == 0, "Chemistry changes fluid variables");
  Boundary boundary(p);
  for (unsigned face = 0; face < 6; ++face)
  {
    boundary.faces[face].fluid = BoundaryType::slip_wall;
    const auto ghost = boundary.ghost(U, face, Point(), 0);
    const auto normal = Boundary::normal(face);
    const auto g = p.primitive(ghost);
    close(dot(g.velocity, normal), -dot(u, normal), 1e-13, "Slip wall normal reflection");
    close(ghost[4], U[4], 1e-14, "Slip wall energy");
  }
  Physics frozen(m, false);
  const auto reference = p.conservative(.8, u, 350, Y);
  const auto reference_primitive = p.primitive(reference);
  frozen.use_constant_properties(350, .8, Y);
  const auto &c = frozen.properties();
  close(c.cp / c.cv, reference_primitive.cp / reference_primitive.cv, 1e-13,
        "Frozen reference gamma");
  const auto calibrated = frozen.conservative(.8, u, 350, Y);
  for (unsigned k = 0; k < reference.size(); ++k)
    close(calibrated[k], reference[k], 1e-13, "Frozen reference energy/composition");
  const auto hot = frozen.conservative(1.3, u, 1500, Y);
  const auto vhot = frozen.primitive(hot);
  close(vhot.T, 1500, 1e-13, "Constant gas temperature inversion");
  close(vhot.p, 1.3 * c.R * 1500, 1e-13, "Constant ideal gas pressure");
  close(vhot.c * vhot.c, c.cp / c.cv * vhot.p / vhot.rho, 1e-13, "Constant ideal gas sound speed");
  close(vhot.cp, c.cp, 1e-14, "Heat capacity was not frozen");
  require(!frozen.has_chemistry(), "Constant gas enabled chemistry");
  bool rejected = false;
  try
  {
    p.use_constant_properties(350, .8, Y);
  }
  catch (const std::exception &)
  {
    rejected = true;
  }
  require(rejected, "Reacting constant-property gas was accepted");
  // Exact isentropic pressure outlet: this path must use the selected EOS.
  const auto outlet_reference = frozen.conservative_from_pressure(.8, u, .95 * vhot.p, Y);
  const auto outlet = frozen.primitive(frozen.pressure_outlet(hot, outlet_reference, n));
  close(outlet.p, .95 * vhot.p, 2e-13, "Constant pressure outlet target");
  close(outlet.p / std::pow(outlet.rho, c.cp / c.cv), vhot.p / std::pow(vhot.rho, c.cp / c.cv),
        2e-13, "Constant pressure outlet isentrope");
}
} // namespace reactive::tests
