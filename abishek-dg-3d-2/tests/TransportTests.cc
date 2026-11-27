#include "TestSupport.h"
#include <cantera/thermo/ThermoPhase.h>
#include <cantera/transport/Transport.h>
namespace reactive::tests
{
void transport(const Mechanism &m)
{
  Physics p(m, false);
  Transport tr(m, p);
  const auto Y = mixture(m, true);
  const Velocity u{{11, 13, 17}};
  const auto U = p.conservative(.6, u, 1300, Y);
  auto grad = zero_gradient(U.size());
  grad[1][1] = -.6 * 7;
  grad[0][2] = .6 * 7;
  grad[1][4] = u[0] * grad[1][1];
  grad[0][4] = u[1] * grad[0][2];
  const auto rotation = tr.evaluate(U, grad);
  for (const auto &G : rotation.G)
    for (double g : G)
      close(g, 0, 1e-9, "Rigid rotation has viscous flux");
  grad = zero_gradient(U.size());
  grad[1][1] = .6 * 5;
  grad[1][4] = u[0] * grad[1][1];
  const auto shear = tr.evaluate(U, grad);
  close(shear.G[1][1], 5 * shear.viscosity, 1e-12, "Transverse shear stress");
  close(shear.G[0][2], 5 * shear.viscosity, 1e-12, "Symmetric shear stress");
  close(shear.G[1][4], u[0] * 5 * shear.viscosity, 1e-10, "Shear work energy flux");
  grad = zero_gradient(U.size());
  const double Tx = 1e4;
  State dY(Y.size(), 0);
  dY[0] = .03;
  dY[1] = -.01;
  dY.back() = -.02;
  double de = p.primitive(U).cv * Tx;
  for (unsigned k = 0; k < Y.size(); ++k)
    de += p.species_internal_energy(k, 1300) * dY[k];
  grad[2][4] = U[0] * de;
  for (unsigned k = 0; k + 1 < Y.size(); ++k)
    grad[2][5 + k] = U[0] * dY[k];
  const auto point = tr.evaluate(U, grad);
  close(point.Zgradient[2][3], Tx, 1e-10, "Formation energy temperature gradient");
  State D(Y.size()), h(Y.size());
  m.transport().getMixDiffCoeffs(D.data());
  m.thermo().getPartialMolarEnthalpies(h.data());
  double sumX = 0, rawsum = 0, energy = point.conductivity * Tx;
  State raw(Y.size());
  for (unsigned k = 0; k + 1 < Y.size(); ++k)
    sumX += point.Zgradient[2][4 + k];
  for (unsigned k = 0; k < Y.size(); ++k)
  {
    const double dx = k + 1 < Y.size() ? point.Zgradient[2][4 + k] : -sumX;
    raw[k] = U[0] * 1000 * m.all_species()[k].molecular_weight / m.thermo().meanMolecularWeight() *
             D[k] * dx;
    rawsum += raw[k];
  }
  double total = 0;
  for (unsigned k = 0; k < Y.size(); ++k)
  {
    const double corrected = raw[k] - Y[k] * rawsum;
    total += corrected;
    if (k + 1 < Y.size())
      close(point.G[2][5 + k], corrected, 1e-11, "Mixture diffusion correction");
    energy += h[k] / (1000 * m.all_species()[k].molecular_weight) * corrected;
  }
  close(total, 0, 1e-12, "Species diffusion mass closure");
  close(point.G[2][4], energy, 1e-10, "Formation enthalpy diffusion energy");
  // The explicit compact tensor action must agree with the assembled tensor
  // retained for Newton/Krylov preconditioning, including all cross stresses.
  State jump(point.Z.size());
  for (unsigned l = 0; l < jump.size(); ++l)
    jump[l] = .17 * std::sin(l + 1.);
  for (unsigned d = 0; d < 3; ++d)
    for (unsigned j = 0; j < 3; ++j)
    {
      State compact(U.size(), 0);
      tr.add_tensor_product(point, d, j, jump, 1., compact);
      for (unsigned k = 0; k < U.size(); ++k)
      {
        double assembled = 0;
        for (unsigned l = 0; l < jump.size(); ++l)
          assembled += (*point.B)[d][j](k, l) * jump[l];
        close(compact[k], assembled, 2e-12, "Compact/assembled constitutive tensor mismatch");
      }
    }
  const auto compact = tr.evaluate(U, grad, false, nullptr, false);
  State packed(TransportView::size(Y.size())), input(3 * U.size()), mapped(3 * point.Z.size()),
      species;
  TransportView view{static_cast<unsigned>(Y.size()), packed.data()};
  tr.prepare_into(p.primitive(U), view, true);
  for (unsigned d = 0; d < 3; ++d)
    std::copy(grad[d].begin(), grad[d].end(), input.begin() + d * U.size());
  tr.map_gradient(U.data(), p.primitive(U).cv, view, input.data(), mapped.data(), species);
  std::array<State, 3> packed_flux;
  std::array<double *, 3> targets;
  for (unsigned d = 0; d < 3; ++d)
  {
    packed_flux[d].resize(U.size());
    targets[d] = packed_flux[d].data();
  }
  tr.fluxes_into(view, mapped.data(), targets);
  for (unsigned d = 0; d < 3; ++d)
  {
    for (unsigned l = 0; l < point.Z.size(); ++l)
      close(mapped[d * point.Z.size() + l], point.Zgradient[d][l], 2e-12,
            "Packed thermochemical gradient map");
    for (unsigned k = 0; k < U.size(); ++k)
      close(packed_flux[d][k], point.G[d][k], 2e-12, "Packed corrected mixture flux");
    for (unsigned j = 0; j < 3; ++j)
    {
      State action(U.size(), 0);
      tr.add_tensor_product(view, d, j, jump.data(), 1., action.data());
      for (unsigned k = 0; k < U.size(); ++k)
      {
        double expected = 0;
        for (unsigned l = 0; l < jump.size(); ++l)
          expected += (*point.B)[d][j](k, l) * jump[l];
        close(action[k], expected, 2e-12, "Packed/assembled mixture tensor action");
      }
    }
  }
  for (unsigned d = 0; d < 3; ++d)
  {
    require(!compact.B, "Explicit transport allocated constitutive matrices");
    for (unsigned k = 0; k < U.size(); ++k)
      close(compact.G[d][k], point.G[d][k], 2e-12, "Compact transport flux mismatch");
  }
  Physics frozen(m, false);
  frozen.use_constant_properties(350, .8, Y);
  Transport frozen_transport(m, frozen);
  const auto &coefficient = frozen.properties();
  const auto hot = frozen.conservative(.6, u, 1500, Y);
  auto direction = zero_gradient(hot.size());
  direction[2][1] = .6 * 5;
  direction[2][4] = .6 * (coefficient.cv * Tx + u[0] * 5);
  const auto evaluated = frozen_transport.evaluate(hot, direction);
  close(evaluated.viscosity, coefficient.viscosity, 1e-14, "Frozen viscosity");
  close(evaluated.conductivity, coefficient.conductivity, 1e-14, "Frozen conductivity");
  close(evaluated.Zgradient[2][3], Tx, 1e-12, "Constant-gas temperature gradient");
  close(evaluated.G[2][1], coefficient.viscosity * 5, 1e-12, "Constant-gas shear stress");
  close(evaluated.G[2][4], coefficient.conductivity * Tx + u[0] * coefficient.viscosity * 5, 1e-12,
        "Constant-gas heat flux and stress work");
  for (unsigned k = 5; k < hot.size(); ++k)
    close(evaluated.G[2][k], 0, 1e-14, "Passive labels acquired molecular diffusion");
  // The result must not depend on the mutable Cantera state left by another user.
  m.set_TDY(2200, 2., mixture(m));
  const auto repeated = frozen_transport.evaluate(hot, direction);
  for (unsigned d = 0; d < 3; ++d)
    for (unsigned k = 0; k < hot.size(); ++k)
      close(repeated.G[d][k], evaluated.G[d][k], 1e-14,
            "Frozen transport read stale Cantera state");
  close(frozen_transport.max_diffusivity(hot),
        std::max(4 * coefficient.viscosity / (3 * .6),
                 coefficient.conductivity / (.6 * coefficient.cv)),
        1e-14, "Constant gas diffusion bound");
}
} // namespace reactive::tests
