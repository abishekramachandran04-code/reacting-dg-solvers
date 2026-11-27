#include "TestSupport.h"
#include <cantera/base/Solution.h>
#include <cantera/kinetics/Kinetics.h>
#include <cantera/thermo/ThermoPhase.h>
namespace reactive::tests
{
void cantera(const Mechanism &m)
{
  Physics p(m);
  auto ref = Cantera::newSolution(m.yaml_file(), "", "mixture-averaged");
  auto gas = ref->thermo();
  const auto Y = mixture(m, true);
  for (double T : {400., 1200., 2400.})
  {
    gas->setMassFractions(Y.data());
    gas->setState_TP(T, 202650);
    const auto U = p.conservative(gas->density(), {{11, 13, -19}}, T, Y);
    const auto v = p.primitive(U);
    close(v.p, 202650, 1e-9, "Cantera pressure");
    close(v.c, gas->soundSpeed(), 1e-9, "Cantera sound speed");
    close(U[4] / U[0], gas->intEnergy_mass() + .5 * (121 + 169 + 361), 1e-9,
          "Formation and 3D kinetic energy");
    State omega(Y.size());
    ref->kinetics()->getNetProductionRates(omega.data());
    const auto source = p.chemistry(U);
    for (unsigned k = 0; k + 1 < Y.size(); ++k)
      close(source[5 + k], omega[k] * gas->molecularWeight(k), 1e-9, "Cantera source units");
  }
  const auto U = p.conservative(.4, {{5, 7, 9}}, 1300, Y), J = p.chemistry_jacobian(U);
  const unsigned ns = Y.size() - 1;
  double error = 0, scale = 0;
  for (unsigned l = 0; l < ns; ++l)
  {
    const double eps = 1e-6 * std::max(std::abs(U[5 + l]), 1e-6 * U[0]);
    auto plus = U, minus = U;
    plus[5 + l] += eps;
    minus[5 + l] -= eps;
    const auto fp = p.chemistry(plus, true), fm = p.chemistry(minus, true);
    for (unsigned k = 0; k < ns; ++k)
    {
      const double fd = (fp[5 + k] - fm[5 + k]) / (2 * eps);
      error = std::max(error, std::abs(fd - J[k * ns + l]));
      scale = std::max(scale, std::abs(fd));
    }
  }
  require(error / std::max(1., scale) < 3e-5, "Constant-energy Cantera Jacobian chain rule");
}
} // namespace reactive::tests
