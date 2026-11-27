#include "TestSupport.h"
#include <cantera/base/Solution.h>
#include <cantera/thermo/ThermoPhase.h>
#include <cantera/zeroD/IdealGasReactor.h>
#include <cantera/zeroD/ReactorNet.h>
#include <iostream>
namespace reactive::tests
{
void integrators(const Mechanism &m)
{
  Physics p(m);
  Boundary b(p);
  const auto Y = mixture(m, true);
  const auto U = p.conservative(.4, {{7, 9, -5}}, 1300, Y);
  DGOperator op(p, b, 1, box());
  DGOperator::Vector initial;
  op.project_initial(initial, [&](const Point &) { return U; });
  const double end = 2e-8;
  auto reference_solution = Cantera::newSolution(m.yaml_file(), "", "mixture-averaged");
  auto phase = reference_solution->thermo();
  phase->setMassFractions(Y.data());
  phase->setState_TD(1300, .4);
  auto reactor = std::make_shared<Cantera::IdealGasReactor>(reference_solution, false);
  Cantera::ReactorNet reference(reactor);
  reference.setTolerances(1e-12, 1e-20);
  reference.advance(end);
  State reference_Y(Y.size());
  phase->getMassFractions(reference_Y.data());
  for (auto method :
       {TimeMethod::lserk2, TimeMethod::ssprk3, TimeMethod::imex_c, TimeMethod::imex_cd})
  {
    TimeIntegrator rk(op, method);
    double errors[2]{};
    for (unsigned refinement = 0; refinement < 2; ++refinement)
    {
      const unsigned steps = 2u << refinement;
      auto v = initial;
      for (unsigned i = 0; i < steps; ++i)
        rk.step(v, i * end / steps, end / steps);
      double error = 0;
      bool unchanged = true;
      for (unsigned c = 0; c < op.n_cells(); ++c)
        for (unsigned k = 0; k < op.n_components(); ++k)
          for (unsigned a = 0; a < op.basis_size(); ++a)
          {
            const auto j = op.index(c, k, a);
            if (k < 5)
              unchanged &= std::abs(v[j] - initial[j]) < 2e-14 * std::max(1., std::abs(initial[j]));
            else
              error = std::max(error, std::abs(v[j] - .4 * reference_Y[k - 5]));
          }
      require(unchanged, "Uniform reactor fluid invariants");
      errors[refinement] = parallel::maximum(error);
    }
    const double ratio = errors[0] / std::max(1e-18, errors[1]);
    std::cout << time_method_name(method) << " temporal error ratio=" << ratio << std::endl;
    require(ratio > (method == TimeMethod::lserk2 ? 3. : 5.),
            "Integrator temporal refinement order");
  }
  Physics inert(m, false);
  Transport tr(m, inert);
  Boundary bb(inert);
  DGOperator diff(inert, bb, 1, box(), &tr);
  DGOperator::Vector v;
  diff.project_initial(v, [&](const Point &x)
                       { return inert.conservative(.4, {{x[1] * 100, 0, 0}}, 1300, Y); });
  TimeIntegrator rk(diff, TimeMethod::imex_cd);
  rk.step(v, 0, 1e-8);
  const auto s = rk.last_step_statistics();
  require(s.implicit.preconditioner_builds == 1,
          "IMEX-CD did not reuse one macrostep preconditioner");
  require(s.implicit.jacobian_products > 0, "IMEX-CD did not use Jv");
}
} // namespace reactive::tests
