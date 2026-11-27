#include "TestSupport.h"
#include "Parameters.h"
#include "InitialCondition.h"
#include "TaylorGreenDiagnostics.h"
#include <cantera/thermo/ThermoPhase.h>
#include <cantera/transport/Transport.h>
#include <filesystem>

namespace reactive::tests
{
void taylor_green(const Mechanism &parent)
{
  // The public LF selector must use the existing local LF/Rusanov formula.
  Physics original(parent, false);
  const auto mix = mixture(parent, true);
  const auto L = original.conservative(.4, {{17, -2, 7}}, 1250, mix),
             R = original.conservative(.6, {{-3, 9, -4}}, 1300, mix);
  const Velocity n{{.6, 0, .8}};
  const auto l = original.primitive(L), r = original.primitive(R);
  const auto FL = original.physical_flux(L, n), FR = original.physical_flux(R, n);
  const auto lf = original.numerical_flux(L, R, n, FluxType::lf),
             hllc = original.numerical_flux(L, R, n);
  const double speed =
      std::max(std::abs(dot(l.velocity, n)) + l.c, std::abs(dot(r.velocity, n)) + r.c);
  double difference = 0;
  for (unsigned k = 0; k < L.size(); ++k)
  {
    close(lf[k], .5 * (FL[k] + FR[k] - speed * (R[k] - L[k])), 2e-10, "LF selector formula");
    difference = std::max(difference, std::abs(lf[k] - hllc[k]));
  }
  require(difference > 1e-3, "LF and HLLC did not select different numerical fluxes");
  const auto root = std::filesystem::absolute(parent.yaml_file()).parent_path().parent_path();
  for (const auto *family : {"low_mach_lf", "low_mach_hllc", "compressible_hllc", "reacting_hllc"})
    for (unsigned count : {32u, 64u})
    {
      Parameters p;
      p.read((root / "cases/tgv" / (std::string(family) + "_" + std::to_string(count) + ".prm"))
                 .string());
      require(p.method == TimeMethod::ssprk3 && p.mesh.cells[0] == count && p.degree == 1,
              "TGV laptop case dimensions/method");
      require(!p.snapshots && !p.csv_snapshots, "TGV should default to history-only output");
      Mechanism m;
      m.load((root / p.mechanism).string());
      Physics gas(m, p.reacting);
      if (!p.profile.empty())
        p.profile = (root / p.profile).string();
      auto &phase = m.thermo();
      phase.setState_TPY(p.temperature, p.pressure, p.composition);
      const double rho = phase.density(), c = phase.soundSpeed(), mu = m.transport().viscosity();
      close(rho * p.tgv.velocity_scale * p.tgv.length_scale / mu, 1600, 2e-10,
            "TGV physical Reynolds number");
      close(p.tgv.velocity_scale / c, std::string(family).find("low_mach") == 0 ? .1 : .5, 2e-12,
            "TGV physical reference Mach");
      InitialCondition field(p, m, gas);
      const double pi = std::acos(-1.), length = p.tgv.length_scale;
      const Point x(pi * length / 4, pi * length / 3, pi * length / 6);
      const auto U = field(x);
      const auto v = gas.primitive(U);
      const auto velocity = taylor_green_velocity(x, p.tgv);
      for (unsigned d = 0; d < 3; ++d)
        close(v.velocity[d], velocity[d], 2e-12, "3D TGV velocity field");
      close(v.p, taylor_green_pressure(x, p.pressure, p.tgv), 2e-10,
            "TGV pressure perturbation/EOS");
      if (!p.reacting)
        close(v.T, p.temperature, 2e-10, "Uniform-temperature TGV density initialization");
      for (unsigned axis = 0; axis < 3; ++axis)
      {
        auto a = x, b = x;
        a[axis] = p.mesh.lower[axis];
        b[axis] = p.mesh.upper[axis];
        const auto A = field(a), B = field(b);
        double error = 0;
        for (unsigned k = 0; k < A.size(); ++k)
          error = std::max(error,
                           std::abs(A[k] - B[k]) / std::max({1., std::abs(A[k]), std::abs(B[k])}));
        require(error < 3e-12, "Periodic TGV initial traces");
      }
      if (p.reacting)
      {
        const auto hot = gas.primitive(field(Point(1.25 * pi * length, pi * length, pi * length)));
        require(hot.T > 1000, "Reacting profile lacks a hot equilibrium interface");
        require(gas.has_chemistry(), "Reacting TGV disabled chemistry");
      }
      if (count == 64)
        continue; // Both file resolutions are checked; time-step only tiny meshes.
      auto tiny = p.mesh;
      const unsigned cells = p.reacting ? 8 : 4;
      tiny.cells = {{cells, cells, cells}};
      Boundary boundary(gas);
      Transport transport(m, gas);
      DGOperator op(gas, boundary, 1, tiny, &transport, 4, p.flux);
      DGOperator::Vector solution;
      op.project_initial(solution, [&](const Point &q) { return field(q); });
      op.enforce_positivity(solution);
      TimeIntegrator rk(op, TimeMethod::ssprk3);
      const auto limits = rk.timestep_limits(solution);
      require(limits.combined > 0 && std::isfinite(limits.combined),
              "TGV explicit timestep estimate");
      const auto before = op.integral(solution);
      const double dt = std::min(1e-13, .1 * limits.combined);
      for (unsigned step = 0; step < 3; ++step)
        rk.step(solution, step * dt, dt);
      const auto after = op.integral(solution);
      close(before[0], after[0], 1e-12, "TGV mass conservation");
      close(before[4], after[4], 1e-12, "TGV formation-inclusive energy conservation");
      require(!op.implicit_stage_storage_allocated(),
              "SSPRK3 allocated implicit Newton/LU stage storage");
      const auto stats = rk.last_step_statistics();
      require(stats.implicit.newton_iterations == 0 && stats.implicit.preconditioner_builds == 0,
              "TGV used an implicit solve");
      const auto diagnostic = taylor_green_statistics(op, m, solution);
      require(diagnostic.kinetic_energy > 0 && diagnostic.enstrophy > 0 &&
                  diagnostic.min_density > 0 && std::isfinite(diagnostic.heat_release),
              "TGV physical diagnostics");
    }
}
} // namespace reactive::tests
