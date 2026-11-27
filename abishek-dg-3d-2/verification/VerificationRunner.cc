// Spatial projection and periodic advection verification in an arbitrary axis.
#include "TimeIntegrator.h"
#include <cantera/thermo/ThermoPhase.h>
#include <cmath>
#include <iomanip>
#include <iostream>

int main(int argc, char **argv)
{
  using namespace reactive;
  parallel::Session mpi(argc, argv);
  try
  {
    if (argc != 6)
      throw std::runtime_error(
          "Usage: reactive_3d_verification mechanism degree cells_per_axis direction integrator");
    Mechanism m;
    m.load(argv[1]);
    Physics p(m, false);
    Boundary b(p);
    const unsigned degree = std::stoul(argv[2]), n = std::stoul(argv[3]), d = std::stoul(argv[4]);
    if (!n || d > 2 || degree > 6)
      throw std::runtime_error("Invalid spatial verification controls");
    auto &phase = m.thermo();
    phase.setState_TPX(900, 101325, "N2:1");
    State Y(m.n_species());
    phase.getMassFractions(Y.data());
    const double rho = phase.density();
    MeshSettings mesh;
    mesh.cells = {{n, n, n}};
    Velocity velocity{};
    velocity[d] = 100;
    DGOperator op(p, b, degree, mesh);
    DGOperator::Vector u;
    const auto exact = [&](const Point &x, double t)
    {
      return p.conservative_from_pressure(
          rho * (1 + .01 * std::sin(2 * std::acos(-1.) * (x[d] - 100 * t))), velocity, 101325, Y);
    };
    op.project_initial(u, [&](const Point &x) { return exact(x, 0); });
    TimeIntegrator rk(op, parse_time_method(argv[5]));
    double t = 0;
    const double end = 1e-6;
    while (t < end)
    {
      const double dt = std::min(end - t, rk.timestep_limits(u).combined);
      rk.step(u, t, dt);
      t += dt;
    }
    double error = 0;
    for (unsigned c = 0; c < op.n_cells(); ++c)
      for (const auto &q : op.element().speed)
      {
        const auto state = op.sample(u, c, q.point),
                   truth = exact(op.grid().point(op.first_global_cell() + c, q.point), t);
        error += op.grid().volume() * q.weight * std::pow(state[0] - truth[0], 2);
      }
    error = std::sqrt(parallel::sum(error));
    std::cout << std::setprecision(17) << "{\"degree\":" << degree << ",\"cells_per_axis\":" << n
              << ",\"direction\":" << d << ",\"density_L2\":" << error << "}\n";
    return 0;
  }
  catch (const std::exception &e)
  {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
