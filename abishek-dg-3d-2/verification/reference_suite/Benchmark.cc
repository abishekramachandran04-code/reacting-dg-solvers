// Uniform constant-volume validation against Cantera's independent CVODES solver.
#include "TimeIntegrator.h"
#include <cantera/base/Solution.h>
#include <cantera/thermo/ThermoPhase.h>
#include <cantera/zeroD/IdealGasReactor.h>
#include <cantera/zeroD/ReactorNet.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>

int main(int argc, char **argv)
{
  using namespace reactive;
  parallel::Session mpi(argc, argv);
  try
  {
    if (argc != 7)
      throw std::runtime_error(
          "Usage: reactive_3d_reactor_reference mechanism integrator degree dt steps output.csv");
    Mechanism m;
    m.load(argv[1]);
    Physics gas(m);
    Boundary boundary(gas);
    const auto method = parse_time_method(argv[2]);
    const unsigned degree = std::stoul(argv[3]);
    const double dt = std::stod(argv[4]);
    const unsigned steps = std::stoul(argv[5]);
    if (!(dt > 0) || !steps || degree > 6)
      throw std::runtime_error("Invalid reactor controls");
    auto solution = Cantera::newSolution(argv[1], "", "mixture-averaged");
    auto phase = solution->thermo();
    phase->setState_TPX(1300, 101325, "H2:2,O2:1,N2:3.76");
    State Y(m.n_species());
    phase->getMassFractions(Y.data());
    const double rho = phase->density();
    const auto U = gas.conservative(rho, {{7, 9, -5}}, 1300, Y);
    auto reactor = std::make_shared<Cantera::IdealGasReactor>(solution, false);
    reactor->setEnergyEnabled(true);
    Cantera::ReactorNet reference(reactor);
    reference.setTolerances(1e-12, 1e-20);
    MeshSettings mesh;
    mesh.upper = Point(.001, .001, .001);
    DGOperator op(gas, boundary, degree, mesh);
    DGOperator::Vector u;
    op.project_initial(u, [&](const Point &) { return U; });
    TimeIntegrator rk(op, method);
    std::ofstream out;
    if (parallel::rank() == 0)
    {
      out.open(argv[6]);
      out.exceptions(std::ios::badbit | std::ios::failbit);
      out << std::setprecision(17) << "time,T_dg,T_cantera,max_Y_error\n";
    }
    for (unsigned step = 1; step <= steps; ++step)
    {
      const double t = step * dt;
      rk.step(u, (step - 1) * dt, dt);
      reference.advance(t);
      const auto point = gas.primitive(op.sample(u, 0, Point(.5, .5, .5)));
      State exact(Y.size());
      phase->getMassFractions(exact.data());
      double error = 0;
      for (unsigned k = 0; k < Y.size(); ++k)
        error = std::max(error, std::abs(point.Y[k] - exact[k]));
      error = parallel::maximum(error);
      if (parallel::rank() == 0)
        out << t << ',' << point.T << ',' << phase->temperature() << ',' << error << '\n';
    }
    return 0;
  }
  catch (const std::exception &e)
  {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
