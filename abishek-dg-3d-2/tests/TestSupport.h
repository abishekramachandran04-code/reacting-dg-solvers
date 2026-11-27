#pragma once
#include "TimeIntegrator.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace reactive::tests
{
inline void require(bool ok, const std::string &message)
{
  parallel::collective(
      [&]
      {
        if (!ok)
          throw std::runtime_error(message);
      });
}
inline void close(double a, double b, double tol, const std::string &message)
{
  require(std::isfinite(a) && std::isfinite(b) &&
              std::abs(a - b) <= tol * std::max({1., std::abs(a), std::abs(b)}),
          message);
}
inline State mixture(const Mechanism &m, bool radicals = false)
{
  State Y(m.n_species(), 0);
  const auto set = [&](const std::string &name, double value)
  {
    for (unsigned k = 0; k < Y.size(); ++k)
      if (m.all_species()[k].name == name)
      {
        Y[k] = value;
        return;
      }
    throw std::runtime_error("Missing test species " + name);
  };
  set("H2", .02);
  set("O2", .2);
  if (radicals)
  {
    set("H2O", .01);
    for (const auto *name : {"H", "O", "OH", "HO2", "H2O2"})
      set(name, .0001);
  }
  double sum = 0;
  for (double y : Y)
    sum += y;
  Y.back() = 1 - sum;
  return Y;
}
inline MeshSettings box()
{
  MeshSettings s;
  s.cells = {{2, 2, 2}};
  s.upper = Point(.001, .0012, .0008);
  return s;
}
inline Gradient zero_gradient(unsigned nc)
{
  Gradient g;
  for (auto &v : g)
    v.assign(nc, 0);
  return g;
}
void physics(const Mechanism &);
void cantera(const Mechanism &);
void transport(const Mechanism &);
void mass(const Mechanism &);
void positivity(const Mechanism &);
void ching_positivity(const Mechanism &);
void archived_nonreacting_cell(const Mechanism &);
void dg_transport(const Mechanism &);
void chemistry(const Mechanism &);
void implicit(const Mechanism &);
void integrators(const Mechanism &);
void mpi(const Mechanism &);
void dimensional_reduction(const Mechanism &);
void taylor_green(const Mechanism &);
void gradient_options(const Mechanism &);
void overintegration(const Mechanism &);
void lifted_diagnostics(const Mechanism &);
} // namespace reactive::tests
