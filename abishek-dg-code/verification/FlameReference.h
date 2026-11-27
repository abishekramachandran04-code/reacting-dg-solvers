#pragma once

#include "Mechanism.h"
#include "Physics.h"
#include <deal.II/base/quadrature.h>
#include <string>
#include <vector>

namespace reactive::verification
{
// A piecewise-linear interpolant in conservative variables.  Its knots are
// retained when constructing quadrature, so narrow reaction zones are not
// lost when a DG cell contains several reference points.
class FlameReference
{
public:
  FlameReference(const std::string &path,const Mechanism &mechanism,
                 const Physics &gas);
  State sample(double position) const;
  dealii::Quadrature<1> quadrature(double left,double right,
                                  unsigned int points_per_piece) const;
  const std::vector<double> &positions() const { return x; }
  const std::vector<State> &states() const { return U; }

private:
  std::vector<double> x;
  std::vector<State> U;
};
} // namespace reactive::verification
