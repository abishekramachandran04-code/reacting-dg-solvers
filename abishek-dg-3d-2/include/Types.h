#pragma once
#include "Mechanism.h"
#include <deal.II/base/point.h>
#include <array>

namespace reactive
{
constexpr unsigned dimension = 3, momentum_begin = 1, energy_index = 4, species_begin = 5;
using Point = dealii::Point<3>;
using Velocity = std::array<double, 3>;
using Gradient = std::array<State, 3>; // derivative direction, conservative component
inline double dot(const Velocity &a, const Velocity &b)
{
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
} // namespace reactive
