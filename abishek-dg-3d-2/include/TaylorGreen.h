#pragma once
#include "Types.h"
#include <string>

namespace reactive
{
struct TaylorGreenSettings
{
  double length_scale = 1e-3, velocity_scale = 1, reference_density = 1;
  std::string thermodynamics = "uniform_temperature";
};
Velocity taylor_green_velocity(const Point &, const TaylorGreenSettings &);
double taylor_green_pressure(const Point &, double mean_pressure, const TaylorGreenSettings &);
} // namespace reactive
