#include "TaylorGreen.h"
#include <cmath>
namespace reactive
{
Velocity taylor_green_velocity(const Point &p, const TaylorGreenSettings &s)
{
  const double x = p[0] / s.length_scale, y = p[1] / s.length_scale, z = p[2] / s.length_scale;
  return {{s.velocity_scale * std::sin(x) * std::cos(y) * std::cos(z),
           -s.velocity_scale * std::cos(x) * std::sin(y) * std::cos(z), 0}};
}
double taylor_green_pressure(const Point &p, double p0, const TaylorGreenSettings &s)
{
  const double x = 2 * p[0] / s.length_scale, y = 2 * p[1] / s.length_scale,
               z = 2 * p[2] / s.length_scale;
  return p0 + s.reference_density * s.velocity_scale * s.velocity_scale / 16 *
                  (std::cos(x) + std::cos(y)) * (std::cos(z) + 2);
}
} // namespace reactive
