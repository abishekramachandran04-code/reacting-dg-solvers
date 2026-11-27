#pragma once
#include "Physics.h"
#include <functional>

namespace reactive
{
enum class BoundaryType
{
  extrapolate,
  prescribed,
  characteristic,
  pressure_outlet,
  slip_wall
};
enum class TransportBoundary
{
  zero_flux,
  extrapolate,
  prescribed
};
struct BoundaryCondition
{
  BoundaryType fluid = BoundaryType::extrapolate;
  TransportBoundary viscous = TransportBoundary::zero_flux;
  State state;
  std::function<State(const Point &, double)> data;
};
class Boundary
{
public:
  explicit Boundary(const Physics &p) : physics(p) {}
  std::array<BoundaryCondition, 6> faces;
  State reference(unsigned face, const Point &, double time) const;
  State ghost(const State &, unsigned face, const Point &, double time) const;
  static Velocity normal(unsigned face);

private:
  const Physics &physics;
};
} // namespace reactive
