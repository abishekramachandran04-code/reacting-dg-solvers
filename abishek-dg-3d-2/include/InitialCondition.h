#pragma once
#include "Parameters.h"
#include "Physics.h"
namespace reactive
{
class InitialCondition
{
public:
  InitialCondition(const Parameters &, const Mechanism &, const Physics &);
  State operator()(const Point &) const;

private:
  const Parameters &settings;
  const Physics &physics;
  State Y;
  double rho = 0;
  State coordinates;
  std::vector<State> profile;
  bool full_velocity = false;
  State profile_state(const State &) const;
  State sample_profile(double coordinate) const;
};
} // namespace reactive
