#pragma once
#include "DGOperator.h"
#include "TaylorGreen.h"
namespace reactive
{
struct TaylorGreenStatistics
{
  double kinetic_energy = 0, enstrophy = 0, viscous_dissipation = 0, pressure_dilatation = 0;
  double solenoidal_dissipation = 0, dilatational_dissipation = 0, heat_release = 0;
  double min_density = 0, max_mach = 0, min_temperature = 0, max_temperature = 0;
  double enstrophy_lifted = 0, enstrophy_lifting_self = 0, enstrophy_lifting_cross = 0;
  double enstrophy_density_weighted = 0, enstrophy_lifted_density_weighted = 0;
  double viscous_dissipation_lifted = 0, pressure_dilatation_lifted = 0;
  double solenoidal_dissipation_lifted = 0, dilatational_dissipation_lifted = 0;
};
TaylorGreenStatistics taylor_green_statistics(const DGOperator &, const Mechanism &,
                                              const DGOperator::Vector &);
} // namespace reactive
