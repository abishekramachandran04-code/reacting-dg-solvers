#pragma once
#include "ParallelVector.h"
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/vector.h>
#include <vector>

namespace reactive
{
// Adapted from step-67's IMEXStageJacobian/Newton-GMRES organization.
// Tolerances apply to component-scaled conservative variables (SI units).
struct ImplicitSolverSettings
{
  double newton_absolute_tolerance = 1e-10;
  double newton_relative_tolerance = 1e-9;
  unsigned int newton_max_iterations = 18;
  double gmres_absolute_tolerance = 1e-14;
  double gmres_relative_tolerance = 1e-4;
  unsigned int gmres_max_iterations = 100, gmres_restart = 30;
  double jacobian_difference_scale = 1e-7;
};

struct ImplicitSolveStatistics
{
  unsigned int newton_iterations = 0, gmres_iterations = 0;
  unsigned int preconditioner_applications = 0, jacobian_products = 0;
  unsigned int residual_evaluations = 0, preconditioner_builds = 0;
  unsigned int chemistry_cells = 0, chemistry_linear_solves = 0;
  double preconditioner_seconds = 0, solve_seconds = 0;
};

struct ImplicitStageRegisters
{
  using Vector = ParallelVector;
  Vector scale, residual, newton_update, source, trial, trial_source, trial_residual;
  Vector jacobian_state, jacobian_source, physical_direction;
  dealii::Vector<double> local_source, local_destination;
  void reinit(unsigned int size, unsigned int cell_size)
  {
    if (scale.size() == size && local_source.size() == cell_size)
      return;
    for (Vector *v : {&scale, &residual, &newton_update, &source, &trial, &trial_source,
                      &trial_residual, &jacobian_state, &jacobian_source, &physical_direction})
      v->reinit(size);
    local_source.reinit(cell_size);
    local_destination.reinit(cell_size);
  }
};
} // namespace reactive
