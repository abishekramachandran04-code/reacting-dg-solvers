#pragma once
namespace reactive
{
struct ChemistryEstimateStatistics
{
  unsigned jacobian_evaluations = 0, exact_cache_hits = 0, bound_iterations = 0;
  bool point_coordinates = false;
};
} // namespace reactive
