#pragma once
#include <stdexcept>
#include <string>
namespace reactive {
enum class ChemistryEstimator { cantera_bound, cantera, finite_difference, cantera_bound_dg };
struct ChemistryEstimateStatistics {
  unsigned jacobian_evaluations=0,exact_cache_hits=0,bound_iterations=0;
  bool point_coordinates=false;
};
inline ChemistryEstimator parse_chemistry_estimator(const std::string &name) {
  if(name=="cantera_bound") return ChemistryEstimator::cantera_bound;
  if(name=="cantera_bound_dg") return ChemistryEstimator::cantera_bound_dg;
  if(name=="cantera") return ChemistryEstimator::cantera;
  if(name=="finite_difference") return ChemistryEstimator::finite_difference;
  throw std::runtime_error("Unknown chemistry timestep estimator: "+name);
}
inline const char *chemistry_estimator_name(ChemistryEstimator method) {
  return method==ChemistryEstimator::cantera_bound?"cantera_bound":
    method==ChemistryEstimator::cantera_bound_dg?"cantera_bound_dg":
    method==ChemistryEstimator::cantera?"cantera":"finite_difference";
}
}
