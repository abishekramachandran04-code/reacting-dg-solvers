#pragma once
#include "DGOperator.h"
#include "IMEXARK3.h"
#include "ChemistrySettings.h"
#include <memory>

namespace reactive {
// Integrate the existing DG source at constant rho, momentum and total energy.
class ChemistryIntegrator {
public:
  ChemistryIntegrator(const DGOperator &,ChemistryIntegrationSettings={},
                      ChemistryEstimator=ChemistryEstimator::cantera_bound);
  ~ChemistryIntegrator();
  ChemistryIntegrator(const ChemistryIntegrator &)=delete;
  ChemistryIntegrator &operator=(const ChemistryIntegrator &)=delete;
  void step(DGOperator::Vector &,double duration,bool bdf,double safety=.5) const;
  void invalidate_history() const;
  const ARKStepStatistics &last_step_statistics() const;
private:
  const DGOperator &op;
  ChemistryIntegrationSettings settings;
  ChemistryEstimator estimator;
  struct Workspace;
  mutable std::unique_ptr<Workspace> workspace;
};
}
