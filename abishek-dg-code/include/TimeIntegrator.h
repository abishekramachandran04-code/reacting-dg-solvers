#pragma once
#include "LSERK.h"
#include "SSPRK3.h"
#include "ChemistryIntegrator.h"
namespace reactive {
class TimeIntegrator {
public:
  TimeIntegrator(const DGOperator &,const Limiter &,TimeMethod=TimeMethod::imex,
    ImplicitSplit=ImplicitSplit::chemistry,ChemistryEstimator=ChemistryEstimator::cantera_bound,
    ChemistryIntegrationSettings={});
  TimeStepLimits timestep_limits(const DGOperator::Vector &,double cfl,
                                 double diffusion_cfl=.5,double chemistry_cfl=.5) const;
  void step(DGOperator::Vector &,double time,double dt) const;
  void set_stage_boundary(std::function<void(DGOperator::Vector &)>);
  const ARKStepStatistics &last_step_statistics() const {return statistics;}
private:
  const DGOperator &op;
  const Limiter &limiter;
  TimeMethod method;
  IMEXARK3 imex;
  LSERK explicit_rk;
  SSPRK3 ssp;
  ChemistryIntegrator chemistry;
  mutable ARKStepStatistics statistics;
  mutable double chemistry_safety=.5;
  std::function<void(DGOperator::Vector &)> stage_boundary;
};
}
