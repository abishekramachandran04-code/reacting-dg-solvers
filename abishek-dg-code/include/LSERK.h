#pragma once
#include "IMEXARK3.h"
#include "TimeMethod.h"
#include <complex>
#include <functional>
namespace reactive {
// RK2: Aswin's 2N explicit midpoint recurrence. RK3/RK4: deal.II's
// Kennedy-Carpenter-Lewis 2R+ recurrence, exactly as in step-67.
struct LSERKCoefficients {
  bool aswin_2n=false;
  State a,b,c;
  double negative_real_radius=0;
  explicit LSERKCoefficients(TimeMethod method);
  unsigned stages() const { return b.size(); }
  std::complex<double> amplification(std::complex<double> z) const;
  double chemical_step_limit(std::complex<double> eigenvalue) const;
};
class LSERK {
public:
  LSERK(const DGOperator &op,const Limiter &limiter,TimeMethod method,
        ChemistryEstimator estimator=ChemistryEstimator::cantera_bound)
    : op(op),limiter(limiter),coefficients(method),estimator(estimator) {}
  TimeStepLimits timestep_limits(const DGOperator::Vector &state,double cfl,
                                 double diffusion_cfl=0.5,double chemistry_cfl=0.5) const;
  void step(DGOperator::Vector &state,double time,double dt) const;
  void set_stage_boundary(std::function<void(DGOperator::Vector &)> prescription)
  { stage_boundary=std::move(prescription); }
  const ARKStepStatistics &last_step_statistics() const { return statistics; }
private:
  const DGOperator &op;
  const Limiter &limiter;
  LSERKCoefficients coefficients;
  ChemistryEstimator estimator;
  // A fixed number of vectors, independent of the number of stages. Scratch
  // combines the existing modular residuals; no bank of stage solutions/RHSs.
  mutable DGOperator::Vector stage,register_q,rhs,scratch;
  mutable ARKStepStatistics statistics;
  std::function<void(DGOperator::Vector &)> stage_boundary;
};
}
