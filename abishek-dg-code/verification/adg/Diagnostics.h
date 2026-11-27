#pragma once
#include "BenchmarkConfig.h"
#include "DGOperator.h"
#include <fstream>
#include <limits>

namespace reactive::adg
{
struct Measurement
{
  unsigned int step=0, retries=0;
  double time=0, dt=0, wall_seconds=0;
  double mass=0, momentum=0, energy=0, hydrogen_atoms=0, oxygen_atoms=0;
  double mass_drift=0, momentum_drift=0, energy_drift=0, element_drift=0;
  double min_T=1e300, max_T=0, min_p=1e300, max_p=0, min_rho=1e300;
  double min_Y=1, closure_error=0, max_qdot=0, hydrogen_mass=0;
  double left_front=std::numeric_limits<double>::quiet_NaN();
  double right_front=std::numeric_limits<double>::quiet_NaN();
  double shock=std::numeric_limits<double>::quiet_NaN();
  double near_shock_p=std::numeric_limits<double>::quiet_NaN();
  double T_at_near_shock_p=std::numeric_limits<double>::quiet_NaN();
  double symmetry_T=0, symmetry_u=0;
};

class Diagnostics
{
public:
  Diagnostics(const Config &config,const Mechanism &mechanism,
              const DGOperator &op,const DGOperator::Vector &initial,
              double upstream_pressure=0,double frozen_shock_pressure=0);
  Measurement measure(const DGOperator::Vector &state,double time,
                      unsigned int step,double dt,unsigned int retries,
                      double wall_seconds);
  void record(const Measurement &m);
  void profile(const DGOperator::Vector &state,double time,
               unsigned int number,unsigned int step);
  void finish(const Measurement &last,bool completed,const std::string &message);
  bool conserved() const;
private:
  const Config &config;
  const Mechanism &mechanism;
  const DGOperator &op;
  Measurement initial;
  double upstream_pressure,frozen_shock_pressure;
  double max_mass_drift=0,max_momentum_drift=0,max_energy_drift=0,max_element_drift=0;
  int hydrogen_index=-1;
  std::vector<unsigned int> H,O;
  std::ofstream history,snapshots;
  std::vector<double> global_field;
  State at(const DGOperator::Vector &state,double x) const;
  double heat_release(const Primitive &v) const;
};
}
