#pragma once
#include "DGOperator.h"
#include <cantera/thermo/ThermoPhase.h>
#include <fstream>
#include <map>

namespace diagnosis {
using namespace reactive;
using Vector=DGOperator::Vector;
struct ThermoGuard {
  Cantera::ThermoPhase &gas; std::vector<double> state;
  explicit ThermoGuard(const Mechanism &m):gas(m.thermo()) {gas.saveState(state);}
  ~ThermoGuard() {gas.restoreState(state);}
};
// Ideal-mixture chain rule, including formation energy and dependent N2.
double pressure_rate(const Physics &,const State &,const State &);
class Recorder {
public:
  Recorder(const std::string &,const DGOperator &,const Mechanism &);
  void state(unsigned step,int stage,double time,const std::string &,const Vector &);
  void budget(unsigned step,int stage,double time,const Vector &,
              const std::vector<std::string> &,const std::vector<Vector> &);
  void correction(unsigned step,int stage,double time,const Vector &,const Vector &,bool record);
  void finish();
  void inventory_balance(const State &initial,const State &final,const State &rhs_change);
  double pressure_chain_rule_check() const;
private:
  const DGOperator &op; const Mechanism &mechanism;
  std::string directory;
  std::ofstream history,clipping,modes;
  State correction_signed,correction_absolute;
  double undershoot=0;
  std::vector<double> probes;
};
}
