#pragma once
#include "Diagnostics.h"
#include <array>

namespace diagnosis {
// Diagnostic central-flux weak operators; the remainder is defined from the
// actual HLLC/LF advection RHS, so no production numerical flux is replaced.
class MomentumSplit {
public:
  explicit MomentumSplit(const DGOperator &);
  void apply(const Vector &,const Vector &advection,double time,
             Vector &convection,Vector &pressure,Vector &interface) const;
  void self_check(const Vector &,const Mechanism &,const std::string &) const;
private:
  const DGOperator &op;
  dealii::Quadrature<1> volume,nodes;
  dealii::FullMatrix<double> inverse_mass;
  std::vector<State> gradients;
  std::array<State,2> face_values;
};

class MomentumRecorder {
public:
  MomentumRecorder(const std::string &,const DGOperator &,const Mechanism &);
  void start(const Vector &);
  void begin_step();
  void stage(double a,double b,double dt,const std::array<const Vector *,6> &);
  void correction(const Vector &,const Vector &);
  void snapshot(unsigned step,double time,const Vector &,bool profile=false,bool final=false);
private:
  const DGOperator &op;
  const Mechanism &mechanism;
  std::string directory;
  bool started=false;
  std::array<Vector,6> registers,integrals;
  Vector correction_integral;
  std::vector<double> initial;
  std::ofstream history,checks;
};
}
