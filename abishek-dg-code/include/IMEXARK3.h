#pragma once
#include "DGOperator.h"
#include "ImplicitSplit.h"
#include <array>

namespace reactive
{
struct ARK3Tableau
{
  static constexpr unsigned int stages=4;
  inline static constexpr std::array<std::array<double,4>,4> explicit_a={{
    {{0,0,0,0}},
    {{0.8717330430169179988320389023871136850586,0,0,0}},
    {{0.52758901197630041156180797140291790433,
      0.07241098802369958843819202859708209566999,0,0}},
    {{0.3990960076760701320627260736092142797856,
      -0.437557654613519443722846363831022571942,
      1.038461646937449311660120290221808292156,0}}
  }};
  inline static constexpr std::array<std::array<double,4>,4> implicit_a={{
    {{0,0,0,0}},
    {{0.4358665215084589994160194511935568425293,
      0.4358665215084589994160194511935568425293,0,0}},
    {{0.2576482460664272457999960162840797092643,
      -0.09351476757488624521601546747763655179361,
      0.4358665215084589994160194511935568425293,0}},
    {{0.1876410243467238251612921441668043913795,
      -0.5952974735769549480478230275858851737782,
      0.9717899277217721234705114322255239398694,
      0.4358665215084589994160194511935568425293}}
  }};
  inline static constexpr std::array<double,4> b=
    {{0.1876410243467238251612921441668043913795,
      -0.5952974735769549480478230275858851737782,
      0.9717899277217721234705114322255239398694,
      0.4358665215084589994160194511935568425293}};
  inline static constexpr std::array<double,4> c=
    {{0,0.8717330430169179988320389023871136850586,0.6,1}};
};

class Limiter;
struct IMEXARK3Registers
{
  using Vector=DGOperator::Vector;
  std::array<Vector,4> stages,advection,implicit;
  Vector known,next,diffusion;
  void reinit(unsigned int size)
  {
    if(known.size()==size) return;
    for(auto *group:{&stages,&advection,&implicit})
      for(auto &v:*group) v.reinit(size);
    known.reinit(size); next.reinit(size); diffusion.reinit(size);
  }
};

struct ARKStepStatistics
{
  ImplicitSolveStatistics implicit;
  double explicit_seconds=0,implicit_residual_seconds=0,limiter_seconds=0,total_seconds=0;
  double chemistry_seconds=0;
  double numerical_energy_change=0; // local, time-integrated Ihme fluid energy defect
  unsigned stages=0,rhs_evaluations=0;
  unsigned chemistry_substeps=0,bdf_steps=0,bdf_rhs_evaluations=0,bdf_systems=0;
  unsigned chemistry_cache_hits=0;
  unsigned bdf_restarts=0,bdf_continuations=0,bdf_last_order=0;
  bool bdf_step_statistics=false;
  double chemistry_estimator_seconds=0;
};

class IMEXARK3
{
public:
  IMEXARK3(const DGOperator &op,const Limiter &limiter,ImplicitSplit split=ImplicitSplit::coupled)
    : op(op),limiter(limiter),split(split) {}
  TimeStepLimits timestep_limits(const DGOperator::Vector &state,double cfl,double diffusion_cfl=0.5) const;
  void step(DGOperator::Vector &solution,double time,double dt,bool initial_state_corrected=false) const;
  void set_stage_boundary(std::function<void(DGOperator::Vector &)> prescription)
  { stage_boundary=std::move(prescription); }
  const ARKStepStatistics &last_step_statistics() const { return statistics; }
private:
  const DGOperator &op;
  const Limiter &limiter;
  ImplicitSplit split;
  mutable IMEXARK3Registers registers;
  mutable ARKStepStatistics statistics;
  std::function<void(DGOperator::Vector &)> stage_boundary;
};
} // namespace reactive
