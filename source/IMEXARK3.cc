#include "IMEXARK3.h"
#include "Limiter.h"
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace reactive
{
TimeStepLimits IMEXARK3::timestep_limits(const DGOperator::Vector &state,
                                       double cfl,double diffusion_cfl) const
{
  if(!(cfl>0)) throw std::runtime_error("CFL must be positive");
  TimeStepLimits limits;
  limits.advection=cfl*op.min_h()/((2*op.degree()+1)*op.max_wave_speed(state));
  limits.diffusion=split==ImplicitSplit::chemistry ?
    op.explicit_diffusion_timestep(state,diffusion_cfl) :
    std::numeric_limits<double>::infinity();
  limits.combined=std::isfinite(limits.diffusion) ?
    1.0/(1.0/limits.advection+1.0/limits.diffusion) : limits.advection;
  return limits;
}
void IMEXARK3::step(DGOperator::Vector &solution,double time,double dt) const
{
  using Clock=std::chrono::steady_clock;
  const auto started=Clock::now();
  statistics={};
  registers.reinit(op.n_dofs());
  auto &stages=registers.stages;
  auto &advection=registers.advection;
  auto &implicit=registers.implicit;
  std::array<double,4> energy_defects{};unsigned int explicit_calls=0;
  const auto limited=[&](DGOperator::Vector &state,double t)
    {
      const auto start=Clock::now();
      op.enforce_positivity(state); limiter.apply(state,t);
      if(stage_boundary) stage_boundary(state);
      statistics.limiter_seconds+=std::chrono::duration<double>(Clock::now()-start).count();
    };
  const auto explicit_residual=[&](const DGOperator::Vector &state,
                                  DGOperator::Vector &result,double t)
    {
      const auto start=Clock::now();
      op.apply_explicit(state,result,t);
      energy_defects[explicit_calls++]=op.ihme_statistics().energy_defect_rate;
      if(split==ImplicitSplit::chemistry && op.has_diffusion())
        {
          op.apply_diffusion(state,registers.diffusion);
          result+=registers.diffusion;
        }
      statistics.explicit_seconds+=std::chrono::duration<double>(Clock::now()-start).count();
    };
  const auto implicit_residual=[&](const DGOperator::Vector &state,
                                  DGOperator::Vector &result)
    {
      const auto start=Clock::now();
      if(split==ImplicitSplit::chemistry) op.apply_chemistry(state,result);
      else op.apply_implicit(state,result);
      statistics.implicit_residual_seconds+=
        std::chrono::duration<double>(Clock::now()-start).count();
    };
  stages[0]=solution;
  limited(stages[0],time);
  // Equal implicit ARK diagonals: freeze one preconditioner for all stages,
  // just as TimeIntegratorIMEXARK3 does in the reference step-67 solver.
  if(split==ImplicitSplit::chemistry) op.reset_implicit_statistics();
  else op.update_implicit_preconditioner(stages[0],dt*ARK3Tableau::implicit_a[1][1]);
  explicit_residual(stages[0],advection[0],time);
  implicit_residual(stages[0],implicit[0]);
  for (unsigned int i=1;i<4;++i)
    {
      try
      {
      auto &known=registers.known;
      known=solution;
      for (unsigned int j=0;j<i;++j)
        {
          known.add(dt*ARK3Tableau::explicit_a[i][j],advection[j]);
          known.add(dt*ARK3Tableau::implicit_a[i][j],implicit[j]);
        }
      const auto positivity_start=Clock::now();
      op.enforce_positivity(known);
      statistics.limiter_seconds+=
        std::chrono::duration<double>(Clock::now()-positivity_start).count();
      if(split==ImplicitSplit::chemistry)
        op.solve_chemistry_stage(known,stages[i],dt*ARK3Tableau::implicit_a[i][i]);
      else op.solve_implicit_stage(known,stages[i],dt*ARK3Tableau::implicit_a[i][i],true);
      limited(stages[i],time+ARK3Tableau::c[i]*dt);
      explicit_residual(stages[i],advection[i],time+ARK3Tableau::c[i]*dt);
      // The limiter may change a stage: evaluate both RHSs on the actual stage.
      implicit_residual(stages[i],implicit[i]);
      }
      catch (const std::exception &e)
        { throw std::runtime_error("ARK stage "+std::to_string(i)+": "+e.what()); }
    }
  auto &next=registers.next;
  next=solution;
  for (unsigned int i=0;i<4;++i)
    {
      next.add(dt*ARK3Tableau::b[i],advection[i]);
      statistics.numerical_energy_change+=dt*ARK3Tableau::b[i]*energy_defects[i];
      next.add(dt*ARK3Tableau::b[i],implicit[i]);
    }
  limited(next,time+dt);
  solution=next;
  statistics.stages=4; statistics.rhs_evaluations=4;
  statistics.implicit=op.implicit_statistics();
  statistics.total_seconds=std::chrono::duration<double>(Clock::now()-started).count();
}
} // namespace reactive
