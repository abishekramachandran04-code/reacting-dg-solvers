#include "BenchmarkConfig.h"
#include "Diagnostics.h"
#include "Boundary.h"
#include "IMEXARK3.h"
#include "Limiter.h"
#include <deal.II/base/quadrature_lib.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>

using namespace reactive;
using namespace reactive::adg;

namespace
{
State conservative(const Physics &gas,const State &primitive)
{
  return gas.conservative(primitive.at(0),primitive.at(1),primitive.at(2),
                          State(primitive.begin()+3,primitive.end()));
}

State premixed(const Mechanism &mechanism,double phi,double nitrogen_oxygen)
{
  State Y(mechanism.n_species(),0);
  bool hydrogen=false,oxygen=false,nitrogen=false;
  for(unsigned int k=0;k<Y.size();++k)
    {
      const auto &s=mechanism.all_species()[k];
      double mole=0;
      if(s.name=="H2") { mole=2*phi; hydrogen=true; }
      if(s.name=="O2") { mole=1; oxygen=true; }
      if(s.name=="N2") { mole=nitrogen_oxygen; nitrogen=true; }
      Y[k]=mole*s.molecular_weight;
    }
  if(!hydrogen || !oxygen || !nitrogen)
    throw std::runtime_error("Autoignition requires H2, O2 and N2 species");
  double sum=0; for(double y:Y) sum+=y;
  for(double &y:Y) y/=sum;
  return Y;
}

void check_shock(const Physics &gas,const ShockState &s)
{
  const auto a=gas.primitive(conservative(gas,s.upstream));
  const auto b=gas.primitive(conservative(gas,s.postshock));
  const double va=s.cj_speed-a.u,vb=s.cj_speed-b.u;
  // Check Rankine--Hugoniot using the production thermodynamics, not just
  // trusting the Python state file. e + p/rho is the specific enthalpy.
  const State A=conservative(gas,s.upstream),B=conservative(gas,s.postshock);
  const double ea=A[2]/a.rho-0.5*a.u*a.u;
  const double eb=B[2]/b.rho-0.5*b.u*b.u;
  const double mass=std::abs(a.rho*va-b.rho*vb)/(a.rho*va);
  const double momentum=std::abs(a.p+a.rho*va*va-b.p-b.rho*vb*vb)/
                         (a.p+a.rho*va*va);
  const double energy=std::abs(ea+a.p/a.rho+0.5*va*va-
                             eb-b.p/b.rho-0.5*vb*vb)/(s.cj_speed*s.cj_speed);
  if(!(va>a.c && vb>0 && b.rho>a.rho && b.p>a.p) ||
     std::max({mass,momentum,energy})>1e-6 ||
     std::abs(b.p-s.vn_pressure)/s.vn_pressure>1e-6 ||
     std::abs(b.T-s.vn_temperature)/s.vn_temperature>1e-6)
    throw std::runtime_error("CJ frozen shock is inconsistent with current solver thermodynamics");
  for(unsigned int k=0;k<a.Y.size();++k)
    if(std::abs(a.Y[k]-b.Y[k])>1e-12)
      throw std::runtime_error("Frozen shock composition changed");
}

void project_shock(const DGOperator &op,DGOperator::Vector &solution,
                   const State &left,const State &right,double position)
{
  solution.reinit(op.n_dofs());
  const dealii::QGauss<1> base(std::max(2u,2*op.degree()+4));
  for(unsigned int cell=0;cell<op.n_cells();++cell)
    {
      const double a=op.x_left(cell),h=op.x_right(cell)-a;
      const double cut=std::clamp((position-a)/h,0.0,1.0);
      std::vector<dealii::Point<1>> points;
      std::vector<double> weights;
      std::vector<State> values;
      const auto append=[&](double lo,double hi,const State &U) {
        if(!(hi>lo)) return;
        for(unsigned int q=0;q<base.size();++q)
          {
            points.emplace_back(lo+(hi-lo)*base.point(q)[0]);
            weights.push_back((hi-lo)*base.weight(q)); values.push_back(U);
          }
      };
      append(0,cut,left); append(cut,1,right);
      op.project_cell(solution,cell,dealii::Quadrature<1>(points,weights),values,false);
    }
}
}

int main(int argc,char **argv)
{
  parallel::Session mpi(argc,argv);
  std::unique_ptr<Diagnostics> diagnostic;
  Measurement last;
  try
    {
      const Config c=Config::parse(argc,argv);
      if(c.case_name.empty()) return 0; // --help
      parallel::collective([&] {
      if(parallel::rank()!=0) return;
      if(std::filesystem::exists(c.output+"/history.csv"))
        throw std::runtime_error("Output already exists; select a new --output directory");
      std::filesystem::create_directories(c.output);
      c.write(c.output+"/config.txt");
      });
      Mechanism mechanism; parallel::collective([&] { mechanism.load(c.mechanism); });
      Physics gas(mechanism);
      Transport transport(mechanism,gas);
      if(c.viscous!=ViscousMethod::none)
        parallel::collective([&] { transport.load(c.transport); });
      const bool periodic=c.case_name=="autoignition";
      State left,right,Y;
      ShockState shock;
      double R=0;
      if(periodic)
        {
          Y=premixed(mechanism,c.phi,c.nitrogen_oxygen);
          for(unsigned int k=0;k<Y.size();++k)
            R+=Y[k]*R_universal/mechanism.all_species()[k].molecular_weight;
          // Uniform initial pressure; the density follows the Gaussian T(x).
          left=right=gas.conservative(c.pressure/(R*c.temperature),0,c.temperature,Y);
          gas.conservative(c.pressure/(R*c.peak_temperature),0,c.peak_temperature,Y);
        }
      else
        {
          parallel::collective([&] { shock=ShockState::load(c.shock_state,mechanism); });
          left=conservative(gas,shock.postshock); right=conservative(gas,shock.upstream);
          check_shock(gas,shock);
          parallel::collective([&] {
          if(parallel::rank()!=0) return;
          std::ofstream references(c.output+"/current_model_reference.txt");
          if(!references) throw std::runtime_error("Cannot write CJ reference metadata");
          references<<std::setprecision(17)<<"cj_speed_m_per_s "<<shock.cj_speed
                    <<"\nvn_pressure_Pa "<<shock.vn_pressure
                    <<"\nvn_temperature_K "<<shock.vn_temperature
                    <<"\nupstream_temperature_K "<<shock.upstream[2]
                    <<"\nupstream_pressure_Pa "<<gas.primitive(right).p
                    <<"\nmechanism_sha256 "<<shock.mechanism_sha256<<'\n';
          });
        }
      CharacteristicBoundary boundary(gas,left,right);
      DGOperator op(gas,boundary,c.degree,c.cells,0,c.length,c.flux,0.05,10,
                    periodic,c.viscous==ViscousMethod::none?nullptr:&transport,
                    c.viscous,TransportBoundary::zero_flux);
      Limiter limiter(op,c.limiter,0.08);
      IMEXARK3 integrator(op,limiter);
      DGOperator::Vector solution;
      if(periodic)
        op.project_initial(solution,[&](double x) {
          const double z=(x-c.length/2)/c.sigma;
          const double T=c.temperature+(c.peak_temperature-c.temperature)*std::exp(-0.5*z*z);
          return gas.conservative(c.pressure/(R*T),0,T,Y);
        });
      else project_shock(op,solution,left,right,c.shock_position);
      op.enforce_positivity(solution); limiter.apply(solution,0);
      diagnostic=std::make_unique<Diagnostics>(c,mechanism,op,solution,
                       periodic?0:gas.primitive(right).p,periodic?0:shock.vn_pressure);
      last=diagnostic->measure(solution,0,0,0,0,0);
      diagnostic->record(last); diagnostic->profile(solution,0,0,0);
      std::cout<<std::setprecision(17)<<"case="<<c.case_name<<" cells="<<c.cells
               <<" degree="<<c.degree<<" dofs="<<op.global_n_dofs()
               <<" ranks="<<parallel::size()
               <<" mechanism_species="<<mechanism.n_species()
               <<" reactions="<<mechanism.n_reactions()
               <<" thermo_min_K="<<gas.min_temperature()
               <<" comparison=MODEL_VARIANT_NOT_EXACT_PAPER_REPRODUCTION\n";
      if(!periodic)
        std::cout<<"Boundary variant: current characteristic references and zero transport flux; "
                 <<"the paper specifies supersonic outflow at both ends.\n";
      std::cout.flush();
      const auto started=std::chrono::steady_clock::now();
      auto elapsed=[&]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
      };
      unsigned int step=0,retries=0,snapshot=1,history_index=1;
      double time=0,last_dt=0;
      try
        {
          while(time<c.final_time)
            {
              if(step>=c.max_steps) throw std::runtime_error("Maximum step count reached");
              const double next_history=std::min(c.final_time,history_index*c.output_dt);
              const double next_snapshot=std::min(c.final_time,snapshot*c.final_time/4);
              const double event=std::min(next_history,next_snapshot);
              const double stable=c.cfl*op.min_h()/((2*c.degree+1)*op.max_wave_speed(solution));
              double dt=std::min({stable,c.dt_max,event-time});
              if(!(dt>0) || time+dt==time) throw std::runtime_error("Time step underflow");
              const double step_started=elapsed();
              const bool print_step=(step+1)%c.progress_every==0;
              if(print_step)
                std::cout<<"step_start step="<<step+1<<" time_s="<<time
                         <<" trial_dt_s="<<dt<<" wall_seconds="<<step_started<<std::endl;
              bool accepted=false; std::string reason;
              for(unsigned int attempt=0;attempt<14;++attempt)
                {
                  auto trial=solution;
                  try { integrator.step(trial,time,dt); solution=trial; accepted=true; break; }
                  catch(const std::exception &e)
                    { reason=e.what(); ++retries; dt*=0.5;
                      std::cerr<<"retry step="<<step<<" time="<<time<<" next_dt="<<dt
                               <<" reason="<<reason<<'\n'; }
                }
              if(!accepted) throw std::runtime_error("Step failed after retries: "+reason);
              time+=dt; last_dt=dt; ++step;
              if(print_step)
              {
                const auto &timing=integrator.last_step_statistics();
                std::cout<<"progress step="<<step<<" time_s="<<time<<" dt_s="<<dt
                         <<" retries="<<retries<<" step_wall_seconds="<<elapsed()-step_started
                         <<" newton="<<timing.implicit.newton_iterations
                         <<" gmres="<<timing.implicit.gmres_iterations
                         <<" jv="<<timing.implicit.jacobian_products
                         <<" implicit_solve_evaluations="<<timing.implicit.residual_evaluations
                         <<" preconditioner_builds="<<timing.implicit.preconditioner_builds
                         <<" preconditioner_applications="<<timing.implicit.preconditioner_applications
                         <<" preconditioner_seconds="<<timing.implicit.preconditioner_seconds
                         <<" implicit_solve_seconds="<<timing.implicit.solve_seconds
                         <<" implicit_rhs_seconds="<<timing.implicit_residual_seconds
                         <<" explicit_seconds="<<timing.explicit_seconds
                         <<" limiter_seconds="<<timing.limiter_seconds
                         <<" wall_seconds="<<elapsed()<<std::endl;
              }
              const double epsilon=32*std::numeric_limits<double>::epsilon()*c.final_time;
              const bool record=time>=next_history-epsilon || time>=c.final_time-epsilon;
              const bool save=time>=next_snapshot-epsilon;
              if(record || save)
                {
                  last=diagnostic->measure(solution,time,step,dt,retries,elapsed());
                  diagnostic->record(last);
                  if(record) ++history_index;
                  if(save) { diagnostic->profile(solution,time,snapshot,step); ++snapshot; }
                  if(time>=c.final_time-epsilon) { time=c.final_time; break; }
                }
            }
          diagnostic->finish(last,true,"completed");
          const bool conservation_failure=periodic && !diagnostic->conserved();
          std::cout<<"completed steps="<<step<<" time_s="<<time
                   <<" wall_seconds="<<elapsed()<<" paper_agreement=NOT_ESTABLISHED\n";
          diagnostic.reset();
          return conservation_failure?3:0;
        }
      catch(const std::exception &e)
        {
          try
            {
              last=diagnostic->measure(solution,time,step,last_dt,retries,elapsed());
              diagnostic->record(last); diagnostic->profile(solution,time,9999,step);
            }
          catch(const std::exception &) {}
          diagnostic->finish(last,false,e.what());
          // Diagnostics keeps references to op/mechanism. Destroy it before
          // unwinding those local objects, rather than using dangling references.
          diagnostic.reset();
          throw;
        }
    }
  catch(const std::exception &e)
    { std::cerr<<"BENCHMARK FAILED: "<<e.what()<<'\n'; return 1; }
}
