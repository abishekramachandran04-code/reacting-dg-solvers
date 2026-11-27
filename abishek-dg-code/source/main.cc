#include "Parameters.h"
#include "Boundary.h"
#include "DGOperator.h"
#include "TimeIntegrator.h"
#include "Limiter.h"
#include <deal.II/base/quadrature_lib.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

using namespace reactive;
namespace
{
State from_case(const Physics &gas,const State &v,unsigned int species)
{
  if (v.size()!=3+species)
    throw std::runtime_error("Each left/right state needs rho u T and all species fractions");
  State Y(v.begin()+3,v.end());
  return gas.conservative(v[0],v[1],v[2],Y);
}
void write_csv(const std::string &prefix,unsigned int number,double time,
               const DGOperator &op,const DGOperator::Vector &solution)
{
  const auto field=op.gather_solution(solution);
  parallel::collective([&] {
  if(parallel::rank()!=0) return;
  const std::string path=prefix+"_"+std::to_string(number)+".csv";
  std::filesystem::create_directories(std::filesystem::path(path).parent_path());
  std::ofstream out(path);
  if (!out) throw std::runtime_error("Cannot write " + path);
  out<<std::setprecision(17);
  out<<"x,time,rho,u,T,p,rhoE";
  for (unsigned int k=0;k<op.n_components()-2;++k) out<<",Y"<<k;
  out<<"\n";
  State output_nodes;
  if(positivity::is_aswin(op.correction_method()) && op.degree()>0)
    {
      const dealii::QGaussLobatto<1> quadrature(op.degree()+1);
      for(const auto &point:quadrature.get_points()) output_nodes.push_back(point[0]);
    }
  else if(positivity::is_aswin(op.correction_method())) output_nodes={.5};
  else output_nodes={0,.25,.5,.75,1};
  for (unsigned int j=0;j<op.global_n_cells();++j)
    for (double xi:output_nodes)
      {
        const double x=op.global_x_left(j)+(op.global_x_right(j)-op.global_x_left(j))*xi;
        const State U=op.sample_global(field,j,xi);
        const auto v=op.gas().primitive(U);
        out<<x<<","<<time<<","<<v.rho<<","<<v.u<<","<<v.T<<","<<v.p
           <<","<<U[2];
        for (double y:v.Y) out<<","<<y;
        out<<"\n";
      }
  });
}
}
int main(int argc,char **argv)
{
  parallel::Session mpi(argc,argv);
  try
    {
      if (argc!=2)
        {
          std::cerr<<"Usage: reactive_euler_1d case.prm\n";
          return 2;
        }
      Parameters params;
      parallel::collective([&] { params.load(argv[1]); });
      Mechanism mechanism;
      parallel::collective([&] { mechanism.load(params.mechanism); });
      Physics gas(mechanism);
      Transport transport(mechanism,gas);
      if (params.viscous!=ViscousMethod::none)
        parallel::collective([&] { transport.load(params.transport); });
      const State left=from_case(gas,params.left,mechanism.n_species());
      const State right=from_case(gas,params.right,mechanism.n_species());
      CharacteristicBoundary boundary(gas,left,right);
      DGOperator op(gas,boundary,params.degree,params.cells,params.x_left,
                    params.x_right,params.flux,params.mach_floor,params.shock_guard,
                    params.periodic,
                    params.viscous==ViscousMethod::none?nullptr:&transport,
                    params.viscous,params.transport_boundary,
                    params.sipg_penalty,params.br2_eta,params.correction,params.mass_matrix);
      op.set_chemistry_quadrature(params.chemistry_gauss?params.chemistry_gauss_points:0,params.chemistry_gauss);
      if(params.flux==FluxType::ihme_hybrid || params.ihme.reconstruction==Reconstruction::ihme_pressure || params.limiter_method==LimiterMethod::ihme_weno)
        {
          op.configure_ihme(mechanism,params.ihme);
          std::cout<<"Optional spatial treatment: flux="<<(params.flux==FluxType::ihme_hybrid?"ihme_hybrid":params.flux==FluxType::lf?"lf":params.flux==FluxType::hllc?"hllc":"hllc_lm")
            <<" reconstruction="<<(params.ihme.reconstruction==Reconstruction::ihme_pressure?"ihme_pressure":"conservative")
            <<" limiter_method="<<(params.limiter_method==LimiterMethod::ihme_weno?"ihme_weno":"compact_subcell")<<'\n';
        }
      Limiter limiter(op,params.limiter,params.jump_threshold,params.limiter_method);
      TimeIntegrator integrator(op,limiter,params.time_integrator,params.implicit_split,
        params.chemistry_estimator,params.chemistry_integration);
      DGOperator::Vector solution;
      op.project_initial(solution,[&](double x) {
        return x<params.interface?left:right;
      },params.projection);
      op.enforce_positivity(solution);
      double time=0;
      unsigned int step=0,output=0;
      write_csv(params.output_prefix,output++,time,op,solution);
      std::cout<<"ranks="<<parallel::size()<<" cells="<<op.global_n_cells()<<" degree="<<op.degree()
               <<" species="<<mechanism.n_species()
               <<" reactions="<<mechanism.n_reactions()
               <<" properties=Cantera correction="<<positivity::method_name(params.correction)
               <<" chemistry_quadrature="<<(params.chemistry_gauss?"gauss":"gll")
               <<" chemistry_points="<<op.chemistry_volume_quadrature().size()
               <<" projection="<<initial_projection_name(params.projection)
               <<" dofs="<<op.global_n_dofs()<<" implicit_split="
               <<(params.time_integrator==TimeMethod::imex
                    ? implicit_split_name(params.implicit_split) : "none")
               <<" time_integrator="
               <<time_method_name(params.time_integrator)<<"\n";
      while (time<params.final_time && step<params.max_steps)
        {
          const auto limits=integrator.timestep_limits(solution,params.cfl,params.diffusion_cfl,params.chemistry_cfl);
          double dt=std::min(params.final_time-time,
            limits.combined);
          bool success=false;
          std::string last_error;
          for (unsigned int retry=0;retry<14;++retry)
            {
              auto trial=solution;
              try
                {
                  integrator.step(trial,time,dt);
                  solution=trial;
                  success=true;
                  break;
                }
              catch (const std::exception &e)
                {
                  last_error=e.what();
                  if (retry==0)
                    std::cerr<<"Retry at step "<<step<<" t="<<time
                             <<" dt="<<dt<<": "<<last_error<<"\n";
                  dt*=0.5;
                }
            }
          if (!success)
            throw std::runtime_error("Time step failed after retries: "+last_error);
          time+=dt;
          ++step;
          if (step%params.output_every==0 || time>=params.final_time)
            {
              write_csv(params.output_prefix,output++,time,op,solution);
              std::cout<<"step "<<step<<" time "<<std::setprecision(10)<<time
                       <<" dt "<<dt<<"\n";
            }
        }
      if (time<params.final_time)
        throw std::runtime_error("Maximum step count reached before final time");
      std::cout<<"Completed at t="<<std::setprecision(12)<<time<<"\n";
    }
  catch (const std::exception &e)
    {
      std::cerr<<"Error: "<<e.what()<<"\n";
      return 1;
    }
}
