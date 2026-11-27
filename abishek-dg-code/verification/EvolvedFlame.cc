#include "FlameReference.h"
#include "Boundary.h"
#include "DGOperator.h"
#include "IMEXARK3.h"
#include "Limiter.h"
#include "Mechanism.h"
#include "Physics.h"
#include "Transport.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

using namespace reactive;
using reactive::verification::FlameReference;
using Vector=DGOperator::Vector;

namespace
{
constexpr unsigned int samples=2048;

State point(const DGOperator &op,const std::vector<double> &solution,double x,
            double left,double right)
{
  const double scaled=(x-left)/(right-left)*op.global_n_cells();
  const unsigned int cell=std::min(op.global_n_cells()-1,
    static_cast<unsigned int>(std::max(0.0,scaled)));
  return op.sample_global(solution,cell,scaled-cell);
}

State integral(const DGOperator &op,const Vector &solution)
{
  State total(op.n_components(),0.0);
  for(unsigned int cell=0;cell<op.n_cells();++cell)
    {
      const State mean=op.mean(solution,cell);
      const double h=op.x_right(cell)-op.x_left(cell);
      for(unsigned int k=0;k<total.size();++k) total[k]+=h*mean[k];
    }
  for(auto &value:total) value=parallel::sum(value);
  return total;
}

double front(const DGOperator &op,const Vector &solution,
             double left,double right,double threshold)
{
  const auto field=op.gather_solution(solution);
  double previous_x=left;
  double previous_T=op.gas().primitive(point(op,field,left,left,right)).T;
  for(unsigned int i=0;i<samples;++i)
    {
      const double x=left+(i+0.5)*(right-left)/samples;
      const double T=op.gas().primitive(point(op,field,x,left,right)).T;
      if(previous_T<=threshold && T>=threshold && T>previous_T)
        return previous_x+(x-previous_x)*(threshold-previous_T)/(T-previous_T);
      previous_x=x;
      previous_T=T;
    }
  throw std::runtime_error("Flame temperature midpoint left the test domain");
}

double rms_temperature_change(const DGOperator &op,const Vector &before,
                              const Vector &after,double left,double right)
{
  const auto old_field=op.gather_solution(before),new_field=op.gather_solution(after);
  double sum=0;
  for(unsigned int i=0;i<samples;++i)
    {
      const double x=left+(i+0.5)*(right-left)/samples;
      const double a=op.gas().primitive(point(op,old_field,x,left,right)).T;
      const double b=op.gas().primitive(point(op,new_field,x,left,right)).T;
      sum+=(b-a)*(b-a);
    }
  return std::sqrt(sum/samples);
}

double max_absolute(const Vector &v)
{
  double maximum=0;
  for(unsigned int i=0;i<v.size();++i)
    maximum=std::max(maximum,std::abs(v[i]));
  return parallel::maximum(maximum);
}
}

int main(int argc,char **argv)
{
  parallel::Session mpi(argc,argv);
  if(argc!=13 && argc!=14)
    {
      std::cerr<<"usage: reactive_flame_evolved mechanism transport flame.csv "
               <<"sipg|br2 lf|hllc cells degree x_left x_right final_time "
               <<"steps output.csv [limiter=0|1]\n";
      return 2;
    }
  try
    {
      Mechanism mechanism;
      mechanism.load(argv[1]);
      Physics gas(mechanism);
      Transport transport(mechanism,gas);
      transport.load(argv[2]);
      FlameReference reference(argv[3],mechanism,gas);
      const std::string method_name=argv[4],flux_name=argv[5];
      const ViscousMethod method=method_name=="sipg"?ViscousMethod::sipg:
        method_name=="br2"?ViscousMethod::br2:ViscousMethod::none;
      if(method==ViscousMethod::none) throw std::runtime_error("Unknown viscous method");
      const FluxType flux=flux_name=="lf"?FluxType::lf:
        flux_name=="hllc"?FluxType::hllc:FluxType::hllc_low_mach;
      if(flux_name!="lf" && flux_name!="hllc")
        throw std::runtime_error("Flux must be lf or hllc");
      const unsigned int cells=static_cast<unsigned int>(std::stoul(argv[6]));
      const unsigned int degree=static_cast<unsigned int>(std::stoul(argv[7]));
      const double left=std::stod(argv[8]),right=std::stod(argv[9]);
      const double final_time=std::stod(argv[10]);
      const unsigned int steps=static_cast<unsigned int>(std::stoul(argv[11]));
      const bool use_limiter=argc==14?std::stoi(argv[13])!=0:true;
      if(cells<4 || degree<1 || steps<1 || !(right>left) ||
         !(left>=reference.positions().front()) ||
         !(right<=reference.positions().back()) ||
         !(final_time>0) || !std::isfinite(final_time))
        throw std::runtime_error("Invalid mesh, time, or reference interval");
      const double dt=final_time/steps;
      CharacteristicBoundary boundary(gas,reference.sample(left),
                                      reference.sample(right));
      DGOperator op(gas,boundary,degree,cells,left,right,flux,.05,10,false,
                    &transport,method,TransportBoundary::inlet_outlet);
      Vector solution(op.n_dofs());
      for(unsigned int cell=0;cell<op.n_cells();++cell)
        {
          const double a=op.x_left(cell),b=op.x_right(cell);
          const auto quadrature=reference.quadrature(a,b,degree+2);
          std::vector<State> values(quadrature.size());
          for(unsigned int q=0;q<quadrature.size();++q)
            values[q]=reference.sample(a+(b-a)*quadrature.point(q)[0]);
          op.project_cell(solution,cell,quadrature,values,false);
        }
      op.enforce_positivity(solution);
      const Vector initial=solution;
      const State initial_integral=integral(op,solution);
      Vector chemistry,diffusion,advection;
      op.apply_chemistry(solution,chemistry);
      op.apply_diffusion(solution,diffusion);
      op.apply_explicit(solution,advection,0);
      const double chemistry_activity=max_absolute(chemistry);
      const double diffusion_activity=max_absolute(diffusion);
      const double advection_activity=max_absolute(advection);
      if(!(chemistry_activity>0 && diffusion_activity>0 && advection_activity>0))
        throw std::runtime_error("A required reacting-flow operator is inactive");
      const double threshold=0.5*(gas.primitive(reference.sample(left)).T+
                                  gas.primitive(reference.sample(right)).T);
      const double initial_front=front(op,solution,left,right,threshold);
      Limiter limiter(op,use_limiter,.08);
      IMEXARK3 integrator(op,limiter);
      double maximum_cfl=0;
      for(unsigned int step=0;step<steps;++step)
        {
          const double cfl=dt*(2*degree+1)*op.max_wave_speed(solution)/op.min_h();
          maximum_cfl=std::max(maximum_cfl,cfl);
          if(cfl>0.12)
            throw std::runtime_error("Explicit CFL exceeds 0.12: increase steps");
          try { integrator.step(solution,step*dt,dt); }
          catch(const std::exception &e)
            { throw std::runtime_error("Step "+std::to_string(step)+": "+e.what()); }
        }
      const State final_integral=integral(op,solution);
      const double final_front=front(op,solution,left,right,threshold);
      const double temperature_change=rms_temperature_change(
        op,initial,solution,left,right);
      const auto field=op.gather_solution(solution);
      parallel::collective([&] {
      if(parallel::rank()!=0) return;
      std::ofstream output(argv[12]);
      if(!output) throw std::runtime_error("Cannot open output CSV");
      output<<std::setprecision(17);
      output<<"x,rho,u,T,p";
      for(const auto &species:mechanism.all_species()) output<<","<<species.name;
      output<<'\n';
      double minimum_T=std::numeric_limits<double>::infinity();
      double minimum_Y=std::numeric_limits<double>::infinity();
      double reference_T_rms=0;
      for(unsigned int i=0;i<samples;++i)
        {
          const double x=left+(i+0.5)*(right-left)/samples;
          const Primitive v=gas.primitive(point(op,field,x,left,right));
          const double reference_T=gas.primitive(reference.sample(x)).T;
          reference_T_rms+=(v.T-reference_T)*(v.T-reference_T);
          minimum_T=std::min(minimum_T,v.T);
          for(double Y:v.Y) minimum_Y=std::min(minimum_Y,Y);
          output<<x<<","<<v.rho<<","<<v.u<<","<<v.T<<","<<v.p;
          for(double Y:v.Y) output<<","<<Y;
          output<<'\n';
        }
      output.close();
      std::cout<<std::setprecision(12)
               <<"method="<<method_name<<" flux="<<flux_name
               <<" cells="<<cells<<" degree="<<degree
               <<" steps="<<steps<<" final_time_s="<<final_time
               <<" dt_s="<<dt<<" maximum_cfl="<<maximum_cfl
               <<" limiter="<<use_limiter
               <<" chemistry_activity="<<chemistry_activity
               <<" diffusion_activity="<<diffusion_activity
               <<" advection_activity="<<advection_activity
               <<" T_change_rms_K="<<temperature_change
               <<" T_reference_rms_K="<<std::sqrt(reference_T_rms/samples)
               <<" front_initial_m="<<initial_front
               <<" front_final_m="<<final_front
               <<" front_shift_m="<<final_front-initial_front
               <<" mass_initial="<<initial_integral[0]
               <<" mass_final="<<final_integral[0]
               <<" energy_initial="<<initial_integral[2]
               <<" energy_final="<<final_integral[2]
               <<" minimum_T_K="<<minimum_T
               <<" minimum_Y="<<minimum_Y<<'\n';
      });
      return 0;
    }
  catch(const std::exception &e)
    {
      std::cerr<<"evolved flame verification failed: "<<e.what()<<'\n';
      return 1;
    }
}
