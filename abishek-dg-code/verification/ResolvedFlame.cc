#include "Boundary.h"
#include "FlameReference.h"
#include "DGOperator.h"
#include "IMEXARK3.h"
#include "Limiter.h"
#include "Mechanism.h"
#include "Physics.h"
#include "Transport.h"
#include <deal.II/base/quadrature_lib.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace reactive;
using reactive::verification::FlameReference;
using Vector=DGOperator::Vector;

namespace
{
struct Metrics
{
  double T_rms=0,T_max=0,rho_rms_relative=0,u_rms_relative=0;
  double Y_rms_max=0,mean_error=0;
  double positivity_adjustment_max_relative=0;
  double T_rate_rms=0,mass_rate_rms=0,Y_rate_rms_max=0;
  double step_T_change_max=0;
};

double temperature_rate(const Physics &gas,const State &U,const State &R)
{
  const Primitive v=gas.primitive(U);
  const unsigned int ns=v.Y.size();
  State y_rate(ns,0);
  for(unsigned int k=0;k+1<ns;++k)
    {
      y_rate[k]=(R[3+k]-v.Y[k]*R[0])/v.rho;
      y_rate.back()-=y_rate[k];
    }
  double mixture_energy=0,species_energy_rate=0;
  for(unsigned int k=0;k<ns;++k)
    {
      const double ek=gas.species_internal_energy(k,v.T);
      mixture_energy+=v.Y[k]*ek;
      species_energy_rate+=y_rate[k]*ek;
    }
  return (R[2]-(mixture_energy-.5*v.u*v.u)*R[0]-v.u*R[1]-
          v.rho*species_energy_rate)/(v.rho*v.cv);
}

Metrics verify(const Physics &gas,const Transport &transport,
               const FlameReference &reference,ViscousMethod method,
               unsigned int degree,unsigned int cells,double step_dt)
{
  CharacteristicBoundary boundary(gas,reference.states().front(),reference.states().back());
  DGOperator op(gas,boundary,degree,cells,reference.positions().front(),
                reference.positions().back(),FluxType::hllc,.05,10,false,
                &transport,method,TransportBoundary::inlet_outlet);
  Vector solution(op.n_dofs());
  for(unsigned int j=0;j<op.n_cells();++j)
    {
      const double left=op.x_left(j),right=op.x_right(j);
      const auto q=reference.quadrature(left,right,degree+2);
      std::vector<State> values(q.size());
      for(unsigned int a=0;a<q.size();++a)
        values[a]=reference.sample(left+(right-left)*q.point(a)[0]);
      op.project_cell(solution,j,q,values,false);
    }
  const Vector raw_projection=solution;
  op.enforce_positivity(solution);
  Metrics result;
  for(unsigned int i=0;i<solution.size();++i)
    result.positivity_adjustment_max_relative=std::max(
      result.positivity_adjustment_max_relative,
      std::abs(solution[i]-raw_projection[i])/
      std::max(1.0,std::abs(raw_projection[i])));
  const unsigned int ns=gas.n_components()-2;
  std::vector<double> y_sq(ns,0),y_rate_sq(ns,0);
  const double length=reference.positions().back()-reference.positions().front();
  const double rho_scale=gas.primitive(reference.states().front()).rho;
  const double u_scale=std::max(1.0,gas.primitive(reference.states().front()).u);
  for(unsigned int j=0;j<op.n_cells();++j)
    {
      const double left=op.x_left(j),right=op.x_right(j),h=right-left;
      const auto q=reference.quadrature(left,right,
                                         std::max(8u,degree+3));
      State reference_mean(gas.n_components(),0);
      for(unsigned int a=0;a<q.size();++a)
        {
          const double position=left+h*q.point(a)[0];
          const State target=reference.sample(position);
          const State actual=op.sample(solution,j,q.point(a)[0]);
          const Primitive vt=gas.primitive(target),va=gas.primitive(actual);
          const double weight=h*q.weight(a)/length;
          result.T_rms+=weight*std::pow(va.T-vt.T,2);
          result.T_max=std::max(result.T_max,std::abs(va.T-vt.T));
          result.rho_rms_relative+=weight*
            std::pow((va.rho-vt.rho)/rho_scale,2);
          result.u_rms_relative+=weight*
            std::pow((va.u-vt.u)/u_scale,2);
          for(unsigned int k=0;k<ns;++k)
            y_sq[k]+=weight*std::pow(va.Y[k]-vt.Y[k],2);
          for(unsigned int k=0;k<target.size();++k)
            reference_mean[k]+=q.weight(a)*target[k];
        }
      auto check_max_at=[&](double position) {
        const double unit=(position-left)/h;
        const double actual_T=gas.primitive(op.sample(solution,j,unit)).T;
        const double target_T=gas.primitive(reference.sample(position)).T;
        result.T_max=std::max(result.T_max,std::abs(actual_T-target_T));
      };
      check_max_at(left);
      for(auto it=std::upper_bound(reference.positions().begin(),reference.positions().end(),left);
          it!=reference.positions().end() && *it<right;++it) check_max_at(*it);
      check_max_at(right);
      const State mean=op.mean(solution,j);
      for(unsigned int k=0;k<mean.size();++k)
        result.mean_error=std::max(result.mean_error,
          std::abs(mean[k]-reference_mean[k])/
          std::max(1.0,std::abs(reference_mean[k])));
    }
  result.T_rms=std::sqrt(parallel::sum(result.T_rms));
  result.rho_rms_relative=std::sqrt(parallel::sum(result.rho_rms_relative));
  result.u_rms_relative=std::sqrt(parallel::sum(result.u_rms_relative));
  result.T_max=parallel::maximum(result.T_max);
  result.mean_error=parallel::maximum(result.mean_error);
  result.positivity_adjustment_max_relative=parallel::maximum(result.positivity_adjustment_max_relative);
  for(auto &value:y_sq) value=parallel::sum(value);
  for(double value:y_sq)
    result.Y_rms_max=std::max(result.Y_rms_max,std::sqrt(value));

  Vector explicit_rhs,implicit_rhs;
  op.apply_explicit(solution,explicit_rhs,0);
  op.apply_implicit(solution,implicit_rhs);
  explicit_rhs+=implicit_rhs;
  // Boundary models differ from Cantera's free-flame inlet/outlet. Omit two
  // cells at each end so the adjacent BR2 lift is not called an interior error.
  double interior_length=0;
  for(unsigned int j=0;j<op.n_cells();++j)
    {
      if(op.first_global_cell()+j<2 || op.first_global_cell()+j+2>=cells) continue;
      const double h=op.x_right(j)-op.x_left(j);
      interior_length+=h;
      const dealii::QGauss<1> q(std::max(6u,degree+3));
      for(unsigned int a=0;a<q.size();++a)
        {
          const State U=op.sample(solution,j,q.point(a)[0]);
          const State R=op.sample(explicit_rhs,j,q.point(a)[0]);
          const Primitive v=gas.primitive(U);
          const double weight=h*q.weight(a);
          result.T_rate_rms+=weight*
            std::pow(temperature_rate(gas,U,R),2);
          result.mass_rate_rms+=weight*std::pow(R[0]/v.rho,2);
          double dependent_rate=0;
          for(unsigned int k=0;k+1<ns;++k)
            {
              const double rate=(R[3+k]-v.Y[k]*R[0])/v.rho;
              y_rate_sq[k]+=weight*rate*rate;
              dependent_rate-=rate;
            }
          y_rate_sq.back()+=weight*dependent_rate*dependent_rate;
        }
    }
  interior_length=parallel::sum(interior_length);
  result.T_rate_rms=std::sqrt(parallel::sum(result.T_rate_rms)/interior_length);
  result.mass_rate_rms=std::sqrt(parallel::sum(result.mass_rate_rms)/interior_length);
  for(auto &value:y_rate_sq) value=parallel::sum(value);
  for(double value:y_rate_sq)
    result.Y_rate_rms_max=std::max(result.Y_rate_rms_max,
                                   std::sqrt(value/interior_length));

  if(step_dt>0)
    {
      const Vector before=solution;
      Limiter limiter(op,false,.1);
      IMEXARK3 integrator(op,limiter);
      integrator.step(solution,0,step_dt);
      for(unsigned int j=0;j<op.n_cells();++j)
        {
          const auto q=reference.quadrature(op.x_left(j),op.x_right(j),
                                             std::max(8u,degree+3));
          for(unsigned int a=0;a<q.size();++a)
            {
              const double old_T=gas.primitive(
                op.sample(before,j,q.point(a)[0])).T;
              const double new_T=gas.primitive(
                op.sample(solution,j,q.point(a)[0])).T;
              result.step_T_change_max=std::max(result.step_T_change_max,
                                                 std::abs(new_T-old_T));
            }
        }
      result.step_T_change_max=parallel::maximum(result.step_T_change_max);
    }
  return result;
}
} // namespace

int main(int argc,char **argv)
{
  parallel::Session mpi(argc,argv);
  if(argc!=7 && argc!=8)
    {
      std::cerr<<"usage: reactive_flame_resolved mechanism transport flame.csv "
               <<"sipg|br2 cells degree [step_dt_seconds]\n";
      return 2;
    }
  try
    {
      const std::string method_name=argv[4];
      const ViscousMethod method=method_name=="sipg"?ViscousMethod::sipg:
        method_name=="br2"?ViscousMethod::br2:ViscousMethod::none;
      if(method==ViscousMethod::none)
        throw std::runtime_error("method must be sipg or br2");
      const unsigned int cells=static_cast<unsigned int>(std::stoul(argv[5]));
      const unsigned int degree=static_cast<unsigned int>(std::stoul(argv[6]));
      const double dt=argc==8?std::stod(argv[7]):0;
      if(cells<6 || degree<1 || dt<0 || !std::isfinite(dt))
        throw std::runtime_error("invalid cells, degree, or time step");
      Mechanism mechanism;
      mechanism.load(argv[1]);
      Physics gas(mechanism);
      Transport transport(mechanism,gas);
      transport.load(argv[2]);
      FlameReference reference(argv[3],mechanism,gas);
      const Metrics m=verify(gas,transport,reference,method,degree,cells,dt);
      std::cout<<std::setprecision(12)
               <<"method="<<method_name<<" cells="<<cells<<" degree="<<degree
               <<" dofs="<<cells*(degree+1)*gas.n_components()
               <<" h_m="<<(reference.positions().back()-reference.positions().front())/cells
               <<" reference_grid_points="<<reference.positions().size()
               <<" reference_inlet_speed_m_per_s="
               <<gas.primitive(reference.states().front()).u
               <<" T_rms_K="<<m.T_rms<<" T_max_K="<<m.T_max
               <<" rho_rms_relative="<<m.rho_rms_relative
               <<" u_rms_relative="<<m.u_rms_relative
               <<" Y_rms_max="<<m.Y_rms_max
               <<" conservative_mean_error="<<m.mean_error
               <<" positivity_adjustment_max_relative="
               <<m.positivity_adjustment_max_relative
               <<" interior_T_rate_rms_K_per_s="<<m.T_rate_rms
               <<" interior_mass_rate_rms_per_s="<<m.mass_rate_rms
               <<" interior_Y_rate_rms_max_per_s="<<m.Y_rate_rms_max;
      if(dt>0) std::cout<<" step_dt_s="<<dt
                         <<" step_T_change_max_K="<<m.step_T_change_max;
      std::cout<<'\n';
      return 0;
    }
  catch(const std::exception &e)
    {
      std::cerr<<"resolved flame verification failed: "<<e.what()<<'\n';
      return 1;
    }
}
