#include "DGOperator.h"
#include "Mechanism.h"
#include <deal.II/base/quadrature_lib.h>
#ifdef REACTIVE_MPI_TEST
#include "Parallel.h"
#endif
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace reactive;

namespace
{
double legendre(unsigned int p,double x)
{
  if(p==0) return 1;
  double a=1,b=x;
  for(unsigned int n=1;n<p;++n)
    { const double c=((2*n+1)*x*b-n*a)/(n+1); a=b; b=c; }
  return b;
}

void near(double actual,double expected,const char *message)
{
  if(!std::isfinite(actual) || std::abs(actual-expected)>5e-8*std::max(1.0,std::abs(expected)))
    throw std::runtime_error(std::string(message)+": "+std::to_string(actual)+" vs "+std::to_string(expected));
}

void check_projection(const DGOperator &exact,const DGOperator &lumped,
                      const Physics &gas,const State &uniform)
{
  const unsigned p=exact.degree();
  const auto smooth=[&](double x) {
    State Y(gas.n_components()-2,0);
    Y[0]=.02+.005*std::sin(x); Y.back()=1-Y[0];
    double R=0; for(unsigned k=0;k<Y.size();++k) R+=Y[k]*gas.species_gas_constant(k);
    const double T=1000+150*std::sin(1.3*x),pressure=101325*(1+.03*std::cos(x));
    return gas.conservative(pressure/(R*T),30+5*x,T,Y);
  };
  DGOperator::Vector nodal,other,l2,implicit_default;
  exact.project_initial(nodal,smooth,InitialProjection::nodal);
  lumped.project_initial(other,smooth,InitialProjection::nodal);
  for(unsigned i=0;i<nodal.size();++i)
    if(nodal[i]!=other[i]) throw std::runtime_error("Evolution mass changed nodal projection");
  const dealii::Quadrature<1> points=p==0?
    dealii::Quadrature<1>(dealii::QGauss<1>(1)):
    dealii::Quadrature<1>(dealii::QGaussLobatto<1>(p+1));
  for(unsigned j=0;j<exact.n_cells();++j)
    for(const auto &point:points.get_points())
      {
        const double xi=point[0],x=exact.x_left(j)+(exact.x_right(j)-exact.x_left(j))*xi;
        const auto actual=exact.sample(nodal,j,xi),expected=smooth(x);
        for(unsigned k=0;k<actual.size();++k)
          near(actual[k],expected[k],"Nodal projection changed supplied node state");
        const auto v=gas.primitive(actual);
        near(v.T,1000+150*std::sin(1.3*x),"Nodal temperature differs from prescribed field");
        near(v.p,101325*(1+.03*std::cos(x)),"Nodal pressure differs from prescribed field");
      }
  // An unresolved polynomial has a known cell integral. L2 must retain it,
  // even though nodal interpolation generally represents a different inventory.
  const auto polynomial=[&](double x) {
    State U=uniform; for(double &v:U) v*=1+.02*std::pow((x+2)/4,p+2); return U;
  };
  exact.project_initial(l2,polynomial,InitialProjection::l2);
  exact.project_initial(implicit_default,polynomial);
  for(unsigned i=0;i<l2.size();++i)
    if(l2[i]!=implicit_default[i]) throw std::runtime_error("Default L2 projection changed");
  for(unsigned j=0;j<exact.n_cells();++j)
    {
      const double a=(exact.x_left(j)+2)/4,b=(exact.x_right(j)+2)/4;
      const double factor=1+.02*(std::pow(b,p+3)-std::pow(a,p+3))/((p+3)*(b-a));
      const auto mean=exact.mean(l2,j);
      for(unsigned k=0;k<mean.size();++k)
        near(mean[k],uniform[k]*factor,"L2 projection lost conservative cell average");
    }
  const State right=gas.conservative(.35,3,1200,State(gas.primitive(uniform).Y));
  exact.project_initial(nodal,[&](double x){return x<0?uniform:right;},InitialProjection::nodal);
  for(unsigned j=0;j<exact.n_cells();++j)
    for(double xi:{0.,.3,1.})
      {
        const auto U=exact.sample(nodal,j,xi);
        const auto &expected=exact.x_right(j)<=0?uniform:right;
        for(unsigned k=0;k<U.size();++k)
          near(U[k],expected[k],"Nodal projection used the opposite trace at a discontinuous face");
      }
  // Projection must not silently clip a species value or invoke correction.
  State signed_state=uniform; signed_state[3]=-1e-10;
  exact.project_initial(nodal,[&](double){return signed_state;},InitialProjection::nodal);
  for(unsigned j=0;j<exact.n_cells();++j)
    if(exact.sample(nodal,j,.5)[3]>=0)
      throw std::runtime_error("Projection silently corrected a negative species value");
}
}

int main(int argc,char **argv)
{
#ifdef REACTIVE_MPI_TEST
  parallel::Session mpi(argc,argv);
#endif
  try
    {
      if(argc!=2) throw std::runtime_error("Expected mechanism path");
      Mechanism mechanism; mechanism.load(argv[1]);
      Physics gas(mechanism,false);
      State Y(mechanism.n_species(),0); Y.back()=1;
      const State uniform=gas.conservative(0.2,0,1000,Y);
      CharacteristicBoundary boundary(gas,uniform,uniform);
      for(unsigned int p=0;p<=8;++p)
        {
          DGOperator exact(gas,boundary,p,4,-2,2,FluxType::lf,0.05,10,true,
            nullptr,ViscousMethod::none,TransportBoundary::zero_flux,8,4,
            positivity::Method::aswin,MassMatrixType::exact);
          DGOperator nodal(gas,boundary,p,4,-2,2,FluxType::lf,0.05,10,true,
            nullptr,ViscousMethod::none,TransportBoundary::zero_flux,8,4,
            positivity::Method::aswin,MassMatrixType::lobatto);
          check_projection(exact,nodal,gas,uniform);
          auto initial=[&](double x) {
            State value=uniform;
            for(double &v:value) v*=1+1e-4*legendre(p,x/2);
            return value;
          };
          DGOperator::Vector first,second;
          exact.project_initial(first,initial); nodal.project_initial(second,initial);
          if(first.size()!=second.size()) throw std::runtime_error("Projection layout differs");
          for(unsigned int i=0;i<first.size();++i)
            if(first[i]!=second[i]) throw std::runtime_error("Mass choice changed initial projection");
          for(unsigned int j=0;j<exact.n_cells();++j)
            for(double xi:{0.0,0.19,0.5,0.81,1.0})
              {
                const double x=exact.x_left(j)+(exact.x_right(j)-exact.x_left(j))*xi;
                const auto value=exact.sample(first,j,xi),expected=initial(x);
                for(unsigned int k=0;k<value.size();++k)
                  near(value[k],expected[k],"Polynomial projection failed");
              }
          // With GLL source quadrature, a degree-p forcing has its highest
          // Legendre coefficient multiplied by (2p+1)/p under the exact mass.
          // Nodal mass reproduces the forcing values at the GLL nodes. This
          // exercises the assembled operator, rather than reading its matrix.
          for(DGOperator *op:{&exact,&nodal})
            {
              DGOperator::Vector state,residual;
              op->project_initial(state,[&](double){return uniform;});
              op->set_manufactured_forcing([&](double x,double) {
                State force(gas.n_components(),0); force[0]=legendre(p,x); return force;
              });
              op->apply_explicit(state,residual,0);
              const dealii::Quadrature<1> nodes=p==0?
                dealii::Quadrature<1>(dealii::QGauss<1>(1)):
                dealii::Quadrature<1>(dealii::QGaussLobatto<1>(p+1));
              for(unsigned int j=0;j<op->n_cells();++j)
                {
                  const double a=op->x_left(j),b=op->x_right(j),h=b-a;
                  for(const auto &point:nodes.get_points())
                    {
                      const double xi=point[0],x=a+h*xi;
                      double expected=legendre(p,x);
                      if(p && op->mass_matrix_type()==MassMatrixType::exact)
                        expected+=(p+1.0)/p*std::pow(h/2,p)*legendre(p,2*xi-1);
                      near(op->sample(residual,j,xi)[0],expected,"Incorrect mass-inverted polynomial source");
                    }
                  const double mean=p==0?1:
                    (legendre(p+1,b)-legendre(p-1,b)-legendre(p+1,a)+legendre(p-1,a))/((2*p+1)*h);
                  near(op->mean(residual,j)[0],mean,"Mass matrix changed integrated source balance");
                }
            }
        }
      std::cout<<"PASS L2/nodal projection, nodal thermodynamics, one-sided traces, separate correction, exact/GLL evolution mass and source conservation: p=0 through 8\n";
      return 0;
    }
  catch(const std::exception &e) { std::cerr<<e.what()<<'\n'; return 1; }
}
