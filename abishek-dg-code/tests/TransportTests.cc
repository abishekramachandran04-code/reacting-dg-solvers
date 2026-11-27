#include "Mechanism.h"
#include "Physics.h"
#include "Transport.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace reactive;

int main(int argc,char **argv)
{
  try
    {
      if (argc!=3) throw std::runtime_error("Expected mechanism and transport paths");
      Mechanism mechanism;
      mechanism.load(argv[1]);
      Physics gas(mechanism);
      Transport transport(mechanism,gas);
      transport.load(argv[2]);
      State Y={0.02,0.001,0.001,0.21,0.001,0.01,0.001,0.001,0.001,0.754};
      double R=0;
      for (unsigned int k=0;k<Y.size();++k)
        R+=Y[k]*R_universal/mechanism.all_species()[k].molecular_weight;
      const double rho=101325/(R*1500);
      const State U=gas.conservative(rho,1,1500,Y);
      const auto property=transport.evaluate(U,State(U.size(),0.0));
      const auto close=[](double got,double expected,double tolerance) {
        return std::abs(got-expected)<=tolerance*std::abs(expected);
      };
      // Independent Cantera 3.2.0 values from the source h2o2.yaml.
      if (!close(property.viscosity,5.50333320198525e-5,0.005) ||
          !close(property.conductivity,0.1734038985008542,0.005))
        throw std::runtime_error("Transport mixture coefficients differ from Cantera");
      const double dx=1e-5;
      auto perturbed=[&](double sign) {
        State shifted=Y;
        shifted[0]+=sign*dx*0.002;
        shifted.back()-=sign*dx*0.002;
        return gas.conservative(rho+sign*dx*0.01,
                                1+sign*dx*2,1500+sign*dx*100,shifted);
      };
      const State plus=perturbed(1),minus=perturbed(-1);
      State Ux(U.size());
      for (unsigned int k=0;k<U.size();++k)
        Ux[k]=(plus[k]-minus[k])/(2*dx);
      const auto point=transport.evaluate(U,Ux);
      if (point.G[0]!=0 || !close(point.G[1],4*point.viscosity*point.Zx[0]/3,1e-10))
        throw std::runtime_error("Mass or stress flux identity failed");
      double enthalpy_diffusion=0;
      for (unsigned int k=0;k<Y.size()-1;++k)
        enthalpy_diffusion+=
          (mechanism.all_species()[k].h(1500)-
           mechanism.all_species().back().h(1500))*point.G[3+k];
      const double energy=point.Z[0]*point.G[1]+
        point.conductivity*point.Zx[1]+enthalpy_diffusion;
      if (!close(point.G[2],energy,1e-10))
        throw std::runtime_error("Diffusing-species enthalpy identity failed");
      const auto pure=gas.conservative(0.1,0,1000,
        State{0,0,0,0,0,0,0,0,0,1});
      const auto pure_point=transport.evaluate(pure,State(pure.size(),0.0));
      if (!(pure_point.viscosity>0 && pure_point.conductivity>0))
        throw std::runtime_error("Pure-species transport limit failed");
      std::cout<<"Transport coefficient and flux tests passed\n";
    }
  catch (const std::exception &e)
    {
      std::cerr<<e.what()<<'\n';
      return 1;
    }
}
