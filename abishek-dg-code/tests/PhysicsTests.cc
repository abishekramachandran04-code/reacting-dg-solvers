#include "Boundary.h"
#include "IMEXARK3.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>

using namespace reactive;
namespace
{
void check(bool value,const char *message)
{
  if (!value) throw std::runtime_error(message);
}
bool close(double a,double b,double relative=1e-9)
{
  return std::abs(a-b)<=relative*std::max({1.0,std::abs(a),std::abs(b)});
}
}
int main(int argc,char **argv)
{
  try
    {
      if (argc!=2) throw std::runtime_error("Expected mechanism path");
      Mechanism mechanism;
      mechanism.load(argv[1]);
      check(mechanism.n_species()==10,"Wrong species count");
      check(mechanism.n_reactions()==29,"Wrong reaction count");
      Physics gas(mechanism);
      State Y(10,0);
      Y[0]=0.025; Y[1]=0.0001; Y[2]=0.0001; Y[3]=0.2;
      Y[4]=0.0001; Y[5]=0.02; Y[9]=0.7547;
      const double lower=gas.min_temperature(),upper=gas.max_temperature();
      const State lower_state=gas.conservative(0.2,0.0,lower,Y);
      const State upper_state=gas.conservative(0.2,0.0,upper,Y);
      check(gas.conservative(0.2,0.0,std::nextafter(lower,0.0),Y)==lower_state,
            "Roundoff below minimum temperature was not clamped");
      check(gas.conservative(0.2,0.0,
             std::nextafter(upper,std::numeric_limits<double>::infinity()),Y)==upper_state,
            "Roundoff above maximum temperature was not clamped");
      bool rejected=false;
      try { gas.conservative(0.2,0.0,lower-1e-6,Y); }
      catch (const std::runtime_error &) { rejected=true; }
      check(rejected,"Material temperature undershoot was accepted");
      const State U=gas.conservative(0.2,0.0,1600,Y);
      const auto v=gas.primitive(U);
      check(close(v.T,1600,1e-10),"Temperature inversion failed");
      check(close(v.p,0.2*v.R*1600,1e-10),"EOS pressure failed");
      const auto omega=mechanism.rates(v.rho,v.T,v.Y);
      const double sum=std::accumulate(omega.begin(),omega.end(),0.0);
      double scale=0;
      for (double w:omega) scale+=std::abs(w);
      check(std::abs(sum)<=1e-10*std::max(1.0,scale),
            "Reaction rates do not conserve mass");
      check(scale>0,"Chemistry source unexpectedly zero");
      const auto source=gas.chemistry(U);
      check(source[0]==0 && source[1]==0 && source[2]==0,
            "Chemistry must not source mass, momentum, total energy");
      for (auto type:{FluxType::lf,FluxType::hllc,FluxType::hllc_low_mach})
        {
          const State f=gas.numerical_flux(U,U,type,0.05,10.0);
          const State physical=gas.physical_flux(U);
          for (unsigned int k=0;k<f.size();++k)
            check(close(f[k],physical[k]),"Inconsistent numerical flux");
        }
      const State slow_left=gas.conservative(0.2,0.1,1200,Y);
      const State slow_right=gas.conservative(0.2,-0.1,1200,Y);
      const State normal_hllc=gas.numerical_flux(
        slow_left,slow_right,FluxType::hllc,0.05,10);
      const State low_mach_hllc=gas.numerical_flux(
        slow_left,slow_right,FluxType::hllc_low_mach,0.05,10);
      check(low_mach_hllc[1]<normal_hllc[1],
            "Low-Mach correction did not reduce pressure dissipation");
      check(close(low_mach_hllc[0],normal_hllc[0]),
            "Low-Mach correction changed mass flux");
      for (unsigned int k=3;k<normal_hllc.size();++k)
        check(close(low_mach_hllc[k],normal_hllc[k]),
              "Low-Mach correction changed species flux");
      // A right-going subsonic outlet keeps the outgoing acoustic amplitude
      // and removes the incoming amplitude relative to its far-field reference.
      State reference=gas.conservative(0.2,80,1200,Y);
      State interior=gas.conservative_from_pressure(
        0.201,81,gas.primitive(reference).p*1.001,Y);
      CharacteristicBoundary bc(gas,reference,reference);
      State ghost=bc.ghost(1,interior,0);
      const auto r=gas.primitive(reference), i=gas.primitive(interior);
      const auto g=gas.primitive(ghost);
      const double Z=r.rho*r.c;
      const double incoming=(g.p-r.p)-Z*(g.u-r.u);
      const double outgoing=(g.p-r.p)+Z*(g.u-r.u);
      const double outgoing_interior=(i.p-r.p)+Z*(i.u-r.u);
      check(std::abs(incoming)<1e-7*std::max(1.0,std::abs(outgoing_interior)),
            "Outlet injected an incoming acoustic amplitude");
      check(close(outgoing,outgoing_interior,1e-8),
            "Outlet did not preserve outgoing acoustic amplitude");
      for (unsigned int k=0;k<Y.size();++k)
        check(close(g.Y[k],i.Y[k]),"Outlet did not preserve species");
      State Yback=Y;
      Yback[0]-=0.001;
      Yback[3]+=0.001;
      const State backflow=gas.conservative(0.2,-30,1200,Yback);
      const auto gb=gas.primitive(bc.ghost(1,backflow,0));
      for (unsigned int k=0;k<Y.size();++k)
        check(close(gb.Y[k],Y[k]),"Backflow must take incoming composition");
      for (unsigned int stage=0;stage<ARK3Tableau::stages;++stage)
        {
          double ex=0,im=0;
          for (unsigned int previous=0;previous<ARK3Tableau::stages;++previous)
            {
              ex+=ARK3Tableau::explicit_a[stage][previous];
              im+=ARK3Tableau::implicit_a[stage][previous];
            }
          check(close(ex,ARK3Tableau::c[stage],1e-13),
                "Explicit ARK row sum mismatch");
          check(close(im,ARK3Tableau::c[stage],1e-13),
                "Implicit ARK row sum mismatch");
        }
      std::cout<<"Physics, full mechanism, fluxes and characteristics: OK\n";
      return 0;
    }
  catch (const std::exception &e)
    {
      std::cerr<<e.what()<<"\n";
      return 1;
    }
}
