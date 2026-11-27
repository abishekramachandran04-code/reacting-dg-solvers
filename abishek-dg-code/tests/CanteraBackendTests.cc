#include "Parameters.h"
#include <cantera/base/Solution.h>
#include <cantera/kinetics/Kinetics.h>
#include <cantera/thermo/ThermoPhase.h>
#include <cantera/transport/Transport.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>

using namespace reactive;
namespace {
void require(bool condition,const char *message)
{ if(!condition) throw std::runtime_error(message); }
void close(double a,double b,const char *message,double tolerance=2e-9)
{ require(std::isfinite(a) && std::isfinite(b) &&
          std::abs(a-b)<=tolerance*std::max({1.0,std::abs(a),std::abs(b)}),message); }
}
int main(int argc,char **argv)
{
  try {
    if(argc!=2) throw std::runtime_error("Expected mechanism YAML or legacy alias");
    Parameters defaults;
    require(defaults.correction==positivity::Method::aswin,"Aswin correction is not the default");
    require(defaults.flux==FluxType::hllc && defaults.viscous==ViscousMethod::br2 &&
            defaults.mass_matrix==MassMatrixType::exact,"Requested spatial defaults changed");
    Mechanism mechanism; mechanism.load(argv[1]);
    Physics physics(mechanism); Transport transport(mechanism,physics);
    auto reference=Cantera::newSolution(mechanism.yaml_file(),"","mixture-averaged");
    auto gas=reference->thermo();
    const unsigned ns=mechanism.n_species();
    State Y(ns),X(ns),omega(ns),enthalpy(ns),diffusion(ns);
    for(unsigned k=0;k<ns;++k) Y[k]=double(k+1)/(ns*(ns+1)/2.0);
    for(double T:{400.0,900.0,1200.0,2500.0}) for(double pressure:{101325.0,810600.0}) {
      gas->setMassFractions(Y.data()); gas->setState_TP(T,pressure);
      const double rho=gas->density(),u=13;
      const State U=physics.conservative(rho,u,T,Y);
      const auto v=physics.primitive(U);
      close(v.T,T,"Cantera UV temperature recovery mismatch");
      close(v.p,pressure,"Cantera pressure mismatch");
      close(v.cp,gas->cp_mass(),"Cantera cp mismatch");
      close(v.cv,gas->cv_mass(),"Cantera cv mismatch");
      close(v.c,gas->soundSpeed(),"Cantera sound speed mismatch");
      close(U[2]/rho,gas->intEnergy_mass()+.5*u*u,"Total energy / formation energy mismatch");
      const auto source=physics.chemistry(U);
      require(source[0]==0 && source[1]==0 && source[2]==0,"Chemistry sources a conserved fluid variable");
      reference->kinetics()->getNetProductionRates(omega.data());
      const auto rates=mechanism.rates(rho,T,Y);
      for(unsigned k=0;k<ns;++k)
        close(rates[k],omega[k]*gas->molecularWeight(k),"Cantera source / kmol conversion mismatch");

      State gradient(U.size(),0),Yx(ns,0);
      const double rhox=.02,ux=.3,Tx=3e4;
      gas->getPartialMolarEnthalpies(enthalpy.data());
      reference->transport()->getMixDiffCoeffs(diffusion.data());
      gas->getMoleFractions(X.data());
      double ex=v.cv*Tx;
      for(unsigned k=0;k+1<ns;++k) { Yx[k]=.01*(k+1); Yx.back()-=Yx[k]; }
      for(unsigned k=0;k<ns;++k) {
        enthalpy[k]/=gas->molecularWeight(k);
        ex+=(enthalpy[k]-Cantera::GasConstant/gas->molecularWeight(k)*T)*Yx[k];
      }
      gradient[0]=rhox; gradient[1]=rhox*u+rho*ux;
      gradient[2]=rhox*(gas->intEnergy_mass()+.5*u*u)+rho*(ex+u*ux);
      for(unsigned k=0;k+1<ns;++k) gradient[3+k]=rhox*Y[k]+rho*Yx[k];
      const auto point=transport.evaluate(U,gradient);
      close(point.viscosity,reference->transport()->viscosity(),"Cantera viscosity mismatch",1e-12);
      close(point.conductivity,reference->transport()->thermalConductivity(),"Cantera conductivity mismatch",1e-12);
      close(point.Zx[1],Tx,"Conservative-to-temperature gradient mismatch");
      State raw(ns); double sum_raw=0,sum_Xx=0;
      for(unsigned k=0;k+1<ns;++k) sum_Xx+=point.Zx[2+k];
      for(unsigned k=0;k<ns;++k) {
        const double Xx=k+1<ns?point.Zx[2+k]:-sum_Xx;
        raw[k]=rho*gas->molecularWeight(k)/gas->meanMolecularWeight()*diffusion[k]*Xx;
        sum_raw+=raw[k];
      }
      double heat=point.viscosity*4.0/3.0*u*ux+point.conductivity*Tx;
      double sum_species=0;
      for(unsigned k=0;k<ns;++k) {
        const double corrected=raw[k]-Y[k]*sum_raw;
        if(k+1<ns) {
          close(point.G[3+k],corrected,"Corrected Cantera diffusion flux mismatch",1e-11);
          sum_species+=point.G[3+k];
        } else close(-sum_species,corrected,"Dependent-species diffusion does not close",1e-11);
        heat+=enthalpy[k]*corrected;
      }
      close(point.G[2],heat,"Species-enthalpy heat flux mismatch");
      for(auto flux:{FluxType::lf,FluxType::hllc}) {
        const State actual=physics.numerical_flux(U,U,flux,.05,10),expected=physics.physical_flux(U);
        for(unsigned k=0;k<U.size();++k) close(actual[k],expected[k],"Constant-state flux inconsistency");
      }
    }
    // Case-8 pressure outlet: prescribed pressure, outgoing isentropic state,
    // and no influence on a supersonic outflow.
    {
      const auto inside=physics.conservative(.2,25,1200,Y);
      const auto v=physics.primitive(inside);
      mechanism.set_TDY(v.T,v.rho,v.Y);
      const double entropy=mechanism.thermo().entropy_mass();
      const auto reference=physics.conservative_from_pressure(v.rho,0,v.p*1.01,Y);
      const auto outlet=physics.primitive(physics.pressure_outlet(inside,reference,1));
      close(outlet.p,v.p*1.01,"Pressure outlet did not prescribe pressure");
      mechanism.set_TDY(outlet.T,outlet.rho,outlet.Y);
      close(mechanism.thermo().entropy_mass(),entropy,"Pressure outlet changed outflow entropy");
      require(outlet.u<v.u,"Raising outlet pressure must decelerate outflow");
      const auto supersonic=physics.conservative(v.rho,2*v.c,v.T,Y);
      require(physics.pressure_outlet(supersonic,reference,1)==supersonic,"Supersonic outlet was modified");
    }
    State roundoff_Y=Y; roundoff_Y.back()+=5e-9;
    const auto roundoff_state=physics.conservative(.2,0,1300,roundoff_Y);
    close(physics.primitive(roundoff_state).T,1300,"Composition normalization changed initialization temperature",2e-11);
    // Numerical chemistry Jacobians must not inherit clipping at trace species.
    State trace(ns,0); trace[0]=.02; trace.back()=.98;
    State probe=physics.conservative(.2,0,1200,trace); probe[4]=-1e-10*probe[0];
    physics.primitive(probe,1e-4,true);
    State signed_Y(ns); mechanism.thermo().getMassFractions(signed_Y.data());
    require(signed_Y[1]<0,"Numerical Jacobian probe was clipped by Cantera");
    for(double value:physics.chemistry(probe,true))
      require(std::isfinite(value),"Trace-species chemistry Jacobian probe is nonfinite");
    auto nodes=positivity::Polynomial{probe};
    const double energy=nodes[0][2];
    positivity::correct_aswin(nodes,physics);
    require(nodes[0][4]==0 && nodes[0][2]==energy,"Aswin correction changed energy or failed to clip species");
    std::cout<<"PASS direct Cantera UV, cp/cv, sound speed, energy, rates, transport, corrected diffusion, heat flux, probe and defaults\n"
             <<"mechanism="<<mechanism.yaml_file()<<" species="<<ns<<" reactions="<<mechanism.n_reactions()<<'\n';
  } catch(const std::exception &e) { std::cerr<<"FAIL "<<e.what()<<'\n'; return 1; }
}
