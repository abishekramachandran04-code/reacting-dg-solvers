#include "Transport.h"
#include <cantera/thermo/ThermoPhase.h>
#include <cantera/transport/Transport.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>

namespace reactive
{
void Transport::load(const std::string &file)
{
  // Old command lines may still provide a .transport file. Validate only its
  // species-order contract; do not interpolate or use its property values.
  if(file.empty()) return;
  std::ifstream input(file);
  if(!input) throw std::runtime_error("Cannot open legacy transport header: "+file);
  std::string tag;
  while(input>>tag && !tag.empty() && tag[0]=='#') {
    std::string rest; std::getline(input,rest);
  }
  unsigned ns=0,count=0; double pressure=0;
  input>>ns>>count>>pressure;
  if(tag!="transport_table" || ns!=n_species() || !input)
    throw std::runtime_error("Invalid legacy transport header");
  input>>tag;
  if(tag!="species") throw std::runtime_error("Missing legacy transport species list");
  for(unsigned k=0;k<ns;++k) {
    std::string name; input>>name;
    if(!input || name!=mechanism.all_species()[k].name)
      throw std::runtime_error("Transport/mechanism species order mismatch");
  }
}

TransportPoint Transport::evaluate(const State &U,const State &Ux,
                                    bool jacobian_probe) const
{
  const unsigned int ns=n_species(), nc=ns+2, nz=ns+1;
  if (U.size()!=nc || Ux.size()!=nc)
    throw std::runtime_error("Transport state/gradient size mismatch");
  const auto v=physics.primitive(U,jacobian_probe?1e-4:1e-12,jacobian_probe);
  const auto &sp=mechanism.all_species();
  auto &gas=mechanism.thermo();
  auto &transport=mechanism.transport();
  const double mixture_mu=transport.viscosity();
  const double lambda=transport.thermalConductivity();
  State diffusion(ns),enthalpy(ns);
  transport.getMixDiffCoeffs(diffusion.data());
  gas.getPartialMolarEnthalpies(enthalpy.data());
  for(unsigned k=0;k<ns;++k) enthalpy[k]/=(1000.0*sp[k].molecular_weight);
  double reciprocal_mw=0;
  for (unsigned int k=0;k<ns;++k)
    reciprocal_mw+=v.Y[k]/sp[k].molecular_weight;
  const double mw=1/reciprocal_mw;
  State X(ns),Yx(ns),Xx(ns);
  for (unsigned int k=0;k<ns;++k)
    X[k]=mw*v.Y[k]/sp[k].molecular_weight;
  const double rhox=Ux[0];
  const double ux=(Ux[1]-v.u*rhox)/v.rho;
  for (unsigned int k=0;k<ns-1;++k)
    {
      Yx[k]=(Ux[3+k]-v.Y[k]*rhox)/v.rho;
      Yx.back()-=Yx[k];
    }
  const double e=U[2]/v.rho-0.5*v.u*v.u;
  const double ex=(Ux[2]-v.u*Ux[1]-(e-0.5*v.u*v.u)*rhox)/v.rho;
  double composition_energy=0,sum_Yx_over_W=0;
  for (unsigned int k=0;k<ns;++k)
    {
      composition_energy+=(enthalpy[k]-R_universal/sp[k].molecular_weight*v.T)*Yx[k];
      sum_Yx_over_W+=Yx[k]/sp[k].molecular_weight;
    }
  const double Tx=(ex-composition_energy)/v.cv;
  for (unsigned int k=0;k<ns;++k)
    Xx[k]=mw*(Yx[k]/sp[k].molecular_weight-X[k]*sum_Yx_over_W);
  State a(ns);
  for(unsigned k=0;k<ns;++k)
    a[k]=v.rho*sp[k].molecular_weight/mw*diffusion[k];
  TransportPoint out;
  out.viscosity=mixture_mu;
  out.conductivity=lambda;
  out.Z.assign(nz,0.0);
  out.Zx.assign(nz,0.0);
  out.Z[0]=v.u; out.Z[1]=v.T;
  out.Zx[0]=ux; out.Zx[1]=Tx;
  for (unsigned int k=0;k<ns-1;++k)
    { out.Z[2+k]=X[k]; out.Zx[2+k]=Xx[k]; }
  out.B.assign(nc,State(nz,0.0));
  const double longitudinal_mu=4*mixture_mu/3; // Stokes' hypothesis
  out.B[1][0]=longitudinal_mu;
  out.B[2][0]=v.u*longitudinal_mu;
  out.B[2][1]=lambda;
  for (unsigned int k=0;k<ns-1;++k)
    for (unsigned int l=0;l<ns-1;++l)
      {
        const double H=(k==l?a[k]:0)+v.Y[k]*(a[ns-1]-a[l]);
        out.B[3+k][2+l]=H;
        out.B[2][2+l]+=(enthalpy[k]-enthalpy[ns-1])*H;
      }
  if(part!=TransportPart::all)
    for(auto &row:out.B)
      for(unsigned l=0;l<nz;++l)
        if(!((part==TransportPart::stress && l==0) ||
             (part==TransportPart::heat && l==1) ||
             (part==TransportPart::species && l>=2))) row[l]=0;
  out.G.assign(nc,0.0);
  for (unsigned int k=0;k<nc;++k)
    for (unsigned int l=0;l<nz;++l)
      out.G[k]+=out.B[k][l]*out.Zx[l];
  return out;
}
double Transport::max_diffusivity(const State &U) const
{
  const auto v=physics.primitive(U);
  const auto point=evaluate(U,State(U.size(),0));
  double bound=std::max(4*point.viscosity/(3*v.rho),point.conductivity/(v.rho*v.cv));
  // In (u,T,X_independent) variables the frozen principal transport matrix
  // is block triangular. Bound its species block by its infinity norm;
  // enthalpy transport is included in the residual, and does not change
  // the eigenvalues of this principal block triangular matrix.
  const unsigned int ns=n_species();
  for(unsigned int k=0;k<ns-1;++k)
    {
      double row=0;
      for(unsigned int l=0;l<ns-1;++l)
        {
          double dR=0,sum=0;
          for(unsigned int j=0;j<ns-1;++j)
            {
              const double dY=point.B[3+j][2+l]/v.rho;
              dR+=physics.species_gas_constant(j)*dY; sum+=dY;
            }
          dR-=physics.species_gas_constant(ns-1)*sum;
          row+=std::abs((physics.species_gas_constant(k)*point.B[3+k][2+l]/v.rho-point.Z[2+k]*dR)/v.R);
        }
      bound=std::max(bound,row);
    }
  if(!std::isfinite(bound) || bound<0) throw std::runtime_error("Invalid explicit transport bound");
  return bound;
}
} // namespace reactive
