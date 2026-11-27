#include "Physics.h"
#include <cantera/thermo/ThermoPhase.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace reactive
{
State Physics::chemistry_jacobian(const State &U) const
{
  if(!has_chemistry()) return State((n_components()-3)*(n_components()-3),0.0);
  // Same smooth extension used by the finite-difference verification path.
  primitive(U,1e-8,true);
  return mechanism.constant_volume_jacobian();
}

double Physics::species_internal_energy(unsigned int k,double T) const
{
  return mechanism.all_species().at(k).internal_energy(T);
}
double Physics::species_gas_constant(unsigned int k) const
{
  return R_universal/mechanism.all_species().at(k).molecular_weight;
}
double Physics::min_temperature() const
{
  double T = 0;
  for (const auto &s : mechanism.all_species()) T = std::max(T,s.t_low);
  return T;
}
double Physics::max_temperature() const
{
  double T = std::numeric_limits<double>::infinity();
  for (const auto &s : mechanism.all_species()) T = std::min(T,s.t_high);
  return T;
}
Primitive Physics::primitive(const State &U,double negative_tolerance,bool signed_probe) const
{
  const unsigned int n = mechanism.n_species();
  if (U.size()!=n+2 || !(U[0]>0) || !std::isfinite(U[0]))
    throw std::runtime_error("Invalid conservative density/state size");
  for(double value:U)
    if(!std::isfinite(value)) throw std::runtime_error("Nonfinite conservative state");
  Primitive v;
  v.rho=U[0];
  v.u=U[1]/v.rho;
  v.Y.resize(n);
  double sum=0;
  for (unsigned int k=0; k<n-1; ++k)
    {
      v.Y[k]=U[3+k]/v.rho;
      if (v.Y[k] < -negative_tolerance)
        throw std::runtime_error("Negative species density");
      sum+=v.Y[k];
    }
  v.Y[n-1]=1-sum;
  if (v.Y[n-1] < -negative_tolerance)
    throw std::runtime_error("Negative dependent species");
  auto &gas=mechanism.thermo();
  // Accepted states use Aswin's normal Cantera setter. Only numerical
  // Jacobian probes use the smooth, unnormalized extension through Y_k=0.
  if(signed_probe) gas.setMassFractions_NoNorm(v.Y.data());
  else { gas.setMassFractions(v.Y.data()); gas.getMassFractions(v.Y.data()); }
  const double internal=U[2]/v.rho-0.5*v.u*v.u;
  gas.setState_UV(internal,1.0/v.rho,1e-11);
  v.T=gas.temperature(); v.p=gas.pressure();
  v.cp=gas.cp_mass(); v.cv=gas.cv_mass();
  v.R=Cantera::GasConstant/gas.meanMolecularWeight();
  v.c=gas.soundSpeed();
  const double allowance=signed_probe?1e-4:1e-9;
  if(!(v.T>=min_temperature()*(1-allowance) &&
       v.T<=max_temperature()*(1+allowance)))
    throw std::runtime_error("Mixture energy outside thermodynamic temperature range");
  if(!(v.p>0 && v.cv>0) || !std::isfinite(v.c))
    throw std::runtime_error("Invalid Cantera pressure/heat capacity/sound speed");
  return v;
}
State Physics::conservative(double rho,double u,double T,const State &Y) const
{
  const unsigned int n=mechanism.n_species();
  const double lower=min_temperature(),upper=max_temperature();
  const auto roundoff=[&](double bound) {
    return 64*std::numeric_limits<double>::epsilon()*
           std::max(1.0,std::abs(bound));
  };
  if (Y.size()!=n || !(rho>0) || !std::isfinite(T) ||
      T<lower-roundoff(lower) || T>upper+roundoff(upper))
    throw std::runtime_error("Invalid primitive state");
  // Pressure-to-temperature conversion at a thermodynamic endpoint can
  // differ by a few ulps; evaluate NASA polynomials inside their valid range.
  T=std::clamp(T,lower,upper);
  double sum=0;
  for (unsigned int k=0; k<n; ++k)
    {
      if (Y[k]<0) throw std::runtime_error("Negative mass fraction");
      sum+=Y[k];
    }
  if (std::abs(sum-1)>1e-8) throw std::runtime_error("Mass fractions do not sum to one");
  mechanism.set_TDY(T,rho,Y);
  const double e=mechanism.thermo().intEnergy_mass();
  State normalized_Y(n); mechanism.thermo().getMassFractions(normalized_Y.data());
  State U(n+2,0);
  U[0]=rho; U[1]=rho*u; U[2]=rho*(e+0.5*u*u);
  for (unsigned int k=0; k<n-1; ++k) U[3+k]=rho*normalized_Y[k];
  return U;
}
State Physics::conservative_from_pressure(double rho,double u,double p,const State &Y) const
{
  double R=0;
  for (unsigned int k=0; k<Y.size(); ++k)
    R+=Y[k]*R_universal/mechanism.all_species()[k].molecular_weight;
  return conservative(rho,u,p/(rho*R),Y);
}
bool Physics::admissible(const State &U) const
{
  try { primitive(U); return true; }
  catch (const std::exception &) { return false; }
}
State Physics::pressure_outlet(const State &interior,const State &reference,double normal) const
{
  const auto in=primitive(interior);
  if(normal*in.u>=in.c) return interior;
  if(normal*in.u<=-in.c) return reference;
  const auto ref=primitive(reference);
  const auto &entropy_state=normal*in.u<0?ref:in;
  mechanism.set_TDY(entropy_state.T,entropy_state.rho,entropy_state.Y);
  auto &gas=mechanism.thermo();
  const double entropy=gas.entropy_mass(),dp=ref.p-in.p;
  // Outgoing acoustic invariant along a frozen-composition isentrope,
  // with variable cp: du + normal dp/(rho*c) = 0. Backflow takes reservoir Y,s.
  constexpr double nodes[4]={-.8611363115940526,-.3399810435848563,
                              .3399810435848563,.8611363115940526};
  constexpr double weights[4]={.3478548451374539,.6521451548625461,
                               .6521451548625461,.3478548451374539};
  double integral=0;
  for(unsigned q=0;q<4;++q) {
    gas.setState_SP(entropy,in.p+.5*(1+nodes[q])*dp,1e-11);
    integral+=.5*dp*weights[q]/(gas.density()*gas.soundSpeed());
  }
  gas.setState_SP(entropy,ref.p,1e-11);
  return conservative(gas.density(),in.u-normal*integral,gas.temperature(),entropy_state.Y);
}

State Physics::physical_flux(const State &U) const
{
  const Primitive v=primitive(U);
  State F(U.size());
  F[0]=U[1];
  F[1]=U[1]*v.u+v.p;
  F[2]=(U[2]+v.p)*v.u;
  for (unsigned int k=3; k<U.size(); ++k) F[k]=U[k]*v.u;
  return F;
}
State Physics::numerical_flux(const State &L,const State &R,FluxType type,
                              double mach_floor,double shock_guard) const
{
  const Primitive l=primitive(L),r=primitive(R);
  const State FL=physical_flux(L),FR=physical_flux(R);
  State F(L.size());
  const auto lf=[&]() {
    const double lambda=std::max(std::abs(l.u)+l.c,std::abs(r.u)+r.c);
    for (unsigned int k=0; k<F.size(); ++k)
      F[k]=0.5*(FL[k]+FR[k]-lambda*(R[k]-L[k]));
    return F;
  };
  if (type==FluxType::lf) return lf();
  const double SL=std::min(l.u-l.c,r.u-r.c);
  const double SR=std::max(l.u+l.c,r.u+r.c);
  if (SL>=0) return FL;
  if (SR<=0) return FR;
  const double AL=l.rho*(l.u-SL), AR=r.rho*(SR-r.u);
  if (!(AL+AR>1e-14)) return lf();
  const double SM=(l.p-r.p+AL*l.u+AR*r.u)/(AL+AR);
  const double pstar=(AR*l.p+AL*r.p+AL*AR*(l.u-r.u))/(AL+AR);
  if (!(pstar>0) || !(SM>SL && SM<SR)) return lf();
  const bool left=SM>=0;
  const State &U=left?L:R, &Fside=left?FL:FR;
  const Primitive &v=left?l:r;
  const double S=left?SL:SR;
  const double rho_star=v.rho*(S-v.u)/(S-SM);
  if (!(rho_star>0)) return lf();
  State star(U.size());
  star[0]=rho_star;
  star[1]=rho_star*SM;
  // Rankine-Hugoniot relation for total energy; formation energy is included.
  star[2]=((S-v.u)*U[2]-v.p*v.u+pstar*SM)/(S-SM);
  for (unsigned int k=3; k<U.size(); ++k) star[k]=rho_star*(U[k]/v.rho);
  if (!admissible(star)) return lf();
  for (unsigned int k=0; k<F.size(); ++k) F[k]=Fside[k]+S*(star[k]-U[k]);
  if (type==FluxType::hllc_low_mach)
    {
      const double Mf=std::min(1.0,std::max(std::abs(l.u)/l.c,std::abs(r.u)/r.c));
      const double z=std::max(Mf,mach_floor);
      const double chi=std::min(1.0,shock_guard*std::abs(l.p-r.p)/(l.p+r.p));
      const double guarded_z=chi+(1-chi)*z;
      const double pd=AL*AR/(AL+AR)*(l.u-r.u);
      const double correction=(guarded_z-1)*pd;
      F[1]+=correction;
      F[2]+=correction*SM;
    }
  return F;
}
State Physics::chemistry(const State &U,bool jacobian_probe) const
{
  if (!reacting) return State(U.size(),0.0);
  const Primitive v=primitive(U,jacobian_probe?1e-4:1e-12,jacobian_probe);
  const State omega=mechanism.rates(v.rho,v.T,v.Y,jacobian_probe);
  State S(U.size(),0.0);
  for (unsigned int k=0; k<omega.size()-1; ++k) S[3+k]=omega[k];
  return S;
}
} // namespace reactive
