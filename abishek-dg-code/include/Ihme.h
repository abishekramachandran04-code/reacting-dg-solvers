#pragma once
#include "Physics.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace reactive {
enum class Reconstruction { conservative, ihme_pressure };
enum class LimiterMethod { compact_subcell, ihme_weno };
inline Reconstruction parse_reconstruction(const std::string &s) {
  if(s=="conservative") return Reconstruction::conservative;
  if(s=="ihme_pressure") return Reconstruction::ihme_pressure;
  throw std::runtime_error("Unknown reconstruction: "+s);
}
inline LimiterMethod parse_limiter_method(const std::string &s) {
  if(s=="compact_subcell") return LimiterMethod::compact_subcell;
  if(s=="ihme_weno") return LimiterMethod::ihme_weno;
  throw std::runtime_error("Unknown limiter method: "+s);
}
struct IhmeSettings {
  Reconstruction reconstruction=Reconstruction::conservative;
  double pressure_switch=.25;
};
struct IhmeStatistics {
  unsigned long long double_flux_faces=0,conservative_faces=0,invalid_fallback_faces=0;
  // Local integral of the extra fluid energy RHS relative to conservative HLLC.
  double energy_defect_rate=0;
};

// Numerical energy representation only. All physical state inversions,
// thermodynamic derivatives and reaction/transport properties remain Cantera's.
class IhmeFlux {
public:
  struct Frozen { double gamma=0; };
  IhmeFlux(const Physics &gas,const Mechanism &mechanism,double threshold)
    : gas(gas),mechanism(mechanism),threshold(threshold) {
    if(!(threshold>0 && std::isfinite(threshold))) throw std::runtime_error("Invalid Ihme pressure switch");
    for(const auto &s:mechanism.all_species()) {
      if(!(s.t_mid>0 && s.low[0]!=0))
        throw std::runtime_error("Ihme effective-energy offset currently requires NASA-7 species metadata");
      // h_k(0) is the low-polynomial integration constant; no Cantera state is
      // evaluated outside its temperature range and no property fit is replaced.
      formation.push_back(R_universal/s.molecular_weight*s.low[5]);
    }
  }
  Frozen freeze(const State &U) const {
    const auto v=gas.primitive(U);
    const double sensible=U[2]-.5*U[1]*v.u-chemical_energy(U);
    if(!(sensible>0)) throw std::runtime_error("Nonpositive Ihme sensible energy");
    Frozen f{1+v.p/sensible};
    if(!(f.gamma>1 && std::isfinite(f.gamma))) throw std::runtime_error("Invalid Ihme effective gamma");
    return f;
  }
  double chemical_energy(const State &U) const {
    double remainder=U[0],e=0;
    for(unsigned k=0;k+1<formation.size();++k) { e+=formation[k]*U[3+k];remainder-=U[3+k]; }
    return e+formation.back()*remainder;
  }
  double energy(const State &U,const Primitive &v,Frozen f) const {
    return v.p/(f.gamma-1)+.5*U[1]*v.u+chemical_energy(U);
  }
  State volume_flux(const State &U,Frozen f) const {
    const auto v=gas.primitive(U); State F=gas.physical_flux(U);
    F[2]=(energy(U,v,f)+v.p)*v.u;return F;
  }
  State ghost_energy(const State &U,Frozen receiving) const {
    State result=U;result[2]=energy(U,gas.primitive(U),receiving);return result;
  }
  State physical_state(const State &effective,Frozen receiving) const {
    State Y(formation.size());double remainder=1;
    for(unsigned k=0;k+1<Y.size();++k) {Y[k]=effective[3+k]/effective[0];remainder-=Y[k];}Y.back()=remainder;
    const double u=effective[1]/effective[0];
    const double pressure=(receiving.gamma-1)*(effective[2]-.5*effective[1]*u-chemical_energy(effective));
    return gas.conservative_from_pressure(effective[0],u,pressure,Y);
  }
  State pressure_state(const State &state,double pressure,bool probe=false) const;
  double pressure_jump(const State &L,const State &R) const {
    const double a=gas.primitive(L).p,b=gas.primitive(R).p;
    return std::abs(a-b)/std::min(a,b);
  }
  // Two energy fluxes, common physical HLLC mass/momentum/species flux.
  // On a shock or invalid HLLC star use the EXISTING HLLC -> LF chain.
  std::pair<State,State> face(const State &L,const State &R,Frozen a,Frozen b,
                            bool conservative,IhmeStatistics &stats) const {
    const State common=gas.numerical_flux(L,R,FluxType::hllc,.05,10);
    auto fallback=[&](bool invalid) {
      ++stats.conservative_faces;if(invalid)++stats.invalid_fallback_faces;
      return std::make_pair(common,common);
    };
    if(conservative || pressure_jump(L,R)>threshold) return fallback(false);
    const auto l=gas.primitive(L),r=gas.primitive(R);
    const double SL=std::min(l.u-l.c,r.u-r.c),SR=std::max(l.u+l.c,r.u+r.c);
    const double AL=l.rho*(l.u-SL),AR=r.rho*(SR-r.u);
    if(!(a.gamma>1 && b.gamma>1 && AL+AR>1e-14))return fallback(true);
    const double SM=(l.p-r.p+AL*l.u+AR*r.u)/(AL+AR);
    const double ps=(AR*l.p+AL*r.p+AL*AR*(l.u-r.u))/(AL+AR);
    if(!(ps>0 && SM>SL && SM<SR))return fallback(true);
    if(SL<0 && SR>0) {
      const bool left=SM>=0; const State &U=left?L:R;const auto &v=left?l:r;
      const double S=left?SL:SR;State star=U;
      star[0]=v.rho*(S-v.u)/(S-SM);star[1]=star[0]*SM;
      star[2]=((S-v.u)*U[2]-v.p*v.u+ps*SM)/(S-SM);
      for(unsigned k=3;k<U.size();++k)star[k]=star[0]*U[k]/v.rho;
      if(!gas.admissible(star))return fallback(true);
    }
    const auto energy_flux=[&](Frozen f) {
      const double EL=energy(L,l,f),ER=energy(R,r,f);
      const double FL=(EL+l.p)*l.u,FR=(ER+r.p)*r.u;
      if(SL>=0)return FL;
      if(SR<=0)return FR;
      const bool left=SM>=0;const auto &v=left?l:r;
      const double S=left?SL:SR,E=left?EL:ER,F=left?FL:FR;
      const double Es=((S-v.u)*E-v.p*v.u+ps*SM)/(S-SM);
      return F+S*(Es-E);
    };
    State FL=common,FR=common;FL[2]=energy_flux(a);FR[2]=energy_flux(b);
    if(!std::isfinite(FL[2]) || !std::isfinite(FR[2]))return fallback(true);
    ++stats.double_flux_faces;return {FL,FR};
  }
  // Stage-local differential energy relaxation for our existing unsplit RK/ARK
  // integrators. Applied ONLY to the fluid RHS. Chemical and diffusive RHSs
  // are added unchanged. Physical compressibility uses Cantera cp/cv.
  double relaxed_energy_rate(const State &U,const State &rate,Frozen frozen,double ux) const {
    const auto v=gas.primitive(U);
    const double kinetic=v.u*rate[1]-.5*v.u*v.u*rate[0];
    const double dp=(frozen.gamma-1)*(rate[2]-kinetic-chemical_energy(rate))+
      (frozen.gamma-v.cp/v.cv)*v.p*ux;
    double result=kinetic+v.cv/v.R*dp,remainder=rate[0];
    for(unsigned k=0;k<formation.size();++k) {
      const double dq=k+1<formation.size()?rate[3+k]:remainder;
      if(k+1<formation.size())remainder-=dq;
      result+=(gas.species_internal_energy(k,v.T)-v.cv*v.T/v.R*gas.species_gas_constant(k))*dq;
    }
    return result;
  }
  const State &formation_offsets() const {return formation;}
private:
  const Physics &gas;
  const Mechanism &mechanism;
  double threshold;
  State formation;
};
}
