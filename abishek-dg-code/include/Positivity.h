#pragma once
#include "Physics.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace reactive::positivity
{
using Polynomial = std::vector<State>; // scalar support node -> conserved state

enum class Method { conservative, aswin, species, aswin_nodal };
inline bool is_aswin(Method method) {return method==Method::aswin || method==Method::aswin_nodal;}
inline Method parse_method(const std::string &name)
{
  if(name=="conservative") return Method::conservative;
  if(name=="aswin") return Method::aswin;
  if(name=="aswin_nodal") return Method::aswin_nodal;
  if(name=="species") return Method::species; // previous conservative species-only repair
  throw std::runtime_error("Unknown correction "+name+"; use conservative, aswin, aswin_nodal or species");
}
inline const char *method_name(Method method)
{
  return method==Method::aswin?"aswin":method==Method::aswin_nodal?"aswin_nodal":method==Method::species?"species":"conservative";
}

struct Statistics
{
  unsigned long long checked_cells=0,species_cells=0,nitrogen_cells=0;
  unsigned long long density_cells=0,thermodynamic_cells=0;
  unsigned long long pressure_cells=0,pressure_limited_cells=0,pressure_skipped_cells=0;
  double min_species_factor=1,min_full_state_factor=1;
  double min_pressure_factor=1,max_face_pressure_change_before=0,max_face_pressure_change_after=0;
  double max_mass_fraction_undershoot=0,max_relative_mean_error=0;
  void add(const Statistics &s)
  {
    checked_cells+=s.checked_cells; species_cells+=s.species_cells;
    nitrogen_cells+=s.nitrogen_cells; density_cells+=s.density_cells;
    thermodynamic_cells+=s.thermodynamic_cells;
    pressure_cells+=s.pressure_cells; pressure_limited_cells+=s.pressure_limited_cells;
    pressure_skipped_cells+=s.pressure_skipped_cells;
    min_pressure_factor=std::min(min_pressure_factor,s.min_pressure_factor);
    max_face_pressure_change_before=std::max(max_face_pressure_change_before,s.max_face_pressure_change_before);
    max_face_pressure_change_after=std::max(max_face_pressure_change_after,s.max_face_pressure_change_after);
    min_species_factor=std::min(min_species_factor,s.min_species_factor);
    min_full_state_factor=std::min(min_full_state_factor,s.min_full_state_factor);
    max_mass_fraction_undershoot=std::max(max_mass_fraction_undershoot,s.max_mass_fraction_undershoot);
    max_relative_mean_error=std::max(max_relative_mean_error,s.max_relative_mean_error);
  }
};

inline State evaluate(const Polynomial &nodes,const State &basis)
{
  State U=nodes.front();
  for(unsigned int a=1;a<nodes.size();++a)
    for(unsigned int k=0;k<U.size();++k)
      U[k]+=(nodes[a][k]-nodes[0][k])*basis[a];
  return U;
}

inline double dependent_species(const State &U)
{
  double q=U[0];
  for(unsigned int k=3;k<U.size();++k) q-=U[k];
  return q;
}

// No MPI, projection or global-vector operations: every repair is cell-local.
// Finite-point admissibility is checked for arbitrary degree. At degree two,
// recomputed polynomial extrema additionally detect between-node undershoots.
template<class BasisProvider>
Statistics correct(Polynomial &nodes,const State &average,const Physics &gas,
                   unsigned int degree,const std::vector<State> &check_basis,
                   const BasisProvider &basis_at,bool allow_fluid_repair=true)
{
  Statistics stats; stats.checked_cells=1;
  if(!gas.admissible(average))
    throw std::runtime_error("Inadmissible cell mean: reduce time step");
  const unsigned int nc=average.size();
  constexpr double negative_tolerance=1e-12; // same accepted-state tolerance as Physics
  const auto samples=[&](const Polynomial &v) {
    std::vector<State> values;
    values.reserve(check_basis.size()+nc);
    for(const auto &basis:check_basis) values.push_back(evaluate(v,basis));
    if(degree==2)
      {
        const State left=evaluate(v,basis_at(0)),mid=evaluate(v,basis_at(.5)),right=evaluate(v,basis_at(1));
        for(unsigned int k=0;k<=nc;++k)
          {
            const auto component=[&](const State &U) {
              return k==nc?dependent_species(U):U[k];
            };
            const double a=2*(component(right)-2*component(mid)+component(left));
            const double b=component(right)-component(left)-a;
            if(std::abs(a)>1e-30)
              {
                const double xi=-b/(2*a);
                if(xi>0 && xi<1) values.push_back(evaluate(v,basis_at(xi)));
              }
          }
      }
    return values;
  };
  const auto valid=[&](const Polynomial &v) {
    for(const auto &U:samples(v)) if(!gas.admissible(U)) return false;
    return true;
  };
  if(valid(nodes)) return stats;
  const auto full_blend=[&](const Polynomial &original,double theta) {
    for(unsigned int a=0;a<nodes.size();++a)
      for(unsigned int k=0;k<nc;++k)
        nodes[a][k]=average[k]+theta*(original[a][k]-average[k]);
  };
  const auto inset=[](double theta) {
    return theta>=1?1.0:std::max(0.0,theta*(1-64*std::numeric_limits<double>::epsilon()));
  };

  // Density failure requires a full-state repair; the factor is calculated
  // from the violated bound rather than selected from 1/2, 1/4, ... .
  const double rho_floor=1e-12*average[0];
  double density_factor=1;
  for(const auto &U:samples(nodes))
    {
      for(double value:U)
        if(!std::isfinite(value)) throw std::runtime_error("Nonfinite DG polynomial: reduce time step");
      if(U[0]<rho_floor)
        density_factor=std::min(density_factor,(average[0]-rho_floor)/(average[0]-U[0]));
    }
  if(density_factor<1)
    {
      if(!allow_fluid_repair)
        throw std::runtime_error("Aswin quadrature correction: invalid interior density");
      const Polynomial original=nodes;
      density_factor=inset(density_factor); full_blend(original,density_factor);
      stats.density_cells=1; stats.min_full_state_factor=density_factor;
    }

  State reference_fraction(nc,0);
  for(unsigned int k=3;k<nc;++k) reference_fraction[k]=average[k]/average[0];
  const double nitrogen_fraction=dependent_species(average)/average[0];
  const auto bound=[&](double q,double reference,double rho,double mean_fraction) {
    // Exactly nonnegative means use a zero target. Tiny negative means within
    // Physics' roundoff tolerance cannot be made positive conservatively;
    // retain that same tolerance rather than silently inventing species mass.
    const double target=mean_fraction>=0?0:-negative_tolerance*rho;
    if(reference<target || !(reference>q))
      throw std::runtime_error("Inadmissible species cell mean: reduce time step");
    return std::clamp((reference-target)/(reference-q),0.0,1.0);
  };
  bool composition_valid=false;
  for(unsigned int pass=0;pass<32;++pass)
    {
      State factors(nc,1);
      for(const auto &U:samples(nodes))
        for(unsigned int k=3;k<nc;++k)
          {
            stats.max_mass_fraction_undershoot=std::max(stats.max_mass_fraction_undershoot,-U[k]/U[0]);
            if(U[k]<-negative_tolerance*U[0])
              factors[k]=std::min(factors[k],bound(U[k],reference_fraction[k]*U[0],U[0],reference_fraction[k]));
          }
      bool modified=false;
      for(unsigned int k=3;k<nc;++k)
        if(factors[k]<1)
          {
            const double theta=inset(factors[k]);
            for(auto &U:nodes)
              {
                const double reference=reference_fraction[k]*U[0];
                U[k]=reference+theta*(U[k]-reference);
              }
            stats.species_cells=1; modified=true;
            stats.min_species_factor=std::min(stats.min_species_factor,theta);
          }

      // The last species (N2 for these mechanisms) is the density remainder.
      // Independent species factors can exhaust it: restore its bound with a
      // shared composition-only blend, again preserving every species mean.
      double nitrogen_factor=1;
      for(const auto &U:samples(nodes))
        {
          const double q=dependent_species(U);
          stats.max_mass_fraction_undershoot=std::max(stats.max_mass_fraction_undershoot,-q/U[0]);
          if(q<-negative_tolerance*U[0])
            nitrogen_factor=std::min(nitrogen_factor,bound(q,nitrogen_fraction*U[0],U[0],nitrogen_fraction));
        }
      if(nitrogen_factor<1)
        {
          const double theta=inset(nitrogen_factor);
          for(auto &U:nodes)
            for(unsigned int k=3;k<nc;++k)
              {
                const double reference=reference_fraction[k]*U[0];
                U[k]=reference+theta*(U[k]-reference);
              }
          stats.nitrogen_cells=1; stats.species_cells=1; modified=true;
          stats.min_species_factor=std::min(stats.min_species_factor,theta);
        }
      if(!modified) { composition_valid=true; break; }
    }
  if(!composition_valid)
    throw std::runtime_error("Species polynomial repair did not converge: reduce time step");
  if(valid(nodes)) return stats;

  if(!allow_fluid_repair)
    throw std::runtime_error("Aswin quadrature correction: composition repaired but thermodynamics inadmissible");

  // Composition repair can change temperature at fixed total energy. Use the
  // full thermodynamic inversion (including NASA formation energies) only
  // when necessary. Bisection retains the admissible side of the bracket.
  const Polynomial original=nodes;
  double lower=0,upper=1;
  for(unsigned int iteration=0;iteration<48;++iteration)
    {
      const double theta=.5*(lower+upper);
      full_blend(original,theta);
      if(valid(nodes)) lower=theta; else upper=theta;
    }
  double theta=inset(lower); full_blend(original,theta);
  if(!valid(nodes)) { theta=0; full_blend(original,theta); }
  if(!valid(nodes)) throw std::runtime_error("Cannot restore thermodynamic admissibility");
  stats.thermodynamic_cells=1;
  stats.min_full_state_factor=std::min(stats.min_full_state_factor,theta);
  return stats;
}

// Literal Aswin species policy: clip independent nodal species, then obtain
// the final species from rho-sum(q_k). It does not conserve species averages.
// Density, momentum and total energy are never changed by this branch.
inline Statistics correct_aswin(Polynomial &nodes,const Physics &gas)
{
  Statistics stats; stats.checked_cells=1;
  for(auto &U:nodes)
    {
      if(!(U[0]>0)) throw std::runtime_error("Aswin correction: invalid nodal density");
      for(unsigned int k=3;k<U.size();++k)
        {
          stats.max_mass_fraction_undershoot=std::max(stats.max_mass_fraction_undershoot,-U[k]/U[0]);
          if(U[k]<0) { U[k]=0; stats.species_cells=1; stats.min_species_factor=0; }
        }
      stats.max_mass_fraction_undershoot=std::max(stats.max_mass_fraction_undershoot,-dependent_species(U)/U[0]);
      // Aswin's nitrogen overwrite can itself be negative. Reject rather than
      // introduce a normalization that is absent from its source.
      if(!gas.admissible(U))
        throw std::runtime_error("Aswin nodal clipping leaves an inadmissible state: reduce time step");
    }
  return stats;
}

// Pressure-aware extension of the conservative species repair. A degree-two
// bubble leaves both face energies fixed while restoring the energy average.
// Thus face pressure and all conserved averages can be preserved for p>=2;
// interior pressure is not constrained. For p=1 a constant energy correction
// restores conservation, but exact preservation of both faces is unavailable.
template<class BasisProvider>
Statistics repair(Polynomial &nodes,const State &average,const Physics &gas,
                  unsigned int degree,const std::vector<State> &check_basis,
                  const BasisProvider &basis_at,const State &support_nodes,
                  const State &mean_weights,Method method)
{
  if(method==Method::aswin_nodal) return correct_aswin(nodes,gas);
  if(method==Method::aswin)
    {
      // Keep the literal nodal clipping/N2 policy, then protect the actual
      // integration points by repairing the polynomial, not detached samples.
      // The second step preserves means AFTER clipping and cannot alter
      // density, momentum or total-energy coefficients.
      auto stats=correct_aswin(nodes,gas);
      bool interior_species_failure=false;
      for(const auto &basis:check_basis)
        {
          const State U=evaluate(nodes,basis);
          if(!(U[0]>0) || !std::all_of(U.begin(),U.end(),[](double v){return std::isfinite(v);}))
            throw std::runtime_error("Aswin quadrature correction: invalid interior density/state");
          for(unsigned int k=3;k<U.size();++k)
            {
              stats.max_mass_fraction_undershoot=std::max(stats.max_mass_fraction_undershoot,-U[k]/U[0]);
              interior_species_failure|=U[k]<-1e-12*U[0];
            }
          const double dependent=dependent_species(U);
          stats.max_mass_fraction_undershoot=std::max(stats.max_mass_fraction_undershoot,-dependent/U[0]);
          interior_species_failure|=dependent<-1e-12*U[0];
        }
      // Avoid additional thermodynamic inversions in already admissible
      // cells. Only a changed composition needs the full repair/recheck.
      if(!interior_species_failure) return stats;
      State clipped_average(average.size(),0);
      for(unsigned int a=0;a<nodes.size();++a)
        for(unsigned int k=0;k<average.size();++k)
          clipped_average[k]+=mean_weights[a]*nodes[a][k];
      auto interior=correct(nodes,clipped_average,gas,degree,check_basis,basis_at,false);
      interior.checked_cells=0;stats.add(interior);
      return stats;
    }
  const Polynomial original=nodes;
  auto stats=correct(nodes,average,gas,degree,check_basis,basis_at);
  if(method==Method::species || !stats.species_cells) return stats;
  if(stats.density_cells || stats.thermodynamic_cells)
    { stats.pressure_skipped_cells=1; return stats; }
  Polynomial candidate=nodes;
  State target_pressure(nodes.size(),std::numeric_limits<double>::quiet_NaN()),bubble(nodes.size(),1);
  bool any_target=false;
  for(unsigned int a=0;a<nodes.size();++a)
    {
      if(degree>=2) bubble[a]=4*support_nodes[a]*(1-support_nodes[a]);
      try
        {
          // Do not fabricate a pressure target from an invalid old state.
          const double target=gas.primitive(original[a]).p;
          const auto v=gas.primitive(nodes[a]);
          candidate[a][2]=gas.conservative_from_pressure(v.rho,v.u,target,v.Y)[2];
          target_pressure[a]=target; any_target=true;
          if(support_nodes[a]==0 || support_nodes[a]==1)
            stats.max_face_pressure_change_before=std::max(stats.max_face_pressure_change_before,
              std::abs(v.p-target_pressure[a]));
        }
      // Keep this node's repaired energy; valid targets elsewhere, including
      // either face, can still be preserved. Report the partial fallback.
      catch(const std::exception &) { stats.pressure_skipped_cells=1; }
    }
  if(!any_target) return stats;
  double energy_mean=0,bubble_mean=0;
  for(unsigned int a=0;a<nodes.size();++a)
    { energy_mean+=mean_weights[a]*candidate[a][2]; bubble_mean+=mean_weights[a]*bubble[a]; }
  if(!(bubble_mean>0)) { stats.pressure_skipped_cells=1; return stats; }
  const double energy_offset=(energy_mean-average[2])/bubble_mean;
  for(unsigned int a=0;a<nodes.size();++a) candidate[a][2]-=energy_offset*bubble[a];
  const Polynomial baseline=nodes;
  const auto blend=[&](double factor) {
    for(unsigned int a=0;a<nodes.size();++a)
      nodes[a][2]=baseline[a][2]+factor*(candidate[a][2]-baseline[a][2]);
  };
  const auto valid=[&] {
    for(const auto &basis:check_basis)
      if(!gas.admissible(evaluate(nodes,basis))) return false;
    // Also recheck the quadratic energy extremum after redistribution.
    if(degree==2)
      {
        const double l=evaluate(nodes,basis_at(0))[2],m=evaluate(nodes,basis_at(.5))[2],r=evaluate(nodes,basis_at(1))[2];
        const double a=2*(r-2*m+l),b=r-l-a;
        if(std::abs(a)>1e-30)
          { const double xi=-b/(2*a);
            if(xi>0 && xi<1 && !gas.admissible(evaluate(nodes,basis_at(xi)))) return false; }
      }
    return true;
  };
  double factor=1; blend(factor);
  if(!valid())
    {
      double lo=0,hi=1;
      for(unsigned int iteration=0;iteration<48;++iteration)
        { const double mid=.5*(lo+hi); blend(mid); if(valid()) lo=mid; else hi=mid; }
      factor=lo*(1-64*std::numeric_limits<double>::epsilon()); blend(factor);
      if(!valid()) { factor=0; blend(0); }
      stats.pressure_limited_cells=1;
    }
  stats.pressure_cells=1; stats.min_pressure_factor=factor;
  for(unsigned int a=0;a<nodes.size();++a)
    if(std::isfinite(target_pressure[a]) && (support_nodes[a]==0 || support_nodes[a]==1))
      stats.max_face_pressure_change_after=std::max(stats.max_face_pressure_change_after,
        std::abs(gas.primitive(nodes[a]).p-target_pressure[a]));
  return stats;
}
} // namespace reactive::positivity
