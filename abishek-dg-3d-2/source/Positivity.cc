#include "Positivity.h"
#include <cmath>
#include <iomanip>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>

namespace reactive::positivity
{
ThermalBounds::ThermalBounds(const Physics &gas)
{
  const unsigned ns=gas.n_components()-4;
  low.resize(ns); high.resize(ns);
  for (unsigned k=0;k<ns;++k)
  {
    low[k]=gas.species_internal_energy(k,gas.min_temperature());
    high[k]=gas.species_internal_energy(k,gas.max_temperature());
  }
}
namespace
{
constexpr double tolerance=1e-12;
double internal_energy(const State &U)
{
  double kinetic=0;
  for (unsigned d=1;d<4;++d) kinetic+=.5*U[d]*(U[d]/U[0]);
  return U[4]-kinetic;
}
double mixture_energy(const State &U,const State &energy)
{
  double result=U[0]*energy.back();
  for (unsigned k=5;k<U.size();++k) result+=U[k]*(energy[k-5]-energy.back());
  return result;
}
bool composition_ok(const State &U)
{
  for (unsigned k=5;k<U.size();++k) if (U[k]<-tolerance*U[0]) return false;
  return dependent_species(U)>=-tolerance*U[0];
}
bool thermal_ok(const State &U,const ThermalBounds &bounds)
{
  const double e=internal_energy(U),lo=mixture_energy(U,bounds.low),hi=mixture_energy(U,bounds.high);
  const double eps=64*std::numeric_limits<double>::epsilon()*std::max({1.,std::abs(e),std::abs(lo),std::abs(hi)});
  return e>=lo-eps && e<=hi+eps;
}
double inset(double t)
{
  return t>=1?1.:std::max(0.,t*(1-64*std::numeric_limits<double>::epsilon()));
}
}

Statistics repair(Polynomial &nodes,const Physics &gas,const State &mean_weights,
                  const std::vector<State> &checks,
                  const std::function<std::vector<State>(const Polynomial &)> &extrema,
                  bool convex_basis,Primitive *primitive_workspace,
                  const std::function<void(const Polynomial &,State &)> &batch_checks,
                  State *check_workspace,const ThermalBounds *cached_bounds)
{
  Statistics stats; stats.checked_cells=1;
  const unsigned nc=nodes.front().size();
  std::unique_ptr<ThermalBounds> owned_bounds;
  if (!cached_bounds) {owned_bounds=std::make_unique<ThermalBounds>(gas);cached_bounds=owned_bounds.get();}
  const auto &bounds=*cached_bounds;
  Primitive local;
  auto &workspace=primitive_workspace?*primitive_workspace:local;
  const auto eos_error=[&](const State &U)
  {
    try {gas.primitive_into(U.data(),U.size(),workspace);return std::string();}
    catch (const std::exception &error) {return std::string(error.what());}
  };
  const auto fail=[&](const std::string &reason,const State &U,const std::string &site)
  {
    std::ostringstream out;out<<std::setprecision(17)<<"Aswin "<<reason<<" at "<<site;
    const auto error=eos_error(U);
    if (!error.empty()) out<<"; EOS: "<<error;
    out<<"; rho="<<U[0]<<"; dependent="<<dependent_species(U);
    if (U[0]>0)
      out<<"; internal_energy_density="<<internal_energy(U)<<"; allowed_energy_density=["
         <<mixture_energy(U,bounds.low)<<','<<mixture_energy(U,bounds.high)<<']';
    throw std::runtime_error(out.str());
  };
  double mean_density=0,clip_change=0;
  bool nodal_eos_valid=true;
  for (unsigned a=0;a<nodes.size();++a)
  {
    auto &U=nodes[a];
    if (!(U[0]>0) || !std::all_of(U.begin(),U.end(),[](double x){return std::isfinite(x);}))
      fail("invalid nodal density/state",U,"support["+std::to_string(a)+"]");
    mean_density+=mean_weights[a]*U[0];
    bool clipped=false;
    for (unsigned k=5;k<nc;++k)
    {
      stats.max_mass_fraction_undershoot=std::max(stats.max_mass_fraction_undershoot,-U[k]/U[0]);
      if (U[k]<0)
      {
        clip_change-=mean_weights[a]*U[k];U[k]=0;clipped=true;
        stats.species_cells=1;stats.min_species_factor=0;
      }
    }
    stats.clipped_nodes+=clipped;
    stats.max_mass_fraction_undershoot=std::max(stats.max_mass_fraction_undershoot,-dependent_species(U)/U[0]);
    nodal_eos_valid=eos_error(U).empty() && nodal_eos_valid;
  }
  stats.max_clip_mass_fraction_change=clip_change/mean_density;
  const auto certified=[&]()
  {
    if (!convex_basis) return false;
    for (const auto &U:nodes)
    {
      for (unsigned k=5;k<nc;++k) if (U[k]<0) return false;
      if (dependent_species(U)<0 || !thermal_ok(U,bounds)) return false;
      // The lower thermal constraint is convex in conservative variables.
      // This stronger, linear upper certificate also covers conversion of
      // unresolved nodal velocity variance to internal energy between nodes.
      if (U[4]>mixture_energy(U,bounds.high)) return false;
    }
    return true;
  };
  if (nodal_eos_valid && certified()) {stats.certified_cells=1;return stats;}

  struct Sample {State U;std::string site;};
  const auto samples=[&]()
  {
    std::vector<Sample> values;values.reserve(nodes.size()+checks.size());
    for (unsigned a=0;a<nodes.size();++a) values.push_back({nodes[a],"support["+std::to_string(a)+"]"});
    State local_checks;
    auto &batched=check_workspace?*check_workspace:local_checks;
    if (batch_checks) batch_checks(nodes,batched);
    for (unsigned q=0;q<checks.size();++q)
    {
      State U;
      if (batch_checks) U.assign(batched.begin()+q*nc,batched.begin()+(q+1)*nc);
      else U=evaluate(nodes,checks[q]);
      values.push_back({std::move(U),"check["+std::to_string(q)+"]"});
    }
    if (extrema)
    {
      const auto extra=extrema(nodes);
      for (unsigned q=0;q<extra.size();++q)
        values.push_back({evaluate(nodes,extra[q]),"extremum["+std::to_string(q)+"]"});
    }
    return values;
  };
  bool needs_repair=!nodal_eos_valid;
  for (const auto &sample:samples())
  {
    const auto &U=sample.U;
    if (!(U[0]>0) || !std::all_of(U.begin(),U.end(),[](double x){return std::isfinite(x);}))
      fail("invalid interior density/state",U,sample.site);
    for (unsigned k=5;k<=nc;++k)
    {
      const double q=k==nc?dependent_species(U):U[k];
      stats.max_mass_fraction_undershoot=std::max(stats.max_mass_fraction_undershoot,-q/U[0]);
    }
    needs_repair|=!composition_ok(U) || !thermal_ok(U,bounds);
  }
  if (!needs_repair) return stats;

  State mean(nc,0);
  for (unsigned a=0;a<nodes.size();++a)
    for (unsigned k=0;k<nc;++k) mean[k]+=mean_weights[a]*nodes[a][k];
  if (!(mean[0]>0) || !composition_ok(mean)) fail("infeasible post-clip species mean",mean,"cell mean");
  State fraction(nc,0);
  for (unsigned k=5;k<nc;++k) fraction[k]=mean[k]/mean[0];
  const double bath=dependent_species(mean)/mean[0];
  const auto bound=[&](double q,double ref,double rho,double mean_fraction)
  {
    const double target=mean_fraction>=0?0:-tolerance*rho;
    if (ref<target || !(ref>q)) fail("infeasible species mean",mean,"cell mean");
    return std::clamp((ref-target)/(ref-q),0.,1.);
  };
  bool composition_valid=false;
  for (unsigned pass=0;pass<32;++pass)
  {
    State factors(nc,1);
    for (const auto &sample:samples())
    {
      const auto &U=sample.U;
      if (!(U[0]>=tolerance*mean[0])) fail("invalid interior density",U,sample.site);
      for (unsigned k=5;k<nc;++k)
        if (U[k]<-tolerance*U[0]) factors[k]=std::min(factors[k],bound(U[k],fraction[k]*U[0],U[0],fraction[k]));
    }
    bool modified=false;
    for (unsigned k=5;k<nc;++k)
      if (factors[k]<1)
      {
        const double t=inset(factors[k]);
        for (auto &U:nodes) U[k]=fraction[k]*U[0]+t*(U[k]-fraction[k]*U[0]);
        stats.species_cells=1;modified=true;stats.min_species_factor=std::min(stats.min_species_factor,t);
      }
    double factor=1;
    for (const auto &sample:samples())
    {
      const auto &U=sample.U;const double q=dependent_species(U);
      if (q<-tolerance*U[0]) factor=std::min(factor,bound(q,bath*U[0],U[0],bath));
    }
    if (factor<1)
    {
      const double t=inset(factor);
      for (auto &U:nodes)
        for (unsigned k=5;k<nc;++k) U[k]=fraction[k]*U[0]+t*(U[k]-fraction[k]*U[0]);
      stats.dependent_cells=1;stats.species_cells=1;modified=true;
      stats.min_species_factor=std::min(stats.min_species_factor,t);
    }
    if (!modified) {composition_valid=true;break;}
  }
  if (!composition_valid) fail("composition repair did not converge",mean,"cell mean");

  // Fixed-fluid thermal bounds are linear in composition. Intersect feasible
  // intervals rather than assuming the theta=0 reference is admissible.
  for (unsigned pass=0;pass<16;++pass)
  {
    bool valid=true;
    const auto values=samples();
    for (const auto &sample:values)
    {
      if (!composition_ok(sample.U)) fail("composition repair left an undershoot",sample.U,sample.site);
      if (!thermal_ok(sample.U,bounds)) valid=false;
    }
    if (valid)
    {
      if (certified())
      {
        for (unsigned a=0;a<nodes.size();++a)
          if (!eos_error(nodes[a]).empty()) fail("final EOS validation failed",nodes[a],"support["+std::to_string(a)+"]");
        stats.certified_cells=1;
      }
      else
        for (const auto &sample:values)
          if (!eos_error(sample.U).empty()) fail("final EOS validation failed",sample.U,sample.site);
      State after(nc,0);
      for (unsigned a=0;a<nodes.size();++a)
        for (unsigned k=5;k<nc;++k) after[k]+=mean_weights[a]*nodes[a][k];
      for (unsigned k=5;k<nc;++k)
        stats.max_post_clip_mean_error=std::max(stats.max_post_clip_mean_error,std::abs(after[k]-mean[k])/mean[0]);
      if (stats.max_post_clip_mean_error>2e-12) fail("post-clip mean preservation failed",mean,"cell mean");
      return stats;
    }
    double lower=0,upper=1;
    const auto restrict=[&](double at_zero,double at_one,const Sample &sample)
    {
      const double slope=at_one-at_zero;
      if (slope>0) lower=std::max(lower,-at_zero/slope);
      else if (slope<0) upper=std::min(upper,at_zero/(-slope));
      else if (at_zero<0) fail("infeasible species-only thermal interval",sample.U,sample.site);
      if (lower>upper || upper<0 || lower>1) fail("infeasible species-only thermal interval",sample.U,sample.site);
    };
    for (const auto &sample:values)
    {
      const auto &U=sample.U;
      State reference=U;
      for (unsigned k=5;k<nc;++k) reference[k]=fraction[k]*U[0];
      const double energy=internal_energy(U);
      restrict(energy-mixture_energy(reference,bounds.low),energy-mixture_energy(U,bounds.low),sample);
      restrict(mixture_energy(reference,bounds.high)-energy,mixture_energy(U,bounds.high)-energy,sample);
    }
    const double theta=std::max(lower,inset(std::clamp(upper,0.,1.)));
    if (!(theta<1))
      for (const auto &sample:values)
        if (!thermal_ok(sample.U,bounds)) fail("thermal repair made no progress",sample.U,sample.site);
    for (auto &U:nodes)
      for (unsigned k=5;k<nc;++k) U[k]=fraction[k]*U[0]+theta*(U[k]-fraction[k]*U[0]);
    stats.species_cells=1;stats.thermodynamic_cells=1;
    stats.min_species_factor=std::min(stats.min_species_factor,theta);stats.min_thermal_factor*=theta;
  }
  fail("thermal repair did not converge",mean,"cell mean");
  return stats;
}
} // namespace reactive::positivity
