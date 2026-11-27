#include "Positivity.h"
#include <cmath>
#include <iomanip>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace reactive::positivity
{
Method parse_method(const std::string &value)
{
  if (value=="aswin") return Method::aswin;
  if (value=="ching") return Method::ching;
  throw std::runtime_error("Unknown correction: use aswin or ching");
}
const char *method_name(Method method)
{
  return method==Method::aswin?"aswin":"ching";
}
const char *implementation_name(Method method)
{
  return method==Method::aswin?"species_thermal_feasibility_v2":"ching_conservative_positivity_v1";
}
namespace
{
constexpr double species_tolerance=1e-12;
double inside(double theta)
{
  return theta>=1?1.:std::max(0.,theta*(1-64*std::numeric_limits<double>::epsilon()));
}
double partial(const State &U,unsigned k)
{
  return k+5<U.size()?U[k+5]:dependent_species(U);
}
double mixture_energy(const State &U,const State &energy)
{
  double value=U[0]*energy.back();
  for (unsigned k=5;k<U.size();++k) value+=U[k]*(energy[k-5]-energy.back());
  return value;
}
double shifted_energy(const State &U,const ThermalBounds &bounds)
{
  if (!(U[0]>0)) return -std::numeric_limits<double>::infinity();
  double value=U[4]-mixture_energy(U,bounds.low);
  for (unsigned d=1;d<4;++d) value-=.5*U[d]*(U[d]/U[0]);
  return value;
}
}
Statistics repair_ching(Polynomial &nodes,const Physics &gas,const State &mean_weights,
                        const std::vector<State> &checks,
                        const std::function<std::vector<State>(const Polynomial &)> &extrema,
                        bool convex_basis,Primitive *primitive_workspace,
                        const std::function<void(const Polynomial &,State &)> &batch_checks,
                        State *check_workspace,const ThermalBounds *cached_bounds)
{
  Statistics stats;stats.checked_cells=1;
  const unsigned nc=nodes.front().size(),ns=nc-4;
  std::unique_ptr<ThermalBounds> owned;
  if (!cached_bounds) {owned=std::make_unique<ThermalBounds>(gas);cached_bounds=owned.get();}
  const auto &bounds=*cached_bounds;
  Primitive local;
  auto &primitive=primitive_workspace?*primitive_workspace:local;
  const auto eos_error=[&](const State &U)
  {
    try {gas.primitive_into(U.data(),nc,primitive);return std::string();}
    catch(const std::exception &error) {return std::string(error.what());}
  };
  const auto finite=[](const State &U)
  {return std::all_of(U.begin(),U.end(),[](double x){return std::isfinite(x);});};
  const auto fail=[&](const std::string &reason,const State &U)
  {
    std::ostringstream message;message<<std::setprecision(17)<<"Ching "<<reason
        <<"; rho="<<U[0]<<"; dependent="<<dependent_species(U);
    const auto error=eos_error(U);
    if(!error.empty()) message<<"; EOS: "<<error;
    throw std::runtime_error(message.str());
  };
  const double weight_sum=std::accumulate(mean_weights.begin(),mean_weights.end(),0.);
  if (!(weight_sum>0 && std::isfinite(weight_sum))) throw std::runtime_error("Ching invalid mean weights");
  State mean(nc,0);
  for (unsigned a=0;a<nodes.size();++a)
  {
    if(!finite(nodes[a])) fail("nonfinite support state",nodes[a]);
    for (unsigned k=0;k<nc;++k) mean[k]+=mean_weights[a]*nodes[a][k]/weight_sum;
  }
  if(!finite(mean) || !(mean[0]>0)) fail("inadmissible pre-correction cell mean",mean);
  const double density_floor=1e-12*mean[0];
  const auto linear_valid=[&](const State &U)
  {
    if(!finite(U) || !(U[0]>=density_floor*(1-64*std::numeric_limits<double>::epsilon()))) return false;
    for(unsigned k=0;k<ns;++k) if(partial(U,k)<-species_tolerance*U[0]) return false;
    return true;
  };
  const auto valid=[&](const State &U) {return linear_valid(U) && eos_error(U).empty();};
  const auto certified=[&]()
  {
    if(!convex_basis) return false;
    for(const auto &U:nodes)
    {
      if(!(U[0]>=density_floor)) return false;
      for(unsigned k=0;k<ns;++k) if(partial(U,k)<0) return false;
      if(shifted_energy(U,bounds)<0 || U[4]>mixture_energy(U,bounds.high) || !valid(U)) return false;
    }
    return true;
  };
  if(certified()) {stats.certified_cells=1;return stats;}
  const auto samples=[&]()
  {
    std::vector<State> values=nodes;values.reserve(nodes.size()+checks.size());
    State local_values;
    auto &batched=check_workspace?*check_workspace:local_values;
    if(batch_checks) batch_checks(nodes,batched);
    for(unsigned q=0;q<checks.size();++q)
      if(batch_checks) values.emplace_back(batched.begin()+q*nc,batched.begin()+(q+1)*nc);
      else values.push_back(evaluate(nodes,checks[q]));
    if(extrema) for(const auto &basis:extrema(nodes)) values.push_back(evaluate(nodes,basis));
    return values;
  };
  auto values=samples();
  bool unchanged=true;
  for(const auto &U:values)
  {
    if(!finite(U)) fail("nonfinite sampled state",U);
    unchanged=valid(U) && unchanged;
    if(U[0]>0) for(unsigned k=0;k<ns;++k)
      stats.max_mass_fraction_undershoot=std::max(stats.max_mass_fraction_undershoot,-partial(U,k)/U[0]);
  }
  if(unchanged) return stats;
  // This is the original mean, before any clipping or scaling. No conservative
  // polynomial limiter can repair an inadmissible average without changing it.
  if(!linear_valid(mean) || !eos_error(mean).empty())
    fail("inadmissible pre-correction cell mean; reject stage",mean);

  // Eq. 4.3 step 1 in partial-density coordinates: scale every concentration,
  // including the implicit final species, and thus rho; retain momentum/E.
  const auto density_limit=[&](const std::vector<State> &points)
  {
    double theta=1;
    for(const auto &U:points)
      if(U[0]<density_floor) theta=std::min(theta,(mean[0]-density_floor)/(mean[0]-U[0]));
    theta=inside(std::clamp(theta,0.,1.));
    if(theta<1)
    {
      for(auto &U:nodes)
      {
        U[0]=mean[0]+theta*(U[0]-mean[0]);
        for(unsigned k=5;k<nc;++k) U[k]=mean[k]+theta*(U[k]-mean[k]);
      }
      stats.density_cells=1;stats.min_density_factor=std::min(stats.min_density_factor,theta);
    }
  };
  density_limit(values);
  values=samples();

  // Step 2: a separate mean-preserving factor for EACH species, including N2.
  // Reconstruct rho from all partial densities, as in the paper's all-species
  // state. Our storage still carries only rho and Ns-1 independent species.
  State factors(ns,1);
  for(const auto &U:values)
    for(unsigned k=0;k<ns;++k)
      if(partial(U,k)<-species_tolerance*U[0])
      {
        const double average=partial(mean,k),q=partial(U,k);
        factors[k]=std::min(factors[k],average>=0?std::clamp(average/(average-q),0.,1.):0.);
      }
  if(std::any_of(factors.begin(),factors.end(),[](double f){return f<1;}))
  {
    for(auto &U:nodes)
    {
      const double last=partial(mean,ns-1)+inside(factors.back())*(dependent_species(U)-partial(mean,ns-1));
      double density=0;
      for(unsigned k=0;k+1<ns;++k)
      {
        U[5+k]=mean[5+k]+inside(factors[k])*(U[5+k]-mean[5+k]);
        density+=U[5+k];
      }
      U[0]=density+last;
    }
    stats.species_cells=1;stats.dependent_cells=factors.back()<1;
    stats.min_species_factor=*std::min_element(factors.begin(),factors.end());
  }
  values=samples();
  // Individual species scaling can change the density polynomial; restore its
  // floor with a coupled concentration scaling if it becomes necessary.
  density_limit(values);
  values=samples();
  if(certified()) stats.certified_cells=1;
  else
  {
    // Step 3: the shifted internal-energy density is concave. Shift at the
    // mechanism Tmin rather than extrapolating NASA models to zero kelvin.
    double theta=1;
    const double reference=shifted_energy(mean,bounds);
    for(const auto &U:values)
      if(U[0]>0 && reference>=0)
      {
        const double value=shifted_energy(U,bounds);
        if(value<0) theta=std::min(theta,reference/(reference-value));
      }
    theta=inside(std::clamp(theta,0.,1.));
    State point(nc);
    const auto valid_theta=[&](double factor)
    {
      if(factor==0) return true; // mean was already fully validated
      for(const auto &U:values)
      {
        for(unsigned k=0;k<nc;++k) point[k]=mean[k]+factor*(U[k]-mean[k]);
        if(!valid(point)) return false;
      }
      return true;
    };
    if(!valid_theta(theta))
    {
      double low=0,high=theta;
      for(unsigned iteration=0;iteration<48;++iteration)
      {
        const double middle=.5*(low+high);
        if(valid_theta(middle)) low=middle;else high=middle;
      }
      theta=inside(low);
      if(!valid_theta(theta)) theta=0;
    }
    if(theta<1)
    {
      for(auto &U:nodes)
        for(unsigned k=0;k<nc;++k) U[k]=mean[k]+theta*(U[k]-mean[k]);
      stats.full_state_cells=1;stats.thermodynamic_cells=1;
      stats.min_full_state_factor=theta;stats.min_thermal_factor=theta;
    }
    for(const auto &U:samples()) if(!valid(U)) fail("final sampled EOS validation failed",U);
  }
  State after(nc,0);
  for(unsigned a=0;a<nodes.size();++a)
    for(unsigned k=0;k<nc;++k) after[k]+=mean_weights[a]*nodes[a][k]/weight_sum;
  for(unsigned k=0;k<nc;++k)
    stats.max_precorrection_mean_error=std::max(stats.max_precorrection_mean_error,
        std::abs(after[k]-mean[k])/std::max(mean[0],std::abs(mean[k])));
  if(stats.max_precorrection_mean_error>2e-12) fail("pre-correction mean preservation failed",mean);
  return stats;
}
} // namespace reactive::positivity
