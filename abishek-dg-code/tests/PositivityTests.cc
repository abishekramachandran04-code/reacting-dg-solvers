#include "Positivity.h"
#include <deal.II/base/quadrature_lib.h>
#include <iostream>
#include <stdexcept>

using namespace reactive;
namespace
{
void require(bool ok,const char *message) { if(!ok) throw std::runtime_error(message); }
bool same_pressure(const Physics &gas,const State &a,const State &b)
{
  const double pa=gas.primitive(a).p,pb=gas.primitive(b).p;
  // These comparisons include two Cantera UV inversions, each requested
  // at 1e-11 relative tolerance. A fixed 2e-7 Pa bound is tighter than
  // that backend accuracy at the roughly 0.3 MPa states used here.
  return std::abs(pa-pb)<std::max(2e-7,2e-11*std::max(std::abs(pa),std::abs(pb)));
}
struct Element
{
  unsigned int p;
  std::vector<double> x;
  std::vector<State> checks;
  explicit Element(unsigned int degree):p(degree)
  {
    for(unsigned int a=0;a<=p;++a) x.push_back(static_cast<double>(a)/p);
    for(unsigned int a=0;a<=128;++a) checks.push_back(basis(static_cast<double>(a)/128));
  }
  State basis(double xi) const
  {
    State b(p+1,1);
    for(unsigned int a=0;a<=p;++a)
      for(unsigned int k=0;k<=p;++k)
        if(a!=k) b[a]*=(xi-x[k])/(x[a]-x[k]);
    return b;
  }
  State mean(const positivity::Polynomial &v) const
  {
    const dealii::QGauss<1> quad(p+2);
    State result(v.front().size(),0);
    for(unsigned int a=0;a<quad.size();++a)
      {
        const auto U=positivity::evaluate(v,basis(quad.point(a)[0]));
        for(unsigned int k=0;k<U.size();++k) result[k]+=quad.weight(a)*U[k];
      }
    return result;
  }
  positivity::Statistics repair(positivity::Polynomial &v,const Physics &gas) const
  {
    const State before=mean(v);
    const auto stats=positivity::correct(v,before,gas,p,checks,[&](double xi){return basis(xi);});
    const State after=mean(v);
    for(unsigned int k=0;k<before.size();++k)
      require(std::abs(after[k]-before[k])<2e-11*std::max(1.0,std::abs(before[k])),"Cell average changed during repair");
    for(const auto &shape:checks)
      require(gas.admissible(positivity::evaluate(v,shape)),"Repaired state is not admissible");
    return stats;
  }
};
}
int main(int argc,char **argv)
{
  try
    {
      require(argc==2,"Expected mechanism path");
      Mechanism mechanism; mechanism.load(argv[1]); Physics gas(mechanism);
      State Y(mechanism.n_species(),0); Y.back()=1;
      const State base=gas.conservative(1,.2,900,Y);
      for(unsigned int degree:{2u,3u,4u,6u,8u})
        {
          Element e(degree); positivity::Polynomial v;
          for(double x:e.x)
            {
              State U=gas.conservative(.9+.2*x,.2,900,Y);
              U[3]=1e-5*(x-.25)*(x-.25)-1e-7; v.push_back(U);
            }
          const auto original=v;
          const auto stats=e.repair(v,gas);
          require(stats.species_cells==1 && stats.thermodynamic_cells==0,"Expected composition-only correction");
          for(unsigned int a=0;a<v.size();++a)
            for(unsigned int k=0;k<3;++k)
              require(v[a][k]==original[a][k],"Species correction changed density, momentum or energy");
          require(stats.min_species_factor>.5,"Species factor was needlessly halved");
          const auto unchanged=v; e.repair(v,gas);
          require(v==unchanged,"Repair is not idempotent");
          std::cout<<"Species conservation, unchanged fluid variables, interior positivity PASS p="<<degree<<'\n';
          // Put the undershoot between two nodes at every tested degree,
          // so that each original nodal pressure is a valid repair target.
          positivity::Polynomial pressure_original;
          for(double x:e.x)
            {
              State U=gas.conservative(.9+.2*x,.2,900,Y);
              U[3]=1e-5*(std::pow(x-.5/degree,2)-.1/(degree*degree));
              pressure_original.push_back(U);
            }
          auto balanced=pressure_original;
          State weights(degree+1,0);
          const dealii::QGauss<1> quad(degree+2);
          for(unsigned int q=0;q<quad.size();++q)
            {
              const State b=e.basis(quad.point(q)[0]);
              for(unsigned int a=0;a<=degree;++a) weights[a]+=quad.weight(q)*b[a];
            }
          const auto pressure_stats=positivity::repair(balanced,e.mean(pressure_original),gas,degree,e.checks,
            [&](double xi){return e.basis(xi);},e.x,weights,positivity::Method::conservative);
          require(pressure_stats.pressure_cells==1 && pressure_stats.min_pressure_factor==1,
                  "Pressure repair was unexpectedly skipped or limited");
          const State before=e.mean(pressure_original),after=e.mean(balanced);
          for(unsigned int k=0;k<before.size();++k)
            require(std::abs(after[k]-before[k])<2e-11*std::max(1.0,std::abs(before[k])),
                    "Pressure repair changed a conserved mean");
          for(unsigned int a=0;a<=degree;++a)
            for(unsigned int k=0;k<2;++k)
              require(balanced[a][k]==pressure_original[a][k],"Pressure repair changed density or momentum");
          for(unsigned int a:{0u,degree})
            require(same_pressure(gas,balanced[a],pressure_original[a]),"Pressure repair did not preserve a face pressure");
          for(const auto &b:e.checks)
            require(gas.admissible(positivity::evaluate(balanced,b)),"Pressure repair left an inadmissible point");
          std::cout<<"Pressure-aware repair: conserved means, face pressure, admissibility PASS p="<<degree<<'\n';
        }
      Element e(2);
      positivity::Polynomial partial(3,base);
      partial[0][3]=1e-6; partial[1][3]=-1e-7; partial[2][3]=1e-6;
      const auto partial_original=partial;
      const State partial_mean=e.mean(partial),weights={1.0/6,2.0/3,1.0/6};
      const auto ps=positivity::repair(partial,partial_mean,gas,2,e.checks,
        [&](double xi){return e.basis(xi);},e.x,weights,positivity::Method::conservative);
      require(ps.pressure_skipped_cells==1 && ps.pressure_cells==1 && ps.min_pressure_factor==1,
              "Missing interior pressure target did not use the available face targets");
      for(unsigned int a:{0u,2u})
        require(same_pressure(gas,partial[a],partial_original[a]),
                "Partial pressure fallback changed a valid face pressure");
      const State partial_after=e.mean(partial);
      for(unsigned int k=0;k<partial_mean.size();++k)
        require(std::abs(partial_after[k]-partial_mean[k])<2e-11*std::max(1.0,std::abs(partial_mean[k])),
                "Partial pressure fallback changed a conserved mean");
      for(const auto &b:e.checks)
        require(gas.admissible(positivity::evaluate(partial,b)),"Partial pressure fallback left an invalid point");
      std::cout<<"Missing interior pressure target: conserved means, preserved valid faces PASS\n";
      positivity::Polynomial nitrogen(3,base);
      for(unsigned int a=0;a<3;++a) nitrogen[a][3]=1+1e-6-1e-4*(e.x[a]-.25)*(e.x[a]-.25);
      const auto ns=e.repair(nitrogen,gas);
      require(ns.nitrogen_cells==1,"Dependent nitrogen undershoot was not repaired");
      std::cout<<"Nitrogen remainder conservation and positivity PASS\n";
      positivity::Polynomial thermal(3,base);
      for(unsigned int a=0;a<3;++a) thermal[a][2]+=5e6*(e.x[a]-.5);
      const auto ts=e.repair(thermal,gas);
      require(ts.thermodynamic_cells==1 && ts.min_full_state_factor>0,"Thermodynamic fallback did not activate");
      std::cout<<"NASA temperature-range fallback and energy conservation PASS\n";
      positivity::Polynomial density(3,base);
      for(unsigned int a=0;a<3;++a)
        for(unsigned int k=0;k<base.size();++k) density[a][k]*=1+2.1*(e.x[a]-.5);
      const auto ds=e.repair(density,gas);
      require(ds.density_cells==1,"Density fallback did not activate");
      std::cout<<"Density fallback and conservation PASS\n";
      positivity::Polynomial bad_mean(3,base);
      for(auto &U:bad_mean) U[3]=-1e-3;
      bool rejected=false;
      try { e.repair(bad_mean,gas); } catch(const std::exception &) { rejected=true; }
      require(rejected,"Negative species cell mean was silently repaired");
      std::cout<<"Inadmissible mean rejection PASS\n";
      positivity::Polynomial clipped(3,base); clipped[1][3]=-1e-7;
      const auto raw=clipped;
      const auto cs=positivity::correct_aswin(clipped,gas);
      require(cs.species_cells==1 && clipped[1][3]==0,"Aswin nodal clipping failed");
      for(unsigned int a=0;a<clipped.size();++a)
        for(unsigned int k=0;k<3;++k)
          require(clipped[a][k]==raw[a][k],"Aswin clipping changed fluid variables");
      require(e.mean(clipped)[3]>e.mean(raw)[3],"Aswin clipping incorrectly claims species conservation");
      for(const auto &U:clipped) require(gas.admissible(U),"Aswin repaired node is invalid");
      clipped[0][3]=1.1*clipped[0][0]; rejected=false;
      try { positivity::correct_aswin(clipped,gas); } catch(const std::exception &) { rejected=true; }
      require(rejected,"Negative nitrogen remainder was silently normalized");
      std::cout<<"Aswin clipping: unchanged fluid variables, species mass change, remainder guard PASS\n";
      for(unsigned degree:{2u,3u,4u,6u,8u})
        {
          Element element(degree);positivity::Polynomial interior;
          for(double x:element.x)
            {
              State U=gas.conservative(.9+.2*x,.2,900,Y);
              U[3]=1e-5*(std::pow(x-.5/degree,2)-.1/(degree*degree));
              require(U[3]>=0,"Test must have positive support nodes");
              interior.push_back(U);
            }
          const auto original=interior;const auto average=element.mean(interior);
          State weights(degree+1,0);const dealii::QGauss<1> rule(degree+1);
          auto checks=element.checks;
          for(unsigned q=0;q<rule.size();++q)
            {
              const auto b=element.basis(rule.point(q)[0]);checks.push_back(b);
              for(unsigned a=0;a<=degree;++a)weights[a]+=rule.weight(q)*b[a];
            }
          const auto apply=[&] {
            return positivity::repair(interior,element.mean(interior),gas,degree,checks,
              [&](double x){return element.basis(x);},element.x,weights,positivity::Method::aswin);
          };
          const auto stats=apply();
          require(stats.species_cells==1 && stats.checked_cells==1,"Aswin interior repair did not activate");
          require(!stats.density_cells && !stats.thermodynamic_cells,"Aswin interior repair changed fluid fields");
          const auto after=element.mean(interior);
          for(unsigned a=0;a<=degree;++a)for(unsigned k=0;k<3;++k)
            require(interior[a][k]==original[a][k],"Aswin interior repair changed density/momentum/energy");
          for(unsigned k=0;k<average.size();++k)
            require(std::abs(after[k]-average[k])<2e-11*std::max(1.,std::abs(average[k])),"Aswin interior scaling changed a mean");
          for(const auto &b:checks)require(gas.admissible(positivity::evaluate(interior,b)),"Aswin interior point remains invalid");
          const auto corrected=interior;apply();require(interior==corrected,"Aswin quadrature repair is not idempotent");
          std::cout<<"Aswin quadrature repair: interior positivity, conserved corrected means, unchanged fluid PASS p="<<degree<<'\n';
        }
    }
  catch(const std::exception &e) { std::cerr<<e.what()<<'\n'; return 1; }
}
