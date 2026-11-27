#pragma once
// Reference-suite profile interpolation and projection, copied verbatim from
// Benchmark.cc for the isolated diagnostic driver. Production driver unchanged.
#include "DGOperator.h"
#include <deal.II/base/quadrature_lib.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
namespace diagnosis {
using namespace reactive;
using Vector=DGOperator::Vector;
std::vector<std::string> split(const std::string &s) {
  std::stringstream in(s); std::vector<std::string> r; std::string v;
  while(std::getline(in,v,',')) { if(!v.empty() && v.back()=='\r') v.pop_back(); r.push_back(v); }
  return r;
}
struct Profile {
  State x; std::vector<State> rows; const Physics &gas; bool mole_interpolation;
  Profile(const std::string &path,const Mechanism &m,const Physics &g,bool mole=false):gas(g),mole_interpolation(mole) {
    std::ifstream f(path); std::string line;
    if(!std::getline(f,line)) throw std::runtime_error("Cannot read profile "+path);
    const auto names=split(line);
    if(names.size()!=5+m.n_species() || names[0]!="x" || names[1]!="rho" || names[2]!="u" || names[3]!="T" || names[4]!="p")
      throw std::runtime_error("Expected x,rho,u,T,p,species... (SI, mass fractions)");
    for(unsigned k=0;k<m.n_species();++k)
      if(names[5+k]!=m.all_species()[k].name) throw std::runtime_error("Profile species order mismatch");
    while(std::getline(f,line)) {
      if(line.empty()) continue;
      const auto c=split(line);
      if(c.size()!=names.size()) throw std::runtime_error("Invalid profile row");
      State row; for(unsigned k=1;k<c.size();++k) row.push_back(std::stod(c[k]));
      const double z=std::stod(c[0]);
      if(!std::isfinite(z) || (!x.empty() && z<x.back())) throw std::runtime_error("Unordered profile");
      for(double v:row) if(!std::isfinite(v)) throw std::runtime_error("Nonfinite profile");
      const auto v=gas.primitive(state(row));
      if(std::abs(v.rho-row[0])>1e-7*row[0]) throw std::runtime_error("Profile density inconsistent with EOS");
      x.push_back(z); rows.push_back(row);
    }
    if(x.size()<2 || !(x.back()>x.front())) throw std::runtime_error("Empty profile domain");
  }
  State state(const State &r) const {
    State Y(r.begin()+4,r.end()); double R=0;
    for(unsigned k=0;k<Y.size();++k) R+=Y[k]*gas.species_gas_constant(k);
    return gas.conservative(r[3]/(R*r[2]),r[1],r[2],Y);
  }
  State at(double z) const {
    if(z<=x.front()) return state(rows.front());
    if(z>=x.back()) return state(rows.back());
    const unsigned j=std::upper_bound(x.begin(),x.end(),z)-x.begin()-1;
    const double a=(z-x[j])/(x[j+1]-x[j]); State row(rows[j].size());
    for(unsigned k=0;k<row.size();++k) row[k]=(1-a)*rows[j][k]+a*rows[j+1][k];
    if(mole_interpolation) {
      // PeleC PMF interpolates mole fractions. Interpolating Y directly would
      // define a slightly different continuous initial condition between rows.
      double R0=0,R1=0,total=0;
      for(unsigned k=4;k<row.size();++k) {
        R0+=rows[j][k]*gas.species_gas_constant(k-4);
        R1+=rows[j+1][k]*gas.species_gas_constant(k-4);
      }
      for(unsigned k=4;k<row.size();++k) {
        row[k]=(1-a)*rows[j][k]/R0+a*rows[j+1][k]/R1;
        total+=row[k];
      }
      for(unsigned k=4;k<row.size();++k) row[k]/=total;
    }
    return state(row);
  }
};
void project(const DGOperator &op,Vector &u,const Profile &p,InitialProjection method) {
  if(method==InitialProjection::nodal) {
    op.project_initial(u,[&](double x){return p.at(x);},method);
    return;
  }
  u.reinit(op.n_dofs()); const dealii::QGauss<1> rule(op.degree()+3);
  parallel::collective([&] {
    for(unsigned j=0;j<op.n_cells();++j) {
      const double a=op.x_left(j),b=op.x_right(j),h=b-a; State cuts{a,b};
      for(double x:p.x) if(x>a && x<b) cuts.push_back(x);
      std::sort(cuts.begin(),cuts.end()); cuts.erase(std::unique(cuts.begin(),cuts.end()),cuts.end());
      std::vector<dealii::Point<1>> points; State weights; std::vector<State> values;
      for(unsigned s=1;s<cuts.size();++s) for(unsigned q=0;q<rule.size();++q) {
        const double x=cuts[s-1]+(cuts[s]-cuts[s-1])*rule.point(q)[0];
        points.emplace_back((x-a)/h); weights.push_back((cuts[s]-cuts[s-1])/h*rule.weight(q)); values.push_back(p.at(x));
      }
      op.project_cell(u,j,dealii::Quadrature<1>(points,weights),values,false);
    }
  });
}

}
