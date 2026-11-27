#include "TestSupport.h"
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>

namespace reactive::tests
{
void archived_nonreacting_cell(const Mechanism &)
{
  const auto root=std::filesystem::path(__FILE__).parent_path().parent_path();
  Mechanism air;
  air.load((root/"cases/tgv/air.yaml").string());
  Physics gas(air,false);
  std::ifstream input(root/"verification/tgv/data/compressible_449970_cell768.txt");
  unsigned p,nf,nc,nb,components;
  require(bool(input>>p>>nf>>nc>>nb>>components),"Missing archived cell fixture");
  ElementMatrices element(p,nf,nc);
  require(element.size()==nb && gas.n_components()==components,"Archived cell dimensions changed");
  positivity::Polynomial original(nb,State(components));
  std::vector<bool> assigned(nb,false);
  for(unsigned row=0;row<nb;++row)
  {
    Point point;
    for(unsigned d=0;d<3;++d) input>>point[d];
    unsigned closest=0;
    for(unsigned a=1;a<nb;++a)
      if(point.distance(element.support_points()[a])<point.distance(element.support_points()[closest])) closest=a;
    require(point.distance(element.support_points()[closest])<1e-11 && !assigned[closest],"Archived support point mismatch");
    assigned[closest]=true;
    for(double &value:original[closest]) input>>value;
    require(bool(input),"Truncated archived cell fixture");
  }
  const auto mean=[&](const positivity::Polynomial &nodes)
  {
    State value(components,0);
    for(unsigned a=0;a<nb;++a)
      for(unsigned k=0;k<components;++k) value[k]+=element.mean_weights[a]*nodes[a][k];
    return value;
  };
  const auto before=mean(original);
  require(gas.admissible(before),"Archived cell mean is not admissible");
  for(const auto &state:original) require(gas.admissible(state),"Archived support state unexpectedly invalid");
  auto aswin=original;
  bool rejected=false;
  try {positivity::repair(aswin,gas,element.mean_weights,element.checks);}
  catch(const std::exception &e)
  {rejected=std::string(e.what()).find("infeasible species-only thermal interval")!=std::string::npos;}
  require(rejected,"Archived Aswin failure was not reproduced");
  auto nodes=original;
  const auto stats=positivity::repair_ching(nodes,gas,element.mean_weights,element.checks);
  require(stats.full_state_cells==1 && stats.clipped_nodes==0,"Ching did not apply conservative fluid repair");
  double min_temperature=1e100;
  for(const auto &basis:element.checks)
  {
    const auto state=positivity::evaluate(nodes,basis);
    require(gas.admissible(state),"Ching left an invalid archived check point");
    const auto primitive=gas.primitive(state);
    min_temperature=std::min(min_temperature,primitive.T);
    close(primitive.Y[0],.233,2e-12,"Ching changed uniform composition");
  }
  const auto after=mean(nodes);
  for(unsigned k=0;k<components;++k)
    close(after[k],before[k],2e-12,"Ching changed archived component mean");
  Mechanism broad_air;
  broad_air.load((root/"cases/tgv/air_200K.yaml").string());
  Physics broad(broad_air,false);
  require(broad.min_temperature()==200 && !broad.has_chemistry(),"Broad-air model is not the requested inert 200 K model");
  auto broad_nodes=original;
  for(auto &state:broad_nodes)
  {
    const auto primitive=gas.primitive(state);
    state=broad.conservative(primitive.rho,primitive.velocity,primitive.T,primitive.Y);
  }
  positivity::repair_ching(broad_nodes,broad,element.mean_weights,element.checks);
  for(const auto &basis:element.checks)
    require(broad.admissible(positivity::evaluate(broad_nodes,basis)),"Broad-air replay failed");
  std::cout<<std::setprecision(17)<<"Archived cell: Aswin rejection reproduced; Ching theta="
           <<stats.min_full_state_factor<<", min T="<<min_temperature
           <<", checked points="<<element.checks.size()<<", mean error="
           <<stats.max_precorrection_mean_error<<"; 200 K air replay passed\n";
}
}
