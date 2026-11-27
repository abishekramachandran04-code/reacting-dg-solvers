#include "TestSupport.h"

namespace reactive::tests
{
void ching_positivity(const Mechanism &m)
{
  Physics gas(m);
  const auto base=gas.conservative(1,{{0,0,0}},1300,mixture(m,true));
  const auto verify=[&](const positivity::Polynomial &before,const positivity::Polynomial &after,
                        const ElementMatrices &element)
  {
    for(unsigned k=0;k<=base.size();++k)
    {
      double first=0,last=0;
      for(unsigned a=0;a<before.size();++a)
      {
        first+=element.mean_weights[a]*(k==base.size()?positivity::dependent_species(before[a]):before[a][k]);
        last+=element.mean_weights[a]*(k==base.size()?positivity::dependent_species(after[a]):after[a][k]);
      }
      require(std::abs(first-last)<=2e-12*std::max(1.,std::abs(first)),"Ching changed a pre-correction component mean");
    }
    for(const auto &U:after) require(gas.admissible(U),"Ching left an invalid support state");
    for(const auto &basis:element.checks)
      require(gas.admissible(positivity::evaluate(after,basis)),"Ching left an invalid sampled state");
    for(const auto &basis:element.extrema_checks(after))
      require(gas.admissible(positivity::evaluate(after,basis)),"Ching left an invalid Q2 extremum");
  };
  for(unsigned p:{0u,1u,2u,3u})
  {
    ElementMatrices element(p);
    positivity::Polynomial nodes(element.size(),base);
    const auto original=nodes;
    const auto stats=positivity::repair_ching(nodes,gas,element.mean_weights,element.checks,{},p<=1);
    require(nodes==original && !stats.species_cells && !stats.full_state_cells,"Ching modified a valid constant state");
  }
  ElementMatrices linear(1,3);
  positivity::Polynomial nodes(linear.size(),base);
  nodes[0][5]=-.001;
  auto original=nodes;
  auto stats=positivity::repair_ching(nodes,gas,linear.mean_weights,linear.checks,{},true);
  require(stats.species_cells==1 && stats.clipped_nodes==0 && stats.max_clip_mass_fraction_change==0,
          "Ching performed clipping instead of conservative species scaling");
  verify(original,nodes,linear);

  nodes.assign(linear.size(),base);nodes[0][5]=2;
  original=nodes;
  stats=positivity::repair_ching(nodes,gas,linear.mean_weights,linear.checks,{},true);
  require(stats.dependent_cells==1,"Ching did not repair the dependent species");
  verify(original,nodes,linear);

  nodes.assign(linear.size(),base);
  for(unsigned k=5;k<base.size();++k) nodes[0][k]*=-.01;
  nodes[0][0]=-.01;
  original=nodes;
  stats=positivity::repair_ching(nodes,gas,linear.mean_weights,linear.checks,{},true);
  require(stats.density_cells==1,"Ching density scaling did not activate");
  verify(original,nodes,linear);

  // Lower-temperature violation with a valid original cell mean: the species
  // fields are constant, so repairing only species cannot fix this fixture.
  const auto cold=gas.conservative(1,{{0,0,0}},gas.min_temperature()+150,mixture(m,true));
  positivity::ThermalBounds bounds(gas);
  double lower_energy=positivity::dependent_species(cold)*bounds.low.back();
  for(unsigned k=5;k<cold.size();++k) lower_energy+=cold[k]*bounds.low[k-5];
  nodes.assign(linear.size(),cold);nodes[0][4]=lower_energy-10000;
  original=nodes;
  require(!gas.admissible(nodes[0]),"Ching thermal fixture is not inadmissible");
  stats=positivity::repair_ching(nodes,gas,linear.mean_weights,linear.checks,{},true);
  require(stats.full_state_cells==1 && stats.min_full_state_factor<1 && nodes[0][4]!=original[0][4],
          "Ching full-state thermal limiter did not activate");
  verify(original,nodes,linear);

  const auto hot=gas.conservative(1,{{0,0,0}},gas.max_temperature()-200,mixture(m,true));
  double upper_energy=positivity::dependent_species(hot)*bounds.high.back();
  for(unsigned k=5;k<hot.size();++k) upper_energy+=hot[k]*bounds.high[k-5];
  nodes.assign(linear.size(),hot);nodes[0][4]=upper_energy+10000;
  original=nodes;
  stats=positivity::repair_ching(nodes,gas,linear.mean_weights,linear.checks,{},true);
  require(stats.full_state_cells==1,"Ching EOS upper-temperature guard did not activate");
  verify(original,nodes,linear);

  // Zero mean: retain the original inventory while removing a signed mode.
  unsigned radical=0;
  while(m.all_species()[radical].name!="H") ++radical;
  const auto zero=gas.conservative(1,{{0,0,0}},1300,mixture(m));
  nodes.assign(linear.size(),zero);
  nodes[0][5+radical]=-.001;nodes[1][5+radical]=.001;
  original=nodes;
  stats=positivity::repair_ching(nodes,gas,linear.mean_weights,linear.checks,{},true);
  require(stats.clipped_nodes==0,"Ching clipped a zero-mean species");
  verify(original,nodes,linear);

  for(unsigned p:{2u,3u})
  {
    ElementMatrices element(p,p+3);
    nodes.assign(element.size(),base);
    for(unsigned a=0;a<nodes.size();++a)
    {
      const double x=element.support_points()[a][0];
      nodes[a][5+radical]=p==2?.001*((x-.25)*(x-.25)-.001):base[5+radical];
    }
    if(p==3) nodes[0][5+radical]=-.001;
    original=nodes;
    auto batched=nodes;
    const auto extrema=[&](const auto &n){return element.extrema_checks(n);};
    stats=positivity::repair_ching(nodes,gas,element.mean_weights,element.checks,extrema);
    require(stats.species_cells==1,"Ching missed high-order species undershoot");
    State coefficients(element.size()*base.size()),values,scratch;
    positivity::repair_ching(batched,gas,element.mean_weights,element.checks,extrema,false,nullptr,
        [&](const auto &n,State &out)
        {
          for(unsigned a=0;a<n.size();++a)
            for(unsigned k=0;k<base.size();++k) coefficients[k*n.size()+a]=n[a][k];
          element.sample_checks(coefficients.data(),base.size(),out,scratch);
        },&values,&bounds);
    verify(original,nodes,element);
    for(unsigned a=0;a<nodes.size();++a)
      for(unsigned k=0;k<base.size();++k)
        close(batched[a][k],nodes[a][k],2e-12,"Batched Ching correction differs from basis sampling");
  }
  for(bool negative_species:{false,true})
  {
    nodes.assign(linear.size(),base);
    for(auto &U:nodes) if(negative_species) U[5]=-.01;else U[4]=lower_energy-1e6;
    original=nodes;
    bool rejected=false;
    try {positivity::repair_ching(nodes,gas,linear.mean_weights,linear.checks,{},true);}
    catch(const std::exception &e)
    {rejected=std::string(e.what()).find("pre-correction cell mean")!=std::string::npos;}
    require(rejected && nodes==original,"Ching fabricated a repair of an invalid mean");
  }

  // Production scatter must write the fluid DOFs changed by this pathway.
  Boundary boundary(gas);
  DGOperator op(gas,boundary,1,box(),nullptr,0,FluxType::hllc,
      ViscousGradient::conservative_chain_rule,3,2,positivity::Method::ching);
  DGOperator::Vector state;
  op.project_initial(state,[&](const Point &){return cold;});
  for(unsigned c=0;c<op.n_cells();++c) state[op.index(c,4,0)]=lower_energy-10000;
  const auto inventory=op.integral(state);
  op.enforce_positivity(state);
  const auto corrected=op.integral(state);
  bool fluid_updated=true;
  for(unsigned c=0;c<op.n_cells();++c) fluid_updated&=state[op.index(c,4,0)]!=lower_energy-10000;
  require(fluid_updated && op.correction_method()==positivity::Method::ching,"Ching fluid changes were not scattered");
  for(unsigned k=0;k<inventory.size();++k)
    require(std::abs(corrected[k]-inventory[k])<=2e-12*std::max(1e-20,std::abs(inventory[k])),
            "Production Ching limiter changed a global conserved inventory");
}
} // namespace reactive::tests
