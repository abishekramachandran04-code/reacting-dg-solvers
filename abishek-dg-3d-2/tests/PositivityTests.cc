#include "TestSupport.h"
#include <filesystem>
#include <fstream>
#include <sstream>
namespace reactive::tests
{
void positivity(const Mechanism &m)
{
  Physics p(m);
  ElementMatrices e(2);
  const auto U = p.conservative(1, {{7, 9, 11}}, 1300, mixture(m, true));
  reactive::positivity::Polynomial nodes(e.size(), U);
  nodes[0][8] = -1e-8;
  const auto fluid = nodes;
  auto stats = reactive::positivity::repair(nodes, p, e.mean_weights, e.checks,
                                            [&](const auto &n) { return e.extrema_checks(n); });
  require(stats.species_cells == 1 && nodes[0][8] >= 0, "Nodal clipping did not run");
  for (unsigned a = 0; a < nodes.size(); ++a)
    for (unsigned k = 0; k < 5; ++k)
      require(nodes[a][k] == fluid[a][k], "Correction changed fluid coefficient");
  nodes.assign(e.size(), U);
  for (unsigned a = 0; a < nodes.size(); ++a)
  {
    const double x = e.support_points()[a][0];
    nodes[a][8] = .001 * ((x - .25) * (x - .25) - .001);
  }
  State before(U.size(), 0);
  for (unsigned a = 0; a < nodes.size(); ++a)
    for (unsigned k = 0; k < U.size(); ++k)
      before[k] += e.mean_weights[a] * nodes[a][k];
  const auto uncorrected = nodes;
  stats = reactive::positivity::repair(nodes, p, e.mean_weights, e.checks,
                                       [&](const auto &n) { return e.extrema_checks(n); });
  require(stats.species_cells == 1, "Quadrature-aware repair did not run");
  for (unsigned k = 0; k < U.size(); ++k)
  {
    double mean = 0;
    for (unsigned a = 0; a < nodes.size(); ++a)
      mean += e.mean_weights[a] * nodes[a][k];
    close(mean, before[k], 2e-12, "Post-clip mean conservation");
  }
  for (unsigned a = 0; a < nodes.size(); ++a)
    for (unsigned k = 0; k < 5; ++k)
      require(nodes[a][k] == uncorrected[a][k], "Interior repair changed fluid coefficient");
  bool valid = true;
  for (const auto &b : e.checks)
    valid &= p.admissible(reactive::positivity::evaluate(nodes, b));
  require(valid, "Interior repaired state inadmissible");
  // A negative dependent species at one support node is repairable when the
  // post-clip mean remains feasible. It must reach the polynomial repair.
  nodes.assign(e.size(), U);
  nodes[0][5] = 2;
  const auto dependent_before=nodes;
  stats=reactive::positivity::repair(nodes,p,e.mean_weights,e.checks);
  require(stats.species_cells==1,"Negative nodal dependent species did not reach polynomial repair");
  for (unsigned k=0;k<U.size();++k)
  {
    double before_mean=0,after_mean=0;
    for (unsigned a=0;a<nodes.size();++a)
    {
      before_mean+=e.mean_weights[a]*dependent_before[a][k];
      after_mean+=e.mean_weights[a]*nodes[a][k];
      if (k<5) require(nodes[a][k]==dependent_before[a][k],"Dependent repair changed fluid DOF");
    }
    close(after_mean,before_mean,2e-12,"Dependent repair changed species mean");
  }
  for (const auto &b:e.checks)
    require(p.admissible(reactive::positivity::evaluate(nodes,b)),"Dependent repair left invalid state");
  bool rejected = false;
  nodes.assign(e.size(), U);
  for (auto &node:nodes) node[5]=2;
  try
  {
    reactive::positivity::repair(nodes, p, e.mean_weights, e.checks);
  }
  catch (const std::exception &)
  {
    rejected = true;
  }
  require(rejected, "Infeasible dependent-species mean was silently normalized");

  // A radical perturbation at fixed fluid coefficients can violate Tmin even
  // though every species is nonnegative. Repair must preserve post-clip means.
  ElementMatrices linear(1,3);
  nodes.assign(linear.size(),U);
  nodes[0][5]=2;
  stats=reactive::positivity::repair(nodes,p,linear.mean_weights,linear.checks,{},true);
  require(stats.dependent_cells==1,"Q1 dependent-species repair did not activate");
  for(const auto &b:linear.checks)
    require(p.admissible(reactive::positivity::evaluate(nodes,b)),"Q1 dependent repair left invalid state");
  const auto cold=p.conservative(1,{{0,0,0}},p.min_temperature()+50,mixture(m));
  unsigned hydrogen=0;
  while (m.all_species()[hydrogen].name!="H") ++hydrogen;
  nodes.assign(linear.size(),cold);
  nodes[0][5+hydrogen]=.001;
  const auto thermal_before=nodes;
  require(!p.admissible(nodes[0]),"Thermal regression did not trigger EOS failure");
  stats=reactive::positivity::repair(nodes,p,linear.mean_weights,linear.checks,{},true);
  require(stats.thermodynamic_cells==1 && stats.min_thermal_factor<1,"Species-only thermal repair did not activate");
  for (unsigned k=0;k<cold.size();++k)
  {
    double before_mean=0,after_mean=0;
    for (unsigned a=0;a<nodes.size();++a)
    {
      before_mean+=linear.mean_weights[a]*thermal_before[a][k];
      after_mean+=linear.mean_weights[a]*nodes[a][k];
      if (k<5) require(nodes[a][k]==thermal_before[a][k],"Thermal repair changed fluid DOF");
    }
    close(after_mean,before_mean,2e-12,"Thermal repair changed species mean");
  }
  for (const auto &b:linear.checks)
    require(p.admissible(reactive::positivity::evaluate(nodes,b)),"Thermal repair left invalid quadrature state");
  nodes.assign(linear.size(),cold);
  for(auto &node:nodes) node[5+hydrogen]=.001;
  rejected=false;
  try {reactive::positivity::repair(nodes,p,linear.mean_weights,linear.checks,{},true);}
  catch(const std::exception &error)
  {rejected=std::string(error.what()).find("infeasible species-only thermal interval")!=std::string::npos;}
  require(rejected,"Infeasible thermal mean was not explicitly rejected");

  // Valid Q1 nodal temperatures alone do not guarantee the upper temperature
  // bound: opposite velocities convert their variance into interior heat.
  nodes.resize(linear.size());
  for(unsigned a=0;a<nodes.size();++a)
    nodes[a]=p.conservative(1,{{linear.support_points()[a][0]<.5?1000.:-1000.,0,0}},
                              p.max_temperature()-1,mixture(m));
  for(const auto &node:nodes) require(p.admissible(node),"Upper-bound test has invalid support node");
  rejected=false;
  try {reactive::positivity::repair(nodes,p,linear.mean_weights,linear.checks,{},true);}
  catch(const std::exception &) {rejected=true;}
  require(rejected,"Q1 shortcut missed interior temperature exceeding Tmax");
  // Compare both smooth and repair-triggering paths with the original stored
  // basis evaluator. Fluid DOFs and the post-clip species policy must agree.
  for (unsigned degree : {2u, 3u})
    for (bool undershoot : {false, true})
    {
      ElementMatrices matrices(degree, degree + 3);
      reactive::positivity::Polynomial old_nodes(matrices.size(), U), new_nodes;
      for (unsigned a = 0; a < matrices.size(); ++a)
      {
        const double x = matrices.support_points()[a][0];
        old_nodes[a][8] = undershoot ? .001 * ((x - .25) * (x - .25) - .001) : U[8];
      }
      new_nodes = old_nodes;
      State coefficients(matrices.size() * U.size()), values, scratch;
      const auto extrema = [&](const auto &n) { return matrices.extrema_checks(n); };
      const auto old_stats = reactive::positivity::repair(old_nodes, p, matrices.mean_weights, matrices.checks, extrema);
      const auto new_stats = reactive::positivity::repair(new_nodes, p, matrices.mean_weights, matrices.checks,
          extrema, false, nullptr, [&](const auto &n, State &out)
          {
            for (unsigned a = 0; a < n.size(); ++a)
              for (unsigned k = 0; k < U.size(); ++k) coefficients[k * n.size() + a] = n[a][k];
            matrices.sample_checks(coefficients.data(), U.size(), out, scratch);
          }, &values);
      require(new_stats.species_cells == old_stats.species_cells, "Batched validation changed repair decision");
      for (unsigned a = 0; a < new_nodes.size(); ++a)
        for (unsigned k = 0; k < U.size(); ++k)
          close(new_nodes[a][k], old_nodes[a][k], 2e-13, "Batched validation changed correction result");
    }
  // Exercise the production MPI failure path and its self-contained replay data.
  Boundary boundary(p);
  DGOperator op(p,boundary,1,box());
  const std::string diagnostic_directory="build/aswin_failure_test_mpi"+std::to_string(parallel::size());
  op.set_correction_diagnostic_directory(diagnostic_directory);
  DGOperator::Vector invalid,rhs,chemistry;
  op.project_initial(invalid,[&](const Point &){return U;});
  for(unsigned c=0;c<op.n_cells();++c)
    for(unsigned a=0;a<op.basis_size();++a) invalid[op.index(c,5,a)]=2;
  rhs.reinit(op.n_dofs());chemistry.reinit(op.n_dofs());
  std::fill(rhs.begin(),rhs.end(),1.);std::fill(chemistry.begin(),chemistry.end(),.25);
  const DGOperator::CorrectionContext context{"diagnostic regression",.125,.001,&rhs,&chemistry};
  rejected=false;
  try {op.enforce_positivity(invalid,&context);}
  catch(const std::exception &error)
  {rejected=std::string(error.what()).find("diagnostic regression")!=std::string::npos;}
  require(rejected,"Correction failure lost stage context");
  bool snapshot_valid=true;
  if(op.n_cells())
  {
    std::ifstream file(diagnostic_directory+"/correction_failure_first_rank"+std::to_string(parallel::rank())+".json");
    std::ostringstream contents;contents<<file.rdbuf();
    const auto data=contents.str();
    snapshot_valid=data.find("\"before_nodes\"")!=std::string::npos &&
            data.find("\"transport_rhs\"")!=std::string::npos &&
            data.find("\"chemistry_rhs\"")!=std::string::npos &&
            data.find("Negative dependent species")!=std::string::npos;
  }
  require(snapshot_valid,"Failure snapshot lacks replay coefficients, split RHS or EOS reason");
}
} // namespace reactive::tests
