#include "DGOperator.h"
#include <deal.II/base/quadrature_lib.h>
#include <stdexcept>

namespace reactive {
void DGOperator::diagnostic_chemistry_gauss(const Vector &u,Vector &result,unsigned points) const {
  diagnostic_chemistry_rule(u,result,points,true);
}
void DGOperator::diagnostic_chemistry_gll(const Vector &u,Vector &result) const {
  diagnostic_chemistry_rule(u,result,std::max(2u,p+1),false);
}
void DGOperator::diagnostic_chemistry_rule(const Vector &u,Vector &result,unsigned points,bool gauss) const {
  result.reinit(n_dofs());
  parallel::collective([&] {
    const dealii::Quadrature<1> q=gauss?dealii::Quadrature<1>(dealii::QGauss<1>(points)):
      dealii::Quadrature<1>(dealii::QGaussLobatto<1>(points));
    std::vector<BasisEvaluation> bases;
    for(const auto &x:q.get_points()) bases.push_back(reference_basis(x[0]));
    State U;
    for(unsigned j=0;j<n_cells();++j) {
      CellRHS rhs(nc,State(p+1,0));
      for(unsigned n=0;n<q.size();++n) {
        raw_sample_basis(u,j,bases[n],U);
        State source;
        try { source=physics.chemistry(U); }
        catch(const std::exception &e) {
          throw std::runtime_error(std::string(gauss?"Gauss":"GLL")+" chemistry: cell="+std::to_string(first_cell+j)+
            " xi="+std::to_string(q.point(n)[0])+" "+e.what());
        }
        for(unsigned k=3;k<nc;++k) for(unsigned a=0;a<=p;++a)
          rhs[k][a]+=(cell_data[j].right-cell_data[j].left)*q.weight(n)*source[k]*bases[n].values[a];
      }
      add_mass_inverse(rhs,result,j);
    }
  });
}
void DGOperator::diagnostic_set_nodes(Vector &u,unsigned j,const std::vector<State> &nodes) const {
  if(nodes.size()!=p+1) throw std::runtime_error("Diagnostic node count differs");
  const auto &c=cell_data.at(j);
  for(unsigned a=0;a<=p;++a) {
    if(nodes[a].size()!=nc) throw std::runtime_error("Diagnostic component count differs");
    for(unsigned k=0;k<nc;++k) u[c.dofs[c.local[k][a]]]=nodes[a][k];
  }
}
}
