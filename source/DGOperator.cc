#include "DGOperator.h"
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/grid/grid_generator.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace reactive
{
using namespace dealii;
DGOperator::DGOperator(const Physics &gas,const CharacteristicBoundary &bc,
                       unsigned int degree,unsigned int cells,double xl,double xr,
                       FluxType type,double mf,double guard,bool periodic_boundary,
                       const Transport *transport_data,ViscousMethod method,
                       TransportBoundary transport_bc,double penalty,double eta,
                       positivity::Method correction_method,MassMatrixType mass_matrix)
  : physics(gas), boundary(bc), transport(transport_data),
    p(degree), nc(gas.n_components()),
    flux(type), mach_floor(mf), shock_guard(guard),periodic(periodic_boundary),
    viscous(method),transport_boundary(transport_bc),
    sipg_penalty(penalty),br2_eta(eta),correction(correction_method),mass_type(mass_matrix),
    fe(FE_DGQ<1>(degree),nc), dof_handler(mesh)
{
  if (cells<2 || !(xr>xl)) throw std::runtime_error("Invalid 1D mesh");
  if (viscous!=ViscousMethod::none && !transport)
    throw std::runtime_error("Viscous DG requires transport data");
  GridGenerator::subdivided_hyper_cube(mesh,cells,xl,xr);
  dof_handler.distribute_dofs(fe);
  const QGauss<1> quadrature(std::max(2u,p+3));
  FEValues<1> values(fe,quadrature,update_values|update_JxW_values);
  // Degree zero has one midpoint DOF. For p>=1 the support points are GLL.
  const Quadrature<1> nodal_quadrature=p==0?Quadrature<1>(QGauss<1>(1)):
    Quadrature<1>(QGaussLobatto<1>(p+1));
  FEValues<1> nodal_values(fe,nodal_quadrature,update_values|update_JxW_values);
  for (const auto &cell:dof_handler.active_cell_iterators())
    {
      CellData data;
      data.dofs.resize(fe.n_dofs_per_cell());
      cell->get_dof_indices(data.dofs);
      data.local.resize(nc);
      for(auto &component:data.local) component.resize(p+1);
      for (unsigned int i=0;i<fe.n_dofs_per_cell();++i)
        {
          const auto index=fe.system_to_component_index(i);
          if(index.second>p) throw std::runtime_error("Unexpected FE component layout");
          data.local[index.first][index.second]=i;
        }
      data.left=cell->vertex(0)[0];
      data.right=cell->vertex(1)[0];
      values.reinit(cell);
      FullMatrix<double> mass(p+1,p+1);
      for (unsigned int a=0;a<p+1;++a)
        for (unsigned int b=0;b<p+1;++b)
          for (unsigned int q=0;q<quadrature.size();++q)
            mass(a,b)+=values.shape_value_component(data.local[0][a],q,0)*
                       values.shape_value_component(data.local[0][b],q,0)*
                       values.JxW(q);
      mass.gauss_jordan();
      data.inverse_projection_mass=mass;
      if(mass_type==MassMatrixType::lobatto)
        {
          nodal_values.reinit(cell);
          mass=0;
          for(unsigned int a=0;a<=p;++a)
            for(unsigned int b=0;b<=p;++b)
              for(unsigned int q=0;q<nodal_quadrature.size();++q)
                mass(a,b)+=nodal_values.shape_value_component(data.local[0][a],q,0)*
                  nodal_values.shape_value_component(data.local[0][b],q,0)*nodal_values.JxW(q);
          mass.gauss_jordan();
        }
      data.inverse_mass=mass;
      cell_data.push_back(std::move(data));
    }
  for(const auto &point:fe.base_element(0).get_unit_support_points())
    reference_nodes.push_back(point[0]);
  if(reference_nodes.size()!=p+1)
    throw std::runtime_error("Unexpected scalar DG support points");
  barycentric_weights.assign(p+1,1.0);
  for(unsigned int a=0;a<=p;++a)
    for(unsigned int b=0;b<=p;++b)
      if(a!=b) barycentric_weights[a]/=reference_nodes[a]-reference_nodes[b];
  if(correction==positivity::Method::aswin)
    volume_quadrature=QGaussLobatto<1>(std::max(2u,p+1));
  else volume_quadrature=QGauss<1>(std::max(2u,2*p+4));
  for(const auto &point:volume_quadrature.get_points())
    volume_basis.push_back(reference_basis(point[0]));
  face_basis[0]=reference_basis(0); face_basis[1]=reference_basis(1);
  for(const auto &basis:volume_basis) positivity_basis.push_back(basis.values);
  for(double xi:reference_nodes) positivity_basis.push_back(reference_basis(xi).values);
  const QGauss<1> speed_quadrature(std::max(2u,p+2));
  for(const auto &point:speed_quadrature.get_points())
    positivity_basis.push_back(reference_basis(point[0]).values);
  const unsigned int positivity_checks=std::max(8u,4*p+4);
  for(unsigned int n=0;n<=positivity_checks;++n)
    positivity_basis.push_back(reference_basis(static_cast<double>(n)/positivity_checks).values);
  mean_weights.assign(p+1,0.0);
  const QGauss<1> mean_quadrature(std::max(2u,p+2));
  for(unsigned int q=0;q<mean_quadrature.size();++q)
    {
      const auto basis=reference_basis(mean_quadrature.point(q)[0]);
      for(unsigned int a=0;a<=p;++a)
        mean_weights[a]+=mean_quadrature.weight(q)*basis.values[a];
    }
  minimum_h=std::numeric_limits<double>::max();
  for(const auto &cell:cell_data)
    minimum_h=std::min(minimum_h,cell.right-cell.left);
  explicit_rhs.assign(n_cells(),CellRHS(nc,State(p+1,0.0)));
  diffusion_rhs=explicit_rhs;
  chemistry_rhs.assign(nc,State(p+1,0.0));
  diffusion_scratch.reinit(n_dofs());
  implicit_registers.reinit(n_dofs(),nc*(p+1));
  initialize_chemistry_projection_and_diffusion_bound();
}
double DGOperator::min_h() const
{
  return minimum_h;
}
DGOperator::BasisEvaluation DGOperator::reference_basis(double xi) const
{
  BasisEvaluation basis{State(p+1,0.0),State(p+1,0.0)};
  if(p==0) { basis.values[0]=1; return basis; }
  for(unsigned int j=0;j<=p;++j)
    if(std::abs(xi-reference_nodes[j])<=32*std::numeric_limits<double>::epsilon())
      {
        basis.values[j]=1;
        for(unsigned int a=0;a<=p;++a)
          if(a!=j)
            {
              basis.gradients[a]=barycentric_weights[a]/
                (barycentric_weights[j]*(reference_nodes[j]-reference_nodes[a]));
              basis.gradients[j]-=basis.gradients[a];
            }
        return basis;
      }
  double denominator=0,derivative_sum=0;
  for(unsigned int a=0;a<=p;++a)
    {
      const double distance=xi-reference_nodes[a];
      basis.values[a]=barycentric_weights[a]/distance;
      denominator+=basis.values[a];
      derivative_sum+=basis.values[a]/distance;
    }
  for(unsigned int a=0;a<=p;++a)
    {
      basis.values[a]/=denominator;
      basis.gradients[a]=basis.values[a]*
        (derivative_sum/denominator-1/(xi-reference_nodes[a]));
    }
  return basis;
}
void DGOperator::sample_basis(const Vector &solution,unsigned int j,
                              const BasisEvaluation &basis,State &U,bool gradient) const
{
  raw_sample_basis(solution,j,basis,U,gradient);
  if(ihme_settings.reconstruction!=Reconstruction::ihme_pressure) return;
  if(!gradient && *std::max_element(basis.values.begin(),basis.values.end())==1.0)return;
  const auto nodes=ihme_cell_nodes(solution,j);
  auto derivative=basis.gradients;for(double &d:derivative)d/=(x_right(j)-x_left(j));
  U=pressure_reconstruct(nodes,basis.values,derivative,U,gradient);
}
void DGOperator::raw_sample_basis(const Vector &solution,unsigned int j,
                              const BasisEvaluation &basis,State &U,bool gradient) const
{
  U.assign(nc,0.0);
  const auto &c=cell_data.at(j);
  const auto &shape=gradient?basis.gradients:basis.values;
  const double factor=gradient?1/(c.right-c.left):1;
  for (unsigned int k=0;k<nc;++k)
    {
      const double reference=solution[c.dofs[c.local[k][0]]];
      U[k]=gradient?0:reference;
      // Partition of unity: a constant polynomial has exactly zero gradient.
      for (unsigned int a=1;a<p+1;++a)
        U[k]+=(solution[c.dofs[c.local[k][a]]]-reference)*shape[a]*factor;
    }
}
State DGOperator::sample(const Vector &solution,unsigned int j,double xi) const
{
  State U;
  if(xi==0 || xi==1) sample_basis(solution,j,face_basis[xi==1],U);
  else sample_basis(solution,j,reference_basis(xi),U);
  return U;
}
State DGOperator::sample_gradient(const Vector &solution,unsigned int j,double xi) const
{
  State U;
  if(xi==0 || xi==1) sample_basis(solution,j,face_basis[xi==1],U,true);
  else sample_basis(solution,j,reference_basis(xi),U,true);
  return U;
}
State DGOperator::boundary_ghost(const Vector &solution,unsigned int side,
                                  double time) const
{
  if (side>1 || periodic)
    throw std::runtime_error("No characteristic ghost on this boundary");
  return boundary.ghost(side,
    side==0?sample(solution,0,0):sample(solution,n_cells()-1,1),time);
}
State DGOperator::mean(const Vector &solution,unsigned int j) const
{
  State U(nc,0.0);
  const auto &cell=cell_data.at(j);
  for(unsigned int k=0;k<nc;++k)
    for(unsigned int a=0;a<=p;++a)
      U[k]+=mean_weights[a]*solution[cell.dofs[cell.local[k][a]]];
  return U;
}
void DGOperator::add_mass_inverse(const std::vector<std::vector<double>> &rhs,
                                  Vector &result,unsigned int j) const
{
  const auto &c=cell_data[j];
  for (unsigned int k=0;k<nc;++k)
    for (unsigned int a=0;a<p+1;++a)
      {
        double value=0;
        for (unsigned int b=0;b<p+1;++b)
          value+=c.inverse_mass(a,b)*rhs[k][b];
        result[c.dofs[c.local[k][a]]]+=value;
      }
}
void DGOperator::project_cell(Vector &solution,unsigned int j,
                              const Quadrature<1> &q,
                              const std::vector<State> &values,
                              bool preserve_mean) const
{
  if (values.size()!=q.size()) throw std::runtime_error("Projection point mismatch");
  const auto old_mean=preserve_mean?mean(solution,j):State(nc,0.0);
  const auto &c=cell_data.at(j);
  std::vector<std::vector<double>> rhs(nc,std::vector<double>(p+1,0.0));
  const double jac=c.right-c.left;
  for (unsigned int n=0;n<q.size();++n)
    {
      const auto basis=reference_basis(q.point(n)[0]);
      for (unsigned int k=0;k<nc;++k)
        for (unsigned int a=0;a<p+1;++a)
          rhs[k][a]+=q.weight(n)*jac*values[n][k]*basis.values[a];
    }
  for (unsigned int k=0;k<nc;++k)
    for (unsigned int a=0;a<p+1;++a)
      {
        double value=0;
        for(unsigned int b=0;b<=p;++b) value+=c.inverse_projection_mass(a,b)*rhs[k][b];
        solution[c.dofs[c.local[k][a]]]=value;
      }
  if (preserve_mean)
    {
      const State new_mean=mean(solution,j);
      for (unsigned int k=0;k<nc;++k)
        for (unsigned int a=0;a<p+1;++a)
          solution[c.dofs[c.local[k][a]]]+=old_mean[k]-new_mean[k];
    }
}
void DGOperator::project_initial(Vector &solution,
                                 const std::function<State(double)> &data) const
{
  solution.reinit(dof_handler.n_dofs());
  const QGauss<1> q(std::max(2u,2*p+4));
  for (unsigned int j=0;j<n_cells();++j)
    {
      std::vector<State> values(q.size());
      for (unsigned int n=0;n<q.size();++n)
        values[n]=data(cell_data[j].left+
                       (cell_data[j].right-cell_data[j].left)*q.point(n)[0]);
      project_cell(solution,j,q,values,false);
    }
}
void DGOperator::apply_explicit(const Vector &solution,Vector &result,double time) const
{
  if(flux==FluxType::ihme_hybrid) {apply_ihme_explicit(solution,result,time);return;}
  result.reinit(dof_handler.n_dofs());
  const auto &q=volume_quadrature;
  auto &rhs=explicit_rhs;
  for(auto &cell:rhs) for(auto &row:cell) std::fill(row.begin(),row.end(),0.0);
  State U;
  for (unsigned int j=0;j<n_cells();++j)
    {
      const auto &c=cell_data[j];
      for (unsigned int n=0;n<q.size();++n)
        {
          sample_basis(solution,j,volume_basis[n],U);
          const State F=physics.physical_flux(U);
          const State forcing=manufactured_forcing?
            manufactured_forcing(c.left+(c.right-c.left)*q.point(n)[0],time):
            State(nc,0.0);
          if (forcing.size()!=nc)
            throw std::runtime_error("Manufactured forcing size mismatch");
          for (unsigned int k=0;k<nc;++k)
            for (unsigned int a=0;a<p+1;++a)
              rhs[j][k][a]+=q.weight(n)*
                (F[k]*volume_basis[n].gradients[a]+
                 (c.right-c.left)*forcing[k]*volume_basis[n].values[a]);
        }
    }
  State left_flux,right_flux;
  if (periodic)
    {
      left_flux=physics.numerical_flux(
        sample(solution,n_cells()-1,1),sample(solution,0,0),
        flux,mach_floor,shock_guard);
      right_flux=left_flux;
    }
  else
    {
      left_flux=physics.numerical_flux(
        boundary.ghost(0,sample(solution,0,0),time),sample(solution,0,0),
        flux,mach_floor,shock_guard);
      right_flux=physics.numerical_flux(
        sample(solution,n_cells()-1,1),
        boundary.ghost(1,sample(solution,n_cells()-1,1),time),
        flux,mach_floor,shock_guard);
    }
  for (unsigned int k=0;k<nc;++k)
    for (unsigned int a=0;a<p+1;++a)
      {
        rhs[0][k][a]+=face_basis[0].values[a]*left_flux[k];
        const unsigned int last=n_cells()-1;
        rhs[last][k][a]-=face_basis[1].values[a]*right_flux[k];
      }
  for (unsigned int j=0;j+1<n_cells();++j)
    {
      const State F=physics.numerical_flux(sample(solution,j,1),
        sample(solution,j+1,0),flux,mach_floor,shock_guard);
      for (unsigned int k=0;k<nc;++k)
        for (unsigned int a=0;a<p+1;++a)
          {
            rhs[j][k][a]-=face_basis[1].values[a]*F[k];
            rhs[j+1][k][a]+=face_basis[0].values[a]*F[k];
          }
    }
  for (unsigned int j=0;j<n_cells();++j) add_mass_inverse(rhs[j],result,j);
}
void DGOperator::apply_chemistry(const Vector &solution,Vector &result,
                                bool jacobian_probe,int changed_cell) const
{
  result.reinit(dof_handler.n_dofs());
  const auto &q=volume_quadrature;
  State U;
  for (unsigned int j=0;j<n_cells();++j)
    {
      if (changed_cell>=0 && static_cast<int>(j)!=changed_cell) continue;
      const auto &c=cell_data[j];
      auto &rhs=chemistry_rhs;
      for(auto &row:rhs) std::fill(row.begin(),row.end(),0.0);
      for (unsigned int n=0;n<q.size();++n)
        {
          raw_sample_basis(solution,j,volume_basis[n],U);
          const State S=physics.chemistry(U,jacobian_probe);
          for (unsigned int k=3;k<nc;++k)
            for (unsigned int a=0;a<p+1;++a)
              rhs[k][a]+=q.weight(n)*(c.right-c.left)*S[k]*
                volume_basis[n].values[a];
        }
      add_mass_inverse(rhs,result,j);
    }
}
void DGOperator::enforce_positivity(Vector &solution) const
{
  for(unsigned int j=0;j<n_cells();++j)
    {
      const State average=mean(solution,j);
      const auto &cell=cell_data[j];
      positivity::Polynomial nodes(p+1,State(nc));
      for(unsigned int a=0;a<=p;++a)
        for(unsigned int k=0;k<nc;++k)
          nodes[a][k]=solution[cell.dofs[cell.local[k][a]]];
      auto stats=positivity::repair(nodes,average,physics,p,positivity_basis,
        [&](double xi) { return reference_basis(xi).values; },
        reference_nodes,mean_weights,correction);
      if(stats.species_cells || stats.density_cells || stats.thermodynamic_cells)
        {
          for(unsigned int a=0;a<=p;++a)
            for(unsigned int k=0;k<nc;++k)
              solution[cell.dofs[cell.local[k][a]]]=nodes[a][k];
          const State after=mean(solution,j);
          for(unsigned int k=0;k<nc;++k)
            stats.max_relative_mean_error=std::max(stats.max_relative_mean_error,
              std::abs(after[k]-average[k])/std::max(1.0,std::abs(average[k])));
        }
      positivity_stats.add(stats);
    }
}
double DGOperator::max_wave_speed(const Vector &solution) const
{
  double speed=0;
  const Quadrature<1> q=correction==positivity::Method::aswin?
    Quadrature<1>(QGaussLobatto<1>(std::max(2u,p+1))):
    Quadrature<1>(QGauss<1>(std::max(2u,p+2)));
  for (unsigned int j=0;j<n_cells();++j)
    for (unsigned int n=0;n<q.size();++n)
      {
        const auto v=physics.primitive(sample(solution,j,q.point(n)[0]));
        speed=std::max(speed,std::abs(v.u)+v.c);
      }
  return speed;
}
} // namespace reactive
