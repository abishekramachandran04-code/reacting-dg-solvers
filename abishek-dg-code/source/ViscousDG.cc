#include "DGOperator.h"
#include <algorithm>
#include <stdexcept>

namespace reactive
{
using namespace dealii;

void DGOperator::apply_diffusion(const Vector &solution,Vector &result,
                                 bool jacobian_probe,int changed_cell) const
{
  result.reinit(n_dofs());
  if (!has_diffusion()) return;
  struct ProbeReset {bool &flag;bool previous;~ProbeReset(){flag=previous;}} probe_reset{ihme_probe,ihme_probe};
  ihme_probe=jacobian_probe;
  exchange_halos(solution);
  parallel::collective([&] {
  const auto &q=fluid_quadrature;
  auto &rhs=diffusion_rhs;
  // Scratch storage persists between residual and directional-Jacobian calls.
  for(auto &cell:rhs) for(auto &row:cell) std::fill(row.begin(),row.end(),0.0);
  State U,Ux;
  for (unsigned int j=0;j<n_cells();++j)
    {
      if (changed_cell>=0 && static_cast<int>(first_cell+j)!=changed_cell)
        continue;
      for (unsigned int n=0;n<q.size();++n)
        {
          sample_basis(solution,j,fluid_basis[n],U);
          sample_basis(solution,j,fluid_basis[n],Ux,true);
          const auto point=transport->evaluate(U,Ux,jacobian_probe);
          for (unsigned int k=0;k<nc;++k)
            for (unsigned int a=0;a<p+1;++a)
              rhs[j][k][a]-=q.weight(n)*point.G[k]*fluid_basis[n].gradients[a];
        }
    }
  const auto add_face=[&](unsigned int L,unsigned int R)
    {
      // n_cells() marks a remote cell; only owned residuals are accumulated.
      const auto left=transport->evaluate(L<n_cells()?sample(solution,L,1):
        neighbor_sample(solution,0,0,1),L<n_cells()?sample_gradient(solution,L,1):
        neighbor_sample(solution,0,0,1,0,true),jacobian_probe);
      const auto right=transport->evaluate(R<n_cells()?sample(solution,R,0):
        neighbor_sample(solution,n_cells()-1,1,0),R<n_cells()?sample_gradient(solution,R,0):
        neighbor_sample(solution,n_cells()-1,1,0,0,true),jacobian_probe);
      const unsigned int nz=left.Z.size();
      State jump(nz),flux(nc),adj_left(nc,0.0),adj_right(nc,0.0);
      for (unsigned int l=0;l<nz;++l) jump[l]=left.Z[l]-right.Z[l];
      const double hL=L<n_cells()?x_right(L)-x_left(L):neighbor_h(0,0);
      const double hR=R<n_cells()?x_right(R)-x_left(R):neighbor_h(n_cells()-1,1);
      const double degree_factor=(p+1.0)*(p+1.0);
      for (unsigned int k=0;k<nc;++k)
        {
          flux[k]=0.5*(left.G[k]+right.G[k]);
          for (unsigned int l=0;l<nz;++l)
            {
              adj_left[k]+=0.5*left.B[k][l]*jump[l];
              adj_right[k]+=0.5*right.B[k][l]*jump[l];
              if (viscous==ViscousMethod::sipg)
                flux[k]-=0.5*sipg_penalty*degree_factor*
                  (left.B[k][l]/hL+right.B[k][l]/hR)*jump[l];
              else
                flux[k]-=0.25*br2_eta*degree_factor*
                  (left.B[k][l]/hL+right.B[k][l]/hR)*jump[l];
            }
        }
      for (unsigned int k=0;k<nc;++k)
        for (unsigned int a=0;a<p+1;++a)
          {
            if(L<n_cells()) rhs[L][k][a]+=
                face_basis[1].values[a]*flux[k]+
                face_basis[1].gradients[a]/hL*adj_left[k];
            if(R<n_cells()) rhs[R][k][a]+=
                -face_basis[0].values[a]*flux[k]+
                face_basis[0].gradients[a]/hR*adj_right[k];
          }
    };
  for (unsigned int f=0;f+1<n_cells();++f)
    if (changed_cell<0 || static_cast<int>(first_cell+f)==changed_cell ||
        static_cast<int>(first_cell+f+1)==changed_cell)
      add_face(f,f+1);
  if (periodic && parallel::size()==1)
    {
      if (changed_cell<0 || changed_cell==0 ||
          changed_cell==static_cast<int>(n_cells()-1))
        add_face(n_cells()-1,0);
    }
  if(parallel::size()>1)
    {
      const unsigned int before=first_cell==0?global_cells-1:first_cell-1;
      const unsigned int after=first_cell+n_cells()==global_cells?0:first_cell+n_cells();
      if(has_neighbor(0,0) && (changed_cell<0 || changed_cell==static_cast<int>(first_cell) ||
                            changed_cell==static_cast<int>(before)))
        add_face(n_cells(),0);
      if(has_neighbor(n_cells()-1,1) &&
         (changed_cell<0 || changed_cell==static_cast<int>(first_cell+n_cells()-1) ||
          changed_cell==static_cast<int>(after)))
        add_face(n_cells()-1,n_cells());
    }
  if (transport_boundary==TransportBoundary::extrapolate)
    for (unsigned int side=0;side<2;++side)
      {
        if (!owns_boundary(side)) continue;
        const unsigned int j=side==0?0:n_cells()-1;
        if (changed_cell>=0 && static_cast<int>(first_cell+j)!=changed_cell) continue;
        const auto trace=transport->evaluate(sample(solution,j,side),
          sample_gradient(solution,j,side),jacobian_probe);
        for (unsigned int k=0;k<nc;++k)
          for (unsigned int a=0;a<=p;++a)
            rhs[j][k][a]+=(side==0?-1.0:1.0)*face_basis[side].values[a]*trace.G[k];
      }
  if (transport_boundary==TransportBoundary::inlet_outlet ||
      transport_boundary==TransportBoundary::prescribed)
   for(unsigned int side=0;side<(transport_boundary==TransportBoundary::prescribed?2u:1u);++side)
    {
      if(!owns_boundary(side)) continue;
      const unsigned int j=side==0?0:n_cells()-1;
      if(changed_cell>=0 && changed_cell!=static_cast<int>(first_cell+j)) continue;
      // Existing inlet_outlet behavior is unchanged. The reference-suite
      // prescribed mode applies the same weak Dirichlet form to both ends.
      const double normal=side==0?-1.0:1.0;
      const auto inside=transport->evaluate(sample(solution,j,side),
                                            sample_gradient(solution,j,side),
                                            jacobian_probe);
      const State zero(nc,0.0);
      const auto prescribed=transport->evaluate(boundary.reference(side),zero);
      const double h=cell_data[j].right-cell_data[j].left;
      const double factor=(p+1.0)*(p+1.0)/h*
        (viscous==ViscousMethod::sipg?sipg_penalty:br2_eta);
      State face=inside.G,adj(nc,0.0);
      for (unsigned int k=0;k<nc;++k)
        for (unsigned int l=0;l<inside.Z.size();++l)
          {
            const double jump=inside.Z[l]-prescribed.Z[l];
            face[k]-=normal*factor*inside.B[k][l]*jump;
            adj[k]+=normal*inside.B[k][l]*jump;
          }
      for (unsigned int k=0;k<nc;++k)
        for (unsigned int a=0;a<p+1;++a)
          {
            rhs[j][k][a]+=normal*face_basis[side].values[a]*face[k];
            rhs[j][k][a]+=face_basis[side].gradients[a]/h*adj[k];
          }
    }
  for (unsigned int cell=0;cell<n_cells();++cell)
    if (changed_cell<0 ||
        std::abs(static_cast<int>(first_cell+cell)-changed_cell)<=1 ||
        (periodic && ((changed_cell==0 && first_cell+cell==global_cells-1) ||
                      (changed_cell==static_cast<int>(global_cells-1) && first_cell+cell==0))))
      add_mass_inverse(rhs[cell],result,cell);
  });
}

void DGOperator::apply_implicit(const Vector &solution,Vector &result,
                                bool jacobian_probe,int changed_cell) const
{
  if(!physics.has_chemistry()) {
    apply_diffusion(solution,result,jacobian_probe,changed_cell);return;
  }
  apply_chemistry(solution,result,jacobian_probe,changed_cell);
  if (has_diffusion())
    {
      apply_diffusion(solution,diffusion_scratch,jacobian_probe,changed_cell);
      result+=diffusion_scratch;
    }
}
} // namespace reactive
