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
  const auto &q=volume_quadrature;
  auto &rhs=diffusion_rhs;
  // Scratch storage persists between residual and directional-Jacobian calls.
  for(auto &cell:rhs) for(auto &row:cell) std::fill(row.begin(),row.end(),0.0);
  State U,Ux;
  for (unsigned int j=0;j<n_cells();++j)
    {
      if (changed_cell>=0 && static_cast<int>(j)!=changed_cell)
        continue;
      for (unsigned int n=0;n<q.size();++n)
        {
          sample_basis(solution,j,volume_basis[n],U);
          sample_basis(solution,j,volume_basis[n],Ux,true);
          const auto point=transport->evaluate(U,Ux,jacobian_probe);
          for (unsigned int k=0;k<nc;++k)
            for (unsigned int a=0;a<p+1;++a)
              rhs[j][k][a]-=q.weight(n)*point.G[k]*volume_basis[n].gradients[a];
        }
    }
  const auto add_face=[&](unsigned int L,unsigned int R)
    {
      const auto left=transport->evaluate(sample(solution,L,1),
                                          sample_gradient(solution,L,1),
                                          jacobian_probe);
      const auto right=transport->evaluate(sample(solution,R,0),
                                           sample_gradient(solution,R,0),
                                           jacobian_probe);
      const unsigned int nz=left.Z.size();
      State jump(nz),flux(nc),adj_left(nc,0.0),adj_right(nc,0.0);
      for (unsigned int l=0;l<nz;++l) jump[l]=left.Z[l]-right.Z[l];
      const double hL=cell_data[L].right-cell_data[L].left;
      const double hR=cell_data[R].right-cell_data[R].left;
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
            rhs[L][k][a]+=
              face_basis[1].values[a]*flux[k]+
              face_basis[1].gradients[a]/hL*adj_left[k];
            rhs[R][k][a]+=
              -face_basis[0].values[a]*flux[k]+
              face_basis[0].gradients[a]/hR*adj_right[k];
          }
    };
  for (unsigned int f=0;f+1<n_cells();++f)
    if (changed_cell<0 || static_cast<int>(f)==changed_cell ||
        static_cast<int>(f+1)==changed_cell)
      add_face(f,f+1);
  if (periodic)
    {
      if (changed_cell<0 || changed_cell==0 ||
          changed_cell==static_cast<int>(n_cells()-1))
        add_face(n_cells()-1,0);
    }
  else if (transport_boundary==TransportBoundary::inlet_outlet &&
           (changed_cell<0 || changed_cell==0))
    {
      // Inlet primitives are prescribed weakly; outlet transport flux is zero.
      const unsigned int j=0;
      const auto inside=transport->evaluate(sample(solution,j,0),
                                            sample_gradient(solution,j,0),
                                            jacobian_probe);
      const State zero(nc,0.0);
      const auto prescribed=transport->evaluate(boundary.reference(0),zero);
      const double h=cell_data[j].right-cell_data[j].left;
      const double factor=(p+1.0)*(p+1.0)/h*
        (viscous==ViscousMethod::sipg?sipg_penalty:br2_eta);
      State face=inside.G,adj(nc,0.0);
      for (unsigned int k=0;k<nc;++k)
        for (unsigned int l=0;l<inside.Z.size();++l)
          {
            const double jump=inside.Z[l]-prescribed.Z[l];
            face[k]+=factor*inside.B[k][l]*jump;
            adj[k]-=inside.B[k][l]*jump;
          }
      for (unsigned int k=0;k<nc;++k)
        for (unsigned int a=0;a<p+1;++a)
          {
            rhs[j][k][a]-=face_basis[0].values[a]*face[k];
            rhs[j][k][a]+=face_basis[0].gradients[a]/h*adj[k];
          }
    }
  for (unsigned int cell=0;cell<n_cells();++cell)
    if (changed_cell<0 ||
        std::abs(static_cast<int>(cell)-changed_cell)<=1 ||
        (periodic && ((changed_cell==0 && cell==n_cells()-1) ||
                      (changed_cell==static_cast<int>(n_cells()-1) && cell==0))))
      add_mass_inverse(rhs[cell],result,cell);
}

void DGOperator::apply_implicit(const Vector &solution,Vector &result,
                                bool jacobian_probe,int changed_cell) const
{
  apply_chemistry(solution,result,jacobian_probe,changed_cell);
  if (has_diffusion())
    {
      apply_diffusion(solution,diffusion_scratch,jacobian_probe,changed_cell);
      result+=diffusion_scratch;
    }
}
} // namespace reactive
