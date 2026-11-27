#include "DGOperator.h"
#include "ChemistryStage.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace reactive
{
using namespace dealii;

void DGOperator::initialize_chemistry_projection()
{
  const unsigned int nb=p+1,nq=chemistry_basis.size();
  chemistry_shapes.clear();
  for(const auto &basis:chemistry_basis) chemistry_shapes.push_back(basis.values);
  chemistry_stage_registers.reset();chemistry_estimate_workspace.reset();
  for(auto &cell:cell_data)
    {
      cell.chemistry_projection.reinit(nb,nq);
      for(unsigned int a=0;a<nb;++a)
        for(unsigned int q=0;q<nq;++q)
          for(unsigned int b=0;b<nb;++b)
            cell.chemistry_projection(a,q)+=(cell.right-cell.left)*
              cell.inverse_mass(a,b)*chemistry_quadrature.weight(q)*chemistry_basis[q].values[b];
    }
  // A checked coordinate transform, shared by Newton, BDF and estimators.
  chemistry_collocated=nq==nb;
  if(chemistry_collocated)
    for(const auto &cell:cell_data)
      for(unsigned q=0;q<nq;++q)for(unsigned r=0;r<nq;++r) {
        double entry=0;
        for(unsigned a=0;a<nb;++a)entry+=chemistry_shapes[q][a]*cell.chemistry_projection(a,r);
        chemistry_collocated=chemistry_collocated && std::abs(entry-(q==r?1:0))<2e-11;
      }
}
void DGOperator::initialize_diffusion_bound()
{
  const unsigned int nb=p+1;
  if(!has_diffusion()) return;
  FullMatrix<double> volume(nb,nb),self[2],neighbor[2],physical[2];
  for(unsigned int a=0;a<nb;++a)
    for(unsigned int b=0;b<nb;++b)
      for(unsigned int q=0;q<fluid_basis.size();++q)
        volume(a,b)-=fluid_quadrature.weight(q)*fluid_basis[q].gradients[a]*fluid_basis[q].gradients[b];
  const double penalty=nb*nb*(viscous==ViscousMethod::sipg?sipg_penalty:0.5*br2_eta);
  for(unsigned int side=0;side<2;++side)
    {
      self[side].reinit(nb,nb); neighbor[side].reinit(nb,nb); physical[side].reinit(nb,nb);
      const double normal=side==0?-1:1;
      const auto &face=face_basis[side],&other=face_basis[1-side];
      for(unsigned int a=0;a<nb;++a)
        for(unsigned int b=0;b<nb;++b)
          {
            self[side](a,b)=0.5*normal*(face.values[a]*face.gradients[b]+face.gradients[a]*face.values[b])-
              penalty*face.values[a]*face.values[b];
            neighbor[side](a,b)=0.5*normal*(face.values[a]*other.gradients[b]-face.gradients[a]*other.values[b])+
              penalty*face.values[a]*other.values[b];
            if(transport_boundary==TransportBoundary::prescribed ||
               (transport_boundary==TransportBoundary::inlet_outlet && side==0))
              physical[side](a,b)=normal*(face.values[a]*face.gradients[b]+face.gradients[a]*face.values[b])-
                nb*nb*(viscous==ViscousMethod::sipg?sipg_penalty:br2_eta)*face.values[a]*face.values[b];
            else if(transport_boundary!=TransportBoundary::zero_flux &&
                    transport_boundary!=TransportBoundary::inlet_outlet)
              physical[side](a,b)=normal*face.values[a]*face.gradients[b]; // extrapolated flux
          }
    }
  FullMatrix<double> inverse=cell_data.front().inverse_mass;
  inverse*=cell_data.front().right-cell_data.front().left;
  const auto bound=[&](const FullMatrix<double> &left,const FullMatrix<double> &right,
                        bool use_left,bool use_right) {
    FullMatrix<double> diagonal=volume,A(nb,nb),L(nb,nb),R(nb,nb);
    diagonal.add(1,left); diagonal.add(1,right);
    inverse.mmult(A,diagonal);
    if(use_left) inverse.mmult(L,neighbor[0]);
    if(use_right) inverse.mmult(R,neighbor[1]);
    for(unsigned int a=0;a<nb;++a)
      {
        double row=0;
        for(unsigned int b=0;b<nb;++b) row+=std::abs(A(a,b))+std::abs(L(a,b))+std::abs(R(a,b));
        diffusion_reference_bound=std::max(diffusion_reference_bound,row);
      }
  };
  bound(self[0],self[1],true,true);
  if(!periodic) { bound(physical[0],self[1],false,true); bound(self[0],physical[1],true,false); }
}

double DGOperator::explicit_diffusion_timestep(const Vector &solution,double safety) const
{
  if(!(safety>0 && safety<=1)) throw std::runtime_error("diffusion_cfl must be in (0,1]");
  if(!has_diffusion()) return std::numeric_limits<double>::infinity();
  double diffusivity=0;
  const auto evaluate=[&] {
    State U;
    for(unsigned int j=0;j<n_cells();++j)
      {
        for(const auto &basis:fluid_basis)
          { sample_basis(solution,j,basis,U); diffusivity=std::max(diffusivity,transport->max_diffusivity(U)); }
        for(const auto &basis:face_basis)
          { sample_basis(solution,j,basis,U); diffusivity=std::max(diffusivity,transport->max_diffusivity(U)); }
      }
  };
#ifdef REACTIVE_WITH_MPI
  parallel::collective(evaluate);
  diffusivity=parallel::maximum(diffusivity);
  const double reference=parallel::maximum(diffusion_reference_bound);
#else
  evaluate();
  const double reference=diffusion_reference_bound;
#endif
  if(!(diffusivity>0) || !(reference>0)) return std::numeric_limits<double>::infinity();
  return safety*min_h()*min_h()/(reference*diffusivity);
}

void DGOperator::solve_chemistry_stage(const Vector &known,Vector &stage,double alpha,
                                      const Vector *initial_guess) const
{
  const auto started=std::chrono::steady_clock::now();
  unsigned int max_iterations=0;
  const auto solve=[&] {
    stage=known;
    if(alpha==0 || !physics.has_chemistry()) return;
    if(!chemistry_stage_registers)
      chemistry_stage_registers=std::make_shared<ChemistryStageRegisters>(nc,p+1,chemistry_shapes.size(),chemistry_collocated);
    auto &r=*chemistry_stage_registers;
    auto &nodes=r.nodes;const auto &basis=chemistry_shapes;
    std::fill(r.cached.begin(),r.cached.end(),false);
    for(unsigned int j=0;j<n_cells();++j)
      {
        const auto &cell=cell_data[j];
        for(unsigned int a=0;a<=p;++a)
          for(unsigned int k=0;k<nc;++k) nodes[a][k]=known[cell.dofs[cell.local[k][a]]];
        unsigned int evaluations=0;
        unsigned iterations=0;
        if(initial_guess)for(unsigned a=0;a<=p;++a)for(unsigned k=0;k<nc;++k)
          r.guess_nodes[a][k]=(*initial_guess)[cell.dofs[cell.local[k][a]]];
        if(chemistry_collocated) {
          for(unsigned q=0;q<basis.size();++q) {
            auto &point=r.point;
            std::fill(point.begin(),point.end(),0.0);
            std::fill(r.point_guess[0].begin(),r.point_guess[0].end(),0.0);
            for(unsigned a=0;a<=p;++a)for(unsigned k=0;k<nc;++k) {
              point[k]+=basis[q][a]*nodes[a][k];
              if(initial_guess)r.point_guess[0][k]+=basis[q][a]*r.guess_nodes[a][k];
            }
            // Exact equality only; no tolerance-based state/Jacobian reuse.
            const bool hit=r.cached[q] && point==r.cached_known[q] &&
              (!initial_guess || r.point_guess[0]==r.cached_guess[q]);
            if(hit) r.single[0]=r.cached_answer[q];
            else {
              r.single[0]=point;
              const unsigned used=r.solver.solve(physics,r.single,r.identity_basis,r.identity,alpha,evaluations,
                initial_guess?&r.point_guess:nullptr);
              iterations=std::max(iterations,used);implicit_stats.chemistry_linear_solves+=used;
              r.cached[q]=true;r.cached_known[q]=point;r.cached_answer[q]=r.single[0];
              if(initial_guess)r.cached_guess[q]=r.point_guess[0];
            }
            for(unsigned k=3;k<nc;++k)r.changes[q][k]=r.single[0][k]-point[k];
          }
          for(unsigned a=0;a<=p;++a)for(unsigned k=3;k<nc;++k)for(unsigned q=0;q<basis.size();++q)
            nodes[a][k]+=cell.chemistry_projection(a,q)*r.changes[q][k];
        }else {
          iterations=r.solver.solve(physics,nodes,basis,cell.chemistry_projection,alpha,evaluations,
            initial_guess?&r.guess_nodes:nullptr);
          implicit_stats.chemistry_linear_solves+=iterations;
        }
        max_iterations=std::max(max_iterations,iterations);
        ++implicit_stats.chemistry_cells;
        implicit_stats.residual_evaluations+=evaluations;
        for(unsigned int a=0;a<=p;++a)
          for(unsigned int k=3;k<nc;++k) stage[cell.dofs[cell.local[k][a]]]=nodes[a][k];
      }
  };
#ifdef REACTIVE_WITH_MPI
  parallel::collective(solve);
  max_iterations=static_cast<unsigned int>(parallel::maximum(max_iterations));
#else
  solve();
#endif
  // Sum of the maximum cell iteration count over the implicit stages.
  implicit_stats.newton_iterations+=max_iterations;
  implicit_stats.solve_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
}
}
