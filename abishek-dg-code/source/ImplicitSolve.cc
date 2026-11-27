#include "DGOperator.h"
#include <deal.II/lac/solver_gmres.h>
#include <deal.II/lac/vector_memory.templates.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <stdexcept>

namespace reactive
{
using namespace dealii;
namespace
{
using Clock=std::chrono::steady_clock;
double seconds(Clock::time_point start)
{ return std::chrono::duration<double>(Clock::now()-start).count(); }

// Same vmult interface as step-67's IMEXStageJacobian and preconditioner.
// Distributed vectors reduce Krylov inner products over owned entries.
struct VectorAction
{
  std::function<void(ParallelVector &,const ParallelVector &)> action;
  void vmult(ParallelVector &destination,const ParallelVector &source) const
  { action(destination,source); }
};
}

void DGOperator::update_implicit_preconditioner(const Vector &state,double alpha,bool include_chemistry) const
{
  const auto started=Clock::now();
  parallel::collective([&] {
  implicit_stats={};
  implicit_registers.reinit(n_dofs(),nc*(p+1));
  for(unsigned int i=0;i<n_dofs();++i)
    implicit_registers.scale[i]=std::max(1.0,std::abs(state[i]));
  implicit_blocks.resize(n_cells());
  preconditioner_alpha=-1;
  const unsigned int nb=p+1,ns=nc-2;
  // Geometry and the scalar BR2/SIPG lifting do not depend on a stage's
  // thermodynamic state or dt. Construct their mass-inverted blocks once.
  if(implicit_mass_stiffness.size()!=n_cells()) {
    implicit_mass_stiffness.resize(n_cells());
    for(unsigned cell=0;cell<n_cells();++cell) {
      auto &inverse=implicit_mass_stiffness[cell];inverse.reinit(nb,nb);
      if(!has_diffusion())continue;
      FullMatrix<double> stiffness(nb,nb);
      const double h=cell_data[cell].right-cell_data[cell].left;
      for(unsigned a=0;a<nb;++a)for(unsigned b=0;b<nb;++b)for(unsigned q=0;q<fluid_basis.size();++q)
        stiffness(a,b)+=fluid_quadrature.weight(q)/h*fluid_basis[q].gradients[a]*fluid_basis[q].gradients[b];
      for(unsigned side=0;side<2;++side) {
        const bool internal=has_neighbor(cell,side);
        const bool inlet=owns_boundary(0) && cell==0 && side==0 && transport_boundary==TransportBoundary::inlet_outlet;
        if(!internal && !inlet)continue;
        const double normal=side==0?-1:1,consistency=inlet?1:.5;
        const double penalty=nb*nb/h*(viscous==ViscousMethod::sipg?sipg_penalty:(inlet?br2_eta:.5*br2_eta));
        const auto &basis=face_basis[side];
        for(unsigned a=0;a<nb;++a)for(unsigned b=0;b<nb;++b)
          stiffness(a,b)+=penalty*basis.values[a]*basis.values[b]-
            consistency*normal/h*(basis.gradients[a]*basis.values[b]+basis.values[a]*basis.gradients[b]);
      }
      cell_data[cell].inverse_mass.mmult(inverse,stiffness);
    }
  }
  FullMatrix<double> reaction(nc,nc),diffusivity(nc,nc);
  State energy(ns),species_R(ns),dY(ns),dZ(ns+1),scales(nc);
  for(unsigned k=0;k<ns;++k)species_R[k]=physics.species_gas_constant(k);
  for(unsigned int cell=0;cell<n_cells();++cell)
    {
      const State U=mean(state,cell);
      const auto primitive=physics.primitive(U);
      reaction=0;diffusivity=0;
      // Full species/temperature coupling, unlike step-67's independent
      // fluid-component blocks. Only point-local chemistry is differentiated.
      if(include_chemistry && physics.has_chemistry())
      {
      const State source=physics.chemistry(U,true);
      bool analytic_species=false;
      try {
        const auto J=physics.chemistry_jacobian(U);
        for(unsigned k=3;k<nc;++k)for(unsigned l=3;l<nc;++l)reaction(k,l)=J[(k-3)*(nc-3)+l-3];
        analytic_species=true;
      }catch(const std::exception &) {}
      for(unsigned int column=0;column<nc;++column)
        {
          if(column>=3 && analytic_species)continue;
          double epsilon=implicit_settings.jacobian_difference_scale*
            std::max(1.0,std::abs(U[column]));
          State perturbed=U,value;
          bool evaluated=false;
          for(unsigned int attempt=0;attempt<12 && !evaluated;++attempt)
            {
              for(const double sign:{1.0,-1.0})
                {
                  perturbed[column]=U[column]+sign*epsilon;
                  try
                    {
                      value=physics.chemistry(perturbed,true);
                      epsilon*=sign; evaluated=true; break;
                    }
                  catch(const std::exception &) {}
                }
              if(!evaluated) epsilon*=0.25;
            }
          if(!evaluated) throw std::runtime_error("Cannot form cell chemistry preconditioner");
          for(unsigned int row=3;row<nc;++row)
            reaction(row,column)=(value[row]-source[row])/epsilon;
        }
      }
      if(has_diffusion())
        {
          const auto point=transport->evaluate(U,State(nc,0.0));
          // Exact chain rule C=B*d(u,T,X_independent)/dU at frozen cell mean.
          // NASA formation energies are included in dT/dU.
          const double e=U[2]/primitive.rho-0.5*primitive.u*primitive.u;
          for(unsigned k=0;k<ns;++k)energy[k]=physics.species_internal_energy(k,primitive.T);
          for(unsigned int column=0;column<nc;++column)
            {
              const double drho=column==0?1:0;
              const double dm=column==1?1:0,dE=column==2?1:0;
              std::fill(dY.begin(),dY.end(),0.0);std::fill(dZ.begin(),dZ.end(),0.0);
              for(unsigned int k=0;k<ns-1;++k)
                {
                  dY[k]=((column==3+k?1:0)-primitive.Y[k]*drho)/primitive.rho;
                  dY.back()-=dY[k];
                }
              double de=(dE-primitive.u*dm-(e-0.5*primitive.u*primitive.u)*drho)/
                primitive.rho,dR=0;
              for(unsigned int k=0;k<ns;++k)
                {
                  de-=energy[k]*dY[k];
                  dR+=species_R[k]*dY[k];
                }
              dZ[0]=(dm-primitive.u*drho)/primitive.rho;
              dZ[1]=de/primitive.cv;
              for(unsigned int k=0;k<ns-1;++k)
                dZ[2+k]=(species_R[k]*dY[k]-point.Z[2+k]*dR)/
                  primitive.R;
              for(unsigned int row=0;row<nc;++row)
                for(unsigned int l=0;l<dZ.size();++l)
                  diffusivity(row,column)+=point.B[row][l]*dZ[l];
            }
        }
      const auto &mass_inverted_stiffness=implicit_mass_stiffness[cell];
      auto &block=implicit_blocks[cell];
      block.reinit(nc*nb,nc*nb);
      for(unsigned int k=0;k<nc;++k) scales[k]=std::max(1.0,std::abs(U[k]));
      for(unsigned int k=0;k<nc;++k)
        for(unsigned int l=0;l<nc;++l)
          for(unsigned int a=0;a<nb;++a)
            for(unsigned int b=0;b<nb;++b)
              block(k*nb+a,l*nb+b)=scales[l]/scales[k]*
                ((k==l && a==b?1.0:0.0)+
                 alpha*diffusivity(k,l)*mass_inverted_stiffness(a,b)-
                 (a==b?alpha*reaction(k,l):0.0));
      block.gauss_jordan();
      // Store the physical inverse; each Newton solve chooses its own scaling.
      for(unsigned int k=0;k<nc;++k)
        for(unsigned int l=0;l<nc;++l)
          for(unsigned int a=0;a<nb;++a)
            for(unsigned int b=0;b<nb;++b)
              {
                double &entry=block(k*nb+a,l*nb+b);
                entry*=scales[k]/scales[l];
                if(!std::isfinite(entry))
                  throw std::runtime_error("Nonfinite cell preconditioner inverse");
              }
    }
  preconditioner_alpha=alpha;
  preconditioner_chemistry=include_chemistry;
  });
  implicit_stats.preconditioner_builds=1;
  implicit_stats.preconditioner_seconds=seconds(started);
}

void DGOperator::apply_implicit_preconditioner(Vector &destination,const Vector &source) const
{
  if(preconditioner_alpha<0 || implicit_blocks.size()!=n_cells() || source.size()!=n_dofs())
    throw std::runtime_error("Implicit preconditioner has not been initialized for this vector");
  auto &r=implicit_registers;
  destination.reinit(n_dofs(),true); // every owned entry is overwritten below
  for(unsigned int cell=0;cell<n_cells();++cell)
    {
      const auto &data=cell_data[cell];
      for(unsigned int k=0;k<nc;++k)
        for(unsigned int a=0;a<=p;++a)
          {
            const auto id=data.dofs[data.local[k][a]];
            r.local_source[k*(p+1)+a]=r.scale[id]*source[id];
          }
      implicit_blocks[cell].vmult(r.local_destination,r.local_source);
      for(unsigned int k=0;k<nc;++k)
        for(unsigned int a=0;a<=p;++a)
          {
            const auto id=data.dofs[data.local[k][a]];
            destination[id]=r.local_destination[k*(p+1)+a]/r.scale[id];
          }
    }
  ++implicit_stats.preconditioner_applications;
}

void DGOperator::solve_implicit_stage(const Vector &known,Vector &stage,double alpha,
                                     bool reuse_preconditioner,bool include_chemistry,
                                     const Vector *initial_guess) const
{
  stage=known;
  if(alpha==0) return;
  if(!has_diffusion() && (!include_chemistry || !physics.has_chemistry())) return;
  if(!reuse_preconditioner) update_implicit_preconditioner(known,alpha,include_chemistry);
  if(preconditioner_alpha!=alpha || preconditioner_chemistry!=include_chemistry || implicit_blocks.size()!=n_cells())
    throw std::runtime_error("Implicit preconditioner does not match ARK diagonal");
  const auto started=Clock::now();
  auto &r=implicit_registers;
  for(unsigned int i=0;i<n_dofs();++i) r.scale[i]=std::max(1.0,std::abs(known[i]));
  const auto residual=[&](const Vector &state,Vector &value,Vector &source)
    {
      ++implicit_stats.residual_evaluations;
      if(include_chemistry) apply_implicit(state,source,true);
      else apply_diffusion(state,source,true);
      parallel::collective([&] {
      for(unsigned int i=0;i<n_dofs();++i)
        {
          value[i]=(state[i]-known[i]-alpha*source[i])/r.scale[i];
          if(!std::isfinite(value[i])) throw std::runtime_error("Nonfinite implicit residual");
        }
      });
    };
  residual(stage,r.residual,r.source);
  double residual_norm=r.residual.linfty_norm();
  // Try the previous-stage source predictor, but retain the known-state
  // residual as a safe fallback. Do not clip a Newton predictor.
  if(initial_guess && initial_guess->size()==known.size())
    {
      try {
        residual(*initial_guess,r.trial_residual,r.trial_source);
        const double predicted_norm=r.trial_residual.linfty_norm();
        if(predicted_norm<residual_norm) {
          stage=*initial_guess; r.residual=r.trial_residual; r.source=r.trial_source;
          residual_norm=predicted_norm;
        }
      } catch(const std::exception &) {}
    }
  // Preserve the previous, tighter chemistry-only solve tolerance.
  const double target=has_diffusion()?
    implicit_settings.newton_absolute_tolerance+
      implicit_settings.newton_relative_tolerance*residual_norm:
    1e-13+1e-12*residual_norm;
  const unsigned int max_iterations=has_diffusion()?implicit_settings.newton_max_iterations:24;
  for(unsigned int iteration=0;iteration<max_iterations &&
      residual_norm>target;++iteration)
    {
      ++implicit_stats.newton_iterations;
      // This base state does not change during its Krylov solve. Its scaled
      // maximum needs one reduction per Newton iteration, not per J*v.
      double state_scale=1;
      for(unsigned i=0;i<n_dofs();++i)state_scale=std::max(state_scale,std::abs(stage[i]/r.scale[i]));
      state_scale=parallel::maximum(state_scale);
      const VectorAction jacobian{[&](Vector &destination,const Vector &direction)
        {
          ++implicit_stats.jacobian_products;
          const double amplitude=direction.linfty_norm();
          destination.reinit(n_dofs());
          if(amplitude==0) return;
          for(unsigned int i=0;i<n_dofs();++i)
            {
              r.physical_direction[i]=r.scale[i]*direction[i];
            }
          double epsilon=implicit_settings.jacobian_difference_scale*state_scale/amplitude;
          bool evaluated=false;
          // Switch sign or shrink at thermodynamic endpoints; do not clip
          // the vector direction or alter the accepted physical solution.
          for(unsigned int attempt=0;attempt<12 && !evaluated;++attempt)
            {
              for(const double sign:{1.0,-1.0})
                {
                  r.jacobian_state=stage;
                  r.jacobian_state.add(sign*epsilon,r.physical_direction);
                  try
                    {
                      ++implicit_stats.residual_evaluations;
                      if(include_chemistry) apply_implicit(r.jacobian_state,r.jacobian_source,true);
                      else apply_diffusion(r.jacobian_state,r.jacobian_source,true);
                      bool finite=true;
                      for(unsigned int i=0;i<n_dofs();++i)
                        finite=finite && std::isfinite(r.jacobian_source[i]);
                      if(!parallel::all(finite)) throw std::runtime_error("Nonfinite Jacobian probe");
                      epsilon*=sign; evaluated=true; break;
                    }
                  catch(const std::exception &) {}
                }
              if(!evaluated) epsilon*=0.25;
            }
          if(!evaluated) throw std::runtime_error("Cannot evaluate implicit Jacobian direction");
          for(unsigned int i=0;i<n_dofs();++i)
            destination[i]=direction[i]-alpha/epsilon*
              (r.jacobian_source[i]-r.source[i])/r.scale[i];
        }};
      const VectorAction preconditioner{[&](Vector &destination,const Vector &source)
        { apply_implicit_preconditioner(destination,source); }};
      SolverControl control(implicit_settings.gmres_max_iterations,
        std::max(implicit_settings.gmres_absolute_tolerance,
                 implicit_settings.gmres_relative_tolerance*r.residual.l2_norm()));
      SolverGMRES<Vector> solver(control,
        SolverGMRES<Vector>::AdditionalData(implicit_settings.gmres_restart,true));
      r.trial_residual=r.residual; r.trial_residual*=-1;
      r.newton_update=0;
      solver.solve(jacobian,r.newton_update,r.trial_residual,preconditioner);
      implicit_stats.gmres_iterations+=control.last_step();
      const double old_norm=residual_norm;
      bool accepted=false;
      for(double damping=1.0;damping>=1.0/4096;damping*=0.5)
        {
          r.trial=stage;
          for(unsigned int i=0;i<n_dofs();++i)
            r.trial[i]+=damping*r.scale[i]*r.newton_update[i];
          try
            {
              residual(r.trial,r.trial_residual,r.trial_source);
              const double trial_norm=r.trial_residual.linfty_norm();
              if(trial_norm<old_norm)
                {
                  stage=r.trial; r.residual=r.trial_residual; r.source=r.trial_source;
                  residual_norm=trial_norm;
                  accepted=true; break;
                }
            }
          catch(const std::exception &) {}
        }
      if(!accepted)
        throw std::runtime_error("Newton-GMRES line search failed at scaled residual "+
                                 std::to_string(old_norm));
    }
  implicit_stats.solve_seconds+=seconds(started);
  if(residual_norm>target)
    throw std::runtime_error("Newton-GMRES implicit stage did not converge");
}
} // namespace reactive
