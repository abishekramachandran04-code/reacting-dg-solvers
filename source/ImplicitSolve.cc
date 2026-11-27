#include "DGOperator.h"
#include <deal.II/lac/solver_gmres.h>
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
// The spatial residual remains the serial, cached FE operator.
struct VectorAction
{
  std::function<void(Vector<double> &,const Vector<double> &)> action;
  void vmult(Vector<double> &destination,const Vector<double> &source) const
  { action(destination,source); }
};
}

void DGOperator::update_implicit_preconditioner(const Vector &state,double alpha) const
{
  const auto started=Clock::now();
  implicit_stats={};
  implicit_registers.reinit(n_dofs(),nc*(p+1));
  for(unsigned int i=0;i<n_dofs();++i)
    implicit_registers.scale[i]=std::max(1.0,std::abs(state[i]));
  implicit_blocks.resize(n_cells());
  preconditioner_alpha=-1;
  const unsigned int nb=p+1,ns=nc-2;
  for(unsigned int cell=0;cell<n_cells();++cell)
    {
      const State U=mean(state,cell);
      const auto primitive=physics.primitive(U);
      const State source=physics.chemistry(U,true);
      FullMatrix<double> reaction(nc,nc),diffusivity(nc,nc);
      // Full species/temperature coupling, unlike step-67's independent
      // fluid-component blocks. Only point-local chemistry is differentiated.
      for(unsigned int column=0;column<nc;++column)
        {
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
      if(has_diffusion())
        {
          const auto point=transport->evaluate(U,State(nc,0.0));
          // Exact chain rule C=B*d(u,T,X_independent)/dU at frozen cell mean.
          // NASA formation energies are included in dT/dU.
          const double e=U[2]/primitive.rho-0.5*primitive.u*primitive.u;
          for(unsigned int column=0;column<nc;++column)
            {
              const double drho=column==0?1:0;
              const double dm=column==1?1:0,dE=column==2?1:0;
              State dY(ns,0.0),dZ(ns+1,0.0);
              for(unsigned int k=0;k<ns-1;++k)
                {
                  dY[k]=((column==3+k?1:0)-primitive.Y[k]*drho)/primitive.rho;
                  dY.back()-=dY[k];
                }
              double de=(dE-primitive.u*dm-(e-0.5*primitive.u*primitive.u)*drho)/
                primitive.rho,dR=0;
              for(unsigned int k=0;k<ns;++k)
                {
                  de-=physics.species_internal_energy(k,primitive.T)*dY[k];
                  dR+=physics.species_gas_constant(k)*dY[k];
                }
              dZ[0]=(dm-primitive.u*drho)/primitive.rho;
              dZ[1]=de/primitive.cv;
              for(unsigned int k=0;k<ns-1;++k)
                dZ[2+k]=(physics.species_gas_constant(k)*dY[k]-point.Z[2+k]*dR)/
                  primitive.R;
              for(unsigned int row=0;row<nc;++row)
                for(unsigned int l=0;l<dZ.size();++l)
                  diffusivity(row,column)+=point.B[row][l]*dZ[l];
            }
        }
      FullMatrix<double> stiffness(nb,nb),mass_inverted_stiffness(nb,nb);
      const double h=cell_data[cell].right-cell_data[cell].left;
      if(has_diffusion())
        {
          for(unsigned int a=0;a<nb;++a)
            for(unsigned int b=0;b<nb;++b)
              for(unsigned int q=0;q<volume_basis.size();++q)
                stiffness(a,b)+=volume_quadrature.weight(q)/h*
                  volume_basis[q].gradients[a]*volume_basis[q].gradients[b];
          for(unsigned int side=0;side<2;++side)
            {
              const bool internal=periodic || (side==0?cell>0:cell+1<n_cells());
              const bool inlet=!periodic && cell==0 && side==0 &&
                transport_boundary==TransportBoundary::inlet_outlet;
              if(!internal && !inlet) continue;
              const double normal=side==0?-1:1;
              const double consistency=inlet?1:0.5;
              const double penalty=nb*nb/h*(viscous==ViscousMethod::sipg?
                sipg_penalty:(inlet?br2_eta:0.5*br2_eta));
              const auto &basis=face_basis[side];
              for(unsigned int a=0;a<nb;++a)
                for(unsigned int b=0;b<nb;++b)
                  stiffness(a,b)+=penalty*basis.values[a]*basis.values[b]-
                    consistency*normal/h*(basis.gradients[a]*basis.values[b]+
                                          basis.values[a]*basis.gradients[b]);
            }
          cell_data[cell].inverse_mass.mmult(mass_inverted_stiffness,stiffness);
        }
      auto &block=implicit_blocks[cell];
      block.reinit(nc*nb,nc*nb);
      State scales(nc);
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
  implicit_stats.preconditioner_builds=1;
  implicit_stats.preconditioner_seconds=seconds(started);
}

void DGOperator::apply_implicit_preconditioner(Vector &destination,const Vector &source) const
{
  if(preconditioner_alpha<0 || implicit_blocks.size()!=n_cells() || source.size()!=n_dofs())
    throw std::runtime_error("Implicit preconditioner has not been initialized for this vector");
  auto &r=implicit_registers;
  destination.reinit(n_dofs());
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
                                     bool reuse_preconditioner) const
{
  stage=known;
  if(alpha==0) return;
  if(!reuse_preconditioner) update_implicit_preconditioner(known,alpha);
  if(preconditioner_alpha!=alpha || implicit_blocks.size()!=n_cells())
    throw std::runtime_error("Implicit preconditioner does not match ARK diagonal");
  const auto started=Clock::now();
  auto &r=implicit_registers;
  for(unsigned int i=0;i<n_dofs();++i) r.scale[i]=std::max(1.0,std::abs(known[i]));
  const auto residual=[&](const Vector &state,Vector &value,Vector &source)
    {
      ++implicit_stats.residual_evaluations;
      apply_implicit(state,source,true);
      for(unsigned int i=0;i<n_dofs();++i)
        {
          value[i]=(state[i]-known[i]-alpha*source[i])/r.scale[i];
          if(!std::isfinite(value[i])) throw std::runtime_error("Nonfinite implicit residual");
        }
    };
  residual(stage,r.residual,r.source);
  // Preserve the previous, tighter chemistry-only solve tolerance.
  const double target=has_diffusion()?
    implicit_settings.newton_absolute_tolerance+
      implicit_settings.newton_relative_tolerance*r.residual.linfty_norm():
    1e-13+1e-12*r.residual.linfty_norm();
  const unsigned int max_iterations=has_diffusion()?implicit_settings.newton_max_iterations:24;
  for(unsigned int iteration=0;iteration<max_iterations &&
      r.residual.linfty_norm()>target;++iteration)
    {
      ++implicit_stats.newton_iterations;
      const VectorAction jacobian{[&](Vector &destination,const Vector &direction)
        {
          ++implicit_stats.jacobian_products;
          const double amplitude=direction.linfty_norm();
          destination.reinit(n_dofs());
          if(amplitude==0) return;
          double state_scale=1;
          for(unsigned int i=0;i<n_dofs();++i)
            {
              r.physical_direction[i]=r.scale[i]*direction[i];
              state_scale=std::max(state_scale,std::abs(stage[i]/r.scale[i]));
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
                      apply_implicit(r.jacobian_state,r.jacobian_source,true);
                      bool finite=true;
                      for(unsigned int i=0;i<n_dofs();++i)
                        finite=finite && std::isfinite(r.jacobian_source[i]);
                      if(!finite) throw std::runtime_error("Nonfinite Jacobian probe");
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
      const double old_norm=r.residual.linfty_norm();
      bool accepted=false;
      for(double damping=1.0;damping>=1.0/4096;damping*=0.5)
        {
          r.trial=stage;
          for(unsigned int i=0;i<n_dofs();++i)
            r.trial[i]+=damping*r.scale[i]*r.newton_update[i];
          try
            {
              residual(r.trial,r.trial_residual,r.trial_source);
              if(r.trial_residual.linfty_norm()<old_norm)
                {
                  stage=r.trial; r.residual=r.trial_residual; r.source=r.trial_source;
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
  if(r.residual.linfty_norm()>target)
    throw std::runtime_error("Newton-GMRES implicit stage did not converge");
}
} // namespace reactive
