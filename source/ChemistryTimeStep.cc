#include "DGOperator.h"
#include <deal.II/lac/lapack_full_matrix.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace reactive {
double DGOperator::explicit_chemistry_timestep(const Vector &solution,double safety,
  const std::function<double(std::complex<double>)> &stable_step) const {
  if(!(safety>0 && safety<=1)) throw std::runtime_error("chemistry_cfl must be in (0,1]");
  if(!physics.has_chemistry()) return std::numeric_limits<double>::infinity();
  const unsigned ns=nc-3,nb=p+1,nq=volume_basis.size(),n=ns*nb;
  std::vector<dealii::FullMatrix<double>> point_jacobian(nq,dealii::FullMatrix<double>(ns,ns));
  dealii::LAPACKFullMatrix<double> jacobian(n,n);
  double dt=std::numeric_limits<double>::infinity();
  const auto evaluate=[&] {
    State U,probe;
    for(unsigned j=0;j<n_cells();++j) {
      for(unsigned q=0;q<nq;++q) {
        sample_basis(solution,j,volume_basis[q],U);
        const State source=physics.chemistry(U,true);
        for(unsigned l=0;l<ns;++l) {
          double epsilon=1e-7*std::max({std::abs(U[3+l]),1e-4*U[0],1e-12});
          State perturbed; bool success=false;
          for(unsigned attempt=0;attempt<12 && !success;++attempt) {
            for(double sign:{1.0,-1.0}) {
              probe=U; probe[3+l]+=sign*epsilon;
              try { perturbed=physics.chemistry(probe,true); epsilon*=sign; success=true; break; }
              catch(const std::exception &) {}
            }
            if(!success) epsilon*=0.25;
          }
          if(!success) throw std::runtime_error("Cannot form explicit chemistry timestep Jacobian");
          for(unsigned k=0;k<ns;++k) point_jacobian[q](k,l)=(perturbed[3+k]-source[3+k])/epsilon;
        }
      }
      // This is the actual DG source block, including nodal coupling from
      // the selected mass, quadrature and spatially varying reaction Jacobian.
      jacobian.reinit(n,n);
      for(unsigned k=0;k<ns;++k) for(unsigned l=0;l<ns;++l)
        for(unsigned a=0;a<nb;++a) for(unsigned b=0;b<nb;++b) {
          double entry=0;
          for(unsigned q=0;q<nq;++q)
            entry+=cell_data[j].chemistry_projection(a,q)*point_jacobian[q](k,l)*volume_basis[q].values[b];
          jacobian(k*nb+a,l*nb+b)=entry;
        }
      jacobian.compute_eigenvalues();
      double largest=0;
      for(unsigned i=0;i<n;++i) {
        const auto lambda=jacobian.eigenvalue(i);
        if(!std::isfinite(lambda.real()) || !std::isfinite(lambda.imag()))
          throw std::runtime_error("Nonfinite chemical eigenvalue");
        largest=std::max(largest,std::abs(lambda));
      }
      for(unsigned i=0;i<n;++i) {
        const auto lambda=jacobian.eigenvalue(i);
        // Conserved-element null modes are contaminated by differentiation
        // roundoff. Ignore only modes negligible relative to the fastest mode.
        if(std::abs(lambda)>1e-9*largest)
          dt=std::min(dt,safety*stable_step(lambda));
      }
    }
  };
#ifdef REACTIVE_WITH_MPI
  parallel::collective(evaluate); dt=parallel::minimum(dt);
#else
  evaluate();
#endif
  if(!(dt>0)) throw std::runtime_error("Invalid explicit chemistry timestep");
  return dt;
}
}
