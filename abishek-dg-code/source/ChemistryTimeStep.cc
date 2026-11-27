#include "DGOperator.h"
#include <deal.II/lac/lapack_full_matrix.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace reactive {
struct ChemistryEstimateWorkspace {
  std::vector<dealii::FullMatrix<double>> point_jacobian;
  std::vector<State> previous_state;
  std::vector<bool> valid;
  State point_bound,w,next,values,rates;
  std::vector<std::vector<std::complex<double>>> point_spectrum;
  dealii::LAPACKFullMatrix<double> spectrum_matrix;
  ChemistryEstimateWorkspace(unsigned ns,unsigned nb,unsigned nq)
    : point_jacobian(nq,dealii::FullMatrix<double>(ns,ns)),previous_state(nq),valid(nq,false),
      point_bound(nq),w(ns*nb),next(ns*nb),values(nq*ns),rates(nq*ns),point_spectrum(nq) {}
};

double DGOperator::explicit_chemistry_timestep(const Vector &solution,double safety,
  const std::function<double(std::complex<double>)> &stable_step,ChemistryEstimator estimator,
  double required_step) const {
  if(!(safety>0 && safety<=1)) throw std::runtime_error("chemistry_cfl must be in (0,1]");
  chemistry_estimate_stats={};
  if(!physics.has_chemistry()) return std::numeric_limits<double>::infinity();
  if(!(required_step>0))throw std::runtime_error("Invalid required chemistry step");
  const unsigned ns=nc-3,nb=p+1,nq=chemistry_basis.size(),n=ns*nb;
  if(!chemistry_estimate_workspace)
    chemistry_estimate_workspace=std::make_shared<ChemistryEstimateWorkspace>(ns,nb,nq);
  auto &workspace=*chemistry_estimate_workspace;
  auto &point_jacobian=workspace.point_jacobian;
  std::fill(workspace.valid.begin(),workspace.valid.end(),false);
  const bool point_coordinates=chemistry_collocated &&
    reconstruction_method()==Reconstruction::conservative &&
    estimator!=ChemistryEstimator::finite_difference && estimator!=ChemistryEstimator::cantera_bound_dg;
  chemistry_estimate_stats.point_coordinates=point_coordinates;
  const bool bound_estimator=estimator==ChemistryEstimator::cantera_bound ||
    estimator==ChemistryEstimator::cantera_bound_dg;
  // Each Collatz iterate is already an upper bound. If it permits the
  // required fluid/chemistry half-step, further tightening cannot change
  // the selected step. No old Jacobian or assumed reaction timescale is used.
  const auto point_bound=[&](const dealii::FullMatrix<double> &J) {
    auto &w=workspace.w;auto &next=workspace.next;
    std::fill(w.begin(),w.begin()+ns,1.0);
    double bound=std::numeric_limits<double>::infinity(),shift=0;
    for(unsigned iteration=0;iteration<6;++iteration) {
      ++chemistry_estimate_stats.bound_iterations;
      double candidate=0;
      for(unsigned k=0;k<ns;++k) {
        next[k]=0;
        for(unsigned l=0;l<ns;++l)next[k]+=std::abs(J(k,l))*w[l];
        candidate=std::max(candidate,next[k]/w[k]);
      }
      if(!std::isfinite(candidate))throw std::runtime_error("Nonfinite chemistry rate bound");
      bound=std::min(bound,candidate);
      if(bound==0 || (std::isfinite(required_step) &&
          (bound*(1+1e-10))*required_step<=safety))break;
      if(iteration==0)shift=bound;
      double scale=0;
      for(unsigned k=0;k<ns;++k){next[k]+=shift*w[k];scale=std::max(scale,next[k]);}
      for(unsigned k=0;k<ns;++k)w[k]=std::max(next[k]/scale,1e-100);
    }
    return bound*(1+1e-10); // small margin for the checked floating-point V*P identity
  };
  double dt=std::numeric_limits<double>::infinity();
  const auto evaluate=[&] {
    State U,probe;
    for(unsigned j=0;j<n_cells();++j) {
      for(unsigned q=0;q<nq;++q) {
        sample_basis(solution,j,chemistry_basis[q],U);
        const bool hit=workspace.valid[q] && U==workspace.previous_state[q];
        if(hit){++chemistry_estimate_stats.exact_cache_hits;continue;}
        ++chemistry_estimate_stats.jacobian_evaluations;
        if(estimator!=ChemistryEstimator::finite_difference) {
          const auto J=physics.chemistry_jacobian(U);
          for(unsigned k=0;k<ns;++k) for(unsigned l=0;l<ns;++l)
            point_jacobian[q](k,l)=J[k*ns+l];
        } else {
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
        workspace.previous_state[q]=U;workspace.valid[q]=true;
        if(point_coordinates) {
          if(bound_estimator)workspace.point_bound[q]=point_bound(point_jacobian[q]);
          else {
            auto &matrix=workspace.spectrum_matrix;matrix.reinit(ns,ns);
            for(unsigned k=0;k<ns;++k)for(unsigned l=0;l<ns;++l)matrix(k,l)=point_jacobian[q](k,l);
            matrix.compute_eigenvalues();workspace.point_spectrum[q].resize(ns);
            for(unsigned k=0;k<ns;++k)workspace.point_spectrum[q][k]=matrix.eigenvalue(k);
          }
        }
      }
      if(point_coordinates) {
        // J_DG=P diag(J_q) V is similar to diag(J_q) when V*P=I.
        // Use that exact algebra, rather than |P| |J_q| |V| inflation.
        if(bound_estimator) {
          for(double bound:workspace.point_bound)if(bound>0)dt=std::min(dt,safety/bound);
        }else {
          double largest=0;
          for(const auto &spectrum:workspace.point_spectrum)for(auto lambda:spectrum) {
            if(!std::isfinite(lambda.real()) || !std::isfinite(lambda.imag()))
              throw std::runtime_error("Nonfinite chemical eigenvalue");
            largest=std::max(largest,std::abs(lambda));
          }
          for(const auto &spectrum:workspace.point_spectrum)for(auto lambda:spectrum)
            if(std::abs(lambda)>1e-9*largest)dt=std::min(dt,safety*stable_step(lambda));
        }
        continue;
      }
      if(bound_estimator) {
        // Nonnegative majorant B = |P| |J_q| |Phi| of the DG Jacobian.
        // For ANY positive vector w, max_i (B*w)_i/w_i bounds rho(J_DG).
        // A few scaling iterations tighten that bound; they are not an
        // unconverged power-method eigenvalue estimate. Every iterate is
        // independently an upper bound, including when B is reducible.
        auto &w=workspace.w;auto &next=workspace.next;auto &values=workspace.values;auto &rates=workspace.rates;
        std::fill(w.begin(),w.end(),1.0);
        double bound=std::numeric_limits<double>::infinity(),shift=0;
        for(unsigned iteration=0;iteration<6;++iteration) {
          ++chemistry_estimate_stats.bound_iterations;
          std::fill(values.begin(),values.end(),0);
          std::fill(rates.begin(),rates.end(),0);
          std::fill(next.begin(),next.end(),0);
          for(unsigned q=0;q<nq;++q) {
            for(unsigned l=0;l<ns;++l) for(unsigned b=0;b<nb;++b)
              values[q*ns+l]+=std::abs(chemistry_basis[q].values[b])*w[l*nb+b];
            for(unsigned k=0;k<ns;++k) for(unsigned l=0;l<ns;++l)
              rates[q*ns+k]+=std::abs(point_jacobian[q](k,l))*values[q*ns+l];
            for(unsigned k=0;k<ns;++k) for(unsigned a=0;a<nb;++a)
              next[k*nb+a]+=std::abs(cell_data[j].chemistry_projection(a,q))*rates[q*ns+k];
          }
          double candidate=0;
          for(unsigned i=0;i<n;++i) candidate=std::max(candidate,next[i]/w[i]);
          if(!std::isfinite(candidate)) throw std::runtime_error("Nonfinite chemistry rate bound");
          bound=std::min(bound,candidate);
          if(bound==0) break;
          if(iteration==0) shift=bound;
          double scale=0;
          for(unsigned i=0;i<n;++i) {next[i]+=shift*w[i]; scale=std::max(scale,next[i]);}
          for(unsigned i=0;i<n;++i) w[i]=std::max(next[i]/scale,1e-100);
        }
        // Resolve the fastest bounded rate with dt*bound <= chemistry_cfl.
        // This deliberately does not use the negative-real RK radius: the
        // bound contains no eigenvalue angles. It is a conservative chemical
        // timescale estimate, not a theorem for oscillatory/non-normal systems.
        // The spectral options remain available for that diagnostic.
        if(bound>0) dt=std::min(dt,safety/bound);
        continue;
      }
      // This is the actual DG source block, including nodal coupling from
      // the selected mass, quadrature and spatially varying reaction Jacobian.
      auto &jacobian=workspace.spectrum_matrix;jacobian.reinit(n,n);
      for(unsigned k=0;k<ns;++k) for(unsigned l=0;l<ns;++l)
        for(unsigned a=0;a<nb;++a) for(unsigned b=0;b<nb;++b) {
          double entry=0;
          for(unsigned q=0;q<nq;++q)
            entry+=cell_data[j].chemistry_projection(a,q)*point_jacobian[q](k,l)*chemistry_basis[q].values[b];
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
