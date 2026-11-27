#include "ChemistryIntegrator.h"
#include "LSERK.h"
#include <cantera/numerics/Integrator.h>
#include <cantera/numerics/FuncEval.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace reactive {
namespace {
// Species coefficients are scaled by one fixed cell density. Consequently
// the absolute tolerance has mass-fraction units; rho, rho*u and rho*E are
// parameters, never integrated unknowns. A one-point problem is a CV reactor
// written in exactly the same conservative variables as Physics::chemistry.
class SourceODE : public Cantera::FuncEval {
public:
  const Physics &gas;
  unsigned nc,ns,nb=0;
  unsigned evaluations=0;
  double scale=1;
  const std::vector<State> *nodes=nullptr,*shape=nullptr;
  const dealii::FullMatrix<double> *projection=nullptr;
  State initial,U;
  std::vector<State> stored_nodes,stored_shape;
  dealii::FullMatrix<double> stored_projection;
  SourceODE(const Physics &gas):gas(gas),nc(gas.n_components()),ns(nc-3),U(nc) {suppressErrors(true);}
  void configure(const std::vector<State> &coefficients,const std::vector<State> &basis,
                 const dealii::FullMatrix<double> &P) {
    stored_nodes=coefficients;stored_shape=basis;stored_projection=P;
    nodes=&stored_nodes;shape=&stored_shape;projection=&stored_projection;nb=coefficients.size();
    scale=0;for(const auto &v:coefficients)scale=std::max(scale,v[0]);
    if(!(scale>0))throw std::runtime_error("Invalid chemistry density scale");
    initial.resize(ns*nb);
    for(unsigned k=0;k<ns;++k)for(unsigned a=0;a<nb;++a)initial[k*nb+a]=coefficients[a][3+k]/scale;
    clearErrors();evaluations=0;
  }
  size_t neq() const override {return ns*nb;}
  void getState(double *y) override {std::copy(initial.begin(),initial.end(),y);}
  void eval(double,double *y,double *dy,double *) override {
    ++evaluations;
    std::fill(dy,dy+neq(),0.0);
    for(unsigned q=0;q<shape->size();++q) {
      std::fill(U.begin(),U.end(),0.0);
      for(unsigned a=0;a<nb;++a) {
        for(unsigned k=0;k<3;++k)U[k]+=(*shape)[q][a]*(*nodes)[a][k];
        for(unsigned k=0;k<ns;++k)U[3+k]+=(*shape)[q][a]*scale*y[k*nb+a];
      }
      const auto source=gas.chemistry(U,true);
      for(unsigned k=0;k<ns;++k)for(unsigned a=0;a<nb;++a)
        dy[k*nb+a]+=(*projection)(a,q)*source[3+k]/scale;
    }
  }
};
struct LocalBDF {
  SourceODE ode;
  std::unique_ptr<Cantera::Integrator> solver;
  double time=0,max_step=-1;
  unsigned long long counted_steps=0;
  explicit LocalBDF(const Physics &gas):ode(gas) {}

  void advance(const std::vector<State> &nodes,const std::vector<State> &basis,
               const dealii::FullMatrix<double> &projection,double duration,bool continuation,
               const ChemistryIntegrationSettings &settings,ARKStepStatistics &stats) {
    try {
      const bool created=!solver;
      if(!continuation) {
        ode.configure(nodes,basis,projection);
        if(created) {
          solver.reset(Cantera::newIntegrator("CVODE"));
          solver->setMethod(Cantera::BDF_Method);solver->setLinearSolverType("DENSE");
          solver->setTolerances(settings.bdf_relative_tolerance,settings.bdf_absolute_tolerance);
          solver->setMaxOrder(settings.bdf_max_order);solver->setMaxSteps(settings.bdf_max_steps);
          solver->initialize(0,ode);
        } else solver->reinitialize(0,ode);
        time=0;counted_steps=0;++stats.bdf_restarts;
      } else ++stats.bdf_continuations;
      ode.evaluations=0;ode.clearErrors();
      if(created || max_step!=duration) {
        solver->setMaxStepSize(duration);max_step=duration;
      }
      const double target=time+duration;
      if(!(target>time))throw std::runtime_error("BDF chemistry clock underflow");
      solver->integrate(target);time=target;
      ++stats.bdf_systems;stats.bdf_rhs_evaluations+=ode.evaluations;
      stats.bdf_last_order=std::max(stats.bdf_last_order,static_cast<unsigned>(solver->lastOrder()));
      if(settings.bdf_step_statistics) {
        const auto counters=solver->solverStats();
        if(counters.hasKey("steps")) {
          const auto total=static_cast<unsigned long long>(counters["steps"].asInt());
          stats.bdf_steps+=total-counted_steps;counted_steps=total;
        }
      }
    } catch(...) {
      solver.reset();time=0;max_step=-1;counted_steps=0;
      throw;
    }
  }
  double species(unsigned k) const {return ode.scale*solver->solution(k);}
};
struct CellBDFHistory {
  // Exact DG checkpoints detect transport, correction, rollback and external edits.
  // Reconstruct from a fixed anchor to avoid repeated P/V roundoff on continuation.
  bool valid=false;
  std::vector<State> checkpoint,anchor,start_points;
  std::vector<std::unique_ptr<LocalBDF>> systems;
};
}
struct ChemistryIntegrator::Workspace {
  ARKStepStatistics statistics;
  DGOperator::Vector q,rhs,base;
  LSERKCoefficients midpoint{TimeMethod::lserk2};
  std::vector<std::unique_ptr<CellBDFHistory>> histories;
  std::vector<State> history_basis;
  dealii::FullMatrix<double> history_projection;
  std::vector<State> nodes,single,changes,known_cache,answer_cache;
  std::vector<bool> cache_valid;
  State point;
  std::vector<State> identity_basis{{1}};
  dealii::FullMatrix<double> identity{1,1};
  Workspace() {identity(0,0)=1;}
};
ChemistryIntegrator::ChemistryIntegrator(const DGOperator &op,ChemistryIntegrationSettings settings,
    ChemistryEstimator estimator):op(op),settings(settings),estimator(estimator) {
  if(!(settings.bdf_relative_tolerance>0 && settings.bdf_absolute_tolerance>0 &&
       std::isfinite(settings.bdf_relative_tolerance) && std::isfinite(settings.bdf_absolute_tolerance)) ||
     settings.bdf_max_steps==0 || settings.bdf_max_order<1 || settings.bdf_max_order>5 ||
     settings.explicit_max_substeps==0)
    throw std::runtime_error("Invalid split chemistry settings");
}
ChemistryIntegrator::~ChemistryIntegrator()=default;
const ARKStepStatistics &ChemistryIntegrator::last_step_statistics() const {
  static const ARKStepStatistics empty;
  return workspace?workspace->statistics:empty;
}
void ChemistryIntegrator::invalidate_history() const {
  if(workspace)for(auto &cell:workspace->histories)if(cell)cell->valid=false;
}
void ChemistryIntegrator::step(DGOperator::Vector &u,double duration,bool implicit,double safety) const {
  using Clock=std::chrono::steady_clock;
  if(!(duration>0 && std::isfinite(duration) && safety>0 && safety<=1))
    throw std::runtime_error("Invalid chemistry subflow timestep/CFL");
  if(!workspace)workspace=std::make_unique<Workspace>();
  auto &w=*workspace;w.statistics={};const auto tick=Clock::now();
  if(!op.gas().has_chemistry())return;
  if(!implicit) {
    invalidate_history();
    double t=0;
    while(t<duration) {
      if(w.statistics.chemistry_substeps>=settings.explicit_max_substeps)
        throw std::runtime_error("Split explicit chemistry exceeded substep limit");
      const auto begin=Clock::now();
      const double stable=op.explicit_chemistry_timestep(u,safety,
        [&](std::complex<double> z){return w.midpoint.chemical_step_limit(z);},estimator,duration-t);
      w.statistics.chemistry_estimator_seconds+=std::chrono::duration<double>(Clock::now()-begin).count();
      double h=std::min(stable,duration-t);
      if(!(h>0) || t+h==t)throw std::runtime_error("Split chemistry timestep underflow");
      w.base=u;bool accepted=false;
      for(unsigned retry=0;retry<16 && !accepted;++retry) {
        try {
          w.q.reinit(op.n_dofs(),true);
          for(unsigned stage=0;stage<2;++stage) {
            op.apply_chemistry(u,w.rhs);++w.statistics.rhs_evaluations;
            if(stage==0)w.q.equ(h,w.rhs);
            else w.q.sadd(w.midpoint.a[stage],h,w.rhs);
            u.add(w.midpoint.b[stage],w.q);
            op.enforce_positivity(u);
          }
          accepted=true;
        }catch(const std::exception &){u=w.base;h*=.5;}
      }
      if(!accepted)throw std::runtime_error("Split explicit chemistry substep failed");
      t+=h;++w.statistics.chemistry_substeps;
      if(duration-t<=32*std::numeric_limits<double>::epsilon()*duration)t=duration;
    }
  } else {
    const unsigned nb=op.p+1,nq=op.chemistry_basis.size(),nc=op.nc;
    const auto &basis=op.chemistry_shapes;
    const bool independent=op.chemistry_collocated;
    bool same_projection=w.history_projection.m()==nb && w.history_projection.n()==nq;
    if(same_projection)for(unsigned a=0;a<nb;++a)for(unsigned q=0;q<nq;++q)
      same_projection= same_projection && w.history_projection(a,q)==op.cell_data.front().chemistry_projection(a,q);
    if(w.history_basis!=basis || w.histories.size()!=op.n_cells() || !same_projection) {
      w.histories.clear();w.histories.resize(op.n_cells());
      w.history_basis=basis;w.history_projection=op.cell_data.front().chemistry_projection;
    }
    w.statistics.bdf_step_statistics=settings.bdf_step_statistics;
    w.nodes.resize(nb,State(nc));w.single.resize(1,State(nc));w.point.resize(nc);
    w.changes.resize(nq,State(nc-3));w.known_cache.resize(nq);w.answer_cache.resize(nq);
    w.cache_valid.assign(nq,false);
    parallel::collective([&] {
      auto &nodes=w.nodes;
      for(unsigned j=0;j<op.n_cells();++j) {
        const auto &cell=op.cell_data[j];
        if(!w.histories[j])w.histories[j]=std::make_unique<CellBDFHistory>();
        auto &history=*w.histories[j];
        for(unsigned a=0;a<nb;++a)for(unsigned k=0;k<nc;++k)
          nodes[a][k]=u[cell.dofs[cell.local[k][a]]];
        const bool continuation=history.valid && nodes==history.checkpoint;
        history.valid=false; // A partially failed solve must never retain usable history.
        if(!continuation) {
          history.anchor=nodes;
          history.start_points.assign(nq,State(nc,0));
          for(unsigned q=0;q<nq;++q)for(unsigned a=0;a<nb;++a)for(unsigned k=0;k<nc;++k)
            history.start_points[q][k]+=basis[q][a]*nodes[a][k];
          history.systems.resize(independent?nq:1);
        }
        bool owns_history=true;
        if(independent) {
          for(unsigned q=0;q<nq;++q) {
            auto &U=w.point;std::fill(U.begin(),U.end(),0.0);
            for(unsigned a=0;a<nb;++a)for(unsigned k=0;k<nc;++k)U[k]+=basis[q][a]*nodes[a][k];
            const bool hit=!continuation && w.cache_valid[q] && U==w.known_cache[q];
            State answer(nc-3);
            if(hit) {
              ++w.statistics.chemistry_cache_hits;owns_history=false;
              answer=w.answer_cache[q];
            }
            else {
              auto &system=history.systems[q];
              if(!system)system=std::make_unique<LocalBDF>(op.gas());
              w.single[0]=U;
              system->advance(w.single,w.identity_basis,w.identity,duration,continuation,settings,w.statistics);
              for(unsigned k=3;k<nc;++k)answer[k-3]=system->species(k-3);
            }
            w.known_cache[q]=U;w.answer_cache[q]=answer;w.cache_valid[q]=true;
            for(unsigned k=3;k<nc;++k)w.changes[q][k-3]=answer[k-3]-history.start_points[q][k];
          }
          nodes=history.anchor;
          for(unsigned a=0;a<nb;++a)for(unsigned k=3;k<nc;++k)for(unsigned q=0;q<nq;++q)
            nodes[a][k]+=cell.chemistry_projection(a,q)*w.changes[q][k-3];
        }else {
          auto &system=history.systems[0];
          if(!system)system=std::make_unique<LocalBDF>(op.gas());
          system->advance(nodes,basis,cell.chemistry_projection,duration,continuation,settings,w.statistics);
          for(unsigned a=0;a<nb;++a)for(unsigned k=3;k<nc;++k)
            nodes[a][k]=system->species((k-3)*nb+a);
        }
        for(unsigned a=0;a<nb;++a)for(unsigned k=3;k<nc;++k)
          u[cell.dofs[cell.local[k][a]]]=nodes[a][k];
        history.checkpoint=nodes;history.valid=owns_history;
      }
    });
  }
  w.statistics.chemistry_seconds=std::chrono::duration<double>(Clock::now()-tick).count();
}
}
