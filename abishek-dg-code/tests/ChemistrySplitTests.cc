#include "DGOperator.h"
#include "IMEXARK3.h"
#include "Limiter.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace reactive;
using Vector=DGOperator::Vector;
namespace {
void require(bool ok,const char *message) { if(!ok) throw std::runtime_error(message); }
State mixture() { return {0.02,0.001,0.001,0.21,0.001,0.01,0.001,0.001,0.001,0.754}; }
State integral(const DGOperator &op,const Vector &state) {
  State value(op.n_components(),0);
  for(unsigned j=0;j<op.n_cells();++j) {
    const auto mean=op.mean(state,j);
    for(unsigned k=0;k<value.size();++k) value[k]+=(op.x_right(j)-op.x_left(j))*mean[k];
  }
#ifdef REACTIVE_MPI_TEST
  for(auto &v:value) v=parallel::sum(v);
#endif
  return value;
}
void chemistry(const Physics &gas) {
  const State U=gas.conservative(0.2,2,1100,mixture());
  CharacteristicBoundary bc(gas,U,U);
  for(unsigned p:{0u,2u,4u,6u})
    for(auto mass:{MassMatrixType::exact,MassMatrixType::lobatto})
      for(auto correction:{positivity::Method::aswin,positivity::Method::conservative}) {
        DGOperator op(gas,bc,p,8,0,0.008,FluxType::lf,0.05,10,true,nullptr,
          ViscousMethod::none,TransportBoundary::zero_flux,8,4,correction,mass);
        Vector known,stage,source;
        op.project_initial(known,[&](double x) {
          State Y=mixture(); Y[0]+=0.0001*std::sin(700*x); Y.back()-=0.0001*std::sin(700*x);
          return gas.conservative(0.2,2,1100+3*std::cos(700*x),Y);
        });
        constexpr double alpha=1e-9;
        op.solve_chemistry_stage(known,stage,alpha);
        op.apply_chemistry(stage,source,true);
        Vector residual=stage; residual-=known; residual.add(-alpha,source);
        require(residual.linfty_norm()<3e-13,"Local chemistry stage residual mismatch");
        for(unsigned j=0;j<op.n_cells();++j) {
          const auto before=op.mean(known,j),after=op.mean(stage,j);
          for(unsigned k=0;k<3;++k) require(before[k]==after[k],"Chemistry changed rho/momentum/energy");
        }
        if(p==2 && correction==positivity::Method::conservative) {
          Vector coupled;
          op.solve_implicit_stage(known,coupled,alpha);
          coupled-=stage;
          require(coupled.linfty_norm()<2e-9,"Local chemistry differs from coupled solver without diffusion");
        }
      }
  std::cout<<"chemistry stage: degrees 0,2,4,6; both masses/quadratures PASS\n";
}
void diffusion(const Mechanism &mechanism,const Transport &transport) {
  Physics gas(mechanism,false);
  const State U=gas.conservative(0.2,0,800,mixture());
  CharacteristicBoundary bc(gas,U,U);
  for(auto method:{ViscousMethod::sipg,ViscousMethod::br2})
    for(auto mass:{MassMatrixType::exact,MassMatrixType::lobatto}) {
      DGOperator coarse(gas,bc,2,8,0,0.008,FluxType::lf,0.05,10,true,&transport,
        method,TransportBoundary::zero_flux,8,4,positivity::Method::aswin,mass);
      DGOperator fine(gas,bc,2,16,0,0.008,FluxType::lf,0.05,10,true,&transport,
        method,TransportBoundary::zero_flux,8,4,positivity::Method::aswin,mass);
      Vector state,refined;
      coarse.project_initial(state,[&](double){return U;});
      fine.project_initial(refined,[&](double){return U;});
      const double dt=coarse.explicit_diffusion_timestep(state,0.5);
      require(dt>0 && std::isfinite(dt),"Invalid diffusion timestep");
      require(std::abs(dt/fine.explicit_diffusion_timestep(refined,0.5)-4)<1e-10,"Diffusion timestep must scale as h squared");
      DGOperator inlet(gas,bc,2,8,0,.008,FluxType::lf,.05,10,false,&transport,
        method,TransportBoundary::inlet_outlet,8,4,positivity::Method::aswin,mass);
      DGOperator prescribed(gas,bc,2,8,0,.008,FluxType::lf,.05,10,false,&transport,
        method,TransportBoundary::prescribed,8,4,positivity::Method::aswin,mass);
      Vector inlet_state,prescribed_state;
      inlet.project_initial(inlet_state,[&](double) {return U;});
      prescribed.project_initial(prescribed_state,[&](double) {return U;});
      require(prescribed.explicit_diffusion_timestep(prescribed_state,.5)<=
        inlet.explicit_diffusion_timestep(inlet_state,.5)*(1+1e-12),
        "Prescribed boundary diffusion penalty is missing from the timestep estimate");
      Limiter limiter(coarse,false,0.1);
      IMEXARK3 split(coarse,limiter,ImplicitSplit::chemistry),coupled(coarse,limiter,ImplicitSplit::coupled);
      const auto limits=split.timestep_limits(state,0.15);
      require(limits.combined==std::min(limits.advection,limits.diffusion),"Explicit combined timestep must be the minimum");
      require(coupled.timestep_limits(state,0.15).combined==limits.advection,"Coupled mode timestep changed");
      split.step(state,0,limits.combined);
      const auto initial=integral(coarse,state);
      require(split.last_step_statistics().implicit.gmres_iterations==0,"Chemistry-only mode used global GMRES");
      // Exercise the actual DG diffusion operator with the explicit ARK part,
      // at its estimated limit, including high-frequency cell variation.
      coarse.project_initial(state,[&](double x) {
        const double perturb=1e-2*std::cos(2*3.141592653589793*x/0.002);
        return gas.conservative(0.2,perturb,800,mixture());
      });
      const auto before=integral(coarse,state);
      const auto kinetic=[&](const Vector &v) {
        double sum=0;
        for(unsigned j=0;j<coarse.n_cells();++j)
          for(double x:{0.0,0.5,1.0}) {
            const auto point=gas.primitive(coarse.sample(v,j,x)); sum+=point.u*point.u;
          }
#ifdef REACTIVE_MPI_TEST
        sum=parallel::sum(sum);
#endif
        return sum;
      };
      const double start=kinetic(state);
      for(unsigned step=0;step<12;++step) {
        Vector stages[4],rhs[4]; stages[0]=state; coarse.apply_diffusion(stages[0],rhs[0]);
        for(unsigned i=1;i<4;++i) {
          stages[i]=state;
          for(unsigned j=0;j<i;++j) stages[i].add(dt*ARK3Tableau::explicit_a[i][j],rhs[j]);
          coarse.apply_diffusion(stages[i],rhs[i]);
        }
        for(unsigned i=0;i<4;++i) state.add(dt*ARK3Tableau::b[i],rhs[i]);
      }
      require(kinetic(state)<start,"Explicit viscous perturbation did not decay");
      const auto after=integral(coarse,state);
      for(unsigned k=0;k<before.size();++k)
        require(std::abs(after[k]-before[k])<1e-10*std::max(1.0,std::abs(before[k])),"Explicit diffusion broke periodic conservation");
      require(std::abs(initial[0]-0.008*U[0])<1e-12,"Uniform split step changed mass");
    }
  std::cout<<"explicit diffusion: SIPG/BR2, both masses, h squared limit, decay/conservation PASS\n";
}
}
int main(int argc,char **argv) {
#ifdef REACTIVE_MPI_TEST
  parallel::Session mpi(argc,argv);
#endif
  try {
    require(argc==3,"Expected mechanism and transport");
    Mechanism mechanism; mechanism.load(argv[1]); Physics gas(mechanism);
    Physics inert(mechanism,false); Transport transport(mechanism,inert); transport.load(argv[2]);
    chemistry(gas); diffusion(mechanism,transport);
    std::cout<<"Chemistry split tests passed\n";
  } catch(const std::exception &e) { std::cerr<<"FAIL: "<<e.what()<<"\n"; return 1; }
}
