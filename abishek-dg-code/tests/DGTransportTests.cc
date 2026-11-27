#include "Boundary.h"
#include "DGOperator.h"
#include "Limiter.h"
#include "Mechanism.h"
#include "Physics.h"
#include "Transport.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace reactive;

int main(int argc,char **argv)
{
  try
    {
      if (argc!=3) throw std::runtime_error("Expected mechanism and transport paths");
      Mechanism mechanism;
      mechanism.load(argv[1]);
      Physics gas(mechanism);
      Transport transport(mechanism,gas);
      transport.load(argv[2]);
      State Y={0.02,0.001,0.001,0.21,0.001,0.01,0.001,0.001,0.001,0.754};
      const State left=gas.conservative(0.2,1,1500,Y);
      Y[0]-=0.001; Y[3]+=0.001;
      const State right=gas.conservative(0.201,1,1490,Y);
      CharacteristicBoundary boundary(gas,left,right);
      for (const auto method:{ViscousMethod::sipg,ViscousMethod::br2})
        for (unsigned int degree:{1u,3u})
          {
            DGOperator op(gas,boundary,degree,4,0,0.01,
              FluxType::hllc,0.05,10,true,&transport,method,
              TransportBoundary::zero_flux,8,4);
            DGOperator::Vector state,residual;
            op.project_initial(state,[&](double){return left;});
            op.apply_diffusion(state,residual);
            double max_uniform=0;
            for (unsigned int i=0;i<residual.size();++i)
              max_uniform=std::max(max_uniform,std::abs(residual[i]));
            if (max_uniform>1e-3)
              throw std::runtime_error("Uniform state has nonzero diffusion residual");
            op.project_initial(state,[&](double x){
              return x<0.005?left:right;
            });
            op.apply_diffusion(state,residual);
            State total(op.n_components(),0.0);
            for (unsigned int j=0;j<op.n_cells();++j)
              {
                const auto cell_mean=op.mean(residual,j);
                const double h=op.x_right(j)-op.x_left(j);
                for (unsigned int k=0;k<total.size();++k)
                  total[k]+=h*cell_mean[k];
              }
            for (const double balance:total)
              if (std::abs(balance)>1e-7)
                throw std::runtime_error("Periodic transport face balance failed");
            const State alternate=gas.conservative(0.2005,1.02,1498,Y);
            DGOperator::Vector changed,full_base,full_new,local_base,local_new;
            op.project_initial(changed,[&](double x){
              if (x>=0.0025 && x<0.005) return alternate;
              return x<0.005?left:right;
            });
            op.apply_implicit(state,full_base,true);
            op.apply_implicit(changed,full_new,true);
            op.apply_implicit(state,local_base,true,1);
            op.apply_implicit(changed,local_new,true,1);
            for (unsigned int i=0;i<full_base.size();++i)
              {
                const double global_delta=full_new[i]-full_base[i];
                const double local_delta=local_new[i]-local_base[i];
                if (std::abs(global_delta-local_delta)>
                    1e-8*std::max(1.0,std::abs(global_delta)))
                  throw std::runtime_error("Localized implicit Jacobian support failed");
              }
          }
      for (unsigned int degree:{0u,1u,2u,3u,4u})
        {
          DGOperator op(gas,boundary,degree,4,0,0.01,
            FluxType::hllc,0.05,10,true);
          DGOperator::Vector state;
          op.project_initial(state,[&](double x){
            return x<0.005?left:right;
          });
          std::vector<State> means(op.n_cells());
          for (unsigned int j=0;j<op.n_cells();++j)
            means[j]=op.mean(state,j);
          Limiter limiter(op,true,1e-5);
          limiter.apply(state,0);
          for (unsigned int j=0;j<op.n_cells();++j)
            {
              const auto after=op.mean(state,j);
              for (unsigned int k=0;k<after.size();++k)
                if (std::abs(after[k]-means[j][k])>
                    1e-8*std::max(1.0,std::abs(means[j][k])))
                  throw std::runtime_error("WENO changed a cell mean");
            }
        }
      std::cout<<"SIPG/BR2 conservation and degree-generic WENO tests passed\n";
    }
  catch (const std::exception &e)
    {
      std::cerr<<e.what()<<'\n';
      return 1;
    }
}
