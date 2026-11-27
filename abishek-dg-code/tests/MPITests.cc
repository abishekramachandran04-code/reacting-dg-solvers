#include "DGOperator.h"
#include <deal.II/base/quadrature_lib.h>
#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace reactive;
int main(int argc,char **argv)
{
  parallel::Session mpi(argc,argv);
  try
    {
      if(argc!=3) throw std::runtime_error("Expected mechanism and transport paths");
      // Unequal local sizes must produce global Krylov norms and products.
      ParallelVector v(parallel::rank()+1),w(parallel::rank()+1);
      v=parallel::rank()+1; w=2;
      double expected_norm=0,expected_dot=0;
      for(unsigned int rank=0;rank<parallel::size();++rank)
        {
          expected_norm+=std::pow(rank+1,3);
          expected_dot+=2*std::pow(rank+1,2);
        }
      if(std::abs(v.norm_sqr()-expected_norm)>1e-12 ||
         std::abs(v*w-expected_dot)>1e-12)
        throw std::runtime_error("Distributed vector reductions failed");
      Mechanism mechanism;
      parallel::collective([&] { mechanism.load(argv[1]); });
      Physics gas(mechanism);
      State Y(mechanism.n_species(),0); Y.back()=1;
      const auto U=gas.conservative(1,0,800,Y);
      CharacteristicBoundary boundary(gas,U,U);
      // A positive nodal composition can have a negative quadratic extremum.
      // Check the actual distributed operator, including its cell-average map.
      DGOperator positivity_op(gas,boundary,2,2*parallel::size()+1,0,1,FluxType::lf,.05,10,true);
      DGOperator::Vector limited; limited.reinit(positivity_op.n_dofs());
      const dealii::QGauss<1> check_quad(6);
      std::vector<State> before;
      for(unsigned int j=0;j<positivity_op.n_cells();++j)
        {
          std::vector<State> values(check_quad.size(),U);
          for(unsigned int q=0;q<check_quad.size();++q)
            values[q][3]=1e-5*std::pow(check_quad.point(q)[0]-.25,2)-1e-7;
          positivity_op.project_cell(limited,j,check_quad,values,false);
          before.push_back(positivity_op.mean(limited,j));
        }
      const auto raw=limited;
      positivity_op.enforce_positivity(limited);
      for(unsigned int j=0;j<positivity_op.n_cells();++j)
        {
          const auto after=positivity_op.mean(limited,j);
          for(unsigned int k=0;k<after.size();++k)
            if(std::abs(after[k]-before[j][k])>1e-11*std::max(1.0,std::abs(before[j][k])))
              throw std::runtime_error("MPI positivity repair changed a species mean");
          for(double xi:{0.,.25,.5,1.})
            {
              const auto old=positivity_op.sample(raw,j,xi),now=positivity_op.sample(limited,j,xi);
              if(!gas.admissible(now)) throw std::runtime_error("MPI positivity repair left an invalid state");
              for(unsigned int k=0;k<2;++k)
                if(now[k]!=old[k]) throw std::runtime_error("MPI species repair changed fluid variables");
              if((xi==0 || xi==1) && std::abs(gas.primitive(now).p-gas.primitive(old).p)>2e-7)
                throw std::runtime_error("MPI pressure repair changed a face pressure");
            }
        }
      if(positivity_op.positivity_statistics().species_cells!=positivity_op.n_cells())
        throw std::runtime_error("MPI species repair did not detect interior undershoots");
      DGOperator op(gas,boundary,1,2*parallel::size()+1,0,1,FluxType::lf,.05,10,true);
      DGOperator::Vector state,result;
      op.project_initial(state,[&](double) { return U; });
      op.set_manufactured_forcing([&](double x,double) {
        if(x>0.95) throw std::runtime_error("Deliberate error on the final rank");
        return State(gas.n_components(),0);
      });
      bool rejected=false;
      try { op.apply_explicit(state,result,0); }
      catch(const std::exception &) { rejected=true; }
      if(!parallel::all(rejected))
        throw std::runtime_error("A rank-local failure did not reach every rank");
      // Continue after the rejected operation: this detects mismatched MPI calls.
      op.set_manufactured_forcing({});
      op.apply_explicit(state,result,0);
      if(result.linfty_norm()>1e-4)
        throw std::runtime_error("Operator could not recover after collective error");
      Transport transport(mechanism,gas);
      parallel::collective([&] { transport.load(argv[2]); });
      for(auto method:{ViscousMethod::sipg,ViscousMethod::br2})
        {
          DGOperator diffusion(gas,boundary,1,2*parallel::size()+1,0,1,FluxType::lf,
                               .05,10,true,&transport,method,TransportBoundary::zero_flux);
          DGOperator::Vector original,changed,full0,full1,local0,local1;
          const unsigned int target=parallel::size()>1?3:1;
          diffusion.project_initial(original,[&](double) { return U; });
          diffusion.project_initial(changed,[&](double x) {
            const unsigned int cell=static_cast<unsigned int>(x*diffusion.global_n_cells());
            return gas.conservative(1,0,800+(cell==target?.01:0),Y);
          });
          diffusion.apply_diffusion(original,full0,true);
          diffusion.apply_diffusion(changed,full1,true);
          diffusion.apply_diffusion(original,local0,true,target);
          diffusion.apply_diffusion(changed,local1,true,target);
          full1-=full0; local1-=local0; local1-=full1;
          if(local1.linfty_norm()>1e-8*std::max(1.0,full1.linfty_norm()))
            throw std::runtime_error("Localized diffusion probe misses an off-rank cell");
        }
      std::cout<<"MPI reductions, collective error recovery and off-rank diffusion PASS ranks="
               <<parallel::size()<<'\n';
    }
  catch(const std::exception &e)
    { std::cerr<<e.what()<<'\n'; return 1; }
}
