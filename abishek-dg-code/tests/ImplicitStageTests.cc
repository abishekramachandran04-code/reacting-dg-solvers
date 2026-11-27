#include "DGOperator.h"
#include "IMEXARK3.h"
#include "Limiter.h"
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/grid/grid_generator.h>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>

using namespace reactive;
using Vector=DGOperator::Vector;
namespace
{
constexpr double pi=3.14159265358979323846;
State mixture()
{ return {0.02,0.001,0.001,0.21,0.001,0.01,0.001,0.001,0.001,0.754}; }

void require(bool condition,const std::string &message)
{ if(!condition) throw std::runtime_error(message); }

// Independent FESystem/FEValues oracle for the cached scalar reference basis.
// This detects scalar-component ordering and physical-gradient scaling errors.
void check_basis(const Physics &gas,const CharacteristicBoundary &bc)
{
  for(unsigned int p=0;p<=6;++p)
    {
      DGOperator op(gas,bc,p,3,0,0.003,FluxType::lf,0.05,10,true);
      dealii::Triangulation<1> mesh;
      dealii::GridGenerator::subdivided_hyper_cube(mesh,3,0,0.003);
      dealii::FESystem<1> fe(dealii::FE_DGQ<1>(p),op.n_components());
      dealii::DoFHandler<1> handler(mesh);
      handler.distribute_dofs(fe);
      Vector state(op.n_dofs());
      for(unsigned int i=0;i<state.size();++i) state[i]=2+std::sin(0.13*i);
      const dealii::QGauss<1> quadrature(2*p+4);
      dealii::FEValues<1> values(fe,quadrature,dealii::update_values|
        dealii::update_JxW_values);
      std::vector<double> points={0,0.17,0.5,0.73,1};
      for(const auto &point:quadrature.get_points()) points.push_back(point[0]);
      for(const auto &point:fe.base_element(0).get_unit_support_points())
        points.push_back(point[0]);
      unsigned int j=0;
      for(const auto &cell:handler.active_cell_iterators())
        {
          std::vector<dealii::types::global_dof_index> ids(fe.n_dofs_per_cell());
          cell->get_dof_indices(ids);
          for(double xi:points)
            {
              State reference(op.n_components(),0),gradient(reference);
              for(unsigned int i=0;i<ids.size();++i)
                {
                  const unsigned int k=fe.system_to_component_index(i).first;
                  reference[k]+=state[ids[i]]*fe.shape_value_component(i,dealii::Point<1>(xi),k);
                  gradient[k]+=state[ids[i]]*
                    fe.shape_grad_component(i,dealii::Point<1>(xi),k)[0]/cell->measure();
                }
              const auto cached=op.sample(state,j,xi),cached_gradient=op.sample_gradient(state,j,xi);
              for(unsigned int k=0;k<reference.size();++k)
                {
                  require(std::abs(cached[k]-reference[k])<1e-10,"Cached FE value mismatch");
                  require(std::abs(cached_gradient[k]-gradient[k])<
                    1e-7*std::max(1.0,std::abs(gradient[k])),"Cached FE gradient mismatch");
                }
            }
          values.reinit(cell);
          State reference_mean(op.n_components(),0);
          for(unsigned int q=0;q<quadrature.size();++q)
            for(unsigned int i=0;i<ids.size();++i)
              {
                const unsigned int k=fe.system_to_component_index(i).first;
                reference_mean[k]+=values.JxW(q)/cell->measure()*state[ids[i]]*
                  values.shape_value_component(i,q,k);
              }
          const auto cached_mean=op.mean(state,j);
          for(unsigned int k=0;k<reference_mean.size();++k)
            require(std::abs(cached_mean[k]-reference_mean[k])<1e-10,"Cached cell mean mismatch");
          ++j;
        }
      std::cout<<"cached_FE degree="<<p<<" PASS\n";
    }
}

void check_probe(const Physics &gas,const Transport &transport)
{
  State Y(10,0); Y[0]=0.02; Y[3]=0.21; Y.back()=0.77;
  const State U=gas.conservative(0.2,1,gas.min_temperature(),Y);
  State a(U.size(),0),b(a);
  a[4]=1; b[4]=-1; b[7]=1; // H cancels, OH remains; both directions cross zero.
  const auto directional=[&](const State &direction)
    {
      constexpr double epsilon=1e-9;
      State plus=U,minus=U,gradient(U.size(),0);
      gradient[2]=10;
      for(unsigned int i=0;i<U.size();++i)
        { plus[i]+=epsilon*direction[i]; minus[i]-=epsilon*direction[i]; }
      State sp=gas.chemistry(plus,true),sm=gas.chemistry(minus,true);
      const auto gp=transport.evaluate(plus,gradient,true).G;
      const auto gm=transport.evaluate(minus,gradient,true).G;
      State result(2*U.size());
      for(unsigned int i=0;i<U.size();++i)
        {
          result[i]=(sp[i]-sm[i])/(2*epsilon);
          result[U.size()+i]=(gp[i]-gm[i])/(2*epsilon);
        }
      return result;
    };
  State ab=a;
  for(unsigned int i=0;i<ab.size();++i) ab[i]+=b[i];
  const auto da=directional(a),db=directional(b),dab=directional(ab);
  double error=0,scale=1;
  for(unsigned int i=0;i<da.size();++i)
    {
      error=std::max(error,std::abs(dab[i]-da[i]-db[i]));
      scale=std::max({scale,std::abs(dab[i]),std::abs(da[i]),std::abs(db[i])});
    }
  require(error/scale<2e-4,"Probe derivative is not linear at zero species/300 K");
  State negative=U; negative[4]=-1e-8;
  require(!gas.admissible(negative),"Physical evaluation accepted a negative species");
  State below=U; below[2]-=1;
  require(!gas.admissible(below),"Physical evaluation accepted temperature below NASA range");
  std::cout<<"probe_linearity relative_error="<<error/scale<<" PASS\n";
}

void stage_residual(const DGOperator &op,const Vector &known,const Vector &state,
                    double alpha,Vector &residual)
{
  Vector source;
  op.apply_implicit(state,source,true);
  residual.reinit(known.size());
  for(unsigned int i=0;i<known.size();++i)
    residual[i]=(state[i]-known[i]-alpha*source[i])/std::max(1.0,std::abs(known[i]));
}

// Small-mesh oracle: assemble EVERY global column and invert a dense Jacobian.
// This deliberately differs from the production directional Newton-GMRES path.
Vector dense_reference(const DGOperator &op,const Vector &known,double alpha)
{
  Vector state=known,r;
  stage_residual(op,known,state,alpha,r);
  for(unsigned int iteration=0;iteration<30 && r.linfty_norm()>1e-12;++iteration)
    {
      dealii::FullMatrix<double> matrix(known.size(),known.size());
      for(unsigned int column=0;column<known.size();++column)
        {
          const double scale=std::max(1.0,std::abs(known[column]));
          constexpr double epsilon=1e-7;
          Vector trial=state,perturbed;
          trial[column]+=epsilon*scale;
          stage_residual(op,known,trial,alpha,perturbed);
          for(unsigned int row=0;row<known.size();++row)
            matrix(row,column)=(perturbed[row]-r[row])/epsilon;
        }
      matrix.gauss_jordan();
      Vector delta(known.size()),rhs=r;
      rhs*=-1; matrix.vmult(delta,rhs);
      bool accepted=false;
      for(double damping=1;damping>=1.0/4096;damping*=0.5)
        {
          Vector trial=state,trial_r;
          for(unsigned int i=0;i<known.size();++i)
            trial[i]+=damping*std::max(1.0,std::abs(known[i]))*delta[i];
          try
            {
              stage_residual(op,known,trial,alpha,trial_r);
              if(trial_r.linfty_norm()<r.linfty_norm())
                { state=trial; r=trial_r; accepted=true; break; }
            }
          catch(const std::exception &) {}
        }
      require(accepted,"Dense reference Newton line search failed");
    }
  require(r.linfty_norm()<=1e-12,"Dense reference Newton did not converge");
  return state;
}

void check_stages(const Physics &gas,const Transport &transport)
{
  for(const auto method:{ViscousMethod::none,ViscousMethod::sipg,ViscousMethod::br2})
    for(unsigned int p:{1u,2u,4u})
      for(bool periodic:{true,false})
        for(bool hot:{false,true})
          {
            const double length=0.0004,temperature=hot?1100:600,alpha=hot?1e-9:2e-6;
            const State U=gas.conservative(0.2,2,temperature,mixture());
            CharacteristicBoundary bc(gas,U,U);
            DGOperator op(gas,bc,p,2,0,length,FluxType::hllc,0.05,10,periodic,
              method==ViscousMethod::none?nullptr:&transport,method,
              TransportBoundary::inlet_outlet);
            Vector known,stage;
            op.project_initial(known,[&](double x)
              {
                const double s=std::sin(2*pi*x/length);
                State Y=mixture(); Y[0]+=0.001*s; Y[3]-=0.001*s;
                return gas.conservative(0.2*(1+0.02*s),2+0.2*s,
                  temperature+5*std::cos(2*pi*x/length),Y);
              });
            const Vector reference=dense_reference(op,known,alpha);
            op.solve_implicit_stage(known,stage,alpha);
            Vector residual;
            stage_residual(op,known,stage,alpha,residual);
            double difference=0;
            for(unsigned int i=0;i<known.size();++i)
              difference=std::max(difference,std::abs(stage[i]-reference[i])/
                std::max(1.0,std::abs(known[i])));
            require(difference<2e-8,"Newton-GMRES differs from dense Newton reference");
            require(residual.linfty_norm()<2e-9,"Implicit stage residual is too large");
            // The reported root must also satisfy the physical residual,
            // rather than relying on the numerical probe continuation.
            Vector physical_source;
            op.apply_implicit(stage,physical_source);
            double physical_residual=0;
            for(unsigned int i=0;i<known.size();++i)
              physical_residual=std::max(physical_residual,
                std::abs(stage[i]-known[i]-alpha*physical_source[i])/
                std::max(1.0,std::abs(known[i])));
            require(physical_residual<2e-9,"Stage solves only the continued numerical residual");
            const auto stats=op.implicit_statistics();
            op.solve_implicit_stage(known,stage,alpha,true);
            require(op.implicit_statistics().preconditioner_builds==1,
                    "Preconditioner rebuilt despite requested stage reuse");
            std::cout<<"stage method="<<static_cast<int>(method)<<" degree="<<p
                     <<" periodic="<<periodic<<" hot="<<hot
                     <<" residual="<<residual.linfty_norm()
                     <<" dense_difference="<<difference<<" newton="<<stats.newton_iterations
                     <<" gmres="<<stats.gmres_iterations<<" PASS\n";
          }
}

void check_ark(const Physics &gas,const Transport &transport)
{
  const State U=gas.conservative(0.2,2,1100,mixture());
  CharacteristicBoundary bc(gas,U,U);
  DGOperator op(gas,bc,2,3,0,0.003,FluxType::lf,0.05,10,true,&transport,
    ViscousMethod::sipg,TransportBoundary::zero_flux);
  Limiter limiter(op,false,0.05);
  IMEXARK3 integrator(op,limiter);
  Vector state;
  op.project_initial(state,[&](double){return U;});
  for(unsigned int step=0;step<2;++step)
    {
      integrator.step(state,step*1e-9,1e-9);
      require(integrator.last_step_statistics().implicit.preconditioner_builds==1,
              "ARK did not build one preconditioner for all three implicit stages");
      for(unsigned int cell=0;cell<op.n_cells();++cell)
        {
          const auto avg=op.mean(state,cell);
          require(std::abs(avg[0]-U[0])<1e-10,"ARK uniform reaction changed density");
          require(std::abs(avg[1]-U[1])<1e-10,"ARK uniform reaction changed momentum");
          require(std::abs(avg[2]-U[2])<1e-7,"ARK uniform reaction changed total energy");
        }
    }
  std::cout<<"ARK_register_reuse_and_conservation PASS\n";
}
}

int main(int argc,char **argv)
{
  try
    {
      require(argc==3,"Expected mechanism and transport paths");
      Mechanism mechanism; mechanism.load(argv[1]);
      Physics gas(mechanism);
      Transport transport(mechanism,gas); transport.load(argv[2]);
      const State U=gas.conservative(0.2,2,600,mixture());
      CharacteristicBoundary bc(gas,U,U);
      std::cout<<std::setprecision(12);
      check_basis(gas,bc); check_probe(gas,transport);
      check_stages(gas,transport); check_ark(gas,transport);
      std::cout<<"Implicit solver regression tests passed\n";
    }
  catch(const std::exception &e)
    { std::cerr<<"FAIL: "<<e.what()<<'\n'; return 1; }
}
