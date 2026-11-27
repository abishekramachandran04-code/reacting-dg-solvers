#include "TimeIntegrator.h"
#include "Limiter.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>

using namespace reactive;
namespace {
void require(bool test,const std::string &message) {
#ifdef REACTIVE_WITH_MPI
  test=parallel::all(test);
#endif
  if(!test)throw std::runtime_error(message);
}
double maximum(double x) {
#ifdef REACTIVE_WITH_MPI
  return parallel::maximum(x);
#else
  return x;
#endif
}
double total(double x) {
#ifdef REACTIVE_WITH_MPI
  return parallel::sum(x);
#else
  return x;
#endif
}
double difference(const DGOperator::Vector &a,const DGOperator::Vector &b) {
  double error=0;for(unsigned i=0;i<a.size();++i)error=std::max(error,std::abs(a[i]-b[i])/std::max({1.,std::abs(a[i]),std::abs(b[i])}));return maximum(error);
}
double state_difference(const State &a,const State &b) {
  double error=0;for(unsigned k=0;k<a.size();++k)error=std::max(error,std::abs(a[k]-b[k])/std::max({1.,std::abs(a[k]),std::abs(b[k])}));return error;
}
double pressure_rate(const Physics &gas,const State &U,const State &rate) {
  const auto v=gas.primitive(U);double de=rate[2]-v.u*rate[1]+.5*v.u*v.u*rate[0],sumR=0,last=rate[0];
  for(unsigned k=0;k<v.Y.size();++k) {
    const double dq=k+1<v.Y.size()?rate[3+k]:last;if(k+1<v.Y.size())last-=dq;
    de-=gas.species_internal_energy(k,v.T)*dq;sumR+=gas.species_gas_constant(k)*dq;
  }
  return v.R/v.cv*de+v.T*sumR;
}
}
int main(int argc,char **argv) {
#ifdef REACTIVE_WITH_MPI
  parallel::Session mpi(argc,argv);
#endif
  try {
    require(argc>=2,"Supply a Cantera NASA-7 mechanism");Mechanism mechanism;mechanism.load(argv[1]);
    Physics gas(mechanism,false),reacting(mechanism,true);
    State Y(mechanism.n_species(),0);int hydrogen=-1,oxygen=-1;
    for(unsigned k=0;k<Y.size();++k) {
      if(mechanism.all_species()[k].name=="H2")hydrogen=k;
      if(mechanism.all_species()[k].name=="O2")oxygen=k;
    }
    require(hydrogen>=0 && oxygen>=0,"Need H2/O2 in test mechanism");
    Y[hydrogen]=.025;Y[oxygen]=.2;Y.back()=1-.225;
    const auto U=gas.conservative_from_pressure(.3,20,1e5,Y);
    IhmeFlux model(gas,mechanism,.25);const auto frozen=model.freeze(U);
    const auto roundtrip=model.physical_state(model.ghost_energy(U,frozen),frozen);
    for(unsigned k=0;k<U.size();++k)require(std::abs(roundtrip[k]-U[k])<1e-10*std::max(1.,std::abs(U[k])),"Effective energy round trip failed");
    IhmeStatistics stat;
    const auto R=gas.conservative_from_pressure(.03,20,1e4,Y);
    const auto face=model.face(U,R,frozen,model.freeze(R),false,stat);
    const auto common=gas.numerical_flux(U,R,FluxType::hllc,.05,10);
    const double hllc_error=std::max(state_difference(face.first,common),state_difference(face.second,common));
    std::cout<<"fallback HLLC scaled difference="<<hllc_error<<" conservative_faces="<<stat.conservative_faces<<'\n';
    require(hllc_error<1e-10 && stat.conservative_faces==1,"Shock switch must reuse existing HLLC flux within EOS inversion tolerance");
    const auto Lrare=gas.conservative(.3,-10000,1000,Y),Rrare=gas.conservative(.3,10000,1000,Y);
    stat={};const auto rare=model.face(Lrare,Rrare,model.freeze(Lrare),model.freeze(Rrare),false,stat);
    const auto lf=gas.numerical_flux(Lrare,Rrare,FluxType::lf,.05,10);
    const double lf_error=std::max(state_difference(rare.first,lf),state_difference(rare.second,lf));
    require(lf_error<1e-10 && stat.invalid_fallback_faces==1,"Ihme -> existing HLLC -> LF fallback failed");
    CharacteristicBoundary boundary(gas,U,U);
    const auto make=[&](const Physics &physics,unsigned p,FluxType flux,Reconstruction reconstruction) {
      auto op=std::make_unique<DGOperator>(physics,boundary,p,8,0,1,flux,.05,10,true);
      IhmeSettings settings;settings.reconstruction=reconstruction;op->configure_ihme(mechanism,settings);return op;
    };
    auto old=make(gas,3,FluxType::hllc,Reconstruction::conservative);
    auto dg=make(gas,3,FluxType::ihme_hybrid,Reconstruction::ihme_pressure);
    const auto load=[&](DGOperator &op,DGOperator::Vector &state,bool uniform) {
      op.project_initial(state,[&](double){return U;});
      for(unsigned j=0;j<op.n_cells();++j) {
        std::vector<State> nodes(op.degree()+1);
        for(unsigned a=0;a<nodes.size();++a) {
          const double x=op.x_left(j)+(op.x_right(j)-op.x_left(j))*op.ihme_reference_nodes()[a];
          State composition=Y;
          if(!uniform) {composition[hydrogen]=.025+.014*std::sin(2*3.141592653589793*x);composition.back()=1-composition[hydrogen]-.2;}
          else {
            for(unsigned k=0;k+1<composition.size();++k)if(int(k)!=hydrogen && int(k)!=oxygen)composition[k]=1e-5;
            composition.back()=1;for(unsigned k=0;k+1<composition.size();++k)composition.back()-=composition[k];
          }
          nodes[a]=gas.conservative_from_pressure(.3,20,1e5,composition);
        }
        op.ihme_set_cell_nodes(state,j,nodes,false);
      }
    };
    DGOperator::Vector a,b;load(*old,a,false);load(*dg,b,false);
    double raw_error=0,reconstructed_error=0;
    for(unsigned j=0;j<dg->n_cells();++j)for(unsigned q=0;q<=32;++q) {
      raw_error=std::max(raw_error,std::abs(gas.primitive(old->sample(a,j,q/32.)).p-1e5));
      reconstructed_error=std::max(reconstructed_error,std::abs(gas.primitive(dg->sample(b,j,q/32.)).p-1e5));
    }
    raw_error=maximum(raw_error);reconstructed_error=maximum(reconstructed_error);
    require(reconstructed_error<1e-5,"Pressure reconstruction did not preserve a material equilibrium");
    // Derivative must agree with the actual reconstructed state, for BR2.
    const auto grad=dg->sample_gradient(b,0,.43),left=dg->sample(b,0,.43-1e-6),right=dg->sample(b,0,.43+1e-6);
    const double spacing=2e-6*(dg->x_right(0)-dg->x_left(0));
    for(unsigned k=0;k<grad.size();++k)
      require(std::abs((right[k]-left[k])/spacing-grad[k])<1e-5*std::max(1.,std::abs(grad[k])),"Reconstructed derivative inconsistency");
    DGOperator::Vector ra,rb;old->apply_explicit(a,ra,0);dg->apply_explicit(b,rb,0);
    double original_dp=0,ihme_dp=0;
    for(unsigned j=0;j<dg->n_cells();++j) {
      const auto ua=old->ihme_cell_nodes(a,j),ub=dg->ihme_cell_nodes(b,j),rates_a=old->ihme_cell_nodes(ra,j),rates_b=dg->ihme_cell_nodes(rb,j);
      for(unsigned q=0;q<ua.size();++q) {
        original_dp=std::max(original_dp,std::abs(pressure_rate(gas,ua[q],rates_a[q])));
        ihme_dp=std::max(ihme_dp,std::abs(pressure_rate(gas,ub[q],rates_b[q])));
      }
    }
    original_dp=maximum(original_dp);ihme_dp=maximum(ihme_dp);
    require(ihme_dp<std::max(.01,original_dp*1e-5),"Fluid energy relaxation does not preserve pressure-equilibrium tangent");
    Limiter none_old(*old,false,.15),none_new(*dg,false,.15);
    TimeIntegrator rk_old(*old,none_old,TimeMethod::lserk2),rk_new(*dg,none_new,TimeMethod::lserk2);
    const auto energy=[&](const DGOperator &op,const DGOperator::Vector &state) {
      double sum=0;for(unsigned j=0;j<op.n_cells();++j)sum+=op.mean(state,j)[2]*(op.x_right(j)-op.x_left(j));return total(sum);
    };
    const double initial_energy=energy(*dg,b);double energy_change=0;
    for(unsigned step=0;step<5;++step) {
      rk_old.step(a,step*1e-7,1e-7);rk_new.step(b,step*1e-7,1e-7);
      energy_change+=total(rk_new.last_step_statistics().numerical_energy_change);
    }
    const double energy_balance=std::abs(energy(*dg,b)-initial_energy-energy_change)/std::max(1.,std::abs(initial_energy));
    require(energy_balance<1e-10,"Quasi-conservative energy defect accounting failed");
    double final_pressure_error=0;
    for(unsigned j=0;j<dg->n_cells();++j)for(unsigned q=0;q<=16;++q)
      final_pressure_error=std::max(final_pressure_error,std::abs(gas.primitive(dg->sample(b,j,q/16.)).p-1e5));
    final_pressure_error=maximum(final_pressure_error);
    require(final_pressure_error<.01,"Five-step moving-contact pressure error too large");
    // The complete operator must agree with conservative HLLC in shock cells,
    // including switches located exactly on an MPI partition interface.
    DGOperator::Vector sa,sb;load(*old,sa,true);load(*dg,sb,true);
    for(unsigned j=0;j<dg->n_cells();++j) {
      const auto state=(dg->x_left(j)+dg->x_right(j))*.5<.5?U:R;
      old->ihme_set_cell_nodes(sa,j,std::vector<State>(4,state),false);
      dg->ihme_set_cell_nodes(sb,j,std::vector<State>(4,state),false);
    }
    old->apply_explicit(sa,ra,0);dg->apply_explicit(sb,rb,0);
    double scale=1,error=0;
    for(unsigned i=0;i<ra.size();++i){scale=std::max(scale,std::abs(ra[i]));error=std::max(error,std::abs(ra[i]-rb[i]));}
    const double shock_error=maximum(error)/maximum(scale);
    require(shock_error<1e-10,"Conservative shock operator/faces differ across partition");
    // Whole-polynomial WENO is degree generic and must preserve all cell means.
    double mean_error=0;
    for(unsigned p=1;p<=4;++p) {
      auto op=make(gas,p,FluxType::hllc,Reconstruction::conservative);DGOperator::Vector state;load(*op,state,false);
      std::vector<State> before;for(unsigned j=0;j<op->n_cells();++j)before.push_back(op->mean(state,j));
      Limiter limiter(*op,true,-1,LimiterMethod::ihme_weno);limiter.apply(state,0);
      require(limiter.statistics().troubled_cells==op->n_cells(),"Ihme WENO smoke did not exercise every cell");
      for(unsigned j=0;j<op->n_cells();++j) {
        const auto after=op->mean(state,j);
        for(unsigned k=0;k<after.size();++k)mean_error=std::max(mean_error,std::abs(after[k]-before[j][k])/std::max(1.,std::abs(before[j][k])));
      }
    }
    mean_error=maximum(mean_error);require(mean_error<1e-10,"Ihme WENO changed a cell average");
    // Physical chemistry residual is unmodified, including reconstruction mode.
    auto chem_old=make(reacting,2,FluxType::hllc,Reconstruction::conservative);
    auto chem_new=make(reacting,2,FluxType::ihme_hybrid,Reconstruction::ihme_pressure);
    DGOperator::Vector ca,cb;load(*chem_old,ca,true);load(*chem_new,cb,true);
    chem_old->apply_chemistry(ca,ra);chem_new->apply_chemistry(cb,rb);
    double activity=0;for(double value:ra)activity=std::max(activity,std::abs(value));activity=maximum(activity);
    require(activity>1,"Uniform chemistry test must have nontrivial reactions");
    const double source_error=difference(ra,rb);require(source_error<1e-10,"Cantera chemistry residual changed");
    double chemistry_step_error=0;
    for(const auto method:{TimeMethod::lserk2,TimeMethod::imex}) {
      load(*chem_old,ca,true);load(*chem_new,cb,true);
      Limiter lo(*chem_old,false,.15),ln(*chem_new,false,.15);
      TimeIntegrator to(*chem_old,lo,method),tn(*chem_new,ln,method);
      for(unsigned step=0;step<5;++step) {to.step(ca,step*1e-10,1e-10);tn.step(cb,step*1e-10,1e-10);}
      chemistry_step_error=std::max(chemistry_step_error,difference(ca,cb));
    }
    require(chemistry_step_error<1e-9,"Uniform chemistry evolution changed");
    Transport transport(mechanism,reacting);
    DGOperator diffusion(reacting,boundary,2,8,0,1,FluxType::ihme_hybrid,.05,10,true,&transport,ViscousMethod::br2);
    IhmeSettings ds;ds.reconstruction=Reconstruction::ihme_pressure;diffusion.configure_ihme(mechanism,ds);
    DGOperator::Vector probe;load(diffusion,probe,true);
    auto probe_nodes=diffusion.ihme_cell_nodes(probe,0);unsigned trace=0;
    while(int(trace)==hydrogen || int(trace)==oxygen)++trace;
    probe_nodes[1][3+trace]=-1e-12*probe_nodes[1][0];diffusion.ihme_set_cell_nodes(probe,0,probe_nodes,false);
    diffusion.apply_diffusion(probe,rb,true);
    for(double value:rb)require(std::isfinite(value),"Signed BR2 Jacobian probe is nonfinite");
    load(diffusion,probe,true);Limiter no_diffusion_limiter(diffusion,false,.15);
    TimeIntegrator coupled(diffusion,no_diffusion_limiter,TimeMethod::imex,ImplicitSplit::coupled);
    for(unsigned step=0;step<5;++step)coupled.step(probe,step*1e-10,1e-10);
    std::cout<<std::setprecision(15)<<"PASS Ihme face fallback, pressure reconstruction/gradient, five-step contact, degree-1..4 WENO means, unchanged chemistry\n"
      <<"raw_pressure_error="<<raw_error<<" reconstructed_pressure_error="<<reconstructed_error
      <<" old_dpdt="<<original_dp<<" ihme_dpdt="<<ihme_dp<<" five_step_pressure_error="<<final_pressure_error
      <<" weno_mean_error="<<mean_error<<" source_error="<<source_error<<" uniform_step_error="<<chemistry_step_error<<'\n';
    std::cout<<"shock_operator_error="<<shock_error<<" energy_accounting_error="<<energy_balance<<" chemical_activity="<<activity<<" coupled_BR2_smoke=PASS\n";
    if(argc>2) {
#ifdef REACTIVE_WITH_MPI
      const auto field=dg->gather_solution(b);if(parallel::rank()==0) {
      std::ofstream out(argv[2]);out<<std::setprecision(17)<<"x,rho,u,T,p\n";
      for(unsigned j=0;j<dg->global_n_cells();++j)for(unsigned n=0;n<=8;++n) {
        const auto v=gas.primitive(dg->sample_global(field,j,n/8.));
        out<<dg->global_x_left(j)+n/8.*dg->min_h()<<','<<v.rho<<','<<v.u<<','<<v.T<<','<<v.p<<'\n';
      }}
#else
      std::ofstream out(argv[2]);out<<std::setprecision(17)<<"x,rho,u,T,p\n";
      for(unsigned j=0;j<dg->n_cells();++j)for(unsigned n=0;n<=8;++n) {
        const auto v=gas.primitive(dg->sample(b,j,n/8.));
        out<<dg->x_left(j)+n/8.*dg->min_h()<<','<<v.rho<<','<<v.u<<','<<v.T<<','<<v.p<<'\n';
      }
#endif
    }
  } catch(const std::exception &e) {std::cerr<<"FAIL Ihme: "<<e.what()<<'\n';return 1;}
}
