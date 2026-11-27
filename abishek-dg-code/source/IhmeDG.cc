#include "DGOperator.h"
#include <deal.II/base/quadrature_lib.h>
#include <algorithm>
#include <limits>
#include <cantera/thermo/ThermoPhase.h>

namespace reactive {
State IhmeFlux::pressure_state(const State &state,double pressure,bool probe) const {
  State Y(formation.size());double remainder=1,R=0;
  for(unsigned k=0;k+1<Y.size();++k){Y[k]=state[3+k]/state[0];remainder-=Y[k];}Y.back()=remainder;
  const double u=state[1]/state[0];
  if(!probe) {
    double sum=0;
    for(double &y:Y) {
      if(y < -1e-12)throw std::runtime_error("Negative species in pressure reconstruction");
      y=std::max(0.,y);sum+=y;
    }
    for(double &y:Y)y/=sum;
    State result=state;result[2]=gas.conservative_from_pressure(state[0],u,pressure,Y)[2];return result;
  }
  for(unsigned k=0;k<Y.size();++k)R+=Y[k]*gas.species_gas_constant(k);
  mechanism.set_TDY(pressure/(state[0]*R),state[0],Y,true);
  State result=state;result[2]=state[0]*(mechanism.thermo().intEnergy_mass()+.5*u*u);return result;
}
void DGOperator::configure_ihme(const Mechanism &mechanism,const IhmeSettings &settings) {
  ihme_settings=settings;
  ihme=std::make_unique<IhmeFlux>(physics,mechanism,settings.pressure_switch);
}
const IhmeFlux &DGOperator::ihme_model() const {
  if(!ihme) throw std::runtime_error("Configure Ihme numerical options with the current Mechanism first");
  return *ihme;
}
State DGOperator::ihme_neighbor_sample(const Vector &u,unsigned j,unsigned side,double xi,double t) const {
#ifdef REACTIVE_WITH_MPI
  return neighbor_sample(u,j,side,xi,t);
#else
  if(side==0 && j>0)return sample(u,j-1,xi);
  if(side==1 && j+1<n_cells())return sample(u,j+1,xi);
  if(periodic)return sample(u,side==0?n_cells()-1:0,xi);
  return boundary_ghost(u,side,t);
#endif
}
std::vector<State> DGOperator::ihme_cell_nodes(const Vector &u,unsigned j) const {
  std::vector<State> nodes(p+1,State(nc));const auto &c=cell_data.at(j);
  for(unsigned a=0;a<=p;++a)for(unsigned k=0;k<nc;++k)
    nodes[a][k]=u[c.dofs[c.local[k][a]]];
  return nodes;
}
void DGOperator::ihme_set_cell_nodes(Vector &u,unsigned j,const std::vector<State> &nodes,bool preserve) const {
  if(nodes.size()!=p+1)throw std::runtime_error("Ihme node count mismatch");
  const auto average=mean(u,j);const auto &c=cell_data.at(j);
  for(unsigned a=0;a<=p;++a)for(unsigned k=0;k<nc;++k)
    u[c.dofs[c.local[k][a]]]=nodes[a][k];
  if(preserve) {
    const auto after=mean(u,j);
    for(unsigned a=0;a<=p;++a)for(unsigned k=0;k<nc;++k)
      u[c.dofs[c.local[k][a]]]+=average[k]-after[k];
  }
}
State DGOperator::pressure_reconstruct(const std::vector<State> &nodes,const State &shape,
                                       const State &gradient,State raw,bool derivative) const {
  State pn(nodes.size());double low=std::numeric_limits<double>::infinity(),high=0;
  for(unsigned a=0;a<nodes.size();++a) {
    pn[a]=physics.primitive(nodes[a],ihme_probe?1e-4:1e-12,ihme_probe).p;low=std::min(low,pn[a]);high=std::max(high,pn[a]);
  }
  // Preserve the conservative polynomial inside a pressure discontinuity.
  if((high-low)/low>ihme_settings.pressure_switch)return raw;
  double pressure=pn[0],px=0;
  for(unsigned a=1;a<pn.size();++a) {
    pressure+=(pn[a]-pn[0])*shape[a];px+=(pn[a]-pn[0])*gradient[a];
  }
  State state(nc,0);
  for(unsigned k=0;k<nc;++k) {
    state[k]=nodes[0][k];
    for(unsigned a=1;a<nodes.size();++a)state[k]+=(nodes[a][k]-nodes[0][k])*shape[a];
  }
  State Y(nc-2);double remainder=1;
  for(unsigned k=0;k+1<Y.size();++k){Y[k]=state[3+k]/state[0];remainder-=Y[k];}Y.back()=remainder;
  const auto actual=ihme_model().pressure_state(state,pressure,ihme_probe);
  if(!derivative)return actual;
  const auto v=physics.primitive(actual,ihme_probe?1e-4:1e-12,ihme_probe);double sumR=0,sumE=0,dq_last=raw[0];
  for(unsigned k=0;k<Y.size();++k) {
    const double dq=k+1<Y.size()?raw[3+k]:dq_last;
    if(k+1<Y.size())dq_last-=dq;
    sumR+=physics.species_gas_constant(k)*dq;
    sumE+=physics.species_internal_energy(k,v.T)*dq;
  }
  const double Tx=(px-v.T*sumR)/(v.rho*v.R);
  raw[2]=sumE+v.rho*v.cv*Tx+v.u*raw[1]-.5*v.u*v.u*raw[0];
  return raw;
}
void DGOperator::apply_ihme_explicit(const Vector &u,Vector &result,double time) const {
  const auto &model=ihme_model();
#ifdef REACTIVE_WITH_MPI
  exchange_halos(u);
#endif
  std::vector<IhmeFlux::Frozen> frozen(n_cells());std::vector<bool> shock(n_cells(),false);
  const auto prepare=[&] {
  for(unsigned j=0;j<n_cells();++j) {
    const auto center=mean(u,j);
    const auto nodes=ihme_cell_nodes(u,j);double lo=1e100,hi=0,pressure_mean=0;
    for(unsigned a=0;a<nodes.size();++a) {
      const double pressure=physics.primitive(nodes[a]).p;
      lo=std::min(lo,pressure);hi=std::max(hi,pressure);pressure_mean+=mean_weights[a]*pressure;
    }
    for(unsigned side=0;side<2;++side) {
      const auto next=ihme_neighbor_sample(u,j,side,side==0?1:0,time);
      const double neighbor_pressure=physics.primitive(next).p;
      if(std::abs(pressure_mean-neighbor_pressure)/std::min(pressure_mean,neighbor_pressure)>ihme_settings.pressure_switch)shock[j]=true;
    }
    shock[j]=shock[j] || (hi-lo)/lo>ihme_settings.pressure_switch;
    // A failed numerical reference also takes the existing conservative route.
    // No frozen thermodynamic coefficient is used in a conservative cell.
    if(!shock[j])try {frozen[j]=model.freeze(model.pressure_state(center,pressure_mean));}
      catch(const std::exception &) {shock[j]=true;}
  }
  };
  int neighbor_shock[2]={0,0};
#ifdef REACTIVE_WITH_MPI
  parallel::collective(prepare);
  if(parallel::size()>1) {
    int send[2]={shock.front()?1:0,shock.back()?1:0};
    std::array<MPI_Request,4> requests;
    MPI_Irecv(&neighbor_shock[0],1,MPI_INT,neighbor_rank[0],411,MPI_COMM_WORLD,&requests[0]);
    MPI_Irecv(&neighbor_shock[1],1,MPI_INT,neighbor_rank[1],410,MPI_COMM_WORLD,&requests[1]);
    MPI_Isend(&send[0],1,MPI_INT,neighbor_rank[0],410,MPI_COMM_WORLD,&requests[2]);
    MPI_Isend(&send[1],1,MPI_INT,neighbor_rank[1],411,MPI_COMM_WORLD,&requests[3]);
    MPI_Waitall(requests.size(),requests.data(),MPI_STATUSES_IGNORE);
  } else if(periodic) {neighbor_shock[0]=shock.back();neighbor_shock[1]=shock.front();}
  parallel::collective([&] {
#else
  prepare();
  if(periodic) {neighbor_shock[0]=shock.back();neighbor_shock[1]=shock.front();}
#endif
  ihme_stats={};result.reinit(n_dofs());
  auto &rhs=explicit_rhs;
  for(auto &cell:rhs)for(auto &row:cell)std::fill(row.begin(),row.end(),0);
  std::vector<State> base_energy(n_cells(),State(p+1,0));
  for(unsigned j=0;j<n_cells();++j) {
    for(unsigned n=0;n<volume_quadrature.size();++n) {
      State U;sample_basis(u,j,volume_basis[n],U);
      const auto physical=physics.physical_flux(U);
      const auto F=shock[j]?physical:model.volume_flux(U,frozen[j]);
      for(unsigned k=0;k<nc;++k)for(unsigned a=0;a<=p;++a)
        rhs[j][k][a]+=volume_quadrature.weight(n)*F[k]*volume_basis[n].gradients[a];
      for(unsigned a=0;a<=p;++a)
        base_energy[j][a]+=volume_quadrature.weight(n)*physical[2]*volume_basis[n].gradients[a];
      if(manufactured_forcing)throw std::runtime_error("Manufactured forcing with Ihme needs transformed energy forcing");
    }
  }
  const auto add=[&](unsigned j,unsigned side,const State &F,double physical_energy) {
    const double sign=side==0?1:-1;
    for(unsigned a=0;a<=p;++a) {
      for(unsigned k=0;k<nc;++k)rhs[j][k][a]+=sign*face_basis[side].values[a]*F[k];
      base_energy[j][a]+=sign*face_basis[side].values[a]*physical_energy;
    }
  };
  for(unsigned j=0;j+1<n_cells();++j) {
    const auto L=sample(u,j,1),R=sample(u,j+1,0);
    const auto pair=model.face(L,R,frozen[j],frozen[j+1],shock[j]||shock[j+1],ihme_stats);
    const double base=physics.numerical_flux(L,R,FluxType::hllc,.05,10)[2];
    add(j,1,pair.first,base);add(j+1,0,pair.second,base);
  }
  for(unsigned side=0;side<2;++side) {
    const unsigned j=side==0?0:n_cells()-1;
    const auto inside=sample(u,j,side),outside=ihme_neighbor_sample(u,j,side,side==0?1:0,time);
    IhmeFlux::Frozen neighbor_frozen;
    if(!shock[j] && !neighbor_shock[side])neighbor_frozen=model.freeze(outside);
    const auto L=side==0?outside:inside,R=side==0?inside:outside;
    const auto pair=model.face(L,R,side==0?neighbor_frozen:frozen[j],side==0?frozen[j]:neighbor_frozen,shock[j]||neighbor_shock[side],ihme_stats);
    add(j,side,side==0?pair.second:pair.first,physics.numerical_flux(L,R,FluxType::hllc,.05,10)[2]);
  }
  for(unsigned j=0;j<n_cells();++j) {
    add_mass_inverse(rhs[j],result,j);const auto &c=cell_data[j];
    if(shock[j])continue;
    for(unsigned a=0;a<=p;++a) {
      State U(nc),rate(nc);
      for(unsigned k=0;k<nc;++k) {U[k]=u[c.dofs[c.local[k][a]]];rate[k]=result[c.dofs[c.local[k][a]]];}
      const auto gradient=sample_gradient(u,j,reference_nodes[a]);
      const double ux=(gradient[1]-U[1]/U[0]*gradient[0])/U[0];
      const double relaxed=model.relaxed_energy_rate(U,rate,frozen[j],ux);
      double base=0;for(unsigned b=0;b<=p;++b)base+=c.inverse_mass(a,b)*base_energy[j][b];
      result[c.dofs[c.local[2][a]]]=relaxed;
      ihme_stats.energy_defect_rate+=(c.right-c.left)*mean_weights[a]*(relaxed-base);
    }
  }
#ifdef REACTIVE_WITH_MPI
  });
#endif
}
}
