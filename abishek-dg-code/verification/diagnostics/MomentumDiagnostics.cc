#include "MomentumDiagnostics.h"
#include <deal.II/base/quadrature_lib.h>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace diagnosis {
MomentumSplit::MomentumSplit(const DGOperator &o):op(o),
  volume(o.fluid_volume_quadrature()),
  nodes(o.degree()?dealii::Quadrature<1>(dealii::QGaussLobatto<1>(o.degree()+1)):
                    dealii::Quadrature<1>(dealii::QGauss<1>(1))),
  inverse_mass(o.degree()+1,o.degree()+1) {
  if(o.mass_matrix_type()!=MassMatrixType::exact || !positivity::is_aswin(o.correction_method()))
    throw std::runtime_error("Momentum split expects the exact-mass/Aswin diagnostic configuration");
  // Query the existing DG basis using unit nodal vectors. This avoids a
  // second basis implementation and requires no changes to production code.
  std::vector<Vector> unit(o.degree()+1);
  for(unsigned a=0;a<=o.degree();++a){
    unit[a].reinit(o.n_dofs());std::vector<State> values(o.degree()+1,State(o.n_components(),0));
    values[a][1]=1;o.diagnostic_set_nodes(unit[a],0,values);
  }
  const double h=o.x_right(0)-o.x_left(0);
  for(const auto &point:volume.get_points()){
    State gradient(o.degree()+1);
    for(unsigned a=0;a<=o.degree();++a)gradient[a]=h*o.sample_gradient(unit[a],0,point[0])[1];
    gradients.push_back(gradient);
  }
  for(unsigned side=0;side<2;++side){
    face_values[side].resize(o.degree()+1);
    for(unsigned a=0;a<=o.degree();++a)face_values[side][a]=o.sample(unit[a],0,double(side))[1];
  }
  const dealii::QGauss<1> mass(o.degree()+1);
  for(unsigned q=0;q<mass.size();++q){
    State values(o.degree()+1);
    for(unsigned a=0;a<=o.degree();++a)values[a]=o.sample(unit[a],0,mass.point(q)[0])[1];
    for(unsigned a=0;a<=o.degree();++a)for(unsigned b=0;b<=o.degree();++b)
      inverse_mass(a,b)+=mass.weight(q)*values[a]*values[b];
  }
  inverse_mass.gauss_jordan();
}

void MomentumSplit::apply(const Vector &u,const Vector &advection,double time,
                         Vector &convection,Vector &pressure,Vector &interface) const {
  op.exchange_halos(u);
  parallel::collective([&]{
    convection.reinit(op.n_dofs());pressure.reinit(op.n_dofs());interface.reinit(op.n_dofs());
    for(unsigned j=0;j<op.n_cells();++j){
      State cr(op.degree()+1,0),pr=cr;
      for(unsigned q=0;q<volume.size();++q){
        const auto U=op.sample(u,j,volume.point(q)[0]);const auto v=op.gas().primitive(U);
        for(unsigned a=0;a<=op.degree();++a){
          cr[a]+=volume.weight(q)*U[1]*v.u*gradients[q][a];
          pr[a]+=volume.weight(q)*v.p*gradients[q][a];
        }
      }
      for(unsigned side=0;side<2;++side){
        const auto U=op.sample(u,j,double(side));
        const auto V=op.neighbor_sample(u,j,side,double(1-side),time);
        const auto a=op.gas().primitive(U),b=op.gas().primitive(V);
        const double fc=.5*(U[1]*a.u+V[1]*b.u),fp=.5*(a.p+b.p),sign=side?-1.:1.;
        for(unsigned k=0;k<=op.degree();++k){
          cr[k]+=sign*face_values[side][k]*fc;pr[k]+=sign*face_values[side][k]*fp;
        }
      }
      std::vector<State> cn(op.degree()+1,State(op.n_components(),0)),pn=cn,rn=cn;
      const double h=op.x_right(j)-op.x_left(j);
      for(unsigned a=0;a<=op.degree();++a){
        for(unsigned b=0;b<=op.degree();++b){cn[a][1]+=inverse_mass(a,b)*cr[b]/h;pn[a][1]+=inverse_mass(a,b)*pr[b]/h;}
        rn[a][1]=op.sample(advection,j,nodes.point(a)[0])[1]-cn[a][1]-pn[a][1];
      }
      op.diagnostic_set_nodes(convection,j,cn);op.diagnostic_set_nodes(pressure,j,pn);op.diagnostic_set_nodes(interface,j,rn);
    }
  });
}

void MomentumSplit::self_check(const Vector &baseline,const Mechanism &mechanism,const std::string &directory) const {
  ThermoGuard guard(mechanism);
  const auto field=op.gather_solution(baseline);
  const auto Y=op.gas().primitive(op.sample_global_raw(field,0,.5)).Y;
  const double velocity=2.,temperature=600.;
  const auto reference=op.gas().conservative(1.,velocity,temperature,Y);
  const double RT=op.gas().primitive(reference).p;
  std::ofstream out;
  if(!parallel::rank()){
    out.open(directory+"/operator_split_check.csv");
    out<<std::setprecision(17)<<"test,density_slope,pressure_expected,convection_expected,pressure_abs_error,convection_abs_error,pressure_relative_error,convection_relative_error,passed\n";
  }
  for(unsigned test=0;test<2;++test){
    const double slope=test?.2:0.;Vector probe,adv,conv,press,face;
    op.project_initial(probe,[&](double x){return op.gas().conservative(1.+slope*x,velocity,temperature,Y);},InitialProjection::nodal);
    op.apply_explicit(probe,adv,0);apply(probe,adv,0,conv,press,face);
    const double expected_p=-RT*slope,expected_c=-velocity*velocity*slope;
    double pe=0,ce=0;
    for(unsigned j=0;j<op.n_cells();++j){
      const unsigned global=op.first_global_cell()+j;
      // Prescribed exterior states differ from these artificial fields;
      // only cells touching a physical boundary are excluded.
      if(global==0 || global+1==op.global_n_cells())continue;
      for(const auto &x:nodes.get_points()){
        pe=std::max(pe,std::abs(op.sample(press,j,x[0])[1]-expected_p));
        ce=std::max(ce,std::abs(op.sample(conv,j,x[0])[1]-expected_c));
      }
    }
    pe=parallel::maximum(pe);ce=parallel::maximum(ce);
    const double pr=pe/std::max(1.,std::abs(expected_p)),cr=ce/std::max(1.,std::abs(expected_c));
    const bool passed=pr<(test?1e-7:1e-3) && cr<1e-7;
    if(!parallel::rank())out<<test<<','<<slope<<','<<expected_p<<','<<expected_c<<','<<pe<<','<<ce<<','<<pr<<','<<cr<<','<<passed<<'\n';
    if(!passed)throw std::runtime_error("Central momentum split failed the constant/linear-density operator check");
  }
}

MomentumRecorder::MomentumRecorder(const std::string &d,const DGOperator &o,const Mechanism &m):op(o),mechanism(m),directory(d){
  if(!parallel::rank()){
    history.open(d+"/momentum_probes.csv");checks.open(d+"/momentum_checks.csv");
    checks<<std::setprecision(17)<<"step,time,rho_closure_max,m_closure_max,split_m_closure_max,du_closure_max,invalid_probes\n";
  }
}
void MomentumRecorder::start(const Vector &u){
  initial=op.gather_solution(u);
  for(auto &v:registers)v.reinit(op.n_dofs());
  for(auto &v:integrals)v.reinit(op.n_dofs());
  correction_integral.reinit(op.n_dofs());started=true;
}
void MomentumRecorder::begin_step(){for(auto &v:registers)v=0;}
void MomentumRecorder::stage(double a,double b,double dt,const std::array<const Vector *,6> &rhs){
  for(unsigned k=0;k<6;++k){registers[k].sadd(a,dt,*rhs[k]);integrals[k].add(b,registers[k]);}
}
void MomentumRecorder::correction(const Vector &before,const Vector &after){
  if(!started)return;
  Vector change=after;change-=before;correction_integral+=change;
}

void MomentumRecorder::snapshot(unsigned step,double time,const Vector &u,bool profile,bool final){
  ThermoGuard guard(mechanism);
  const auto field=op.gather_solution(u),corr=op.gather_solution(correction_integral);
  std::array<std::vector<double>,6> sums;
  for(unsigned k=0;k<6;++k)sums[k]=op.gather_solution(integrals[k]);
  parallel::collective([&]{
    if(parallel::rank())return;
    const std::string header="step,time,point,cell,xi,x,rho0,m0,u0,rho,m,u,p,T,invalid,drho_adv,drho_viscous,drho_chemistry,dm_adv,dm_viscous,dm_chemistry,dm_convective,dm_pressure,dm_interface,drho_correction,dm_correction,rho_closure,m_closure,split_m_closure,du_adv,du_viscous,du_chemistry,du_correction,du_density,du_convective,du_pressure,du_interface,du_reconstructed,du_closure\n";
    if(step==0)history<<header;
    std::ofstream whole;
    if(profile){whole.open(directory+(final?"/momentum_profile_final.csv":"/momentum_profile_"+std::to_string(step)+".csv"));whole<<header;}
    double rho_error=0,m_error=0,split_error=0,du_error=0;unsigned invalid_probes=0;
    auto row=[&](std::ostream *out,const std::string &point,unsigned j,double xi,bool thermo){
      const auto U=op.sample_global_raw(field,j,xi),U0=op.sample_global_raw(initial,j,xi),C=op.sample_global_raw(corr,j,xi);
      std::array<State,6> I;for(unsigned k=0;k<6;++k)I[k]=op.sample_global_raw(sums[k],j,xi);
      const double r=U[0],m=U[1],r0=U0[0],m0=U0[1],v=m/r,v0=m0/r0;
      const double er=r-r0-I[0][0]-I[1][0]-I[2][0]-C[0];
      const double em=m-m0-I[0][1]-I[1][1]-I[2][1]-C[1];
      const double es=I[0][1]-I[3][1]-I[4][1]-I[5][1];
      const double density=-v0*(r-r0)/r,du=(I[0][1]+I[1][1]+I[2][1]+C[1])/r+density,eu=v-v0-du;
      rho_error=std::max(rho_error,std::abs(er));m_error=std::max(m_error,std::abs(em));
      split_error=std::max(split_error,std::abs(es));du_error=std::max(du_error,std::abs(eu));
      if(!out)return;
      double T=NAN,p=NAN;unsigned invalid=0;
      if(thermo){try{const auto a=op.gas().primitive(U,1.,true);T=a.T;p=a.p;}catch(const std::exception &){invalid=1;}}
      double total=0;for(unsigned k=3;k<U.size();++k){total+=U[k]/r;if(U[k]/r < -1e-12)invalid=1;}if(1-total < -1e-12)invalid=1;
      invalid_probes+=invalid;
      *out<<std::setprecision(17)<<step<<','<<time<<','<<point<<','<<j<<','<<xi<<','<<op.global_x_left(j)+xi*op.min_h()<<','<<r0<<','<<m0<<','<<v0<<','<<r<<','<<m<<','<<v<<','<<p<<','<<T<<','<<invalid;
      for(unsigned k=0;k<3;++k)*out<<','<<I[k][0];
      for(unsigned k=0;k<6;++k)*out<<','<<I[k][1];
      *out<<','<<C[0]<<','<<C[1]<<','<<er<<','<<em<<','<<es;
      for(unsigned k=0;k<3;++k)*out<<','<<I[k][1]/r;
      *out<<','<<C[1]/r<<','<<density;
      for(unsigned k=3;k<6;++k)*out<<','<<I[k][1]/r;
      *out<<','<<du<<','<<eu<<'\n';
    };
    std::vector<double> xi{.5};
    if(op.degree()){const dealii::QGaussLobatto<1> q(op.degree()+1);for(const auto &x:q.get_points())xi.push_back(x[0]);}
    std::sort(xi.begin(),xi.end());xi.erase(std::unique(xi.begin(),xi.end()),xi.end());
    for(unsigned j=0;j<op.global_n_cells();++j)for(double s:xi)row(profile?&whole:nullptr,"profile",j,s,profile);
    const std::vector<double> locations{10.9130859375,14.8974609375,14.9560546875,15.,15.0732421875,15.1904296875,15.263671875,22.4267578125};
    for(unsigned i=0;i<locations.size();++i){
      const double z=(locations[i]*.001-op.global_x_left(0))/op.min_h(),face=std::round(z);
      if(std::abs(z-face)<1e-8){
        if(face>0)row(&history,"probe"+std::to_string(i)+"_left",unsigned(face)-1,1,true);
        if(face<op.global_n_cells())row(&history,"probe"+std::to_string(i)+"_right",unsigned(face),0,true);
      }else{const unsigned j=std::min(unsigned(std::floor(z)),op.global_n_cells()-1);row(&history,"probe"+std::to_string(i),j,z-j,true);}
    }
    history.flush();checks<<step<<','<<time<<','<<rho_error<<','<<m_error<<','<<split_error<<','<<du_error<<','<<invalid_probes<<'\n';checks.flush();
    if(std::max({rho_error,m_error,split_error,du_error})>1e-8)throw std::runtime_error("Momentum diagnostic bookkeeping closure exceeded 1e-8; inspect momentum_checks.csv");
  });
}
}
