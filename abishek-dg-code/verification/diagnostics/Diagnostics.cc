#include "Diagnostics.h"
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/lac/full_matrix.h>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <stdexcept>

namespace diagnosis {
double pressure_rate(const Physics &gas,const State &U,const State &R) {
  const auto v=gas.primitive(U,1.0,true);
  const unsigned ns=v.Y.size(); State dq(ns); double sum=0,edot=0,rdot=0;
  for(unsigned k=0;k+1<ns;++k) {dq[k]=R[k+3];sum+=dq[k];}
  dq.back()=R[0]-sum;
  for(unsigned k=0;k<ns;++k) {
    edot+=gas.species_internal_energy(k,v.T)*dq[k];
    rdot+=gas.species_gas_constant(k)*dq[k];
  }
  const double Tdot=(R[2]-v.u*R[1]+.5*v.u*v.u*R[0]-edot)/(v.rho*v.cv);
  return v.p/v.T*Tdot+v.T*rdot;
}
namespace {
double legendre(unsigned p,double x) {
  double a=1,b=x;if(!p)return a;
  for(unsigned k=2;k<=p;++k){double c=((2*k-1)*x*b-(k-1)*a)/k;a=b;b=c;}return b;
}
}
Recorder::Recorder(const std::string &dir,const DGOperator &o,const Mechanism &m)
  :op(o),mechanism(m),directory(dir),correction_signed(m.n_species(),0),correction_absolute(m.n_species(),0) {
  probes={0,.5,1};
  if(op.degree()) {
    const dealii::QGaussLobatto<1> nodes(op.degree()+1);
    for(const auto &x:nodes.get_points())probes.push_back(x[0]);
  }
  if(!op.degree())probes={.5};
  std::sort(probes.begin(),probes.end());probes.erase(std::unique(probes.begin(),probes.end()),probes.end());
  if(!parallel::rank()) {
    history.open(dir+"/states.csv");clipping.open(dir+"/clipping.csv");
    modes.open(dir+"/modes.csv");modes<<std::setprecision(17)<<"step,stage,time,event,mode,component,max_abs_amplitude\n";
    history<<std::setprecision(17)<<"step,stage,time,event,T_min,T_max,p_min,p_max,node_p_min,node_p_max,center_p_min,center_p_max,raw_Y_min,invalid,nonconstant_U_relative\n";
    clipping<<std::setprecision(17)<<"step,stage,time,max_abs_dp_Pa,x,cell,xi,invalid_before_or_after\n";
  }
}
void Recorder::state(unsigned step,int stage,double time,const std::string &event,const Vector &u) {
  ThermoGuard guard(mechanism);
  const auto field=op.gather_solution(u);
  parallel::collective([&] {
    if(parallel::rank())return;
    double tlo=1e100,thi=-1e100,plo=1e100,phi=-1e100,nlo=1e100,nhi=-1e100,clo=1e100,chi=-1e100,ymin=1,nonconstant=0;
    unsigned invalid=0;
    const unsigned p=op.degree();
    std::vector<State> amplitudes(p+1,State(op.n_components(),0));
    const auto nodes=p?dealii::Quadrature<1>(dealii::QGaussLobatto<1>(p+1)):dealii::Quadrature<1>(dealii::QGauss<1>(1));
    dealii::FullMatrix<double> inverse(p+1,p+1);
    for(unsigned a=0;a<=p;++a)for(unsigned b=0;b<=p;++b)inverse(a,b)=legendre(b,2*nodes.point(a)[0]-1);
    inverse.gauss_jordan();
    for(unsigned j=0;j<op.global_n_cells();++j) {
      std::vector<State> values;
      for(const auto &x:nodes.get_points()) values.push_back(op.sample_global_raw(field,j,x[0]));
      for(unsigned k=0;k<op.n_components();++k)for(unsigned mode=1;mode<=p;++mode) {
        double amplitude=0;
        // Subtract a constant before the transform, avoiding cancellation of
        // large equal nodal energies when measuring a tiny nonconstant mode.
        for(unsigned a=0;a<=p;++a)amplitude+=inverse(mode,a)*(values[a][k]-values[0][k]);
        amplitudes[mode][k]=std::max(amplitudes[mode][k],std::abs(amplitude));
        const double scale=k==2?std::max(1.,std::abs(values[0][2])):
          k==1?std::max(values[0][0],std::abs(values[0][1])):values[0][0];
        nonconstant=std::max(nonconstant,std::abs(amplitude)/scale);
      }
      for(double xi:probes) {
        const auto U=op.sample_global_raw(field,j,xi);double sum=0,local_min=1;
        for(unsigned k=3;k<U.size();++k){double y=U[k]/U[0];local_min=std::min(local_min,y);sum+=y;}
        local_min=std::min(local_min,1-sum);ymin=std::min(ymin,local_min);bool bad=local_min < -1e-12;
        try {
          const auto v=op.gas().primitive(U,1.0,true);
          tlo=std::min(tlo,v.T);thi=std::max(thi,v.T);plo=std::min(plo,v.p);phi=std::max(phi,v.p);
          if(xi==0 || xi==1 || !p){nlo=std::min(nlo,v.p);nhi=std::max(nhi,v.p);}
          if(xi==.5){clo=std::min(clo,v.p);chi=std::max(chi,v.p);}
        } catch(const std::exception &){bad=true;}
        if(bad)++invalid;
      }
    }
    history<<step<<','<<stage<<','<<time<<','<<event<<','<<tlo<<','<<thi<<','<<plo<<','<<phi<<','<<nlo<<','<<nhi<<','<<clo<<','<<chi<<','<<ymin<<','<<invalid<<','<<nonconstant<<'\n';history.flush();
    for(unsigned mode=1;mode<=p;++mode)for(unsigned k=0;k<op.n_components();++k)
      modes<<step<<','<<stage<<','<<time<<','<<event<<','<<mode<<','<<k<<','<<amplitudes[mode][k]<<'\n';
    modes.flush();
  });
}
void Recorder::budget(unsigned step,int stage,double time,const Vector &u,
                      const std::vector<std::string> &names,const std::vector<Vector> &rates) {
  ThermoGuard guard(mechanism);
  const auto field=op.gather_solution(u);
  std::vector<std::vector<double>> gathered;
  for(const auto &r:rates)gathered.push_back(op.gather_solution(r));
  parallel::collective([&] {
    if(parallel::rank())return;
    std::ofstream out(directory+"/budget_"+std::to_string(step)+"_"+std::to_string(stage)+".csv");
    out<<std::setprecision(17)<<"cell,xi,x,time,T,p,raw_Y_min,invalid";
    for(const auto &name:names)out<<",dp_"<<name;
    out<<",dp_total,dp_additivity_error";
    for(unsigned k=0;k<op.n_components();++k)out<<",U"<<k;
    for(const auto &name:names)for(unsigned k=0;k<op.n_components();++k)out<<",R_"<<name<<'_'<<k;
    out<<'\n';
    for(unsigned j=0;j<op.global_n_cells();++j)for(double xi:probes) {
      const State U=op.sample_global_raw(field,j,xi);State total(U.size(),0),values;double sum=0,ymin=1,T=NAN,p=NAN,dp=NAN;unsigned invalid=0;
      for(unsigned k=3;k<U.size();++k){ymin=std::min(ymin,U[k]/U[0]);sum+=U[k]/U[0];}ymin=std::min(ymin,1-sum);
      try {
        const auto v=op.gas().primitive(U,1.0,true);T=v.T;p=v.p;
        for(const auto &r:gathered) {
          const auto R=op.sample_global_raw(r,j,xi);values.push_back(pressure_rate(op.gas(),U,R));
          for(unsigned k=0;k<U.size();++k)total[k]+=R[k];
        }
        dp=pressure_rate(op.gas(),U,total);
      }catch(const std::exception &){invalid=1;values.assign(names.size(),NAN);}
      double sum_dp=0;out<<j<<','<<xi<<','<<op.global_x_left(j)+xi*op.min_h()<<','<<time<<','<<T<<','<<p<<','<<ymin<<','<<invalid;
      for(double v:values){out<<','<<v;sum_dp+=v;}out<<','<<dp<<','<<dp-sum_dp;
      for(double v:U)out<<','<<v;
      for(const auto &r:gathered)for(double v:op.sample_global_raw(r,j,xi))out<<','<<v;
      out<<'\n';
    }
  });
}
void Recorder::correction(unsigned step,int stage,double time,const Vector &before,const Vector &after,bool record) {
  for(unsigned j=0;j<op.n_cells();++j) {
    const auto a=op.mean(before,j),b=op.mean(after,j);const double h=op.x_right(j)-op.x_left(j);
    double dependent=b[0]-a[0];
    for(unsigned k=0;k+1<correction_signed.size();++k) {
      const double d=h*(b[k+3]-a[k+3]);correction_signed[k]+=d;correction_absolute[k]+=std::abs(d);dependent-=b[k+3]-a[k+3];
    }
    correction_signed.back()+=h*dependent;correction_absolute.back()+=h*std::abs(dependent);
  }
  if(!record)return;
  ThermoGuard guard(mechanism);
  const auto a=op.gather_solution(before),b=op.gather_solution(after);
  parallel::collective([&] {
    if(parallel::rank())return;
    double maximum=0,xmax=0,xistar=0;unsigned jstar=0,invalid=0;
    for(unsigned j=0;j<op.global_n_cells();++j)for(double xi:probes) {
      const auto U=op.sample_global_raw(a,j,xi),V=op.sample_global_raw(b,j,xi);
      double sum=0;for(unsigned k=3;k<U.size();++k){undershoot=std::max(undershoot,-U[k]/U[0]);sum+=U[k]/U[0];}undershoot=std::max(undershoot,sum-1);
      try {
        const double dp=op.gas().primitive(V,1.0,true).p-op.gas().primitive(U,1.0,true).p;
        if(std::abs(dp)>maximum){maximum=std::abs(dp);jstar=j;xistar=xi;xmax=op.global_x_left(j)+xi*op.min_h();}
      } catch(const std::exception &){++invalid;}
    }
    clipping<<step<<','<<stage<<','<<time<<','<<maximum<<','<<xmax<<','<<jstar<<','<<xistar<<','<<invalid<<'\n';clipping.flush();
  });
}
void Recorder::finish() {
  State sums=correction_signed,absolute=correction_absolute;
  for(unsigned k=0;k<sums.size();++k){sums[k]=parallel::sum(sums[k]);absolute[k]=parallel::sum(absolute[k]);}
  if(!parallel::rank()) {
    std::ofstream out(directory+"/correction_mass.csv");out<<std::setprecision(17)<<"species,signed_kg_per_m2,sum_abs_cell_changes_kg_per_m2\n";
    for(unsigned k=0;k<sums.size();++k)out<<mechanism.all_species()[k].name<<','<<sums[k]<<','<<absolute[k]<<'\n';
  }
}
void Recorder::inventory_balance(const State &initial,const State &final,const State &rhs_change) {
  std::ofstream out;
  if(!parallel::rank()){out.open(directory+"/inventory_balance.csv");out<<std::setprecision(17)<<"component,initial,final,integrated_RHS_change,correction_change,closure_error\n";}
  for(unsigned k=0;k<initial.size();++k){
    const double a=parallel::sum(initial[k]),b=parallel::sum(final[k]),r=parallel::sum(rhs_change[k]);
    const double c=parallel::sum(k>=3?correction_signed[k-3]:0.);
    if(!parallel::rank())out<<k<<','<<a<<','<<b<<','<<r<<','<<c<<','<<b-a-r-c<<'\n';
  }
}
double Recorder::pressure_chain_rule_check() const {
  ThermoGuard guard(mechanism);State Y(mechanism.n_species(),1e-4);Y.back()=1-(Y.size()-1)*1e-4;
  const auto U=op.gas().conservative(.3,2,1100,Y);State R(U.size(),0);R[0]=.003;R[1]=.04;R[2]=1000;
  for(unsigned k=3;k<R.size();++k)R[k]=(k%2?1:-1)*1e-3;
  const double eps=1e-4;State a=U,b=U;
  for(unsigned k=0;k<U.size();++k){a[k]+=eps*R[k];b[k]-=eps*R[k];}
  const double fd=(op.gas().primitive(a).p-op.gas().primitive(b).p)/(2*eps),exact=pressure_rate(op.gas(),U,R);
  return std::abs(fd-exact)/std::max(1.,std::abs(exact));
}
}
