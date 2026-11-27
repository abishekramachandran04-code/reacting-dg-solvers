#include "Boundary.h"
#include "DGOperator.h"
#include "IMEXARK3.h"
#include "Limiter.h"
#include "Mechanism.h"
#include "Physics.h"
#include "Transport.h"
#include <deal.II/base/quadrature_lib.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace reactive;
using Vector=DGOperator::Vector;
namespace
{
constexpr double pi=3.14159265358979323846;
struct Context
{
  Mechanism mechanism;
  Physics gas;
  Transport transport;
  Context(const char *m,const char *t):gas(mechanism),transport(mechanism,gas)
  { mechanism.load(m); transport.load(t); }
};
State inert()
{
  State y(10,0); y.back()=1; return y;
}
State reactive_y()
{
  return {0.02,0.001,0.001,0.21,0.001,0.01,0.001,0.001,0.001,0.754};
}
double max_abs(const Vector &v)
{
  double value=0; for(unsigned int i=0;i<v.size();++i) value=std::max(value,std::abs(v[i]));
  return parallel::maximum(value);
}
State integral(const DGOperator &op,const Vector &v)
{
  State total(op.n_components(),0);
  for(unsigned int j=0;j<op.n_cells();++j)
    {
      const State m=op.mean(v,j);
      const double h=op.x_right(j)-op.x_left(j);
      for(unsigned int k=0;k<m.size();++k) total[k]+=h*m[k];
    }
  for(auto &value:total) value=parallel::sum(value);
  return total;
}
double l2_density_error(const DGOperator &op,const Vector &v,
                        const std::function<State(double)> &exact)
{
  const dealii::QGauss<1> q(std::max(6u,2*op.degree()+4));
  double sum=0;
  for(unsigned int j=0;j<op.n_cells();++j)
    for(unsigned int a=0;a<q.size();++a)
      {
        const double x=op.x_left(j)+(op.x_right(j)-op.x_left(j))*q.point(a)[0];
        const double d=op.sample(v,j,q.point(a)[0])[0]-exact(x)[0];
        sum+=(op.x_right(j)-op.x_left(j))*q.weight(a)*d*d;
      }
  return std::sqrt(parallel::sum(sum));
}
double order(double coarse,double fine) { return std::log(coarse/fine)/std::log(2.0); }
void invariants(Context &c)
{
  const State U=c.gas.conservative(1,0,600,inert());
  CharacteristicBoundary bc(c.gas,U,U);
  for(auto flux:{FluxType::lf,FluxType::hllc,FluxType::hllc_low_mach})
    for(auto method:{ViscousMethod::none,ViscousMethod::sipg,ViscousMethod::br2})
      {
        DGOperator op(c.gas,bc,2,8,0,1,flux,.05,10,true,
                      method==ViscousMethod::none?nullptr:&c.transport,
                      method,TransportBoundary::zero_flux);
        Vector uniform,a,d;
        op.project_initial(uniform,[&](double){return U;});
        op.apply_explicit(uniform,a,0);
        op.apply_diffusion(uniform,d);
        const double flat=std::max(max_abs(a),max_abs(d));
        if(flat>1e-3) throw std::runtime_error("uniform residual="+std::to_string(flat));
        Vector wave;
        op.project_initial(wave,[&](double x){
          return c.gas.conservative(1+.01*std::sin(2*pi*x),
            .5+.1*std::sin(2*pi*x),600+2*std::cos(2*pi*x),inert());
        });
        op.apply_explicit(wave,a,0);
        op.apply_diffusion(wave,d);
        const State ia=integral(op,a),id=integral(op,d);
        double imbalance=0;
        for(unsigned int k=0;k<ia.size();++k)
          imbalance=std::max(imbalance,std::abs(ia[k]+id[k])/
            std::max(1.,std::abs(integral(op,wave)[k])));
        std::cout<<"invariants flux="<<(int)flux<<" viscous="<<(int)method
                 <<" flat="<<flat<<" periodic_balance="<<imbalance<<'\n';
        if(imbalance>1e-8) throw std::runtime_error("periodic conservation failed");
      }
  const State left=c.gas.conservative_from_pressure(1,0,1e5,inert());
  const State right=c.gas.conservative_from_pressure(.5,0,1e5,inert());
  for(auto flux:{FluxType::hllc,FluxType::hllc_low_mach})
    {
      const State f=c.gas.numerical_flux(left,right,flux,.05,10);
      const double err=std::max({std::abs(f[0]),std::abs(f[1]-1e5),std::abs(f[2])});
      std::cout<<"stationary_contact flux="<<(int)flux<<" error="<<err<<'\n';
      if(err>1e-4) throw std::runtime_error("stationary HLLC contact failed");
    }
}
double diffusion_rate(Context &c,ViscousMethod method,unsigned int degree,unsigned int cells)
{
  const State y=inert();
  const State base=c.gas.conservative(1,0,900,y);
  CharacteristicBoundary bc(c.gas,base,base);
  DGOperator op(c.gas,bc,degree,cells,0,1,FluxType::lf,.05,10,true,
                &c.transport,method,TransportBoundary::zero_flux);
  Vector state,res;
  op.project_initial(state,[&](double x){
    return c.gas.conservative(1,0,900+.1*std::sin(2*pi*x),y);
  });
  op.apply_diffusion(state,res);
  const dealii::QGauss<1> q(std::max(8u,degree+5));
  double projection=0,normal=0;
  for(unsigned int j=0;j<op.n_cells();++j)
    for(unsigned int a=0;a<q.size();++a)
      {
        const double x=op.x_left(j)+(op.x_right(j)-op.x_left(j))*q.point(a)[0];
        const double s=std::sin(2*pi*x);
        const State U=op.sample(state,j,q.point(a)[0]);
        const auto v=c.gas.primitive(U);
        const State r=op.sample(res,j,q.point(a)[0]);
        const double Tdot=r[2]/(v.rho*v.cv);
        const double w=q.weight(a)*(op.x_right(j)-op.x_left(j));
        projection-=w*s*Tdot; normal+=w*s*s*.1;
      }
  const double measured=parallel::sum(projection)/parallel::sum(normal);
  const double expected=c.transport.evaluate(base,State(base.size(),0)).conductivity/
    c.gas.primitive(base).cv*4*pi*pi;
  const double rel=std::abs(measured-expected)/expected;
  std::cout<<"diffusion method="<<(int)method<<" p="<<degree<<" n="<<cells
           <<" measured="<<measured<<" expected="<<expected
           <<" relative_error="<<rel<<'\n';
  return rel;
}
void diffusion(Context &c,bool full)
{
  for(auto method:{ViscousMethod::sipg,ViscousMethod::br2})
    for(unsigned int p:{1u,2u})
      {
        const unsigned int n=full?16:8;
        const double e1=diffusion_rate(c,method,p,n);
        const double e2=diffusion_rate(c,method,p,2*n);
        std::cout<<"diffusion_order method="<<(int)method<<" p="<<p
                 <<" observed="<<order(e1,e2)<<'\n';
        if(!std::isfinite(e2) || !(e2<e1) || e2>.05)
          throw std::runtime_error("diffusion refinement failed");
      }
}
void temporal(Context &c,bool full)
{
  const double tf=1e-7;
  const State y0=reactive_y();
  auto exact=[&](double t){
    const double s=t/tf, a=std::sin(.7*s);
    State y=y0; y[0]+=.002*a; y[3]-=.002*a;
    return c.gas.conservative(.2,0,1200+100*a,y);
  };
  auto derivative=[&](double t){
    const double s=t/tf, dy=.0014/tf*std::cos(.7*s);
    const State U=exact(t); const auto v=c.gas.primitive(U);
    State d(U.size(),0);
    d[3]=.2*dy; d[6]=-.2*dy;
    const double Tdot=70/tf*std::cos(.7*s);
    double cv=0;
    for(unsigned int k=0;k<v.Y.size();++k)
      cv+=v.Y[k]*(c.mechanism.all_species()[k].cp(v.T)-
                   c.gas.species_gas_constant(k));
    d[2]=.2*(cv*Tdot+dy*(c.gas.species_internal_energy(0,v.T)-
                                c.gas.species_internal_energy(3,v.T)));
    return d;
  };
  CharacteristicBoundary bc(c.gas,exact(0),exact(0));
  std::vector<double> errors;
  for(unsigned int n:{4u,8u,16u,32u})
    {
      if(!full && n==32) break;
      DGOperator op(c.gas,bc,0,std::max(2u,parallel::size()),0,1,FluxType::hllc,.05,10,true);
      op.set_manufactured_forcing([&](double,double t){
        State f=derivative(t),source=c.gas.chemistry(exact(t));
        for(unsigned int k=0;k<f.size();++k) f[k]-=source[k];
        return f;
      });
      Limiter limiter(op,false,.1); IMEXARK3 ark(op,limiter);
      Vector state; op.project_initial(state,[&](double){return exact(0);});
      for(unsigned int step=0;step<n;++step) ark.step(state,tf*step/n,tf/n);
      const auto v=c.gas.primitive(op.mean(state,0));
      const auto target=c.gas.primitive(exact(tf));
      const double err=std::abs(v.T-target.T)+1e4*std::abs(v.Y[0]-target.Y[0]);
      errors.push_back(err);
      std::cout<<"temporal n="<<n<<" T_error="<<std::abs(v.T-target.T)
               <<" YH2_error="<<std::abs(v.Y[0]-target.Y[0])
               <<" combined="<<err<<'\n';
    }
  for(unsigned int i=1;i<errors.size();++i)
    std::cout<<"temporal_order pair="<<i<<" observed="<<order(errors[i-1],errors[i])<<'\n';
  if(order(errors[errors.size()-2],errors.back())<2.5)
    throw std::runtime_error("ARK time order below 2.5 on finest pair");
}
void weno(Context &c,bool full)
{
  State y=reactive_y();
  const State ref=c.gas.conservative(.2,1,900,y);
  CharacteristicBoundary bc(c.gas,ref,ref);
  for(unsigned int p=0;p<=(full?6u:4u);++p)
    {
      DGOperator op(c.gas,bc,p,8,0,1,FluxType::hllc,.05,10,true);
      auto smooth=[&](double x){
        return c.gas.conservative(.2+.01*std::sin(2*pi*x),1,
          900+2*std::sin(2*pi*x),y);
      };
      Vector state; op.project_initial(state,smooth);
      std::vector<State> means;
      for(unsigned int j=0;j<op.n_cells();++j) means.push_back(op.mean(state,j));
      const double before=l2_density_error(op,state,smooth);
      Limiter limiter(op,true,1e-10); limiter.apply(state,0);
      const double after=l2_density_error(op,state,smooth);
      double mean_error=0;
      parallel::collective([&] {
      for(unsigned int j=0;j<op.n_cells();++j)
        {
          const State m=op.mean(state,j);
          for(unsigned int k=0;k<m.size();++k)
            mean_error=std::max(mean_error,std::abs(m[k]-means[j][k]));
          for(unsigned int q=0;q<=20;++q)
            if(!c.gas.admissible(op.sample(state,j,q/20.0)))
              throw std::runtime_error("WENO produced inadmissible polynomial");
        }
      });
      mean_error=parallel::maximum(mean_error);
      std::cout<<"weno p="<<p<<" smooth_before="<<before
               <<" smooth_after="<<after<<" mean_error="<<mean_error<<'\n';
      if(mean_error>1e-7) throw std::runtime_error("WENO mean change");
      DGOperator fine(c.gas,bc,p,16,0,1,FluxType::hllc,.05,10,true);
      Vector fine_state;
      fine.project_initial(fine_state,smooth);
      Limiter fine_limiter(fine,true,1e-10);
      fine_limiter.apply(fine_state,0);
      const double fine_error=l2_density_error(fine,fine_state,smooth);
      const double observed=order(after,fine_error);
      std::cout<<"weno_order p="<<p<<" n8_error="<<after
               <<" n16_error="<<fine_error<<" observed="<<observed<<'\n';
      if(observed<.7*static_cast<double>(p+1))
        throw std::runtime_error("WENO smooth refinement too slow");
      op.project_initial(state,[&](double x){
        return c.gas.conservative(x<.5?.2:.25,1,x<.5?900:950,y);
      });
      limiter.apply(state,0);
      parallel::collective([&] {
      for(unsigned int j=0;j<op.n_cells();++j)
        for(unsigned int q=0;q<=20;++q)
          if(!c.gas.admissible(op.sample(state,j,q/20.0)))
            throw std::runtime_error("WENO step case inadmissible");
      });
    }
}
void mms(Context &c,bool full)
{
  auto exact=[&](double x){
    State y=reactive_y();
    const double s=std::sin(2*pi*x), co=std::cos(2*pi*x);
    y[0]+=.0001*s; y[3]-=.0001*s;
    return c.gas.conservative(.2+.005*s,10+.1*co,1000+10*s,y);
  };
  auto derivative=[](const std::function<State(double)> &f,double x,double h){
    const State a=f(x-2*h),b=f(x-h),d=f(x+h),e=f(x+2*h);
    State out(a.size());
    for(unsigned int k=0;k<out.size();++k)
      out[k]=(a[k]-8*b[k]+8*d[k]-e[k])/(12*h);
    return out;
  };
  std::function<State(double)> U=exact;
  auto flux=[&](double x){return c.gas.physical_flux(exact(x));};
  std::function<State(double)> F=flux;
  auto forcing=[&](double x,double){
    auto viscous_flux=[&](double z){
      const State ux=derivative(U,z,1e-5);
      return c.transport.evaluate(exact(z),ux).G;
    };
    std::function<State(double)> G=viscous_flux;
    State f=derivative(F,x,1e-4),gx=derivative(G,x,1e-4);
    const State source=c.gas.chemistry(exact(x));
    for(unsigned int k=0;k<f.size();++k) f[k]-=gx[k]+source[k];
    return f;
  };
  CharacteristicBoundary bc(c.gas,exact(0),exact(1));
  for(auto method:{ViscousMethod::sipg,ViscousMethod::br2})
    for(unsigned int p:{1u,2u})
      {
        std::vector<double> errors;
        for(unsigned int n:{8u,16u,32u})
          {
            if(!full && n==32) break;
            DGOperator op(c.gas,bc,p,n,0,1,FluxType::hllc,.05,10,true,
                          &c.transport,method,TransportBoundary::zero_flux);
            op.set_manufactured_forcing(forcing);
            Vector state,ex,im;
            op.project_initial(state,exact);
            op.apply_explicit(state,ex,0); op.apply_implicit(state,im);
            ex+=im;
            const dealii::QGauss<1> q(std::max(8u,p+5));
            double sum=0;
            for(unsigned int j=0;j<op.n_cells();++j)
              for(unsigned int a=0;a<q.size();++a)
                {
                  const State r=op.sample(ex,j,q.point(a)[0]);
                  const State v=op.sample(state,j,q.point(a)[0]);
                  for(unsigned int k=0;k<r.size();++k)
                    sum+=q.weight(a)*(op.x_right(j)-op.x_left(j))*
                      std::pow(r[k]/std::max(1.,std::abs(v[k])),2);
                }
            const double err=std::sqrt(parallel::sum(sum));
            errors.push_back(err);
            std::cout<<"mms method="<<(int)method<<" p="<<p<<" n="<<n
                     <<" residual_l2="<<err<<'\n';
          }
        for(unsigned int i=1;i<errors.size();++i)
          std::cout<<"mms_order method="<<(int)method<<" p="<<p
                   <<" observed="<<order(errors[i-1],errors[i])<<'\n';
        if(order(errors[errors.size()-2],errors.back())<
           (p==1?.7:2.0))
          throw std::runtime_error("MMS residual refinement too slow");
      }
}
void reflection(Context &c,bool full)
{
  const State y=reactive_y();
  const State base=c.gas.conservative(1,0,400,y);
  const auto v0=c.gas.primitive(base);
  const double x0=.45,probe=.72,width=.075, amplitude=1e-5*v0.p;
  CharacteristicBoundary bc(c.gas,base,base);
  for(auto flux:{FluxType::lf,FluxType::hllc,FluxType::hllc_low_mach})
    {
      const unsigned int n=full?24:12, p=full?1:0;
      DGOperator op(c.gas,bc,p,n,0,1,flux,.05,10,false);
      Vector state;
      op.project_initial(state,[&](double x){
        const double dp=amplitude*std::exp(-std::pow((x-x0)/width,2));
        return c.gas.conservative_from_pressure(1+dp/(v0.c*v0.c),
          dp/(v0.rho*v0.c),v0.p+dp,y);
      });
      const double out_time=(probe-x0)/v0.c;
      const double return_time=(2-x0-probe)/v0.c;
      const double end=return_time+2*width/v0.c;
      double outgoing=0,incoming=0,time=0;
      const unsigned int cell=std::min(n-1,static_cast<unsigned int>(probe*n));
      const double xi=probe*n-cell;
      while(time<end)
        {
          const auto field=op.gather_solution(state);
          const auto v=c.gas.primitive(op.sample_global(field,cell,xi));
          const double plus=(v.u-v0.u)+(v.p-v0.p)/(v0.rho*v0.c);
          const double minus=(v.u-v0.u)-(v.p-v0.p)/(v0.rho*v0.c);
          if(std::abs(time-out_time)<1.5*width/v0.c)
            outgoing=std::max(outgoing,std::abs(plus));
          if(std::abs(time-return_time)<1.5*width/v0.c)
            incoming=std::max(incoming,std::abs(minus));
          const double dt=std::min(end-time,.15*op.min_h()/((2*p+1)*op.max_wave_speed(state)));
          Vector r0,r1,r2;
          op.apply_explicit(state,r0,time);
          Vector u1=state; u1.add(dt,r0);
          op.apply_explicit(u1,r1,time+dt);
          Vector u2=u1; u2.add(dt,r1);
          u2*=.25; u2.add(.75,state);
          op.apply_explicit(u2,r2,time+.5*dt);
          Vector next=u2; next.add(dt,r2);
          next*=2.0/3.0; next.add(1.0/3.0,state);
          state=next; time+=dt;
        }
      const double R=incoming/std::max(outgoing,1e-30);
      std::cout<<"reflection flux="<<(int)flux<<" p="<<p<<" n="<<n
               <<" outgoing="<<outgoing<<" incoming="<<incoming
               <<" coefficient="<<R<<'\n';
      if(!std::isfinite(R) || outgoing<1e-9 || R>.1)
        throw std::runtime_error("acoustic reflection exceeds 10 percent");
    }
}
void riemann(Context &c,bool full)
{
  const State y=reactive_y();
  const State left=c.gas.conservative(1,0,500,y);
  const State right=c.gas.conservative(.125,0,500,y);
  CharacteristicBoundary bc(c.gas,left,right);
  for(auto flux:{FluxType::lf,FluxType::hllc,FluxType::hllc_low_mach})
    {
      const unsigned int p=full?1:0,n=full?32:24;
      DGOperator op(c.gas,bc,p,n,0,1,flux,.05,10,false);
      Vector state;
      op.project_initial(state,[&](double x){return x<.5?left:right;});
      Limiter limiter(op,p>0,.05);
      const State initial=integral(op,state);
      const double final_time=1e-4;
      double time=0;
      unsigned int steps=0;
      while(time<final_time)
        {
          const double dt=std::min(final_time-time,
            .08*op.min_h()/((2*p+1)*op.max_wave_speed(state)));
          Vector r0,r1,r2;
          op.apply_explicit(state,r0,time);
          Vector u1=state; u1.add(dt,r0); op.enforce_positivity(u1);
          limiter.apply(u1,time+dt);
          op.apply_explicit(u1,r1,time+dt);
          Vector u2=u1; u2.add(dt,r1);
          u2*=.25; u2.add(.75,state);
          op.enforce_positivity(u2); limiter.apply(u2,time+.5*dt);
          op.apply_explicit(u2,r2,time+.5*dt);
          Vector next=u2; next.add(dt,r2);
          next*=2.0/3.0; next.add(1.0/3.0,state);
          op.enforce_positivity(next); limiter.apply(next,time+dt);
          state=next; time+=dt; ++steps;
          if(steps>2000) throw std::runtime_error("Riemann step limit");
        }
      const State end=integral(op,state);
      const double mass_error=std::abs(end[0]-initial[0])/initial[0];
      const double energy_error=std::abs(end[2]-initial[2])/
        std::max(1.,std::abs(initial[2]));
      double min_rho=1e300,min_p=1e300,max_rho=0;
      for(unsigned int j=0;j<op.n_cells();++j)
        for(unsigned int a=0;a<=4;++a)
          {
            const auto v=c.gas.primitive(op.sample(state,j,a/4.0));
            min_rho=std::min(min_rho,v.rho);
            max_rho=std::max(max_rho,v.rho);
            min_p=std::min(min_p,v.p);
          }
      min_rho=parallel::minimum(min_rho); min_p=parallel::minimum(min_p);
      max_rho=parallel::maximum(max_rho);
      std::cout<<"riemann flux="<<(int)flux<<" p="<<p<<" n="<<n
               <<" steps="<<steps<<" mass_error="<<mass_error
               <<" energy_error="<<energy_error<<" min_rho="<<min_rho
               <<" max_rho="<<max_rho<<" min_p="<<min_p<<'\n';
      if(mass_error>1e-7 || energy_error>1e-7 || min_rho<=0 || min_p<=0)
        throw std::runtime_error("Riemann conservation or positivity failed");
    }
}
void flame(Context &c,const std::string &file)
{
  std::ifstream input(file);
  if(!input) throw std::runtime_error("cannot open flame reference "+file);
  std::string line;
  std::getline(input,line);
  std::vector<double> x;
  std::vector<State> profile;
  while(std::getline(input,line))
    {
      for(char &ch:line) if(ch==',') ch=' ';
      std::istringstream row(line);
      double position,rho,u,T,p;
      if(!(row>>position>>rho>>u>>T>>p)) continue;
      State y(10);
      for(double &value:y)
        if(!(row>>value)) throw std::runtime_error("incomplete flame reference row");
      double total=0;
      for(double &value:y) { value=std::max(1e-12,value); total+=value; }
      for(double &value:y) value/=total;
      x.push_back(position);
      profile.push_back(c.gas.conservative(rho,u,
        std::clamp(T,c.gas.min_temperature(),c.gas.max_temperature()),y));
      try { c.gas.primitive(profile.back()); }
      catch(const std::exception &e)
        { throw std::runtime_error("flame input row "+std::to_string(x.size())+": "+e.what()); }
    }
  if(x.size()<8) throw std::runtime_error("flame reference has too few points");
  auto exact=[&](double z){
    if(z<=x.front()) return profile.front();
    if(z>=x.back()) return profile.back();
    const auto upper=std::upper_bound(x.begin(),x.end(),z);
    const unsigned int i=static_cast<unsigned int>(upper-x.begin());
    const double a=(z-x[i-1])/(x[i]-x[i-1]);
    State U(profile[i].size());
    for(unsigned int k=0;k<U.size();++k)
      U[k]=(1-a)*profile[i-1][k]+a*profile[i][k];
    return U;
  };
  CharacteristicBoundary bc(c.gas,profile.front(),profile.back());
  for(auto method:{ViscousMethod::sipg,ViscousMethod::br2})
    {
      const unsigned int p=0,n=12;
      DGOperator op(c.gas,bc,p,n,x.front(),x.back(),FluxType::hllc,.05,10,
        false,&c.transport,method,TransportBoundary::inlet_outlet);
      Vector state,ex,im;
      op.project_initial(state,exact);
      try { op.enforce_positivity(state); }
      catch(const std::exception &e)
        { throw std::runtime_error("flame projected state: "+std::string(e.what())); }
      try { op.apply_explicit(state,ex,0); }
      catch(const std::exception &e)
        { throw std::runtime_error("flame explicit residual: "+std::string(e.what())); }
      try { op.apply_implicit(state,im); }
      catch(const std::exception &e)
        { throw std::runtime_error("flame implicit residual: "+std::string(e.what())); }
      ex+=im;
      double rate=0;
      for(unsigned int j=0;j<op.n_cells();++j)
        {
          const State U=op.mean(state,j),R=op.mean(ex,j);
          rate=std::max(rate,std::abs(R[0])/U[0]);
        }
      Vector initial=state;
      Limiter limiter(op,false,.1); IMEXARK3 ark(op,limiter);
      const double dt=std::min(1e-11,.01*op.min_h()/op.max_wave_speed(state));
      ark.step(state,0,dt);
      double temperature_change=0,step_change=0;
      for(unsigned int j=0;j<op.n_cells();++j)
        {
          const double z=(op.x_left(j)+op.x_right(j))/2;
          const double T_after=c.gas.primitive(op.mean(state,j)).T;
          const double T_before=c.gas.primitive(op.mean(initial,j)).T;
          temperature_change=std::max(temperature_change,
            std::abs(T_after-c.gas.primitive(exact(z)).T));
          step_change=std::max(step_change,std::abs(T_after-T_before));
        }
      rate=parallel::maximum(rate); step_change=parallel::maximum(step_change);
      temperature_change=parallel::maximum(temperature_change);
      std::cout<<"flame method="<<(int)method<<" p="<<p<<" n="<<n
               <<" reference_speed="<<c.gas.primitive(profile.front()).u
               <<" max_density_rate="<<rate<<" dt="<<dt
               <<" max_T_step_change="<<step_change
               <<" max_T_cellmean_vs_center_K="<<temperature_change<<'\n';
    }
}
}
int main(int argc,char **argv)
{
  parallel::Session mpi(argc,argv);
  if(argc!=4 && argc!=5)
    {
      std::cerr<<"usage: reactive_verification MODE mechanism transport [flame.csv]\n"
               <<"MODE=smoke|full|invariants|diffusion|temporal|weno|mms|reflection|riemann|flame\n";
      return 2;
    }
  std::cout<<std::setprecision(12);
  try
    {
      Context c(argv[2],argv[3]);
      const std::string mode=argv[1];
      bool failure=false,ran=false;
      auto run=[&](const std::string &name,const std::function<void()> &f){
        if(mode!="smoke" && mode!="full" && mode!=name) return;
        ran=true;
        try { f(); std::cout<<"RESULT "<<name<<" PASS\n"; }
        catch(const std::exception &e)
          { failure=true; std::cerr<<"RESULT "<<name<<" FAIL "<<e.what()<<'\n'; }
      };
      const bool full=mode=="full";
      run("invariants",[&]{invariants(c);});
      run("diffusion",[&]{diffusion(c,full);});
      run("temporal",[&]{temporal(c,full);});
      run("weno",[&]{weno(c,full);});
      run("mms",[&]{mms(c,full);});
      run("reflection",[&]{reflection(c,full);});
      run("riemann",[&]{riemann(c,full);});
      if((mode=="smoke" && argc==5) || mode=="flame")
        run("flame",[&]{
          if(argc!=5) throw std::runtime_error("flame.csv argument required");
          flame(c,argv[4]);
        });
      if(!ran) throw std::runtime_error("unknown mode");
      return parallel::all(!failure)?0:1;
    }
  catch(const std::exception &e)
    { std::cerr<<"verification setup: "<<e.what()<<'\n'; return 1; }
}
