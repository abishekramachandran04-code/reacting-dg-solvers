#include "Diagnostics.h"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <numeric>
#include <stdexcept>

namespace reactive::adg
{
namespace
{
double relative(double a,double b)
{ return std::abs(a-b)/std::max(std::abs(b),1e-30); }
}
Diagnostics::Diagnostics(const Config &c,const Mechanism &m,const DGOperator &o,
                         const DGOperator::Vector &state,double p0,double pv)
  :config(c),mechanism(m),op(o),upstream_pressure(p0),frozen_shock_pressure(pv)
{
  // Atom inventories are diagnostics for the supplied hydrogen mechanism.
  // Reject unsupported names rather than silently invent element counts.
  for(unsigned int k=0;k<m.n_species();++k)
    {
      const auto &name=m.all_species()[k].name;
      unsigned int h=0,oxygen=0;
      if(name=="H2") { h=2; hydrogen_index=static_cast<int>(k); }
      else if(name=="H") h=1;
      else if(name=="O") oxygen=1;
      else if(name=="O2") oxygen=2;
      else if(name=="OH") { h=1; oxygen=1; }
      else if(name=="H2O") { h=2; oxygen=1; }
      else if(name=="HO2") { h=1; oxygen=2; }
      else if(name=="H2O2") { h=2; oxygen=2; }
      else if(name!="AR" && name!="Ar" && name!="N2")
        throw std::runtime_error("ADG inventory diagnostics do not know species "+name);
      H.push_back(h); O.push_back(oxygen);
    }
  if(hydrogen_index<0) throw std::runtime_error("Benchmark requires H2");
  parallel::collective([&] {
  if(parallel::rank()!=0) return;
  history.open(c.output+"/history.csv"); snapshots.open(c.output+"/snapshots.csv");
  if(!history || !snapshots) throw std::runtime_error("Cannot create benchmark histories");
  history<<std::setprecision(17)
    <<"time_s,step,dt_s,retries,wall_seconds,mass_kg_per_m2,momentum,energy_J_per_m2,"
    <<"H_atoms_mol_per_m2,O_atoms_mol_per_m2,mass_relative_drift,momentum_scaled_drift,"
    <<"energy_relative_drift,element_relative_drift,T_min_K,T_max_K,p_min_Pa,p_max_Pa,"
    <<"rho_min,Y_min,Y_sum_error,qdot_max_W_per_m3,H2_mass_kg_per_m2,"
    <<"left_front_m,right_front_m,shock_position_m,near_shock_p_Pa,"
    <<"T_at_near_shock_p_K,symmetry_T_rms_K,symmetry_u_rms_m_per_s\n";
  snapshots<<"time_s,step,file\n"<<std::setprecision(17);
  });
  initial=measure(state,0,0,0,0,0);
  max_mass_drift=max_momentum_drift=max_energy_drift=max_element_drift=0;
}

State Diagnostics::at(const DGOperator::Vector &state,double x) const
{
  (void)state;
  const double scaled=std::clamp(x/config.length,0.0,1.0)*op.global_n_cells();
  const unsigned int cell=std::min(op.global_n_cells()-1,static_cast<unsigned int>(scaled));
  return op.sample_global(global_field,cell,std::clamp(scaled-cell,0.0,1.0));
}

double Diagnostics::heat_release(const Primitive &v) const
{
  const State rates=mechanism.rates(v.rho,v.T,v.Y);
  double q=0;
  for(unsigned int k=0;k<rates.size();++k) q-=mechanism.all_species()[k].h(v.T)*rates[k];
  return q;
}

Measurement Diagnostics::measure(const DGOperator::Vector &state,double time,
                                 unsigned int step,double dt,unsigned int retries,
                                 double wall_seconds)
{
  global_field=op.gather_solution(state);
  Measurement m; m.time=time; m.step=step; m.dt=dt;
  m.retries=retries; m.wall_seconds=parallel::maximum(wall_seconds);
  parallel::collective([&] {
  for(unsigned int cell=0;cell<op.n_cells();++cell)
    {
      const State mean=op.mean(state,cell);
      const double h=op.x_right(cell)-op.x_left(cell);
      m.mass+=h*mean[0]; m.momentum+=h*mean[1]; m.energy+=h*mean[2];
      State partial(mechanism.n_species());
      double sum=0;
      for(unsigned int k=0;k+1<partial.size();++k)
        { partial[k]=mean[3+k]; sum+=partial[k]; }
      partial.back()=mean[0]-sum;
      m.hydrogen_mass+=h*partial[hydrogen_index];
      for(unsigned int k=0;k<partial.size();++k)
        {
          const double mol=h*partial[k]/mechanism.all_species()[k].molecular_weight;
          m.hydrogen_atoms+=H[k]*mol; m.oxygen_atoms+=O[k]*mol;
        }
    }
  });
  for(double *value:{&m.mass,&m.momentum,&m.energy,&m.hydrogen_mass,
                     &m.hydrogen_atoms,&m.oxygen_atoms})
    *value=parallel::sum(*value);
  const unsigned int count=std::max(config.samples_per_cell,2*op.degree()+4);
  std::vector<double> xs,ps,Ts;
  xs.reserve(op.n_cells()*count+1); ps.reserve(xs.capacity()); Ts.reserve(xs.capacity());
  // Both face traces are inspected, including the boundary traces.
  parallel::collective([&] {
  for(unsigned int cell=0;cell<op.n_cells();++cell)
    for(unsigned int q=0;q<=count;++q)
      {
        const double xi=static_cast<double>(q)/count;
        const double x=op.x_left(cell)+(op.x_right(cell)-op.x_left(cell))*xi;
        const auto v=op.gas().primitive(op.sample(state,cell,xi));
        m.min_T=std::min(m.min_T,v.T); m.max_T=std::max(m.max_T,v.T);
        m.min_p=std::min(m.min_p,v.p); m.max_p=std::max(m.max_p,v.p);
        m.min_rho=std::min(m.min_rho,v.rho);
        for(double y:v.Y) m.min_Y=std::min(m.min_Y,y);
        m.closure_error=std::max(m.closure_error,
          std::abs(std::accumulate(v.Y.begin(),v.Y.end(),0.0)-1));
        m.max_qdot=std::max(m.max_qdot,heat_release(v));
        xs.push_back(x); ps.push_back(v.p); Ts.push_back(v.T);
      }
  });
  for(double *value:{&m.min_T,&m.min_p,&m.min_rho,&m.min_Y})
    *value=parallel::minimum(*value);
  for(double *value:{&m.max_T,&m.max_p,&m.closure_error,&m.max_qdot})
    *value=parallel::maximum(*value);
  xs=parallel::all_gather(xs); ps=parallel::all_gather(ps); Ts=parallel::all_gather(Ts);
  if(initial.mass!=0)
    {
      m.mass_drift=relative(m.mass,initial.mass);
      m.energy_drift=relative(m.energy,initial.energy);
      const auto reference=op.gas().primitive(at(state,config.length/2));
      m.momentum_drift=std::abs(m.momentum-initial.momentum)/
        std::max(initial.mass*reference.c,1e-30);
      m.element_drift=std::max(relative(m.hydrogen_atoms,initial.hydrogen_atoms),
                               relative(m.oxygen_atoms,initial.oxygen_atoms));
    }
  if(config.case_name=="autoignition")
    {
      constexpr double threshold=1500;
      bool found=false;
      for(unsigned int i=0;i<Ts.size();++i)
        if(Ts[i]>=threshold)
          {
            double x=xs[i];
            if(i && Ts[i-1]<threshold && Ts[i]!=Ts[i-1])
              x=xs[i-1]+(xs[i]-xs[i-1])*(threshold-Ts[i-1])/(Ts[i]-Ts[i-1]);
            if(!found) { m.left_front=x; found=true; }
            m.right_front=xs[i];
            if(i+1<Ts.size() && Ts[i+1]<threshold && Ts[i+1]!=Ts[i])
              m.right_front=xs[i]+(xs[i+1]-xs[i])*(threshold-Ts[i])/(Ts[i+1]-Ts[i]);
          }
      for(unsigned int i=0;i<128;++i)
        {
          const double x=(i+0.5)*config.length/256;
          const auto a=op.gas().primitive(at(state,x));
          const auto b=op.gas().primitive(at(state,config.length-x));
          m.symmetry_T+=(a.T-b.T)*(a.T-b.T);
          m.symmetry_u+=(a.u+b.u)*(a.u+b.u);
        }
      m.symmetry_T=std::sqrt(m.symmetry_T/128);
      m.symmetry_u=std::sqrt(m.symmetry_u/128);
      max_mass_drift=std::max(max_mass_drift,m.mass_drift);
      max_momentum_drift=std::max(max_momentum_drift,m.momentum_drift);
      max_energy_drift=std::max(max_energy_drift,m.energy_drift);
      max_element_drift=std::max(max_element_drift,m.element_drift);
    }
  else
    {
      // Leading right-moving front: rightmost falling pressure crossing.
      // This remains a diagnostic; analyze.py checks travel and fit quality.
      const double threshold=upstream_pressure+0.25*(frozen_shock_pressure-upstream_pressure);
      for(unsigned int i=1;i<ps.size();++i)
        if(ps[i-1]>=threshold && ps[i]<threshold && xs[i]>=config.shock_position)
          m.shock=xs[i-1]+(xs[i]-xs[i-1])*(threshold-ps[i-1])/(ps[i]-ps[i-1]);
      if(std::isfinite(m.shock))
        {
          double peak=0,Tpeak=0;
          const double window=8*op.min_h();
          for(unsigned int i=0;i<ps.size();++i)
            if(xs[i]<=m.shock && xs[i]>=m.shock-window && ps[i]>peak)
              { peak=ps[i]; Tpeak=Ts[i]; }
          m.near_shock_p=peak; m.T_at_near_shock_p=Tpeak;
        }
    }
  return m;
}

void Diagnostics::record(const Measurement &m)
{
  if(parallel::rank()!=0) return;
  history<<m.time<<','<<m.step<<','<<m.dt<<','<<m.retries<<','<<m.wall_seconds<<','
    <<m.mass<<','<<m.momentum<<','<<m.energy<<','<<m.hydrogen_atoms<<','<<m.oxygen_atoms<<','
    <<m.mass_drift<<','<<m.momentum_drift<<','<<m.energy_drift<<','<<m.element_drift<<','
    <<m.min_T<<','<<m.max_T<<','<<m.min_p<<','<<m.max_p<<','<<m.min_rho<<','
    <<m.min_Y<<','<<m.closure_error<<','<<m.max_qdot<<','<<m.hydrogen_mass<<','
    <<m.left_front<<','<<m.right_front<<','<<m.shock<<','<<m.near_shock_p<<','
    <<m.T_at_near_shock_p<<','<<m.symmetry_T<<','<<m.symmetry_u<<'\n';
  history.flush();
}

void Diagnostics::profile(const DGOperator::Vector &state,double time,
                          unsigned int number,unsigned int step)
{
  global_field=op.gather_solution(state);
  parallel::collective([&] {
  if(parallel::rank()!=0) return;
  const std::string name="profile_"+std::to_string(number)+".csv";
  std::ofstream out(config.output+"/"+name);
  if(!out) throw std::runtime_error("Cannot create benchmark profile");
  out<<std::setprecision(17)<<"x_m,time_s,rho_kg_per_m3,u_m_per_s,T_K,p_Pa,rhoE_J_per_m3,qdot_W_per_m3";
  for(const auto &s:mechanism.all_species()) out<<",Y_"<<s.name;
  out<<'\n';
  for(unsigned int i=0;i<config.profile_points;++i)
    {
      const double x=(i+0.5)*config.length/config.profile_points;
      const State U=at(state,x);
      const auto v=op.gas().primitive(U);
      out<<x<<','<<time<<','<<v.rho<<','<<v.u<<','<<v.T<<','<<v.p<<','<<U[2]<<','<<heat_release(v);
      for(double y:v.Y) out<<','<<y;
      out<<'\n';
    }
  snapshots<<time<<','<<step<<','<<name<<'\n'; snapshots.flush();
  });
}

bool Diagnostics::conserved() const
{
  return std::max({max_mass_drift,max_momentum_drift,
                  max_energy_drift,max_element_drift})<=config.conservation_tolerance;
}

void Diagnostics::finish(const Measurement &last,bool completed,const std::string &message)
{
  parallel::collective([&] {
  if(parallel::rank()!=0) return;
  std::ofstream out(config.output+"/summary.txt");
  if(!out) throw std::runtime_error("Cannot write benchmark summary");
  out<<std::setprecision(17)<<"completed "<<completed<<"\nmessage "<<message
     <<"\nfinal_time_s "<<last.time<<"\nsteps "<<last.step
     <<"\nretries "<<last.retries<<"\nwall_seconds "<<last.wall_seconds
     <<"\nmax_periodic_mass_relative_drift "<<max_mass_drift
     <<"\nmax_periodic_momentum_scaled_drift "<<max_momentum_drift
     <<"\nmax_periodic_energy_relative_drift "<<max_energy_drift
     <<"\nmax_periodic_element_relative_drift "<<max_element_drift
     <<"\nperiodic_conservation "<<(config.case_name!="autoignition"?"NOT_APPLICABLE":
                                          conserved()?"PASS":"FAIL")
     <<"\npaper_agreement NOT_ESTABLISHED_MODEL_VARIANT\n";
  });
}
}
