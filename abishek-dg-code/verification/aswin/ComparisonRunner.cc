#include "Boundary.h"
#include "DGOperator.h"
#include "TimeIntegrator.h"
#include "Limiter.h"
#include <deal.II/base/quadrature_lib.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>

using namespace reactive;
namespace
{
using Vector=DGOperator::Vector;
positivity::Statistics global_positivity_statistics(const DGOperator &op)
{
  const auto &local=op.positivity_statistics();
  auto total=local;
  total.checked_cells=parallel::sum(local.checked_cells);
  total.species_cells=parallel::sum(local.species_cells);
  total.nitrogen_cells=parallel::sum(local.nitrogen_cells);
  total.density_cells=parallel::sum(local.density_cells);
  total.thermodynamic_cells=parallel::sum(local.thermodynamic_cells);
  total.pressure_cells=parallel::sum(local.pressure_cells);
  total.pressure_limited_cells=parallel::sum(local.pressure_limited_cells);
  total.pressure_skipped_cells=parallel::sum(local.pressure_skipped_cells);
  total.min_pressure_factor=parallel::minimum(local.min_pressure_factor);
  total.max_face_pressure_change_before=parallel::maximum(local.max_face_pressure_change_before);
  total.max_face_pressure_change_after=parallel::maximum(local.max_face_pressure_change_after);
  total.min_species_factor=parallel::minimum(local.min_species_factor);
  total.min_full_state_factor=parallel::minimum(local.min_full_state_factor);
  total.max_mass_fraction_undershoot=parallel::maximum(local.max_mass_fraction_undershoot);
  total.max_relative_mean_error=parallel::maximum(local.max_relative_mean_error);
  return total;
}
void write_positivity_statistics(std::ostream &out,const positivity::Statistics &s)
{
  out<<"{\"checked_cells\":"<<s.checked_cells<<",\"species_cells\":"<<s.species_cells
     <<",\"nitrogen_cells\":"<<s.nitrogen_cells<<",\"density_cells\":"<<s.density_cells
     <<",\"thermodynamic_cells\":"<<s.thermodynamic_cells
     <<",\"pressure_cells\":"<<s.pressure_cells
     <<",\"pressure_limited_cells\":"<<s.pressure_limited_cells
     <<",\"pressure_skipped_cells\":"<<s.pressure_skipped_cells
     <<",\"min_pressure_factor\":"<<s.min_pressure_factor
     <<",\"max_face_pressure_change_before_Pa\":"<<s.max_face_pressure_change_before
     <<",\"max_face_pressure_change_after_Pa\":"<<s.max_face_pressure_change_after
     <<",\"min_species_factor\":"<<s.min_species_factor
     <<",\"min_full_state_factor\":"<<s.min_full_state_factor
     <<",\"max_mass_fraction_undershoot\":"<<s.max_mass_fraction_undershoot
     <<",\"max_relative_mean_error\":"<<s.max_relative_mean_error<<"}";
}
struct Input
{
  unsigned int cells=0,degree=0,ns=0;
  double length=0,outlet_pressure=0;
  State inlet;
  std::vector<std::vector<State>> nodes;
};
Input read_initial(const std::string &path,const Mechanism &m,const Physics &gas)
{
  std::ifstream in(path);
  Input a; std::string tag,name;
  in>>tag>>a.cells>>a.degree>>a.ns>>a.length;
  if(tag!="aswin_initial_v1" || a.ns!=m.n_species() || a.degree<1 || a.degree>3 ||
     a.cells<parallel::size() || !(a.length>0))
    throw std::runtime_error("Invalid comparison initial file: "+path);
  for(const auto &s:m.all_species())
    { in>>name; if(name!=s.name) throw std::runtime_error("Initial species order mismatch"); }
  auto read_state=[&] {
    double rho,u,T; in>>rho>>u>>T; State Y(a.ns);
    for(double &y:Y) in>>y;
    if(!in) throw std::runtime_error("Incomplete initial state");
    return gas.conservative(rho,u,T,Y);
  };
  in>>tag; if(tag!="inlet") throw std::runtime_error("Missing inlet state");
  a.inlet=read_state();
  in>>tag>>a.outlet_pressure;
  if(tag!="outlet_pressure" || !(a.outlet_pressure>0)) throw std::runtime_error("Missing outlet pressure");
  a.nodes.resize(a.cells,std::vector<State>(a.degree+1));
  for(unsigned int j=0;j<a.cells;++j)
    for(unsigned int n=0;n<=a.degree;++n)
      { unsigned int cell,node; in>>cell>>node;
        if(cell!=j || node!=n) throw std::runtime_error("Initial node order mismatch");
        a.nodes[j][n]=read_state(); }
  if(in>>tag) throw std::runtime_error("Extra initial file data");
  return a;
}

void check_chemistry(const std::string &path,const Mechanism &m,const Physics &gas)
{
  std::ifstream in(path); std::string tag,name;
  unsigned int ns=0,count=0; in>>tag>>ns>>count;
  if(tag!="chemistry_check_v1" || ns!=m.n_species() || !count)
    throw std::runtime_error("Invalid chemistry check file");
  for(const auto &s:m.all_species())
    { in>>name; if(name!=s.name) throw std::runtime_error("Chemistry check species mismatch"); }
  double worst_rate=0,worst_thermo=0;
  for(unsigned int q=0;q<count;++q)
    {
      double rho,T,p,e; in>>rho>>T>>p>>e; State Y(ns),expected(ns);
      for(double &y:Y) in>>y;
      for(double &v:expected) in>>v;
      if(!in) throw std::runtime_error("Incomplete chemistry check state");
      const State U=gas.conservative(rho,0,T,Y);
      const auto v=gas.primitive(U);
      worst_thermo=std::max({worst_thermo,std::abs(v.p-p)/p,
        std::abs(U[2]/rho-e)/std::max(1.0,std::abs(e)),std::abs(v.T-T)/T});
      const State actual=m.rates(rho,T,Y);
      double scale=1;
      for(double x:expected) scale=std::max(scale,std::abs(x));
      for(unsigned int k=0;k<ns;++k)
        worst_rate=std::max(worst_rate,std::abs(actual[k]-expected[k])/scale);
    }
  if(worst_rate>1e-8 || worst_thermo>1e-9)
    throw std::runtime_error("Imported Aswin chemistry does not match Cantera");
  std::cout<<"CHEMISTRY PASS states="<<count<<" rate_scaled_error="<<worst_rate
           <<" thermo_scaled_error="<<worst_thermo<<std::endl;
}

void profile(const std::string &path,const DGOperator &op,const Mechanism &m,
             const Vector &state,double time)
{
  const auto field=op.gather_solution(state);
  parallel::collective([&] {
    if(parallel::rank()!=0) return;
    std::ofstream out(path); if(!out) throw std::runtime_error("Cannot write "+path);
    out<<std::setprecision(17)<<"x,time,rho,u,T,p,rhoE";
    for(const auto &s:m.all_species()) out<<",Y_"<<s.name;
    out<<"\n";
    const dealii::QGaussLobatto<1> nodes(op.degree()+1);
    for(unsigned int j=0;j<op.global_n_cells();++j)
      for(const auto &point:nodes.get_points())
        {
          const double xi=point[0];
          const State U=op.sample_global(field,j,xi);
          const auto v=op.gas().primitive(U);
          out<<op.global_x_left(j)+xi*(op.global_x_right(j)-op.global_x_left(j))
             <<","<<time<<","<<v.rho<<","<<v.u<<","<<v.T<<","<<v.p<<","<<U[2];
          for(double y:v.Y) out<<","<<y;
          out<<"\n";
        }
  });
}

State integrals(const DGOperator &op,const Vector &state)
{
  State values(op.n_components(),0.0);
  for(unsigned int j=0;j<op.n_cells();++j)
    {
      const auto U=op.mean(state,j); const double h=op.x_right(j)-op.x_left(j);
      for(unsigned int k=0;k<U.size();++k) values[k]+=h*U[k];
    }
  for(double &value:values) value=parallel::sum(value);
  return values;
}
}

int main(int argc,char **argv)
{
  parallel::Session mpi(argc,argv);
  try
    {
      std::map<std::string,std::string> args;
      for(int i=1;i<argc;++i)
        {
          std::string key=argv[i];
          if(key=="--help")
            { std::cout<<"reactive_aswin_comparison --case 0|1|2 --mechanism FILE "
              <<"--transport FILE --chemistry-check FILE --initial FILE --output DIR "
              <<"--flux lf|hllc --viscous sipg|br2 --final-time S "
              <<"[--time-integrator imex|lserk2|lserk3|lserk4 --implicit-split chemistry|coupled --chemistry-cfl 0.5 --correction conservative|aswin|species --mass-matrix exact|lobatto --diffusion-cfl 0.5 --cfl 0.15 --dt-max S --fixed-dt S --limiter 0|1 --max-steps N]\n"; return 0; }
          if(key.rfind("--",0)!=0 || i+1>=argc || !args.emplace(key,argv[++i]).second)
            throw std::runtime_error("Invalid argument: "+key);
        }
      auto take=[&](const std::string &key,const std::string &fallback="") {
        auto it=args.find(key); if(it==args.end()) return fallback;
        std::string result=it->second; args.erase(it); return result;
      };
      const int case_id=std::stoi(take("--case","-1"));
      const std::string mechanism_file=take("--mechanism"),transport_file=take("--transport"),
        check_file=take("--chemistry-check"),initial_file=take("--initial"),
        output=take("--output"),flux_name=take("--flux","hllc"),viscous_name=take("--viscous","br2");
      const double final_time=std::stod(take("--final-time","0")),
        cfl=std::stod(take("--cfl","0.15")),dt_max=std::stod(take("--dt-max","1e100")),
        fixed_dt=std::stod(take("--fixed-dt","0")),
        diffusion_cfl=std::stod(take("--diffusion-cfl","0.5")),chemistry_cfl=std::stod(take("--chemistry-cfl","0.5"));
      const unsigned int max_steps=std::stoul(take("--max-steps","1000000"));
      const int use_limiter=std::stoi(take("--limiter","0"));
      const auto correction=positivity::parse_method(take("--correction","aswin"));
      const auto mass_matrix=parse_mass_matrix(take("--mass-matrix","exact"));
      const auto split=parse_implicit_split(take("--implicit-split","chemistry"));
      const auto time_method=parse_time_method(take("--time-integrator","imex"));
      if(!args.empty() || case_id<0 || case_id>2 || mechanism_file.empty() || output.empty() ||
         !(final_time>0 && cfl>0 && cfl<=0.2 && dt_max>0 && diffusion_cfl>0 && diffusion_cfl<=1 && chemistry_cfl>0 && chemistry_cfl<=1) || !max_steps ||
         !std::isfinite(final_time) || !std::isfinite(cfl) || !std::isfinite(dt_max) ||
         !std::isfinite(fixed_dt) || fixed_dt<0 || fixed_dt>dt_max ||
         (use_limiter!=0 && use_limiter!=1) || (flux_name!="lf" && flux_name!="hllc") ||
         (viscous_name!="sipg" && viscous_name!="br2"))
        throw std::runtime_error("Invalid comparison configuration");
      Mechanism mechanism; parallel::collective([&] { mechanism.load(mechanism_file); });
      Physics gas(mechanism,case_id!=1);
      parallel::collective([&] { if(!check_file.empty()) check_chemistry(check_file,mechanism,gas); });
      Input input; parallel::collective([&] { input=read_initial(initial_file,mechanism,gas); });
      parallel::collective([&] {
        if(parallel::rank()!=0) return;
        if(std::filesystem::exists(output+"/initial.csv")) throw std::runtime_error("Output already exists: "+output);
        std::filesystem::create_directories(output);
      });
      Transport transport(mechanism,gas);
      if(case_id==2) parallel::collective([&] { transport.load(transport_file); });
      // The supplied Aswin source copies outer face states; its periodic flag
      // does not connect the first and last ranks. Match the actual behavior.
      CharacteristicBoundary boundary(gas,input.inlet,input.nodes.back().back(),BoundaryMode::extrapolate);
      const auto method=case_id!=2?ViscousMethod::none:
        viscous_name=="sipg"?ViscousMethod::sipg:ViscousMethod::br2;
      DGOperator op(gas,boundary,input.degree,input.cells,0,input.length,
        flux_name=="lf"?FluxType::lf:FluxType::hllc,0.05,10,false,
        case_id==2?&transport:nullptr,method,TransportBoundary::extrapolate,8.0,4.0,correction,mass_matrix);
      Vector state; state.reinit(op.n_dofs());
      const dealii::QGaussLobatto<1> nodes(input.degree+1);
      const dealii::QGauss<1> quad(2*input.degree+4);
      parallel::collective([&] {
        for(unsigned int j=0;j<op.n_cells();++j)
          {
            std::vector<State> values(quad.size(),State(op.n_components(),0));
            for(unsigned int q=0;q<quad.size();++q)
              for(unsigned int a=0;a<=input.degree;++a)
                {
                  double basis=1;
                  for(unsigned int b=0;b<=input.degree;++b)
                    if(a!=b) basis*=(quad.point(q)[0]-nodes.point(b)[0])/(nodes.point(a)[0]-nodes.point(b)[0]);
                  for(unsigned int k=0;k<op.n_components();++k)
                    values[q][k]+=basis*input.nodes[op.first_global_cell()+j][a][k];
                }
            op.project_cell(state,j,quad,values,false);
          }
      });
      const State raw_integrals=integrals(op,state);
      op.enforce_positivity(state);
      const auto initial_positivity=global_positivity_statistics(op);
      std::cout<<"INITIAL CORRECTION species_cells="<<initial_positivity.species_cells
        <<" nitrogen_cells="<<initial_positivity.nitrogen_cells
        <<" density_cells="<<initial_positivity.density_cells
        <<" thermodynamic_cells="<<initial_positivity.thermodynamic_cells
        <<" min_species_factor="<<initial_positivity.min_species_factor
        <<" pressure_cells="<<initial_positivity.pressure_cells
        <<" face_dp_after_Pa="<<initial_positivity.max_face_pressure_change_after
        <<" mean_error="<<initial_positivity.max_relative_mean_error<<std::endl;
      const State initial_integrals=integrals(op,state);
      profile(output+"/initial.csv",op,mechanism,state,0);
      Limiter limiter(op,use_limiter!=0,0.08);
      TimeIntegrator integrator(op,limiter,time_method,split);
      if(case_id==2) integrator.set_stage_boundary([&](Vector &v) {
        op.set_boundary_node(v,0,input.inlet);
        if(op.owns_boundary(1))
          {
            const double xi=nodes.point(input.degree-1)[0];
            const auto inside=gas.primitive(op.sample(v,op.n_cells()-1,xi));
            op.set_boundary_node(v,1,gas.conservative_from_pressure(
              inside.rho,inside.u,input.outlet_pressure,inside.Y));
          }
      });
      std::ofstream history;
      parallel::collective([&] {
        if(parallel::rank()!=0) return;
        history.open(output+"/history.csv"); if(!history) throw std::runtime_error("Cannot write history");
        history<<"step,time,dt,retries,wall_seconds,newton_iterations,gmres_iterations,dt_advection,dt_diffusion,explicit_seconds,implicit_residual_seconds,implicit_solve_seconds,preconditioner_seconds,limiter_seconds,dt_chemistry,chemistry_limit_seconds,chemistry_rhs_seconds,rhs_evaluations\n";
      });
      std::cout<<"case="<<case_id<<" ranks="<<parallel::size()<<" global_cells="<<input.cells
        <<" properties=Cantera"
        <<" degree="<<input.degree<<" flux="<<flux_name<<" viscous="
        <<(case_id==2?viscous_name:"disabled (Aswin case inviscid)")
        <<" correction="<<positivity::method_name(correction)
        <<" mass_matrix="<<mass_matrix_name(mass_matrix)<<" implicit_split="
        <<(time_method==TimeMethod::imex?implicit_split_name(split):"none")
        <<" time_integrator="<<time_method_name(time_method)
        <<" cfl="<<cfl<<" diffusion_cfl="<<diffusion_cfl<<" chemistry_cfl="<<chemistry_cfl
        <<" timestep_policy="<<(fixed_dt>0?"fixed":"automatic")<<std::endl;
      const auto timestep_limits=[&] {
        if(fixed_dt>0) {
          TimeStepLimits limits;
          limits.advection=limits.diffusion=limits.chemistry=std::numeric_limits<double>::infinity();
          limits.combined=fixed_dt;
          return limits;
        }
        return integrator.timestep_limits(state,cfl,diffusion_cfl,chemistry_cfl);
      };
      const auto initial_limits=timestep_limits();
      if(fixed_dt>0)
        std::cout<<"INITIAL TIMESTEP fixed="<<fixed_dt<<" automatic_limits=disabled"<<std::endl;
      else
        std::cout<<"INITIAL TIMESTEP advection="<<initial_limits.advection
          <<" diffusion="<<initial_limits.diffusion<<" chemistry="<<initial_limits.chemistry
          <<" combined="<<initial_limits.combined<<std::endl;
      unsigned int step=0,total_retries=0;
      double time=0,dt_min=std::numeric_limits<double>::infinity(),dt_largest=0;
      double step_seconds=0,explicit_seconds=0,implicit_residual_seconds=0,
        implicit_solve_seconds=0,preconditioner_seconds=0,limiter_seconds=0,
        chemistry_limit_seconds=0,chemistry_rhs_seconds=0;
      const auto started=std::chrono::steady_clock::now();
      while(time<final_time && step<max_steps)
        {
          const auto step_started=std::chrono::steady_clock::now();
          const auto limits=timestep_limits();
          double dt=std::min({final_time-time,dt_max,limits.combined});
          bool accepted=false; unsigned int retries=0; std::string error;
          for(;retries<16;++retries)
            {
              Vector trial=state;
              try { integrator.step(trial,time,dt); state=trial; accepted=true; break; }
              catch(const std::exception &e)
                {
                  error=e.what();
                  if(fixed_dt>0) throw std::runtime_error("Fixed timestep failed at step "+
                    std::to_string(step+1)+": "+error);
                  std::cerr<<"retry step="<<step+1<<" dt="<<dt<<" "<<error<<std::endl; dt*=0.5;
                }
            }
          if(!accepted || !(dt>0) || time+dt==time) throw std::runtime_error("Step failed: "+error);
          time+=dt; ++step; total_retries+=retries;
          dt_min=std::min(dt_min,dt); dt_largest=std::max(dt_largest,dt);
          const double wall=std::chrono::duration<double>(std::chrono::steady_clock::now()-step_started).count();
          const auto &stats=integrator.last_step_statistics();
          step_seconds+=wall;
          explicit_seconds+=stats.explicit_seconds;
          implicit_residual_seconds+=stats.implicit_residual_seconds;
          implicit_solve_seconds+=stats.implicit.solve_seconds;
          preconditioner_seconds+=stats.implicit.preconditioner_seconds;
          limiter_seconds+=stats.limiter_seconds;
          chemistry_limit_seconds+=limits.chemistry_seconds;
          chemistry_rhs_seconds+=stats.chemistry_seconds;
          if(parallel::rank()==0)
            {
              history<<std::setprecision(17)<<step<<","<<time<<","<<dt<<","<<retries<<","<<wall
                <<","<<stats.implicit.newton_iterations<<","<<stats.implicit.gmres_iterations
                <<","<<limits.advection<<","<<limits.diffusion<<","<<stats.explicit_seconds
                <<","<<stats.implicit_residual_seconds<<","<<stats.implicit.solve_seconds
                <<","<<stats.implicit.preconditioner_seconds<<","<<stats.limiter_seconds
                <<","<<limits.chemistry<<","<<limits.chemistry_seconds<<","<<stats.chemistry_seconds
                <<","<<stats.rhs_evaluations<<"\n";
              history.flush();
            }
          std::cout<<"step="<<step<<" t="<<std::setprecision(10)<<time<<" dt="<<dt
            <<" wall_s="<<wall<<" remaining_s="<<final_time-time<<std::endl;
        }
      if(time<final_time) throw std::runtime_error("Maximum step count reached");
      profile(output+"/final.csv",op,mechanism,state,time);
      const State end_integrals=integrals(op,state);
      const auto total_positivity=global_positivity_statistics(op);
      const double wall=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
      parallel::collective([&] {
        if(parallel::rank()!=0) return;
        std::ofstream out(output+"/summary.json"); if(!out) throw std::runtime_error("Cannot write summary");
        out<<std::setprecision(17)<<"{\"completed\":true,\"case\":"<<case_id<<",\"ranks\":"<<parallel::size()
           <<",\"cells\":"<<input.cells<<",\"degree\":"<<input.degree<<",\"final_time\":"<<time
           <<",\"steps\":"<<step<<",\"retries\":"<<total_retries<<",\"dt_min\":"<<dt_min
           <<",\"dt_max\":"<<dt_largest<<",\"wall_seconds\":"<<wall
           <<",\"step_wall_seconds\":"<<step_seconds
           <<",\"explicit_seconds\":"<<explicit_seconds
           <<",\"implicit_residual_seconds\":"<<implicit_residual_seconds
           <<",\"implicit_solve_seconds\":"<<implicit_solve_seconds
           <<",\"preconditioner_seconds\":"<<preconditioner_seconds
           <<",\"limiter_seconds\":"<<limiter_seconds
           <<",\"implicit_split\":\""<<(time_method==TimeMethod::imex?implicit_split_name(split):"none")<<"\""
           <<",\"time_integrator\":\""<<time_method_name(time_method)<<"\""
           <<",\"properties_backend\":\"direct_Cantera\""
           <<",\"timestep_policy\":\""<<(fixed_dt>0?"fixed":"automatic")<<"\""
           <<",\"fixed_dt\":";
        if(fixed_dt>0) out<<fixed_dt; else out<<"null";
        out
           <<",\"stages\":"<<(time_method==TimeMethod::lserk2?2:time_method==TimeMethod::lserk3?3:time_method==TimeMethod::lserk4?5:4)
           <<",\"chemistry_cfl\":"<<chemistry_cfl
           <<",\"chemistry_limit_seconds\":"<<chemistry_limit_seconds
           <<",\"chemistry_rhs_seconds\":"<<chemistry_rhs_seconds
           <<",\"diffusion_cfl\":"<<diffusion_cfl
           <<",\"initial_dt_advection\":";
        if(std::isfinite(initial_limits.advection)) out<<initial_limits.advection; else out<<"null";
        out<<",\"initial_dt_diffusion\":";
        if(std::isfinite(initial_limits.diffusion)) out<<initial_limits.diffusion; else out<<"null";
        out<<",\"initial_dt_chemistry\":";
        if(std::isfinite(initial_limits.chemistry)) out<<initial_limits.chemistry; else out<<"null";
        out<<",\"initial_dt_combined\":"<<initial_limits.combined
           <<",\"mass_initial\":"<<initial_integrals[0]<<",\"mass_final\":"<<end_integrals[0]
           <<",\"energy_initial\":"<<initial_integrals[2]<<",\"energy_final\":"<<end_integrals[2]
           <<",\"correction\":\""<<positivity::method_name(correction)<<"\""
           <<",\"volume_quadrature\":\""<<(correction==positivity::Method::aswin?"nodal_Gauss_Lobatto":"overintegrated_Gauss")<<"\""
           <<",\"mass_matrix\":\""<<mass_matrix_name(mass_matrix)<<"\""
           <<",\"projection_mass_matrix\":\"exact_Gauss\""
           <<",\"positivity_initial\":";
        write_positivity_statistics(out,initial_positivity);
        out<<",\"positivity_attempts\":";
        write_positivity_statistics(out,total_positivity);
        out<<",\"initial_correction_integral_change\":[";
        for(unsigned int k=0;k<initial_integrals.size();++k)
          { if(k) out<<","; out<<initial_integrals[k]-raw_integrals[k]; }
        out<<"]";
        out<<"}\n";
      });
      std::cout<<"Completed comparison run at t="<<time<<std::endl;
      return 0;
    }
  catch(const std::exception &e)
    { std::cerr<<"Comparison error: "<<e.what()<<std::endl; return 1; }
}
