#include "BenchmarkConfig.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>

namespace reactive::adg
{
Config Config::parse(int argc,char **argv)
{
  Config c;
  std::map<std::string,std::string> args;
  for(int i=1;i<argc;++i)
    {
      const std::string key=argv[i];
      if(key=="--help")
        {
          std::cout<<"reactive_adg_benchmark --case autoignition|detonation "
            <<"--mechanism FILE --transport FILE --output DIRECTORY "
            <<"[--cells N --degree P --viscous sipg|br2|none --flux lf|hllc|hllc_lm "
            <<"--final-time S --cfl VALUE --dt-max S --output-dt S --limiter 0|1 "
            <<"--length M --samples-per-cell N --profile-points N --max-steps N --progress-every N "
            <<"--conservation-tolerance VALUE] "
            <<"[auto: --pressure PA --temperature K --peak-temperature K --phi VALUE "
            <<"--nitrogen-oxygen VALUE --sigma M] "
            <<"[detonation: --shock-state FILE --shock-position M]\n";
          return c;
        }
      if(key.rfind("--",0)!=0 || i+1>=argc || !args.emplace(key,argv[++i]).second)
        throw std::runtime_error("Invalid or duplicate argument: "+key);
    }
  auto take=[&](const std::string &key,const std::string &fallback) {
    const auto it=args.find(key);
    if(it==args.end()) return fallback;
    const std::string value=it->second; args.erase(it); return value;
  };
  auto number=[&](const std::string &key,double fallback) {
    const std::string value=take(key,"");
    if(value.empty()) return fallback;
    std::size_t end=0;
    const double result=std::stod(value,&end);
    if(end!=value.size() || !std::isfinite(result))
      throw std::runtime_error("Expected finite number: "+key);
    return result;
  };
  auto integer=[&](const std::string &key,unsigned int fallback) {
    const double value=number(key,fallback);
    if(value<0 || value!=std::floor(value) ||
       value>std::numeric_limits<unsigned int>::max())
      throw std::runtime_error("Expected nonnegative integer: "+key);
    return static_cast<unsigned int>(value);
  };
  c.case_name=take("--case","");
  if(c.case_name!="autoignition" && c.case_name!="detonation")
    throw std::runtime_error("--case must be autoignition or detonation");
  const bool automatic=c.case_name=="autoignition";
  c.mechanism=take("--mechanism",""); c.transport=take("--transport","");
  c.output=take("--output",""); c.shock_state=take("--shock-state","");
  c.viscous_name=take("--viscous",c.viscous_name);
  c.flux_name=take("--flux",automatic?"lf":"hllc");
  c.cells=integer("--cells",automatic?128:2000);
  c.degree=integer("--degree",automatic?1:2);
  c.samples_per_cell=integer("--samples-per-cell",8);
  c.profile_points=integer("--profile-points",8192);
  c.max_steps=integer("--max-steps",c.max_steps);
  c.progress_every=integer("--progress-every",c.progress_every);
  c.length=number("--length",automatic?0.005:0.2);
  c.final_time=number("--final-time",automatic?1.4e-4:9e-5);
  c.output_dt=number("--output-dt",c.final_time/200);
  c.cfl=number("--cfl",c.cfl); c.dt_max=number("--dt-max",c.dt_max);
  c.pressure=number("--pressure",c.pressure);
  c.temperature=number("--temperature",c.temperature);
  c.peak_temperature=number("--peak-temperature",c.peak_temperature);
  c.phi=number("--phi",c.phi);
  c.nitrogen_oxygen=number("--nitrogen-oxygen",c.nitrogen_oxygen);
  c.sigma=number("--sigma",c.sigma);
  c.shock_position=number("--shock-position",c.shock_position);
  c.conservation_tolerance=number("--conservation-tolerance",c.conservation_tolerance);
  const unsigned int limiter=integer("--limiter",1);
  if(limiter>1) throw std::runtime_error("--limiter must be 0 or 1");
  c.limiter=limiter;
  if(!args.empty()) throw std::runtime_error("Unknown argument: "+args.begin()->first);
  if(c.viscous_name=="sipg") c.viscous=ViscousMethod::sipg;
  else if(c.viscous_name=="br2") c.viscous=ViscousMethod::br2;
  else if(c.viscous_name=="none") c.viscous=ViscousMethod::none;
  else throw std::runtime_error("Unknown viscous method");
  if(c.flux_name=="lf") c.flux=FluxType::lf;
  else if(c.flux_name=="hllc") c.flux=FluxType::hllc;
  else if(c.flux_name=="hllc_lm") c.flux=FluxType::hllc_low_mach;
  else throw std::runtime_error("Unknown convective flux");
  if(c.mechanism.empty() || c.output.empty() || c.cells<2 ||
     (c.viscous!=ViscousMethod::none && c.transport.empty()) ||
     !(c.length>0 && c.final_time>0 && c.output_dt>0 && c.dt_max>0 && c.cfl>0) ||
     c.cfl>0.2 || c.samples_per_cell<2 || c.profile_points<16 || !c.max_steps || !c.progress_every ||
     !(c.conservation_tolerance>0) ||
     (automatic && !(c.pressure>0 && c.temperature>0 &&
                    c.peak_temperature>c.temperature && c.phi>0 &&
                    c.nitrogen_oxygen>0 && c.sigma>0 && c.sigma<c.length/2)) ||
     (!automatic && (c.shock_state.empty() ||
                     !(c.shock_position>0 && c.shock_position<c.length))))
    throw std::runtime_error("Invalid benchmark configuration (CFL must be <= 0.2)");
  return c;
}

void Config::write(const std::string &file) const
{
  std::ofstream out(file);
  if(!out) throw std::runtime_error("Cannot write benchmark configuration");
  out<<std::setprecision(17)
     <<"case "<<case_name<<"\nmechanism "<<mechanism<<"\ntransport "<<transport
     <<"\nviscous "<<viscous_name<<"\nflux "<<flux_name<<"\ncells "<<cells
     <<"\ndegree "<<degree<<"\nlength_m "<<length<<"\nfinal_time_s "<<final_time
     <<"\ncfl "<<cfl<<"\ndt_max_s "<<dt_max<<"\noutput_dt_s "<<output_dt
     <<"\nlimiter "<<limiter<<"\nsamples_per_cell "<<samples_per_cell
     <<"\nprofile_points "<<profile_points
     <<"\npressure_Pa "<<pressure<<"\ntemperature_K "<<temperature
     <<"\npeak_temperature_K "<<peak_temperature<<"\nphi "<<phi
     <<"\nnitrogen_oxygen_molar_ratio "<<nitrogen_oxygen<<"\nsigma_m "<<sigma
     <<"\nshock_position_m "<<shock_position<<"\nshock_state "<<shock_state
     <<"\nconservation_tolerance "<<conservation_tolerance
     <<"\ncomparison MODEL_VARIANT_NOT_EXACT_PAPER_REPRODUCTION\n";
}

ShockState ShockState::load(const std::string &file,const Mechanism &mechanism)
{
  std::ifstream in(file);
  if(!in) throw std::runtime_error("Cannot open CJ state file: "+file);
  ShockState s;
  std::string line;
  bool names_checked=false,version_checked=false;
  while(std::getline(in,line))
    {
      line.erase(line.find('#')==std::string::npos?line.size():line.find('#'));
      std::istringstream row(line); std::string key;
      if(!(row>>key)) continue;
      if(key=="format") { std::string v; row>>v; version_checked=v=="adg_shock_v1"; }
      else if(key=="species")
        {
          for(const auto &species:mechanism.all_species())
            { std::string name; row>>name;
              if(name!=species.name) throw std::runtime_error("CJ species order mismatch"); }
          std::string extra;
          if(row>>extra) throw std::runtime_error("Extra CJ species");
          names_checked=true;
        }
      else if(key=="upstream" || key=="postshock")
        {
          State &state=key=="upstream"?s.upstream:s.postshock;
          double value;
          while(row>>value) state.push_back(value);
        }
      else if(key=="cj_speed_m_per_s") row>>s.cj_speed;
      else if(key=="vn_pressure_Pa") row>>s.vn_pressure;
      else if(key=="vn_temperature_K") row>>s.vn_temperature;
      else if(key=="mechanism_sha256") row>>s.mechanism_sha256;
      else throw std::runtime_error("Unknown CJ state key: "+key);
    }
  if(!version_checked || !names_checked || s.mechanism_sha256.empty() ||
     s.upstream.size()!=mechanism.n_species()+3 ||
     s.postshock.size()!=mechanism.n_species()+3 ||
     !(s.cj_speed>0 && s.vn_pressure>0 && s.vn_temperature>0))
    throw std::runtime_error("Incomplete CJ state file");
  for(const State *state:{&s.upstream,&s.postshock})
    for(double value:*state)
      if(!std::isfinite(value)) throw std::runtime_error("Nonfinite CJ state");
  return s;
}
}
