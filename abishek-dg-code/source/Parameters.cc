#include "Parameters.h"
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace reactive
{
void Parameters::load(const std::string &file)
{
  std::ifstream input(file);
  if (!input) throw std::runtime_error("Cannot open case: " + file);
  std::string line;
  while (std::getline(input,line))
    {
      const auto comment=line.find('#');
      if (comment!=std::string::npos) line.erase(comment);
      std::istringstream in(line);
      std::string key;
      if (!(in>>key)) continue;
      if (key=="mechanism") in>>mechanism;
      else if (key=="transport") in>>transport;
      else if (key=="output_prefix") in>>output_prefix;
      else if (key=="cells") in>>cells;
      else if (key=="degree") in>>degree;
      else if (key=="output_every") in>>output_every;
      else if (key=="max_steps") in>>max_steps;
      else if (key=="x_left") in>>x_left;
      else if (key=="x_right") in>>x_right;
      else if (key=="interface") in>>interface;
      else if (key=="final_time") in>>final_time;
      else if (key=="cfl") in>>cfl;
      else if (key=="diffusion_cfl") in>>diffusion_cfl;
      else if (key=="chemistry_cfl") in>>chemistry_cfl;
      else if (key=="bdf_relative_tolerance") in>>chemistry_integration.bdf_relative_tolerance;
      else if (key=="bdf_absolute_tolerance") in>>chemistry_integration.bdf_absolute_tolerance;
      else if (key=="bdf_max_steps") in>>chemistry_integration.bdf_max_steps;
      else if (key=="bdf_max_order") in>>chemistry_integration.bdf_max_order;
      else if (key=="bdf_step_statistics") {int value;in>>value;chemistry_integration.bdf_step_statistics=value!=0;}
      else if (key=="chemistry_max_substeps") in>>chemistry_integration.explicit_max_substeps;
      else if (key=="chemistry_estimator") { std::string value; in>>value; chemistry_estimator=parse_chemistry_estimator(value); }
      else if (key=="time_integrator") { std::string value; in>>value; time_integrator=parse_time_method(value); }
      else if (key=="mach_floor") in>>mach_floor;
      else if (key=="shock_guard") in>>shock_guard;
      else if (key=="jump_threshold") in>>jump_threshold;
      else if (key=="ihme_pressure_switch") in>>ihme.pressure_switch;
      else if (key=="reconstruction") {std::string s;in>>s;ihme.reconstruction=parse_reconstruction(s);}
      else if (key=="limiter_method") {std::string s;in>>s;limiter_method=parse_limiter_method(s);}
      else if (key=="sipg_penalty") in>>sipg_penalty;
      else if (key=="br2_eta") in>>br2_eta;
      else if (key=="viscous")
        {
          std::string value; in>>value;
          if (value=="none") viscous=ViscousMethod::none;
          else if (value=="sipg") viscous=ViscousMethod::sipg;
          else if (value=="br2") viscous=ViscousMethod::br2;
          else throw std::runtime_error("Unknown viscous method "+value);
        }
      else if (key=="transport_boundary")
        {
          std::string value; in>>value;
          if (value=="inlet_outlet") transport_boundary=TransportBoundary::inlet_outlet;
          else if (value=="zero_flux") transport_boundary=TransportBoundary::zero_flux;
          else throw std::runtime_error("Unknown transport boundary "+value);
        }
      else if (key=="limiter") { int x; in>>x; limiter=x!=0; }
      else if (key=="correction") { std::string value; in>>value; correction=positivity::parse_method(value); }
      else if (key=="chemistry_gauss_points") in>>chemistry_gauss_points;
      else if (key=="chemistry_quadrature")
        {
          std::string value; in>>value;
          if(value=="gauss") chemistry_gauss=true;
          else if(value=="gll") chemistry_gauss=false;
          else throw std::runtime_error("Unknown chemistry quadrature "+value);
        }
      else if (key=="mass_matrix") { std::string value; in>>value; mass_matrix=parse_mass_matrix(value); }
      else if (key=="projection") { std::string value; in>>value; projection=parse_initial_projection(value); }
      else if (key=="implicit_split") { std::string value; in>>value; implicit_split=parse_implicit_split(value); }
      else if (key=="boundary")
        {
          std::string value; in>>value;
          if (value=="periodic") periodic=true;
          else if (value=="characteristic") periodic=false;
          else throw std::runtime_error("Unknown boundary type " + value);
        }
      else if (key=="flux")
        {
          std::string value; in>>value;
          if (value=="lf") flux=FluxType::lf;
          else if (value=="hllc") flux=FluxType::hllc;
          else if (value=="hllc_lm") flux=FluxType::hllc_low_mach;
          else if (value=="ihme_hybrid") flux=FluxType::ihme_hybrid;
          else throw std::runtime_error("Unknown flux " + value);
        }
      else if (key=="left" || key=="right")
        {
          State &v=key=="left"?left:right;
          double x;
          while (in>>x) v.push_back(x);
        }
      else throw std::runtime_error("Unknown case parameter " + key);
    }
  const auto parent=std::filesystem::absolute(file).parent_path();
  if (mechanism.empty()) throw std::runtime_error("Missing mechanism file");
  mechanism=(parent/mechanism).lexically_normal().string();
  if (!transport.empty()) transport=(parent/transport).lexically_normal().string();
  output_prefix=(parent/output_prefix).lexically_normal().string();
  if (cells<2 || x_right<=x_left || final_time<=0 || cfl<=0 || !(diffusion_cfl>0 && diffusion_cfl<=1) ||
      !(chemistry_cfl>0 && chemistry_cfl<=1) ||
      output_every==0 || max_steps==0 || mach_floor<=0 || mach_floor>1 ||
      !(sipg_penalty>0) || !(br2_eta>0))
    throw std::runtime_error("Invalid numerical parameters");
}
} // namespace reactive
