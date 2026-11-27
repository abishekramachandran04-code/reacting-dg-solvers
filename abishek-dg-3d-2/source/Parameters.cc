#include "Parameters.h"
#include <deal.II/base/parameter_handler.h>
#include <deal.II/base/patterns.h>
#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>

namespace reactive
{
namespace
{
std::vector<std::string> split(const std::string &s)
{
  std::stringstream in(s);
  std::string v;
  std::vector<std::string> out;
  while (std::getline(in, v, ','))
  {
    const auto a = v.find_first_not_of(" \t\r"), b = v.find_last_not_of(" \t\r");
    out.push_back(a == std::string::npos ? "" : v.substr(a, b - a + 1));
  }
  return out;
}
Velocity triple(const std::string &s)
{
  const auto v = split(s);
  if (v.size() != 3)
    throw std::runtime_error("Expected three comma-separated values");
  Velocity a;
  for (unsigned d = 0; d < 3; ++d)
  {
    std::size_t n = 0;
    a[d] = std::stod(v[d], &n);
    if (n != v[d].size() || !std::isfinite(a[d]))
      throw std::runtime_error("Invalid mesh/velocity triple");
  }
  return a;
}
} // namespace
Parameters::Parameters()
{
  fluid_boundary.fill(BoundaryType::extrapolate);
  transport_boundary.fill(TransportBoundary::zero_flux);
  boundary_pressure.fill(-1);
}
void Parameters::read(const std::string &file)
{
  using namespace dealii;
  ParameterHandler p;
  p.enter_subsection("Mesh");
  p.declare_entry("cells", "2,2,2", Patterns::Anything());
  p.declare_entry("lower", "0,0,0", Patterns::Anything());
  p.declare_entry("upper", "0.001,0.001,0.001", Patterns::Anything());
  p.declare_entry("periodic", "true,true,true", Patterns::Anything());
  p.declare_entry("degree", "1", Patterns::Integer(0, 6));
  p.leave_subsection();
  p.enter_subsection("Physics");
  p.declare_entry("mechanism", mechanism, Patterns::Anything());
  p.declare_entry("reacting", "true", Patterns::Bool());
  p.declare_entry("diffusion", "true", Patterns::Bool());
  p.declare_entry("property model", "cantera", Patterns::Selection("cantera|constant"));
  p.declare_entry("br2 eta", "0", Patterns::Double(0));
  p.leave_subsection();
  p.enter_subsection("Numerics");
  p.declare_entry("initial projection", "nodal", Patterns::Selection("nodal"));
  p.declare_entry("mass", "exact", Patterns::Selection("exact"));
  p.declare_entry("fluid quadrature", "gll", Patterns::Selection("gll|gauss"));
  p.declare_entry("fluid gauss points", "0", Patterns::Integer(0, 32));
  p.declare_entry("chemistry quadrature", "gauss_p_plus_1", Patterns::Selection("gauss_p_plus_1|gauss"));
  p.declare_entry("chemistry gauss points", "0", Patterns::Integer(0, 32));
  p.declare_entry("correction", "aswin", Patterns::Selection("aswin|ching"));
  p.declare_entry("flux", "hllc", Patterns::Selection("hllc|lf"));
  p.declare_entry("viscous method", "br2", Patterns::Selection("br2"));
  p.declare_entry("viscous gradients", "conservative_chain_rule",
                  Patterns::Selection("conservative_chain_rule|nodal_primitive"));
  p.declare_entry("chemistry estimator", "cantera_bound", Patterns::Selection("cantera_bound"));
  p.leave_subsection();
  p.enter_subsection("Initial");
  p.declare_entry(
      "type", "uniform",
      Patterns::Selection(
          "uniform|density_wave|shear_wave|temperature_wave|hotspot|profile|taylor_green"));
  p.declare_entry("pressure", "101325", Patterns::Double(0));
  p.declare_entry("temperature", "1200", Patterns::Double(0));
  p.declare_entry("velocity", "0,0,0", Patterns::Anything());
  p.declare_entry("composition", composition, Patterns::Anything());
  p.declare_entry("composition basis", "mole", Patterns::Selection("mole|mass"));
  p.declare_entry("profile", "", Patterns::Anything());
  p.declare_entry("amplitude", "0.01", Patterns::Double());
  p.declare_entry("radius", "0.0001", Patterns::Double(0));
  p.declare_entry("wave direction", "0", Patterns::Integer(0, 2));
  p.declare_entry("velocity component", "1", Patterns::Integer(0, 2));
  p.declare_entry("wave number", "1", Patterns::Integer(1));
  p.leave_subsection();
  p.enter_subsection("Taylor Green");
  p.declare_entry("length scale", "0.001", Patterns::Double(0));
  p.declare_entry("velocity scale", "1", Patterns::Double(0));
  p.declare_entry("reference density", "1", Patterns::Double(0));
  p.declare_entry("thermodynamics", "uniform_temperature",
                  Patterns::Selection("uniform_temperature|uniform_density|profile"));
  p.leave_subsection();
  const char *names[6] = {"x lower", "x upper", "y lower", "y upper", "z lower", "z upper"};
  p.enter_subsection("Boundary");
  for (const auto name : names)
  {
    p.enter_subsection(name);
    p.declare_entry(
        "fluid", "extrapolate",
        Patterns::Selection("extrapolate|prescribed|characteristic|pressure_outlet|slip_wall"));
    p.declare_entry("viscous", "zero_flux",
                    Patterns::Selection("zero_flux|extrapolate|prescribed"));
    p.declare_entry("pressure", "-1", Patterns::Double());
    p.leave_subsection();
  }
  p.leave_subsection();
  p.enter_subsection("Time");
  p.declare_entry("integrator", "imex_cd", Patterns::Selection("lserk2|ssprk3|imex_cd|imex_c"));
  p.declare_entry("final time", "1e-8", Patterns::Double(0));
  p.declare_entry("dt", "0", Patterns::Double(0));
  p.declare_entry("dt max", "1e-9", Patterns::Double(0));
  p.declare_entry("cfl", "0.15", Patterns::Double(0));
  p.declare_entry("diffusion cfl", "0.5", Patterns::Double(0, 1));
  p.declare_entry("chemistry cfl", "0.5", Patterns::Double(0, 1));
  p.declare_entry("max steps", "1000000", Patterns::Integer(1));
  p.declare_entry("max retries", "14", Patterns::Integer(0, 30));
  p.leave_subsection();
  p.enter_subsection("Output");
  p.declare_entry("directory", output, Patterns::Anything());
  p.declare_entry("every steps", "10", Patterns::Integer(1));
  p.declare_entry("history every steps", "1", Patterns::Integer(1));
  p.declare_entry("snapshots", "true", Patterns::Bool());
  p.declare_entry("csv snapshots", "true", Patterns::Bool());
  p.leave_subsection();
  p.parse_input(file);
  p.enter_subsection("Mesh");
  const auto n = triple(p.get("cells")), lo = triple(p.get("lower")), hi = triple(p.get("upper"));
  for (unsigned d = 0; d < 3; ++d)
  {
    if (n[d] < 1 || n[d] != std::floor(n[d]) || n[d] > std::numeric_limits<int>::max())
      throw std::runtime_error("Invalid cell counts");
    mesh.cells[d] = n[d];
    mesh.lower[d] = lo[d];
    mesh.upper[d] = hi[d];
  }
  const auto periodic = split(p.get("periodic"));
  if (periodic.size() != 3)
    throw std::runtime_error("Expected three periodic flags");
  for (unsigned d = 0; d < 3; ++d)
  {
    if (periodic[d] != "true" && periodic[d] != "false")
      throw std::runtime_error("Periodic flags must be true/false");
    mesh.periodic[d] = periodic[d] == "true";
  }
  degree = p.get_integer("degree");
  p.leave_subsection();
  p.enter_subsection("Physics");
  mechanism = p.get("mechanism");
  reacting = p.get_bool("reacting");
  diffusion = p.get_bool("diffusion");
  property_model = p.get("property model");
  if (property_model == "constant" && reacting)
    throw std::runtime_error("Constant properties require Physics/reacting=false");
  br2_eta = p.get_double("br2 eta");
  if (br2_eta == 0)
    br2_eta = degree == 0 ? 2 : 4;
  p.leave_subsection();
  p.enter_subsection("Numerics");
  flux = p.get("flux") == "lf" ? FluxType::lf : FluxType::hllc;
  correction = positivity::parse_method(p.get("correction"));
  viscous_gradients = parse_viscous_gradient(p.get("viscous gradients"));
  fluid_quadrature = p.get("fluid quadrature");
  fluid_gauss_points = p.get_integer("fluid gauss points");
  chemistry_gauss_points = p.get_integer("chemistry gauss points");
  validate_quadrature();
  p.leave_subsection();
  p.enter_subsection("Initial");
  initial = p.get("type");
  pressure = p.get_double("pressure");
  temperature = p.get_double("temperature");
  velocity = triple(p.get("velocity"));
  composition = p.get("composition");
  composition_basis = p.get("composition basis");
  profile = p.get("profile");
  amplitude = p.get_double("amplitude");
  radius = p.get_double("radius");
  wave_direction = p.get_integer("wave direction");
  velocity_component = p.get_integer("velocity component");
  wave_number = p.get_integer("wave number");
  p.leave_subsection();
  p.enter_subsection("Taylor Green");
  tgv.length_scale = p.get_double("length scale");
  tgv.velocity_scale = p.get_double("velocity scale");
  tgv.reference_density = p.get_double("reference density");
  tgv.thermodynamics = p.get("thermodynamics");
  p.leave_subsection();
  p.enter_subsection("Boundary");
  for (unsigned f = 0; f < 6; ++f)
  {
    p.enter_subsection(names[f]);
    const auto a = p.get("fluid"), b = p.get("viscous");
    fluid_boundary[f] = a == "prescribed"        ? BoundaryType::prescribed
                        : a == "characteristic"  ? BoundaryType::characteristic
                        : a == "pressure_outlet" ? BoundaryType::pressure_outlet
                        : a == "slip_wall"       ? BoundaryType::slip_wall
                                                 : BoundaryType::extrapolate;
    transport_boundary[f] = b == "prescribed"    ? TransportBoundary::prescribed
                            : b == "extrapolate" ? TransportBoundary::extrapolate
                                                 : TransportBoundary::zero_flux;
    boundary_pressure[f] = p.get_double("pressure");
    p.leave_subsection();
  }
  p.leave_subsection();
  p.enter_subsection("Time");
  method = parse_time_method(p.get("integrator"));
  final_time = p.get_double("final time");
  dt = p.get_double("dt");
  dt_max = p.get_double("dt max");
  cfl = p.get_double("cfl");
  diffusion_cfl = p.get_double("diffusion cfl");
  chemistry_cfl = p.get_double("chemistry cfl");
  max_steps = p.get_integer("max steps");
  max_retries = p.get_integer("max retries");
  p.leave_subsection();
  p.enter_subsection("Output");
  output = p.get("directory");
  output_every = p.get_integer("every steps");
  history_every = p.get_integer("history every steps");
  snapshots = p.get_bool("snapshots");
  csv_snapshots = p.get_bool("csv snapshots");
  p.leave_subsection();
  for (double x : {pressure, temperature, radius, br2_eta, final_time, dt_max, cfl, diffusion_cfl,
                   chemistry_cfl})
    if (!(x > 0 && std::isfinite(x)))
      throw std::runtime_error(
          "Physical values, final time and timestep controls must be positive finite");
  if (!std::isfinite(dt) || !std::isfinite(amplitude))
    throw std::runtime_error("Nonfinite timestep/amplitude");
  if (initial == "taylor_green")
  {
    for (double x : {tgv.length_scale, tgv.velocity_scale, tgv.reference_density})
      if (!(x > 0 && std::isfinite(x)))
        throw std::runtime_error("TGV scales must be positive finite");
    for (unsigned d = 0; d < 3; ++d)
      if (!mesh.periodic[d] ||
          std::abs((mesh.upper[d] - mesh.lower[d]) / (2 * std::acos(-1.) * tgv.length_scale) - 1) >
              1e-10)
        throw std::runtime_error("TGV requires a periodic cube of side 2*pi*length scale");
  }
  if (output.empty() || mechanism.empty() ||
      ((initial == "profile" || (initial == "taylor_green" && tgv.thermodynamics == "profile")) &&
       profile.empty()))
    throw std::runtime_error("Missing output/mechanism/profile path");
}
unsigned Parameters::fluid_points() const
{
  return fluid_quadrature == "gauss" ? (fluid_gauss_points ? fluid_gauss_points : 2 * degree + 4) : 0;
}
unsigned Parameters::chemistry_points() const
{
  return chemistry_gauss_points ? chemistry_gauss_points : degree + 1;
}
void Parameters::validate_quadrature() const
{
  if (fluid_quadrature != "gll" && fluid_quadrature != "gauss")
    throw std::runtime_error("Fluid quadrature must be gll or gauss");
  if (fluid_quadrature == "gll" && fluid_gauss_points)
    throw std::runtime_error("Positive fluid Gauss points require fluid quadrature=gauss");
  if ((fluid_points() && fluid_points() < degree + 1) || chemistry_points() < degree + 1 ||
      fluid_points() > 32 || chemistry_points() > 32)
    throw std::runtime_error("Gauss point counts must be at least degree+1 and at most 32");
}
} // namespace reactive
