#pragma once
#include "Mesh.h"
#include "Boundary.h"
#include "TimeMethod.h"
#include "TaylorGreen.h"
#include "Transport.h"
#include "Positivity.h"
#include <string>

namespace reactive
{
struct Parameters
{
  MeshSettings mesh;
  unsigned degree = 1;
  std::string mechanism = "cases/LiDryer.yaml", composition = "H2:2,O2:1,N2:3.76",
              composition_basis = "mole";
  bool reacting = true, diffusion = true;
  std::string property_model = "cantera";
  FluxType flux = FluxType::hllc;
  positivity::Method correction = positivity::Method::aswin;
  ViscousGradient viscous_gradients = ViscousGradient::conservative_chain_rule;
  std::string fluid_quadrature = "gll";
  unsigned fluid_gauss_points = 0, chemistry_gauss_points = 0;
  unsigned fluid_points() const;
  unsigned chemistry_points() const;
  void validate_quadrature() const;
  double br2_eta = 0;
  std::string initial = "uniform", profile;
  double pressure = 101325, temperature = 1200, amplitude = .01, radius = .0001;
  Velocity velocity{};
  TaylorGreenSettings tgv;
  unsigned wave_direction = 0, velocity_component = 1, wave_number = 1;
  std::array<BoundaryType, 6> fluid_boundary;
  std::array<TransportBoundary, 6> transport_boundary;
  std::array<double, 6> boundary_pressure;
  TimeMethod method = TimeMethod::imex_cd;
  double final_time = 1e-8, dt = 0, dt_max = 1e-9, cfl = .15, diffusion_cfl = .5,
         chemistry_cfl = .5;
  unsigned max_steps = 1000000, max_retries = 14, output_every = 10;
  unsigned history_every = 1;
  bool snapshots = true, csv_snapshots = true;
  std::string output = "results/run";
  Parameters();
  void read(const std::string &file);
};
} // namespace reactive
