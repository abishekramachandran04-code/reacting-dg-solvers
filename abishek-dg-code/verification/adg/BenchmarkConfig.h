#pragma once
#include "Transport.h"
#include <string>

namespace reactive::adg
{
struct Config
{
  std::string case_name, mechanism, transport, output, shock_state;
  std::string viscous_name="sipg", flux_name;
  unsigned int cells=0, degree=0, samples_per_cell=8, profile_points=8192;
  unsigned int max_steps=2000000, progress_every=1;
  double length=0, final_time=0, cfl=0.08, dt_max=1e100;
  double pressure=101325, temperature=600, peak_temperature=1200;
  double phi=0.4895, nitrogen_oxygen=3.76, sigma=0.00025;
  double shock_position=0.01, output_dt=0;
  double conservation_tolerance=1e-6;
  bool limiter=true;
  ViscousMethod viscous=ViscousMethod::sipg;
  FluxType flux=FluxType::lf;
  static Config parse(int argc,char **argv);
  void write(const std::string &file) const;
};

// Primitive states in mechanism species order; generated independently by
// prepare_detonation.py. No species coefficients or solver physics are changed.
struct ShockState
{
  State upstream, postshock; // rho, laboratory u, T, all Y_k
  double cj_speed=0, vn_pressure=0, vn_temperature=0;
  std::string mechanism_sha256;
  static ShockState load(const std::string &file,const Mechanism &mechanism);
};
}
