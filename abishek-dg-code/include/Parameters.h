#pragma once
#include "Physics.h"
#include "Transport.h"
#include "Positivity.h"
#include "MassMatrix.h"
#include "InitialProjection.h"
#include "ImplicitSplit.h"
#include "TimeMethod.h"
#include "Ihme.h"
#include "ChemistryTimeStep.h"
#include "ChemistrySettings.h"
#include <string>

namespace reactive
{
struct Parameters
{
  std::string mechanism, transport, output_prefix="output/flow";
  unsigned int cells=100,degree=2,output_every=10,max_steps=100000;
  double x_left=0,x_right=1,interface=0.5,final_time=1e-4,cfl=0.08;
  double mach_floor=0.05,shock_guard=10,jump_threshold=0.08;
  bool limiter=true;
  positivity::Method correction=positivity::Method::aswin;
  MassMatrixType mass_matrix=MassMatrixType::exact;
  InitialProjection projection=InitialProjection::l2;
  ImplicitSplit implicit_split=ImplicitSplit::chemistry;
  TimeMethod time_integrator=TimeMethod::imex;
  ChemistryIntegrationSettings chemistry_integration;
  double diffusion_cfl=0.5,chemistry_cfl=0.5;
  ChemistryEstimator chemistry_estimator=ChemistryEstimator::cantera_bound;
  bool chemistry_gauss=true;
  unsigned int chemistry_gauss_points=0; // automatic: degree+1
  bool periodic=false;
  FluxType flux=FluxType::hllc;
  IhmeSettings ihme;
  LimiterMethod limiter_method=LimiterMethod::compact_subcell;
  ViscousMethod viscous=ViscousMethod::br2;
  TransportBoundary transport_boundary=TransportBoundary::inlet_outlet;
  double sipg_penalty=8.0, br2_eta=4.0;
  State left,right; // rho, u, T, then all species mass fractions
  void load(const std::string &file);
};
} // namespace reactive
