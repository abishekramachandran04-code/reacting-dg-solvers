#pragma once
namespace reactive {
struct ChemistryIntegrationSettings {
  double bdf_relative_tolerance=1e-10,bdf_absolute_tolerance=1e-15;
  unsigned bdf_max_steps=20000,bdf_max_order=5,explicit_max_substeps=1000000;
  bool bdf_step_statistics=false; // optional expensive per-reactor CVODE statistics map
};
}
