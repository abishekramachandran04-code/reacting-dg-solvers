#pragma once
#include "Boundary.h"
#include "Transport.h"
#include "Mesh.h"
#include "ElementMatrices.h"
#include "ImplicitStage.h"
#include "Positivity.h"
#include "ChemistryTimeStep.h"
#include <functional>
#include <memory>
#include <limits>
#include <map>

namespace reactive
{
struct ChemistryStageRegisters;
struct ChemistryEstimateWorkspace;
struct FluidWorkspace;
struct OverintegrationWorkspace;
struct CorrectionWorkspace;
class DGOperator
{
public:
  using Vector = ParallelVector;
  struct CorrectionContext
  {
    const char *stage = "unspecified";
    double time = 0, dt = 0;
    const Vector *rhs = nullptr, *chemistry_rhs = nullptr;
  };
  DGOperator(const Physics &, const Boundary &, unsigned degree, const MeshSettings &,
             const Transport *transport = nullptr, double br2_eta = 0,
             FluxType flux = FluxType::hllc,
             ViscousGradient gradients = ViscousGradient::conservative_chain_rule,
             unsigned fluid_gauss_points = 0, unsigned chemistry_gauss_points = 0,
             positivity::Method correction = positivity::Method::aswin);
  unsigned degree() const { return matrices.degree(); }
  unsigned basis_size() const { return nb; }
  unsigned n_components() const { return nc; }
  unsigned n_cells() const { return mesh.local_cells(); }
  unsigned n_dofs() const { return n_cells() * nc * nb; }
  unsigned global_n_cells() const { return mesh.global_cells(); }
  unsigned first_global_cell() const { return mesh.first_cell(); }
  unsigned index(unsigned cell, unsigned component, unsigned basis) const
  {
    return (cell * nc + component) * nb + basis;
  }
  bool has_diffusion() const { return transport != nullptr; }
  FluxType flux_type() const { return flux; }
  ViscousGradient viscous_gradient() const { return gradient_method; }
  positivity::Method correction_method() const { return correction; }
  bool implicit_stage_storage_allocated() const
  {
    return !implicit_blocks.empty() || implicit_registers.scale.size() != 0 ||
           bool(chemistry_registers);
  }
  void evaluate_state(const Vector &v, unsigned cell, const BasisEvaluation &b, State &u,
                      Gradient *g = nullptr) const
  {
    evaluate(v, cell, b, u, g);
  }
  const Physics &gas() const { return physics; }
  const Mesh &grid() const { return mesh; }
  const ElementMatrices &element() const { return matrices; }
  bool chemistry_is_collocated() const { return matrices.chemistry_point_coordinates; }
  void project_initial(Vector &, const std::function<State(const Point &)> &) const;
  State sample(const Vector &, unsigned cell, const Point &) const;
  Gradient sample_gradient(const Vector &, unsigned cell, const Point &) const;
  State mean(const Vector &, unsigned cell) const;
  State integral(const Vector &) const;
  void enforce_positivity(Vector &, const CorrectionContext *context = nullptr) const;
  void set_correction_diagnostic_directory(const std::string &path) { correction_directory=path; }
  const positivity::Statistics &positivity_statistics() const { return positivity_stats; }
  const positivity::Statistics &correction_totals() const { return positivity_totals; }
  void apply_explicit(const Vector &, Vector &, double time) const;
  void apply_transport_rhs(const Vector &, Vector &, double time = 0) const;
  void apply_chemistry(const Vector &, Vector &, bool jacobian_probe = false) const;
  void apply_diffusion(const Vector &, Vector &, bool jacobian_probe = false,
                       double time = 0) const;
  void apply_implicit(const Vector &, Vector &, bool jacobian_probe = false, double time = 0) const;
  double explicit_advection_timestep(const Vector &, double cfl) const;
  std::pair<double, double> explicit_transport_timesteps(const Vector &, double cfl,
                                                         double diffusion_cfl,
                                                         bool include_diffusion = true) const;
  double explicit_diffusion_timestep(const Vector &, double safety = .5) const;
  double
  explicit_chemistry_timestep(const Vector &, double safety = .5,
                              double required_step = std::numeric_limits<double>::infinity()) const;
  const ChemistryEstimateStatistics &chemistry_estimator_statistics() const
  {
    return chemistry_stats;
  }
  void solve_chemistry_stage(const Vector &, Vector &, double alpha,
                             const Vector *guess = nullptr) const;
  void update_implicit_preconditioner(const Vector &, double alpha, double time = 0) const;
  void apply_implicit_preconditioner(Vector &, const Vector &) const;
  void solve_implicit_stage(const Vector &, Vector &, double alpha,
                            bool reuse_preconditioner = false, const Vector *guess = nullptr,
                            double time = 0) const;
  void reset_implicit_statistics() const { implicit_stats = {}; }
  const ImplicitSolveStatistics &implicit_statistics() const { return implicit_stats; }

private:
  const Physics &physics;
  const Boundary &boundary;
  const Transport *transport;
  Mesh mesh;
  ElementMatrices matrices;
  unsigned nc, nb;
  double eta;
  FluxType flux;
  ViscousGradient gradient_method;
  positivity::Method correction;
  mutable std::shared_ptr<FluidWorkspace> fluid_workspace;
  mutable std::shared_ptr<OverintegrationWorkspace> integration_workspace;
  mutable std::shared_ptr<CorrectionWorkspace> correction_workspace;
  mutable State tensor_evaluation_scratch;
  void apply_overintegrated_transport(const Vector &, Vector &, bool advection, bool diffusion,
                                     bool probe, double time) const;
  std::pair<double, double> overintegrated_transport_timesteps(const Vector &, double cfl,
                                                              double safety, bool diffusion) const;
  void apply_transport(const Vector &, Vector &, bool advection, bool diffusion, bool probe,
                       double time) const;
  using CellRHS = std::vector<State>; // component -> test function coefficient
  mutable Vector scratch;
  mutable positivity::Statistics positivity_stats;
  mutable positivity::Statistics positivity_totals;
  std::string correction_directory;
  mutable unsigned long long correction_failure_count = 0;
  void write_correction_failure(const Vector &, const positivity::Polynomial &, unsigned cell,
                                const CorrectionContext *, const std::string &) const;
  mutable std::shared_ptr<ChemistryStageRegisters> chemistry_registers;
  mutable std::shared_ptr<ChemistryEstimateWorkspace> chemistry_workspace;
  mutable ChemistryEstimateStatistics chemistry_stats;
  mutable ImplicitStageRegisters implicit_registers;
  mutable std::vector<dealii::FullMatrix<double>> implicit_blocks;
  mutable std::map<unsigned, std::array<dealii::FullMatrix<double>, 9>> preconditioner_geometry;
  mutable double preconditioner_alpha = -1;
  ImplicitSolverSettings implicit_settings;
  mutable ImplicitSolveStatistics implicit_stats;
  void evaluate(const double *coeff, const BasisEvaluation &, State &,
                Gradient *gradient = nullptr) const;
  void evaluate(const Vector &v, unsigned cell, const BasisEvaluation &b, State &u,
                Gradient *g = nullptr) const
  {
    evaluate(v.begin() + cell * nc * nb, b, u, g);
  }
  void mass_inverse(const CellRHS &, Vector &, unsigned cell) const;
  void synchronize_fluxes(const Mesh::FaceValues &, Vector &, double sign) const;
  double scalar_diffusion_bound = 0;
  void initialize_diffusion_bound();
};
} // namespace reactive
