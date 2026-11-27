#pragma once
#include "Boundary.h"
#include "Transport.h"
#include "ImplicitStage.h"
#include "Positivity.h"
#include "MassMatrix.h"
#include "InitialProjection.h"
#include "ParallelVector.h"
#include "Ihme.h"
#include "ChemistryTimeStep.h"
#include <memory>
#include <deal.II/base/quadrature.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/grid/tria.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/vector.h>
#include <functional>
#include <complex>
#include <limits>
#include <array>
#include <utility>

namespace reactive
{
struct ChemistryStageRegisters;
struct ChemistryEstimateWorkspace;
class DGOperator
{
public:
  using Vector = ParallelVector;
  void configure_ihme(const Mechanism &mechanism,const IhmeSettings &settings);
  Reconstruction reconstruction_method() const {return ihme_settings.reconstruction;}
  const IhmeStatistics &ihme_statistics() const {return ihme_stats;}
  const IhmeFlux &ihme_model() const;
  State ihme_neighbor_sample(const Vector &,unsigned,unsigned,double,double=0) const;
  std::vector<State> ihme_cell_nodes(const Vector &,unsigned) const;
  void ihme_set_cell_nodes(Vector &,unsigned,const std::vector<State> &,bool) const;
  const State &ihme_reference_nodes() const {return reference_nodes;}
  DGOperator(const Physics &physics, const CharacteristicBoundary &boundary,
             unsigned int degree, unsigned int cells, double x_left, double x_right,
             FluxType flux, double mach_floor, double shock_guard,
             bool periodic=false, const Transport *transport=nullptr,
             ViscousMethod viscous=ViscousMethod::none,
             TransportBoundary transport_boundary=TransportBoundary::inlet_outlet,
             double sipg_penalty=8.0,double br2_eta=4.0,
             positivity::Method correction=positivity::Method::aswin,
             MassMatrixType mass_matrix=MassMatrixType::exact,
             unsigned int fluid_gauss_points=0);
  // Zero points keeps the existing fluid volume rule. A positive value
  // changes only advection/diffusion volume integration, not chemistry,
  // projection, mass, face terms, or the species-correction sampling set.
  const dealii::Quadrature<1> &fluid_volume_quadrature() const {return fluid_quadrature;}
  // Configure once before evolution. Gauss defaults to p+1 points, exact
  // for the degree-2p linear-source/test-function product. Nonlinear rates
  // are not polynomials; more points remain an explicit option.
  void set_chemistry_quadrature(unsigned int points=0,bool gauss=true);
  const dealii::Quadrature<1> &chemistry_volume_quadrature() const {return chemistry_quadrature;}
  bool chemistry_is_collocated() const {return chemistry_collocated;}
  unsigned int n_cells() const { return cell_data.size(); }
  unsigned int global_n_cells() const { return global_cells; }
  unsigned int first_global_cell() const { return first_cell; }
  unsigned int global_n_dofs() const { return global_cells*(p+1)*nc; }
  double global_x_left(unsigned int j) const { return domain_left+j*global_h; }
  double global_x_right(unsigned int j) const { return domain_left+(j+1)*global_h; }
  // Exchange full neighboring polynomials, shared by faces and subcell WENO.
  void exchange_halos(const Vector &solution) const;
  State neighbor_sample(const Vector &solution,unsigned int cell,unsigned int side,
                        double unit_x,double time=0,bool gradient=false) const;
  double neighbor_h(unsigned int cell,unsigned int side) const;
  bool has_neighbor(unsigned int cell,unsigned int side) const;
  bool owns_boundary(unsigned int side) const;
  std::vector<double> gather_solution(const Vector &solution) const;
  State sample_global(const std::vector<double> &field,unsigned int global_cell,
                      double unit_x) const;
  State sample_global_raw(const std::vector<double> &field,unsigned int global_cell,
                          double unit_x) const;
  unsigned int degree() const { return p; }
  unsigned int n_components() const { return nc; }
  unsigned int n_dofs() const { return dof_handler.n_dofs(); }
  bool is_periodic() const { return periodic; }
  double x_left(unsigned int j) const { return cell_data[j].left; }
  double x_right(unsigned int j) const { return cell_data[j].right; }
  double min_h() const;
  State sample(const Vector &solution,unsigned int cell,double unit_x) const;
  State sample_gradient(const Vector &solution,unsigned int cell,double unit_x) const;
  State boundary_ghost(const Vector &solution,unsigned int side,double time) const;
  State mean(const Vector &solution,unsigned int cell) const;
  // Comparison-only strong endpoint prescription; existing drivers do not use it.
  void set_boundary_node(Vector &solution,unsigned int side,const State &state) const;
  // The callback constructs an EOS-consistent conservative state. Neither
  // projection mode applies species correction or changes the evolution mass.
  void project_initial(Vector &solution,const std::function<State(double)> &data,
                       InitialProjection method=InitialProjection::l2) const;
  void set_manufactured_forcing(std::function<State(double,double)> source)
  { manufactured_forcing=std::move(source); }
  void project_cell(Vector &solution,unsigned int cell,
                    const dealii::Quadrature<1> &quadrature,
                    const std::vector<State> &values,bool preserve_mean) const;
  void apply_explicit(const Vector &solution,Vector &result,double time) const;
  // Optional localized probes use a global cell number on every MPI rank.
  void apply_chemistry(const Vector &solution,Vector &result,
                       bool jacobian_probe=false,int changed_cell=-1) const;
  // Implemented only by the dedicated diagnostic executable. Neither method
  // changes the quadrature or state of an existing production operator.
  void diagnostic_chemistry_gauss(const Vector &,Vector &,unsigned int points) const;
  void diagnostic_chemistry_gll(const Vector &,Vector &) const;
  void diagnostic_set_nodes(Vector &,unsigned int,const std::vector<State> &) const;
  void apply_diffusion(const Vector &solution,Vector &result,
                       bool jacobian_probe=false,int changed_cell=-1) const;
  void apply_implicit(const Vector &solution,Vector &result,
                      bool jacobian_probe=false,int changed_cell=-1) const;
  void solve_chemistry_stage(const Vector &known,Vector &stage,double alpha,
                             const Vector *initial_guess=nullptr) const;
  void reset_implicit_statistics() const { implicit_stats={}; }
  double explicit_diffusion_timestep(const Vector &solution,double safety=0.5) const;
  double explicit_chemistry_timestep(const Vector &solution,double safety,
    const std::function<double(std::complex<double>)> &stable_step,
    ChemistryEstimator estimator=ChemistryEstimator::cantera_bound,
    double required_step=std::numeric_limits<double>::infinity()) const;
  const ChemistryEstimateStatistics &chemistry_estimator_statistics() const {return chemistry_estimate_stats;}
  void solve_implicit_stage(const Vector &known,Vector &stage,double alpha,
                            bool reuse_preconditioner=false,bool include_chemistry=true,
                            const Vector *initial_guess=nullptr) const;
  void update_implicit_preconditioner(const Vector &state,double alpha,bool include_chemistry=true) const;
  void apply_implicit_preconditioner(Vector &destination,const Vector &source) const;
  const ImplicitSolveStatistics &implicit_statistics() const { return implicit_stats; }
  void enforce_positivity(Vector &solution) const;
  const positivity::Statistics &positivity_statistics() const { return positivity_stats; }
  positivity::Method correction_method() const { return correction; }
  MassMatrixType mass_matrix_type() const { return mass_type; }
  double max_wave_speed(const Vector &solution) const;
  const Physics &gas() const { return physics; }
  bool has_diffusion() const { return viscous!=ViscousMethod::none; }
private:
  friend class ChemistryIntegrator;
  struct BasisEvaluation { State values,gradients; };
  struct CellData
  {
    std::vector<dealii::types::global_dof_index> dofs;
    std::vector<std::vector<unsigned int>> local; // [component][basis]
    dealii::FullMatrix<double> inverse_mass; // scalar element block
    dealii::FullMatrix<double> inverse_projection_mass; // exact L2 projection
    dealii::FullMatrix<double> chemistry_projection;
    double left=0,right=0;
  };
  const Physics &physics;
  const CharacteristicBoundary &boundary;
  const Transport *transport;
  unsigned int p,nc;
  unsigned int global_cells=0,first_cell=0;
  double domain_left=0,domain_right=0,global_h=0;
  std::array<int,2> neighbor_rank{{MPI_PROC_NULL,MPI_PROC_NULL}};
  mutable std::array<std::vector<double>,2> halo;
  FluxType flux;
  double mach_floor,shock_guard;
  bool periodic;
  ViscousMethod viscous;
  TransportBoundary transport_boundary;
  double sipg_penalty,br2_eta;
  positivity::Method correction;
  IhmeSettings ihme_settings;
  std::unique_ptr<IhmeFlux> ihme;
  mutable IhmeStatistics ihme_stats;
  mutable bool ihme_probe=false;
  void apply_ihme_explicit(const Vector &,Vector &,double) const;
  State pressure_reconstruct(const std::vector<State> &nodes,const State &shape,
                            const State &gradient,State raw,bool derivative) const;
  void raw_sample_basis(const Vector &,unsigned int,const BasisEvaluation &,State &,bool=false) const;
  MassMatrixType mass_type;
  dealii::Triangulation<1> mesh;
  dealii::FESystem<1> fe;
  dealii::DoFHandler<1> dof_handler;
  std::vector<CellData> cell_data;
  // Cached scalar reference-element data, independent of species/component.
  State reference_nodes,barycentric_weights,mean_weights;
  dealii::Quadrature<1> volume_quadrature;
  std::vector<BasisEvaluation> volume_basis;
  dealii::Quadrature<1> fluid_quadrature;
  std::vector<BasisEvaluation> fluid_basis;
  dealii::Quadrature<1> chemistry_quadrature;
  std::vector<BasisEvaluation> chemistry_basis;
  std::vector<State> chemistry_shapes;
  bool chemistry_collocated=false;
  mutable std::shared_ptr<ChemistryStageRegisters> chemistry_stage_registers;
  mutable std::shared_ptr<ChemistryEstimateWorkspace> chemistry_estimate_workspace;
  mutable ChemistryEstimateStatistics chemistry_estimate_stats;
  std::vector<State> positivity_basis;
  mutable positivity::Statistics positivity_stats;
  std::array<BasisEvaluation,2> face_basis;
  double minimum_h=0;
  double diffusion_reference_bound=0;
  void initialize_chemistry_projection();
  void initialize_diffusion_bound();
  void rebuild_positivity_checks();
  void diagnostic_chemistry_rule(const Vector &,Vector &,unsigned int,bool) const;
  using CellRHS=std::vector<State>;
  mutable std::vector<CellRHS> explicit_rhs,diffusion_rhs;
  mutable CellRHS chemistry_rhs;
  mutable Vector diffusion_scratch;
  mutable ImplicitStageRegisters implicit_registers;
  mutable std::vector<dealii::FullMatrix<double>> implicit_blocks;
  mutable std::vector<dealii::FullMatrix<double>> implicit_mass_stiffness;
  mutable double preconditioner_alpha=-1;
  mutable bool preconditioner_chemistry=true;
  ImplicitSolverSettings implicit_settings;
  mutable ImplicitSolveStatistics implicit_stats;
  BasisEvaluation reference_basis(double xi) const;
  void sample_basis(const Vector &solution,unsigned int cell,
                    const BasisEvaluation &basis,State &state,bool gradient=false) const;
  std::function<State(double,double)> manufactured_forcing;
  void add_mass_inverse(const std::vector<std::vector<double>> &local_rhs,
                        Vector &result,unsigned int cell) const;
};
} // namespace reactive
