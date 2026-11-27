#pragma once
#include "Boundary.h"
#include "Transport.h"
#include "ImplicitStage.h"
#include "Positivity.h"
#include "MassMatrix.h"
#include "Ihme.h"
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
#include <array>
#include <utility>

namespace reactive
{
class DGOperator
{
public:
  using Vector = dealii::Vector<double>;
  void configure_ihme(const Mechanism &,const IhmeSettings &);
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
             MassMatrixType mass_matrix=MassMatrixType::exact);
  unsigned int n_cells() const { return cell_data.size(); }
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
  void project_initial(Vector &solution,const std::function<State(double)> &data) const;
  void set_manufactured_forcing(std::function<State(double,double)> source)
  { manufactured_forcing=std::move(source); }
  void project_cell(Vector &solution,unsigned int cell,
                    const dealii::Quadrature<1> &quadrature,
                    const std::vector<State> &values,bool preserve_mean) const;
  void apply_explicit(const Vector &solution,Vector &result,double time) const;
  void apply_chemistry(const Vector &solution,Vector &result,
                       bool jacobian_probe=false,int changed_cell=-1) const;
  void apply_diffusion(const Vector &solution,Vector &result,
                       bool jacobian_probe=false,int changed_cell=-1) const;
  void apply_implicit(const Vector &solution,Vector &result,
                      bool jacobian_probe=false,int changed_cell=-1) const;
  void solve_chemistry_stage(const Vector &known,Vector &stage,double alpha) const;
  void reset_implicit_statistics() const { implicit_stats={}; }
  double explicit_diffusion_timestep(const Vector &solution,double safety=0.5) const;
  double explicit_chemistry_timestep(const Vector &solution,double safety,
    const std::function<double(std::complex<double>)> &stable_step) const;
  void solve_implicit_stage(const Vector &known,Vector &stage,double alpha,
                            bool reuse_preconditioner=false) const;
  void update_implicit_preconditioner(const Vector &state,double alpha) const;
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
  State pressure_reconstruct(const std::vector<State> &,const State &,const State &,State,bool) const;
  void raw_sample_basis(const Vector &,unsigned,const BasisEvaluation &,State &,bool=false) const;
  MassMatrixType mass_type;
  dealii::Triangulation<1> mesh;
  dealii::FESystem<1> fe;
  dealii::DoFHandler<1> dof_handler;
  std::vector<CellData> cell_data;
  // Cached scalar reference-element data, independent of species/component.
  State reference_nodes,barycentric_weights,mean_weights;
  dealii::Quadrature<1> volume_quadrature;
  std::vector<BasisEvaluation> volume_basis;
  std::vector<State> positivity_basis;
  mutable positivity::Statistics positivity_stats;
  std::array<BasisEvaluation,2> face_basis;
  double minimum_h=0;
  double diffusion_reference_bound=0;
  void initialize_chemistry_projection_and_diffusion_bound();
  using CellRHS=std::vector<State>;
  mutable std::vector<CellRHS> explicit_rhs,diffusion_rhs;
  mutable CellRHS chemistry_rhs;
  mutable Vector diffusion_scratch;
  mutable ImplicitStageRegisters implicit_registers;
  mutable std::vector<dealii::FullMatrix<double>> implicit_blocks;
  mutable double preconditioner_alpha=-1;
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
