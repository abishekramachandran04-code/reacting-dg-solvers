#pragma once
#include "Types.h"
#include <deal.II/fe/fe_dgq.h>
#include <deal.II/lac/full_matrix.h>

namespace reactive
{
struct BasisEvaluation
{
  State values;
  std::array<State, 3> gradients;
  Point point;
  double weight = 0;
  unsigned node = dealii::numbers::invalid_unsigned_int;
  std::array<State, 3> line_values, line_gradients;
};
// Stored small interpolation/derivative matrices for one Cartesian point set.
// This uses ordinary element matrices, independent of deal.II MatrixFree.
struct TensorGrid
{
  std::array<dealii::FullMatrix<double>, 3> values, gradients;
  std::vector<unsigned> point_index;
  unsigned size() const { return point_index.size(); }
};
class ElementMatrices
{
public:
  explicit ElementMatrices(unsigned degree, unsigned fluid_gauss_points = 0,
                           unsigned chemistry_gauss_points = 0);
  unsigned degree() const { return p; }
  unsigned size() const { return nb; }
  BasisEvaluation evaluate(const Point &) const;
  void sample_tensor(const double *coefficients, unsigned components, const BasisEvaluation &,
                     const Velocity &spacing, State &, Gradient *, State &scratch) const;
  void sample_grid(const double *coefficients, unsigned components, const TensorGrid &,
                   const Velocity &spacing, double *values,
                   const std::array<double *, 3> &gradients, State &scratch) const;
  void sample_checks(const double *coefficients, unsigned components, State &values,
                     State &scratch) const;
  TensorGrid fluid_grid, nodal_grid, speed_grid;
  std::array<TensorGrid, 6> integration_face_grids;
  const std::vector<Point> &support_points() const { return support; }
  dealii::FullMatrix<double> mass, inverse_mass, chemistry_projection;
  State mean_weights;
  std::vector<BasisEvaluation> fluid, chemistry, speed;
  // Zero fluid points retains the matched nodal operator. Positive counts
  // select independent Gauss integration for volumes and 3D faces.
  unsigned fluid_gauss_points, chemistry_gauss_points;
  std::array<std::vector<BasisEvaluation>, 6> integration_faces;
  std::array<dealii::FullMatrix<double>, 3> weak_volume;
  std::array<dealii::FullMatrix<double>, 6> integration_lift;
  std::array<std::array<dealii::FullMatrix<double>, 3>, 6> integration_adjoint;
  std::array<std::vector<BasisEvaluation>, 6> faces;
  std::vector<BasisEvaluation> nodal;
  // Matched full-mass nodal operators. Transverse mass factors cancel exactly.
  std::array<dealii::FullMatrix<double>, 3> derivative;
  std::array<dealii::FullMatrix<double>, 6> face_mass, lift;
  std::array<std::array<dealii::FullMatrix<double>, 3>, 6> adjoint_lift;
  using MatrixRow = std::vector<std::pair<unsigned, double>>;
  std::array<std::vector<MatrixRow>, 3> derivative_rows;
  std::array<std::vector<MatrixRow>, 6> lift_columns;
  std::array<std::array<std::vector<MatrixRow>, 3>, 6> adjoint_columns;
  std::vector<State> checks;
  std::vector<State> chemistry_shapes;
  std::array<std::vector<unsigned>, 3> directional_anchor;
  bool chemistry_point_coordinates = false;
  // Dynamic Q2 extrema along tensor lines, used during composition repair.
  std::vector<State> extrema_checks(const std::vector<State> &) const;

private:
  unsigned p, nb;
  dealii::FE_DGQ<3> fe;
  std::vector<Point> support;
  State line_nodes, barycentric_weights;
  std::vector<unsigned> tensor_nodes;
  std::vector<TensorGrid> check_grids;
  TensorGrid make_grid(const std::vector<BasisEvaluation> &) const;
  void tensor_basis(BasisEvaluation &) const;
};
} // namespace reactive
