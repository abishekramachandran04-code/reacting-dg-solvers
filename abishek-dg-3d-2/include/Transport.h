#pragma once
#include "Physics.h"
#include <deal.II/lac/full_matrix.h>

namespace reactive
{
enum class ViscousGradient
{
  conservative_chain_rule,
  nodal_primitive
};
const char *viscous_gradient_name(ViscousGradient);
ViscousGradient parse_viscous_gradient(const std::string &);
struct TransportView
{
  unsigned ns;
  double *data;
  static unsigned size(unsigned species) { return 4 * species + 5; }
  double viscosity() const { return data[0]; }
  double conductivity() const { return data[1]; }
  double *Z() const { return data + 2; }
  double *Y() const { return Z() + ns + 3; }
  double *a() const { return Y() + ns; }
  double *h() const { return a() + ns; }
};
struct TransportPoint
{
  State Z; // u,v,w,T,X_independent
  std::array<State, 3> Zgradient, G;
  // G_d = sum_j B[d][j] * dZ/dx_j, including transverse stresses.
  using Tensor = std::array<std::array<dealii::FullMatrix<double>, 3>, 3>;
  std::unique_ptr<Tensor> B;
  double viscosity = 0, conductivity = 0;
  State mass_fractions, diffusion_a, enthalpy;
};
class Transport
{
public:
  Transport(const Mechanism &m, const Physics &p) : mechanism(m), physics(p) {}
  TransportPoint evaluate(const State &, const Gradient &, bool jacobian_probe = false,
                          const Primitive *cached_primitive = nullptr,
                          bool build_matrices = true) const;
  // Analytic action of the small constitutive tensor. DG element operators
  // remain stored matrices; implicit preconditioners still request explicit B.
  void add_tensor_product(const TransportPoint &, unsigned flux_direction,
                          unsigned gradient_direction, const State &, double factor, State &) const;
  double max_diffusivity(const State &) const;
  double max_diffusivity(const Primitive &, bool restore_state = true) const;
  void prepare_into(const Primitive &, TransportView, bool restore_state = false,
                    bool jacobian_probe = false) const;
  void map_gradient(const double *U, double cv, TransportView, const double *conservative_gradient,
                    double *primitive_gradient, State &species_workspace) const;
  void fluxes_into(TransportView, const double *primitive_gradient,
                   const std::array<double *, 3> &) const;
  void add_tensor_product(TransportView, unsigned flux_direction, unsigned gradient_direction,
                          const double *jump, double factor, double *result) const;

private:
  const Mechanism &mechanism;
  const Physics &physics;
  mutable State diffusion_workspace;
  mutable State bound_a_workspace, bound_x_workspace;
};
} // namespace reactive
