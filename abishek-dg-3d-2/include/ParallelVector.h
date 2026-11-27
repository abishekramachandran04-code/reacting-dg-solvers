#pragma once
#include "Parallel.h"
#include <deal.II/lac/vector.h>
#include <cmath>

namespace reactive
{
// Owned entries only. Halo polynomials belong to DGOperator, never to Krylov
// vectors. Local vector algebra stays in deal.II; inner products are global.
class ParallelVector : public dealii::Vector<double>
{
public:
  using Base = dealii::Vector<double>;
  using Base::Base;
  using Base::operator=;
  ParallelVector() = default;
  ParallelVector(const ParallelVector &) = default;
  ParallelVector &operator=(const ParallelVector &) = default;
  double operator*(const ParallelVector &other) const
  {
    return parallel::sum(Base::operator*(other));
  }
  double add_and_dot(double a, const ParallelVector &v, const ParallelVector &w)
  {
    return parallel::sum(Base::add_and_dot(a, v, w));
  }
  double norm_sqr() const { return parallel::sum(Base::norm_sqr()); }
  double l2_norm() const { return std::sqrt(norm_sqr()); }
  double linfty_norm() const { return parallel::maximum(Base::linfty_norm()); }
  double l1_norm() const { return parallel::sum(Base::l1_norm()); }
};
} // namespace reactive
