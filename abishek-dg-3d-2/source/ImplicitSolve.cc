#include "DGOperator.h"
#include <deal.II/lac/solver_gmres.h>
#include <deal.II/lac/vector_memory.templates.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace reactive
{
namespace
{
using Clock = std::chrono::steady_clock;
double seconds(Clock::time_point t)
{
  return std::chrono::duration<double>(Clock::now() - t).count();
}
struct VectorAction
{
  std::function<void(ParallelVector &, const ParallelVector &)> action;
  void vmult(ParallelVector &d, const ParallelVector &s) const { action(d, s); }
};
} // namespace
void DGOperator::update_implicit_preconditioner(const Vector &v, double alpha, double) const
{
  const auto start = Clock::now();
  implicit_stats = {};
  preconditioner_alpha = -1;
  parallel::collective(
      [&]
      {
        using Matrix = dealii::FullMatrix<double>;
        implicit_registers.reinit(n_dofs(), nc * nb);
        implicit_blocks.resize(n_cells());
        const auto &h = mesh.spacing();
        for (unsigned c = 0; c < n_cells(); ++c)
        {
          unsigned mask = 0;
          for (unsigned f = 0; f < 6; ++f)
            if (mesh.neighbor(mesh.first_cell() + c, f) >= 0)
              mask |= 1u << f;
          if (!preconditioner_geometry.count(mask))
          {
            std::array<Matrix, 9> K;
            for (auto &m : K)
              m.reinit(nb, nb);
            if (has_diffusion())
            {
              for (const auto &b : matrices.fluid)
                for (unsigned d = 0; d < 3; ++d)
                  for (unsigned j = 0; j < 3; ++j)
                    for (unsigned a = 0; a < nb; ++a)
                      for (unsigned r = 0; r < nb; ++r)
                        K[3 * d + j](a, r) -= mesh.volume() * b.weight / (h[d] * h[j]) *
                                              b.gradients[d][a] * b.gradients[j][r];
              for (unsigned f = 0; f < 6; ++f)
              {
                const bool internal = mask & (1u << f);
                const auto mode = boundary.faces[f].viscous;
                if (!internal && mode == TransportBoundary::zero_flux)
                  continue;
                const unsigned d = f / 2;
                const double n = f % 2 ? 1 : -1, consistency = internal ? .5 : 1.;
                for (const auto &b : matrices.faces[f])
                {
                  const double w = mesh.face_area(f) * b.weight;
                  for (unsigned a = 0; a < nb; ++a)
                    for (unsigned r = 0; r < nb; ++r)
                    {
                      for (unsigned j = 0; j < 3; ++j)
                      {
                        K[3 * d + j](a, r) +=
                            w * consistency * n / h[j] * b.values[a] * b.gradients[j][r];
                        if (internal || mode == TransportBoundary::prescribed)
                          K[3 * d + j](a, r) +=
                              w * consistency * n / h[j] * b.gradients[j][a] * b.values[r];
                      }
                      if (internal || mode == TransportBoundary::prescribed)
                        K[3 * d + d](a, r) -= w * consistency * eta * double(degree() + 1) *
                                              (degree() + 1) / h[d] * b.values[a] * b.values[r];
                    }
                }
              }
            }
            auto &entry = preconditioner_geometry[mask];
            for (unsigned i = 0; i < 9; ++i)
            {
              entry[i].reinit(nb, nb);
              matrices.inverse_mass.mmult(entry[i], K[i]);
              entry[i] *= 1 / mesh.volume();
            }
          }
          const auto U = mean(v, c);
          Matrix reaction(nc, nc);
          std::array<Matrix, 9> C;
          for (auto &m : C)
            m.reinit(nc, nc);
          if (physics.has_chemistry())
          {
            const State source = physics.chemistry(U, true);
            bool analytic = false;
            try
            {
              const auto J = physics.chemistry_jacobian(U);
              for (unsigned k = 5; k < nc; ++k)
                for (unsigned l = 5; l < nc; ++l)
                  reaction(k, l) = J[(k - 5) * (nc - 5) + l - 5];
              analytic = true;
            }
            catch (const std::exception &)
            {
            }
            for (unsigned col = 0; col < nc; ++col)
            {
              if (col >= 5 && analytic)
                continue;
              double eps =
                  implicit_settings.jacobian_difference_scale * std::max(1., std::abs(U[col]));
              State value;
              bool ok = false;
              for (unsigned attempt = 0; attempt < 12 && !ok; ++attempt)
              {
                for (double sign : {1., -1.})
                {
                  auto probe = U;
                  probe[col] += sign * eps;
                  try
                  {
                    value = physics.chemistry(probe, true);
                    eps *= sign;
                    ok = true;
                    break;
                  }
                  catch (const std::exception &)
                  {
                  }
                }
                if (!ok)
                  eps *= .25;
              }
              if (!ok)
                throw std::runtime_error("Cannot form chemistry preconditioner");
              for (unsigned row = 5; row < nc; ++row)
                reaction(row, col) = (value[row] - source[row]) / eps;
            }
          }
          if (has_diffusion())
          {
            Gradient zero;
            for (auto &g : zero)
              g.assign(nc, 0);
            const auto point = transport->evaluate(U, zero);
            // Exact conservative-to-(u,v,w,T,X) chain rule, obtained from the
            // linear gradient map; no finite-difference transport Jacobian here.
            for (unsigned col = 0; col < nc; ++col)
            {
              auto direction = zero;
              direction[0][col] = 1;
              const auto chain = transport->evaluate(U, direction, false, nullptr, false);
              for (unsigned d = 0; d < 3; ++d)
                for (unsigned j = 0; j < 3; ++j)
                  for (unsigned row = 0; row < nc; ++row)
                    for (unsigned l = 0; l < point.Z.size(); ++l)
                      C[3 * d + j](row, col) += (*point.B)[d][j](row, l) * chain.Zgradient[0][l];
            }
          }
          auto &block = implicit_blocks[c];
          block.reinit(nc * nb, nc * nb);
          State scale(nc);
          for (unsigned k = 0; k < nc; ++k)
            scale[k] = std::max(1., std::abs(U[k]));
          const auto &K = preconditioner_geometry.at(mask);
          for (unsigned k = 0; k < nc; ++k)
            for (unsigned l = 0; l < nc; ++l)
              for (unsigned a = 0; a < nb; ++a)
                for (unsigned b = 0; b < nb; ++b)
                {
                  double value =
                      (k == l && a == b ? 1. : 0.) - (a == b ? alpha * reaction(k, l) : 0.);
                  for (unsigned i = 0; i < 9; ++i)
                    value -= alpha * C[i](k, l) * K[i](a, b);
                  block(k * nb + a, l * nb + b) = value * scale[l] / scale[k];
                }
          block.gauss_jordan();
          for (unsigned k = 0; k < nc; ++k)
            for (unsigned l = 0; l < nc; ++l)
              for (unsigned a = 0; a < nb; ++a)
                for (unsigned b = 0; b < nb; ++b)
                {
                  auto &entry = block(k * nb + a, l * nb + b);
                  entry *= scale[k] / scale[l];
                  if (!std::isfinite(entry))
                    throw std::runtime_error("Nonfinite block inverse");
                }
        }
        preconditioner_alpha = alpha;
      });
  implicit_stats.preconditioner_builds = 1;
  implicit_stats.preconditioner_seconds = seconds(start);
}
void DGOperator::apply_implicit_preconditioner(Vector &dst, const Vector &src) const
{
  if (preconditioner_alpha < 0 || implicit_blocks.size() != n_cells())
    throw std::runtime_error("Uninitialized preconditioner");
  auto &r = implicit_registers;
  dst.reinit(n_dofs(), true);
  for (unsigned c = 0; c < n_cells(); ++c)
  {
    for (unsigned k = 0; k < nc; ++k)
      for (unsigned a = 0; a < nb; ++a)
      {
        const unsigned i = index(c, k, a);
        r.local_source[k * nb + a] = r.scale[i] * src[i];
      }
    implicit_blocks[c].vmult(r.local_destination, r.local_source);
    for (unsigned k = 0; k < nc; ++k)
      for (unsigned a = 0; a < nb; ++a)
      {
        const unsigned i = index(c, k, a);
        dst[i] = r.local_destination[k * nb + a] / r.scale[i];
      }
  }
  ++implicit_stats.preconditioner_applications;
}
void DGOperator::solve_implicit_stage(const Vector &known, Vector &stage, double alpha, bool reuse,
                                      const Vector *guess, double time) const
{
  stage = known;
  if (alpha == 0 || (!has_diffusion() && !physics.has_chemistry()))
    return;
  if (!reuse)
    update_implicit_preconditioner(known, alpha, time);
  if (preconditioner_alpha != alpha)
    throw std::runtime_error("Preconditioner does not match ARK diagonal");
  const auto start = Clock::now();
  auto &r = implicit_registers;
  for (unsigned i = 0; i < n_dofs(); ++i)
    r.scale[i] = std::max(1., std::abs(known[i]));
  const auto residual = [&](const Vector &s, Vector &value, Vector &source)
  {
    ++implicit_stats.residual_evaluations;
    apply_implicit(s, source, true, time);
    parallel::collective(
        [&]
        {
          for (unsigned i = 0; i < n_dofs(); ++i)
          {
            value[i] = (s[i] - known[i] - alpha * source[i]) / r.scale[i];
            if (!std::isfinite(value[i]))
              throw std::runtime_error("Nonfinite implicit residual");
          }
        });
  };
  residual(stage, r.residual, r.source);
  double norm = r.residual.linfty_norm();
  if (guess)
  {
    try
    {
      residual(*guess, r.trial_residual, r.trial_source);
      const double predicted = r.trial_residual.linfty_norm();
      if (predicted < norm)
      {
        stage = *guess;
        r.residual = r.trial_residual;
        r.source = r.trial_source;
        norm = predicted;
      }
    }
    catch (const std::exception &)
    {
    }
  }
  const double target = has_diffusion() ? implicit_settings.newton_absolute_tolerance +
                                              implicit_settings.newton_relative_tolerance * norm
                                        : 1e-13 + 1e-12 * norm;
  const unsigned max_it = has_diffusion() ? implicit_settings.newton_max_iterations : 24;
  for (unsigned iteration = 0; iteration < max_it && norm > target; ++iteration)
  {
    ++implicit_stats.newton_iterations;
    double state_scale = 1;
    for (unsigned i = 0; i < n_dofs(); ++i)
      state_scale = std::max(state_scale, std::abs(stage[i] / r.scale[i]));
    state_scale = parallel::maximum(state_scale);
    const VectorAction jacobian{
        [&](Vector &dst, const Vector &direction)
        {
          ++implicit_stats.jacobian_products;
          const double amplitude = direction.linfty_norm();
          dst.reinit(n_dofs());
          if (amplitude == 0)
            return;
          for (unsigned i = 0; i < n_dofs(); ++i)
            r.physical_direction[i] = r.scale[i] * direction[i];
          double eps = implicit_settings.jacobian_difference_scale * state_scale / amplitude;
          bool ok = false;
          for (unsigned attempt = 0; attempt < 12 && !ok; ++attempt)
          {
            for (double sign : {1., -1.})
            {
              r.jacobian_state = stage;
              r.jacobian_state.add(sign * eps, r.physical_direction);
              try
              {
                ++implicit_stats.residual_evaluations;
                apply_implicit(r.jacobian_state, r.jacobian_source, true, time);
                bool finite = true;
                for (double x : r.jacobian_source)
                  finite &= std::isfinite(x);
                if (!parallel::all(finite))
                  throw std::runtime_error("Nonfinite Jacobian probe");
                eps *= sign;
                ok = true;
                break;
              }
              catch (const std::exception &)
              {
              }
            }
            if (!ok)
              eps *= .25;
          }
          if (!ok)
            throw std::runtime_error("Cannot evaluate implicit Jacobian direction");
          for (unsigned i = 0; i < n_dofs(); ++i)
            dst[i] = direction[i] - alpha / eps * (r.jacobian_source[i] - r.source[i]) / r.scale[i];
        }};
    const VectorAction preconditioner{[&](Vector &d, const Vector &s)
                                      { apply_implicit_preconditioner(d, s); }};
    dealii::SolverControl control(
        implicit_settings.gmres_max_iterations,
        std::max(implicit_settings.gmres_absolute_tolerance,
                 implicit_settings.gmres_relative_tolerance * r.residual.l2_norm()));
    dealii::SolverGMRES<Vector> solver(control, dealii::SolverGMRES<Vector>::AdditionalData(
                                                    implicit_settings.gmres_restart, true));
    r.trial_residual = r.residual;
    r.trial_residual *= -1;
    r.newton_update = 0;
    solver.solve(jacobian, r.newton_update, r.trial_residual, preconditioner);
    implicit_stats.gmres_iterations += control.last_step();
    const double old = norm;
    bool accepted = false;
    for (double damping = 1; damping >= 1. / 4096; damping *= .5)
    {
      r.trial = stage;
      for (unsigned i = 0; i < n_dofs(); ++i)
        r.trial[i] += damping * r.scale[i] * r.newton_update[i];
      try
      {
        residual(r.trial, r.trial_residual, r.trial_source);
        const double trial = r.trial_residual.linfty_norm();
        if (trial < old)
        {
          stage = r.trial;
          r.residual = r.trial_residual;
          r.source = r.trial_source;
          norm = trial;
          accepted = true;
          break;
        }
      }
      catch (const std::exception &)
      {
      }
    }
    if (!accepted)
      throw std::runtime_error("Newton-GMRES line search failed");
  }
  implicit_stats.solve_seconds += seconds(start);
  if (norm > target)
    throw std::runtime_error("Newton-GMRES did not converge");
}
} // namespace reactive
