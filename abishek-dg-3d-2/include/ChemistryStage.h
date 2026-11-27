#pragma once
#include "Physics.h"
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/lapack_full_matrix.h>
#include <deal.II/lac/vector.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace reactive
{
// Workspace reused for all cells of one stage. No copies of a mesh vector.
class ChemistryStage
{
public:
  ChemistryStage(unsigned int components, unsigned int basis, unsigned int quadrature)
      : nc(components), nb(basis), nq(quadrature), ns(nc - 5), n(ns * nb), states(nq, State(nc)),
        sources(nq, State(nc)), probe(nc), point_jacobian(nq, dealii::FullMatrix<double>(ns, ns)),
        known(n), state(n), trial(n), residual(n), trial_residual(n), update(n), jacobian(n, n)
  {
  }

  unsigned int solve(const Physics &gas, std::vector<State> &nodes, const std::vector<State> &basis,
                     const dealii::FullMatrix<double> &projection, double alpha,
                     unsigned int &evaluations, const std::vector<State> *initial_guess = nullptr)
  {
    for (unsigned int k = 0; k < ns; ++k)
      for (unsigned int a = 0; a < nb; ++a)
        known[k * nb + a] = state[k * nb + a] = nodes[a][5 + k];
    auto evaluate = [&](const dealii::Vector<double> &y, dealii::Vector<double> &r)
    {
      for (unsigned int q = 0; q < nq; ++q)
      {
        std::fill(states[q].begin(), states[q].end(), 0.0);
        for (unsigned int a = 0; a < nb; ++a)
        {
          for (unsigned int k = 0; k < 5; ++k)
            states[q][k] += basis[q][a] * nodes[a][k];
          for (unsigned int k = 0; k < ns; ++k)
            states[q][5 + k] += basis[q][a] * y[k * nb + a];
        }
        sources[q] = gas.chemistry(states[q], true);
        ++evaluations;
      }
      for (unsigned int k = 0; k < ns; ++k)
        for (unsigned int a = 0; a < nb; ++a)
        {
          double source = 0;
          for (unsigned int q = 0; q < nq; ++q)
            source += projection(a, q) * sources[q][5 + k];
          r[k * nb + a] = y[k * nb + a] - known[k * nb + a] - alpha * source;
        }
    };
    evaluate(state, residual);
    const double target = 1e-13 + 1e-12 * residual.linfty_norm();
    if (initial_guess && residual.linfty_norm() > target)
    {
      for (unsigned k = 0; k < ns; ++k)
        for (unsigned a = 0; a < nb; ++a)
          trial[k * nb + a] = (*initial_guess)[a][5 + k];
      bool selected = false;
      try
      {
        evaluate(trial, trial_residual);
        if (trial_residual.linfty_norm() < residual.linfty_norm())
        {
          state = trial;
          residual = trial_residual;
          selected = true;
        }
      }
      catch (const std::exception &)
      {
      }
      if (!selected)
        evaluate(state, residual); // restore the point/Jacobian buffers
    }
    unsigned int iterations = 0;
    while (residual.linfty_norm() > target && iterations < 24)
    {
      // Differentiate each point source once, then assemble its exact DG
      // coupling. Temperature/formation energy and nitrogen closure are
      // included by Physics::chemistry at the perturbed conservative state.
      for (unsigned int q = 0; q < nq; ++q)
      {
        // Cantera derivatives already contain constant-energy temperature
        // feedback and the dependent-species chain rule. Fall back to the
        // existing signed finite differences for unsupported rate models.
        bool analytic = false;
        try
        {
          const auto J = gas.chemistry_jacobian(states[q]);
          for (unsigned k = 0; k < ns; ++k)
            for (unsigned l = 0; l < ns; ++l)
              point_jacobian[q](k, l) = J[k * ns + l];
          analytic = true;
        }
        catch (const std::exception &)
        {
        }
        if (analytic)
          continue;
        for (unsigned int l = 0; l < ns; ++l)
        {
          double epsilon =
              1e-7 * std::max({std::abs(states[q][5 + l]), 1e-4 * states[q][0], 1e-12});
          State value;
          bool success = false;
          for (unsigned int attempt = 0; attempt < 12 && !success; ++attempt)
          {
            for (double sign : {1.0, -1.0})
            {
              probe = states[q];
              probe[5 + l] += sign * epsilon;
              try
              {
                value = gas.chemistry(probe, true);
                ++evaluations;
                epsilon *= sign;
                success = true;
                break;
              }
              catch (const std::exception &)
              {
              }
            }
            if (!success)
              epsilon *= 0.25;
          }
          if (!success)
            throw std::runtime_error("Cannot form local chemistry Jacobian");
          for (unsigned int k = 0; k < ns; ++k)
            point_jacobian[q](k, l) = (value[5 + k] - sources[q][5 + k]) / epsilon;
        }
      }
      jacobian.reinit(n, n);
      for (unsigned int k = 0; k < ns; ++k)
        for (unsigned int l = 0; l < ns; ++l)
          for (unsigned int a = 0; a < nb; ++a)
            for (unsigned int b = 0; b < nb; ++b)
            {
              double entry = k == l && a == b ? 1 : 0;
              for (unsigned int q = 0; q < nq; ++q)
                entry -= alpha * projection(a, q) * point_jacobian[q](k, l) * basis[q][b];
              jacobian(k * nb + a, l * nb + b) = entry;
            }
      for (unsigned int i = 0; i < n; ++i)
        update[i] = -residual[i];
      jacobian.compute_lu_factorization();
      jacobian.solve(update);
      const double old_norm = residual.linfty_norm();
      bool accepted = false;
      for (double damping = 1; damping >= 1.0 / 4096; damping *= 0.5)
      {
        trial = state;
        trial.add(damping, update);
        try
        {
          evaluate(trial, trial_residual);
          if (trial_residual.linfty_norm() < old_norm)
          {
            state = trial;
            residual = trial_residual;
            accepted = true;
            break;
          }
        }
        catch (const std::exception &)
        {
        }
      }
      if (!accepted)
        throw std::runtime_error("Local chemistry Newton line search failed");
      ++iterations;
      // A rejected line search evaluation may have changed point buffers.
      // The accepted trial is the last successful evaluation above.
    }
    if (residual.linfty_norm() > target)
      throw std::runtime_error("Local chemistry Newton did not converge");
    for (unsigned int k = 0; k < ns; ++k)
      for (unsigned int a = 0; a < nb; ++a)
        nodes[a][5 + k] = state[k * nb + a];
    return iterations;
  }

private:
  unsigned int nc, nb, nq, ns, n;
  std::vector<State> states, sources;
  State probe;
  std::vector<dealii::FullMatrix<double>> point_jacobian;
  dealii::Vector<double> known, state, trial, residual, trial_residual, update;
  dealii::LAPACKFullMatrix<double> jacobian;
};
struct ChemistryStageRegisters
{
  ChemistryStage solver;
  std::vector<State> nodes, guess_nodes, changes, single, point_guess;
  State point;
  std::vector<State> cached_known, cached_guess, cached_answer;
  std::vector<bool> cached;
  std::vector<State> identity_basis{{1}};
  dealii::FullMatrix<double> identity{1, 1};
  ChemistryStageRegisters(unsigned nc, unsigned nb, unsigned nq, bool collocated)
      : solver(nc, collocated ? 1 : nb, collocated ? 1 : nq), nodes(nb, State(nc)),
        guess_nodes(nb, State(nc)), changes(nq, State(nc)), single(1, State(nc)),
        point_guess(1, State(nc)), point(nc), cached_known(nq), cached_guess(nq), cached_answer(nq),
        cached(nq, false)
  {
    identity(0, 0) = 1;
  }
};
} // namespace reactive
