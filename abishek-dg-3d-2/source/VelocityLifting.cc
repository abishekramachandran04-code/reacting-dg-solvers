#include "VelocityLifting.h"
#include <algorithm>
#include <cmath>
#include <exception>
#include <stdexcept>

namespace reactive
{
State periodic_velocity_gradient_lifting(const DGOperator &op, const DGOperator::Vector &field)
{
  const auto &mesh = op.grid();
  const auto &element = op.element();
  const bool gauss = element.fluid_gauss_points != 0;
  const unsigned nc = op.n_components(), nb = op.basis_size();
  const auto &faces = gauss ? element.integration_faces : element.faces;
  const auto &lifts = gauss ? element.integration_lift : element.lift;
  const unsigned nf = faces[0].size(), stride = 3 * nf;
  State coefficients, local, outgoing, incoming, values, scratch, U;
  dealii::FullMatrix<double> correction, lifted;
  const auto local_trace = [&](unsigned cell, unsigned face, unsigned point) -> double *
  { return local.data() + ((static_cast<std::size_t>(cell) * 6 + face) * nf + point) * 3; };

  parallel::collective([&]
  {
    if (field.size() != op.n_dofs() ||
        !std::all_of(mesh.settings().periodic.begin(), mesh.settings().periodic.end(), [](bool x) { return x; }))
      throw std::runtime_error("TGV velocity lifting requires a periodic mesh and matching owned field");
    coefficients.assign(static_cast<std::size_t>(op.n_cells()) * 9 * nb, 0.);
    local.resize(static_cast<std::size_t>(op.n_cells()) * 6 * stride);
    outgoing.resize(static_cast<std::size_t>(mesh.n_partition_faces()) * stride);
    incoming.resize(outgoing.size());
    values.resize(static_cast<std::size_t>(nf) * nc);
    correction.reinit(nf, 3); lifted.reinit(nb, 3);
    for (unsigned c = 0; c < op.n_cells(); ++c)
      for (unsigned f = 0; f < 6; ++f)
      {
        if (gauss)
          element.sample_grid(field.begin() + op.index(c, 0, 0), nc, element.integration_face_grids[f],
              mesh.spacing(), values.data(), {{nullptr, nullptr, nullptr}}, scratch);
        for (unsigned q = 0; q < nf; ++q)
        {
          if (!gauss)
          {
            op.evaluate_state(field, c, faces[f][q], U);
            std::copy_n(U.data(), nc, values.data() + q * nc);
          }
          const double *state = values.data() + q * nc;
          if (!(state[0] > 0)) throw std::runtime_error("Nonpositive density in diagnostic face trace");
          for (unsigned i = 0; i < 3; ++i)
          {
            const double velocity = state[1 + i] / state[0];
            if (!std::isfinite(velocity)) throw std::runtime_error("Nonfinite diagnostic face velocity");
            local_trace(c, f, q)[i] = velocity;
          }
        }
      }
    for (const auto &face : mesh.faces())
      if (face.peer >= 0)
      {
        const bool left = face.left_local != Mesh::invalid;
        const unsigned c = left ? face.left_local : face.right_local;
        const unsigned f = left ? face.face : face.face ^ 1;
        std::copy_n(local_trace(c, f, 0), stride,
                    outgoing.data() + static_cast<std::size_t>(face.exchange_slot) * stride);
      }
  });

  const auto endpoint = [&](const Mesh::Face &face, bool left) -> const double *
  {
    const unsigned c = left ? face.left_local : face.right_local;
    if (c != Mesh::invalid)
      return local_trace(c, left ? face.face : face.face ^ 1, 0);
    return incoming.data() + static_cast<std::size_t>(face.exchange_slot) * stride;
  };
  const auto apply = [&](const Mesh::Face &face)
  {
    const double *L = endpoint(face, true), *R = endpoint(face, false);
    for (unsigned q = 0; q < nf; ++q)
      for (unsigned i = 0; i < 3; ++i)
        correction(q, i) = .5 * (R[3 * q + i] - L[3 * q + i]);
    const unsigned d = face.face / 2;
    const double scale = (face.face % 2 ? 1. : -1.) / mesh.spacing()[d];
    // For the right cell, both outward normal and trace difference change
    // sign; their product therefore has the same sign as on the left.
    for (unsigned side = 0; side < 2; ++side)
    {
      const unsigned c = side == 0 ? face.left_local : face.right_local;
      if (c == Mesh::invalid) continue;
      const unsigned f = side == 0 ? face.face : face.face ^ 1;
      lifts[f].mmult(lifted, correction);
      for (unsigned i = 0; i < 3; ++i)
        for (unsigned a = 0; a < nb; ++a)
          coefficients[(static_cast<std::size_t>(c) * 9 + 3 * d + i) * nb + a] += scale * lifted(a, i);
    }
  };
  mesh.start_face_exchange(outgoing, stride);
  std::exception_ptr failure;
  try
  {
    for (const auto &face : mesh.faces()) if (face.peer < 0) apply(face);
  }
  catch (...) { failure = std::current_exception(); }
  mesh.finish_face_exchange(incoming);
  parallel::collective([&] { if (failure) std::rethrow_exception(failure); });
  parallel::collective([&]
  {
    for (const auto &face : mesh.faces()) if (face.peer >= 0) apply(face);
  });
  return coefficients;
}
} // namespace reactive
