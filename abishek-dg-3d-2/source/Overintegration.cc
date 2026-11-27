#include "DGOperator.h"
#include <algorithm>
#include <cmath>
#include <exception>
#include <stdexcept>

namespace reactive
{
struct OverintegrationWorkspace
{
  unsigned nc, nz, nb, nq, prefix;
  State reference, reference_flux, nodal_Z, left, right, temporary;
  State trace_out, trace_in, flux_out, flux_in, face_flux;
  State local_trace, batch_values, batch_primitive;
  State cached_state, cached_material;
  bool material_ready = false, cached_diffusion = false;
  std::array<State, 3> batch_gradient, batch_primitive_gradient;
  State U, interpolated_Z, tensor_scratch, gradient_U, gradient_Z, species, viscous, jump, adjoint, star;
  Gradient conservative_gradient, primitive_gradient;
  Primitive primitive, star_primitive;
  std::vector<std::vector<unsigned>> reuse_candidates;
  std::array<dealii::FullMatrix<double>, 3> volume_flux;
  dealii::FullMatrix<double> volume_result;
  dealii::FullMatrix<double> face_correction;
  std::array<std::array<dealii::FullMatrix<double>, 3>, 2> face_adjoint;
  explicit OverintegrationWorkspace(const DGOperator &op)
      : nc(op.n_components()), nz(nc - 1), nb(op.basis_size()),
        nq(op.element().integration_faces[0].size()),
        prefix(nc + 3 + (op.has_diffusion() ? TransportView::size(nc - 4) : 0))
  {
    const std::size_t cells = op.n_cells(), parts = op.grid().n_partition_faces();
    reference.resize(cells * prefix);
    reference_flux.resize(cells * 6 * nc);
    if (op.has_diffusion() && op.viscous_gradient() == ViscousGradient::nodal_primitive)
      nodal_Z.resize(cells * nz * nb);
    for (auto *v : {&left, &right, &temporary})
      v->resize(prefix + nc);
    trace_out.resize(parts * nq * (prefix + nc));
    trace_in.resize(trace_out.size());
    flux_out.resize(parts * nq * 2 * nc);
    flux_in.resize(flux_out.size());
    face_flux.resize(nq * 2 * nc);
    local_trace.resize(cells * 6 * nq * (prefix + nc));
    gradient_U.resize(3 * nc);
    gradient_Z.resize(3 * nz);
    species.resize(nc - 4);
    viscous.resize(3 * nc);
    jump.resize(nz);
    adjoint.resize(nc);
    star.resize(nc);
    for (auto &matrix : volume_flux)
      matrix.reinit(op.element().fluid.size(), nc);
    volume_result.reinit(nb, nc);
    face_correction.reinit(nq, nc);
    for (auto &side : face_adjoint)
      for (auto &matrix : side) matrix.reinit(nq, nc);
    reuse_candidates.resize(nb);
    const auto &support = op.element().support_points();
    for (unsigned a = 0; a < nb; ++a)
      for (unsigned b = 0; b < a; ++b)
      {
        unsigned equal = 0;
        for (unsigned d = 0; d < 3; ++d)
          equal += std::abs(support[a][d] - support[b][d]) < 1e-14;
        if (equal >= 2)
          reuse_candidates[a].push_back(b);
      }
  }
  TransportView properties(double *record) const { return {nc - 4, record + nc + 3}; }
  double *anchor(unsigned cell) { return reference.data() + static_cast<std::size_t>(cell) * prefix; }
  double *anchor_flux(unsigned cell, unsigned part, unsigned direction)
  { return reference_flux.data() + (static_cast<std::size_t>(cell) * 6 + part * 3 + direction) * nc; }
  double *face_record(unsigned cell, unsigned face, unsigned q)
  { return local_trace.data() + ((static_cast<std::size_t>(cell) * 6 + face) * nq + q) * (prefix + nc); }
  double *cached_record(unsigned cell, unsigned point, unsigned points_per_cell)
  { return cached_material.data() + (static_cast<std::size_t>(cell) * points_per_cell + point) * prefix; }
};
namespace
{
double flux_component(const double *U, double pressure, unsigned direction, unsigned k)
{
  const double velocity = U[1 + direction] / U[0];
  return k == 4 ? (U[4] + pressure) * velocity
                : U[k] * velocity + (k == 1 + direction ? pressure : 0.);
}
}

void DGOperator::apply_overintegrated_transport(const Vector &v, Vector &result,
                                                bool advection, bool diffusion,
                                                bool probe, double time) const
{
  parallel::collective([&]
  {
    if (v.size() != n_dofs())
      throw std::runtime_error("Transport vector size mismatch");
    if (!integration_workspace)
      integration_workspace = std::make_shared<OverintegrationWorkspace>(*this);
  });
  auto &w = *integration_workspace;
  const auto &h = mesh.spacing();
  const unsigned nf = w.nq, trace_size = w.prefix + (diffusion ? nc : 0),
                 flux_size = nc * (unsigned(advection) + unsigned(diffusion)),
                 diff_offset = advection ? nc : 0;
  const unsigned nv = matrices.fluid.size(), cached_points = nv + 6 * nf;
  const bool reuse_material = !probe && w.material_ready && w.cached_diffusion == diffusion &&
      w.cached_state.size() == v.size() && std::equal(v.begin(), v.end(), w.cached_state.begin());
  // A cache is consumed once, and only by the identical conservative state.
  w.material_ready = false;
  result.reinit(n_dofs());
  const auto material = [&](double *record, const double *anchor)
  {
    if (anchor && std::equal(record, record + nc, anchor))
    {
      std::copy_n(anchor + nc, w.prefix - nc, record + nc);
      return;
    }
    physics.primitive_into(record, nc, w.primitive, probe ? 1e-4 : 1e-12, probe);
    record[nc] = w.primitive.p;
    record[nc + 1] = w.primitive.c;
    record[nc + 2] = w.primitive.cv;
    if (diffusion)
      transport->prepare_into(w.primitive, w.properties(record), false, probe);
  };
  const auto sample = [&](unsigned c, const TensorGrid &grid)
  {
    w.batch_values.resize(grid.size() * nc);
    std::array<double *, 3> gradient{{nullptr, nullptr, nullptr}};
    if (diffusion && gradient_method == ViscousGradient::conservative_chain_rule)
      for (unsigned d = 0; d < 3; ++d)
      {
        w.batch_gradient[d].resize(grid.size() * nc);
        gradient[d] = w.batch_gradient[d].data();
      }
    matrices.sample_grid(v.begin() + index(c, 0, 0), nc, grid, h,
                         w.batch_values.data(), gradient, w.tensor_scratch);
    if (diffusion && gradient_method == ViscousGradient::nodal_primitive)
    {
      w.batch_primitive.resize(grid.size() * w.nz);
      for (unsigned d = 0; d < 3; ++d)
      {
        w.batch_primitive_gradient[d].resize(grid.size() * w.nz);
        gradient[d] = w.batch_primitive_gradient[d].data();
      }
      matrices.sample_grid(w.nodal_Z.data() + static_cast<std::size_t>(c) * w.nz * nb,
          w.nz, grid, h, w.batch_primitive.data(), gradient, w.tensor_scratch);
    }
  };
  const auto point = [&](unsigned c, unsigned q, double *record, unsigned normal_direction, unsigned cache_point)
  {
    std::copy_n(w.batch_values.data() + q * nc, nc, record);
    if (reuse_material)
      std::copy_n(w.cached_record(c, cache_point, cached_points), w.prefix, record);
    else material(record, w.anchor(c));
    if (!diffusion)
      return;
    if (gradient_method == ViscousGradient::conservative_chain_rule)
    {
      for (unsigned d = 0; d < 3; ++d)
        std::copy_n(w.batch_gradient[d].data() + q * nc, nc, w.gradient_U.data() + d * nc);
      transport->map_gradient(record, record[nc + 2], w.properties(record),
                              w.gradient_U.data(), w.gradient_Z.data(), w.species);
    }
    else
    {
      for (unsigned d = 0; d < 3; ++d)
        std::copy_n(w.batch_primitive_gradient[d].data() + q * w.nz, w.nz, w.gradient_Z.data() + d * w.nz);
    }
    transport->fluxes_into(w.properties(record), w.gradient_Z.data(),
        {{w.viscous.data(), w.viscous.data() + nc, w.viscous.data() + 2 * nc}});
    if (normal_direction < 3)
      std::copy_n(w.viscous.data() + normal_direction * nc, nc, record + w.prefix);
  };
  parallel::collective([&]
  {
    for (unsigned c = 0; c < n_cells(); ++c)
    {
      double *anchor = w.anchor(c);
      for (unsigned k = 0; k < nc; ++k)
        anchor[k] = v[index(c, k, 0)];
      material(anchor, nullptr);
      if (diffusion && gradient_method == ViscousGradient::nodal_primitive)
        for (unsigned a = 0; a < nb; ++a)
        {
          for (unsigned k = 0; k < nc; ++k)
            w.temporary[k] = v[index(c, k, a)];
          bool reused = false;
          for (unsigned b : w.reuse_candidates[a])
          {
            bool equal = true;
            for (unsigned k = 0; k < nc; ++k)
              equal &= w.temporary[k] == v[index(c, k, b)];
            if (equal)
            {
              for (unsigned k = 0; k < w.nz; ++k)
                w.nodal_Z[(static_cast<std::size_t>(c) * w.nz + k) * nb + a] =
                    w.nodal_Z[(static_cast<std::size_t>(c) * w.nz + k) * nb + b];
              reused = true;
              break;
            }
          }
          if (reused)
            continue;
          material(w.temporary.data(), anchor);
          const auto p = w.properties(w.temporary.data());
          for (unsigned k = 0; k < w.nz; ++k)
            w.nodal_Z[(static_cast<std::size_t>(c) * w.nz + k) * nb + a] = p.Z()[k];
        }
      for (unsigned d = 0; d < 3; ++d)
        for (unsigned k = 0; k < nc; ++k)
          w.anchor_flux(c, 0, d)[k] = flux_component(anchor, anchor[nc], d, k);
      sample(c, matrices.fluid_grid);
      for (unsigned q = 0; q < matrices.fluid.size(); ++q)
      {
        point(c, q, w.temporary.data(), 3, q);
        for (unsigned d = 0; d < 3; ++d)
          for (unsigned k = 0; k < nc; ++k)
          {
            if (diffusion && q == 0)
              w.anchor_flux(c, 1, d)[k] = w.viscous[d * nc + k];
            w.volume_flux[d](q, k) =
                (advection ? flux_component(w.temporary.data(), w.temporary[nc], d, k)
                               - w.anchor_flux(c, 0, d)[k] : 0.)
                - (diffusion ? w.viscous[d * nc + k] - w.anchor_flux(c, 1, d)[k] : 0.);
          }
      }
      for (unsigned d = 0; d < 3; ++d)
      {
        matrices.weak_volume[d].mmult(w.volume_result, w.volume_flux[d]);
        for (unsigned a = 0; a < nb; ++a)
          for (unsigned k = 0; k < nc; ++k)
            result[index(c, k, a)] += w.volume_result(a, k) / h[d];
      }
      for (unsigned f = 0; f < 6; ++f)
      {
        sample(c, matrices.integration_face_grids[f]);
        for (unsigned q = 0; q < nf; ++q)
          point(c, q, w.face_record(c, f, q), f / 2, nv + f * nf + q);
      }
    }
    for (const auto &face : mesh.faces())
      if (face.peer >= 0)
      {
        const bool left = face.left_local != Mesh::invalid;
        const unsigned c = left ? face.left_local : face.right_local,
                       f = left ? face.face : face.face ^ 1;
        for (unsigned q = 0; q < nf; ++q)
          std::copy_n(w.face_record(c, f, q), trace_size, w.trace_out.data() +
                    (static_cast<std::size_t>(face.exchange_slot) * nf + q) * trace_size);
      }
  });
  const auto endpoint = [&](const Mesh::Face &face, bool left, unsigned q) -> double *
  {
    const unsigned c = left ? face.left_local : face.right_local;
    if (face.peer >= 0)
      return (c == Mesh::invalid ? w.trace_in.data() : w.trace_out.data()) +
             (static_cast<std::size_t>(face.exchange_slot) * nf + q) * trace_size;
    const unsigned f = left ? face.face : face.face ^ 1;
    return w.face_record(c, f, q);
  };
  const auto apply_normal = [&](const Mesh::Face &face, const double *fluxes)
  {
    const bool internal = face.right_global != Mesh::invalid;
    for (unsigned side = 0; side < (internal ? 2u : 1u); ++side)
    {
      const unsigned c = side == 0 ? face.left_local : face.right_local;
      if (c == Mesh::invalid)
        continue;
      const unsigned f = side == 0 ? face.face : face.face ^ 1, d = f / 2;
      const double orientation = internal && side == 1 ? -1. : 1., normal = f % 2 ? 1. : -1.;
      for (unsigned q = 0; q < nf; ++q)
        for (unsigned k = 0; k < nc; ++k)
      {
        const double *flux = fluxes + q * flux_size;
        w.face_correction(q, k) =
          (advection ? normal * w.anchor_flux(c, 0, d)[k] - orientation * flux[k] : 0.) +
          (diffusion ? orientation * flux[diff_offset + k] - normal * w.anchor_flux(c, 1, d)[k] : 0.);
      }
      matrices.integration_lift[f].mmult(w.volume_result, w.face_correction);
      for (unsigned a = 0; a < nb; ++a)
        for (unsigned k = 0; k < nc; ++k)
          result[index(c, k, a)] += w.volume_result(a, k) / h[d];
    }
  };
  const auto process_face = [&](const Mesh::Face &face, unsigned q, double *flux, bool owner)
  {
    const bool internal = face.right_global != Mesh::invalid;
    const unsigned f = face.face, d = f / 2;
    const double normal = f % 2 ? 1. : -1.;
    double *L = endpoint(face, true, q), *R = internal ? endpoint(face, false, q) : L;
    if (advection && owner)
    {
      if (!internal && boundary.faces[f].fluid != BoundaryType::extrapolate)
      {
        if (boundary.faces[f].fluid == BoundaryType::slip_wall)
        {
          std::copy_n(L, w.prefix, w.right.data());
          w.right[1 + d] *= -1;
        }
        else
        {
          w.star.assign(L, L + nc);
          const auto ghost = boundary.ghost(w.star, f,
              mesh.point(face.left_global, matrices.integration_faces[f][q].point), time);
          std::copy(ghost.begin(), ghost.end(), w.right.begin());
          material(w.right.data(), nullptr);
        }
        R = w.right.data();
      }
      physics.numerical_flux_into(L, R, L[nc], L[nc + 1], R[nc], R[nc + 1],
                                  Boundary::normal(f), this->flux, flux, w.star, w.star_primitive);
    }
    if (!diffusion)
      return;
    const auto mode = boundary.faces[f].viscous;
    if (!internal)
    {
      R = L;
      if (mode == TransportBoundary::prescribed)
      {
        const auto prescribed = boundary.reference(f,
            mesh.point(face.left_global, matrices.integration_faces[f][q].point), time);
        std::copy(prescribed.begin(), prescribed.end(), w.right.begin());
        material(w.right.data(), nullptr);
        R = w.right.data();
      }
    }
    const auto left = w.properties(L), right = w.properties(R);
    const bool consistent = internal || mode == TransportBoundary::prescribed;
    if (consistent)
    {
      // Identical conservative traces have exactly zero physical jump. Separate
      // Cantera inversions can differ in their last bits; magnifying that noise
      // by a BR2 penalty on a very thin slab creates a spurious thermal flux.
      const bool identical = std::equal(L, L + nc, R);
      for (unsigned k = 0; k < w.nz; ++k)
        w.jump[k] = identical ? 0. : left.Z()[k] - right.Z()[k];
    }
    if (owner)
    {
      double *diff = flux + diff_offset;
      for (unsigned k = 0; k < nc; ++k)
        diff[k] = internal ? .5 * (L[w.prefix + k] + R[w.prefix + k])
                          : mode == TransportBoundary::zero_flux ? 0. : normal * L[w.prefix + k];
      if (consistent)
      {
        const double penalty = -eta * double(degree() + 1) * (degree() + 1) / h[d];
        transport->add_tensor_product(left, d, d, w.jump.data(), penalty * (internal ? .25 : 1.), diff);
        if (internal)
          transport->add_tensor_product(right, d, d, w.jump.data(), .25 * penalty, diff);
      }
    }
    if (consistent)
      for (unsigned side = 0; side < (internal ? 2u : 1u); ++side)
      {
        const unsigned c = side == 0 ? face.left_local : face.right_local;
        if (c == Mesh::invalid)
          continue;
        for (unsigned j = 0; j < 3; ++j)
        {
          std::fill(w.adjoint.begin(), w.adjoint.end(), 0.);
          transport->add_tensor_product(side == 0 ? left : right, j, d, w.jump.data(),
                                        internal ? .5 : normal, w.adjoint.data());
          for (unsigned k = 0; k < nc; ++k)
            w.face_adjoint[side][j](q, k) = w.adjoint[k];
        }
      }
  };
  const auto process_face_batch = [&](const Mesh::Face &face, double *fluxes, bool owner)
  {
    for (auto &side : w.face_adjoint) for (auto &matrix : side) matrix = 0;
    for (unsigned q = 0; q < nf; ++q)
      process_face(face, q, fluxes + q * flux_size, owner);
    if (!diffusion) return;
    const bool internal = face.right_global != Mesh::invalid;
    for (unsigned side = 0; side < (internal ? 2u : 1u); ++side)
    {
      const unsigned c = side == 0 ? face.left_local : face.right_local;
      if (c == Mesh::invalid) continue;
      const unsigned f = side == 0 ? face.face : face.face ^ 1, d = f / 2;
      for (unsigned j = 0; j < 3; ++j)
      {
        matrices.integration_adjoint[f][j].mmult(w.volume_result, w.face_adjoint[side][j]);
        for (unsigned a = 0; a < nb; ++a)
          for (unsigned k = 0; k < nc; ++k)
            result[index(c, k, a)] += w.volume_result(a, k) / (h[d] * h[j]);
      }
    }
  };
  mesh.start_face_exchange(w.trace_out, nf * trace_size);
  std::exception_ptr failure;
  try
  {
    for (const auto &face : mesh.faces())
      if (face.peer < 0)
        {
          process_face_batch(face, w.face_flux.data(), true);
          apply_normal(face, w.face_flux.data());
        }
  }
  catch (...) { failure = std::current_exception(); }
  mesh.finish_face_exchange(w.trace_in);
  parallel::collective([&] { if (failure) std::rethrow_exception(failure); });
  parallel::collective([&]
  {
    for (const auto &face : mesh.faces())
      if (face.peer >= 0)
          process_face_batch(face, w.flux_out.data() +
              static_cast<std::size_t>(face.exchange_slot) * nf * flux_size,
              face.left_local != Mesh::invalid);
  });
  mesh.start_face_exchange(w.flux_out, nf * flux_size, true);
  failure = nullptr;
  try
  {
    for (const auto &face : mesh.faces())
      if (face.peer >= 0 && face.left_local != Mesh::invalid)
          apply_normal(face, w.flux_out.data() +
              static_cast<std::size_t>(face.exchange_slot) * nf * flux_size);
  }
  catch (...) { failure = std::current_exception(); }
  mesh.finish_face_exchange(w.flux_in, true);
  parallel::collective([&]
  {
    if (failure) std::rethrow_exception(failure);
    for (const auto &face : mesh.faces())
      if (face.peer >= 0 && face.left_local == Mesh::invalid)
          apply_normal(face, w.flux_in.data() +
              static_cast<std::size_t>(face.exchange_slot) * nf * flux_size);
  });
}

std::pair<double, double> DGOperator::overintegrated_transport_timesteps(
    const Vector &v, double cfl, double safety, bool diffusion) const
{
  if (!(cfl > 0 && std::isfinite(cfl)) || !(safety > 0 && safety <= 1) || v.size() != n_dofs())
    throw std::runtime_error("Invalid overintegrated transport timestep settings/state");
  double wave = 0, diffusivity = 0;
  parallel::collective([&]
  {
    if (!integration_workspace)
      integration_workspace = std::make_shared<OverintegrationWorkspace>(*this);
  });
  auto &w = *integration_workspace;
  w.material_ready = false;
  const bool cache_material = !physics.properties().enabled;
  const unsigned nv = matrices.fluid.size(), nf = matrices.integration_faces[0].size(),
                 cached_points = nv + 6 * nf;
  parallel::collective([&]
  {
    // Analytic constant properties are cheaper to recompute than to retain a
    // mesh-sized material cache. Cache the expensive Cantera backend only.
    if (cache_material)
      w.cached_material.resize(static_cast<std::size_t>(n_cells()) * cached_points * w.prefix);
    for (unsigned c = 0; c < n_cells(); ++c)
    {
      const auto sample = [&](const TensorGrid &grid, unsigned offset, bool cache)
      {
        w.batch_values.resize(grid.size() * nc);
        matrices.sample_grid(v.begin() + index(c, 0, 0), nc, grid, mesh.spacing(),
            w.batch_values.data(), {{nullptr, nullptr, nullptr}}, w.tensor_scratch);
        for (unsigned q = 0; q < grid.size(); ++q)
        {
          const double *U = w.batch_values.data() + q * nc;
          physics.primitive_into(U, nc, w.primitive);
          double local = 0;
          for (unsigned d = 0; d < 3; ++d)
            local += (std::abs(w.primitive.velocity[d]) + w.primitive.c) / mesh.spacing()[d];
          wave = std::max(wave, local);
          if (cache && cache_material)
          {
            double *record = w.cached_record(c, offset + q, cached_points);
            std::copy_n(U, nc, record);
            record[nc] = w.primitive.p; record[nc + 1] = w.primitive.c; record[nc + 2] = w.primitive.cv;
            if (diffusion && has_diffusion())
              transport->prepare_into(w.primitive, w.properties(record));
          }
          if (diffusion && has_diffusion())
            diffusivity = std::max(diffusivity, transport->max_diffusivity(w.primitive, false));
        }
      };
      sample(matrices.fluid_grid, 0, true);
      for (unsigned f = 0; f < 6; ++f) sample(matrices.integration_face_grids[f], nv + f * nf, true);
      sample(matrices.nodal_grid, 0, false);
    }
    if (cache_material) w.cached_state.assign(v.begin(), v.end());
    w.cached_diffusion = diffusion;
    w.material_ready = cache_material;
  });
  double bounds[] = {wave, diffusivity};
  parallel::maximum(bounds, 2);
  wave = bounds[0]; diffusivity = bounds[1];
  const double infinity = std::numeric_limits<double>::infinity();
  return {wave > 0 ? cfl / ((2 * degree() + 1) * wave) : infinity,
          diffusivity > 0 && scalar_diffusion_bound > 0
              ? safety / (3 * scalar_diffusion_bound * diffusivity) : infinity};
}
} // namespace reactive
