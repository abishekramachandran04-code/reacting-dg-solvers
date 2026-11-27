#include "DGOperator.h"
#include <algorithm>
#include <cmath>
#include <exception>
#include <stdexcept>

namespace reactive
{
struct FluidWorkspace
{
  unsigned nc, ns, nz, nb, nq, coefficient_offset, prefix;
  State nodes, normal_G, cell_F, cell_G, gradient_Z, gradient_U, derivative_flux;
  State trace_out, trace_in, flux_out, flux_in, face_flux, jump, adjoint, star, boundary_record;
  State species_work, zero_flux;
  State chemistry_source, chemistry_value, reaction_rates;
  positivity::Polynomial positivity_nodes;
  Primitive primitive, star_check;
  std::vector<std::vector<unsigned>> reuse_candidates;
  explicit FluidWorkspace(const DGOperator &op)
      : nc(op.n_components()), ns(nc - 4), nz(ns + 3), nb(op.basis_size()),
        nq(op.element().faces[0].size()), coefficient_offset(nc + 3),
        prefix(coefficient_offset + (op.has_diffusion() ? TransportView::size(ns) : 0))
  {
    const std::size_t cells = op.n_cells(), parts = op.grid().n_partition_faces();
    nodes.resize(cells * nb * prefix);
    if (op.has_diffusion())
      normal_G.resize(cells * 6 * nq * nc);
    cell_F.resize(3 * nb * nc);
    cell_G.resize(3 * nb * nc);
    gradient_Z.resize(nb * 3 * nz);
    gradient_U.resize(3 * nc);
    derivative_flux.resize(nc);
    trace_out.resize(parts * nq * (prefix + nc));
    trace_in.resize(trace_out.size());
    flux_out.resize(parts * nq * 2 * nc);
    flux_in.resize(flux_out.size());
    face_flux.resize(2 * nc);
    jump.resize(nz);
    adjoint.resize(3 * nc);
    star.resize(nc);
    boundary_record.resize(prefix + nc);
    species_work.resize(ns);
    zero_flux.resize(nc);
    primitive.Y.resize(ns);
    star_check.Y.resize(ns);
    chemistry_source.resize(op.element().chemistry.size() * nc);
    chemistry_value.resize(nc);
    reaction_rates.resize(ns);
    positivity_nodes.assign(nb, State(nc));
    reuse_candidates.resize(nb);
    const auto &support = op.element().support_points();
    // Exact reuse at known tensor-line indices, without floating-point keys.
    // In particular, identical states on an extruded line share the same EOS
    // inversion, preserving cancellation before division by a thin width.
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
  double *node(unsigned cell, unsigned a)
  {
    return nodes.data() + (static_cast<std::size_t>(cell) * nb + a) * prefix;
  }
  double *normal(unsigned cell, unsigned f, unsigned q)
  {
    return normal_G.data() + ((static_cast<std::size_t>(cell) * 6 + f) * nq + q) * nc;
  }
  TransportView properties(double *record) const { return {ns, record + coefficient_offset}; }
};

// Correction/source projection do not need the owned-cell nodal transport cache.
// Keep their scratch separate so overintegration allocates only the data it uses.
struct CorrectionWorkspace
{
  positivity::Polynomial positivity_nodes;
  positivity::ThermalBounds thermal_bounds;
  Primitive primitive;
  State chemistry_source, chemistry_value, chemistry_state, reaction_rates;
  State coefficients, check_values, check_scratch;
  explicit CorrectionWorkspace(const DGOperator &op)
      : positivity_nodes(op.basis_size(), State(op.n_components())),
        thermal_bounds(op.gas()),
        chemistry_source(op.element().chemistry.size() * op.n_components()),
        chemistry_value(op.n_components()), chemistry_state(op.n_components()),
        reaction_rates(op.n_components() - 4), coefficients(op.basis_size() * op.n_components())
  {}
};

namespace
{
double advective_component(const double *U, double pressure, unsigned direction, unsigned component)
{
  const double velocity = U[1 + direction] / U[0];
  if (component == 4)
    return (U[4] + pressure) * velocity;
  return U[component] * velocity + (component == 1 + direction ? pressure : 0.);
}
} // namespace

void DGOperator::apply_transport(const Vector &v, Vector &result, bool advection, bool diffusion,
                                 bool probe, double time) const
{
  if (matrices.fluid_gauss_points)
  {
    apply_overintegrated_transport(v, result, advection, diffusion, probe, time);
    return;
  }
  result.reinit(n_dofs());
  if (!advection && !diffusion)
    return;
  parallel::collective(
      [&]
      {
        if (v.size() != n_dofs())
          throw std::runtime_error("Transport vector size mismatch");
        if (!fluid_workspace)
          fluid_workspace = std::make_shared<FluidWorkspace>(*this);
      });
  auto &w = *fluid_workspace;
  const auto &h = mesh.spacing();
  const unsigned nz = w.nz, nq = w.nq;
  const unsigned trace_size = diffusion ? w.prefix + nc : nc + 2;
  const unsigned flux_size = nc * (unsigned(advection) + unsigned(diffusion));
  const unsigned diff_offset = advection ? nc : 0;
  const auto node_on_face = [&](unsigned f, unsigned q)
  {
    const unsigned a = matrices.faces[f][q].node;
    return a == dealii::numbers::invalid_unsigned_int ? 0u : a;
  };

  parallel::collective(
      [&]
      {
        for (unsigned c = 0; c < n_cells(); ++c)
        {
          const double *coeff = v.begin() + static_cast<std::size_t>(c) * nc * nb;
          for (unsigned a = 0; a < nb; ++a)
          {
            double *record = w.node(c, a);
            for (unsigned k = 0; k < nc; ++k)
              record[k] = coeff[k * nb + a];
            bool reused = false;
            for (unsigned b : w.reuse_candidates[a])
            {
              double *other = w.node(c, b);
              if (std::equal(record, record + nc, other))
              {
                std::copy_n(other + nc, w.prefix - nc, record + nc);
                reused = true;
                break;
              }
            }
            if (!reused)
            {
              physics.primitive_into(record, nc, w.primitive, probe ? 1e-4 : 1e-12, probe);
              record[nc] = w.primitive.p;
              record[nc + 1] = w.primitive.c;
              record[nc + 2] = w.primitive.cv;
              if (diffusion)
                transport->prepare_into(w.primitive, w.properties(record), false, probe);
            }
          }
          if (diffusion)
          {
            for (unsigned a = 0; a < nb; ++a)
            {
              double *gz = w.gradient_Z.data() + a * 3 * nz;
              if (gradient_method == ViscousGradient::conservative_chain_rule)
              {
                std::fill(w.gradient_U.begin(), w.gradient_U.end(), 0.);
                for (unsigned d = 0; d < 3; ++d)
                  for (const auto &entry : matrices.derivative_rows[d][a])
                    for (unsigned k = 0; k < nc; ++k)
                      w.gradient_U[d * nc + k] +=
                          (coeff[k * nb + entry.first] -
                           coeff[k * nb + matrices.directional_anchor[d][entry.first]]) *
                          entry.second / h[d];
                double *record = w.node(c, a);
                transport->map_gradient(record, record[nc + 2], w.properties(record),
                                        w.gradient_U.data(), gz, w.species_work);
              }
              else
              {
                std::fill_n(gz, 3 * nz, 0.);
                for (unsigned d = 0; d < 3; ++d)
                  for (const auto &entry : matrices.derivative_rows[d][a])
                  {
                    const auto left = w.properties(w.node(c, entry.first));
                    const auto anchor =
                        w.properties(w.node(c, matrices.directional_anchor[d][entry.first]));
                    for (unsigned k = 0; k < nz; ++k)
                      gz[d * nz + k] += (left.Z()[k] - anchor.Z()[k]) * entry.second / h[d];
                  }
              }
              for (unsigned k = 0; k < 3 * nz; ++k)
                if (!std::isfinite(gz[k]))
                  throw std::runtime_error("Nonfinite viscous gradient");
              std::array<double *, 3> G;
              for (unsigned d = 0; d < 3; ++d)
                G[d] = w.cell_G.data() + (d * nb + a) * nc;
              transport->fluxes_into(w.properties(w.node(c, a)), gz, G);
            }
            for (unsigned f = 0; f < 6; ++f)
              for (unsigned q = 0; q < nq; ++q)
                std::copy_n(w.cell_G.data() + ((f / 2) * nb + node_on_face(f, q)) * nc, nc,
                            w.normal(c, f, q));
          }
          if (advection)
            for (unsigned a = 0; a < nb; ++a)
            {
              const double *record = w.node(c, a);
              for (unsigned d = 0; d < 3; ++d)
                for (unsigned k = 0; k < nc; ++k)
                  w.cell_F[(d * nb + a) * nc + k] = advective_component(record, record[nc], d, k);
            }
          // Directional contractions with stored tensor derivative rows. The
          // component loop accesses contiguous cell flux data and reuses gradients.
          for (unsigned row = 0; row < nb; ++row)
            for (unsigned d = 0; d < 3; ++d)
            {
              std::fill(w.derivative_flux.begin(), w.derivative_flux.end(), 0.);
              for (const auto &entry : matrices.derivative_rows[d][row])
              {
                const unsigned a = entry.first, anchor = matrices.directional_anchor[d][a];
                for (unsigned k = 0; k < nc; ++k)
                {
                  double value = 0;
                  if (diffusion)
                    value += w.cell_G[(d * nb + a) * nc + k] - w.cell_G[(d * nb + anchor) * nc + k];
                  if (advection)
                    value -= w.cell_F[(d * nb + a) * nc + k] - w.cell_F[(d * nb + anchor) * nc + k];
                  w.derivative_flux[k] += value * entry.second;
                }
              }
              for (unsigned k = 0; k < nc; ++k)
                result[index(c, k, row)] += w.derivative_flux[k] / h[d];
            }
        }
        for (const auto &face : mesh.faces())
          if (face.peer >= 0)
          {
            const bool left = face.left_local != Mesh::invalid;
            const unsigned c = left ? face.left_local : face.right_local,
                           f = left ? face.face : face.face ^ 1;
            for (unsigned q = 0; q < nq; ++q)
            {
              double *out = w.trace_out.data() +
                            (static_cast<std::size_t>(face.exchange_slot) * nq + q) * trace_size;
              const double *record = w.node(c, node_on_face(f, q));
              std::copy_n(record, diffusion ? w.prefix : nc + 2, out);
              if (diffusion)
                std::copy_n(w.normal(c, f, q), nc, out + w.prefix);
            }
          }
      });

  struct Endpoint
  {
    double *record;
    const double *normal;
  };
  const auto endpoint = [&](const Mesh::Face &face, bool left, unsigned q) -> Endpoint
  {
    const unsigned c = left ? face.left_local : face.right_local;
    if (c != Mesh::invalid)
    {
      const unsigned f = left ? face.face : face.face ^ 1;
      return {w.node(c, node_on_face(f, q)), diffusion ? w.normal(c, f, q) : nullptr};
    }
    double *record =
        w.trace_in.data() + (static_cast<std::size_t>(face.exchange_slot) * nq + q) * trace_size;
    return {record, diffusion ? record + w.prefix : nullptr};
  };
  const auto apply_normal = [&](const Mesh::Face &face, unsigned q, const double *flux)
  {
    const bool internal = face.right_global != Mesh::invalid;
    for (unsigned side = 0; side < (internal ? 2u : 1u); ++side)
    {
      const unsigned c = side == 0 ? face.left_local : face.right_local;
      if (c == Mesh::invalid)
        continue;
      const unsigned f = side == 0 ? face.face : face.face ^ 1, d = f / 2;
      const double orientation = internal ? (side == 0 ? 1. : -1.) : 1.;
      const double normal = f % 2 ? 1. : -1.;
      const auto local = endpoint(face, side == 0, q);
      for (unsigned k = 0; k < nc; ++k)
      {
        double correction = 0;
        if (advection)
          correction += normal * advective_component(local.record, local.record[nc], d, k) -
                        orientation * flux[k];
        if (diffusion)
          correction += orientation * flux[diff_offset + k] - normal * local.normal[k];
        for (const auto &entry : matrices.lift_columns[f][q])
          result[index(c, k, entry.first)] += entry.second / h[d] * correction;
      }
    }
  };
  const auto process_face = [&](const Mesh::Face &face, unsigned q, double *flux, bool compute_flux)
  {
    const bool internal = face.right_global != Mesh::invalid;
    const unsigned f = face.face, d = f / 2;
    const double normal = f % 2 ? 1. : -1.;
    const auto L = endpoint(face, true, q);
    Endpoint R = internal ? endpoint(face, false, q) : L;
    if (advection && compute_flux)
    {
      if (!internal)
      {
        const auto mode = boundary.faces[f].fluid;
        if (mode == BoundaryType::slip_wall)
        {
          std::copy_n(L.record, nc + 2, w.boundary_record.data());
          w.boundary_record[1 + d] *= -1;
          R = {w.boundary_record.data(), nullptr};
        }
        else if (mode != BoundaryType::extrapolate)
        {
          w.star.assign(L.record, L.record + nc);
          const auto ghost = boundary.ghost(
              w.star, f, mesh.point(face.left_global, matrices.faces[f][q].point), time);
          std::copy(ghost.begin(), ghost.end(), w.boundary_record.begin());
          physics.primitive_into(w.boundary_record.data(), nc, w.primitive);
          w.boundary_record[nc] = w.primitive.p;
          w.boundary_record[nc + 1] = w.primitive.c;
          R = {w.boundary_record.data(), nullptr};
        }
      }
      physics.numerical_flux_into(L.record, R.record, L.record[nc], L.record[nc + 1], R.record[nc],
                                  R.record[nc + 1], Boundary::normal(f), this->flux, flux, w.star,
                                  w.star_check);
    }
    if (!diffusion)
      return;
    const auto mode = boundary.faces[f].viscous;
    if (!internal && mode == TransportBoundary::prescribed)
    {
      const auto prescribed =
          boundary.reference(f, mesh.point(face.left_global, matrices.faces[f][q].point), time);
      std::copy(prescribed.begin(), prescribed.end(), w.boundary_record.begin());
      physics.primitive_into(w.boundary_record.data(), nc, w.primitive);
      w.boundary_record[nc] = w.primitive.p;
      w.boundary_record[nc + 1] = w.primitive.c;
      w.boundary_record[nc + 2] = w.primitive.cv;
      transport->prepare_into(w.primitive, w.properties(w.boundary_record.data()));
      R = {w.boundary_record.data(), w.zero_flux.data()};
    }
    const bool consistent = internal || mode == TransportBoundary::prescribed;
    const auto left = w.properties(L.record), right = w.properties(R.record);
    if (consistent)
      for (unsigned k = 0; k < nz; ++k)
        w.jump[k] = left.Z()[k] - right.Z()[k];
    if (compute_flux)
    {
      double *diff = flux + diff_offset;
      std::fill_n(diff, nc, 0.);
      if (internal)
      {
        for (unsigned k = 0; k < nc; ++k)
          diff[k] = .5 * (L.normal[k] + R.normal[k]);
      }
      else if (mode != TransportBoundary::zero_flux)
        for (unsigned k = 0; k < nc; ++k)
          diff[k] = normal * L.normal[k];
      if (consistent)
      {
        const double penalty = -eta * double(degree() + 1) * (degree() + 1) / h[d];
        transport->add_tensor_product(left, d, d, w.jump.data(), penalty * (internal ? .25 : 1.),
                                      diff);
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
        const unsigned local_face = side == 0 ? f : f ^ 1;
        const auto point = side == 0 ? left : right;
        for (unsigned j = 0; j < 3; ++j)
        {
          double *adj = w.adjoint.data() + j * nc;
          std::fill_n(adj, nc, 0.);
          transport->add_tensor_product(point, j, d, w.jump.data(), internal ? .5 : normal, adj);
          for (unsigned k = 0; k < nc; ++k)
            for (const auto &entry : matrices.adjoint_columns[local_face][j][q])
              result[index(c, k, entry.first)] += entry.second / (h[d] * h[j]) * adj[k];
        }
      }
  };

  // Both communication phases use reusable neighbor buffers. Finish posted
  // requests before propagating a local error, so rejected stages cannot hang.
  mesh.start_face_exchange(w.trace_out, nq * trace_size);
  std::exception_ptr failure;
  try
  {
    for (const auto &face : mesh.faces())
      if (face.peer < 0)
        for (unsigned q = 0; q < nq; ++q)
        {
          process_face(face, q, w.face_flux.data(), true);
          apply_normal(face, q, w.face_flux.data());
        }
  }
  catch (...)
  {
    failure = std::current_exception();
  }
  mesh.finish_face_exchange(w.trace_in);
  parallel::collective(
      [&]
      {
        if (failure)
          std::rethrow_exception(failure);
      });
  parallel::collective(
      [&]
      {
        for (const auto &face : mesh.faces())
          if (face.peer >= 0)
            for (unsigned q = 0; q < nq; ++q)
            {
              double *out = w.flux_out.data() +
                            (static_cast<std::size_t>(face.exchange_slot) * nq + q) * flux_size;
              process_face(face, q, out, face.left_local != Mesh::invalid);
            }
      });
  mesh.start_face_exchange(w.flux_out, nq * flux_size, true);
  failure = nullptr;
  try
  {
    for (const auto &face : mesh.faces())
      if (face.peer >= 0 && face.left_local != Mesh::invalid)
        for (unsigned q = 0; q < nq; ++q)
          apply_normal(face, q,
                       w.flux_out.data() +
                           (static_cast<std::size_t>(face.exchange_slot) * nq + q) * flux_size);
  }
  catch (...)
  {
    failure = std::current_exception();
  }
  mesh.finish_face_exchange(w.flux_in, true);
  parallel::collective(
      [&]
      {
        if (failure)
          std::rethrow_exception(failure);
        for (const auto &face : mesh.faces())
          if (face.peer >= 0 && face.left_local == Mesh::invalid)
            for (unsigned q = 0; q < nq; ++q)
              apply_normal(face, q,
                           w.flux_in.data() +
                               (static_cast<std::size_t>(face.exchange_slot) * nq + q) * flux_size);
      });
}
void DGOperator::enforce_positivity(Vector &v, const CorrectionContext *context) const
{
  positivity_stats = {};
  parallel::collective(
      [&]
      {
        if (!correction_workspace)
          correction_workspace = std::make_shared<CorrectionWorkspace>(*this);
        auto &w = *correction_workspace;
        auto &nodes = w.positivity_nodes;
        for (unsigned c = 0; c < n_cells(); ++c)
        {
          for (unsigned a = 0; a < nb; ++a)
            for (unsigned k = 0; k < nc; ++k)
              nodes[a][k] = v[index(c, k, a)];
          try
          {
          const auto repair = correction==positivity::Method::aswin?positivity::repair:positivity::repair_ching;
          const auto stats = repair(
              nodes, physics, matrices.mean_weights, matrices.checks,
              [&](const positivity::Polynomial &n) { return matrices.extrema_checks(n); },
              degree() <= 1, &w.primitive,
              [&](const positivity::Polynomial &n, State &values)
              {
                for (unsigned a = 0; a < nb; ++a)
                  for (unsigned k = 0; k < nc; ++k)
                    w.coefficients[k * nb + a] = n[a][k];
                matrices.sample_checks(w.coefficients.data(), nc, values, w.check_scratch);
              }, &w.check_values, &w.thermal_bounds);
          positivity_stats.add(stats);
          positivity_totals.add(stats);
          for (unsigned a = 0; a < nb; ++a)
            for (unsigned k = correction==positivity::Method::aswin?5:0; k < nc; ++k)
              v[index(c, k, a)] = nodes[a][k];
          }
          catch (const std::exception &error)
          {
            std::string message="cell "+std::to_string(first_global_cell()+c)+": "+error.what();
            if (context) message=std::string(context->stage)+": "+message;
            try {write_correction_failure(v,nodes,c,context,error.what());}
            catch (const std::exception &io) {message+="; diagnostic write failed: "+std::string(io.what());}
            throw std::runtime_error(message);
          }
        }
      });
}

void DGOperator::apply_chemistry(const Vector &v, Vector &result, bool probe) const
{
  result.reinit(n_dofs());
  if (!physics.has_chemistry())
    return;
  parallel::collective(
      [&]
      {
        if (!correction_workspace)
          correction_workspace = std::make_shared<CorrectionWorkspace>(*this);
        auto &w = *correction_workspace;
        for (unsigned c = 0; c < n_cells(); ++c)
        {
          for (unsigned q = 0; q < matrices.chemistry.size(); ++q)
          {
            evaluate(v, c, matrices.chemistry[q], w.chemistry_state);
            physics.chemistry_into(w.chemistry_state, w.chemistry_value, w.primitive, w.reaction_rates, probe);
            std::copy(w.chemistry_value.begin(), w.chemistry_value.end(),
                      w.chemistry_source.begin() + q * nc);
          }
          for (unsigned k = 5; k < nc; ++k)
            for (unsigned a = 0; a < nb; ++a)
            {
              double value = 0;
              for (unsigned q = 0; q < matrices.chemistry.size(); ++q)
                value += matrices.chemistry_projection(a, q) * w.chemistry_source[q * nc + k];
              result[index(c, k, a)] = value;
            }
        }
      });
}

std::pair<double, double> DGOperator::explicit_transport_timesteps(const Vector &v, double cfl,
                                                                   double safety,
                                                                   bool include_diffusion) const
{
  if (matrices.fluid_gauss_points)
    return overintegrated_transport_timesteps(v, cfl, safety, include_diffusion);
  if (!(cfl > 0 && std::isfinite(cfl)) || !(safety > 0 && safety <= 1))
    throw std::runtime_error("Invalid transport timestep safety factor");
  double wave = 0, diffusivity = 0;
  parallel::collective(
      [&]
      {
        if (!fluid_workspace)
          fluid_workspace = std::make_shared<FluidWorkspace>(*this);
        auto &w = *fluid_workspace;
        for (unsigned c = 0; c < n_cells(); ++c)
          for (unsigned a = 0; a < nb; ++a)
          {
            for (unsigned k = 0; k < nc; ++k)
              w.star[k] = v[index(c, k, a)];
            physics.primitive_into(w.star.data(), nc, w.primitive);
            double rate = 0;
            for (unsigned d = 0; d < 3; ++d)
              rate += (std::abs(w.primitive.velocity[d]) + w.primitive.c) / mesh.spacing()[d];
            wave = std::max(wave, rate);
            if (include_diffusion && has_diffusion())
              diffusivity = std::max(diffusivity, transport->max_diffusivity(w.primitive, false));
          }
      });
  wave = parallel::maximum(wave);
  diffusivity = parallel::maximum(diffusivity);
  const double infinity = std::numeric_limits<double>::infinity();
  return {wave > 0 ? cfl / ((2 * degree() + 1) * wave) : infinity,
          diffusivity > 0 && scalar_diffusion_bound > 0
              ? safety / (3 * scalar_diffusion_bound * diffusivity)
              : infinity};
}
} // namespace reactive
