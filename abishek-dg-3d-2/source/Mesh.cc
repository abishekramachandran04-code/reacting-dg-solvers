#include "Mesh.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>

namespace reactive
{
Mesh::Mesh(const MeshSettings &s) : config(s)
{
  unsigned long long n = 1;
  for (unsigned d = 0; d < 3; ++d)
  {
    if (!s.cells[d] || !(s.upper[d] > s.lower[d]) || !std::isfinite(s.lower[d]) ||
        !std::isfinite(s.upper[d]))
      throw std::runtime_error("Invalid Cartesian mesh bounds/counts");
    h[d] = (s.upper[d] - s.lower[d]) / s.cells[d];
    n *= s.cells[d];
    if (n > std::numeric_limits<int>::max())
      throw std::runtime_error("Mesh exceeds supported MPI index range");
  }
  total = static_cast<unsigned>(n);
  const unsigned ranks = parallel::size(), rank = parallel::rank();
  if (total < ranks)
    throw std::runtime_error("Use at least one cell per MPI rank");
  cuts.resize(ranks + 1);
  for (unsigned r = 0; r <= ranks; ++r)
    cuts[r] = total / ranks * r + std::min(r, total % ranks);
  first = cuts[rank];
  count = cuts[rank + 1] - first;
  std::vector<std::set<unsigned>> needed(ranks);
  for (unsigned g = first; g < first + count; ++g)
    for (unsigned f = 0; f < 6; ++f)
    {
      const auto nb = neighbor(g, f);
      if (nb >= 0 && owner(nb) != rank)
        needed[owner(nb)].insert(nb);
    }
  request_counts.resize(ranks);
  request_offsets.resize(ranks);
  offer_counts.resize(ranks);
  offer_offsets.resize(ranks);
  for (unsigned r = 0; r < ranks; ++r)
  {
    request_offsets[r] = requests.size();
    request_counts[r] = needed[r].size();
    requests.insert(requests.end(), needed[r].begin(), needed[r].end());
  }
  if (ranks > 1)
    MPI_Alltoall(request_counts.data(), 1, MPI_INT, offer_counts.data(), 1, MPI_INT,
                 MPI_COMM_WORLD);
  unsigned offered = 0;
  for (unsigned r = 0; r < ranks; ++r)
  {
    offer_offsets[r] = offered;
    offered += offer_counts[r];
  }
  offers.resize(offered);
  if (ranks > 1)
    MPI_Alltoallv(requests.data(), request_counts.data(), request_offsets.data(), MPI_UNSIGNED,
                  offers.data(), offer_counts.data(), offer_offsets.data(), MPI_UNSIGNED,
                  MPI_COMM_WORLD);
  for (unsigned i = 0; i < requests.size(); ++i)
    ghost_slot[requests[i]] = i;
  // A partition face has one conservative normal flux, owned by the cell
  // whose positive face it is. Exchange only those values after a residual.
  std::vector<std::set<std::uint64_t>> face_needed(ranks);
  for (unsigned g = first; g < first + count; ++g)
    for (unsigned d = 0; d < 3; ++d)
    {
      const auto left = neighbor(g, 2 * d);
      if (left >= 0 && owner(left) != rank)
        face_needed[owner(left)].insert(3 * static_cast<std::uint64_t>(left) + d);
    }
  face_request_counts.resize(ranks);
  face_request_offsets.resize(ranks);
  face_offer_counts.resize(ranks);
  face_offer_offsets.resize(ranks);
  for (unsigned r = 0; r < ranks; ++r)
  {
    face_request_offsets[r] = face_requests.size();
    face_request_counts[r] = face_needed[r].size();
    face_requests.insert(face_requests.end(), face_needed[r].begin(), face_needed[r].end());
  }
  if (ranks > 1)
    MPI_Alltoall(face_request_counts.data(), 1, MPI_INT, face_offer_counts.data(), 1, MPI_INT,
                 MPI_COMM_WORLD);
  offered = 0;
  for (unsigned r = 0; r < ranks; ++r)
  {
    face_offer_offsets[r] = offered;
    offered += face_offer_counts[r];
  }
  face_offers.resize(offered);
  if (ranks > 1)
    MPI_Alltoallv(face_requests.data(), face_request_counts.data(), face_request_offsets.data(),
                  MPI_UINT64_T, face_offers.data(), face_offer_counts.data(),
                  face_offer_offsets.data(), MPI_UINT64_T, MPI_COMM_WORLD);
  initialize_faces();
}
unsigned Mesh::owner(unsigned g) const
{
  if (g >= total)
    throw std::runtime_error("Invalid global cell index");
  return std::upper_bound(cuts.begin(), cuts.end(), g) - cuts.begin() - 1;
}
long long Mesh::neighbor(unsigned g, unsigned f) const
{
  std::array<unsigned, 3> c{{g % config.cells[0], (g / config.cells[0]) % config.cells[1],
                             g / (config.cells[0] * config.cells[1])}};
  const unsigned d = f / 2;
  const bool plus = f % 2;
  if ((!plus && c[d] == 0) || (plus && c[d] + 1 == config.cells[d]))
  {
    if (!config.periodic[d])
      return -1;
    c[d] = plus ? 0 : config.cells[d] - 1;
  }
  else if (plus)
    ++c[d];
  else
    --c[d];
  return c[0] + config.cells[0] * (c[1] + config.cells[1] * c[2]);
}
Point Mesh::lower(unsigned g) const
{
  const unsigned ix = g % config.cells[0], iy = (g / config.cells[0]) % config.cells[1],
                 iz = g / (config.cells[0] * config.cells[1]);
  return Point(config.lower[0] + ix * h[0], config.lower[1] + iy * h[1],
               config.lower[2] + iz * h[2]);
}
Point Mesh::point(unsigned g, const Point &u) const
{
  auto p = lower(g);
  for (unsigned d = 0; d < 3; ++d)
    p[d] += h[d] * u[d];
  return p;
}
void Mesh::exchange(const ParallelVector &v, unsigned stride) const
{
  parallel::collective(
      [&]
      {
        if (v.size() != static_cast<std::size_t>(count) * stride)
          throw std::runtime_error("Halo vector size mismatch");
        if (static_cast<unsigned long long>(std::max(offers.size(), requests.size())) * stride >
            std::numeric_limits<int>::max())
          throw std::runtime_error("MPI halo exceeds supported count");
      });
  if (parallel::size() == 1)
    return;
  send_buffer.resize(offers.size() * stride);
  receive_buffer.resize(requests.size() * stride);
  for (unsigned i = 0; i < offers.size(); ++i)
    std::copy_n(v.begin() + (offers[i] - first) * stride, stride, send_buffer.begin() + i * stride);
  auto sc = offer_counts, so = offer_offsets, rc = request_counts, ro = request_offsets;
  for (unsigned r = 0; r < sc.size(); ++r)
  {
    sc[r] *= stride;
    so[r] *= stride;
    rc[r] *= stride;
    ro[r] *= stride;
  }
  MPI_Alltoallv(send_buffer.data(), sc.data(), so.data(), MPI_DOUBLE, receive_buffer.data(),
                rc.data(), ro.data(), MPI_DOUBLE, MPI_COMM_WORLD);
}
const double *Mesh::coefficients(const ParallelVector &v, unsigned g, unsigned stride) const
{
  if (g >= first && g < first + count)
    return v.begin() + (g - first) * stride;
  return receive_buffer.data() + ghost_slot.at(g) * stride;
}
Mesh::FaceValues Mesh::synchronize_normal_fluxes(const FaceValues &values, unsigned nc,
                                                 unsigned nq) const
{
  FaceValues corrections;
  if (parallel::size() == 1)
    return corrections;
  const std::size_t stride = static_cast<std::size_t>(nc) * nq;
  State send, receive;
  parallel::collective(
      [&]
      {
        if (!nc || !nq ||
            std::max(face_offers.size(), face_requests.size()) * stride >
                std::numeric_limits<int>::max())
          throw std::runtime_error("Partition flux exchange exceeds supported MPI count");
        send.resize(face_offers.size() * stride);
        receive.resize(face_requests.size() * stride);
        for (unsigned i = 0; i < face_offers.size(); ++i)
        {
          const auto id = face_offers[i];
          const auto &f = values.at({static_cast<unsigned>(id / 3), static_cast<unsigned>(id % 3)});
          if (f.size() != nq)
            throw std::runtime_error("Missing partition normal-flux quadrature");
          for (unsigned q = 0; q < nq; ++q)
          {
            if (f[q].size() != nc)
              throw std::runtime_error("Missing partition normal-flux components");
            std::copy(f[q].begin(), f[q].end(), send.begin() + i * stride + q * nc);
          }
        }
      });
  auto sc = face_offer_counts, so = face_offer_offsets, rc = face_request_counts,
       ro = face_request_offsets;
  for (unsigned r = 0; r < sc.size(); ++r)
  {
    sc[r] *= stride;
    so[r] *= stride;
    rc[r] *= stride;
    ro[r] *= stride;
  }
  MPI_Alltoallv(send.data(), sc.data(), so.data(), MPI_DOUBLE, receive.data(), rc.data(), ro.data(),
                MPI_DOUBLE, MPI_COMM_WORLD);
  parallel::collective(
      [&]
      {
        for (unsigned i = 0; i < face_requests.size(); ++i)
        {
          const auto id = face_requests[i];
          const FaceKey key{static_cast<unsigned>(id / 3), static_cast<unsigned>(id % 3)};
          const auto &old = values.at(key);
          auto &delta = corrections[key];
          delta.assign(nq, State(nc));
          for (unsigned q = 0; q < nq; ++q)
            for (unsigned k = 0; k < nc; ++k)
              delta[q][k] = receive[i * stride + q * nc + k] - old[q][k];
        }
      });
  return corrections;
}
} // namespace reactive
