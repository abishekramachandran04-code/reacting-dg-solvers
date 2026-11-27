#include "Mesh.h"
#include <algorithm>
#include <limits>
#include <map>
#include <stdexcept>

namespace reactive
{
void Mesh::initialize_faces()
{
  std::map<std::uint64_t, unsigned> internal;
  const auto local = [&](unsigned g)
  { return g >= first && g < first + count ? g - first : invalid; };
  for (unsigned c = 0; c < count; ++c)
    for (unsigned f = 0; f < 6; ++f)
    {
      const unsigned g = first + c, d = f / 2;
      const auto other = neighbor(g, f);
      if (other < 0)
      {
        face_list.push_back({g, invalid, c, invalid, f, invalid, -1});
        continue;
      }
      const unsigned left = f % 2 ? g : static_cast<unsigned>(other);
      const unsigned right = f % 2 ? static_cast<unsigned>(other) : g;
      const std::uint64_t key = 3 * static_cast<std::uint64_t>(left) + d;
      if (internal.count(key))
        continue;
      internal[key] = face_list.size();
      const unsigned l = local(left), r = local(right);
      const int peer = l == invalid   ? static_cast<int>(owner(left))
                       : r == invalid ? static_cast<int>(owner(right))
                                      : -1;
      face_list.push_back({left, right, l, r, 2 * d + 1, invalid, peer});
    }
  std::map<int, std::vector<std::pair<std::uint64_t, unsigned>>> groups;
  for (unsigned i = 0; i < face_list.size(); ++i)
    if (face_list[i].peer >= 0)
    {
      auto &f = face_list[i];
      f.exchange_slot = partition_faces++;
      groups[f.peer].push_back({3 * static_cast<std::uint64_t>(f.left_global) + f.face / 2, i});
    }
  for (auto &group : groups)
  {
    std::sort(group.second.begin(), group.second.end());
    for (unsigned mode = 0; mode < 2; ++mode)
    {
      auto &plan = face_plans[mode];
      plan.peers.push_back(group.first);
      plan.send_offsets.push_back(plan.send_slots.size());
      plan.receive_offsets.push_back(plan.receive_slots.size());
      const auto ns = plan.send_slots.size(), nr = plan.receive_slots.size();
      for (const auto &entry : group.second)
      {
        const auto &f = face_list[entry.second];
        if (mode == 0 || f.left_local != invalid)
          plan.send_slots.push_back(f.exchange_slot);
        if (mode == 0 || f.left_local == invalid)
          plan.receive_slots.push_back(f.exchange_slot);
      }
      plan.send_counts.push_back(plan.send_slots.size() - ns);
      plan.receive_counts.push_back(plan.receive_slots.size() - nr);
    }
  }
  for (unsigned mode = 0; mode < 2; ++mode)
    face_buffers[mode].requests.resize(2 * face_plans[mode].peers.size(), MPI_REQUEST_NULL);
}

void Mesh::start_face_exchange(const State &outgoing, unsigned stride, bool owners_only) const
{
  const unsigned mode = owners_only ? 1 : 0;
  const auto &plan = face_plans[mode];
  auto &buffer = face_buffers[mode];
  parallel::collective(
      [&]
      {
        if (buffer.active || !stride ||
            outgoing.size() < static_cast<std::size_t>(partition_faces) * stride)
          throw std::runtime_error("Invalid face-exchange workspace");
        if (std::max(plan.send_slots.size(), plan.receive_slots.size()) *
                static_cast<unsigned long long>(stride) >
            std::numeric_limits<int>::max())
          throw std::runtime_error("Face exchange exceeds MPI count range");
        buffer.send.resize(plan.send_slots.size() * stride);
        buffer.receive.resize(plan.receive_slots.size() * stride);
        for (unsigned i = 0; i < plan.send_slots.size(); ++i)
          std::copy_n(outgoing.data() + static_cast<std::size_t>(plan.send_slots[i]) * stride,
                      stride, buffer.send.data() + static_cast<std::size_t>(i) * stride);
        std::fill(buffer.requests.begin(), buffer.requests.end(), MPI_REQUEST_NULL);
      });
  buffer.stride = stride;
  buffer.active = true;
  const int tag = 4130 + mode;
  for (unsigned i = 0; i < plan.peers.size(); ++i)
    if (plan.receive_counts[i])
      MPI_Irecv(buffer.receive.data() + static_cast<std::size_t>(plan.receive_offsets[i]) * stride,
                plan.receive_counts[i] * stride, MPI_DOUBLE, plan.peers[i], tag, MPI_COMM_WORLD,
                &buffer.requests[2 * i]);
  for (unsigned i = 0; i < plan.peers.size(); ++i)
    if (plan.send_counts[i])
      MPI_Isend(buffer.send.data() + static_cast<std::size_t>(plan.send_offsets[i]) * stride,
                plan.send_counts[i] * stride, MPI_DOUBLE, plan.peers[i], tag, MPI_COMM_WORLD,
                &buffer.requests[2 * i + 1]);
}

void Mesh::finish_face_exchange(State &incoming, bool owners_only) const
{
  const unsigned mode = owners_only ? 1 : 0;
  const auto &plan = face_plans[mode];
  auto &buffer = face_buffers[mode];
  if (!buffer.active)
    throw std::runtime_error("No face exchange is active");
  if (!buffer.requests.empty())
    MPI_Waitall(buffer.requests.size(), buffer.requests.data(), MPI_STATUSES_IGNORE);
  buffer.active = false;
  if (incoming.size() < static_cast<std::size_t>(partition_faces) * buffer.stride)
    throw std::runtime_error("Face receive workspace is too small");
  for (unsigned i = 0; i < plan.receive_slots.size(); ++i)
    std::copy_n(buffer.receive.data() + static_cast<std::size_t>(i) * buffer.stride, buffer.stride,
                incoming.data() + static_cast<std::size_t>(plan.receive_slots[i]) * buffer.stride);
}
} // namespace reactive
