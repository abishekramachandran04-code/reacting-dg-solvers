#pragma once
#include "Types.h"
#include "ParallelVector.h"
#include <map>
#include <cstdint>
#include <vector>
#include <limits>

namespace reactive
{
struct MeshSettings
{
  std::array<unsigned, 3> cells{{2, 2, 2}};
  Point lower{0, 0, 0}, upper{1, 1, 1};
  std::array<bool, 3> periodic{{true, true, true}};
};
// Affine, axis-aligned hexahedra. Only owned coefficients and face-neighbor
// polynomials are stored on a rank; topology is analytic, with no global FE vector.
class Mesh
{
public:
  static constexpr unsigned invalid = std::numeric_limits<unsigned>::max();
  struct Face
  {
    unsigned left_global, right_global, left_local, right_local, face, exchange_slot;
    int peer;
  };
  using FaceKey = std::pair<unsigned, unsigned>; // positive-face cell ID, axis
  using FaceValues = std::map<FaceKey, std::vector<State>>;
  explicit Mesh(const MeshSettings &);
  unsigned local_cells() const { return count; }
  unsigned global_cells() const { return total; }
  unsigned first_cell() const { return first; }
  unsigned owner(unsigned global) const;
  long long neighbor(unsigned global, unsigned face) const;
  Point lower(unsigned global) const;
  Point point(unsigned global, const Point &unit) const;
  const Velocity &spacing() const { return h; }
  double volume() const { return h[0] * h[1] * h[2]; }
  double face_area(unsigned f) const { return volume() / h[f / 2]; }
  const MeshSettings &settings() const { return config; }
  const std::vector<Face> &faces() const { return face_list; }
  unsigned n_partition_faces() const { return partition_faces; }
  void start_face_exchange(const State &, unsigned stride, bool owners_only = false) const;
  void finish_face_exchange(State &, bool owners_only = false) const;
  void exchange(const ParallelVector &, unsigned stride) const;
  const double *coefficients(const ParallelVector &, unsigned global, unsigned stride) const;
  // Return owner flux minus locally evaluated flux on received partition faces.
  FaceValues synchronize_normal_fluxes(const FaceValues &, unsigned components,
                                       unsigned points) const;

private:
  MeshSettings config;
  Velocity h{};
  unsigned total = 0, first = 0, count = 0;
  std::vector<unsigned> cuts;
  std::vector<int> request_counts, request_offsets, offer_counts, offer_offsets;
  std::vector<unsigned> requests, offers;
  std::vector<int> face_request_counts, face_request_offsets, face_offer_counts, face_offer_offsets;
  std::vector<std::uint64_t> face_requests, face_offers;
  std::map<unsigned, unsigned> ghost_slot;
  mutable State send_buffer, receive_buffer;
  std::vector<Face> face_list;
  unsigned partition_faces = 0;
  struct FacePlan
  {
    std::vector<int> peers, send_counts, receive_counts;
    std::vector<unsigned> send_slots, receive_slots, send_offsets, receive_offsets;
  };
  struct FaceBuffer
  {
    State send, receive;
    std::vector<MPI_Request> requests;
    unsigned stride = 0;
    bool active = false;
  };
  std::array<FacePlan, 2> face_plans;
  mutable std::array<FaceBuffer, 2> face_buffers;
  void initialize_faces();
};
} // namespace reactive
