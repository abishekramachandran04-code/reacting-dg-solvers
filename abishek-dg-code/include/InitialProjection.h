#pragma once
#include <stdexcept>
#include <string>

namespace reactive
{
// Only the mapping of prescribed initial data; independent of evolution mass,
// flux reconstruction, chemistry projection and nodal species correction.
enum class InitialProjection { l2, nodal };

inline InitialProjection parse_initial_projection(const std::string &value)
{
  if(value=="l2") return InitialProjection::l2;
  if(value=="nodal") return InitialProjection::nodal;
  throw std::runtime_error("Unknown projection: "+value+" (use l2 or nodal)");
}

inline const char *initial_projection_name(InitialProjection method)
{ return method==InitialProjection::l2?"l2":"nodal"; }
} // namespace reactive
