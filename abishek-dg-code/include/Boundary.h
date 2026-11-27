#pragma once
#include "Physics.h"
#include <array>

namespace reactive
{
enum class BoundaryMode { characteristic, extrapolate, pressure_outlet, prescribed };
// Fixed far-field reference; incoming characteristic perturbations are zero.
class CharacteristicBoundary
{
public:
  CharacteristicBoundary(const Physics &physics, State left_reference,
                         State right_reference,
                         BoundaryMode mode=BoundaryMode::characteristic)
    : physics(physics), left_reference(std::move(left_reference)),
      right_reference(std::move(right_reference)),modes{{mode,mode}} {}
  CharacteristicBoundary(const Physics &physics, State left_reference,
                         State right_reference, BoundaryMode left_mode,
                         BoundaryMode right_mode)
    : physics(physics), left_reference(std::move(left_reference)),
      right_reference(std::move(right_reference)),modes{{left_mode,right_mode}} {}
  State ghost(unsigned int side, const State &interior, double time) const;
  const State &reference(unsigned int side) const
  { return side==0?left_reference:right_reference; }
private:
  const Physics &physics;
  State left_reference, right_reference;
  std::array<BoundaryMode,2> modes;
};
} // namespace reactive
