#pragma once
#include "Physics.h"

namespace reactive
{
// Fixed far-field reference; incoming characteristic perturbations are zero.
class CharacteristicBoundary
{
public:
  CharacteristicBoundary(const Physics &physics, State left_reference,
                         State right_reference)
    : physics(physics), left_reference(std::move(left_reference)),
      right_reference(std::move(right_reference)) {}
  State ghost(unsigned int side, const State &interior, double time) const;
  const State &reference(unsigned int side) const
  { return side==0?left_reference:right_reference; }
private:
  const Physics &physics;
  State left_reference, right_reference;
};
} // namespace reactive
