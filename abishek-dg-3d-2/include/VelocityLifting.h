#pragma once
#include "DGOperator.h"

namespace reactive
{
// Central-trace weak velocity-gradient correction on a periodic Cartesian mesh.
// Layout: [owned cell][3*derivative_direction + velocity_component][basis].
// Uses the stored full-mass face lifts. No BR2 penalty multiplier is applied to
// this volume-gradient reconstruction; it is a diagnostic, not a residual.
State periodic_velocity_gradient_lifting(const DGOperator &, const DGOperator::Vector &);
} // namespace reactive
