#pragma once
#include "ImplicitStage.h"
#include <limits>
#include <stdexcept>
#include <string>

namespace reactive
{
enum class TimeMethod
{
  lserk2,
  ssprk3,
  imex_cd,
  imex_c
};
inline TimeMethod parse_time_method(const std::string &s)
{
  if (s == "lserk2")
    return TimeMethod::lserk2;
  if (s == "ssprk3")
    return TimeMethod::ssprk3;
  if (s == "imex_cd")
    return TimeMethod::imex_cd;
  if (s == "imex_c")
    return TimeMethod::imex_c;
  throw std::runtime_error("Integrator must be lserk2, ssprk3, imex_cd or imex_c");
}
inline const char *time_method_name(TimeMethod m)
{
  switch (m)
  {
  case TimeMethod::lserk2:
    return "lserk2";
  case TimeMethod::ssprk3:
    return "ssprk3";
  case TimeMethod::imex_cd:
    return "imex_cd";
  case TimeMethod::imex_c:
    return "imex_c";
  }
  throw std::runtime_error("Invalid integrator");
}
struct TimeStepLimits
{
  double advection = std::numeric_limits<double>::infinity(), diffusion = advection,
         chemistry = advection, combined = advection;
};
struct StepStatistics
{
  ImplicitSolveStatistics implicit;
  unsigned stages = 0, rhs_evaluations = 0;
  double total_seconds = 0;
  TimeStepLimits limits;
  double wall_seconds = 0;
};
} // namespace reactive
