#pragma once
#include <stdexcept>
#include <string>
namespace reactive {
enum class TimeMethod { imex,lserk2,lserk3,lserk4 };
inline TimeMethod parse_time_method(const std::string &name) {
  if(name=="imex" || name=="imex_ark3") return TimeMethod::imex;
  if(name=="lserk2") return TimeMethod::lserk2;
  if(name=="lserk3") return TimeMethod::lserk3;
  if(name=="lserk4") return TimeMethod::lserk4;
  throw std::runtime_error("Unknown time integrator: "+name);
}
inline const char *time_method_name(TimeMethod method) {
  switch(method) {
    case TimeMethod::imex: return "imex";
    case TimeMethod::lserk2: return "lserk2";
    case TimeMethod::lserk3: return "lserk3";
    case TimeMethod::lserk4: return "lserk4";
  }
  throw std::runtime_error("Invalid time integrator");
}
}
