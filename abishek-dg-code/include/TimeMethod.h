#pragma once
#include <stdexcept>
#include <string>
namespace reactive {
enum class TimeMethod { imex,lserk2,lserk3,lserk4,ssprk3,
  strang_ssprk3_bdf,strang_ssprk3_lserk2,strang_imex_bdf,strang_imex_lserk2 };
inline TimeMethod parse_time_method(const std::string &name) {
  if(name=="imex" || name=="imex_ark3") return TimeMethod::imex;
  if(name=="lserk2") return TimeMethod::lserk2;
  if(name=="lserk3") return TimeMethod::lserk3;
  if(name=="lserk4") return TimeMethod::lserk4;
  if(name=="ssprk3") return TimeMethod::ssprk3;
  if(name=="strang_ssprk3_bdf") return TimeMethod::strang_ssprk3_bdf;
  if(name=="strang_ssprk3_lserk2") return TimeMethod::strang_ssprk3_lserk2;
  if(name=="strang_imex_bdf" || name=="strang_imex_ark3_bdf") return TimeMethod::strang_imex_bdf;
  if(name=="strang_imex_lserk2" || name=="strang_imex_ark3_lserk2") return TimeMethod::strang_imex_lserk2;
  throw std::runtime_error("Unknown time integrator: "+name);
}
inline const char *time_method_name(TimeMethod method) {
  switch(method) {
    case TimeMethod::imex: return "imex";
    case TimeMethod::lserk2: return "lserk2";
    case TimeMethod::lserk3: return "lserk3";
    case TimeMethod::lserk4: return "lserk4";
    case TimeMethod::ssprk3: return "ssprk3";
    case TimeMethod::strang_ssprk3_bdf: return "strang_ssprk3_bdf";
    case TimeMethod::strang_ssprk3_lserk2: return "strang_ssprk3_lserk2";
    case TimeMethod::strang_imex_bdf: return "strang_imex_bdf";
    case TimeMethod::strang_imex_lserk2: return "strang_imex_lserk2";
  }
  throw std::runtime_error("Invalid time integrator");
}
inline bool is_strang(TimeMethod method) {
  return method==TimeMethod::strang_ssprk3_bdf || method==TimeMethod::strang_ssprk3_lserk2 ||
    method==TimeMethod::strang_imex_bdf || method==TimeMethod::strang_imex_lserk2;
}
inline bool strang_implicit_diffusion(TimeMethod method) {
  return method==TimeMethod::strang_imex_bdf || method==TimeMethod::strang_imex_lserk2;
}
inline bool strang_bdf(TimeMethod method) {
  return method==TimeMethod::strang_ssprk3_bdf || method==TimeMethod::strang_imex_bdf;
}
}
