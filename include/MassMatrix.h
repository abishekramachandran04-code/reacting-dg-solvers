#pragma once
#include <stdexcept>
#include <string>

namespace reactive
{
enum class MassMatrixType { exact, lobatto };

inline MassMatrixType parse_mass_matrix(const std::string &value)
{
  if(value=="exact") return MassMatrixType::exact;
  if(value=="lobatto") return MassMatrixType::lobatto;
  throw std::runtime_error("Unknown mass matrix: "+value+" (use exact or lobatto)");
}

inline const char *mass_matrix_name(MassMatrixType type)
{ return type==MassMatrixType::exact?"exact_Gauss":"nodal_Gauss_Lobatto"; }
} // namespace reactive
