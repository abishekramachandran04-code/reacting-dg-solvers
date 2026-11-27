#pragma once
#include <limits>
#include <stdexcept>
#include <string>

namespace reactive
{
enum class ImplicitSplit { coupled, chemistry, diffusion };
inline ImplicitSplit parse_implicit_split(const std::string &name)
{
  if(name=="coupled") return ImplicitSplit::coupled;
  if(name=="chemistry") return ImplicitSplit::chemistry;
  if(name=="diffusion") return ImplicitSplit::diffusion;
  throw std::runtime_error("Unknown implicit split: "+name);
}
inline const char *implicit_split_name(ImplicitSplit split)
{ return split==ImplicitSplit::chemistry?"chemistry":split==ImplicitSplit::diffusion?"diffusion":"coupled"; }
struct TimeStepLimits
{
  double advection=0,diffusion=0,combined=0;
  double chemistry=std::numeric_limits<double>::infinity(),chemistry_seconds=0;
};
}
