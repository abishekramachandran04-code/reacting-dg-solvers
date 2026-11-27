#include "DGOperator.h"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace reactive
{
namespace
{
std::string quote(const std::string &value)
{
  std::string result="\"";
  for (unsigned char c:value)
    if (c=='"' || c=='\\') {result+='\\';result+=c;}
    else if (c=='\n') result+="\\n";
    else if (c=='\r') result+="\\r";
    else if (c=='\t') result+="\\t";
    else if (c>=32) result+=c;
  return result+'"';
}
void number(std::ostream &out,double value)
{
  if (std::isfinite(value)) out<<value;else out<<"null";
}
void row(std::ostream &out,const State &values)
{
  out<<'[';
  for (unsigned k=0;k<values.size();++k) {if(k) out<<',';number(out,values[k]);}
  out<<']';
}
void polynomial(std::ostream &out,const positivity::Polynomial &nodes)
{
  out<<'[';
  for (unsigned a=0;a<nodes.size();++a) {if(a) out<<',';row(out,nodes[a]);}
  out<<']';
}
}
void DGOperator::write_correction_failure(const Vector &before,const positivity::Polynomial &after,
                                         unsigned cell,const CorrectionContext *context,
                                         const std::string &error) const
{
  if (correction_directory.empty()) return;
  const auto count=++correction_failure_count;
  std::filesystem::create_directories(correction_directory);
  positivity::Polynomial original(nb,State(nc));
  for (unsigned a=0;a<nb;++a)
    for (unsigned k=0;k<nc;++k) original[a][k]=before[index(cell,k,a)];
  std::ostringstream out;out<<std::setprecision(17);
  out<<"{\"schema_version\":1,\"rank\":"<<parallel::rank()<<",\"global_cell\":"<<first_global_cell()+cell
     <<",\"correction\":"<<quote(positivity::method_name(correction))
     <<",\"degree\":"<<degree()<<",\"failure_number_on_rank\":"<<count<<",\"stage\":"
     <<quote(context?context->stage:"unspecified")<<",\"time\":"<<(context?context->time:0)
     <<",\"dt\":"<<(context?context->dt:0)<<",\"error\":"<<quote(error)<<",\"species\":[";
  for (unsigned k=0;k<nc-4;++k) {if(k)out<<',';out<<quote(physics.species_name(k));}
  out<<"],\"mean_weights\":";row(out,matrices.mean_weights);
  out<<",\"support_points\":[";
  for (unsigned a=0;a<nb;++a)
  {
    if (a) out<<',';
    const auto x=mesh.point(first_global_cell()+cell,matrices.support_points()[a]);
    row(out,State{x[0],x[1],x[2]});
  }
  out<<"],\"before_nodes\":";polynomial(out,original);
  out<<",\"attempted_after_nodes\":";polynomial(out,after);
  const auto diagnostics=[&](const positivity::Polynomial &nodes)
  {
    out<<'[';
    for (unsigned a=0;a<nb;++a)
    {
      if(a)out<<',';
      Primitive v;std::string reason;
      try {physics.primitive_into(nodes[a].data(),nc,v);}
      catch(const std::exception &e) {reason=e.what();}
      out<<"{\"eos_error\":"<<quote(reason)<<",\"dependent_density\":";
      number(out,positivity::dependent_species(nodes[a]));out<<",\"temperature\":";
      if (reason.empty()) number(out,v.T);else out<<"null";
      out<<'}';
    }
    out<<']';
  };
  out<<",\"before_diagnostics\":";diagnostics(original);
  out<<",\"after_diagnostics\":";diagnostics(after);
  if (context && context->rhs)
  {
    positivity::Polynomial combined(nb,State(nc)),chemistry=combined,transport=combined;
    for (unsigned a=0;a<nb;++a)
      for (unsigned k=0;k<nc;++k)
      {
        const auto i=index(cell,k,a);
        combined[a][k]=(*context->rhs)[i];
        if (context->chemistry_rhs) chemistry[a][k]=(*context->chemistry_rhs)[i];
        transport[a][k]=combined[a][k]-chemistry[a][k];
      }
    out<<",\"rhs_note\":\"Latest unscaled stage RHS, before RK convex combination\",\"combined_rhs\":";
    polynomial(out,combined);out<<",\"chemistry_rhs\":";polynomial(out,chemistry);
    out<<",\"transport_rhs\":";polynomial(out,transport);
  }
  out<<"}\n";
  const auto write=[&](const std::string &kind)
  {
    std::ofstream file(correction_directory+"/correction_failure_"+kind+"_rank"+std::to_string(parallel::rank())+".json");
    file.exceptions(std::ios::badbit|std::ios::failbit);file<<out.str();
  };
  if(count==1) write("first");
  write("latest");
}
} // namespace reactive
