#include "FlameReference.h"
#include <deal.II/base/quadrature_lib.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace reactive::verification
{
namespace
{
std::vector<std::string> csv_fields(const std::string &line)
{
  std::istringstream input(line);
  std::vector<std::string> fields;
  std::string field;
  while(std::getline(input,field,','))
    {
      const auto first=field.find_first_not_of(" \t\r\n");
      const auto last=field.find_last_not_of(" \t\r\n");
      fields.push_back(first==std::string::npos?"":
                       field.substr(first,last-first+1));
    }
  return fields;
}
}

FlameReference::FlameReference(const std::string &path,
                               const Mechanism &mechanism,const Physics &gas)
{
  std::ifstream input(path);
  if(!input) throw std::runtime_error("Cannot open flame reference: "+path);
  std::string line;
  if(!std::getline(input,line)) throw std::runtime_error("Empty flame reference");
  const auto header=csv_fields(line);
  const unsigned int ns=mechanism.n_species();
  if(header.size()!=5+ns || header[0]!="x" || header[1]!="rho" ||
     header[2]!="u" || header[3]!="T" || header[4]!="p")
    throw std::runtime_error("Unexpected flame CSV header");
  for(unsigned int k=0;k<ns;++k)
    if(header[5+k]!=mechanism.all_species()[k].name)
      throw std::runtime_error("Flame species order does not match mechanism");
  while(std::getline(input,line))
    {
      if(line.empty()) continue;
      const auto row=csv_fields(line);
      if(row.size()!=header.size())
        throw std::runtime_error("Incomplete flame CSV row");
      const double position=std::stod(row[0]);
      const double rho=std::stod(row[1]);
      const double velocity=std::stod(row[2]);
      const double pressure=std::stod(row[4]);
      const double temperature=std::clamp(std::stod(row[3]),
        gas.min_temperature(),gas.max_temperature());
      if(!x.empty() && !(position>x.back()))
        throw std::runtime_error("Flame grid must be strictly increasing");
      State y(ns);
      double sum=0;
      for(unsigned int k=0;k<ns;++k)
        {
          y[k]=std::max(1e-14,std::stod(row[5+k]));
          sum+=y[k];
        }
      for(double &value:y) value/=sum;
      x.push_back(position);
      U.push_back(gas.conservative(rho,velocity,temperature,y));
      const double reconstructed_pressure=gas.primitive(U.back()).p;
      if(!(pressure>0) ||
         std::abs(reconstructed_pressure-pressure)/pressure>0.005)
        throw std::runtime_error("Flame pressure is inconsistent with the mechanism EOS");
    }
  if(x.size()<8) throw std::runtime_error("Flame reference has too few points");
}

State FlameReference::sample(double position) const
{
  if(position<=x.front()) return U.front();
  if(position>=x.back()) return U.back();
  const auto upper=std::upper_bound(x.begin(),x.end(),position);
  const unsigned int i=static_cast<unsigned int>(upper-x.begin());
  const double theta=(position-x[i-1])/(x[i]-x[i-1]);
  State result(U[i].size());
  for(unsigned int k=0;k<result.size();++k)
    result[k]=(1-theta)*U[i-1][k]+theta*U[i][k];
  return result;
}

dealii::Quadrature<1> FlameReference::quadrature(double left,double right,
                                                 unsigned int points_per_piece) const
{
  if(!(right>left)) throw std::runtime_error("Invalid flame cell");
  std::vector<double> cuts={left};
  for(auto it=std::upper_bound(x.begin(),x.end(),left);it!=x.end() &&
      *it<right;++it) cuts.push_back(*it);
  cuts.push_back(right);
  const dealii::QGauss<1> gauss(points_per_piece);
  std::vector<dealii::Point<1>> points;
  std::vector<double> weights;
  for(unsigned int segment=0;segment+1<cuts.size();++segment)
    for(unsigned int q=0;q<gauss.size();++q)
      {
        const double a=cuts[segment],b=cuts[segment+1];
        const double location=a+(b-a)*gauss.point(q)[0];
        points.emplace_back((location-left)/(right-left));
        weights.push_back((b-a)/(right-left)*gauss.weight(q));
      }
  return dealii::Quadrature<1>(points,weights);
}
} // namespace reactive::verification
