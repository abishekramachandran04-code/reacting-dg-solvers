#pragma once
#include <mpi.h>
#include <functional>
#include <string>
#include <vector>
#include <iosfwd>
#include <memory>

namespace reactive::parallel
{
class Session
{
public:
  Session(int &argc,char **&argv);
  ~Session();
  Session(const Session &)=delete;
  Session &operator=(const Session &)=delete;
private:
  bool owner=false;
  std::streambuf *out_buffer=nullptr,*error_buffer=nullptr;
  std::unique_ptr<std::streambuf> quiet;
};
// The first MPI version uses one contiguous 1D partition per world rank.
bool active();
unsigned int rank();
unsigned int size();
double sum(double value);
double minimum(double value);
double maximum(double value);
bool all(bool value);
void collective(const std::function<void()> &operation);
std::vector<double> all_gather(const std::vector<double> &local);
}
