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
  Session(int &argc, char **&argv);
  ~Session();
  Session(const Session &) = delete;
  Session &operator=(const Session &) = delete;

private:
  bool owner = false;
  std::streambuf *out_buffer = nullptr, *error_buffer = nullptr;
  std::unique_ptr<std::streambuf> quiet;
};
// Each rank owns a contiguous range of lexicographic Cartesian cell IDs.
bool active();
unsigned int rank();
unsigned int size();
double sum(double value);
double minimum(double value);
double maximum(double value);
void sum(double *values, unsigned count);
void minimum(double *values, unsigned count);
void maximum(double *values, unsigned count);
bool all(bool value);
void collective(const std::function<void()> &operation);
std::vector<double> all_gather(const std::vector<double> &local);
} // namespace reactive::parallel
