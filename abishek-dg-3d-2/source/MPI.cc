#include "Parallel.h"
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <iostream>
#include <streambuf>
#include <deal.II/base/multithread_info.h>

namespace reactive::parallel
{
namespace
{
class QuietBuffer : public std::streambuf
{
  int overflow(int c) override { return traits_type::not_eof(c); }
};
} // namespace
Session::Session(int &argc, char **&argv)
{
  int initialized = 0;
  MPI_Initialized(&initialized);
  if (!initialized)
  {
    int provided = 0;
    if (MPI_Init_thread(&argc, &argv, MPI_THREAD_SINGLE, &provided) != MPI_SUCCESS)
      throw std::runtime_error("MPI initialization failed");
    owner = true;
  }
  dealii::MultithreadInfo::set_thread_limit(1);
  if (rank() != 0)
  {
    quiet = std::make_unique<QuietBuffer>();
    out_buffer = std::cout.rdbuf(quiet.get());
    error_buffer = std::cerr.rdbuf(quiet.get());
  }
}
Session::~Session()
{
  if (out_buffer)
    std::cout.rdbuf(out_buffer);
  if (error_buffer)
    std::cerr.rdbuf(error_buffer);
  if (owner)
    MPI_Finalize();
}
bool active()
{
  int initialized = 0, finalized = 0;
  MPI_Initialized(&initialized);
  if (initialized)
    MPI_Finalized(&finalized);
  return initialized && !finalized;
}
unsigned int rank()
{
  int value = 0;
  if (active())
    MPI_Comm_rank(MPI_COMM_WORLD, &value);
  return value;
}
unsigned int size()
{
  int value = 1;
  if (active())
    MPI_Comm_size(MPI_COMM_WORLD, &value);
  return value;
}
namespace
{
double reduce(double value, MPI_Op operation)
{
  if (size() == 1)
    return value;
  double result = 0;
  MPI_Allreduce(&value, &result, 1, MPI_DOUBLE, operation, MPI_COMM_WORLD);
  return result;
}
} // namespace
double sum(double value)
{
  return reduce(value, MPI_SUM);
}
double minimum(double value)
{
  return reduce(value, MPI_MIN);
}
double maximum(double value)
{
  return reduce(value, MPI_MAX);
}
void sum(double *values, unsigned count)
{
  if (size() > 1) MPI_Allreduce(MPI_IN_PLACE, values, count, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
}
void minimum(double *values, unsigned count)
{
  if (size() > 1) MPI_Allreduce(MPI_IN_PLACE, values, count, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
}
void maximum(double *values, unsigned count)
{
  if (size() > 1) MPI_Allreduce(MPI_IN_PLACE, values, count, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
}
bool all(bool value)
{
  return minimum(value ? 1.0 : 0.0) == 1.0;
}
void collective(const std::function<void()> &operation)
{
  std::string error;
  try
  {
    operation();
  }
  catch (const std::exception &e)
  {
    error = e.what();
  }
  catch (...)
  {
    error = "Unknown exception";
  }
  int failing = error.empty() ? std::numeric_limits<int>::max() : static_cast<int>(rank());
  if (size() > 1)
  {
    int first = 0;
    MPI_Allreduce(&failing, &first, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    failing = first;
  }
  if (failing == std::numeric_limits<int>::max())
    return;
  int length = static_cast<int>(error.size());
  if (size() > 1)
  {
    MPI_Bcast(&length, 1, MPI_INT, failing, MPI_COMM_WORLD);
    error.resize(length);
    MPI_Bcast(error.data(), length, MPI_CHAR, failing, MPI_COMM_WORLD);
  }
  throw std::runtime_error("Rank " + std::to_string(failing) + ": " + error);
}
std::vector<double> all_gather(const std::vector<double> &local)
{
  if (size() == 1)
    return local;
  if (!all(local.size() <= static_cast<std::size_t>(std::numeric_limits<int>::max())))
    throw std::runtime_error("MPI output exceeds supported count");
  const int count = static_cast<int>(local.size());
  std::vector<int> counts(size()), offsets(size(), 0);
  MPI_Allgather(&count, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
  long long total = 0;
  for (unsigned int r = 0; r < size(); ++r)
  {
    if (total + counts[r] > std::numeric_limits<int>::max())
      throw std::runtime_error("MPI gathered output exceeds supported count");
    offsets[r] = static_cast<int>(total);
    total += counts[r];
  }
  std::vector<double> result(static_cast<std::size_t>(total));
  MPI_Allgatherv(local.data(), count, MPI_DOUBLE, result.data(), counts.data(), offsets.data(),
                 MPI_DOUBLE, MPI_COMM_WORLD);
  return result;
}
} // namespace reactive::parallel
