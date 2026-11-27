#pragma once
#include "DGOperator.h"
#include "TimeMethod.h"
#include "TaylorGreen.h"
#include <string>
namespace reactive
{
class Output
{
public:
  Output(const DGOperator &, const Mechanism &, const std::string &directory, bool snapshots = true,
         bool csv_snapshots = true);
  void enable_tgv(const TaylorGreenSettings &);
  void snapshot(const DGOperator::Vector &, const std::string &name, double time) const;
  void record(const DGOperator::Vector &, unsigned step, double time, double dt, unsigned rejected,
              const StepStatistics &) const;
  void status(bool complete, double time, unsigned steps, unsigned rejected, double seconds,
              const std::string &error = "") const;

private:
  const DGOperator &op;
  const Mechanism &mechanism;
  std::string directory;
  bool snapshots_enabled, csv_enabled, tgv_enabled = false;
  TaylorGreenSettings tgv;
  void write_csv(const DGOperator::Vector &, const std::string &) const;
  void write_vtu(const DGOperator::Vector &, const std::string &, double) const;
};
} // namespace reactive
