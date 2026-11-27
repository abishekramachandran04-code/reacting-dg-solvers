#pragma once
// Included only in generated profiling copies; production sources are untouched.
#include <valgrind/callgrind.h>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <stdexcept>
#include <string>
#ifndef DG_PROFILE_NATIVE_TIMERS
#define DG_PROFILE_NATIVE_TIMERS 1
#endif
namespace dg_profile {
struct Record { std::uint64_t calls=0; double inclusive=0,exclusive=0; };
inline auto &records() { static std::map<std::string,Record> values; return values; }
inline bool &active() { static bool value=false; return value; }
inline const std::string &mode() {
  static const std::string value=std::getenv("DG_PROFILE_MODE")?std::getenv("DG_PROFILE_MODE"):"native";
  return value;
}
inline unsigned setting(const char *key,unsigned fallback) {
  const char *value=std::getenv(key); return value?std::stoul(value):fallback;
}
inline unsigned warmup() { static const unsigned value=setting("DG_PROFILE_WARMUP",2); return value; }
inline unsigned count() { static const unsigned value=setting("DG_PROFILE_STEPS",32); return value; }
class Scope {
  using Clock=std::chrono::steady_clock;
  static Scope *&top() { static thread_local Scope *value=nullptr; return value; }
  Record *value=nullptr; Scope *parent=nullptr; Clock::time_point started; double children=0;
public:
  explicit Scope(Record &record) {
    if(!active() || mode()!="native") return;
    value=&record; parent=top(); top()=this; started=Clock::now(); ++value->calls;
  }
  ~Scope() {
    if(!value) return;
    const double elapsed=std::chrono::duration<double>(Clock::now()-started).count();
    value->inclusive+=elapsed; value->exclusive+=elapsed-children;
    if(parent) parent->children+=elapsed;
    top()=parent;
  }
};
template<class Function> inline decltype(auto) measure(const char *name,Function &&function) {
#if DG_PROFILE_NATIVE_TIMERS
  static Record &record=records()[name]; Scope scope(record); return function();
#else
  (void)name; return function();
#endif
}
inline void calls(Record &record) { if(active() && mode()=="native") ++record.calls; }
inline void write() {
  const char *directory=std::getenv("DG_PROFILE_DIR");
  if(!directory) throw std::runtime_error("DG_PROFILE_DIR is missing");
  const char *rank=std::getenv("OMPI_COMM_WORLD_RANK");
  std::filesystem::create_directories(directory);
  std::ofstream output(std::string(directory)+"/rank_"+(rank?rank:"0")+".csv");
  if(!output) throw std::runtime_error("Cannot write native profile");
  output<<"function,calls,inclusive_seconds,exclusive_seconds\n"<<std::setprecision(17);
  for(const auto &entry:records())
    output<<entry.first<<","<<entry.second.calls<<","<<entry.second.inclusive<<","<<entry.second.exclusive<<"\n";
}
class Step {
  unsigned index;
public:
  explicit Step(unsigned step):index(step) {
    if(index==warmup()) {
      active()=true;
      if(mode()=="callgrind") { CALLGRIND_START_INSTRUMENTATION; CALLGRIND_ZERO_STATS; }
    } else if(index>warmup() && index<warmup()+count() && mode()=="callgrind") {
      CALLGRIND_TOGGLE_COLLECT;
    }
  }
  ~Step() {
    if(index+1==warmup()+count()) {
      if(mode()=="callgrind") { CALLGRIND_DUMP_STATS_AT("solver_steps"); CALLGRIND_STOP_INSTRUMENTATION; }
      active()=false; write();
    } else if(index>=warmup() && index<warmup()+count() && mode()=="callgrind") {
      // Exclude logging and outer-loop bookkeeping between measured steps.
      CALLGRIND_TOGGLE_COLLECT;
    }
  }
};
}
#define DG_PROFILE_JOIN_(a,b) a##b
#define DG_PROFILE_JOIN(a,b) DG_PROFILE_JOIN_(a,b)
#if DG_PROFILE_NATIVE_TIMERS
#define DG_PROFILE_SCOPE(name) \
  static dg_profile::Record &DG_PROFILE_JOIN(profile_record_,__LINE__)=dg_profile::records()[name]; \
  dg_profile::Scope DG_PROFILE_JOIN(profile_scope_,__LINE__)(DG_PROFILE_JOIN(profile_record_,__LINE__))
#define DG_PROFILE_COUNT(name) \
  static dg_profile::Record &DG_PROFILE_JOIN(profile_counter_,__LINE__)=dg_profile::records()[name]; \
  dg_profile::calls(DG_PROFILE_JOIN(profile_counter_,__LINE__))
#else
#define DG_PROFILE_SCOPE(name) ((void)0)
#define DG_PROFILE_COUNT(name) ((void)0)
#endif
