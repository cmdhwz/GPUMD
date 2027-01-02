#pragma once

#include "utilities/error.cuh"
#include <string>

inline std::string hnemd_output_path(const std::string& lane_path, const char* observable)
{
  const auto separator = lane_path.find_last_of("/\\");
  const auto name = separator == std::string::npos ? 0 : separator + 1;
  return lane_path.substr(0, name) + observable + "_" + lane_path.substr(name) + ".out";
}

inline std::string& batch_diagnostics_filename()
{
  static std::string name = "batch_diagnostics.out";
  return name;
}

inline void set_batch_diagnostics_shard(int rank, int count)
{
  if (count > 1) {
    batch_diagnostics_filename() = "batch_diagnostics_rank" + std::to_string(rank) + ".out";
  }
}

// A single GPUMD invocation can run several batches in the same directory.
inline FILE* batch_diagnostics_file()
{
  static FILE* file = my_fopen(batch_diagnostics_filename().c_str(), "w");
  return file;
}
