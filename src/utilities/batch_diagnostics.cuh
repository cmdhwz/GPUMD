#pragma once

#include "utilities/error.cuh"
#include <string>

inline std::string hnemd_output_path(const std::string& lane_path, const char* observable)
{
  const auto separator = lane_path.find_last_of("/\\");
  const auto name = separator == std::string::npos ? 0 : separator + 1;
  return lane_path.substr(0, name) + observable + "_" + lane_path.substr(name) + ".out";
}

// A single GPUMD invocation can run several batches in the same directory.
inline FILE* batch_diagnostics_file()
{
  static FILE* file = my_fopen("batch_diagnostics.out", "w");
  return file;
}
