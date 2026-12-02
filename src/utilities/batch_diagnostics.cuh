#pragma once

#include "utilities/error.cuh"

// A single GPUMD invocation can run several batches in the same directory.
inline FILE* batch_diagnostics_file()
{
  static FILE* file = my_fopen("batch_diagnostics.out", "w");
  return file;
}
