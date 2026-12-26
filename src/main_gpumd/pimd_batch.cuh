#pragma once
#include "model/read_xyz.cuh"

class RunInput;
bool execute_pimd_batch(const RunInput& input);
void ensure_batch_directory(const std::string& path);
void check_batch_output_directories(const std::vector<BatchInput>& inputs);

#ifdef GPUMD_WPE_ENABLED
struct PimdWpeFrame {
  int n, lane;
  const double* source;
  double* wrapped;
  double* energy;
  double* force;
  double* virial;
};
class Box;
void prepare_pimd_wpe_frames(const PimdWpeFrame* frames, const Box* boxes,
                             int frame_count, int max_atoms);
#endif
