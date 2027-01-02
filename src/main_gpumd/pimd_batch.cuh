#pragma once
#include "model/read_xyz.cuh"
#include <functional>

class RunInput;
class Atom;
class Box;
std::function<void(int)> single_ring_force(
  const RunInput& input,
  const std::vector<std::vector<std::string>>& stage_commands,
  bool has_dftd3,
  Atom& atom,
  Box& box,
  bool changing,
  int steps);
struct BatchShard {
  int rank = 0, count = 1;
  bool owns(size_t index) const { return index % count == size_t(rank); }
};
bool execute_pimd_batch(const RunInput& input, BatchShard shard = {});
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
