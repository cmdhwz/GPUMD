#pragma once
#include "model/atom.cuh"
#include "model/box.cuh"
#include "utilities/gpu_vector.cuh"
#include <cstdio>
#include <string>
#include <vector>

struct WpeBatchPointers;
struct OhWallState {
  std::vector<std::string> command;
  std::vector<std::vector<int>> hosts;
};

class OhWall {
public:
  OhWallState state;
  void configure(const std::vector<std::string>& tokens, const Atom& atom, const Box& box,
    const std::vector<int>& offsets);
  bool active() const { return enabled_; }
  void begin_run(const std::vector<std::string>& paths);
  void finish();
  void apply(const Box& box, const GPU_Vector<double>& pos, GPU_Vector<double>& pe,
    GPU_Vector<double>& force, GPU_Vector<double>& virial, const WpeBatchPointers* wpe);
private:
  bool enabled_ = false;
  int power_ = 2, interval_ = 1000, step_ = 0, total_ = 0;
  double r0_ = 0, k_ = 0;
  std::vector<int> counts_;
  std::vector<FILE*> logs_;
  GPU_Vector<int> h_, o_, lanes_;
  GPU_Vector<double> diagnostics_;
};
