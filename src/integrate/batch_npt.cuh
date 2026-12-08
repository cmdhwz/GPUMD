#pragma once
#include "model/box.cuh"
#include "utilities/gpu_vector.cuh"
#include "thermo.cuh"
#include <map>
#include <vector>
#ifdef USE_HIP
#include <hiprand/hiprand_kernel.h>
#else
#include <curand_kernel.h>
#endif

class Atom;
class Ensemble;

struct NptPressureRange {
  double start[6], stop[6];
};

// One map per run, keyed by the trajectory index in the full input set.
using NptPressureSchedule = std::vector<std::map<int, NptPressureRange>>;

class Batch_NPT {
public:
  Batch_NPT(std::vector<Box>& cells, GPU_Vector<Box>& device_cells, const std::vector<int>& ids,
            unsigned long long seed, const NptPressureSchedule& pressures);
  void begin_run(const Ensemble& ensemble);
  void set_temperature_pairs(const double* pairs) { temperature_pairs_ = pairs; }
  void apply(const Ensemble& ensemble, Atom& atom, Box& outer, int step, int steps);
  const double* thermo(int lane) const { return thermo_rows_.data() + 8 * lane; }

private:
  std::vector<Box>& cells_;
  GPU_Vector<Box>& device_cells_;
  GPU_Vector<gpurandState> rng_;
  GPU_Vector<double> thermo_rows_, scales_;
  const std::vector<int>& ids_;
  const NptPressureSchedule& pressures_;
  size_t next_run_ = 0;
  GPU_Vector<NptPressureRange> device_pressures_;
  const NptPressureRange* active_pressures_ = nullptr;
  const double* temperature_pairs_ = nullptr;
  Thermo reducer_;
};
