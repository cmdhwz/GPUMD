#pragma once
#include "model/box.cuh"
#include "utilities/gpu_vector.cuh"
#include "thermo.cuh"
#include <vector>
#ifdef USE_HIP
#include <hiprand/hiprand_kernel.h>
#else
#include <curand_kernel.h>
#endif

class Atom;
class Ensemble;

class Batch_NPT {
public:
  Batch_NPT(std::vector<Box>& cells, GPU_Vector<Box>& device_cells, const std::vector<int>& ids,
            unsigned long long seed);
  void validate(const Ensemble& ensemble) const;
  void apply(const Ensemble& ensemble, Atom& atom, Box& outer);
  const double* thermo(int lane) const { return thermo_rows_.data() + 8 * lane; }

private:
  std::vector<Box>& cells_;
  GPU_Vector<Box>& device_cells_;
  GPU_Vector<gpurandState> rng_;
  GPU_Vector<double> thermo_rows_, scales_;
  Thermo reducer_;
};
