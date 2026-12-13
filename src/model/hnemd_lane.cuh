#pragma once

// Contiguous 256-atom tiles per real trajectory. Equal-size batches need no tables.
struct HnemdTiles {
  int total = 0;
  int width = 0;
  const int* offsets = nullptr;
  const int* lanes = nullptr;
  __device__ int lane(int tile) const { return lanes ? lanes[tile] : tile / width; }
  __device__ int begin(int l) const { return offsets ? offsets[l] : l * width; }
  __device__ int count(int l) const { return offsets ? offsets[l+1] - offsets[l] : width; }
};

// Borrowed for the duration of a driven run. The thermostat owns the kinetic
// partials and scales, and the HNEMD action owns the force corrections.
struct HnemdStep {
  HnemdTiles tiles;
  double* kinetic = nullptr;
  const double* scales = nullptr;
  const double* mean_force = nullptr;
  const double* inverse_mean_mass = nullptr;
};

// A real single-direction trajectory. WPE padding never gets a lane record.
struct HnemdLane {
  int output_interval = 0;
  double fe_x = 0, fe_y = 0, fe_z = 0;
  int sample_interval = 0; // zero disables SHC for this trajectory
  int Nc = 0, shc_direction = 0, num_omega = 0;
  double max_omega = 0;
};
