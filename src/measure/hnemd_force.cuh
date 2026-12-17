/*
    Copyright 2017 Zheyong Fan and GPUMD development team
    This file is part of GPUMD.
    GPUMD is free software: you can redistribute it and/or modify
    it under the terms of the GNU Lesser General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.
    GPUMD is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU Lesser General Public License for more details.
    You should have received a copy of the GNU Lesser General Public License
    along with GPUMD.  If not, see <https://www.gnu.org/licenses/>.
*/

#pragma once

#include "utilities/gpu_vector.cuh"
#include "model/box.cuh"
#include "model/hnemd_lane.cuh"

__host__ __device__ inline bool hnemd_fused_mean(const HnemdTiles& tiles)
{
#ifdef USE_HIP
  return false;
#else
  return tiles.total > 0 && tiles.offsets == nullptr && tiles.width <= 16;
#endif
}

struct WpeBatchPointers;

struct HnemdEnergyDrive {
  const double* mass = nullptr;
  const double* velocity = nullptr;
  const double* potential = nullptr;
  const double* inverse_mean_mass = nullptr;
  double kT = 0.0;
  const WpeBatchPointers* wpe = nullptr;
  HnemdTiles tiles;
  bool defer_correction = false;
};

void apply_hnemd_force(
  const int number_of_atoms,
  const double fe_x,
  const double fe_y,
  const double fe_z,
  GPU_Vector<double>& virial_per_atom,
  GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& force_sum,
  const int lane_count = 1,
  const Box* batch_box = nullptr,
  const int batch_blocks = 0,
  const double* lane_fields = nullptr,
  const int* lane_axes = nullptr,
  HnemdEnergyDrive energy = {});
