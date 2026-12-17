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

#include "hnemd_force.cuh"
#include "force/force.cuh"
#include "utilities/gpu_macro.cuh"

static __global__ void gpu_add_hnemd_force(
  int N,
  double fe_x,
  double fe_y,
  double fe_z,
  double* g_sxx,
  double* g_sxy,
  double* g_sxz,
  double* g_syx,
  double* g_syy,
  double* g_syz,
  double* g_szx,
  double* g_szy,
  double* g_szz,
  double* g_fx,
  double* g_fy,
  double* g_fz)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N) {
    g_fx[i] += fe_x * g_sxx[i] + fe_y * g_syx[i] + fe_z * g_szx[i];
    g_fy[i] += fe_x * g_sxy[i] + fe_y * g_syy[i] + fe_z * g_szy[i];
    g_fz[i] += fe_x * g_sxz[i] + fe_y * g_syz[i] + fe_z * g_szz[i];
  }
}

static __global__ void gpu_sum_force(
  int N, double* g_fx, double* g_fy, double* g_fz, double* g_f)
{
  int tid = threadIdx.x;
  int bid = blockIdx.x;
  int number_of_batches = (N - 1) / 1024 + 1;
  __shared__ double s_f[1024];
  double f = 0.0;

  switch (bid) {
    case 0:
      for (int batch = 0; batch < number_of_batches; ++batch) {
        int n = tid + batch * 1024;
        if (n < N)
          f += g_fx[n];
      }
      break;
    case 1:
      for (int batch = 0; batch < number_of_batches; ++batch) {
        int n = tid + batch * 1024;
        if (n < N)
          f += g_fy[n];
      }
      break;
    case 2:
      for (int batch = 0; batch < number_of_batches; ++batch) {
        int n = tid + batch * 1024;
        if (n < N)
          f += g_fz[n];
      }
      break;
  }
  s_f[tid] = f;
  __syncthreads();

  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (tid < offset) {
      s_f[tid] += s_f[tid + offset];
    }
    __syncthreads();
  }

  if (tid == 0) {
    g_f[bid] = s_f[0];
  }
}

static __global__ void gpu_correct_force(
  int N, double one_over_N, double* g_fx, double* g_fy, double* g_fz, double* g_f)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N) {
    g_fx[i] -= g_f[0] * one_over_N;
    g_fy[i] -= g_f[1] * one_over_N;
    g_fz[i] -= g_f[2] * one_over_N;
  }
}

static __global__ void gpu_batch_force_blocks(
  int N, Box box, int blocks, double fe, const double* lane_fields, const int* lane_axes,
  const double* virial, double* force, double* partial, HnemdEnergyDrive energy)
{
  const auto tiles = energy.tiles;
  const int lane = tiles.total ? tiles.lane(blockIdx.x / 2) : blockIdx.y;
  const int part = tiles.total ? blockIdx.x - 2 * tiles.begin(lane) : blockIdx.x;
  int atom = part * blockDim.x + threadIdx.x;
  int begin = get_lane_begin(box, lane, N);
  int lane_atoms = get_lane_end(box, lane, N) - begin;
  int i = begin + atom;
  __shared__ double sum[3][128];
  const int indices[9] = {0, 3, 4, 6, 1, 5, 7, 8, 2};
  const int axis = lane_axes ? lane_axes[lane] : lane % 3;
  const double field = lane_fields ? lane_fields[lane] : fe;
  const auto* local = energy.wpe ? energy.wpe + lane : nullptr;
  const double* raw_force = local ? local->force : force;
  if (local) virial = local->virial;
  const int stride = local ? lane_atoms : N;
  const int src = local ? atom : i;
  double convection = 0.0;
  if (energy.mass && atom < lane_atoms) {
    const double vx = energy.velocity[i], vy = energy.velocity[N + i], vz = energy.velocity[2 * N + i];
    const double mass = energy.mass[i];
    // HNEMDEC thermal field. The kT correction sums to zero within each lane.
    convection = (local ? local->potential[atom] : energy.potential[i]) + 0.5 * mass * (vx * vx + vy * vy + vz * vz)
      + energy.kT * (1.0 - mass * energy.inverse_mean_mass[lane]);
  }
  for (int c = 0; c < 3; ++c) {
    double value = 0.0;
    if (atom < lane_atoms) {
      const double w = virial[indices[3 * axis + c] * stride + src];
      if (energy.mass) {
        // Project the external drive only, leaving the conservative force intact.
        value = field * (w + (axis == c ? convection : 0.0));
        force[c * N + i] = raw_force[c * stride + src] + value;
      } else {
        value = raw_force[c * stride + src] + field * w;
        force[c * N + i] = value;
      }
    }
    sum[c][threadIdx.x] = value;
  }
  __syncthreads();
  for (int offset = 64; offset > 0; offset /= 2) {
    if (threadIdx.x < offset) {
      for (int c = 0; c < 3; ++c) sum[c][threadIdx.x] += sum[c][threadIdx.x + offset];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const int start = tiles.total ? 2 * tiles.begin(lane) : lane * blocks;
    const int length = tiles.total ? 2 * tiles.count(lane) : blocks;
    for (int c = 0; c < 3; ++c) partial[3 * start + c * length + part] = sum[c][0];
  }
}

static __global__ void gpu_batch_mean_force(
  int N, Box box, int blocks, HnemdTiles tiles, const double* partial, double* means)
{
  int index = blockIdx.x;
  __shared__ double values[128];
  double value = 0.0;
  const int lane = index / 3;
  const int start = tiles.total ? 2 * tiles.begin(lane) : lane * blocks;
  const int length = tiles.total ? 2 * tiles.count(lane) : blocks;
  for (int i = threadIdx.x; i < length; i += blockDim.x)
    value += partial[3 * start + index % 3 * length + i];
  values[threadIdx.x] = value;
  __syncthreads();
  for (int offset = 64; offset > 0; offset /= 2) {
    if (threadIdx.x < offset) values[threadIdx.x] += values[threadIdx.x + offset];
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    means[index] = values[0] / (get_lane_end(box, lane, N) - get_lane_begin(box, lane, N));
  }
}

static __global__ void gpu_batch_correct_force(
  int N, Box box, double* force, const double* means, const double* mass, const double* inverse_mean_mass)
{
  int lane = blockIdx.y;
  int atom = blockIdx.x * blockDim.x + threadIdx.x;
  int begin = get_lane_begin(box, lane, N);
  int lane_atoms = get_lane_end(box, lane, N) - begin;
  if (atom < lane_atoms) {
    int i = begin + atom;
    const double weight = mass ? mass[i] * inverse_mean_mass[lane] : 1.0;
    for (int c = 0; c < 3; ++c) force[c * N + i] -= weight * means[lane * 3 + c];
  }
}

void apply_hnemd_force(
  const int number_of_atoms,
  const double fe_x,
  const double fe_y,
  const double fe_z,
  GPU_Vector<double>& virial_per_atom,
  GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& force_sum,
  const int lane_count,
  const Box* batch_box,
  const int batch_blocks,
  const double* lane_fields,
  const int* lane_axes,
  HnemdEnergyDrive energy)
{
  if (batch_box || lane_count > 1) {
    Box box = batch_box ? *batch_box : Box();
    box.batch_count = lane_count;
    int blocks = batch_blocks;
    if (blocks == 0) {
      int max_atoms = 0;
      for (int lane = 0; lane < lane_count; ++lane) {
        int n = get_lane_size_host(box, lane, number_of_atoms);
        if (n > max_atoms) max_atoms = n;
      }
      blocks = (max_atoms + 127) / 128;
    }
    const dim3 grid = energy.tiles.total ? dim3(2 * energy.tiles.total) : dim3(blocks, lane_count);
    gpu_batch_force_blocks<<<grid, 128>>>(
      number_of_atoms, box, blocks, fe_x, lane_fields, lane_axes,
      virial_per_atom.data(), force_per_atom.data(), force_sum.data() + 3 * lane_count, energy);
    GPU_CHECK_KERNEL
    if (energy.defer_correction && hnemd_fused_mean(energy.tiles)) return;
    gpu_batch_mean_force<<<3 * lane_count, 128>>>(
      number_of_atoms, box, blocks, energy.tiles, force_sum.data() + 3 * lane_count, force_sum.data());
    GPU_CHECK_KERNEL
    if (energy.defer_correction) return;
    gpu_batch_correct_force<<<dim3(blocks, lane_count), 128>>>(
      number_of_atoms, box, force_per_atom.data(), force_sum.data(), energy.mass, energy.inverse_mean_mass);
    GPU_CHECK_KERNEL
    return;
  }
  // the virial tensor:
  // xx xy xz    0 3 4
  // yx yy yz    6 1 5
  // zx zy zz    7 8 2
  gpu_add_hnemd_force<<<(number_of_atoms - 1) / 128 + 1, 128>>>(
    number_of_atoms,
    fe_x,
    fe_y,
    fe_z,
    virial_per_atom.data() + 0 * number_of_atoms,
    virial_per_atom.data() + 3 * number_of_atoms,
    virial_per_atom.data() + 4 * number_of_atoms,
    virial_per_atom.data() + 6 * number_of_atoms,
    virial_per_atom.data() + 1 * number_of_atoms,
    virial_per_atom.data() + 5 * number_of_atoms,
    virial_per_atom.data() + 7 * number_of_atoms,
    virial_per_atom.data() + 8 * number_of_atoms,
    virial_per_atom.data() + 2 * number_of_atoms,
    force_per_atom.data(),
    force_per_atom.data() + number_of_atoms,
    force_per_atom.data() + 2 * number_of_atoms);

  gpu_sum_force<<<3, 1024>>>(
    number_of_atoms,
    force_per_atom.data(),
    force_per_atom.data() + number_of_atoms,
    force_per_atom.data() + 2 * number_of_atoms,
    force_sum.data());
  GPU_CHECK_KERNEL

  gpu_correct_force<<<(number_of_atoms - 1) / 128 + 1, 128>>>(
    number_of_atoms,
    1.0 / number_of_atoms,
    force_per_atom.data(),
    force_per_atom.data() + number_of_atoms,
    force_per_atom.data() + 2 * number_of_atoms,
    force_sum.data());
  GPU_CHECK_KERNEL
}
