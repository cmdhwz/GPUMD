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

/*----------------------------------------------------------------------------80
neighbor list.
------------------------------------------------------------------------------*/

#include "neighbor.cuh"
#include "potential.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include <thrust/execution_policy.h>
#include <thrust/scan.h>
#include <chrono>
#include <cstdio>
#include <cstring>

static void check_neighbor_list_capacity(
  const int max_neighbor_count,
  const int capacity,
  const double cutoff)
{
  if (max_neighbor_count > capacity) {
    char message[256];
    std::snprintf(
      message,
      sizeof(message),
      "Neighbor-list overflow: observed maximum %d neighbors per atom, "
      "capacity %d, search cutoff %.6f.",
      max_neighbor_count,
      capacity,
      cutoff);
    PRINT_INPUT_ERROR(message);
  }
}

static __device__ void find_cell_id(
  const Box& box,
  const double x,
  const double y,
  const double z,
  const double rc_inv,
  const int nx,
  const int ny,
  const int nz,
  int& cell_id)
{
  int cell_id_x, cell_id_y, cell_id_z;
  find_cell_id(box, x, y, z, rc_inv, nx, ny, nz, cell_id_x, cell_id_y, cell_id_z, cell_id);
}

static __global__ void find_cell_counts(
  const Box box,
  const int N,
  int* cell_count,
  const double* x,
  const double* y,
  const double* z,
  const int nx,
  const int ny,
  const int nz,
  const double rc_inv)
{
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < N) {
    int cell_id;
    find_cell_id(box, x[n1], y[n1], z[n1], rc_inv, nx, ny, nz, cell_id);
    atomicAdd(&cell_count[cell_id], 1);
  }
}

static __global__ void find_cell_contents(
  const Box box,
  const int N,
  int* cell_count,
  const int* cell_count_sum,
  int* cell_contents,
  const double* x,
  const double* y,
  const double* z,
  const int nx,
  const int ny,
  const int nz,
  const double rc_inv)
{
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < N) {
    int cell_id;
    find_cell_id(box, x[n1], y[n1], z[n1], rc_inv, nx, ny, nz, cell_id);
    const int ind = atomicAdd(&cell_count[cell_id], 1);
    cell_contents[cell_count_sum[cell_id] + ind] = n1;
  }
}

// DP keeps the skin boundary in double precision so the reused list cannot
// discard a pair solely from float rounding at the search cutoff.
template <typename Real>
static __global__ void gpu_find_neighbor_ON1(
  const Box box,
  const int N,
  const int N1,
  const int N2,
  const int* __restrict__ type,
  const int* __restrict__ cell_counts,
  const int* __restrict__ cell_count_sum,
  const int* __restrict__ cell_contents,
  int* NN,
  int* NL,
  const int max_neighbors,
  int* max_neighbor_count,
  const double* __restrict__ x,
  const double* __restrict__ y,
  const double* __restrict__ z,
  const int nx,
  const int ny,
  const int nz,
  const double rc_inv,
  const Real cutoff_square)
{
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x + N1;
  int count = 0;
  if (n1 < N2) {
    const double x1 = x[n1];
    const double y1 = y[n1];
    const double z1 = z[n1];
    int cell_id;
    int cell_id_x;
    int cell_id_y;
    int cell_id_z;
    find_cell_id(box, x1, y1, z1, rc_inv, nx, ny, nz, cell_id_x, cell_id_y, cell_id_z, cell_id);

    int z_begin, z_end;
    int y_begin, y_end;
    int x_begin, x_end;
    get_neighbor_cell_offset_range(box.pbc_z, nz, z_begin, z_end);
    get_neighbor_cell_offset_range(box.pbc_y, ny, y_begin, y_end);
    get_neighbor_cell_offset_range(box.pbc_x, nx, x_begin, x_end);

    // get radial descriptors
    for (int k = z_begin; k < z_end; ++k) {
      for (int j = y_begin; j < y_end; ++j) {
        for (int i = x_begin; i < x_end; ++i) {
          int neighbor_cell = cell_id + k * nx * ny + j * nx + i;
          if (cell_id_x + i < 0)
            neighbor_cell += nx;
          else if (cell_id_x + i >= nx)
            neighbor_cell -= nx;
          if (cell_id_y + j < 0)
            neighbor_cell += ny * nx;
          else if (cell_id_y + j >= ny)
            neighbor_cell -= ny * nx;
          if (cell_id_z + k < 0)
            neighbor_cell += nz * ny * nx;
          else if (cell_id_z + k >= nz)
            neighbor_cell -= nz * ny * nx;

          const int num_atoms_neighbor_cell = cell_counts[neighbor_cell];
          const int num_atoms_previous_cells = cell_count_sum[neighbor_cell];

          for (int m = 0; m < num_atoms_neighbor_cell; ++m) {
            const int n2 = cell_contents[num_atoms_previous_cells + m];
            if (n2 >= N1 && n2 < N2 && n1 != n2) {

              Real x12 = x[n2] - x1;
              Real y12 = y[n2] - y1;
              Real z12 = z[n2] - z1;
              apply_mic(box, x12, y12, z12);
              const Real d2 = x12 * x12 + y12 * y12 + z12 * z12;

              if (sizeof(Real) == sizeof(double) ? d2 <= cutoff_square : d2 < cutoff_square) {
                if (count < max_neighbors) {
                  NL[static_cast<size_t>(N) * count + n1] = n2;
                }
                ++count;
              }
            }
          }
        }
      }
    }
    NN[n1] = count;
    if (count > max_neighbors) {
      atomicMax(max_neighbor_count, count);
    }
  }
}

void find_cell_list(
  const double rc,
  const int* num_bins,
  Box& box,
  const GPU_Vector<double>& position_per_atom,
  GPU_Vector<int>& cell_count,
  GPU_Vector<int>& cell_count_sum,
  GPU_Vector<int>& cell_contents)
{
  const int N = position_per_atom.size() / 3;
  const int block_size = 256;
  const int grid_size = (N - 1) / block_size + 1;
  const double rc_inv = 1.0 / rc;
  const double* x = position_per_atom.data();
  const double* y = position_per_atom.data() + N;
  const double* z = position_per_atom.data() + N * 2;
  const int N_cells = num_bins[0] * num_bins[1] * num_bins[2];

  // number of cells is allowed to be larger than the number of atoms
  if (N_cells > cell_count.size()) {
    cell_count.resize(N_cells);
    cell_count_sum.resize(N_cells);
  }

  CHECK(gpuMemset(cell_count.data(), 0, sizeof(int) * N_cells));
  CHECK(gpuMemset(cell_count_sum.data(), 0, sizeof(int) * N_cells));
  CHECK(gpuMemset(cell_contents.data(), 0, sizeof(int) * N));

  find_cell_counts<<<grid_size, block_size>>>(
    box, N, cell_count.data(), x, y, z, num_bins[0], num_bins[1], num_bins[2], rc_inv);
  GPU_CHECK_KERNEL

  thrust::exclusive_scan(
    thrust::device, cell_count.data(), cell_count.data() + N_cells, cell_count_sum.data());

  CHECK(gpuMemset(cell_count.data(), 0, sizeof(int) * N_cells));

  find_cell_contents<<<grid_size, block_size>>>(
    box,
    N,
    cell_count.data(),
    cell_count_sum.data(),
    cell_contents.data(),
    x,
    y,
    z,
    num_bins[0],
    num_bins[1],
    num_bins[2],
    rc_inv);
  GPU_CHECK_KERNEL
}

static void __global__ set_to_zero(int size, int* data)
{
  int n = threadIdx.x + blockIdx.x * blockDim.x;
  if (n < size) {
    data[n] = 0;
  }
}

static __global__ void find_cell_counts_batch(
  const Box box,
  const int N,
  const int active_count,
  const int* active_bead_ids,
  double* const* position_batch,
  const int cell_stride,
  int* cell_count_batch,
  const int nx,
  const int ny,
  const int nz,
  const double rc_inv)
{
  const int active_bead = blockIdx.y;
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (active_bead >= active_count || n >= N) {
    return;
  }
  const int bead = active_bead_ids[active_bead];
  const double* position = position_batch[bead];
  int cell_id;
  find_cell_id(
    box,
    position[n],
    position[n + N],
    position[n + N * 2],
    rc_inv,
    nx,
    ny,
    nz,
    cell_id);
  atomicAdd(&cell_count_batch[active_bead * cell_stride + cell_id], 1);
}

static __global__ void fill_batch_cell_keys(
  const int active_count,
  const int number_of_cells,
  int* cell_keys_batch)
{
  const int active_bead = blockIdx.y;
  const int cell = blockIdx.x * blockDim.x + threadIdx.x;
  if (active_bead < active_count && cell < number_of_cells) {
    cell_keys_batch[active_bead * number_of_cells + cell] = active_bead;
  }
}

static __global__ void find_cell_contents_batch(
  const Box box,
  const int N,
  const int active_count,
  const int* active_bead_ids,
  double* const* position_batch,
  const int cell_stride,
  int* cell_count_batch,
  const int* cell_count_sum_batch,
  int* cell_contents_batch,
  const int nx,
  const int ny,
  const int nz,
  const double rc_inv)
{
  const int active_bead = blockIdx.y;
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (active_bead >= active_count || n >= N) {
    return;
  }
  const int bead = active_bead_ids[active_bead];
  const double* position = position_batch[bead];
  int cell_id;
  find_cell_id(
    box,
    position[n],
    position[n + N],
    position[n + N * 2],
    rc_inv,
    nx,
    ny,
    nz,
    cell_id);
  const int ind = atomicAdd(&cell_count_batch[active_bead * cell_stride + cell_id], 1);
  cell_contents_batch[active_bead * N + cell_count_sum_batch[active_bead * cell_stride + cell_id] + ind] = n;
}

template <typename Real>
static __global__ void gpu_find_neighbor_ON1_batch(
  const Box box,
  const int N,
  const int N1,
  const int N2,
  const int active_count,
  const int* active_bead_ids,
  const int* __restrict__ type,
  double* const* position_batch,
  const int cell_stride,
  const int* cell_count_batch,
  const int* cell_count_sum_batch,
  const int* cell_contents_batch,
  int* const* NN_global_ptrs,
  int* const* NL_global_ptrs,
  const int max_neighbors,
  int* max_neighbor_count,
  const int nx,
  const int ny,
  const int nz,
  const double rc_inv,
  const Real cutoff_square)
{
  const int active_bead = blockIdx.y;
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x + N1;
  if (active_bead >= active_count || n1 >= N2) {
    return;
  }
  const int bead = active_bead_ids[active_bead];
  const double* position = position_batch[bead];
  const double* x = position;
  const double* y = position + N;
  const double* z = position + N * 2;
  int* NN = NN_global_ptrs[bead];
  int* NL = NL_global_ptrs[bead];
  const int* cell_counts = cell_count_batch + active_bead * cell_stride;
  const int* cell_count_sum = cell_count_sum_batch + active_bead * cell_stride;
  const int* cell_contents = cell_contents_batch + active_bead * N;

  const double x1 = x[n1];
  const double y1 = y[n1];
  const double z1 = z[n1];
  int cell_id;
  int cell_id_x;
  int cell_id_y;
  int cell_id_z;
  find_cell_id(box, x1, y1, z1, rc_inv, nx, ny, nz, cell_id_x, cell_id_y, cell_id_z, cell_id);

  const int z_lim = box.pbc_z ? 2 : 0;
  const int y_lim = box.pbc_y ? 2 : 0;
  const int x_lim = box.pbc_x ? 2 : 0;
  int count = 0;
  for (int k = -z_lim; k <= z_lim; ++k) {
    for (int j = -y_lim; j <= y_lim; ++j) {
      for (int i = -x_lim; i <= x_lim; ++i) {
        int neighbor_cell = cell_id + k * nx * ny + j * nx + i;
        if (cell_id_x + i < 0)
          neighbor_cell += nx;
        else if (cell_id_x + i >= nx)
          neighbor_cell -= nx;
        if (cell_id_y + j < 0)
          neighbor_cell += ny * nx;
        else if (cell_id_y + j >= ny)
          neighbor_cell -= ny * nx;
        if (cell_id_z + k < 0)
          neighbor_cell += nz * ny * nx;
        else if (cell_id_z + k >= nz)
          neighbor_cell -= nz * ny * nx;

        const int num_atoms_neighbor_cell = cell_counts[neighbor_cell];
        const int num_atoms_previous_cells = cell_count_sum[neighbor_cell];
        for (int m = 0; m < num_atoms_neighbor_cell; ++m) {
          const int n2 = cell_contents[num_atoms_previous_cells + m];
          if (n2 >= N1 && n2 < N2 && n1 != n2) {
            Real x12 = x[n2] - x1;
            Real y12 = y[n2] - y1;
            Real z12 = z[n2] - z1;
            apply_mic(box, x12, y12, z12);
            const Real d2 = x12 * x12 + y12 * y12 + z12 * z12;
            if (sizeof(Real) == sizeof(double) ? d2 <= cutoff_square : d2 < cutoff_square) {
              if (count < max_neighbors) {
                NL[static_cast<size_t>(N) * count + n1] = n2;
              }
              ++count;
            }
          }
        }
      }
    }
  }
  (void)type;
  NN[n1] = count;
  if (count > max_neighbors) {
    atomicMax(max_neighbor_count, count);
  }
}

static __global__ void gpu_sort_neighbor_list_batch(
  const int N,
  const int* active_bead_ids,
  int* const* NN_global_ptrs,
  int* const* NL_global_ptrs)
{
  const int bead_slot = blockIdx.y;
  const int bid = blockIdx.x;
  const int tid = threadIdx.x;
  const int bead = active_bead_ids[bead_slot];
  const int* NN = NN_global_ptrs[bead];
  int* NL = NL_global_ptrs[bead];
  const int neighbor_number = NN[bid];
  extern __shared__ int atom_index_copy[];

  for (int i = tid; i < neighbor_number; i += blockDim.x) {
    atom_index_copy[i] = NL[static_cast<size_t>(N) * i + bid];
  }
  __syncthreads();

  for (int i = tid; i < neighbor_number; i += blockDim.x) {
    const int atom_index = atom_index_copy[i];
    int count = 0;
    for (int j = 0; j < neighbor_number; ++j) {
      if (atom_index > atom_index_copy[j]) {
        ++count;
      }
    }
    NL[static_cast<size_t>(N) * count + bid] = atom_index;
  }
}

void find_neighbor(
  const int N1,
  const int N2,
  double rc,
  Box& box,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position_per_atom,
  GPU_Vector<int>& cell_count,
  GPU_Vector<int>& cell_count_sum,
  GPU_Vector<int>& cell_contents,
  GPU_Vector<int>& NN,
  GPU_Vector<int>& NL,
  bool dp_precision)
{
  const int N = NN.size();
  const int block_size = 256;
  const int grid_size = (N2 - N1 - 1) / block_size + 1;
  const int max_neighbors = NL.size() / N;
  if (max_neighbors <= 0) {
    PRINT_INPUT_ERROR("Neighbor list has zero per-atom capacity.");
  }
  if (cell_contents.size() < static_cast<size_t>(N) + 1) {
    cell_contents.resize(static_cast<size_t>(N) + 1);
  }
  const double* x = position_per_atom.data();
  const double* y = position_per_atom.data() + N;
  const double* z = position_per_atom.data() + N * 2;
  const double rc_cell_list = 0.5 * rc;
  const double rc_inv_cell_list = 2.0 / rc;

  int num_bins[3];
  box.get_num_bins(rc_cell_list, num_bins);

  find_cell_list(
    rc_cell_list, num_bins, box, position_per_atom, cell_count, cell_count_sum, cell_contents);
  int* max_neighbor_count = cell_contents.data() + N;
  CHECK(gpuMemset(max_neighbor_count, 0, sizeof(int)));

  const auto launch = [&](auto real) {
    using Real = decltype(real);
    gpu_find_neighbor_ON1<Real><<<grid_size, block_size>>>(
      box,
      N,
      N1,
      N2,
      type.data(),
      cell_count.data(),
      cell_count_sum.data(),
      cell_contents.data(),
      NN.data(),
      NL.data(),
      max_neighbors,
      max_neighbor_count,
      x,
      y,
      z,
      num_bins[0],
      num_bins[1],
      num_bins[2],
      rc_inv_cell_list,
      static_cast<Real>(rc * rc));
  };
  if (dp_precision) {
    launch(double{});
  } else {
    launch(float{});
  }
  GPU_CHECK_KERNEL

  int observed_max_neighbors = 0;
  CHECK(gpuMemcpy(
    &observed_max_neighbors,
    max_neighbor_count,
    sizeof(int),
    gpuMemcpyDeviceToHost));
  check_neighbor_list_capacity(observed_max_neighbors, max_neighbors, rc);

  const int MN = max_neighbors;
  gpu_sort_neighbor_list<<<N, min(1024, MN), MN * sizeof(int)>>>(N, NN.data(), NL.data());
  GPU_CHECK_KERNEL
}

// For ILP, the neighbor could not contain atoms in the same layer
static __global__ void gpu_find_neighbor_ON1_ilp(
  const Box box,
  const int N,
  const int N1,
  const int N2,
  const int* __restrict__ type,
  const int* __restrict__ cell_counts,
  const int* __restrict__ cell_count_sum,
  const int* __restrict__ cell_contents,
  int* NN,
  int* NL,
  int* big_ilp_NN,
  int* big_ilp_NL,
  const int* group_label,
  const double* __restrict__ x,
  const double* __restrict__ y,
  const double* __restrict__ z,
  const int nx,
  const int ny,
  const int nz,
  const double rc_inv,
  const double cutoff_square,
  const double big_ilp_cutoff_square)
{
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x + N1;
  int count = 0;
  int ilp_count = 0;
  if (n1 < N2) {
    const double x1 = x[n1];
    const double y1 = y[n1];
    const double z1 = z[n1];
    int cell_id;
    int cell_id_x;
    int cell_id_y;
    int cell_id_z;
    find_cell_id(box, x1, y1, z1, rc_inv, nx, ny, nz, cell_id_x, cell_id_y, cell_id_z, cell_id);

    int z_begin, z_end;
    int y_begin, y_end;
    int x_begin, x_end;
    get_neighbor_cell_offset_range(box.pbc_z, nz, z_begin, z_end);
    get_neighbor_cell_offset_range(box.pbc_y, ny, y_begin, y_end);
    get_neighbor_cell_offset_range(box.pbc_x, nx, x_begin, x_end);

    // get radial descriptors
    for (int k = z_begin; k < z_end; ++k) {
      for (int j = y_begin; j < y_end; ++j) {
        for (int i = x_begin; i < x_end; ++i) {
          int neighbor_cell = cell_id + k * nx * ny + j * nx + i;
          if (cell_id_x + i < 0)
            neighbor_cell += nx;
          if (cell_id_x + i >= nx)
            neighbor_cell -= nx;
          if (cell_id_y + j < 0)
            neighbor_cell += ny * nx;
          if (cell_id_y + j >= ny)
            neighbor_cell -= ny * nx;
          if (cell_id_z + k < 0)
            neighbor_cell += nz * ny * nx;
          if (cell_id_z + k >= nz)
            neighbor_cell -= nz * ny * nx;

          const int num_atoms_neighbor_cell = cell_counts[neighbor_cell];
          const int num_atoms_previous_cells = cell_count_sum[neighbor_cell];

          for (int m = 0; m < num_atoms_neighbor_cell; ++m) {
            const int n2 = cell_contents[num_atoms_previous_cells + m];
            // neighbors in different layers
            if (n2 >= N1 && n2 < N2 && n1 != n2) {

              double x12 = x[n2] - x1;
              double y12 = y[n2] - y1;
              double z12 = z[n2] - z1;
              apply_mic(box, x12, y12, z12);
              const double d2 = x12 * x12 + y12 * y12 + z12 * z12;

              bool different_layer = group_label[n1] != group_label[n2];
              if (different_layer && d2 < cutoff_square) {
                NL[count++ * N + n1] = n2;
              } else if (!different_layer && d2 < big_ilp_cutoff_square) {
                big_ilp_NL[ilp_count++ * N + n1] = n2;
              }

            }
          }
        }
      }
    }
    NN[n1] = count;
    big_ilp_NN[n1] = ilp_count;
  }
}

void find_neighbor_ilp(
  const int N1,
  const int N2,
  double rc,
  double big_ilp_cutoff_square,
  Box& box,
  const int* group_label,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position_per_atom,
  GPU_Vector<int>& cell_count,
  GPU_Vector<int>& cell_count_sum,
  GPU_Vector<int>& cell_contents,
  GPU_Vector<int>& NN,
  GPU_Vector<int>& NL,
  GPU_Vector<int>& big_ilp_NN,
  GPU_Vector<int>& big_ilp_NL)
{
  const int N = NN.size();
  const int block_size = 256;
  const int grid_size = (N2 - N1 - 1) / block_size + 1;
  const double* x = position_per_atom.data();
  const double* y = position_per_atom.data() + N;
  const double* z = position_per_atom.data() + N * 2;
  const double rc_cell_list = 0.5 * rc;
  const double rc_inv_cell_list = 2.0 / rc;

  int num_bins[3];
  box.get_num_bins(rc_cell_list, num_bins);

  find_cell_list(
    rc_cell_list, num_bins, box, position_per_atom, cell_count, cell_count_sum, cell_contents);

  gpu_find_neighbor_ON1_ilp<<<grid_size, block_size>>>(
    box,
    N,
    N1,
    N2,
    type.data(),
    cell_count.data(),
    cell_count_sum.data(),
    cell_contents.data(),
    NN.data(),
    NL.data(),
    big_ilp_NN.data(),
    big_ilp_NL.data(),
    group_label,
    x,
    y,
    z,
    num_bins[0],
    num_bins[1],
    num_bins[2],
    rc_inv_cell_list,
    rc * rc,
    big_ilp_cutoff_square);
  GPU_CHECK_KERNEL

  const int MN = NL.size() / NN.size();
  gpu_sort_neighbor_list<<<N, min(1024, MN), MN * sizeof(int)>>>(N, NN.data(), NL.data());
  GPU_CHECK_KERNEL

  const int big_ilp_MN = big_ilp_NL.size() / big_ilp_NN.size();
  gpu_sort_neighbor_list<<<N, min(1024, big_ilp_MN), big_ilp_MN * sizeof(int)>>>(
    N, big_ilp_NN.data(), big_ilp_NL.data());
  GPU_CHECK_KERNEL
}

static __global__ void gpu_find_neighbor_ON1_SW(
  const Box box,
  const int N,
  const int N1,
  const int N2,
  const int* __restrict__ type,
  const int* __restrict__ cell_counts,
  const int* __restrict__ cell_count_sum,
  const int* __restrict__ cell_contents,
  int* NN,
  int* NL,
  const int* group_label,
  const double* __restrict__ x,
  const double* __restrict__ y,
  const double* __restrict__ z,
  const int nx,
  const int ny,
  const int nz,
  const double rc_inv,
  const double cutoff_square)
{
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x + N1;
  int count = 0;
  if (n1 < N2) {
    const double x1 = x[n1];
    const double y1 = y[n1];
    const double z1 = z[n1];
    int cell_id;
    int cell_id_x;
    int cell_id_y;
    int cell_id_z;
    find_cell_id(box, x1, y1, z1, rc_inv, nx, ny, nz, cell_id_x, cell_id_y, cell_id_z, cell_id);

    int z_begin, z_end;
    int y_begin, y_end;
    int x_begin, x_end;
    get_neighbor_cell_offset_range(box.pbc_z, nz, z_begin, z_end);
    get_neighbor_cell_offset_range(box.pbc_y, ny, y_begin, y_end);
    get_neighbor_cell_offset_range(box.pbc_x, nx, x_begin, x_end);

    // get radial descriptors
    for (int k = z_begin; k < z_end; ++k) {
      for (int j = y_begin; j < y_end; ++j) {
        for (int i = x_begin; i < x_end; ++i) {
          int neighbor_cell = cell_id + k * nx * ny + j * nx + i;
          if (cell_id_x + i < 0)
            neighbor_cell += nx;
          if (cell_id_x + i >= nx)
            neighbor_cell -= nx;
          if (cell_id_y + j < 0)
            neighbor_cell += ny * nx;
          if (cell_id_y + j >= ny)
            neighbor_cell -= ny * nx;
          if (cell_id_z + k < 0)
            neighbor_cell += nz * ny * nx;
          if (cell_id_z + k >= nz)
            neighbor_cell -= nz * ny * nx;

          const int num_atoms_neighbor_cell = cell_counts[neighbor_cell];
          const int num_atoms_previous_cells = cell_count_sum[neighbor_cell];

          for (int m = 0; m < num_atoms_neighbor_cell; ++m) {
            const int n2 = cell_contents[num_atoms_previous_cells + m];
            if (n2 >= N1 && n2 < N2 && n1 != n2) {

              double x12 = x[n2] - x1;
              double y12 = y[n2] - y1;
              double z12 = z[n2] - z1;
              apply_mic(box, x12, y12, z12);
              const double d2 = x12 * x12 + y12 * y12 + z12 * z12;

              if (d2 < cutoff_square && group_label[n1] ==  group_label[n2]) {
                NL[static_cast<size_t>(N) * count++ + n1] = n2;
              }
            }
          }
        }
      }
    }
    NN[n1] = count;
  }
}

void find_neighbor_SW(
  const int N1,
  const int N2,
  double rc,
  Box& box,
  const int* group_label,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position_per_atom,
  GPU_Vector<int>& cell_count,
  GPU_Vector<int>& cell_count_sum,
  GPU_Vector<int>& cell_contents,
  GPU_Vector<int>& NN,
  GPU_Vector<int>& NL)
{
  const int N = NN.size();
  const int block_size = 256;
  const int grid_size = (N2 - N1 - 1) / block_size + 1;
  const double* x = position_per_atom.data();
  const double* y = position_per_atom.data() + N;
  const double* z = position_per_atom.data() + N * 2;
  const double rc_cell_list = 0.5 * rc;
  const double rc_inv_cell_list = 2.0 / rc;

  int num_bins[3];
  box.get_num_bins(rc_cell_list, num_bins);

  find_cell_list(
    rc_cell_list, num_bins, box, position_per_atom, cell_count, cell_count_sum, cell_contents);

  gpu_find_neighbor_ON1_SW<<<grid_size, block_size>>>(
    box,
    N,
    N1,
    N2,
    type.data(),
    cell_count.data(),
    cell_count_sum.data(),
    cell_contents.data(),
    NN.data(),
    NL.data(),
    group_label,
    x,
    y,
    z,
    num_bins[0],
    num_bins[1],
    num_bins[2],
    rc_inv_cell_list,
    rc * rc);
  GPU_CHECK_KERNEL

  const int MN = NL.size() / NN.size();
  gpu_sort_neighbor_list<<<N, min(1024, MN), MN * sizeof(int)>>>(N, NN.data(), NL.data());
  GPU_CHECK_KERNEL
}

namespace {

__device__ const float* inverse_box_for_precision(const Box& box, float) { return box.float_h + 9; }
__device__ const double* inverse_box_for_precision(const Box& box, double) { return box.cpu_h + 9; }

template <typename Real>
__global__ void gpu_check_atom_distance(
  const Box box,
  int N,
  double d2,
  const double* x_old,
  const double* y_old,
  const double* z_old,
  const double* x_new,
  const double* y_new,
  const double* z_new,
  int* g_sum)
{
  int tid = threadIdx.x;
  int bid = blockIdx.x;
  int n = bid * blockDim.x + tid;
  __shared__ int s_sum[128];
  s_sum[tid] = 0;
  if (n < N) {
    Real dx = x_new[n] - x_old[n];
    Real dy = y_new[n] - y_old[n];
    Real dz = z_new[n] - z_old[n];
    apply_mic(box, dx, dy, dz);
    const Real distance2 = dx * dx + dy * dy + dz * dz;
    if (sizeof(Real) == sizeof(double) ? distance2 >= d2 : distance2 > d2) {
      s_sum[tid] = 1;
    }
  }
  __syncthreads();

  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (tid < offset) {
      s_sum[tid] += s_sum[tid + offset];
    }
    __syncthreads();
  }

  if (tid == 0) {
    atomicAdd(g_sum, s_sum[0]);
  }
}

template <typename Real>
__global__ void gpu_check_atom_distance_batch(
  const Box box,
  const int N,
  const double d2,
  double* const* x_old_batch,
  double* const* y_old_batch,
  double* const* z_old_batch,
  double* const* position_batch,
  int* rebuild_flags,
  int* any_rebuild,
  const bool ignore_image_shift,
  int* rebuild_reason_flags)
{
  const int bead = blockIdx.y;
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  __shared__ int rebuild_block;
  __shared__ int rebuild_reason_block;
  if (threadIdx.x == 0) {
    rebuild_block = 0;
    rebuild_reason_block = 0;
  }
  __syncthreads();

  if (n < N) {
    const double* position = position_batch[bead];
    Real dx = position[n] - x_old_batch[bead][n];
    Real dy = position[n + N] - y_old_batch[bead][n];
    Real dz = position[n + N * 2] - z_old_batch[bead][n];
    const Real raw_dx = dx;
    const Real raw_dy = dy;
    const Real raw_dz = dz;
    const Real* inverse_box = inverse_box_for_precision(box, Real{});
    const Real sx = inverse_box[0] * raw_dx + inverse_box[1] * raw_dy + inverse_box[2] * raw_dz;
    const Real sy = inverse_box[3] * raw_dx + inverse_box[4] * raw_dy + inverse_box[5] * raw_dz;
    const Real sz = inverse_box[6] * raw_dx + inverse_box[7] * raw_dy + inverse_box[8] * raw_dz;
    const int image_shift_x = box.pbc_x == 1 ? static_cast<int>(nearbyint(sx)) : 0;
    const int image_shift_y = box.pbc_y == 1 ? static_cast<int>(nearbyint(sy)) : 0;
    const int image_shift_z = box.pbc_z == 1 ? static_cast<int>(nearbyint(sz)) : 0;
    apply_mic(box, dx, dy, dz);
    const bool image_shift_changed =
      image_shift_x != 0 || image_shift_y != 0 || image_shift_z != 0;
    bool displacement_exceeded = false;
    if (rebuild_reason_flags != nullptr || ignore_image_shift || !image_shift_changed) {
      const Real distance2 = dx * dx + dy * dy + dz * dz;
      displacement_exceeded = sizeof(Real) == sizeof(double) ? distance2 >= d2 : distance2 > d2;
    }
    if (rebuild_reason_flags != nullptr) {
      const int reason =
        (displacement_exceeded ? NEIGHBOR_BATCH_REBUILD_DISPLACEMENT : 0) |
        (image_shift_changed ? NEIGHBOR_BATCH_REBUILD_IMAGE_SHIFT : 0);
      if (reason != 0) {
        atomicOr(&rebuild_reason_block, reason);
      }
    }
    if (displacement_exceeded || (image_shift_changed && !ignore_image_shift)) {
      atomicExch(&rebuild_block, 1);
    }
  }

  __syncthreads();
  if (threadIdx.x == 0 && rebuild_reason_block != 0 && rebuild_reason_flags != nullptr) {
    atomicOr(&rebuild_reason_flags[bead], rebuild_reason_block);
  }
  if (threadIdx.x == 0 && rebuild_block != 0) {
    atomicExch(&rebuild_flags[bead], 1);
    if (any_rebuild != nullptr) {
      atomicExch(any_rebuild, 1);
    }
  }
}

__device__ int static_s2[1];

__global__ void
gpu_update_xyz0(int N, const double* x, const double* y, const double* z, double* x0, double* y0, double* z0)
{
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < N) {
    x0[n] = x[n];
    y0[n] = y[n];
    z0[n] = z[n];
  }
}

__global__ void gpu_update_xyz0_batch_if_rebuild(
  const int N,
  double* const* position_batch,
  double* const* x0_batch,
  double* const* y0_batch,
  double* const* z0_batch,
  const int* rebuild_flags)
{
  const int bead = blockIdx.y;
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= N || rebuild_flags[bead] == 0) {
    return;
  }
  const double* position = position_batch[bead];
  x0_batch[bead][n] = position[n];
  y0_batch[bead][n] = position[n + N];
  z0_batch[bead][n] = position[n + N * 2];
}

__device__ int find_local_neighbors_for_atom(
  const int N,
  const Box box,
  const float rc_square,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  const int* __restrict__ g_NN_global,
  const int* __restrict__ g_NL_global,
  const int n1,
  int* g_NL_local)
{
  const double x1 = g_x[n1];
  const double y1 = g_y[n1];
  const double z1 = g_z[n1];
  int count_local = 0;
  for (int i1 = 0; i1 < g_NN_global[n1]; ++i1) {
    const int n2 = g_NL_global[static_cast<size_t>(N) * i1 + n1];
    float x12 = g_x[n2] - x1;
    float y12 = g_y[n2] - y1;
    float z12 = g_z[n2] - z1;
    apply_mic(box, x12, y12, z12);
    const float d12_square = x12 * x12 + y12 * y12 + z12 * z12;
    if (d12_square >= rc_square) {
      continue;
    }
    g_NL_local[static_cast<size_t>(N) * count_local++ + n1] = n2;
  }
  return count_local;
}

__global__ void gpu_find_local_neighbor_from_global(
  const int N,
  const Box box,
  const float rc_square,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  const int* __restrict__ g_NN_global,
  const int* __restrict__ g_NL_global,
  int* g_NN_local,
  int* g_NL_local)
{
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < N) {
    g_NN_local[n1] = find_local_neighbors_for_atom(
      N, box, rc_square, g_x, g_y, g_z, g_NN_global, g_NL_global, n1, g_NL_local);
  }
}

__global__ void gpu_find_local_neighbor_from_global_batch(
  const int N,
  const int number_of_beads,
  const int local_neighbor_capacity,
  const Box box,
  const float rc_square,
  double* const* position_batch,
  int* const* NN_global_batch,
  int* const* NL_global_batch,
  int* NN_local_batch,
  int* NL_local_batch)
{
  const int bead = blockIdx.y;
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (bead >= number_of_beads || n1 >= N) {
    return;
  }

  const double* position = position_batch[bead];
  const size_t node_base = static_cast<size_t>(bead) * N;
  int* NL_local = NL_local_batch +
                  static_cast<size_t>(bead) * N * local_neighbor_capacity;
  NN_local_batch[node_base + n1] = find_local_neighbors_for_atom(
    N,
    box,
    rc_square,
    position,
    position + N,
    position + static_cast<size_t>(N) * 2,
    NN_global_batch[bead],
    NL_global_batch[bead],
    n1,
    NL_local);
}

}

int Neighbor::check_atom_distance(Box& box, const double* x, const double* y, const double* z)
{
  const int N = NN.size();
  double d2 = skin * skin * 0.25;
  int* gpu_s2;
  CHECK(gpuGetSymbolAddress((void**)&gpu_s2, static_s2));
  int cpu_s2[1] = {0};
  CHECK(gpuMemcpy(gpu_s2, cpu_s2, sizeof(int), gpuMemcpyHostToDevice));
  const auto launch = [&](auto real) {
    using Real = decltype(real);
    gpu_check_atom_distance<Real><<<(N - 1) / 128 + 1, 128>>>(
      box, N, d2, x0.data(), y0.data(), z0.data(), x, y, z, gpu_s2);
  };
  if (dp_precision_) {
    launch(double{});
  } else {
    launch(float{});
  }
  GPU_CHECK_KERNEL
  CHECK(gpuMemcpy(cpu_s2, gpu_s2, sizeof(int), gpuMemcpyDeviceToHost));
  return cpu_s2[0];
}

void Neighbor::find_neighbor_global(
  const double rc,
  Box& box, 
  const GPU_Vector<int>& type, 
  const GPU_Vector<double>& position_per_atom)
{
  const int N = type.size();
  const double* x = position_per_atom.data();
  const double* y = position_per_atom.data() + N;
  const double* z = position_per_atom.data() + N * 2;

  bool is_first_time = !reference_positions_valid;

  if (x0.size() == 0) {
    x0.resize(N);
    y0.resize(N);
    z0.resize(N);
  }

  if (always_rebuild || is_first_time || check_atom_distance(box, x, y, z)) {
    find_neighbor(
      0,
      N,
      rc + skin,
      box, 
      type, 
      position_per_atom,
      cell_count,
      cell_count_sum,
      cell_contents,
      NN,
      NL,
      dp_precision_);

    gpu_update_xyz0<<<(N - 1) / 128 + 1, 128>>>(
      N, 
      x, 
      y, 
      z, 
      x0.data(), 
      y0.data(), 
      z0.data());
    GPU_CHECK_KERNEL
    reference_positions_valid = true;
  }
}

void Neighbor::find_neighbor_global_batch(
  const double rc,
  Box& box,
  const GPU_Vector<int>& type,
  const int N1,
  const int N2,
  const std::vector<GPU_Vector<double>*>& position_beads,
  const std::vector<Neighbor*>& neighbors,
  const GPU_Vector<double*>& position_ptrs,
  const GPU_Vector<int*>& NN_global_ptrs,
  const GPU_Vector<int*>& NL_global_ptrs,
  GPU_Vector<double*>& x0_batch,
  GPU_Vector<double*>& y0_batch,
  GPU_Vector<double*>& z0_batch,
  GPU_Vector<int>& rebuild_flags,
  GPU_Vector<int>& any_rebuild,
  std::vector<double*>& x0_ptrs_host,
  std::vector<double*>& y0_ptrs_host,
  std::vector<double*>& z0_ptrs_host,
  bool& pointer_arrays_initialized,
  GPU_Vector<int>& active_bead_ids,
  GPU_Vector<int>& cell_count_batch,
  GPU_Vector<int>& cell_count_sum_batch,
  GPU_Vector<int>& cell_contents_batch,
  GPU_Vector<int>& cell_keys_batch,
  int& cell_stride,
  Neighbor_Batch_Timing* timing,
  const int active_number_of_beads,
  const bool force_rebuild_all,
  const bool ignore_image_shift,
  GPU_Vector<int>* rebuild_reason_flags,
  const bool box_or_pbc_changed)
{
  const int capacity_number_of_beads = static_cast<int>(neighbors.size());
  const int number_of_beads =
    active_number_of_beads < 0 ? capacity_number_of_beads : active_number_of_beads;
  const int N = type.size();
  if (
    number_of_beads <= 0 || number_of_beads > capacity_number_of_beads ||
    position_beads.size() != static_cast<size_t>(capacity_number_of_beads) ||
    position_ptrs.size() != static_cast<size_t>(capacity_number_of_beads) ||
    NN_global_ptrs.size() != static_cast<size_t>(capacity_number_of_beads) ||
    NL_global_ptrs.size() != static_cast<size_t>(capacity_number_of_beads) ||
    x0_batch.size() != static_cast<size_t>(capacity_number_of_beads) ||
    y0_batch.size() != static_cast<size_t>(capacity_number_of_beads) ||
    z0_batch.size() != static_cast<size_t>(capacity_number_of_beads) ||
    rebuild_flags.size() != static_cast<size_t>(capacity_number_of_beads) ||
    (rebuild_reason_flags != nullptr &&
     rebuild_reason_flags->size() != static_cast<size_t>(capacity_number_of_beads)) ||
    any_rebuild.size() != 1 ||
    active_bead_ids.size() != static_cast<size_t>(capacity_number_of_beads) ||
    x0_ptrs_host.size() != static_cast<size_t>(capacity_number_of_beads) ||
    y0_ptrs_host.size() != static_cast<size_t>(capacity_number_of_beads) ||
    z0_ptrs_host.size() != static_cast<size_t>(capacity_number_of_beads)) {
    return;
  }
  const int MN = neighbors[0]->NL.size() / neighbors[0]->NN.size();
  if (MN <= 0) {
    PRINT_INPUT_ERROR("Batched neighbor list has zero per-atom capacity.");
  }

  using Clock = std::chrono::high_resolution_clock;
  const auto pointer_begin = Clock::now();
  std::vector<int> initial_flags(capacity_number_of_beads, 0);
  const bool collect_rebuild_reasons = timing != nullptr && rebuild_reason_flags != nullptr;
  std::vector<int> host_reason_flags;
  if (collect_rebuild_reasons) {
    host_reason_flags.resize(number_of_beads, 0);
  }
  bool need_distance_check = false;
  for (int bead_id = 0; bead_id < number_of_beads; ++bead_id) {
    Neighbor* neighbor = neighbors[bead_id];
    const bool first = neighbor->prepare_reference_positions(N);
    x0_ptrs_host[bead_id] = neighbor->reference_x_data();
    y0_ptrs_host[bead_id] = neighbor->reference_y_data();
    z0_ptrs_host[bead_id] = neighbor->reference_z_data();
    if (box_or_pbc_changed || first || neighbor->always_rebuild || force_rebuild_all) {
      initial_flags[bead_id] = 1;
      if (collect_rebuild_reasons) {
        host_reason_flags[bead_id] = box_or_pbc_changed
                                       ? NEIGHBOR_BATCH_REBUILD_BOX_OR_PBC
                                       : (first ? NEIGHBOR_BATCH_REBUILD_FIRST_BUILD
                                                : NEIGHBOR_BATCH_REBUILD_FORCED);
      }
    } else {
      need_distance_check = true;
    }
  }
  if (rebuild_reason_flags != nullptr) {
    rebuild_reason_flags->fill(0);
  }
  if (!pointer_arrays_initialized) {
    x0_batch.copy_from_host(x0_ptrs_host.data());
    y0_batch.copy_from_host(y0_ptrs_host.data());
    z0_batch.copy_from_host(z0_ptrs_host.data());
    pointer_arrays_initialized = true;
  }
  if (timing) {
    CHECK(gpuDeviceSynchronize());
    timing->pointer_setup += std::chrono::duration<double>(Clock::now() - pointer_begin).count();
  }

  const auto flags_begin = Clock::now();
  bool any_rebuild_host = false;
  for (const int flag : initial_flags) {
    if (flag != 0) {
      any_rebuild_host = true;
      break;
    }
  }
  if (any_rebuild_host && need_distance_check) {
    for (int bead_id = 0; bead_id < number_of_beads; ++bead_id) {
      initial_flags[bead_id] = 1;
      if (collect_rebuild_reasons && host_reason_flags[bead_id] == 0) {
        host_reason_flags[bead_id] = NEIGHBOR_BATCH_REBUILD_FORCED;
      }
    }
    need_distance_check = false;
  }
  if (any_rebuild_host) {
    rebuild_flags.copy_from_host(initial_flags.data());
    int any_rebuild_value = 1;
    any_rebuild.copy_from_host(&any_rebuild_value);
  } else {
    rebuild_flags.fill(0);
    any_rebuild.fill(0);
  }
  if (timing) {
    CHECK(gpuDeviceSynchronize());
    timing->flag_transfer += std::chrono::duration<double>(Clock::now() - flags_begin).count();
  }

  const auto distance_begin = Clock::now();
  if (need_distance_check && !any_rebuild_host) {
    const auto launch = [&](auto real) {
      using Real = decltype(real);
      gpu_check_atom_distance_batch<Real><<<
        dim3((N - 1) / 128 + 1, number_of_beads), 128>>>(
        box,
        N,
        neighbors[0]->skin * neighbors[0]->skin * 0.25,
        x0_batch.data(),
        y0_batch.data(),
        z0_batch.data(),
        position_ptrs.data(),
        rebuild_flags.data(),
        any_rebuild.data(),
        ignore_image_shift,
        rebuild_reason_flags == nullptr ? nullptr : rebuild_reason_flags->data());
    };
    if (neighbors[0]->dp_precision_) {
      launch(double{});
    } else {
      launch(float{});
    }
    GPU_CHECK_KERNEL
  }
  if (timing && need_distance_check && !any_rebuild_host) {
    CHECK(gpuDeviceSynchronize());
    timing->distance_check += std::chrono::duration<double>(Clock::now() - distance_begin).count();
  }

  int any_rebuild_value = any_rebuild_host ? 1 : 0;
  if (!any_rebuild_host && need_distance_check) {
    const auto any_flag_begin = Clock::now();
    any_rebuild.copy_to_host(&any_rebuild_value);
    if (timing) {
      timing->flag_transfer += std::chrono::duration<double>(Clock::now() - any_flag_begin).count();
    }
  }
  if (any_rebuild_value == 0) {
    if (collect_rebuild_reasons) {
      std::vector<int> device_reason_flags(capacity_number_of_beads, 0);
      rebuild_reason_flags->copy_to_host(device_reason_flags.data());
      for (int bead_id = 0; bead_id < number_of_beads; ++bead_id) {
        host_reason_flags[bead_id] |= device_reason_flags[bead_id];
      }
      Neighbor::accumulate_batch_rebuild_reasons(
        *timing, host_reason_flags, number_of_beads, ignore_image_shift);
    }
    return;
  }

  std::vector<int> host_flags(
    initial_flags.begin(), initial_flags.begin() + number_of_beads);
  if (!any_rebuild_host) {
    const auto flag_copy_begin = Clock::now();
    rebuild_flags.copy_to_host(host_flags.data());
    if (timing) {
      timing->flag_transfer +=
        std::chrono::duration<double>(Clock::now() - flag_copy_begin).count();
    }
  }
  const auto rebuild_begin = Clock::now();
  std::vector<int> active_bead_ids_host;
  active_bead_ids_host.reserve(number_of_beads);
  for (int bead_id = 0; bead_id < number_of_beads; ++bead_id) {
    if (host_flags[bead_id] != 0) {
      active_bead_ids_host.push_back(bead_id);
    }
  }
  const int active_count = static_cast<int>(active_bead_ids_host.size());
  if (active_count == 0) {
    return;
  }
  active_bead_ids.copy_from_host(active_bead_ids_host.data(), active_count);

  int num_bins[3];
  box.get_num_bins(0.5 * (rc + neighbors[active_bead_ids_host[0]]->skin), num_bins);
  const int number_of_cells = num_bins[0] * num_bins[1] * num_bins[2];
  cell_stride = number_of_cells;

  const size_t cell_batch_size =
    static_cast<size_t>(capacity_number_of_beads) * number_of_cells;
  if (cell_count_batch.size() < cell_batch_size) {
    cell_count_batch.resize(cell_batch_size);
    cell_count_sum_batch.resize(cell_batch_size);
    cell_keys_batch.resize(cell_batch_size);
  }
  const size_t contents_batch_size = static_cast<size_t>(capacity_number_of_beads) * N;
  if (cell_contents_batch.size() < contents_batch_size + 1) {
    cell_contents_batch.resize(contents_batch_size + 1);
  }

  const int cell_count_active_size = active_count * number_of_cells;
  set_to_zero<<<(cell_count_active_size - 1) / 128 + 1, 128>>>(
    cell_count_active_size, cell_count_batch.data());
  GPU_CHECK_KERNEL
  fill_batch_cell_keys<<<
    dim3((number_of_cells - 1) / 128 + 1, active_count),
    128>>>(active_count, number_of_cells, cell_keys_batch.data());
  GPU_CHECK_KERNEL
  find_cell_counts_batch<<<
    dim3((N - 1) / 256 + 1, active_count),
    256>>>(
    box,
    N,
    active_count,
    active_bead_ids.data(),
    position_ptrs.data(),
    cell_stride,
    cell_count_batch.data(),
    num_bins[0],
    num_bins[1],
    num_bins[2],
    2.0 / (rc + neighbors[active_bead_ids_host[0]]->skin));
  GPU_CHECK_KERNEL

  thrust::exclusive_scan_by_key(
    thrust::device,
    cell_keys_batch.data(),
    cell_keys_batch.data() + cell_count_active_size,
    cell_count_batch.data(),
    cell_count_sum_batch.data());

  set_to_zero<<<(cell_count_active_size - 1) / 128 + 1, 128>>>(
    cell_count_active_size, cell_count_batch.data());
  GPU_CHECK_KERNEL
  find_cell_contents_batch<<<
    dim3((N - 1) / 256 + 1, active_count),
    256>>>(
    box,
    N,
    active_count,
    active_bead_ids.data(),
    position_ptrs.data(),
    cell_stride,
    cell_count_batch.data(),
    cell_count_sum_batch.data(),
    cell_contents_batch.data(),
    num_bins[0],
    num_bins[1],
    num_bins[2],
    2.0 / (rc + neighbors[active_bead_ids_host[0]]->skin));
  GPU_CHECK_KERNEL

  int* max_neighbor_count = cell_contents_batch.data() + contents_batch_size;
  CHECK(gpuMemset(max_neighbor_count, 0, sizeof(int)));

  const int neighbor_grid_size = (N2 - N1 - 1) / 256 + 1;
  const auto launch = [&](auto real) {
    using Real = decltype(real);
    gpu_find_neighbor_ON1_batch<Real><<<
      dim3(neighbor_grid_size, active_count),
      256>>>(
      box,
      N,
      N1,
      N2,
      active_count,
      active_bead_ids.data(),
      type.data(),
      position_ptrs.data(),
      cell_stride,
      cell_count_batch.data(),
      cell_count_sum_batch.data(),
      cell_contents_batch.data(),
      NN_global_ptrs.data(),
      NL_global_ptrs.data(),
      MN,
      max_neighbor_count,
      num_bins[0],
      num_bins[1],
      num_bins[2],
      2.0 / (rc + neighbors[active_bead_ids_host[0]]->skin),
      static_cast<Real>((rc + neighbors[active_bead_ids_host[0]]->skin) *
        (rc + neighbors[active_bead_ids_host[0]]->skin)));
  };
  if (neighbors[0]->dp_precision_) {
    launch(double{});
  } else {
    launch(float{});
  }
  GPU_CHECK_KERNEL

  int observed_max_neighbors = 0;
  CHECK(gpuMemcpy(
    &observed_max_neighbors,
    max_neighbor_count,
    sizeof(int),
    gpuMemcpyDeviceToHost));
  check_neighbor_list_capacity(
    observed_max_neighbors,
    MN,
    rc + neighbors[active_bead_ids_host[0]]->skin);

  gpu_sort_neighbor_list_batch<<<
    dim3(N, active_count),
    min(1024, MN),
    MN * sizeof(int)>>>(N, active_bead_ids.data(), NN_global_ptrs.data(), NL_global_ptrs.data());
  GPU_CHECK_KERNEL

  // Reset the skin-distance reference only for beads rebuilt in this batch.
  update_reference_positions_batch(
    N,
    position_ptrs,
    x0_batch,
    y0_batch,
    z0_batch,
    rebuild_flags,
    number_of_beads);
  if (timing) {
    CHECK(gpuDeviceSynchronize());
  }

  if (timing) {
    timing->rebuild_beads += active_count;
    timing->rebuild += std::chrono::duration<double>(Clock::now() - rebuild_begin).count();
  }
  if (collect_rebuild_reasons) {
    std::vector<int> device_reason_flags(capacity_number_of_beads, 0);
    rebuild_reason_flags->copy_to_host(device_reason_flags.data());
    for (int bead_id = 0; bead_id < number_of_beads; ++bead_id) {
      host_reason_flags[bead_id] |= device_reason_flags[bead_id];
    }
    Neighbor::accumulate_batch_rebuild_reasons(
      *timing, host_reason_flags, number_of_beads, ignore_image_shift);
  }
}

void Neighbor::accumulate_batch_rebuild_reasons(
  Neighbor_Batch_Timing& timing,
  const std::vector<int>& reason_flags,
  const int active_number_of_beads,
  const bool ignore_image_shift)
{
  const int reason_capacity = static_cast<int>(reason_flags.size());
  const int number_of_beads =
    active_number_of_beads < reason_capacity ? active_number_of_beads : reason_capacity;
  for (int bead_id = 0; bead_id < number_of_beads; ++bead_id) {
    const int reason = reason_flags[bead_id];
    if (reason & NEIGHBOR_BATCH_REBUILD_FIRST_BUILD) {
      ++timing.first_build_beads;
    } else if (reason & NEIGHBOR_BATCH_REBUILD_BOX_OR_PBC) {
      ++timing.box_or_pbc_change_beads;
    } else if (reason & NEIGHBOR_BATCH_REBUILD_FORCED) {
      ++timing.forced_rebuild_beads;
    } else {
      const bool displacement = reason & NEIGHBOR_BATCH_REBUILD_DISPLACEMENT;
      const bool image_shift = reason & NEIGHBOR_BATCH_REBUILD_IMAGE_SHIFT;
      if (displacement && image_shift) {
        ++timing.displacement_and_image_shift_beads;
      } else if (displacement) {
        ++timing.displacement_only_beads;
      } else if (image_shift) {
        ++timing.image_shift_only_beads;
        if (ignore_image_shift) {
          ++timing.image_shift_only_skipped_beads;
        }
      } else {
        ++timing.no_rebuild_beads;
      }
    }
  }
}

void Neighbor::accumulate_batch_rebuild_diagnostics(
  PIMD_Batch_Timing& total,
  const Neighbor_Batch_Timing& timing)
{
  total.neighbor_rebuild_beads += timing.rebuild_beads;
  total.neighbor_displacement_only_beads += timing.displacement_only_beads;
  total.neighbor_image_shift_only_beads += timing.image_shift_only_beads;
  total.neighbor_image_shift_only_skipped_beads += timing.image_shift_only_skipped_beads;
  total.neighbor_displacement_and_image_shift_beads +=
    timing.displacement_and_image_shift_beads;
  total.neighbor_box_or_pbc_change_beads += timing.box_or_pbc_change_beads;
  total.neighbor_forced_rebuild_beads += timing.forced_rebuild_beads;
  total.neighbor_no_rebuild_beads += timing.no_rebuild_beads;
  total.neighbor_first_build_beads += timing.first_build_beads;
}

void Neighbor::check_atom_distance_batch(
  const Box& box,
  const int number_of_atoms,
  const double skin,
  const GPU_Vector<double*>& x0_batch,
  const GPU_Vector<double*>& y0_batch,
  const GPU_Vector<double*>& z0_batch,
  const GPU_Vector<double*>& position_batch,
  GPU_Vector<int>& rebuild_flags,
  const int active_number_of_beads,
  GPU_Vector<int>* rebuild_reason_flags)
{
  const int capacity_number_of_beads = static_cast<int>(position_batch.size());
  const int number_of_beads =
    active_number_of_beads < 0 ? capacity_number_of_beads : active_number_of_beads;
  if (
    number_of_beads <= 0 || number_of_beads > capacity_number_of_beads ||
    x0_batch.size() != static_cast<size_t>(capacity_number_of_beads) ||
    y0_batch.size() != static_cast<size_t>(capacity_number_of_beads) ||
    z0_batch.size() != static_cast<size_t>(capacity_number_of_beads) ||
    rebuild_flags.size() != static_cast<size_t>(capacity_number_of_beads)) {
    return;
  }
  if (
    rebuild_reason_flags != nullptr &&
    rebuild_reason_flags->size() != static_cast<size_t>(capacity_number_of_beads)) {
    return;
  }
  if (rebuild_reason_flags != nullptr) {
    rebuild_reason_flags->fill(0);
  }
  gpu_check_atom_distance_batch<float><<<
    dim3((number_of_atoms - 1) / 128 + 1, number_of_beads), 128>>>(
    box,
    number_of_atoms,
    skin * skin * 0.25,
    x0_batch.data(),
    y0_batch.data(),
    z0_batch.data(),
    position_batch.data(),
    rebuild_flags.data(),
    nullptr,
    false,
    rebuild_reason_flags == nullptr ? nullptr : rebuild_reason_flags->data());
  GPU_CHECK_KERNEL
}

void Neighbor::update_reference_positions_batch(
  const int number_of_atoms,
  const GPU_Vector<double*>& position_batch,
  const GPU_Vector<double*>& x0_batch,
  const GPU_Vector<double*>& y0_batch,
  const GPU_Vector<double*>& z0_batch,
  const GPU_Vector<int>& rebuild_flags,
  const int active_number_of_beads)
{
  const int capacity_number_of_beads = static_cast<int>(position_batch.size());
  const int number_of_beads =
    active_number_of_beads < 0 ? capacity_number_of_beads : active_number_of_beads;
  if (
    number_of_beads <= 0 || number_of_beads > capacity_number_of_beads ||
    x0_batch.size() != static_cast<size_t>(capacity_number_of_beads) ||
    y0_batch.size() != static_cast<size_t>(capacity_number_of_beads) ||
    z0_batch.size() != static_cast<size_t>(capacity_number_of_beads) ||
    rebuild_flags.size() != static_cast<size_t>(capacity_number_of_beads)) {
    return;
  }
  gpu_update_xyz0_batch_if_rebuild<<<
    dim3((number_of_atoms - 1) / 128 + 1, number_of_beads), 128>>>(
    number_of_atoms,
    position_batch.data(),
    x0_batch.data(),
    y0_batch.data(),
    z0_batch.data(),
    rebuild_flags.data());
  GPU_CHECK_KERNEL
}

void Neighbor::find_local_neighbor_from_global(
  const double rc,
  Box& box, 
  const GPU_Vector<double>& position_per_atom,
  GPU_Vector<int>& NN_local,
  GPU_Vector<int>& NL_local)
{
  const int N = position_per_atom.size() / 3;
  gpu_find_local_neighbor_from_global<<<(N - 1) / 128 + 1, 128>>>(
    N,
    box,
    rc * rc,
    position_per_atom.data(),
    position_per_atom.data() + N,
    position_per_atom.data() + N * 2,
    NN.data(),
    NL.data(),
    NN_local.data(),
    NL_local.data());
  GPU_CHECK_KERNEL
}

void Neighbor::find_local_neighbor_from_global_batch(
  const double rc,
  Box& box,
  const int number_of_atoms,
  const int number_of_beads,
  const GPU_Vector<double*>& position_batch,
  const GPU_Vector<int*>& NN_global_batch,
  const GPU_Vector<int*>& NL_global_batch,
  const int local_neighbor_capacity,
  GPU_Vector<int>& NN_local_batch,
  GPU_Vector<int>& NL_local_batch)
{
  const dim3 grid((number_of_atoms - 1) / 128 + 1, number_of_beads);
  gpu_find_local_neighbor_from_global_batch<<<grid, 128>>>(
    number_of_atoms,
    number_of_beads,
    local_neighbor_capacity,
    box,
    rc * rc,
    position_batch.data(),
    NN_global_batch.data(),
    NL_global_batch.data(),
    NN_local_batch.data(),
    NL_local_batch.data());
  GPU_CHECK_KERNEL
}

void Neighbor::initialize(const double rc, const int num_atoms, const int num_neighbors, bool dp_precision)
{
  dp_precision_ = dp_precision;
  reference_positions_valid = false;
  if (x0.size() != 0 && x0.size() != static_cast<size_t>(num_atoms)) {
    x0.resize(num_atoms);
    y0.resize(num_atoms);
    z0.resize(num_atoms);
  }
  const double rc_plus_skin = rc + skin;
  const int MN = num_neighbors * rc_plus_skin * rc_plus_skin * rc_plus_skin / (rc * rc * rc);
  NN.resize(num_atoms);
  NL.resize(static_cast<size_t>(num_atoms) * MN);
  cell_count.resize(num_atoms);
  cell_count_sum.resize(num_atoms);
  cell_contents.resize(num_atoms);
}

double Neighbor::get_skin() const
{
  return skin;
}

int Neighbor::get_capacity() const
{
  if (NN.size() == 0) {
    return 0;
  }
  return static_cast<int>(NL.size() / NN.size());
}

NeighborManager::NeighborManager()
{
  requirement.rc = 0.0;
  requirement.skin = 0.0;
  requirement.num_atoms = 0;
  requirement.capacity = 0;
  initialized = false;
}

void NeighborManager::initialize(const double rc, const int num_atoms, const int num_neighbors)
{
  neighbor.initialize(rc, num_atoms, num_neighbors);
  requirement.rc = rc;
  requirement.skin = neighbor.get_skin();
  requirement.num_atoms = num_atoms;
  requirement.capacity = neighbor.get_capacity();
  initialized = true;
}

void NeighborManager::update(
  Box& box,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position_per_atom)
{
  neighbor.find_neighbor_global(requirement.rc, box, type, position_per_atom);
}

const GPU_Vector<int>& NeighborManager::get_candidate_NN() const
{
  return neighbor.NN;
}

const GPU_Vector<int>& NeighborManager::get_candidate_NL() const
{
  return neighbor.NL;
}

void NeighborManager::set_candidate_capacity(const int capacity)
{
  neighbor.NL.resize(static_cast<size_t>(requirement.num_atoms) * capacity);
  requirement.capacity = capacity;
}

void NeighborManager::find_local_neighbor(
  const double rc,
  Box& box,
  const GPU_Vector<double>& position_per_atom,
  GPU_Vector<int>& NN_local,
  GPU_Vector<int>& NL_local)
{
  check_cutoff(rc);
  neighbor.find_local_neighbor_from_global(rc, box, position_per_atom, NN_local, NL_local);
}

double NeighborManager::get_supported_cutoff() const
{
  return requirement.rc;
}

void NeighborManager::check_cutoff(const double requested_cutoff) const
{
  if (!initialized) {
    PRINT_INPUT_ERROR("Neighbor manager has not been initialized.");
  }
  if (requested_cutoff > requirement.rc) {
    PRINT_INPUT_ERROR("Requested neighbor cutoff exceeds the supported candidate cutoff.");
  }
}

