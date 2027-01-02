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
#include "neighbor_capacity.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include <thrust/execution_policy.h>
#include <thrust/scan.h>
#include <cstring>
#include <climits>
#include <cmath>
#include <algorithm>
#ifdef USE_HIP
#include <hipcub/hipcub.hpp>
namespace scan_backend = hipcub;
#else
#include <cub/device/device_scan.cuh>
namespace scan_backend = cub;
#endif

static bool compact_lane_layout_valid(const Box& box)
{
  return box.native_force_batch && box.batch_count > 1 &&
    ((!box.batch_boxes_host && !box.batch_atom_lane) ||
     (box.batch_boxes_host && box.batch_atom_lane && box.batch_lane_offsets_host && box.batch_lane_offsets_device));
}

static bool compact_lane_supported(const Box& box)
{
  return !box.npt_batch && compact_lane_layout_valid(box);
}

static int compact_lane_stride(const Box& box, int n)
{
  if (!compact_lane_layout_valid(box)) return 0;
  if (!box.batch_boxes_host && !box.batch_atom_lane) return n / box.batch_count;
  if (!box.batch_boxes_host || !box.batch_atom_lane || !box.batch_lane_offsets_host || !box.batch_lane_offsets_device) return 0;
  const int* offsets = box.batch_lane_offsets_host;
  if (offsets[0] != 0 || offsets[box.batch_count] != n) return 0;
  int maximum = 0;
  for (int i = 0; i < box.batch_count; ++i) {
    if (offsets[i] < 0 || offsets[i + 1] <= offsets[i] || offsets[i + 1] > n) return 0;
    maximum = std::max(maximum, offsets[i + 1] - offsets[i]);
  }
  return maximum;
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
  const double rc_inv,
  const BatchCellInfo* lane_cell_info = nullptr,
  const int* active_lanes = nullptr,
  const int active_count = 0, int active_stride = 0)
{
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int lane_size = active_lanes ? active_stride : 0;
  if (index < (active_lanes ? active_count * lane_size : N)) {
    const int slot = active_lanes ? index / lane_size : 0;
    const int n1 = active_lanes ? compact_batch_atom(index, lane_size, active_lanes,
      box.batch_atom_lane ? box.batch_lane_offsets_device : nullptr) : index;
    if (n1 < 0) return;
    if (!candidate_lane_enabled(box, n1, N)) return;
    const int lane = get_batch_lane(box, n1, N);
    const Box& atom_box = get_atom_box(box, n1, N);
    const int lx = lane_cell_info ? lane_cell_info[lane].nx : nx;
    const int ly = lane_cell_info ? lane_cell_info[lane].ny : ny;
    const int lz = lane_cell_info ? lane_cell_info[lane].nz : nz;
    const int cell_offset = lane_cell_info ? lane_cell_info[lane].cell_offset
                                           : (box.batch_count > 1 ? (active_lanes ? slot : lane) * nx * ny * nz : 0);
    int cell_id;
    find_cell_id(atom_box, x[n1], y[n1], z[n1], rc_inv, lx, ly, lz, cell_id);
    cell_id += cell_offset;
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
  const double rc_inv,
  const BatchCellInfo* lane_cell_info = nullptr,
  const int* active_lanes = nullptr,
  const int active_count = 0, int active_stride = 0)
{
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int lane_size = active_lanes ? active_stride : 0;
  if (index < (active_lanes ? active_count * lane_size : N)) {
    const int slot = active_lanes ? index / lane_size : 0;
    const int n1 = active_lanes ? compact_batch_atom(index, lane_size, active_lanes,
      box.batch_atom_lane ? box.batch_lane_offsets_device : nullptr) : index;
    if (n1 < 0) return;
    if (!candidate_lane_enabled(box, n1, N)) return;
    const int lane = get_batch_lane(box, n1, N);
    const Box& atom_box = get_atom_box(box, n1, N);
    const int lx = lane_cell_info ? lane_cell_info[lane].nx : nx;
    const int ly = lane_cell_info ? lane_cell_info[lane].ny : ny;
    const int lz = lane_cell_info ? lane_cell_info[lane].nz : nz;
    const int cell_offset = lane_cell_info ? lane_cell_info[lane].cell_offset
                                           : (box.batch_count > 1 ? (active_lanes ? slot : lane) * nx * ny * nz : 0);
    int cell_id;
    find_cell_id(atom_box, x[n1], y[n1], z[n1], rc_inv, lx, ly, lz, cell_id);
    cell_id += cell_offset;
    const int ind = atomicAdd(&cell_count[cell_id], 1);
    cell_contents[cell_count_sum[cell_id] + ind] = n1;
  }
}

static __global__ void gpu_find_neighbor_ON1(
  const Box box,
  const int N,
  const int capacity,
  const int* rebuild_lane,
  const int N1,
  const int N2,
  const int* __restrict__ type,
  const int* __restrict__ cell_counts,
  const int* __restrict__ cell_count_sum,
  const int* __restrict__ cell_contents,
  int* NN,
  int* NL,
  const double* __restrict__ x,
  const double* __restrict__ y,
  const double* __restrict__ z,
  const int nx,
  const int ny,
  const int nz,
  const double rc_inv,
  const float cutoff_square,
  const BatchCellInfo* lane_cell_info = nullptr,
  const int* active_lanes = nullptr,
  const int active_count = 0, int active_stride = 0)
{
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int lane_size = active_lanes ? active_stride : 0;
  if (active_lanes && index >= active_count * lane_size) return;
  const int slot = active_lanes ? index / lane_size : 0;
  const int n1 = active_lanes ? compact_batch_atom(index, lane_size, active_lanes,
    box.batch_atom_lane ? box.batch_lane_offsets_device : nullptr) : index + N1;
  if (n1 < 0) return;
  if (n1 < N2 && !candidate_lane_enabled(box, n1, N)) {
    NN[n1] = 0;
    return;
  }
  const int lane = (n1 < N2) ? get_batch_lane(box, n1, N) : 0;
  if (n1 < N2 && rebuild_lane && !rebuild_lane[lane]) return;
  int count = 0;
  if (n1 < N2) {
    const Box& atom_box = get_atom_box(box, n1, N);
    const int lx = lane_cell_info ? lane_cell_info[lane].nx : nx;
    const int ly = lane_cell_info ? lane_cell_info[lane].ny : ny;
    const int lz = lane_cell_info ? lane_cell_info[lane].nz : nz;
    const int cell_offset = lane_cell_info ? lane_cell_info[lane].cell_offset
                                           : (box.batch_count > 1 ? (active_lanes ? slot : lane) * nx * ny * nz : 0);
    const double x1 = x[n1];
    const double y1 = y[n1];
    const double z1 = z[n1];
    int cell_id;
    int cell_id_x;
    int cell_id_y;
    int cell_id_z;
    find_cell_id(atom_box, x1, y1, z1, rc_inv, lx, ly, lz, cell_id_x, cell_id_y, cell_id_z, cell_id);
    cell_id += cell_offset;

    int z_begin, z_end;
    int y_begin, y_end;
    int x_begin, x_end;
    get_neighbor_cell_offset_range(atom_box.pbc_z, lz, z_begin, z_end, cell_id_z);
    get_neighbor_cell_offset_range(atom_box.pbc_y, ly, y_begin, y_end, cell_id_y);
    get_neighbor_cell_offset_range(atom_box.pbc_x, lx, x_begin, x_end, cell_id_x);

    // get radial descriptors
    for (int k = z_begin; k < z_end; ++k) {
      for (int j = y_begin; j < y_end; ++j) {
        for (int i = x_begin; i < x_end; ++i) {
          int neighbor_cell = cell_id + k * lx * ly + j * lx + i;
          if (cell_id_x + i < 0)
            neighbor_cell += lx;
          else if (cell_id_x + i >= lx)
            neighbor_cell -= lx;
          if (cell_id_y + j < 0)
            neighbor_cell += ly * lx;
          else if (cell_id_y + j >= ly)
            neighbor_cell -= ly * lx;
          if (cell_id_z + k < 0)
            neighbor_cell += lz * ly * lx;
          else if (cell_id_z + k >= lz)
            neighbor_cell -= lz * ly * lx;

          const int num_atoms_neighbor_cell = cell_counts[neighbor_cell];
          const int num_atoms_previous_cells = cell_count_sum[neighbor_cell];

          for (int m = 0; m < num_atoms_neighbor_cell; ++m) {
            const int n2 = cell_contents[num_atoms_previous_cells + m];
            if (n2 >= N1 && n2 < N2 && n1 != n2) {

              float x12 = x[n2] - x1;
              float y12 = y[n2] - y1;
              float z12 = z[n2] - z1;
              apply_mic(atom_box, x12, y12, z12);
              const float d2 = x12 * x12 + y12 * y12 + z12 * z12;

              if (d2 < cutoff_square) {
                if (box.candidate_overflow_fallback && count >= capacity) {
                  // The small-box evaluator scans this atom's full lane.
                  NN[n1] = -1;
                  return;
                }
                check_neighbor_capacity(count, capacity);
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

// Only the general neighbor search clips its stencil at open faces.
static void neighbor_bins(Box& box, double width, int* bins, int atoms)
{
  box.get_num_bins(width, bins);
  if (box.pbc_x && box.pbc_y && box.pbc_z) return;
  const int pbc[] = {box.pbc_x, box.pbc_y, box.pbc_z};
  const double length[] = {box.thickness_x, box.thickness_y, box.thickness_z};
  // Avoid allocating a huge empty grid for isolated systems in vacuum.
  double cells = 1.0;
  for (int d = 0; d < 3; ++d)
    cells *= pbc[d] ? bins[d] : std::max(1.0, floor(length[d] / width));
  if (cells > 8.0 * atoms || cells > INT_MAX) return;
  for (int d = 0; d < 3; ++d)
    if (!pbc[d]) bins[d] = std::max(1, int(floor(length[d] / width)));
}

void find_cell_list(
  const double rc,
  const int* num_bins,
  Box& box,
  const GPU_Vector<double>& position_per_atom,
  GPU_Vector<int>& cell_count,
  GPU_Vector<int>& cell_count_sum,
  GPU_Vector<int>& cell_contents,
  GPU_Vector<BatchCellInfo>* lane_cell_info,
  const int* active_lanes,
  int active_count,
  GPU_Vector<char>* scan_storage,
  BatchCellCache* cell_cache,
  int active_stride)
{
  const int N = position_per_atom.size() / 3;
  if (active_lanes && active_stride == 0) active_stride = N / box.batch_count;
  const int block_size = 256;
  const int active_atoms = active_lanes ? active_count * active_stride : N;
  const int grid_size = (active_atoms - 1) / block_size + 1;
  const double rc_inv = 1.0 / rc;
  const double* x = position_per_atom.data();
  const double* y = position_per_atom.data() + N;
  const double* z = position_per_atom.data() + N * 2;
  int N_cells = 0;
  const BatchCellInfo* lane_cell_info_ptr = nullptr;
  if (box.batch_boxes_host != nullptr && lane_cell_info != nullptr) {
    if (cell_cache && !box.npt_batch && cell_cache->rc == rc && cell_cache->snapshot.matches(box)) {
      N_cells = cell_cache->cells;
    } else {
      std::vector<BatchCellInfo> host_info(box.batch_count);
      for (int b = 0; b < box.batch_count; ++b) {
        Box lane_box = box.batch_boxes_host[b];
        int nb[3] = {1, 1, 1};
        if (!box.candidate_lane_mask_host || box.candidate_lane_mask_host[b])
        neighbor_bins(lane_box, rc, nb, box.batch_lane_offsets_host
          ? box.batch_lane_offsets_host[b+1] - box.batch_lane_offsets_host[b] : N / box.batch_count);
        if (nb[0] <= 0 || nb[1] <= 0 || nb[2] <= 0 ||
            nb[0] > INT_MAX / nb[1] || nb[0] * nb[1] > INT_MAX / nb[2]) {
          PRINT_INPUT_ERROR("Cell list exceeds the integer index range.");
        }
        const int lane_cells = nb[0] * nb[1] * nb[2];
        if (N_cells > INT_MAX - lane_cells) {
          PRINT_INPUT_ERROR("Cell list exceeds the integer index range.");
        }
        host_info[b] = {nb[0], nb[1], nb[2], N_cells};
        N_cells += lane_cells;
      }
      if (lane_cell_info->size() != static_cast<size_t>(box.batch_count)) {
        lane_cell_info->resize(box.batch_count);
      }
      lane_cell_info->copy_from_host(host_info.data());
      if (cell_cache && !box.npt_batch) {
        cell_cache->snapshot.save(box);
        cell_cache->rc = rc;
        cell_cache->cells = N_cells;
      } else if (cell_cache) {
        cell_cache->snapshot.boxes.clear();
      }
    }
    lane_cell_info_ptr = lane_cell_info->data();
  } else {
    N_cells = box.batch_count;
    for (int d = 0; d < 3; ++d) {
      if (num_bins[d] <= 0 || N_cells > INT_MAX / num_bins[d]) {
        PRINT_INPUT_ERROR("Cell list exceeds the integer index range.");
      }
      N_cells *= num_bins[d];
    }
  }

  // number of cells is allowed to be larger than the number of atoms
  if (N_cells > cell_count.size()) {
    cell_count.resize(N_cells);
    cell_count_sum.resize(N_cells);
  }

  if (active_lanes && !lane_cell_info_ptr) N_cells = (N_cells / box.batch_count) * active_count;

  CHECK(gpuMemset(cell_count.data(), 0, sizeof(int) * N_cells));

  find_cell_counts<<<grid_size, block_size>>>(
    box, N, cell_count.data(), x, y, z, num_bins[0], num_bins[1], num_bins[2], rc_inv, lane_cell_info_ptr,
    active_lanes, active_count, active_stride);
  GPU_CHECK_KERNEL

  if (scan_storage) {
    size_t bytes = 0;
    CHECK(scan_backend::DeviceScan::ExclusiveSum(nullptr, bytes, cell_count.data(), cell_count_sum.data(), N_cells));
    if (scan_storage->size() < bytes) scan_storage->resize(bytes);
    CHECK(scan_backend::DeviceScan::ExclusiveSum(scan_storage->data(), bytes, cell_count.data(), cell_count_sum.data(), N_cells));
  } else {
    thrust::exclusive_scan(
      thrust::device, cell_count.data(), cell_count.data() + N_cells, cell_count_sum.data());
  }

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
    rc_inv,
    lane_cell_info_ptr,
    active_lanes,
    active_count, active_stride);
  GPU_CHECK_KERNEL
}

static void __global__ set_to_zero(int size, int* data)
{
  int n = threadIdx.x + blockIdx.x * blockDim.x;
  if (n < size) {
    data[n] = 0;
  }
}

void find_cell_list(
  gpuStream_t& stream,
  const double rc,
  const int* num_bins,
  Box& box,
  const int N,
  const GPU_Vector<double>& position_per_atom,
  GPU_Vector<int>& cell_count,
  GPU_Vector<int>& cell_count_sum,
  GPU_Vector<int>& cell_contents)
{
  const int offset = position_per_atom.size() / 3;
  const int block_size = 256;
  const int grid_size = (N - 1) / block_size + 1;
  const double rc_inv = 1.0 / rc;
  const double* x = position_per_atom.data();
  const double* y = position_per_atom.data() + offset;
  const double* z = position_per_atom.data() + offset * 2;
  const int N_cells = num_bins[0] * num_bins[1] * num_bins[2];

  // number of cells is allowed to be larger than the number of atoms
  if (N_cells > cell_count.size()) {
    cell_count.resize(N_cells);
    cell_count_sum.resize(N_cells);
  }

  set_to_zero<<<(cell_count.size() - 1) / 64 + 1, 64, 0, stream>>>(
    cell_count.size(), cell_count.data());
  GPU_CHECK_KERNEL

  set_to_zero<<<(cell_count_sum.size() - 1) / 64 + 1, 64, 0, stream>>>(
    cell_count_sum.size(), cell_count_sum.data());
  GPU_CHECK_KERNEL

  set_to_zero<<<(cell_contents.size() - 1) / 64 + 1, 64, 0, stream>>>(
    cell_contents.size(), cell_contents.data());
  GPU_CHECK_KERNEL

  find_cell_counts<<<grid_size, block_size, 0, stream>>>(
    box, N, cell_count.data(), x, y, z, num_bins[0], num_bins[1], num_bins[2], rc_inv);
  GPU_CHECK_KERNEL

  thrust::exclusive_scan(
#ifdef USE_HIP
    thrust::hip::par.on(stream),
#else
    thrust::cuda::par.on(stream),
#endif
    cell_count.data(),
    cell_count.data() + N_cells,
    cell_count_sum.data());

  set_to_zero<<<(cell_count.size() - 1) / 64 + 1, 64, 0, stream>>>(
    cell_count.size(), cell_count.data());
  GPU_CHECK_KERNEL

  find_cell_contents<<<grid_size, block_size, 0, stream>>>(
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
  const int* rebuild_lane,
  GPU_Vector<BatchCellInfo>* lane_cell_info,
  const int* active_lanes,
  int active_count,
  GPU_Vector<char>* scan_storage,
  BatchCellCache* cell_cache,
  int active_stride, bool skip_sort)
{
  const int N = NN.size();
  if (active_lanes && active_stride == 0) active_stride = N / box.batch_count;
  const int block_size = 256;
  const int active_atoms = active_lanes ? active_count * active_stride : N2 - N1;
  const int grid_size = (active_atoms - 1) / block_size + 1;
  const double* x = position_per_atom.data();
  const double* y = position_per_atom.data() + N;
  const double* z = position_per_atom.data() + N * 2;
  const double rc_cell_list = 0.5 * rc;
  const double rc_inv_cell_list = 2.0 / rc;

  int num_bins[3] = {1, 1, 1};
  if (box.batch_boxes_host == nullptr) {
    neighbor_bins(box, rc_cell_list, num_bins, N / box.batch_count);
  }

  Box cell_box = box;
  if (rebuild_lane && box.native_force_batch && box.batch_atom_lane &&
      !box.candidate_lane_mask && !box.candidate_lane_mask_host) {
    cell_box.candidate_lane_mask = rebuild_lane;
  }
  find_cell_list(
    rc_cell_list, num_bins, cell_box, position_per_atom, cell_count, cell_count_sum, cell_contents, lane_cell_info,
    active_lanes, active_count, scan_storage, cell_cache, active_stride);

  const BatchCellInfo* lane_cell_info_ptr =
    (box.batch_boxes_host != nullptr && lane_cell_info != nullptr) ? lane_cell_info->data() : nullptr;

  gpu_find_neighbor_ON1<<<grid_size, block_size>>>(
    box,
    N,
    NL.size() / N,
    rebuild_lane,
    N1,
    N2,
    type.data(),
    cell_count.data(),
    cell_count_sum.data(),
    cell_contents.data(),
    NN.data(),
    NL.data(),
    x,
    y,
    z,
    num_bins[0],
    num_bins[1],
    num_bins[2],
    rc_inv_cell_list,
    rc * rc,
    lane_cell_info_ptr,
    active_lanes,
    active_count, active_stride);
  GPU_CHECK_KERNEL

  if (skip_sort) return;
  const int MN = NL.size() / NN.size();
  gpu_sort_neighbor_list<<<active_lanes ? active_atoms : N, min(1024, MN), MN * sizeof(int)>>>(
    N, NN.data(), NL.data(), rebuild_lane, active_lanes ? active_stride : N / box.batch_count, box.batch_atom_lane, active_lanes, box.batch_atom_lane ? box.batch_lane_offsets_device : nullptr);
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
  int* rebuild_lane,
  int* active_lanes,
  int* g_sum)
{
  int tid = threadIdx.x;
  int bid = blockIdx.x;
  int n = bid * blockDim.x + tid;
  bool moved = false;
  float dist2 = 0.0f;
  if (n < N && candidate_lane_enabled(box, n, N)) {
    const Box& atom_box = get_atom_box(box, n, N);
    float dx = x_new[n] - x_old[n];
    float dy = y_new[n] - y_old[n];
    float dz = z_new[n] - z_old[n];
    apply_mic(atom_box, dx, dy, dz);
    dist2 = dx * dx + dy * dy + dz * dz;
    moved = dist2 > d2;
    if (moved && rebuild_lane) {
      const int lane = get_batch_lane(box, n, N);
      const int already_marked = atomicExch(&rebuild_lane[lane], 1);
      if (active_lanes && !already_marked) active_lanes[atomicAdd(g_sum, 1)] = lane;
    }
  }
  // The non-compacted path only tests whether a rebuild is necessary.
  if (!active_lanes && moved) atomicExch(g_sum, 1);

}

struct SmallNptTransforms { double values[80]; };

__global__ void gpu_check_npt_distance(
  Box box, int N, const double* transforms, SmallNptTransforms small, const double* x0, const double* y0,
  const double* z0, const double* x, const double* y, const double* z, int* changed)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= N) return;
  const int lane = get_batch_lane(box, n, N);
  const double* a = (transforms ? transforms : small.values) + 10 * (box.batch_boxes_host ? lane : 0);
  const Box& b = get_atom_box(box, n, N);
  double dx = x[n] - (a[0] * x0[n] + a[1] * y0[n] + a[2] * z0[n]);
  double dy = y[n] - (a[3] * x0[n] + a[4] * y0[n] + a[5] * z0[n]);
  double dz = z[n] - (a[6] * x0[n] + a[7] * y0[n] + a[8] * z0[n]);
  apply_mic(b, dx, dy, dz);
  if (!(dx * dx + dy * dy + dz * dz < a[9] * a[9]))
    atomicExch(changed + (box.batch_boxes_host ? lane : 0), 1);
}

__global__ void
gpu_update_xyz0(int N, const double* x, const double* y, const double* z, double* x0, double* y0,
                double* z0, const int* rebuild_lane, int lane_size, const int* atom_lane = nullptr,
                const int* active_lanes = nullptr, int active_count = 0, const int* offsets = nullptr)
{
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (active_lanes && index >= active_count * lane_size) return;
  const int n = active_lanes ? compact_batch_atom(index, lane_size, active_lanes, offsets) : index;
  if (n < 0) return;
  if (n < N) {
    if (rebuild_lane) {
      const int lane = atom_lane ? atom_lane[n] : (n / lane_size);
      if (!rebuild_lane[lane]) return;
    }
    x0[n] = x[n];
    y0[n] = y[n];
    z0[n] = z[n];
  }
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
  int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 >= N) {
    return;
  }

  const Box& atom_box = get_atom_box(box, n1, N);
  double x1 = g_x[n1];
  double y1 = g_y[n1];
  double z1 = g_z[n1];

  int count_local = 0;

  for (int i1 = 0; i1 < g_NN_global[n1]; ++i1) {
    int n2 = g_NL_global[static_cast<size_t>(N) * i1 + n1];
    float x12 = g_x[n2] - x1;
    float y12 = g_y[n2] - y1;
    float z12 = g_z[n2] - z1;
    apply_mic(atom_box, x12, y12, z12);
    float d12_square = x12 * x12 + y12 * y12 + z12 * z12;

    if (d12_square >= rc_square) {
      continue;
    }
    g_NL_local[static_cast<size_t>(N) * count_local++ + n1] = n2;
  }

  g_NN_local[n1] = count_local;
}

}

Neighbor::~Neighbor()
{
  if (host_distance_count) {
#ifdef USE_HIP
    CHECK(hipHostFree(host_distance_count));
#else
    CHECK(cudaFreeHost(host_distance_count));
#endif
  }
}

int Neighbor::check_atom_distance(Box& box, const double* x, const double* y, const double* z)
{
  const int N = NN.size();
  // Reserve part of the skin for the FP32 displacement used by small NEP.
  const double limit = (box.candidate_overflow_fallback ? 0.49 : 0.5) * skin;
  const double d2 = limit * limit;
  if (distance_count.size() < 1) distance_count.resize(1, 0);
  if (!host_distance_count) {
#ifdef USE_HIP
    CHECK(hipHostMalloc((void**)&host_distance_count, sizeof(int)));
#else
    CHECK(cudaMallocHost((void**)&host_distance_count, sizeof(int)));
#endif
  }
  gpu_check_atom_distance<<<(N - 1) / 128 + 1, 128>>>(
    box, N, d2, x0.data(), y0.data(), z0.data(), x, y, z,
    box.batch_count > 1 ? rebuild_lane.data() : nullptr,
    compact_lane_supported(box) ? active_lanes.data() : nullptr,
    distance_count.data());
  GPU_CHECK_KERNEL
  const size_t copy_bytes = sizeof(int);
#ifdef USE_HIP
  CHECK(hipMemcpyAsync(host_distance_count, distance_count.data(), copy_bytes, hipMemcpyDeviceToHost, 0));
  CHECK(hipStreamSynchronize(0));
#else
  CHECK(cudaMemcpyAsync(host_distance_count, distance_count.data(), copy_bytes, cudaMemcpyDeviceToHost, 0));
  CHECK(cudaStreamSynchronize(0));
#endif
  return host_distance_count[0];
}

void Neighbor::find_neighbor_global(
  const double rc,
  Box& box, 
  const GPU_Vector<int>& type, 
  const GPU_Vector<double>& position_per_atom,
  bool allow_npt_reuse, bool skip_sort)
{
  const int N = type.size();
  const double* x = position_per_atom.data();
  const double* y = position_per_atom.data() + N;
  const double* z = position_per_atom.data() + N * 2;

  bool is_first_time = false;

  if (x0.size() != static_cast<size_t>(N)) {
    is_first_time = true;
    x0.resize(N);
    distance_count.resize(1);
    CHECK(gpuMemset(distance_count.data(), 0, sizeof(int)));
    y0.resize(N);
    z0.resize(N);
  }
  if (box.batch_count > 1 && rebuild_lane.size() != static_cast<size_t>(box.batch_count)) {
    rebuild_lane.resize(box.batch_count);
    CHECK(gpuMemset(rebuild_lane.data(), 0, sizeof(int) * box.batch_count));
  }
  if (compact_lane_supported(box) && active_lanes.size() != static_cast<size_t>(box.batch_count))
    active_lanes.resize(box.batch_count);

  // A changing lattice can bring periodic images inside the cutoff even at zero atomic displacement.
  const bool het_npt = box.batch_boxes_host && box.batch_boxes_device && box.batch_atom_lane &&
    box.batch_lane_offsets_host && box.batch_lane_offsets_device;
  const bool hom_npt = !box.batch_boxes_host && !box.batch_atom_lane && !box.batch_lane_offsets_host;
  bool npt_reuse = allow_npt_reuse && box.npt_batch && box.batch_mode &&
    box.native_force_batch && box.batch_count > 0 && !box.candidate_lane_mask &&
    !box.candidate_lane_mask_host && !box.candidate_overflow_fallback &&
    (het_npt || hom_npt);
  const bool mask_mode_changed = previous_candidate_mask != (box.candidate_lane_mask != nullptr) ||
    previous_candidate_fallback != box.candidate_overflow_fallback;
  const bool batch_geometry_changed = box.batch_mode && !box.npt_batch &&
    ((box.batch_atom_lane != nullptr && box.batch_lane_offsets_host == nullptr) ||
     previous_batch_count != box.batch_count || mask_mode_changed || !box_snapshot.matches(box));
  const bool single_geometry_changed = !box.batch_mode &&
    (previous_batch_count != 0 || mask_mode_changed || box.candidate_lane_mask ||
     box.candidate_lane_mask_host || !box_snapshot.matches(box));
  bool rebuild_all = force_rebuild || is_first_time || batch_geometry_changed || single_geometry_changed || (previous_skip_sort && !skip_sort) ||
    (box.npt_batch && (!npt_reuse || !previous_npt_reuse)) ||
    (!box.npt_batch && previous_npt_reuse);
  previous_skip_sort = skip_sort;
  force_rebuild = false;
  int active_count = 0;
  auto& npt_active_list = host_npt_active;
  npt_active_list.clear();
  if (npt_reuse && !rebuild_all) {
    const int n_cells = het_npt ? box.batch_count : 1;
    if (previous_batch_count != box.batch_count || box_snapshot.heterogeneous != het_npt ||
        box_snapshot.boxes.size() != static_cast<size_t>(n_cells) ||
        (het_npt && (box_snapshot.offsets.size() != static_cast<size_t>(box.batch_count + 1) ||
         !std::equal(box_snapshot.offsets.begin(), box_snapshot.offsets.end(), box.batch_lane_offsets_host))))
      rebuild_all = true;
    auto& transforms = host_npt_transforms;
    transforms.resize(n_cells * 10);
    for (int b = 0; !rebuild_all && b < n_cells; ++b) {
      const Box& now = het_npt ? box.batch_boxes_host[b] : box;
      const auto& old = box_snapshot.boxes[b];
      if (now.pbc_x != old.pbc_x || now.pbc_y != old.pbc_y || now.pbc_z != old.pbc_z ||
          now.is_orthogonal != old.is_orthogonal) { rebuild_all = true; break; }
      // With thickness > 2.5 * list radius, every image inside it has |fractional| < 0.4;
      // fractional MIC therefore selects that image even for a sheared cell.
      const int pbc[3] = {now.pbc_x, now.pbc_y, now.pbc_z};
      for (int i = 0; i < 3; ++i) {
        if (!pbc[i]) continue;
        double old_norm = 0.0, now_norm = 0.0;
        for (int j = 0; j < 3; ++j) {
          old_norm += old.cpu_h[9 + 3 * i + j] * old.cpu_h[9 + 3 * i + j];
          now_norm += now.cpu_h[9 + 3 * i + j] * now.cpu_h[9 + 3 * i + j];
        }
        const double limit = 1.0 / (2.5 * (rc + skin));
        if (!(old_norm < limit * limit && now_norm < limit * limit)) rebuild_all = true;
      }
      double norm2 = 0.0;
      double* a = transforms.data() + b * 10;
      for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) {
        double v = 0.0;
        for (int k = 0; k < 3; ++k) v += now.cpu_h[i * 3 + k] * old.cpu_h[9 + k * 3 + j];
        a[i * 3 + j] = v;
        const double d = v - (i == j ? 1.0 : 0.0);
        norm2 += d * d;
      }
      // ||A-I||_F bounds contraction; two atom residuals share the remaining distance.
      // Reserve 0.01 A for floating-point differences in candidate construction.
      a[9] = 0.5 * ((1.0 - std::sqrt(norm2)) * (rc + skin) - rc - 0.01);
      if (!(a[9] > 0.0) || !std::isfinite(a[9])) a[9] = 0.0;
    }
    if (!rebuild_all) {
      SmallNptTransforms small{};
      const double* device_transforms = nullptr;
      if (n_cells <= 8) {
        std::copy(transforms.begin(), transforms.end(), small.values);
      } else {
        if (npt_transforms.size() != transforms.size()) npt_transforms.resize(transforms.size());
        npt_transforms.copy_from_host(transforms.data());
        device_transforms = npt_transforms.data();
      }
      auto& flags = het_npt && box.batch_count > 1 ? rebuild_lane : distance_count;
      gpu_check_npt_distance<<<(N - 1) / 128 + 1, 128>>>(
        box, N, device_transforms, small, x0.data(), y0.data(), z0.data(), x, y, z, flags.data());
      GPU_CHECK_KERNEL
      auto& changed = host_npt_changed;
      changed.resize(het_npt ? box.batch_count : 1);
      flags.copy_to_host(changed.data(), changed.size());
      for (int b = 0; b < static_cast<int>(changed.size()); ++b) {
        if (changed[b] == 1) npt_active_list.push_back(b);
      }
      active_count = static_cast<int>(npt_active_list.size());
      if (!het_npt) {
        rebuild_all = active_count > 0;
      } else {
        rebuild_all = active_count == box.batch_count;
        // Advance the reference cell only alongside the corresponding reference positions.
        if (active_count && !rebuild_all) {
          box_snapshot.save(box, changed.data());
          if (compact_lane_layout_valid(box)) {
            if (active_lanes.size() != static_cast<size_t>(box.batch_count))
              active_lanes.resize(box.batch_count);
            active_lanes.copy_from_host(npt_active_list.data(), active_count);
          }
        }
      }
    }
  } else if (!rebuild_all) {
    active_count = check_atom_distance(box, x, y, z);
  }
  if (rebuild_all && (!box.batch_mode || !box.npt_batch || npt_reuse)) {
    box_snapshot.save(box);
    previous_batch_count = box.batch_mode ? box.batch_count : 0;
    previous_candidate_mask = box.candidate_lane_mask != nullptr;
    previous_candidate_fallback = box.candidate_overflow_fallback;
    cell_cache.snapshot.boxes.clear();
  } else if (!box.batch_mode || (box.npt_batch && !npt_reuse)) {
    previous_batch_count = 0;
  }
  previous_npt_reuse = npt_reuse;
  if (rebuild_all || active_count) {
    const int* flags = rebuild_all || box.batch_count == 1 ? nullptr : rebuild_lane.data();
    const int* compact_lanes = nullptr;
    int active_stride = 0;
    const bool can_compact = compact_lane_supported(box) || (npt_reuse && het_npt && compact_lane_layout_valid(box));
    if (flags && can_compact && active_count < box.batch_count) {
      active_stride = compact_lane_stride(box, N);
      if (active_stride && static_cast<long long>(active_count) * active_stride < N)
        compact_lanes = active_lanes.data();
    }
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
      flags,
      &lane_cell_info,
      compact_lanes,
      active_count,
      &scan_storage,
      &cell_cache, active_stride, skip_sort);

    if (!compact_lanes) active_stride = N / box.batch_count;
    const int update_atoms = compact_lanes ? active_count * active_stride : N;
    gpu_update_xyz0<<<(update_atoms - 1) / 128 + 1, 128>>>(
      N, 
      x, 
      y, 
      z, 
      x0.data(), 
      y0.data(), 
      z0.data(), flags, active_stride, box.batch_atom_lane, compact_lanes, active_count, box.batch_atom_lane ? box.batch_lane_offsets_device : nullptr);
    GPU_CHECK_KERNEL
    if (active_count || rebuild_all) {
      CHECK(gpuMemset(distance_count.data(), 0, distance_count.size() * sizeof(int)));
      if (box.batch_count > 1)
        CHECK(gpuMemset(rebuild_lane.data(), 0, sizeof(int) * box.batch_count));
    }
  }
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

void Neighbor::initialize(const double rc, const int num_atoms, const int num_neighbors, bool exact_capacity)
{
  const double rc_plus_skin = rc + skin;
  const int MN = exact_capacity ? num_neighbors : num_neighbors * rc_plus_skin * rc_plus_skin * rc_plus_skin / (rc * rc * rc);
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

size_t Neighbor::estimated_bytes(int capacity) const
{
  const size_t n = NN.size();
  const size_t scratch = (cell_count.size() + cell_count_sum.size() + cell_contents.size() +
    rebuild_lane.size() + active_lanes.size()) * sizeof(int) +
    lane_cell_info.size() * sizeof(BatchCellInfo) + scan_storage.size() + npt_transforms.size() * sizeof(double);
  return n * (static_cast<size_t>(capacity) * sizeof(int) + sizeof(int) + 3 * sizeof(double)) +
    scratch + scratch / 4 + 64 * 1024;
}

NeighborManager::NeighborManager()
{
  neighbors.emplace_back(new Neighbor());
  requirement.rc = 0.0;
  requirement.skin = 0.0;
  requirement.num_atoms = 0;
  requirement.capacity = 0;
  initialized = false;
}

void NeighborManager::initialize(const double rc, const int num_atoms, const int num_neighbors)
{
  neighbors.clear();
  neighbors.emplace_back(new Neighbor());
  active_slot = 0;
  slot_budget = 0;
  slot_budget_ready = slot_budget_reported = false;
  neighbors[0]->initialize(rc, num_atoms, num_neighbors);
  requirement.rc = rc;
  requirement.skin = neighbors[0]->get_skin();
  requirement.num_atoms = num_atoms;
  requirement.capacity = neighbors[0]->get_capacity();
  initialized = true;
}

void NeighborManager::update(
  Box& box,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position_per_atom,
  bool allow_npt_reuse, bool skip_sort)
{
  const int logical_slot = std::max(0, box.neighbor_slot);
  if (logical_slot == 0) {
    active_slot = 0;
    neighbors[0]->find_neighbor_global(requirement.rc, box, type, position_per_atom, allow_npt_reuse, skip_sort);
    return;
  }
  if (!slot_budget_ready) {
    size_t free_bytes = 0, total_bytes = 0;
#ifdef USE_HIP
    const bool ok = hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess;
#else
    const bool ok = cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess;
#endif
    const size_t reserve = 64ULL * 1024 * 1024;
    slot_budget = ok && free_bytes > reserve ? std::min<size_t>(256ULL * 1024 * 1024, (free_bytes - reserve) / 4) : 0;
    slot_budget_ready = true;
  }
  const size_t slot_bytes = neighbors[0]->estimated_bytes(requirement.capacity);
  const size_t max_extra = slot_budget / slot_bytes;
  while (neighbors.size() > max_extra + 1) neighbors.pop_back();
  const int slot = static_cast<size_t>(logical_slot) <= max_extra ? logical_slot : 0;
  if (slot == 0 && !slot_budget_reported) {
    printf("PIMD neighbor slots: memory budget reached; using a shared fallback slot.\n");
    slot_budget_reported = true;
  }
  while (slot >= static_cast<int>(neighbors.size())) {
    std::unique_ptr<Neighbor> nb(new Neighbor());
    nb->initialize(requirement.rc, requirement.num_atoms, requirement.capacity, true);
    neighbors.push_back(std::move(nb));
  }
  active_slot = slot;
  neighbors[active_slot]->find_neighbor_global(requirement.rc, box, type, position_per_atom, allow_npt_reuse, skip_sort);
}

const GPU_Vector<int>& NeighborManager::get_candidate_NN() const
{
  return neighbors[active_slot]->NN;
}

const GPU_Vector<int>& NeighborManager::get_candidate_NL() const
{
  return neighbors[active_slot]->NL;
}

void NeighborManager::set_candidate_capacity(const int capacity)
{
  if (slot_budget_ready) {
    const size_t max_extra = slot_budget / neighbors[0]->estimated_bytes(capacity);
    while (neighbors.size() > max_extra + 1) neighbors.pop_back();
    if (active_slot >= static_cast<int>(neighbors.size())) active_slot = 0;
  }
  for (auto& nb : neighbors) {
    nb->NL.resize(static_cast<size_t>(requirement.num_atoms) * capacity);
    nb->invalidate();
  }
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
  neighbors[active_slot]->find_local_neighbor_from_global(rc, box, position_per_atom, NN_local, NL_local);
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

