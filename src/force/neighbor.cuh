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
#include "model/box.cuh"
#include "model/group.cuh"
#include "utilities/gpu_vector.cuh"
#include <memory>
#include <vector>

struct BatchBoxSnapshot
{
  struct Geometry {
    double cpu_h[18];
    float float_h[18];
    int pbc_x, pbc_y, pbc_z;
    bool is_orthogonal;
  };
  std::vector<Geometry> boxes;
  std::vector<int> offsets;
  bool heterogeneous = false;
  bool matches(const Box& box) const
  {
    const bool het = box.batch_boxes_host != nullptr;
    const int count = het ? box.batch_count : 1;
    if (heterogeneous != het || boxes.size() != static_cast<size_t>(count)) return false;
    for (int b = 0; b < count; ++b) {
      const Box& a = het ? box.batch_boxes_host[b] : box;
      const Geometry& old = boxes[b];
      if (a.pbc_x != old.pbc_x || a.pbc_y != old.pbc_y || a.pbc_z != old.pbc_z ||
          a.is_orthogonal != old.is_orthogonal) return false;
      for (int i = 0; i < 18; ++i)
        if (a.cpu_h[i] != old.cpu_h[i] || a.float_h[i] != old.float_h[i]) return false;
    }
    const int offset_count = box.batch_lane_offsets_host ? box.batch_count + 1 : 0;
    if (offsets.size() != static_cast<size_t>(offset_count)) return false;
    for (int i = 0; i < offset_count; ++i)
      if (offsets[i] != box.batch_lane_offsets_host[i]) return false;
    return true;
  }
  void save(const Box& box, const int* changed = nullptr)
  {
    heterogeneous = box.batch_boxes_host != nullptr;
    const int count = heterogeneous ? box.batch_count : 1;
    boxes.resize(count);
    for (int b = 0; b < count; ++b) {
      if (changed && !changed[b]) continue;
      const Box& source = heterogeneous ? box.batch_boxes_host[b] : box;
      Geometry& dest = boxes[b];
      for (int i = 0; i < 18; ++i) {
        dest.cpu_h[i] = source.cpu_h[i];
        dest.float_h[i] = source.float_h[i];
      }
      dest.pbc_x = source.pbc_x;
      dest.pbc_y = source.pbc_y;
      dest.pbc_z = source.pbc_z;
      dest.is_orthogonal = source.is_orthogonal;
    }
    offsets.clear();
    if (box.batch_lane_offsets_host)
      offsets.assign(box.batch_lane_offsets_host, box.batch_lane_offsets_host + box.batch_count + 1);
  }
};

struct BatchCellInfo
{
  int nx;
  int ny;
  int nz;
  int cell_offset;
};

struct BatchCellCache
{
  BatchBoxSnapshot snapshot;
  double rc = 0.0;
  int cells = 0;
};

void find_cell_list(
  const double rc,
  const int* num_bins,
  Box& box,
  const GPU_Vector<double>& position_per_atom,
  GPU_Vector<int>& cell_count,
  GPU_Vector<int>& cell_count_sum,
  GPU_Vector<int>& cell_contents,
  GPU_Vector<BatchCellInfo>* lane_cell_info = nullptr,
  const int* active_lanes = nullptr,
  int active_count = 0,
  GPU_Vector<char>* scan_storage = nullptr,
  BatchCellCache* cell_cache = nullptr,
  int active_stride = 0);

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
  const int* rebuild_lane = nullptr,
  GPU_Vector<BatchCellInfo>* lane_cell_info = nullptr,
  const int* active_lanes = nullptr,
  int active_count = 0,
  GPU_Vector<char>* scan_storage = nullptr,
  BatchCellCache* cell_cache = nullptr,
  int active_stride = 0, bool skip_sort = false);

// For ILP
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
  GPU_Vector<int>& big_ilp_NL);

// for SW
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
  GPU_Vector<int>& NL);

static __device__ void get_neighbor_cell_offset_range(
  const int pbc, const int num_bins, int& begin, int& end, const int center = 0)
{
  if (pbc) {
    const int count = num_bins < 5 ? num_bins : 5;
    begin = -(count / 2);
    end = begin + count;
  } else {
    begin = max(-2, -center);
    end = min(3, num_bins - center);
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
  int& cell_id_x,
  int& cell_id_y,
  int& cell_id_z,
  int& cell_id)
{
  const double sx = box.cpu_h[9] * x + box.cpu_h[10] * y + box.cpu_h[11] * z;
  const double sy = box.cpu_h[12] * x + box.cpu_h[13] * y + box.cpu_h[14] * z;
  const double sz = box.cpu_h[15] * x + box.cpu_h[16] * y + box.cpu_h[17] * z;
  cell_id_x = floor(sx * box.thickness_x * rc_inv);
  cell_id_y = floor(sy * box.thickness_y * rc_inv);
  cell_id_z = floor(sz * box.thickness_z * rc_inv);

  // Open faces collect out-of-box atoms in the nearest edge cell.
  if (!box.pbc_x) cell_id_x = min(nx - 1, max(0, cell_id_x));
  if (!box.pbc_y) cell_id_y = min(ny - 1, max(0, cell_id_y));
  if (!box.pbc_z) cell_id_z = min(nz - 1, max(0, cell_id_z));
  while (cell_id_x < 0)
    cell_id_x += nx;
  while (cell_id_x >= nx)
    cell_id_x -= nx;
  while (cell_id_y < 0)
    cell_id_y += ny;
  while (cell_id_y >= ny)
    cell_id_y -= ny;
  while (cell_id_z < 0)
    cell_id_z += nz;
  while (cell_id_z >= nz)
    cell_id_z -= nz;
  cell_id = cell_id_x + nx * cell_id_y + nx * ny * cell_id_z;
}

static __device__ inline int compact_batch_atom(int index, int stride, const int* lanes, const int* offsets)
{
  const int lane = lanes[index / stride], local = index % stride;
  if (offsets && local >= offsets[lane + 1] - offsets[lane]) return -1;
  return (offsets ? offsets[lane] : lane * stride) + local;
}

// The rank-based sort requires unique atom indices in each neighbor list.
static __global__ void gpu_sort_neighbor_list(
  const int N,
  const int* NN,
  int* NL,
  const int* rebuild_lane = nullptr,
  int lane_size = 0,
  const int* atom_lane = nullptr,
  const int* active_lanes = nullptr,
  const int* offsets = nullptr)
{
  const int bid = active_lanes ? compact_batch_atom(blockIdx.x, lane_size, active_lanes, offsets) : blockIdx.x;
  if (bid < 0) return;
  if (rebuild_lane) {
    const int lane = atom_lane ? atom_lane[bid] : (bid / lane_size);
    if (!rebuild_lane[lane]) return;
  }
  int tid = threadIdx.x;
  int neighbor_number = NN[bid];
  extern __shared__ int atom_index_copy[];

  for (int i = tid; i < neighbor_number; i += blockDim.x) {
    atom_index_copy[i] = NL[static_cast<size_t>(N) * i + bid];
  }
  __syncthreads();

  for (int i = tid; i < neighbor_number; i += blockDim.x) {
    int atom_index = atom_index_copy[i];
    int count = 0;
    for (int j = 0; j < neighbor_number; ++j) {
      if (atom_index > atom_index_copy[j]) {
        count++;
      }
    }
    NL[static_cast<size_t>(N) * count + bid] = atom_index;
  }
}

class Neighbor
{
public:
  ~Neighbor();
  GPU_Vector<int> NN, NL; // global neighbor list
  void initialize(const double rc, const int num_atoms, const int num_neighbors, bool exact_capacity = false);
  void invalidate() { force_rebuild = true; }
  double get_skin() const;
  int get_capacity() const;
  size_t estimated_bytes(int capacity) const;
  void find_neighbor_global(
    const double rc,
    Box& box, 
    const GPU_Vector<int>& type, 
    const GPU_Vector<double>& position_per_atom,
    bool allow_npt_reuse = false, bool skip_sort = false);
  void find_local_neighbor_from_global(
    const double rc,
    Box& box, 
    const GPU_Vector<double>& position_per_atom,
    GPU_Vector<int>& NN_local,
    GPU_Vector<int>& NL_local);

private:
  double skin = 1.0;              // skin distance
  GPU_Vector<int> distance_count;
  int* host_distance_count = nullptr;
  GPU_Vector<char> scan_storage;
  BatchCellCache cell_cache;
  BatchBoxSnapshot box_snapshot;
  GPU_Vector<double> npt_transforms;
  std::vector<double> host_npt_transforms;
  std::vector<int> host_npt_changed, host_npt_active;
  bool force_rebuild = false;
  bool previous_npt_reuse = false;
  bool previous_skip_sort = false;
  int previous_batch_count = 0;
  bool previous_candidate_mask = false;
  bool previous_candidate_fallback = false;
  GPU_Vector<int> rebuild_lane;
  GPU_Vector<int> active_lanes;
  GPU_Vector<BatchCellInfo> lane_cell_info;
  GPU_Vector<int> cell_count;     // for cell list
  GPU_Vector<int> cell_count_sum; // for cell list
  GPU_Vector<int> cell_contents;  // for cell list
  GPU_Vector<double> x0, y0, z0;  // for checking atom distance
  int check_atom_distance(Box& box, const double* x, const double* y, const double* z);
};

struct NeighborRequirement
{
  double rc;
  double skin;
  int num_atoms;
  int capacity;
};

class NeighborManager
{
public:
  NeighborManager();
  void initialize(const double rc, const int num_atoms, const int num_neighbors);
  void update(
    Box& box,
    const GPU_Vector<int>& type,
    const GPU_Vector<double>& position_per_atom,
    bool allow_npt_reuse = false, bool skip_sort = false);
  const GPU_Vector<int>& get_candidate_NN() const;
  const GPU_Vector<int>& get_candidate_NL() const;
  void set_candidate_capacity(const int capacity);
  void find_local_neighbor(
    const double rc,
    Box& box,
    const GPU_Vector<double>& position_per_atom,
    GPU_Vector<int>& NN_local,
    GPU_Vector<int>& NL_local);
  double get_supported_cutoff() const;
  double get_skin() const { return neighbors[active_slot]->get_skin(); }
  void check_cutoff(const double requested_cutoff) const;

private:
  std::vector<std::unique_ptr<Neighbor>> neighbors;
  int active_slot = 0;
  size_t slot_budget = 0;
  bool slot_budget_ready = false;
  bool slot_budget_reported = false;
  NeighborRequirement requirement;
  bool initialized;
};
