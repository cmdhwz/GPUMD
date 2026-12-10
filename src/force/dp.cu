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
The class dealing with the Deep Potential(DP).
------------------------------------------------------------------------------*/

#ifdef USE_DEEPMD
#include "dp.cuh"
#include "neighbor.cuh"
#include "model/box.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include <thrust/execution_policy.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#ifndef USE_HIP
#include <cub/device/device_scan.cuh>
#endif
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <sstream>
#include <cstring>
#include <climits>
#include "dp_image_geometry.cuh"
#include "dp_type_map.h"

#define BLOCK_SIZE_FORCE 128
#define MAX_NEIGH_NUM_DP 512    // max neighbor number of an atom for DP

DP::DP(const char* filename_dp, int num_atoms, const std::vector<std::string>& settings_types)
{
  // DP setting
  set_dp_coeff();

  // init DP from potential file
  initialize_dp(filename_dp, settings_types);


  // Global neighbor list at rc + skin (Neighbor owns the cell-list and
  // reference-position buffers); MAX_NEIGH_NUM_DP is the rc-cutoff estimate
  // that Neighbor pads by (rc + skin)^3 / rc^3. The per-step rc-filtered list
  // reuses the same column-major (stride N) layout.
  dp_neighbor.initialize(rc, num_atoms, MAX_NEIGH_NUM_DP, true);
  dp_NN_local.resize(num_atoms);
  dp_NL_local.resize(dp_neighbor.NL.size());
  dp_edge_offset.resize(num_atoms);
  dp_position_gpu.resize(static_cast<size_t>(num_atoms) + 1);
  dp_position_gpu_trans.resize(static_cast<size_t>(num_atoms) * 3);
  dp_atom_energy_gpu.resize(num_atoms);
  dp_force_rowmajor.resize(static_cast<size_t>(num_atoms) * 3);
  type_cpu.resize(num_atoms);
  e_f_v_gpu.resize(num_atoms * (1 + 3 + 9));    // energy: 1; force: 3; virial: 9

  // init dp neighbor list
  dp_nl.inum = num_atoms;
  dp_nl.ilist.resize(num_atoms);
  dp_nl.numneigh.resize(num_atoms);
  dp_nl.firstneigh.resize(num_atoms);
  dp_nl.neigh_storage.resize(num_atoms * MAX_NEIGH_NUM_DP);
  
  // init ghost lists
  danger_list.resize(num_atoms);
  ghost_count.resize(num_atoms);
  ghost_sum.resize(num_atoms);
  danger_flag.resize(num_atoms);
}

void DP::set_neighbor_rebuild(const bool value)
{
  neighbor_always_rebuild_ = value;
  dp_neighbor.set_always_rebuild(value);
  if (pimd_batch_data_) {
    for (auto& bead : pimd_batch_data_->beads) {
      bead->set_always_rebuild(value);
    }
  }
}

void DP::set_pimd_batch_profile(const bool enabled)
{
  pimd_batch_profile_enabled_ = enabled;
}

void DP::set_pimd_batch_source_count_options(
  const bool use_neighbor_counts, const bool validate_counts)
{
  pimd_batch_use_neighbor_source_counts_ = use_neighbor_counts;
  pimd_batch_validate_source_counts_ = validate_counts;
}

void DP::set_pimd_batch_edge_fill_4_threads(const bool enabled)
{
  pimd_batch_edge_fill_4_threads_ = enabled;
}

void DP::reset_pimd_batch_timing()
{
  if (pimd_batch_data_) {
    pimd_batch_data_->timing = {};
  }
  if (image_graph_data_) {
    auto& d = *image_graph_data_;
    d.calls = d.edges_sum = 0; d.edges_max = 0;
    d.graph_seconds = d.inference_seconds = d.scatter_seconds = 0;
  }
}

void DP::print_pimd_batch_timing() const
{
  printf(
    "DP PIMD batch stage timing (synchronized wall time; fine graph breakdown adds GPU synchronization):\n");
  if (image_graph_data_ && image_graph_data_->calls) {
    const auto& d = *image_graph_data_;
    printf("    explicit-image batch: %lld calls, edges average %g, maximum %d; graph %g s, inference %g s, scatter %g s.\n",
      d.calls, static_cast<double>(d.edges_sum) / d.calls, d.edges_max,
      d.graph_seconds, d.inference_seconds, d.scatter_seconds);
  }
  if (!pimd_batch_data_) {
    if (image_graph_data_ && image_graph_data_->calls) return;
    printf("    no batch force calls.\n");
    return;
  }

  const auto print_stage = [](const char* name, const double seconds, const long long calls) {
    const double milliseconds_per_call =
      calls > 0 ? 1000.0 * seconds / calls : 0.0;
    printf("        %s = %g s (%g ms/force call).\n", name, seconds, milliseconds_per_call);
  };
  const PIMD_Batch_Stage_Timing& timing = pimd_batch_data_->timing;
  printf("    profiled interval (%lld force calls):\n", timing.calls);
  print_stage("global neighbor check/rebuild", timing.neighbor_global, timing.calls);
  print_stage("local filter", timing.local_filter, timing.calls);
  print_stage("edge count and host return", timing.edge_count, timing.calls);
  print_stage("canonical graph construction", timing.canonical_graph, timing.calls);
  printf("        canonical graph breakdown (included above):\n");
  print_stage(
    "buffer growth, metadata, clear, and nodes",
    timing.canonical_graph_buffer_meta_nodes,
    timing.calls);
  print_stage("edge fill", timing.canonical_graph_edge_fill, timing.calls);
  print_stage(
    "source scan and rows",
    timing.canonical_graph_source_scan_rows,
    timing.calls);
  print_stage(
    "source order and guard",
    timing.canonical_graph_source_order_guard,
    timing.calls);
  print_stage("DeePMD inference", timing.deepmd_inference, timing.calls);
  printf("        DeePMD inference breakdown (included above):\n");
  print_stage("API call wall time", timing.deepmd_api_call, timing.calls);
  print_stage(
    "post-return GPU wait",
    timing.deepmd_post_return_gpu_wait,
    timing.calls);
  print_stage("output scatter", timing.scatter, timing.calls);
  const double average_edges =
    timing.calls > 0 ? static_cast<double>(timing.total_edges_sum) / timing.calls : 0.0;
  printf(
    "    canonical graph edges: average = %g, maximum = %d per force call.\n",
    average_edges,
    timing.total_edges_max);
  printf("        global neighbor subtotals (included above):\n");
  print_stage("pointer setup", timing.neighbor_pointer_setup, timing.calls);
  print_stage("distance check", timing.neighbor_distance_check, timing.calls);
  print_stage("flag transfer", timing.neighbor_flag_transfer, timing.calls);
  print_stage("rebuild/update", timing.neighbor_rebuild, timing.calls);
  printf("            bead rebuilds = %lld.\n", timing.neighbor_rebuild_beads);
}

bool DP::can_compute_pimd_batch(
  Box& box, const int number_of_atoms, const int number_of_beads)
{
  if (
    !deep_pot.supports_canonical_graph_gpu_batch_v2() || deep_pot.canonical_graph_requires_halo() ||
    (!frame_virial_requested_ && !deep_pot.supports_atomic_virial()) || number_of_atoms <= 0 ||
    number_of_beads < 2) {
    return false;
  }

  return number_of_beads <= 65535 &&
    static_cast<size_t>(number_of_atoms) * number_of_beads <= INT_MAX / 9;
}

void DP::initialize_dp(const char* filename_dp, const std::vector<std::string>& settings_types)
{
  reset_frame_geometry_cache();
  int num_gpus;
  CHECK(gpuGetDeviceCount(&num_gpus));
  printf("\nInitialize deep potential by the file: %s and %d gpu(s).\n\n", filename_dp, num_gpus);
  deep_pot.init(filename_dp, 0);
  rc = deep_pot.cutoff();
  int numb_types = deep_pot.numb_types();
  const auto pair_keep = deep_pot.get_pair_exclude_table();
  if (!pair_keep.empty()) {
    dp_pair_stride_ = numb_types + 1;
    if (pair_keep.size() != static_cast<size_t>(dp_pair_stride_ * dp_pair_stride_)) {
      PRINT_INPUT_ERROR("Invalid DeePMD pair exclusion table size.");
    }
    dp_pair_keep_.resize(pair_keep.size());
    dp_pair_keep_.copy_from_host(pair_keep.data());
  }
  int numb_types_spin = deep_pot.numb_types_spin();
  int dim_fparam = deep_pot.dim_fparam();
  int dim_aparam = deep_pot.dim_aparam();

  std::vector<std::string> type_map;
  std::string type_map_str;
  deep_pot.get_type_map(type_map_str);
  // convert the string to a vector of strings
  std::istringstream iss(type_map_str);
  std::string type_name;
  while (iss >> type_name) {
    type_map.push_back(type_name);
  }
  const std::string map_error = dp_type_map_error(settings_types, type_map, numb_types);
  if (!map_error.empty()) PRINT_INPUT_ERROR(map_error.c_str());

  printf("---------------------------------------------------------------\n");
  printf("  ++ cutoff: %f ++ \n", rc);
  printf("  ++ numb_types: %d ++ \n", numb_types);
  printf("  ++ numb_types_spin: %d ++ \n", numb_types_spin);
  printf("  ++ dim_fparam: %d ++ \n", dim_fparam);
  printf("  ++ dim_aparam: %d ++ \n  ++ ", dim_aparam);
  for (const auto& name : type_map)
  {
    printf("%s ", name.c_str());
  }
  printf("++\n---------------------------------------------------------------\n");
}

DP::~DP(void)
{
  if (canonical_stream_) {
#ifdef USE_HIP
    CHECK(hipStreamSynchronize(canonical_stream_));
#else
    CHECK(cudaStreamSynchronize(canonical_stream_));
#endif
    CHECK(gpuEventDestroy(canonical_inputs_ready_));
    CHECK(gpuEventDestroy(canonical_outputs_ready_));
    CHECK(gpuStreamDestroy(canonical_stream_));
  }
  if (batch_rebuild_host_) {
#ifdef USE_HIP
    CHECK(hipHostFree(batch_rebuild_host_));
#else
    CHECK(cudaFreeHost(batch_rebuild_host_));
#endif
    batch_rebuild_host_ = nullptr;
  }
}

void DP::set_dp_coeff(void) {
  ener_unit_cvt_factor=1;      // 1.0 / 8.617343e-5;
  dist_unit_cvt_factor=1;      // gpumd: angstrom, dp: angstrom;
  force_unit_cvt_factor=ener_unit_cvt_factor / dist_unit_cvt_factor;
  virial_unit_cvt_factor=1;    // ener_unit_cvt_factor
  single_model = true;
  atom_spin_flag = false;
}

namespace {
static __global__ void dp_position_transpose(
  const double* position,
  double* position_trans,
  int N)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x; // particle index
  if (n1 < N) {
    position_trans[n1 * 3] = position[n1];
    position_trans[n1 * 3 + 1] = position[n1 + N];
    position_trans[n1 * 3 + 2] = position[n1 + 2 * N];
  }
}

// Simplified transpose kernel for fully-periodic path (no ghost atoms to fold back)
static __global__ void transpose_and_update_unit_no_ghost(
  const double* e_f_v_in,
  double* e_out,
  double* f_out,
  double* v_out,
  double e_factor,
  double f_factor,
  double v_factor,
  const int N)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < N) {
    const int f_in_offset = N;
    const int v_in_offset = N * 4;
    e_out[n1] = e_f_v_in[n1] * e_factor;

    double fx = e_f_v_in[f_in_offset + n1 * 3];
    double fy = e_f_v_in[f_in_offset + n1 * 3 + 1];
    double fz = e_f_v_in[f_in_offset + n1 * 3 + 2];

    f_out[n1] = fx * f_factor;
    f_out[n1 + N] = fy * f_factor;
    f_out[n1 + N * 2] = fz * f_factor;

    // virial layout from DeePMD atomic virial (same convention as old path):
    // Index mapping: xx=0, yy=4, zz=8, xy=3, xz=6, yz=7, yx=1, zx=2, zy=5
    double vxx = e_f_v_in[v_in_offset + n1 * 9]     * v_factor;
    double vyy = e_f_v_in[v_in_offset + n1 * 9 + 4] * v_factor;
    double vzz = e_f_v_in[v_in_offset + n1 * 9 + 8] * v_factor;
    double vxy = e_f_v_in[v_in_offset + n1 * 9 + 3] * v_factor;
    double vxz = e_f_v_in[v_in_offset + n1 * 9 + 6] * v_factor;
    double vyz = e_f_v_in[v_in_offset + n1 * 9 + 7] * v_factor;
    double vyx = e_f_v_in[v_in_offset + n1 * 9 + 1] * v_factor;
    double vzx = e_f_v_in[v_in_offset + n1 * 9 + 2] * v_factor;
    double vzy = e_f_v_in[v_in_offset + n1 * 9 + 5] * v_factor;

    // GPUMD virial_per_atom layout (SoA): xx, yy, zz, xy, xz, yz, yx, zx, zy
    v_out[n1]         = vxx;
    v_out[n1 + N]     = vyy;
    v_out[n1 + N * 2] = vzz;
    v_out[n1 + N * 3] = vxy;
    v_out[n1 + N * 4] = vxz;
    v_out[n1 + N * 5] = vyz;
    v_out[n1 + N * 6] = vyx;
    v_out[n1 + N * 7] = vzx;
    v_out[n1 + N * 8] = vzy;
  }
}

// force and virial need transpose from dp to gpumd
// TODO: use share memory to speed up
static __global__ void transpose_and_update_unit(
  const double* e_f_v_in,
  double* e_out,
  double* f_out,
  double* v_out,
  double* f_ghost_in,
  double* v_ghost_in,
  int* danger_list,
  int* ghost_id_map,
  double e_factor,
  double f_factor,
  double v_factor,
  const int N,
  const int ndanger,
  const int nghost,
  const int max_ghost_num_each_danger)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x; // particle index
  if (n1 < N) {
    const int f_in_offset = N;
    const int v_in_offset = N * 4;
    e_out[n1] = e_f_v_in[n1] * e_factor;

    double fx = e_f_v_in[f_in_offset + n1 * 3];
    double fy = e_f_v_in[f_in_offset + n1 * 3 + 1];
    double fz = e_f_v_in[f_in_offset + n1 * 3 + 2];

    // save virial
    // xx xy xz    0 3 4
    // yx yy yz    6 1 5
    // zx zy zz    7 8 2
    double vxx = e_f_v_in[v_in_offset + n1 * 9] * v_factor;
    double vyy = e_f_v_in[v_in_offset + n1 * 9 + 4] * v_factor;
    double vzz = e_f_v_in[v_in_offset + n1 * 9 + 8] * v_factor;
    double vxy = e_f_v_in[v_in_offset + n1 * 9 + 3] * v_factor;
    double vxz = e_f_v_in[v_in_offset + n1 * 9 + 6] * v_factor;
    double vyz = e_f_v_in[v_in_offset + n1 * 9 + 7] * v_factor;
    double vyx = e_f_v_in[v_in_offset + n1 * 9 + 1] * v_factor;
    double vzx = e_f_v_in[v_in_offset + n1 * 9 + 2] * v_factor;
    double vzy = e_f_v_in[v_in_offset + n1 * 9 + 5] * v_factor;
    int ghost_idx = danger_list[n1];
    if (ghost_idx != -1) {
      for (int i = 0; i < max_ghost_num_each_danger; ++i) {
        int ghost_id = ghost_id_map[ghost_idx + ndanger * i];
        if (ghost_id != -1) {
          ghost_id -= N;
          if ((unsigned int) ghost_id < (unsigned int) nghost) {
            fx += f_ghost_in[ghost_id * 3];
            fy += f_ghost_in[ghost_id * 3 + 1];
            fz += f_ghost_in[ghost_id * 3 + 2];

            vxx +=  v_ghost_in[ghost_id * 9];
            vyy +=  v_ghost_in[ghost_id * 9 + 4];
            vzz +=  v_ghost_in[ghost_id * 9 + 8];
            vxy +=  v_ghost_in[ghost_id * 9 + 3];
            vxz +=  v_ghost_in[ghost_id * 9 + 6];
            vyz +=  v_ghost_in[ghost_id * 9 + 7];
            vyx +=  v_ghost_in[ghost_id * 9 + 1];
            vzx +=  v_ghost_in[ghost_id * 9 + 2];
            vzy +=  v_ghost_in[ghost_id * 9 + 5];
          }
        }
      }
    }
    f_out[n1] = fx * f_factor;            // fx
    f_out[n1 + N] = fy * f_factor;        // fy
    f_out[n1 + N * 2] = fz * f_factor;    // fz

    v_out[n1] = vxx * v_factor;
    v_out[n1 + N] = vyy * v_factor;
    v_out[n1 + N * 2] = vzz * v_factor;
    v_out[n1 + N * 3] = vxy * v_factor;
    v_out[n1 + N * 4] = vxz * v_factor;
    v_out[n1 + N * 5] = vyz * v_factor;
    v_out[n1 + N * 6] = vyx * v_factor;
    v_out[n1 + N * 7] = vzx * v_factor;
    v_out[n1 + N * 8] = vzy * v_factor;
  }
}

static __host__ __device__ double get_dp_padding_fraction(
  const int pbc, const double rc, const double thickness)
{
  return (pbc == 1 && thickness > 0.0) ? rc / thickness : 0.0;
}

static __host__ __device__ void get_fractional_position(
  const Box& box,
  const double x,
  const double y,
  const double z,
  double& sx,
  double& sy,
  double& sz)
{
  sx = box.cpu_h[9] * x + box.cpu_h[10] * y + box.cpu_h[11] * z;
  sy = box.cpu_h[12] * x + box.cpu_h[13] * y + box.cpu_h[14] * z;
  sz = box.cpu_h[15] * x + box.cpu_h[16] * y + box.cpu_h[17] * z;

  if (box.pbc_x == 1) sx -= floor(sx);
  if (box.pbc_y == 1) sy -= floor(sy);
  if (box.pbc_z == 1) sz -= floor(sz);
}

static __device__ void get_ghost_shift_bounds(
  const int pbc,
  const double s,
  const double padding,
  int& min_shift,
  int& max_shift)
{
  if (pbc == 1) {
    min_shift = static_cast<int>(ceil(-padding - s));
    max_shift = static_cast<int>(floor(1.0 + padding - s));
  } else {
    min_shift = 0;
    max_shift = 0;
  }
}

static __host__ int get_max_ghost_num_each_danger(const Box& box, const double rc)
{
  const double thickness[3] = {box.thickness_x, box.thickness_y, box.thickness_z};
  const int pbc[3] = {box.pbc_x, box.pbc_y, box.pbc_z};
  int max_num_images = 1;
  for (int d = 0; d < 3; ++d) {
    int max_num_shifts = 1;
    if (pbc[d] == 1 && thickness[d] > 0.0) {
      const double padding = rc / thickness[d];
      max_num_shifts = static_cast<int>(floor(1.0 + 2.0 * padding)) + 2;
    }
    max_num_images *= max_num_shifts;
  }
  return max_num_images - 1;
}

static __host__ __device__ void get_padded_position(
  const Box& box,
  const double rc,
  const double x,
  const double y,
  const double z,
  const int shift_x,
  const int shift_y,
  const int shift_z,
  double& px,
  double& py,
  double& pz)
{
  const double padding_x = get_dp_padding_fraction(box.pbc_x, rc, box.thickness_x);
  const double padding_y = get_dp_padding_fraction(box.pbc_y, rc, box.thickness_y);
  const double padding_z = get_dp_padding_fraction(box.pbc_z, rc, box.thickness_z);
  const double offset_x = shift_x + padding_x;
  const double offset_y = shift_y + padding_y;
  const double offset_z = shift_z + padding_z;

  px = x + box.cpu_h[0] * offset_x + box.cpu_h[1] * offset_y + box.cpu_h[2] * offset_z;
  py = y + box.cpu_h[3] * offset_x + box.cpu_h[4] * offset_y + box.cpu_h[5] * offset_z;
  pz = z + box.cpu_h[6] * offset_x + box.cpu_h[7] * offset_y + box.cpu_h[8] * offset_z;
}

static void create_dp_ghost_box(const Box& box, const double rc, Box& box_ghost)
{
  const double padding_x = get_dp_padding_fraction(box.pbc_x, rc, box.thickness_x);
  const double padding_y = get_dp_padding_fraction(box.pbc_y, rc, box.thickness_y);
  const double padding_z = get_dp_padding_fraction(box.pbc_z, rc, box.thickness_z);
  const double scale_x = 1.0 + 2.0 * padding_x;
  const double scale_y = 1.0 + 2.0 * padding_y;
  const double scale_z = 1.0 + 2.0 * padding_z;

  box_ghost.pbc_x = 0;
  box_ghost.pbc_y = 0;
  box_ghost.pbc_z = 0;

  box_ghost.cpu_h[0] = box.cpu_h[0] * scale_x;
  box_ghost.cpu_h[3] = box.cpu_h[3] * scale_x;
  box_ghost.cpu_h[6] = box.cpu_h[6] * scale_x;

  box_ghost.cpu_h[1] = box.cpu_h[1] * scale_y;
  box_ghost.cpu_h[4] = box.cpu_h[4] * scale_y;
  box_ghost.cpu_h[7] = box.cpu_h[7] * scale_y;

  box_ghost.cpu_h[2] = box.cpu_h[2] * scale_z;
  box_ghost.cpu_h[5] = box.cpu_h[5] * scale_z;
  box_ghost.cpu_h[8] = box.cpu_h[8] * scale_z;

  box_ghost.get_inverse();
  box_ghost.set_is_orthogonal();
}

static void set_deepmd_box(const Box& box, std::vector<double>& dp_box)
{
  dp_box[0] = box.cpu_h[0];
  dp_box[1] = box.cpu_h[3];
  dp_box[2] = box.cpu_h[6];
  dp_box[3] = box.cpu_h[1];
  dp_box[4] = box.cpu_h[4];
  dp_box[5] = box.cpu_h[7];
  dp_box[6] = box.cpu_h[2];
  dp_box[7] = box.cpu_h[5];
  dp_box[8] = box.cpu_h[8];
}

static __global__ void calc_ghost_atom_number_each_atom(
  const int N,
  const double rc,
  const double* x,
  const double* y,
  const double* z,
  int* ghost_count,
  int* danger_flag,
  const Box box)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x; // particle index
  if (n1 < N) {
    double x1 = x[n1];
    double y1 = y[n1];
    double z1 = z[n1];
    double sx, sy, sz;
    get_fractional_position(box, x1, y1, z1, sx, sy, sz);

    const double padding_x = get_dp_padding_fraction(box.pbc_x, rc, box.thickness_x);
    const double padding_y = get_dp_padding_fraction(box.pbc_y, rc, box.thickness_y);
    const double padding_z = get_dp_padding_fraction(box.pbc_z, rc, box.thickness_z);
    int min_x, max_x, min_y, max_y, min_z, max_z;
    get_ghost_shift_bounds(box.pbc_x, sx, padding_x, min_x, max_x);
    get_ghost_shift_bounds(box.pbc_y, sy, padding_y, min_y, max_y);
    get_ghost_shift_bounds(box.pbc_z, sz, padding_z, min_z, max_z);

    const int nghost =
      (max_x - min_x + 1) * (max_y - min_y + 1) * (max_z - min_z + 1) - 1;
    ghost_count[n1] = nghost;
    danger_flag[n1] = nghost != 0;
  }
}

// this function calculates ghost atom number for each atom and then reduces on device
static int calc_ghost_atom_number(
  const int block_size,
  const int grid_size,
  const int N,
  const double rc,
  const double* position,
  int* ghost_count,
  int* danger_flag,
  const Box& box)
{
  calc_ghost_atom_number_each_atom<<<grid_size, block_size>>>(
    N,
    rc,
    position,
    position + N,
    position + 2 * N,
    ghost_count,
    danger_flag,
    box);
  GPU_CHECK_KERNEL

  return thrust::reduce(
    thrust::device,
    ghost_count,
    ghost_count + N,
    0,
    thrust::plus<int>());
}

static __global__ void create_ghost_map(
  const int N,
  const int nghost,
  const int ndanger,
  const double rc,
  const int* ghost_count,
  const int* ghost_sum,
  int* danger_list,
  int* ghost_id_map,
  int* type_ghost,
  const int* type,
  const double* x,
  const double* y,
  const double* z,
  double* dp_position,
  Box box,
  const int max_ghost_num_each_danger)
{
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < N) {
    double x1 = x[n1];
    double y1 = y[n1];
    double z1 = z[n1];
    int nall = N + nghost;
    int nall_2 = nall * 2;

    double px, py, pz;
    get_padded_position(box, rc, x1, y1, z1, 0, 0, 0, px, py, pz);
    dp_position[n1] = px;
    dp_position[n1 + nall] = py;
    dp_position[n1 + nall_2] = pz;
    type_ghost[n1] = type[n1];
    if (ghost_count[n1] == 0) {
      danger_list[n1] = -1;
      return;
      // TODO: may use less threads? use more memory to save messages
    }
    int ghost_id = N + ghost_sum[n1];
    int ghost_idx = danger_list[n1];

    double sx, sy, sz;
    get_fractional_position(box, x1, y1, z1, sx, sy, sz);
    const double padding_x = get_dp_padding_fraction(box.pbc_x, rc, box.thickness_x);
    const double padding_y = get_dp_padding_fraction(box.pbc_y, rc, box.thickness_y);
    const double padding_z = get_dp_padding_fraction(box.pbc_z, rc, box.thickness_z);
    int min_x, max_x, min_y, max_y, min_z, max_z;
    get_ghost_shift_bounds(box.pbc_x, sx, padding_x, min_x, max_x);
    get_ghost_shift_bounds(box.pbc_y, sy, padding_y, min_y, max_y);
    get_ghost_shift_bounds(box.pbc_z, sz, padding_z, min_z, max_z);

    int ghost_slot = 0;
    for (int iz = min_z; iz <= max_z; ++iz) {
      for (int iy = min_y; iy <= max_y; ++iy) {
        for (int ix = min_x; ix <= max_x; ++ix) {
          if (ix == 0 && iy == 0 && iz == 0) continue;
          if (ghost_slot < max_ghost_num_each_danger) {
            ghost_id_map[ghost_idx + ndanger * ghost_slot] = ghost_id;
          }
          type_ghost[ghost_id] = type[n1];
          get_padded_position(box, rc, x1, y1, z1, ix, iy, iz, px, py, pz);
          dp_position[ghost_id] = px;
          dp_position[ghost_id + nall] = py;
          dp_position[ghost_id + nall_2] = pz;
          ++ghost_id;
          ++ghost_slot;
        }
      }
    }
  }
}

// Periodic cell grids with fewer cells than the five-cell search stencil can
// visit the same wrapped cell more than once.  The global-list sorter ranks
// equal atom indices at the same position, so such duplicates are not
// guaranteed to remain adjacent: colliding writes can leave older valid
// neighbor entries in the intervening slots.  Compact the whole DP-local list
// by atom index before turning it into graph edges.  The GPU-edge path is only
// used when each periodic box thickness exceeds twice the neighbor cutoff, so
// distinct periodic images of the same atom cannot be valid separate edges.
static __device__ void dp_compact_duplicate_neighbors_atom(
  const int N, const int n1, int* NN, int* NL)
{
  const int count = NN[n1];
  int count_unique = 0;
  for (int c = 0; c < count; ++c) {
    const int n2 = NL[static_cast<size_t>(c) * N + n1];
    bool duplicate = false;
    for (int u = 0; u < count_unique; ++u) {
      if (NL[static_cast<size_t>(u) * N + n1] == n2) {
        duplicate = true;
        break;
      }
    }
    if (!duplicate) {
      NL[static_cast<size_t>(count_unique++) * N + n1] = n2;
    }
  }
  NN[n1] = count_unique;
}

static __global__ void dp_compact_duplicate_neighbors(
  const int N, const int nloc, int* NN, int* NL)
{
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < nloc) dp_compact_duplicate_neighbors_atom(N, n1, NN, NL);
}

static __global__ void dp_compact_duplicate_neighbors_batch(
  const int N, const int capacity, int* NN, int* NL)
{
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  const size_t bead = blockIdx.y;
  if (n1 < N) dp_compact_duplicate_neighbors_atom(
    N, n1, NN + bead * N, NL + bead * N * capacity);
}

// Count only model-enabled pairs, using double precision for the DP cutoff.
static __device__ void dp_filter_neighbors_atom(
  const int i, const int N, const Box box, const double rc2, const double* position,
  const int* global_nn, const int* global_nl, const int* type,
  const int* pair_keep, const int pair_stride, int* local_nn, int* local_nl)
{
  int count = 0;
  for (int c = 0; c < global_nn[i]; ++c) {
    const int j = global_nl[static_cast<size_t>(c) * N + i];
    if (pair_keep && !pair_keep[type[i] * pair_stride + type[j]]) continue;
    double x = position[j] - position[i];
    double y = position[j + N] - position[i + N];
    double z = position[j + 2 * N] - position[i + 2 * N];
    apply_mic(box, x, y, z);
    if (x*x + y*y + z*z < rc2) local_nl[static_cast<size_t>(count++) * N + i] = j;
  }
  local_nn[i] = count;
}

static __global__ void dp_filter_neighbors(
  const int N, const Box box, const double rc2, const double* position,
  const int* global_nn, const int* global_nl, const int* type,
  const int* pair_keep, const int pair_stride, int* local_nn, int* local_nl)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N) dp_filter_neighbors_atom(i, N, box, rc2, position, global_nn,
    global_nl, type, pair_keep, pair_stride, local_nn, local_nl);
}

static __global__ void dp_filter_neighbors_batch(
  const int N, const int capacity, const Box box, const double rc2,
  double* const* positions, int* const* global_nn, int* const* global_nl,
  const int* type, const int* pair_keep, const int pair_stride,
  int* local_nn, int* local_nl)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int bead = blockIdx.y;
  if (i < N) dp_filter_neighbors_atom(i, N, box, rc2, positions[bead],
    global_nn[bead], global_nl[bead], type, pair_keep, pair_stride,
    local_nn + static_cast<size_t>(bead) * N,
    local_nl + static_cast<size_t>(bead) * N * capacity);
}

static __global__ void dp_store_edge_counts_batch(
  const int N,
  const int number_of_beads,
  const int* NN_local,
  const int* edge_offset,
  int* edge_counts, int* edge_bases)
{
  const int bead = blockIdx.x * blockDim.x + threadIdx.x;
  if (bead < number_of_beads) {
    const size_t node_base = static_cast<size_t>(bead) * N;
    const int start = edge_offset[node_base];
    const int end = edge_offset[node_base + N - 1] + NN_local[node_base + N - 1];
    edge_bases[bead] = start;
    edge_counts[bead] = end - start;
    if (bead == number_of_beads - 1) edge_bases[number_of_beads] = end;
  }
}

// Materialize the compact edge schema from GPUMD's neighbor list (NN, NL).
// For each local atom n1 and each of its NN[n1] neighbors n2 (a local index),
// emit one edge (src = n2, dst = n1) with the minimum-image bond vector
// r(n2) - r(n1).  ``edge_index`` is the flattened [2, nedge] graph:
// [0, nedge) holds the source row, [nedge, 2 * nedge) the destination row.
template<typename T>
static __global__ void dp_fill_edges(
  const int N,
  const int nloc,
  const int* __restrict__ NN,
  const int* __restrict__ NL,
  const int* __restrict__ edge_offset,
  const double* __restrict__ x,
  const double* __restrict__ y,
  const double* __restrict__ z,
  const Box box,
  const int nedge,
  int* edge_index,
  T* edge_vec)
{
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < nloc) {
    const int count = NN[n1];
    const int base = edge_offset[n1];
    const double x1 = x[n1];
    const double y1 = y[n1];
    const double z1 = z[n1];
    for (int c = 0; c < count; ++c) {
      const int n2 = NL[c * N + n1];
      double x12 = x[n2] - x1;
      double y12 = y[n2] - y1;
      double z12 = z[n2] - z1;
      apply_mic(box, x12, y12, z12);
      const int e = base + c;
      edge_index[e] = n2;
      edge_index[nedge + e] = n1;
      edge_vec[e * 3] = x12;
      edge_vec[e * 3 + 1] = y12;
      edge_vec[e * 3 + 2] = z12;
    }
  }
}

// Build the compact canonical graph ABI used by compressed DPA4C artifacts.
// The neighbor list is already destination-major (one contiguous row per
// center), so its exclusive offsets are the destination CSR.  This kernel
// writes the uint32 source row, float32 bond vectors, and per-source counts.
template<bool CountSources>
static __device__ __forceinline__ void dp_fill_canonical_edges_for_atom(
  const int N,
  const int n1,
  const int first_neighbor,
  const int neighbor_stride,
  const int* __restrict__ NN,
  const int* __restrict__ NL,
  const int* __restrict__ edge_offset,
  const double* __restrict__ x,
  const double* __restrict__ y,
  const double* __restrict__ z,
  const Box box,
  const int node_base,
  const int edge_base,
  int* source,
  float* edge_vec,
  int* source_count)
{
  const int count = NN[n1];
  const int base = edge_offset[n1];
  const double x1 = x[n1];
  const double y1 = y[n1];
  const double z1 = z[n1];
  for (int c = first_neighbor; c < count; c += neighbor_stride) {
    const int n2 = NL[static_cast<size_t>(c) * N + n1];
    double x12 = x[n2] - x1;
    double y12 = y[n2] - y1;
    double z12 = z[n2] - z1;
    apply_mic(box, x12, y12, z12);
    const int edge = edge_base + base + c;
    source[edge] = n2 + node_base;
    edge_vec[edge * 3] = static_cast<float>(x12);
    edge_vec[edge * 3 + 1] = static_cast<float>(y12);
    edge_vec[edge * 3 + 2] = static_cast<float>(z12);
    if (CountSources) {
      atomicAdd(source_count + node_base + n2, 1);
    }
  }
}

template<bool CountSources>
static __global__ void dp_fill_canonical_edges(
  const int N,
  const int* __restrict__ NN,
  const int* __restrict__ NL,
  const int* __restrict__ edge_offset,
  const double* __restrict__ x,
  const double* __restrict__ y,
  const double* __restrict__ z,
  const Box box,
  const int node_base,
  const int edge_base,
  int* source,
  float* edge_vec,
  int* source_count)
{
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < N) {
    dp_fill_canonical_edges_for_atom<CountSources>(
      N, n1, 0, 1, NN, NL, edge_offset, x, y, z, box, node_base, edge_base,
      source, edge_vec, source_count);
  }
}

template<int LanesPerAtom, bool CountSources>
static __global__ void dp_fill_canonical_edges_batch(
  const int N,
  const int number_of_beads,
  const int local_neighbor_capacity,
  const int* __restrict__ NN_local,
  const int* __restrict__ NL_local,
  const int* __restrict__ edge_offset,
  double* const* position_ptrs,
  const int* __restrict__ edge_bases,
  const int* __restrict__ edge_counts,
  const Box box,
  int* source,
  float* edge_vec,
  int* source_count)
{
  const int bead = blockIdx.y;
  int n1 = 0;
  int first_neighbor = 0;
  if (LanesPerAtom == 4) {
    constexpr int atoms_per_warp = 32 / LanesPerAtom;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    n1 = blockIdx.x * (blockDim.x / LanesPerAtom) + warp * atoms_per_warp +
         lane % atoms_per_warp;
    first_neighbor = lane / atoms_per_warp;
  } else {
    n1 = blockIdx.x * blockDim.x + threadIdx.x;
  }
  if (bead < number_of_beads && n1 < N && edge_counts[bead] > 0) {
    const int node_base = bead * N;
    const size_t neighbor_base =
      static_cast<size_t>(node_base) * local_neighbor_capacity;
    double* position = position_ptrs[bead];
    dp_fill_canonical_edges_for_atom<CountSources>(
      N, n1, first_neighbor, LanesPerAtom,
      NN_local + node_base, NL_local + neighbor_base,
      edge_offset + node_base, position, position + N, position + 2 * N, box,
      node_base, 0, source, edge_vec, source_count);
  }
}

static __global__ void dp_check_canonical_source_counts(
  const int total_nodes,
  const int* __restrict__ source_count,
  const int* __restrict__ neighbor_counts,
  int* mismatch_count)
{
  const int node = blockIdx.x * blockDim.x + threadIdx.x;
  if (node < total_nodes && source_count[node] != neighbor_counts[node]) {
    atomicAdd(mismatch_count, 1);
  }
}

static __global__ void dp_prepare_canonical_nodes(
  const int N,
  const int nedge,
  const int node_base,
  const int edge_base,
  const int* __restrict__ type,
  const int* __restrict__ destination_offset,
  std::int64_t* model_type,
  std::int64_t* destination_row_ptr)
{
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < N) {
    model_type[node_base + n1] = static_cast<std::int64_t>(type[n1]);
    destination_row_ptr[node_base + n1] =
      static_cast<std::int64_t>(edge_base + destination_offset[n1]);
  }
  if (n1 == N - 1) {
    destination_row_ptr[node_base + N] =
      static_cast<std::int64_t>(edge_base + nedge);
  }
}

static __global__ void dp_prepare_canonical_nodes_batch(
  const int N,
  const int number_of_beads,
  const int* __restrict__ type,
  const int* __restrict__ destination_offset,
  const int* __restrict__ edge_bases,
  const int* __restrict__ edge_counts,
  std::int64_t* model_type,
  std::int64_t* destination_row_ptr)
{
  const int bead = blockIdx.y;
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (bead < number_of_beads && n1 < N) {
    const int node = bead * N + n1;
    model_type[node] = static_cast<std::int64_t>(type[n1]);
    destination_row_ptr[node] = static_cast<std::int64_t>(destination_offset[node]);
    if (bead == number_of_beads - 1 && n1 == N - 1) {
      destination_row_ptr[node + 1] = static_cast<std::int64_t>(
        edge_bases[bead] + edge_counts[bead]);
    }
  }
}

static __global__ void dp_prepare_canonical_source_rows(
  const int N,
  const int nedge,
  const int node_base,
  const int edge_base,
  const int* __restrict__ source_offset,
  std::int64_t* source_row_ptr,
  int* source_cursor)
{
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < N) {
    const int offset = source_offset[node_base + n1];
    source_row_ptr[node_base + n1] =
      static_cast<std::int64_t>(edge_base + offset);
    source_cursor[node_base + n1] = edge_base + offset;
  }
  if (n1 == N - 1) {
    source_row_ptr[node_base + N] =
      static_cast<std::int64_t>(edge_base + nedge);
  }
}

static __global__ void dp_prepare_canonical_source_rows_batch(
  const int N,
  const int number_of_beads,
  const int* __restrict__ source_offset,
  const int* __restrict__ edge_bases,
  const int* __restrict__ edge_counts,
  std::int64_t* source_row_ptr,
  int* source_cursor)
{
  const int bead = blockIdx.y;
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (bead < number_of_beads && n1 < N) {
    const int node = bead * N + n1;
    const int offset = source_offset[node];
    source_row_ptr[node] = static_cast<std::int64_t>(offset);
    source_cursor[node] = offset;
    if (bead == number_of_beads - 1 && n1 == N - 1) {
      source_row_ptr[node + 1] = static_cast<std::int64_t>(
        edge_bases[bead] + edge_counts[bead]);
    }
  }
}

template <typename ORDER>
static __global__ void dp_build_canonical_source_order(
  const int nedge,
  const int edge_base,
  const int* __restrict__ source,
  int* source_cursor,
  ORDER* source_order)
{
  const int edge = blockIdx.x * blockDim.x + threadIdx.x;
  if (edge < nedge) {
    const int global_edge = edge_base + edge;
    const int position = atomicAdd(source_cursor + source[global_edge], 1);
    source_order[position] = global_edge;
  }
}

template <typename ORDER>
static __global__ void dp_fill_canonical_guards(
  const int edge_begin,
  const int edge_storage,
  int* source,
  float* edge_vec,
  ORDER* source_order)
{
  const int edge = edge_begin + blockIdx.x * blockDim.x + threadIdx.x;
  if (edge < edge_storage) {
    source[edge] = 0;
    edge_vec[edge * 3] = 0.0f;
    edge_vec[edge * 3 + 1] = 0.0f;
    edge_vec[edge * 3 + 2] = 0.0f;
    if (source_order) source_order[edge] = edge;
  }
}

static __global__ void dp_fill_canonical_batch_meta(
  const int number_of_beads,
  const int number_of_atoms,
  std::int64_t* n_node)
{
  const int bead = blockIdx.x * blockDim.x + threadIdx.x;
  if (bead < number_of_beads) {
    n_node[bead] = static_cast<std::int64_t>(number_of_atoms);
  }
}

// Scatter the device model outputs into GPUMD's per-atom arrays.  Force and
// virial are converted from the model's row-major layout to GPUMD's
// structure-of-arrays layout, applying the unit-conversion factors.  The
// virial index map mirrors the standalone path: model column-major
// (xx, yx, zx, xy, yy, zy, xz, yz, zz) -> GPUMD (xx, yy, zz, xy, xz, yz, yx,
// zx, zy).
static __device__ void dp_scatter_outputs_atom(
  const int nloc, const int n1,
  const double* __restrict__ atom_energy,
  const double* __restrict__ force_rm,
  const double* __restrict__ atom_virial,
  const double e_factor,
  const double f_factor,
  const double v_factor,
  double* potential,
  double* force,
  double* virial)
{
  potential[n1] = atom_energy[n1] * e_factor;

  force[n1] = force_rm[n1 * 3] * f_factor;
  force[n1 + nloc] = force_rm[n1 * 3 + 1] * f_factor;
  force[n1 + nloc * 2] = force_rm[n1 * 3 + 2] * f_factor;

  const double* v = atom_virial ? atom_virial + n1 * 9 : nullptr;
  if (!v) return;
  virial[n1] = v[0] * v_factor;
  virial[n1 + nloc] = v[4] * v_factor;
  virial[n1 + nloc * 2] = v[8] * v_factor;
  virial[n1 + nloc * 3] = v[3] * v_factor;
  virial[n1 + nloc * 4] = v[6] * v_factor;
  virial[n1 + nloc * 5] = v[7] * v_factor;
  virial[n1 + nloc * 6] = v[1] * v_factor;
  virial[n1 + nloc * 7] = v[2] * v_factor;
  virial[n1 + nloc * 8] = v[5] * v_factor;
}

static __global__ void dp_scatter_outputs(
  const int nloc, const double* atom_energy, const double* force_rm,
  const double* atom_virial, const double e_factor, const double f_factor,
  const double v_factor, double* potential, double* force, double* virial)
{
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < nloc) dp_scatter_outputs_atom(nloc, n1, atom_energy, force_rm,
    atom_virial, e_factor, f_factor, v_factor, potential, force, virial);
}

static __global__ void dp_scatter_outputs_batch(
  const int nloc, const int beads, const double* atom_energy,
  const double* force_rm, const double* atom_virial, const double e_factor,
  const double f_factor, const double v_factor, double* const* outputs)
{
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  const int bead = blockIdx.y;
  if (n1 < nloc && bead < beads) {
    const size_t base = static_cast<size_t>(bead) * nloc;
    dp_scatter_outputs_atom(nloc, n1, atom_energy + base, force_rm + base * 3,
      atom_virial ? atom_virial + base * 9 : nullptr, e_factor, f_factor, v_factor, outputs[bead],
      outputs[beads + bead], outputs[2 * beads + bead]);
  }
}

}

template <typename T>
static void dp_exclusive_sum(const T* input, T* output, int count,
  GPU_Vector<unsigned char>& scratch)
{
#ifdef USE_HIP
  thrust::exclusive_scan(thrust::device, input, input + count, output);
#else
  size_t bytes = 0;
  CHECK(cub::DeviceScan::ExclusiveSum(nullptr, bytes, input, output, count, 0));
  if (scratch.size() < bytes) scratch.resize(bytes);
  CHECK(cub::DeviceScan::ExclusiveSum(scratch.data(), bytes, input, output, count, 0));
#endif
}

static __global__ void dp_scale_frame_virial(double* values, int count, double factor)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) values[i] *= factor;
}

static __global__ void dp_finish_edge_count(const int N, const int* counts,
  const int* offsets, int* total)
{
  if (threadIdx.x == 0 && blockIdx.x == 0) *total = offsets[N - 1] + counts[N - 1];
}

int DP::choose_canonical_edge_storage(int nedge)
{
  if (nedge > std::numeric_limits<int>::max() / 3) {
    PRINT_INPUT_ERROR("DP canonical edge count exceeds 32-bit indexing limits.");
  }
  if (canonical_edge_bucket_ >= 2 && canonical_edge_bucket_ >= nedge &&
      nedge >= canonical_edge_bucket_ / 2) {
    return canonical_edge_bucket_;
  }
  const size_t quantum = deep_pot.canonical_graph_requires_source_csr() ? 256 : 1024;
  const size_t count = static_cast<size_t>(nedge < 2 ? 2 : nedge);
  const size_t extra = deep_pot.canonical_graph_requires_source_csr() ? count / 16 : count / 4;
  const size_t desired = ((count + extra + quantum - 1) / quantum) * quantum;
  const size_t limit = static_cast<size_t>(std::numeric_limits<int>::max() / 3);
  canonical_edge_bucket_ = static_cast<int>(desired <= limit ? desired : count);
  return canonical_edge_bucket_;
}

void DP::begin_canonical_graph()
{
  if (!canonical_stream_) {
#ifdef USE_HIP
    CHECK(hipStreamCreateWithFlags(&canonical_stream_, hipStreamNonBlocking));
    CHECK(hipEventCreateWithFlags(&canonical_inputs_ready_, hipEventDisableTiming));
    CHECK(hipEventCreateWithFlags(&canonical_outputs_ready_, hipEventDisableTiming));
#else
    CHECK(cudaStreamCreateWithFlags(&canonical_stream_, cudaStreamNonBlocking));
    CHECK(cudaEventCreateWithFlags(&canonical_inputs_ready_, cudaEventDisableTiming));
    CHECK(cudaEventCreateWithFlags(&canonical_outputs_ready_, cudaEventDisableTiming));
#endif
  }
  CHECK(gpuEventRecord(canonical_inputs_ready_, 0));
#ifdef USE_HIP
  CHECK(hipStreamWaitEvent(canonical_stream_, canonical_inputs_ready_, 0));
#else
  CHECK(cudaStreamWaitEvent(canonical_stream_, canonical_inputs_ready_, 0));
#endif
}

void DP::end_canonical_graph()
{
  CHECK(gpuEventRecord(canonical_outputs_ready_, canonical_stream_));
#ifdef USE_HIP
  CHECK(hipStreamWaitEvent(0, canonical_outputs_ready_, 0));
#else
  CHECK(cudaStreamWaitEvent(0, canonical_outputs_ready_, 0));
#endif
}

void DP::submit_canonical_graph(
  double* energy, double* force, double* atomic_virial,
  const std::int64_t* type, const std::uint32_t* source, const float* edge_vec,
  const std::int64_t* dest_rows, const std::int64_t* source_rows,
  const std::int64_t* source_order, int nloc, int nall, std::int64_t storage)
{
  if (frame_virial_requested_ && frame_virial_.size() < 9) frame_virial_.resize(9);
  begin_canonical_graph();
  deep_pot.compute_canonical_graph_gpu(
    energy, force, frame_virial_requested_ ? frame_virial_.data() : nullptr,
    frame_virial_requested_ ? nullptr : atomic_virial, type, source, DP_CANONICAL_INDEX32,
    edge_vec, dest_rows, source_rows, source_order, nullptr,
    nullptr, nullptr, nullptr, nloc, nall, storage,
    reinterpret_cast<void*>(canonical_stream_));
  end_canonical_graph();
  if (frame_virial_requested_) {
    if (virial_unit_cvt_factor != 1.0) {
      dp_scale_frame_virial<<<1, 32>>>(frame_virial_.data(), 9, virial_unit_cvt_factor);
      GPU_CHECK_KERNEL
    }
    frame_virial_frames_ = 1;
  }
}

void DP::submit_canonical_graph_batch(
  double* energy, double* force, double* atomic_virial,
  const std::int64_t* type, const std::uint32_t* source, const float* edge_vec,
  const std::int64_t* dest_rows, const std::int64_t* source_rows,
  const std::int64_t* source_order, const std::int64_t* counts,
  int frames, int nodes, std::int64_t storage)
{
  if (frame_virial_requested_ && frame_virial_.size() < static_cast<size_t>(frames) * 9)
    frame_virial_.resize(static_cast<size_t>(frames) * 9);
  begin_canonical_graph();
  deep_pot.compute_canonical_graph_gpu_batch_v2(
    energy, force, frame_virial_requested_ ? frame_virial_.data() : nullptr,
    frame_virial_requested_ ? nullptr : atomic_virial, type, source, DP_CANONICAL_INDEX32,
    edge_vec, dest_rows, source_rows, source_order, counts, counts,
    frames, nodes, storage, reinterpret_cast<void*>(canonical_stream_));
  end_canonical_graph();
  if (frame_virial_requested_) {
    if (virial_unit_cvt_factor != 1.0) {
      dp_scale_frame_virial<<<(frames * 9 - 1) / 128 + 1, 128>>>(
        frame_virial_.data(), frames * 9, virial_unit_cvt_factor);
      GPU_CHECK_KERNEL
    }
    frame_virial_frames_ = frames;
  }
}

void DP::compute_gpu_edges(
  Box& box,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position_per_atom,
  GPU_Vector<double>& potential_per_atom,
  GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& virial_per_atom)
{
  const int N = type.size();
  const int grid_size = (N - 1) / BLOCK_SIZE_FORCE + 1;
  const size_t atom_storage = static_cast<size_t>(N);

  // These buffers are sized once for the fixed atom count in the constructor.
  // Keep the guards for callers that provide a larger atom count.
  if (dp_edge_offset.size() < atom_storage) {
    dp_edge_offset.resize(atom_storage);
  }
  if (dp_atom_energy_gpu.size() < atom_storage) {
    dp_atom_energy_gpu.resize(atom_storage);
  }
  if (dp_force_rowmajor.size() < atom_storage * 3) {
    dp_force_rowmajor.resize(atom_storage * 3);
  }
  if ((!frame_virial_requested_ || !deep_pot.uses_canonical_graph_inference()) &&
      dp_atom_virial_gpu.size() < atom_storage * 9) {
    dp_atom_virial_gpu.resize(atom_storage * 9);
  }
  if (dp_position_gpu_trans.size() < atom_storage * 3) {
    dp_position_gpu_trans.resize(atom_storage * 3);
  }
  if (ghost_count.size() < atom_storage) {
    ghost_count.resize(atom_storage);
  }
  if (ghost_sum.size() < atom_storage) {
    ghost_sum.resize(atom_storage);
  }

  // The global list is (re)built at rc + skin only when an atom has drifted
  // more than skin/2, then filtered to the true cutoff rc for this step's
  // edges. The rebuild is amortized over many steps instead of running every
  // step.
  dp_neighbor.find_neighbor_global(rc, box, type, position_per_atom);
  dp_filter_neighbors<<<grid_size, BLOCK_SIZE_FORCE>>>(
    N, box, rc * rc, position_per_atom.data(), dp_neighbor.NN.data(),
    dp_neighbor.NL.data(), type.data(),
    deep_pot.uses_canonical_graph_inference() && dp_pair_stride_ ? dp_pair_keep_.data() : nullptr,
    dp_pair_stride_, dp_NN_local.data(), dp_NL_local.data());
  GPU_CHECK_KERNEL

  // find_neighbor_global uses cells of width (rc + skin) / 2 and a five-cell
  // stencil.  Wrapped cells can alias only when a periodic direction has
  // fewer than five cells; avoid the quadratic compaction cost for the common
  // non-aliasing case.  The 1.0 A skin must match Neighbor::skin.
  int num_bins[3];
  box.get_num_bins(0.5 * (rc + 1.0), num_bins);
  const bool wrapped_cells_alias =
    (box.pbc_x && num_bins[0] < 5) ||
    (box.pbc_y && num_bins[1] < 5) ||
    (box.pbc_z && num_bins[2] < 5);
  if (wrapped_cells_alias) {
    dp_compact_duplicate_neighbors<<<grid_size, BLOCK_SIZE_FORCE>>>(
      N, N, dp_NN_local.data(), dp_NL_local.data());
    GPU_CHECK_KERNEL
  }

  // Exclusive scan of the per-atom neighbor counts gives each atom's edge
  // offset; the total edge count is the reduction of the counts.
  if (dp_NL_local.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
    PRINT_INPUT_ERROR("DP neighbor capacity exceeds 32-bit indexing limits.");
  }
  int nedge = 0;
  if (deep_pot.uses_canonical_graph_inference()) {
    if (canonical_edge_total_.size() != 1) canonical_edge_total_.resize(1);
    dp_exclusive_sum(dp_NN_local.data(), dp_edge_offset.data(), N, canonical_scan_scratch_);
    dp_finish_edge_count<<<1, 1>>>(N, dp_NN_local.data(), dp_edge_offset.data(),
      canonical_edge_total_.data());
    GPU_CHECK_KERNEL
    canonical_edge_total_.copy_to_host(&nedge);
  } else {
    thrust::exclusive_scan(thrust::device, dp_NN_local.data(), dp_NN_local.data() + N,
      dp_edge_offset.data());
    nedge = thrust::reduce(thrust::device, dp_NN_local.data(), dp_NN_local.data() + N,
      0, thrust::plus<int>());
  }

  if (deep_pot.uses_canonical_graph_inference()) {
    const bool need_source_csr = !frame_virial_requested_ || deep_pot.canonical_graph_requires_source_csr();
    // Reuse existing DP scratch buffers for the additional canonical ABI
    // arrays. Their element widths match the required int64/uint32 storage,
    // so no class-layout or neighbor implementation change is needed.
    if (dp_position_gpu.size() < atom_storage + 1) {
      dp_position_gpu.resize(atom_storage + 1);
    }
    if (e_f_v_gpu.size() < atom_storage + 1) {
      e_f_v_gpu.resize(atom_storage + 1);
    }
    const int edge_storage = choose_canonical_edge_storage(nedge);
    if (dp_edge_index.size() < static_cast<size_t>(edge_storage)) {
      dp_edge_index.resize(edge_storage);
    }
    if (need_source_csr && canonical_source_order_.size() < static_cast<size_t>(edge_storage))
      canonical_source_order_.resize(edge_storage);
    if (dp_edge_vec.size() < static_cast<size_t>(edge_storage) * 3) {
      dp_edge_vec.resize(static_cast<size_t>(edge_storage) * 3);
    }
    if (canonical_model_type_.size() < atom_storage) canonical_model_type_.resize(atom_storage);
    auto* model_type = canonical_model_type_.data();
    auto* destination_row_ptr =
      reinterpret_cast<std::int64_t*>(dp_position_gpu.data());
    auto* source_row_ptr = reinterpret_cast<std::int64_t*>(e_f_v_gpu.data());
    int* source = dp_edge_index.data();
    std::int64_t* source_order = need_source_csr ? canonical_source_order_.data() : nullptr;
    float* edge_vec = reinterpret_cast<float*>(dp_edge_vec.data());

    dp_prepare_canonical_nodes<<<grid_size, BLOCK_SIZE_FORCE>>>(
      N, nedge, 0, 0, type.data(), dp_edge_offset.data(), model_type,
      destination_row_ptr);
    GPU_CHECK_KERNEL
    if (need_source_csr) CHECK(gpuMemset(ghost_count.data(), 0, sizeof(int) * N));
    if (nedge > 0) {
      if (need_source_csr) dp_fill_canonical_edges<true><<<grid_size, BLOCK_SIZE_FORCE>>>(
        N, dp_NN_local.data(), dp_NL_local.data(), dp_edge_offset.data(),
        position_per_atom.data(), position_per_atom.data() + N,
        position_per_atom.data() + N * 2, box, 0, 0, source, edge_vec,
        ghost_count.data());
      else dp_fill_canonical_edges<false><<<grid_size, BLOCK_SIZE_FORCE>>>(
        N, dp_NN_local.data(), dp_NL_local.data(), dp_edge_offset.data(),
        position_per_atom.data(), position_per_atom.data() + N,
        position_per_atom.data() + N * 2, box, 0, 0, source, edge_vec,
        ghost_count.data());
      GPU_CHECK_KERNEL
    }
    if (need_source_csr) {
      dp_exclusive_sum(ghost_count.data(), dp_edge_offset.data(), N, canonical_scan_scratch_);
      dp_prepare_canonical_source_rows<<<grid_size, BLOCK_SIZE_FORCE>>>(
        N, nedge, 0, 0, dp_edge_offset.data(), source_row_ptr, ghost_sum.data());
      GPU_CHECK_KERNEL
      if (nedge > 0) {
        const int edge_grid = (nedge - 1) / BLOCK_SIZE_FORCE + 1;
        dp_build_canonical_source_order<<<edge_grid, BLOCK_SIZE_FORCE>>>(
          nedge, 0, source, ghost_sum.data(), source_order);
        GPU_CHECK_KERNEL
      }
    }
    if (edge_storage > nedge) {
      const int guard_grid =
        (edge_storage - nedge - 1) / BLOCK_SIZE_FORCE + 1;
      dp_fill_canonical_guards<<<guard_grid, BLOCK_SIZE_FORCE>>>(
        nedge, edge_storage, source, edge_vec, need_source_csr ? source_order : nullptr);
      GPU_CHECK_KERNEL
    }

    submit_canonical_graph(
      dp_atom_energy_gpu.data(), dp_force_rowmajor.data(),
      frame_virial_requested_ ? nullptr : dp_atom_virial_gpu.data(), model_type,
      reinterpret_cast<std::uint32_t*>(source), edge_vec,
      destination_row_ptr, need_source_csr ? source_row_ptr : nullptr,
      need_source_csr ? source_order : nullptr, N, N,
      static_cast<std::int64_t>(edge_storage));
  } else {
    // Transpose positions from GPUMD SoA (x1..xN, y1..yN, z1..zN) to the
    // row-major (x1, y1, z1, ...) layout the edge model consumes.
    dp_position_transpose<<<grid_size, BLOCK_SIZE_FORCE>>>(
      position_per_atom.data(), dp_position_gpu_trans.data(), N);
    GPU_CHECK_KERNEL
    if (nedge < 0 || nedge > std::numeric_limits<int>::max() / 3) {
      PRINT_INPUT_ERROR("DP edge count exceeds 32-bit indexing limits.");
    }
    const size_t edge_slots = static_cast<size_t>(nedge > 0 ? nedge : 1);
    if (dp_edge_index.size() < 2 * edge_slots) {
      dp_edge_index.resize(2 * edge_slots);
    }
    if (deep_pot.uses_fp32_edge_vectors()) {
      if (dp_edge_vec_float.size() < 3 * edge_slots) dp_edge_vec_float.resize(3 * edge_slots);
      if (nedge > 0) {
        dp_fill_edges<<<grid_size, BLOCK_SIZE_FORCE>>>(
          N, N, dp_NN_local.data(), dp_NL_local.data(), dp_edge_offset.data(),
          position_per_atom.data(), position_per_atom.data() + N,
          position_per_atom.data() + N * 2, box, nedge, dp_edge_index.data(), dp_edge_vec_float.data());
        GPU_CHECK_KERNEL
      }
      deep_pot.compute_edges_gpu(
        dp_atom_energy_gpu.data(), dp_force_rowmajor.data(), dp_atom_virial_gpu.data(),
        dp_position_gpu_trans.data(), type.data(), dp_edge_index.data(), dp_edge_vec_float.data(),
        N, nedge, {}, {}, N, nullptr);
    } else {
      if (dp_edge_vec.size() < 3 * edge_slots) dp_edge_vec.resize(3 * edge_slots);
      if (nedge > 0) {
        dp_fill_edges<<<grid_size, BLOCK_SIZE_FORCE>>>(
          N, N, dp_NN_local.data(), dp_NL_local.data(), dp_edge_offset.data(),
          position_per_atom.data(), position_per_atom.data() + N,
          position_per_atom.data() + N * 2, box, nedge, dp_edge_index.data(), dp_edge_vec.data());
        GPU_CHECK_KERNEL
      }
      deep_pot.compute_edges_gpu(
        dp_atom_energy_gpu.data(), dp_force_rowmajor.data(), dp_atom_virial_gpu.data(),
        dp_position_gpu_trans.data(), type.data(), dp_edge_index.data(), dp_edge_vec.data(), N, nedge);
    }
  }

  // Scatter the device outputs into GPUMD's per-atom arrays.
  dp_scatter_outputs<<<grid_size, BLOCK_SIZE_FORCE>>>(
    N, dp_atom_energy_gpu.data(), dp_force_rowmajor.data(),
    frame_virial_requested_ && deep_pot.uses_canonical_graph_inference() ? nullptr : dp_atom_virial_gpu.data(),
    ener_unit_cvt_factor, force_unit_cvt_factor,
    virial_unit_cvt_factor, potential_per_atom.data(), force_per_atom.data(),
    virial_per_atom.data());
  GPU_CHECK_KERNEL
}

bool DP::compute_image_graph(
  Box& box, const GPU_Vector<int>& type,
  const std::vector<GPU_Vector<double>*>& positions,
  const std::vector<GPU_Vector<double>*>& potentials,
  const std::vector<GPU_Vector<double>*>& forces,
  const std::vector<GPU_Vector<double>*>& virials)
{
  const int n = static_cast<int>(type.size());
  const int frames = static_cast<int>(positions.size());
  if (n <= 0 || frames <= 0 || frames > 65535 ||
      static_cast<size_t>(n) * frames > INT_MAX / 9) return false;
  const int nodes = n * frames;
  if (!image_graph_data_) image_graph_data_ = std::make_unique<Image_Graph_Data>();
  Image_Graph_Data& d = *image_graph_data_;
  using Clock = std::chrono::high_resolution_clock;
  const bool profile = pimd_batch_profile_enabled_ && frames > 1;
  Clock::time_point stage_begin{};
  if (profile) { CHECK(gpuDeviceSynchronize()); stage_begin = Clock::now(); }
  const auto finish_stage = [&](double& seconds) {
    if (profile) {
      CHECK(gpuDeviceSynchronize());
      seconds += std::chrono::duration<double>(Clock::now() - stage_begin).count();
      stage_begin = Clock::now();
    }
  };
  const auto grow = [](auto& v, size_t size) { if (v.size() < size) v.resize(size); };
  grow(d.cells, (sizeof(DPImageCells) + sizeof(int) - 1) / sizeof(int));
  grow(d.head, nodes); grow(d.next, nodes); grow(d.invalid, 1);
  grow(d.counts, nodes); grow(d.destination_rows, static_cast<size_t>(nodes) + 1);
  grow(d.total, 1); grow(d.source_count, nodes); grow(d.source_offsets, nodes);
  grow(d.source_cursor, nodes); grow(d.model_type, nodes);
  grow(d.source_rows, static_cast<size_t>(nodes) + 1);
  grow(d.n_node, frames);
  grow(d.position_ptrs, frames); grow(d.output_ptrs, 3 * static_cast<size_t>(frames));
  std::vector<double*> pos(frames), out(3 * static_cast<size_t>(frames));
  for (int b = 0; b < frames; ++b) {
    pos[b] = positions[b]->data();
    out[b] = potentials[b]->data(); out[frames + b] = forces[b]->data();
    out[2 * frames + b] = virials[b]->data();
  }
  if (pos != d.position_ptrs_host) {
    d.position_ptrs.copy_from_host(pos.data(), frames);
    d.position_ptrs_host = std::move(pos);
  }
  if (out != d.output_ptrs_host) {
    d.output_ptrs.copy_from_host(out.data(), 3 * frames);
    d.output_ptrs_host = std::move(out);
  }
  CHECK(gpuMemset(d.head.data(), 0xff, sizeof(int) * static_cast<size_t>(nodes)));
  CHECK(gpuMemset(d.invalid.data(), 0, sizeof(int)));
  auto* cells = reinterpret_cast<DPImageCells*>(d.cells.data());
  auto* counts = reinterpret_cast<std::int64_t*>(d.counts.data());
  auto* rows = reinterpret_cast<std::int64_t*>(d.destination_rows.data());
  const int atom_grid = (n - 1) / BLOCK_SIZE_FORCE + 1;
  const dim3 grid(atom_grid, frames);
  dp_image_prepare_cells<<<1, 1>>>(n, box, rc, cells, d.invalid.data());
  dp_image_build_cells<<<grid, BLOCK_SIZE_FORCE>>>(
    n, box, cells, d.position_ptrs.data(), d.head.data(), d.next.data(), d.invalid.data());
  dp_image_edges<false><<<grid, BLOCK_SIZE_FORCE>>>(
    n, box, cells, rc, d.position_ptrs.data(), type.data(),
    dp_pair_stride_ ? dp_pair_keep_.data() : nullptr, dp_pair_stride_,
    d.head.data(), d.next.data(), d.invalid.data(), counts, nullptr, nullptr, nullptr, nullptr);
  GPU_CHECK_KERNEL
  dp_exclusive_sum(counts, rows, nodes, canonical_scan_scratch_);
  dp_image_finish_count<<<1, 1>>>(nodes, counts, rows, d.invalid.data(),
    reinterpret_cast<std::int64_t*>(d.total.data()));
  GPU_CHECK_KERNEL
  std::int64_t edges = 0;
  CHECK(gpuMemcpy(&edges, d.total.data(), sizeof(edges), gpuMemcpyDeviceToHost));
  if (edges < 0) PRINT_INPUT_ERROR("Invalid box, coordinates, or image geometry in DeePMD graph.");
  if (edges > INT_MAX / 3 - 2) PRINT_INPUT_ERROR("DeePMD image graph exceeds the supported edge count.");
  const int storage = choose_canonical_edge_storage(static_cast<int>(edges));
  grow(d.source_storage, storage); grow(d.edge_vec, static_cast<size_t>(storage) * 3);
  grow(d.atom_energy, nodes); grow(d.force_rowmajor, static_cast<size_t>(nodes) * 3);
  if (!frame_virial_requested_) grow(d.atom_virial, static_cast<size_t>(nodes) * 9);
  int* source = d.source_storage.data();
  const bool need_source_csr = !frame_virial_requested_ || deep_pot.canonical_graph_requires_source_csr();
  if (need_source_csr && canonical_source_order_.size() < static_cast<size_t>(storage))
    canonical_source_order_.resize(storage);
  if (need_source_csr) CHECK(gpuMemset(d.source_count.data(), 0, sizeof(int) * static_cast<size_t>(nodes)));
  dp_image_edges<true><<<grid, BLOCK_SIZE_FORCE>>>(
    n, box, cells, rc, d.position_ptrs.data(), type.data(),
    dp_pair_stride_ ? dp_pair_keep_.data() : nullptr, dp_pair_stride_,
    d.head.data(), d.next.data(), d.invalid.data(), counts, rows,
    source, d.edge_vec.data(), need_source_csr ? d.source_count.data() : nullptr);
  GPU_CHECK_KERNEL
  if (need_source_csr)
    dp_exclusive_sum(d.source_count.data(), d.source_offsets.data(), nodes, canonical_scan_scratch_);
  dp_image_prepare_rows<<<(nodes - 1) / BLOCK_SIZE_FORCE + 1, BLOCK_SIZE_FORCE>>>(
    n, frames, edges, type.data(), d.source_offsets.data(), d.source_cursor.data(),
    reinterpret_cast<std::int64_t*>(d.model_type.data()),
    need_source_csr ? reinterpret_cast<std::int64_t*>(d.source_rows.data()) : nullptr, rows,
    reinterpret_cast<std::int64_t*>(d.n_node.data()));
  GPU_CHECK_KERNEL
  if (edges && need_source_csr) {
    dp_build_canonical_source_order<<<(static_cast<int>(edges) - 1) / BLOCK_SIZE_FORCE + 1, BLOCK_SIZE_FORCE>>>(
      static_cast<int>(edges), 0, source, d.source_cursor.data(), canonical_source_order_.data());
    GPU_CHECK_KERNEL
  }
  if (storage > edges) {
    dp_fill_canonical_guards<<<(storage - static_cast<int>(edges) - 1) / BLOCK_SIZE_FORCE + 1, BLOCK_SIZE_FORCE>>>(
      static_cast<int>(edges), storage, source, d.edge_vec.data(),
      need_source_csr ? canonical_source_order_.data() : nullptr);
    GPU_CHECK_KERNEL
  }
  if (profile) {
    ++d.calls; d.edges_sum += edges;
    if (edges > d.edges_max) d.edges_max = static_cast<int>(edges);
  }
  finish_stage(d.graph_seconds);
  auto* mt = reinterpret_cast<std::int64_t*>(d.model_type.data());
  auto* sr = need_source_csr ? reinterpret_cast<std::int64_t*>(d.source_rows.data()) : nullptr;
  if (frames == 1) {
    submit_canonical_graph(d.atom_energy.data(), d.force_rowmajor.data(),
      frame_virial_requested_ ? nullptr : d.atom_virial.data(),
      mt, reinterpret_cast<std::uint32_t*>(source), d.edge_vec.data(), rows, sr,
      need_source_csr ? canonical_source_order_.data() : nullptr, n, n, storage);
  } else {
    submit_canonical_graph_batch(d.atom_energy.data(), d.force_rowmajor.data(),
      frame_virial_requested_ ? nullptr : d.atom_virial.data(),
      mt, reinterpret_cast<std::uint32_t*>(source), d.edge_vec.data(), rows, sr,
      need_source_csr ? canonical_source_order_.data() : nullptr, reinterpret_cast<std::int64_t*>(d.n_node.data()),
      frames, nodes, storage);
  }
  finish_stage(d.inference_seconds);
  dp_scatter_outputs_batch<<<grid, BLOCK_SIZE_FORCE>>>(n, frames, d.atom_energy.data(),
    d.force_rowmajor.data(), frame_virial_requested_ ? nullptr : d.atom_virial.data(), ener_unit_cvt_factor, force_unit_cvt_factor,
    virial_unit_cvt_factor, d.output_ptrs.data());
  GPU_CHECK_KERNEL
  finish_stage(d.scatter_seconds);
  return true;
}

bool DP::compute_pimd_batch(
  Box& box,
  const GPU_Vector<int>& type,
  const std::vector<GPU_Vector<double>*>& position_beads,
  const std::vector<GPU_Vector<double>*>& potential_beads,
  const std::vector<GPU_Vector<double>*>& force_beads,
  const std::vector<GPU_Vector<double>*>& virial_beads)
{
  const int number_of_atoms = type.size();
  const int number_of_beads = static_cast<int>(position_beads.size());
  if (
    potential_beads.size() != position_beads.size() ||
    force_beads.size() != position_beads.size() ||
    virial_beads.size() != position_beads.size()) {
    return false;
  }
  for (int bead = 0; bead < number_of_beads; ++bead) {
    if (
      position_beads[bead] == nullptr || potential_beads[bead] == nullptr ||
      force_beads[bead] == nullptr || virial_beads[bead] == nullptr ||
      position_beads[bead]->size() != static_cast<size_t>(number_of_atoms) * 3 ||
      potential_beads[bead]->size() != static_cast<size_t>(number_of_atoms) ||
      force_beads[bead]->size() != static_cast<size_t>(number_of_atoms) * 3 ||
      virial_beads[bead]->size() != static_cast<size_t>(number_of_atoms) * 9) {
      return false;
    }
  }
  if (!can_compute_pimd_batch(box, number_of_atoms, number_of_beads)) {
    return false;
  }

  const double neighbor_rc_for_images = rc + 1.0;
  const double volume_for_images = box.get_volume();
  const bool thick = (box.pbc_x == 0 || volume_for_images / box.get_area(0) > 2.0 * neighbor_rc_for_images) &&
    (box.pbc_y == 0 || volume_for_images / box.get_area(1) > 2.0 * neighbor_rc_for_images) &&
    (box.pbc_z == 0 || volume_for_images / box.get_area(2) > 2.0 * neighbor_rc_for_images);
  if (!thick) {
    if (pimd_batch_data_) {
      for (auto& bead : pimd_batch_data_->beads) bead->invalidate_reference_positions();
      pimd_batch_data_->neighbor_box_snapshot_valid = false;
    }
    return compute_image_graph(box, type, position_beads, potential_beads, force_beads, virial_beads);
  }
  const size_t int_limit = static_cast<size_t>(std::numeric_limits<int>::max());
  if (static_cast<size_t>(number_of_atoms) > int_limit / 9 ||
      static_cast<size_t>(number_of_atoms) > (int_limit - 1) / number_of_beads) {
    PRINT_INPUT_ERROR("DP PIMD batch node count exceeds 32-bit indexing limits.");
  }

  if (
    !pimd_batch_data_ || pimd_batch_data_->number_of_atoms != number_of_atoms ||
    pimd_batch_data_->number_of_beads != number_of_beads) {
    auto data = std::make_unique<PIMD_Batch_Data>();
    data->number_of_atoms = number_of_atoms;
    data->number_of_beads = number_of_beads;
    data->beads.resize(number_of_beads);
    data->edge_bases_device.resize(number_of_beads + 1);
    data->edge_counts_device.resize(number_of_beads);
    data->output_ptrs.resize(3 * number_of_beads);
    data->neighbor_ptrs.reserve(number_of_beads);
    data->position_ptrs_host.resize(number_of_beads);
    data->position_ptrs.resize(number_of_beads);
    data->NN_global_ptrs.resize(number_of_beads);
    data->NL_global_ptrs.resize(number_of_beads);
    data->x0_ptrs.resize(number_of_beads);
    data->y0_ptrs.resize(number_of_beads);
    data->z0_ptrs.resize(number_of_beads);
    data->rebuild_flags.resize(number_of_beads);
    data->any_rebuild.resize(1);
    data->active_bead_ids.resize(number_of_beads);
    data->source_count_mismatches.resize(1);
    data->x0_ptrs_host.resize(number_of_beads);
    data->y0_ptrs_host.resize(number_of_beads);
    data->z0_ptrs_host.resize(number_of_beads);
    std::vector<int*> nn_global_ptrs(number_of_beads);
    std::vector<int*> nl_global_ptrs(number_of_beads);
    for (int bead = 0; bead < number_of_beads; ++bead) {
      data->beads[bead] = std::make_unique<Neighbor>();
      data->beads[bead]->initialize(rc, number_of_atoms, MAX_NEIGH_NUM_DP, true);
      data->beads[bead]->set_always_rebuild(neighbor_always_rebuild_);
      nn_global_ptrs[bead] = data->beads[bead]->NN.data();
      nl_global_ptrs[bead] = data->beads[bead]->NL.data();
      data->neighbor_ptrs.push_back(data->beads[bead].get());
    }
    const size_t local_neighbor_bead_size = data->beads[0]->NL.size();
    data->local_neighbor_capacity =
      static_cast<int>(local_neighbor_bead_size / number_of_atoms);
    const size_t total_nodes = static_cast<size_t>(number_of_atoms) * number_of_beads;
    if (static_cast<size_t>(data->local_neighbor_capacity) > int_limit / total_nodes) {
      PRINT_INPUT_ERROR("DP PIMD batch edge capacity exceeds 32-bit indexing limits.");
    }
    data->NN_local_all.resize(
      static_cast<size_t>(number_of_beads) * number_of_atoms);
    data->NL_local_all.resize(
      static_cast<size_t>(number_of_beads) * local_neighbor_bead_size);
    data->edge_offset_all.resize(
      static_cast<size_t>(number_of_beads) * number_of_atoms);
    data->NN_global_ptrs.copy_from_host(nn_global_ptrs.data());
    data->NL_global_ptrs.copy_from_host(nl_global_ptrs.data());
    pimd_batch_data_ = std::move(data);
  }
  PIMD_Batch_Data& data = *pimd_batch_data_;
  const bool profile_timing = pimd_batch_profile_enabled_;
  PIMD_Batch_Stage_Timing& stage_timing = data.timing;
  using Clock = std::chrono::high_resolution_clock;
  Clock::time_point stage_begin{};
  const auto finish_stage = [&](double& elapsed) {
    if (profile_timing) {
      CHECK(gpuDeviceSynchronize());
      elapsed += std::chrono::duration<double>(Clock::now() - stage_begin).count();
      stage_begin = Clock::now();
    }
  };
  const auto finish_graph_stage = [&](double& elapsed) {
    if (profile_timing) {
      CHECK(gpuDeviceSynchronize());
      const double stage_seconds =
        std::chrono::duration<double>(Clock::now() - stage_begin).count();
      elapsed += stage_seconds;
      stage_timing.canonical_graph += stage_seconds;
      stage_begin = Clock::now();
    }
  };

  const double neighbor_rc = rc + 1.0;
  int num_bins[3];
  box.get_num_bins(0.5 * neighbor_rc, num_bins);
  const bool wrapped_cells_alias =
    (box.pbc_x && num_bins[0] < 5) || (box.pbc_y && num_bins[1] < 5) ||
    (box.pbc_z && num_bins[2] < 5);
  const int atom_grid = (number_of_atoms - 1) / BLOCK_SIZE_FORCE + 1;

  const bool first_neighbor_call = !data.neighbor_box_snapshot_valid;
  bool neighbor_box_changed = first_neighbor_call;
  for (int component = 0; component < 9 && !neighbor_box_changed; ++component) {
    neighbor_box_changed = data.neighbor_box_h[component] != box.cpu_h[component];
  }
  neighbor_box_changed = neighbor_box_changed ||
    data.neighbor_pbc_x != box.pbc_x || data.neighbor_pbc_y != box.pbc_y ||
    data.neighbor_pbc_z != box.pbc_z;
  if (profile_timing) {
    CHECK(gpuDeviceSynchronize());
    ++stage_timing.calls;
    stage_begin = Clock::now();
  }
  Neighbor_Batch_Timing neighbor_timing;
  std::vector<double*> position_ptrs_host(number_of_beads);
  for (int bead = 0; bead < number_of_beads; ++bead) {
    position_ptrs_host[bead] = position_beads[bead]->data();
  }
  if (position_ptrs_host != data.position_ptrs_host) {
    data.position_ptrs.copy_from_host(position_ptrs_host.data());
    data.position_ptrs_host = position_ptrs_host;
  }
  Neighbor::find_neighbor_global_batch(
    rc,
    box,
    type,
    0,
    number_of_atoms,
    position_beads,
    data.neighbor_ptrs,
    data.position_ptrs,
    data.NN_global_ptrs,
    data.NL_global_ptrs,
    data.x0_ptrs,
    data.y0_ptrs,
    data.z0_ptrs,
    data.rebuild_flags,
    data.any_rebuild,
    data.x0_ptrs_host,
    data.y0_ptrs_host,
    data.z0_ptrs_host,
    data.pointer_arrays_initialized,
    data.active_bead_ids,
    data.cell_count_batch,
    data.cell_count_sum_batch,
    data.cell_contents_batch,
    data.cell_keys_batch,
    data.cell_stride,
    profile_timing ? &neighbor_timing : nullptr,
    -1,
    neighbor_box_changed,
    data.ignore_neighbor_image_shift);

  for (int component = 0; component < 9; ++component) {
    data.neighbor_box_h[component] = box.cpu_h[component];
  }
  data.neighbor_pbc_x = box.pbc_x;
  data.neighbor_pbc_y = box.pbc_y;
  data.neighbor_pbc_z = box.pbc_z;
  data.neighbor_box_snapshot_valid = true;
  if (!neighbor_always_rebuild_ && !data.ignore_neighbor_image_shift) {
    data.ignore_neighbor_image_shift = true;
    printf(
      "DP PIMD auto policy: image-shift-only will not rebuild the global candidate list; MIC displacement threshold remains skin/2, and first/box-change rebuilds remain forced.\n");
  }
  if (profile_timing) {
    stage_timing.neighbor_pointer_setup += neighbor_timing.pointer_setup;
    stage_timing.neighbor_distance_check += neighbor_timing.distance_check;
    stage_timing.neighbor_flag_transfer += neighbor_timing.flag_transfer;
    stage_timing.neighbor_rebuild += neighbor_timing.rebuild;
    stage_timing.neighbor_rebuild_beads += neighbor_timing.rebuild_beads;
  }
  finish_stage(stage_timing.neighbor_global);

  dp_filter_neighbors_batch<<<dim3(atom_grid, number_of_beads), BLOCK_SIZE_FORCE>>>(
    number_of_atoms, data.local_neighbor_capacity, box, rc * rc, data.position_ptrs.data(),
    data.NN_global_ptrs.data(), data.NL_global_ptrs.data(), type.data(),
    dp_pair_stride_ ? dp_pair_keep_.data() : nullptr, dp_pair_stride_,
    data.NN_local_all.data(), data.NL_local_all.data());
  GPU_CHECK_KERNEL
  if (wrapped_cells_alias) {
    dp_compact_duplicate_neighbors_batch<<<dim3(atom_grid, number_of_beads), BLOCK_SIZE_FORCE>>>(
      number_of_atoms, data.local_neighbor_capacity, data.NN_local_all.data(),
      data.NL_local_all.data());
    GPU_CHECK_KERNEL
  }
  finish_stage(stage_timing.local_filter);

  const int total_nodes = number_of_atoms * number_of_beads;
  dp_exclusive_sum(data.NN_local_all.data(), data.edge_offset_all.data(), total_nodes,
    canonical_scan_scratch_);
  dp_store_edge_counts_batch<<<(number_of_beads - 1) / 128 + 1, 128>>>(
    number_of_atoms,
    number_of_beads,
    data.NN_local_all.data(),
    data.edge_offset_all.data(),
    data.edge_counts_device.data(), data.edge_bases_device.data());
  GPU_CHECK_KERNEL
  int total_edges = 0;
  data.edge_bases_device.copy_to_host(&total_edges, 1, number_of_beads);
  if (profile_timing) {
    stage_timing.total_edges_sum += total_edges;
    if (total_edges > stage_timing.total_edges_max) {
      stage_timing.total_edges_max = total_edges;
    }
  }
  finish_stage(stage_timing.edge_count);

  const int edge_storage = choose_canonical_edge_storage(total_edges);
  const size_t source_storage = static_cast<size_t>(edge_storage);
  if (data.model_type.size() < static_cast<size_t>(total_nodes)) {
    data.model_type.resize(total_nodes);
  }
  if (data.n_node.size() < static_cast<size_t>(number_of_beads)) {
    data.n_node.resize(number_of_beads);
  }
  if (data.destination_row_ptr.size() < static_cast<size_t>(total_nodes + 1)) {
    data.destination_row_ptr.resize(total_nodes + 1);
  }
  if (data.source_row_ptr.size() < static_cast<size_t>(total_nodes + 1)) {
    data.source_row_ptr.resize(total_nodes + 1);
  }
  if (data.source_count.size() < static_cast<size_t>(total_nodes)) {
    data.source_count.resize(total_nodes);
  }
  if (data.source_cursor.size() < static_cast<size_t>(total_nodes)) {
    data.source_cursor.resize(total_nodes);
  }
  if (data.source_storage.size() < source_storage) {
    data.source_storage.resize(source_storage);
  }
  const bool need_source_csr = !frame_virial_requested_ || deep_pot.canonical_graph_requires_source_csr();
  if (need_source_csr && canonical_source_order_.size() < source_storage) canonical_source_order_.resize(source_storage);
  if (data.edge_vec.size() < static_cast<size_t>(edge_storage) * 3) {
    data.edge_vec.resize(static_cast<size_t>(edge_storage) * 3);
  }
  if (data.atom_energy.size() < static_cast<size_t>(total_nodes)) {
    data.atom_energy.resize(total_nodes);
  }
  if (data.force_rowmajor.size() < static_cast<size_t>(total_nodes) * 3) {
    data.force_rowmajor.resize(static_cast<size_t>(total_nodes) * 3);
  }
  if (!frame_virial_requested_ && data.atom_virial.size() < static_cast<size_t>(total_nodes) * 9) {
    data.atom_virial.resize(static_cast<size_t>(total_nodes) * 9);
  }

  dp_fill_canonical_batch_meta<<<(number_of_beads - 1) / BLOCK_SIZE_FORCE + 1,
                                 BLOCK_SIZE_FORCE>>>(
    number_of_beads, number_of_atoms,
    reinterpret_cast<std::int64_t*>(data.n_node.data()));
  GPU_CHECK_KERNEL
  if (need_source_csr && !pimd_batch_use_neighbor_source_counts_) {
    CHECK(gpuMemset(
      data.source_count.data(), 0, sizeof(int) * static_cast<size_t>(total_nodes)));
  }

  int* source = data.source_storage.data();
  std::int64_t* source_order = need_source_csr ? canonical_source_order_.data() : nullptr;
  float* edge_vec = data.edge_vec.data();
  auto* model_type = reinterpret_cast<std::int64_t*>(data.model_type.data());
  auto* destination_row_ptr =
    reinterpret_cast<std::int64_t*>(data.destination_row_ptr.data());
  auto* source_row_ptr =
    reinterpret_cast<std::int64_t*>(data.source_row_ptr.data());
  const dim3 batch_grid(atom_grid, number_of_beads);
  dp_prepare_canonical_nodes_batch<<<batch_grid, BLOCK_SIZE_FORCE>>>(
    number_of_atoms, number_of_beads, type.data(),
    data.edge_offset_all.data(), data.edge_bases_device.data(),
    data.edge_counts_device.data(), model_type, destination_row_ptr);
  GPU_CHECK_KERNEL
  finish_graph_stage(stage_timing.canonical_graph_buffer_meta_nodes);
  if (pimd_batch_edge_fill_4_threads_) {
    const dim3 edge_fill_grid(
      (number_of_atoms - 1) / (BLOCK_SIZE_FORCE / 4) + 1, number_of_beads);
    if (!need_source_csr || pimd_batch_use_neighbor_source_counts_) {
      dp_fill_canonical_edges_batch<4, false><<<edge_fill_grid, BLOCK_SIZE_FORCE>>>(
          number_of_atoms, number_of_beads, data.local_neighbor_capacity,
          data.NN_local_all.data(), data.NL_local_all.data(),
          data.edge_offset_all.data(), data.position_ptrs.data(),
          data.edge_bases_device.data(), data.edge_counts_device.data(), box,
          source, edge_vec, data.source_count.data());
    } else {
      dp_fill_canonical_edges_batch<4, true><<<edge_fill_grid, BLOCK_SIZE_FORCE>>>(
          number_of_atoms, number_of_beads, data.local_neighbor_capacity,
          data.NN_local_all.data(), data.NL_local_all.data(),
          data.edge_offset_all.data(), data.position_ptrs.data(),
          data.edge_bases_device.data(), data.edge_counts_device.data(), box,
          source, edge_vec, data.source_count.data());
    }
  } else {
    if (!need_source_csr || pimd_batch_use_neighbor_source_counts_) {
      dp_fill_canonical_edges_batch<1, false><<<batch_grid, BLOCK_SIZE_FORCE>>>(
        number_of_atoms, number_of_beads, data.local_neighbor_capacity,
        data.NN_local_all.data(), data.NL_local_all.data(),
        data.edge_offset_all.data(), data.position_ptrs.data(),
        data.edge_bases_device.data(), data.edge_counts_device.data(), box,
        source, edge_vec, data.source_count.data());
    } else {
      dp_fill_canonical_edges_batch<1, true><<<batch_grid, BLOCK_SIZE_FORCE>>>(
        number_of_atoms, number_of_beads, data.local_neighbor_capacity,
        data.NN_local_all.data(), data.NL_local_all.data(),
        data.edge_offset_all.data(), data.position_ptrs.data(),
        data.edge_bases_device.data(), data.edge_counts_device.data(), box,
        source, edge_vec, data.source_count.data());
    }
  }
  GPU_CHECK_KERNEL
  finish_graph_stage(stage_timing.canonical_graph_edge_fill);
  if (need_source_csr && pimd_batch_validate_source_counts_) {
    CHECK(gpuMemset(data.source_count_mismatches.data(), 0, sizeof(int)));
    dp_check_canonical_source_counts<<<
      (total_nodes - 1) / BLOCK_SIZE_FORCE + 1, BLOCK_SIZE_FORCE>>>(
      total_nodes,
      data.source_count.data(),
      data.NN_local_all.data(),
      data.source_count_mismatches.data());
    GPU_CHECK_KERNEL
    int mismatch_count = 0;
    data.source_count_mismatches.copy_to_host(&mismatch_count);
    if (mismatch_count != 0) {
      printf(
        "DP PIMD source-count validation failed: %d of %d nodes differ between incoming edges and NN_local.\n",
        mismatch_count,
        total_nodes);
      PRINT_INPUT_ERROR(
        "pimd_dp_batch_source_count check found an incoming-edge count mismatch.");
    }
    if (profile_timing) {
      stage_begin = Clock::now();
    }
  }
  if (need_source_csr) {
    const int* source_count_scan_input = pimd_batch_use_neighbor_source_counts_
      ? data.NN_local_all.data() : data.source_count.data();
    dp_exclusive_sum(source_count_scan_input, data.source_count.data(), total_nodes,
      canonical_scan_scratch_);
    dp_prepare_canonical_source_rows_batch<<<batch_grid, BLOCK_SIZE_FORCE>>>(
      number_of_atoms, number_of_beads, data.source_count.data(),
      data.edge_bases_device.data(), data.edge_counts_device.data(),
      source_row_ptr, data.source_cursor.data());
    GPU_CHECK_KERNEL
  }
  finish_graph_stage(stage_timing.canonical_graph_source_scan_rows);
  if (need_source_csr && total_edges > 0) {
    const int edge_grid = (total_edges - 1) / BLOCK_SIZE_FORCE + 1;
    dp_build_canonical_source_order<<<edge_grid, BLOCK_SIZE_FORCE>>>(
      total_edges, 0, source, data.source_cursor.data(), source_order);
    GPU_CHECK_KERNEL
  }
  if (edge_storage > total_edges) {
    const int guard_grid = (edge_storage - total_edges - 1) / BLOCK_SIZE_FORCE + 1;
    dp_fill_canonical_guards<<<guard_grid, BLOCK_SIZE_FORCE>>>(
      total_edges, edge_storage, source, edge_vec, need_source_csr ? source_order : nullptr);
    GPU_CHECK_KERNEL
  }
  finish_graph_stage(stage_timing.canonical_graph_source_order_guard);

  Clock::time_point deepmd_api_begin{};
  if (profile_timing) {
    deepmd_api_begin = Clock::now();
  }
  submit_canonical_graph_batch(
    data.atom_energy.data(), data.force_rowmajor.data(),
    frame_virial_requested_ ? nullptr : data.atom_virial.data(),
    model_type, reinterpret_cast<std::uint32_t*>(source), edge_vec,
    destination_row_ptr, need_source_csr ? source_row_ptr : nullptr,
    need_source_csr ? source_order : nullptr,
    reinterpret_cast<std::int64_t*>(data.n_node.data()),
    number_of_beads, total_nodes, static_cast<std::int64_t>(edge_storage));
  if (profile_timing) {
    const auto api_return = Clock::now();
    const double api_call_seconds =
      std::chrono::duration<double>(api_return - deepmd_api_begin).count();
    CHECK(gpuDeviceSynchronize());
    const auto sync_complete = Clock::now();
    const double post_return_wait_seconds =
      std::chrono::duration<double>(sync_complete - api_return).count();
    stage_timing.deepmd_api_call += api_call_seconds;
    stage_timing.deepmd_post_return_gpu_wait += post_return_wait_seconds;
    stage_timing.deepmd_inference += api_call_seconds + post_return_wait_seconds;
    stage_begin = sync_complete;
  }

  std::vector<double*> output_ptrs(3 * number_of_beads);
  for (int bead = 0; bead < number_of_beads; ++bead) {
    output_ptrs[bead] = potential_beads[bead]->data();
    output_ptrs[number_of_beads + bead] = force_beads[bead]->data();
    output_ptrs[2 * number_of_beads + bead] = virial_beads[bead]->data();
  }
  if (output_ptrs != data.output_ptrs_host) {
    data.output_ptrs.copy_from_host(output_ptrs.data());
    data.output_ptrs_host = std::move(output_ptrs);
  }
  dp_scatter_outputs_batch<<<dim3(atom_grid, number_of_beads), BLOCK_SIZE_FORCE>>>(
    number_of_atoms, number_of_beads, data.atom_energy.data(),
    data.force_rowmajor.data(), frame_virial_requested_ ? nullptr : data.atom_virial.data(), ener_unit_cvt_factor,
    force_unit_cvt_factor, virial_unit_cvt_factor, data.output_ptrs.data());
  GPU_CHECK_KERNEL
  finish_stage(stage_timing.scatter);
  return true;
}

void DP::compute(
  Box& box,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position_per_atom,
  GPU_Vector<double>& potential_per_atom,
  GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& virial_per_atom)
{
  const int number_of_atoms = type.size();
  if (number_of_atoms <= 0) return;
  const bool long_range = deep_pot.has_long_range();
  const int periodic_dimensions = (box.pbc_x != 0) + (box.pbc_y != 0) + (box.pbc_z != 0);
  if (long_range && periodic_dimensions != 0 && periodic_dimensions != 3) {
    PRINT_INPUT_ERROR("DeePMD long-range models do not support mixed periodic boundaries in GPUMD.");
  }
  const bool long_range_cluster = long_range && periodic_dimensions == 0;
  frame_virial_frames_ = 0;
  if (!frame_virial_requested_ && !deep_pot.supports_atomic_virial()) {
    PRINT_INPUT_ERROR("The DeePMD model does not support atomic virial required by GPUMD.");
  }
  dp_nl.inum = number_of_atoms;
  int grid_size = (number_of_atoms - 1) / BLOCK_SIZE_FORCE + 1;

  // Build the neighbor list and edge schema on the GPU and run the exported
  // model on device tensors. Thick cells use minimum-image neighbors; thinner
  // canonical cells use the explicit-image graph. Other cases use the
  // standalone path below. Box thicknesses are computed
  // directly because Box::thickness_* is only populated as a side effect of
  // get_num_bins, which has not run yet at this point.
  {
    // The reused global list spans rc + skin, so the minimum-image build is
    // only unambiguous when every periodic thickness exceeds 2 * (rc + skin);
    // thinner cells fall back to the explicit-ghost path below. The skin here
    // must match Neighbor::skin (1.0 A).
    const double neighbor_rc = rc + 1.0;
    const double volume = box.get_volume();
    const double thickness_x = volume / box.get_area(0);
    const double thickness_y = volume / box.get_area(1);
    const double thickness_z = volume / box.get_area(2);
    const bool mic_valid = (box.pbc_x == 0 || thickness_x > 2.0 * neighbor_rc) &&
                           (box.pbc_y == 0 || thickness_y > 2.0 * neighbor_rc) &&
                           (box.pbc_z == 0 || thickness_z > 2.0 * neighbor_rc);
    const bool canonical_no_conditions = deep_pot.dim_fparam() == 0 &&
      deep_pot.dim_aparam() == 0 && deep_pot.dim_chg_spin() == 0;
    if (!mic_valid && deep_pot.uses_canonical_graph_inference() &&
        deep_pot.supports_device_edge_inference() && !long_range &&
        deep_pot.has_canonical_graph_exclusion_metadata() && canonical_no_conditions) {
      dp_neighbor.invalidate_reference_positions();
      dp_box_valid_ = false;
      std::vector<GPU_Vector<double>*> positions{const_cast<GPU_Vector<double>*>(&position_per_atom)};
      std::vector<GPU_Vector<double>*> potentials{&potential_per_atom};
      std::vector<GPU_Vector<double>*> forces{&force_per_atom};
      std::vector<GPU_Vector<double>*> virials{&virial_per_atom};
      if (compute_image_graph(box, type, positions, potentials, forces, virials)) return;
    }
    if (mic_valid && !long_range && deep_pot.supports_device_edge_inference() &&
        ((!deep_pot.uses_canonical_graph_inference() && deep_pot.supports_atomic_virial()) ||
         (deep_pot.has_canonical_graph_exclusion_metadata() && canonical_no_conditions))) {
      bool changed = !dp_box_valid_;
      for (int i = 0; i < 9; ++i) changed = changed || dp_box_h_[i] != box.cpu_h[i];
      changed = changed || dp_pbc_[0] != box.pbc_x || dp_pbc_[1] != box.pbc_y || dp_pbc_[2] != box.pbc_z;
      if (changed) dp_neighbor.invalidate_reference_positions();
      for (int i = 0; i < 9; ++i) dp_box_h_[i] = box.cpu_h[i];
      dp_pbc_[0] = box.pbc_x; dp_pbc_[1] = box.pbc_y; dp_pbc_[2] = box.pbc_z;
      dp_box_valid_ = true;
      compute_gpu_edges(
        box, type, position_per_atom, potential_per_atom, force_per_atom,
        virial_per_atom);
      return;
    }
  }

  dp_neighbor.invalidate_reference_positions();
  dp_box_valid_ = false;
  if (!deep_pot.supports_atomic_virial()) {
    PRINT_INPUT_ERROR("This DeePMD model cannot provide atomic virial on the required standalone path.");
  }

  // Always use DeePMD's internal neighbor list construction (bypass path).
  // This avoids ghost atom construction which causes force inconsistency
  // for message-passing networks on both bulk and slab systems.
  //
  // A long-range cluster is passed without a cell. For short-range mixed or
  // non-periodic boundaries, inflate the non-periodic directions with vacuum
  // before using DeePMD's periodic neighbor-list construction.
  {
    // Transpose positions from GPUMD layout (x1..xN, y1..yN, z1..zN) to
    // row-major (x1,y1,z1, x2,y2,z2, ...)
    if (dp_position_gpu_trans.size() < static_cast<size_t>(number_of_atoms) * 3) {
      dp_position_gpu_trans.resize(static_cast<size_t>(number_of_atoms) * 3);
    }
    dp_position_transpose<<<grid_size, BLOCK_SIZE_FORCE>>>(
      position_per_atom.data(), dp_position_gpu_trans.data(), number_of_atoms);
    GPU_CHECK_KERNEL
    dp_position_cpu.resize(number_of_atoms * 3);
    dp_position_gpu_trans.copy_to_host(dp_position_cpu.data(), static_cast<size_t>(number_of_atoms) * 3);

    // Copy types to CPU (type is const, so use gpuMemcpy directly)
    type_cpu.resize(number_of_atoms);
    CHECK(gpuMemcpy(type_cpu.data(), type.data(), sizeof(int) * number_of_atoms, gpuMemcpyDeviceToHost));

    // Build the box for DeePMD, handling non-periodic directions.
    // For non-periodic directions, inflate box vectors so that the effective
    // thickness in that direction >= atom_extent + 4*rc, preventing DeePMD
    // from finding periodic-image neighbors across the free boundary.
    // We also shift atoms to be centered in the inflated box.
    //
    // Box matrix layout in GPUMD (column-major lattice vectors):
    //   a = (cpu_h[0], cpu_h[3], cpu_h[6])  -- 1st lattice vector
    //   b = (cpu_h[1], cpu_h[4], cpu_h[7])  -- 2nd lattice vector
    //   c = (cpu_h[2], cpu_h[5], cpu_h[8])  -- 3rd lattice vector
    // Thickness of direction d = Volume / Area(d).

    double dp_h[9]; // local copy of box matrix for DeePMD
    for (int i = 0; i < 9; ++i) dp_h[i] = box.cpu_h[i];

    if (!long_range_cluster && (box.pbc_x == 0 || box.pbc_y == 0 || box.pbc_z == 0)) {
      if (box.is_orthogonal) {
        // Orthogonal box: use simple Cartesian shift approach.
        // pbc_x/y/z directly maps to Cartesian x/y/z axes for orthogonal boxes.
        double xmin = 1e30, xmax = -1e30;
        double ymin = 1e30, ymax = -1e30;
        double zmin = 1e30, zmax = -1e30;
        for (int i = 0; i < number_of_atoms; ++i) {
          double x = dp_position_cpu[i * 3];
          double y = dp_position_cpu[i * 3 + 1];
          double z = dp_position_cpu[i * 3 + 2];
          if (x < xmin) xmin = x; if (x > xmax) xmax = x;
          if (y < ymin) ymin = y; if (y > ymax) ymax = y;
          if (z < zmin) zmin = z; if (z > zmax) zmax = z;
        }

        double shift_x = 0.0, shift_y = 0.0, shift_z = 0.0;

        if (box.pbc_x == 0) {
          double extent = xmax - xmin;
          double needed = extent + 4.0 * rc;
          if (needed > dp_h[0]) {
            double scale = needed / dp_h[0];
            dp_h[0] *= scale;
          }
          shift_x = dp_h[0] * 0.5 - (xmin + xmax) * 0.5;
        }
        if (box.pbc_y == 0) {
          double extent = ymax - ymin;
          double needed = extent + 4.0 * rc;
          if (needed > dp_h[4]) {
            double scale = needed / dp_h[4];
            dp_h[4] *= scale;
          }
          shift_y = dp_h[4] * 0.5 - (ymin + ymax) * 0.5;
        }
        if (box.pbc_z == 0) {
          double extent = zmax - zmin;
          double needed = extent + 4.0 * rc;
          if (needed > dp_h[8]) {
            double scale = needed / dp_h[8];
            dp_h[8] *= scale;
          }
          shift_z = dp_h[8] * 0.5 - (zmin + zmax) * 0.5;
        }

        // Apply shifts only to non-periodic directions
        for (int i = 0; i < number_of_atoms; ++i) {
          dp_position_cpu[i * 3]     += shift_x;
          dp_position_cpu[i * 3 + 1] += shift_y;
          dp_position_cpu[i * 3 + 2] += shift_z;
        }
      } else {
        // Triclinic box: use fractional coordinate approach.
        // pbc_x/y/z maps to lattice vector a/b/c directions, not Cartesian axes.
        // We must work in fractional space to correctly inflate the right direction.
        std::vector<double> frac(number_of_atoms * 3);
        for (int i = 0; i < number_of_atoms; ++i) {
          double x = dp_position_cpu[i * 3];
          double y = dp_position_cpu[i * 3 + 1];
          double z = dp_position_cpu[i * 3 + 2];
          frac[i * 3]     = box.cpu_h[9]  * x + box.cpu_h[10] * y + box.cpu_h[11] * z;
          frac[i * 3 + 1] = box.cpu_h[12] * x + box.cpu_h[13] * y + box.cpu_h[14] * z;
          frac[i * 3 + 2] = box.cpu_h[15] * x + box.cpu_h[16] * y + box.cpu_h[17] * z;
        }

        double smin[3] = {1e30, 1e30, 1e30};
        double smax[3] = {-1e30, -1e30, -1e30};
        for (int i = 0; i < number_of_atoms; ++i) {
          for (int d = 0; d < 3; ++d) {
            double s = frac[i * 3 + d];
            if (s < smin[d]) smin[d] = s;
            if (s > smax[d]) smax[d] = s;
          }
        }

        auto cross_norm = [](double u0, double u1, double u2,
                             double v0, double v1, double v2) {
          double c0 = u1 * v2 - u2 * v1;
          double c1 = u2 * v0 - u0 * v2;
          double c2 = u0 * v1 - u1 * v0;
          return sqrt(c0 * c0 + c1 * c1 + c2 * c2);
        };
        double volume = fabs(
          dp_h[0] * (dp_h[4] * dp_h[8] - dp_h[5] * dp_h[7]) +
          dp_h[1] * (dp_h[5] * dp_h[6] - dp_h[3] * dp_h[8]) +
          dp_h[2] * (dp_h[3] * dp_h[7] - dp_h[4] * dp_h[6]));
        double area_x = cross_norm(dp_h[1], dp_h[4], dp_h[7], dp_h[2], dp_h[5], dp_h[8]);
        double area_y = cross_norm(dp_h[2], dp_h[5], dp_h[8], dp_h[0], dp_h[3], dp_h[6]);
        double area_z = cross_norm(dp_h[0], dp_h[3], dp_h[6], dp_h[1], dp_h[4], dp_h[7]);

        int pbc[3] = {box.pbc_x, box.pbc_y, box.pbc_z};
        double thickness[3] = {volume / area_x, volume / area_y, volume / area_z};

        for (int d = 0; d < 3; ++d) {
          if (pbc[d] == 0) {
            double frac_extent = smax[d] - smin[d];
            double cart_extent = frac_extent * thickness[d];
            double needed = cart_extent + 4.0 * rc;
            if (needed > thickness[d]) {
              double scale = needed / thickness[d];
              dp_h[d]     *= scale;
              dp_h[d + 3] *= scale;
              dp_h[d + 6] *= scale;
              thickness[d] = needed;
              for (int i = 0; i < number_of_atoms; ++i) {
                frac[i * 3 + d] /= scale;
              }
              smin[d] /= scale;
              smax[d] /= scale;
            }
            double frac_center = (smin[d] + smax[d]) * 0.5;
            double shift = 0.5 - frac_center;
            for (int i = 0; i < number_of_atoms; ++i) {
              frac[i * 3 + d] += shift;
            }
          }
        }

        // Convert back to Cartesian using (possibly inflated) dp_h
        for (int i = 0; i < number_of_atoms; ++i) {
          double sx = frac[i * 3];
          double sy = frac[i * 3 + 1];
          double sz = frac[i * 3 + 2];
          dp_position_cpu[i * 3]     = dp_h[0] * sx + dp_h[1] * sy + dp_h[2] * sz;
          dp_position_cpu[i * 3 + 1] = dp_h[3] * sx + dp_h[4] * sy + dp_h[5] * sz;
          dp_position_cpu[i * 3 + 2] = dp_h[6] * sx + dp_h[7] * sy + dp_h[8] * sz;
        }
      }
    }

    // Construct dp_box in DeePMD row-major format from (possibly inflated) dp_h
    // DeePMD box layout: row0=a, row1=b, row2=c (each as x,y,z)
    std::vector<double> dp_box;
    if (!long_range_cluster) {
      dp_box.resize(9);
      dp_box[0] = dp_h[0]; dp_box[1] = dp_h[3]; dp_box[2] = dp_h[6];
      dp_box[3] = dp_h[1]; dp_box[4] = dp_h[4]; dp_box[5] = dp_h[7];
      dp_box[6] = dp_h[2]; dp_box[7] = dp_h[5]; dp_box[8] = dp_h[8];
    }

    // Allocate output buffers
    dp_ene_all.resize(1, 0.0);
    dp_ene_atom.resize(number_of_atoms, 0.0);
    dp_force.resize(number_of_atoms * 3, 0.0);
    dp_vir_all.resize(9, 0.0);
    dp_vir_atom.resize(number_of_atoms * 9, 0.0);

    // Call DeePMD compute WITHOUT neighbor list — DeePMD handles PBC internally
    deep_pot.compute(dp_ene_all, dp_force, dp_vir_all, dp_ene_atom, dp_vir_atom,
                     dp_position_cpu, type_cpu, dp_box);

    // Copy results to GPU
    // Memory layout of e_f_v_gpu: e1..eN, fx1,fy1,fz1,...fxN,fyN,fzN, vxx1...
    e_f_v_gpu.copy_from_host(dp_ene_atom.data(), number_of_atoms, 0);
    e_f_v_gpu.copy_from_host(dp_force.data(), number_of_atoms * 3, number_of_atoms);
    e_f_v_gpu.copy_from_host(dp_vir_atom.data(), number_of_atoms * 9, number_of_atoms * 4);

    // Transpose forces/virials from DeePMD layout to GPUMD layout (no ghost folding)
    transpose_and_update_unit_no_ghost<<<grid_size, BLOCK_SIZE_FORCE>>>(
      e_f_v_gpu.data(),
      potential_per_atom.data(),
      force_per_atom.data(),
      virial_per_atom.data(),
      ener_unit_cvt_factor,
      force_unit_cvt_factor,
      virial_unit_cvt_factor,
      number_of_atoms);
    GPU_CHECK_KERNEL

    return;
  }
}
static __global__ void dp_wrap_reference_frame(int n, Box box, double* position)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n || (!box.pbc_x && !box.pbc_y && !box.pbc_z)) return;
  const double x = position[i], y = position[i+n], z = position[i+2*n];
  double sx = box.cpu_h[9]*x + box.cpu_h[10]*y + box.cpu_h[11]*z;
  double sy = box.cpu_h[12]*x + box.cpu_h[13]*y + box.cpu_h[14]*z;
  double sz = box.cpu_h[15]*x + box.cpu_h[16]*y + box.cpu_h[17]*z;
  if (box.pbc_x) sx -= floor(sx);
  if (box.pbc_y) sy -= floor(sy);
  if (box.pbc_z) sz -= floor(sz);
  position[i] = box.cpu_h[0]*sx + box.cpu_h[1]*sy + box.cpu_h[2]*sz;
  position[i+n] = box.cpu_h[3]*sx + box.cpu_h[4]*sy + box.cpu_h[5]*sz;
  position[i+2*n] = box.cpu_h[6]*sx + box.cpu_h[7]*sy + box.cpu_h[8]*sz;
}

bool DP::compute_frame_reference(
  const std::vector<Box>& boxes, const std::vector<int>& offsets,
  const GPU_Vector<int>& type, const GPU_Vector<double>& position,
  GPU_Vector<double>& potential, GPU_Vector<double>& force, GPU_Vector<double>& virial)
{
  const int total = static_cast<int>(type.size());
  if (boxes.empty() || offsets.size() != boxes.size() + 1 || offsets.front() != 0 ||
      offsets.back() != total || position.size() != size_t(total) * 3 ||
      potential.size() != size_t(total) || force.size() != size_t(total) * 3 ||
      virial.size() != size_t(total) * 9) return false;
  for (size_t b = 0; b < boxes.size(); ++b) {
    const int base = offsets[b], n = offsets[b + 1] - base;
    if (n <= 0 || base < 0 || offsets[b + 1] > total) return false;
  }
  const bool saved_frame_virial_requested = frame_virial_requested_;
  frame_virial_requested_ = false;
  frame_virial_frames_ = 0;
  for (size_t b = 0; b < boxes.size(); ++b) {
    const int base = offsets[b], n = offsets[b + 1] - base;
    if (frame_type.size() != static_cast<size_t>(n)) {
      frame_type.resize(n);
      frame_position.resize(size_t(n) * 3);
      frame_energy.resize(n);
      frame_force.resize(size_t(n) * 3);
      frame_atomic_virial.resize(size_t(n) * 9);
    }
    CHECK(gpuMemcpy(frame_type.data(), type.data() + base, sizeof(int) * n, gpuMemcpyDeviceToDevice));
    for (int c = 0; c < 3; ++c)
      CHECK(gpuMemcpy(frame_position.data() + c * n, position.data() + c * total + base,
                      sizeof(double) * n, gpuMemcpyDeviceToDevice));
    Box frame_box = boxes[b];
    if (dp_neighbor.NN.size() != static_cast<size_t>(n)) {
      dp_neighbor.initialize(rc, n, MAX_NEIGH_NUM_DP, true);
      dp_NN_local.resize(n);
      dp_NL_local.resize(dp_neighbor.NL.size());
      dp_box_valid_ = false;
    }
    dp_wrap_reference_frame<<<(n - 1) / BLOCK_SIZE_FORCE + 1, BLOCK_SIZE_FORCE>>>(
      n, frame_box, frame_position.data());
    GPU_CHECK_KERNEL
    compute(frame_box, frame_type, frame_position, frame_energy, frame_force, frame_atomic_virial);
    CHECK(gpuMemcpy(potential.data() + base, frame_energy.data(), sizeof(double) * n, gpuMemcpyDeviceToDevice));
    for (int c = 0; c < 3; ++c)
      CHECK(gpuMemcpy(force.data() + c * total + base, frame_force.data() + c * n,
                      sizeof(double) * n, gpuMemcpyDeviceToDevice));
    for (int c = 0; c < 9; ++c)
      CHECK(gpuMemcpy(virial.data() + c * total + base, frame_atomic_virial.data() + c * n,
                      sizeof(double) * n, gpuMemcpyDeviceToDevice));
  }
  frame_virial_requested_ = saved_frame_virial_requested;
  return true;
}

#ifndef USE_HIP
#include "dp_batch.cuh"
#else
bool DP::compute_frame_batch(const std::vector<Box>&, const std::vector<int>&, const GPU_Vector<int>&, const GPU_Vector<double>&, GPU_Vector<double>&, GPU_Vector<double>&, GPU_Vector<double>&, const Box*, int, bool, bool) { return false; }
#endif

#endif
