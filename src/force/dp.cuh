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

#ifdef USE_DEEPMD
#pragma once
#include "DeepPot.h"
#include "neighbor.cuh"
#include "potential.cuh"
#include <memory>
#include <stdio.h>
#include <vector>
#include <cstddef>

namespace deepmd_compat = deepmd;
struct DPFrameCells { int nx, ny, nz, base; double reach[3]; };
struct DPThickGrid { int nx, ny, nz, sx, sy, sz, cell_base; double wx, wy, wz; };

// DP neighbor list, which is the same as lammps neighbor list
struct DP_NL {
  int inum;
  std::vector<int> ilist;
  std::vector<int> numneigh;
  std::vector<int*> firstneigh;
  std::vector<int> neigh_storage;
};

enum {
  GHOST_X = 0,      // 0b001
  GHOST_Y = 1,      // 0b010
  GHOST_XY = 2,     // 0b011
  GHOST_Z = 3,      // 0b100
  GHOST_XZ = 4,     // 0b101
  GHOST_YZ = 5,     // 0b110
  GHOST_XYZ = 6     // 0b111
};

class DP : public Potential
{
public:
  using Potential::compute;
  DP(const char*, int, const std::vector<std::string>&);
  virtual ~DP(void);
  virtual void compute(
    Box& box,
    const GPU_Vector<int>& type,
    const GPU_Vector<double>& position,
    GPU_Vector<double>& potential,
    GPU_Vector<double>& force,
    GPU_Vector<double>& virial);
  void set_neighbor_rebuild(const bool value) override;
  bool can_compute_pimd_batch(
    Box& box, int number_of_atoms, int number_of_beads);
  bool compute_pimd_batch(
    Box& box,
    const GPU_Vector<int>& type,
    const std::vector<GPU_Vector<double>*>& position_beads,
    const std::vector<GPU_Vector<double>*>& potential_beads,
    const std::vector<GPU_Vector<double>*>& force_beads,
    const std::vector<GPU_Vector<double>*>& virial_beads);
  void set_pimd_batch_profile(const bool enabled) override;
  void set_pimd_batch_source_count_options(
    const bool use_neighbor_counts, const bool validate_counts);
  void set_pimd_batch_edge_fill_4_threads(const bool enabled);
  void reset_pimd_batch_timing() override;
  void print_pimd_batch_timing() const;
  void initialize_dp(const char* filename_dp, const std::vector<std::string>& settings_types);
  void reset_frame_geometry_cache() {
    batch_fixed_input = nullptr;
    batch_model_type_src_ = nullptr;
    batch_cand_valid_ = false;
    batch_cand_cells_ready_ = false;
    batch_cand_storage_ = 0;
    batch_cand_boxes_cache_.clear();
  }
  // fixed_geometry requires immutable device boxes until the cache is reset.
  bool compute_frame_batch(const std::vector<Box>&, const std::vector<int>&,
    const GPU_Vector<int>&, const GPU_Vector<double>&, GPU_Vector<double>&,
    GPU_Vector<double>&, GPU_Vector<double>&, const Box*, int, bool = true, bool = false);
  bool compute_frame_reference(const std::vector<Box>&, const std::vector<int>&,
    const GPU_Vector<int>&, const GPU_Vector<double>&, GPU_Vector<double>&,
    GPU_Vector<double>&, GPU_Vector<double>&);
  bool supports_atomic_virial() const { return deep_pot.supports_atomic_virial(); }
  bool enable_batch_dual_graph() {
#ifdef DEEPMD_HAS_BATCH_DUAL_GRAPH
    return deep_pot.enable_batch_dual_graph();
#else
    return false;
#endif
  }
  void set_frame_virial_requested(bool requested) {
    frame_virial_requested_ = requested;
    frame_virial_frames_ = 0;
  }
  const double* frame_virial(int expected_frames) const {
    return expected_frames > 0 && expected_frames == frame_virial_frames_
      ? frame_virial_.data() : nullptr;
  }

protected:
  GPU_Vector<int> batch_source, batch_head, batch_next, batch_invalid, batch_frame_offsets;
  GPU_Vector<int> batch_src_count, batch_source_cursor, batch_excluded;
  GPU_Vector<std::int64_t> batch_counts, batch_edge_offsets, batch_model_type;
  GPU_Vector<std::int64_t> batch_dest_rows, batch_source_rows, batch_node_counts, batch_edge_total;
  GPU_Vector<float> batch_edge_vec;
  GPU_Vector<double> batch_energy, batch_force_rm, batch_virial_rm;
  GPU_Vector<Box> batch_boxes;
  GPU_Vector<DPFrameCells> batch_cells;
  const Box* batch_fixed_input = nullptr;
  // Skin-cached candidate CSR for fixed-geometry transport batches
  GPU_Vector<DPFrameCells> batch_cand_cells;
  GPU_Vector<double> batch_pos_ref;
  GPU_Vector<int> batch_cand_counts, batch_cand_offsets, batch_cand_j;
  GPU_Vector<std::int64_t> batch_cand_abc;
  GPU_Vector<int> batch_counts32, batch_edge_offsets32;
  GPU_Vector<int> batch_need_rebuild, batch_cand_total;
  // Thick-box contiguous cell-sorted buffers & AoS float4 centered wrapped positions
  GPU_Vector<float> batch_pos4;            // 4 * n floats (aligned float4)
  GPU_Vector<float> batch_sorted_pos4;     // 4 * n floats (aligned float4)
  GPU_Vector<int> batch_sorted_id, batch_sorted_type;
  GPU_Vector<int> batch_atom_cell, batch_cell_counts, batch_cell_offsets, batch_cell_cursor;
  GPU_Vector<int> batch_atom_frame;
  GPU_Vector<DPThickGrid> batch_thick_grids;
  int batch_cell_scan_n_ = 0;
  size_t batch_cell_scan_bytes_ = 0;
  int* batch_rebuild_host_ = nullptr;
  bool batch_cand_valid_ = false;
  bool batch_excluded_symmetric_ = true;
  bool batch_cand_cells_ready_ = false;
  std::vector<Box> batch_cand_boxes_cache_;
  const int* batch_model_type_src_ = nullptr;
  int batch_cand_storage_ = 0;
  size_t batch_scan32_bytes_ = 0;
  int batch_scan32_n_ = 0;
  GPU_Vector<unsigned char> batch_cub_scratch;
  std::vector<int> batch_excluded_host, batch_offsets_host;
  std::vector<Box> batch_boxes_host_cache;
  int batch_max_frame_atoms = 0;
  GPU_Vector<int> frame_type;
  GPU_Vector<double> frame_position, frame_energy, frame_force, frame_atomic_virial;
  // dp coeff
  double ener_unit_cvt_factor;
  double dist_unit_cvt_factor;
  double force_unit_cvt_factor;
  double virial_unit_cvt_factor;
  bool atom_spin_flag;
  bool single_model;

  // neighbor-list skin cache
  double neighbor_skin;
  double neighbor_cutoff;
  bool nlist_cache_valid;
  bool deepmd_device_api_available;
  int cached_num_all_atoms;
  int cached_nghost;
  int cached_ndanger;
  int cached_number_of_atoms;
  int cached_pbc_x;
  int cached_pbc_y;
  int cached_pbc_z;
  double cached_box_h[9];

  // Device-resident neighbor list: the global list is built at rc + skin and
  // reused across steps until an atom drifts more than skin/2, then filtered
  // to the true cutoff rc each step.
  Neighbor dp_neighbor;
  bool neighbor_always_rebuild_ = false;
  bool dp_box_valid_ = false;
  double dp_box_h_[9] = {};
  int dp_pbc_[3] = {};
  GPU_Vector<int> dp_pair_keep_;
  int dp_pair_stride_ = 0;
  GPU_Vector<int> dp_NN_local;   // per-step neighbor counts within rc
  GPU_Vector<int> dp_NL_local;   // per-step neighbor list within rc (stride N)
  DP_NL dp_nl;
  GPU_Vector<double> dp_position_gpu;
  std::vector<int> type_cpu;
  GPU_Vector<double> e_f_v_gpu;     // a temporary variable to save dp energy, force and virial

  // Atoms that need periodic DP image atoms are marked as dangerous.
  // Ghost atoms are translated by lattice-vector shifts, including triclinic cells.
  int nghost;                       // number of ghost atoms
  int ndanger;                      // number of dangerous atoms
  GPU_Vector<int> type_ghost;       // type of ghost atoms, nghost x 1
  GPU_Vector<int> ghost_count;      // count of ghost atoms for each local atom, number_of_atoms x 1
  GPU_Vector<int> ghost_sum;        // exclusive scan of ghost_count
  GPU_Vector<int> ghost_id_map;     // dangerous-atom ghost ids, ndanger x max_ghost_num_each_danger
  GPU_Vector<int> danger_flag;      // 1 if dangerous, 0 if not, number_of_atoms x 1
  GPU_Vector<int> danger_list;      // for each local atom: -1 or dense index in dangerous atom list
  GPU_Vector<int> danger_atoms;     // reverse map: dangerous atom list -> local atom index

  // dp instance
  deepmd_compat::DeepPot deep_pot;

  GPU_Vector<double> f_ghost;
  GPU_Vector<double> v_ghost;
  std::vector<int> cpu_NL;
  GPU_Vector<double> dp_position_gpu_trans;
  std::vector<double> dp_position_cpu;

  // Fully device-resident edge path (SeZM/DPA4): build the neighbor list and
  // the compact edge schema on the GPU, run the exported model on those device
  // tensors, and scatter the device outputs back into GPUMD arrays.  No host
  // neighbor-list build and no per-step host-device coordinate/result copies.
  // Non-canonical: [source, destination] pairs; canonical: source followed
  // by a padded source_order array.
  GPU_Vector<int> dp_edge_index;
  GPU_Vector<float> dp_edge_vec_float;
  GPU_Vector<double> dp_edge_vec;    // [nedge * 3] minimum-image bond vectors
  GPU_Vector<int> dp_edge_offset;    // [nloc] exclusive scan of NN
  GPU_Vector<double> dp_atom_energy_gpu;  // [nloc]
  GPU_Vector<double> dp_force_rowmajor;   // [nloc * 3] row-major model force
  GPU_Vector<double> dp_atom_virial_gpu;  // [nloc * 9] row-major model virial

  struct PIMD_Batch_Stage_Timing
  {
    long long calls = 0;
    double neighbor_global = 0.0;
    double local_filter = 0.0;
    double edge_count = 0.0;
    double canonical_graph = 0.0;
    double canonical_graph_buffer_meta_nodes = 0.0;
    double canonical_graph_edge_fill = 0.0;
    double canonical_graph_source_scan_rows = 0.0;
    double canonical_graph_source_order_guard = 0.0;
    double deepmd_inference = 0.0;
    double deepmd_api_call = 0.0;
    double deepmd_post_return_gpu_wait = 0.0;
    double scatter = 0.0;
    long long total_edges_sum = 0;
    int total_edges_max = 0;
    double neighbor_pointer_setup = 0.0;
    double neighbor_distance_check = 0.0;
    double neighbor_flag_transfer = 0.0;
    double neighbor_rebuild = 0.0;
    long long neighbor_rebuild_beads = 0;
  };

  struct PIMD_Batch_Data
  {
    int number_of_atoms = 0;
    int number_of_beads = 0;
    int local_neighbor_capacity = 0;
    std::vector<std::unique_ptr<Neighbor>> beads;
    std::vector<Neighbor*> neighbor_ptrs;
    GPU_Vector<int> NN_local_all;
    GPU_Vector<int> NL_local_all;
    GPU_Vector<int> edge_offset_all;
    std::vector<double*> position_ptrs_host;
    GPU_Vector<double*> position_ptrs;
    GPU_Vector<int*> NN_global_ptrs;
    GPU_Vector<int*> NL_global_ptrs;
    GPU_Vector<double*> x0_ptrs;
    GPU_Vector<double*> y0_ptrs;
    GPU_Vector<double*> z0_ptrs;
    GPU_Vector<int> rebuild_flags;
    GPU_Vector<int> any_rebuild;
    GPU_Vector<int> active_bead_ids;
    GPU_Vector<int> cell_count_batch;
    GPU_Vector<int> cell_count_sum_batch;
    GPU_Vector<int> cell_contents_batch;
    GPU_Vector<int> cell_keys_batch;
    std::vector<double*> x0_ptrs_host;
    std::vector<double*> y0_ptrs_host;
    std::vector<double*> z0_ptrs_host;
    bool pointer_arrays_initialized = false;
    int cell_stride = 0;
    GPU_Vector<int> edge_bases_device;
    GPU_Vector<int> edge_counts_device;
    std::vector<double*> output_ptrs_host;
    GPU_Vector<double*> output_ptrs;
    bool neighbor_box_snapshot_valid = false;
    double neighbor_box_h[9] = {};
    int neighbor_pbc_x = 0;
    int neighbor_pbc_y = 0;
    int neighbor_pbc_z = 0;
    bool ignore_neighbor_image_shift = false;
    PIMD_Batch_Stage_Timing timing;
    GPU_Vector<double> model_type;
    GPU_Vector<double> n_node;
    GPU_Vector<double> destination_row_ptr;
    GPU_Vector<double> source_row_ptr;
    GPU_Vector<int> source_count;
    GPU_Vector<int> source_cursor;
    GPU_Vector<int> source_storage;
    GPU_Vector<int> source_count_mismatches;
    GPU_Vector<float> edge_vec;
    GPU_Vector<double> atom_energy;
    GPU_Vector<double> force_rowmajor;
    GPU_Vector<double> atom_virial;
  };

  bool pimd_batch_profile_enabled_ = false;
  bool pimd_batch_use_neighbor_source_counts_ = false;
  bool pimd_batch_validate_source_counts_ = false;
  bool pimd_batch_edge_fill_4_threads_ = false;
  std::unique_ptr<PIMD_Batch_Data> pimd_batch_data_;

  gpuStream_t canonical_stream_ = nullptr;
  gpuEvent_t canonical_inputs_ready_ = nullptr;
  gpuEvent_t canonical_outputs_ready_ = nullptr;
  GPU_Vector<std::int64_t> canonical_source_order_;
  GPU_Vector<std::int64_t> canonical_model_type_;
  GPU_Vector<double> frame_virial_;
  bool frame_virial_requested_ = false;
  int frame_virial_frames_ = 0;
  GPU_Vector<unsigned char> canonical_scan_scratch_;
  GPU_Vector<int> canonical_edge_total_;
  int canonical_edge_bucket_ = 0;
  int choose_canonical_edge_storage(int nedge);
  void begin_canonical_graph();
  void end_canonical_graph();
  void submit_canonical_graph(
    double* energy, double* force, double* atomic_virial,
    const std::int64_t* type, const std::uint32_t* source, const float* edge_vec,
    const std::int64_t* dest_rows, const std::int64_t* source_rows,
    const std::int64_t* source_order, int nloc, int nall, std::int64_t storage);
  void submit_canonical_graph_batch(
    double* energy, double* force, double* atomic_virial,
    const std::int64_t* type, const std::uint32_t* source, const float* edge_vec,
    const std::int64_t* dest_rows, const std::int64_t* source_rows,
    const std::int64_t* source_order, const std::int64_t* counts,
    int frames, int nodes, std::int64_t storage);

  struct Image_Graph_Data {
    GPU_Vector<int> cells, head, next, invalid, source_count, source_offsets, source_cursor, source_storage;
    GPU_Vector<double> counts, destination_rows, total, model_type, source_rows, n_node;
    GPU_Vector<double> atom_energy, force_rowmajor, atom_virial;
    GPU_Vector<float> edge_vec;
    GPU_Vector<double*> position_ptrs, output_ptrs;
    std::vector<double*> position_ptrs_host, output_ptrs_host;
    long long calls = 0, edges_sum = 0;
    int edges_max = 0;
    double graph_seconds = 0, inference_seconds = 0, scatter_seconds = 0;
  };
  std::unique_ptr<Image_Graph_Data> image_graph_data_;
  bool compute_image_graph(
    Box& box, const GPU_Vector<int>& type,
    const std::vector<GPU_Vector<double>*>& positions,
    const std::vector<GPU_Vector<double>*>& potentials,
    const std::vector<GPU_Vector<double>*>& forces,
    const std::vector<GPU_Vector<double>*>& virials);

  void compute_gpu_edges(
    Box& box,
    const GPU_Vector<int>& type,
    const GPU_Vector<double>& position_per_atom,
    GPU_Vector<double>& potential_per_atom,
    GPU_Vector<double>& force_per_atom,
    GPU_Vector<double>& virial_per_atom);

  // skin-cache helper buffers
  GPU_Vector<double> position_ref_gpu;
  GPU_Vector<double> disp_sq_gpu;
  GPU_Vector<int> ghost_owner;
  GPU_Vector<int> ghost_shift_x;
  GPU_Vector<int> ghost_shift_y;
  GPU_Vector<int> ghost_shift_z;

  // auxiliary buffers for packed neighbor-list transfer
  GPU_Vector<int> nl_offset_gpu;
  GPU_Vector<int> nl_packed_gpu;
  std::vector<int> nl_offset_cpu;

  // dp output vectors
  std::vector<double> dp_ene_all;
  std::vector<double> dp_ene_atom;
  std::vector<double> dp_force;
  std::vector<double> dp_vir_all;
  std::vector<double> dp_vir_atom;

  // registered (page-locked) host buffer metadata for faster H2D/D2H copies
  void* type_cpu_pinned_ptr;
  size_t type_cpu_pinned_bytes;
  void* dp_position_cpu_pinned_ptr;
  size_t dp_position_cpu_pinned_bytes;
  void* cpu_NL_pinned_ptr;
  size_t cpu_NL_pinned_bytes;
  void* nl_offset_cpu_pinned_ptr;
  size_t nl_offset_cpu_pinned_bytes;
  void* dp_numneigh_pinned_ptr;
  size_t dp_numneigh_pinned_bytes;
  void* dp_ene_atom_pinned_ptr;
  size_t dp_ene_atom_pinned_bytes;
  void* dp_force_pinned_ptr;
  size_t dp_force_pinned_bytes;
  void* dp_vir_atom_pinned_ptr;
  size_t dp_vir_atom_pinned_bytes;

  void set_dp_coeff();
  void release_pinned_host_buffers();
};
#endif
