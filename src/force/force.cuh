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
#include "potential.cuh"
#ifdef GPUMD_WPE_ENABLED
#include "wpe_stage.cuh"
#endif
#include "utilities/common.cuh"
#include <memory>
#include <stdio.h>
#include <string>
#include <vector>

class RunInput;

// The WPE PIMD interface accepts at most this many bindings per force queue.
constexpr int WPE_MAX_QUEUE_LANES = 128;

#ifdef GPUMD_WPE_ENABLED
struct WpePackedImage {
  int lane;
  double shift[3];
};
struct WpeBatchPointers {
  double *position, *potential, *force, *virial;
};
#endif

class Force
{
public:
  Force(void);

  void parse_potential(
    const std::vector<std::string>& tokens,
    const Box& box,
    const int number_of_atoms,
    const RunInput& run_input);

  void compute(
    Box& box,
    GPU_Vector<double>& position_per_atom,
    GPU_Vector<int>& type,
    const std::vector<Group>& group,
    GPU_Vector<double>& potential_per_atom,
    GPU_Vector<double>& force_per_atom,
    GPU_Vector<double>& virial_per_atom);

  void compute(
    Box& box,
    GPU_Vector<double>& position_per_atom,
    GPU_Vector<int>& type,
    const std::vector<Group>& group,
    GPU_Vector<double>& potential_per_atom,
    GPU_Vector<double>& force_per_atom,
    GPU_Vector<double>& virial_per_atom,
    GPU_Vector<double>& velocity_per_atom,
    GPU_Vector<double>& mass_per_atom,
    int* position_image = nullptr);

  // Zeroes the given arrays and evaluates one potential alone into them. The positions and the
  // float box are read as they are.
  void compute_one_potential(
    const int potential_index,
    Box& box,
    GPU_Vector<double>& position_per_atom,
    GPU_Vector<int>& type,
    const std::vector<Group>& group,
    GPU_Vector<double>& potential_per_atom,
    GPU_Vector<double>& force_per_atom,
    GPU_Vector<double>& virial_per_atom);

#ifdef GPUMD_WPE_ENABLED
  void wpe_process_command(
    const std::vector<std::string>& tokens,
    int current_number_of_atoms, const Box& box);
  void set_nvt_batch_boxes(const std::vector<Box>& boxes, bool shared_type) {
    nvt_batch_boxes_ = boxes;
    nvt_shared_type_ = shared_type;
    nvt_batch_boxes_gpu_.resize(boxes.size());
    nvt_batch_boxes_gpu_.copy_from_host(boxes.data());
  }
#endif

  void finalize();

  int get_number_of_types(FILE* fid_potential);
  void set_multiple_potentials_mode(std::string mode);
  void set_temperature_range(
    const double temperature1, const double temperature2, const int number_of_steps);
  void advance_temperature();
  int get_number_of_potentials() const;
  Potential& get_potential(const int index);

private:
#ifdef GPUMD_WPE_ENABLED
  WpeGpumdStageState wpe_stage_state_;
  int wpe_batch_request_count_ = 0;
  unsigned long long wpe_batch_evaluations_ = 0;
  unsigned long long wpe_batch_check_interval_ = 1000;
  struct WpeBatchLane {
    GPU_Vector<double> position, potential, force, virial;
    GPU_Vector<int> type;
    Box box;
  };
  std::vector<Box> nvt_batch_boxes_;
  bool nvt_shared_type_ = false;
  GPU_Vector<Box> nvt_batch_boxes_gpu_;
  std::string batch_model_file_;
  WpeStageInfo batch_reference_stage_{};
  bool nvt_packed_ = false;
  int nvt_packed_atoms_ = 0;
  double nvt_packed_cutoff_ = 0;
  Box nvt_packed_box_;
  std::vector<WpePackedImage> nvt_images_host_;
  std::vector<int> nvt_centers_host_;
  GPU_Vector<WpePackedImage> nvt_images_;
  GPU_Vector<int> nvt_centers_, nvt_packed_type_;
  GPU_Vector<double> nvt_packed_position_, nvt_packed_pe_, nvt_packed_force_, nvt_packed_virial_;
  void prepare_nvt_packed(const std::string&, int);
  struct WpeBatchBuffers {
    std::vector<std::unique_ptr<WpeBatchLane>> lanes;
    GPU_Vector<int> shared_type;
    GPU_Vector<WpeBatchPointers> pointers;
  } wpe_queue_buffers_;
  void check_wpe_batch(WpeBatchBuffers& buffers, int real_lanes, int atoms_per_lane);
  void compute_wpe_batch(Box&, GPU_Vector<double>&, GPU_Vector<int>&,
    GPU_Vector<double>&, GPU_Vector<double>&, GPU_Vector<double>&);
#endif
  std::unique_ptr<Potential> create_potential(
    const std::vector<std::string>& tokens,
    FILE* fid_potential,
    char* potential_name,
    const int num_types,
    const Box& box,
    const int number_of_atoms,
    const RunInput& run_input,
    bool& is_nep);

  double temperature = 0;
  double delta_T;
  std::vector<std::unique_ptr<Potential>> potentials;
  bool is_fcp = false;
  bool has_non_nep = false;
  std::string multiple_potentials_mode_ = "observe"; // "observe" or "average"
  std::string atom_types[NUM_ELEMENTS];

  void check_types(const std::string& file_potential);
  void prepare_compute(
    const int number_of_atoms,
    Box& box,
    GPU_Vector<double>& position_per_atom,
    GPU_Vector<double>& potential_per_atom,
    GPU_Vector<double>& force_per_atom,
    GPU_Vector<double>& virial_per_atom,
    int* position_image);
  void compute_potentials(
    const int number_of_atoms,
    Box& box,
    GPU_Vector<double>& position_per_atom,
    GPU_Vector<int>& type,
    const std::vector<Group>& group,
    GPU_Vector<double>& potential_per_atom,
    GPU_Vector<double>& force_per_atom,
    GPU_Vector<double>& virial_per_atom);
  void compute_single_potential(
    Potential& potential,
    Box& box,
    GPU_Vector<double>& position_per_atom,
    GPU_Vector<int>& type,
    const std::vector<Group>& group,
    GPU_Vector<double>& potential_per_atom,
    GPU_Vector<double>& force_per_atom,
    GPU_Vector<double>& virial_per_atom);
};
