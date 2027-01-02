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
class OhWall;

// The WPE PIMD interface accepts at most this many bindings per force queue.
constexpr int WPE_MAX_QUEUE_LANES = 128;

struct WpeBatchPointers {
  double *position, *potential, *force, *virial;
};

class Force
{
public:
  Force(void);
  const WpeBatchPointers* hnemd_wpe_lanes() {
#ifdef GPUMD_WPE_ENABLED
    if (!use_native_batch_ && wpe_batch_request_count_ > 1)
      return wpe_queue_buffers_.pointers.data();
#endif
    return nullptr;
  }
  void set_deepmd_batch(bool enabled);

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
    int* position_image = nullptr,
    OhWall* oh_wall = nullptr);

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
    int current_number_of_atoms, const Box& box, bool qnep_hopping = false,
    bool local_virial = false);
  void set_nve_batch_native(bool enabled) { use_native_batch_ = enabled; }
  void set_wpe_batch_check_interval(unsigned long long interval)
  {
    wpe_batch_check_interval_ = interval;
    wpe_batch_check_interval_explicit_ = true;
  }
  bool set_nvt_batch_info(const std::vector<Box>& boxes, bool wpe_queue_compatible) {
    nvt_batch_boxes_ = boxes;
    use_native_batch_ =
      boxes.size() > 1 &&
      (!wpe_queue_compatible || boxes.size() > static_cast<size_t>(WPE_MAX_QUEUE_LANES));
    return use_native_batch_;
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
  Potential* get_interface_observer() { return interface_nep_observer_.get(); }

private:
  bool deepmd_batch_ = true;
  bool deepmd_batch_explicit_ = false;
  std::unique_ptr<Potential> interface_nep_observer_;
#ifdef GPUMD_WPE_ENABLED
  WpeGpumdStageState wpe_stage_state_;
  int wpe_batch_request_count_ = 0;
  unsigned long long wpe_batch_evaluations_ = 0;
  unsigned long long wpe_batch_check_interval_ = 10000;
  bool wpe_batch_check_interval_explicit_ = false;
  bool wpe_batch_check_interval_resolved_ = false;
  bool wpe_fused_pbc_ = false;
  bool wpe_qnep_batch_ = false;
  std::vector<std::unique_ptr<Potential>> wpe_lane_potentials_;
  void resolve_wpe_batch_check_interval(bool hnemd_batch);
  struct WpeBatchLane {
    GPU_Vector<double> position, potential, force, virial;
    Box box;
  };
  std::vector<Box> nvt_batch_boxes_;
  bool use_native_batch_ = false;
  std::string batch_model_file_;
  WpeStageInfo batch_reference_stage_{};
  struct WpeBatchBuffers {
    std::vector<std::unique_ptr<WpeBatchLane>> lanes;
    GPU_Vector<int> shared_type;
    GPU_Vector<WpeBatchPointers> pointers;
  } wpe_queue_buffers_;
  void check_wpe_batch(WpeBatchBuffers& buffers, int real_lanes, int atoms_per_lane, const char* mode);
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
