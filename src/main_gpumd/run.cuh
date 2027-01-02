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

class Force;
class Integrate;
class Measure;
class RunInput;

#include "force/force.cuh"
#include "force/oh_wall.cuh"
#include "integrate/integrate.cuh"
#include "integrate/batch_npt.cuh"
#include "measure/measure.cuh"
#include "model/atom.cuh"
#include "model/box.cuh"
#include "model/group.cuh"
#include "model/read_xyz.cuh"
#include "utilities/common.cuh"
#include "utilities/gpu_vector.cuh"
#include "velocity.cuh"
#include "pimd_batch_checkpoint.cuh"
#include <chrono>
#include <string>
#include <vector>
#include <utility>

using BatchTemperatureSchedule = std::vector<std::map<int, std::pair<double, double>>>;

enum class StructureBackend { Auto, Native, Wpe };

struct StructureBatchProgress {
  std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
  long double total = 0, completed = 0;
  size_t batch = 0, batches = 0, stages = 0, lanes = 0;
  std::string name;
};

struct HnemdWarmupState
{
  Atom atom;
  std::vector<Box> boxes;
  std::vector<int> offsets;
  std::vector<std::vector<Group>> groups;
  int number_of_types;
  OhWallState oh_wall;
  bool same_binding(int a, const HnemdWarmupState& other, int b) const;
};

class Run
{
public:
  Run(const RunInput& run_input, const std::vector<std::string>& batch_files = {}, const std::vector<std::string>& batch_outputs = {}, double batch_temperature = 0.0, const std::string& reference_file = {}, bool native_batch = false, bool hnemd_batch = false, const Atom* snapshot = nullptr, const Box* snapshot_box = nullptr, const OhWallState* snapshot_wall = nullptr);
  Run(const RunInput& run_input, const std::vector<BatchInput>& inputs, const std::vector<int>& ids,
      unsigned long long seed, double initial_temperature, const NptPressureSchedule& pressures,
      const BatchTemperatureSchedule& temperatures, StructureBackend backend = StructureBackend::Auto,
      StructureBatchProgress* progress = nullptr);
  Run(const std::vector<const HnemdWarmupState*>& warmups, const std::vector<int>& source_lanes,
      const std::vector<std::string>& batch_outputs, double batch_temperature, bool native_batch,
      const std::vector<HnemdLane>& lanes);
  void take_hnemd_warmup(HnemdWarmupState& state);
  void run_hnemd(const RunInput& run_input);
  void snapshot(Atom& output, Box& output_box, OhWallState* output_wall = nullptr);

private:
  void execute_run_in(const RunInput& run_input);
  void perform_a_run(const int number_of_steps, const RunInput& run_input);
  void compute_force();
  void parse_one_keyword(
    const std::vector<std::string>& tokens, const RunInput& run_input);

  // keyword parsing functions
  void parse_velocity(const std::vector<std::string>& tokens);
  void parse_change_box(const std::vector<std::string>& tokens);
  void parse_correct_velocity(
    const std::vector<std::string>& tokens, const std::vector<Group>& group);
  void parse_time_step(const std::vector<std::string>& tokens);
  void parse_run(const std::vector<std::string>& tokens, const RunInput& run_input);

  int number_of_types; // number of atom types
  int has_velocity_in_xyz = 0;
  bool has_seen_dftd3_command = false;
  bool has_seen_kspace_command = false;
  bool has_replicate_ = false;
  bool mc_pending_ = false;
  int replicate_size_[3] = {1, 1, 1};
  std::string first_potential_filename_;
  double global_time = 0.0; // run time of entire simulation (fs)
  long long completed_steps_ = 0;
  PimdRestartDump pimd_dump_;
  std::string pimd_input_;
  bool lift_pimd_ = false;
  double time_step = 1.0 / TIME_UNIT_CONVERSION;
  double max_distance_per_step = -1.0;
  Atom atom;
  GPU_Vector<double> thermo; // some thermodynamic quantities
  Velocity velocity;
  Box box;
  std::vector<Group> group;
  StructureBatchProgress* structure_progress_ = nullptr;
  bool structure_nve_ = false;
  bool structure_heat_ = false;
  bool nvt_batch_ = false; // shared structure-batch inputs and per-case outputs
  std::unique_ptr<Batch_NPT> npt_;
  const BatchTemperatureSchedule* batch_temperatures_ = nullptr;
  size_t batch_stage_ = 0;
  GPU_Vector<double> temperature_pairs_gpu_;
  bool previous_npt_stage_ = false;
  std::vector<Box> nvt_boxes_;
  std::vector<int> nvt_lane_offsets_;
  GPU_Vector<Box> nvt_boxes_gpu_;
  GPU_Vector<int> nvt_atom_lane_gpu_;
  GPU_Vector<int> nvt_lane_offsets_gpu_;
  std::vector<int> nvt_ids_;
  unsigned long long nvt_seed_ = 0;
  std::vector<std::vector<Group>> nvt_groups_;
  std::vector<std::string> nvt_directories_;
  std::vector<std::string> nve_restart_stems_;
  std::vector<std::vector<std::string>> nvt_output_commands_;
  std::vector<std::vector<std::string>> heat_output_commands_;
  std::vector<std::vector<std::string>> stage_commands_;

  Force force;
  OhWall oh_wall_;
  Integrate integrate;
  Measure measure;
};
