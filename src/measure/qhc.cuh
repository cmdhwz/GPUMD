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
#include "action.cuh"
#include "utilities/gpu_vector.cuh"
#include <cstdio>
#include <string>
#include <vector>

class QHC : public Action
{
public:
  explicit QHC(const std::vector<std::string>& tokens);
  ~QHC() override;

  int sample_interval = 1;
  int Nc = 1;
  int output_interval = 1;
  int half_width_fs = 0; // 0 = auto from target temperature
  bool save_stream = false;

  void set_output_directory(const std::string& dir) { output_directory_ = dir; }
  void set_output_suffix(const std::string& suffix) { suffix_ = suffix; }
  void set_default_temperature(double temperature) { default_temperature_ = temperature; }
  void set_packed_source(const Atom& packed, int offset) { packed_ = &packed; offset_ = offset; }
  void set_replay_context(bool use_wpe, int simultaneous) { use_wpe_ = use_wpe; simultaneous_ = simultaneous > 0 ? simultaneous : 1; }
  void set_replay_lines(const std::vector<std::string>& lines) { replay_lines_ = lines; }
  void parse(const std::vector<std::string>& tokens);

  void pre_run(
    const int number_of_steps,
    const double time_step,
    Integrate& integrate,
    std::vector<Group>& group,
    Atom& atom,
    Box& box,
    Force& force) override;

  void end_of_step(
    const int number_of_steps,
    int step,
    const int fixed_group,
    const int move_group,
    const double global_time,
    const double temperature,
    Integrate& integrate,
    Box& box,
    std::vector<Group>& group,
    GPU_Vector<double>& thermo,
    Atom& atom,
    Force& force) override;

  void post_run(
    Atom& atom,
    Box& box,
    Integrate& integrate,
    const int number_of_steps,
    const double time_step,
    const double temperature) override;

private:
  static constexpr int STAGE_FRAMES = 64;

  void capture_frame(Integrate& integrate, Box& box, Atom& atom);
  void flush_stage();
  void release_buffers();
  void cleanup_tmp_file();

  std::string output_directory_;
  std::string suffix_;
  const Atom* packed_ = nullptr;
  const std::vector<Group>* groups_ = nullptr;
  int offset_ = 0;
  bool use_wpe_ = false;
  int simultaneous_ = 1;
  int stage_frames_ = 1;
  double explicit_temperature_ = 0.0;
  double default_temperature_ = 0.0;
  double target_temperature_ = 0.0;
  int half_w_ = 1;
  std::vector<std::string> replay_lines_;

  int n_atoms_ = 0;
  int total_expected_frames_ = 0;
  int captured_frames_ = 0;
  int staged_frames_ = 0;
  bool use_disk_ = false;
  bool classical_unwrap_initialized_ = false;
  FILE* tmp_centroid_file_ = nullptr;

  GPU_Vector<double> stage_gpu_;   // STAGE_FRAMES * 6 * N
  GPU_Vector<double> prev_q_gpu_;  // 3 * N (only allocated for P == 1)
  double* stage_host_ = nullptr;   // pinned host bounce buffer
  std::vector<double> ram_frames_; // in-RAM storage when <= 1 GiB
};
