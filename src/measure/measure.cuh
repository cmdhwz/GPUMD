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
#include "compact_writer.cuh"
#include "utilities/gpu_vector.cuh"
#include "model/atom.cuh"
#include "model/group.cuh"
#include "model/box.cuh"
#include "integrate/thermo.cuh"
#include <memory>
#include <string>
#include <vector>

class Atom;
class Box;
class Force;
class Group;
class Integrate;
class Ensemble;
class InterfaceGeometry;
class Measure
{
public:
  bool hac_terms = false;
  int hnemd_terms = -1; // unset, off, on for the current run
  int hac_sample_interval() const;
  int nve_thermo_interval = 0;
  void set_replay_run_input(const std::vector<std::string>& lines) { replay_lines_ = lines; }

  bool parse_action(
    const std::vector<std::string>& tokens,
    const int number_of_types,
    Integrate& integrate,
    std::vector<Group>& group,
    Atom& atom,
    Box& box,
    Force& force,
    const std::string& first_potential_filename);

  void pre_run(
    const int number_of_steps,
    const double time_step,
    Integrate& integrate,
    std::vector<Group>& group,
    Atom& atom,
    Box& box,
    Force& force,
    const bool velocity_correction_enabled);

  void setup_force(
    const double time_step,
    Integrate& integrate,
    std::vector<Group>& group,
    Atom& atom,
    Box& box,
    Force& force);

  void post_run(
    Atom& atom,
    Box& box,
    Integrate& integrate,
    const int number_of_steps,
    const double time_step,
    const double temperature);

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
    Force& force);

  void post_integrate1(
    const int step,
    const double time_step,
    Integrate& integrate,
    std::vector<Group>& group,
    Atom& atom,
    Box& box,
    Force& force);

  void pre_force(
    const int step,
    const double time_step,
    Integrate& integrate,
    std::vector<Group>& group,
    Atom& atom,
    Box& box,
    Force& force);

  void post_force(
    const int step,
    const double time_step,
    Integrate& integrate,
    std::vector<Group>& group,
    Atom& atom,
    Box& box,
    Force& force);

private:
  std::vector<std::unique_ptr<Action>> actions_;
  std::shared_ptr<InterfaceGeometry> interface_geometry_;
  std::vector<std::string> replay_lines_;
  std::unique_ptr<CompactWriter> compact_writer_;
  void* stats_stream_ = nullptr;
};

class Batch_Output
{
public:
  enum Fields { positions = 1, forces = 2, thermodynamics = 4, atomic_energy_or_virial = 8 };
  int fields_at_step(int step) const;
  static void write_batch_thermo(std::vector<std::unique_ptr<Batch_Output>>& outputs,
    int step, Box& batch_box, const std::vector<Box>& boxes, const Atom& atom, Integrate& integrate);
  Batch_Output(const std::vector<std::vector<std::string>>& commands, const std::string& directory,
    const Atom& batch_atom, int atom_offset, int atoms_in_trajectory,
    std::vector<Group>& frame_group, CompactWriter* compact_writer = nullptr);
  void pre_run(int steps, double dt, Integrate& integrate, Box& box, Force& force);
  void end_of_step(int steps, int step, double global_time, Integrate& integrate,
    Box& box, Atom& batch_atom, Force& force, int fields, const double* npt_thermo);
  void post_run(int steps, double dt, Integrate& integrate, Box& box);

private:
  Atom atom_;
  std::vector<Group>& group_;
  GPU_Vector<double> thermo_;
  Thermo batch_thermo_calculator_;
  GPU_Vector<double> batch_thermo_;
  GPU_Vector<int> batch_thermo_offsets_;
  GPU_Vector<Box> batch_thermo_boxes_;
  std::vector<double> batch_thermo_host_;
  struct ScheduledAction {
    int interval, fields;
    std::unique_ptr<Action> action;
  };
  std::vector<ScheduledAction> actions_;
  int atom_offset_;
  int batch_size_;
};
