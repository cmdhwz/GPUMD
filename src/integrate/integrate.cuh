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

#include "ensemble.cuh"
#include "model/box.cuh"
#include "model/group.cuh"
#include <memory>
#include <string>
#include <vector>

class Atom;

class Integrate
{
private:
  std::unique_ptr<Ensemble> ensemble_;
  GPU_Vector<Box> pimd_batch_boxes_;
  bool pimd_replica_seeded_ = false;
  unsigned long long pimd_replica_seed_ = 0;
  std::string pimd_rng_state_;

  EnsembleType type = EnsembleType::UNKNOWN;
  int fixed_group = -1; // ID of the group in which the atoms will be fixed
  int move_group = -1;  // ID of the group in which the atoms will move with a constant velocity
  int fixed_grouping_method = 0;
  int move_grouping_method = 0;
  double move_velocity[3];

  double temperature1; // target initial temperature for a run
  double temperature2; // target final temperature for a run
  double temperature;  // initial target temperature that parse_ensemble records
  int num_target_pressure_components;
  int deform_x = 0;
  int deform_y = 0;
  int deform_z = 0;
  int deform_xy = 0;
  int deform_xz = 0;
  int deform_yz = 0;

  // PIMD
  int number_of_beads;

  double hac_normalization_temperature_ = 0.0;
  bool pimd_use_exact_propagator_ = true;
  double pimd_pile_scale_ = 2.0;
  bool pimd_fix_com_ = true;
  bool pimd_reseed_from_centroid_ = false;
  bool pimd_restart_read_this_run_ = false;
  bool pimd_previous_run_was_pimd_ = false;
  bool ring_polymer_temperature_is_set_ = false;
  bool ring_polymer_temperature_is_explicit_ = false;

  void apply_pimd_options_();

public:
  void set_pimd_replica_seed(unsigned long long seed);
  std::string get_pimd_rng_state();
  void set_pimd_rng_state(const std::string& state);
  void pimd_batch_initialize_boxes(const std::vector<Box*>& boxes);
  Box* pimd_batch_device_boxes() { return pimd_batch_boxes_.data(); }
  static void pimd_batch_compute1(double, int, int, const std::vector<Group>&, const std::vector<Integrate*>&, const std::vector<Atom*>&, const std::vector<Box*>&, const std::vector<GPU_Vector<double>*>&);
  static void pimd_batch_compute2(double, int, int, const std::vector<Group>&, const std::vector<Integrate*>&, const std::vector<Atom*>&, const std::vector<Box*>&, const std::vector<GPU_Vector<double>*>&, bool, Force&);
  bool has_ensemble() const;
  Ensemble* get_ensemble();
  EnsembleType get_type() const;
  int get_fixed_group() const;
  int get_move_group() const;
  int get_fixed_grouping_method() const;
  int get_move_grouping_method() const;
  double get_temperature1() const;
  double get_temperature2() const;
  // The initial target temperature that parse_ensemble records from the ensemble.
  // It stays fixed during the run, and ensembles without a target temperature leave it unchanged.
  double get_temperature() const;
  // The target temperature that the ensemble applies in the current step, ramped from
  // temperature1 to temperature2 over the run.
  double get_target_temperature_of_step() const;
  // The atoms that the temperature counts: all atoms except those of the fixed and move groups.
  int get_number_of_atoms_for_temperature(
    const int number_of_atoms, const std::vector<Group>& group) const;
  int get_num_target_pressure_components() const;
  int get_number_of_beads() const;
  int get_deform_x() const;
  int get_deform_y() const;
  int get_deform_z() const;
  int get_deform_xy() const;
  int get_deform_xz() const;
  int get_deform_yz() const;
  double get_hac_normalization_temperature() const;
  bool get_use_scr_barostat() const;
  bool get_use_eco_pimd() const;
  bool pimd_restart_read_this_run() const;
  bool pimd_reseed_from_centroid() const;
  bool pimd_previous_run_was_pimd() const;
  bool ring_polymer_temperature_is_set() const;
  bool ring_polymer_temperature_is_explicit() const;
  void set_pimd_use_exact_propagator(bool value);
  void set_pimd_pile_scale(double value);
  void set_pimd_fix_com(bool value);
  void arm_pimd_reseed_from_centroid();
  void mark_pimd_restart_read();
  void restore_pimd_restart_temperature(double value);
  const double* get_energy_transferred() const;
  const std::vector<double>& get_energy_transferred_n() const;
  void find_thermo(
    const double volume,
    const std::vector<Group>& group,
    const GPU_Vector<double>& mass,
    const GPU_Vector<double>& potential_per_atom,
    const GPU_Vector<double>& velocity_per_atom,
    const GPU_Vector<double>& virial_per_atom,
    GPU_Vector<double>& thermo);
  void set_deform(
    int deform_x,
    int deform_y,
    int deform_z,
    int deform_xy,
    int deform_xz,
    int deform_yz);

  void initialize(
    double time_step,
    Atom& atom,
    Box& box,
    const std::vector<Group>& group);

  void finalize(const Atom& atom, const Box& box);

  void compute1(
    const double time_step,
    const int step,
    const int number_of_steps,
    const std::vector<Group>& group,
    Box& box,
    Atom& atom,
    GPU_Vector<double>& thermo);

  void compute2(
    const double time_step,
    const int step,
    const int number_of_steps,
    const std::vector<Group>& group,
    Box& box,
    Atom& atom,
    GPU_Vector<double>& thermo,
    Force& force);

  // get inputs from run.in
  void parse_ensemble(
    const std::vector<std::string>& tokens,
    const Atom& atom,
    const Box& box,
    const std::vector<Group>& group);
  void parse_fix(const std::vector<std::string>& tokens, const std::vector<Group>& group);
  void parse_move(const std::vector<std::string>& tokens, const std::vector<Group>& group);
};
