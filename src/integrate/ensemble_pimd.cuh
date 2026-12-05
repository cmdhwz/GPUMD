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
#include "utilities/gpu_macro.cuh"
#ifdef USE_HIP
  #include <hiprand/hiprand_kernel.h>
#else
  #include <curand_kernel.h>
#endif
#include <random>
#include <string>
#include <vector>

class Ensemble_PIMD : public Ensemble
{
public:
  Ensemble_PIMD(const std::vector<std::string>& tokens, const Box& box);
  static int pressure_components(int n) {
    return n == 9 || n == 10 ? 1 : n == 13 || n == 16 ? 3 : n == 19 || n == 25 ? 6 : 0;
  }
  void set_replica_seed(unsigned long long seed) { replica_seeded_ = true; replica_seed_ = seed; }
  std::string get_rng_state();
  void set_rng_state(const std::string& state);
  void set_pressure_ramp(const std::vector<double>& stop);
  void set_batch_skip_thermo(bool value) { batch_skip_thermo_ = value; }

  void initialize_run(
    const double time_step,
    Atom& atom,
    Box& box,
    const std::vector<Group>& group) override;

  int get_number_of_beads() const
  {
    return number_of_beads;
  }

  double get_temperature1() const
  {
    return temperature1_;
  }

  double get_temperature2() const
  {
    return temperature2_;
  }

  int get_num_target_pressure_components() const
  {
    return num_target_pressure_components;
  }

  void compute1(
    const double time_step,
    const int step,
    const int number_of_steps,
    const std::vector<Group>& group,
    Box& box,
    Atom& atom,
    GPU_Vector<double>& thermo) override;

  void compute2(
    const double time_step,
    const int step,
    const int number_of_steps,
    const std::vector<Group>& group,
    Box& box,
    Atom& atom,
    GPU_Vector<double>& thermo,
    Force& force) override;

  void set_local_options(
    const bool use_exact_propagator,
    const double pile_scale,
    const bool fix_com,
    const bool reseed_from_centroid);
  void set_restart_temperature(const double value);
  bool uses_scr_barostat() const { return use_scr_barostat; }
  bool uses_eco_pimd() const { return use_eco_pimd; }
  void get_ring_polymer_energy(
    const GPU_Vector<double>& mass, double& kinetic, double& spring, double& nonham_work);
  void reset_nonham_work();

protected:
  bool replica_seeded_ = false;
  unsigned long long replica_seed_ = 0;
  bool pressure_ramp_ = false;
  bool batch_skip_thermo_ = false;
  double pressure_start_[6] = {0.0};
  double pressure_stop_[6] = {0.0};
  int number_of_atoms = 0;
  int number_of_beads = 0;
  bool thermostat_internal = false;
  bool thermostat_centroid = false;
  bool use_exact_propagator_ = true;
  double pile_scale_ = 2.0;
  bool fix_com_ = true;
  bool reseed_from_centroid_ = false;
  double omega_n;
  bool use_eco_pimd = false;
  bool use_scr_barostat = false;
  bool eco_frequencies_reported = false;
  double eco_omega_max_cm1 = 0.0;
  double eco_last_temperature = -1.0;
  double temperature1_ = 0.0;
  double temperature2_ = 0.0;
  double elastic_modulus_[6] = {0.0};
  double tau_p_ = 0.0;
  GPU_Vector<gpurandState> curand_states;
  GPU_Vector<double*> position_beads;
  GPU_Vector<double*> velocity_beads;
  GPU_Vector<double*> potential_beads;
  GPU_Vector<double*> force_beads;
  GPU_Vector<double*> virial_beads;
  GPU_Vector<double> transformation_matrix;
  GPU_Vector<double> free_ring_polymer_frequency;
  GPU_Vector<double> free_ring_polymer_cosine;
  GPU_Vector<double> free_ring_polymer_sine;
  GPU_Vector<double> position_normal;
  GPU_Vector<double> velocity_normal;
  std::vector<double> eco_mode_factors;
  std::vector<double> eco_independent_frequencies;
  bool free_ring_polymer_propagator_initialized_ = false;
  double free_ring_polymer_cached_omega_n_ = 0.0;
  double free_ring_polymer_cached_time_step_ = 0.0;
  GPU_Vector<double> kinetic_energy_virial_part;
  GPU_Vector<double> nonham_work_per_atom_;

  GPU_Vector<double> sum_1024; // for intermidiate summation

  void initialize(Atom& atom);
  void update_free_ring_polymer_propagator_(const double time_step);
  void update_eco_modes();
  void langevin(const double time_step, Atom& atom);
  std::mt19937 rng;
  void initialize_rng();
};
