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

struct PimdKickLane { int atoms; int beads; const double* mass; double** force; double** velocity; };

struct PimdPropagationLane { int atoms, beads; double omega; bool eco; const double* eco_factors; const double* matrix; double** position; double** velocity; double* position_normal; double* velocity_normal; };

struct PimdLangevinLane { int atoms, beads; bool active, centroid, eco; double temperature, coupling, omega; const double* eco_factors; const double* matrix; const double* mass; double** velocity; double* velocity_normal; gpurandState* states; double* momentum; };

struct PimdThermoLane { int atoms; double nkbt; const double* kinetic; const double* potential; const double* virial; double* thermo; bool active; };
struct PimdThermoPrepLane { int atoms, beads; bool active; double** position; double** velocity; double** potential; double** force; double** virial; double* avg_position; double* avg_velocity; double* avg_potential; double* avg_force; double* avg_virial; double* kinetic; };

struct PimdBarostatLane { int atoms, beads, components; bool scr, ramp; double start[6], stop[6], coupling[6]; double** position; double* centroid; double* thermo; gpurandState* rng; double mu[9]; };

class Ensemble_PIMD : public Ensemble
{
public:
  Ensemble_PIMD(const std::vector<std::string>& tokens, const Box& box, bool verbose = true);

  static int pressure_components(int parameter_count)
  {
    switch (parameter_count) {
      case 9: case 10: return 1;
      case 13: case 16: return 3;
      case 19: case 25: return 6;
      default: return 0;
    }
  }

  void set_replica_seed(unsigned long long seed) { replica_seeded_ = true; replica_seed_ = seed; }
  std::string get_rng_state();
  void set_rng_state(const std::string& state);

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

  static void batch_update_thermo(const std::vector<Ensemble_PIMD*>& lanes, const std::vector<Atom*>& atoms, const std::vector<GPU_Vector<double>*>& thermos, bool pressure_only, const Box* device_boxes);
  static void batch_barostat(int step, int steps, const std::vector<Ensemble_PIMD*>& lanes, const std::vector<Atom*>& atoms, const std::vector<GPU_Vector<double>*>& thermos, Box* boxes);
  void batch_set_temperature();
  void batch_lift_legacy(Box& box, Atom& atom);
  static void batch_langevin(double time_step, const std::vector<Ensemble_PIMD*>& lanes, const std::vector<Atom*>& atoms);
  void batch_prepare1(const double time_step, const int step, const int number_of_steps, const std::vector<Group>& group, Box& box, Atom& atom, GPU_Vector<double>& thermo);
  static void batch_propagate(double time_step, const std::vector<Ensemble_PIMD*>& lanes);
  void batch_finish1(const double time_step, const int step, const int number_of_steps, const std::vector<Group>& group, Box& box, Atom& atom, GPU_Vector<double>& thermo);
  void batch_finish2(const double time_step, const int step, const int number_of_steps, const std::vector<Group>& group, Box& box, Atom& atom, GPU_Vector<double>& thermo);
  static void batch_half_kick(double time_step, const std::vector<Ensemble_PIMD*>& lanes, const std::vector<Atom*>& atoms);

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

  bool sample_centroid_qv(Atom& atom, double* dst_q, double* dst_v, const Box& box) override;

protected:
  int number_of_atoms = 0;
  int number_of_beads = 0;
  bool thermostat_internal = false;
  bool thermostat_centroid = false;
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
  bool replica_seeded_ = false;
  unsigned long long replica_seed_ = 0;
  bool pressure_ramp_ = false;
  double target_pressure_stop_[6] = {0.0};
  GPU_Vector<gpurandState> curand_states;
  GPU_Vector<gpurandState> barostat_state_;
  GPU_Vector<PimdBarostatLane> batch_barostat_device_;
  GPU_Vector<PimdThermoPrepLane> batch_thermo_prep_device_;
  std::vector<PimdThermoPrepLane> batch_thermo_prep_host_;
  std::vector<PimdBarostatLane> batch_barostat_host_;
  GPU_Vector<double*> position_beads;
  GPU_Vector<double*> velocity_beads;
  GPU_Vector<double*> potential_beads;
  GPU_Vector<double*> force_beads;
  GPU_Vector<double*> virial_beads;
  GPU_Vector<double> transformation_matrix;
  GPU_Vector<double> position_normal;
  GPU_Vector<double> velocity_normal;
  GPU_Vector<double> eco_mode_factors;
  GPU_Vector<double> kinetic_energy_virial_part;
  GPU_Vector<double> momentum_beads_;
  std::vector<double> eco_independent_frequencies;

  std::vector<PimdKickLane> batch_kick_host_;
  std::vector<PimdPropagationLane> batch_propagation_host_;
  std::vector<PimdLangevinLane> batch_langevin_host_;
  std::vector<PimdThermoLane> batch_thermo_host_;
  GPU_Vector<PimdKickLane> batch_kick_device_;
  GPU_Vector<PimdPropagationLane> batch_propagation_device_;
  GPU_Vector<PimdLangevinLane> batch_langevin_device_;
  GPU_Vector<PimdThermoLane> batch_thermo_device_;

  GPU_Vector<double> sum_1024; // for intermidiate summation

  void initialize(Atom& atom);
  void prepare_thermo_(Atom& atom);
  void update_thermo_(Box& box, Atom& atom, GPU_Vector<double>& thermo);
  void apply_barostat_(int step, int number_of_steps, Box& box, Atom& atom, GPU_Vector<double>& thermo);
  void update_eco_modes();
  void langevin(const double time_step, Atom& atom);
  std::mt19937 rng;
  void initialize_rng();
};
