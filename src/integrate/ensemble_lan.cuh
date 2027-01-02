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
#include <string>
#include "utilities/gpu_macro.cuh"
#ifdef USE_HIP
  #include <hiprand/hiprand_kernel.h>
#else
  #include <curand_kernel.h>
#endif

class Ensemble_LAN : public Ensemble
{
public:
  Ensemble_LAN();
  Ensemble_LAN(
    const std::vector<std::string>& tokens, const std::vector<Group>& group);

  double get_temperature1() const;
  double get_temperature2() const;
  void set_batch_rng(
    unsigned long long seed,
    const std::vector<int>& trajectory_ids,
    const std::vector<int>& lane_offsets,
    const int* lane_offsets_gpu,
    GPU_Vector<gpurandState>* states,
    const double* temperature_pairs);
  bool uses_region_heat_bath() const;
  const double* get_energy_transferred() override;
  void set_batch_groups(const std::vector<std::vector<Group>>& groups) { batch_groups_ = &groups; }
  const double* batch_heat_energy() const { return batch_energy_.size() ? batch_energy_.data() : nullptr; }

  void initialize_run(
    const double time_step, Atom& atom, Box& box, const std::vector<Group>& group) override;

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

protected:
  int N_source, N_sink, offset_source, offset_sink;
  bool use_region = false;
  double source_region[6];
  double sink_region[6];
  double c1, c2, c2_source, c2_sink;
  GPU_Vector<gpurandState> curand_states;
  GPU_Vector<double> batch_momentum_;
  bool batch_mass_initialized_ = false;
  GPU_Vector<gpurandState> curand_states_source;
  GPU_Vector<gpurandState> curand_states_sink;
  GPU_Vector<double> heat_group_partials_, heat_group_energy_;

  void
  integrate_nvt_lan_half(const GPU_Vector<double>& mass, GPU_Vector<double>& velocity_per_atom,
                         double phase, Atom* fused_atom = nullptr, bool first = false,
                         double time_step = 0.0);

  void integrate_heat_lan_half(
    const std::vector<Group>& group,
    const GPU_Vector<double>& mass,
    GPU_Vector<double>& velocity_per_atom);

  void integrate_heat_lan_region_half(
    const Box& box,
    const GPU_Vector<double>& position_per_atom,
    const GPU_Vector<double>& mass,
    GPU_Vector<double>& velocity_per_atom);

private:
  enum class RunMode
  {
    NONE,
    NVT,
    HEAT_GROUP,
    HEAT_REGION
  };

  void parse(
    const std::vector<std::string>& tokens, const std::vector<Group>& group);
  void parse_heat_groups(
    const std::vector<std::string>& tokens, const std::vector<Group>& group);
  void parse_heat_regions(const std::vector<std::string>& tokens);

  RunMode run_mode_ = RunMode::NONE;
  double temperature1_ = 0.0;
  double temperature2_ = 0.0;
  unsigned long long batch_seed_ = 0;
  std::vector<int> batch_trajectory_ids_;
  std::vector<int> batch_lane_offsets_;
  const int* batch_lane_offsets_gpu_ = nullptr;
  const double* batch_temperature_pairs_ = nullptr;
  int batch_max_atoms_ = 0;
  GPU_Vector<gpurandState>* batch_states_ = nullptr;
  const std::vector<std::vector<Group>>* batch_groups_ = nullptr;
  GPU_Vector<int> batch_fixed_, batch_bath_indices_, batch_bath_offsets_;
  GPU_Vector<double> batch_energy_;
  void batch_verlet(bool first, double time_step, Atom& atom);
  void batch_heat_half(Atom& atom);
};
