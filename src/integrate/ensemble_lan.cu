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

/*----------------------------------------------------------------------------80
The Bussi-Parrinello integrator of the Langevin thermostat:
[1] G. Bussi and M. Parrinello, Phys. Rev. E 75, 056707 (2007).
------------------------------------------------------------------------------*/

#include "ensemble_lan.cuh"
#include "langevin_utilities.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/read_file.cuh"
#include <cstdlib>
#include <cstring>

static __global__ void initialize_batch_lan_states(
  gpurandState* states, int count, unsigned long long seed)
{
  int n = blockDim.x * blockIdx.x + threadIdx.x;
  if (n < count) gpurand_init(seed, n, 0, &states[n]);
}

static __global__ void gpu_batch_langevin(
  gpurandState* states, const int* offsets, const double* temperatures, double phase,
  double c1, double c2, const double* mass, double* vx, double* vy, double* vz,
  const double* force, int number_of_atoms, double time_step)
{
  const int lane = blockIdx.y;
  const int local = blockIdx.x * blockDim.x + threadIdx.x;
  const int start = offsets[lane];
  if (local < offsets[lane + 1] - start) {
    const int n = start + local;
    const double lane_c2 = temperatures ? sqrt((1 - c1 * c1) * K_B *
      (temperatures[2 * lane] + (temperatures[2 * lane + 1] - temperatures[2 * lane]) * phase)) : c2;
    const double c2m = lane_c2 * sqrt(1.0 / mass[n]);
    double x = vx[n], y = vy[n], z = vz[n];
    if (force) {
      const double mass_inv = 1.0 / mass[n];
      const double time_step_half = time_step * 0.5;
      x += (force[n] * mass_inv) * time_step_half;
      y += (force[n + number_of_atoms] * mass_inv) * time_step_half;
      z += (force[n + 2 * number_of_atoms] * mass_inv) * time_step_half;
    }
    gpurandState state = states[n];
    vx[n] = c1 * x + c2m * CURAND_NORMAL(&state);
    vy[n] = c1 * y + c2m * CURAND_NORMAL(&state);
    vz[n] = c1 * z + c2m * CURAND_NORMAL(&state);
    states[n] = state;
  }
}

static __global__ void gpu_batch_correct_and_verlet(
  const int* offsets, const double* sums, double time_step, int number_of_atoms,
  const double* mass, const double* force, double* position, double* velocity)
{
  const int lane = blockIdx.y;
  const int local = blockIdx.x * blockDim.x + threadIdx.x;
  const int start = offsets[lane];
  if (local < offsets[lane + 1] - start) {
    const int n = start + local;
    const double* momentum = sums ? sums + 4 * lane : device_momentum;
    const double inverse_of_total_mass = 1.0 / momentum[3];
    const double mass_inv = 1.0 / mass[n];
    const double time_step_half = time_step * 0.5;
    for (int d = 0; d < 3; ++d) {
      const int i = n + d * number_of_atoms;
      double v = velocity[i] - momentum[d] * inverse_of_total_mass;
      v += (force[i] * mass_inv) * time_step_half;
      velocity[i] = v;
      position[i] += v * time_step;
    }
  }
}

Ensemble_LAN::Ensemble_LAN() {}

Ensemble_LAN::Ensemble_LAN(
  const std::vector<std::string>& tokens, const std::vector<Group>& group)
{
  parse(tokens, group);
}

void Ensemble_LAN::parse_heat_groups(
  const std::vector<std::string>& tokens, const std::vector<Group>& group)
{
  if (!is_valid_int(tokens[5], &source)) {
    PRINT_INPUT_ERROR("Group ID for heat source should be an integer.");
  }
  if (!is_valid_int(tokens[6], &sink)) {
    PRINT_INPUT_ERROR("Group ID for heat sink should be an integer.");
  }
  if (group.size() < 1) {
    PRINT_INPUT_ERROR("Cannot heat/cold without grouping method.");
  }
  if (source == sink) {
    PRINT_INPUT_ERROR("Source and sink cannot be the same group.");
  }
  if (source < 0) {
    PRINT_INPUT_ERROR("Group ID for heat source should >= 0.");
  }
  if (source >= group[0].number) {
    PRINT_INPUT_ERROR("Group ID for heat source should < #groups.");
  }
  if (sink < 0) {
    PRINT_INPUT_ERROR("Group ID for heat sink should >= 0.");
  }
  if (sink >= group[0].number) {
    PRINT_INPUT_ERROR("Group ID for heat sink should < #groups.");
  }
}

void Ensemble_LAN::parse_heat_regions(const std::vector<std::string>& tokens)
{
  for (int i = 0; i < 6; ++i) {
    if (!is_valid_real(tokens[5 + i], &source_region[i])) {
      PRINT_INPUT_ERROR("Heat source region bounds should be numbers.");
    }
    if (!is_valid_real(tokens[11 + i], &sink_region[i])) {
      PRINT_INPUT_ERROR("Heat sink region bounds should be numbers.");
    }
  }
  for (int d = 0; d < 3; ++d) {
    int i = 2 * d;
    if (!(source_region[i] >= 0.0 && source_region[i] <= 1.0 &&
          source_region[i + 1] >= 0.0 && source_region[i + 1] <= 1.0)) {
      PRINT_INPUT_ERROR("Heat source region bounds should be in [0, 1].");
    }
    if (!(sink_region[i] >= 0.0 && sink_region[i] <= 1.0 &&
          sink_region[i + 1] >= 0.0 && sink_region[i + 1] <= 1.0)) {
      PRINT_INPUT_ERROR("Heat sink region bounds should be in [0, 1].");
    }
    if (source_region[i] >= source_region[i + 1]) {
      PRINT_INPUT_ERROR("Heat source region minimum should be smaller than maximum.");
    }
    if (sink_region[i] >= sink_region[i + 1]) {
      PRINT_INPUT_ERROR("Heat sink region minimum should be smaller than maximum.");
    }
  }
  if (
    source_region[0] < sink_region[1] && sink_region[0] < source_region[1] &&
    source_region[2] < sink_region[3] && sink_region[2] < source_region[3] &&
    source_region[4] < sink_region[5] && sink_region[4] < source_region[5]) {
    PRINT_INPUT_ERROR("Heat source and sink regions cannot overlap.");
  }
}

void Ensemble_LAN::parse(
  const std::vector<std::string>& tokens, const std::vector<Group>& group)
{
  const int num_param = tokens.size();
  if (tokens[1] == "nvt_lan") {
    type = EnsembleType::NVT_LAN;
    run_mode_ = RunMode::NVT;
    if (num_param != 5) {
      PRINT_INPUT_ERROR("ensemble nvt_lan should have 3 parameters.");
    }

    if (!is_valid_real(tokens[2], &temperature1_)) {
      PRINT_INPUT_ERROR("Initial temperature should be a number.");
    }
    if (temperature1_ <= 0.0) {
      PRINT_INPUT_ERROR("Initial temperature should > 0.");
    }
    if (!is_valid_real(tokens[3], &temperature2_)) {
      PRINT_INPUT_ERROR("Final temperature should be a number.");
    }
    if (temperature2_ <= 0.0) {
      PRINT_INPUT_ERROR("Final temperature should > 0.");
    }
    temperature = temperature1_;
    if (!is_valid_real(tokens[4], &temperature_coupling)) {
      PRINT_INPUT_ERROR("Temperature coupling should be a number.");
    }
    if (temperature_coupling < 1.0) {
      PRINT_INPUT_ERROR("Temperature coupling should >= 1.");
    }

    printf("Use NVT ensemble for this run.\n");
    printf("    choose the Langevin method.\n");
    printf("    initial temperature is %g K.\n", temperature1_);
    printf("    final temperature is %g K.\n", temperature2_);
    printf("    tau_T is %g time_step.\n", temperature_coupling);
    return;
  }

  if (tokens[1] != "heat_lan") {
    PRINT_INPUT_ERROR("Invalid Langevin ensemble type.");
  }
  type = EnsembleType::HEAT_LAN;
  if (num_param != 7 && num_param != 17) {
    PRINT_INPUT_ERROR("ensemble heat_lan should have 5 or 15 parameters.");
  }
  use_region = num_param == 17;
  run_mode_ = use_region ? RunMode::HEAT_REGION : RunMode::HEAT_GROUP;

  if (!is_valid_real(tokens[2], &temperature)) {
    PRINT_INPUT_ERROR("Temperature should be a number.");
  }
  if (temperature <= 0.0) {
    PRINT_INPUT_ERROR("Temperature should > 0.");
  }
  if (!is_valid_real(tokens[3], &temperature_coupling)) {
    PRINT_INPUT_ERROR("Temperature coupling should be a number.");
  }
  if (temperature_coupling < 1.0) {
    PRINT_INPUT_ERROR("Temperature coupling should >= 1.");
  }
  if (!is_valid_real(tokens[4], &delta_temperature)) {
    PRINT_INPUT_ERROR("Temperature difference should be a number.");
  }
  if (delta_temperature >= temperature || delta_temperature <= -temperature) {
    PRINT_INPUT_ERROR("|Temperature difference| is too large.");
  }

  if (use_region) {
    parse_heat_regions(tokens);
  } else {
    parse_heat_groups(tokens, group);
  }

  printf("Integrate with heating and cooling for this run.\n");
  printf("    choose the Langevin method.\n");
  printf("    average temperature is %g K.\n", temperature);
  printf("    tau_T is %g time_step.\n", temperature_coupling);
  printf("    delta_T is %g K.\n", delta_temperature);
  printf("    T_hot is %g K.\n", temperature + delta_temperature);
  printf("    T_cold is %g K.\n", temperature - delta_temperature);
  if (use_region) {
    printf(
      "    heat source fractional region is [%g, %g) [%g, %g) [%g, %g).\n",
      source_region[0],
      source_region[1],
      source_region[2],
      source_region[3],
      source_region[4],
      source_region[5]);
    printf(
      "    heat sink fractional region is [%g, %g) [%g, %g) [%g, %g).\n",
      sink_region[0],
      sink_region[1],
      sink_region[2],
      sink_region[3],
      sink_region[4],
      sink_region[5]);
  } else {
    printf("    heat source is group %d in grouping method 0.\n", source);
    printf("    heat sink is group %d in grouping method 0.\n", sink);
  }
}

double Ensemble_LAN::get_temperature1() const
{
  return temperature1_;
}

double Ensemble_LAN::get_temperature2() const
{
  return temperature2_;
}

void Ensemble_LAN::set_batch_rng(
  unsigned long long seed,
  const std::vector<int>& trajectory_ids,
  const std::vector<int>& lane_offsets,
  const int* lane_offsets_gpu,
  GPU_Vector<gpurandState>* states,
  const double* temperature_pairs)
{
  batch_states_ = states;
  batch_temperature_pairs_ = temperature_pairs;
  batch_seed_ = seed;
  batch_trajectory_ids_ = trajectory_ids;
  batch_lane_offsets_ = lane_offsets;
  batch_lane_offsets_gpu_ = lane_offsets_gpu;
  batch_max_atoms_ = 0;
  batch_mass_initialized_ = false;
  for (size_t i = 0; i < trajectory_ids.size() && i + 1 < lane_offsets.size(); ++i) {
    const int count = lane_offsets[i + 1] - lane_offsets[i];
    if (count > batch_max_atoms_) batch_max_atoms_ = count;
  }
}

void Ensemble_LAN::initialize_run(
  const double, Atom& atom, Box&, const std::vector<Group>& group)
{
  if (run_mode_ == RunMode::NONE) {
    return;
  }

  c1 = exp(-0.5 / temperature_coupling);
  if (run_mode_ == RunMode::NVT) {
    c2 = sqrt((1 - c1 * c1) * K_B * temperature);
    const int number_of_atoms = atom.number_of_atoms;
    int grid_size = (number_of_atoms - 1) / 128 + 1;
    if (batch_trajectory_ids_.empty()) {
      curand_states.resize(number_of_atoms);
      initialize_curand_states<<<grid_size, 128>>>(
        curand_states.data(), number_of_atoms, rand());
    } else {
      if (batch_max_atoms_ <= 0 ||
          batch_lane_offsets_.size() != batch_trajectory_ids_.size() + 1 ||
          batch_lane_offsets_.front() != 0 ||
          batch_lane_offsets_.back() != number_of_atoms)
        PRINT_INPUT_ERROR("Invalid nvt_batch Langevin RNG layout.");
      if (batch_states_->size() == 0) {
        batch_states_->resize(number_of_atoms);
        for (size_t i = 0; i < batch_trajectory_ids_.size(); ++i) {
          const int start = batch_lane_offsets_[i];
          const int count = batch_lane_offsets_[i + 1] - start;
          const unsigned long long seed = batch_seed_ + static_cast<unsigned long long>(batch_trajectory_ids_[i]);
          initialize_batch_lan_states<<<(count - 1) / 128 + 1, 128>>>(
            batch_states_->data() + start, count, seed);
        }
      }
    }
    GPU_CHECK_KERNEL
    return;
  }

  c2_source = sqrt((1 - c1 * c1) * K_B * (temperature + delta_temperature));
  c2_sink = sqrt((1 - c1 * c1) * K_B * (temperature - delta_temperature));

  if (run_mode_ == RunMode::HEAT_REGION) {
    const int number_of_atoms = atom.number_of_atoms;
    curand_states.resize(number_of_atoms);
    int grid_size = (number_of_atoms - 1) / 128 + 1;
    initialize_curand_states<<<grid_size, 128>>>(
      curand_states.data(), number_of_atoms, rand());
    GPU_CHECK_KERNEL
    energy_transferred[0] = 0.0;
    energy_transferred[1] = 0.0;
    initialize_group_kinetic_energy_workspace(4);
    return;
  }

  N_source = group[0].cpu_size[source];
  N_sink = group[0].cpu_size[sink];
  offset_source = group[0].cpu_size_sum[source];
  offset_sink = group[0].cpu_size_sum[sink];
  curand_states_source.resize(N_source);
  curand_states_sink.resize(N_sink);
  int grid_size_source = (N_source - 1) / 128 + 1;
  int grid_size_sink = (N_sink - 1) / 128 + 1;
  initialize_curand_states<<<grid_size_source, 128>>>(
    curand_states_source.data(), N_source, rand());
  GPU_CHECK_KERNEL
  initialize_curand_states<<<grid_size_sink, 128>>>(curand_states_sink.data(), N_sink, rand());
  GPU_CHECK_KERNEL
  energy_transferred[0] = 0.0;
  energy_transferred[1] = 0.0;
  initialize_group_kinetic_energy_workspace(2 * group[0].number);
}

// wrapper of the global Langevin thermostatting kernels
void Ensemble_LAN::integrate_nvt_lan_half(
  const GPU_Vector<double>& mass, GPU_Vector<double>& velocity_per_atom, double phase,
  Atom* fused_atom, bool first, double time_step)
{
  const int number_of_atoms = mass.size();

  c2 = sqrt((1 - c1 * c1) * K_B * temperature); // target temperature might change linearly

  if (!batch_trajectory_ids_.empty()) {
    gpu_batch_langevin<<<dim3((batch_max_atoms_ - 1) / 128 + 1, batch_trajectory_ids_.size()), 128>>>(
      batch_states_->data(), batch_lane_offsets_gpu_, batch_temperature_pairs_, phase, c1, c2,
      mass.data(), velocity_per_atom.data(), velocity_per_atom.data() + number_of_atoms,
      velocity_per_atom.data() + 2 * number_of_atoms,
      fused_atom && !first ? fused_atom->force_per_atom.data() : nullptr,
      number_of_atoms, time_step);
  } else {
    gpu_langevin<<<(number_of_atoms - 1) / 128 + 1, 128>>>(
      batch_states_ ? batch_states_->data() : curand_states.data(),
      number_of_atoms,
      c1,
      c2,
      mass.data(),
      velocity_per_atom.data(),
      velocity_per_atom.data() + number_of_atoms,
      velocity_per_atom.data() + 2 * number_of_atoms);
  }
  GPU_CHECK_KERNEL

  const bool is_batch = !batch_trajectory_ids_.empty();
  const int replicas = is_batch ? static_cast<int>(batch_trajectory_ids_.size()) : 1;
  const int n = is_batch ? batch_max_atoms_ : number_of_atoms;
  if (is_batch && batch_momentum_.size() != 4 * replicas) {
    batch_momentum_.resize(4 * replicas);
    batch_mass_initialized_ = false;
  }
  double* sums = is_batch ? batch_momentum_.data() : nullptr;
  const int* offsets = is_batch ? batch_lane_offsets_gpu_ : nullptr;
  gpu_find_momentum<<<dim3(is_batch && batch_mass_initialized_ ? 3 : 4, replicas), 1024>>>(
    n,
    mass.data(),
    velocity_per_atom.data(),
    velocity_per_atom.data() + number_of_atoms,
    velocity_per_atom.data() + 2 * number_of_atoms, sums, offsets);
  GPU_CHECK_KERNEL
  if (is_batch) batch_mass_initialized_ = true;

  if (fused_atom && first) {
    gpu_batch_correct_and_verlet<<<dim3((n - 1) / 128 + 1, replicas), 128>>>(
      batch_lane_offsets_gpu_, sums, time_step, number_of_atoms, mass.data(),
      fused_atom->force_per_atom.data(), fused_atom->position_per_atom.data(),
      velocity_per_atom.data());
  } else {
    gpu_correct_momentum<<<dim3((n - 1) / 128 + 1, replicas), 128>>>(
      n,
      velocity_per_atom.data(),
      velocity_per_atom.data() + number_of_atoms,
      velocity_per_atom.data() + 2 * number_of_atoms, sums, offsets);
  }
  GPU_CHECK_KERNEL
}

// wrapper of the local Langevin thermostatting kernels
void Ensemble_LAN::integrate_heat_lan_half(
  const std::vector<Group>& group,
  const GPU_Vector<double>& mass,
  GPU_Vector<double>& velocity_per_atom)
{
  const int number_of_atoms = mass.size();

  const int Ng = group[0].number;
  std::vector<double>& ek2 = group_kinetic_energy_cpu_;
  GPU_Vector<double>& ke = group_kinetic_energy_;

  find_ke<<<Ng, 512>>>(
    group[0].size.data(),
    group[0].size_sum.data(),
    group[0].contents.data(),
    mass.data(),
    velocity_per_atom.data(),
    velocity_per_atom.data() + number_of_atoms,
    velocity_per_atom.data() + 2 * number_of_atoms,
    ke.data());
  GPU_CHECK_KERNEL

  gpu_langevin<<<(N_source - 1) / 128 + 1, 128>>>(
    curand_states_source.data(),
    N_source,
    offset_source,
    group[0].contents.data(),
    c1,
    c2_source,
    mass.data(),
    velocity_per_atom.data(),
    velocity_per_atom.data() + number_of_atoms,
    velocity_per_atom.data() + 2 * number_of_atoms);
  GPU_CHECK_KERNEL

  gpu_langevin<<<(N_sink - 1) / 128 + 1, 128>>>(
    curand_states_sink.data(),
    N_sink,
    offset_sink,
    group[0].contents.data(),
    c1,
    c2_sink,
    mass.data(),
    velocity_per_atom.data(),
    velocity_per_atom.data() + number_of_atoms,
    velocity_per_atom.data() + 2 * number_of_atoms);
  GPU_CHECK_KERNEL

  find_ke<<<Ng, 512>>>(
    group[0].size.data(),
    group[0].size_sum.data(),
    group[0].contents.data(),
    mass.data(),
    velocity_per_atom.data(),
    velocity_per_atom.data() + number_of_atoms,
    velocity_per_atom.data() + 2 * number_of_atoms,
    ke.data() + Ng);
  GPU_CHECK_KERNEL

  ke.copy_to_host(ek2.data());
  energy_transferred[0] += ek2[source] * 0.5;
  energy_transferred[1] += ek2[sink] * 0.5;
  energy_transferred[0] -= ek2[Ng + source] * 0.5;
  energy_transferred[1] -= ek2[Ng + sink] * 0.5;
}

void Ensemble_LAN::integrate_heat_lan_region_half(
  const Box& box,
  const GPU_Vector<double>& position_per_atom,
  const GPU_Vector<double>& mass,
  GPU_Vector<double>& velocity_per_atom)
{
  const int number_of_atoms = mass.size();
  std::vector<double>& ek2 = group_kinetic_energy_cpu_;
  GPU_Vector<double>& ke = group_kinetic_energy_;

  find_ke_region<<<2, 512>>>(
    number_of_atoms,
    box,
    source_region[0],
    source_region[1],
    source_region[2],
    source_region[3],
    source_region[4],
    source_region[5],
    sink_region[0],
    sink_region[1],
    sink_region[2],
    sink_region[3],
    sink_region[4],
    sink_region[5],
    position_per_atom.data(),
    position_per_atom.data() + number_of_atoms,
    position_per_atom.data() + 2 * number_of_atoms,
    mass.data(),
    velocity_per_atom.data(),
    velocity_per_atom.data() + number_of_atoms,
    velocity_per_atom.data() + 2 * number_of_atoms,
    ke.data());
  GPU_CHECK_KERNEL

  gpu_langevin_region<<<(number_of_atoms - 1) / 128 + 1, 128>>>(
    curand_states.data(),
    number_of_atoms,
    box,
    source_region[0],
    source_region[1],
    source_region[2],
    source_region[3],
    source_region[4],
    source_region[5],
    sink_region[0],
    sink_region[1],
    sink_region[2],
    sink_region[3],
    sink_region[4],
    sink_region[5],
    c1,
    c2_source,
    c2_sink,
    position_per_atom.data(),
    position_per_atom.data() + number_of_atoms,
    position_per_atom.data() + 2 * number_of_atoms,
    mass.data(),
    velocity_per_atom.data(),
    velocity_per_atom.data() + number_of_atoms,
    velocity_per_atom.data() + 2 * number_of_atoms);
  GPU_CHECK_KERNEL

  find_ke_region<<<2, 512>>>(
    number_of_atoms,
    box,
    source_region[0],
    source_region[1],
    source_region[2],
    source_region[3],
    source_region[4],
    source_region[5],
    sink_region[0],
    sink_region[1],
    sink_region[2],
    sink_region[3],
    sink_region[4],
    sink_region[5],
    position_per_atom.data(),
    position_per_atom.data() + number_of_atoms,
    position_per_atom.data() + 2 * number_of_atoms,
    mass.data(),
    velocity_per_atom.data(),
    velocity_per_atom.data() + number_of_atoms,
    velocity_per_atom.data() + 2 * number_of_atoms,
    ke.data() + 2);
  GPU_CHECK_KERNEL

  ke.copy_to_host(ek2.data());
  energy_transferred[0] += ek2[0] * 0.5;
  energy_transferred[1] += ek2[1] * 0.5;
  energy_transferred[0] -= ek2[2] * 0.5;
  energy_transferred[1] -= ek2[3] * 0.5;
}

void Ensemble_LAN::compute1(
  const double time_step,
  const int step,
  const int number_of_steps,
  const std::vector<Group>& group,
  Box& box,
  Atom& atom,
  GPU_Vector<double>& thermo)
{
  if (type == EnsembleType::NVT_LAN) {
    if (!batch_trajectory_ids_.empty() && fixed_group == -1) {
      integrate_nvt_lan_half(
        atom.mass, atom.velocity_per_atom, double(step) / number_of_steps, &atom, true, time_step);
      return;
    }
    integrate_nvt_lan_half(atom.mass, atom.velocity_per_atom, double(step) / number_of_steps);

    velocity_verlet(
      true,
      time_step,
      group,
      atom.mass,
      atom.force_per_atom,
      atom.position_per_atom,
      atom.velocity_per_atom);
  } else {
    if (use_region) {
      integrate_heat_lan_region_half(
        box, atom.position_per_atom, atom.mass, atom.velocity_per_atom);
    } else {
      integrate_heat_lan_half(group, atom.mass, atom.velocity_per_atom);
    }

    velocity_verlet(
      true,
      time_step,
      group,
      atom.mass,
      atom.force_per_atom,
      atom.position_per_atom,
      atom.velocity_per_atom);
  }
}

void Ensemble_LAN::compute2(
  const double time_step,
  const int step,
  const int number_of_steps,
  const std::vector<Group>& group,
  Box& box,
  Atom& atom,
  GPU_Vector<double>& thermo,
  Force& force)
{
  if (type == EnsembleType::NVT_LAN) {
    if (!batch_trajectory_ids_.empty() && fixed_group == -1) {
      integrate_nvt_lan_half(
        atom.mass, atom.velocity_per_atom, double(step) / number_of_steps, &atom, false, time_step);
      return;
    }
    velocity_verlet(
      false,
      time_step,
      group,
      atom.mass,
      atom.force_per_atom,
      atom.position_per_atom,
      atom.velocity_per_atom);

    integrate_nvt_lan_half(atom.mass, atom.velocity_per_atom, double(step) / number_of_steps);

    if (batch_trajectory_ids_.empty()) find_thermo(
      box.get_volume(),
      group,
      atom.mass,
      atom.potential_per_atom,
      atom.velocity_per_atom,
      atom.virial_per_atom,
      thermo);
  } else {
    velocity_verlet(
      false,
      time_step,
      group,
      atom.mass,
      atom.force_per_atom,
      atom.position_per_atom,
      atom.velocity_per_atom);

    if (use_region) {
      integrate_heat_lan_region_half(
        box, atom.position_per_atom, atom.mass, atom.velocity_per_atom);
    } else {
      integrate_heat_lan_half(group, atom.mass, atom.velocity_per_atom);
    }
  }
}
