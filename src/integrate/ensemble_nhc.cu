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
The Nose-Hoover chain thermostat
[1] M. E. Tuckerman, Statistical Mechanics: Theory and Molecular Simulation.
Oxford University Press, 2010.
------------------------------------------------------------------------------*/

#include "ensemble_nhc.cuh"
#include "measure/hnemd_force.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/read_file.cuh"
#include <cmath>
#include <cstring>
#include <vector>
#define DIM 3

Ensemble_NHC::Ensemble_NHC(
  const std::vector<std::string>& tokens, const std::vector<Group>& group)
{
  parse(tokens, group);
}

void Ensemble_NHC::parse_heat_groups(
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

void Ensemble_NHC::parse(
  const std::vector<std::string>& tokens, const std::vector<Group>& group)
{
  const int num_param = tokens.size();
  if (tokens[1] == "nvt_nhc") {
    type = EnsembleType::NVT_NHC;
    if (num_param != 5) {
      PRINT_INPUT_ERROR("ensemble nvt_nhc should have 3 parameters.");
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
    printf("    choose the Nose-Hoover chain method.\n");
    printf("    initial temperature is %g K.\n", temperature1_);
    printf("    final temperature is %g K.\n", temperature2_);
    printf("    tau_T is %g time_step.\n", temperature_coupling);
    return;
  }

  if (tokens[1] == "heat_nhc") {
    type = EnsembleType::HEAT_NHC;
    if (num_param != 7) {
      PRINT_INPUT_ERROR("ensemble heat_nhc should have 5 parameters.");
    }
  } else if (tokens[1] == "heat_nhc_power") {
    type = EnsembleType::HEAT_NHC_POWER;
    if (num_param != 7) {
      PRINT_INPUT_ERROR("ensemble heat_nhc_power should have 5 parameters.");
    }
  } else {
    PRINT_INPUT_ERROR("Invalid Nose-Hoover chain ensemble type.");
  }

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

  if (type == EnsembleType::HEAT_NHC) {
    if (!is_valid_real(tokens[4], &delta_temperature)) {
      PRINT_INPUT_ERROR("Temperature difference should be a number.");
    }
    if (delta_temperature >= temperature || delta_temperature <= -temperature) {
      PRINT_INPUT_ERROR("|Temperature difference| is too large.");
    }
  } else {
    if (!is_valid_real(tokens[4], &delta_temperature)) {
      PRINT_INPUT_ERROR("Heating power should be a number.");
    }
    if (delta_temperature <= 0.0) {
      PRINT_INPUT_ERROR("Heating power should > 0.");
    }
  }

  parse_heat_groups(tokens, group);

  if (type == EnsembleType::HEAT_NHC) {
    printf("Integrate with heating and cooling for this run.\n");
    printf("    choose the Nose-Hoover chain method.\n");
    printf("    average temperature is %g K.\n", temperature);
    printf("    tau_T is %g time_step.\n", temperature_coupling);
    printf("    delta_T is %g K.\n", delta_temperature);
    printf("    T_hot is %g K.\n", temperature + delta_temperature);
    printf("    T_cold is %g K.\n", temperature - delta_temperature);
    printf("    heat source is group %d in grouping method 0.\n", source);
    printf("    heat sink is group %d in grouping method 0.\n", sink);
  } else {
    printf("Integrate with constant-power heating and cooling for this run.\n");
    printf("    choose the custom constant-power velocity-scaling method (heat_nhc_power).\n");
    printf("    average temperature is %g K (no thermostat acts on source/sink).\n", temperature);
    printf(
      "    tau_T is %g time_step (parsed but NOT used by this command).\n",
      temperature_coupling);
    printf(
      "    heating power is %g eV/fs (total for the whole group, not per atom).\n",
      delta_temperature);
    printf(
      "    every step, %g eV/fs * time_step is added to the source and removed from the "
      "sink.\n",
      delta_temperature);
    printf("    heat source is group %d in grouping method 0.\n", source);
    printf("    heat sink is group %d in grouping method 0.\n", sink);
  }
}

double Ensemble_NHC::get_temperature1() const
{
  return temperature1_;
}

double Ensemble_NHC::get_temperature2() const
{
  return temperature2_;
}

void Ensemble_NHC::initialize_run(
  const double time_step, Atom& atom, Box& box, const std::vector<Group>& group)
{
  if (type == EnsembleType::NVT_NHC) {
    // position and momentum variables for one NHC
    pos_nhc1[0] = pos_nhc1[1] = pos_nhc1[2] = pos_nhc1[3] = 0.0;
    vel_nhc1[0] = vel_nhc1[2] = 1.0;
    vel_nhc1[1] = vel_nhc1[3] = -1.0;

    double tau = time_step * temperature_coupling;
    double kT = K_B * temperature;
    double dN = DIM * atom.number_of_atoms;
    for (int i = 0; i < NOSE_HOOVER_CHAIN_LENGTH; i++) {
      mas_nhc1[i] = kT * tau * tau;
    }
    mas_nhc1[0] *= dN;
    if (!box.batch_mode) atom.hnemd_step = {};
    if (box.hnemd_batch) {
      const int count = box.batch_count * NOSE_HOOVER_CHAIN_LENGTH;
      std::vector<double> vel(count), mas(count);
      std::vector<int> offsets(1, 0);
      bool uniform = true;
      for (int lane = 0; lane < box.batch_count; ++lane) {
        const int lane_atoms = get_lane_size_host(box, lane, atom.number_of_atoms);
        const int tiles = (lane_atoms + 255) / 256;
        offsets.push_back(offsets.back() + tiles);
        if (tiles != offsets[1]) uniform = false;
        for (int i = 0; i < NOSE_HOOVER_CHAIN_LENGTH; ++i) {
          const int j = lane * NOSE_HOOVER_CHAIN_LENGTH + i;
          vel[j] = vel_nhc1[i];
          mas[j] = kT * tau * tau * (i == 0 ? DIM * lane_atoms : 1.0);
#ifndef USE_HIP
          // CUDA chains use a precomputed rounded reciprocal.
          mas[j] = 1.0 / mas[j];
#endif
        }
      }
      batch_vel_nhc_.resize(count);
      batch_mas_nhc_.resize(count);
      atom.hnemd_step = {};
      auto& grid = atom.hnemd_step.tiles;
      grid.total = offsets.back();
      grid.width = offsets[1];
      if (!uniform) {
        std::vector<int> lanes(grid.total);
        for (int l = 0; l < box.batch_count; ++l)
          for (int j = offsets[l]; j < offsets[l + 1]; ++j) lanes[j] = l;
        tile_offsets_.resize(offsets.size());
        tile_lanes_.resize(lanes.size());
        tile_offsets_.copy_from_host(offsets.data());
        tile_lanes_.copy_from_host(lanes.data());
        grid.offsets = tile_offsets_.data();
        grid.lanes = tile_lanes_.data();
      }
      kinetic_ready_ = false;
      batch_kinetic_parts_.resize(grid.total);
      batch_factors_.resize(box.batch_count);
      atom.hnemd_step.kinetic = batch_kinetic_parts_.data();
      atom.hnemd_step.scales = batch_factors_.data();
      batch_vel_nhc_.copy_from_host(vel.data());
      batch_mas_nhc_.copy_from_host(mas.data());
    }
    return;
  }

  // position and momentum variables for NHC
  pos_nhc1[0] = pos_nhc1[1] = pos_nhc1[2] = pos_nhc1[3] = 0.0;
  pos_nhc2[0] = pos_nhc2[1] = pos_nhc2[2] = pos_nhc2[3] = 0.0;
  vel_nhc1[0] = vel_nhc1[2] = vel_nhc2[0] = vel_nhc2[2] = 1.0;
  vel_nhc1[1] = vel_nhc1[3] = vel_nhc2[1] = vel_nhc2[3] = -1.0;

  double tau = time_step * temperature_coupling;
  double kT1 = K_B * (temperature + delta_temperature);
  double kT2 = K_B * (temperature - delta_temperature);
  double dN1 = DIM * group[0].cpu_size[source];
  double dN2 = DIM * group[0].cpu_size[sink];
  for (int i = 0; i < NOSE_HOOVER_CHAIN_LENGTH; i++) {
    mas_nhc1[i] = kT1 * tau * tau;
    mas_nhc2[i] = kT2 * tau * tau;
  }
  mas_nhc1[0] *= dN1;
  mas_nhc2[0] *= dN2;

  // initialize the energies transferred from the system to the baths
  energy_transferred[0] = 0.0;
  energy_transferred[1] = 0.0;

  initialize_group_kinetic_energy_workspace(group[0].number);
  initialize_group_com_velocity_workspace(group[0].number);
}

// The Nose-Hover thermostat integrator
// Fixed-temperature HNEMD and batch chains can run on the GPU.
static __host__ __device__ double nhc(
  int M,
  double* pos_eta,
  double* vel_eta,
  double* mas_eta,
  double Ek2,
  double kT,
  double dN,
  double dt2_particle)
{
  // These constants are taken from Tuckerman's book
  int n_sy = 7;
  int n_respa = 4;
  const double w[7] = {
    0.784513610477560,
    0.235573213359357,
    -1.17767998417887,
    1.31518632068391,
    -1.17767998417887,
    0.235573213359357,
    0.784513610477560};

  auto divide_mass = [&](double numerator, int m) {
#if defined(__CUDA_ARCH__) && !defined(USE_HIP)
    return __dmul_rn(numerator, mas_eta[m]);
#else
    return numerator / mas_eta[m];
#endif
  };
  double factor = 1.0; // to be accumulated

  for (int n1 = 0; n1 < n_sy; n1++) {
    double dt2 = dt2_particle * w[n1] / n_respa;
    double dt4 = dt2 * 0.5;
    double dt8 = dt4 * 0.5;
    for (int n2 = 0; n2 < n_respa; n2++) {

      // update velocity of the last (M - 1) thermostat:
      double G = divide_mass(vel_eta[M - 2] * vel_eta[M - 2], M - 2) - kT;
      vel_eta[M - 1] += dt4 * G;

      // Each upper thermostat is unchanged until its lower neighbour has
      // completed both sweeps. Reuse the same exponent without changing the splitting.
      double damping[NOSE_HOOVER_CHAIN_LENGTH - 1];
      // update thermostat velocities from M - 2 to 0:
#ifdef __CUDA_ARCH__
#pragma unroll 3
#endif
      for (int m = M - 2; m >= 0; m--) {
        double tmp = damping[m] = exp(divide_mass(-dt8 * vel_eta[m + 1], m + 1));
        if (m == 0) {
          G = Ek2 - dN * kT;
        } else {
          G = divide_mass(vel_eta[m - 1] * vel_eta[m - 1], m - 1) - kT;
        }
        vel_eta[m] = tmp * (tmp * vel_eta[m] + dt4 * G);
      }

      // HNEMD batches never read thermostat coordinates. Only the chain
      // momenta feed back into the particle velocities.
      if (pos_eta) {
        for (int m = M - 1; m >= 0; m--) {
          pos_eta[m] += dt2 * vel_eta[m] / mas_eta[m];
        }
      }

      // compute the scale factor
      double factor_local = exp(divide_mass(-dt2 * vel_eta[0], 0));
      Ek2 *= factor_local * factor_local;
      factor *= factor_local;

      // update thermostat velocities from 0 to M - 2:
      for (int m = 0; m < M - 1; m++) {
        const double tmp = damping[m];
        if (m == 0) {
          G = Ek2 - dN * kT;
        } else {
          G = divide_mass(vel_eta[m - 1] * vel_eta[m - 1], m - 1) - kT;
        }
        vel_eta[m] = tmp * (tmp * vel_eta[m] + dt4 * G);
      }

      // update velocity of the last (M - 1) thermostat:
      G = divide_mass(vel_eta[M - 2] * vel_eta[M - 2], M - 2) - kT;
      vel_eta[M - 1] += dt4 * G;
    }
  }
  return factor;
}

static __global__ void gpu_nhc_batch_kinetic(
  const int n, Box box, HnemdStep state, const double* mass,
  double* velocity, double* force, const double time_step)
{
  const int lane = state.tiles.lane(blockIdx.x);
  const int part = blockIdx.x - state.tiles.begin(lane);
  const int tid = threadIdx.x;
  const int begin = get_lane_begin(box, lane, n);
  const int lane_n = get_lane_end(box, lane, n) - begin;
  __shared__ double sum[256];
  __shared__ double fused_mean[3];
#ifndef USE_HIP
  if (force && hnemd_fused_mean(state.tiles)) {
    const int component = tid / 32, element = tid % 32;
    if (component < 3) {
      const int length = 2 * state.tiles.width;
      const double* partial = state.mean_force + 3 * box.batch_count + (3 * lane + component) * length;
      double value = element < length ? partial[element] : 0.0;
      for (int offset = 16; offset > 0; offset /= 2)
        value += __shfl_down_sync(0xffffffff, value, offset);
      if (element == 0) fused_mean[component] = value / lane_n;
    }
    __syncthreads();
  }
#endif
  double ek2 = 0.0;
  const int j = part * blockDim.x + tid;
  if (j < lane_n) {
    const int i = begin + j;
    double vx = velocity[i];
    double vy = velocity[i + n];
    double vz = velocity[i + 2 * n];
    if (force) {
      const double weight = state.inverse_mean_mass ? mass[i] * state.inverse_mean_mass[lane] : 1.0;
      for (int d = 0; d < 3; ++d)
        force[i + d * n] -= weight * (hnemd_fused_mean(state.tiles) ? fused_mean[d] : state.mean_force[3 * lane + d]);
      const double mass_inv = 1.0 / mass[i];
      const double ax = force[i] * mass_inv;
      const double ay = force[i + n] * mass_inv;
      const double az = force[i + 2 * n] * mass_inv;
      const double half = time_step * 0.5;
      vx += ax * half;
      vy += ay * half;
      vz += az * half;
      velocity[i] = vx;
      velocity[i + n] = vy;
      velocity[i + 2 * n] = vz;
    }
    ek2 += mass[i] * (vx * vx + vy * vy + vz * vz);
  }
  sum[tid] = ek2;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (tid < stride) sum[tid] += sum[tid + stride];
    __syncthreads();
  }
  if (tid == 0) state.kinetic[blockIdx.x] = sum[0];
}

static __global__ void gpu_nhc_batch_chains(
  const int n, Box box, HnemdTiles tiles, const double kT, const double dt2,
  const double* parts, double* vel, const double* mas, double* factors)
{
  const int lane = blockIdx.x * blockDim.x + threadIdx.x;
  if (lane < box.batch_count) {
    const int lane_n = get_lane_end(box, lane, n) - get_lane_begin(box, lane, n);
    double ek2 = 0.0;
    for (int i = tiles.begin(lane); i < tiles.begin(lane + 1); ++i) ek2 += parts[i];
    double local_vel[NOSE_HOOVER_CHAIN_LENGTH];
    double local_mas[NOSE_HOOVER_CHAIN_LENGTH];
    const int offset = lane * NOSE_HOOVER_CHAIN_LENGTH;
    for (int i = 0; i < NOSE_HOOVER_CHAIN_LENGTH; ++i) {
      local_vel[i] = vel[offset + i];
      local_mas[i] = mas[offset + i];
    }
    factors[lane] = nhc(NOSE_HOOVER_CHAIN_LENGTH, nullptr, local_vel,
                        local_mas, ek2, kT, DIM * lane_n, dt2);
    for (int i = 0; i < NOSE_HOOVER_CHAIN_LENGTH; ++i) {
      vel[offset + i] = local_vel[i];
    }
  }
}

static __device__ void nhc_scale_verlet_particle(
  int i, int n, double factor, double time_step, const double* mass,
  const double* force, double* position, double* velocity)
{
  const double mass_inv = 1.0 / mass[i];
  const double half = time_step * 0.5;
  for (int d = 0; d < 3; ++d) {
    const int index = i + d * n;
    const double scaled = __dmul_rn(velocity[index], factor);
    const double acceleration = force[index] * mass_inv;
    const double v = scaled + acceleration * half;
    velocity[index] = v;
    position[index] += v * time_step;
  }
}

static __global__ void gpu_nhc_batch_scale_verlet(
  const int n, Box box, HnemdTiles tiles, const double time_step, const double* factors,
  const double* mass, const double* force, double* position, double* velocity)
{
  const int lane = tiles.lane(blockIdx.x);
  const int i = get_lane_begin(box, lane, n) + (blockIdx.x - tiles.begin(lane)) * blockDim.x + threadIdx.x;
  if (i < get_lane_end(box, lane, n))
    nhc_scale_verlet_particle(i, n, factors[lane], time_step, mass, force, position, velocity);
}

static __global__ void gpu_nhc_single_scale_verlet(
  int n, double time_step, double factor, const double* factor_device, const double* mass,
  const double* force, double* position, double* velocity)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    nhc_scale_verlet_particle(i, n, factor_device ? *factor_device : factor, time_step,
                              mass, force, position, velocity);
}

static __global__ void gpu_nhc_single_chain(
  int n, double kT, double dt2, const double* thermo, double* vel, double* mas, double* factor)
{
  if (threadIdx.x == 0 && blockIdx.x == 0)
    *factor = nhc(NOSE_HOOVER_CHAIN_LENGTH, nullptr, vel, mas,
                  thermo[0] * (DIM * n * K_B), kT, DIM * n, dt2);
}

static __global__ void gpu_nhc_single_scale(int n, const double* factor, double* velocity)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < 3 * n) velocity[i] *= *factor;
}

void Ensemble_NHC::thermostat_batch(const double time_step, Atom& atom, const Box& box, bool first)
{
  const int n = atom.number_of_atoms;
  const auto& state = atom.hnemd_step;
  // From the second step on, the heat kernel has already reduced the exact
  // scaled velocities using the same 256-thread tree.
  if (!first || !kinetic_ready_) {
    gpu_nhc_batch_kinetic<<<state.tiles.total, 256>>>(
      n, box, state, atom.mass.data(), atom.velocity_per_atom.data(),
      first ? nullptr : atom.force_per_atom.data(), time_step);
    GPU_CHECK_KERNEL
  }
  gpu_nhc_batch_chains<<<(box.batch_count + 31) / 32, 32>>>(
    n, box, state.tiles, K_B * temperature, time_step * 0.5,
    batch_kinetic_parts_.data(), batch_vel_nhc_.data(),
    batch_mas_nhc_.data(), batch_factors_.data());
  GPU_CHECK_KERNEL
  if (first) {
    gpu_nhc_batch_scale_verlet<<<state.tiles.total, 256>>>(
      n, box, state.tiles, time_step, batch_factors_.data(), atom.mass.data(), atom.force_per_atom.data(),
      atom.position_per_atom.data(), atom.velocity_per_atom.data());
    GPU_CHECK_KERNEL
  } else {
    // HNEMD applies the scale before sampling and before SHC reads velocities.
    kinetic_ready_ = true;
  }
}

void Ensemble_NHC::integrate_nvt_nhc_1(
  const bool gpu_chain,
  const double time_step,
  const double volume,
  const std::vector<Group>& group,
  const GPU_Vector<double>& mass,
  const GPU_Vector<double>& potential_per_atom,
  const GPU_Vector<double>& force_per_atom,
  const GPU_Vector<double>& virial_per_atom,
  GPU_Vector<double>& position_per_atom,
  GPU_Vector<double>& velocity_per_atom,
  GPU_Vector<double>& thermo)
{
  const int number_of_atoms = mass.size();

  double kT = K_B * temperature;
  double dN = (double)DIM * number_of_atoms;
  double dt2 = time_step * 0.5;

  thermo_.compute(get_number_of_atoms_for_temperature(number_of_atoms, group), volume, mass,
    potential_per_atom, velocity_per_atom, virial_per_atom, thermo, nullptr, true);

  if (gpu_chain) {
    gpu_nhc_single_chain<<<1, 1>>>(number_of_atoms, kT, dt2, thermo.data(),
      batch_vel_nhc_.data(), batch_mas_nhc_.data(), batch_factors_.data());
    GPU_CHECK_KERNEL
    gpu_nhc_single_scale_verlet<<<(number_of_atoms + 127) / 128, 128>>>(
      number_of_atoms, time_step, 0.0, batch_factors_.data(), mass.data(), force_per_atom.data(),
      position_per_atom.data(), velocity_per_atom.data());
    GPU_CHECK_KERNEL
    return;
  }

  double ek2[1];
  thermo.copy_to_host(ek2, 1);
  ek2[0] *= DIM * number_of_atoms * K_B;
  const double factor = nhc(NOSE_HOOVER_CHAIN_LENGTH, nullptr, vel_nhc1, mas_nhc1, ek2[0], kT, dN, dt2);
  if (fixed_group < 0 && move_group < 0) {
    gpu_nhc_single_scale_verlet<<<(number_of_atoms + 127) / 128, 128>>>(
      number_of_atoms, time_step, factor, nullptr, mass.data(), force_per_atom.data(),
      position_per_atom.data(), velocity_per_atom.data());
    GPU_CHECK_KERNEL
  } else {
    scale_velocity_global(factor, velocity_per_atom);
    velocity_verlet(
      true, time_step, group, mass, force_per_atom, position_per_atom, velocity_per_atom);
  }
}

void Ensemble_NHC::integrate_nvt_nhc_2(
  const bool gpu_chain,
  const double time_step,
  const double volume,
  const std::vector<Group>& group,
  const GPU_Vector<double>& mass,
  const GPU_Vector<double>& potential_per_atom,
  const GPU_Vector<double>& force_per_atom,
  const GPU_Vector<double>& virial_per_atom,
  GPU_Vector<double>& position_per_atom,
  GPU_Vector<double>& velocity_per_atom,
  GPU_Vector<double>& thermo)
{
  const int number_of_atoms = mass.size();

  double kT = K_B * temperature;
  double dN = (double)DIM * number_of_atoms;
  double dt2 = time_step * 0.5;
  velocity_verlet(
    false, time_step, group, mass, force_per_atom, position_per_atom, velocity_per_atom);

  find_thermo(volume, group, mass, potential_per_atom, velocity_per_atom, virial_per_atom, thermo);

  if (gpu_chain) {
    gpu_nhc_single_chain<<<1, 1>>>(number_of_atoms, kT, dt2, thermo.data(),
      batch_vel_nhc_.data(), batch_mas_nhc_.data(), batch_factors_.data());
    GPU_CHECK_KERNEL
    gpu_nhc_single_scale<<<(3 * number_of_atoms + 127) / 128, 128>>>(
      number_of_atoms, batch_factors_.data(), velocity_per_atom.data());
    GPU_CHECK_KERNEL
    return;
  }

  double ek2[1];
  thermo.copy_to_host(ek2, 1);
  ek2[0] *= DIM * number_of_atoms * K_B;
  const double factor = nhc(NOSE_HOOVER_CHAIN_LENGTH, nullptr, vel_nhc1, mas_nhc1, ek2[0], kT, dN, dt2);
  scale_velocity_global(factor, velocity_per_atom);
}

// integrate by one step, with heating and cooling,
// using Nose-Hoover chain method
void Ensemble_NHC::integrate_heat_nhc_1(
  const double time_step,
  const std::vector<Group>& group,
  const GPU_Vector<double>& mass,
  const GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& position_per_atom,
  GPU_Vector<double>& velocity_per_atom)
{
  int label_1 = source;
  int label_2 = sink;

  double kT1 = K_B * (temperature + delta_temperature);
  double kT2 = K_B * (temperature - delta_temperature);
  double dN1 = (double)DIM * group[0].cpu_size[source];
  double dN2 = (double)DIM * group[0].cpu_size[sink];
  double dt2 = time_step * 0.5;

  std::vector<double>& ek2 = group_kinetic_energy_cpu_;
  GPU_Vector<double>& vcx = group_com_velocity_x_;
  GPU_Vector<double>& vcy = group_com_velocity_y_;
  GPU_Vector<double>& vcz = group_com_velocity_z_;
  GPU_Vector<double>& ke = group_kinetic_energy_;

  // NHC first
  find_vc_and_ke(group, mass, velocity_per_atom, vcx.data(), vcy.data(), vcz.data(), ke.data());

  ke.copy_to_host(ek2.data());

  double factor_1 =
    nhc(NOSE_HOOVER_CHAIN_LENGTH, pos_nhc1, vel_nhc1, mas_nhc1, ek2[label_1], kT1, dN1, dt2);
  double factor_2 =
    nhc(NOSE_HOOVER_CHAIN_LENGTH, pos_nhc2, vel_nhc2, mas_nhc2, ek2[label_2], kT2, dN2, dt2);

  // accumulate the energies transferred from the system to the baths
  energy_transferred[0] += ek2[label_1] * 0.5 * (1.0 - factor_1 * factor_1);
  energy_transferred[1] += ek2[label_2] * 0.5 * (1.0 - factor_2 * factor_2);

  scale_velocity_local(
    factor_1, factor_2, vcx.data(), vcy.data(), vcz.data(), ke.data(), group, velocity_per_atom);

  velocity_verlet(
    true, time_step, group, mass, force_per_atom, position_per_atom, velocity_per_atom);
}

// integrate by one step, with heating and cooling,
// using Nose-Hoover chain method
void Ensemble_NHC::integrate_heat_nhc_2(
  const double time_step,
  const std::vector<Group>& group,
  const GPU_Vector<double>& mass,
  const GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& position_per_atom,
  GPU_Vector<double>& velocity_per_atom)
{
  int label_1 = source;
  int label_2 = sink;

  double kT1 = K_B * (temperature + delta_temperature);
  double kT2 = K_B * (temperature - delta_temperature);
  double dN1 = (double)DIM * group[0].cpu_size[source];
  double dN2 = (double)DIM * group[0].cpu_size[sink];
  double dt2 = time_step * 0.5;

  std::vector<double>& ek2 = group_kinetic_energy_cpu_;
  GPU_Vector<double>& vcx = group_com_velocity_x_;
  GPU_Vector<double>& vcy = group_com_velocity_y_;
  GPU_Vector<double>& vcz = group_com_velocity_z_;
  GPU_Vector<double>& ke = group_kinetic_energy_;

  velocity_verlet(
    false, time_step, group, mass, force_per_atom, position_per_atom, velocity_per_atom);

  // NHC second
  find_vc_and_ke(group, mass, velocity_per_atom, vcx.data(), vcy.data(), vcz.data(), ke.data());

  ke.copy_to_host(ek2.data());
  double factor_1 =
    nhc(NOSE_HOOVER_CHAIN_LENGTH, pos_nhc1, vel_nhc1, mas_nhc1, ek2[label_1], kT1, dN1, dt2);
  double factor_2 =
    nhc(NOSE_HOOVER_CHAIN_LENGTH, pos_nhc2, vel_nhc2, mas_nhc2, ek2[label_2], kT2, dN2, dt2);

  // accumulate the energies transferred from the system to the baths
  energy_transferred[0] += ek2[label_1] * 0.5 * (1.0 - factor_1 * factor_1);
  energy_transferred[1] += ek2[label_2] * 0.5 * (1.0 - factor_2 * factor_2);

  scale_velocity_local(
    factor_1, factor_2, vcx.data(), vcy.data(), vcz.data(), ke.data(), group, velocity_per_atom);
}

// integrate by one step, with a constant heating/cooling power (custom command
// heat_nhc_power): every step, a fixed energy dE = power * time_step is added to
// the heat source and removed from the heat sink by scaling the velocities
// about the group center-of-mass velocity (hence no net momentum is injected).
// No Nose-Hoover chain thermostat acts on the source/sink here, so the
// accumulated energy_transferred is exactly the explicitly injected/removed
// energy; there is no additional thermostat work.
void Ensemble_NHC::integrate_heat_nhc_power_1(
  const double time_step,
  const std::vector<Group>& group,
  const GPU_Vector<double>& mass,
  const GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& position_per_atom,
  GPU_Vector<double>& velocity_per_atom)
{
  velocity_verlet(
    true, time_step, group, mass, force_per_atom, position_per_atom, velocity_per_atom);
}

void Ensemble_NHC::integrate_heat_nhc_power_2(
  const double time_step,
  const std::vector<Group>& group,
  const GPU_Vector<double>& mass,
  const GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& position_per_atom,
  GPU_Vector<double>& velocity_per_atom)
{
  int label_1 = source;
  int label_2 = sink;

  std::vector<double>& ek2 = group_kinetic_energy_cpu_;
  GPU_Vector<double>& vcx = group_com_velocity_x_;
  GPU_Vector<double>& vcy = group_com_velocity_y_;
  GPU_Vector<double>& vcz = group_com_velocity_z_;
  GPU_Vector<double>& ke = group_kinetic_energy_;

  velocity_verlet(
    false, time_step, group, mass, force_per_atom, position_per_atom, velocity_per_atom);

  find_vc_and_ke(group, mass, velocity_per_atom, vcx.data(), vcy.data(), vcz.data(), ke.data());
  // delta_temperature stores the heating power P in eV/fs (total for the whole
  // group, not per atom) for this command; the energy exchanged per step is
  // P * dt_fs, where dt_fs = time_step (in GPUMD natural time units) converted
  // to fs via TIME_UNIT_CONVERSION
  double dE = delta_temperature * time_step * TIME_UNIT_CONVERSION;
  ke.copy_to_host(ek2.data());

  const double K_source = ek2[label_1] * 0.5; // COM-relative kinetic energy
  const double K_sink = ek2[label_2] * 0.5;
  // Guards for pathological states (e.g. starting from a uniform-temperature
  // configuration before a temperature gradient has been established): never
  // remove more kinetic energy than the sink group has, and never heat a
  // zero-kinetic-energy source group. The energy accounting below uses the
  // ACTUAL energies, so any activation of these guards shows up as a
  // deviation of the accumulated energies from +/- P * time.
  double dE_in = (K_source > 0.0) ? dE : 0.0;
  double dE_out = dE;
  if (dE_out > 0.99 * K_sink) {
    dE_out = 0.99 * K_sink;
  }
  if (dE_out < 0.0) {
    dE_out = 0.0;
  }
  double factor_1 = (K_source > 0.0) ? sqrt(1.0 + dE_in / K_source) : 1.0; // energy in
  double factor_2 = (K_sink > 0.0) ? sqrt(1.0 - dE_out / K_sink) : 0.0; // energy out

  // accumulate the energies transferred from the system to the baths
  energy_transferred[0] -= dE_in;
  energy_transferred[1] += dE_out;

  scale_velocity_local(
    factor_1, factor_2, vcx.data(), vcy.data(), vcz.data(), ke.data(), group, velocity_per_atom);
}

void Ensemble_NHC::compute1(
  const double time_step,
  const int step,
  const int number_of_steps,
  const std::vector<Group>& group,
  Box& box,
  Atom& atom,
  GPU_Vector<double>& thermo)
{
  if (type == EnsembleType::NVT_NHC && box.hnemd_batch) {
    thermostat_batch(time_step, atom, box, true);
  } else if (type == EnsembleType::NVT_NHC) {
    if (!box.batch_mode && atom.hnemd_step.tiles.total > 0 && !atom.hnemd_step.scales &&
        temperature1_ == temperature2_ && fixed_group < 0 && move_group < 0) {
      double mas[NOSE_HOOVER_CHAIN_LENGTH];
      for (int i = 0; i < NOSE_HOOVER_CHAIN_LENGTH; ++i) {
#ifndef USE_HIP
        mas[i] = 1.0 / mas_nhc1[i];
#else
        mas[i] = mas_nhc1[i];
#endif
      }
      batch_vel_nhc_.resize(NOSE_HOOVER_CHAIN_LENGTH);
      batch_mas_nhc_.resize(NOSE_HOOVER_CHAIN_LENGTH);
      batch_factors_.resize(1);
      batch_vel_nhc_.copy_from_host(vel_nhc1);
      batch_mas_nhc_.copy_from_host(mas);
      atom.hnemd_step.scales = batch_factors_.data();
    }
    integrate_nvt_nhc_1(
      !box.batch_mode && atom.hnemd_step.scales != nullptr,
      time_step,
      box.get_volume(),
      group,
      atom.mass,
      atom.potential_per_atom,
      atom.force_per_atom,
      atom.virial_per_atom,
      atom.position_per_atom,
      atom.velocity_per_atom,
      thermo);
  } else if (type == EnsembleType::HEAT_NHC_POWER) {
    integrate_heat_nhc_power_1(
      time_step,
      group,
      atom.mass,
      atom.force_per_atom,
      atom.position_per_atom,
      atom.velocity_per_atom);
  } else {
    integrate_heat_nhc_1(
      time_step,
      group,
      atom.mass,
      atom.force_per_atom,
      atom.position_per_atom,
      atom.velocity_per_atom);
  }
}

void Ensemble_NHC::compute2(
  const double time_step,
  const int step,
  const int number_of_steps,
  const std::vector<Group>& group,
  Box& box,
  Atom& atom,
  GPU_Vector<double>& thermo,
  Force& force)
{
  if (type == EnsembleType::NVT_NHC && box.hnemd_batch) {
    thermostat_batch(time_step, atom, box, false);
  } else if (type == EnsembleType::NVT_NHC) {
    integrate_nvt_nhc_2(
      !box.batch_mode && atom.hnemd_step.scales != nullptr,
      time_step,
      box.get_volume(),
      group,
      atom.mass,
      atom.potential_per_atom,
      atom.force_per_atom,
      atom.virial_per_atom,
      atom.position_per_atom,
      atom.velocity_per_atom,
      thermo);
  } else if (type == EnsembleType::HEAT_NHC_POWER) {
    integrate_heat_nhc_power_2(
      time_step,
      group,
      atom.mass,
      atom.force_per_atom,
      atom.position_per_atom,
      atom.velocity_per_atom);
  } else {
    integrate_heat_nhc_2(
      time_step,
      group,
      atom.mass,
      atom.force_per_atom,
      atom.position_per_atom,
      atom.velocity_per_atom);
  }
}
