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
References for implementation:
[1] The overall integration scheme:
    Ceriotti et al., J. Chem. Phys. 133, 124104 (2010).
[2] The concept of thermostatted RPMD:
    Mariana Rossi et al., J. Chem. Phys. 140, 234116 (2014).
[3] More stable free-polymer integration based on Cayley modification:
    Roman Korol et al., J. Chem Phys. 151, 124103 (2019).
------------------------------------------------------------------------------*/

#include "eco_pimd.cuh"
#include "ensemble_pimd.cuh"
#include "batch_barostat.cuh"
#include "langevin_utilities.cuh"
#include "svr_utilities.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/read_file.cuh"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <utility>
#include <tuple>

static double pimd_gaussian(std::mt19937& rng, bool independent)
{
  if (!independent) return gasdev(rng);
  std::normal_distribution<double> normal(0.0, 1.0);
  return normal(rng);
}

static __global__ void initialize_pimd_replica_states(gpurandState* state, int n_atoms, unsigned long long seed)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < n_atoms) gpurand_init(seed, n, 0, &state[n]);
}

static __global__ void initialize_pimd_barostat_state(gpurandState* state, unsigned long long seed)
{
  gpurand_init(seed, ~0ULL, 0, state);
}

void Ensemble_PIMD::initialize_rng()
{
#ifdef DEBUG
  rng = std::mt19937(12345678);
#else
  rng = std::mt19937(std::chrono::system_clock::now().time_since_epoch().count());
#endif
};

Ensemble_PIMD::Ensemble_PIMD(const std::vector<std::string>& tokens, const Box& box, bool verbose)
{
  const int num_param = tokens.size();
  int pimd_num_param = num_param;

  if (tokens[1] == "rpmd" || tokens[1] == "trpmd") {
    type = tokens[1] == "rpmd" ? EnsembleType::RPMD : EnsembleType::TRPMD;
    temperature_coupling = 1.0;
    thermostat_internal = type == EnsembleType::TRPMD;
    thermostat_centroid = false;
    if (num_param != 3 && num_param != 4)
      PRINT_INPUT_ERROR("Use ensemble rpmd|trpmd <beads> [temperature_K].");
    if (num_param == 4) {
      if (!is_valid_real(tokens[3], &temperature1_) || !std::isfinite(temperature1_) || temperature1_ <= 0)
        PRINT_INPUT_ERROR("RPMD/TRPMD temperature must be positive and finite.");
      temperature = temperature2_ = temperature1_;
    }
  } else {
    type = EnsembleType::PIMD;
    thermostat_internal = true;
    thermostat_centroid = true;
    use_scr_barostat = tokens[1] == "pimd_scr";

    // Optional Eco frequencies are selected by appending
    // "eco omega_max_cm1" to an existing PIMD command.
    if (num_param >= 8 && tokens[num_param - 2] == "eco") {
      use_eco_pimd = true;
      pimd_num_param = num_param - 2;
      if (!is_valid_real(tokens[num_param - 1], &eco_omega_max_cm1)) {
        PRINT_INPUT_ERROR("Eco-PIMD omega_max should be a number in cm^-1.");
      }
    }
    if (use_scr_barostat) {
      if (
        pimd_num_param != 9 && pimd_num_param != 10 && pimd_num_param != 13 &&
        pimd_num_param != 16 && pimd_num_param != 19 && pimd_num_param != 25) {
        PRINT_INPUT_ERROR(
          "ensemble pimd_scr should have 7, 8, 11, 14, 17, or 23 parameters, optionally followed by "
          "eco omega_max_cm1.");
      }
    } else {
      if (
        pimd_num_param != 6 && pimd_num_param != 9 && pimd_num_param != 10 &&
        pimd_num_param != 13 && pimd_num_param != 16 && pimd_num_param != 19 && pimd_num_param != 25) {
        PRINT_INPUT_ERROR(
          "ensemble pimd should have 4, 7, 8, 11, 14, 17, or 23 parameters, optionally followed by "
          "eco omega_max_cm1.");
      }
    }
    if (use_eco_pimd && eco_omega_max_cm1 <= 0.0) {
      PRINT_INPUT_ERROR("Eco-PIMD omega_max should > 0.");
    }
  }

  if (!is_valid_int(tokens[2], &number_of_beads)) {
    PRINT_INPUT_ERROR("number of beads should be an integer.");
  }
  if (number_of_beads < 2) {
    PRINT_INPUT_ERROR("number of beads should >= 2.");
  }
  if (number_of_beads > MAX_NUM_BEADS) {
    PRINT_INPUT_ERROR("number of beads should <= 128.");
  }
  if (number_of_beads % 2 != 0) {
    PRINT_INPUT_ERROR("number of beads should be an even number.");
  }

  num_target_pressure_components = 0;
  if (type == EnsembleType::PIMD) {
    if (!is_valid_real(tokens[3], &temperature1_)) {
      PRINT_INPUT_ERROR("Initial temperature should be a number.");
    }
    if (temperature1_ <= 0.0) {
      PRINT_INPUT_ERROR("Initial temperature should > 0.");
    }
    temperature = temperature1_;

    if (!is_valid_real(tokens[4], &temperature2_)) {
      PRINT_INPUT_ERROR("Final temperature should be a number.");
    }
    if (temperature2_ <= 0.0) {
      PRINT_INPUT_ERROR("Final temperature should > 0.");
    }

    if (!is_valid_real(tokens[5], &temperature_coupling)) {
      PRINT_INPUT_ERROR("Temperature coupling should be a number.");
    }
    if (temperature_coupling < 1.0) {
      PRINT_INPUT_ERROR("Temperature coupling should >= 1.");
    }

    if (pimd_num_param >= 9) {
      num_target_pressure_components = pressure_components(pimd_num_param);
      pressure_ramp_ = pimd_num_param == 7 + 3 * num_target_pressure_components;

      for (int i = 0; i < num_target_pressure_components; i++) {
        if (!is_valid_real(tokens[6 + i], &target_pressure[i]) ||
            (pressure_ramp_ && !std::isfinite(target_pressure[i]))) {
          PRINT_INPUT_ERROR("Pressure should be a number.");
        }
      }
      if (pressure_ramp_) {
        for (int i = 0; i < num_target_pressure_components; i++) {
          if (
            !is_valid_real(
              tokens[6 + num_target_pressure_components + i], &target_pressure_stop_[i]) ||
              !std::isfinite(target_pressure_stop_[i])) {
            PRINT_INPUT_ERROR("Final pressure should be a finite number.");
          }
        }
      }
      const int index_elastic_modulus =
        6 + num_target_pressure_components * (pressure_ramp_ ? 2 : 1);
      for (int i = 0; i < num_target_pressure_components; i++) {
        if (!is_valid_real(tokens[index_elastic_modulus + i], &elastic_modulus_[i]) ||
            (pressure_ramp_ && !std::isfinite(elastic_modulus_[i]))) {
          PRINT_INPUT_ERROR("elastic modulus should be a finite number.");
        }
        if (elastic_modulus_[i] <= 0) {
          PRINT_INPUT_ERROR("elastic modulus should > 0.");
        }
      }

      if (num_target_pressure_components == 3) {
        if (
          box.cpu_h[1] != 0 || box.cpu_h[2] != 0 || box.cpu_h[3] != 0 || box.cpu_h[5] != 0 ||
          box.cpu_h[6] != 0 || box.cpu_h[7] != 0) {
          PRINT_INPUT_ERROR("Cannot use triclinic box with only 3 target pressure components.");
        }
      } else if (num_target_pressure_components == 1) {
        if (
          box.cpu_h[1] != 0 || box.cpu_h[2] != 0 || box.cpu_h[3] != 0 || box.cpu_h[5] != 0 ||
          box.cpu_h[6] != 0 || box.cpu_h[7] != 0) {
          PRINT_INPUT_ERROR("Cannot use triclinic box with only 1 target pressure component.");
        }
        if (box.pbc_x == 0 || box.pbc_y == 0 || box.pbc_z == 0) {
          PRINT_INPUT_ERROR(
            "Cannot use isotropic pressure with non-periodic boundary in any direction.");
        }
      } else {
        if (box.pbc_x == 0 || box.pbc_y == 0 || box.pbc_z == 0) {
          PRINT_INPUT_ERROR(
            "Cannot use 6 pressure components with non-periodic boundary in any direction.");
        }
      }

      const int index_pressure_coupling = index_elastic_modulus + num_target_pressure_components;
      if (!is_valid_real(tokens[index_pressure_coupling], &tau_p_) ||
          (pressure_ramp_ && !std::isfinite(tau_p_))) {
        PRINT_INPUT_ERROR("Pressure coupling should be a number.");
      }
      if (tau_p_ < 1) {
        PRINT_INPUT_ERROR("Pressure coupling should >= 1.");
      }
      for (int i = 0; i < num_target_pressure_components; i++) {
        pressure_coupling[i] = 1.0 / (tau_p_ * 3.0 * elastic_modulus_[i]);
        if (elastic_modulus_[i] > 2.0e3) {
          pressure_coupling[i] = 0.0;
        }
      }
    }
  }

  if (type == EnsembleType::RPMD) {
    printf("Use ring-polymer MD (RPMD) for this run.\n");
    printf("    number of beads is %d.\n", number_of_beads);
  } else if (type == EnsembleType::TRPMD) {
    printf("Use thermostatted ring-polyer MD (TRPMD) for this run.\n");
    printf("    number of beads is %d.\n", number_of_beads);
  } else if (verbose) {
    if (pimd_num_param >= 9) {
      if (use_scr_barostat) {
        printf("Use NPT-PIMD with stochastic cell rescaling for this run.\n");
      } else {
        printf("Use NPT-PIMD for this run.\n");
      }
    } else {
      printf("Use NVT-PIMD for this run.\n");
    }
    printf("    number of beads is %d.\n", number_of_beads);
    printf("    initial temperature is %g K.\n", temperature1_);
    printf("    final temperature is %g K.\n", temperature2_);
    printf("    tau_T is %g time_step.\n", temperature_coupling);
    if (pimd_num_param >= 9) {
      if (num_target_pressure_components == 1) {
        if (pressure_ramp_) {
          printf(
            "    isotropic pressure ramps from %g to %g GPa.\n",
            target_pressure[0], target_pressure_stop_[0]);
        } else {
          printf("    isotropic pressure is %g GPa.\n", target_pressure[0]);
        }
        printf("    bulk modulus is %g GPa.\n", elastic_modulus_[0]);
      } else if (num_target_pressure_components == 3) {
        const char* component_names[] = {"xx", "yy", "zz"};
        for (int i = 0; i < 3; i++) {
          if (pressure_ramp_) {
            printf(
              "    pressure_%s ramps from %g to %g GPa.\n",
              component_names[i], target_pressure[i], target_pressure_stop_[i]);
          } else {
            printf("    pressure_%s is %g GPa.\n", component_names[i], target_pressure[i]);
          }
        }
        printf("    modulus_xx is %g GPa.\n", elastic_modulus_[0]);
        printf("    modulus_yy is %g GPa.\n", elastic_modulus_[1]);
        printf("    modulus_zz is %g GPa.\n", elastic_modulus_[2]);
      } else if (num_target_pressure_components == 6) {
        if (pressure_ramp_) {
          const char* names[] = {"xx", "yy", "zz", "yz", "xz", "xy"};
          for (int i = 0; i < 6; ++i)
            printf("    pressure_%s ramps from %g to %g GPa.\n", names[i], target_pressure[i], target_pressure_stop_[i]);
        } else {
        printf("    pressure_xx is %g GPa.\n", target_pressure[0]);
        printf("    pressure_yy is %g GPa.\n", target_pressure[1]);
        printf("    pressure_zz is %g GPa.\n", target_pressure[2]);
        printf("    pressure_yz is %g GPa.\n", target_pressure[3]);
        printf("    pressure_xz is %g GPa.\n", target_pressure[4]);
        printf("    pressure_xy is %g GPa.\n", target_pressure[5]);
        }
        printf("    modulus_xx is %g GPa.\n", elastic_modulus_[0]);
        printf("    modulus_yy is %g GPa.\n", elastic_modulus_[1]);
        printf("    modulus_zz is %g GPa.\n", elastic_modulus_[2]);
        printf("    modulus_yz is %g GPa.\n", elastic_modulus_[3]);
        printf("    modulus_xz is %g GPa.\n", elastic_modulus_[4]);
        printf("    modulus_xy is %g GPa.\n", elastic_modulus_[5]);
      }
      printf("    tau_p is %g time_step.\n", tau_p_);

    }

    if (use_eco_pimd) {
      printf("    use Eco-PIMD internal-mode frequencies.\n");
      printf("    Eco-PIMD omega_max is %g cm^-1.\n", eco_omega_max_cm1);
    }
  }
  if (type == EnsembleType::PIMD && pimd_num_param >= 9) {
    for (int i = 0; i < num_target_pressure_components; i++) {
      target_pressure[i] /= PRESSURE_UNIT_CONVERSION;
      target_pressure_stop_[i] /= PRESSURE_UNIT_CONVERSION;
      pressure_coupling[i] *= PRESSURE_UNIT_CONVERSION;
    }
  }
}

void Ensemble_PIMD::initialize_run(
  const double, Atom& atom, Box&, const std::vector<Group>&)
{
  number_of_atoms = atom.number_of_atoms;
  initialize(atom);
  if (replica_seeded_) {
    std::seed_seq seeds{static_cast<unsigned int>(replica_seed_), static_cast<unsigned int>(replica_seed_ >> 32)};
    rng.seed(seeds);
  }
  else if (num_target_pressure_components > 0) initialize_rng();
}

void Ensemble_PIMD::initialize(Atom& atom)
{
  kinetic_energy_virial_part.resize(number_of_atoms);
  momentum_beads_.resize(number_of_beads * 4);
  sum_1024.resize(8 * 1024); // potential, kinetic, and 6 virial components, each with 1024 data

  position_beads.resize(number_of_beads);
  velocity_beads.resize(number_of_beads);
  potential_beads.resize(number_of_beads);
  force_beads.resize(number_of_beads);
  virial_beads.resize(number_of_beads);

  std::vector<double*> position_beads_cpu(number_of_beads);
  std::vector<double*> velocity_beads_cpu(number_of_beads);
  std::vector<double*> potential_beads_cpu(number_of_beads);
  std::vector<double*> force_beads_cpu(number_of_beads);
  std::vector<double*> virial_beads_cpu(number_of_beads);

  if (atom.number_of_beads == 0) {
    if (!thermostat_centroid) {
      PRINT_INPUT_ERROR("RPMD/TRPMD requires preceding PIMD or read_pimd_restart.");
    }
    atom.position_beads.resize(number_of_beads);
    atom.velocity_beads.resize(number_of_beads);
    atom.potential_beads.resize(number_of_beads);
    atom.force_beads.resize(number_of_beads);
    atom.virial_beads.resize(number_of_beads);
  } else {
    if (atom.number_of_beads != number_of_beads) {
      PRINT_INPUT_ERROR("Cannot change the number of beads for PIMD runs\n.");
    }
  }

  for (int k = 0; k < number_of_beads; ++k) {
    if (atom.number_of_beads == 0) {
      atom.position_beads[k].resize(number_of_atoms * 3);
      atom.velocity_beads[k].resize(number_of_atoms * 3);
      atom.potential_beads[k].resize(number_of_atoms);
      atom.force_beads[k].resize(number_of_atoms * 3);
      atom.virial_beads[k].resize(number_of_atoms * 9);

      atom.position_beads[k].copy_from_device(atom.position_per_atom.data());
      atom.velocity_beads[k].copy_from_device(atom.velocity_per_atom.data());
      atom.force_beads[k].copy_from_device(atom.force_per_atom.data());
    }

    position_beads_cpu[k] = atom.position_beads[k].data();
    velocity_beads_cpu[k] = atom.velocity_beads[k].data();
    potential_beads_cpu[k] = atom.potential_beads[k].data();
    force_beads_cpu[k] = atom.force_beads[k].data();
    virial_beads_cpu[k] = atom.virial_beads[k].data();
  }

  atom.number_of_beads = number_of_beads;

  position_beads.copy_from_host(position_beads_cpu.data());
  velocity_beads.copy_from_host(velocity_beads_cpu.data());
  potential_beads.copy_from_host(potential_beads_cpu.data());
  force_beads.copy_from_host(force_beads_cpu.data());
  virial_beads.copy_from_host(virial_beads_cpu.data());

  transformation_matrix.resize(number_of_beads * number_of_beads);
  std::vector<double> transformation_matrix_cpu(number_of_beads * number_of_beads);
  double sqrt_factor_1 = sqrt(1.0 / number_of_beads);
  double sqrt_factor_2 = sqrt(2.0 / number_of_beads);
  for (int j = 1; j <= number_of_beads; ++j) {
    double sign_factor = (j % 2 == 0) ? 1.0 : -1.0;
    for (int k = 0; k < number_of_beads; ++k) {
      int jk = (j - 1) * number_of_beads + k;
      double pi_factor = 2.0 * PI * j * k / number_of_beads;
      if (k == 0) {
        transformation_matrix_cpu[jk] = sqrt_factor_1;
      } else if (k < number_of_beads / 2) {
        transformation_matrix_cpu[jk] = sqrt_factor_2 * cos(pi_factor);
      } else if (k == number_of_beads / 2) {
        transformation_matrix_cpu[jk] = sqrt_factor_1 * sign_factor;
      } else {
        transformation_matrix_cpu[jk] = sqrt_factor_2 * sin(pi_factor);
      }
    }
  }
  transformation_matrix.copy_from_host(transformation_matrix_cpu.data());

  if (use_eco_pimd) {
    eco_mode_factors.resize(number_of_beads);
  }

  position_normal.resize(number_of_atoms * number_of_beads * 3);
  velocity_normal.resize(number_of_atoms * number_of_beads * 3);

  curand_states.resize(number_of_atoms);
  if (replica_seeded_) {
    barostat_state_.resize(1);
    initialize_pimd_barostat_state<<<1, 1>>>(barostat_state_.data(), replica_seed_);
    GPU_CHECK_KERNEL
  }
  int grid_size = (number_of_atoms - 1) / 128 + 1;
  if (replica_seeded_)
    initialize_pimd_replica_states<<<grid_size, 128>>>(curand_states.data(), number_of_atoms, replica_seed_);
  else
    initialize_curand_states<<<grid_size, 128>>>(curand_states.data(), number_of_atoms, rand());
  GPU_CHECK_KERNEL
}

void Ensemble_PIMD::update_eco_modes()
{
  if (!use_eco_pimd) {
    return;
  }
  if (!(temperature > 0.0) || !std::isfinite(temperature)) {
    PRINT_INPUT_ERROR("Eco-PIMD requires a positive finite temperature.");
  }

  const double temperature_tolerance =
    1.0e-12 * std::max(1.0, std::fabs(temperature));
  if (std::fabs(temperature - eco_last_temperature) <= temperature_tolerance) {
    return;
  }

  // h*c/k_B in K cm; omega_max is supplied as a wavenumber in cm^-1.
  const double cm_to_kelvin = 1.4387768775039338;
  const double x_max = cm_to_kelvin * eco_omega_max_cm1 / temperature;
  Eco_PIMD_Result result =
    find_eco_pimd_frequencies(number_of_beads, x_max, eco_independent_frequencies);

  eco_mode_factors.copy_from_host(result.mode_factors.data());
  eco_independent_frequencies = std::move(result.independent_frequencies);
  eco_last_temperature = temperature;

  if (!eco_frequencies_reported) {
    printf(
      "    Eco-PIMD frequencies: T=%g K, x_max=%g, RMSE(Trotter)=%g, "
      "RMSE(Eco)=%g, Newton iterations=%d.\n",
      temperature,
      x_max,
      result.rmse_trotter,
      result.rmse_eco,
      result.number_of_iterations);
    eco_frequencies_reported = true;
  }
}

static __device__ __forceinline__ void half_kick_device(
  const int number_of_atoms,
  const int number_of_beads,
  const double time_step,
  const double* g_mass,
  double** force,
  double** velocity)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  const int k = blockIdx.y;
  if (n < number_of_atoms && k < number_of_beads) {
    const double factor = (time_step * 0.5) / g_mass[n];
    for (int d = 0; d < 3; ++d) {
      const int index_dn = d * number_of_atoms + n;
      velocity[k][index_dn] += factor * force[k][index_dn];
    }
  }
}

static __global__ void gpu_half_kick(
  const int number_of_atoms,
  const int number_of_beads,
  const double time_step,
  const double* g_mass,
  double** force,
  double** velocity)
{
  half_kick_device(
    number_of_atoms, number_of_beads, time_step, g_mass, force, velocity);
}


static __global__ void gpu_pimd_batch_half_kick(double dt, const PimdKickLane* lanes)
{
  const auto& lane = lanes[blockIdx.z];
  half_kick_device(
    lane.atoms, lane.beads, dt, lane.mass, lane.force, lane.velocity);
}

static bool operator==(const PimdKickLane& a, const PimdKickLane& b)
{
  return std::tie(a.atoms, a.beads, a.mass, a.force, a.velocity) ==
    std::tie(b.atoms, b.beads, b.mass, b.force, b.velocity);
}

static bool operator==(const PimdPropagationLane& a, const PimdPropagationLane& b)
{
  return std::tie(a.atoms, a.beads, a.omega, a.eco, a.eco_factors, a.matrix, a.position, a.velocity, a.position_normal, a.velocity_normal) ==
    std::tie(b.atoms, b.beads, b.omega, b.eco, b.eco_factors, b.matrix, b.position, b.velocity, b.position_normal, b.velocity_normal);
}

static bool operator==(const PimdLangevinLane& a, const PimdLangevinLane& b)
{
  return std::tie(a.atoms, a.beads, a.active, a.centroid, a.eco, a.temperature, a.coupling, a.omega, a.eco_factors, a.matrix, a.mass, a.velocity, a.velocity_normal, a.states, a.momentum) ==
    std::tie(b.atoms, b.beads, b.active, b.centroid, b.eco, b.temperature, b.coupling, b.omega, b.eco_factors, b.matrix, b.mass, b.velocity, b.velocity_normal, b.states, b.momentum);
}

static bool operator==(const PimdThermoLane& a, const PimdThermoLane& b)
{
  return std::tie(a.atoms, a.nkbt, a.kinetic, a.potential, a.virial, a.thermo, a.active) ==
    std::tie(b.atoms, b.nkbt, b.kinetic, b.potential, b.virial, b.thermo, b.active);
}

static bool operator==(const PimdThermoPrepLane& a, const PimdThermoPrepLane& b)
{
  return std::tie(a.atoms,a.beads,a.active,a.position,a.velocity,a.potential,a.force,a.virial,a.avg_position,a.avg_velocity,a.avg_potential,a.avg_force,a.avg_virial,a.kinetic) ==
    std::tie(b.atoms,b.beads,b.active,b.position,b.velocity,b.potential,b.force,b.virial,b.avg_position,b.avg_velocity,b.avg_potential,b.avg_force,b.avg_virial,b.kinetic);
}

static bool operator==(const PimdBarostatLane& a, const PimdBarostatLane& b)
{
  if (std::tie(a.atoms,a.beads,a.components,a.scr,a.ramp,a.position,a.centroid,a.thermo,a.rng) !=
      std::tie(b.atoms,b.beads,b.components,b.scr,b.ramp,b.position,b.centroid,b.thermo,b.rng)) return false;
  for (int d = 0; d < a.components; ++d)
    if (a.start[d] != b.start[d] || a.stop[d] != b.stop[d] || a.coupling[d] != b.coupling[d]) return false;
  return true;
}

void Ensemble_PIMD::batch_half_kick(double time_step, const std::vector<Ensemble_PIMD*>& lanes, const std::vector<Atom*>& atoms)
{
  if (lanes.empty() || lanes.size() != atoms.size()) PRINT_INPUT_ERROR("Invalid PIMD batch lanes.");
  auto& owner = *lanes.front();
  auto& host = owner.batch_kick_host_;
  bool changed = host.size() != lanes.size();
  host.resize(lanes.size());
  int max_atoms = 0, max_beads = 0;
  for (size_t i = 0; i < lanes.size(); ++i) {
    auto* lane = lanes[i];
    const PimdKickLane next = {lane->number_of_atoms, lane->number_of_beads, atoms[i]->mass.data(), lane->force_beads.data(), lane->velocity_beads.data()};
    if (!(host[i] == next)) { host[i] = next; changed = true; }
    max_atoms = std::max(max_atoms, lane->number_of_atoms);
    max_beads = std::max(max_beads, lane->number_of_beads);
  }
  auto& device = owner.batch_kick_device_;
  if (device.size() < lanes.size()) { device.resize(lanes.size()); changed = true; }
  if (changed) device.copy_from_host(host.data(), host.size());
  gpu_pimd_batch_half_kick<<<dim3((max_atoms - 1) / 64 + 1, max_beads, lanes.size()), 64>>>(time_step, device.data());
  GPU_CHECK_KERNEL
}

static __device__ __forceinline__ void nve_forward_device(
  const int number_of_atoms,
  const int number_of_beads,
  const double omega_n,
  const bool use_eco_pimd,
  const double* eco_mode_factors,
  const double time_step,
  const double* transformation_matrix,
  double** position,
  double** velocity,
  double* position_normal,
  double* velocity_normal, bool tiled = false)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  const int k = tiled ? threadIdx.y : blockIdx.y;
  if (n < number_of_atoms && k < number_of_beads) {
    double temp_velocity[3] = {0.0};
    double temp_position[3] = {0.0};
    for (int j = 0; j < number_of_beads; ++j) {
      int index_jk = j * number_of_beads + k;
      for (int d = 0; d < 3; ++d) {
        int index_dn = d * number_of_atoms + n;
        temp_velocity[d] += velocity[j][index_dn] * transformation_matrix[index_jk];
        temp_position[d] += position[j][index_dn] * transformation_matrix[index_jk];
      }
    }

    if (k == 0) {
      for (int d = 0; d < 3; ++d) {
        temp_position[d] += temp_velocity[d] * time_step; // special case of k=0
      }
    } else {
      const double half_time_step = time_step * 0.5;
      const double omega_k = use_eco_pimd ? omega_n * eco_mode_factors[k]
                                          : 2.0 * omega_n * sin(k * PI / number_of_beads);
      // The exact solution is actually not very stable:
      // double cos_factor = cos(omega_k * time_step);
      // double sin_factor = sin(omega_k * time_step);
      // The approximate solution based on Cayley is more stable:
      const double cayley =
        1.0 / (1 + (omega_k * half_time_step) * (omega_k * half_time_step));
      const double cos_factor =
        cayley * (1 - (omega_k * half_time_step) * (omega_k * half_time_step));
      const double sin_factor = cayley * omega_k * time_step;
      const double sin_factor_times_omega = sin_factor * omega_k;
      const double sin_factor_over_omega = sin_factor / omega_k;
      for (int d = 0; d < 3; ++d) {
        const double old_velocity = temp_velocity[d];
        const double old_position = temp_position[d];
        temp_velocity[d] = cos_factor * old_velocity - sin_factor_times_omega * old_position;
        temp_position[d] = sin_factor_over_omega * old_velocity + cos_factor * old_position;
      }
    }

    for (int d = 0; d < 3; ++d) {
      size_t index_kdn = (static_cast<size_t>(k) * 3 + d) *
        (tiled ? blockDim.x : number_of_atoms) + (tiled ? threadIdx.x : n);
      velocity_normal[index_kdn] = temp_velocity[d];
      position_normal[index_kdn] = temp_position[d];
    }
  }
}

static __global__ void gpu_nve_forward(
  const int number_of_atoms,
  const int number_of_beads,
  const double omega_n,
  const bool use_eco_pimd,
  const double* eco_mode_factors,
  const double time_step,
  const double* transformation_matrix,
  double** position,
  double** velocity,
  double* position_normal,
  double* velocity_normal)
{
  nve_forward_device(
    number_of_atoms, number_of_beads, omega_n, use_eco_pimd, eco_mode_factors, time_step,
    transformation_matrix, position, velocity, position_normal, velocity_normal);
}

static __device__ __forceinline__ void nve_inverse_device(
  const int number_of_atoms,
  const int number_of_beads,
  const double* transformation_matrix,
  const double* position_normal,
  const double* velocity_normal,
  double** position,
  double** velocity, bool tiled = false)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  const int j = tiled ? threadIdx.y : blockIdx.y;
  if (n < number_of_atoms && j < number_of_beads) {
    double temp_velocity[3] = {0.0};
    double temp_position[3] = {0.0};
    for (int k = 0; k < number_of_beads; ++k) {
      int index_jk = j * number_of_beads + k;
      for (int d = 0; d < 3; ++d) {
        size_t index_kdn = (static_cast<size_t>(k) * 3 + d) *
          (tiled ? blockDim.x : number_of_atoms) + (tiled ? threadIdx.x : n);
        temp_velocity[d] += velocity_normal[index_kdn] * transformation_matrix[index_jk];
        temp_position[d] += position_normal[index_kdn] * transformation_matrix[index_jk];
      }
    }
    for (int d = 0; d < 3; ++d) {
      int index_dn = d * number_of_atoms + n;
      velocity[j][index_dn] = temp_velocity[d];
      position[j][index_dn] = temp_position[d];
    }
  }
}

static __global__ void gpu_nve_inverse(
  const int number_of_atoms,
  const int number_of_beads,
  const double* transformation_matrix,
  const double* position_normal,
  const double* velocity_normal,
  double** position,
  double** velocity)
{
  nve_inverse_device(
    number_of_atoms, number_of_beads, transformation_matrix, position_normal, velocity_normal,
    position, velocity);
}


static __global__ void gpu_pimd_batch_forward(double time_step, const PimdPropagationLane* lanes)
{
  const auto& lane = lanes[blockIdx.z];
  nve_forward_device(
    lane.atoms, lane.beads, lane.omega, lane.eco, lane.eco_factors, time_step, lane.matrix,
    lane.position, lane.velocity, lane.position_normal, lane.velocity_normal);
}

static __global__ void gpu_pimd_batch_inverse(const PimdPropagationLane* lanes)
{
  const auto& lane = lanes[blockIdx.z];
  nve_inverse_device(
    lane.atoms, lane.beads, lane.matrix, lane.position_normal, lane.velocity_normal,
    lane.position, lane.velocity);
}

static __global__ void gpu_propagate_ring(double dt, PimdPropagationLane single, const PimdPropagationLane* lanes)
{
  const auto& p = lanes ? lanes[blockIdx.z] : single;
  extern __shared__ double modes[];
  double* v = modes + 3 * blockDim.x * p.beads;
  nve_forward_device(p.atoms, p.beads, p.omega, p.eco, p.eco_factors, dt, p.matrix,
    p.position, p.velocity, modes, v, true);
  __syncthreads();
  nve_inverse_device(p.atoms, p.beads, p.matrix, modes, v, p.position, p.velocity, true);
}

static void propagate_ring(double dt, int atoms, int beads, int count, PimdPropagationLane single,
                           const PimdPropagationLane* lanes)
{
  const int width = std::min(32, 256 / beads);
  const dim3 grid((atoms - 1) / width + 1, 1, count);
  gpu_propagate_ring<<<grid, dim3(width, beads), 6 * width * beads * sizeof(double)>>>(dt, single, lanes);
  GPU_CHECK_KERNEL
}

void Ensemble_PIMD::batch_propagate(double time_step, const std::vector<Ensemble_PIMD*>& lanes)
{
  auto& owner = *lanes.front();
  auto& host = owner.batch_propagation_host_;
  bool changed = host.size() != lanes.size();
  host.resize(lanes.size());
  int max_atoms = 0, max_beads = 0;
  for (size_t i = 0; i < lanes.size(); ++i) {
    auto* p = lanes[i];
    const PimdPropagationLane next = {p->number_of_atoms, p->number_of_beads, p->omega_n, p->use_eco_pimd, p->use_eco_pimd ? p->eco_mode_factors.data() : nullptr, p->transformation_matrix.data(), p->position_beads.data(), p->velocity_beads.data(), p->position_normal.data(), p->velocity_normal.data()};
    if (!(host[i] == next)) { host[i] = next; changed = true; }
    max_atoms = std::max(max_atoms, p->number_of_atoms);
    max_beads = std::max(max_beads, p->number_of_beads);
  }
  auto& device = owner.batch_propagation_device_;
  if (device.size() < lanes.size()) { device.resize(lanes.size()); changed = true; }
  if (changed) device.copy_from_host(host.data(), host.size());
  if (max_beads <= 64) {
    propagate_ring(time_step, max_atoms, max_beads, lanes.size(), {}, device.data());
    return;
  }
  const dim3 grid((max_atoms - 1) / 64 + 1, max_beads, lanes.size());
  gpu_pimd_batch_forward<<<grid, 64>>>(time_step, device.data());
  GPU_CHECK_KERNEL
  gpu_pimd_batch_inverse<<<grid, 64>>>(device.data());
  GPU_CHECK_KERNEL
}

static __device__ __forceinline__ void langevin_forward_device(
  const int number_of_atoms,
  const int number_of_beads,
  const double* transformation_matrix,
  double** velocity,
  double* velocity_normal)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  const int k = blockIdx.y;
  if (n < number_of_atoms && k < number_of_beads) {
    double temp_velocity[3] = {0.0};
    for (int j = 0; j < number_of_beads; ++j) {
      int index_jk = j * number_of_beads + k;
      for (int d = 0; d < 3; ++d) {
        int index_dn = d * number_of_atoms + n;
        temp_velocity[d] += velocity[j][index_dn] * transformation_matrix[index_jk];
      }
    }
    for (int d = 0; d < 3; ++d) {
      size_t index_kdn = (static_cast<size_t>(k) * 3 + d) * number_of_atoms + n;
      velocity_normal[index_kdn] = temp_velocity[d];
    }
  }
}

static __global__ void gpu_langevin_forward(
  const int number_of_atoms,
  const int number_of_beads,
  const double* transformation_matrix,
  double** velocity,
  double* velocity_normal)
{
  langevin_forward_device(
    number_of_atoms, number_of_beads, transformation_matrix, velocity, velocity_normal);
}

// Keep one RNG stream per atom and the checkpoint's k,d draw order.
static __global__ void gpu_apply_langevin(double dt, PimdLangevinLane single, const PimdLangevinLane* lanes)
{
  const auto& p = lanes ? lanes[blockIdx.z] : single;
  if (!p.active) return;
  extern __shared__ double damping[];
  for (int k = threadIdx.x; k < p.beads; k += blockDim.x) {
    damping[k] = k == 0 ? exp(-0.5 / p.coupling) :
      p.eco ? exp(-0.5 * dt * p.omega * p.eco_factors[k]) :
              exp(-dt * p.omega * sin(k * PI / p.beads));
  }
  __syncthreads();
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= p.atoms) return;
  gpurandState state = p.states[n];
  for (int k = p.centroid ? 0 : 1; k < p.beads; ++k) {
    const double c1 = damping[k];
    const double c2 = sqrt((1 - c1 * c1) * K_B * p.temperature * p.beads / p.mass[n]);
    for (int d = 0; d < 3; ++d) {
      const size_t i = (size_t(k) * 3 + d) * p.atoms + n;
      const double noise = CURAND_NORMAL(&state);
      p.velocity_normal[i] = c1 * p.velocity_normal[i] + c2 * noise;
    }
  }
  p.states[n] = state;
}

static __device__ __forceinline__ void langevin_inverse_device(
  const int number_of_atoms,
  const int number_of_beads,
  const double* transformation_matrix,
  const double* velocity_normal,
  double** velocity)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  const int j = blockIdx.y;
  if (n < number_of_atoms && j < number_of_beads) {
    double temp_velocity[3] = {0.0};
    for (int k = 0; k < number_of_beads; ++k) {
      int index_jk = j * number_of_beads + k;
      for (int d = 0; d < 3; ++d) {
        size_t index_kdn = (static_cast<size_t>(k) * 3 + d) * number_of_atoms + n;
        temp_velocity[d] += velocity_normal[index_kdn] * transformation_matrix[index_jk];
      }
    }
    for (int d = 0; d < 3; ++d) {
      velocity[j][d * number_of_atoms + n] = temp_velocity[d];
    }
  }
}

static __global__ void gpu_langevin_inverse(
  const int number_of_atoms,
  const int number_of_beads,
  const double* transformation_matrix,
  const double* velocity_normal,
  double** velocity)
{
  langevin_inverse_device(
    number_of_atoms, number_of_beads, transformation_matrix, velocity_normal, velocity);
}


static __device__ __forceinline__ void
find_momentum_beads_device(const int number_of_atoms, const double* g_mass, double** g_velocity, double* momentum_beads)
{
  int tid = threadIdx.x;
  int bid = blockIdx.x;
  int number_of_rounds = (number_of_atoms - 1) / 1024 + 1;
  __shared__ double s_momentum[4][1024];
  double momentum[4] = {0.0};

  for (int round = 0; round < number_of_rounds; ++round) {
    int n = tid + round * 1024;
    if (n < number_of_atoms) {
      for (int d = 0; d < 3; ++d) {
        momentum[d] += g_mass[n] * g_velocity[bid][n + d * number_of_atoms];
      }
      momentum[3] += g_mass[n];
    }
  }

  for (int d = 0; d < 4; ++d) {
    s_momentum[d][tid] = momentum[d];
  }
  __syncthreads();

  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (tid < offset) {
      for (int d = 0; d < 4; ++d) {
        s_momentum[d][tid] += s_momentum[d][tid + offset];
      }
    }
    __syncthreads();
  }

  if (tid == 0) {
    for (int d = 0; d < 4; ++d) {
      momentum_beads[bid * 4 + d] = s_momentum[d][0];
    }
  }
}

static __global__ void
gpu_find_momentum_beads(const int number_of_atoms, const double* g_mass, double** g_velocity, double* momentum_beads)
{
  find_momentum_beads_device(
    number_of_atoms, g_mass, g_velocity, momentum_beads);
}

static __device__ __forceinline__ void correct_momentum_beads_device(
  const int number_of_atoms, const int number_of_beads, double** g_velocity, const double* momentum_beads)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int k = blockIdx.y;
  if (i < number_of_atoms && k < number_of_beads) {
    double inverse_of_total_mass = 1.0 / momentum_beads[3];
    for (int d = 0; d < 3; ++d) {
      g_velocity[k][i + d * number_of_atoms] -=
        momentum_beads[k * 4 + d] * inverse_of_total_mass;
    }
  }
}

static __global__ void gpu_correct_momentum_beads(
  const int number_of_atoms, const int number_of_beads, double** g_velocity, const double* momentum_beads)
{
  correct_momentum_beads_device(
    number_of_atoms, number_of_beads, g_velocity, momentum_beads);
}


static __global__ void batch_gpu_langevin_forward(double time_step, const PimdLangevinLane* lanes)
{
  const auto& lane = lanes[blockIdx.z];
  if (!lane.active) return;
  langevin_forward_device(
    lane.atoms, lane.beads, lane.matrix, lane.velocity, lane.velocity_normal);
}

static __global__ void batch_gpu_langevin_inverse(double time_step, const PimdLangevinLane* lanes)
{
  const auto& lane = lanes[blockIdx.z];
  if (!lane.active) return;
  langevin_inverse_device(
    lane.atoms, lane.beads, lane.matrix, lane.velocity_normal, lane.velocity);
}

static __global__ void batch_gpu_find_momentum_beads(double time_step, const PimdLangevinLane* lanes)
{
  const auto& lane = lanes[blockIdx.z];
  if (!lane.active || blockIdx.x >= lane.beads) return;
  find_momentum_beads_device(
    lane.atoms, lane.mass, lane.velocity, lane.momentum);
}

static __global__ void batch_gpu_correct_momentum_beads(double time_step, const PimdLangevinLane* lanes)
{
  const auto& lane = lanes[blockIdx.z];
  if (!lane.active) return;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int k = blockIdx.y;
  if (i >= lane.atoms || k >= lane.beads) return;
  for (int d = 0; d < 3; ++d) {
    lane.velocity[k][i + d * lane.atoms] -= lane.momentum[d] / (lane.beads * lane.momentum[3]);
  }
}

static __global__ void batch_gpu_sum_ring_momentum(const PimdLangevinLane* lanes)
{
  const auto& lane = lanes[blockIdx.x];
  if (!lane.active) return;
  for (int d = 0; d < 3; ++d) {
    double sum = 0.0;
    for (int k = 0; k < lane.beads; ++k) sum += lane.momentum[k*4+d];
    lane.momentum[d] = sum;
  }
}

static __global__ void batch_gpu_find_centroid_momentum(const PimdLangevinLane* lanes)
{
  const auto& lane = lanes[blockIdx.x];
  if (!lane.active) return;
  const int tid = threadIdx.x;
  __shared__ double s_m[1024];
  __shared__ double s_px[1024];
  __shared__ double s_py[1024];
  __shared__ double s_pz[1024];
  double m_sum = 0.0, px_sum = 0.0, py_sum = 0.0, pz_sum = 0.0;
  for (int i = tid; i < lane.atoms; i += blockDim.x) {
    const double m = lane.mass[i];
    m_sum += m;
    px_sum += m * lane.velocity_normal[i];
    py_sum += m * lane.velocity_normal[i + lane.atoms];
    pz_sum += m * lane.velocity_normal[i + 2 * lane.atoms];
  }
  s_m[tid] = m_sum;
  s_px[tid] = px_sum;
  s_py[tid] = py_sum;
  s_pz[tid] = pz_sum;
  __syncthreads();
  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (tid < offset) {
      s_m[tid] += s_m[tid + offset];
      s_px[tid] += s_px[tid + offset];
      s_py[tid] += s_py[tid + offset];
      s_pz[tid] += s_pz[tid + offset];
    }
    __syncthreads();
  }
  if (tid == 0) {
    lane.momentum[0] = s_px[0];
    lane.momentum[1] = s_py[0];
    lane.momentum[2] = s_pz[0];
    lane.momentum[3] = s_m[0];
  }
}

static __global__ void batch_gpu_correct_centroid_momentum(const PimdLangevinLane* lanes)
{
  const auto& lane = lanes[blockIdx.z];
  if (!lane.active) return;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= lane.atoms) return;
  const double inv_m = 1.0 / lane.momentum[3];
  for (int d = 0; d < 3; ++d) {
    lane.velocity_normal[i + d * lane.atoms] -= lane.momentum[d] * inv_m;
  }
}

template <bool write_centroid>
static __global__ void gpu_langevin_ring(double dt, PimdLangevinLane single, const PimdLangevinLane* lanes)
{
  const auto& p = lanes ? lanes[blockIdx.z] : single;
  if (!p.active) return;
  extern __shared__ double smem[];
  const int width = blockDim.x;
  const int tx = threadIdx.x;
  const int k = threadIdx.y;
  double* s_v = smem;
  double* damping = s_v + 3 * width * p.beads;
  if (tx == 0 && k < p.beads) {
    damping[k] = k == 0 ? exp(-0.5 / p.coupling) :
      p.eco ? exp(-0.5 * dt * p.omega * p.eco_factors[k]) :
              exp(-dt * p.omega * sin(k * PI / p.beads));
  }
  const int n = blockIdx.x * width + tx;
  if (n < p.atoms && k < p.beads) {
    double tmp[3] = {0.0, 0.0, 0.0};
    for (int j = 0; j < p.beads; ++j) {
      const double c = p.matrix[j * p.beads + k];
      tmp[0] += p.velocity[j][n] * c;
      tmp[1] += p.velocity[j][p.atoms + n] * c;
      tmp[2] += p.velocity[j][2 * p.atoms + n] * c;
    }
    s_v[(k * 3 + 0) * width + tx] = tmp[0];
    s_v[(k * 3 + 1) * width + tx] = tmp[1];
    s_v[(k * 3 + 2) * width + tx] = tmp[2];
  }
  __syncthreads();
  if (n < p.atoms && k == 0) {
    gpurandState state = p.states[n];
    for (int mode = p.centroid ? 0 : 1; mode < p.beads; ++mode) {
      const double c1 = damping[mode];
      const double c2 = sqrt((1.0 - c1 * c1) * K_B * p.temperature * p.beads / p.mass[n]);
      for (int d = 0; d < 3; ++d) {
        const int idx = (mode * 3 + d) * width + tx;
        const double noise = CURAND_NORMAL(&state);
        s_v[idx] = c1 * s_v[idx] + c2 * noise;
      }
    }
    p.states[n] = state;
    if (write_centroid) {
      for (int d = 0; d < 3; ++d) {
        p.velocity_normal[d * p.atoms + n] = s_v[d * width + tx];
      }
    }
  }
  __syncthreads();
  if (n < p.atoms && k < p.beads) {
    double tmp[3] = {0.0, 0.0, 0.0};
    for (int mode = 0; mode < p.beads; ++mode) {
      const double c = p.matrix[k * p.beads + mode];
      tmp[0] += s_v[(mode * 3 + 0) * width + tx] * c;
      tmp[1] += s_v[(mode * 3 + 1) * width + tx] * c;
      tmp[2] += s_v[(mode * 3 + 2) * width + tx] * c;
    }
    p.velocity[k][n] = tmp[0];
    p.velocity[k][p.atoms + n] = tmp[1];
    p.velocity[k][2 * p.atoms + n] = tmp[2];
  }
}

static __global__ void batch_gpu_correct_beads_from_centroid_momentum(const PimdLangevinLane* lanes)
{
  const auto& lane = lanes[blockIdx.z];
  if (!lane.active) return;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int k = blockIdx.y;
  if (i >= lane.atoms || k >= lane.beads) return;
  const double scale = lane.matrix[0] / lane.momentum[3];
  for (int d = 0; d < 3; ++d) {
    lane.velocity[k][i + d * lane.atoms] -= lane.momentum[d] * scale;
  }
}

void Ensemble_PIMD::batch_langevin(double time_step, const std::vector<Ensemble_PIMD*>& lanes, const std::vector<Atom*>& atoms)
{
  auto& owner = *lanes.front();
  auto& host = owner.batch_langevin_host_;
  bool changed = host.size() != lanes.size();
  host.resize(lanes.size());
  int max_atoms = 0, max_beads = 0;
  for (size_t i = 0; i < lanes.size(); ++i) {
    auto* p = lanes[i];
    const PimdLangevinLane next = {p->number_of_atoms, p->number_of_beads, p->thermostat_internal, p->thermostat_centroid, p->use_eco_pimd, p->temperature, p->temperature_coupling, p->omega_n, p->use_eco_pimd ? p->eco_mode_factors.data() : nullptr, p->transformation_matrix.data(), atoms[i]->mass.data(), p->velocity_beads.data(), p->velocity_normal.data(), p->curand_states.data(), p->momentum_beads_.data()};
    if (!(host[i] == next)) { host[i] = next; changed = true; }
    max_atoms = std::max(max_atoms, p->number_of_atoms);
    max_beads = std::max(max_beads, p->number_of_beads);
  }
  auto& device = owner.batch_langevin_device_;
  if (device.size() < lanes.size()) { device.resize(lanes.size()); changed = true; }
  if (changed) device.copy_from_host(host.data(), host.size());
  dim3 grid((max_atoms - 1) / 64 + 1, max_beads, lanes.size());
  if (max_beads <= 64) {
    const int width = std::min(32, 256 / max_beads);
    const dim3 fused_grid((max_atoms - 1) / width + 1, 1, lanes.size());
    const size_t smem = (3 * size_t(width) * max_beads + max_beads) * sizeof(double);
    gpu_langevin_ring<true><<<fused_grid, dim3(width, max_beads), smem>>>(time_step, {}, device.data());
    GPU_CHECK_KERNEL
    batch_gpu_find_centroid_momentum<<<lanes.size(), 1024>>>(device.data());
    GPU_CHECK_KERNEL
    batch_gpu_correct_beads_from_centroid_momentum<<<grid, 64>>>(device.data());
    GPU_CHECK_KERNEL
    return;
  }
  batch_gpu_langevin_forward<<<grid, 64>>>(time_step, device.data());
  GPU_CHECK_KERNEL
  gpu_apply_langevin<<<dim3(grid.x, 1, grid.z), 64, max_beads * sizeof(double)>>>(time_step, {}, device.data());
  GPU_CHECK_KERNEL
  batch_gpu_find_centroid_momentum<<<lanes.size(), 1024>>>(device.data());
  GPU_CHECK_KERNEL
  batch_gpu_correct_centroid_momentum<<<dim3(grid.x, 1, grid.z), 64>>>(device.data());
  GPU_CHECK_KERNEL
  batch_gpu_langevin_inverse<<<grid, 64>>>(time_step, device.data());
  GPU_CHECK_KERNEL
}

static __global__ void gpu_quantize_reference_position(
  const int number_of_atoms, double** position)
{
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < number_of_atoms) {
    for (int d = 0; d < 3; ++d) {
      int index_dn = d * number_of_atoms + n;
      float reference = position[0][index_dn];
      position[0][index_dn] = reference;
    }
  }
}

static __global__ void gpu_apply_pbc(
  const Box box, const int number_of_atoms, const int number_of_beads, double** position)
{
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  int k = blockIdx.y + 1;
  if (n < number_of_atoms && k < number_of_beads) {
    float reference[3];
    float current[3];
    for (int d = 0; d < 3; ++d) {
      int index_dn = d * number_of_atoms + n;
      reference[d] = position[0][index_dn];
      current[d] = position[k][index_dn];
    }
    float dx_float = current[0] - reference[0];
    float dy_float = current[1] - reference[1];
    float dz_float = current[2] - reference[2];
    double dx = dx_float;
    double dy = dy_float;
    double dz = dz_float;
    apply_mic(box, dx, dy, dz);
    position[k][n] = static_cast<float>(reference[0] + dx);
    position[k][number_of_atoms + n] = static_cast<float>(reference[1] + dy);
    position[k][2 * number_of_atoms + n] = static_cast<float>(reference[2] + dz);
  }
}

static void apply_pbc(
  const Box& box, const int number_of_atoms, const int number_of_beads, double** position)
{
  int grid_size = (number_of_atoms - 1) / 64 + 1;
  gpu_quantize_reference_position<<<grid_size, 64>>>(number_of_atoms, position);
  GPU_CHECK_KERNEL
  if (number_of_beads > 1) {
    const dim3 grid(grid_size, number_of_beads - 1);
    gpu_apply_pbc<<<grid, 64>>>(box, number_of_atoms, number_of_beads, position);
    GPU_CHECK_KERNEL
  }
}

constexpr int PIMD_ATOM_TILE = 8;

static __global__ void gpu_average(
  const int number_of_atoms,
  const int number_of_beads,
  double** position,
  double** velocity,
  double** potential,
  double** force,
  double** virial,
  double* position_averaged,
  double* velocity_averaged,
  double* potential_averaged,
  double* force_averaged,
  double* virial_averaged)
{
  __shared__ double s_value[3][MAX_NUM_BEADS][PIMD_ATOM_TILE];
  int local_atom = threadIdx.x;
  int k = threadIdx.y;
  int n = blockIdx.x * PIMD_ATOM_TILE + local_atom;
  bool valid = n < number_of_atoms;
  double number_of_beads_inverse = 1.0 / number_of_beads;

  for (int d = 0; d < 3; ++d) {
    int index_dn = d * number_of_atoms + n;
    s_value[0][k][local_atom] = valid ? position[k][index_dn] : 0.0;
    s_value[1][k][local_atom] = valid ? velocity[k][index_dn] : 0.0;
    s_value[2][k][local_atom] = valid ? force[k][index_dn] : 0.0;
    __syncthreads();
    if (k == 0 && valid) {
      double pos_ave = 0.0;
      double vel_ave = 0.0;
      double for_ave = 0.0;
      for (int bead = 0; bead < number_of_beads; ++bead) {
        pos_ave += s_value[0][bead][local_atom];
        vel_ave += s_value[1][bead][local_atom];
        for_ave += s_value[2][bead][local_atom];
      }
      position_averaged[index_dn] = pos_ave * number_of_beads_inverse;
      velocity_averaged[index_dn] = vel_ave * number_of_beads_inverse;
      force_averaged[index_dn] = for_ave * number_of_beads_inverse;
    }
    __syncthreads();
  }

  s_value[0][k][local_atom] = valid ? potential[k][n] : 0.0;
  __syncthreads();
  if (k == 0 && valid) {
    double pot_ave = 0.0;
    for (int bead = 0; bead < number_of_beads; ++bead) {
      pot_ave += s_value[0][bead][local_atom];
    }
    potential_averaged[n] = pot_ave * number_of_beads_inverse;
  }
  __syncthreads();

  for (int group = 0; group < 3; ++group) {
    for (int lane = 0; lane < 3; ++lane) {
      int d = group * 3 + lane;
      int index_dn = d * number_of_atoms + n;
      s_value[lane][k][local_atom] = valid ? virial[k][index_dn] : 0.0;
    }
    __syncthreads();
    if (k == 0 && valid) {
      for (int lane = 0; lane < 3; ++lane) {
        int d = group * 3 + lane;
        double vir_ave = 0.0;
        for (int bead = 0; bead < number_of_beads; ++bead) {
          vir_ave += s_value[lane][bead][local_atom];
        }
        virial_averaged[d * number_of_atoms + n] = vir_ave * number_of_beads_inverse;
      }
    }
    __syncthreads();
  }
}

constexpr int PIMD_VIRIAL_ATOM_TILE = 8;

static __global__ void gpu_find_kinetic_energy_virial_part(
  const int number_of_atoms,
  const int number_of_beads,
  double** position,
  double** force,
  double* position_averaged,
  double* kinetic_energy_virial_part,
  double* virial_averaged)
{
  __shared__ double s_value[3][MAX_NUM_BEADS][PIMD_VIRIAL_ATOM_TILE];
  int local_atom = threadIdx.x;
  int k = threadIdx.y;
  int n = blockIdx.x * PIMD_VIRIAL_ATOM_TILE + local_atom;
  bool valid = n < number_of_atoms;
  double number_of_beads_inverse = 1.0 / number_of_beads;
  double diagonal_sum = 0.0;

  double contribution[9] = {0.0};
  if (valid) {
    int index_x = n;
    int index_y = number_of_atoms + n;
    int index_z = 2 * number_of_atoms + n;
    double dx = position[k][index_x] - position_averaged[index_x];
    double dy = position[k][index_y] - position_averaged[index_y];
    double dz = position[k][index_z] - position_averaged[index_z];
    double fx = force[k][index_x];
    double fy = force[k][index_y];
    double fz = force[k][index_z];
    contribution[0] = -dx * fx;
    contribution[1] = -dy * fy;
    contribution[2] = -dz * fz;
    contribution[3] = -dx * fy;
    contribution[4] = -dx * fz;
    contribution[5] = -dy * fz;
    contribution[6] = -dy * fx;
    contribution[7] = -dz * fx;
    contribution[8] = -dz * fy;
  }

  for (int group = 0; group < 3; ++group) {
    for (int lane = 0; lane < 3; ++lane) {
      s_value[lane][k][local_atom] = contribution[group * 3 + lane];
    }
    __syncthreads();
    if (k == 0 && valid) {
      for (int lane = 0; lane < 3; ++lane) {
        int d = group * 3 + lane;
        double sum = 0.0;
        for (int bead = 0; bead < number_of_beads; ++bead) {
          sum += s_value[lane][bead][local_atom];
        }
        virial_averaged[d * number_of_atoms + n] += sum * number_of_beads_inverse;
        if (group == 0) {
          diagonal_sum += sum;
        }
      }
    }
    __syncthreads();
  }

  if (k == 0 && valid) {
    kinetic_energy_virial_part[n] =
      0.5f * diagonal_sum * number_of_beads_inverse;
  }
}

static __global__ void gpu_find_sum_1024(
  const int number_of_atoms,
  const double* g_kinetic_energy_virial_part,
  const double* g_potential,
  const double* g_virial,
  double* g_sum_1024)
{
  const int tid = threadIdx.x;
  const int bid = blockIdx.x;
  __shared__ double s_sum[8][128];

  double sum[8] = {0.0};
  const int stride = blockDim.x * gridDim.x;
  for (int n = bid * blockDim.x + tid; n < number_of_atoms; n += stride) {
    sum[0] += g_kinetic_energy_virial_part[n];
    sum[1] += g_potential[n];
    for (int d = 0; d < 6; ++d) {
      sum[d + 2] += g_virial[d * number_of_atoms + n];
    }
  }
  for (int d = 0; d < 8; ++d) {
    s_sum[d][tid] = sum[d];
  }
  __syncthreads();

  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (tid < offset) {
      for (int d = 0; d < 8; ++d) {
        s_sum[d][tid] += s_sum[d][tid + offset];
      }
    }
    __syncthreads();
  }

  if (tid == 0) {
    for (int d = 0; d < 8; ++d) {
      g_sum_1024[d * 1024 + bid] = s_sum[d][0];
    }
  }
}

// g_thermo[0-7] = K, U, s_xx, s_yy, s_zz, s_xy, s_xz, s_yz
static __global__ void
gpu_find_thermo(const double volume, const double NkBT, const int partial_count, const double* g_sum_1024, double* g_thermo)
{
  int tid = threadIdx.x;
  int bid = blockIdx.x;
  __shared__ double s_data[1024];
  s_data[tid] = tid < partial_count ? g_sum_1024[bid * 1024 + tid] : 0.0;
  __syncthreads();
  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (tid < offset) {
      s_data[tid] += s_data[tid + offset];
    }
    __syncthreads();
  }
  if (tid == 0) {
    if (bid == 0) {
      g_thermo[bid] = 1.5 * NkBT + s_data[0];
    } else if (bid == 1) {
      g_thermo[bid] = s_data[0];
    } else if (bid <= 4) {
      g_thermo[bid] = (NkBT + s_data[0]) / volume;
    } else {
      g_thermo[bid] = s_data[0] / volume;
    }
  }
}

static void cpu_pressure_orthogonal(
  std::mt19937& rng,
  bool use_scr_barostat,
  bool independent_rng,
  Box& box,
  double target_temperature,
  double* p0,
  double* p_coupling,
  double* thermo,
  double* scale_factor)
{
  double p[3];
  CHECK(gpuMemcpy(p, thermo + 2, sizeof(double) * 3, gpuMemcpyDeviceToHost));
  const double volume = box.get_volume();

  if (box.pbc_x == 1) {
    const double scale_factor_Berendsen = 1.0 - p_coupling[0] * (p0[0] - p[0]);
    scale_factor[0] = scale_factor_Berendsen;
    if (use_scr_barostat) {
      const double scale_factor_stochastic =
        sqrt(2.0 * p_coupling[0] * K_B * target_temperature / volume) * pimd_gaussian(rng, independent_rng);
      scale_factor[0] += scale_factor_stochastic;
    }
    if (!(scale_factor[0] > 0.0) || !std::isfinite(scale_factor[0]))
      PRINT_INPUT_ERROR("Invalid PIMD barostat scale along x.");
    box.cpu_h[0] *= scale_factor[0];
  } else {
    scale_factor[0] = 1.0;
  }

  if (box.pbc_y == 1) {
    const double scale_factor_Berendsen = 1.0 - p_coupling[1] * (p0[1] - p[1]);
    scale_factor[1] = scale_factor_Berendsen;
    if (use_scr_barostat) {
      const double scale_factor_stochastic =
        sqrt(2.0 * p_coupling[1] * K_B * target_temperature / volume) * pimd_gaussian(rng, independent_rng);
      scale_factor[1] += scale_factor_stochastic;
    }
    if (!(scale_factor[1] > 0.0) || !std::isfinite(scale_factor[1]))
      PRINT_INPUT_ERROR("Invalid PIMD barostat scale along y.");
    box.cpu_h[4] *= scale_factor[1];
  } else {
    scale_factor[1] = 1.0;
  }

  if (box.pbc_z == 1) {
    const double scale_factor_Berendsen = 1.0 - p_coupling[2] * (p0[2] - p[2]);
    scale_factor[2] = scale_factor_Berendsen;
    if (use_scr_barostat) {
      const double scale_factor_stochastic =
        sqrt(2.0 * p_coupling[2] * K_B * target_temperature / volume) * pimd_gaussian(rng, independent_rng);
      scale_factor[2] += scale_factor_stochastic;
    }
    if (!(scale_factor[2] > 0.0) || !std::isfinite(scale_factor[2]))
      PRINT_INPUT_ERROR("Invalid PIMD barostat scale along z.");
    box.cpu_h[8] *= scale_factor[2];
  } else {
    scale_factor[2] = 1.0;
  }
  box.get_inverse();
}

static void cpu_pressure_isotropic(
  std::mt19937& rng,
  bool use_scr_barostat,
  bool independent_rng,
  Box& box,
  double target_temperature,
  double* target_pressure,
  double* p_coupling,
  double* thermo,
  double& scale_factor)
{
  double p[3];
  CHECK(gpuMemcpy(p, thermo + 2, sizeof(double) * 3, gpuMemcpyDeviceToHost));
  const double pressure_instant = (p[0] + p[1] + p[2]) * 0.3333333333333333;
  const double scale_factor_Berendsen =
    1.0 - p_coupling[0] * (target_pressure[0] - pressure_instant);
  scale_factor = scale_factor_Berendsen;
  if (use_scr_barostat) {
    const double scale_factor_stochastic =
      sqrt(0.666666666666667 * p_coupling[0] * K_B * target_temperature / box.get_volume()) *
      pimd_gaussian(rng, independent_rng);
    scale_factor += scale_factor_stochastic;
  }
  if (!(scale_factor > 0.0) || !std::isfinite(scale_factor))
    PRINT_INPUT_ERROR("Invalid isotropic PIMD barostat scale.");
  box.cpu_h[0] *= scale_factor;
  box.cpu_h[4] *= scale_factor;
  box.cpu_h[8] *= scale_factor;
  box.get_inverse();
}

static void cpu_pressure_triclinic(
  std::mt19937& rng,
  bool use_scr_barostat,
  bool independent_rng,
  Box& box,
  double target_temperature,
  double* p0,
  double* p_coupling,
  double* thermo,
  double* mu)
{
  // p_coupling and p0 are in Voigt notation: xx, yy, zz, yz, xz, xy
  double p[6]; // but thermo is this order: xx, yy, zz, xy, xz, yz
  CHECK(gpuMemcpy(p, thermo + 2, sizeof(double) * 6, gpuMemcpyDeviceToHost));
  mu[0] = 1.0 - p_coupling[0] * (p0[0] - p[0]);    // xx
  mu[4] = 1.0 - p_coupling[1] * (p0[1] - p[1]);    // yy
  mu[8] = 1.0 - p_coupling[2] * (p0[2] - p[2]);    // zz
  mu[3] = mu[1] = -p_coupling[5] * (p0[5] - p[3]); // xy
  mu[6] = mu[2] = -p_coupling[4] * (p0[4] - p[4]); // xz
  mu[7] = mu[5] = -p_coupling[3] * (p0[3] - p[5]); // yz
  if (use_scr_barostat) {
    const double volume = box.get_volume();
    mu[0] += sqrt(2.0 * p_coupling[0] * K_B * target_temperature / volume) * pimd_gaussian(rng, independent_rng);
    mu[4] += sqrt(2.0 * p_coupling[1] * K_B * target_temperature / volume) * pimd_gaussian(rng, independent_rng);
    mu[8] += sqrt(2.0 * p_coupling[2] * K_B * target_temperature / volume) * pimd_gaussian(rng, independent_rng);
    const double noise_yz =
      sqrt(p_coupling[3] * K_B * target_temperature / volume) * pimd_gaussian(rng, independent_rng);
    const double noise_xz =
      sqrt(p_coupling[4] * K_B * target_temperature / volume) * pimd_gaussian(rng, independent_rng);
    const double noise_xy =
      sqrt(p_coupling[5] * K_B * target_temperature / volume) * pimd_gaussian(rng, independent_rng);
    mu[5] += noise_yz;
    mu[7] += noise_yz;
    mu[2] += noise_xz;
    mu[6] += noise_xz;
    mu[1] += noise_xy;
    mu[3] += noise_xy;
  }
  double h_old[9];
  for (int i = 0; i < 9; ++i) {
    h_old[i] = box.cpu_h[i];
  }
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      double tmp = 0.0;
      for (int k = 0; k < 3; ++k) {
        tmp += mu[r * 3 + k] * h_old[k * 3 + c];
      }
      box.cpu_h[r * 3 + c] = tmp;
    }
  }
  box.get_inverse();
}

static __global__ void gpu_pressure_orthogonal(
  const int number_of_particles,
  int number_of_beads,
  const double scale_factor_x,
  const double scale_factor_y,
  const double scale_factor_z,
  double** g_beads_position,
  double* g_average_position)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < number_of_particles) {
    double scale_factor[3] = {scale_factor_x, scale_factor_y, scale_factor_z};
    for (int d = 0; d < 3; ++d) {
      const int index = i + d * number_of_particles;
      const double displacement = (scale_factor[d] - 1.0) * g_average_position[index];
      for (int k = 0; k < number_of_beads; ++k) {
        g_beads_position[k][index] += displacement;
      }
      g_average_position[index] *= scale_factor[d];
    }
  }
}

static __global__ void gpu_pressure_isotropic(
  int number_of_particles,
  int number_of_beads,
  double scale_factor,
  double** g_beads_position,
  double* g_average_position)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < number_of_particles) {
    for (int d = 0; d < 3; ++d) {
      const int index = i + d * number_of_particles;
      const double displacement = (scale_factor - 1.0) * g_average_position[index];
      for (int k = 0; k < number_of_beads; ++k) {
        g_beads_position[k][index] += displacement;
      }
      g_average_position[index] *= scale_factor;
    }
  }
}

static __global__ void gpu_pressure_triclinic(
  int number_of_particles,
  int number_of_beads,
  double mu0,
  double mu1,
  double mu2,
  double mu3,
  double mu4,
  double mu5,
  double mu6,
  double mu7,
  double mu8,
  double** g_beads_position,
  double* g_average_position)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < number_of_particles) {
    const double x_old = g_average_position[i];
    const double y_old = g_average_position[i + number_of_particles];
    const double z_old = g_average_position[i + number_of_particles * 2];
    const double x_new = mu0 * x_old + mu1 * y_old + mu2 * z_old;
    const double y_new = mu3 * x_old + mu4 * y_old + mu5 * z_old;
    const double z_new = mu6 * x_old + mu7 * y_old + mu8 * z_old;
    const double displacement_x = x_new - x_old;
    const double displacement_y = y_new - y_old;
    const double displacement_z = z_new - z_old;
    for (int k = 0; k < number_of_beads; ++k) {
      g_beads_position[k][i] += displacement_x;
      g_beads_position[k][i + number_of_particles] += displacement_y;
      g_beads_position[k][i + number_of_particles * 2] += displacement_z;
    }
    g_average_position[i] = x_new;
    g_average_position[i + number_of_particles] = y_new;
    g_average_position[i + number_of_particles * 2] = z_new;
  }
}

void Ensemble_PIMD::langevin(const double time_step, Atom& atom)
{
  if (thermostat_internal) {
    const PimdLangevinLane single = {
      number_of_atoms, number_of_beads, true, thermostat_centroid, use_eco_pimd, temperature,
      temperature_coupling, omega_n, use_eco_pimd ? eco_mode_factors.data() : nullptr,
      transformation_matrix.data(), atom.mass.data(), velocity_beads.data(), velocity_normal.data(),
      curand_states.data(), momentum_beads_.data()};
    if (number_of_beads <= 64) {
      const int width = std::min(32, 256 / number_of_beads);
      const dim3 fused_grid((number_of_atoms - 1) / width + 1, 1, 1);
      const size_t smem = (3 * size_t(width) * number_of_beads + number_of_beads) * sizeof(double);
      gpu_langevin_ring<false><<<fused_grid, dim3(width, number_of_beads), smem>>>(time_step, single, nullptr);
      GPU_CHECK_KERNEL
    } else {
      const dim3 grid((number_of_atoms - 1) / 64 + 1, number_of_beads);
      gpu_langevin_forward<<<grid, 64>>>(
        number_of_atoms,
        number_of_beads,
        transformation_matrix.data(),
        velocity_beads.data(),
        velocity_normal.data());
      GPU_CHECK_KERNEL

      gpu_apply_langevin<<<grid.x, 64, number_of_beads * sizeof(double)>>>(time_step, single, nullptr);
      GPU_CHECK_KERNEL

      gpu_langevin_inverse<<<grid, 64>>>(
        number_of_atoms,
        number_of_beads,
        transformation_matrix.data(),
        velocity_normal.data(),
        velocity_beads.data());
      GPU_CHECK_KERNEL
    }

    gpu_find_momentum_beads<<<number_of_beads, 1024>>>(
      number_of_atoms, atom.mass.data(), velocity_beads.data(), momentum_beads_.data());
    GPU_CHECK_KERNEL

    const dim3 momentum_grid((number_of_atoms - 1) / 64 + 1, number_of_beads);
    gpu_correct_momentum_beads<<<momentum_grid, 64>>>(
      number_of_atoms, number_of_beads, velocity_beads.data(), momentum_beads_.data());
    GPU_CHECK_KERNEL
  }
}

void Ensemble_PIMD::batch_set_temperature()
{
  omega_n = number_of_beads * K_B * temperature / HBAR;
  update_eco_modes();
}

static __global__ void gpu_lift_legacy_ring(Box box, int atoms, int beads, double** position, int* invalid)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= atoms) return;
  const double* h = box.cpu_h;
  double first[3], previous[3], image[3] = {0.0}, winding[3] = {0.0};
  for (int d = 0; d < 3; ++d) first[d] = previous[d] = position[0][n+d*atoms];
  const int periodic[3] = {box.pbc_x, box.pbc_y, box.pbc_z};
  for (int k = 1; k <= beads; ++k) {
    double current[3], delta[3], fractional[3];
    for (int d = 0; d < 3; ++d) {
      current[d] = k == beads ? first[d] : position[k][n+d*atoms];
      delta[d] = current[d] - previous[d];
    }
    double best_shift[3], residual[3];
    for (int d = 0; d < 3; ++d) {
      fractional[d] = h[9+3*d]*delta[0] + h[10+3*d]*delta[1] + h[11+3*d]*delta[2];
      if (!isfinite(fractional[d]) || fabs(fractional[d]) > 1e9) { atomicExch(invalid, 1); return; }
      best_shift[d] = periodic[d] ? nearbyint(fractional[d]) : 0.0;
      residual[d] = fractional[d] - best_shift[d];
    }
    double best = 0.0;
    for (int d = 0; d < 3; ++d) {
      const double x = h[3*d]*residual[0] + h[3*d+1]*residual[1] + h[3*d+2]*residual[2];
      best += x*x;
    }
    if (!isfinite(best)) { atomicExch(invalid, 1); return; }
    if (box.is_orthogonal) {
      for (int d = 0; d < 3; ++d)
        if (periodic[d] && fabs(fabs(residual[d])-0.5) < 1e-10) { atomicExch(invalid, 1); return; }
    } else {
      int low[3], high[3];
      double count = 1.0;
      for (int d = 0; d < 3; ++d) {
        const double row_norm = sqrt(h[9+3*d]*h[9+3*d] + h[10+3*d]*h[10+3*d] + h[11+3*d]*h[11+3*d]);
        const double radius = sqrt(best) * row_norm + 1e-10;
        if (!isfinite(radius) || radius > 1e6) { atomicExch(invalid, 1); return; }
        low[d] = periodic[d] ? int(ceil(residual[d] - radius)) : 0;
        high[d] = periodic[d] ? int(floor(residual[d] + radius)) : 0;
        count *= double(high[d] - low[d] + 1);
      }
      if (!(count > 0.0) || count > 1000000.0) { atomicExch(invalid, 1); return; }
      bool tie = false;
      double offset_best[3] = {0.0, 0.0, 0.0};
      for (int a = low[0]; a <= high[0]; ++a)
        for (int b = low[1]; b <= high[1]; ++b)
          for (int c = low[2]; c <= high[2]; ++c) {
            if (a == 0 && b == 0 && c == 0) continue;
            const double u[3] = {residual[0]-a, residual[1]-b, residual[2]-c};
            double distance = 0.0;
            for (int d = 0; d < 3; ++d) {
              const double x = h[3*d]*u[0] + h[3*d+1]*u[1] + h[3*d+2]*u[2];
              distance += x*x;
            }
            if (!isfinite(distance)) { atomicExch(invalid, 1); return; }
            const double tolerance = 1e-10 * fmax(1.0, fmax(best, distance));
            if (distance < best - tolerance) { best = distance; offset_best[0] = a; offset_best[1] = b; offset_best[2] = c; tie = false; }
            else if (fabs(distance - best) <= tolerance) tie = true;
          }
      if (tie) { atomicExch(invalid, 1); return; }
      for (int d = 0; d < 3; ++d) best_shift[d] += offset_best[d];
    }
    for (int d = 0; d < 3; ++d) {
      winding[d] += best_shift[d];
      if (k < beads) image[d] -= best_shift[d];
    }
    if (k < beads) for (int d = 0; d < 3; ++d)
      position[k][n+d*atoms] = current[d] + h[3*d]*image[0] + h[3*d+1]*image[1] + h[3*d+2]*image[2];
    for (int d = 0; d < 3; ++d) previous[d] = current[d];
  }
  for (int d = 0; d < 3; ++d) if (winding[d] != 0.0) atomicExch(invalid, 1);
}

static __global__ void gpu_lift_legacy_centroid(int atoms, int beads, double** position, double* centroid)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= atoms) return;
  for (int d = 0; d < 3; ++d) {
    double sum = 0.0;
    for (int k = 0; k < beads; ++k) sum += position[k][n+d*atoms];
    centroid[n+d*atoms] = sum / beads;
  }
}

void Ensemble_PIMD::batch_lift_legacy(Box& box, Atom& atom)
{
  if (number_of_beads <= 1) return;
  GPU_Vector<int> status(1);
  int invalid = 0;
  status.copy_from_host(&invalid);
  gpu_lift_legacy_ring<<<(number_of_atoms - 1) / 128 + 1, 128>>>(box, number_of_atoms, number_of_beads, position_beads.data(), status.data());
  GPU_CHECK_KERNEL
  status.copy_to_host(&invalid);
  if (invalid) PRINT_INPUT_ERROR("Legacy PIMD ring has ambiguous or invalid shortest links, excessive cell-image search, or nonzero winding; cannot infer a unique continuous ring.");
  gpu_lift_legacy_centroid<<<(number_of_atoms - 1) / 128 + 1, 128>>>(number_of_atoms, number_of_beads, position_beads.data(), atom.position_per_atom.data());
  GPU_CHECK_KERNEL
}

void Ensemble_PIMD::batch_prepare1(const double time_step, const int step, const int number_of_steps, const std::vector<Group>& group, Box& box, Atom& atom, GPU_Vector<double>& thermo)
{
  omega_n = number_of_beads * K_B * temperature / HBAR;
  update_eco_modes();

  langevin(time_step, atom);

  apply_pbc(box, number_of_atoms, number_of_beads, position_beads.data());

}

void Ensemble_PIMD::batch_finish1(const double time_step, const int step, const int number_of_steps, const std::vector<Group>& group, Box& box, Atom& atom, GPU_Vector<double>& thermo)
{
  const dim3 grid((number_of_atoms - 1) / 64 + 1, number_of_beads);

  if (num_target_pressure_components > 0) {
    update_thermo_(box, atom, thermo);
    apply_barostat_(step, number_of_steps, box, atom, thermo);
  }

  if (number_of_beads <= 64) {
    propagate_ring(time_step, number_of_atoms, number_of_beads, 1,
      {number_of_atoms, number_of_beads, omega_n, use_eco_pimd,
       use_eco_pimd ? eco_mode_factors.data() : nullptr, transformation_matrix.data(),
       position_beads.data(), velocity_beads.data(), nullptr, nullptr}, nullptr);
    return;
  }
  gpu_nve_forward<<<grid, 64>>>(
    number_of_atoms,
    number_of_beads,
    omega_n,
    use_eco_pimd,
    use_eco_pimd ? eco_mode_factors.data() : nullptr,
    time_step,
    transformation_matrix.data(),
    position_beads.data(),
    velocity_beads.data(),
    position_normal.data(),
    velocity_normal.data());
  GPU_CHECK_KERNEL

  gpu_nve_inverse<<<grid, 64>>>(
    number_of_atoms,
    number_of_beads,
    transformation_matrix.data(),
    position_normal.data(),
    velocity_normal.data(),
    position_beads.data(),
    velocity_beads.data());
  GPU_CHECK_KERNEL
}

void Ensemble_PIMD::batch_finish2(const double time_step, const int step, const int number_of_steps, const std::vector<Group>& group, Box& box, Atom& atom, GPU_Vector<double>& thermo)
{

  langevin(time_step, atom);

  apply_pbc(box, number_of_atoms, number_of_beads, position_beads.data());

  if (box.batch_sample_virial) update_thermo_(box, atom, thermo);
}

void Ensemble_PIMD::compute1(const double time_step, const int step, const int number_of_steps, const std::vector<Group>& group, Box& box, Atom& atom, GPU_Vector<double>& thermo)
{
  batch_prepare1(time_step, step, number_of_steps, group, box, atom, thermo);
  const dim3 grid((number_of_atoms - 1) / 64 + 1, number_of_beads);
  gpu_half_kick<<<grid, 64>>>(number_of_atoms, number_of_beads, time_step, atom.mass.data(), force_beads.data(), velocity_beads.data());
  GPU_CHECK_KERNEL
  batch_finish1(time_step, step, number_of_steps, group, box, atom, thermo);
}

void Ensemble_PIMD::compute2(const double time_step, const int step, const int number_of_steps, const std::vector<Group>& group, Box& box, Atom& atom, GPU_Vector<double>& thermo, Force& force)
{
  const dim3 grid((number_of_atoms - 1) / 64 + 1, number_of_beads);
  gpu_half_kick<<<grid, 64>>>(number_of_atoms, number_of_beads, time_step, atom.mass.data(), force_beads.data(), velocity_beads.data());
  GPU_CHECK_KERNEL
  batch_finish2(time_step, step, number_of_steps, group, box, atom, thermo);
}

void Ensemble_PIMD::prepare_thermo_(Atom& atom)
{
  const dim3 average_block(PIMD_ATOM_TILE, number_of_beads);
  const dim3 average_grid((number_of_atoms - 1) / PIMD_ATOM_TILE + 1);
  gpu_average<<<average_grid, average_block>>>(
    number_of_atoms,
    number_of_beads,
    position_beads.data(),
    velocity_beads.data(),
    potential_beads.data(),
    force_beads.data(),
    virial_beads.data(),
    atom.position_per_atom.data(),
    atom.velocity_per_atom.data(),
    atom.potential_per_atom.data(),
    atom.force_per_atom.data(),
    atom.virial_per_atom.data());
  GPU_CHECK_KERNEL

  const dim3 virial_block(PIMD_VIRIAL_ATOM_TILE, number_of_beads);
  const dim3 virial_grid((number_of_atoms - 1) / PIMD_VIRIAL_ATOM_TILE + 1);
  gpu_find_kinetic_energy_virial_part<<<virial_grid, virial_block>>>(
    number_of_atoms,
    number_of_beads,
    position_beads.data(),
    force_beads.data(),
    atom.position_per_atom.data(),
    kinetic_energy_virial_part.data(),
    atom.virial_per_atom.data());
  GPU_CHECK_KERNEL

}

void Ensemble_PIMD::update_thermo_(Box& box, Atom& atom, GPU_Vector<double>& thermo)
{
  prepare_thermo_(atom);
  const int partial_count = std::min(1024, (number_of_atoms + 127) / 128);
  gpu_find_sum_1024<<<partial_count, 128>>>(
    number_of_atoms,
    kinetic_energy_virial_part.data(),
    atom.potential_per_atom.data(),
    atom.virial_per_atom.data(),
    sum_1024.data());
  GPU_CHECK_KERNEL

  gpu_find_thermo<<<8, 1024>>>(
    box.get_volume(), number_of_atoms * K_B * temperature, partial_count, sum_1024.data(), thermo.data());
  GPU_CHECK_KERNEL

}


// A pressure-only step needs the centroid and the stress components used by the barostat.
static __global__ void gpu_pimd_batch_thermo_prepare(const PimdThermoPrepLane* lanes, int pressure_components)
{
  const auto& lane = lanes[blockIdx.z];
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (!lane.active || i >= lane.atoms) return;
  const bool full = pressure_components == 0;
  const int components = full ? 9 : pressure_components;
  double x[3] = {0.0}, v[3] = {0.0}, f[3] = {0.0}, pot = 0.0, vir[9] = {0.0};
  for (int k = 0; k < lane.beads; ++k) {
    if (full) pot += lane.potential[k][i];
    for (int d = 0; d < 3; ++d) {
      const int j = i + d * lane.atoms;
      x[d] += lane.position[k][j];
      if (full) {
        v[d] += lane.velocity[k][j];
        f[d] += lane.force[k][j];
      }
    }
    for (int d = 0; d < components; ++d) vir[d] += lane.virial[k][i + d * lane.atoms];
  }
  const double inv = 1.0 / lane.beads;
  for (int d = 0; d < 3; ++d) {
    x[d] *= inv;
    const int j = i + d * lane.atoms;
    lane.avg_position[j] = x[d];
    if (full) {
      lane.avg_velocity[j] = v[d] * inv;
      lane.avg_force[j] = f[d] * inv;
    }
  }
  if (full) lane.avg_potential[i] = pot * inv;
  double correction[9] = {0.0};
  const int row[9] = {0,1,2,0,0,1,1,2,2};
  const int col[9] = {0,1,2,1,2,2,0,0,1};
  for (int k = 0; k < lane.beads; ++k) for (int d = 0; d < components; ++d)
    correction[d] -= (lane.position[k][i + row[d] * lane.atoms] - x[row[d]]) * lane.force[k][i + col[d] * lane.atoms];
  for (int d = 0; d < components; ++d) lane.avg_virial[i + d * lane.atoms] = (vir[d] + correction[d]) * inv;
  if (full) lane.kinetic[i] = 0.5 * (correction[0] + correction[1] + correction[2]) * inv;
}

static __global__ void gpu_pimd_batch_thermo(const PimdThermoLane* lanes, const Box* boxes, int pressure_components)
{
  const PimdThermoLane lane = lanes[blockIdx.x];
  if (!lane.active) return;
  __shared__ double sums[8][128];
  double value[8] = {0.0};
  const int tid = threadIdx.x;
  const bool full = pressure_components == 0;
  const int components = full ? 6 : pressure_components;
  const int first = full ? 0 : 2;
  for (int n = tid; n < lane.atoms; n += blockDim.x) {
    if (full) {
      value[0] += lane.kinetic[n];
      value[1] += lane.potential[n];
    }
    for (int d = 0; d < components; ++d) value[d + 2] += lane.virial[d * lane.atoms + n];
  }
  for (int d = first; d < components + 2; ++d) sums[d][tid] = value[d];
  __syncthreads();
  for (int offset = blockDim.x / 2; offset; offset /= 2) {
    if (tid < offset) for (int d = first; d < components + 2; ++d) sums[d][tid] += sums[d][tid + offset];
    __syncthreads();
  }
  if (tid == 0) {
    const double* h = boxes[blockIdx.x].cpu_h;
    const double volume = fabs(h[0] * (h[4] * h[8] - h[5] * h[7]) +
                               h[1] * (h[5] * h[6] - h[3] * h[8]) + h[2] * (h[3] * h[7] - h[4] * h[6]));
    if (full) {
      lane.thermo[0] = 1.5 * lane.nkbt + sums[0][0];
      lane.thermo[1] = sums[1][0];
    }
    for (int d = 0; d < components; ++d) {
      lane.thermo[d + 2] = (sums[d + 2][0] + (d < 3 ? lane.nkbt : 0.0)) / volume;
    }
  }
}

void Ensemble_PIMD::batch_update_thermo(const std::vector<Ensemble_PIMD*>& lanes, const std::vector<Atom*>& atoms, const std::vector<GPU_Vector<double>*>& thermos, bool pressure_only, const Box* device_boxes)
{
  auto& owner = *lanes.front();
  auto& host = owner.batch_thermo_host_;
  auto& prep = owner.batch_thermo_prep_host_;
  bool prep_changed = prep.size() != lanes.size();
  prep.resize(lanes.size());
  int pressure_components = pressure_only ? 3 : 0;
  int max_atoms = 0;
  bool changed = host.size() != lanes.size();
  host.resize(lanes.size());
  for (size_t k = 0; k < lanes.size(); ++k) {
    auto* p = lanes[k];
    const bool active = !pressure_only || p->num_target_pressure_components > 0;
    if (pressure_only && p->num_target_pressure_components == 6) pressure_components = 6;
    const PimdThermoPrepLane next_prep = {p->number_of_atoms, p->number_of_beads, active, p->position_beads.data(), p->velocity_beads.data(), p->potential_beads.data(), p->force_beads.data(), p->virial_beads.data(), atoms[k]->position_per_atom.data(), atoms[k]->velocity_per_atom.data(), atoms[k]->potential_per_atom.data(), atoms[k]->force_per_atom.data(), atoms[k]->virial_per_atom.data(), p->kinetic_energy_virial_part.data()};
    if (!(prep[k] == next_prep)) { prep[k] = next_prep; prep_changed = true; }
    max_atoms = std::max(max_atoms, p->number_of_atoms);
    const PimdThermoLane next = {p->number_of_atoms, p->number_of_atoms * K_B * p->temperature, p->kinetic_energy_virial_part.data(), atoms[k]->potential_per_atom.data(), atoms[k]->virial_per_atom.data(), thermos[k]->data(), active};
    if (!(host[k] == next)) { host[k] = next; changed = true; }
  }
  if (owner.batch_thermo_prep_device_.size() != lanes.size()) { owner.batch_thermo_prep_device_.resize(lanes.size()); prep_changed = true; }
  if (prep_changed) owner.batch_thermo_prep_device_.copy_from_host(prep.data(), prep.size());
  gpu_pimd_batch_thermo_prepare<<<dim3((max_atoms - 1) / 128 + 1, 1, lanes.size()), 128>>>(owner.batch_thermo_prep_device_.data(), pressure_components);
  GPU_CHECK_KERNEL
  auto& device = owner.batch_thermo_device_;
  if (device.size() < lanes.size()) { device.resize(lanes.size()); changed = true; }
  if (changed) device.copy_from_host(host.data(), host.size());
  gpu_pimd_batch_thermo<<<lanes.size(), 128>>>(device.data(), device_boxes, pressure_components);
  GPU_CHECK_KERNEL
}

static __global__ void gpu_batch_barostat(PimdBarostatLane* lanes, Box* boxes, int step, int steps, double temperature)
{
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  PimdBarostatLane& lane = lanes[b];
  if (!lane.components) return;
  double target[6];
  for (int d = 0; d < 6; ++d) target[d] = lane.start[d] + (lane.ramp ? double(step) / steps : 0.0) * (lane.stop[d] - lane.start[d]);
  update_batch_cell(boxes[b], lane.components, target, lane.coupling, lane.thermo,
                    temperature, lane.scr ? lane.rng : nullptr, lane.mu);
}

static __global__ void gpu_batch_barostat_scale(const PimdBarostatLane* lanes)
{
  const PimdBarostatLane& lane = lanes[blockIdx.z];
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (!lane.components || i >= lane.atoms || !isfinite(lane.mu[0])) return;
  const double x[3] = {lane.centroid[i], lane.centroid[i+lane.atoms], lane.centroid[i+2*lane.atoms]};
  for (int d = 0; d < 3; ++d) {
    const double y = lane.mu[3*d]*x[0] + lane.mu[3*d+1]*x[1] + lane.mu[3*d+2]*x[2];
    for (int k = 0; k < lane.beads; ++k) lane.position[k][i+d*lane.atoms] += y - x[d];
    lane.centroid[i+d*lane.atoms] = y;
  }
}

void Ensemble_PIMD::batch_barostat(int step, int steps, const std::vector<Ensemble_PIMD*>& lanes, const std::vector<Atom*>& atoms, const std::vector<GPU_Vector<double>*>& thermos, Box* boxes)
{
  auto& owner = *lanes.front();
  auto& host = owner.batch_barostat_host_;
  bool changed = host.size() != lanes.size();
  host.resize(lanes.size());
  int max_atoms = 0;
  for (size_t i = 0; i < lanes.size(); ++i) {
    auto* p = lanes[i]; PimdBarostatLane d = {};
    if (p->temperature != lanes.front()->temperature) PRINT_INPUT_ERROR("PIMD batch barostat requires one temperature schedule.");
    d.atoms = p->number_of_atoms; d.beads = p->number_of_beads; d.components = p->num_target_pressure_components;
    d.scr = p->use_scr_barostat; d.ramp = p->pressure_ramp_;
    for (int j = 0; j < d.components; ++j) { d.start[j] = p->target_pressure[j]; d.stop[j] = p->target_pressure_stop_[j]; d.coupling[j] = p->pressure_coupling[j]; }
    d.position = p->position_beads.data(); d.centroid = atoms[i]->position_per_atom.data(); d.thermo = thermos[i]->data(); d.rng = p->barostat_state_.data();
    if (!(host[i] == d)) { host[i] = d; changed = true; }
    max_atoms = std::max(max_atoms, d.atoms);
  }
  if (owner.batch_barostat_device_.size() != host.size()) { owner.batch_barostat_device_.resize(host.size()); changed = true; }
  if (changed) owner.batch_barostat_device_.copy_from_host(host.data(), host.size());
  gpu_batch_barostat<<<lanes.size(), 1>>>(owner.batch_barostat_device_.data(), boxes, step, steps, lanes.front()->temperature);
  GPU_CHECK_KERNEL
  gpu_batch_barostat_scale<<<dim3((max_atoms - 1) / 128 + 1, 1, lanes.size()), 128>>>(owner.batch_barostat_device_.data());
  GPU_CHECK_KERNEL
}

static __global__ void gpu_pimd_centroid_qv(
  const int number_of_atoms,
  const int number_of_beads,
  const Box box,
  double** __restrict__ position,
  double** __restrict__ velocity,
  double* __restrict__ dst_q,
  double* __restrict__ dst_v)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= number_of_atoms) return;
  const double inv = 1.0 / double(number_of_beads);
  double q[3] = {position[0][n], position[0][number_of_atoms + n], position[0][2 * number_of_atoms + n]};
  double sum[3] = {0.0, 0.0, 0.0};
  for (int k = 0; k < number_of_beads; ++k) {
    double dx = position[k][n] - q[0], dy = position[k][number_of_atoms + n] - q[1];
    double dz = position[k][2 * number_of_atoms + n] - q[2];
    apply_mic(box, dx, dy, dz);
    sum[0] += dx; sum[1] += dy; sum[2] += dz;
  }
  for (int d = 0; d < 3; ++d) {
    const int idx = d * number_of_atoms + n;
    double sv = 0.0;
    for (int k = 0; k < number_of_beads; ++k) {
      sv += velocity[k][idx];
    }
    dst_q[idx] = q[d] + sum[d] * inv;
    dst_v[idx] = sv * inv;
  }
}

bool Ensemble_PIMD::sample_centroid_qv(Atom& /*atom*/, double* dst_q, double* dst_v, const Box& box)
{
  gpu_pimd_centroid_qv<<<(number_of_atoms + 127) / 128, 128>>>(
    number_of_atoms, number_of_beads, box, position_beads.data(), velocity_beads.data(), dst_q, dst_v);
  GPU_CHECK_KERNEL
  return true;
}

void Ensemble_PIMD::apply_barostat_(int step, int number_of_steps, Box& box, Atom& atom, GPU_Vector<double>& thermo)
{
  double pressure_target_ramped[6];
  double* pressure_target = target_pressure;
  if (pressure_ramp_) {
    const double progress = static_cast<double>(step) / number_of_steps;
    for (int i = 0; i < num_target_pressure_components; ++i) {
      pressure_target_ramped[i] = target_pressure[i] + (target_pressure_stop_[i] - target_pressure[i]) * progress;
    }
    pressure_target = pressure_target_ramped;
  }

  if (num_target_pressure_components == 1) {
    double scale_factor;
    cpu_pressure_isotropic(
      rng,
      use_scr_barostat,
      replica_seeded_,
      box,
      temperature,
      pressure_target,
      pressure_coupling,
      thermo.data(),
      scale_factor);
    gpu_pressure_isotropic<<<(number_of_atoms - 1) / 128 + 1, 128>>>(
      number_of_atoms,
      number_of_beads,
      scale_factor,
      position_beads.data(),
      atom.position_per_atom.data());
  } else if (num_target_pressure_components == 3) {
    double scale_factor[3];
    cpu_pressure_orthogonal(
      rng,
      use_scr_barostat,
      replica_seeded_,
      box,
      temperature,
      pressure_target,
      pressure_coupling,
      thermo.data(),
      scale_factor);
    gpu_pressure_orthogonal<<<(number_of_atoms - 1) / 128 + 1, 128>>>(
      number_of_atoms,
      number_of_beads,
      scale_factor[0],
      scale_factor[1],
      scale_factor[2],
      position_beads.data(),
      atom.position_per_atom.data());
    GPU_CHECK_KERNEL
  } else if (num_target_pressure_components == 6) {
    double mu[9];
    cpu_pressure_triclinic(
      rng,
      use_scr_barostat,
      replica_seeded_,
      box,
      temperature,
      pressure_target,
      pressure_coupling,
      thermo.data(),
      mu);
    gpu_pressure_triclinic<<<(number_of_atoms - 1) / 128 + 1, 128>>>(
      number_of_atoms,
      number_of_beads,
      mu[0],
      mu[1],
      mu[2],
      mu[3],
      mu[4],
      mu[5],
      mu[6],
      mu[7],
      mu[8],
      position_beads.data(),
      atom.position_per_atom.data());
  }
  box.set_is_orthogonal();
}

std::string Ensemble_PIMD::get_rng_state()
{
  std::ostringstream out;
  out << number_of_atoms << " " << sizeof(gpurandState) << " " << rng;
  if (!replica_seeded_) out << ' ' << gasdev_ready << ' ' << std::setprecision(17) << gasdev_spare;
  out << '\n';
  std::vector<gpurandState> states(number_of_atoms);
  curand_states.copy_to_host(states.data());
  std::string result = out.str();
  result.append(reinterpret_cast<const char*>(states.data()), states.size() * sizeof(gpurandState));
  gpurandState barostat{};
  if (replica_seeded_) barostat_state_.copy_to_host(&barostat);
  result.append(reinterpret_cast<const char*>(&barostat), sizeof(barostat));
  return result;
}

void Ensemble_PIMD::set_rng_state(const std::string& state)
{
  const size_t split = state.find('\n');
  if (split == std::string::npos) PRINT_INPUT_ERROR("Invalid PIMD random state.");
  std::istringstream in(state.substr(0, split));
  int n; size_t bytes;
  if (!(in >> n >> bytes >> rng) || n != number_of_atoms || bytes != sizeof(gpurandState) ||
      state.size() - split - 1 != (static_cast<size_t>(n) + 1) * bytes)
    PRINT_INPUT_ERROR("Incompatible PIMD random state.");
  if (!replica_seeded_) {
    gasdev_ready = 0;
    gasdev_spare = 0;
    if (in >> std::ws && !in.eof() &&
        (!(in >> gasdev_ready >> gasdev_spare) || (gasdev_ready != 0 && gasdev_ready != 1) ||
         !std::isfinite(gasdev_spare)))
      PRINT_INPUT_ERROR("Invalid PIMD Gaussian state.");
  }
  std::vector<gpurandState> states(n);
  std::memcpy(states.data(), state.data() + split + 1, n * bytes);
  curand_states.copy_from_host(states.data());
  gpurandState barostat;
  std::memcpy(&barostat, state.data() + split + 1 + n * bytes, bytes);
  if (replica_seeded_) barostat_state_.copy_from_host(&barostat);
}
