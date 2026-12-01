/*
    Copyright 2017 Zheyong Fan and GPUMD development team
    This file is part of GPUMD.
    GPUMD is free software: you can redistribute it and/or modify
    it under the terms of the GNU Lesser General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version. GPUMD is distributed in the hope that it will be useful, but
   WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
   PARTICULAR PURPOSE.  See the GNU Lesser General Public License for more details. You should have
   received a copy of the GNU Lesser General Public License along with GPUMD.  If not, see
   <https://www.gnu.org/licenses/>.
*/

/*----------------------------------------------------------------------------80
The driver class calculating force and related quantities.
------------------------------------------------------------------------------*/

#ifdef USE_DEEPMD
#include "dp.cuh"
#endif
#ifdef USE_NNAP
#include "nnap.cuh"
#endif
#include "adp.cuh"
#include "eam.cuh"
#include "eam_alloy.cuh"
#include "fcp.cuh"
#include "force.cuh"
#include <climits>
#ifdef GPUMD_WPE_ENABLED
#include "wpe_adapter.cuh"
#include <cmath>
#endif
#include "ilp_nep.cuh"
#include "ilp_tmd_sw.cuh"
#include "ilp_tersoff.cuh"
#include "lj.cuh"
#include "nep.cuh"
#include "nep_multigpu.cuh"
#include "nep_charge.cuh"
#include "potential.cuh"
#include "tersoff1988.cuh"
#include "tersoff1989.cuh"
#include "tersoff_mini.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/read_file.cuh"
#include "utilities/run_input.cuh"
#include <cstring>
#include <vector>

Force::Force(void) {}

void Force::check_types(const std::string& file_potential)
{
  std::ifstream input(file_potential);
  std::vector<std::string> tokens = get_tokens(input);
  int num_types = get_int_from_token(tokens[1], __FILE__, __LINE__);
  for (int n = 0; n < num_types; ++n) {
    std::string token = tokens[2 + n];
    if (potentials.size() == 0) {
      atom_types[n] = token;
    } else {
      if (token != atom_types[n]) {
        PRINT_INPUT_ERROR(
          "The atomic species and/or the order of the species are not consistent "
          "between the multiple potentials.\n");
      }
    }
  }
}

std::unique_ptr<Potential> Force::create_potential(
  const std::vector<std::string>& tokens,
  FILE* fid_potential,
  char* potential_name,
  const int num_types,
  const Box& box,
  const int number_of_atoms,
  const RunInput& run_input,
  bool& is_nep)
{
  const int num_param = tokens.size();
  std::unique_ptr<Potential> potential;
  if (box.batch_mode && strncmp(potential_name, "nep4", 4) != 0)
    PRINT_INPUT_ERROR("nve_batch supports only NEP or qNEP potentials.");
  if (box.batch_mode && strstr(potential_name, "_temperature"))
    PRINT_INPUT_ERROR("nve_batch requires a temperature-independent potential.");

  if (strcmp(potential_name, "tersoff_1989") == 0) {
    potential.reset(new Tersoff1989(fid_potential, num_types, number_of_atoms));
  } else if (strcmp(potential_name, "tersoff_1988") == 0) {
    potential.reset(new Tersoff1988(fid_potential, num_types, number_of_atoms));
  } else if (strcmp(potential_name, "tersoff_mini") == 0) {
    potential.reset(new Tersoff_mini(fid_potential, num_types, number_of_atoms));
  } else if (strcmp(potential_name, "eam_zhou_2004") == 0) {
    potential.reset(new EAM(fid_potential, potential_name, num_types, number_of_atoms));
  } else if (strcmp(potential_name, "eam_dai_2006") == 0) {
    potential.reset(new EAM(fid_potential, potential_name, num_types, number_of_atoms));
  } else if (strcmp(potential_name, "eam/alloy") == 0) {
    int max_neigh = 400;
    if (num_param == 3) {
      if (!is_valid_int(tokens[2], &max_neigh) || max_neigh <= 0 || max_neigh > 1024) {
        PRINT_INPUT_ERROR(
          "max_neighbor for eam/alloy must be a positive integer in (0, 1024].");
      }
    }
    potential.reset(new EAMAlloy(tokens[1].c_str(), number_of_atoms, max_neigh));
  } else if (strcmp(potential_name, "adp") == 0) {
    potential.reset(new ADP(tokens[1].c_str(), number_of_atoms));
  } else if (strcmp(potential_name, "fcp") == 0) {
    potential.reset(new FCP(fid_potential, num_types, number_of_atoms, box));
    is_fcp = true;
  } else if (
    strcmp(potential_name, "nep4_charge1") == 0 ||
    strcmp(potential_name, "nep4_charge2") == 0 ||
    strcmp(potential_name, "nep4_charge3") == 0 ||
    strcmp(potential_name, "nep4_zbl_charge1") == 0 ||
    strcmp(potential_name, "nep4_zbl_charge2") == 0 ||
    strcmp(potential_name, "nep4_zbl_charge3") == 0) {
    potential.reset(new NEP_Charge(tokens[1].c_str(), number_of_atoms, run_input));
    is_nep = true;
  } else if (
    strcmp(potential_name, "nep4") == 0 || strcmp(potential_name, "nep4_zbl") == 0 ||
    strcmp(potential_name, "nep4_temperature") == 0 ||
    strcmp(potential_name, "nep4_zbl_temperature") == 0) {
    int num_gpus;
    CHECK(gpuGetDeviceCount(&num_gpus));
#ifdef ZHEYONG
    num_gpus = 3;
#endif
    if (num_gpus == 1 || box.batch_mode) {
      potential.reset(new NEP(tokens[1].c_str(), number_of_atoms, run_input));
    } else {
      int partition_direction = -1;
      if (num_param == 3) {
        if (tokens[2] == "x") {
          partition_direction = 0;
        } else if (tokens[2] == "y") {
          partition_direction = 1;
        } else if (tokens[2] == "z") {
          partition_direction = 2;
        } else {
          PRINT_INPUT_ERROR("partition direction for multi-GPU NEP can only be x or y or z.\n");
        }
      }
      potential.reset(
        new NEP_MULTIGPU(
          num_gpus, tokens[1].c_str(), number_of_atoms, partition_direction, run_input));
    }
    is_nep = true;
#ifdef USE_DEEPMD
  } else if (strcmp(potential_name, "dp") == 0) {
    if (num_param != 3) {
      PRINT_INPUT_ERROR(
        "The potential command should contain two parameters, the setting file and the DP potential file.\n");
    }
    potential.reset(new DP(tokens[2].c_str(), number_of_atoms));
#endif
#ifdef USE_NNAP
  } else if (strcmp(potential_name, "nnap") == 0 || strcmp(potential_name, "nnap_zbl") == 0) {
    if (num_param != 3) {
      PRINT_INPUT_ERROR(
        "The potential command should contain two parameters, the setting file and the NNAP potential file.\n");
    }
    potential.reset(new NNAP(tokens[1].c_str(), tokens[2].c_str(), number_of_atoms));
#endif
  } else if (strcmp(potential_name, "lj") == 0) {
    potential.reset(new LJ(fid_potential, num_types, number_of_atoms));
  } else if (strcmp(potential_name, "nep_ilp") == 0) {
    if (num_param != 3) {
      PRINT_INPUT_ERROR("potential should contain an ILP potential file and a NEP map file.\n");
    }
    FILE* fid_nep_map = my_fopen(tokens[2].c_str(), "r");
    potential.reset(new ILP_NEP(fid_potential, fid_nep_map, num_types, number_of_atoms));
    fclose(fid_nep_map);
  } else if (strcmp(potential_name, "tersoff_ilp") == 0) {
    if (num_param != 3) {
      PRINT_INPUT_ERROR("potential should contain ILP potential file and Tersoff potential file.\n");
    }
    FILE* fid_tersoff = my_fopen(tokens[2].c_str(), "r");
    potential.reset(new ILP_TERSOFF(fid_potential, fid_tersoff, num_types, number_of_atoms));
    fclose(fid_tersoff);
  } else if (strcmp(potential_name, "sw_ilp") == 0) {
    if (num_param != 3) {
      PRINT_INPUT_ERROR("potential should contain ILP potential file and SW potential file.\n");
    }
    FILE* fid_sw = my_fopen(tokens[2].c_str(), "r");
    potential.reset(new ILP_TMD_SW(fid_potential, fid_sw, num_types, number_of_atoms));
    fclose(fid_sw);
  } else {
    PRINT_INPUT_ERROR("illegal potential model.\n");
  }

  return potential;
}

void Force::parse_potential(
  const std::vector<std::string>& tokens,
  const Box& box,
  const int number_of_atoms,
  const RunInput& run_input)
{
#ifdef GPUMD_WPE_ENABLED
  if (tokens.size() != 2u) {
    PRINT_INPUT_ERROR(
      "Wisevolve Potential Engine integration supports exactly one potential file and no additional potential parameters.\n");
  }
  if (!potentials.empty()) {
    PRINT_INPUT_ERROR(
      "Wisevolve Potential Engine integration supports exactly one potential. Use standard GPUMD for multiple potentials.\n");
  }
  (void)run_input;
  if (box.batch_mode) {
    std::ifstream model(tokens[1]);
    std::string kind;
    model >> kind;
    if (kind != "nep4" && kind != "nep4_zbl" && kind != "nep4_charge1" &&
        kind != "nep4_charge2" && kind != "nep4_charge3" &&
        kind != "nep4_zbl_charge1" && kind != "nep4_zbl_charge2" && kind != "nep4_zbl_charge3")
      PRINT_INPUT_ERROR("WPE nve_batch requires a temperature-independent NEP4 or qNEP model.");
  }
  std::unique_ptr<Potential> wpe_potential(new WpePotential(
    tokens[1].c_str(), box.batch_mode ? number_of_atoms / box.batch_count : number_of_atoms));
  if (!nvt_batch_boxes_.empty()) nvt_model_file_ = tokens[1];
  potentials.push_back(std::move(wpe_potential));
  return;
#else
  const int num_param = tokens.size();
  if (num_param != 2 && num_param != 3) {
    PRINT_INPUT_ERROR("potential should have 1 or 2 parameters.\n");
  }

  FILE* fid_potential = my_fopen(tokens[1].c_str(), "r");
  char potential_name[100];
  int count = fscanf(fid_potential, "%s", potential_name);
  if (count != 1) {
    PRINT_INPUT_ERROR("reading error for potential file.");
  }
  int num_types = get_number_of_types(fid_potential);
  bool is_nep = false;
  std::unique_ptr<Potential> potential = create_potential(
    tokens,
    fid_potential,
    potential_name,
    num_types,
    box,
    number_of_atoms,
    run_input,
    is_nep);

  if (is_nep) {
    // Check if the types for this potential are compatible with the possibly other potentials
    check_types(tokens[1]);
  }
  fclose(fid_potential);

  potential->N1 = 0;
  potential->N2 = number_of_atoms;

  // Move the pointer into the list of potentials
  potentials.push_back(std::move(potential));
  // Check if a non-NEP potential has previously been defined
  has_non_nep = has_non_nep || !is_nep;
  if (potentials.size() > 1 && has_non_nep) {
    PRINT_INPUT_ERROR("Multiple potentials may only be used with NEP potentials.\n");
  }
#endif
}

#ifdef GPUMD_WPE_ENABLED
void Force::wpe_process_command(
  const std::vector<std::string>& tokens,
  const int current_number_of_atoms, const Box& box)
{
  WpeStageInfo stage{};
  const int n = box.batch_mode ? current_number_of_atoms / box.batch_count : current_number_of_atoms;
  if (wpe_stage_state_.process_command(tokens, n, stage)) {
    if (!nvt_batch_boxes_.empty()) {
      nvt_reference_stage_ = stage;
      nvt_reference_stage_.ensemble_name = "nvt_lan";
      nvt_reference_stage_.pimd_beads = 0;
      nvt_reference_stage_.facts |= WPE_STAGE_HAS_ATOM_VIRIAL_CONSUMER;
    }
    if (box.batch_mode) {
      if (box.batch_count > 128) {
        fprintf(stderr, "WPE nve_batch received %d trajectories; the maximum is 128.\n", box.batch_count);
        PRINT_INPUT_ERROR("WPE nve_batch supports at most 128 trajectories.");
      }
      const bool queued = box.batch_count > 1;
      wpe_batch_request_count_ = queued ? box.batch_count + box.batch_count % 2 : 1;
      if (queued) stage.ensemble_name = "pimd";
      else if (nvt_batch_boxes_.empty()) stage.ensemble_name = "nve";
      stage.pimd_beads = queued ? wpe_batch_request_count_ : 0;
      stage.facts |= WPE_STAGE_HAS_ATOM_VIRIAL_CONSUMER;
      if (!nvt_batch_boxes_.empty() && queued)
        printf("Experimental WPE nvt_batch: %d independent NVT trajectories requesting %d WPE PIMD force lanes.\n",
               box.batch_count, wpe_batch_request_count_);
      else if (!nvt_batch_boxes_.empty())
        printf("Experimental WPE nvt_batch: one NVT trajectory using ordinary WPE force evaluation.\n");
      else if (box.batch_count > 1)
        printf("Experimental WPE nve_batch: %d independent NVE trajectories requesting %d WPE PIMD force lanes.\n",
               box.batch_count, wpe_batch_request_count_);
    }
    gpumd_wpe_activate_stage(potentials, stage);
    if (box.batch_mode) {
      if (box.batch_count == 1 && nvt_batch_boxes_.empty())
        printf("Experimental WPE nve_batch: one independent NVE trajectory using ordinary WPE force evaluation.\n");
    }
  }
}
#endif

int Force::get_number_of_types(FILE* fid_potential)
{
  int num_of_types;
  int count = fscanf(fid_potential, "%d", &num_of_types);
  PRINT_SCANF_ERROR(count, 1, "Reading error for number of types.");
  return num_of_types;
}

static __global__ void initialize_properties(
  int N, double* g_fx, double* g_fy, double* g_fz, double* g_pe, double* g_virial)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < N) {
    g_fx[n1] = 0.0;
    g_fy[n1] = 0.0;
    g_fz[n1] = 0.0;
    g_pe[n1] = 0.0;
    g_virial[n1 + 0 * N] = 0.0;
    g_virial[n1 + 1 * N] = 0.0;
    g_virial[n1 + 2 * N] = 0.0;
    g_virial[n1 + 3 * N] = 0.0;
    g_virial[n1 + 4 * N] = 0.0;
    g_virial[n1 + 5 * N] = 0.0;
    g_virial[n1 + 6 * N] = 0.0;
    g_virial[n1 + 7 * N] = 0.0;
    g_virial[n1 + 8 * N] = 0.0;
  }
}

void Force::finalize()
{
  multiple_potentials_mode_ = "observe";
}

static __device__ void invalid_position(const char* reason)
{
  printf("%s\n", reason);
#ifdef USE_HIP
  __builtin_trap();
#else
  asm volatile("trap;");
#endif
}

static __device__ double wrap_fractional(double s, int* image)
{
  if (s >= 0.0 && s < 1.0) return s;
  const double crossings = floor(s);
  if (image != nullptr) {
    const double updated = static_cast<double>(*image) + crossings;
    if (updated < INT_MIN || updated > INT_MAX) {
      invalid_position("Position image overflow.");
      return 0.0;
    }
    *image = static_cast<int>(updated);
  }
  const double wrapped = s - crossings;
  return wrapped < 1.0 ? wrapped : nextafter(1.0, 0.0);
}

static __device__ void apply_pbc_atom(
  int n, int N, const Box& box, double* g_x, double* g_y, double* g_z, int* g_position_image)
{
  if (n < N) {
    double x = g_x[n];
    double y = g_y[n];
    double z = g_z[n];
    double sx = box.cpu_h[9] * x + box.cpu_h[10] * y + box.cpu_h[11] * z;
    double sy = box.cpu_h[12] * x + box.cpu_h[13] * y + box.cpu_h[14] * z;
    double sz = box.cpu_h[15] * x + box.cpu_h[16] * y + box.cpu_h[17] * z;
    if (!isfinite(sx) || !isfinite(sy) || !isfinite(sz)) {
      invalid_position("Non-finite fractional position.");
      return;
    }
    if (box.pbc_x == 1) sx = wrap_fractional(sx, g_position_image ? g_position_image + n : nullptr);
    if (box.pbc_y == 1) sy = wrap_fractional(sy, g_position_image ? g_position_image + n + N : nullptr);
    if (box.pbc_z == 1) sz = wrap_fractional(sz, g_position_image ? g_position_image + n + N * 2 : nullptr);
    g_x[n] = box.cpu_h[0] * sx + box.cpu_h[1] * sy + box.cpu_h[2] * sz;
    g_y[n] = box.cpu_h[3] * sx + box.cpu_h[4] * sy + box.cpu_h[5] * sz;
    g_z[n] = box.cpu_h[6] * sx + box.cpu_h[7] * sy + box.cpu_h[8] * sz;
  }
}

static __global__ void gpu_apply_pbc(
  int N, Box box, double* g_x, double* g_y, double* g_z, int* g_position_image)
{
  apply_pbc_atom(blockIdx.x * blockDim.x + threadIdx.x, N, box, g_x, g_y, g_z, g_position_image);
}

#ifdef GPUMD_WPE_ENABLED
static __global__ void gpu_apply_nvt_batch_pbc(int n, int total, const Box* boxes, double* position)
{
  const int lane = blockIdx.y;
  const int offset = lane * n;
  apply_pbc_atom(blockIdx.x * blockDim.x + threadIdx.x, n, boxes[lane],
    position + offset, position + total + offset, position + 2 * total + offset, nullptr);
}
#endif

static __global__ void gpu_average_properties(
  int N, double* g_potential, double* g_force, double* g_virial, double denominator)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < N) {
    g_potential[n1] /= denominator;
    g_force[n1 + 0 * N] /= denominator;
    g_force[n1 + 1 * N] /= denominator;
    g_force[n1 + 2 * N] /= denominator;
    g_virial[n1 + 0 * N] /= denominator;
    g_virial[n1 + 1 * N] /= denominator;
    g_virial[n1 + 2 * N] /= denominator;
    g_virial[n1 + 3 * N] /= denominator;
    g_virial[n1 + 4 * N] /= denominator;
    g_virial[n1 + 5 * N] /= denominator;
    g_virial[n1 + 6 * N] /= denominator;
    g_virial[n1 + 7 * N] /= denominator;
    g_virial[n1 + 8 * N] /= denominator;
  }
}

void Force::set_multiple_potentials_mode(std::string mode) { multiple_potentials_mode_ = mode; }

void Force::set_temperature_range(
  const double temperature1, const double temperature2, const int number_of_steps)
{
  temperature = temperature1;
  delta_T = (temperature2 - temperature1) / number_of_steps;
}

void Force::advance_temperature() { temperature += delta_T; }

int Force::get_number_of_potentials() const { return potentials.size(); }

Potential& Force::get_potential(const int index) { return *potentials[index]; }

void Force::prepare_compute(
  const int number_of_atoms,
  Box& box,
  GPU_Vector<double>& position_per_atom,
  GPU_Vector<double>& potential_per_atom,
  GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& virial_per_atom,
  int* position_image)
{
  box.set_is_orthogonal();

  if (!is_fcp) {
#ifdef GPUMD_WPE_ENABLED
    if (!nvt_batch_boxes_.empty()) {
      const int n = number_of_atoms / box.batch_count;
      gpu_apply_nvt_batch_pbc<<<dim3((n - 1) / 128 + 1, box.batch_count), 128>>>(
        n, number_of_atoms, nvt_batch_boxes_gpu_.data(), position_per_atom.data());
    } else
#endif
    gpu_apply_pbc<<<(number_of_atoms - 1) / 128 + 1, 128>>>(
      number_of_atoms,
      box,
      position_per_atom.data(),
      position_per_atom.data() + number_of_atoms,
      position_per_atom.data() + number_of_atoms * 2,
      position_image);
  }

#ifdef GPUMD_WPE_ENABLED
  if (!(box.batch_mode && box.batch_count > 1))
#endif
  initialize_properties<<<(number_of_atoms - 1) / 128 + 1, 128>>>(
    number_of_atoms,
    force_per_atom.data(),
    force_per_atom.data() + number_of_atoms,
    force_per_atom.data() + number_of_atoms * 2,
    potential_per_atom.data(),
    virial_per_atom.data());
  GPU_CHECK_KERNEL
}

void Force::compute_single_potential(
  Potential& potential,
  Box& box,
  GPU_Vector<double>& position_per_atom,
  GPU_Vector<int>& type,
  const std::vector<Group>& group,
  GPU_Vector<double>& potential_per_atom,
  GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& virial_per_atom)
{
  if (3 == potential.nep_model_type) {
    potential.compute(
      temperature,
      box,
      type,
      position_per_atom,
      potential_per_atom,
      force_per_atom,
      virial_per_atom);
  } else if (1 == potential.ilp_flag) {
    potential.compute_ilp(
      box, type, position_per_atom, potential_per_atom, force_per_atom, virial_per_atom, group);
  } else {
    potential.compute(
      box, type, position_per_atom, potential_per_atom, force_per_atom, virial_per_atom);
  }
}

void Force::compute_one_potential(
  const int potential_index,
  Box& box,
  GPU_Vector<double>& position_per_atom,
  GPU_Vector<int>& type,
  const std::vector<Group>& group,
  GPU_Vector<double>& potential_per_atom,
  GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& virial_per_atom)
{
  const int number_of_atoms = type.size();
  initialize_properties<<<(number_of_atoms - 1) / 128 + 1, 128>>>(
    number_of_atoms,
    force_per_atom.data(),
    force_per_atom.data() + number_of_atoms,
    force_per_atom.data() + number_of_atoms * 2,
    potential_per_atom.data(),
    virial_per_atom.data());
  GPU_CHECK_KERNEL
  compute_single_potential(
    *potentials[potential_index],
    box,
    position_per_atom,
    type,
    group,
    potential_per_atom,
    force_per_atom,
    virial_per_atom);
}

#ifdef GPUMD_WPE_ENABLED
static __global__ void wpe_batch_pack(
  int n, int total, int real_lanes, const double* position, const WpeBatchPointers* lanes)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    int j = (blockIdx.y < real_lanes ? blockIdx.y : real_lanes - 1) * n + i;
    WpeBatchPointers lane = lanes[blockIdx.y];
    lane.potential[i] = 0;
    for (int k = 0; k < 3; ++k) {
      lane.position[k * n + i] = position[k * total + j];
      lane.force[k * n + i] = 0;
    }
    for (int k = 0; k < 9; ++k) lane.virial[k * n + i] = 0;
  }
}

static __global__ void wpe_batch_unpack(
  int n, int total, const WpeBatchPointers* lanes, bool sample_virial,
  double* out_pe, double* out_force, double* out_virial)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    int j = blockIdx.y * n + i;
    WpeBatchPointers lane = lanes[blockIdx.y];
    out_pe[j] = lane.potential[i];
    for (int k = 0; k < 3; ++k) out_force[k * total + j] = lane.force[k * n + i];
    if (sample_virial)
      for (int k = 0; k < 9; ++k) out_virial[k * total + j] = lane.virial[k * n + i];
  }
}

// Check the first queued force evaluation before any thermostat or Verlet update.
// WPE owns the queue and its periodic neighbor and reciprocal-space caches.
void Force::check_nvt_batch_start(const int real_lanes, const int n)
{
  auto compare = [n](const char* quantity, int lane, GPU_Vector<double>& batched,
                     GPU_Vector<double>& single) {
    std::vector<double> actual(batched.size()), expected(single.size());
    batched.copy_to_host(actual.data());
    single.copy_to_host(expected.data());
    for (size_t i = 0; i < actual.size(); ++i) {
      const double tolerance = 1e-3 + 1e-4 * std::abs(expected[i]);
      if (!std::isfinite(actual[i]) || !std::isfinite(expected[i]) ||
          std::abs(actual[i] - expected[i]) > tolerance) {
        fprintf(stderr, "nvt_batch lane %d, atom %zu, %s component %zu: queued %.10g, single %.10g\n",
          lane + 1, i % n + 1, quantity, i / n, actual[i], expected[i]);
        PRINT_INPUT_ERROR("WPE queued and single-cell evaluations disagree at the initial geometry.");
      }
    }
  };
  for (int b = 0; b < real_lanes; ++b) {
    auto& lane = *wpe_batch_lanes_[b];
    GPU_Vector<double> pe(n, 0.0), force(3 * n, 0.0), virial(9 * n, 0.0);
    WpePotential single(nvt_model_file_.c_str(), n);
    single.activate_wpe_stage(nvt_reference_stage_);
    CHECK(gpuDeviceSynchronize());
    single.compute(lane.box, nvt_shared_type_ ? wpe_batch_type_ : lane.type, lane.position, pe, force, virial);
    CHECK(gpuDeviceSynchronize());
    compare("force", b, lane.force, force);
    compare("potential", b, lane.potential, pe);
    compare("virial", b, lane.virial, virial);
  }
  printf("nvt_batch: initial WPE force, potential and atomic virial checked for %d trajectories.\n", real_lanes);
}

void Force::compute_wpe_batch(
  Box& box, GPU_Vector<double>& position, GPU_Vector<int>& type,
  GPU_Vector<double>& pe, GPU_Vector<double>& force, GPU_Vector<double>& virial)
{
  const int total = type.size(), n = total / box.batch_count;
  if (box.batch_count == 1) {
    Box& lane_box = nvt_batch_boxes_.empty() ? box : nvt_batch_boxes_[0];
    potentials[0]->compute(lane_box, type, position, pe, force, virial);
    return;
  }
  const bool first_evaluation = wpe_batch_lanes_.empty();
  if (first_evaluation) {
    std::vector<WpeBatchPointers> pointers;
    wpe_batch_type_.resize(n);
    wpe_batch_type_.copy_from_device(type.data(), n);
    for (int b = 0; b < wpe_batch_request_count_; ++b) {
      std::unique_ptr<WpeBatchLane> lane(new WpeBatchLane);
      lane->position.resize(3 * n);
      lane->potential.resize(n);
      lane->force.resize(3 * n);
      lane->virial.resize(9 * n);
      if (!nvt_batch_boxes_.empty()) {
        const int source = b < box.batch_count ? b : box.batch_count - 1;
        if (!nvt_shared_type_) {
          lane->type.resize(n);
          lane->type.copy_from_device(type.data() + source * n, n);
        }
        lane->box = nvt_batch_boxes_[source];
      }
      pointers.push_back({lane->position.data(), lane->potential.data(),
                          lane->force.data(), lane->virial.data()});
      wpe_batch_lanes_.push_back(std::move(lane));
    }
    wpe_batch_pointers_.resize(wpe_batch_request_count_);
    wpe_batch_pointers_.copy_from_host(pointers.data());
  }
  wpe_batch_pack<<<dim3((n + 127) / 128, wpe_batch_request_count_), 128>>>(
    n, total, box.batch_count, position.data(), wpe_batch_pointers_.data());
  GPU_CHECK_KERNEL
  // The WPE ABI does not expose its streams; synchronize only at batch boundaries.
  CHECK(gpuDeviceSynchronize());
  for (int b = 0; b < wpe_batch_request_count_; ++b) {
    auto& lane = *wpe_batch_lanes_[b];
    if (nvt_batch_boxes_.empty())
      potentials[0]->compute(box, wpe_batch_type_, lane.position, lane.potential, lane.force, lane.virial);
    else
      potentials[0]->compute(lane.box, nvt_shared_type_ ? wpe_batch_type_ : lane.type, lane.position, lane.potential, lane.force, lane.virial);
  }
  CHECK(gpuDeviceSynchronize());
  if (first_evaluation && !nvt_batch_boxes_.empty())
    check_nvt_batch_start(box.batch_count, n);
  wpe_batch_unpack<<<dim3((n + 127) / 128, box.batch_count), 128>>>(
    n, total, wpe_batch_pointers_.data(), box.batch_sample_virial,
    pe.data(), force.data(), virial.data());
  GPU_CHECK_KERNEL
}
#endif

void Force::compute_potentials(
  const int number_of_atoms,
  Box& box,
  GPU_Vector<double>& position_per_atom,
  GPU_Vector<int>& type,
  const std::vector<Group>& group,
  GPU_Vector<double>& potential_per_atom,
  GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& virial_per_atom)
{
#ifdef GPUMD_WPE_ENABLED
  if (box.batch_mode) {
    compute_wpe_batch(box, position_per_atom, type, potential_per_atom, force_per_atom, virial_per_atom);
    return;
  }
#endif
  if (multiple_potentials_mode_.compare("observe") == 0) {
    // If observing, calculate using main potential only
    compute_single_potential(
      *potentials[0],
      box,
      position_per_atom,
      type,
      group,
      potential_per_atom,
      force_per_atom,
      virial_per_atom);
  } else if (multiple_potentials_mode_.compare("average") == 0) {
    // Calculate average potential, force and virial per atom.
    for (int i = 0; i < potentials.size(); i++) {
      // potential->compute automatically adds the properties
      compute_single_potential(
        *potentials[i],
        box,
        position_per_atom,
        type,
        group,
        potential_per_atom,
        force_per_atom,
        virial_per_atom);
    }
    // Compute average and copy properties back into original vectors.
    gpu_average_properties<<<(number_of_atoms - 1) / 128 + 1, 128>>>(
      number_of_atoms,
      potential_per_atom.data(),
      force_per_atom.data(),
      virial_per_atom.data(),
      (double)potentials.size());
    GPU_CHECK_KERNEL
  } else {
    PRINT_INPUT_ERROR("Invalid mode for multiple potentials.\n");
  }
}

void Force::compute(
  Box& box,
  GPU_Vector<double>& position_per_atom,
  GPU_Vector<int>& type,
  const std::vector<Group>& group,
  GPU_Vector<double>& potential_per_atom,
  GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& virial_per_atom)
{
  const int number_of_atoms = type.size();
  prepare_compute(
    number_of_atoms,
    box,
    position_per_atom,
    potential_per_atom,
    force_per_atom,
    virial_per_atom,
    nullptr);
  compute_potentials(
    number_of_atoms,
    box,
    position_per_atom,
    type,
    group,
    potential_per_atom,
    force_per_atom,
    virial_per_atom);

}

void Force::compute(
  Box& box,
  GPU_Vector<double>& position_per_atom,
  GPU_Vector<int>& type,
  const std::vector<Group>& group,
  GPU_Vector<double>& potential_per_atom,
  GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& virial_per_atom,
  GPU_Vector<double>& velocity_per_atom,
  GPU_Vector<double>& mass_per_atom,
  int* position_image)
{
  const int number_of_atoms = type.size();
  prepare_compute(
    number_of_atoms,
    box,
    position_per_atom,
    potential_per_atom,
    force_per_atom,
    virial_per_atom,
    position_image);
  compute_potentials(
    number_of_atoms,
    box,
    position_per_atom,
    type,
    group,
    potential_per_atom,
    force_per_atom,
    virial_per_atom);

}
