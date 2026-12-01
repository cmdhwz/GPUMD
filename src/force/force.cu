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
#include <algorithm>
#include <array>
#include <cstdlib>
#include <cerrno>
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
  if (nvt_batch_boxes_.size() > 1) {
    if (!nvt_shared_type_) nvt_packed_ = true;
    for (size_t b = 1; b < nvt_batch_boxes_.size(); ++b) {
      const Box& a = nvt_batch_boxes_[0];
      const Box& c = nvt_batch_boxes_[b];
      if (a.pbc_x != c.pbc_x || a.pbc_y != c.pbc_y || a.pbc_z != c.pbc_z ||
          !std::equal(a.cpu_h, a.cpu_h + 9, c.cpu_h)) nvt_packed_ = true;
    }
    if (nvt_packed_) prepare_nvt_packed(tokens[1], number_of_atoms / box.batch_count);
  }
  std::unique_ptr<Potential> wpe_potential(new WpePotential(
    tokens[1].c_str(), nvt_packed_ ? nvt_packed_atoms_ :
    (box.batch_mode ? number_of_atoms / box.batch_count : number_of_atoms)));
  if (nvt_packed_ && (!std::isfinite(wpe_potential->rc) ||
      wpe_potential->rc > nvt_packed_cutoff_ * (1.0 + 1e-6)))
    PRINT_INPUT_ERROR("WPE reports a cutoff larger than the packed nvt_batch halo supports.");
  if (box.batch_mode) batch_model_file_ = tokens[1];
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
    if (box.batch_mode) {
      batch_reference_stage_ = stage;
      batch_reference_stage_.ensemble_name = nvt_batch_boxes_.empty() ? "nve" : "nvt_lan";
      batch_reference_stage_.pimd_beads = 0;
      batch_reference_stage_.facts |= WPE_STAGE_HAS_ATOM_VIRIAL_CONSUMER;
      const bool queued = box.batch_count > 1 && !nvt_packed_;
      if (queued && box.batch_count > WPE_MAX_QUEUE_LANES)
        PRINT_INPUT_ERROR("WPE PIMD force queue capacity exceeded.");
      wpe_batch_request_count_ = queued ? box.batch_count + box.batch_count % 2 : 1;
      if (queued) stage.ensemble_name = "pimd";
      else if (nvt_batch_boxes_.empty()) stage.ensemble_name = "nve";
      stage.pimd_beads = queued ? wpe_batch_request_count_ : 0;
      stage.facts |= WPE_STAGE_HAS_ATOM_VIRIAL_CONSUMER;
      if (nvt_packed_) {
        if (stage.dftd3_enabled)
          PRINT_INPUT_ERROR("Packed WPE nvt_batch does not support DFT-D3.");
        stage.ensemble_name = "nvt_lan";
        stage.number_of_atoms = nvt_packed_atoms_;
        printf("Experimental WPE nvt_batch: packed NEP, %d trajectories, %d expanded atoms.\n",
               box.batch_count, nvt_packed_atoms_);
      } else if (!nvt_batch_boxes_.empty() && queued)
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
void Force::prepare_nvt_packed(const std::string& model_file, const int n)
{
  std::ifstream model(model_file);
  const auto header = get_tokens(model);
  if (header.empty() || (header[0] != "nep4" && header[0] != "nep4_zbl"))
    PRINT_INPUT_ERROR("Packed WPE nvt_batch (different cells or atom type order) supports only finite-cutoff nep4 or nep4_zbl, not qNEP.");
  if (header.size() < 2) PRINT_INPUT_ERROR("Invalid NEP model header.");
  const int types = get_int_from_token(header[1], __FILE__, __LINE__);
  double rc = 0;
  if (header[0] == "nep4_zbl") {
    const auto zbl = get_tokens(model);
    if ((zbl.size() != 3 && zbl.size() != 4) || zbl[0] != "zbl")
      PRINT_INPUT_ERROR("Invalid NEP ZBL line for packed nvt_batch.");
    const double inner = get_double_from_token(zbl[1], __FILE__, __LINE__);
    rc = get_double_from_token(zbl[2], __FILE__, __LINE__);
    if (!std::isfinite(inner) || !std::isfinite(rc) || inner < 0 || rc <= 0 || inner >= rc)
      PRINT_INPUT_ERROR("Packed nvt_batch does not support flexible or invalid ZBL cutoffs.");
  }
  const auto cutoff = get_tokens(model);
  if (types <= 0 || types > (INT_MAX - 3) / 2 || cutoff.empty() || cutoff[0] != "cutoff" ||
      (cutoff.size() != 5 && cutoff.size() != static_cast<size_t>(2 * types + 3)))
    PRINT_INPUT_ERROR("Invalid NEP cutoff line for packed nvt_batch.");
  const int pairs = cutoff.size() == 5 ? 1 : types;
  for (int i = 0; i < pairs * 2; ++i) {
    const double value = get_double_from_token(cutoff[1 + i], __FILE__, __LINE__);
    if (!std::isfinite(value) || value <= 0)
      PRINT_INPUT_ERROR("Invalid NEP cutoff for packed nvt_batch.");
    rc = std::max(rc, value);
  }
  if (!std::isfinite(rc) || rc <= 0 || n <= 0)
    PRINT_INPUT_ERROR("Invalid cutoff or atom count for packed nvt_batch.");
  nvt_packed_cutoff_ = rc;

  const int count = static_cast<int>(nvt_batch_boxes_.size());
  const int grid = static_cast<int>(std::ceil(std::cbrt(static_cast<double>(count))));
  std::vector<std::array<int, 3>> layers(count);
  std::vector<std::array<double, 3>> lower(count), extent(count);
  double spacing[3] = {0, 0, 0};
  long long images = 0;
  for (int b = 0; b < count; ++b) {
    const Box& cell = nvt_batch_boxes_[b];
    if (cell.pbc_x != 1 || cell.pbc_y != 1 || cell.pbc_z != 1)
      PRINT_INPUT_ERROR("Packed WPE nvt_batch requires fully periodic cells.");
    const double volume = cell.get_volume();
    long long copies = 1;
    for (int d = 0; d < 3; ++d) {
      const double height = volume / cell.get_area(d);
      const double k = std::ceil(2 * rc / height);
      if (!std::isfinite(k) || k < 1 || k > (INT_MAX - 1) / 2)
        PRINT_INPUT_ERROR("Invalid or excessively thin cell in packed nvt_batch.");
      layers[b][d] = static_cast<int>(k);
      if (copies > INT_MAX / (2 * layers[b][d] + 1))
        PRINT_INPUT_ERROR("Too many periodic images in packed nvt_batch.");
      copies *= 2 * layers[b][d] + 1;
    }
    images += copies;
    if (images > INT_MAX / 9 / n)
      PRINT_INPUT_ERROR("Packed nvt_batch atom count exceeds the supported integer range.");
    for (int d = 0; d < 3; ++d) {
      lower[b][d] = 0;
      double upper = 0;
      for (int j = 0; j < 3; ++j) {
        const double h = cell.cpu_h[3 * d + j];
        const double x = -layers[b][j] * h;
        const double y = (layers[b][j] + 1) * h;
        lower[b][d] += std::min(x, y);
        upper += std::max(x, y);
      }
      extent[b][d] = upper - lower[b][d];
      spacing[d] = std::max(spacing[d], extent[b][d] + 4 * rc);
      if (!std::isfinite(spacing[d])) PRINT_INPUT_ERROR("Invalid packed cell dimensions.");
    }
  }
  nvt_packed_atoms_ = static_cast<int>(images * n);
  size_t free_bytes = 0, total_bytes = 0;
#ifdef USE_HIP
  CHECK(hipMemGetInfo(&free_bytes, &total_bytes));
#else
  CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
#endif
  // This bounds GPUMD's buffers only; WPE also allocates its own workspace.
  if (static_cast<size_t>(nvt_packed_atoms_) > free_bytes / (16 * sizeof(double) + sizeof(int)))
    PRINT_INPUT_ERROR("Insufficient GPU memory for packed nvt_batch buffers.");
  std::fill(nvt_packed_box_.cpu_h, nvt_packed_box_.cpu_h + 18, 0.0);
  double bins = 1;
  for (int d = 0; d < 3; ++d) {
    const double length = spacing[d] * grid;
    if (!std::isfinite(length) || length <= 0)
      PRINT_INPUT_ERROR("Invalid packed nvt_batch box dimensions.");
    nvt_packed_box_.cpu_h[d * 3 + d] = length;
    bins *= std::max(1.0, std::ceil(length / rc));
  }
  if (!std::isfinite(bins) || bins > INT_MAX || bins > free_bytes / (4 * sizeof(int)))
    PRINT_INPUT_ERROR("Packed nvt_batch box requires too many spatial bins.");
  nvt_packed_box_.get_inverse();
  nvt_packed_box_.set_is_orthogonal();
  nvt_centers_host_.resize(count);
  for (int b = 0; b < count; ++b) {
    const Box& cell = nvt_batch_boxes_[b];
    const int slot[3] = {b % grid, (b / grid) % grid, b / (grid * grid)};
    for (int x = -layers[b][0]; x <= layers[b][0]; ++x)
      for (int y = -layers[b][1]; y <= layers[b][1]; ++y)
        for (int z = -layers[b][2]; z <= layers[b][2]; ++z) {
          WpePackedImage image{};
          image.lane = b;
          for (int d = 0; d < 3; ++d)
            image.shift[d] = slot[d] * spacing[d] + 2 * rc - lower[b][d] +
              cell.cpu_h[3 * d] * x + cell.cpu_h[3 * d + 1] * y + cell.cpu_h[3 * d + 2] * z;
          if (x == 0 && y == 0 && z == 0)
            nvt_centers_host_[b] = static_cast<int>(nvt_images_host_.size()) * n;
          nvt_images_host_.push_back(image);
        }
  }
}

static __global__ void wpe_pack_images(
  int n, int total, int expanded, const WpePackedImage* images,
  const double* position, const int* type, double* packed_position, int* packed_type,
  double* pe, double* force, double* virial)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= expanded) return;
  const WpePackedImage image = images[i / n];
  const int source = image.lane * n + i % n;
  packed_type[i] = type[source];
  pe[i] = 0;
  for (int d = 0; d < 3; ++d) {
    packed_position[d * expanded + i] = position[d * total + source] + image.shift[d];
    force[d * expanded + i] = 0;
  }
  for (int d = 0; d < 9; ++d) virial[d * expanded + i] = 0;
}

static __global__ void wpe_unpack_images(
  int n, int expanded, const int* centers, const WpeBatchPointers* lanes,
  const double* pe, const double* force, const double* virial)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int j = centers[blockIdx.y] + i;
  const WpeBatchPointers lane = lanes[blockIdx.y];
  lane.potential[i] = pe[j];
  for (int d = 0; d < 3; ++d) lane.force[d * n + i] = force[d * expanded + j];
  for (int d = 0; d < 9; ++d) lane.virial[d * n + i] = virial[d * expanded + j];
}

static __global__ void wpe_gather_images(
  int n, int total, int expanded, const int* centers, bool sample_virial,
  const double* packed_pe, const double* packed_force, const double* packed_virial,
  double* pe, double* force, double* virial)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int source = centers[blockIdx.y] + i;
  const int target = blockIdx.y * n + i;
  pe[target] = packed_pe[source];
  for (int d = 0; d < 3; ++d) force[d * total + target] = packed_force[d * expanded + source];
  if (sample_virial)
    for (int d = 0; d < 9; ++d) virial[d * total + target] = packed_virial[d * expanded + source];
}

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

// Compare each real trajectory against a fresh ordinary WPE context.
void Force::check_wpe_batch(WpeBatchBuffers& buffers, const int real_lanes, const int n)
{
  struct Error {
    double absolute = 0.0, relative = 0.0, actual = 0.0, expected = 0.0;
    size_t index = 0;
    int lane = 0;
    bool failed = false;
  };
  Error errors[3];
  auto compare = [](Error& error, int lane, GPU_Vector<double>& batched, GPU_Vector<double>& single) {
    std::vector<double> actual(batched.size()), expected(single.size());
    batched.copy_to_host(actual.data());
    single.copy_to_host(expected.data());
    for (size_t i = 0; i < actual.size(); ++i) {
      const bool finite = std::isfinite(actual[i]) && std::isfinite(expected[i]);
      if ((!finite || std::abs(actual[i] - expected[i]) > 1e-3 + 1e-4 * std::abs(expected[i])) &&
          !error.failed) {
        error.failed = true;
        error.lane = lane;
        error.index = i;
        error.actual = actual[i];
        error.expected = expected[i];
      }
      if (!finite) {
        error.absolute = error.relative = INFINITY;
        continue;
      }
      const double difference = std::abs(actual[i] - expected[i]);
      error.absolute = std::max(error.absolute, difference);
      error.relative = std::max(error.relative, difference / std::max(std::abs(expected[i]), 1e-3));
    }
  };
  for (int b = 0; b < real_lanes; ++b) {
    auto& lane = *buffers.lanes[b];
    GPU_Vector<double> pe(n, 0.0), force(3 * n, 0.0), virial(9 * n, 0.0);
    WpePotential single(batch_model_file_.c_str(), n);
    single.activate_wpe_stage(batch_reference_stage_);
    CHECK(gpuDeviceSynchronize());
    single.compute(lane.box, (nvt_batch_boxes_.empty() || nvt_shared_type_) ? buffers.shared_type : lane.type, lane.position, pe, force, virial);
    CHECK(gpuDeviceSynchronize());
    compare(errors[0], b, lane.force, force);
    compare(errors[1], b, lane.potential, pe);
    compare(errors[2], b, lane.virial, virial);
  }
  printf("%s WPE comparison at force evaluation %llu (%d trajectories; relative denominator max(|single|, 1e-3)):\n",
    nvt_batch_boxes_.empty() ? "nve_batch" : "nvt_batch", wpe_batch_evaluations_, real_lanes);
  const char* names[] = {"force", "potential", "atomic virial"};
  for (int i = 0; i < 3; ++i)
    printf("  %s: max absolute %.6g, max relative %.6g%s\n", names[i],
      errors[i].absolute, errors[i].relative, errors[i].failed ? " (FAIL)" : "");
  if (errors[0].failed || errors[1].failed || errors[2].failed) {
    fflush(stdout);
    for (int i = 0; i < 3; ++i)
      if (errors[i].failed)
        fprintf(stderr, "batch lane %d, atom %zu, %s component %zu: batched %.10g, single %.10g\n",
          errors[i].lane + 1, errors[i].index % n + 1, names[i], errors[i].index / n,
          errors[i].actual, errors[i].expected);
    fflush(stderr);
    PRINT_INPUT_ERROR("WPE batch and single-cell evaluations disagree.");
  }
  if (wpe_batch_evaluations_ == 1)
    printf("%s: initial WPE force, potential and atomic virial checked for %d trajectories.\n",
      nvt_batch_boxes_.empty() ? "nve_batch" : "nvt_batch", real_lanes);
}

void Force::compute_wpe_batch(
  Box& box, GPU_Vector<double>& position, GPU_Vector<int>& type,
  GPU_Vector<double>& pe, GPU_Vector<double>& force, GPU_Vector<double>& virial)
{
  const int total = type.size(), n = total / box.batch_count;
  if (box.batch_count == 1 && (!nvt_batch_boxes_.empty() || !wpe_queue_buffers_.lanes.empty())) {
    Box& lane_box = nvt_batch_boxes_.empty() ? box : nvt_batch_boxes_[0];
    potentials[0]->compute(lane_box, type, position, pe, force, virial);
    return;
  }
  if (wpe_batch_evaluations_ == 0) {
    const char* interval = std::getenv("GPUMD_WPE_BATCH_CHECK_INTERVAL");
    if (interval) {
      char* end = nullptr;
      errno = 0;
      const unsigned long long value = std::strtoull(interval, &end, 10);
      if (*interval < '0' || *interval > '9' || *end != '\0' || errno == ERANGE || value == 0)
        PRINT_INPUT_ERROR("GPUMD_WPE_BATCH_CHECK_INTERVAL must be a positive integer.");
      wpe_batch_check_interval_ = value;
    }
  }
  ++wpe_batch_evaluations_;
  const bool compare_batch = wpe_batch_evaluations_ == 1 || wpe_batch_evaluations_ == 2 ||
    wpe_batch_evaluations_ == 11 || wpe_batch_evaluations_ == 101 ||
    wpe_batch_evaluations_ % wpe_batch_check_interval_ == 0;
  // Packed forces need temporary lane buffers only for single-cell comparisons.
  WpeBatchBuffers reference_buffers;
  auto& buffers = nvt_packed_ ? reference_buffers : wpe_queue_buffers_;
  const bool first_evaluation = nvt_packed_ ? nvt_centers_.size() == 0 : buffers.lanes.empty();
  if (first_evaluation || (nvt_packed_ && compare_batch)) {
    std::vector<WpeBatchPointers> pointers;
    buffers.shared_type.resize(n);
    buffers.shared_type.copy_from_device(type.data(), n);
    const int lane_count = nvt_packed_ ? box.batch_count : wpe_batch_request_count_;
    for (int b = 0; b < lane_count; ++b) {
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
      } else {
        lane->box = box;
        lane->box.batch_mode = false;
        lane->box.batch_count = 1;
      }
      pointers.push_back({lane->position.data(), lane->potential.data(),
                          lane->force.data(), lane->virial.data()});
      buffers.lanes.push_back(std::move(lane));
    }
    buffers.pointers.resize(lane_count);
    buffers.pointers.copy_from_host(pointers.data());
    if (nvt_packed_ && first_evaluation) {
      nvt_images_.resize(nvt_images_host_.size());
      nvt_images_.copy_from_host(nvt_images_host_.data());
      nvt_centers_.resize(nvt_centers_host_.size());
      nvt_centers_.copy_from_host(nvt_centers_host_.data());
      nvt_packed_type_.resize(nvt_packed_atoms_);
      nvt_packed_position_.resize(3 * nvt_packed_atoms_);
      nvt_packed_pe_.resize(nvt_packed_atoms_);
      nvt_packed_force_.resize(3 * nvt_packed_atoms_);
      nvt_packed_virial_.resize(9 * nvt_packed_atoms_);
    }
  }
  const int lane_count = nvt_packed_ ? box.batch_count : wpe_batch_request_count_;
  if (!nvt_packed_ || compare_batch)
    wpe_batch_pack<<<dim3((n + 127) / 128, lane_count), 128>>>(
      n, total, box.batch_count, position.data(), buffers.pointers.data());
  if (nvt_packed_)
    wpe_pack_images<<<(nvt_packed_atoms_ + 127) / 128, 128>>>(
      n, total, nvt_packed_atoms_, nvt_images_.data(), position.data(), type.data(),
      nvt_packed_position_.data(), nvt_packed_type_.data(), nvt_packed_pe_.data(),
      nvt_packed_force_.data(), nvt_packed_virial_.data());
  GPU_CHECK_KERNEL
  // The WPE ABI does not expose its streams; synchronize only at batch boundaries.
  CHECK(gpuDeviceSynchronize());
  if (nvt_packed_) {
    potentials[0]->compute(nvt_packed_box_, nvt_packed_type_, nvt_packed_position_,
      nvt_packed_pe_, nvt_packed_force_, nvt_packed_virial_);
  } else {
    for (int b = 0; b < wpe_batch_request_count_; ++b) {
      auto& lane = *buffers.lanes[b];
      if (nvt_batch_boxes_.empty())
        potentials[0]->compute(box, buffers.shared_type, lane.position, lane.potential, lane.force, lane.virial);
      else
        potentials[0]->compute(lane.box, nvt_shared_type_ ? buffers.shared_type : lane.type, lane.position, lane.potential, lane.force, lane.virial);
    }
  }
  CHECK(gpuDeviceSynchronize());
  if (nvt_packed_ && compare_batch) {
    wpe_unpack_images<<<dim3((n + 127) / 128, box.batch_count), 128>>>(
      n, nvt_packed_atoms_, nvt_centers_.data(), buffers.pointers.data(),
      nvt_packed_pe_.data(), nvt_packed_force_.data(), nvt_packed_virial_.data());
    GPU_CHECK_KERNEL
    CHECK(gpuDeviceSynchronize());
  }
  if (compare_batch)
    check_wpe_batch(buffers, box.batch_count, n);
  if (nvt_packed_)
    wpe_gather_images<<<dim3((n + 127) / 128, box.batch_count), 128>>>(
      n, total, nvt_packed_atoms_, nvt_centers_.data(), box.batch_sample_virial,
      nvt_packed_pe_.data(), nvt_packed_force_.data(), nvt_packed_virial_.data(),
      pe.data(), force.data(), virial.data());
  else
    wpe_batch_unpack<<<dim3((n + 127) / 128, box.batch_count), 128>>>(
      n, total, buffers.pointers.data(), box.batch_sample_virial,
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
