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
The neuroevolution potential (InterfaceNEP)
Ref: Zheyong Fan et al., Neuroevolution machine learning potentials:
Combining high accuracy and low cost in atomistic simulations and application to
heat transport, Phys. Rev. B. 104, 104309 (2021).
------------------------------------------------------------------------------*/

#include "neighbor.cuh"
#include "interface_nep_charge.cuh"
#include "interface_nep_charge_small_box.cuh"
#include "utilities/common.cuh"
#include "utilities/compact_nep.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/nep_parameters.cuh"
#include "utilities/nep_utilities.cuh"
#include "utilities/read_file.cuh"
#include "utilities/run_input.cuh"
#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdlib>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <limits>
#include <type_traits>

const std::string ELEMENTS[NUM_ELEMENTS] = {
  "H",  "He", "Li", "Be", "B",  "C",  "N",  "O",  "F",  "Ne", "Na", "Mg", "Al", "Si", "P",  "S",
  "Cl", "Ar", "K",  "Ca", "Sc", "Ti", "V",  "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge",
  "As", "Se", "Br", "Kr", "Rb", "Sr", "Y",  "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
  "In", "Sn", "Sb", "Te", "I",  "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd",
  "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W",  "Re", "Os", "Ir", "Pt", "Au", "Hg",
  "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U",  "Np", "Pu"};

void InterfaceNEP_Charge::check_ewald_pppm(const RunInput& run_input)
{
  // With alpha = pi / rc_radial, the default spacing keeps alpha * spacing at or below pi / 6.
  pppm_spacing = std::fmin(1.0, paramb.rc_radial / 6.0);
  for (const auto& line : run_input.lines()) {
    const std::vector<std::string>& tokens = line.tokens;
    if (!tokens.empty() && tokens[0] == "kspace") {
      if (tokens.size() < 2 || tokens.size() > 3) {
        PRINT_INPUT_ERROR("kspace requires ewald or pppm [spacing].");
      }
      if (tokens[1] == "ewald") {
        if (tokens.size() != 2) {
          PRINT_INPUT_ERROR("kspace ewald does not accept spacing.");
        }
        use_pppm = false;
      } else if (tokens[1] == "pppm") {
        use_pppm = true;
        if (tokens.size() == 3 &&
            (!is_valid_real(tokens[2], &pppm_spacing) ||
             !(pppm_spacing >= 0.2 && pppm_spacing <= 2.0))) {
          PRINT_INPUT_ERROR("PPPM spacing must be a finite number between 0.2 and 2.0 A.");
        }
      } else {
        std::cout << "kspace method can only be ewald or pppm\n";
        exit(1);
      }
    }
  }
}

void InterfaceNEP_Charge::check_need_bec(const RunInput& run_input)
{
  need_bec = false;
  for (const auto& line : run_input.lines()) {
    const std::vector<std::string>& tokens = line.tokens;
    if (!tokens.empty()) {
      if (tokens[0] == "compute_dpdt") {
        need_bec = true;
        break;
      }

      if (tokens[0] == "dump_xyz" || tokens[0] == "dump_netcdf") {
        for (int n = 3; n < tokens.size(); ++n) {
          if (tokens[n] == "bec") {
            need_bec = true;
            break;
          }
        }
        if (need_bec) {
          break;
        }
      }

      if (tokens[0] == "add_efield") {
        if (
          tokens.size() == 4 || tokens.size() == 6 ||
          ((tokens.size() == 5 || tokens.size() == 7) && tokens.back() == "bec")) {
          need_bec = true;
          break;
        }
      }
    }
  }
}

static bool check_need_peratom_virial(const RunInput& run_input)
{
  for (const auto& line : run_input.lines()) {
    const std::vector<std::string>& tokens = line.tokens;
    if (tokens.empty()) {
      continue;
    }
    if (
      tokens[0] == "compute_hac" || tokens[0] == "compute_hnemd" ||
      tokens[0] == "compute_hnemdec" || tokens[0] == "compute_shc" ||
      tokens[0] == "compute_gkma" || tokens[0] == "compute_hnema" ||
      tokens[0] == "dump_shock_nemd") {
      return true;
    }
    if (tokens[0] == "compute") {
      for (const auto& token : tokens) {
        if (token == "virial" || token == "jp") {
          return true;
        }
      }
    }
    if (tokens[0] == "dump_xyz" || tokens[0] == "dump_netcdf") {
      for (const auto& token : tokens) {
        if (token == "virial") {
          return true;
        }
      }
    }
  }
  return false;
}

void InterfaceNEP_Charge::initialize_dftd3(const RunInput& run_input)
{
  has_dftd3 = false;
  for (const auto& line : run_input.lines()) {
    const std::vector<std::string>& tokens = line.tokens;
    if (!tokens.empty() && tokens[0] == "dftd3") {
      has_dftd3 = true;
      if (tokens.size() != 4) {
        std::cout << "dftd3 must have 3 parameters\n";
        exit(1);
      }
      std::string xc_functional = tokens[1];
      float rc_potential = get_double_from_token(tokens[2], __FILE__, __LINE__);
      float rc_coordination_number = get_double_from_token(tokens[3], __FILE__, __LINE__);
      dftd3.initialize(
        xc_functional,
        rc_potential,
        rc_coordination_number,
        get_first_potential_filename(run_input));
      break;
    }
  }
}

bool InterfaceNEP_Charge::requested_smoothing()
{
  const char* value = std::getenv("GPUMD_QNEP_SMOOTH");
  if (!value || std::strcmp(value, "0") == 0) return false;
  if (std::strcmp(value, "1") == 0) return true;
  PRINT_INPUT_ERROR("GPUMD_QNEP_SMOOTH must be 0 or 1.");
  return false;
}
int InterfaceNEP_Charge::requested_devices()
{
  const char* value = std::getenv("GPUMD_QNEP_GPUS");
  if (!value) return 1;
  char* end = nullptr;
  errno = 0;
  const long count = std::strtol(value, &end, 10);
  if (errno || end == value || *end || count < 1 || count > INT_MAX)
    PRINT_INPUT_ERROR("GPUMD_QNEP_GPUS must be a positive integer.\n");
  return static_cast<int>(count);
}

InterfaceNEP_Charge::InterfaceNEP_Charge(
  const char* file_potential, const int num_atoms, const RunInput& run_input)
{
  domain_devices_ = requested_devices();
  if (domain_devices_ > 1) {
#ifdef USE_HIP
    PRINT_INPUT_ERROR("Distributed qNEP currently requires CUDA.\n");
#endif
    int available = 0;
    CHECK(gpuGetDeviceCount(&available));
    if (available < 1)
      PRINT_INPUT_ERROR("Distributed qNEP requires a visible GPU.\n");
#ifndef GPUMD_TEST_DOMAINS
    if (domain_devices_ > available)
      PRINT_INPUT_ERROR("GPUMD_QNEP_GPUS exceeds the visible GPU count.\n");
#endif
    if (domain_devices_ > num_atoms)
      PRINT_INPUT_ERROR("GPUMD_QNEP_GPUS exceeds the atom count.\n");
    printf("Distributed qNEP: %d spatial domains, global charge projection on GPU 0.\n", domain_devices_);
  }
  std::ifstream input(file_potential);
  if (!input.is_open()) {
    std::cout << "Failed to open " << file_potential << std::endl;
    exit(1);
  }

  std::vector<std::string> tokens = get_tokens(input);
  if (tokens.size() < 3) {
    std::cout << "The first line of nep.txt should have at least 3 items." << std::endl;
    exit(1);
  }
  if (tokens[0] == "nep4_charge1") {
    zbl.enabled = false;
    paramb.charge_mode = 1;
  } else if (tokens[0] == "nep4_zbl_charge1") {
    zbl.enabled = true;
    paramb.charge_mode = 1;
  } else if (tokens[0] == "nep4_charge2") {
    zbl.enabled = false;
    paramb.charge_mode = 2;
  } else if (tokens[0] == "nep4_zbl_charge2") {
    zbl.enabled = true;
    paramb.charge_mode = 2;
  } else {
    std::cout << tokens[0]
              << " is an unsupported NEP model. We only support NEP4 charge models now."
              << std::endl;
    exit(1);
  }
  paramb.num_types = get_int_from_token(tokens[1], __FILE__, __LINE__);
  if (tokens.size() != 2 + paramb.num_types) {
    std::cout << "The first line of nep.txt should have " << paramb.num_types << " atom symbols."
              << std::endl;
    exit(1);
  }

  if (paramb.num_types == 1) {
    printf("Use the NEP4-Charge%d potential with %d atom type.\n", 
      paramb.charge_mode, paramb.num_types);
  } else {
    printf("Use the NEP4-Charge%d potential with %d atom types.\n", 
      paramb.charge_mode, paramb.num_types);
  }

  for (int n = 0; n < paramb.num_types; ++n) {
    int atomic_number = 0;
    for (int m = 0; m < NUM_ELEMENTS; ++m) {
      if (tokens[2 + n] == ELEMENTS[m]) {
        atomic_number = m + 1;
        break;
      }
    }
    zbl.atomic_numbers[n] = atomic_number;
    printf("    type %d (%s with Z = %d).\n", n, tokens[2 + n].c_str(), zbl.atomic_numbers[n]);
  }

  // zbl
  if (zbl.enabled) {
    tokens = get_tokens(input);
    if (tokens.size() != 3 && tokens.size() != 4) {
      std::cout << "This line should be zbl rc_inner rc_outer [zbl_factor]." << std::endl;
      exit(1);
    }
    zbl.rc_inner = get_double_from_token(tokens[1], __FILE__, __LINE__);
    zbl.rc_outer = get_double_from_token(tokens[2], __FILE__, __LINE__);
    if (zbl.rc_inner == 0 && zbl.rc_outer == 0) {
      zbl.flexible = true;
      printf("    has the flexible ZBL potential\n");
    } else {
      if (tokens.size() == 4) {
        paramb.typewise_cutoff_zbl_factor = get_double_from_token(tokens[3], __FILE__, __LINE__);
        paramb.use_typewise_cutoff_zbl = true;
        printf("    has the universal ZBL with typewise cutoff with a factor of %g.\n",
          paramb.typewise_cutoff_zbl_factor);
      } else {
        printf(
          "    has the universal ZBL with inner cutoff %g A and outer cutoff %g A.\n",
          zbl.rc_inner,
          zbl.rc_outer);
      }
    }
  }

  // cutoff
  tokens = get_tokens(input);
  if (tokens.size() != 5) {
    std::cout << "This line should be cutoff rc_radial rc_angular MN_radial MN_angular.\n";
    exit(1);
  }
  paramb.rc_radial = get_double_from_token(tokens[1], __FILE__, __LINE__);
  paramb.rc_angular = get_double_from_token(tokens[2], __FILE__, __LINE__);
  printf("    radial cutoff = %g A.\n", paramb.rc_radial);
  printf("    angular cutoff = %g A.\n", paramb.rc_angular);

  int MN_radial = get_int_from_token(tokens[3], __FILE__, __LINE__);
  int MN_angular = get_int_from_token(tokens[4], __FILE__, __LINE__);
  printf("    MN_radial = %d.\n", MN_radial);
  if (MN_radial > 819) {
    std::cout << "The maximum number of neighbors exceeds 819. Please reduce this value."
              << std::endl;
    exit(1);
  }
  paramb.MN_radial = int(ceil(MN_radial * 1.25));
  paramb.MN_angular = int(ceil(MN_angular * 1.25));
  printf("    enlarged MN_radial = %d.\n", paramb.MN_radial);
  printf("    enlarged MN_angular = %d.\n", paramb.MN_angular);

  // n_max 10 8
  tokens = get_tokens(input);
  if (tokens.size() != 3) {
    std::cout << "This line should be n_max n_max_radial n_max_angular." << std::endl;
    exit(1);
  }
  paramb.n_max_radial = get_int_from_token(tokens[1], __FILE__, __LINE__);
  paramb.n_max_angular = get_int_from_token(tokens[2], __FILE__, __LINE__);
  printf("    n_max_radial = %d.\n", paramb.n_max_radial);
  printf("    n_max_angular = %d.\n", paramb.n_max_angular);

  // basis_size 10 8
  tokens = get_tokens(input);
  if (tokens.size() != 3) {
    std::cout << "This line should be basis_size basis_size_radial basis_size_angular."
              << std::endl;
    exit(1);
  }
  paramb.basis_size_radial = get_int_from_token(tokens[1], __FILE__, __LINE__);
  paramb.basis_size_angular = get_int_from_token(tokens[2], __FILE__, __LINE__);
  printf("    basis_size_radial = %d.\n", paramb.basis_size_radial);
  printf("    basis_size_angular = %d.\n", paramb.basis_size_angular);

  // l_max
  tokens = get_tokens(input);
  if (tokens.size() < 4) {
    std::cout << "This line should be l_max l_max_3body has_q_222 has_q_1111 [has_q_112] [has_q_123] [has_q_233] [has_q_134]." << std::endl;
    exit(1);
  }

  paramb.L_max = get_int_from_token(tokens[1], __FILE__, __LINE__);
  printf("    l_max_3body = %d.\n", paramb.L_max);
  paramb.num_L = paramb.L_max;

  paramb.has_q_222 = get_int_from_token(tokens[2], __FILE__, __LINE__);
  paramb.has_q_1111 = get_int_from_token(tokens[3], __FILE__, __LINE__);
  if (tokens.size() >= 5) {
    paramb.has_q_112 = get_int_from_token(tokens[4], __FILE__, __LINE__);
  }
  if (tokens.size() >= 6) {
    paramb.has_q_123 = get_int_from_token(tokens[5], __FILE__, __LINE__);
  }
  if (tokens.size() >= 7) {
    paramb.has_q_233 = get_int_from_token(tokens[6], __FILE__, __LINE__);
  }
  if (tokens.size() >= 8) {
    paramb.has_q_134 = get_int_from_token(tokens[7], __FILE__, __LINE__);
  }
  printf("    has_q_222 = %d.\n", paramb.has_q_222);
  printf("    has_q_1111 = %d.\n", paramb.has_q_1111);
  printf("    has_q_112 = %d.\n", paramb.has_q_112);
  printf("    has_q_123 = %d.\n", paramb.has_q_123);
  printf("    has_q_233 = %d.\n", paramb.has_q_233);
  printf("    has_q_134 = %d.\n", paramb.has_q_134);
  if (paramb.has_q_222) {
    paramb.num_L += 1;
  }
  if (paramb.has_q_1111) {
    paramb.num_L += 1;
  }
  if (paramb.has_q_112) {
    paramb.num_L += 1;
  }
  if (paramb.has_q_123) {
    paramb.num_L += 1;
  }
  if (paramb.has_q_233) {
    paramb.num_L += 1;
  }
  if (paramb.has_q_134) {
    paramb.num_L += 1;
  }

  paramb.dim_angular = (paramb.n_max_angular + 1) * paramb.num_L;

  // ANN
  tokens = get_tokens(input);
  if (tokens.size() != 3) {
    std::cout << "This line should be ANN num_neurons 0." << std::endl;
    exit(1);
  }
  annmb.num_neurons1 = get_int_from_token(tokens[1], __FILE__, __LINE__);
  annmb.dim = (paramb.n_max_radial + 1) + paramb.dim_angular;
  printf("    ANN = %d-%d-1.\n", annmb.dim, annmb.num_neurons1);

  // calculated parameters:
  rc = paramb.rc_radial; // largest cutoff
  paramb.rcinv_radial = 1.0f / paramb.rc_radial;
  paramb.rcinv_angular = 1.0f / paramb.rc_angular;
  paramb.num_types_sq = paramb.num_types * paramb.num_types;

  annmb.num_para_ann = (annmb.dim + 3) * annmb.num_neurons1 * paramb.num_types + 2;

  printf("    number of neural network parameters = %d.\n", annmb.num_para_ann);
  int num_para_descriptor =
    paramb.num_types_sq * ((paramb.n_max_radial + 1) * (paramb.basis_size_radial + 1) +
                           (paramb.n_max_angular + 1) * (paramb.basis_size_angular + 1));
  printf("    number of descriptor parameters = %d.\n", num_para_descriptor);
  annmb.num_para = annmb.num_para_ann + num_para_descriptor;
  printf("    total number of parameters = %d.\n", annmb.num_para);

  paramb.num_c_radial =
    paramb.num_types_sq * (paramb.n_max_radial + 1) * (paramb.basis_size_radial + 1);

  // NN and descriptor parameters
  std::vector<float> parameters(annmb.num_para + annmb.dim);
  for (int n = 0; n < annmb.num_para + annmb.dim; ++n) {
    tokens = get_tokens(input);
    parameters[n] = get_double_from_token(tokens[0], __FILE__, __LINE__);
  }
  std::vector<float> descriptor_parameters = get_descriptor_parameters_type_pair(
    parameters,
    annmb.num_para_ann,
    paramb.num_types,
    paramb.n_max_radial,
    paramb.n_max_angular,
    paramb.basis_size_radial,
    paramb.basis_size_angular);
  nep_data.parameters.resize(annmb.num_para + annmb.dim);
  nep_data.parameters.copy_from_host(parameters.data());
  nep_data.descriptor_parameters_type_pair.resize(num_para_descriptor);
  nep_data.descriptor_parameters_type_pair.copy_from_host(descriptor_parameters.data());
  update_potential(nep_data.parameters.data(), annmb);
  annmb.c_type_pair = nep_data.descriptor_parameters_type_pair.data();
  annmb.q_scaler = nep_data.parameters.data() + annmb.num_para;

  // flexible zbl potential parameters
  if (zbl.flexible) {
    int num_type_zbl = (paramb.num_types * (paramb.num_types + 1)) / 2;
    for (int d = 0; d < 10 * num_type_zbl; ++d) {
      tokens = get_tokens(input);
      zbl.para[d] = get_double_from_token(tokens[0], __FILE__, __LINE__);
    }
    zbl.num_types = paramb.num_types;
  }

  // charge related parameters and data
  charge_para.alpha = float(PI) / paramb.rc_radial; // a good value
  check_ewald_pppm(run_input);
  check_need_bec(run_input);
  if (use_pppm) {
    pppm.initialize(charge_para.alpha, check_need_peratom_virial(run_input), pppm_spacing);
  } else {
    ewald.initialize(charge_para.alpha);
  }
  charge_para.two_alpha_over_sqrt_pi = 2.0f * charge_para.alpha / sqrt(float(PI));
  const bool smooth_requested = requested_smoothing();
  if (smooth_requested && paramb.charge_mode == 1) {
    charge_para.smooth_rc = paramb.rc_radial;
    charge_para.smooth_inv_width = 10.0f / paramb.rc_radial;
    printf("qNEP real-space C4 smoothing enabled from 0.9 rc to rc.\n");
  }
  nep_data.D_real.resize(num_atoms);
  nep_data.charge.resize(num_atoms);
  if (distributed()) {
    if (need_bec || run_input.contains("dftd3"))
      PRINT_INPUT_ERROR("Distributed qNEP does not support BEC or DFTD3.");
    for (const auto& line : run_input.lines()) {
      if (line.tokens.size() > 1 && line.tokens[0] == "ensemble" && line.tokens[1] == "ti_liquid")
        PRINT_INPUT_ERROR("Distributed qNEP cannot export a global neighbor table for ti_liquid.");
    }
    std::vector<int> devices(domain_devices_, 0);
#ifndef GPUMD_TEST_DOMAINS
    for (int i = 0; i < domain_devices_; ++i) devices[i] = i;
#endif
    if (use_pppm) pppm.configure_devices(devices);
    return;
  }
  nep_data.charge_derivative.resize(size_t(num_atoms) * annmb.dim);
  if (need_bec) {
    nep_data.bec.resize(size_t(num_atoms) * 9);
  }

  nep_data.f12x.resize(size_t(num_atoms) * paramb.MN_angular);
  nep_data.f12y.resize(size_t(num_atoms) * paramb.MN_angular);
  nep_data.f12z.resize(size_t(num_atoms) * paramb.MN_angular);
  nep_data.NN_radial.resize(num_atoms);
  nep_data.NL_radial.resize(size_t(num_atoms) * paramb.MN_radial);
  nep_data.NN_angular.resize(num_atoms);
  nep_data.NL_angular.resize(size_t(num_atoms) * paramb.MN_angular);
  nep_data.Fp.resize(size_t(num_atoms) * annmb.dim);
  nep_data.sum_fxyz.resize(
    size_t(num_atoms) * (paramb.n_max_angular + 1) * ((paramb.L_max + 1) * (paramb.L_max + 1) - 1));
  nep_data.cpu_NN_radial.resize(num_atoms);
  nep_data.cpu_NN_angular.resize(num_atoms);
  neighbor_manager.initialize(rc, num_atoms, paramb.MN_radial);

  initialize_dftd3(run_input);
}

InterfaceNEP_Charge::~InterfaceNEP_Charge(void)
{
  // nothing
}

void InterfaceNEP_Charge::update_potential(float* parameters, ANN& ann)
{
  const int num_outputs = 2;
  float* pointer = parameters;
  for (int t = 0; t < paramb.num_types; ++t) {
    ann.w0[t] = pointer;
    pointer += ann.num_neurons1 * ann.dim;
    ann.b0[t] = pointer;
    pointer += ann.num_neurons1;
    ann.w1[t] = pointer;
    pointer += ann.num_neurons1 * num_outputs;
  }
  ann.sqrt_epsilon_inf = pointer;
  pointer += 1;
  ann.b1 = pointer;
  pointer += 1;

  ann.c = pointer;
}

// Stop on the producing device before any consumer can use a truncated list.
static __device__ void neighbor_overflow(int atom, bool angular)
{
  printf("qNEP %s neighbor capacity exceeded for local atom %d\n", angular ? "angular" : "radial", atom);
#ifdef USE_HIP
  __builtin_trap();
#else
  asm volatile("trap;");
#endif
}

static __global__ void find_neighbor_list_large_box(
  InterfaceNEP_Charge::ParaMB paramb,
  const int N,
  const int N1,
  const int N2,
  const Box box,
  const int* g_type,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  const int* __restrict__ g_NN_global,
  const int* __restrict__ g_NL_global,
  int* g_NN_radial,
  int* g_NL_radial,
  int* g_NN_angular,
  int* g_NL_angular, const size_t radial_capacity, const size_t angular_capacity)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x + N1;
  if (n1 >= N2) {
    return;
  }

  double x1 = g_x[n1];
  double y1 = g_y[n1];
  double z1 = g_z[n1];
  int count_radial = 0;
  int count_angular = 0;

  for (int i1 = 0; i1 < g_NN_global[n1]; ++i1) {
    int n2 = g_NL_global[n1 + size_t(N) * i1];
    float x12 = g_x[n2] - x1;
    float y12 = g_y[n2] - y1;
    float z12 = g_z[n2] - z1;
    apply_mic(box, x12, y12, z12);
    float d12_square = x12 * x12 + y12 * y12 + z12 * z12;
    float rc_radial = paramb.rc_radial;
    float rc_angular = paramb.rc_angular;
    if (d12_square >= rc_radial * rc_radial) {
      continue;
    }
    if (static_cast<size_t>(count_radial) >= radial_capacity) {
      neighbor_overflow(n1, false);
      break;
    }
    g_NL_radial[size_t(count_radial++) * N + n1] = n2;
    if (d12_square < rc_angular * rc_angular) {
      if (static_cast<size_t>(count_angular) >= angular_capacity) {
        neighbor_overflow(n1, true);
        break;
      }
      g_NL_angular[size_t(count_angular++) * N + n1] = n2;
    }
  }

  g_NN_radial[n1] = count_radial;
  g_NN_angular[n1] = count_angular;
}

static __global__ void find_descriptor(
  InterfaceNEP_Charge::ParaMB paramb,
  InterfaceNEP_Charge::ANN annmb,
  const int N,
  const int N1,
  const int N2,
  const Box box,
  const int* g_NN,
  const int* g_NL,
  const int* g_NN_angular,
  const int* g_NL_angular,
  const int* __restrict__ g_type,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  double* g_pe,
  float* g_Fp,
  float* g_charge,
  float* g_charge_derivative,
  double* g_virial,
  float* g_sum_fxyz, const int* layer = nullptr)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x + N1;
  if (n1 < N2 && (!layer || layer[n1] < 2)) {
    int t1 = g_type[n1];
    double x1 = g_x[n1];
    double y1 = g_y[n1];
    double z1 = g_z[n1];
    float q[MAX_DIM] = {0.0f};

    // get radial descriptors
    for (int i1 = 0; i1 < g_NN[n1]; ++i1) {
      int n2 = g_NL[n1 + size_t(N) * i1];
      float x12 = g_x[n2] - x1;
      float y12 = g_y[n2] - y1;
      float z12 = g_z[n2] - z1;
      apply_mic(box, x12, y12, z12);
      float d12 = sqrt(x12 * x12 + y12 * y12 + z12 * z12);
      float fc12;
      int t2 = g_type[n2];
      float rc = paramb.rc_radial;
      float rcinv = 1.0f / rc;
      find_fc(rc, rcinv, d12, fc12);
      float fn12[MAX_NUM_N];

      find_fn(paramb.basis_size_radial, rcinv, d12, fc12, fn12);
      for (int n = 0; n <= paramb.n_max_radial; ++n) {
        float gn12 = 0.0f;
        for (int k = 0; k <= paramb.basis_size_radial; ++k) {
          int c_index = get_c_index(
            t1 * paramb.num_types + t2, n, k, paramb.n_max_radial, paramb.basis_size_radial);
          gn12 += fn12[k] * annmb.c_type_pair[c_index];
        }
        q[n] += gn12;
      }
    }

    // get angular descriptors
    for (int n = 0; n <= paramb.n_max_angular; ++n) {
      float s[NUM_OF_ABC] = {0.0f};
      for (int i1 = 0; i1 < g_NN_angular[n1]; ++i1) {
        int n2 = g_NL_angular[n1 + size_t(N) * i1];
        float x12 = g_x[n2] - x1;
        float y12 = g_y[n2] - y1;
        float z12 = g_z[n2] - z1;
        apply_mic(box, x12, y12, z12);
        float d12 = sqrt(x12 * x12 + y12 * y12 + z12 * z12);
        float fc12;
        int t2 = g_type[n2];
        float rc = paramb.rc_angular;
        float rcinv = 1.0f / rc;
        find_fc(rc, rcinv, d12, fc12);
        float fn12[MAX_NUM_N];
        find_fn(paramb.basis_size_angular, rcinv, d12, fc12, fn12);
        float gn12 = 0.0f;
        for (int k = 0; k <= paramb.basis_size_angular; ++k) {
          int c_index = get_c_index(
            t1 * paramb.num_types + t2,
            n,
            k,
            paramb.n_max_angular,
            paramb.basis_size_angular,
            paramb.num_c_radial);
          gn12 += fn12[k] * annmb.c_type_pair[c_index];
        }
        accumulate_s(paramb.L_max, d12, x12, y12, z12, gn12, s);
      }
      find_q(
        paramb.L_max, paramb.has_q_222, paramb.has_q_1111, paramb.has_q_112, paramb.has_q_123, paramb.has_q_233, paramb.has_q_134,
        paramb.n_max_angular + 1, n, s, q + (paramb.n_max_radial + 1));
      for (int abc = 0; abc < (paramb.L_max + 1) * (paramb.L_max + 1) - 1; ++abc) {
        g_sum_fxyz[(n * ((paramb.L_max + 1) * (paramb.L_max + 1) - 1) + abc) * N + n1] = s[abc];
      }
    }

    // normalize descriptor
    for (int d = 0; d < annmb.dim; ++d) {
      q[d] = q[d] * annmb.q_scaler[d];
    }

      float F = 0.0f, Fp[MAX_DIM] = {0.0f};
      float charge = 0.0f;
      float charge_derivative[MAX_DIM] = {0.0f};

      apply_ann_one_layer_charge(
        annmb.dim,
        annmb.num_neurons1,
        annmb.w0[t1],
        annmb.b0[t1],
        annmb.w1[t1],
        annmb.b1,
        q,
        F,
        Fp,
        charge,
        charge_derivative);

      g_pe[n1] += F;
      g_charge[n1] = charge;

      for (int d = 0; d < annmb.dim; ++d) {
        g_Fp[d * N + n1] = Fp[d] * annmb.q_scaler[d];
        g_charge_derivative[d * N + n1] = charge_derivative[d] * annmb.q_scaler[d];
      }
  }
}

static __global__ void zero_total_charge(const int N, float* g_charge)
{
  int tid = threadIdx.x;
  int number_of_batches = (N - 1) / 1024 + 1;
  __shared__ float s_charge[1024];
  float charge = 0.0f;
  for (int batch = 0; batch < number_of_batches; ++batch) {
    int n = tid + batch * 1024;
    if (n < N) {
      charge += g_charge[n];
    }
  }
  s_charge[tid] = charge;
  __syncthreads();

  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (tid < offset) {
      s_charge[tid] += s_charge[tid + offset];
    }
    __syncthreads();
  }

  for (int batch = 0; batch < number_of_batches; ++batch) {
    int n = tid + batch * 1024;
    if (n < N) {
      g_charge[n] -= s_charge[0] / N;
    }
  }
}


// Chain rule correction: zero_total_charge shifted q by -mean(q),
// so D_real must be shifted by -mean(D_real) for consistent forces.
// Uses double accumulator for numerical precision.
static __global__ void zero_mean_D_real(const int N, float* g_D_real, float* raw = nullptr)
{
  int tid = threadIdx.x;
  int number_of_batches = (N - 1) / 1024 + 1;
  __shared__ double s_sum[1024];
  double sum = 0.0;
  for (int batch = 0; batch < number_of_batches; ++batch) {
    int n = tid + batch * 1024;
    if (n < N) {
      sum += (double)g_D_real[n];
    }
  }
  s_sum[tid] = sum;
  __syncthreads();

  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (tid < offset) {
      s_sum[tid] += s_sum[tid + offset];
    }
    __syncthreads();
  }

  float mean_D = (float)(s_sum[0] / N);
  for (int batch = 0; batch < number_of_batches; ++batch) {
    int n = tid + batch * 1024;
    if (n < N) {
      if (raw) raw[n] = g_D_real[n];
      g_D_real[n] -= mean_D;
    }
  }
}

static __global__ void find_bec_diagonal(const int N, const float* g_q, float* g_bec)
{
  int n1 = threadIdx.x + blockIdx.x * blockDim.x;
  if (n1 < N) {
    g_bec[n1 + N * 0] = g_q[n1];
    g_bec[n1 + N * 1] = 0.0f;
    g_bec[n1 + N * 2] = 0.0f;
    g_bec[n1 + N * 3] = 0.0f;
    g_bec[n1 + N * 4] = g_q[n1];
    g_bec[n1 + N * 5] = 0.0f;
    g_bec[n1 + N * 6] = 0.0f;
    g_bec[n1 + N * 7] = 0.0f;
    g_bec[n1 + N * 8] = g_q[n1];
  }
}

static __global__ void find_bec_radial(
  const InterfaceNEP_Charge::ParaMB paramb,
  const InterfaceNEP_Charge::ANN annmb,
  const int N,
  const int N1,
  const int N2,
  const Box box,
  const int* g_NN,
  const int* g_NL,
  const int* g_type,
  const double* g_x,
  const double* g_y,
  const double* g_z,
  const float* g_charge_derivative,
  float* g_bec)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x + N1;
  if (n1 < N2) {
    int t1 = g_type[n1];
    double x1 = g_x[n1];
    double y1 = g_y[n1];
    double z1 = g_z[n1];
    for (int i1 = 0; i1 < g_NN[n1]; ++i1) {
      int n2 = g_NL[n1 + size_t(N) * i1];
      int t2 = g_type[n2];
      float x12 = g_x[n2] - x1;
      float y12 = g_y[n2] - y1;
      float z12 = g_z[n2] - z1;
      apply_mic(box, x12, y12, z12);
      float r12[3] = {x12, y12, z12};
      float d12 = sqrt(r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2]);
      float d12inv = 1.0f / d12;
      float fc12, fcp12;
      float rc = paramb.rc_radial;
      float rcinv = 1.0f / rc;
      find_fc_and_fcp(rc, rcinv, d12, fc12, fcp12);
      float fn12[MAX_NUM_N];
      float fnp12[MAX_NUM_N];
      float f12[3] = {0.0f};

      find_fn_and_fnp(paramb.basis_size_radial, rcinv, d12, fc12, fcp12, fn12, fnp12);
      for (int n = 0; n <= paramb.n_max_radial; ++n) {
        float gnp12 = 0.0f;
        for (int k = 0; k <= paramb.basis_size_radial; ++k) {
          int c_index = get_c_index(
            t1 * paramb.num_types + t2, n, k, paramb.n_max_radial, paramb.basis_size_radial);
          gnp12 += fnp12[k] * annmb.c_type_pair[c_index];
        }
        const float tmp12 = g_charge_derivative[n1 + n * N] * gnp12 * d12inv;
        for (int d = 0; d < 3; ++d) {
          f12[d] += tmp12 * r12[d];
        }
      }

      float bec_xx = 0.5f* (r12[0] * f12[0]);
      float bec_xy = 0.5f* (r12[0] * f12[1]);
      float bec_xz = 0.5f* (r12[0] * f12[2]);
      float bec_yx = 0.5f* (r12[1] * f12[0]);
      float bec_yy = 0.5f* (r12[1] * f12[1]);
      float bec_yz = 0.5f* (r12[1] * f12[2]);
      float bec_zx = 0.5f* (r12[2] * f12[0]);
      float bec_zy = 0.5f* (r12[2] * f12[1]);
      float bec_zz = 0.5f* (r12[2] * f12[2]);

      atomicAdd(&g_bec[n1], bec_xx);
      atomicAdd(&g_bec[n1 + N], bec_xy);
      atomicAdd(&g_bec[n1 + N * 2], bec_xz);
      atomicAdd(&g_bec[n1 + N * 3], bec_yx);
      atomicAdd(&g_bec[n1 + N * 4], bec_yy);
      atomicAdd(&g_bec[n1 + N * 5], bec_yz);
      atomicAdd(&g_bec[n1 + N * 6], bec_zx);
      atomicAdd(&g_bec[n1 + N * 7], bec_zy);
      atomicAdd(&g_bec[n1 + N * 8], bec_zz);

      atomicAdd(&g_bec[n2], -bec_xx);
      atomicAdd(&g_bec[n2 + N], -bec_xy);
      atomicAdd(&g_bec[n2 + N * 2], -bec_xz);
      atomicAdd(&g_bec[n2 + N * 3], -bec_yx);
      atomicAdd(&g_bec[n2 + N * 4], -bec_yy);
      atomicAdd(&g_bec[n2 + N * 5], -bec_yz);
      atomicAdd(&g_bec[n2 + N * 6], -bec_zx);
      atomicAdd(&g_bec[n2 + N * 7], -bec_zy);
      atomicAdd(&g_bec[n2 + N * 8], -bec_zz);
    }
  }
}

static __global__ void find_bec_angular(
  InterfaceNEP_Charge::ParaMB paramb,
  InterfaceNEP_Charge::ANN annmb,
  const int N,
  const int N1,
  const int N2,
  const Box box,
  const int* g_NN_angular,
  const int* g_NL_angular,
  const int* g_type,
  const double* g_x,
  const double* g_y,
  const double* g_z,
  const float* g_charge_derivative,
  const float* g_sum_fxyz,
  float* g_bec)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x + N1;
  if (n1 < N2) {
    float Fp[MAX_DIM_ANGULAR] = {0.0f};
    float sum_fxyz[NUM_OF_ABC * MAX_NUM_N];
    for (int d = 0; d < paramb.dim_angular; ++d) {
      Fp[d] = g_charge_derivative[(paramb.n_max_radial + 1 + d) * N + n1];
    }
    for (int n = 0; n < paramb.n_max_angular + 1; ++n) {
      for (int abc = 0; abc < (paramb.L_max + 1) * (paramb.L_max + 1) - 1; ++abc) {
        sum_fxyz[n * NUM_OF_ABC + abc] =
          g_sum_fxyz[(n * ((paramb.L_max + 1) * (paramb.L_max + 1) - 1) + abc) * N + n1];
      }
    }

    int t1 = g_type[n1];
    double x1 = g_x[n1];
    double y1 = g_y[n1];
    double z1 = g_z[n1];
    for (int i1 = 0; i1 < g_NN_angular[n1]; ++i1) {
      int n2 = g_NL_angular[n1 + size_t(N) * i1];
      float x12 = g_x[n2] - x1;
      float y12 = g_y[n2] - y1;
      float z12 = g_z[n2] - z1;
      apply_mic(box, x12, y12, z12);
      float r12[3] = {x12, y12, z12};
      float d12 = sqrt(r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2]);
      float f12[3] = {0.0f};
      float fc12, fcp12;
      int t2 = g_type[n2];
      float rc = paramb.rc_angular;
      float rcinv = 1.0f / rc;
      find_fc_and_fcp(rc, rcinv, d12, fc12, fcp12);

      float fn12[MAX_NUM_N];
      float fnp12[MAX_NUM_N];
      find_fn_and_fnp(paramb.basis_size_angular, rcinv, d12, fc12, fcp12, fn12, fnp12);
      for (int n = 0; n <= paramb.n_max_angular; ++n) {
        float gn12 = 0.0f;
        float gnp12 = 0.0f;
        for (int k = 0; k <= paramb.basis_size_angular; ++k) {
          int c_index = get_c_index(
            t1 * paramb.num_types + t2,
            n,
            k,
            paramb.n_max_angular,
            paramb.basis_size_angular,
            paramb.num_c_radial);
          gn12 += fn12[k] * annmb.c_type_pair[c_index];
          gnp12 += fnp12[k] * annmb.c_type_pair[c_index];
        }
        accumulate_f12(
          paramb.L_max,
          paramb.has_q_222, paramb.has_q_1111, paramb.has_q_112, paramb.has_q_123, paramb.has_q_233, paramb.has_q_134,
          paramb.num_L,
          n,
          paramb.n_max_angular + 1,
          d12,
          r12,
          gn12,
          gnp12,
          Fp,
          sum_fxyz,
          f12);
      }

      float bec_xx = 0.5f* (r12[0] * f12[0]);
      float bec_xy = 0.5f* (r12[0] * f12[1]);
      float bec_xz = 0.5f* (r12[0] * f12[2]);
      float bec_yx = 0.5f* (r12[1] * f12[0]);
      float bec_yy = 0.5f* (r12[1] * f12[1]);
      float bec_yz = 0.5f* (r12[1] * f12[2]);
      float bec_zx = 0.5f* (r12[2] * f12[0]);
      float bec_zy = 0.5f* (r12[2] * f12[1]);
      float bec_zz = 0.5f* (r12[2] * f12[2]);

      atomicAdd(&g_bec[n1], bec_xx);
      atomicAdd(&g_bec[n1 + N], bec_xy);
      atomicAdd(&g_bec[n1 + N * 2], bec_xz);
      atomicAdd(&g_bec[n1 + N * 3], bec_yx);
      atomicAdd(&g_bec[n1 + N * 4], bec_yy);
      atomicAdd(&g_bec[n1 + N * 5], bec_yz);
      atomicAdd(&g_bec[n1 + N * 6], bec_zx);
      atomicAdd(&g_bec[n1 + N * 7], bec_zy);
      atomicAdd(&g_bec[n1 + N * 8], bec_zz);

      atomicAdd(&g_bec[n2], -bec_xx);
      atomicAdd(&g_bec[n2 + N], -bec_xy);
      atomicAdd(&g_bec[n2 + N * 2], -bec_xz);
      atomicAdd(&g_bec[n2 + N * 3], -bec_yx);
      atomicAdd(&g_bec[n2 + N * 4], -bec_yy);
      atomicAdd(&g_bec[n2 + N * 5], -bec_yz);
      atomicAdd(&g_bec[n2 + N * 6], -bec_zx);
      atomicAdd(&g_bec[n2 + N * 7], -bec_zy);
      atomicAdd(&g_bec[n2 + N * 8], -bec_zz);
    }
  }
}

static __global__ void scale_bec(const int N, const float* sqrt_epsilon_inf, float* g_bec)
{
  int n1 = threadIdx.x + blockIdx.x * blockDim.x;
  if (n1 < N) {
    for (int d = 0; d < 9; ++d) {
      g_bec[n1 + N * d] *= sqrt_epsilon_inf[0];
    }
  }
}

// qNEP site energy electrostatics: U_i = q_i (Kq)_i / 2.
// Split the route i -> charge center k -> coordinate j. The second leg is
// local. The first includes the neutralizing projection and spans the cell.
static __device__ __forceinline__ void add_charge_bond_flux(
  NEPPlaneFluxView view, const float* response, int i, int j,
  const float f12[3], const float* dq)
{
  const int N = view.atom_count;
  const double* x = view.reference_positions + size_t(view.axis) * N;
  for (int p = 0; p < view.plane_count; ++p) {
    const int s = nep_plane_crossing_direction(
      x[i], x[j], view.plane_positions[p], view.box_lengths[view.axis], true);
    const size_t offset = size_t(p) * N;
    const double r = dq ? response[offset + i] : 0.0;
    if (!s && r == 0.0) continue;
    for (int d = 0; d < 3; ++d) {
      const double correction = dq ? r * dq[d] : 0.0;
      atomicAdd(view.coefficients + 3 * (offset + j) + d, -s * double(f12[d]) - correction);
    }
  }
}

static __device__ __forceinline__ void add_charge_center_flux(
  NEPPlaneFluxView view, const float* response, int i, const double sum_dq[3])
{
  const int N = view.atom_count;
  for (int p = 0; p < view.plane_count; ++p) {
    const size_t offset = size_t(p) * N;
    const double r = response[offset + i];
    if (r == 0.0) continue;
    for (int d = 0; d < 3; ++d)
      atomicAdd(view.coefficients + 3 * (offset + i) + d, r * sum_dq[d]);
  }
}

template <bool Capture, bool Observer>
static __global__ void find_force_radial(
  InterfaceNEP_Charge::ParaMB paramb,
  InterfaceNEP_Charge::ANN annmb,
  const int N,
  const int N1,
  const int N2,
  const Box box,
  const int* g_NN,
  const int* g_NL,
  const int* __restrict__ g_type,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  const float* __restrict__ g_Fp,
  const float* g_charge_derivative,
  const float* g_D_real,
  double* g_fx,
  double* g_fy,
  double* g_fz,
  double* g_virial,
  NEPPlaneFluxView view, const float* response, const int* layer = nullptr)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x + N1;
  if (n1 < N2 && (!layer || layer[n1] == 0)) {
    int t1 = g_type[n1];
    float s_fx = 0.0f;
    float s_fy = 0.0f;
    float s_fz = 0.0f;
    float s_sxx = 0.0f;
    float s_sxy = 0.0f;
    float s_sxz = 0.0f;
    float s_syx = 0.0f;
    float s_syy = 0.0f;
    float s_syz = 0.0f;
    float s_szx = 0.0f;
    float s_szy = 0.0f;
    float s_szz = 0.0f;
    double x1 = g_x[n1];
    double y1 = g_y[n1];
    double z1 = g_z[n1];
    double sum_dq[3] = {};
    for (int i1 = 0; i1 < g_NN[n1]; ++i1) {
      int n2 = g_NL[n1 + size_t(N) * i1];
      int t2 = g_type[n2];
      float x12 = g_x[n2] - x1;
      float y12 = g_y[n2] - y1;
      float z12 = g_z[n2] - z1;
      apply_mic(box, x12, y12, z12);
      float r12[3] = {x12, y12, z12};
      float d12 = sqrt(r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2]);
      float d12inv = 1.0f / d12;
      float f12[3] = {0.0f};
      float f21[3] = {0.0f};
      float dq[3] = {};
      float fc12, fcp12;
      float rc = paramb.rc_radial;
      float rcinv = 1.0f / rc;
      find_fc_and_fcp(rc, rcinv, d12, fc12, fcp12);
      float fn12[MAX_NUM_N];
      float fnp12[MAX_NUM_N];
      find_fn_and_fnp(paramb.basis_size_radial, rcinv, d12, fc12, fcp12, fn12, fnp12);
      for (int n = 0; n <= paramb.n_max_radial; ++n) {
        float gnp12 = 0.0f;
        float gnp21 = 0.0f;
        for (int k = 0; k <= paramb.basis_size_radial; ++k) {
          int c_index_12 = get_c_index(
            t1 * paramb.num_types + t2, n, k, paramb.n_max_radial, paramb.basis_size_radial);
          int c_index_21 = get_c_index(
            t2 * paramb.num_types + t1, n, k, paramb.n_max_radial, paramb.basis_size_radial);
          gnp12 += fnp12[k] * annmb.c_type_pair[c_index_12];
          if (!Observer) gnp21 += fnp12[k] * annmb.c_type_pair[c_index_21];
        }
        float tmp12 = g_Fp[n1 + n * N] + g_charge_derivative[n1 + n * N] * g_D_real[n1];
        float tmp21 = Observer ? 0.0f : g_Fp[n2 + n * N] + g_charge_derivative[n2 + n * N] * g_D_real[n2];
        tmp12 *= gnp12 * d12inv;
        tmp21 *= gnp21 * d12inv;
        for (int d = 0; d < 3; ++d) {
          f12[d] += tmp12 * r12[d];
          if (Capture) dq[d] += g_charge_derivative[n1+n*N] * gnp12 * d12inv * r12[d];
          f21[d] -= tmp21 * r12[d];
        }
      }
      if (Capture) {
        for (int d = 0; d < 3; ++d) sum_dq[d] += double(dq[d]);
        add_charge_bond_flux(view, response, n1, n2, f12, dq);
      }
      if (Observer) continue;
      s_fx += f12[0] - f21[0];
      s_fy += f12[1] - f21[1];
      s_fz += f12[2] - f21[2];
      s_sxx += r12[0] * f21[0];
      s_syy += r12[1] * f21[1];
      s_szz += r12[2] * f21[2];
      s_sxy += r12[0] * f21[1];
      s_sxz += r12[0] * f21[2];
      s_syx += r12[1] * f21[0];
      s_syz += r12[1] * f21[2];
      s_szx += r12[2] * f21[0];
      s_szy += r12[2] * f21[1];
    }
    if (Capture) add_charge_center_flux(view, response, n1, sum_dq);
    if (Observer) return;
    g_fx[n1] += s_fx;
    g_fy[n1] += s_fy;
    g_fz[n1] += s_fz;
    // save virial
    // xx xy xz    0 3 4
    // yx yy yz    6 1 5
    // zx zy zz    7 8 2
    g_virial[n1 + 0 * N] += s_sxx;
    g_virial[n1 + 1 * N] += s_syy;
    g_virial[n1 + 2 * N] += s_szz;
    g_virial[n1 + 3 * N] += s_sxy;
    g_virial[n1 + 4 * N] += s_sxz;
    g_virial[n1 + 5 * N] += s_syz;
    g_virial[n1 + 6 * N] += s_syx;
    g_virial[n1 + 7 * N] += s_szx;
    g_virial[n1 + 8 * N] += s_szy;
  }
}

template <bool Capture, bool Observer>
static __global__ void find_partial_force_angular(
  InterfaceNEP_Charge::ParaMB paramb,
  InterfaceNEP_Charge::ANN annmb,
  const int N,
  const int N1,
  const int N2,
  const Box box,
  const int* g_NN_angular,
  const int* g_NL_angular,
  const int* __restrict__ g_type,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  const float* __restrict__ g_Fp,
  const float* g_charge_derivative,
  const float* g_D_real,
  const float* __restrict__ g_sum_fxyz,
  float* g_f12x,
  float* g_f12y,
  float* g_f12z,
  NEPPlaneFluxView view, const float* response, const int* layer = nullptr)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x + N1;
  if (n1 < N2 && (!layer || layer[n1] < 2)) {
    const bool record = Capture && (!layer || layer[n1] == 0);

    float Fp[MAX_DIM_ANGULAR] = {0.0f};
    float Qp[MAX_DIM_ANGULAR] = {};
    float sum_fxyz[NUM_OF_ABC * MAX_NUM_N];
    for (int d = 0; d < paramb.dim_angular; ++d) {
      float tmp = g_Fp[(paramb.n_max_radial + 1 + d) * N + n1] 
        + g_charge_derivative[(paramb.n_max_radial + 1 + d) * N + n1] * g_D_real[n1];
      Fp[d] = tmp;
      if (record) Qp[d] = g_charge_derivative[(paramb.n_max_radial + 1 + d) * N + n1];
    }
    for (int n = 0; n < paramb.n_max_angular + 1; ++n) {
      for (int abc = 0; abc < (paramb.L_max + 1) * (paramb.L_max + 1) - 1; ++abc) {
        sum_fxyz[n * NUM_OF_ABC + abc] =
          g_sum_fxyz[(n * ((paramb.L_max + 1) * (paramb.L_max + 1) - 1) + abc) * N + n1];
      }
    }

    int t1 = g_type[n1];
    double x1 = g_x[n1];
    double y1 = g_y[n1];
    double z1 = g_z[n1];
    double sum_dq[3] = {};
    for (int i1 = 0; i1 < g_NN_angular[n1]; ++i1) {
      size_t index = size_t(i1) * N + n1;
      int n2 = g_NL_angular[n1 + size_t(N) * i1];
      float x12 = g_x[n2] - x1;
      float y12 = g_y[n2] - y1;
      float z12 = g_z[n2] - z1;
      apply_mic(box, x12, y12, z12);
      float r12[3] = {x12, y12, z12};
      float d12 = sqrt(r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2]);
      float f12[3] = {0.0f};
      float dq[3] = {};
      float fc12, fcp12;
      int t2 = g_type[n2];
      float rc = paramb.rc_angular;
      float rcinv = 1.0f / rc;
      find_fc_and_fcp(rc, rcinv, d12, fc12, fcp12);

      float fn12[MAX_NUM_N];
      float fnp12[MAX_NUM_N];
      find_fn_and_fnp(paramb.basis_size_angular, rcinv, d12, fc12, fcp12, fn12, fnp12);
      for (int n = 0; n <= paramb.n_max_angular; ++n) {
        float gn12 = 0.0f;
        float gnp12 = 0.0f;
        for (int k = 0; k <= paramb.basis_size_angular; ++k) {
          int c_index = get_c_index(
            t1 * paramb.num_types + t2,
            n,
            k,
            paramb.n_max_angular,
            paramb.basis_size_angular,
            paramb.num_c_radial);
          gn12 += fn12[k] * annmb.c_type_pair[c_index];
          gnp12 += fnp12[k] * annmb.c_type_pair[c_index];
        }
        accumulate_f12(
          paramb.L_max,
          paramb.has_q_222, paramb.has_q_1111, paramb.has_q_112, paramb.has_q_123, paramb.has_q_233, paramb.has_q_134,
          paramb.num_L,
          n,
          paramb.n_max_angular + 1,
          d12,
          r12,
          gn12,
          gnp12,
          Fp,
          sum_fxyz,
          f12);
        if (record) accumulate_f12(
          paramb.L_max,
          paramb.has_q_222, paramb.has_q_1111, paramb.has_q_112, paramb.has_q_123, paramb.has_q_233, paramb.has_q_134,
          paramb.num_L,
          n,
          paramb.n_max_angular + 1,
          d12,
          r12,
          gn12,
          gnp12,
          Qp,
          sum_fxyz,
          dq);
      }
      if (record) {
        for (int d = 0; d < 3; ++d) sum_dq[d] += double(dq[d]);
        add_charge_bond_flux(view, response, n1, n2, f12, dq);
      }
      if (Observer) continue;
      g_f12x[index] = f12[0];
      g_f12y[index] = f12[1];
      g_f12z[index] = f12[2];
    }
    if (record) add_charge_center_flux(view, response, n1, sum_dq);
  }
}

template <bool Capture, bool Observer>
static __global__ void find_force_ZBL(
  InterfaceNEP_Charge::ParaMB paramb,
  const int N,
  const InterfaceNEP_Charge::ZBL zbl,
  const int N1,
  const int N2,
  const Box box,
  const int* g_NN,
  const int* g_NL,
  const int* __restrict__ g_type,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  double* g_fx,
  double* g_fy,
  double* g_fz,
  double* g_virial,
  double* g_pe,
  NEPPlaneFluxView view, const int* layer = nullptr)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x + N1;
  if (n1 < N2 && (!layer || layer[n1] == 0)) {
    float s_pe = 0.0f;
    float s_fx = 0.0f;
    float s_fy = 0.0f;
    float s_fz = 0.0f;
    float s_sxx = 0.0f;
    float s_sxy = 0.0f;
    float s_sxz = 0.0f;
    float s_syx = 0.0f;
    float s_syy = 0.0f;
    float s_syz = 0.0f;
    float s_szx = 0.0f;
    float s_szy = 0.0f;
    float s_szz = 0.0f;
    double x1 = g_x[n1];
    double y1 = g_y[n1];
    double z1 = g_z[n1];
    int type1 = g_type[n1];
    int zi = zbl.atomic_numbers[type1];
    float pow_zi = pow(float(zi), 0.23f);
    for (int i1 = 0; i1 < g_NN[n1]; ++i1) {
      int n2 = g_NL[n1 + size_t(N) * i1];
      float x12 = g_x[n2] - x1;
      float y12 = g_y[n2] - y1;
      float z12 = g_z[n2] - z1;
      apply_mic(box, x12, y12, z12);
      float r12[3] = {x12, y12, z12};
      float d12 = sqrt(r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2]);
      float d12inv = 1.0f / d12;
      float f, fp;
      int type2 = g_type[n2];
      int zj = zbl.atomic_numbers[type2];
      float a_inv = (pow_zi + pow(float(zj), 0.23f)) * 2.134563f;
      float zizj = K_C_SP * zi * zj;
      if (zbl.flexible) {
        int t1, t2;
        if (type1 < type2) {
          t1 = type1;
          t2 = type2;
        } else {
          t1 = type2;
          t2 = type1;
        }
        int zbl_index = t1 * zbl.num_types - (t1 * (t1 - 1)) / 2 + (t2 - t1);
        float ZBL_para[10];
        for (int i = 0; i < 10; ++i) {
          ZBL_para[i] = zbl.para[10 * zbl_index + i];
        }
        find_f_and_fp_zbl(ZBL_para, zizj, a_inv, d12, d12inv, f, fp);
      } else {
        float rc_inner = zbl.rc_inner;
        float rc_outer = zbl.rc_outer;
        if (paramb.use_typewise_cutoff_zbl) {
          // zi and zj start from 1, so need to minus 1 here
          rc_outer = min(
            (COVALENT_RADIUS[zi - 1] + COVALENT_RADIUS[zj - 1]) * paramb.typewise_cutoff_zbl_factor,
            rc_outer);
          rc_inner = 0.0f;
        }
        find_f_and_fp_zbl(zizj, a_inv, rc_inner, rc_outer, d12, d12inv, f, fp);
      }
      float f2 = fp * d12inv * 0.5f;
      float f12[3] = {r12[0] * f2, r12[1] * f2, r12[2] * f2};
      float f21[3] = {-r12[0] * f2, -r12[1] * f2, -r12[2] * f2};
      if (Capture && (f12[0] != 0.0f || f12[1] != 0.0f || f12[2] != 0.0f))
        add_charge_bond_flux(view, nullptr, n1, n2, f12, nullptr);
      if (Observer) continue;
      s_fx += f12[0] - f21[0];
      s_fy += f12[1] - f21[1];
      s_fz += f12[2] - f21[2];
      s_sxx -= r12[0] * f12[0];
      s_sxy -= r12[0] * f12[1];
      s_sxz -= r12[0] * f12[2];
      s_syx -= r12[1] * f12[0];
      s_syy -= r12[1] * f12[1];
      s_syz -= r12[1] * f12[2];
      s_szx -= r12[2] * f12[0];
      s_szy -= r12[2] * f12[1];
      s_szz -= r12[2] * f12[2];
      s_pe += f * 0.5f;
    }
    if (Observer) return;
    g_fx[n1] += s_fx;
    g_fy[n1] += s_fy;
    g_fz[n1] += s_fz;
    g_virial[n1 + 0 * N] += s_sxx;
    g_virial[n1 + 1 * N] += s_syy;
    g_virial[n1 + 2 * N] += s_szz;
    g_virial[n1 + 3 * N] += s_sxy;
    g_virial[n1 + 4 * N] += s_sxz;
    g_virial[n1 + 5 * N] += s_syz;
    g_virial[n1 + 6 * N] += s_syx;
    g_virial[n1 + 7 * N] += s_szx;
    g_virial[n1 + 8 * N] += s_szy;
    g_pe[n1] += s_pe;
  }
}

static __device__ __forceinline__ float prefix_weight(NEPPlaneFluxView, int, int);

template <bool Probe>
static __global__ void find_force_charge_real_space(
  const int N,
  const InterfaceNEP_Charge::Charge_Para charge_para,
  const int N1,
  const int N2,
  const Box box,
  const int* g_NN,
  const int* g_NL,
  const float* g_charge,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  double* g_fx,
  double* g_fy,
  double* g_fz,
  double* g_virial,
  double* g_pe,
  float* g_D_real,
  const float* probe, const int* layer, NEPPlaneFluxView view, int prefix,
  float4* real_values, int2* extrema)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x + N1;
  if (n1 < N2 && (!layer || layer[n1] == 0)) {
    int lo = n1, hi = n1;
    if (Probe && real_values) {
      // The prefix is monotone in reference coordinates, including across the seam.
      // Only centers whose neighbor range straddles the cut need a new pair sum.
      const int2 span = extrema[n1];
      if (!prefix_weight(view, prefix, span.x)) return;
      if (prefix_weight(view, prefix, span.y)) {
        const float4 cached = real_values[n1];
        g_fx[n1] += cached.x;
        g_fy[n1] += cached.y;
        g_fz[n1] += cached.z;
        g_D_real[n1] += cached.w;
        return;
      }
    }
    float s_fx = 0.0f;
    float s_fy = 0.0f;
    float s_fz = 0.0f;
    float s_sxx = 0.0f;
    float s_sxy = 0.0f;
    float s_sxz = 0.0f;
    float s_syx = 0.0f;
    float s_syy = 0.0f;
    float s_syz = 0.0f;
    float s_szx = 0.0f;
    float s_szy = 0.0f;
    float s_szz = 0.0f;
    double x1 = g_x[n1];
    double y1 = g_y[n1];
    double z1 = g_z[n1];
    float q1 = g_charge[n1];
    float s_pe = -charge_para.two_alpha_over_sqrt_pi * 0.5f * q1 * q1; // self energy part
    float D_real = -q1 * charge_para.two_alpha_over_sqrt_pi; // self energy part

    for (int i1 = 0; i1 < g_NN[n1]; ++i1) {
      int n2 = g_NL[n1 + size_t(N) * i1];
      if (!Probe && real_values) {
        const double* ref = view.reference_positions + size_t(view.axis) * view.atom_count;
        if (ref[n2] < ref[lo]) lo = n2;
        if (ref[n2] > ref[hi]) hi = n2;
      }
      float q2 = g_charge[n2];
      // Prefix probes contribute neither force nor potential from masked charges.
      if (Probe && q2 == 0.0f) continue;
      float qq = (Probe ? probe[n1] : q1) * q2;
      float x12 = g_x[n2] - x1;
      float y12 = g_y[n2] - y1;
      float z12 = g_z[n2] - z1;
      apply_mic(box, x12, y12, z12);
      float r12[3] = {x12, y12, z12};
      float d12 = sqrt(r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2]);
      float d12inv = 1.0f / d12;

      float erfc_r = erfc(charge_para.alpha * d12) * d12inv;
      float f2 = erfc_r + charge_para.two_alpha_over_sqrt_pi * exp(-charge_para.alpha * charge_para.alpha * d12 * d12);
      smooth_charge_real_space(charge_para, d12, erfc_r, f2);
      D_real += q2 * erfc_r;
      s_pe += 0.5f * qq * erfc_r;
      f2 *= -0.5f * K_C_SP * qq * d12inv * d12inv;
      float f12[3] = {r12[0] * f2, r12[1] * f2, r12[2] * f2};
      float f21[3] = {-r12[0] * f2, -r12[1] * f2, -r12[2] * f2};

      s_fx += f12[0] - f21[0];
      s_fy += f12[1] - f21[1];
      s_fz += f12[2] - f21[2];
      s_sxx -= r12[0] * f12[0];
      s_sxy -= r12[0] * f12[1];
      s_sxz -= r12[0] * f12[2];
      s_syx -= r12[1] * f12[0];
      s_syy -= r12[1] * f12[1];
      s_syz -= r12[1] * f12[2];
      s_szx -= r12[2] * f12[0];
      s_szy -= r12[2] * f12[1];
      s_szz -= r12[2] * f12[2];
    }
    g_fx[n1] += s_fx;
    g_fy[n1] += s_fy;
    g_fz[n1] += s_fz;
    g_D_real[n1] += K_C_SP * D_real;
    if (Probe) return;
    if (real_values) {
      extrema[n1] = make_int2(lo, hi);
      real_values[n1] = make_float4(s_fx, s_fy, s_fz, K_C_SP * D_real);
    }
    g_virial[n1 + 0 * N] += s_sxx;
    g_virial[n1 + 1 * N] += s_syy;
    g_virial[n1 + 2 * N] += s_szz;
    g_virial[n1 + 3 * N] += s_sxy;
    g_virial[n1 + 4 * N] += s_sxz;
    g_virial[n1 + 5 * N] += s_syz;
    g_virial[n1 + 6 * N] += s_syx;
    g_virial[n1 + 7 * N] += s_szx;
    g_virial[n1 + 8 * N] += s_szy;
    g_pe[n1] += K_C_SP * s_pe;
  }
}

void InterfaceNEP_Charge::configure_winding_plane_reuse(
  const double* axis_positions, int N, double length, const std::vector<double>& sampling_planes)
{
  for (int boundary = 1; boundary <= 4; ++boundary) {
    winding_planes[boundary - 1] = -1;
    double max_included = -std::numeric_limits<double>::infinity();
    double min_excluded = std::numeric_limits<double>::infinity();
    for (int j = 0; j < N; ++j) {
      const double x = axis_positions[j];
      if (int(5.0 * x / length) < boundary) max_included = std::max(max_included, x);
      else min_excluded = std::min(min_excluded, x);
    }
    for (size_t p = 0; p < sampling_planes.size(); ++p) {
      const double plane = sampling_planes[p];
      if (plane == 0.0 || !(max_included < plane && plane <= min_excluded)) continue;
      bool used = false;
      for (int i = 0; i < boundary - 1; ++i) used = used || winding_planes[i] == int(p);
      if (!used) { winding_planes[boundary - 1] = int(p); break; }
    }
  }
}
static __device__ __forceinline__ float prefix_weight(NEPPlaneFluxView v, int p, int j)
{
  const double x = v.reference_positions[v.axis * v.atom_count + j];
  return p < 0 ? int(5.0 * x / v.box_lengths[v.axis]) < p + 5 : x < v.plane_positions[p];
}

static __global__ void mask_sources(
  NEPPlaneFluxView v, int p, const double* position, const float* q, float* masked, double* force)
{
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  const int N = v.atom_count;
  if (j >= N) return;
  if (p == -4) {
    double norm2 = 0.0;
    for (int d = 0; d < 3; ++d) {
      double dx = position[d*N+j] - v.reference_positions[d*N+j];
      if (v.reference_shift) dx -= v.reference_shift[d];
      dx -= nearbyint(dx / v.box_lengths[d]) * v.box_lengths[d];
      norm2 += dx * dx;
    }
    if (!isfinite(norm2) || sqrt(norm2) > v.max_reference_displacement)
      nep_plane_flux_record_error(v.error_flag, v.first_error_step,
        isfinite(norm2) ? NEP_PLANE_FLUX_ERROR_DISPLACEMENT : NEP_PLANE_FLUX_ERROR_NONFINITE,
        v.sample_step);
  }
  masked[j] = prefix_weight(v, p, j) * q[j];
  for (int d = 0; d < 3; ++d) force[d*N+j] = 0.0;
}

static __global__ void weighted_charge_gradient(
  NEPPlaneFluxView v, int p, const float* full_D, float* masked_D)
{
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j < v.atom_count)
    masked_D[j] = 0.5f * (masked_D[j] + prefix_weight(v, p, j) * full_D[j]);
}

// B(w) = -grad U_w - w F. A prefix gives the difference between a plane
// and the periodic seam. Fix the circulating part by routing dense edges
// along the shorter arc of five equal reference sectors.
static __global__ void collect_electrostatic_flux(
  NEPPlaneFluxView v, int p, const float* projected_D, const float* weighted_D,
  const double* full_force, const double* probe_force, double* seam, float* response,
  int reuse_plane, bool reuse_saved)
{
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  const int N = v.atom_count;
  if (j >= N) return;
  if (reuse_saved) {
    const size_t offset = size_t(p) * N + j;
    const float w = prefix_weight(v, p, j);
    const double r = response[offset] - w * projected_D[j];
    response[offset] = r + seam[3*N+j];
    for (int d = 0; d < 3; ++d) v.coefficients[3*offset+d] += seam[d*N+j];
    return;
  }
  if (p < 0 && reuse_plane >= 0) {
    const size_t offset = size_t(reuse_plane) * N + j;
    const float w = prefix_weight(v, p, j);
    response[offset] = weighted_D[j];
    for (int d = 0; d < 3; ++d) {
      const int k = d*N+j;
      v.coefficients[3*offset+d] = 0.5 * (probe_force[k] - w * full_force[k]);
    }
  }
  if (!weighted_D) {
    // The prefix at zero is empty. Only the shared winding term remains.
    response[j] = seam[3*N+j];
    for (int d = 0; d < 3; ++d) v.coefficients[3*j+d] = seam[d*N+j];
    return;
  }
  if (p < 0) {
    const double x = v.reference_positions[v.axis*N+j];
    const int sector = min(4, int(5.0 * x / v.box_lengths[v.axis]));
    // Prefix boundaries 1,2,3,4 supply the seam for sectors 3,4,0,1 respectively.
    if (sector != (p + 7) % 5) return;
  }
  const float w = prefix_weight(v, p, j);
  // The w * projected_D term already travels with the local descriptor force.
  const double r = weighted_D[j] - w * projected_D[j];
  if (p < 0) seam[3*N+j] = -r;
  else response[size_t(p)*N+j] = r + seam[3*N+j];
  for (int d = 0; d < 3; ++d) {
    const int k = d*N+j;
    const double b = 0.5 * (probe_force[k] - w * full_force[k]);
    if (p < 0) seam[k] = -b;
    else v.coefficients[3*(size_t(p)*N+j)+d] = b + seam[k];
  }
}

struct InterfaceNEP_Charge::ProbeDevice {
  int device;
  InterfacePPPM pppm;
  InterfaceEwald ewald;
  GPU_Vector<double> position, force;
  GPU_Vector<float> q, mask, D;

  // Blocking peer copies fence both default streams, including staged transfers without P2P.
  static void copy(void* dst, int to, const void* src, int from, size_t bytes)
  {
    if (to == from) CHECK(gpuMemcpy(dst, src, bytes, gpuMemcpyDeviceToDevice));
#ifdef USE_HIP
    else CHECK(hipMemcpyPeer(dst, to, src, from, bytes));
#else
    else CHECK(cudaMemcpyPeer(dst, to, src, from, bytes));
#endif
  }
};

void InterfaceNEP_Charge::configure_probe_devices(const std::vector<int>& devices, int N)
{
  probe_devices.clear();
  if (distributed()) return;
  for (int d : devices) {
    CHECK(gpuSetDevice(d));
    probe_devices.emplace_back(new ProbeDevice, [](ProbeDevice* worker) {
      CHECK(gpuSetDevice(worker->device));
      delete worker;
      CHECK(gpuSetDevice(0));
    });
    auto& w = *probe_devices.back();
    w.device = d;
    w.position.resize(3ull * N);
    w.force.resize(3ull * N);
    w.q.resize(N);
    w.mask.resize(N);
    w.D.resize(N);
    if (use_pppm) w.pppm.initialize_probe(pppm);
    else w.ewald.initialize(charge_para.alpha);
  }
  CHECK(gpuSetDevice(0));
}

void InterfaceNEP_Charge::prepare_plane_flux(
  Box& box, const GPU_Vector<double>& position, const GPU_Vector<double>& electrostatic_force)
{
  const int N = flux.atom_count;
  const int blocks = (N + 127) / 128;
  if (masked_charge.size() != size_t(N)) {
    masked_charge.resize(N);
    masked_D.resize(N);
    masked_force.resize(3ull * N);
    seam.resize(4ull * N);
  }
  const size_t count = size_t(flux.plane_count) * N;
  if (response.size() != count) response.resize(count);
  seam.fill(0.0);
  auto saved = [&](int p) {
    return p >= 0 && std::find(winding_planes, winding_planes + 4, p) != winding_planes + 4;
  };
  auto mask = [&](int plane) {
    mask_sources<<<blocks, 128>>>(
      flux, plane, position.data(), nep_data.charge.data(), masked_charge.data(), masked_force.data());
    GPU_CHECK_KERNEL
  };
  auto solve = [&](InterfacePPPM& mesh, InterfaceEwald& sum, GPU_Vector<float>& source,
                   const GPU_Vector<double>& pos, GPU_Vector<float>& D, GPU_Vector<double>& f,
                   const float* q) {
    // Probe solves leave the two energy/virial outputs untouched.
    if (use_pppm) mesh.find_force(N, N1, N2, box, source, pos, D, f, f, f, q, false, true);
    else sum.find_force(N, N1, N2, box.cpu_h, source, pos, D, f, f, f, q);
  };
  size_t next = 0, launched = 0;
  for (int p = -4; p < flux.plane_count; ++p) {
    if (p == 0 && first_plane_is_seam) {
      collect_electrostatic_flux<<<blocks, 128>>>(
        flux, p, nullptr, nullptr, nullptr, nullptr, seam.data(), response.data(), -1, false);
      GPU_CHECK_KERNEL
      continue;
    }
    if (saved(p)) {
      collect_electrostatic_flux<<<blocks, 128>>>(
        flux, p, nep_data.D_real.data(), nullptr, nullptr, nullptr, seam.data(), response.data(), -1, true);
      GPU_CHECK_KERNEL
      continue;
    }
    if (next == launched) {
      // Stage one independent prefix per auxiliary GPU before launching the wave.
      next = launched = 0;
      for (int k = p + 1; k < flux.plane_count && launched < probe_devices.size(); ++k) {
        if ((k == 0 && first_plane_is_seam) || saved(k)) continue;
        auto& w = *probe_devices[launched++];
        if (p == -4) {
          w.copy(w.position.data(), w.device, position.data(), 0, 3ull * N * sizeof(double));
          w.copy(w.q.data(), w.device, nep_data.charge.data(), 0, N * sizeof(float));
        }
        mask(k);
        w.copy(w.mask.data(), w.device, masked_charge.data(), 0, N * sizeof(float));
      }
      for (size_t i = 0; i < launched; ++i) {
        auto& w = *probe_devices[i];
        CHECK(gpuSetDevice(w.device));
        w.force.fill(0.0);
        solve(w.pppm, w.ewald, w.mask, w.position, w.D, w.force, w.q.data());
      }
      if (launched) CHECK(gpuSetDevice(0));
      mask(p);
      solve(pppm, ewald, masked_charge, position, masked_D, masked_force, nep_data.charge.data());
    } else {
      // Consume in prefix order so the winding correction is complete before plane zero.
      auto& w = *probe_devices[next++];
      if (paramb.charge_mode == 1 && !distributed()) mask(p);
      w.copy(masked_D.data(), 0, w.D.data(), w.device, N * sizeof(float));
      w.copy(masked_force.data(), 0, w.force.data(), w.device, 3ull * N * sizeof(double));
    }
    if (paramb.charge_mode == 1 && distributed()) {
      domain_real_space(box, masked_D, masked_force, true, p);
    } else if (paramb.charge_mode == 1) {
      find_force_charge_real_space<true><<<blocks, 128>>>(
        N, charge_para, N1, N2, box, nep_data.NN_radial.data(), nep_data.NL_radial.data(),
        masked_charge.data(), position.data(), position.data()+N, position.data()+2*N,
        masked_force.data(), masked_force.data()+N, masked_force.data()+2*N,
        nullptr, nullptr, masked_D.data(), nep_data.charge.data(), nullptr,
        flux, p, real_values.data(), extrema.data());
      GPU_CHECK_KERNEL
    }
    weighted_charge_gradient<<<blocks, 128>>>(flux, p, full_D.data(), masked_D.data());
    GPU_CHECK_KERNEL
    zero_mean_D_real<<<1, 1024>>>(N, masked_D.data());
    GPU_CHECK_KERNEL
    collect_electrostatic_flux<<<blocks, 128>>>(flux, p, nep_data.D_real.data(),
      masked_D.data(), electrostatic_force.data(), masked_force.data(), seam.data(), response.data(),
      p < 0 ? winding_planes[p + 4] : -1, false);
    GPU_CHECK_KERNEL
  }
}

#include "interface_nep_charge_domains.cuh"

void InterfaceNEP_Charge::compute_large_box(
  Box& box,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position_per_atom,
  GPU_Vector<double>& potential_per_atom,
  GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& virial_per_atom)
{
  const int BLOCK_SIZE = 64;
  const int N = type.size();
  const int grid_size = (N2 - N1 - 1) / BLOCK_SIZE + 1;

  neighbor_manager.update(
    box, 
    type, 
    position_per_atom);

  find_neighbor_list_large_box<<<grid_size, BLOCK_SIZE>>>(
    paramb,
    N,
    N1,
    N2,
    box,
    type.data(),
    position_per_atom.data(),
    position_per_atom.data() + N,
    position_per_atom.data() + N * 2,
    neighbor_manager.get_candidate_NN().data(),
    neighbor_manager.get_candidate_NL().data(),
    nep_data.NN_radial.data(),
    nep_data.NL_radial.data(),
    nep_data.NN_angular.data(),
    nep_data.NL_angular.data(), nep_data.NL_radial.size() / size_t(N),
    nep_data.NL_angular.size() / size_t(N));
  GPU_CHECK_KERNEL

  static int num_calls = 0;
  if (!observer_pe.size() && num_calls++ % 1000 == 0) {
    nep_data.NN_radial.copy_to_host(nep_data.cpu_NN_radial.data());
    nep_data.NN_angular.copy_to_host(nep_data.cpu_NN_angular.data());
    int radial_actual = 0;
    int angular_actual = 0;
    for (int n = 0; n < N; ++n) {
      if (radial_actual < nep_data.cpu_NN_radial[n]) {
        radial_actual = nep_data.cpu_NN_radial[n];
      }
      if (angular_actual < nep_data.cpu_NN_angular[n]) {
        angular_actual = nep_data.cpu_NN_angular[n];
      }
    }
    std::ofstream output_file("neighbor.out", std::ios_base::app);
    output_file << "Neighbor info at step " << num_calls - 1 << ": "
                << "radial(max=" << paramb.MN_radial << ",actual=" << radial_actual
                << "), angular(max=" << paramb.MN_angular << ",actual=" << angular_actual << ")."
                << std::endl;
    output_file.close();
  }

  find_descriptor<<<grid_size, BLOCK_SIZE>>>(
    paramb,
    annmb,
    N,
    N1,
    N2,
    box,
    nep_data.NN_radial.data(),
    nep_data.NL_radial.data(),
    nep_data.NN_angular.data(),
    nep_data.NL_angular.data(),
    type.data(),
    position_per_atom.data(),
    position_per_atom.data() + N,
    position_per_atom.data() + N * 2,
    potential_per_atom.data(),
    nep_data.Fp.data(),
    nep_data.charge.data(),
    nep_data.charge_derivative.data(),
    virial_per_atom.data(),
    nep_data.sum_fxyz.data());
  GPU_CHECK_KERNEL

  // enforce charge neutrality
  zero_total_charge<<<1, 1024>>>(N, nep_data.charge.data());
  GPU_CHECK_KERNEL

  if (need_bec) {
    // get BEC (the diagonal part)
    find_bec_diagonal<<<grid_size, BLOCK_SIZE>>>(
      N,
      nep_data.charge.data(),
      nep_data.bec.data());
    GPU_CHECK_KERNEL

    // get BEC (radial descriptor part)
    find_bec_radial<<<grid_size, BLOCK_SIZE>>>(
      paramb,
      annmb,
      N,
      N1,
      N2,
      box,
      nep_data.NN_radial.data(),
      nep_data.NL_radial.data(),
      type.data(),
      position_per_atom.data(),
      position_per_atom.data() + N,
      position_per_atom.data() + N * 2,
      nep_data.charge_derivative.data(),
      nep_data.bec.data());
    GPU_CHECK_KERNEL

    // get BEC (angular descriptor part)
    find_bec_angular<<<grid_size, BLOCK_SIZE>>>(
      paramb,
      annmb,
      N,
      N1,
      N2,
      box,
      nep_data.NN_angular.data(),
      nep_data.NL_angular.data(),
      type.data(),
      position_per_atom.data(),
      position_per_atom.data() + N,
      position_per_atom.data() + N * 2,
      nep_data.charge_derivative.data(),
      nep_data.sum_fxyz.data(),
      nep_data.bec.data());
    GPU_CHECK_KERNEL

    // scale q to q * sqrt(epsilon_inf)
    scale_bec<<<grid_size, BLOCK_SIZE>>>(
      N,
      annmb.sqrt_epsilon_inf,
      nep_data.bec.data());
    GPU_CHECK_KERNEL
  }

  if (use_pppm) {
    pppm.find_force(
      N,
      N1,
      N2,
      box,
      nep_data.charge,
      position_per_atom,
      nep_data.D_real,
      force_per_atom,
      virial_per_atom,
      potential_per_atom, nullptr, observer_pe.size() != 0);
  } else {
    ewald.find_force(
      N,
      N1,
      N2,
      box.cpu_h,
      nep_data.charge,
      position_per_atom,
      nep_data.D_real,
      force_per_atom,
      virial_per_atom,
      potential_per_atom);
  }

  if (paramb.charge_mode == 1) {
    if (flux.enabled && real_values.size() != size_t(N)) {
      real_values.resize(N);
      extrema.resize(N);
    }
    find_force_charge_real_space<false><<<grid_size, BLOCK_SIZE>>>(
      N,
      charge_para,
      N1,
      N2,
      box,
      nep_data.NN_radial.data(),
      nep_data.NL_radial.data(),
      nep_data.charge.data(),
      position_per_atom.data(),
      position_per_atom.data() + N,
      position_per_atom.data() + N * 2,
      force_per_atom.data(),
      force_per_atom.data() + N,
      force_per_atom.data() + N * 2,
      virial_per_atom.data(),
      potential_per_atom.data(),
      nep_data.D_real.data(), nullptr, nullptr, flux, 0, flux.enabled ? real_values.data() : nullptr,
      extrema.data());
    GPU_CHECK_KERNEL
  }

  if (flux.enabled && full_D.size() != size_t(N)) full_D.resize(N);
  // Preserve the unprojected potential for weighted charge derivatives.
  zero_mean_D_real<<<1, 1024>>>(N, nep_data.D_real.data(), flux.enabled ? full_D.data() : nullptr);
  GPU_CHECK_KERNEL

  if (flux.enabled) prepare_plane_flux(box, position_per_atom, force_per_atom);

  auto finish = [&](auto capture, auto observer) {
    constexpr bool Capture = decltype(capture)::value;
    constexpr bool Observer = decltype(observer)::value;
    find_force_radial<Capture, Observer><<<grid_size, BLOCK_SIZE>>>(
      paramb,
      annmb,
      N,
      N1,
      N2,
      box,
      nep_data.NN_radial.data(),
      nep_data.NL_radial.data(),
      type.data(),
      position_per_atom.data(),
      position_per_atom.data() + N,
      position_per_atom.data() + N * 2,
      nep_data.Fp.data(),
      nep_data.charge_derivative.data(),
      nep_data.D_real.data(),
      force_per_atom.data(),
      force_per_atom.data() + N,
      force_per_atom.data() + N * 2,
      virial_per_atom.data(), flux, Capture ? response.data() : nullptr);
    GPU_CHECK_KERNEL

    find_partial_force_angular<Capture, Observer><<<grid_size, BLOCK_SIZE>>>(
      paramb,
      annmb,
      N,
      N1,
      N2,
      box,
      nep_data.NN_angular.data(),
      nep_data.NL_angular.data(),
      type.data(),
      position_per_atom.data(),
      position_per_atom.data() + N,
      position_per_atom.data() + N * 2,
      nep_data.Fp.data(),
      nep_data.charge_derivative.data(),
      nep_data.D_real.data(),
      nep_data.sum_fxyz.data(),
      nep_data.f12x.data(),
      nep_data.f12y.data(),
      nep_data.f12z.data(), flux, Capture ? response.data() : nullptr);
    GPU_CHECK_KERNEL

    if (!Observer) find_properties_many_body(
      box,
      nep_data.NN_angular.data(),
      nep_data.NL_angular.data(),
      nep_data.f12x.data(),
      nep_data.f12y.data(),
      nep_data.f12z.data(),
      position_per_atom,
      force_per_atom,
      virial_per_atom);
    GPU_CHECK_KERNEL

    if (zbl.enabled) {
      find_force_ZBL<Capture, Observer><<<grid_size, BLOCK_SIZE>>>(
        paramb,
        N,
        zbl,
        N1,
        N2,
        box,
        nep_data.NN_angular.data(),
        nep_data.NL_angular.data(),
        type.data(),
        position_per_atom.data(),
        position_per_atom.data() + N,
        position_per_atom.data() + N * 2,
        force_per_atom.data(),
        force_per_atom.data() + N,
        force_per_atom.data() + N * 2,
        virial_per_atom.data(),
        potential_per_atom.data(), flux);
      GPU_CHECK_KERNEL
    }
  };
  if (!flux.enabled) finish(std::false_type{}, std::false_type{});
  else if (observer_pe.size()) finish(std::true_type{}, std::true_type{});
  else finish(std::true_type{}, std::false_type{});
}

// small box possibly used for active learning:
void InterfaceNEP_Charge::compute_small_box(
  Box& box,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position_per_atom,
  GPU_Vector<double>& potential_per_atom,
  GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& virial_per_atom)
{
  const int BLOCK_SIZE = 64;
  const int N = type.size();
  const int grid_size = (N2 - N1 - 1) / BLOCK_SIZE + 1;

  const int big_neighbor_size = 2000;
  const int size_x12 = type.size() * big_neighbor_size;

  find_neighbor_list_small_box<<<grid_size, BLOCK_SIZE>>>(
    paramb,
    N,
    N1,
    N2,
    box,
    ebox,
    type.data(),
    position_per_atom.data(),
    position_per_atom.data() + N,
    position_per_atom.data() + N * 2,
    small_box_data.NN_radial.data(),
    small_box_data.NL_radial.data(),
    small_box_data.NN_angular.data(),
    small_box_data.NL_angular.data(),
    small_box_data.r12.data(),
    small_box_data.r12.data() + size_x12,
    small_box_data.r12.data() + size_x12 * 2,
    small_box_data.r12.data() + size_x12 * 3,
    small_box_data.r12.data() + size_x12 * 4,
    small_box_data.r12.data() + size_x12 * 5);
  GPU_CHECK_KERNEL

  static int num_calls = 0;
  if (num_calls++ % 1000 == 0) {
    std::vector<int> cpu_NN_radial(type.size());
    std::vector<int> cpu_NN_angular(type.size());
    small_box_data.NN_radial.copy_to_host(cpu_NN_radial.data());
    small_box_data.NN_angular.copy_to_host(cpu_NN_angular.data());
    int radial_actual = 0;
    int angular_actual = 0;
    for (int n = 0; n < N; ++n) {
      if (radial_actual < cpu_NN_radial[n]) {
        radial_actual = cpu_NN_radial[n];
      }
      if (angular_actual < cpu_NN_angular[n]) {
        angular_actual = cpu_NN_angular[n];
      }
    }
    std::ofstream output_file("neighbor.out", std::ios_base::app);
    output_file << "Neighbor info at step " << num_calls - 1 << ": "
                << "radial(max=" << paramb.MN_radial << ",actual=" << radial_actual
                << "), angular(max=" << paramb.MN_angular << ",actual=" << angular_actual << ")."
                << std::endl;
    output_file.close();
  }

  find_descriptor_small_box<<<grid_size, BLOCK_SIZE>>>(
    paramb,
    annmb,
    N,
    N1,
    N2,
    small_box_data.NN_radial.data(),
    small_box_data.NL_radial.data(),
    small_box_data.NN_angular.data(),
    small_box_data.NL_angular.data(),
    type.data(),
    small_box_data.r12.data(),
    small_box_data.r12.data() + size_x12,
    small_box_data.r12.data() + size_x12 * 2,
    small_box_data.r12.data() + size_x12 * 3,
    small_box_data.r12.data() + size_x12 * 4,
    small_box_data.r12.data() + size_x12 * 5,
    potential_per_atom.data(),
    nep_data.Fp.data(),
    nep_data.charge.data(),
    nep_data.charge_derivative.data(),
    virial_per_atom.data(),
    nep_data.sum_fxyz.data());
  GPU_CHECK_KERNEL

  // enforce charge neutrality
  zero_total_charge<<<1, 1024>>>(N, nep_data.charge.data());
  GPU_CHECK_KERNEL

  if (need_bec) {
    // get BEC (the diagonal part)
    find_bec_diagonal<<<grid_size, BLOCK_SIZE>>>(
      N,
      nep_data.charge.data(),
      nep_data.bec.data());
    GPU_CHECK_KERNEL

    // get BEC (radial descriptor part)
    find_bec_radial_small_box<<<grid_size, BLOCK_SIZE>>>(
      paramb,
      annmb,
      N,
      N1,
      N2,
      small_box_data.NN_radial.data(),
      small_box_data.NL_radial.data(),
      type.data(),
      small_box_data.r12.data(),
      small_box_data.r12.data() + size_x12,
      small_box_data.r12.data() + size_x12 * 2,
      nep_data.charge_derivative.data(),
      nep_data.bec.data());
    GPU_CHECK_KERNEL

    // get BEC (angular descriptor part)
    find_bec_angular_small_box<<<grid_size, BLOCK_SIZE>>>(
      paramb,
      annmb,
      N,
      N1,
      N2,
      small_box_data.NN_angular.data(),
      small_box_data.NL_angular.data(),
      type.data(),
      small_box_data.r12.data() + size_x12 * 3,
      small_box_data.r12.data() + size_x12 * 4,
      small_box_data.r12.data() + size_x12 * 5,
      nep_data.charge_derivative.data(),
      nep_data.sum_fxyz.data(),
      nep_data.bec.data());
    GPU_CHECK_KERNEL

    // scale q to q * sqrt(epsilon_inf)
    scale_bec<<<grid_size, BLOCK_SIZE>>>(
      N,
      annmb.sqrt_epsilon_inf,
      nep_data.bec.data());
    GPU_CHECK_KERNEL
  }

  if (use_pppm) {
    pppm.find_force(
      N,
      N1,
      N2,
      box,
      nep_data.charge,
      position_per_atom,
      nep_data.D_real,
      force_per_atom,
      virial_per_atom,
      potential_per_atom);
  } else {
    ewald.find_force(
      N,
      N1,
      N2,
      box.cpu_h,
      nep_data.charge,
      position_per_atom,
      nep_data.D_real,
      force_per_atom,
      virial_per_atom,
      potential_per_atom);
  }

  if (paramb.charge_mode == 1) {
    find_force_charge_real_space_small_box<<<grid_size, BLOCK_SIZE>>>(
      N,
      charge_para,
      N1,
      N2,
      box,
      small_box_data.NN_radial.data(),
      small_box_data.NL_radial.data(),
      nep_data.charge.data(),
      small_box_data.r12.data(),
      small_box_data.r12.data() + size_x12,
      small_box_data.r12.data() + size_x12 * 2,
      force_per_atom.data(),
      force_per_atom.data() + N,
      force_per_atom.data() + N * 2,
      virial_per_atom.data(),
      potential_per_atom.data(),
      nep_data.D_real.data());
    GPU_CHECK_KERNEL
  }

  // Chain rule correction: D_real -= mean(D_real)
  zero_mean_D_real<<<1, 1024>>>(N, nep_data.D_real.data());
  GPU_CHECK_KERNEL

  find_force_radial_small_box<<<grid_size, BLOCK_SIZE>>>(
    paramb,
    annmb,
    N,
    N1,
    N2,
    small_box_data.NN_radial.data(),
    small_box_data.NL_radial.data(),
    type.data(),
    small_box_data.r12.data(),
    small_box_data.r12.data() + size_x12,
    small_box_data.r12.data() + size_x12 * 2,
    nep_data.Fp.data(),
    nep_data.charge_derivative.data(),
    nep_data.D_real.data(),
    force_per_atom.data(),
    force_per_atom.data() + N,
    force_per_atom.data() + N * 2,
    virial_per_atom.data());
  GPU_CHECK_KERNEL

  find_force_angular_small_box<<<grid_size, BLOCK_SIZE>>>(
    paramb,
    annmb,
    N,
    N1,
    N2,
    small_box_data.NN_angular.data(),
    small_box_data.NL_angular.data(),
    type.data(),
    small_box_data.r12.data() + size_x12 * 3,
    small_box_data.r12.data() + size_x12 * 4,
    small_box_data.r12.data() + size_x12 * 5,
    nep_data.Fp.data(),
    nep_data.charge_derivative.data(),
    nep_data.D_real.data(),
    nep_data.sum_fxyz.data(),
    force_per_atom.data(),
    force_per_atom.data() + N,
    force_per_atom.data() + N * 2,
    virial_per_atom.data());
  GPU_CHECK_KERNEL

  if (zbl.enabled) {
    find_force_ZBL_small_box<<<grid_size, BLOCK_SIZE>>>(
      paramb,
      N,
      zbl,
      N1,
      N2,
      small_box_data.NN_angular.data(),
      small_box_data.NL_angular.data(),
      type.data(),
      small_box_data.r12.data() + size_x12 * 3,
      small_box_data.r12.data() + size_x12 * 4,
      small_box_data.r12.data() + size_x12 * 5,
      force_per_atom.data(),
      force_per_atom.data() + N,
      force_per_atom.data() + N * 2,
      virial_per_atom.data(),
      potential_per_atom.data());
    GPU_CHECK_KERNEL
  }
}

static bool get_expanded_box(const double rc, const Box& box, InterfaceNEP_Charge::ExpandedBox& ebox)
{
  double volume = box.get_volume();
  double thickness_x = volume / box.get_area(0);
  double thickness_y = volume / box.get_area(1);
  double thickness_z = volume / box.get_area(2);
  ebox.num_cells[0] = box.pbc_x ? int(ceil(2.0 * rc / thickness_x)) : 1;
  ebox.num_cells[1] = box.pbc_y ? int(ceil(2.0 * rc / thickness_y)) : 1;
  ebox.num_cells[2] = box.pbc_z ? int(ceil(2.0 * rc / thickness_z)) : 1;

  bool is_small_box = false;
  if (box.pbc_x && thickness_x <= 2.5 * (rc + 1.0)) {
    is_small_box = true;
  }
  if (box.pbc_y && thickness_y <= 2.5 * (rc + 1.0)) {
    is_small_box = true;
  }
  if (box.pbc_z && thickness_z <= 2.5 * (rc + 1.0)) {
    is_small_box = true;
  }

  if (is_small_box) {
    if (thickness_x > 10 * rc || thickness_y > 10 * rc || thickness_z > 10 * rc) {
      std::cout << "Error:\n"
                << "    The box has\n"
                << "        a thickness < 2.5 radial cutoffs in a periodic direction.\n"
                << "        and a thickness > 10 radial cutoffs in another direction.\n"
                << "    Please increase the periodic direction(s).\n";
      exit(1);
    }

    ebox.h[0] = box.cpu_h[0] * ebox.num_cells[0];
    ebox.h[3] = box.cpu_h[3] * ebox.num_cells[0];
    ebox.h[6] = box.cpu_h[6] * ebox.num_cells[0];
    ebox.h[1] = box.cpu_h[1] * ebox.num_cells[1];
    ebox.h[4] = box.cpu_h[4] * ebox.num_cells[1];
    ebox.h[7] = box.cpu_h[7] * ebox.num_cells[1];
    ebox.h[2] = box.cpu_h[2] * ebox.num_cells[2];
    ebox.h[5] = box.cpu_h[5] * ebox.num_cells[2];
    ebox.h[8] = box.cpu_h[8] * ebox.num_cells[2];

    ebox.h[9] = ebox.h[4] * ebox.h[8] - ebox.h[5] * ebox.h[7];
    ebox.h[10] = ebox.h[2] * ebox.h[7] - ebox.h[1] * ebox.h[8];
    ebox.h[11] = ebox.h[1] * ebox.h[5] - ebox.h[2] * ebox.h[4];
    ebox.h[12] = ebox.h[5] * ebox.h[6] - ebox.h[3] * ebox.h[8];
    ebox.h[13] = ebox.h[0] * ebox.h[8] - ebox.h[2] * ebox.h[6];
    ebox.h[14] = ebox.h[2] * ebox.h[3] - ebox.h[0] * ebox.h[5];
    ebox.h[15] = ebox.h[3] * ebox.h[7] - ebox.h[4] * ebox.h[6];
    ebox.h[16] = ebox.h[1] * ebox.h[6] - ebox.h[0] * ebox.h[7];
    ebox.h[17] = ebox.h[0] * ebox.h[4] - ebox.h[1] * ebox.h[3];
    double det = ebox.h[0] * (ebox.h[4] * ebox.h[8] - ebox.h[5] * ebox.h[7]) +
                 ebox.h[1] * (ebox.h[5] * ebox.h[6] - ebox.h[3] * ebox.h[8]) +
                 ebox.h[2] * (ebox.h[3] * ebox.h[7] - ebox.h[4] * ebox.h[6]);
    for (int n = 9; n < 18; n++) {
      ebox.h[n] /= det;
    }
  }

  return is_small_box;
}

bool InterfaceNEP_Charge::uses_large_box_for_interface_flux(const Box& box) const
{
  ExpandedBox expanded;
  return !get_expanded_box(paramb.rc_radial, box, expanded);
}

double InterfaceNEP_Charge::get_interface_plane_flux_cutoff() const
{
  return std::max(std::max(paramb.rc_radial, paramb.rc_angular), zbl.enabled ? zbl.rc_outer : 0.0f);
}

void InterfaceNEP_Charge::compute_plane_flux_only(
  Box& box, const GPU_Vector<int>& type, const GPU_Vector<double>& position)
{
  const size_t n = type.size();
  if (observer_pe.size() != n) {
    observer_pe.resize(n);
    observer_force.resize(3*n);
    observer_virial.resize(9*n);
  }
  observer_pe.fill(0.0);
  observer_force.fill(0.0);
  observer_virial.fill(0.0);
  compute_large_box(box, type, position, observer_pe, observer_force, observer_virial);
}

void InterfaceNEP_Charge::compute(
  Box& box,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position_per_atom,
  GPU_Vector<double>& potential_per_atom,
  GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& virial_per_atom)
{
  if (!box.pbc_x || !box.pbc_y || !box.pbc_z) {
    PRINT_INPUT_ERROR("Cannot use non-periodic boundaries for qNEP models.");
  }

  const bool is_small_box = get_expanded_box(paramb.rc_radial, box, ebox);
  if (distributed()) {
    if (is_small_box || N1 != 0 || N2 != int(type.size()) || type.size() != nep_data.charge.size())
      PRINT_INPUT_ERROR("Distributed qNEP needs a full large periodic box with fixed atom count.");
    compute_domains(box, type, position_per_atom, potential_per_atom, force_per_atom, virial_per_atom);
    return;
  }
  if (is_small_box) {
    // update small_box_data
    const int current_num_atoms = type.size();
    if (small_box_data.NN_radial.size() != current_num_atoms) {
      const int big_neighbor_size = 2000;
      const int size_x12 = current_num_atoms * big_neighbor_size;

      small_box_data.NN_radial.resize(current_num_atoms);
      small_box_data.NL_radial.resize(size_x12);
      small_box_data.NN_angular.resize(current_num_atoms);
      small_box_data.NL_angular.resize(size_x12);
      small_box_data.r12.resize(size_x12 * 6);
    }
    compute_small_box(
      box, type, position_per_atom, potential_per_atom, force_per_atom, virial_per_atom);
  } else {
    compute_large_box(
      box, type, position_per_atom, potential_per_atom, force_per_atom, virial_per_atom);
  }
  if (has_dftd3) {
    dftd3.compute(
      box, type, position_per_atom, potential_per_atom, force_per_atom, virial_per_atom);
  }
}

const GPU_Vector<int>& InterfaceNEP_Charge::get_NN_radial_ptr() { return nep_data.NN_radial; }

const GPU_Vector<int>& InterfaceNEP_Charge::get_NL_radial_ptr() { return nep_data.NL_radial; }

GPU_Vector<float>& InterfaceNEP_Charge::get_charge_reference() { return nep_data.charge; }

GPU_Vector<float>& InterfaceNEP_Charge::get_bec_reference() { return nep_data.bec; }
