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
The neuroevolution potential (NEP)
Ref: Zheyong Fan et al., Neuroevolution machine learning potentials:
Combining high accuracy and low cost in atomistic simulations and application to
heat transport, Phys. Rev. B. 104, 104309 (2021).
------------------------------------------------------------------------------*/

#include "neighbor_capacity.cuh"
#include "neighbor.cuh"
#include "nep_charge.cuh"
#include "nep_charge_small_box.cuh"
#include "utilities/common.cuh"
#include "utilities/compact_nep.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/nep_parameters.cuh"
#include "utilities/nep_utilities.cuh"
#include "nep_q222.cuh"
#include "utilities/read_file.cuh"
#include "utilities/run_input.cuh"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

const std::string ELEMENTS[NUM_ELEMENTS] = {
  "H",  "He", "Li", "Be", "B",  "C",  "N",  "O",  "F",  "Ne", "Na", "Mg", "Al", "Si", "P",  "S",
  "Cl", "Ar", "K",  "Ca", "Sc", "Ti", "V",  "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge",
  "As", "Se", "Br", "Kr", "Rb", "Sr", "Y",  "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
  "In", "Sn", "Sb", "Te", "I",  "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd",
  "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W",  "Re", "Os", "Ir", "Pt", "Au", "Hg",
  "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U",  "Np", "Pu"};

void NEP_Charge::check_ewald_pppm(const RunInput& run_input)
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

void NEP_Charge::check_need_bec(const RunInput& run_input)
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
  // PPPM uses the same per-atom path for local energy and virial.
  for (const auto& line : run_input.lines()) {
    const std::vector<std::string>& tokens = line.tokens;
    if (tokens.empty()) {
      continue;
    }
    if (
      tokens[0] == "compute_local_flux_series" ||
      tokens[0] == "compute_interface_profile" || tokens[0] == "dump_shock_nemd" ||
      tokens[0] == "compute_hac" || tokens[0] == "compute_hnemd" ||
      tokens[0] == "compute_hnemdec" || tokens[0] == "compute_shc" ||
      tokens[0] == "compute_gkma" || tokens[0] == "compute_hnema") {
      return true;
    }
    if (tokens[0] == "compute") {
      for (const auto& token : tokens) {
        if (token == "virial" || token == "jp" || token == "potential" || token == "jk") {
          return true;
        }
      }
    }
    if (tokens[0] == "dump_xyz" || tokens[0] == "dump_netcdf") {
      for (const auto& token : tokens) {
        if (token == "virial" || token == "potential") {
          return true;
        }
      }
    }
    if (tokens[0] == "compute_chunk") {
      for (const auto& token : tokens) {
        if (token == "interface") return true;
      }
    }
  }
  return false;
}

void NEP_Charge::initialize_dftd3(const RunInput& run_input)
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

NEP_Charge::NEP_Charge(
  const char* file_potential, const int num_atoms, const RunInput& run_input)
{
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
  if (paramb.n_max_radial < 0 || paramb.n_max_radial >= MAX_NUM_N ||
      paramb.n_max_angular < 0 || paramb.n_max_angular >= MAX_NUM_N)
    PRINT_INPUT_ERROR("qNEP n_max exceeds the supported channel range.");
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
  if (paramb.basis_size_radial < 0 || paramb.basis_size_radial >= MAX_NUM_N ||
      paramb.basis_size_angular < 0 || paramb.basis_size_angular >= MAX_NUM_N)
    PRINT_INPUT_ERROR("qNEP basis_size exceeds the supported polynomial range.");
  printf("    basis_size_radial = %d.\n", paramb.basis_size_radial);
  printf("    basis_size_angular = %d.\n", paramb.basis_size_angular);

  // l_max
  tokens = get_tokens(input);
  if (tokens.size() < 4) {
    std::cout << "This line should be l_max l_max_3body has_q_222 has_q_1111 [has_q_112] [has_q_123] [has_q_233] [has_q_134]." << std::endl;
    exit(1);
  }

  paramb.L_max = get_int_from_token(tokens[1], __FILE__, __LINE__);
  if (paramb.L_max < 0 || paramb.L_max > 8)
    PRINT_INPUT_ERROR("qNEP l_max exceeds the supported harmonic range.");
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
  if (annmb.dim > MAX_DIM || paramb.dim_angular > MAX_DIM_ANGULAR)
    PRINT_INPUT_ERROR("qNEP descriptor dimensions exceed the kernel limits.");
  if (paramb.n_max_radial == paramb.n_max_angular &&
      paramb.L_max == 4 && paramb.num_L == 5 &&
      (paramb.n_max_radial == 6 ||
       (paramb.n_max_radial == 8 && paramb.has_q_222))) {
    compact_n_max = paramb.n_max_radial;
  }
  if (compact_n_max > 0) {
    const char* bead_batch = std::getenv("GPUMD_PIMD_BEAD_BATCH");
    const bool is_pimd_run = run_input.contains("pimd_batch") ||
      (bead_batch && std::strcmp(bead_batch, "0") != 0) ||
      [&]() {
        for (const auto& line : run_input.lines()) {
          if (line.tokens.size() >= 2 && line.tokens[0] == "ensemble" &&
              (line.tokens[1].rfind("pimd", 0) == 0 ||
               line.tokens[1].rfind("rpmd", 0) == 0 ||
               line.tokens[1].rfind("trpmd", 0) == 0)) return true;
        }
        return false;
      }();
    if (is_pimd_run)
      printf("    PIMD qNEP %d-dimensional compact model enabled (basis %d %d).\n",
             annmb.dim, paramb.basis_size_radial, paramb.basis_size_angular);
  }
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
  need_peratom_virial_ = check_need_peratom_virial(run_input);
  if (use_pppm) {
    pppm.initialize(charge_para.alpha, need_peratom_virial_, pppm_spacing);
  } else {
    ewald.initialize(charge_para.alpha);
  }
  charge_para.two_alpha_over_sqrt_pi = 2.0f * charge_para.alpha / sqrt(float(PI));
  charge_para.A = erfc(float(PI)) / (paramb.rc_radial * paramb.rc_radial);
  charge_para.A += charge_para.two_alpha_over_sqrt_pi * exp(-float(PI * PI)) / paramb.rc_radial;
  charge_para.B = - erfc(float(PI)) / paramb.rc_radial - charge_para.A * paramb.rc_radial;
  check_nep_index_range(num_atoms, annmb.dim, paramb);
  nep_data.D_real.resize(num_atoms);
  nep_data.charge.resize(num_atoms);
  nep_data.charge_derivative.resize(num_atoms * annmb.dim);
  if (need_bec) {
    nep_data.bec.resize(num_atoms * 9);
  }

  nep_data.f12x.resize(1);
  nep_data.f12y.resize(1);
  nep_data.f12z.resize(1);
  nep_data.NN_radial.resize(num_atoms);
  nep_data.NL_radial.resize(size_t(num_atoms) * paramb.MN_radial);
  nep_data.NN_angular.resize(num_atoms);
  nep_data.NL_angular.resize(size_t(num_atoms) * paramb.MN_angular);
  nep_data.Fp.resize(num_atoms * annmb.dim);
  nep_data.sum_fxyz.resize(
    num_atoms * (paramb.n_max_angular + 1) * ((paramb.L_max + 1) * (paramb.L_max + 1) - 1));
  nep_data.neighbor_max.resize(2);
  neighbor_manager.initialize(rc, num_atoms, paramb.MN_radial);

  initialize_dftd3(run_input);
}

NEP_Charge::~NEP_Charge(void)
{
  // nothing
}

void NEP_Charge::update_potential(float* parameters, ANN& ann)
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

static __global__ void find_neighbor_list_large_box(
  NEP_Charge::ParaMB paramb,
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
  int* g_NL_angular)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x + N1;
  if (n1 >= N2) {
    return;
  }

  const Box& atom_box = get_atom_box(box, n1, N);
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
    apply_mic(atom_box, x12, y12, z12);
    float d12_square = x12 * x12 + y12 * y12 + z12 * z12;
    float rc_radial = paramb.rc_radial;
    float rc_angular = paramb.rc_angular;
    if (d12_square >= rc_radial * rc_radial) {
      continue;
    }
    check_neighbor_capacity(count_radial, paramb.MN_radial);
    g_NL_radial[static_cast<size_t>(count_radial++) * N + n1] = n2;
    if (d12_square < rc_angular * rc_angular) {
      check_neighbor_capacity(count_angular, paramb.MN_angular);
      g_NL_angular[static_cast<size_t>(count_angular++) * N + n1] = n2;
    }
  }

  g_NN_radial[n1] = count_radial;
  g_NN_angular[n1] = count_angular;
}

#if !defined(USE_HIP)
static __global__ void find_neighbor_list_compact_warp(
  NEP_Charge::ParaMB paramb, const int N, const Box box,
  const double* __restrict__ g_x, const double* __restrict__ g_y,
  const double* __restrict__ g_z, const int* __restrict__ g_NN_global,
  const int* __restrict__ g_NL_global, int* g_NN_radial, int* g_NL_radial,
  int* g_NN_angular, int* g_NL_angular)
{
  const int lane = threadIdx.x % 32;
  // Even and odd lanes filter separate atoms; lane-prefix counts preserve candidate order.
  const int group = lane % 2;
  const int neighbor_lane = lane / 2;
  const int n1 = blockIdx.x * 8 + (threadIdx.x / 32) * 2 + group;
  const unsigned int mask = 0x55555555u << group;
  const unsigned int active = __ballot_sync(0xffffffffu, n1 < N);
  if (n1 >= N) return;
  const Box& atom_box = get_atom_box(box, n1, N);
  const double x1 = g_x[n1], y1 = g_y[n1], z1 = g_z[n1];
  const int neighbors = g_NN_global[n1];
  int count_radial = 0, count_angular = 0;
  for (int base = 0; __any_sync(active, base < neighbors); base += 16) {
    const int i1 = base + neighbor_lane;
    int n2 = 0;
    bool radial = false, angular = false;
    if (i1 < neighbors) {
      n2 = g_NL_global[n1 + size_t(N) * i1];
      float x12 = g_x[n2] - x1;
      float y12 = g_y[n2] - y1;
      float z12 = g_z[n2] - z1;
      apply_mic(atom_box, x12, y12, z12);
      float d12_square = x12 * x12 + y12 * y12 + z12 * z12;
      float rc_radial = paramb.rc_radial;
      float rc_angular = paramb.rc_angular;
      radial = !(d12_square >= rc_radial * rc_radial);
      angular = radial && d12_square < rc_angular * rc_angular;
    }
    const unsigned int radial_mask = __ballot_sync(active, radial) & mask;
    const unsigned int angular_mask = __ballot_sync(active, angular) & mask;
    const unsigned int lower = (1u << lane) - 1u;
    if (radial) {
      const int index = count_radial + __popc(radial_mask & lower);
      check_neighbor_capacity(index, paramb.MN_radial);
      g_NL_radial[static_cast<size_t>(index) * N + n1] = n2;
    }
    if (angular) {
      const int index = count_angular + __popc(angular_mask & lower);
      check_neighbor_capacity(index, paramb.MN_angular);
      g_NL_angular[static_cast<size_t>(index) * N + n1] = n2;
    }
    count_radial += __popc(radial_mask);
    count_angular += __popc(angular_mask);
  }
  if (neighbor_lane == 0) {
    g_NN_radial[n1] = count_radial;
    g_NN_angular[n1] = count_angular;
  }
}
#endif

template <int fixed_dim>
static __device__ __forceinline__ void descriptor_ann(
  NEP_Charge::ANN annmb, const int N, const int n1, const int t1,
  float* q, double* g_pe, float* g_Fp, float* g_charge,
  float* g_charge_derivative)
{
  const int dim = fixed_dim ? fixed_dim : annmb.dim;
  // normalize descriptor
  for (int d = 0; d < dim; ++d) {
    q[d] = q[d] * annmb.q_scaler[d];
  }

  float F = 0.0f, Fp[fixed_dim ? fixed_dim : MAX_DIM] = {0.0f};
  float charge = 0.0f;
  float charge_derivative[fixed_dim ? fixed_dim : MAX_DIM] = {0.0f};

  apply_ann_one_layer_charge(
    dim,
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

  if (g_pe) g_pe[n1] += F;
  g_charge[n1] = charge;

  for (int d = 0; d < dim; ++d) {
    g_Fp[d * N + n1] = Fp[d] * annmb.q_scaler[d];
    g_charge_derivative[d * N + n1] = charge_derivative[d] * annmb.q_scaler[d];
  }
}

template <int fixed_n_max, int radial_basis, bool images = false>
static __global__ void find_descriptor_radial(
  NEP_Charge::ParaMB paramb,
  NEP_Charge::ANN annmb,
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
  float* g_Fp,
  const float* image_delta = nullptr, size_t slots = 0)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x + N1;
  constexpr bool compact = fixed_n_max != 0;
  const int n_max_radial = compact ? fixed_n_max : paramb.n_max_radial;
  const int basis_radial = radial_basis >= 0 ? radial_basis : paramb.basis_size_radial;
  const int stride_k = basis_radial + 1;
  const int srad_rows = paramb.num_types * stride_k;
  extern __shared__ float s_rad[];
  const bool use_srad = size_t(blockDim.x) * srad_rows * sizeof(float) <= 32 * 1024;
  if (n1 >= N2) return;
  const Box& atom_box = get_atom_box(box, n1, N);
  const int t1 = g_type[n1];
  const double x1 = images ? 0.0 : g_x[n1];
  const double y1 = images ? 0.0 : g_y[n1];
  const double z1 = images ? 0.0 : g_z[n1];
  const float rc = paramb.rc_radial;
  const float rcinv = 1.0f / rc;
  const int nn = g_NN[n1];
  if (use_srad) {
    for (int idx = 0; idx < srad_rows; ++idx) {
      s_rad[idx * blockDim.x + threadIdx.x] = 0.0f;
    }
    for (int i1 = 0; i1 < nn; ++i1) {
      const int n2 = g_NL[n1 + size_t(N) * i1];
      const size_t index = size_t(i1) * N + n1;
      float x12 = images ? image_delta[index + 0 * slots] : g_x[n2] - x1;
      float y12 = images ? image_delta[index + 1 * slots] : g_y[n2] - y1;
      float z12 = images ? image_delta[index + 2 * slots] : g_z[n2] - z1;
      if (!images) apply_mic(atom_box, x12, y12, z12);
      const float d12 = sqrt(x12 * x12 + y12 * y12 + z12 * z12);
      float fc12;
      find_fc(rc, rcinv, d12, fc12);
      float fn12[MAX_NUM_N];
      find_fn(basis_radial, rcinv, d12, fc12, fn12);
      const int base = g_type[n2] * stride_k;
      for (int k = 0; k <= basis_radial; ++k) {
        s_rad[(base + k) * blockDim.x + threadIdx.x] += fn12[k];
      }
    }
    for (int n = 0; n <= n_max_radial; ++n) {
      float q_n = 0.0f;
      for (int t2 = 0; t2 < paramb.num_types; ++t2) {
        const int base = t2 * stride_k;
        for (int k = 0; k <= basis_radial; ++k) {
          const int c_index = get_c_index(
            t1 * paramb.num_types + t2, n, k, n_max_radial, basis_radial);
          q_n += s_rad[(base + k) * blockDim.x + threadIdx.x] * annmb.c_type_pair[c_index];
        }
      }
      g_Fp[n * N + n1] = q_n;
    }
  } else {
    float q[compact ? fixed_n_max + 1 : MAX_NUM_N] = {0.0f};
    for (int i1 = 0; i1 < nn; ++i1) {
      const int n2 = g_NL[n1 + size_t(N) * i1];
      const size_t index = size_t(i1) * N + n1;
      float x12 = images ? image_delta[index + 0 * slots] : g_x[n2] - x1;
      float y12 = images ? image_delta[index + 1 * slots] : g_y[n2] - y1;
      float z12 = images ? image_delta[index + 2 * slots] : g_z[n2] - z1;
      if (!images) apply_mic(atom_box, x12, y12, z12);
      const float d12 = sqrt(x12 * x12 + y12 * y12 + z12 * z12);
      float fc12;
      const int t2 = g_type[n2];
      find_fc(rc, rcinv, d12, fc12);
      float fn12[MAX_NUM_N];
      find_fn(basis_radial, rcinv, d12, fc12, fn12);
      for (int n = 0; n <= n_max_radial; ++n) {
        float gn12 = 0.0f;
        for (int k = 0; k <= basis_radial; ++k) {
          const int c_index = get_c_index(
            t1 * paramb.num_types + t2, n, k, n_max_radial, basis_radial);
          gn12 += fn12[k] * annmb.c_type_pair[c_index];
        }
        q[n] += gn12;
      }
    }
    for (int d = 0; d <= n_max_radial; ++d) g_Fp[d * N + n1] = q[d];
  }
}

template <int fixed_n_max, int angular_basis, int W, int group, bool images = false>
static __global__ void find_descriptor_angular_compact(
  NEP_Charge::ParaMB paramb,
  NEP_Charge::ANN annmb,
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
  float* g_Fp,
  float* g_sum_fxyz,
  const float* image_delta = nullptr, size_t slots = 0)
{
  const int tx = threadIdx.x;
  const int wy = threadIdx.y;
  const int n1 = blockIdx.x * 32 + tx + N1;
  const bool valid = n1 < N2;
  const int basis_angular = angular_basis >= 0 ? angular_basis : paramb.basis_size_angular;
  const int stride_k = basis_angular + 1;
  extern __shared__ float smem[];
  float* s_Y = smem;                              // W * 24 * 32
  float* s_fn = s_Y + W * 24 * 32;                // W * stride_k * 32
  int* s_t2 = reinterpret_cast<int*>(s_fn + W * stride_k * 32); // W * 32

  const int nn = valid ? g_NN_angular[n1] : 0;
  int max_nn = nn;
#if !defined(USE_HIP)
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    max_nn = max(max_nn, __shfl_xor_sync(0xffffffffu, max_nn, offset));
  }
#else
  for (int offset = 16; offset > 0; offset >>= 1) {
    max_nn = max(max_nn, __shfl_xor(max_nn, offset));
  }
#endif

  const Box& atom_box = valid ? get_atom_box(box, n1, N) : box;
  const int t1 = valid ? g_type[n1] : 0;
  const double x1 = (valid && !images) ? g_x[n1] : 0.0;
  const double y1 = (valid && !images) ? g_y[n1] : 0.0;
  const double z1 = (valid && !images) ? g_z[n1] : 0.0;
  const float rc = paramb.rc_angular;
  const float rcinv = 1.0f / rc;

  const int base_n = wy * group;
  float sums[group][24] = {};

  for (int base = 0; base < max_nn; base += W) {
    const int i1 = base + wy;
    if (valid && i1 < nn) {
      const size_t index = size_t(i1) * N + n1;
      const int n2 = g_NL_angular[index];
      float x12 = images ? image_delta[index + 3 * slots] : g_x[n2] - x1;
      float y12 = images ? image_delta[index + 4 * slots] : g_y[n2] - y1;
      float z12 = images ? image_delta[index + 5 * slots] : g_z[n2] - z1;
      if (!images) apply_mic(atom_box, x12, y12, z12);
      const float d12 = sqrt(x12 * x12 + y12 * y12 + z12 * z12);
      float fc12;
      find_fc(rc, rcinv, d12, fc12);
      float fn12[MAX_NUM_N];
      find_fn(basis_angular, rcinv, d12, fc12, fn12);
      float Y[24] = {};
      accumulate_s(4, d12, x12, y12, z12, 1.0f, Y);
      s_t2[wy * 32 + tx] = g_type[n2];
      for (int k = 0; k <= basis_angular; ++k) {
        s_fn[(wy * stride_k + k) * 32 + tx] = fn12[k];
      }
#pragma unroll
      for (int a = 0; a < 24; ++a) {
        s_Y[(wy * 24 + a) * 32 + tx] = Y[a];
      }
    }
    __syncthreads();
    if (valid) {
      for (int w = 0; w < W; ++w) {
        if (base + w >= nn) break;
        const int t2 = s_t2[w * 32 + tx];
        const int pair = t1 * paramb.num_types + t2;
#pragma unroll
        for (int j = 0; j < group; ++j) {
          const int n = base_n + j;
          if (n > fixed_n_max) continue;
          float gn12 = 0.0f;
          for (int k = 0; k <= basis_angular; ++k) {
            const int c_index = get_c_index(
              pair, n, k, fixed_n_max, basis_angular, paramb.num_c_radial);
            gn12 += s_fn[(w * stride_k + k) * 32 + tx] * annmb.c_type_pair[c_index];
          }
#pragma unroll
          for (int a = 0; a < 24; ++a) {
            sums[j][a] += gn12 * s_Y[(w * 24 + a) * 32 + tx];
          }
        }
      }
    }
    __syncthreads();
  }

  if (!valid) return;
  const int n_max_radial = paramb.n_max_radial;
#pragma unroll
  for (int j = 0; j < group; ++j) {
    const int n = base_n + j;
    if (n > fixed_n_max) continue;
    float* s = sums[j];
    float q_local[5] = {};
    find_q(
      4,
      fixed_n_max == 8 ? 1 : paramb.has_q_222,
      fixed_n_max == 8 ? 0 : paramb.has_q_1111,
      fixed_n_max == 8 ? 0 : paramb.has_q_112,
      fixed_n_max == 8 ? 0 : paramb.has_q_123,
      fixed_n_max == 8 ? 0 : paramb.has_q_233,
      fixed_n_max == 8 ? 0 : paramb.has_q_134,
      1, 0, s, q_local);
    for (int l = 0; l < 5; ++l) {
      const int d = n_max_radial + 1 + l * (fixed_n_max + 1) + n;
      g_Fp[d * N + n1] = q_local[l];
    }
    for (int abc = 0; abc < 24; ++abc) {
      g_sum_fxyz[(n * 24 + abc) * N + n1] = s[abc];
    }
  }
}

template <int fixed_n_max, int radial_basis, int angular_basis, bool images = false>
static __global__ void find_descriptor(
  NEP_Charge::ParaMB paramb,
  NEP_Charge::ANN annmb,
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
  float* g_Fp,
  float* g_sum_fxyz,
  const float* image_delta = nullptr, size_t slots = 0)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x + N1;
  if (n1 < N2) {
    constexpr bool compact = fixed_n_max != 0;
    const int n_max_radial = compact ? fixed_n_max : paramb.n_max_radial;
    const int basis_radial = radial_basis >= 0 ? radial_basis : paramb.basis_size_radial;
    const int n_max_angular = compact ? fixed_n_max : paramb.n_max_angular;
    const int basis_angular = compact && angular_basis >= 0 ? angular_basis : paramb.basis_size_angular;
    const int L_max = compact ? 4 : paramb.L_max;
    const int num_abc = (L_max + 1) * (L_max + 1) - 1;
    const Box& atom_box = get_atom_box(box, n1, N);
    int t1 = g_type[n1];
    double x1 = images ? 0.0 : g_x[n1];
    double y1 = images ? 0.0 : g_y[n1];
    double z1 = images ? 0.0 : g_z[n1];
    float q[compact ? fixed_n_max + 1 : MAX_NUM_N] = {0.0f};

    constexpr bool split_radial = !images && fixed_n_max == 8;
    // Plane zero handles radial features, the other planes own angular channels.
    if (!split_radial && blockIdx.y == 0) {
      for (int i1 = 0; i1 < g_NN[n1]; ++i1) {
        int n2 = g_NL[n1 + size_t(N) * i1];
        const size_t index = size_t(i1) * N + n1;
        float x12 = images ? image_delta[index + 0 * slots] : g_x[n2] - x1;
        float y12 = images ? image_delta[index + 1 * slots] : g_y[n2] - y1;
        float z12 = images ? image_delta[index + 2 * slots] : g_z[n2] - z1;
        if (!images) apply_mic(atom_box, x12, y12, z12);
        float d12 = sqrt(x12 * x12 + y12 * y12 + z12 * z12);
        float fc12;
        int t2 = g_type[n2];
        float rc = paramb.rc_radial;
        float rcinv = 1.0f / rc;
        find_fc(rc, rcinv, d12, fc12);
        float fn12[MAX_NUM_N];

        find_fn(basis_radial, rcinv, d12, fc12, fn12);
        for (int n = 0; n <= n_max_radial; ++n) {
          float gn12 = 0.0f;
          for (int k = 0; k <= basis_radial; ++k) {
            int c_index = get_c_index(
              t1 * paramb.num_types + t2, n, k, n_max_radial, basis_radial);
            gn12 += fn12[k] * annmb.c_type_pair[c_index];
          }
          q[n] += gn12;
        }
      }

      for (int d = 0; d <= n_max_radial; ++d) g_Fp[d * N + n1] = q[d];
      return;
    }

    // get angular descriptors
    constexpr int group = fixed_n_max == 8 ? 3 : 1;
    const int base_n = (split_radial ? int(blockIdx.y) : int(blockIdx.y) - 1) * group;
    float sums[group][compact ? 24 : NUM_OF_ABC] = {};
    for (int i1 = 0; i1 < g_NN_angular[n1]; ++i1) {
      int n2 = g_NL_angular[n1 + size_t(N) * i1];
      const size_t index = size_t(i1) * N + n1;
      float x12 = images ? image_delta[index + 3 * slots] : g_x[n2] - x1;
      float y12 = images ? image_delta[index + 4 * slots] : g_y[n2] - y1;
      float z12 = images ? image_delta[index + 5 * slots] : g_z[n2] - z1;
      if (!images) apply_mic(atom_box, x12, y12, z12);
      float d12 = sqrt(x12 * x12 + y12 * y12 + z12 * z12);
      float fc12;
      int t2 = g_type[n2];
      float rc = paramb.rc_angular;
      float rcinv = 1.0f / rc;
      find_fc(rc, rcinv, d12, fc12);
      float fn12[MAX_NUM_N];
      find_fn(basis_angular, rcinv, d12, fc12, fn12);
#pragma unroll
      for (int j = 0; j < group; ++j) {
        float gn12 = 0.0f;
        for (int k = 0; k <= basis_angular; ++k) {
          int c_index = get_c_index(
            t1 * paramb.num_types + t2,
            base_n + j,
            k,
            n_max_angular,
            basis_angular,
            paramb.num_c_radial);
          gn12 += fn12[k] * annmb.c_type_pair[c_index];
        }
        accumulate_s(L_max, d12, x12, y12, z12, gn12, sums[j]);
      }
    }
#pragma unroll
    for (int j = 0; j < group; ++j) {
      int n = base_n + j;
      float* s = sums[j];
      float q_local[compact ? 5 : 14] = {}; // L <= 8 and up to six extra invariants.
      constexpr bool q222_only = fixed_n_max == 8;
      find_q(
        L_max, q222_only ? 1 : paramb.has_q_222, q222_only ? 0 : paramb.has_q_1111,
        q222_only ? 0 : paramb.has_q_112, q222_only ? 0 : paramb.has_q_123,
        q222_only ? 0 : paramb.has_q_233, q222_only ? 0 : paramb.has_q_134,
        1, 0, s, q_local);
      for (int l = 0; l < (compact ? 5 : paramb.num_L); ++l) {
        const int d = n_max_radial + 1 + l * (n_max_angular + 1) + n;
        g_Fp[d * N + n1] = q_local[l];
      }
      for (int abc = 0; abc < num_abc; ++abc) {
        g_sum_fxyz[(n * num_abc + abc) * N + n1] = s[abc];
      }
    }
  }
}

template <int dim>
static __global__ void descriptor_channels_ann(
  NEP_Charge::ANN annmb, int N, int N1, int N2, const int* g_type,
  double* g_pe, float* g_Fp, float* g_charge, float* g_charge_derivative)
{
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x + N1;
  const int d_max = dim ? dim : annmb.dim;
  const int n_neu = annmb.num_neurons1;
  if (n_neu <= 128 && d_max + 2 * n_neu <= 160) {
    extern __shared__ float smem[];
    float* s_q = smem;
    float* s_ge = s_q + d_max * blockDim.x;
    float* s_gq = s_ge + n_neu * blockDim.x;
    if (n1 >= N2) return;
    const int t1 = g_type[n1];
    const float* w0 = annmb.w0[t1];
    const float* b0 = annmb.b0[t1];
    const float* w1 = annmb.w1[t1];
    for (int d = 0; d < d_max; ++d) {
      s_q[d * blockDim.x + threadIdx.x] = g_Fp[d * N + n1] * annmb.q_scaler[d];
    }
    float F = 0.0f;
    float charge = 0.0f;
    for (int n = 0; n < n_neu; ++n) {
      float sum = 0.0f;
      const float* w0_row = w0 + n * d_max;
      for (int d = 0; d < d_max; ++d) {
        sum += w0_row[d] * s_q[d * blockDim.x + threadIdx.x];
      }
      const float x1 = tanh(sum - b0[n]);
      const float tanh_der = 1.0f - x1 * x1;
      const float w1_e = w1[n];
      const float w1_q = w1[n + n_neu];
      F += w1_e * x1;
      charge += w1_q * x1;
      s_ge[n * blockDim.x + threadIdx.x] = w1_e * tanh_der;
      s_gq[n * blockDim.x + threadIdx.x] = w1_q * tanh_der;
    }
    if (g_pe) g_pe[n1] += F - annmb.b1[0];
    g_charge[n1] = charge;
    for (int d = 0; d < d_max; ++d) {
      float fp_d = 0.0f;
      float cd_d = 0.0f;
      for (int n = 0; n < n_neu; ++n) {
        const float w = w0[n * d_max + d];
        fp_d += s_ge[n * blockDim.x + threadIdx.x] * w;
        cd_d += s_gq[n * blockDim.x + threadIdx.x] * w;
      }
      const float sc = annmb.q_scaler[d];
      g_Fp[d * N + n1] = fp_d * sc;
      g_charge_derivative[d * N + n1] = cd_d * sc;
    }
    return;
  }
  if (n1 < N2) {
    float q[dim ? dim : MAX_DIM];
    for (int d = 0; d < d_max; ++d) q[d] = g_Fp[d * N + n1];
    descriptor_ann<dim>(annmb, N, n1, g_type[n1], q, g_pe, g_Fp, g_charge, g_charge_derivative);
  }
}

static __global__ void zero_total_charge(
  const int N, float* g_charge, const int* lane_offsets = nullptr)
{
  int tid = threadIdx.x;
  const int start = lane_offsets ? lane_offsets[blockIdx.x] : blockIdx.x * N;
  const int count = lane_offsets ? (lane_offsets[blockIdx.x + 1] - start) : N;
  g_charge += start;
  int number_of_batches = (count - 1) / 1024 + 1;
  __shared__ float s_charge[1024];
  float charge = 0.0f;
  for (int batch = 0; batch < number_of_batches; ++batch) {
    int n = tid + batch * 1024;
    if (n < count) {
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
    if (n < count) {
      g_charge[n] -= s_charge[0] / count;
    }
  }
}


// Chain rule correction: zero_total_charge shifted q by -mean(q),
// so D_real must be shifted by -mean(D_real) for consistent forces.
// Uses double accumulator for numerical precision.
static __global__ void zero_mean_D_real(
  const int N, float* g_D_real, const int* lane_offsets = nullptr)
{
  int tid = threadIdx.x;
  const int start = lane_offsets ? lane_offsets[blockIdx.x] : blockIdx.x * N;
  const int count = lane_offsets ? (lane_offsets[blockIdx.x + 1] - start) : N;
  g_D_real += start;
  int number_of_batches = (count - 1) / 1024 + 1;
  __shared__ double s_sum[1024];
  double sum = 0.0;
  for (int batch = 0; batch < number_of_batches; ++batch) {
    int n = tid + batch * 1024;
    if (n < count) {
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

  float mean_D = (float)(s_sum[0] / count);
  for (int batch = 0; batch < number_of_batches; ++batch) {
    int n = tid + batch * 1024;
    if (n < count) {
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
  const NEP_Charge::ParaMB paramb,
  const NEP_Charge::ANN annmb,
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
    const Box& atom_box = get_atom_box(box, n1, N);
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
      apply_mic(atom_box, x12, y12, z12);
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
  NEP_Charge::ParaMB paramb,
  NEP_Charge::ANN annmb,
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

    const Box& atom_box = get_atom_box(box, n1, N);
    int t1 = g_type[n1];
    double x1 = g_x[n1];
    double y1 = g_y[n1];
    double z1 = g_z[n1];
    for (int i1 = 0; i1 < g_NN_angular[n1]; ++i1) {
      int n2 = g_NL_angular[n1 + size_t(N) * i1];
      float x12 = g_x[n2] - x1;
      float y12 = g_y[n2] - y1;
      float z12 = g_z[n2] - z1;
      apply_mic(atom_box, x12, y12, z12);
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

static __global__ void combine_radial_fp(
  int N, int N1, int N2, int n_radial, float* Fp, const float* charge_derivative, const float* D_real)
{
  int atom = blockIdx.x * blockDim.x + threadIdx.x + N1;
  if (atom < N2) {
    for (int n = 0; n < n_radial; ++n) {
      int index = atom + n * N;
      Fp[index] += charge_derivative[index] * D_real[atom];
    }
  }
}

template <int fixed_n_max, int fixed_basis>
static __global__ void build_radial_u(
  NEP_Charge::ParaMB paramb,
  NEP_Charge::ANN annmb,
  int N,
  const int* type,
  const float* fp,
  const float* charge_derivative,
  const float* D_real,
  float* u)
{
  int atom = blockIdx.x * blockDim.x + threadIdx.x;
  if (atom < N) {
    int ti = type[atom];
    const int n_max = fixed_n_max ? fixed_n_max : paramb.n_max_radial;
    const int basis = fixed_basis >= 0 ? fixed_basis : paramb.basis_size_radial;
    float corrected_fp[fixed_n_max ? fixed_n_max + 1 : MAX_NUM_N];
    for (int n = 0; n <= n_max; ++n) {
      int index = atom + n * N;
      corrected_fp[n] = fp[index] + charge_derivative[index] * D_real[atom];
    }
    for (int t = 0; t < paramb.num_types; ++t) {
      for (int k = 0; k <= basis; ++k) {
        double value = 0.0;
        for (int n = 0; n <= n_max; ++n) {
          int ci = get_c_index(ti * paramb.num_types + t, n, k, n_max, basis);
          value += double(corrected_fp[n]) * double(annmb.c_type_pair[ci]);
        }
        u[atom + size_t(N) * (t * (basis + 1) + k)] = value;
      }
    }
  }
}

template <int fixed_n_max, int fixed_basis, bool NeedVirial>
static __global__ void find_force_radial_warp(
  NEP_Charge::ParaMB paramb,
  const int N,
  const Box box,
  const int* __restrict__ g_NN,
  const int* __restrict__ g_NL,
  const int* __restrict__ g_type,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  const float* __restrict__ g_U,
  double* g_fx,
  double* g_fy,
  double* g_fz,
  double* g_virial)
{
  const int lane = threadIdx.x & 31;
  const int group = lane >> 4;          // 0 or 1 (contiguous 16-lane half-warp)
  const int neighbor_lane = lane & 15;  // 0..15
  const int atom_slot = (threadIdx.x >> 5) * 2 + group; // 0..7 in block of 128
  const int n1 = blockIdx.x * 8 + atom_slot;
  if (n1 >= N) return;

  const int basis_radial = fixed_basis >= 0 ? fixed_basis : paramb.basis_size_radial;
  const int stride_k = basis_radial + 1;
  const int u_rows = paramb.num_types * stride_k;
  extern __shared__ float s_U1[];
  const bool use_smem_u1 = u_rows <= 64;
  if (use_smem_u1) {
    for (int idx = neighbor_lane; idx < u_rows; idx += 16) {
      s_U1[atom_slot * u_rows + idx] = g_U[n1 + size_t(N) * idx];
    }
    __syncwarp();
  }

  const Box& atom_box = get_atom_box(box, n1, N);
  const int t1 = g_type[n1];
  const double x1 = g_x[n1];
  const double y1 = g_y[n1];
  const double z1 = g_z[n1];
  const int count = g_NN[n1];
  const float rc = paramb.rc_radial;
  const float rcinv = 1.0f / rc;

  double s_fx = 0.0, s_fy = 0.0, s_fz = 0.0;
  double s_sxx = 0.0, s_sxy = 0.0, s_sxz = 0.0;
  double s_syx = 0.0, s_syy = 0.0, s_syz = 0.0;
  double s_szx = 0.0, s_szy = 0.0, s_szz = 0.0;

  for (int i1 = neighbor_lane; i1 < count; i1 += 16) {
    const int n2 = g_NL[n1 + size_t(N) * i1];
    const int t2 = g_type[n2];
    float x12 = g_x[n2] - x1;
    float y12 = g_y[n2] - y1;
    float z12 = g_z[n2] - z1;
    apply_mic(atom_box, x12, y12, z12);
    const float d12 = sqrt(x12 * x12 + y12 * y12 + z12 * z12);
    const float d12inv = 1.0f / d12;
    float fc12, fcp12;
    find_fc_and_fcp(rc, rcinv, d12, fc12, fcp12);
    float fn12[MAX_NUM_N];
    float fnp12[MAX_NUM_N];
    find_fn_and_fnp(basis_radial, rcinv, d12, fc12, fcp12, fn12, fnp12);
    float gnp12 = 0.0f, gnp21 = 0.0f;
    const int u1_base = t2 * stride_k;
    const int u2_base = t1 * stride_k;
    for (int k = 0; k <= basis_radial; ++k) {
      const float u1_val = use_smem_u1
        ? s_U1[atom_slot * u_rows + u1_base + k]
        : g_U[n1 + size_t(N) * (u1_base + k)];
      gnp12 += fnp12[k] * u1_val;
      gnp21 += fnp12[k] * g_U[n2 + size_t(N) * (u2_base + k)];
    }
    const float tmp = (gnp12 + gnp21) * d12inv;
    s_fx += double(tmp * x12);
    s_fy += double(tmp * y12);
    s_fz += double(tmp * z12);
    if (NeedVirial) {
      const float tmp21 = -gnp21 * d12inv;
      const double f21x = double(tmp21 * x12);
      const double f21y = double(tmp21 * y12);
      const double f21z = double(tmp21 * z12);
      s_sxx += double(x12) * f21x;
      s_syy += double(y12) * f21y;
      s_szz += double(z12) * f21z;
      s_sxy += double(x12) * f21y;
      s_sxz += double(x12) * f21z;
      s_syx += double(y12) * f21x;
      s_syz += double(y12) * f21z;
      s_szx += double(z12) * f21x;
      s_szy += double(z12) * f21y;
    }
  }
#if !defined(USE_HIP)
#pragma unroll
  for (int offset = 8; offset > 0; offset >>= 1) {
    s_fx += __shfl_down_sync(0xffffffffu, s_fx, offset);
    s_fy += __shfl_down_sync(0xffffffffu, s_fy, offset);
    s_fz += __shfl_down_sync(0xffffffffu, s_fz, offset);
    if (NeedVirial) {
      s_sxx += __shfl_down_sync(0xffffffffu, s_sxx, offset);
      s_syy += __shfl_down_sync(0xffffffffu, s_syy, offset);
      s_szz += __shfl_down_sync(0xffffffffu, s_szz, offset);
      s_sxy += __shfl_down_sync(0xffffffffu, s_sxy, offset);
      s_sxz += __shfl_down_sync(0xffffffffu, s_sxz, offset);
      s_syz += __shfl_down_sync(0xffffffffu, s_syz, offset);
      s_syx += __shfl_down_sync(0xffffffffu, s_syx, offset);
      s_szx += __shfl_down_sync(0xffffffffu, s_szx, offset);
      s_szy += __shfl_down_sync(0xffffffffu, s_szy, offset);
    }
  }
#endif
  if (neighbor_lane == 0) {
    g_fx[n1] += s_fx;
    g_fy[n1] += s_fy;
    g_fz[n1] += s_fz;
    if (NeedVirial && g_virial) {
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
}

template <int fixed_n_max, bool contracted, int fixed_basis>
static __global__ void find_force_radial(
  NEP_Charge::ParaMB paramb,
  NEP_Charge::ANN annmb,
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
  const float* __restrict__ g_U,
  double* g_fx,
  double* g_fy,
  double* g_fz,
  double* g_virial)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x + N1;
  if (n1 < N2) {
    constexpr bool compact = fixed_n_max != 0;
    const int n_max_radial = compact ? fixed_n_max : paramb.n_max_radial;
    const int basis_radial = fixed_basis >= 0 ? fixed_basis : paramb.basis_size_radial;
    const Box& atom_box = get_atom_box(box, n1, N);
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
    float s_fx_first = 0.0f;
    float s_fy_first = 0.0f;
    float s_fz_first = 0.0f;
    float s_sxx_first = 0.0f;
    float s_sxy_first = 0.0f;
    float s_sxz_first = 0.0f;
    float s_syx_first = 0.0f;
    float s_syy_first = 0.0f;
    float s_syz_first = 0.0f;
    float s_szx_first = 0.0f;
    float s_szy_first = 0.0f;
    float s_szz_first = 0.0f;
    double x1 = g_x[n1];
    double y1 = g_y[n1];
    double z1 = g_z[n1];
    const int count = g_NN[n1];
    for (int part = 0; part < (contracted ? 2 : 1); ++part) {
      const int begin = part ? count / 2 : 0;
      const int end = contracted && part == 0 ? count / 2 : count;
      for (int i1 = begin; i1 < end; ++i1) {
        int n2 = g_NL[n1 + size_t(N) * i1];
        int t2 = g_type[n2];
        float x12 = g_x[n2] - x1;
        float y12 = g_y[n2] - y1;
        float z12 = g_z[n2] - z1;
        apply_mic(atom_box, x12, y12, z12);
        float r12[3] = {x12, y12, z12};
        float d12 = sqrt(r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2]);
        float d12inv = 1.0f / d12;
        float f12[3] = {0.0f};
        float f21[3] = {0.0f};
        float fc12, fcp12;
        float rc = paramb.rc_radial;
        float rcinv = 1.0f / rc;
        find_fc_and_fcp(rc, rcinv, d12, fc12, fcp12);
        float fn12[MAX_NUM_N];
        float fnp12[MAX_NUM_N];
        find_fn_and_fnp(basis_radial, rcinv, d12, fc12, fcp12, fn12, fnp12);
        if (contracted) {
          float gnp12 = 0.0f, gnp21 = 0.0f;
          for (int k = 0; k <= basis_radial; ++k) {
            gnp12 += fnp12[k] * g_U[n1 + size_t(N) * (t2 * (basis_radial + 1) + k)];
            gnp21 += fnp12[k] * g_U[n2 + size_t(N) * (t1 * (basis_radial + 1) + k)];
          }
          float tmp12 = gnp12 * d12inv;
          float tmp21 = gnp21 * d12inv;
          for (int d = 0; d < 3; ++d) {
            f12[d] += tmp12 * r12[d];
            f21[d] -= tmp21 * r12[d];
          }
        } else {
          for (int n = 0; n <= n_max_radial; ++n) {
            float gnp12 = 0.0f;
            float gnp21 = 0.0f;
            for (int k = 0; k <= basis_radial; ++k) {
              int c_index_12 = get_c_index(
                t1 * paramb.num_types + t2, n, k, n_max_radial, basis_radial);
              int c_index_21 = get_c_index(
                t2 * paramb.num_types + t1, n, k, n_max_radial, basis_radial);
              gnp12 += fnp12[k] * annmb.c_type_pair[c_index_12];
              gnp21 += fnp12[k] * annmb.c_type_pair[c_index_21];
            }
            float tmp12 = g_Fp[n1 + n * N];
            float tmp21 = g_Fp[n2 + n * N];
            tmp12 *= gnp12 * d12inv;
            tmp21 *= gnp21 * d12inv;
            for (int d = 0; d < 3; ++d) {
              f12[d] += tmp12 * r12[d];
              f21[d] -= tmp21 * r12[d];
            }
          }
        }
        s_fx += f12[0] - f21[0];
        s_fy += f12[1] - f21[1];
        s_fz += f12[2] - f21[2];
        if (g_virial) {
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
      }
      if (contracted && part == 0) {
        s_fx_first = s_fx; s_fx = 0.0f;
        s_fy_first = s_fy; s_fy = 0.0f;
        s_fz_first = s_fz; s_fz = 0.0f;
        s_sxx_first = s_sxx; s_sxx = 0.0f;
        s_sxy_first = s_sxy; s_sxy = 0.0f;
        s_sxz_first = s_sxz; s_sxz = 0.0f;
        s_syx_first = s_syx; s_syx = 0.0f;
        s_syy_first = s_syy; s_syy = 0.0f;
        s_syz_first = s_syz; s_syz = 0.0f;
        s_szx_first = s_szx; s_szx = 0.0f;
        s_szy_first = s_szy; s_szy = 0.0f;
        s_szz_first = s_szz; s_szz = 0.0f;
      }
    }
    if (contracted) {
      s_fx = s_fx_first + s_fx;
      s_fy = s_fy_first + s_fy;
      s_fz = s_fz_first + s_fz;
      s_sxx = s_sxx_first + s_sxx;
      s_sxy = s_sxy_first + s_sxy;
      s_sxz = s_sxz_first + s_sxz;
      s_syx = s_syx_first + s_syx;
      s_syy = s_syy_first + s_syy;
      s_syz = s_syz_first + s_syz;
      s_szx = s_szx_first + s_szx;
      s_szy = s_szy_first + s_szy;
      s_szz = s_szz_first + s_szz;
    }
    if (g_fx) {
      g_fx[n1] += s_fx;
      g_fy[n1] += s_fy;
      g_fz[n1] += s_fz;
    }
    // save virial
    // xx xy xz    0 3 4
    // yx yy yz    6 1 5
    // zx zy zz    7 8 2
    if (g_virial) {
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
}

template <int fixed_n_max, bool fused, int angular_basis, bool images = false, bool use_q222 = false, int VirialMode = 2, bool NeedForce = true>
static __global__ __launch_bounds__(fused ? 128 : 256, fused ? 2 : 1) void find_partial_force_angular(
  NEP_Charge::ParaMB paramb,
  NEP_Charge::ANN annmb,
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
  double* g_force,
  double* g_virial,
  const float* image_delta = nullptr, size_t slots = 0)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x + N1;
  constexpr bool compact = fixed_n_max != 0;
  constexpr bool q222_tiled = compact && fused && use_q222;
  constexpr bool tiled = compact || fused;
  const int channels = compact ? fixed_n_max + 1 : paramb.n_max_angular + 1;
  const int fp_rows = q222_tiled ? 0 : (compact ? 5 * channels : paramb.dim_angular);
  const int L_max = compact ? 4 : paramb.L_max;
  const int num_abc = (L_max + 1) * (L_max + 1) - 1;
  const int rows = fp_rows + num_abc * channels;
  extern __shared__ float tile[];
  if (q222_tiled) {
    if (n1 < N2) {
      const float d_real_n1 = g_D_real[n1];
      for (int n = threadIdx.y; n < channels; n += blockDim.y) {
        float f[5], raw[24], weighted[24];
#pragma unroll
        for (int d = 0; d < 5; ++d) {
          const int offset = (paramb.n_max_radial + 1 + d * channels + n) * N + n1;
          f[d] = g_Fp[offset] + g_charge_derivative[offset] * d_real_n1;
        }
#pragma unroll
        for (int a = 0; a < 24; ++a) raw[a] = g_sum_fxyz[(n * 24 + a) * N + n1];
        weight_q222(f, raw, weighted);
#pragma unroll
        for (int a = 0; a < 24; ++a) tile[(n * 24 + a) * 32 + threadIdx.x] = weighted[a];
      }
    }
    __syncthreads();
  } else if (tiled) {
    if (n1 < N2) {
      for (int row = threadIdx.y; row < rows; row += blockDim.y) {
        if (row < fp_rows) {
          int offset = (paramb.n_max_radial + 1 + row) * N + n1;
          tile[row * 32 + threadIdx.x] =
            g_Fp[offset] + g_charge_derivative[offset] * g_D_real[n1];
        } else {
          tile[row * 32 + threadIdx.x] = g_sum_fxyz[(row - fp_rows) * N + n1];
        }
      }
    }
    __syncthreads();
  }
  if (n1 < N2) {
    const int n_max_angular = compact ? fixed_n_max : paramb.n_max_angular;
    const int basis_angular = compact && angular_basis >= 0 ? angular_basis : paramb.basis_size_angular;
    const int stride = compact ? 24 : NUM_OF_ABC;

    float Fp[compact ? 5 : (tiled ? 14 : MAX_DIM_ANGULAR)] = {};
    float sum_fxyz[compact ? 24 : (tiled ? NUM_OF_ABC : NUM_OF_ABC * MAX_NUM_N)];
    if (!tiled) {
      for (int d = 0; d < paramb.dim_angular; ++d) {
        float tmp = g_Fp[(paramb.n_max_radial + 1 + d) * N + n1]
          + g_charge_derivative[(paramb.n_max_radial + 1 + d) * N + n1] * g_D_real[n1];
        Fp[d] = tmp;
      }
      for (int n = 0; n < n_max_angular + 1; ++n) {
        for (int abc = 0; abc < num_abc; ++abc) {
          sum_fxyz[n * stride + abc] =
            g_sum_fxyz[(n * num_abc + abc) * N + n1];
        }
      }
    }

    const Box& atom_box = get_atom_box(box, n1, N);
    int t1 = g_type[n1];
    double x1 = images ? 0.0 : g_x[n1];
    double y1 = images ? 0.0 : g_y[n1];
    double z1 = images ? 0.0 : g_z[n1];
    const int nn_ang = g_NN_angular[n1];
    float total_fx = 0.0f, total_fy = 0.0f, total_fz = 0.0f;
    float s_sxx = 0.0f, s_syy = 0.0f, s_szz = 0.0f;
    float s_sxy = 0.0f, s_sxz = 0.0f, s_syz = 0.0f;
    float s_syx = 0.0f, s_szx = 0.0f, s_szy = 0.0f;
    for (int i1 = threadIdx.y; i1 < nn_ang; i1 += blockDim.y) {
      const size_t index = size_t(i1) * N + n1;
      int n2 = g_NL_angular[index];
      float x12 = images ? image_delta[index + 0 * slots] : g_x[n2] - x1;
      float y12 = images ? image_delta[index + 1 * slots] : g_y[n2] - y1;
      float z12 = images ? image_delta[index + 2 * slots] : g_z[n2] - z1;
      if (!images) apply_mic(atom_box, x12, y12, z12);
      float r12[3] = {x12, y12, z12};
      float d12 = sqrt(r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2]);
      float f12[3] = {0.0f};
      float fc12, fcp12;
      int t2 = g_type[n2];
      float rc = paramb.rc_angular;
      float rcinv = 1.0f / rc;
      find_fc_and_fcp(rc, rcinv, d12, fc12, fcp12);

      float fn12[compact && angular_basis >= 0 ? angular_basis + 1 : MAX_NUM_N];
      float fnp12[compact && angular_basis >= 0 ? angular_basis + 1 : MAX_NUM_N];
      find_fn_and_fnp(basis_angular, rcinv, d12, fc12, fcp12, fn12, fnp12);
      if (q222_tiled) {
        float gn[compact ? fixed_n_max + 1 : 1] = {};
        float gp[compact ? fixed_n_max + 1 : 1] = {};
#pragma unroll
        for (int n = 0; n < (compact ? fixed_n_max + 1 : 1); ++n) {
#pragma unroll
          for (int k = 0; k <= basis_angular; ++k) {
            const int ci = get_c_index(t1 * paramb.num_types + t2, n, k, fixed_n_max, basis_angular, paramb.num_c_radial);
            const float c = annmb.c_type_pair[ci];
            gn[n] += c * fn12[k];
            gp[n] += c * fnp12[k];
          }
        }
        const float inv = 1.0f / d12;
        const float u[3] = {x12 * inv, y12 * inv, z12 * inv};
        accumulate_b4<1, compact ? fixed_n_max + 1 : 1>(tile, 0, gn, gp, inv, u, f12);
        accumulate_b4<2, compact ? fixed_n_max + 1 : 1>(tile, 0, gn, gp, inv, u, f12);
        accumulate_b4<3, compact ? fixed_n_max + 1 : 1>(tile, 0, gn, gp, inv, u, f12);
        accumulate_b4<4, compact ? fixed_n_max + 1 : 1>(tile, 0, gn, gp, inv, u, f12);
      } else for (int n = 0; n <= n_max_angular; ++n) {
        float gn12 = 0.0f;
        float gnp12 = 0.0f;
        for (int k = 0; k <= basis_angular; ++k) {
          int c_index = get_c_index(
            t1 * paramb.num_types + t2,
            n,
            k,
            n_max_angular,
            basis_angular,
            paramb.num_c_radial);
          gn12 += fn12[k] * annmb.c_type_pair[c_index];
          gnp12 += fnp12[k] * annmb.c_type_pair[c_index];
        }
        if (tiled) {
          for (int d = 0; d < (compact ? 5 : paramb.num_L); ++d) {
            Fp[d] = tile[(d * channels + n) * 32 + threadIdx.x];
          }
          for (int abc = 0; abc < num_abc; ++abc) {
            sum_fxyz[abc] = tile[(fp_rows + n * num_abc + abc) * 32 + threadIdx.x];
          }
        }
        if (compact && use_q222) {
          float inv = 1.0f / d12;
          float unit[3] = {r12[0] * inv, r12[1] * inv, r12[2] * inv};
          accumulate_f12_one<1>(inv, gn12, gnp12, sum_fxyz, unit, f12);
          accumulate_f12_one<2>(inv, gn12, gnp12, sum_fxyz + 3, unit, f12);
          accumulate_f12_one<3>(inv, gn12, gnp12, sum_fxyz + 8, unit, f12);
          accumulate_f12_one<4>(inv, gn12, gnp12, sum_fxyz + 15, unit, f12);
        } else {
          constexpr bool q222_only = fixed_n_max == 8;
          accumulate_f12<compact ? 24 : NUM_OF_ABC>(
            L_max, q222_only ? 1 : paramb.has_q_222, q222_only ? 0 : paramb.has_q_1111,
            q222_only ? 0 : paramb.has_q_112, q222_only ? 0 : paramb.has_q_123,
            q222_only ? 0 : paramb.has_q_233, q222_only ? 0 : paramb.has_q_134,
            paramb.num_L,
            tiled ? 0 : n,
            tiled ? 1 : n_max_angular + 1,
            d12,
            r12,
            gn12,
            gnp12,
            Fp,
            sum_fxyz,
            f12);
        }
      }
      if (fused) {
        if (NeedForce) {
          total_fx += f12[0];
          total_fy += f12[1];
          total_fz += f12[2];
          atomicAdd(&g_force[n2], -double(f12[0]));
          atomicAdd(&g_force[n2 + N], -double(f12[1]));
          atomicAdd(&g_force[n2 + 2 * N], -double(f12[2]));
        }
        if (VirialMode != 0 && g_virial) {
          const float x = -x12, y = -y12, z = -z12;
          if (VirialMode == 1) {
            s_sxx += x * f12[0];
            s_syy += y * f12[1];
            s_szz += z * f12[2];
            s_sxy += x * f12[1];
            s_sxz += x * f12[2];
            s_syz += y * f12[2];
            s_syx += y * f12[0];
            s_szx += z * f12[0];
            s_szy += z * f12[1];
          } else {
            atomicAdd(&g_virial[n2 + 0 * N], double(x) * double(f12[0]));
            atomicAdd(&g_virial[n2 + 1 * N], double(y) * double(f12[1]));
            atomicAdd(&g_virial[n2 + 2 * N], double(z) * double(f12[2]));
            atomicAdd(&g_virial[n2 + 3 * N], double(x) * double(f12[1]));
            atomicAdd(&g_virial[n2 + 4 * N], double(x) * double(f12[2]));
            atomicAdd(&g_virial[n2 + 5 * N], double(y) * double(f12[2]));
            atomicAdd(&g_virial[n2 + 6 * N], double(y) * double(f12[0]));
            atomicAdd(&g_virial[n2 + 7 * N], double(z) * double(f12[0]));
            atomicAdd(&g_virial[n2 + 8 * N], double(z) * double(f12[1]));
          }
        }
      } else {
        g_f12x[index] = f12[0];
        g_f12y[index] = f12[1];
        g_f12z[index] = f12[2];
      }
    }
    if (fused && threadIdx.y < nn_ang) {
      if (NeedForce) {
        atomicAdd(&g_force[n1], double(total_fx));
        atomicAdd(&g_force[n1 + N], double(total_fy));
        atomicAdd(&g_force[n1 + 2 * N], double(total_fz));
      }
      if (VirialMode == 1 && g_virial) {
        atomicAdd(&g_virial[n1 + 0 * N], double(s_sxx));
        atomicAdd(&g_virial[n1 + 1 * N], double(s_syy));
        atomicAdd(&g_virial[n1 + 2 * N], double(s_szz));
        atomicAdd(&g_virial[n1 + 3 * N], double(s_sxy));
        atomicAdd(&g_virial[n1 + 4 * N], double(s_sxz));
        atomicAdd(&g_virial[n1 + 5 * N], double(s_syz));
        atomicAdd(&g_virial[n1 + 6 * N], double(s_syx));
        atomicAdd(&g_virial[n1 + 7 * N], double(s_szx));
        atomicAdd(&g_virial[n1 + 8 * N], double(s_szy));
      }
    }
  }
}

static __global__ void find_force_ZBL(
  NEP_Charge::ParaMB paramb,
  const int N,
  const NEP_Charge::ZBL zbl,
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
  double* g_pe)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x + N1;
  if (n1 < N2) {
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
    const Box& atom_box = get_atom_box(box, n1, N);
    int type1 = g_type[n1];
    int zi = zbl.atomic_numbers[type1];
    float pow_zi = pow(float(zi), 0.23f);
    for (int i1 = 0; i1 < g_NN[n1]; ++i1) {
      int n2 = g_NL[n1 + size_t(N) * i1];
      float x12 = g_x[n2] - x1;
      float y12 = g_y[n2] - y1;
      float z12 = g_z[n2] - z1;
      apply_mic(atom_box, x12, y12, z12);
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
      s_fx += f12[0] - f21[0];
      s_fy += f12[1] - f21[1];
      s_fz += f12[2] - f21[2];
      if (g_virial) {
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
      if (g_pe) s_pe += f * 0.5f;
    }
    if (g_fx) {
      g_fx[n1] += s_fx;
      g_fy[n1] += s_fy;
      g_fz[n1] += s_fz;
    }
    if (g_virial) {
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
    if (g_pe) g_pe[n1] += s_pe;
  }
}

template <bool NeedVirial, bool NeedPE>
static __global__ void find_force_charge_real_space_warp(
  const int N,
  const NEP_Charge::Charge_Para charge_para,
  const Box box,
  const int* __restrict__ g_NN,
  const int* __restrict__ g_NL,
  const float* __restrict__ g_charge,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  double* g_fx,
  double* g_fy,
  double* g_fz,
  double* g_virial,
  double* g_pe,
  float* g_D_real)
{
  const int lane = threadIdx.x & 31;
  const int group = lane >> 4;
  const int neighbor_lane = lane & 15;
  const int n1 = blockIdx.x * 8 + (threadIdx.x >> 5) * 2 + group;
  if (n1 >= N) return;
  const Box& atom_box = get_atom_box(box, n1, N);
  const double x1 = g_x[n1], y1 = g_y[n1], z1 = g_z[n1];
  const float q1 = g_charge[n1];
  const int nn = g_NN[n1];
  double s_fx = 0.0, s_fy = 0.0, s_fz = 0.0;
  double s_sxx = 0.0, s_sxy = 0.0, s_sxz = 0.0;
  double s_syx = 0.0, s_syy = 0.0, s_syz = 0.0;
  double s_szx = 0.0, s_szy = 0.0, s_szz = 0.0;
  float s_pe = 0.0f;
  float D_real = 0.0f;
  for (int i1 = neighbor_lane; i1 < nn; i1 += 16) {
    const int n2 = g_NL[n1 + size_t(N) * i1];
    const float q2 = g_charge[n2];
    const float qq = q1 * q2;
    float x12 = g_x[n2] - x1;
    float y12 = g_y[n2] - y1;
    float z12 = g_z[n2] - z1;
    apply_mic(atom_box, x12, y12, z12);
    const float d12 = sqrt(x12 * x12 + y12 * y12 + z12 * z12);
    const float d12inv = 1.0f / d12;
    const float erfc_r = erfc(charge_para.alpha * d12) * d12inv;
    D_real += q2 * erfc_r;
    if (NeedPE) s_pe += 0.5f * qq * erfc_r;
    float f2 = erfc_r + charge_para.two_alpha_over_sqrt_pi * exp(-charge_para.alpha * charge_para.alpha * d12 * d12);
    f2 *= -0.5f * K_C_SP * qq * d12inv * d12inv;
    const float f12x = x12 * f2, f12y = y12 * f2, f12z = z12 * f2;
    s_fx += double(2.0f * f12x);
    s_fy += double(2.0f * f12y);
    s_fz += double(2.0f * f12z);
    if (NeedVirial) {
      s_sxx -= double(x12 * f12x);
      s_sxy -= double(x12 * f12y);
      s_sxz -= double(x12 * f12z);
      s_syx -= double(y12 * f12x);
      s_syy -= double(y12 * f12y);
      s_syz -= double(y12 * f12z);
      s_szx -= double(z12 * f12x);
      s_szy -= double(z12 * f12y);
      s_szz -= double(z12 * f12z);
    }
  }
#if !defined(USE_HIP)
#pragma unroll
  for (int offset = 8; offset > 0; offset >>= 1) {
    s_fx += __shfl_down_sync(0xffffffffu, s_fx, offset);
    s_fy += __shfl_down_sync(0xffffffffu, s_fy, offset);
    s_fz += __shfl_down_sync(0xffffffffu, s_fz, offset);
    D_real += __shfl_down_sync(0xffffffffu, D_real, offset);
    if (NeedPE) s_pe += __shfl_down_sync(0xffffffffu, s_pe, offset);
    if (NeedVirial) {
      s_sxx += __shfl_down_sync(0xffffffffu, s_sxx, offset);
      s_syy += __shfl_down_sync(0xffffffffu, s_syy, offset);
      s_szz += __shfl_down_sync(0xffffffffu, s_szz, offset);
      s_sxy += __shfl_down_sync(0xffffffffu, s_sxy, offset);
      s_sxz += __shfl_down_sync(0xffffffffu, s_sxz, offset);
      s_syz += __shfl_down_sync(0xffffffffu, s_syz, offset);
      s_syx += __shfl_down_sync(0xffffffffu, s_syx, offset);
      s_szx += __shfl_down_sync(0xffffffffu, s_szx, offset);
      s_szy += __shfl_down_sync(0xffffffffu, s_szy, offset);
    }
  }
#endif
  if (neighbor_lane == 0) {
    g_fx[n1] += s_fx;
    g_fy[n1] += s_fy;
    g_fz[n1] += s_fz;
    if (NeedVirial && g_virial) {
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
    D_real -= q1 * charge_para.two_alpha_over_sqrt_pi;
    g_D_real[n1] += K_C_SP * D_real;
    if (NeedPE && g_pe) {
      s_pe -= charge_para.two_alpha_over_sqrt_pi * 0.5f * q1 * q1;
      g_pe[n1] += K_C_SP * s_pe;
    }
  }
}

static __global__ void find_force_charge_real_space(
  const int N,
  const NEP_Charge::Charge_Para charge_para,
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
  float* g_D_real)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x + N1;
  if (n1 < N2) {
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
    const Box& atom_box = get_atom_box(box, n1, N);
    double x1 = g_x[n1];
    double y1 = g_y[n1];
    double z1 = g_z[n1];
    float q1 = g_charge[n1];
    float s_pe = -charge_para.two_alpha_over_sqrt_pi * 0.5f * q1 * q1; // self energy part
    float D_real = -q1 * charge_para.two_alpha_over_sqrt_pi; // self energy part

    for (int i1 = 0; i1 < g_NN[n1]; ++i1) {
      int n2 = g_NL[n1 + size_t(N) * i1];
      float q2 = g_charge[n2];
      float qq = q1 * q2;
      float x12 = g_x[n2] - x1;
      float y12 = g_y[n2] - y1;
      float z12 = g_z[n2] - z1;
      apply_mic(atom_box, x12, y12, z12);
      float r12[3] = {x12, y12, z12};
      float d12 = sqrt(r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2]);
      float d12inv = 1.0f / d12;

      float erfc_r = erfc(charge_para.alpha * d12) * d12inv;
      D_real += q2 * erfc_r;
      if (g_pe) s_pe += 0.5f * qq * erfc_r;
      float f2 = erfc_r + charge_para.two_alpha_over_sqrt_pi * exp(-charge_para.alpha * charge_para.alpha * d12 * d12);
      f2 *= -0.5f * K_C_SP * qq * d12inv * d12inv;
      float f12[3] = {r12[0] * f2, r12[1] * f2, r12[2] * f2};
      float f21[3] = {-r12[0] * f2, -r12[1] * f2, -r12[2] * f2};

      s_fx += f12[0] - f21[0];
      s_fy += f12[1] - f21[1];
      s_fz += f12[2] - f21[2];
      if (g_virial) {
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
    }
    if (g_fx) {
      g_fx[n1] += s_fx;
      g_fy[n1] += s_fy;
      g_fz[n1] += s_fz;
    }
    if (g_virial) {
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
    g_D_real[n1] += K_C_SP * D_real;
    if (g_pe) g_pe[n1] += K_C_SP * s_pe;
  }
}

// large box fo MD applications
template <int fixed_n_max, int radial_basis, int angular_basis>
void NEP_Charge::compute_large_box(
  Box& box,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position_per_atom,
  GPU_Vector<double>& potential_per_atom,
  GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& virial_per_atom)
{
  double* virial_output = box.needs_virial() ? virial_per_atom.data() : nullptr;
  double* potential_output = box.needs_potential() ? potential_per_atom.data() : nullptr;
  const int BLOCK_SIZE = 64;
  const int N = type.size();
  const int grid_size = (N2 - N1 - 1) / BLOCK_SIZE + 1;
  const bool need_force = !box.skip_force;
  double* fx_output = need_force ? force_per_atom.data() : nullptr;
  double* fy_output = need_force ? force_per_atom.data() + N : nullptr;
  double* fz_output = need_force ? force_per_atom.data() + N * 2 : nullptr;

  constexpr bool compact = fixed_n_max != 0;
  constexpr int channels = fixed_n_max + 1;
  const bool native_qnep = box.native_force_batch && box.batch_mode;
  const bool fast_path = (native_qnep || !box.batch_mode) && N1 == 0 && N2 == N;
  const int radial_rows = paramb.num_types * (paramb.basis_size_radial + 1);
  const bool use_u = fast_path && radial_rows <= paramb.MN_angular;
  const int harmonics = (paramb.L_max + 1) * (paramb.L_max + 1) - 1;
  const bool use_q222_fast = compact && paramb.L_max == 4 && paramb.num_L == 5 && paramb.has_q_222 != 0;
  const size_t tile_bytes = use_q222_fast
    ? size_t(32) * sizeof(float) * (channels * 24)
    : size_t(32) * sizeof(float) * (paramb.dim_angular + (paramb.n_max_angular + 1) * harmonics);
  const bool direct_angular = fast_path && (!box.hnemd_batch || virial_output) && tile_bytes <= 48 * 1024;
  {
    const size_t full = size_t(N) * paramb.MN_angular;
    const size_t nx = direct_angular ? (use_u ? size_t(N) * radial_rows : 1) : full;
    if (nep_data.f12x.size() < nx) nep_data.f12x.resize(nx);
    if (!direct_angular) {
      if (nep_data.f12y.size() < full) nep_data.f12y.resize(full);
      if (nep_data.f12z.size() < full) nep_data.f12z.resize(full);
    }
  }
  neighbor_manager.update(box, type, position_per_atom, native_qnep, direct_angular);

#if !defined(USE_HIP)
  if (fast_path) {
    find_neighbor_list_compact_warp<<<(N + 7) / 8, 128>>>(
      paramb, N, box, position_per_atom.data(), position_per_atom.data() + N,
      position_per_atom.data() + N * 2, neighbor_manager.get_candidate_NN().data(),
      neighbor_manager.get_candidate_NL().data(), nep_data.NN_radial.data(),
      nep_data.NL_radial.data(), nep_data.NN_angular.data(), nep_data.NL_angular.data());
  } else {
#endif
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
      nep_data.NL_angular.data());
#if !defined(USE_HIP)
  }
#endif
  GPU_CHECK_KERNEL

  if (num_calls++ % 1000 == 0)
    report_neighbors(N, num_calls - 1, paramb, nep_data.NN_radial.data(),
      nep_data.NN_angular.data(), nep_data.neighbor_max);

  const int rad_srad_rows = paramb.num_types * (paramb.basis_size_radial + 1);
  const size_t rad_smem_needed = size_t(BLOCK_SIZE) * rad_srad_rows * sizeof(float);
  const size_t rad_smem = rad_smem_needed <= 32 * 1024 ? rad_smem_needed : 0;
  if (fixed_n_max == 8) {
    find_descriptor_radial<fixed_n_max, radial_basis><<<grid_size, BLOCK_SIZE, rad_smem>>>(
      paramb, annmb, N, N1, N2, box, nep_data.NN_radial.data(), nep_data.NL_radial.data(),
      type.data(), position_per_atom.data(), position_per_atom.data() + N,
      position_per_atom.data() + N * 2, nep_data.Fp.data());
    GPU_CHECK_KERNEL
    find_descriptor<fixed_n_max, radial_basis, angular_basis><<<dim3(grid_size, 3), BLOCK_SIZE>>>(
      paramb, annmb, N, N1, N2, box, nep_data.NN_radial.data(), nep_data.NL_radial.data(),
      nep_data.NN_angular.data(), nep_data.NL_angular.data(), type.data(),
      position_per_atom.data(), position_per_atom.data() + N,
      position_per_atom.data() + N * 2, nep_data.Fp.data(), nep_data.sum_fxyz.data());
    GPU_CHECK_KERNEL
  } else {
    const int planes = paramb.n_max_angular + 2;
    find_descriptor<fixed_n_max, radial_basis, angular_basis><<<dim3(grid_size, planes), BLOCK_SIZE>>>(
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
      nep_data.Fp.data(),
      nep_data.sum_fxyz.data());
    GPU_CHECK_KERNEL
  }

  {
    const size_t ann_smem = (annmb.num_neurons1 <= 128 && annmb.dim + 2 * annmb.num_neurons1 <= 160)
      ? size_t(BLOCK_SIZE) * (annmb.dim + 2 * annmb.num_neurons1) * sizeof(float) : 0;
    descriptor_channels_ann<compact ? 6 * channels : 0><<<grid_size, BLOCK_SIZE, ann_smem>>>(
      annmb, N, N1, N2, type.data(), potential_output, nep_data.Fp.data(),
      nep_data.charge.data(), nep_data.charge_derivative.data());
    GPU_CHECK_KERNEL
  }

  // enforce charge neutrality
  zero_total_charge<<<box.batch_count, 1024>>>(
    N / box.batch_count, nep_data.charge.data(), box.batch_lane_offsets_device);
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
      potential_per_atom);
  } else {
    ewald.find_force(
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
  }

  if (paramb.charge_mode == 1) {
    find_force_charge_real_space<<<grid_size, BLOCK_SIZE>>>(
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
      fx_output,
      fy_output,
      fz_output,
      virial_output,
      potential_output,
      nep_data.D_real.data());
    GPU_CHECK_KERNEL
  }

  // Chain rule correction: D_real -= mean(D_real)
  zero_mean_D_real<<<box.batch_count, 1024>>>(
    N / box.batch_count, nep_data.D_real.data(), box.batch_lane_offsets_device);
  GPU_CHECK_KERNEL

  if (use_u) {
    // Contracted radial Fp is not written back: later force kernels read only angular Fp.
    // f12x is scratch here; only the non-fused angular kernel overwrites it.
    build_radial_u<fixed_n_max, radial_basis><<<(N - 1) / BLOCK_SIZE + 1, BLOCK_SIZE>>>(
      paramb, annmb, N, type.data(), nep_data.Fp.data(),
      nep_data.charge_derivative.data(), nep_data.D_real.data(), nep_data.f12x.data());
    GPU_CHECK_KERNEL
  } else {
    combine_radial_fp<<<grid_size, BLOCK_SIZE>>>(
      N, N1, N2, paramb.n_max_radial + 1, nep_data.Fp.data(),
      nep_data.charge_derivative.data(), nep_data.D_real.data());
    GPU_CHECK_KERNEL
  }
  auto launch_radial = [&](auto use_contracted) {
    find_force_radial<fixed_n_max, decltype(use_contracted)::value, radial_basis><<<grid_size, BLOCK_SIZE>>>(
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
      nep_data.f12x.data(),
      fx_output,
      fy_output,
      fz_output,
      virial_output);
    GPU_CHECK_KERNEL
  };
  if (use_u) {
    launch_radial(std::true_type{});
  } else {
    launch_radial(std::false_type{});
  }

  const int virial_mode = !virial_output ? 0
    : ((box.batch_mode ? box.batch_pppm_total_only : !need_peratom_virial_) ? 1 : 2);
  auto launch_angular = [&](auto fused_tag, auto q222_tag, auto vmode_tag, auto force_tag) {
    constexpr bool fused = decltype(fused_tag)::value;
    constexpr bool q222_f = decltype(q222_tag)::value;
    constexpr int vmode = decltype(vmode_tag)::value;
    constexpr bool need_f = decltype(force_tag)::value;
    constexpr bool tiled = compact || fused;
    const dim3 angular_grid(tiled ? (N2 - N1 - 1) / 32 + 1 : grid_size);
    const dim3 angular_block(tiled ? 32 : BLOCK_SIZE, tiled ? (fused ? 4 : 8) : 1);
    const size_t launch_bytes = (q222_f && fused)
      ? size_t(32) * sizeof(float) * (channels * 24)
      : (tiled ? size_t(32) * sizeof(float) * (paramb.dim_angular + (paramb.n_max_angular + 1) * harmonics) : 0);
    find_partial_force_angular<fixed_n_max, fused, angular_basis, false, q222_f, vmode, need_f><<<angular_grid, angular_block, launch_bytes>>>(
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
      nep_data.f12z.data(),
      (fused && need_f) ? force_per_atom.data() : nullptr,
      fused ? virial_output : nullptr);
    GPU_CHECK_KERNEL
  };
  if (direct_angular) {
    if (use_q222_fast) {
      if (virial_mode == 0) launch_angular(std::true_type{}, std::true_type{}, std::integral_constant<int, 0>{}, std::true_type{});
      else if (virial_mode == 1) launch_angular(std::true_type{}, std::true_type{}, std::integral_constant<int, 1>{}, std::true_type{});
      else if (need_force) launch_angular(std::true_type{}, std::true_type{}, std::integral_constant<int, 2>{}, std::true_type{});
      else launch_angular(std::true_type{}, std::true_type{}, std::integral_constant<int, 2>{}, std::false_type{});
    } else {
      if (virial_mode == 0) launch_angular(std::true_type{}, std::false_type{}, std::integral_constant<int, 0>{}, std::true_type{});
      else if (virial_mode == 1) launch_angular(std::true_type{}, std::false_type{}, std::integral_constant<int, 1>{}, std::true_type{});
      else if (need_force) launch_angular(std::true_type{}, std::false_type{}, std::integral_constant<int, 2>{}, std::true_type{});
      else launch_angular(std::true_type{}, std::false_type{}, std::integral_constant<int, 2>{}, std::false_type{});
    }
  } else {
    launch_angular(std::false_type{}, std::false_type{}, std::integral_constant<int, 0>{}, std::true_type{});
    find_properties_many_body(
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
  }

  if (zbl.enabled) {
    find_force_ZBL<<<grid_size, BLOCK_SIZE>>>(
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
      fx_output,
      fy_output,
      fz_output,
      virial_output,
      potential_output);
    GPU_CHECK_KERNEL
  }
}

static size_t small_box_candidate_bound(const Box& box, size_t atoms,
  const std::vector<NEP_Charge::ExpandedBox>& eboxes)
{
  size_t bound = 0;
  for (int b = 0; b < box.batch_count; ++b) {
    size_t count = get_lane_size_host(box, b, static_cast<int>(atoms));
    for (int i = 0; i < 3 && count < 2000; ++i) count *= eboxes[b].num_cells[i];
    bound = std::max(bound, count);
  }
  return std::min(bound, size_t(2000));
}

static bool small_box_supports_candidates(const Box& box, double skin,
  const NEP_Charge::ParaMB& paramb)
{
  if (!box.is_orthogonal || !box.pbc_x || !box.pbc_y || !box.pbc_z ||
      paramb.MN_radial <= 0 || paramb.rc_angular > paramb.rc_radial) return false;
  const double lx = box.cpu_h[0], ly = box.cpu_h[4], lz = box.cpu_h[8];
  const double min_height = 1.5 * (paramb.rc_radial + skin);
  const double rounding_bound = 64.0 * std::numeric_limits<float>::epsilon() *
    std::max(lx, std::max(ly, lz));
  // Candidate atoms are unique; the small-box loop still enumerates all their images.
  return lx > min_height && ly > min_height && lz > min_height &&
    std::min(lx, std::min(ly, lz)) < 2.0 * paramb.rc_radial && rounding_bound < 0.01 * skin;
}

// small box possibly used for active learning:
void NEP_Charge::compute_small_box(
  Box& box,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position_per_atom,
  GPU_Vector<double>& potential_per_atom,
  GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& virial_per_atom)
{
  double* virial_output = box.needs_virial() ? virial_per_atom.data() : nullptr;
  double* potential_output = box.needs_potential() ? potential_per_atom.data() : nullptr;
  const int BLOCK_SIZE = 64;
  const int N = type.size();
  const int grid_size = (N2 - N1 - 1) / BLOCK_SIZE + 1;

  Box candidate_box = box;
  bool use_candidates = false;
  if (box.batch_boxes_host && box.native_force_batch && !box.npt_batch) {
    auto& mask = small_box_data.host_candidate_lane_mask;
    bool changed = mask.size() != static_cast<size_t>(box.batch_count);
    mask.resize(box.batch_count);
    for (int b = 0; b < box.batch_count; ++b) {
      const int candidate = small_box_supports_candidates(
        box.batch_boxes_host[b], neighbor_manager.get_skin(), paramb);
      changed |= mask[b] != candidate;
      mask[b] = candidate;
      use_candidates |= candidate != 0;
    }
    if (use_candidates) {
      if (changed || small_box_data.candidate_lane_mask.size() != mask.size()) {
        small_box_data.candidate_lane_mask.resize(mask.size());
        small_box_data.candidate_lane_mask.copy_from_host(mask.data());
      }
      candidate_box.candidate_lane_mask_host = small_box_data.host_candidate_lane_mask.data();
      candidate_box.candidate_lane_mask = small_box_data.candidate_lane_mask.data();
      candidate_box.candidate_overflow_fallback = true;
      neighbor_manager.update(candidate_box, type, position_per_atom);
    }
  } else if (!box.batch_boxes_host && box.native_force_batch && !box.npt_batch &&
             small_box_supports_candidates(box, neighbor_manager.get_skin(), paramb)) {
    use_candidates = true;
    candidate_box.candidate_overflow_fallback = true;
    neighbor_manager.update(candidate_box, type, position_per_atom);
  }

  bool single_image = true;
  if (box.batch_boxes_host != nullptr) {
    for (const auto& lane : small_box_data.host_eboxes)
      single_image = single_image && lane.num_cells[0] == 1 && lane.num_cells[1] == 1 && lane.num_cells[2] == 1;
  } else {
    single_image = ebox.num_cells[0] == 1 && ebox.num_cells[1] == 1 && ebox.num_cells[2] == 1;
  }
  const size_t bound = box.batch_boxes_host ?
    small_box_candidate_bound(box, N, small_box_data.host_eboxes) : 0;
  if (box.batch_boxes_host) {
    const size_t old_capacity = small_box_data.NN_radial.size() == static_cast<size_t>(N) ?
      small_box_data.NL_radial.size() / N : 0;
    const size_t capacity = std::max(old_capacity,
      std::min(bound, static_cast<size_t>(std::max(paramb.MN_radial, paramb.MN_angular))));
    allocate_small_box_neighbors_het(small_box_data, N, capacity, box.batch_count);
  }
  do {
    const size_t size_x12 = small_box_data.NL_radial.size();
    const bool track = box.batch_boxes_host && size_x12 / N < bound;
    if (track) nep_data.neighbor_max.fill(0);
    auto launch_neighbors = [&](auto single) {
      find_neighbor_list_small_box<decltype(single)::value><<<grid_size, BLOCK_SIZE>>>(
        paramb, N, N1, N2, candidate_box, ebox, size_x12 / N,
        track ? nep_data.neighbor_max.data() : nullptr, type.data(),
        position_per_atom.data(), position_per_atom.data() + N, position_per_atom.data() + N * 2,
        small_box_data.NN_radial.data(), small_box_data.NL_radial.data(),
        small_box_data.NN_angular.data(), small_box_data.NL_angular.data(),
        small_box_data.r12.data(), small_box_data.r12.data() + size_x12,
        small_box_data.r12.data() + size_x12 * 2, small_box_data.r12.data() + size_x12 * 3,
        small_box_data.r12.data() + size_x12 * 4, small_box_data.r12.data() + size_x12 * 5,
        box.batch_boxes_host ? small_box_data.batch_eboxes.data() : nullptr,
        use_candidates ? neighbor_manager.get_candidate_NN().data() : nullptr,
        use_candidates ? neighbor_manager.get_candidate_NL().data() : nullptr);
    };
    if (single_image) launch_neighbors(std::true_type{});
    else launch_neighbors(std::false_type{});
    GPU_CHECK_KERNEL
    if (!track) break;
    int needed[2];
    nep_data.neighbor_max.copy_to_host(needed);
    if (!needed[0]) break;
    const size_t capacity = std::min(2000, (needed[0] * 5 + 3) / 4);
    allocate_small_box_neighbors_het(small_box_data, N, capacity, box.batch_count);
  } while (true);
  const size_t size_x12 = small_box_data.NL_radial.size();

  if (num_calls++ % 1000 == 0)
    report_neighbors(N, num_calls - 1, paramb, small_box_data.NN_radial.data(),
      small_box_data.NN_angular.data(), nep_data.neighbor_max);

  // Use the stored image displacement, including periodic self-images.
  auto descriptors = [&](auto shape) {
    constexpr int order = decltype(shape)::value;
    const int planes = order == 8 ? 4 : paramb.n_max_angular + 2;
    find_descriptor<order, -1, -1, true><<<dim3(grid_size, planes), BLOCK_SIZE>>>(
      paramb, annmb, N, N1, N2, box, small_box_data.NN_radial.data(),
      small_box_data.NL_radial.data(), small_box_data.NN_angular.data(),
      small_box_data.NL_angular.data(), type.data(), nullptr, nullptr, nullptr,
      nep_data.Fp.data(), nep_data.sum_fxyz.data(), small_box_data.r12.data(), size_x12);
    GPU_CHECK_KERNEL
    const size_t ann_smem = (annmb.num_neurons1 <= 128 && annmb.dim + 2 * annmb.num_neurons1 <= 160)
      ? size_t(BLOCK_SIZE) * (annmb.dim + 2 * annmb.num_neurons1) * sizeof(float) : 0;
    descriptor_channels_ann<order ? 6 * (order + 1) : 0><<<grid_size, BLOCK_SIZE, ann_smem>>>(
      annmb, N, N1, N2, type.data(), potential_output, nep_data.Fp.data(),
      nep_data.charge.data(), nep_data.charge_derivative.data());
    GPU_CHECK_KERNEL
  };
  if (compact_n_max == 8) descriptors(std::integral_constant<int, 8>{});
  else descriptors(std::integral_constant<int, 0>{});

  // enforce charge neutrality
  zero_total_charge<<<box.batch_count, 1024>>>(
    N / box.batch_count, nep_data.charge.data(), box.batch_lane_offsets_device);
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
      box,
      nep_data.charge,
      position_per_atom,
      nep_data.D_real,
      force_per_atom,
      virial_per_atom,
      potential_per_atom);
  }

  const bool need_force = !box.skip_force;
  double* fx_output = need_force ? force_per_atom.data() : nullptr;
  double* fy_output = need_force ? force_per_atom.data() + N : nullptr;
  double* fz_output = need_force ? force_per_atom.data() + N * 2 : nullptr;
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
      fx_output,
      fy_output,
      fz_output,
      virial_output,
      potential_output,
      nep_data.D_real.data());
    GPU_CHECK_KERNEL
  }

  // Chain rule correction: D_real -= mean(D_real)
  zero_mean_D_real<<<box.batch_count, 1024>>>(
    N / box.batch_count, nep_data.D_real.data(), box.batch_lane_offsets_device);
  GPU_CHECK_KERNEL

  const int rows = paramb.num_types * (paramb.basis_size_radial + 1);
  const bool contract = N1 == 0 && N2 == N && rows <= paramb.MN_angular;
  if (contract) {
    if (nep_data.f12x.size() < size_t(N) * rows) nep_data.f12x.resize(size_t(N) * rows);
    build_radial_u<0, -1><<<grid_size, BLOCK_SIZE>>>(
      paramb, annmb, N, type.data(), nep_data.Fp.data(), nep_data.charge_derivative.data(),
      nep_data.D_real.data(), nep_data.f12x.data());
    GPU_CHECK_KERNEL
  }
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
    contract ? nep_data.f12x.data() : nullptr,
    fx_output,
    fy_output,
    fz_output,
    virial_output);
  GPU_CHECK_KERNEL

  const int harmonics = (paramb.L_max + 1) * (paramb.L_max + 1) - 1;
  const bool use_q222_small = compact_n_max != 0 && paramb.L_max == 4 && paramb.num_L == 5 && paramb.has_q_222 != 0;
  const size_t bytes = use_q222_small
    ? size_t(32) * sizeof(float) * ((compact_n_max + 1) * 24)
    : 32 * sizeof(float) * (paramb.dim_angular + (paramb.n_max_angular + 1) * harmonics);
  if (bytes <= 48 * 1024) {
    const int vmode = !virial_output ? 0
      : ((box.batch_mode ? box.batch_pppm_total_only : !need_peratom_virial_) ? 1 : 2);
    auto angular = [&](auto shape, auto q222_tag, auto vmode_tag, auto force_tag) {
      constexpr int order = decltype(shape)::value;
      constexpr bool q222_f = decltype(q222_tag)::value;
      constexpr int vm = decltype(vmode_tag)::value;
      constexpr bool need_f = decltype(force_tag)::value;
      find_partial_force_angular<order, true, -1, true, q222_f, vm, need_f><<<(N2 - N1 + 31) / 32, dim3(32, 4), bytes>>>(
        paramb, annmb, N, N1, N2, box, small_box_data.NN_angular.data(),
        small_box_data.NL_angular.data(), type.data(), nullptr, nullptr, nullptr,
        nep_data.Fp.data(), nep_data.charge_derivative.data(), nep_data.D_real.data(),
        nep_data.sum_fxyz.data(), nullptr, nullptr, nullptr, need_f ? force_per_atom.data() : nullptr,
        virial_output, small_box_data.r12.data() + 3 * size_x12, size_x12);
      GPU_CHECK_KERNEL
    };
    if (compact_n_max == 8 && use_q222_small) {
      if (vmode == 0) angular(std::integral_constant<int, 8>{}, std::true_type{}, std::integral_constant<int, 0>{}, std::true_type{});
      else if (vmode == 1) angular(std::integral_constant<int, 8>{}, std::true_type{}, std::integral_constant<int, 1>{}, std::true_type{});
      else if (need_force) angular(std::integral_constant<int, 8>{}, std::true_type{}, std::integral_constant<int, 2>{}, std::true_type{});
      else angular(std::integral_constant<int, 8>{}, std::true_type{}, std::integral_constant<int, 2>{}, std::false_type{});
    } else if (compact_n_max == 6 && use_q222_small) {
      if (vmode == 0) angular(std::integral_constant<int, 6>{}, std::true_type{}, std::integral_constant<int, 0>{}, std::true_type{});
      else if (vmode == 1) angular(std::integral_constant<int, 6>{}, std::true_type{}, std::integral_constant<int, 1>{}, std::true_type{});
      else if (need_force) angular(std::integral_constant<int, 6>{}, std::true_type{}, std::integral_constant<int, 2>{}, std::true_type{});
      else angular(std::integral_constant<int, 6>{}, std::true_type{}, std::integral_constant<int, 2>{}, std::false_type{});
    } else {
      if (vmode == 0) angular(std::integral_constant<int, 0>{}, std::false_type{}, std::integral_constant<int, 0>{}, std::true_type{});
      else if (vmode == 1) angular(std::integral_constant<int, 0>{}, std::false_type{}, std::integral_constant<int, 1>{}, std::true_type{});
      else if (need_force) angular(std::integral_constant<int, 0>{}, std::false_type{}, std::integral_constant<int, 2>{}, std::true_type{});
      else angular(std::integral_constant<int, 0>{}, std::false_type{}, std::integral_constant<int, 2>{}, std::false_type{});
    }
  } else {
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
      fx_output,
      fy_output,
      fz_output,
      virial_output);
    GPU_CHECK_KERNEL
  }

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
      fx_output,
      fy_output,
      fz_output,
      virial_output,
      potential_output);
    GPU_CHECK_KERNEL
  }
}

static bool get_expanded_box(const double rc, const Box& box, NEP_Charge::ExpandedBox& ebox)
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

static bool fill_expanded_box_always(
  const double rc, const Box& box, NEP_Charge::ExpandedBox& ebox)
{
  const bool is_small_box = get_expanded_box(rc, box, ebox);
  if (!is_small_box) {
    ebox.num_cells[0] = 1;
    ebox.num_cells[1] = 1;
    ebox.num_cells[2] = 1;
    for (int i = 0; i < 18; ++i) {
      ebox.h[i] = box.float_h[i];
    }
  }
  return is_small_box;
}

void NEP_Charge::compute(
  Box& box,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position_per_atom,
  GPU_Vector<double>& potential_per_atom,
  GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& virial_per_atom)
{
  bool is_small_box = false;
  if (box.batch_boxes_host != nullptr) {
    auto& host_eboxes = small_box_data.host_eboxes;
    if (host_eboxes.size() != static_cast<size_t>(box.batch_count)) {
      host_eboxes.resize(box.batch_count);
      small_box_data.batch_eboxes_dirty = true;
    }
    for (int b = 0; b < box.batch_count; ++b) {
      const Box& lane_box = box.batch_boxes_host[b];
      if (!lane_box.pbc_x || !lane_box.pbc_y || !lane_box.pbc_z) {
        PRINT_INPUT_ERROR("Cannot use non-periodic boundaries for qNEP models.");
      }
      ExpandedBox current{};
      if (fill_expanded_box_always(paramb.rc_radial, lane_box, current)) {
        is_small_box = true;
      }
      if (!std::equal(current.num_cells, current.num_cells + 3, host_eboxes[b].num_cells) ||
          !std::equal(current.h, current.h + 18, host_eboxes[b].h)) {
        host_eboxes[b] = current;
        small_box_data.batch_eboxes_dirty = true;
      }
    }
    if (is_small_box) {
      if (small_box_data.batch_eboxes.size() != static_cast<size_t>(box.batch_count)) {
        small_box_data.batch_eboxes.resize(box.batch_count);
        small_box_data.batch_eboxes_dirty = true;
      }
      if (small_box_data.batch_eboxes_dirty) {
        small_box_data.batch_eboxes.copy_from_host(host_eboxes.data());
        small_box_data.batch_eboxes_dirty = false;
      }
    }
  } else {
    if (!box.pbc_x || !box.pbc_y || !box.pbc_z) {
      PRINT_INPUT_ERROR("Cannot use non-periodic boundaries for qNEP models.");
    }
    is_small_box = get_expanded_box(paramb.rc_radial, box, ebox);
    if (is_small_box) {
      allocate_small_box_neighbors(small_box_data, type.size(), box, ebox.num_cells);
    }
  }
  if (is_small_box) {
    compute_small_box(
      box, type, position_per_atom, potential_per_atom, force_per_atom, virial_per_atom);
  } else {
    // Specialize common shapes, otherwise read both polynomial degrees from the model.
    const int r = paramb.basis_size_radial, a = paramb.basis_size_angular;
    auto kernel = &NEP_Charge::compute_large_box<0>;
    if (compact_n_max == 6) {
      kernel = r == 8 && a == 8 ? &NEP_Charge::compute_large_box<6, 8, 8>
                                : &NEP_Charge::compute_large_box<6>;
    } else if (compact_n_max == 8) {
      kernel = &NEP_Charge::compute_large_box<8>;
      if (r == 8 && a == 8) kernel = &NEP_Charge::compute_large_box<8, 8, 8>;
      if (r == 8 && a == 10) kernel = &NEP_Charge::compute_large_box<8, 8, 10>;
    }
    (this->*kernel)(box, type, position_per_atom, potential_per_atom, force_per_atom, virial_per_atom);
  }
  if (has_dftd3) {
    dftd3.compute(
      box, type, position_per_atom, potential_per_atom, force_per_atom, virial_per_atom);
  }
}

const GPU_Vector<int>& NEP_Charge::get_NN_radial_ptr() { return nep_data.NN_radial; }

const GPU_Vector<int>& NEP_Charge::get_NL_radial_ptr() { return nep_data.NL_radial; }

GPU_Vector<float>& NEP_Charge::get_charge_reference() { return nep_data.charge; }

GPU_Vector<float>& NEP_Charge::get_bec_reference() { return nep_data.bec; }
