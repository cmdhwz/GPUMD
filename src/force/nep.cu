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
#include "nep.cuh"
#include "nep_small_box.cuh"
#include "utilities/common.cuh"
#include "utilities/compact_nep.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/nep_parameters.cuh"
#include "utilities/nep_utilities.cuh"
#include "nep_q222.cuh"
#include "utilities/run_input.cuh"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <iostream>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>
#include <type_traits>

const std::string ELEMENTS[NUM_ELEMENTS] = {
  "H",  "He", "Li", "Be", "B",  "C",  "N",  "O",  "F",  "Ne", "Na", "Mg", "Al", "Si", "P",  "S",
  "Cl", "Ar", "K",  "Ca", "Sc", "Ti", "V",  "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge",
  "As", "Se", "Br", "Kr", "Rb", "Sr", "Y",  "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
  "In", "Sn", "Sb", "Te", "I",  "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd",
  "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W",  "Re", "Os", "Ir", "Pt", "Au", "Hg",
  "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U",  "Np", "Pu"};

void NEP::initialize_dftd3(const RunInput& run_input)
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

NEP::NEP(const char* file_potential, const int num_atoms, const RunInput& run_input)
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
  if (tokens[0] == "nep4") {
    zbl.enabled = false;
  } else if (tokens[0] == "nep4_zbl") {
    zbl.enabled = true;
  } else if (tokens[0] == "nep4_temperature") {
    paramb.model_type = 3;
  } else if (tokens[0] == "nep4_zbl_temperature") {
    paramb.model_type = 3;
    zbl.enabled = true;
  } else {
    std::cout << tokens[0]
              << " is an unsupported NEP model. We only support NEP4 models now."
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
    printf("Use the NEP4 potential with %d atom type.\n", paramb.num_types);
  } else {
    printf("Use the NEP4 potential with %d atom types.\n", paramb.num_types);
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
  if (tokens.size() != 5 && tokens.size() != paramb.num_types * 2 + 3) {
    std::cout << "cutoff should have 4 or num_types * 2 + 2 parameters.\n";
    exit(1);
  }
  if (tokens.size() == 5) {
    paramb.rc_radial[0] = get_double_from_token(tokens[1], __FILE__, __LINE__);
    paramb.rc_angular[0] = get_double_from_token(tokens[2], __FILE__, __LINE__);
    for (int n = 0; n < paramb.num_types; ++n) {
      paramb.rc_radial[n] = paramb.rc_radial[0];
      paramb.rc_angular[n] = paramb.rc_angular[0];
    }
    printf("    radial cutoff = %g A.\n", paramb.rc_radial[0]);
    printf("    angular cutoff = %g A.\n", paramb.rc_angular[0]);
  } else {
    printf("    cutoff = \n");
    for (int n = 0; n < paramb.num_types; ++n) {
      paramb.rc_radial[n] = get_double_from_token(tokens[1 + n * 2], __FILE__, __LINE__);
      paramb.rc_angular[n] = get_double_from_token(tokens[2 + n * 2], __FILE__, __LINE__);
      printf("    (%g A, %g A)\n", paramb.rc_radial[n], paramb.rc_angular[n]);
    }
  }
  for (int n = 0; n < paramb.num_types; ++n) {
    if (paramb.rc_radial[n] > paramb.rc_radial_max) {
      paramb.rc_radial_max = paramb.rc_radial[n];
    }
  }
  paramb.rc_radial_max_inv = 1.0f / paramb.rc_radial_max;

  int MN_radial = get_int_from_token(tokens[tokens.size() - 2], __FILE__, __LINE__);
  int MN_angular = get_int_from_token(tokens[tokens.size() - 1], __FILE__, __LINE__);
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
  if (paramb.basis_size_radial < 0 || paramb.basis_size_radial >= MAX_NUM_N ||
      paramb.basis_size_angular < 0 || paramb.basis_size_angular >= MAX_NUM_N)
    PRINT_INPUT_ERROR("NEP basis_size exceeds the supported polynomial range.");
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
  nep_model_type = paramb.model_type;
  if (paramb.model_type == 3) {
    annmb.dim += 1;
  }
  printf("    ANN = %d-%d-1.\n", annmb.dim, annmb.num_neurons1);

  // calculated parameters:
  rc = paramb.rc_radial_max; // largest cutoff
  paramb.num_types_sq = paramb.num_types * paramb.num_types;

  annmb.num_para_ann = (annmb.dim + 2) * annmb.num_neurons1 * paramb.num_types + 1;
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
  // refactor descriptor parameters memory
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

  check_nep_index_range(num_atoms, annmb.dim, paramb);
  neighbor_manager.initialize(rc, num_atoms, paramb.MN_radial);
  nep_data.NN_radial.resize(num_atoms);
  nep_data.NL_radial.resize(static_cast<size_t>(num_atoms) * paramb.MN_radial);
  nep_data.NN_angular.resize(num_atoms);
  nep_data.NL_angular.resize(size_t(num_atoms) * paramb.MN_angular);
  nep_data.Fp.resize(static_cast<size_t>(num_atoms) * annmb.dim);
  nep_data.sum_fxyz.resize(
    static_cast<size_t>(num_atoms) * (paramb.n_max_angular + 1) * ((paramb.L_max + 1) * (paramb.L_max + 1) - 1));
  nep_data.neighbor_max.resize(2);

  initialize_dftd3(run_input);
}

NEP::~NEP(void)
{
  // nothing
}

void NEP::update_potential(float* parameters, ANN& ann)
{
  float* pointer = parameters;
  for (int t = 0; t < paramb.num_types; ++t) {
    ann.w0[t] = pointer;
    pointer += ann.num_neurons1 * ann.dim;
    ann.b0[t] = pointer;
    pointer += ann.num_neurons1;
    ann.w1[t] = pointer;
    pointer += ann.num_neurons1;
  }
  ann.b1 = pointer;
  pointer += 1;

  ann.c = pointer;
}

static __global__ void find_neighbor_list_large_box(
  NEP::ParaMB paramb,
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
  int t1 = g_type[n1];
  int count_radial = 0;
  int count_angular = 0;

  for (int i1 = 0; i1 < g_NN_global[n1]; ++i1) {
    int n2 = g_NL_global[static_cast<size_t>(N) * i1 + n1];
    float x12 = g_x[n2] - x1;
    float y12 = g_y[n2] - y1;
    float z12 = g_z[n2] - z1;
    apply_mic(atom_box, x12, y12, z12);
    float d12_square = x12 * x12 + y12 * y12 + z12 * z12;
    int t2 = g_type[n2];
    float rc_radial = (paramb.rc_radial[t1] + paramb.rc_radial[t2]) * 0.5f;
    float rc_angular = (paramb.rc_angular[t1] + paramb.rc_angular[t2]) * 0.5f;
    if (d12_square >= rc_radial * rc_radial) {
      continue;
    }
    check_neighbor_capacity(count_radial, paramb.MN_radial);
    g_NL_radial[static_cast<size_t>(N) * count_radial++ + n1] = n2;
    if (d12_square < rc_angular * rc_angular) {
      check_neighbor_capacity(count_angular, paramb.MN_angular);
      g_NL_angular[static_cast<size_t>(count_angular++) * N + n1] = n2;
    }
  }

  g_NN_radial[n1] = count_radial;
  g_NN_angular[n1] = count_angular;
}

static __global__ void find_descriptor(
  NEP::ParaMB paramb,
  NEP::ANN annmb,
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
  double* g_virial,
  float* g_sum_fxyz)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x + N1;
  if (n1 < N2) {
    const Box& atom_box = get_atom_box(box, n1, N);
    int t1 = g_type[n1];
    double x1 = g_x[n1];
    double y1 = g_y[n1];
    double z1 = g_z[n1];
    float q[MAX_DIM] = {0.0f};

    // get radial descriptors
    for (int i1 = 0; i1 < g_NN[n1]; ++i1) {
      int n2 = g_NL[static_cast<size_t>(N) * i1 + n1];
      float x12 = g_x[n2] - x1;
      float y12 = g_y[n2] - y1;
      float z12 = g_z[n2] - z1;
      apply_mic(atom_box, x12, y12, z12);
      float d12 = sqrt(x12 * x12 + y12 * y12 + z12 * z12);
      float fc12;
      int t2 = g_type[n2];
      float rc = (paramb.rc_radial[t1] + paramb.rc_radial[t2]) * 0.5f;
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
        apply_mic(atom_box, x12, y12, z12);
        float d12 = sqrt(x12 * x12 + y12 * y12 + z12 * z12);
        float fc12;
        int t2 = g_type[n2];
        float rc = (paramb.rc_angular[t1] + paramb.rc_angular[t2]) * 0.5f;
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
        g_sum_fxyz[static_cast<size_t>(N) * (n * ((paramb.L_max + 1) * (paramb.L_max + 1) - 1) + abc) + n1] = s[abc];
      }
    }

    // normalize descriptor
    for (int d = 0; d < annmb.dim; ++d) {
      q[d] = q[d] * annmb.q_scaler[d];
    }

    // get energy and energy gradient
    float F = 0.0f, Fp[MAX_DIM] = {0.0f};

    apply_ann_one_layer(
      annmb.dim,
      annmb.num_neurons1,
      annmb.w0[t1],
      annmb.b0[t1],
      annmb.w1[t1],
      annmb.b1,
      q,
      F,
      Fp);
    if (g_pe) g_pe[n1] += F;

    for (int d = 0; d < annmb.dim; ++d) {
      g_Fp[static_cast<size_t>(N) * d + n1] = Fp[d] * annmb.q_scaler[d];
    }
  }
}

static void reserve_partial_forces(NEP_Data& data, size_t count)
{
  if (data.f12x.size() >= count) return;
  data.f12x.resize(count);
  data.f12y.resize(count);
  data.f12z.resize(count);
}

static __global__ void build_radial_u(
  NEP::ParaMB paramb, NEP::ANN annmb, int N, const int* type, const float* fp, float* u)
{
  const int atom = blockIdx.x * blockDim.x + threadIdx.x;
  if (atom >= N) return;
  const int ti = type[atom];
  const int basis = paramb.basis_size_radial;
  for (int t = 0; t < paramb.num_types; ++t) {
    for (int k = 0; k <= basis; ++k) {
      double value = 0.0;
      for (int n = 0; n <= paramb.n_max_radial; ++n) {
        const int ci = get_c_index(ti * paramb.num_types + t, n, k, paramb.n_max_radial, basis);
        value += double(fp[atom + size_t(N) * n]) * double(annmb.c_type_pair[ci]);
      }
      u[atom + size_t(N) * (t * (basis + 1) + k)] = float(value);
    }
  }
}

template <int channels = 0, int degree = 0, int lanes = 1, bool CapturePlaneFlux = false>
static __global__ void find_force_radial(
  NEP::ParaMB paramb,
  NEP::ANN annmb,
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
  double* g_fx,
  double* g_fy,
  double* g_fz,
  double* g_virial,
  const float* g_U = nullptr,
  NEPBatchPlaneFlux pf = {})
{
  const int lane = threadIdx.x % lanes;
  const int n1 = (blockIdx.x * blockDim.x + threadIdx.x) / lanes + N1;
  if (n1 < N2) {
    const int n_max = channels ? channels - 1 : paramb.n_max_radial;
    const int basis = channels ? degree : paramb.basis_size_radial;
    const Box& atom_box = get_atom_box(box, n1, N);
    const int pf_lane = CapturePlaneFlux ? pf.atom_lane[n1] : -1;
    const std::uint16_t pf_reg1 = (CapturePlaneFlux && pf_lane >= 0) ? pf.atom_region[n1] : 0;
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
    for (int i1 = lane; i1 < g_NN[n1]; i1 += lanes) {
      int n2 = g_NL[static_cast<size_t>(N) * i1 + n1];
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
      float rc = (paramb.rc_radial[t1] + paramb.rc_radial[t2]) * 0.5f;
      float rcinv = 1.0f / rc;
      find_fc_and_fcp(rc, rcinv, d12, fc12, fcp12);
      float fn12[MAX_NUM_N];
      float fnp12[MAX_NUM_N];
      find_fn_and_fnp(basis, rcinv, d12, fc12, fcp12, fn12, fnp12);
      if (g_U) {
        float gnp12 = 0.0f, gnp21 = 0.0f;
        for (int k = 0; k <= basis; ++k) {
          gnp12 += fnp12[k] * g_U[n1 + size_t(N) * (t2 * (basis + 1) + k)];
          gnp21 += fnp12[k] * g_U[n2 + size_t(N) * (t1 * (basis + 1) + k)];
        }
        for (int d = 0; d < 3; ++d) {
          f12[d] += gnp12 * d12inv * r12[d];
          f21[d] -= gnp21 * d12inv * r12[d];
        }
      } else for (int n = 0; n <= n_max; ++n) {
        float gnp12 = 0.0f;
        float gnp21 = 0.0f;
        for (int k = 0; k <= basis; ++k) {
          int c_index_12 = get_c_index(
            t1 * paramb.num_types + t2, n, k, n_max, basis);
          int c_index_21 = get_c_index(
            t2 * paramb.num_types + t1, n, k, n_max, basis);
          gnp12 += fnp12[k] * annmb.c_type_pair[c_index_12];
          gnp21 += fnp12[k] * annmb.c_type_pair[c_index_21];
        }
        float tmp12 = g_Fp[static_cast<size_t>(N) * n + n1] * gnp12 * d12inv;
        float tmp21 = g_Fp[static_cast<size_t>(N) * n + n2] * gnp21 * d12inv;
        for (int d = 0; d < 3; ++d) {
          f12[d] += tmp12 * r12[d];
          f21[d] -= tmp21 * r12[d];
        }
      }
      if (CapturePlaneFlux && pf_lane >= 0 && pf_reg1 != pf.atom_region[n2]) {
        record_batch_nep_plane_flux(pf, pf_lane, n1, n2, f12);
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
#ifndef USE_HIP
    if (lanes > 1) {
      // A partial last warp still has a complete half-warp for each valid atom.
      static_assert(lanes == 1 || lanes == 16, "Expected a half-warp per atom");
      const unsigned mask = 0xffffu << (threadIdx.x & 16);
#pragma unroll
      for (int offset = lanes / 2; offset; offset /= 2) {
        s_fx += __shfl_down_sync(mask, s_fx, offset, lanes);
        s_fy += __shfl_down_sync(mask, s_fy, offset, lanes);
        s_fz += __shfl_down_sync(mask, s_fz, offset, lanes);
        s_sxx += __shfl_down_sync(mask, s_sxx, offset, lanes);
        s_syy += __shfl_down_sync(mask, s_syy, offset, lanes);
        s_szz += __shfl_down_sync(mask, s_szz, offset, lanes);
        s_sxy += __shfl_down_sync(mask, s_sxy, offset, lanes);
        s_sxz += __shfl_down_sync(mask, s_sxz, offset, lanes);
        s_syz += __shfl_down_sync(mask, s_syz, offset, lanes);
        s_syx += __shfl_down_sync(mask, s_syx, offset, lanes);
        s_szx += __shfl_down_sync(mask, s_szx, offset, lanes);
        s_szy += __shfl_down_sync(mask, s_szy, offset, lanes);
      }
      if (lane) return;
    }
#endif
    g_fx[n1] += s_fx;
    g_fy[n1] += s_fy;
    g_fz[n1] += s_fz;
    // save virial
    // xx xy xz    0 3 4
    // yx yy yz    6 1 5
    // zx zy zz    7 8 2
    if (g_virial) {
      g_virial[n1 + size_t(N) * 0] += s_sxx;
      g_virial[n1 + size_t(N) * 1] += s_syy;
      g_virial[n1 + size_t(N) * 2] += s_szz;
      g_virial[n1 + size_t(N) * 3] += s_sxy;
      g_virial[n1 + size_t(N) * 4] += s_sxz;
      g_virial[n1 + size_t(N) * 5] += s_syz;
      g_virial[n1 + size_t(N) * 6] += s_syx;
      g_virial[n1 + size_t(N) * 7] += s_szx;
      g_virial[n1 + size_t(N) * 8] += s_szy;
    }
  }
}

static __device__ __forceinline__ void add_angular_pair(
  int N, int n2, const float* f12, double* g_fx, double* g_fy, double* g_fz, double* g_virial,
  const Box& atom_box, double dx, double dy, double dz)
{
  atomicAdd(g_fx + n2, -double(f12[0]));
  atomicAdd(g_fy + n2, -double(f12[1]));
  atomicAdd(g_fz + n2, -double(f12[2]));
  if (g_virial) {
    apply_mic(atom_box, dx, dy, dz);
    const float x = float(dx), y = float(dy), z = float(dz);
    atomicAdd(g_virial + n2 + size_t(N) * 0, -double(x * f12[0]));
    atomicAdd(g_virial + n2 + size_t(N) * 1, -double(y * f12[1]));
    atomicAdd(g_virial + n2 + size_t(N) * 2, -double(z * f12[2]));
    if (atom_box.virial_mode != 1) {
      atomicAdd(g_virial + n2 + size_t(N) * 3, -double(x * f12[1]));
      atomicAdd(g_virial + n2 + size_t(N) * 4, -double(x * f12[2]));
      atomicAdd(g_virial + n2 + size_t(N) * 5, -double(y * f12[2]));
      atomicAdd(g_virial + n2 + size_t(N) * 6, -double(y * f12[0]));
    }
    atomicAdd(g_virial + n2 + size_t(N) * 7, -double(z * f12[0]));
    atomicAdd(g_virial + n2 + size_t(N) * 8, -double(z * f12[1]));
  }
}

// Plane 0 computes radial features. Each other plane owns one angular channel.
// Reuse Fp for the descriptors until the ANN replaces them with gradients.
template <int channels, int degree>
static __global__ void compact_descriptors(
  NEP::ParaMB p, NEP::ANN ann, int N, Box box, const int* type, const double* xyz,
  const int* nn, const int* nl, const int* na, const int* la, float* fp, float* sums)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  const int n = int(blockIdx.y) - 1;
  const Box& cell = get_atom_box(box, i, N);
  const int t = type[i];
  const int count = n < 0 ? nn[i] : na[i];
  const float* cutoff = n < 0 ? p.rc_radial : p.rc_angular;
  const int radial = channels ? channels : p.n_max_radial + 1;
  const int angular = channels ? channels : p.n_max_angular + 1;
  const int basis = channels ? degree : (n < 0 ? p.basis_size_radial : p.basis_size_angular);
  float q[channels ? channels : MAX_NUM_N] = {}, s[24] = {};
  for (int k = 0; k < count; ++k) {
    const int j = (n < 0 ? nl : la)[size_t(k) * N + i];
    float x = xyz[j] - xyz[i];
    float y = xyz[j + N] - xyz[i + N];
    float z = xyz[j + size_t(2) * N] - xyz[i + size_t(2) * N];
    apply_mic(cell, x, y, z);
    const float r = sqrt(x * x + y * y + z * z);
    const float rc = 0.5f * (cutoff[t] + cutoff[type[j]]);
    float fc, fn[channels ? degree + 1 : MAX_NUM_N];
    find_fc(rc, 1.0f / rc, r, fc);
    find_fn(basis, 1.0f / rc, r, fc, fn);
    const int pair = t * p.num_types + type[j];
    if (n < 0) {
      for (int a = 0; a < radial; ++a) {
        float g = 0;
        for (int b = 0; b <= basis; ++b)
          g += fn[b] * ann.c_type_pair[get_c_index(pair, a, b, radial - 1, basis)];
        q[a] += g;
      }
    } else {
      float g = 0;
      for (int b = 0; b <= basis; ++b)
        g += fn[b] * ann.c_type_pair[get_c_index(pair, n, b, angular - 1, basis, p.num_c_radial)];
      accumulate_s(4, r, x, y, z, g, s);
    }
  }
  if (n < 0) {
    for (int a = 0; a < radial; ++a) fp[size_t(a) * N + i] = q[a];
  } else {
    find_q(4, 5, 1, 0, s, q);
    for (int a = 0; a < 5; ++a) fp[size_t(radial + a * angular + n) * N + i] = q[a];
    for (int a = 0; a < 24; ++a) sums[size_t(n * 24 + a) * N + i] = s[a];
  }
}

template <int channels>
static __global__ void compact_ann(
  NEP::ANN ann, int N, const int* type, float* fp, double* energy)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  const int dim = channels ? 6 * channels : ann.dim;
  constexpr int capacity = channels ? 6 * channels : MAX_DIM;
  const int t = type[i];
  float q[capacity], gradient[capacity] = {}, e = 0;
  for (int d = 0; d < dim; ++d) q[d] = fp[size_t(d) * N + i] * ann.q_scaler[d];
  apply_ann_one_layer(dim, ann.num_neurons1, ann.w0[t], ann.b0[t], ann.w1[t], ann.b1, q, e, gradient);
  if (energy) energy[i] += e;
  for (int d = 0; d < dim; ++d) fp[size_t(d) * N + i] = gradient[d] * ann.q_scaler[d];
}

template <int channels, int degree, bool CapturePlaneFlux = false>
static __global__ void compact_angular_force(
  NEP::ParaMB p, NEP::ANN ann, int N, Box box, const int* type, const double* xyz,
  const int* nn, const int* nl, const float* fp, const float* sums, double* fx, double* fy, double* fz, double* virial,
  NEPBatchPlaneFlux pf = {})
{
  // Warps cooperate on the same 32 centers, then split the neighbors.
  extern __shared__ float tile[];
  const int radial = channels ? channels : p.n_max_radial + 1;
  const int angular = channels ? channels : p.n_max_angular + 1;
  const int basis = channels ? degree : p.basis_size_angular;
  const int i = blockIdx.x * 32 + threadIdx.x;
  if (i < N) {
    for (int n = threadIdx.y; n < angular; n += blockDim.y) {
      float f[5], raw[24], w[24];
      for (int d = 0; d < 5; ++d) f[d] = fp[size_t(radial + d * angular + n) * N + i];
      for (int a = 0; a < 24; ++a) raw[a] = sums[size_t(n * 24 + a) * N + i];
      weight_q222(f, raw, w);
      for (int a = 0; a < 24; ++a) tile[(n * 24 + a) * 32 + threadIdx.x] = w[a];
    }
  }
  __syncthreads();
  double total[3] = {};
  if (i < N) {
    const Box& cell = get_atom_box(box, i, N);
    const int pf_lane = CapturePlaneFlux ? pf.atom_lane[i] : -1;
    const std::uint16_t pf_reg1 = (CapturePlaneFlux && pf_lane >= 0) ? pf.atom_region[i] : 0;
    const int t = type[i];
    for (int k = threadIdx.y; k < nn[i]; k += blockDim.y) {
      const size_t index = size_t(k) * N + i;
      const int j = nl[index];
      float x = xyz[j] - xyz[i];
      float y = xyz[j + N] - xyz[i + N];
      float z = xyz[j + size_t(2) * N] - xyz[i + size_t(2) * N];
      apply_mic(cell, x, y, z);
      const float r = sqrt(x * x + y * y + z * z);
      const float rc = 0.5f * (p.rc_angular[t] + p.rc_angular[type[j]]);
      float fc, dfc, fn[channels ? degree + 1 : MAX_NUM_N], df[channels ? degree + 1 : MAX_NUM_N];
      find_fc_and_fcp(rc, 1.0f / rc, r, fc, dfc);
      find_fn_and_fnp(basis, 1.0f / rc, r, fc, dfc, fn, df);
      constexpr int capacity = channels ? channels : MAX_NUM_N;
      float gn[capacity] = {}, gp[capacity] = {};
#pragma unroll
      for (int n = 0; n < angular; ++n) {
#pragma unroll
        for (int b = 0; b <= basis; ++b) {
          const int pair = t * p.num_types + type[j];
          const float c = ann.c_type_pair[get_c_index(pair, n, b, angular - 1, basis, p.num_c_radial)];
          gn[n] += c * fn[b];
          gp[n] += c * df[b];
        }
      }
      const float inv = 1.0f / r;
      const float u[3] = {x * inv, y * inv, z * inv};
      float force[3] = {};
      accumulate_b4<1, channels>(tile, 0, gn, gp, inv, u, force, angular);
      accumulate_b4<2, channels>(tile, 0, gn, gp, inv, u, force, angular);
      accumulate_b4<3, channels>(tile, 0, gn, gp, inv, u, force, angular);
      accumulate_b4<4, channels>(tile, 0, gn, gp, inv, u, force, angular);
      if (CapturePlaneFlux && pf_lane >= 0 && pf_reg1 != pf.atom_region[j]) {
        record_batch_nep_plane_flux(pf, pf_lane, i, j, force);
      }
      for (int d = 0; d < 3; ++d) total[d] += force[d];
      add_angular_pair(N, j, force, fx, fy, fz, virial, cell,
        xyz[j] - xyz[i], xyz[j + N] - xyz[i + N], xyz[j + size_t(2) * N] - xyz[i + size_t(2) * N]);
    }
  }
  __shared__ double center_sum[4][3][32];
  center_sum[threadIdx.y][0][threadIdx.x] = total[0];
  center_sum[threadIdx.y][1][threadIdx.x] = total[1];
  center_sum[threadIdx.y][2][threadIdx.x] = total[2];
  __syncthreads();
  if (i < N && threadIdx.y == 0) {
    // Other centers can concurrently add neighbor forces to this atom.
    atomicAdd(fx + i, center_sum[0][0][threadIdx.x] + center_sum[1][0][threadIdx.x] +
             center_sum[2][0][threadIdx.x] + center_sum[3][0][threadIdx.x]);
    atomicAdd(fy + i, center_sum[0][1][threadIdx.x] + center_sum[1][1][threadIdx.x] +
             center_sum[2][1][threadIdx.x] + center_sum[3][1][threadIdx.x]);
    atomicAdd(fz + i, center_sum[0][2][threadIdx.x] + center_sum[1][2][threadIdx.x] +
             center_sum[2][2][threadIdx.x] + center_sum[3][2][threadIdx.x]);
  }
}


template <bool direct = false, bool CapturePlaneFlux = false>
static __global__ void find_partial_force_angular(
  NEP::ParaMB paramb,
  NEP::ANN annmb,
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
  const float* __restrict__ g_sum_fxyz,
  float* g_f12x,
  float* g_f12y,
  float* g_f12z,
  double* g_fx = nullptr,
  double* g_fy = nullptr,
  double* g_fz = nullptr,
  double* g_virial = nullptr,
  NEPBatchPlaneFlux pf = {})
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x + N1;
  if (n1 < N2) {
    const int pf_lane = CapturePlaneFlux ? pf.atom_lane[n1] : -1;
    const std::uint16_t pf_reg1 = (CapturePlaneFlux && pf_lane >= 0) ? pf.atom_region[n1] : 0;

    float Fp[MAX_DIM_ANGULAR] = {0.0f};
    float sum_fxyz[NUM_OF_ABC * MAX_NUM_N];
    for (int d = 0; d < paramb.dim_angular; ++d) {
      Fp[d] = g_Fp[static_cast<size_t>(N) * (paramb.n_max_radial + 1 + d) + n1];
    }
    for (int n = 0; n < paramb.n_max_angular + 1; ++n) {
      for (int abc = 0; abc < (paramb.L_max + 1) * (paramb.L_max + 1) - 1; ++abc) {
        sum_fxyz[n * NUM_OF_ABC + abc] =
          g_sum_fxyz[static_cast<size_t>(N) * (n * ((paramb.L_max + 1) * (paramb.L_max + 1) - 1) + abc) + n1];
      }
    }

    const Box& atom_box = get_atom_box(box, n1, N);
    int t1 = g_type[n1];
    double x1 = g_x[n1];
    double y1 = g_y[n1];
    double z1 = g_z[n1];
    float total_x = 0.0f, total_y = 0.0f, total_z = 0.0f;
    for (int i1 = 0; i1 < g_NN_angular[n1]; ++i1) {
      const size_t index = static_cast<size_t>(i1) * N + n1;
      int n2 = g_NL_angular[index];
      float x12 = g_x[n2] - x1;
      float y12 = g_y[n2] - y1;
      float z12 = g_z[n2] - z1;
      apply_mic(atom_box, x12, y12, z12);
      float r12[3] = {x12, y12, z12};
      float d12 = sqrt(r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2]);
      float f12[3] = {0.0f};
      float fc12, fcp12;
      int t2 = g_type[n2];
      float rc = (paramb.rc_angular[t1] + paramb.rc_angular[t2]) * 0.5f;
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
      if (direct) {
        if (CapturePlaneFlux && pf_lane >= 0 && pf_reg1 != pf.atom_region[n2]) {
          record_batch_nep_plane_flux(pf, pf_lane, n1, n2, f12);
        }
        total_x += f12[0]; total_y += f12[1]; total_z += f12[2];
        add_angular_pair(N, n2, f12, g_fx, g_fy, g_fz, g_virial, atom_box,
          g_x[n2] - x1, g_y[n2] - y1, g_z[n2] - z1);
      } else {
        g_f12x[index] = f12[0];
        g_f12y[index] = f12[1];
        g_f12z[index] = f12[2];
      }
    }
    if (direct) {
      atomicAdd(g_fx + n1, double(total_x));
      atomicAdd(g_fy + n1, double(total_y));
      atomicAdd(g_fz + n1, double(total_z));
    }
  }
}

template <bool CapturePlaneFlux = false>
static __global__ void find_force_ZBL(
  NEP::ParaMB paramb,
  const int N,
  const NEP::ZBL zbl,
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
  NEPBatchPlaneFlux pf = {})
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x + N1;
  if (n1 < N2) {
    const int pf_lane = CapturePlaneFlux ? pf.atom_lane[n1] : -1;
    const std::uint16_t pf_reg1 = (CapturePlaneFlux && pf_lane >= 0) ? pf.atom_region[n1] : 0;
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
      if (CapturePlaneFlux && pf_lane >= 0 && pf_reg1 != pf.atom_region[n2]) {
        record_batch_nep_plane_flux(pf, pf_lane, n1, n2, f12);
      }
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
    g_fx[n1] += s_fx;
    g_fy[n1] += s_fy;
    g_fz[n1] += s_fz;
    if (g_virial) {
      g_virial[n1 + size_t(N) * 0] += s_sxx;
      g_virial[n1 + size_t(N) * 1] += s_syy;
      g_virial[n1 + size_t(N) * 2] += s_szz;
      g_virial[n1 + size_t(N) * 3] += s_sxy;
      g_virial[n1 + size_t(N) * 4] += s_sxz;
      g_virial[n1 + size_t(N) * 5] += s_syz;
      g_virial[n1 + size_t(N) * 6] += s_syx;
      g_virial[n1 + size_t(N) * 7] += s_szx;
      g_virial[n1 + size_t(N) * 8] += s_szy;
    }
    if (g_pe) g_pe[n1] += s_pe;
  }
}

static __global__ void reset_batch_plane_errors(NEPBatchPlaneFlux pf)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < pf.lane_count) {
    auto view = pf.lanes[i].view;
    nep_plane_flux_reset_error(view.error_flag, view.first_error_step);
  }
}

static __global__ void prepare_and_validate_batch_plane_flux(
  NEPBatchPlaneFlux pf, const double* position, int stride)
{
  const int lane_idx = blockIdx.y;
  if (lane_idx >= pf.lane_count) return;
  NEPBatchPlaneFluxLane lane = pf.lanes[lane_idx];
  lane.view.enabled = 1;
  lane.view.sample_step = pf.step;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < lane.coefficient_values) lane.view.coefficients[i] = 0.0;
  if (i < lane.view.atom_count) {
    validate_nep_plane_flux_one(
      i, lane.view,
      position + lane.offset,
      position + stride + lane.offset,
      position + 2 * static_cast<size_t>(stride) + lane.offset);
  }
}

// large box for MD applications
void NEP::compute_large_box(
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
  const bool capture_pf = batch_plane_flux_.enabled && N1 == 0 && N2 == N &&
    paramb.model_type == 0 && !has_dftd3 &&
    batch_plane_flux_.lane_count > 0 && batch_plane_flux_.max_work > 0;
  if (capture_pf) {
    const dim3 pf_blocks((batch_plane_flux_.max_work - 1) / 128 + 1, batch_plane_flux_.lane_count);
    // Reset before any validation block can report a violation for this lane.
    if (batch_plane_flux_.reset_error) {
      reset_batch_plane_errors<<<(batch_plane_flux_.lane_count + 127) / 128, 128>>>(batch_plane_flux_);
      GPU_CHECK_KERNEL
    }
    prepare_and_validate_batch_plane_flux<<<pf_blocks, 128>>>(
      batch_plane_flux_, position_per_atom.data(), N);
    GPU_CHECK_KERNEL
  }
  const int angular = paramb.n_max_angular + 1;
  const size_t tile_bytes = size_t(angular) * 24 * 32 * sizeof(float);
  const bool q222 = (box.native_force_batch || box.single_fixed_cell_md) &&
    N1 == 0 && N2 == N &&
    paramb.model_type == 0 && paramb.L_max == 4 && paramb.has_q_222 && paramb.num_L == 5 &&
    paramb.n_max_radial < MAX_NUM_N && angular <= MAX_NUM_N && (tile_bytes + 3072) <= 48 * 1024;
  const bool direct = N1 == 0 && N2 == N;
  const int radial_rows = paramb.num_types * (paramb.basis_size_radial + 1);
  const bool use_u = direct && radial_rows <= 128;
  if (use_u) {
    const size_t rows = size_t(N) * radial_rows;
    if (nep_data.radial_u.size() < rows) nep_data.radial_u.resize(rows);
  } else if (!direct) {
    reserve_partial_forces(nep_data, size_t(N) * paramb.MN_angular);
  }

  neighbor_manager.update(
    box, 
    type, 
    position_per_atom, true, direct);

  find_neighbor_list_large_box<<<grid_size, BLOCK_SIZE>>>(
    paramb,
    N,
    N1,
    N2,
    box,
    type.data(),
    position_per_atom.data(),
    position_per_atom.data() + N,
    position_per_atom.data() + size_t(N) * 2,
    neighbor_manager.get_candidate_NN().data(),
    neighbor_manager.get_candidate_NL().data(),
    nep_data.NN_radial.data(),
    nep_data.NL_radial.data(),
    nep_data.NN_angular.data(),
    nep_data.NL_angular.data());
  GPU_CHECK_KERNEL

  if (num_calls++ % 1000 == 0)
    report_neighbors(N, num_calls - 1, paramb, nep_data.NN_radial.data(),
      nep_data.NN_angular.data(), nep_data.neighbor_max);

  // The compact kernels require four L channels and q222.
  auto compact = [&](auto shape, auto basis) {
    constexpr int channels = decltype(shape)::value;
    constexpr int degree = decltype(basis)::value;
    const auto* xyz = position_per_atom.data();
    auto* fp = nep_data.Fp.data();
    auto* sums = nep_data.sum_fxyz.data();
    compact_descriptors<channels, degree><<<dim3(grid_size, angular + 1), BLOCK_SIZE>>>(
      paramb, annmb, N, box, type.data(), xyz, nep_data.NN_radial.data(),
      nep_data.NL_radial.data(), nep_data.NN_angular.data(), nep_data.NL_angular.data(), fp, sums);
    GPU_CHECK_KERNEL
    compact_ann<channels><<<grid_size, BLOCK_SIZE>>>(annmb, N, type.data(), fp, potential_output);
    GPU_CHECK_KERNEL
    if (use_u) {
      build_radial_u<<<grid_size, BLOCK_SIZE>>>(paramb, annmb, N, type.data(), fp, nep_data.radial_u.data());
      GPU_CHECK_KERNEL
    }
    auto radial = [&](auto width) {
      constexpr int lanes = decltype(width)::value;
      const int blocks = (N - 1) / (BLOCK_SIZE / lanes) + 1;
      if (capture_pf) {
        find_force_radial<channels, degree, lanes, true><<<blocks, BLOCK_SIZE>>>(
          paramb, annmb, N, N1, N2, box, nep_data.NN_radial.data(), nep_data.NL_radial.data(),
          type.data(), position_per_atom.data(), position_per_atom.data() + N,
          position_per_atom.data() + size_t(N) * 2, nep_data.Fp.data(),
          force_per_atom.data(), force_per_atom.data() + N, force_per_atom.data() + size_t(N) * 2,
          virial_output, use_u ? nep_data.radial_u.data() : nullptr, batch_plane_flux_);
      } else {
        find_force_radial<channels, degree, lanes, false><<<blocks, BLOCK_SIZE>>>(
          paramb, annmb, N, N1, N2, box, nep_data.NN_radial.data(), nep_data.NL_radial.data(),
          type.data(), position_per_atom.data(), position_per_atom.data() + N,
          position_per_atom.data() + size_t(N) * 2, nep_data.Fp.data(),
          force_per_atom.data(), force_per_atom.data() + N, force_per_atom.data() + size_t(N) * 2,
          virial_output, use_u ? nep_data.radial_u.data() : nullptr);
      }
      GPU_CHECK_KERNEL
    };
    bool small = false;
#ifndef USE_HIP
    small = (box.single_fixed_cell_md && N <= 1024) || (box.native_force_batch && N <= 4096);
    if (small)
      radial(std::integral_constant<int, 16>{});
    else
#endif
      radial(std::integral_constant<int, 1>{});

    if (capture_pf) {
      compact_angular_force<channels, degree, true><<<(N + 31) / 32, dim3(32, 4), tile_bytes>>>(
        paramb, annmb, N, box, type.data(), xyz, nep_data.NN_angular.data(), nep_data.NL_angular.data(),
        fp, sums, force_per_atom.data(), force_per_atom.data() + N, force_per_atom.data() + size_t(N) * 2,
        virial_output, batch_plane_flux_);
    } else {
      compact_angular_force<channels, degree, false><<<(N + 31) / 32, dim3(32, 4), tile_bytes>>>(
        paramb, annmb, N, box, type.data(), xyz, nep_data.NN_angular.data(), nep_data.NL_angular.data(),
        fp, sums, force_per_atom.data(), force_per_atom.data() + N, force_per_atom.data() + size_t(N) * 2,
        virial_output);
    }
    GPU_CHECK_KERNEL
  };
  const bool same_shape = paramb.n_max_radial == paramb.n_max_angular &&
    paramb.basis_size_radial == paramb.basis_size_angular;
  if (q222 && same_shape && angular == 7 && paramb.basis_size_radial == 8) {
    compact(std::integral_constant<int, 7>{}, std::integral_constant<int, 8>{});
  } else if (q222 && same_shape && angular == 11 && paramb.basis_size_radial == 10) {
    compact(std::integral_constant<int, 11>{}, std::integral_constant<int, 10>{});
  } else if (q222) {
    compact(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
  } else {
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
      position_per_atom.data() + size_t(N) * 2,
      potential_output,
      nep_data.Fp.data(),
      virial_output,
      nep_data.sum_fxyz.data());
    GPU_CHECK_KERNEL

    if (use_u) {
      build_radial_u<<<grid_size, BLOCK_SIZE>>>(paramb, annmb, N, type.data(), nep_data.Fp.data(), nep_data.radial_u.data());
      GPU_CHECK_KERNEL
    }
    if (capture_pf) {
      find_force_radial<0, 0, 1, true><<<grid_size, BLOCK_SIZE>>>(
        paramb, annmb, N, N1, N2, box, nep_data.NN_radial.data(), nep_data.NL_radial.data(),
        type.data(), position_per_atom.data(), position_per_atom.data() + N,
        position_per_atom.data() + size_t(N) * 2, nep_data.Fp.data(),
        force_per_atom.data(), force_per_atom.data() + N, force_per_atom.data() + size_t(N) * 2,
        virial_output, use_u ? nep_data.radial_u.data() : nullptr, batch_plane_flux_);
    } else {
      find_force_radial<0, 0, 1, false><<<grid_size, BLOCK_SIZE>>>(
        paramb, annmb, N, N1, N2, box, nep_data.NN_radial.data(), nep_data.NL_radial.data(),
        type.data(), position_per_atom.data(), position_per_atom.data() + N,
        position_per_atom.data() + size_t(N) * 2, nep_data.Fp.data(),
        force_per_atom.data(), force_per_atom.data() + N, force_per_atom.data() + size_t(N) * 2,
        virial_output, use_u ? nep_data.radial_u.data() : nullptr);
    }
    GPU_CHECK_KERNEL

    if (direct) {
      if (capture_pf) {
        find_partial_force_angular<true, true><<<grid_size, BLOCK_SIZE>>>(
          paramb, annmb, N, N1, N2, box, nep_data.NN_angular.data(), nep_data.NL_angular.data(),
          type.data(), position_per_atom.data(), position_per_atom.data() + N,
          position_per_atom.data() + size_t(N) * 2, nep_data.Fp.data(), nep_data.sum_fxyz.data(),
          nullptr, nullptr, nullptr, force_per_atom.data(), force_per_atom.data() + N,
          force_per_atom.data() + size_t(N) * 2, virial_output, batch_plane_flux_);
      } else {
        find_partial_force_angular<true, false><<<grid_size, BLOCK_SIZE>>>(
          paramb, annmb, N, N1, N2, box, nep_data.NN_angular.data(), nep_data.NL_angular.data(),
          type.data(), position_per_atom.data(), position_per_atom.data() + N,
          position_per_atom.data() + size_t(N) * 2, nep_data.Fp.data(), nep_data.sum_fxyz.data(),
          nullptr, nullptr, nullptr, force_per_atom.data(), force_per_atom.data() + N,
          force_per_atom.data() + size_t(N) * 2, virial_output);
      }
    } else find_partial_force_angular<><<<grid_size, BLOCK_SIZE>>>(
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
      position_per_atom.data() + size_t(N) * 2,
      nep_data.Fp.data(),
      nep_data.sum_fxyz.data(),
      nep_data.f12x.data(),
      nep_data.f12y.data(),
      nep_data.f12z.data());
    GPU_CHECK_KERNEL
  }

  if (!direct) find_properties_many_body(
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
    if (capture_pf) {
      find_force_ZBL<true><<<grid_size, BLOCK_SIZE>>>(
        paramb, N, zbl, N1, N2, box, nep_data.NN_angular.data(), nep_data.NL_angular.data(),
        type.data(), position_per_atom.data(), position_per_atom.data() + N,
        position_per_atom.data() + size_t(N) * 2, force_per_atom.data(), force_per_atom.data() + N,
        force_per_atom.data() + size_t(N) * 2, virial_output, potential_output, batch_plane_flux_);
    } else {
      find_force_ZBL<false><<<grid_size, BLOCK_SIZE>>>(
        paramb, N, zbl, N1, N2, box, nep_data.NN_angular.data(), nep_data.NL_angular.data(),
        type.data(), position_per_atom.data(), position_per_atom.data() + N,
        position_per_atom.data() + size_t(N) * 2, force_per_atom.data(), force_per_atom.data() + N,
        force_per_atom.data() + size_t(N) * 2, virial_output, potential_output);
    }
    GPU_CHECK_KERNEL
  }
  if (capture_pf) latest_batch_plane_flux_step_ = batch_plane_flux_.step;
}

void NEP::build_small_box_neighbors(Box& box, const GPU_Vector<int>& type,
  const GPU_Vector<double>& position_per_atom)
{
  const int N = type.size();
  const int BLOCK_SIZE = 64;
  const int grid_size = (N2 - N1 - 1) / BLOCK_SIZE + 1;
  Box candidate_box = box;
  const bool use_candidates = box.batch_boxes_host ? batch_has_candidate_lane : uniform_small_candidates;
  if (use_candidates) {
    if (box.batch_boxes_host) {
      candidate_box.candidate_lane_mask_host = host_candidate_lane_mask.data();
      candidate_box.candidate_lane_mask = candidate_lane_mask.data();
    }
    candidate_box.candidate_overflow_fallback = true;
    neighbor_manager.update(candidate_box, type, position_per_atom);
  }

  do {
    const size_t size_x12 = small_box_data.NL_radial.size();
    const size_t size_angular = small_box_data.NL_angular.size();
    if (box.batch_boxes_host) nep_data.neighbor_max.fill(0);
    find_neighbor_list_small_box<<<grid_size, BLOCK_SIZE>>>(
      paramb,
      N,
      N1,
      N2,
      candidate_box,
      ebox,
      small_box_data.NL_radial.size() / N,
      small_box_data.NL_angular.size() / N,
      box.batch_boxes_host ? nep_data.neighbor_max.data() : nullptr,
      type.data(),
      position_per_atom.data(),
      position_per_atom.data() + N,
      position_per_atom.data() + size_t(N) * 2,
      small_box_data.NN_radial.data(),
      small_box_data.NL_radial.data(),
      small_box_data.NN_angular.data(),
      small_box_data.NL_angular.data(),
      small_box_data.r12.data(),
      small_box_data.r12.data() + size_x12,
      small_box_data.r12.data() + size_x12 * 2,
      small_box_data.r12.data() + size_x12 * 3,
      small_box_data.r12.data() + size_x12 * 3 + size_angular,
      small_box_data.r12.data() + size_x12 * 3 + size_angular * 2,
      box.batch_boxes_host != nullptr ? small_box_data.batch_eboxes.data() : nullptr,
      use_candidates ? neighbor_manager.get_candidate_NN().data() : nullptr,
      use_candidates ? neighbor_manager.get_candidate_NL().data() : nullptr);
    GPU_CHECK_KERNEL
    if (!box.batch_boxes_host) break;
    int needed[2];
    nep_data.neighbor_max.copy_to_host(needed);
    if (!needed[0] && !needed[1]) break;
    const size_t radial = std::max(small_box_data.NL_radial.size() / N,
      static_cast<size_t>(std::min(2000, (needed[0] * 5 + 3) / 4)));
    const size_t angular = std::max(small_box_data.NL_angular.size() / N,
      static_cast<size_t>(std::min(2000, (needed[1] * 5 + 3) / 4)));
    resize_small_box_neighbors(N, radial, angular, box.batch_count);
  } while (true);
}

// small box possibly used for active learning:
void NEP::compute_small_box(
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

  build_small_box_neighbors(box, type, position_per_atom);
  const size_t size_x12 = small_box_data.NL_radial.size();
  const size_t size_angular = small_box_data.NL_angular.size();

  if (num_calls++ % 1000 == 0)
    report_neighbors(N, num_calls - 1, paramb, small_box_data.NN_radial.data(),
      small_box_data.NN_angular.data(), nep_data.neighbor_max);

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
    small_box_data.r12.data() + size_x12 * 3 + size_angular,
    small_box_data.r12.data() + size_x12 * 3 + size_angular * 2,
    potential_output,
    nep_data.Fp.data(),
    virial_output,
    nep_data.sum_fxyz.data());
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
    force_per_atom.data(),
    force_per_atom.data() + N,
    force_per_atom.data() + size_t(N) * 2,
    virial_output);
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
    small_box_data.r12.data() + size_x12 * 3 + size_angular,
    small_box_data.r12.data() + size_x12 * 3 + size_angular * 2,
    nep_data.Fp.data(),
    nep_data.sum_fxyz.data(),
    force_per_atom.data(),
    force_per_atom.data() + N,
    force_per_atom.data() + size_t(N) * 2,
    virial_output);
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
      small_box_data.r12.data() + size_x12 * 3 + size_angular,
      small_box_data.r12.data() + size_x12 * 3 + size_angular * 2,
      force_per_atom.data(),
      force_per_atom.data() + N,
      force_per_atom.data() + size_t(N) * 2,
      virial_output,
      potential_output);
    GPU_CHECK_KERNEL
  }
}

static bool get_expanded_box(const double rc, const Box& box, NEP::ExpandedBox& ebox)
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

static bool fill_expanded_box_always(const double rc, const Box& box, NEP::ExpandedBox& ebox)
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

// The candidate list holds each atom at most once, so use it for a small
// box only when even its skin shell cannot contain two periodic images.
static bool small_box_supports_candidates(
  const Box& box, const double skin, const NEP::ParaMB& paramb)
{
  if (!box.is_orthogonal || !box.pbc_x || !box.pbc_y || !box.pbc_z || paramb.MN_radial <= 0)
    return false;
  // The candidate shell uses the maximum radial cutoff. The small-box
  // evaluator may also admit angular neighbors outside the radial cutoff.
  for (int t = 0; t < paramb.num_types; ++t) {
    if (paramb.rc_angular[t] > paramb.rc_radial_max) return false;
  }
  const double min_height = 2.0 * (paramb.rc_radial_max + skin);
  const double lx = box.cpu_h[0], ly = box.cpu_h[4], lz = box.cpu_h[8];
  // Wrapped coordinates are bounded by the cell lengths. Leave room in the
  // skin for the different FP32 rounding in the small-box and candidate MICs.
  const double rounding_bound = 64.0 * std::numeric_limits<float>::epsilon() *
                                std::max(lx, std::max(ly, lz));
  return lx > min_height && ly > min_height && lz > min_height && rounding_bound < 0.01 * skin;
}

void NEP::resize_small_box_neighbors(size_t atoms, size_t radial, size_t angular, int batches)
{
  const size_t r = atoms * radial, a = atoms * angular;
  if (small_box_data.NN_radial.size() == atoms && small_box_data.NL_radial.size() == r &&
      small_box_data.NL_angular.size() == a) return;
  printf("Small-box neighbor storage for %d trajectories: %.1f MiB.\n", batches,
    (2 * atoms * sizeof(int) + (r + a) * (sizeof(int) + 3 * sizeof(float))) / 1048576.0);
  small_box_data.NN_radial.resize(atoms);
  small_box_data.NN_angular.resize(atoms);
  small_box_data.NL_radial.resize(r);
  small_box_data.NL_angular.resize(a);
  small_box_data.r12.resize(3 * (r + a));
}

bool NEP::prepare_batch_expanded_boxes(const Box& box, size_t atoms)
{
  if (box.npt_batch || !expanded_box_snapshot.matches(box)) {
    host_batch_eboxes.resize(box.batch_count);
    host_candidate_lane_mask.assign(box.batch_count, 0);
    batch_has_small_box = false;
    batch_has_candidate_lane = false;
    for (int b = 0; b < box.batch_count; ++b) {
      const bool small = fill_expanded_box_always(
        paramb.rc_radial_max, box.batch_boxes_host[b], host_batch_eboxes[b]);
      const bool candidate = box.native_force_batch && !box.npt_batch &&
        small_box_supports_candidates(box.batch_boxes_host[b], neighbor_manager.get_skin(), paramb);
      host_candidate_lane_mask[b] = candidate;
      batch_has_candidate_lane |= candidate;
      if (small)
        batch_has_small_box = true;
    }
    if (batch_has_small_box) {
      if (small_box_data.batch_eboxes.size() != static_cast<size_t>(box.batch_count))
        small_box_data.batch_eboxes.resize(box.batch_count);
      small_box_data.batch_eboxes.copy_from_host(host_batch_eboxes.data());
      if (batch_has_candidate_lane) {
        if (candidate_lane_mask.size() != static_cast<size_t>(box.batch_count))
          candidate_lane_mask.resize(box.batch_count);
        candidate_lane_mask.copy_from_host(host_candidate_lane_mask.data());
      }
    }
    if (box.npt_batch)
      expanded_box_snapshot.boxes.clear();
    else
      expanded_box_snapshot.save(box);
  }
  if (batch_has_small_box) {
    size_t candidates = 0;
    for (int b = 0; b < box.batch_count; ++b) {
      size_t count = get_lane_size_host(box, b, static_cast<int>(atoms));
      for (int i = 0; i < 3 && count < 2000; ++i) count *= host_batch_eboxes[b].num_cells[i];
      candidates = std::max(candidates, count);
    }
    candidates = std::min(candidates, size_t(2000));
    const size_t radial = std::max(small_box_data.NL_radial.size() / atoms,
      std::min(candidates, static_cast<size_t>(paramb.MN_radial)));
    const size_t angular = std::max(small_box_data.NL_angular.size() / atoms,
      std::min(candidates, static_cast<size_t>(paramb.MN_angular)));
    resize_small_box_neighbors(atoms, radial, angular, box.batch_count);
  }
  return batch_has_small_box;
}

void NEP::compute(
  Box& box,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position_per_atom,
  GPU_Vector<double>& potential_per_atom,
  GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& virial_per_atom)
{
  latest_native_batch_large_box_ = false;
  latest_large_box_ = false;
  latest_batch_plane_flux_step_ = -1;
  bool is_small_box = false;
  if (box.batch_boxes_host != nullptr) {
    is_small_box = prepare_batch_expanded_boxes(box, type.size());
  } else {
    expanded_box_snapshot.boxes.clear();
    is_small_box = get_expanded_box(paramb.rc_radial_max, box, ebox);
    uniform_small_candidates = is_small_box && box.native_force_batch && !box.npt_batch &&
      small_box_supports_candidates(box, neighbor_manager.get_skin(), paramb);
    if (is_small_box) {
      allocate_small_box_neighbors(small_box_data, type.size(), box, ebox.num_cells);
    }
  }
  if (is_small_box) {
    compute_small_box(
      box, type, position_per_atom, potential_per_atom, force_per_atom, virial_per_atom);
  } else {
    compute_large_box(
      box, type, position_per_atom, potential_per_atom, force_per_atom, virial_per_atom);
  }
  batch_plane_flux_.enabled = 0;
  latest_large_box_ = !is_small_box && N1 == 0 && static_cast<size_t>(N2) == type.size();
  latest_native_batch_large_box_ = box.native_force_batch && latest_large_box_;
  if (has_dftd3) {
    dftd3.compute(
      box, type, position_per_atom, potential_per_atom, force_per_atom, virial_per_atom);
  }
}

static __global__ void find_descriptor(
  const float temperature,
  NEP::ParaMB paramb,
  NEP::ANN annmb,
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
  double* g_virial,
  float* g_sum_fxyz)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x + N1;
  if (n1 < N2) {
    const Box& atom_box = get_atom_box(box, n1, N);
    int t1 = g_type[n1];
    double x1 = g_x[n1];
    double y1 = g_y[n1];
    double z1 = g_z[n1];
    float q[MAX_DIM] = {0.0f};

    // get radial descriptors
    for (int i1 = 0; i1 < g_NN[n1]; ++i1) {
      int n2 = g_NL[static_cast<size_t>(N) * i1 + n1];
      float x12 = g_x[n2] - x1;
      float y12 = g_y[n2] - y1;
      float z12 = g_z[n2] - z1;
      apply_mic(atom_box, x12, y12, z12);
      float d12 = sqrt(x12 * x12 + y12 * y12 + z12 * z12);
      float fc12;
      int t2 = g_type[n2];
      float rc = (paramb.rc_radial[t1] + paramb.rc_radial[t2]) * 0.5f;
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
        apply_mic(atom_box, x12, y12, z12);
        float d12 = sqrt(x12 * x12 + y12 * y12 + z12 * z12);
        float fc12;
        int t2 = g_type[n2];
        float rc = (paramb.rc_angular[t1] + paramb.rc_angular[t2]) * 0.5f;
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
        g_sum_fxyz[static_cast<size_t>(N) * (n * ((paramb.L_max + 1) * (paramb.L_max + 1) - 1) + abc) + n1] = s[abc];
      }
    }

    // normalize descriptor
    q[annmb.dim - 1] = temperature;
    for (int d = 0; d < annmb.dim; ++d) {
      q[d] = q[d] * annmb.q_scaler[d];
    }

    // get energy and energy gradient
    float F = 0.0f, Fp[MAX_DIM] = {0.0f};

    apply_ann_one_layer(
      annmb.dim, annmb.num_neurons1, annmb.w0[t1], annmb.b0[t1], annmb.w1[t1], annmb.b1, q, F, Fp);
    if (g_pe) g_pe[n1] += F;

    for (int d = 0; d < annmb.dim; ++d) {
      g_Fp[static_cast<size_t>(N) * d + n1] = Fp[d] * annmb.q_scaler[d];
    }
  }
}

void NEP::compute_large_box(
  const float temperature,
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

  reserve_partial_forces(nep_data, size_t(N) * paramb.MN_angular);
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
    position_per_atom.data() + size_t(N) * 2,
    neighbor_manager.get_candidate_NN().data(),
    neighbor_manager.get_candidate_NL().data(),
    nep_data.NN_radial.data(),
    nep_data.NL_radial.data(),
    nep_data.NN_angular.data(),
    nep_data.NL_angular.data());
  GPU_CHECK_KERNEL

  if (num_calls++ % 1000 == 0)
    report_neighbors(N, num_calls - 1, paramb, nep_data.NN_radial.data(),
      nep_data.NN_angular.data(), nep_data.neighbor_max);

  find_descriptor<<<grid_size, BLOCK_SIZE>>>(
    temperature,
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
    position_per_atom.data() + size_t(N) * 2,
    potential_output,
    nep_data.Fp.data(),
    virial_output,
    nep_data.sum_fxyz.data());
  GPU_CHECK_KERNEL

  find_force_radial<<<grid_size, BLOCK_SIZE>>>(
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
    position_per_atom.data() + size_t(N) * 2,
    nep_data.Fp.data(),
    force_per_atom.data(),
    force_per_atom.data() + N,
    force_per_atom.data() + size_t(N) * 2,
    virial_output);
  GPU_CHECK_KERNEL

    find_partial_force_angular<><<<grid_size, BLOCK_SIZE>>>(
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
    position_per_atom.data() + size_t(N) * 2,
    nep_data.Fp.data(),
    nep_data.sum_fxyz.data(),
    nep_data.f12x.data(),
    nep_data.f12y.data(),
    nep_data.f12z.data());
  GPU_CHECK_KERNEL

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

  if (zbl.enabled) {
    find_force_ZBL<false><<<grid_size, BLOCK_SIZE>>>(
      paramb, N, zbl, N1, N2, box, nep_data.NN_angular.data(), nep_data.NL_angular.data(),
      type.data(), position_per_atom.data(), position_per_atom.data() + N,
      position_per_atom.data() + size_t(N) * 2, force_per_atom.data(), force_per_atom.data() + N,
      force_per_atom.data() + size_t(N) * 2, virial_output, potential_output);
    GPU_CHECK_KERNEL
  }
}

// small box possibly used for active learning:
void NEP::compute_small_box(
  const float temperature,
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

  build_small_box_neighbors(box, type, position_per_atom);
  const size_t size_x12 = small_box_data.NL_radial.size();
  const size_t size_angular = small_box_data.NL_angular.size();

  if (num_calls++ % 1000 == 0)
    report_neighbors(N, num_calls - 1, paramb, small_box_data.NN_radial.data(),
      small_box_data.NN_angular.data(), nep_data.neighbor_max);

  find_descriptor_small_box<<<grid_size, BLOCK_SIZE>>>(
    temperature,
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
    small_box_data.r12.data() + size_x12 * 3 + size_angular,
    small_box_data.r12.data() + size_x12 * 3 + size_angular * 2,
    potential_output,
    nep_data.Fp.data(),
    virial_output,
    nep_data.sum_fxyz.data());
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
    force_per_atom.data(),
    force_per_atom.data() + N,
    force_per_atom.data() + size_t(N) * 2,
    virial_output);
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
    small_box_data.r12.data() + size_x12 * 3 + size_angular,
    small_box_data.r12.data() + size_x12 * 3 + size_angular * 2,
    nep_data.Fp.data(),
    nep_data.sum_fxyz.data(),
    force_per_atom.data(),
    force_per_atom.data() + N,
    force_per_atom.data() + size_t(N) * 2,
    virial_output);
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
      small_box_data.r12.data() + size_x12 * 3 + size_angular,
      small_box_data.r12.data() + size_x12 * 3 + size_angular * 2,
      force_per_atom.data(),
      force_per_atom.data() + N,
      force_per_atom.data() + size_t(N) * 2,
      virial_output,
      potential_output);
    GPU_CHECK_KERNEL
  }
}

void NEP::compute(
  const float temperature,
  Box& box,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position_per_atom,
  GPU_Vector<double>& potential_per_atom,
  GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& virial_per_atom)
{
  latest_native_batch_large_box_ = false;
  latest_large_box_ = false;
  latest_batch_plane_flux_step_ = -1;
  bool is_small_box = false;
  if (box.batch_boxes_host != nullptr) {
    is_small_box = prepare_batch_expanded_boxes(box, type.size());
  } else {
    expanded_box_snapshot.boxes.clear();
    is_small_box = get_expanded_box(paramb.rc_radial_max, box, ebox);
    uniform_small_candidates = is_small_box && box.native_force_batch && !box.npt_batch &&
      small_box_supports_candidates(box, neighbor_manager.get_skin(), paramb);
    if (is_small_box) {
      allocate_small_box_neighbors(small_box_data, type.size(), box, ebox.num_cells);
    }
  }

  if (is_small_box) {
    compute_small_box(
      temperature,
      box,
      type,
      position_per_atom,
      potential_per_atom,
      force_per_atom,
      virial_per_atom);
  } else {
    compute_large_box(
      temperature,
      box,
      type,
      position_per_atom,
      potential_per_atom,
      force_per_atom,
      virial_per_atom);
  }

  if (has_dftd3) {
    dftd3.compute(
      box, type, position_per_atom, potential_per_atom, force_per_atom, virial_per_atom);
  }
}

const GPU_Vector<int>& NEP::get_NN_radial_ptr() { return nep_data.NN_radial; }

const GPU_Vector<int>& NEP::get_NL_radial_ptr() { return nep_data.NL_radial; }
