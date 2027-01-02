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

This is the multi-GPU (single-node) version. It has good parallel efficiency
when there is NVlink, but is also not very bad when there is only PCI-E.
------------------------------------------------------------------------------*/

#include "nep_multigpu.cuh"
#include "utilities/common.cuh"
#include "neighbor_capacity.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/nep_parameters.cuh"
#include "utilities/nep_utilities.cuh"
#include "utilities/run_input.cuh"
#include <algorithm>
#include <cstddef>
#include <iostream>
#include <string>
#include <thrust/execution_policy.h>
#include <thrust/scan.h>
#include <vector>
#include <cstring>

#ifdef USE_HIP
#define NEP_STREAM_SYNCHRONIZE hipStreamSynchronize
#define NEP_PEER_ALREADY_ENABLED hipErrorPeerAccessAlreadyEnabled
#else
#define NEP_STREAM_SYNCHRONIZE cudaStreamSynchronize
#define NEP_PEER_ALREADY_ENABLED cudaErrorPeerAccessAlreadyEnabled
#endif

const std::string ELEMENTS[NUM_ELEMENTS] = {
  "H",  "He", "Li", "Be", "B",  "C",  "N",  "O",  "F",  "Ne", "Na", "Mg", "Al", "Si", "P",  "S",
  "Cl", "Ar", "K",  "Ca", "Sc", "Ti", "V",  "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge",
  "As", "Se", "Br", "Kr", "Rb", "Sr", "Y",  "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
  "In", "Sn", "Sb", "Te", "I",  "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd",
  "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W",  "Re", "Os", "Ir", "Pt", "Au", "Hg",
  "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U",  "Np", "Pu"};

void NEP_MULTIGPU::initialize_dftd3(const RunInput& run_input)
{
  if (run_input.contains("dftd3")) {
    PRINT_INPUT_ERROR("dftd3 has not been implemented for multi-GPU version.");
  }
}

NEP_MULTIGPU::NEP_MULTIGPU(
  const int num_gpus,
  const char* file_potential,
  const int num_atoms,
  const int partition_direction_input,
  const RunInput& run_input)
{

  printf("Try to use %d GPUs for the NEP part.\n", num_gpus);

  partition_direction = partition_direction_input;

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
  if (MN_radial > 819) {
    std::cout << "The maximum number of neighbors exceeds 819. Please reduce this value."
              << std::endl;
    exit(1);
  }
  printf("    MN_radial = %d.\n", MN_radial);
  printf("    MN_angular = %d.\n", MN_angular);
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
  annmb[0].num_neurons1 = get_int_from_token(tokens[1], __FILE__, __LINE__);
  annmb[0].dim = (paramb.n_max_radial + 1) + paramb.dim_angular;
  nep_model_type = paramb.model_type;
  if (paramb.model_type == 3) {
    annmb[0].dim += 1;
  }
  printf("    ANN = %d-%d-1.\n", annmb[0].dim, annmb[0].num_neurons1);

  // calculated parameters:
  rc = paramb.rc_radial_max; // largest cutoff
  paramb.num_types_sq = paramb.num_types * paramb.num_types;

  annmb[0].num_para_ann = (annmb[0].dim + 2) * annmb[0].num_neurons1 * paramb.num_types + 1;

  printf("    number of neural network parameters = %d.\n", annmb[0].num_para_ann);
  int num_para_descriptor =
    paramb.num_types_sq * ((paramb.n_max_radial + 1) * (paramb.basis_size_radial + 1) +
                           (paramb.n_max_angular + 1) * (paramb.basis_size_angular + 1));
  printf("    number of descriptor parameters = %d.\n", num_para_descriptor);
  annmb[0].num_para = annmb[0].num_para_ann + num_para_descriptor;
  printf("    total number of parameters = %d\n", annmb[0].num_para);

  paramb.num_c_radial =
    paramb.num_types_sq * (paramb.n_max_radial + 1) * (paramb.basis_size_radial + 1);

  // NN and descriptor parameters
  std::vector<float> parameters(annmb[0].num_para + annmb[0].dim);
  for (int n = 0; n < annmb[0].num_para + annmb[0].dim; ++n) {
    tokens = get_tokens(input);
    parameters[n] = get_double_from_token(tokens[0], __FILE__, __LINE__);
  }
  std::vector<float> descriptor_parameters = get_descriptor_parameters_type_pair(
    parameters,
    annmb[0].num_para_ann,
    paramb.num_types,
    paramb.n_max_radial,
    paramb.n_max_angular,
    paramb.basis_size_radial,
    paramb.basis_size_angular);

  // flexible zbl potential parameters
  if (zbl.flexible) {
    int num_type_zbl = (paramb.num_types * (paramb.num_types + 1)) / 2;
    for (int d = 0; d < 10 * num_type_zbl; ++d) {
      tokens = get_tokens(input);
      zbl.para[d] = get_double_from_token(tokens[0], __FILE__, __LINE__);
    }
    zbl.num_types = paramb.num_types;
  }

  paramb.num_gpus = num_gpus;
  if (num_gpus < 1 || num_gpus > 16) {
    PRINT_INPUT_ERROR("NEP_MULTIGPU supports between 1 and 16 GPUs.");
  }
  nep_temp_data.num_atoms_per_gpu = num_atoms;
  if (num_gpus > 1) {
    nep_temp_data.num_atoms_per_gpu = (num_atoms * 1.25) / num_gpus;
  }

  for (int gpu = 0; gpu < num_gpus; ++gpu) {
    annmb[gpu].num_para_ann = annmb[0].num_para_ann;
    annmb[gpu].num_para = annmb[0].num_para;
    annmb[gpu].dim = annmb[0].dim;
    annmb[gpu].num_neurons1 = annmb[0].num_neurons1;
#ifndef ZHEYONG
    CHECK(gpuSetDevice(gpu));
#endif

    nep_data[gpu].parameters.resize(annmb[gpu].num_para + annmb[gpu].dim);
    nep_data[gpu].parameters.copy_from_host(parameters.data());
    nep_data[gpu].descriptor_parameters_type_pair.resize(num_para_descriptor);
    nep_data[gpu].descriptor_parameters_type_pair.copy_from_host(descriptor_parameters.data());

    update_potential(nep_data[gpu].parameters.data(), annmb[gpu]);
    annmb[gpu].c_type_pair = nep_data[gpu].descriptor_parameters_type_pair.data();
    annmb[gpu].q_scaler = nep_data[gpu].parameters.data() + annmb[gpu].num_para;

    nep_data[gpu].cell_count.resize(num_atoms);
    nep_data[gpu].cell_count_sum.resize(num_atoms);
    nep_data[gpu].cell_contents.resize(num_atoms);

    CHECK(gpuStreamCreate(&nep_data[gpu].stream));
    CHECK(gpuEventCreateWithFlags(&nep_data[gpu].done, gpuEventDisableTiming));
#ifndef ZHEYONG
    if (gpu != 0) {
      int accessible = 0;
      CHECK(gpuDeviceCanAccessPeer(&accessible, gpu, 0));
      if (accessible) {
        const gpuError_t status = gpuDeviceEnablePeerAccess(0, 0);
        if (status != gpuSuccess && status != NEP_PEER_ALREADY_ENABLED) direct_peer_ = false;
        if (status != gpuSuccess) gpuGetLastError();
      } else {
        direct_peer_ = false;
      }
    }
#endif
  }

  CHECK(gpuSetDevice(0));
  CHECK(gpuEventCreateWithFlags(&input_ready_, gpuEventDisableTiming));

  nep_temp_data.cell_count_sum_cpu.resize(num_atoms);
  nep_temp_data.cell_count.resize(num_atoms);
  nep_temp_data.cell_count_sum.resize(num_atoms);
  nep_temp_data.cell_contents.resize(num_atoms);

  allocate_memory();

  initialize_dftd3(run_input);
}

void NEP_MULTIGPU::allocate_memory()
{
  for (int gpu = 0; gpu < paramb.num_gpus; ++gpu) {

#ifndef ZHEYONG
    CHECK(gpuSetDevice(gpu));
#endif

    nep_data[gpu].NN_radial.resize(nep_temp_data.num_atoms_per_gpu);
    nep_data[gpu].NL_radial.resize(static_cast<size_t>(nep_temp_data.num_atoms_per_gpu) * paramb.MN_radial);
    nep_data[gpu].NN_angular.resize(nep_temp_data.num_atoms_per_gpu);
    nep_data[gpu].NL_angular.resize(static_cast<size_t>(nep_temp_data.num_atoms_per_gpu) * paramb.MN_angular);
    nep_data[gpu].reference_cell.resize(nep_temp_data.num_atoms_per_gpu);
    nep_data[gpu].Fp.resize(static_cast<size_t>(nep_temp_data.num_atoms_per_gpu) * annmb[gpu].dim);
    nep_data[gpu].sum_fxyz.resize(static_cast<size_t>(nep_temp_data.num_atoms_per_gpu) * (paramb.n_max_angular + 1) *
      ((paramb.L_max + 1) * (paramb.L_max + 1) - 1));
    nep_data[gpu].type.resize(nep_temp_data.num_atoms_per_gpu);
    nep_data[gpu].position.resize(static_cast<size_t>(nep_temp_data.num_atoms_per_gpu) * 3);
    nep_data[gpu].potential.resize(nep_temp_data.num_atoms_per_gpu);
    nep_data[gpu].force.resize(static_cast<size_t>(nep_temp_data.num_atoms_per_gpu) * 3);
    nep_data[gpu].virial.resize(static_cast<size_t>(nep_temp_data.num_atoms_per_gpu) * 9);
  }

  CHECK(gpuSetDevice(0));

  nep_temp_data.type.resize(nep_temp_data.num_atoms_per_gpu);
  nep_temp_data.position.resize(static_cast<size_t>(nep_temp_data.num_atoms_per_gpu) * 3);
  nep_temp_data.potential.resize(nep_temp_data.num_atoms_per_gpu);
  nep_temp_data.force.resize(static_cast<size_t>(nep_temp_data.num_atoms_per_gpu) * 3);
  nep_temp_data.virial.resize(static_cast<size_t>(nep_temp_data.num_atoms_per_gpu) * 9);
}

NEP_MULTIGPU::~NEP_MULTIGPU(void)
{
  for (int gpu = 0; gpu < paramb.num_gpus; ++gpu) {
#ifndef ZHEYONG
    CHECK(gpuSetDevice(gpu));
#endif
    CHECK(gpuEventDestroy(nep_data[gpu].done));
    CHECK(gpuStreamDestroy(nep_data[gpu].stream));
  }
  CHECK(gpuSetDevice(0));
  CHECK(gpuEventDestroy(input_ready_));
}

void NEP_MULTIGPU::update_potential(float* parameters, ANN& ann)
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

static __device__ void find_cell_id(
  const int partition_direction,
  const Box& box,
  const double x,
  const double y,
  const double z,
  const double rc_inv,
  const int nx,
  const int ny,
  const int nz,
  int& cell_id_x,
  int& cell_id_y,
  int& cell_id_z,
  int& cell_id)
{
  const double sx = box.cpu_h[9] * x + box.cpu_h[10] * y + box.cpu_h[11] * z;
  const double sy = box.cpu_h[12] * x + box.cpu_h[13] * y + box.cpu_h[14] * z;
  const double sz = box.cpu_h[15] * x + box.cpu_h[16] * y + box.cpu_h[17] * z;
  cell_id_x = floor(sx * box.thickness_x * rc_inv);
  cell_id_y = floor(sy * box.thickness_y * rc_inv);
  cell_id_z = floor(sz * box.thickness_z * rc_inv);

  if (!box.pbc_x) cell_id_x = max(0, min(nx - 1, cell_id_x));
  else { while (cell_id_x < 0) cell_id_x += nx; while (cell_id_x >= nx) cell_id_x -= nx; }
  if (!box.pbc_y) cell_id_y = max(0, min(ny - 1, cell_id_y));
  else { while (cell_id_y < 0) cell_id_y += ny; while (cell_id_y >= ny) cell_id_y -= ny; }
  if (!box.pbc_z) cell_id_z = max(0, min(nz - 1, cell_id_z));
  else { while (cell_id_z < 0) cell_id_z += nz; while (cell_id_z >= nz) cell_id_z -= nz; }
  if (partition_direction == 0) {
    cell_id = cell_id_y + ny * (cell_id_z + nz * cell_id_x);
  } else if (partition_direction == 1) {
    cell_id = cell_id_x + nx * (cell_id_z + nz * cell_id_y);
  } else {
    cell_id = cell_id_x + nx * (cell_id_y + ny * cell_id_z);
  }
}

static __device__ void find_cell_id(
  const int partition_direction,
  const Box& box,
  const double x,
  const double y,
  const double z,
  const double rc_inv,
  const int nx,
  const int ny,
  const int nz,
  int& cell_id)
{
  int cell_id_x, cell_id_y, cell_id_z;
  find_cell_id(
    partition_direction,
    box,
    x,
    y,
    z,
    rc_inv,
    nx,
    ny,
    nz,
    cell_id_x,
    cell_id_y,
    cell_id_z,
    cell_id);
}

static __global__ void find_cell_counts(
  const int partition_direction,
  const Box box,
  const int N,
  int* cell_count,
  const double* x,
  const double* y,
  const double* z,
  const int nx,
  const int ny,
  const int nz,
  const double rc_inv)
{
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < N) {
    int cell_id;
    find_cell_id(partition_direction, box, x[n1], y[n1], z[n1], rc_inv, nx, ny, nz, cell_id);
    atomicAdd(&cell_count[cell_id], 1);
  }
}

static __global__ void find_cell_contents(
  const int partition_direction,
  const Box box,
  const int N,
  int* cell_count,
  const int* cell_count_sum,
  int* cell_contents,
  const double* x,
  const double* y,
  const double* z,
  const int nx,
  const int ny,
  const int nz,
  const double rc_inv)
{
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < N) {
    int cell_id;
    find_cell_id(partition_direction, box, x[n1], y[n1], z[n1], rc_inv, nx, ny, nz, cell_id);
    const int ind = atomicAdd(&cell_count[cell_id], 1);
    cell_contents[cell_count_sum[cell_id] + ind] = n1;
  }
}

static void __global__ set_to_zero(int size, int* data)
{
  int n = threadIdx.x + blockIdx.x * blockDim.x;
  if (n < size) {
    data[n] = 0;
  }
}

static void find_cell_list(
  gpuStream_t& stream,
  const int partition_direction,
  const double rc,
  const int* num_bins,
  Box& box,
  const int N,
  const GPU_Vector<double>& position_per_atom,
  GPU_Vector<int>& cell_count,
  GPU_Vector<int>& cell_count_sum,
  GPU_Vector<int>& cell_contents)
{
  const int offset = position_per_atom.size() / 3;
  const int block_size = 256;
  const int grid_size = (N - 1) / block_size + 1;
  const double rc_inv = 1.0 / rc;
  const double* x = position_per_atom.data();
  const double* y = position_per_atom.data() + offset;
  const double* z = position_per_atom.data() + offset * 2;
  const int N_cells = num_bins[0] * num_bins[1] * num_bins[2];

  // number of cells is allowed to be larger than the number of atoms
  if (N_cells > cell_count.size()) {
    cell_count.resize(N_cells);
    cell_count_sum.resize(N_cells);
  }

  set_to_zero<<<(cell_count.size() - 1) / 64 + 1, 64, 0, stream>>>(
    cell_count.size(), cell_count.data());
  GPU_CHECK_KERNEL

  set_to_zero<<<(cell_count_sum.size() - 1) / 64 + 1, 64, 0, stream>>>(
    cell_count_sum.size(), cell_count_sum.data());
  GPU_CHECK_KERNEL

  find_cell_counts<<<grid_size, block_size, 0, stream>>>(
    partition_direction,
    box,
    N,
    cell_count.data(),
    x,
    y,
    z,
    num_bins[0],
    num_bins[1],
    num_bins[2],
    rc_inv);
  GPU_CHECK_KERNEL

  thrust::exclusive_scan(
#ifdef USE_HIP
    thrust::hip::par.on(stream),
#else
    thrust::cuda::par.on(stream),
#endif
    cell_count.data(),
    cell_count.data() + N_cells,
    cell_count_sum.data());

  set_to_zero<<<(cell_count.size() - 1) / 64 + 1, 64, 0, stream>>>(
    cell_count.size(), cell_count.data());
  GPU_CHECK_KERNEL

  find_cell_contents<<<grid_size, block_size, 0, stream>>>(
    partition_direction,
    box,
    N,
    cell_count.data(),
    cell_count_sum.data(),
    cell_contents.data(),
    x,
    y,
    z,
    num_bins[0],
    num_bins[1],
    num_bins[2],
    rc_inv);
  GPU_CHECK_KERNEL
}

// Compare in float for the interior, but subtract the period in double near a seam.
static __device__ __forceinline__ void pair_mic(const Box& box, double& x, double& y, double& z)
{
  if (box.is_orthogonal &&
      (!box.pbc_x || fabsf(float(x)) < 0.5f * box.float_h[0]) &&
      (!box.pbc_y || fabsf(float(y)) < 0.5f * box.float_h[4]) &&
      (!box.pbc_z || fabsf(float(z)) < 0.5f * box.float_h[8])) return;
  apply_mic(box, x, y, z);
}

static __global__ void find_neighbor_list_large_box(
  NEP_MULTIGPU::ParaMB paramb,
  const int partition_direction,
  const int N,
  const int N1,
  const int N2,
  const int nx,
  const int ny,
  const int nz,
  const Box box,
  const int* g_type,
  const int* __restrict__ g_cell_count,
  const int* __restrict__ g_cell_count_sum,
  const int* __restrict__ g_cell_contents,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  int* g_NN_radial,
  int* g_NL_radial,
  int* g_NN_angular,
  int* g_NL_angular, double skin, bool rebuild, int4* reference)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x + N1;
  if (n1 >= N2) {
    return;
  }

  double x1 = g_x[n1];
  double y1 = g_y[n1];
  double z1 = g_z[n1];
  int t1 = g_type[n1];
  int count_radial = 0;
  int count_angular = 0;

  int candidates = 0;
  auto visit = [&](int n2) {
    if (n1 == n2) return;
    double dx = g_x[n2] - x1, dy = g_y[n2] - y1, dz = g_z[n2] - z1;
    pair_mic(box, dx, dy, dz);
    const float x = dx, y = dy, z = dz;
    const float r2 = x*x + y*y + z*z;
    const int t2 = g_type[n2];
    const float radial = (paramb.rc_radial[t1] + paramb.rc_radial[t2]) * 0.5f;
    const float angular = (paramb.rc_angular[t1] + paramb.rc_angular[t2]) * 0.5f;
    // Keep exact neighbors in front and the Verlet shell in the unused tail.
    if (rebuild && r2 >= (radial + skin) * (radial + skin)) return;
    const size_t tail = n1 + size_t(N) * candidates;
    if (r2 < radial * radial) {
      check_neighbor_capacity(count_radial, paramb.MN_radial);
      const size_t front = n1 + size_t(N) * count_radial++;
      if (front != tail && candidates < paramb.MN_radial) g_NL_radial[tail] = g_NL_radial[front];
      g_NL_radial[front] = n2;
      if (r2 < angular * angular) {
        check_neighbor_capacity(count_angular, paramb.MN_angular);
        g_NL_angular[size_t(count_angular++) * N + n1] = n2;
      }
    } else if (candidates < paramb.MN_radial) g_NL_radial[tail] = n2;
    ++candidates;
  };
  if (!rebuild && reference[n1].w >= 0) {
    for (int k = 0; k < reference[n1].w; ++k) visit(g_NL_radial[n1 + size_t(N) * k]);
    g_NN_radial[n1] = count_radial;
    g_NN_angular[n1] = count_angular;
    return;
  }
  int cell_id, cell_id_x, cell_id_y, cell_id_z;
  if (rebuild) {
    find_cell_id(partition_direction, box, x1, y1, z1, 2.0 / (paramb.rc_radial_max + skin),
                 nx, ny, nz, cell_id_x, cell_id_y, cell_id_z, cell_id);
  } else {
    // Shell overflow only disables list reuse for this center. Its old cells remain valid.
    const int4 ref = reference[n1];
    cell_id_x = ref.x;
    cell_id_y = ref.y;
    cell_id_z = ref.z;
    cell_id = partition_direction == 0 ? ref.y + ny * (ref.z + nz * ref.x) :
              partition_direction == 1 ? ref.x + nx * (ref.z + nz * ref.y) :
                                         ref.x + nx * (ref.y + ny * ref.z);
  }

  const int z_lim = box.pbc_z ? 2 : min(2, nz - 1);
  const int y_lim = box.pbc_y ? 2 : min(2, ny - 1);
  const int x_lim = box.pbc_x ? 2 : min(2, nx - 1);

  // A short periodic dimension can have fewer than five distinct bins.
  for (int zz = -z_lim; zz <= (box.pbc_z ? min(2, nz - 3) : z_lim); ++zz) {
    for (int yy = -y_lim; yy <= (box.pbc_y ? min(2, ny - 3) : y_lim); ++yy) {
      for (int xx = -x_lim; xx <= (box.pbc_x ? min(2, nx - 3) : x_lim); ++xx) {
        if ((!box.pbc_x && (cell_id_x + xx < 0 || cell_id_x + xx >= nx)) ||
            (!box.pbc_y && (cell_id_y + yy < 0 || cell_id_y + yy >= ny)) ||
            (!box.pbc_z && (cell_id_z + zz < 0 || cell_id_z + zz >= nz))) continue;
        int xxx = xx;
        int yyy = yy;
        int zzz = zz;
        if (cell_id_x + xx < 0)
          xxx += nx;
        else if (cell_id_x + xx >= nx)
          xxx -= nx;
        if (cell_id_y + yy < 0)
          yyy += ny;
        else if (cell_id_y + yy >= ny)
          yyy -= ny;
        if (cell_id_z + zz < 0)
          zzz += nz;
        else if (cell_id_z + zz >= nz)
          zzz -= nz;

        int neighbor_cell = cell_id;
        if (partition_direction == 0) {
          neighbor_cell += (xxx * nz + zzz) * ny + yyy;
        } else if (partition_direction == 1) {
          neighbor_cell += (yyy * nz + zzz) * nx + xxx;
        } else {
          neighbor_cell += (zzz * ny + yyy) * nx + xxx;
        }

        const int num_atoms_neighbor_cell = g_cell_count[neighbor_cell];
        const int num_atoms_previous_cells = g_cell_count_sum[neighbor_cell];

        for (int m = 0; m < num_atoms_neighbor_cell; ++m) {
          visit(g_cell_contents[num_atoms_previous_cells + m]);
        }
      }
    }
  }

  if (rebuild) reference[n1] = make_int4(cell_id_x, cell_id_y, cell_id_z,
    candidates <= paramb.MN_radial ? candidates : -1);
  g_NN_radial[n1] = count_radial;
  g_NN_angular[n1] = count_angular;
}

static __global__ void find_descriptor(
  NEP_MULTIGPU::ParaMB paramb,
  NEP_MULTIGPU::ANN annmb,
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
    int t1 = g_type[n1];
    double x1 = g_x[n1];
    double y1 = g_y[n1];
    double z1 = g_z[n1];
    float q[MAX_DIM] = {0.0f};

    // get radial descriptors
    for (int i1 = 0; i1 < g_NN[n1]; ++i1) {
      int n2 = g_NL[static_cast<size_t>(N) * i1 + n1];
      double x12double = g_x[n2] - x1;
      double y12double = g_y[n2] - y1;
      double z12double = g_z[n2] - z1;
      pair_mic(box, x12double, y12double, z12double);
      float x12 = float(x12double), y12 = float(y12double), z12 = float(z12double);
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
        double x12double = g_x[n2] - x1;
        double y12double = g_y[n2] - y1;
        double z12double = g_z[n2] - z1;
        pair_mic(box, x12double, y12double, z12double);
        float x12 = float(x12double), y12 = float(y12double), z12 = float(z12double);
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
      find_q(paramb.L_max, paramb.has_q_222, paramb.has_q_1111, paramb.has_q_112, paramb.has_q_123, paramb.has_q_233, paramb.has_q_134,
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

    if (g_pe) g_pe[n1] = F;

    for (int d = 0; d < annmb.dim; ++d) {
      g_Fp[static_cast<size_t>(N) * d + n1] = Fp[d] * annmb.q_scaler[d];
    }
  }
}

static __device__ __forceinline__ double atomicAdd_double(double* address, double val)
{
#if defined(USE_HIP) || (__CUDA_ARCH__ >= 600)
  return atomicAdd(address, val);
#else
  unsigned long long int* address_as_ull = (unsigned long long int*)address;
  unsigned long long int old = *address_as_ull, assumed;
  do {
    assumed = old;
    old = atomicCAS(
      address_as_ull,
      assumed,
      __double_as_longlong(val + __longlong_as_double(assumed)));
  } while (assumed != old);
  return __longlong_as_double(old);
#endif
}

static __global__ void build_radial_u(
  NEP_MULTIGPU::ParaMB paramb,
  NEP_MULTIGPU::ANN annmb,
  const int N,
  const int N1,
  const int N2,
  const int* __restrict__ g_type,
  const float* __restrict__ g_Fp,
  float* __restrict__ g_u)
{
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x + N1;
  if (n1 >= N2) return;
  const int t1 = g_type[n1];
  const int width = paramb.basis_size_radial + 1;
  const int pairs = t1 * paramb.num_types;
  for (int t2 = 0; t2 < paramb.num_types; ++t2) {
    const int tp = pairs + t2;
    for (int k = 0; k < width; ++k) {
      double sum = 0.0;
      for (int n = 0; n <= paramb.n_max_radial; ++n) {
        const int c_index = get_c_index(tp, n, k, paramb.n_max_radial, paramb.basis_size_radial);
        sum += double(g_Fp[size_t(N) * n + n1]) * double(annmb.c_type_pair[c_index]);
      }
      g_u[size_t(N) * (t2 * width + k) + n1] = float(sum);
    }
  }
}

static __global__ void find_force_radial(
  NEP_MULTIGPU::ParaMB paramb,
  NEP_MULTIGPU::ANN annmb,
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
  const float* __restrict__ g_u,
  double* g_fx,
  double* g_fy,
  double* g_fz,
  double* g_virial)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x + N1;
  if (n1 < N2) {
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
    const int width = paramb.basis_size_radial + 1;
    for (int i1 = 0; i1 < g_NN[n1]; ++i1) {
      int n2 = g_NL[static_cast<size_t>(N) * i1 + n1];
      int t2 = g_type[n2];
      double x12double = g_x[n2] - x1;
      double y12double = g_y[n2] - y1;
      double z12double = g_z[n2] - z1;
      pair_mic(box, x12double, y12double, z12double);
      float r12[3] = {float(x12double), float(y12double), float(z12double)};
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
      find_fn_and_fnp(paramb.basis_size_radial, rcinv, d12, fc12, fcp12, fn12, fnp12);
      if (g_u) {
        float slope12 = 0.0f;
        float slope21 = 0.0f;
        const size_t base12 = size_t(t2 * width) * N + n1;
        const size_t base21 = size_t(t1 * width) * N + n2;
        for (int k = 0; k < width; ++k) {
          slope12 += fnp12[k] * g_u[base12 + size_t(k) * N];
          slope21 += fnp12[k] * g_u[base21 + size_t(k) * N];
        }
        const float factor = (slope12 + slope21) * d12inv;
        for (int d = 0; d < 3; ++d) {
          f12[d] = factor * r12[d];
          f21[d] = -slope21 * d12inv * r12[d];
        }
      } else {
        for (int n = 0; n <= paramb.n_max_radial; ++n) {
          float gnp12 = 0.0f;
          float gnp21 = 0.0f;
          for (int k = 0; k <= paramb.basis_size_radial; ++k) {
            int c_index_12 = get_c_index(
              t1 * paramb.num_types + t2, n, k, paramb.n_max_radial, paramb.basis_size_radial);
            int c_index_21 = get_c_index(
              t2 * paramb.num_types + t1, n, k, paramb.n_max_radial, paramb.basis_size_radial);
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
      }
      if (g_u) {
        s_fx += f12[0];
        s_fy += f12[1];
        s_fz += f12[2];
      } else {
        s_fx += f12[0] - f21[0];
        s_fy += f12[1] - f21[1];
        s_fz += f12[2] - f21[2];
      }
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
    g_fx[n1] = s_fx;
    g_fy[n1] = s_fy;
    g_fz[n1] = s_fz;
    if (g_virial) {
      // save virial
      // xx xy xz    0 3 4
      // yx yy yz    6 1 5
      // zx zy zz    7 8 2
      g_virial[n1 + size_t(0) * N] = s_sxx;
      g_virial[n1 + size_t(1) * N] = s_syy;
      g_virial[n1 + size_t(2) * N] = s_szz;
      g_virial[n1 + size_t(3) * N] = s_sxy;
      g_virial[n1 + size_t(4) * N] = s_sxz;
      g_virial[n1 + size_t(5) * N] = s_syz;
      g_virial[n1 + size_t(6) * N] = s_syx;
      g_virial[n1 + size_t(7) * N] = s_szx;
      g_virial[n1 + size_t(8) * N] = s_szy;
    }
  }
}

static __global__ void find_force_angular_direct(
  NEP_MULTIGPU::ParaMB paramb,
  NEP_MULTIGPU::ANN annmb,
  const int N,
  const int N_owned_begin,
  const int N_owned_end,
  const int N4,
  const int N5,
  const Box box,
  const int* g_NN_angular,
  const int* g_NL_angular,
  const int* __restrict__ g_type,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  const float* __restrict__ g_Fp,
  const float* __restrict__ g_sum_fxyz,
  double* g_fx,
  double* g_fy,
  double* g_fz,
  double* g_virial)
{
  const int n1 = blockIdx.x * blockDim.x + threadIdx.x + N4;
  if (n1 >= N5) return;
  const bool own1 = (n1 >= N_owned_begin && n1 < N_owned_end);
  const int nn = g_NN_angular[n1];
  if (!own1) {
    bool has_owned_neighbor = false;
    for (int i1 = 0; i1 < nn; ++i1) {
      const int n2 = g_NL_angular[n1 + size_t(N) * i1];
      if (n2 >= N_owned_begin && n2 < N_owned_end) {
        has_owned_neighbor = true;
        break;
      }
    }
    if (!has_owned_neighbor) return;
  }

  float Fp[MAX_DIM_ANGULAR] = {0.0f};
  float sum_fxyz[NUM_OF_ABC * MAX_NUM_N];
  for (int d = 0; d < paramb.dim_angular; ++d) {
    Fp[d] = g_Fp[static_cast<size_t>(N) * (paramb.n_max_radial + 1 + d) + n1];
  }
  const int harmonics = (paramb.L_max + 1) * (paramb.L_max + 1) - 1;
  for (int n = 0; n < paramb.n_max_angular + 1; ++n) {
    for (int abc = 0; abc < harmonics; ++abc) {
      sum_fxyz[n * NUM_OF_ABC + abc] =
        g_sum_fxyz[static_cast<size_t>(N) * (n * harmonics + abc) + n1];
    }
  }

  const int t1 = g_type[n1];
  const double x1 = g_x[n1];
  const double y1 = g_y[n1];
  const double z1 = g_z[n1];
  double s_fx = 0.0, s_fy = 0.0, s_fz = 0.0;
  for (int i1 = 0; i1 < nn; ++i1) {
    const int n2 = g_NL_angular[n1 + size_t(N) * i1];
    const bool own2 = (n2 >= N_owned_begin && n2 < N_owned_end);
    if (!own1 && !own2) continue;
    double x12double = g_x[n2] - x1;
    double y12double = g_y[n2] - y1;
    double z12double = g_z[n2] - z1;
    pair_mic(box, x12double, y12double, z12double);
    float r12[3] = {float(x12double), float(y12double), float(z12double)};
    float d12 = sqrt(r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2]);
    float f12[3] = {0.0f};
    float fc12, fcp12;
    const int t2 = g_type[n2];
    const float rc = (paramb.rc_angular[t1] + paramb.rc_angular[t2]) * 0.5f;
    const float rcinv = 1.0f / rc;
    find_fc_and_fcp(rc, rcinv, d12, fc12, fcp12);

    float fn12[MAX_NUM_N];
    float fnp12[MAX_NUM_N];
    find_fn_and_fnp(paramb.basis_size_angular, rcinv, d12, fc12, fcp12, fn12, fnp12);
    for (int n = 0; n <= paramb.n_max_angular; ++n) {
      float gn12 = 0.0f;
      float gnp12 = 0.0f;
      for (int k = 0; k <= paramb.basis_size_angular; ++k) {
        const int c_index = get_c_index(
          t1 * paramb.num_types + t2,
          n,
          k,
          paramb.n_max_angular,
          paramb.basis_size_angular,
          paramb.num_c_radial);
        gn12 += fn12[k] * annmb.c_type_pair[c_index];
        gnp12 += fnp12[k] * annmb.c_type_pair[c_index];
      }
      accumulate_f12(paramb.L_max, paramb.has_q_222, paramb.has_q_1111, paramb.has_q_112, paramb.has_q_123, paramb.has_q_233, paramb.has_q_134,
        paramb.num_L, n, paramb.n_max_angular + 1, d12, r12, gn12, gnp12, Fp, sum_fxyz, f12);
    }
    if (own1) {
      s_fx += double(f12[0]);
      s_fy += double(f12[1]);
      s_fz += double(f12[2]);
    }
    if (own2) {
      atomicAdd_double(&g_fx[n2], double(-f12[0]));
      atomicAdd_double(&g_fy[n2], double(-f12[1]));
      atomicAdd_double(&g_fz[n2], double(-f12[2]));
      if (g_virial) {
        atomicAdd_double(&g_virial[n2 + size_t(0) * N], double(-r12[0] * f12[0]));
        atomicAdd_double(&g_virial[n2 + size_t(1) * N], double(-r12[1] * f12[1]));
        atomicAdd_double(&g_virial[n2 + size_t(2) * N], double(-r12[2] * f12[2]));
        atomicAdd_double(&g_virial[n2 + size_t(3) * N], double(-r12[0] * f12[1]));
        atomicAdd_double(&g_virial[n2 + size_t(4) * N], double(-r12[0] * f12[2]));
        atomicAdd_double(&g_virial[n2 + size_t(5) * N], double(-r12[1] * f12[2]));
        atomicAdd_double(&g_virial[n2 + size_t(6) * N], double(-r12[1] * f12[0]));
        atomicAdd_double(&g_virial[n2 + size_t(7) * N], double(-r12[2] * f12[0]));
        atomicAdd_double(&g_virial[n2 + size_t(8) * N], double(-r12[2] * f12[1]));
      }
    }
  }
  if (own1) {
    atomicAdd_double(&g_fx[n1], s_fx);
    atomicAdd_double(&g_fy[n1], s_fy);
    atomicAdd_double(&g_fz[n1], s_fz);
  }
}

static __global__ void find_partial_force_angular(
  NEP_MULTIGPU::ParaMB paramb,
  NEP_MULTIGPU::ANN annmb,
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
  float* g_f12z)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x + N1;
  if (n1 < N2) {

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

    int t1 = g_type[n1];
    double x1 = g_x[n1];
    double y1 = g_y[n1];
    double z1 = g_z[n1];
    for (int i1 = 0; i1 < g_NN_angular[n1]; ++i1) {
      size_t index = size_t(i1) * N + n1;
      int n2 = g_NL_angular[n1 + size_t(N) * i1];
      double x12double = g_x[n2] - x1;
      double y12double = g_y[n2] - y1;
      double z12double = g_z[n2] - z1;
      pair_mic(box, x12double, y12double, z12double);
      float r12[3] = {float(x12double), float(y12double), float(z12double)};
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
        accumulate_f12(paramb.L_max, paramb.has_q_222, paramb.has_q_1111, paramb.has_q_112, paramb.has_q_123, paramb.has_q_233, paramb.has_q_134,
          paramb.num_L, n, paramb.n_max_angular + 1, d12, r12, gn12, gnp12, Fp, sum_fxyz, f12);
      }
      g_f12x[index] = f12[0];
      g_f12y[index] = f12[1];
      g_f12z[index] = f12[2];
    }
  }
}

static __global__ void find_force_ZBL(
  NEP_MULTIGPU::ParaMB paramb,
  const int N,
  const NEP_MULTIGPU::ZBL zbl,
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
    int type1 = g_type[n1];
    int zi = zbl.atomic_numbers[type1];
    float pow_zi = pow(float(zi), 0.23f);
    for (int i1 = 0; i1 < g_NN[n1]; ++i1) {
      int n2 = g_NL[n1 + size_t(N) * i1];
      double x12double = g_x[n2] - x1;
      double y12double = g_y[n2] - y1;
      double z12double = g_z[n2] - z1;
      pair_mic(box, x12double, y12double, z12double);
      float r12[3] = {float(x12double), float(y12double), float(z12double)};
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
    g_fx[n1] += s_fx;
    g_fy[n1] += s_fy;
    g_fz[n1] += s_fz;
    if (g_virial) {
      g_virial[n1 + size_t(0) * N] += s_sxx;
      g_virial[n1 + size_t(1) * N] += s_syy;
      g_virial[n1 + size_t(2) * N] += s_szz;
      g_virial[n1 + size_t(3) * N] += s_sxy;
      g_virial[n1 + size_t(4) * N] += s_sxz;
      g_virial[n1 + size_t(5) * N] += s_syz;
      g_virial[n1 + size_t(6) * N] += s_syx;
      g_virial[n1 + size_t(7) * N] += s_szx;
      g_virial[n1 + size_t(8) * N] += s_szy;
    }
    if (g_pe) g_pe[n1] += s_pe;
  }
}

static __global__ void distribute_position(
  const int num_atoms_gobal,
  const int num_atoms_local,
  const int N1,
  const int N2,
  const int N3,
  const int M0,
  const int M1,
  const int M2,
  const int* cell_contents,
  const int* g_type_global,
  const double* g_position_global,
  int* g_type_local,
  double* g_position_local)
{
  int n_local = blockIdx.x * blockDim.x + threadIdx.x;
  if (n_local < N3) {
    int n_global;
    if (n_local < N1) { // left
      n_global = cell_contents[n_local + M0];
    } else if (n_local < N2) { // middle
      n_global = cell_contents[n_local - N1 + M1];
    } else { // right
      n_global = cell_contents[n_local - N2 + M2];
    }

    g_type_local[n_local] = g_type_global[n_global];
    for (int d = 0; d < 3; ++d) {
      g_position_local[n_local + size_t(d) * num_atoms_local] =
        g_position_global[n_global + size_t(d) * num_atoms_gobal];
    }
  }
}

static __global__ void collect_properties(
  const int num_atoms_global,
  const int num_atoms_local,
  const int N1,
  const int N2,
  const int M1,
  const int* cell_contents,
  const double* g_force_local,
  const double* g_potential_local,
  const double* g_virial_local,
  double* g_force_global,
  double* g_potential_global,
  double* g_virial_global,
  const bool skip_energy,
  const bool skip_virial)
{
  int n_local = blockIdx.x * blockDim.x + threadIdx.x + N1;
  if (n_local < N2) {
    int n_global = cell_contents[n_local - N1 + M1];
    for (int d = 0; d < 3; ++d) {
      g_force_global[n_global + size_t(d) * num_atoms_global] =
        g_force_local[n_local + size_t(d) * num_atoms_local];
    }
    if (!skip_energy) g_potential_global[n_global] = g_potential_local[n_local];
    if (!skip_virial) {
      for (int d = 0; d < 9; ++d) {
        g_virial_global[n_global + size_t(d) * num_atoms_global] =
          g_virial_local[n_local + size_t(d) * num_atoms_local];
      }
    }
  }
}

void NEP_MULTIGPU::copy_via_host(
  void* destination, int destination_device, const void* source, int source_device, size_t bytes)
{
  if (!bytes) return;
  CHECK(gpuSetDevice(source_device));
  if (source_device == destination_device) {
    CHECK(gpuMemcpy(destination, source, bytes, gpuMemcpyDeviceToDevice));
  } else {
    if (host_transfer_.size() < bytes) host_transfer_.resize(bytes);
    CHECK(gpuMemcpy(host_transfer_.data(), source, bytes, gpuMemcpyDeviceToHost));
    CHECK(gpuSetDevice(destination_device));
    CHECK(gpuMemcpy(destination, host_transfer_.data(), bytes, gpuMemcpyHostToDevice));
  }
  CHECK(gpuSetDevice(0));
}

void NEP_MULTIGPU::distribute(const GPU_Vector<int>& type, const GPU_Vector<double>& position)
{
  const int N = type.size();
  const int capacity = nep_temp_data.num_atoms_per_gpu;
  CHECK(gpuSetDevice(0));
  if (direct_peer_) CHECK(gpuEventRecord(input_ready_, 0));
  for (int gpu = 0; gpu < paramb.num_gpus; ++gpu) {
    auto& data = nep_data[gpu];
#ifdef ZHEYONG
    const int device = 0;
#else
    const int device = gpu;
#endif
    if (direct_peer_) {
      CHECK(gpuSetDevice(device));
      CHECK(gpuStreamWaitEvent(data.stream, input_ready_, 0));
      distribute_position<<<(data.N3 - 1) / 64 + 1, 64, 0, data.stream>>>(
        N, capacity, data.N1, data.N2, data.N3, data.M0, data.M1, data.M2,
        nep_temp_data.cell_contents.data(), type.data(), position.data(), data.type.data(), data.position.data());
      GPU_CHECK_KERNEL
    } else {
      distribute_position<<<(data.N3 - 1) / 64 + 1, 64>>>(
        N, capacity, data.N1, data.N2, data.N3, data.M0, data.M1, data.M2,
        nep_temp_data.cell_contents.data(), type.data(), position.data(), nep_temp_data.type.data(), nep_temp_data.position.data());
      GPU_CHECK_KERNEL
      copy_via_host(data.type.data(), device, nep_temp_data.type.data(), 0, sizeof(int) * data.N3);
      for (int d = 0; d < 3; ++d)
        copy_via_host(data.position.data() + capacity * d, device,
                      nep_temp_data.position.data() + capacity * d, 0, sizeof(double) * data.N3);
    }
  }
  CHECK(gpuSetDevice(0));
}

void NEP_MULTIGPU::collect(GPU_Vector<double>& potential, GPU_Vector<double>& force, GPU_Vector<double>& virial,
                           bool skip_energy, bool skip_virial)
{
  const int N = potential.size();
  const int capacity = nep_temp_data.num_atoms_per_gpu;
  for (int gpu = 0; gpu < paramb.num_gpus; ++gpu) {
    auto& data = nep_data[gpu];
#ifdef ZHEYONG
    const int device = 0;
#else
    const int device = gpu;
#endif
    CHECK(gpuSetDevice(device));
    if (direct_peer_) {
      collect_properties<<<(data.N2 - data.N1 - 1) / 64 + 1, 64, 0, data.stream>>>(
        N, capacity, data.N1, data.N2, data.M1, nep_temp_data.cell_contents.data(),
        data.force.data(), data.potential.data(), data.virial.data(), force.data(), potential.data(), virial.data(),
        skip_energy, skip_virial);
      GPU_CHECK_KERNEL
      CHECK(gpuEventRecord(data.done, data.stream));
    } else {
      CHECK(NEP_STREAM_SYNCHRONIZE(data.stream));
      const size_t bytes = sizeof(double) * (data.N2 - data.N1);
      if (!skip_energy)
        copy_via_host(nep_temp_data.potential.data() + data.N1, 0, data.potential.data() + data.N1, device, bytes);
      for (int d = 0; d < 3; ++d)
        copy_via_host(nep_temp_data.force.data() + data.N1 + capacity * d, 0,
                      data.force.data() + data.N1 + capacity * d, device, bytes);
      if (!skip_virial)
        for (int d = 0; d < 9; ++d)
          copy_via_host(nep_temp_data.virial.data() + data.N1 + capacity * d, 0,
                        data.virial.data() + data.N1 + capacity * d, device, bytes);
      CHECK(gpuSetDevice(0));
      collect_properties<<<(data.N2 - data.N1 - 1) / 64 + 1, 64>>>(
        N, capacity, data.N1, data.N2, data.M1, nep_temp_data.cell_contents.data(),
        nep_temp_data.force.data(), nep_temp_data.potential.data(), nep_temp_data.virial.data(),
        force.data(), potential.data(), virial.data(), skip_energy, skip_virial);
      GPU_CHECK_KERNEL
    }
  }
  CHECK(gpuSetDevice(0));
  if (direct_peer_) for (int gpu = 0; gpu < paramb.num_gpus; ++gpu)
    CHECK(gpuStreamWaitEvent(0, nep_data[gpu].done, 0));
}

static __global__ void gpu_find_force_many_body(
  const int number_of_particles,
  const int N1,
  const int N2,
  const Box box,
  const int* g_neighbor_number,
  const int* g_neighbor_list,
  const float* __restrict__ g_f12x,
  const float* __restrict__ g_f12y,
  const float* __restrict__ g_f12z,
  const double* __restrict__ g_x,
  const double* __restrict__ g_y,
  const double* __restrict__ g_z,
  double* g_fx,
  double* g_fy,
  double* g_fz,
  double* g_virial)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x + N1;
  float s_fx = 0.0f;  // force_x
  float s_fy = 0.0f;  // force_y
  float s_fz = 0.0f;  // force_z
  float s_sxx = 0.0f; // virial_stress_xx
  float s_sxy = 0.0f; // virial_stress_xy
  float s_sxz = 0.0f; // virial_stress_xz
  float s_syx = 0.0f; // virial_stress_yx
  float s_syy = 0.0f; // virial_stress_yy
  float s_syz = 0.0f; // virial_stress_yz
  float s_szx = 0.0f; // virial_stress_zx
  float s_szy = 0.0f; // virial_stress_zy
  float s_szz = 0.0f; // virial_stress_zz

  if (n1 >= N1 && n1 < N2) {
    int neighbor_number = g_neighbor_number[n1];
    double x1 = g_x[n1];
    double y1 = g_y[n1];
    double z1 = g_z[n1];

    for (int i1 = 0; i1 < neighbor_number; ++i1) {
      size_t index = size_t(i1) * number_of_particles + n1;
      int n2 = g_neighbor_list[index];
      int neighbor_number_2 = g_neighbor_number[n2];

      double x12double = g_x[n2] - x1;
      double y12double = g_y[n2] - y1;
      double z12double = g_z[n2] - z1;
      pair_mic(box, x12double, y12double, z12double);
      float x12 = float(x12double);
      float y12 = float(y12double);
      float z12 = float(z12double);

      float f12x = g_f12x[index];
      float f12y = g_f12y[index];
      float f12z = g_f12z[index];
      int offset = 0;
      for (int k = 0; k < neighbor_number_2; ++k) {
        if (n1 == g_neighbor_list[n2 + size_t(number_of_particles) * k]) {
          offset = k;
          break;
        }
      }
      index = size_t(offset) * number_of_particles + n2;
      float f21x = g_f12x[index];
      float f21y = g_f12y[index];
      float f21z = g_f12z[index];

      // per atom force
      s_fx += f12x - f21x;
      s_fy += f12y - f21y;
      s_fz += f12z - f21z;

      // per-atom virial
      s_sxx += x12 * f21x;
      s_sxy += x12 * f21y;
      s_sxz += x12 * f21z;
      s_syx += y12 * f21x;
      s_syy += y12 * f21y;
      s_syz += y12 * f21z;
      s_szx += z12 * f21x;
      s_szy += z12 * f21y;
      s_szz += z12 * f21z;
    }

    // save force
    g_fx[n1] += s_fx;
    g_fy[n1] += s_fy;
    g_fz[n1] += s_fz;

    // save virial
    // xx xy xz    0 3 4
    // yx yy yz    6 1 5
    // zx zy zz    7 8 2
    g_virial[n1 + 0 * number_of_particles] += s_sxx;
    g_virial[n1 + 1 * number_of_particles] += s_syy;
    g_virial[n1 + 2 * number_of_particles] += s_szz;
    g_virial[n1 + 3 * number_of_particles] += s_sxy;
    g_virial[n1 + 4 * number_of_particles] += s_sxz;
    g_virial[n1 + 5 * number_of_particles] += s_syz;
    g_virial[n1 + 6 * number_of_particles] += s_syx;
    g_virial[n1 + 7 * number_of_particles] += s_szx;
    g_virial[n1 + 8 * number_of_particles] += s_szy;
  }
}

static __global__ void check_partition_motion(
  int n, const Box box, const double* x, const double* ref, const int* type, const int* old_type,
  double limit2, int* moved)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  double dx = x[i] - ref[i];
  double dy = x[i + size_t(n)] - ref[i + size_t(n)];
  double dz = x[i + size_t(2) * n] - ref[i + size_t(2) * n];
  pair_mic(box, dx, dy, dz);
  const double d2 = dx * dx + dy * dy + dz * dz;
  if (type[i] != old_type[i] || !(d2 < limit2)) atomicExch(moved, 1);
}

void NEP_MULTIGPU::prepare_neighbors(
  Box& box, const GPU_Vector<int>& type, const GPU_Vector<double>& position)
{
  const int N = type.size();
  // Keep the partition, halo indices and cell contents together until a rebuild.
  double skin = box.is_orthogonal ? 0.35 : 0.0;
  const double thickness[] = {box.thickness_x, box.thickness_y, box.thickness_z};
  const int periodic[] = {box.pbc_x, box.pbc_y, box.pbc_z};
  for (int d = 0; d < 3; ++d)
    if (periodic[d] && thickness[d] < 2.5 * (rc + skin)) skin = 0;
  const double max_len = partition_direction < 0 ?
    *std::max_element(thickness, thickness + 3) : thickness[partition_direction];
  if (max_len < 5 * paramb.num_gpus * (rc + skin)) skin = 0;

  int num_bins[3];
  double rc_cell_list = 0.5 * (rc + skin);
  auto compute_bins = [&](double s) {
    rc_cell_list = 0.5 * (rc + s);
    box.get_num_bins(rc_cell_list, num_bins);
    for (int d = 0; d < 3; ++d) {
      if (!periodic[d]) {
        const double raw = std::floor(thickness[d] / rc_cell_list);
        num_bins[d] = raw > 1.0 ? (raw > double(std::numeric_limits<int>::max() / 4) ? std::numeric_limits<int>::max() / 4 : int(raw)) : 1;
      }
    }
    const size_t max_cells = std::max<size_t>(size_t(N) * 16, 1000000);
    for (int d = 0; d < 3; ++d) {
      if (!periodic[d]) {
        const size_t other = size_t(num_bins[(d + 1) % 3]) * size_t(num_bins[(d + 2) % 3]);
        if (other > 0 && size_t(num_bins[d]) > max_cells / other) {
          num_bins[d] = std::max(1, static_cast<int>(max_cells / other));
        }
      }
    }
  };
  compute_bins(skin);

  if (
    (box.pbc_x && num_bins[0] < 3) || (box.pbc_y && num_bins[1] < 3) ||
    (box.pbc_z && num_bins[2] < 3)) {
    std::cout << "A periodic direction has less than three times of the NEP cutoff.\n";
    std::cout << "This is not allowed for the multi-GPU version of NEP.\n";
    std::cout << "Please increase the periodic direction(s).\n";
    exit(1);
  }

  if (partition_direction < 0) {
    int best_periodic = -1;
    int best_any = 2;
    for (int d = 0; d < 3; ++d) {
      if (num_bins[d] > num_bins[best_any]) best_any = d;
      if (periodic[d] && num_bins[d] >= 10 * paramb.num_gpus) {
        if (best_periodic < 0 || num_bins[d] > num_bins[best_periodic]) best_periodic = d;
      }
    }
    partition_direction = best_periodic >= 0 ? best_periodic : best_any;
  }
  int num_bins_longitudinal = num_bins[partition_direction] / paramb.num_gpus;
  if (num_bins_longitudinal < 10 && skin > 0.0) {
    skin = 0.0;
    compute_bins(skin);
    num_bins_longitudinal = num_bins[partition_direction] / paramb.num_gpus;
  }
  int num_bins_transverse =
    (num_bins[0] * num_bins[1] * num_bins[2]) / num_bins[partition_direction];

  if (num_bins_longitudinal < 10) {
    printf("The longest direction has less than 5 times of the NEP cutoff per GPU.\n");
    printf("Please reduce the number of GPUs or increase the simulation cell size.\n");
    exit(1);
  }

  CHECK(gpuSetDevice(0));
  bool rebuild = !skin || reference_type_.size() != type.size() || !reference_box_.matches(box);
  if (!rebuild) {
    moved_.fill(0);
    check_partition_motion<<<(N + 255) / 256, 256>>>(
      N, box, position.data(), reference_position_.data(), type.data(), reference_type_.data(),
      0.24 * skin * skin, moved_.data());
    GPU_CHECK_KERNEL
    int moved = 0;
    moved_.copy_to_host(&moved);
    rebuild = moved != 0;
  }
  if (rebuild) {
    if (skin) {
      if (reference_type_.size() != type.size()) {
        reference_type_.resize(N);
        reference_position_.resize(position.size());
        moved_.resize(1);
      }
      reference_box_.save(box);
      reference_type_.copy_from_device(type.data());
      reference_position_.copy_from_device(position.data());
    } else reference_box_.boxes.clear();
    CHECK(gpuEventRecord(input_ready_, 0));
    CHECK(gpuStreamWaitEvent(nep_data[0].stream, input_ready_, 0));
    find_cell_list(
      nep_data[0].stream,
      partition_direction,
      rc_cell_list,
      num_bins,
      box,
      N,
      position,
      nep_temp_data.cell_count,
      nep_temp_data.cell_count_sum,
      nep_temp_data.cell_contents);

    if (num_bins[0] * num_bins[1] * num_bins[2] > nep_temp_data.cell_count_sum_cpu.size()) {
      nep_temp_data.cell_count_sum_cpu.resize(num_bins[0] * num_bins[1] * num_bins[2]);
    }

    CHECK(NEP_STREAM_SYNCHRONIZE(nep_data[0].stream));
    nep_temp_data.cell_count_sum.copy_to_host(
      nep_temp_data.cell_count_sum_cpu.data(), num_bins[0] * num_bins[1] * num_bins[2]);

    for (int gpu = 0; gpu < paramb.num_gpus; ++gpu) {
      const int remainder = num_bins[partition_direction] % paramb.num_gpus;
      const int start_bin = gpu * num_bins_longitudinal + (gpu < remainder ? gpu : remainder);
      const int end_bin = start_bin + num_bins_longitudinal + (gpu < remainder ? 1 : 0);
      if (paramb.num_gpus == 1) {
        nep_data[gpu].N1 = 0;
        nep_data[gpu].N4 = 0;
        nep_data[gpu].N2 = N;
        nep_data[gpu].N5 = N;
        nep_data[gpu].N3 = N;
        nep_data[gpu].M0 = 0;
        nep_data[gpu].M1 = 0;
        nep_data[gpu].M2 = N;
      } else {
        const bool open_partition = !periodic[partition_direction];
        if (gpu == 0) {
          if (open_partition) {
            nep_data[gpu].M0 = 0;
            nep_data[gpu].M1 = 0;
            nep_data[gpu].M2 =
              nep_temp_data.cell_count_sum_cpu[end_bin * num_bins_transverse];
            nep_data[gpu].N1 = 0;
            nep_data[gpu].N4 = 0;
            nep_data[gpu].N2 = nep_data[gpu].M2;
            nep_data[gpu].N5 =
              nep_temp_data.cell_count_sum_cpu[(end_bin + 2) * num_bins_transverse];
            nep_data[gpu].N3 =
              nep_temp_data.cell_count_sum_cpu[(end_bin + 4) * num_bins_transverse];
          } else {
            nep_data[gpu].M0 =
              nep_temp_data
                .cell_count_sum_cpu[(num_bins[partition_direction] - 4) * num_bins_transverse];
            nep_data[gpu].M1 = 0;
            nep_data[gpu].M2 =
              nep_temp_data.cell_count_sum_cpu[end_bin * num_bins_transverse];
            nep_data[gpu].N1 = N - nep_data[gpu].M0;
            nep_data[gpu].N4 =
              nep_temp_data
                .cell_count_sum_cpu[(num_bins[partition_direction] - 2) * num_bins_transverse] -
              nep_data[gpu].M0;
            nep_data[gpu].N2 = nep_data[gpu].N1 + nep_data[gpu].M2;
            nep_data[gpu].N5 =
              nep_data[gpu].N1 +
              nep_temp_data.cell_count_sum_cpu[(end_bin + 2) * num_bins_transverse];
            nep_data[gpu].N3 =
              nep_data[gpu].N1 +
              nep_temp_data.cell_count_sum_cpu[(end_bin + 4) * num_bins_transverse];
          }
        } else if (gpu == paramb.num_gpus - 1) {
          nep_data[gpu].M0 =
            nep_temp_data.cell_count_sum_cpu[(start_bin - 4) * num_bins_transverse];
          nep_data[gpu].M1 =
            nep_temp_data.cell_count_sum_cpu[(start_bin) * num_bins_transverse];
          nep_data[gpu].M2 = open_partition ? N : 0;
          nep_data[gpu].N1 = nep_data[gpu].M1 - nep_data[gpu].M0;
          nep_data[gpu].N4 =
            nep_temp_data
              .cell_count_sum_cpu[(start_bin - 2) * num_bins_transverse] -
            nep_data[gpu].M0;
          nep_data[gpu].N2 = N - nep_data[gpu].M0;
          nep_data[gpu].N5 = open_partition ? nep_data[gpu].N2 :
            nep_data[gpu].N2 + nep_temp_data.cell_count_sum_cpu[2 * num_bins_transverse];
          nep_data[gpu].N3 = open_partition ? nep_data[gpu].N2 :
            nep_data[gpu].N2 + nep_temp_data.cell_count_sum_cpu[4 * num_bins_transverse];
        } else {
          nep_data[gpu].M0 =
            nep_temp_data.cell_count_sum_cpu[(start_bin - 4) * num_bins_transverse];
          nep_data[gpu].M1 =
            nep_temp_data.cell_count_sum_cpu[(start_bin) * num_bins_transverse];
          nep_data[gpu].M2 =
            nep_temp_data
              .cell_count_sum_cpu[(end_bin) * num_bins_transverse];
          nep_data[gpu].N1 = nep_data[gpu].M1 - nep_data[gpu].M0;
          nep_data[gpu].N4 =
            nep_temp_data
              .cell_count_sum_cpu[(start_bin - 2) * num_bins_transverse] -
            nep_data[gpu].M0;
          nep_data[gpu].N2 = nep_data[gpu].M2 - nep_data[gpu].M0;
          nep_data[gpu].N5 =
            nep_temp_data
              .cell_count_sum_cpu[(end_bin + 2) * num_bins_transverse] -
            nep_data[gpu].M0;
          nep_data[gpu].N3 =
            nep_temp_data
              .cell_count_sum_cpu[(end_bin + 4) * num_bins_transverse] -
            nep_data[gpu].M0;
        }
      }
      if (nep_data[gpu].N3 > nep_temp_data.num_atoms_per_gpu) {
        nep_temp_data.num_atoms_per_gpu = nep_data[gpu].N3 * 1.1;
        allocate_memory();
      }
    }
  }

  distribute(type, position);

  // parallel
  for (int gpu = 0; gpu < paramb.num_gpus; ++gpu) {

#ifndef ZHEYONG
    CHECK(gpuSetDevice(gpu));
#endif

    if (rebuild) find_cell_list(
      nep_data[gpu].stream,
      partition_direction,
      rc_cell_list,
      num_bins,
      box,
      nep_data[gpu].N3,
      nep_data[gpu].position,
      nep_data[gpu].cell_count,
      nep_data[gpu].cell_count_sum,
      nep_data[gpu].cell_contents);

    find_neighbor_list_large_box<<<
      (nep_data[gpu].N5 - nep_data[gpu].N4 - 1) / 64 + 1,
      64,
      0,
      nep_data[gpu].stream>>>(
      paramb,
      partition_direction,
      nep_temp_data.num_atoms_per_gpu,
      nep_data[gpu].N4,
      nep_data[gpu].N5,
      num_bins[0],
      num_bins[1],
      num_bins[2],
      box,
      nep_data[gpu].type.data(),
      nep_data[gpu].cell_count.data(),
      nep_data[gpu].cell_count_sum.data(),
      nep_data[gpu].cell_contents.data(),
      nep_data[gpu].position.data(),
      nep_data[gpu].position.data() + nep_temp_data.num_atoms_per_gpu,
      nep_data[gpu].position.data() + nep_temp_data.num_atoms_per_gpu * 2,
      nep_data[gpu].NN_radial.data(),
      nep_data[gpu].NL_radial.data(),
      nep_data[gpu].NN_angular.data(),
      nep_data[gpu].NL_angular.data(), skin, rebuild, nep_data[gpu].reference_cell.data());
    GPU_CHECK_KERNEL
  }
}

void NEP_MULTIGPU::compute(
  Box& box,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position,
  GPU_Vector<double>& potential,
  GPU_Vector<double>& force,
  GPU_Vector<double>& virial)
{
  prepare_neighbors(box, type, position);
  const int radial_rows = paramb.num_types * (paramb.basis_size_radial + 1);
  const bool use_u = radial_rows <= 128;
  for (int gpu = 0; gpu < paramb.num_gpus; ++gpu) {
#ifndef ZHEYONG
    CHECK(gpuSetDevice(gpu));
#endif
    double* pe_ptr = box.skip_force_energy ? nullptr : nep_data[gpu].potential.data();
    double* virial_ptr = box.skip_force_virial ? nullptr : nep_data[gpu].virial.data();
    if (use_u) {
      const size_t rows = size_t(nep_temp_data.num_atoms_per_gpu) * radial_rows;
      if (nep_data[gpu].radial_u.size() < rows) nep_data[gpu].radial_u.resize(rows);
    }

    find_descriptor<<<
      (nep_data[gpu].N5 - nep_data[gpu].N4 - 1) / 64 + 1,
      64,
      0,
      nep_data[gpu].stream>>>(
      paramb,
      annmb[gpu],
      nep_temp_data.num_atoms_per_gpu,
      nep_data[gpu].N4,
      nep_data[gpu].N5,
      box,
      nep_data[gpu].NN_radial.data(),
      nep_data[gpu].NL_radial.data(),
      nep_data[gpu].NN_angular.data(),
      nep_data[gpu].NL_angular.data(),
      nep_data[gpu].type.data(),
      nep_data[gpu].position.data(),
      nep_data[gpu].position.data() + nep_temp_data.num_atoms_per_gpu,
      nep_data[gpu].position.data() + size_t(nep_temp_data.num_atoms_per_gpu) * 2,
      pe_ptr,
      nep_data[gpu].Fp.data(),
      virial_ptr,
      nep_data[gpu].sum_fxyz.data());
    GPU_CHECK_KERNEL

    if (use_u) {
      build_radial_u<<<
        (nep_data[gpu].N5 - nep_data[gpu].N4 - 1) / 64 + 1,
        64,
        0,
        nep_data[gpu].stream>>>(
        paramb,
        annmb[gpu],
        nep_temp_data.num_atoms_per_gpu,
        nep_data[gpu].N4,
        nep_data[gpu].N5,
        nep_data[gpu].type.data(),
        nep_data[gpu].Fp.data(),
        nep_data[gpu].radial_u.data());
      GPU_CHECK_KERNEL
    }

    find_force_radial<<<
      (nep_data[gpu].N2 - nep_data[gpu].N1 - 1) / 64 + 1,
      64,
      0,
      nep_data[gpu].stream>>>(
      paramb,
      annmb[gpu],
      nep_temp_data.num_atoms_per_gpu,
      nep_data[gpu].N1,
      nep_data[gpu].N2,
      box,
      nep_data[gpu].NN_radial.data(),
      nep_data[gpu].NL_radial.data(),
      nep_data[gpu].type.data(),
      nep_data[gpu].position.data(),
      nep_data[gpu].position.data() + nep_temp_data.num_atoms_per_gpu,
      nep_data[gpu].position.data() + size_t(nep_temp_data.num_atoms_per_gpu) * 2,
      nep_data[gpu].Fp.data(),
      use_u ? nep_data[gpu].radial_u.data() : nullptr,
      nep_data[gpu].force.data(),
      nep_data[gpu].force.data() + nep_temp_data.num_atoms_per_gpu,
      nep_data[gpu].force.data() + size_t(nep_temp_data.num_atoms_per_gpu) * 2,
      virial_ptr);
    GPU_CHECK_KERNEL

    find_force_angular_direct<<<
      (nep_data[gpu].N5 - nep_data[gpu].N4 - 1) / 64 + 1,
      64,
      0,
      nep_data[gpu].stream>>>(
      paramb,
      annmb[gpu],
      nep_temp_data.num_atoms_per_gpu,
      nep_data[gpu].N1,
      nep_data[gpu].N2,
      nep_data[gpu].N4,
      nep_data[gpu].N5,
      box,
      nep_data[gpu].NN_angular.data(),
      nep_data[gpu].NL_angular.data(),
      nep_data[gpu].type.data(),
      nep_data[gpu].position.data(),
      nep_data[gpu].position.data() + nep_temp_data.num_atoms_per_gpu,
      nep_data[gpu].position.data() + size_t(nep_temp_data.num_atoms_per_gpu) * 2,
      nep_data[gpu].Fp.data(),
      nep_data[gpu].sum_fxyz.data(),
      nep_data[gpu].force.data(),
      nep_data[gpu].force.data() + nep_temp_data.num_atoms_per_gpu,
      nep_data[gpu].force.data() + size_t(nep_temp_data.num_atoms_per_gpu) * 2,
      virial_ptr);
    GPU_CHECK_KERNEL

    if (zbl.enabled) {
      find_force_ZBL<<<
        (nep_data[gpu].N2 - nep_data[gpu].N1 - 1) / 64 + 1,
        64,
        0,
        nep_data[gpu].stream>>>(
        paramb,
        nep_temp_data.num_atoms_per_gpu,
        zbl,
        nep_data[gpu].N1,
        nep_data[gpu].N2,
        box,
        nep_data[gpu].NN_angular.data(),
        nep_data[gpu].NL_angular.data(),
        nep_data[gpu].type.data(),
        nep_data[gpu].position.data(),
        nep_data[gpu].position.data() + nep_temp_data.num_atoms_per_gpu,
        nep_data[gpu].position.data() + size_t(nep_temp_data.num_atoms_per_gpu) * 2,
        nep_data[gpu].force.data(),
        nep_data[gpu].force.data() + nep_temp_data.num_atoms_per_gpu,
        nep_data[gpu].force.data() + size_t(nep_temp_data.num_atoms_per_gpu) * 2,
        virial_ptr,
        pe_ptr);
      GPU_CHECK_KERNEL
    }
  }

  collect(potential, force, virial, box.skip_force_energy, box.skip_force_virial);
}

static __global__ void find_descriptor(
  const float temperature,
  NEP_MULTIGPU::ParaMB paramb,
  NEP_MULTIGPU::ANN annmb,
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
    int t1 = g_type[n1];
    double x1 = g_x[n1];
    double y1 = g_y[n1];
    double z1 = g_z[n1];
    float q[MAX_DIM] = {0.0f};

    // get radial descriptors
    for (int i1 = 0; i1 < g_NN[n1]; ++i1) {
      int n2 = g_NL[static_cast<size_t>(N) * i1 + n1];
      double x12double = g_x[n2] - x1;
      double y12double = g_y[n2] - y1;
      double z12double = g_z[n2] - z1;
      pair_mic(box, x12double, y12double, z12double);
      float x12 = float(x12double), y12 = float(y12double), z12 = float(z12double);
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
        double x12double = g_x[n2] - x1;
        double y12double = g_y[n2] - y1;
        double z12double = g_z[n2] - z1;
        pair_mic(box, x12double, y12double, z12double);
        float x12 = float(x12double), y12 = float(y12double), z12 = float(z12double);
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
      find_q(paramb.L_max, paramb.has_q_222, paramb.has_q_1111, paramb.has_q_112, paramb.has_q_123, paramb.has_q_233, paramb.has_q_134,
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
    if (g_pe) g_pe[n1] = F;

    for (int d = 0; d < annmb.dim; ++d) {
      g_Fp[static_cast<size_t>(N) * d + n1] = Fp[d] * annmb.q_scaler[d];
    }
  }
}

void NEP_MULTIGPU::compute(
  const float temperature,
  Box& box,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position,
  GPU_Vector<double>& potential,
  GPU_Vector<double>& force,
  GPU_Vector<double>& virial)
{
  prepare_neighbors(box, type, position);
  for (int gpu = 0; gpu < paramb.num_gpus; ++gpu) {
#ifndef ZHEYONG
    CHECK(gpuSetDevice(gpu));
#endif

    find_descriptor<<<
      (nep_data[gpu].N5 - nep_data[gpu].N4 - 1) / 64 + 1,
      64,
      0,
      nep_data[gpu].stream>>>(
      temperature,
      paramb,
      annmb[gpu],
      nep_temp_data.num_atoms_per_gpu,
      nep_data[gpu].N4,
      nep_data[gpu].N5,
      box,
      nep_data[gpu].NN_radial.data(),
      nep_data[gpu].NL_radial.data(),
      nep_data[gpu].NN_angular.data(),
      nep_data[gpu].NL_angular.data(),
      nep_data[gpu].type.data(),
      nep_data[gpu].position.data(),
      nep_data[gpu].position.data() + nep_temp_data.num_atoms_per_gpu,
      nep_data[gpu].position.data() + nep_temp_data.num_atoms_per_gpu * 2,
      nep_data[gpu].potential.data(),
      nep_data[gpu].Fp.data(),
      nep_data[gpu].virial.data(),
      nep_data[gpu].sum_fxyz.data());
    GPU_CHECK_KERNEL

    const size_t f12_size = size_t(nep_temp_data.num_atoms_per_gpu) * paramb.MN_angular;
    if (nep_data[gpu].f12x.size() < f12_size) nep_data[gpu].f12x.resize(f12_size);
    if (nep_data[gpu].f12y.size() < f12_size) nep_data[gpu].f12y.resize(f12_size);
    if (nep_data[gpu].f12z.size() < f12_size) nep_data[gpu].f12z.resize(f12_size);

    find_force_radial<<<
      (nep_data[gpu].N2 - nep_data[gpu].N1 - 1) / 64 + 1,
      64,
      0,
      nep_data[gpu].stream>>>(
      paramb,
      annmb[gpu],
      nep_temp_data.num_atoms_per_gpu,
      nep_data[gpu].N1,
      nep_data[gpu].N2,
      box,
      nep_data[gpu].NN_radial.data(),
      nep_data[gpu].NL_radial.data(),
      nep_data[gpu].type.data(),
      nep_data[gpu].position.data(),
      nep_data[gpu].position.data() + nep_temp_data.num_atoms_per_gpu,
      nep_data[gpu].position.data() + size_t(nep_temp_data.num_atoms_per_gpu) * 2,
      nep_data[gpu].Fp.data(),
      nullptr,
      nep_data[gpu].force.data(),
      nep_data[gpu].force.data() + nep_temp_data.num_atoms_per_gpu,
      nep_data[gpu].force.data() + size_t(nep_temp_data.num_atoms_per_gpu) * 2,
      nep_data[gpu].virial.data());
    GPU_CHECK_KERNEL

    find_partial_force_angular<<<
      (nep_data[gpu].N5 - nep_data[gpu].N4 - 1) / 64 + 1,
      64,
      0,
      nep_data[gpu].stream>>>(
      paramb,
      annmb[gpu],
      nep_temp_data.num_atoms_per_gpu,
      nep_data[gpu].N4,
      nep_data[gpu].N5,
      box,
      nep_data[gpu].NN_angular.data(),
      nep_data[gpu].NL_angular.data(),
      nep_data[gpu].type.data(),
      nep_data[gpu].position.data(),
      nep_data[gpu].position.data() + nep_temp_data.num_atoms_per_gpu,
      nep_data[gpu].position.data() + nep_temp_data.num_atoms_per_gpu * 2,
      nep_data[gpu].Fp.data(),
      nep_data[gpu].sum_fxyz.data(),
      nep_data[gpu].f12x.data(),
      nep_data[gpu].f12y.data(),
      nep_data[gpu].f12z.data());
    GPU_CHECK_KERNEL

    gpu_find_force_many_body<<<
      (nep_data[gpu].N2 - nep_data[gpu].N1 - 1) / 64 + 1,
      64,
      0,
      nep_data[gpu].stream>>>(
      nep_temp_data.num_atoms_per_gpu,
      nep_data[gpu].N1,
      nep_data[gpu].N2,
      box,
      nep_data[gpu].NN_angular.data(),
      nep_data[gpu].NL_angular.data(),
      nep_data[gpu].f12x.data(),
      nep_data[gpu].f12y.data(),
      nep_data[gpu].f12z.data(),
      nep_data[gpu].position.data(),
      nep_data[gpu].position.data() + nep_temp_data.num_atoms_per_gpu,
      nep_data[gpu].position.data() + nep_temp_data.num_atoms_per_gpu * 2,
      nep_data[gpu].force.data(),
      nep_data[gpu].force.data() + nep_temp_data.num_atoms_per_gpu,
      nep_data[gpu].force.data() + nep_temp_data.num_atoms_per_gpu * 2,
      nep_data[gpu].virial.data());
    GPU_CHECK_KERNEL

    if (zbl.enabled) {
      find_force_ZBL<<<
        (nep_data[gpu].N2 - nep_data[gpu].N1 - 1) / 64 + 1,
        64,
        0,
        nep_data[gpu].stream>>>(
        paramb,
        nep_temp_data.num_atoms_per_gpu,
        zbl,
        nep_data[gpu].N1,
        nep_data[gpu].N2,
        box,
        nep_data[gpu].NN_angular.data(),
        nep_data[gpu].NL_angular.data(),
        nep_data[gpu].type.data(),
        nep_data[gpu].position.data(),
        nep_data[gpu].position.data() + nep_temp_data.num_atoms_per_gpu,
        nep_data[gpu].position.data() + nep_temp_data.num_atoms_per_gpu * 2,
        nep_data[gpu].force.data(),
        nep_data[gpu].force.data() + nep_temp_data.num_atoms_per_gpu,
        nep_data[gpu].force.data() + nep_temp_data.num_atoms_per_gpu * 2,
        nep_data[gpu].virial.data(),
        nep_data[gpu].potential.data());
      GPU_CHECK_KERNEL
    }
  }

  collect(potential, force, virial, box.skip_force_energy, box.skip_force_virial);
}
