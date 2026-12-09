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

#include "main_nep/dataset.cuh"
#include "nep_charge.cuh"
#include "main_nep/qnep_profile.cuh"
#include "main_nep/common/nep_output.cuh"
#include "main_nep/common/nep_charge_reader.cuh"
#include "main_nep/common/nep_model.cuh"
#include "main_nep/common/nep_init.cuh"
#include "main_nep/common/nep_io.cuh"
#include "main_nep/common/nep_long_range.cuh"
#include "main_nep/common/nep_charge_parameters.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/gpu_vector.cuh"
#include "utilities/nep_utilities.cuh"
#include <cstring>
#include <cstdlib>
#include <algorithm>
#include <cmath>

static __global__ void find_descriptors_radial(
  const int N,
  const int* g_NN_sum,
  const int* g_NN,
  const int* g_NL,
  const NEP_Charge::ParaMB paramb,
  const NEP_Charge::ANN annmb,
  const int* __restrict__ g_type,
  const float* __restrict__ g_x12,
  const float* __restrict__ g_y12,
  const float* __restrict__ g_z12,
  float* g_descriptors)
{
  int n1 = threadIdx.x + blockIdx.x * blockDim.x;
  if (n1 < N) {
    int t1 = g_type[n1];
    int neighbor_number = g_NN[n1];
    float q[MAX_NUM_N] = {0.0f};
    for (int i1 = 0; i1 < neighbor_number; ++i1) {
      int index = g_NN_sum[n1] + i1;
      int n2 = g_NL[index];
      float x12 = g_x12[index];
      float y12 = g_y12[index];
      float z12 = g_z12[index];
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
          gn12 += fn12[k] * annmb.c[c_index];
        }
        q[n] += gn12;
      }
    }
    for (int n = 0; n <= paramb.n_max_radial; ++n) {
      g_descriptors[n1 + n * N] = q[n];
    }
  }
}

static __global__ void prepare_radial_moments(
  int N, const int* NN_sum, const int* NN, const int* NL,
  NEP_Charge::ParaMB p, const int* type, const float* x, const float* y,
  const float* z, float* moments)
{
  const int atom = blockIdx.x * blockDim.x + threadIdx.x;
  if (atom >= N) return;
  for (int t = 0; t < p.num_types; ++t) {
    double sum[MAX_NUM_N] = {0.0};
    for (int j = 0; j < NN[atom]; ++j) {
      const int edge = NN_sum[atom] + j;
      if (type[NL[edge]] != t) continue;
      const float d = sqrt(x[edge] * x[edge] + y[edge] * y[edge] + z[edge] * z[edge]);
      const float inv = 1.0f / p.rc_radial;
      float fc, fn[MAX_NUM_N];
      find_fc(p.rc_radial, inv, d, fc);
      find_fn(p.basis_size_radial, inv, d, fc, fn);
      for (int k = 0; k <= p.basis_size_radial; ++k) sum[k] += double(fn[k]);
    }
    for (int k = 0; k <= p.basis_size_radial; ++k)
      moments[(size_t(t) * (p.basis_size_radial + 1) + k) * size_t(N) + atom] = float(sum[k]);
  }
}

static __global__ void descriptors_from_radial_moments(
  int N, NEP_Charge::ParaMB p, NEP_Charge::ANN ann, const int* type,
  const float* moments, float* descriptors)
{
  const int atom = blockIdx.x * blockDim.x + threadIdx.x;
  if (atom >= N) return;
  float sum[13] = {0.0f};
  const int type_base = type[atom] * p.num_types;
  for (int t = 0; t < p.num_types; ++t)
    for (int k = 0; k <= p.basis_size_radial; ++k) {
      const float moment = moments[(size_t(t) * (p.basis_size_radial + 1) + k) * size_t(N) + atom];
      #pragma unroll
      for (int n = 0; n < 13; ++n) if (n <= p.n_max_radial) {
        const int c = get_c_index(type_base + t, n, k,
          p.n_max_radial, p.basis_size_radial);
        sum[n] += ann.c[c] * moment;
      }
    }
  #pragma unroll
  for (int n = 0; n < 13; ++n)
    if (n <= p.n_max_radial) descriptors[size_t(n) * N + atom] = sum[n];
}

static __global__ void prepare_angular_moments(
  int N, const int* NN_sum, const int* NN, const int* NL,
  NEP_Charge::ParaMB p, const int* type, const float* x, const float* y,
  const float* z, float* moments)
{
  const int atom = blockIdx.x * blockDim.x + threadIdx.x;
  if (atom >= N) return;
  const int k = blockIdx.y % (p.basis_size_angular + 1);
  const int t = blockIdx.y / (p.basis_size_angular + 1);
  const int num_abc = (p.L_max + 1) * (p.L_max + 1) - 1;
  double sum[NUM_OF_ABC] = {0.0};
  for (int j = 0; j < NN[atom]; ++j) {
    const int edge = NN_sum[atom] + j;
    if (type[NL[edge]] != t) continue;
    const float rx = x[edge], ry = y[edge], rz = z[edge];
    const float d = sqrt(rx * rx + ry * ry + rz * rz), inv = 1.0f / p.rc_angular;
    float fc, fn[MAX_NUM_N], ylm[NUM_OF_ABC] = {0.0f};
    find_fc(p.rc_angular, inv, d, fc);
    find_fn(p.basis_size_angular, inv, d, fc, fn);
    accumulate_s(p.L_max, d, rx, ry, rz, fn[k], ylm);
    for (int a = 0; a < num_abc; ++a) sum[a] += double(ylm[a]);
  }
  for (int a = 0; a < num_abc; ++a)
    moments[((size_t(blockIdx.y) * num_abc + a) * size_t(N)) + atom] = float(sum[a]);
}

static __global__ void angular_sums_from_moments(
  int N, NEP_Charge::ParaMB p, NEP_Charge::ANN ann, const int* type,
  const float* moments, float* sum_fxyz)
{
  const int atom = blockIdx.x * blockDim.x + threadIdx.x;
  if (atom >= N) return;
  const int num_abc = (p.L_max + 1) * (p.L_max + 1) - 1;
  const int a = blockIdx.y;
  float sum[9] = {0.0f};
  const int type_base = type[atom] * p.num_types;
  for (int t = 0; t < p.num_types; ++t)
    for (int k = 0; k <= p.basis_size_angular; ++k) {
      const int cbase = type_base + t;
      const size_t base = (size_t(t) * (p.basis_size_angular + 1) + k) * num_abc;
      const float moment = moments[(base + a) * size_t(N) + atom];
      #pragma unroll
      for (int n = 0; n < 9; ++n) if (n <= p.n_max_angular) {
        const int c = get_c_index(cbase, n, k, p.n_max_angular,
          p.basis_size_angular, p.num_c_radial);
        sum[n] += ann.c[c] * moment;
      }
    }
  #pragma unroll
  for (int n = 0; n < 9; ++n)
    if (n <= p.n_max_angular) sum_fxyz[(size_t(n) * num_abc + a) * size_t(N) + atom] = sum[n];
}

template <int L>
static __global__ void descriptors_from_angular_sums(
  int N, NEP_Charge::ParaMB p, const float* sum_fxyz, float* descriptors)
{
  const int atom = blockIdx.x * blockDim.x + threadIdx.x;
  if (atom >= N) return;
  const int degree = L ? L : p.L_max;
  const int num_abc = (degree + 1) * (degree + 1) - 1;
  for (int n = 0; n <= p.n_max_angular; ++n) {
    float s[L ? (L + 1) * (L + 1) - 1 : NUM_OF_ABC] = {0.0f};
    for (int a = 0; a < num_abc; ++a)
      s[a] = sum_fxyz[(size_t(n) * num_abc + a) * size_t(N) + atom];
    float q[14] = {0.0f};
    find_q(degree, p.has_q_222, p.has_q_1111, p.has_q_112, (L == 0 || L >= 3) && p.has_q_123,
      (L == 0 || L >= 3) && p.has_q_233, (L == 0 || L >= 4) && p.has_q_134, 1, 0, s, q);
    for (int l = 0; l < p.num_L; ++l)
      descriptors[(size_t(p.n_max_radial + 1) + l * (p.n_max_angular + 1) + n) * N + atom] = q[l];
  }
}

static __global__ void find_descriptors_angular(
  const int N,
  const int* g_NN_sum,
  const int* g_NN,
  const int* g_NL,
  const NEP_Charge::ParaMB paramb,
  const NEP_Charge::ANN annmb,
  const int* __restrict__ g_type,
  const float* __restrict__ g_x12,
  const float* __restrict__ g_y12,
  const float* __restrict__ g_z12,
  float* g_descriptors,
  float* g_sum_fxyz)
{
  int n1 = threadIdx.x + blockIdx.x * blockDim.x;
  if (n1 < N) {
    int t1 = g_type[n1];
    int neighbor_number = g_NN[n1];
    if (paramb.L_max <= 4) {
      const int num_abc = (paramb.L_max + 1) * (paramb.L_max + 1) - 1;
      for (int n = 0; n <= paramb.n_max_angular; n += 2) {
        float s0[24] = {0.0f};
        float s1[24] = {0.0f};
        const bool has_second = n + 1 <= paramb.n_max_angular;
        for (int i1 = 0; i1 < neighbor_number; ++i1) {
          int index = g_NN_sum[n1] + i1;
          int n2 = g_NL[index];
          float x12 = g_x12[index];
          float y12 = g_y12[index];
          float z12 = g_z12[index];
          float d12 = sqrt(x12 * x12 + y12 * y12 + z12 * z12);
          int t2 = g_type[n2];
          float rc = paramb.rc_angular;
          float rcinv = 1.0f / rc;
          float fc12;
          find_fc(rc, rcinv, d12, fc12);
          float fn12[MAX_NUM_N];
          find_fn(paramb.basis_size_angular, rcinv, d12, fc12, fn12);
          float gn0 = 0.0f, gn1 = 0.0f;
          for (int k = 0; k <= paramb.basis_size_angular; ++k) {
            int c0 = get_c_index(t1 * paramb.num_types + t2, n, k,
              paramb.n_max_angular, paramb.basis_size_angular, paramb.num_c_radial);
            gn0 += fn12[k] * annmb.c[c0];
            if (has_second) {
              int c1 = get_c_index(t1 * paramb.num_types + t2, n + 1, k,
                paramb.n_max_angular, paramb.basis_size_angular, paramb.num_c_radial);
              gn1 += fn12[k] * annmb.c[c1];
            }
          }
          accumulate_s(paramb.L_max, d12, x12, y12, z12, gn0, s0);
          if (has_second) accumulate_s(paramb.L_max, d12, x12, y12, z12, gn1, s1);
        }
        float q0[14] = {0.0f};
        float q1[14] = {0.0f};
        find_q(paramb.L_max, paramb.has_q_222, paramb.has_q_1111, paramb.has_q_112,
          paramb.has_q_123, paramb.has_q_233, paramb.has_q_134, 1, 0, s0, q0);
        if (has_second) {
          find_q(paramb.L_max, paramb.has_q_222, paramb.has_q_1111, paramb.has_q_112,
            paramb.has_q_123, paramb.has_q_233, paramb.has_q_134, 1, 0, s1, q1);
        }
        for (int abc = 0; abc < num_abc; ++abc) {
          g_sum_fxyz[(n * num_abc + abc) * N + n1] = s0[abc];
          if (has_second) g_sum_fxyz[((n + 1) * num_abc + abc) * N + n1] = s1[abc];
        }
        for (int l = 0; l < paramb.num_L; ++l) {
          int ln = l * (paramb.n_max_angular + 1) + n;
          g_descriptors[n1 + (paramb.n_max_radial + 1 + ln) * N] = q0[l];
          if (has_second) g_descriptors[n1 + (paramb.n_max_radial + 2 + ln) * N] = q1[l];
        }
      }
      return;
    }
    float q[MAX_DIM_ANGULAR] = {0.0f};

    for (int n = 0; n <= paramb.n_max_angular; ++n) {
      float s[NUM_OF_ABC] = {0.0f};
      for (int i1 = 0; i1 < neighbor_number; ++i1) {
        int index = g_NN_sum[n1] + i1;
        int n2 = g_NL[index];
        float x12 = g_x12[index];
        float y12 = g_y12[index];
        float z12 = g_z12[index];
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
          gn12 += fn12[k] * annmb.c[c_index];
        }
        accumulate_s(paramb.L_max, d12, x12, y12, z12, gn12, s);
      }
      find_q(paramb.L_max, paramb.has_q_222, paramb.has_q_1111, paramb.has_q_112, paramb.has_q_123, paramb.has_q_233, paramb.has_q_134, paramb.n_max_angular + 1, n, s, q);
      int num_abc = (paramb.L_max + 1) * (paramb.L_max + 1) - 1;
      for (int abc = 0; abc < num_abc; ++abc) {
        g_sum_fxyz[(n * num_abc + abc) * N + n1] = s[abc];
      }
    }

    for (int n = 0; n <= paramb.n_max_angular; ++n) {
      for (int l = 0; l < paramb.num_L; ++l) {
        int ln = l * (paramb.n_max_angular + 1) + n;
        g_descriptors[n1 + ((paramb.n_max_radial + 1) + ln) * N] = q[ln];
      }
    }
  }
}

void NEP_Charge::initialize(NEP_Charge_Parameters& para, int N, int Nc, int deviceCount)
{
  initialize_model(para);
  for (int device_id = 0; device_id < deviceCount; ++device_id) {
    initialize_device(para, N, Nc, device_id);
  }
  initialize_compiled_kernel(para);
}

void NEP_Charge::initialize_model(const NEP_Charge_Parameters& para)
{
  paramb.charge_mode = para.charge_mode;
  paramb.version = para.version;
  paramb.rc_radial = para.rc_radial[0];
  paramb.rc_angular = para.rc_angular[0];
  paramb.num_types = para.num_types;
  paramb.n_max_radial = para.n_max_radial;
  paramb.n_max_angular = para.n_max_angular;
  paramb.L_max = para.L_max;
  paramb.has_q_222 = para.has_q_222;
  paramb.has_q_1111 = para.has_q_1111;
  paramb.has_q_112 = para.has_q_112;
  paramb.has_q_123 = para.has_q_123;
  paramb.has_q_233 = para.has_q_233;
  paramb.has_q_134 = para.has_q_134;
  paramb.num_L = para.dim_angular / (para.n_max_angular + 1);
  paramb.dim_angular = para.dim_angular;

  paramb.basis_size_radial = para.basis_size_radial;
  paramb.basis_size_angular = para.basis_size_angular;
  paramb.num_types_sq = para.num_types * para.num_types;
  paramb.num_c_radial =
    paramb.num_types_sq * (para.n_max_radial + 1) * (para.basis_size_radial + 1);

  initialize_nep_zbl(para, zbl);

  charge_para.alpha = float(PI) / paramb.rc_radial; // a good value
  charge_para.two_alpha_over_sqrt_pi = 2.0f * charge_para.alpha / sqrt(float(PI));
  charge_para.alpha_factor = 0.25f / (charge_para.alpha * charge_para.alpha);
}

void NEP_Charge::initialize_device(const NEP_Charge_Parameters& para, int N, int Nc, int device_id)
{
  CHECK(gpuSetDevice(device_id));
  annmb[device_id].dim = para.dim;
  annmb[device_id].num_neurons1 = para.num_neurons1;
  annmb[device_id].num_para = para.number_of_variables;

  nep_data[device_id].descriptors.resize(N * annmb[device_id].dim);
  nep_data[device_id].charge_derivative.resize(N * annmb[device_id].dim);
  nep_data[device_id].Fp.resize(N * annmb[device_id].dim);
  nep_data[device_id].sum_fxyz.resize(
    N * (paramb.n_max_angular + 1) * ((paramb.L_max + 1) * (paramb.L_max + 1) - 1));
  nep_data[device_id].parameters.resize(annmb[device_id].num_para);
  nep_data[device_id].D_real.resize(N);
  nep_data[device_id].reciprocal_energy.resize(Nc);
  nep_data[device_id].reciprocal_virial.resize(Nc * 6);
  nep_data[device_id].kpoint_offset.resize(Nc + 1);
}

namespace
{
NEP_Compile_Config make_compile_config(
  const NEP_Charge_Parameters& para)
{
#ifdef USE_CJ
  warning_nep_compile(
    "qNEP, charge-vdW, and TNEP specialization is not available in "
    "this USE_CJ configuration.");
  return NEP_Compile_Config();
#endif
  NEP_Compile_Config config = make_nep_compile_config(para);
  config.model_name = "qNEP";
  config.source_file = "main_nep/nep_charge/nep_charge_specialized.cu";
  for (int t = 0; t < para.num_types; ++t) {
    config.rc_radial[t] = para.rc_radial[0];
    config.rc_angular[t] = para.rc_angular[0];
  }
  return config;
}
} // namespace

NEP_Charge::Compiled_Kernel::Compiled_Kernel(const NEP_Compile_Config& config)
  : library(config)
{
  if (!library.is_valid()) {
    return;
  }
  valid = common.load(library);
  valid &= bec.load(library);
  valid &= library.load_symbol("nep_train_launch_ann_charge", ann_charge_);
}

void NEP_Charge::Compiled_Kernel::launch_ann_charge(
  int N,
  const int* type,
  const float* descriptors,
  const float* q_scaler,
  const float* parameters,
  double* pe,
  float* Fp,
  float* charge,
  float* charge_derivative)
{
  check_nep_launch(
    ann_charge_(
      N, type, descriptors, q_scaler, parameters,
      pe, Fp, charge, charge_derivative),
    "ann_charge_jit");
}

void NEP_Charge::Compiled_Kernel::launch_force_charge_radial(
  int N, const int* NN_sum, const int* NN, const int* NL, const int* type,
  const float* x12, const float* y12, const float* z12,
  const float* parameters, const float* Fp,
  const float* charge_derivative, const float* D_real,
  float* fx, float* fy, float* fz, float* virial)
{
  check_nep_launch(
    common.force_radial_(
      N, NN_sum, NN, NL, type, x12, y12, z12,
      parameters, Fp,
      charge_derivative, D_real, nullptr, nullptr,
      0, fx, fy, fz, virial),
    "force_charge_radial_jit");
}

void NEP_Charge::Compiled_Kernel::launch_force_charge_angular(
  int N, const int* NN_sum, const int* NN, const int* NL, const int* type,
  const float* x12, const float* y12, const float* z12,
  const float* parameters, const float* Fp,
  const float* charge_derivative, const float* D_real,
  const float* sum_fxyz,
  float* fx, float* fy, float* fz, float* virial)
{
  check_nep_launch(
    common.force_angular_(
      N, NN_sum, NN, NL, type, x12, y12, z12,
      parameters, Fp,
      charge_derivative, D_real, nullptr, nullptr,
      sum_fxyz, 0, fx, fy, fz, virial),
    "force_charge_angular_jit");
}

void NEP_Charge::initialize_compiled_kernel(const NEP_Charge_Parameters& para)
{
  if (para.nep_compile && para.prediction == 0) {
    CHECK(gpuSetDevice(0));
    compiled_kernel_.reset(new Compiled_Kernel(
      make_compile_config(para)));
    if (!compiled_kernel_->is_valid()) {
      compiled_kernel_.reset();
    }
  }
}

void NEP_Charge::bind_parameters(const float* parameters, ANN& ann)
{
  const int num_outputs = 2;
  const float* pointer = parameters;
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

static __global__ void apply_ann(
  const int N,
  const NEP_Charge::ParaMB paramb,
  const NEP_Charge::ANN annmb,
  const int* __restrict__ g_type,
  const float* __restrict__ g_descriptors,
  const float* __restrict__ g_q_scaler,
  double* g_pe,
  float* g_Fp,
  float* g_charge,
  float* g_charge_derivative)
{
  int n1 = threadIdx.x + blockIdx.x * blockDim.x;
  if (n1 < N) {
    int type = g_type[n1];

    // get descriptors
    float q[MAX_DIM] = {0.0f};
    for (int d = 0; d < annmb.dim; ++d) {
      q[d] = g_descriptors[n1 + d * N] * g_q_scaler[d];
    }
    // get energy and energy gradient
    float F = 0.0f, Fp[MAX_DIM] = {0.0f};
    float charge = 0.0f;
    float charge_derivative[MAX_DIM] = {0.0f};

    apply_ann_one_layer_charge(
      annmb.dim,
      annmb.num_neurons1,
      annmb.w0[type],
      annmb.b0[type],
      annmb.w1[type],
      annmb.b1,
      q,
      F,
      Fp,
      charge,
      charge_derivative);

    g_pe[n1] = static_cast<double>(F);
    g_charge[n1] = charge;

    for (int d = 0; d < annmb.dim; ++d) {
      g_Fp[n1 + d * N] = Fp[d] * g_q_scaler[d];
      g_charge_derivative[n1 + d * N] = charge_derivative[d] * g_q_scaler[d];
    }
  }
}

static __global__ void prepare_radial_fnp(int edges, NEP_Charge::ParaMB p,
  const float* x, const float* y, const float* z, float* cache)
{
  const int edge = blockIdx.x * blockDim.x + threadIdx.x;
  if (edge >= edges) return;
  const float d = sqrt(x[edge] * x[edge] + y[edge] * y[edge] + z[edge] * z[edge]);
  const float inv = 1.0f / p.rc_radial;
  float fc, fcp, fn[MAX_NUM_N], fnp[MAX_NUM_N];
  find_fc_and_fcp(p.rc_radial, inv, d, fc, fcp);
  find_fn_and_fnp(p.basis_size_radial, inv, d, fc, fcp, fn, fnp);
  for (int k = 0; k <= p.basis_size_radial; ++k)
    cache[size_t(k) * edges + edge] = fnp[k] / d;
}

static __global__ void prepare_radial_W(int N, NEP_Charge::ParaMB p, NEP_Charge::ANN ann,
  const int* type, const float* Fp, const float* charge_derivative, const float* D, float* W)
{
  const int atom = blockIdx.x * blockDim.x + threadIdx.x;
  if (atom >= N) return;
  float weight[13];
  const float d = D[atom];
  const int type_base = type[atom] * p.num_types;
  #pragma unroll
  for (int n = 0; n < 13; ++n) if (n <= p.n_max_radial) {
    const size_t i = size_t(n) * N + atom;
    weight[n] = Fp[i] + charge_derivative[i] * d;
  }
  for (int t = 0; t < p.num_types; ++t)
    for (int k = 0; k <= p.basis_size_radial; ++k) {
      float sum = 0.0f;
      #pragma unroll
      for (int n = 0; n < 13; ++n) if (n <= p.n_max_radial) {
        const int c = get_c_index(type_base + t, n, k,
          p.n_max_radial, p.basis_size_radial);
        sum += weight[n] * ann.c[c];
      }
      W[(size_t(t) * (p.basis_size_radial + 1) + k) * N + atom] = sum;
    }
}

#ifndef USE_HIP
struct QnepBatchPointers {
  const float* charge[4];
  const float* W[4];
  const float* c[4];
  float* sum_fxyz[4];
  float* D[4];
  float* force[4];
  float* virial[4];
  double* energy[4];
};

template <int B>
static __global__ void angular_sums_from_moments_batched(
  int N, NEP_Charge::ParaMB p, const int* type, const float* moments, QnepBatchPointers views)
{
  const int atom = blockIdx.x * blockDim.x + threadIdx.x;
  if (atom >= N) return;
  const int num_abc = (p.L_max + 1) * (p.L_max + 1) - 1, a = blockIdx.y;
  const int type_base = type[atom] * p.num_types;
  float sum[B][9] = {};
  for (int t = 0; t < p.num_types; ++t)
    for (int k = 0; k <= p.basis_size_angular; ++k) {
      const size_t base = (size_t(t) * (p.basis_size_angular + 1) + k) * num_abc;
      const float moment = moments[(base + a) * size_t(N) + atom];
      #pragma unroll
      for (int n = 0; n < 9; ++n) if (n <= p.n_max_angular) {
        const int c = get_c_index(type_base + t, n, k, p.n_max_angular,
          p.basis_size_angular, p.num_c_radial);
        #pragma unroll
        for (int q = 0; q < B; ++q) sum[q][n] += __ldg(&views.c[q][c]) * moment;
      }
    }
  #pragma unroll
  for (int n = 0; n < 9; ++n) if (n <= p.n_max_angular)
    #pragma unroll
    for (int q = 0; q < B; ++q)
      views.sum_fxyz[q][(size_t(n) * num_abc + a) * size_t(N) + atom] = sum[q][n];
}

template <int B>
static __global__ void find_force_charge_real_space_batched(
  int N, const int* NN_sum, const int* NN, const int* NL, const int* symmetric,
  const float* x, const float* y, const float* z, const float* er, const float* f2,
  float self_coefficient, QnepBatchPointers views)
{
  const int lane = threadIdx.x & 31, atom = blockIdx.x * 4 + threadIdx.x / 32;
  if (atom >= N) return;
  const bool fast = symmetric && symmetric[atom];
  float d[B] = {}, sums[B][9] = {};
  float q_center[B];
  #pragma unroll
  for (int p = 0; p < B; ++p) q_center[p] = views.charge[p][atom];
  double energy[B] = {};
  for (int j = lane; j < NN[atom]; j += 32) {
    const int e = NN_sum[atom] + j, other = NL[e];
    const float rx = x[e], ry = y[e], rz = z[e], er_edge = er[e], coeff = f2[e];
    #pragma unroll
    for (int p = 0; p < B; ++p) {
      const float q2 = views.charge[p][other], qq = q_center[p] * q2;
      const float f = coeff * qq, fx = rx * f, fy = ry * f, fz = rz * f;
      d[p] += q2 * er_edge; energy[p] += double(qq) * er_edge;
      if (fast && other != atom) {
        sums[p][0] += 2.0f * fx; sums[p][1] += 2.0f * fy; sums[p][2] += 2.0f * fz;
      } else if (!fast) {
        sums[p][0] += fx; sums[p][1] += fy; sums[p][2] += fz;
        atomicAdd(&views.force[p][other], -fx);
        atomicAdd(&views.force[p][N + other], -fy);
        atomicAdd(&views.force[p][2 * N + other], -fz);
      }
      sums[p][3] -= rx * fx; sums[p][4] -= ry * fy; sums[p][5] -= rz * fz;
      sums[p][6] -= rx * fy; sums[p][7] -= ry * fz; sums[p][8] -= rz * fx;
    }
  }
  for (int offset = 16; offset; offset /= 2) {
    #pragma unroll
    for (int p = 0; p < B; ++p) {
      d[p] += __shfl_down_sync(0xffffffff, d[p], offset);
      energy[p] += __shfl_down_sync(0xffffffff, energy[p], offset);
      #pragma unroll
      for (int k = 0; k < 9; ++k) sums[p][k] += __shfl_down_sync(0xffffffff, sums[p][k], offset);
    }
  }
  if (lane == 0) {
    #pragma unroll
    for (int p = 0; p < B; ++p) {
      const float q = q_center[p];
      if (fast) {
        views.force[p][atom] += sums[p][0]; views.force[p][N + atom] += sums[p][1];
        views.force[p][2 * N + atom] += sums[p][2];
      } else {
        atomicAdd(&views.force[p][atom], sums[p][0]); atomicAdd(&views.force[p][N + atom], sums[p][1]);
        atomicAdd(&views.force[p][2 * N + atom], sums[p][2]);
      }
      views.D[p][atom] += K_C_SP * (d[p] - q * self_coefficient);
      views.energy[p][atom] += K_C_SP * (0.5 * energy[p] - self_coefficient * 0.5 * q * q);
      for (int k = 0; k < 6; ++k) views.virial[p][size_t(k) * N + atom] += sums[p][k + 3];
    }
  }
}

template <int B, bool cached>
static __global__ void find_force_radial_batched(int N, int edges, NEP_Charge::ParaMB p,
  const int* NN_sum, const int* NN, const int* NL, const int* type,
  const int* symmetric, bool use_gather, const float* x, const float* y, const float* z, const float* fnp,
  QnepBatchPointers views)
{
  extern __shared__ float shared_W[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x / 32, atom = blockIdx.x * 4 + warp;
  if (atom >= N) return;
  const int slots = p.num_types * (p.basis_size_radial + 1);
  float* cache = shared_W + warp * B * slots;
  for (int i = lane; i < B * slots; i += 32) cache[i] = views.W[i / slots][size_t(i % slots) * N + atom];
  __syncwarp();
  const bool fast = use_gather && symmetric && symmetric[atom];
  const int t1 = type[atom];
  const float rcinv = 1.0f / p.rc_radial;
  float sums[B][9] = {};
  for (int j = lane; j < NN[atom]; j += 32) {
    const int e = NN_sum[atom] + j, other = NL[e], t2 = type[other];
    const float rx = x[e], ry = y[e], rz = z[e];
    float computed[MAX_NUM_N];
    if (!cached) {
      const float d = sqrt(rx * rx + ry * ry + rz * rz), d_inv = 1.0f / d;
      float fc, fcp, fn[MAX_NUM_N], derivatives[MAX_NUM_N];
      find_fc_and_fcp(p.rc_radial, rcinv, d, fc, fcp);
      find_fn_and_fnp(p.basis_size_radial, rcinv, d, fc, fcp, fn, derivatives);
      for (int k = 0; k <= p.basis_size_radial; ++k) computed[k] = derivatives[k] * d_inv;
    }
    float own[B] = {}, reaction[B] = {};
    for (int k = 0; k <= p.basis_size_radial; ++k) {
      const float value = cached ? fnp[size_t(k) * edges + e] : computed[k];
      #pragma unroll
      for (int q = 0; q < B; ++q) {
        own[q] += value * cache[q * slots + t2 * (p.basis_size_radial + 1) + k];
        if (fast && other != atom)
          reaction[q] += value * __ldg(&views.W[q][(size_t(t1) * (p.basis_size_radial + 1) + k) * N + other]);
      }
    }
    #pragma unroll
    for (int q = 0; q < B; ++q) {
      const float fx = own[q] * rx, fy = own[q] * ry, fz = own[q] * rz;
      if (fast && other != atom) {
        sums[q][0] += fx + reaction[q] * rx; sums[q][1] += fy + reaction[q] * ry;
        sums[q][2] += fz + reaction[q] * rz;
      } else if (!fast) {
        sums[q][0] += fx; sums[q][1] += fy; sums[q][2] += fz;
        atomicAdd(&views.force[q][other], -fx); atomicAdd(&views.force[q][N + other], -fy);
        atomicAdd(&views.force[q][2 * N + other], -fz);
      }
      sums[q][3] -= rx * fx; sums[q][4] -= ry * fy; sums[q][5] -= rz * fz;
      sums[q][6] -= rx * fy; sums[q][7] -= ry * fz; sums[q][8] -= rz * fx;
    }
  }
  for (int offset = 16; offset; offset /= 2) {
    #pragma unroll
    for (int q = 0; q < B; ++q)
      #pragma unroll
      for (int k = 0; k < 9; ++k) sums[q][k] += __shfl_down_sync(0xffffffff, sums[q][k], offset);
  }
  if (lane == 0) for (int q = 0; q < B; ++q) {
    if (fast) {
      views.force[q][atom] += sums[q][0]; views.force[q][N + atom] += sums[q][1];
      views.force[q][2 * N + atom] += sums[q][2];
    } else {
      atomicAdd(&views.force[q][atom], sums[q][0]); atomicAdd(&views.force[q][N + atom], sums[q][1]);
      atomicAdd(&views.force[q][2 * N + atom], sums[q][2]);
    }
    for (int k = 0; k < 6; ++k) views.virial[q][size_t(k) * N + atom] += sums[q][k + 3];
  }
}

static __global__ void init_radial_symmetry(int Nc, int* symmetric)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < Nc) symmetric[i] = 1;
}

static __device__ int radial_structure(int atom, int Nc, const int* Na_sum)
{
  int lo = 0, hi = Nc;
  while (lo + 1 < hi) {
    const int mid = lo + (hi - lo) / 2;
    if (Na_sum[mid] <= atom) lo = mid; else hi = mid;
  }
  return lo;
}

static __global__ void find_reverse_radial(int N, int Nc, const int* Na_sum,
  const int* NN_sum, const int* NN, const int* NL, const float* x, const float* y, const float* z,
  int* symmetric)
{
  const int atom = blockIdx.x * blockDim.x + threadIdx.x;
  if (atom >= N) return;
  const int structure = radial_structure(atom, Nc, Na_sum);
  for (int j = 0; j < NN[atom]; ++j) {
    const int e = NN_sum[atom] + j, other = NL[e];
    if (other == atom) continue;
    int lo = NN_sum[other], hi = lo + NN[other];
    const int end = hi;
    while (lo < hi) {
      const int mid = lo + (hi - lo) / 2;
      if (NL[mid] < atom) lo = mid + 1; else hi = mid;
    }
    int count = 0;
    for (int k = lo; k < end && NL[k] == atom; ++k) {
      const float dx = x[e] + x[k], dy = y[e] + y[k], dz = z[e] + z[k];
      if (dx * dx + dy * dy + dz * dz < 1.0e-8f) ++count;
    }
    if (count != 1)
      atomicExch(&symmetric[structure], 0);
  }
}

static __global__ void radial_symmetry_atoms(int N, int Nc, const int* Na_sum,
  const int* symmetric, int* atom_symmetric)
{
  const int atom = blockIdx.x * blockDim.x + threadIdx.x;
  if (atom < N) atom_symmetric[atom] = symmetric[radial_structure(atom, Nc, Na_sum)];
}

static bool qnep_use_radial_warp(int N, int edges, int types, int basis, bool cached)
{
  return cached && size_t(edges) >= 16 * size_t(N) &&
    size_t(4) * types * (basis + 1) * sizeof(float) <= 48 * 1024;
}

static __global__ void find_force_radial_cached_warp(
  int N, const int* NN_sum, const int* NN, const int* NL, NEP_Charge::ParaMB p,
  const int* type, const float* x, const float* y, const float* z,
  const float* W, const float* fnp, int edges, const int* symmetric,
  float* fx, float* fy, float* fz, float* virial)
{
  extern __shared__ float shared_W[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
  const int atom = blockIdx.x * (blockDim.x / 32) + warp;
  if (atom >= N) return;
  const int slots = p.num_types * (p.basis_size_radial + 1);
  const bool gather = symmetric && symmetric[atom];
  const int t1 = type[atom];
  float* cache = shared_W + warp * slots;
  for (int i = lane; i < slots; i += 32) cache[i] = W[size_t(i) * N + atom];
  __syncwarp();
  float sums[9] = {0.0f};
  for (int j = lane; j < NN[atom]; j += 32) {
    const int edge = NN_sum[atom] + j, other = NL[edge], t = type[other];
    const float r[3] = {x[edge], y[edge], z[edge]};
    float coeff = 0.0f;
    for (int k = 0; k <= p.basis_size_radial; ++k)
      coeff += fnp[size_t(k) * edges + edge] * cache[t * (p.basis_size_radial + 1) + k];
    const float f[3] = {coeff * r[0], coeff * r[1], coeff * r[2]};
    if (gather && other != atom) {
      float react = 0.0f;
      for (int k = 0; k <= p.basis_size_radial; ++k)
        react += fnp[size_t(k) * edges + edge] * W[(size_t(t1) * (p.basis_size_radial + 1) + k) * N + other];
      sums[0] += f[0] + react * r[0];
      sums[1] += f[1] + react * r[1];
      sums[2] += f[2] + react * r[2];
    } else if (!gather) {
      sums[0] += f[0]; sums[1] += f[1]; sums[2] += f[2];
      atomicAdd(&fx[other], -f[0]); atomicAdd(&fy[other], -f[1]); atomicAdd(&fz[other], -f[2]);
    }
    sums[3] -= r[0] * f[0]; sums[4] -= r[1] * f[1]; sums[5] -= r[2] * f[2];
    sums[6] -= r[0] * f[1]; sums[7] -= r[1] * f[2]; sums[8] -= r[2] * f[0];
  }
  for (int offset = 16; offset > 0; offset /= 2) {
    #pragma unroll
    for (int k = 0; k < 9; ++k) sums[k] += __shfl_down_sync(0xffffffff, sums[k], offset);
  }
  if (lane == 0) {
    if (gather) { fx[atom] += sums[0]; fy[atom] += sums[1]; fz[atom] += sums[2]; }
    else { atomicAdd(&fx[atom], sums[0]); atomicAdd(&fy[atom], sums[1]); atomicAdd(&fz[atom], sums[2]); }
    for (int k = 0; k < 6; ++k) virial[size_t(k) * N + atom] += sums[k + 3];
  }
}
#endif

static __global__ void find_force_radial(
  const int N,
  const int* g_NN_sum,
  const int* g_NN,
  const int* g_NL,
  const NEP_Charge::ParaMB paramb,
  const NEP_Charge::ANN annmb,
  const int* g_type,
  const float* g_x12,
  const float* g_y12,
  const float* g_z12,
  const float* g_Fp,
  const float* g_charge_derivative,
  const float* g_D_real,
  const float* g_W,
  const float* g_fnp_over_d,
  const int total_edges,
  float* g_fx,
  float* g_fy,
  float* g_fz,
  float* g_virial)
{
  int n1 = threadIdx.x + blockIdx.x * blockDim.x;
  if (n1 < N) {
    int neighbor_number = g_NN[n1];
    float s_virial_xx = 0.0f;
    float s_virial_yy = 0.0f;
    float s_virial_zz = 0.0f;
    float s_virial_xy = 0.0f;
    float s_virial_yz = 0.0f;
    float s_virial_zx = 0.0f;
    int t1 = g_type[n1];
    float center_force[3] = {0.0f};
    for (int i1 = 0; i1 < neighbor_number; ++i1) {
      int index = g_NN_sum[n1] + i1;
      int n2 = g_NL[index];
      int t2 = g_type[n2];
      float r12[3] = {g_x12[index], g_y12[index], g_z12[index]};
      float d12inv = 0.0f;
      float fc12, fcp12;
      float rc = paramb.rc_radial;
      float rcinv = 1.0f / rc;
      float fn12[MAX_NUM_N];
      float fnp12[MAX_NUM_N];
      float f12[3] = {0.0f};

      if (!g_fnp_over_d) {
        float d12 = sqrt(r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2]);
        d12inv = 1.0f / d12;
        find_fc_and_fcp(rc, rcinv, d12, fc12, fcp12);
        find_fn_and_fnp(paramb.basis_size_radial, rcinv, d12, fc12, fcp12, fn12, fnp12);
      }
      if (g_W) {
        float coeff = 0.0f;
        for (int k = 0; k <= paramb.basis_size_radial; ++k)
          coeff += (g_fnp_over_d ? g_fnp_over_d[size_t(k) * total_edges + index] : fnp12[k] * d12inv) *
            g_W[(size_t(t2) * (paramb.basis_size_radial + 1) + k) * N + n1];
        for (int d = 0; d < 3; ++d) f12[d] = coeff * r12[d];
      } else for (int n = 0; n <= paramb.n_max_radial; ++n) {
        float gnp12 = 0.0f;
        for (int k = 0; k <= paramb.basis_size_radial; ++k) {
          int c_index = get_c_index(
            t1 * paramb.num_types + t2, n, k, paramb.n_max_radial, paramb.basis_size_radial);
          gnp12 += fnp12[k] * annmb.c[c_index];
        }
        float tmp12 = g_Fp[n1 + n * N] + g_charge_derivative[n1 + n * N] * g_D_real[n1];
        tmp12 *= gnp12 * d12inv;
        for (int d = 0; d < 3; ++d) {
          f12[d] += tmp12 * r12[d];
        }
      }

      center_force[0] += f12[0];
      center_force[1] += f12[1];
      center_force[2] += f12[2];
      atomicAdd(&g_fx[n2], -f12[0]);
      atomicAdd(&g_fy[n2], -f12[1]);
      atomicAdd(&g_fz[n2], -f12[2]);

      s_virial_xx -= r12[0] * f12[0];
      s_virial_yy -= r12[1] * f12[1];
      s_virial_zz -= r12[2] * f12[2];
      s_virial_xy -= r12[0] * f12[1];
      s_virial_yz -= r12[1] * f12[2];
      s_virial_zx -= r12[2] * f12[0];
    }
    atomicAdd(&g_fx[n1], center_force[0]);
    atomicAdd(&g_fy[n1], center_force[1]);
    atomicAdd(&g_fz[n1], center_force[2]);
    g_virial[n1] += s_virial_xx;
    g_virial[n1 + N] += s_virial_yy;
    g_virial[n1 + N * 2] += s_virial_zz;
    g_virial[n1 + N * 3] += s_virial_xy;
    g_virial[n1 + N * 4] += s_virial_yz;
    g_virial[n1 + N * 5] += s_virial_zx;
  }
}



template <int L>
static __device__ __forceinline__ void qnep_accumulate_uv(
  const float d12inv, const float* u, const float* v, const float* r12, float* f12)
{
  const float dx[3] = {
    (1.0f - r12[0] * r12[0]) * d12inv, -r12[0] * r12[1] * d12inv, -r12[0] * r12[2] * d12inv};
  const float dy[3] = {
    -r12[0] * r12[1] * d12inv, (1.0f - r12[1] * r12[1]) * d12inv, -r12[1] * r12[2] * d12inv};
  const float dz[3] = {
    -r12[0] * r12[2] * d12inv, -r12[1] * r12[2] * d12inv, (1.0f - r12[2] * r12[2]) * d12inv};

  float z_pow[L + 1] = {1.0f};
  for (int n = 1; n <= L; ++n) {
    z_pow[n] = r12[2] * z_pow[n - 1];
  }

  float real_part = 1.0f;
  float imag_part = 0.0f;
  #pragma unroll
  for (int n1 = 0; n1 <= L; ++n1) {
    int n2_start = (L + n1) % 2 == 0 ? 0 : 1;
    float z_factor = 0.0f;
    float dz_factor = 0.0f;
    #pragma unroll
    for (int n2 = n2_start; n2 <= L - n1; n2 += 2) {
      if (L == 1) {
        z_factor += Z_COEFFICIENT_1[n1][n2] * z_pow[n2];
        if (n2 > 0) {
          dz_factor += Z_COEFFICIENT_1[n1][n2] * n2 * z_pow[n2 - 1];
        }
      }
      if (L == 2) {
        z_factor += Z_COEFFICIENT_2[n1][n2] * z_pow[n2];
        if (n2 > 0) {
          dz_factor += Z_COEFFICIENT_2[n1][n2] * n2 * z_pow[n2 - 1];
        }
      }
      if (L == 3) {
        z_factor += Z_COEFFICIENT_3[n1][n2] * z_pow[n2];
        if (n2 > 0) {
          dz_factor += Z_COEFFICIENT_3[n1][n2] * n2 * z_pow[n2 - 1];
        }
      }
      if (L == 4) {
        z_factor += Z_COEFFICIENT_4[n1][n2] * z_pow[n2];
        if (n2 > 0) {
          dz_factor += Z_COEFFICIENT_4[n1][n2] * n2 * z_pow[n2 - 1];
        }
      }
      if (L == 5) {
        z_factor += Z_COEFFICIENT_5[n1][n2] * z_pow[n2];
        if (n2 > 0) {
          dz_factor += Z_COEFFICIENT_5[n1][n2] * n2 * z_pow[n2 - 1];
        }
      }
      if (L == 6) {
        z_factor += Z_COEFFICIENT_6[n1][n2] * z_pow[n2];
        if (n2 > 0) {
          dz_factor += Z_COEFFICIENT_6[n1][n2] * n2 * z_pow[n2 - 1];
        }
      }
      if (L == 7) {
        z_factor += Z_COEFFICIENT_7[n1][n2] * z_pow[n2];
        if (n2 > 0) {
          dz_factor += Z_COEFFICIENT_7[n1][n2] * n2 * z_pow[n2 - 1];
        }
      }
      if (L == 8) {
        z_factor += Z_COEFFICIENT_8[n1][n2] * z_pow[n2];
        if (n2 > 0) {
          dz_factor += Z_COEFFICIENT_8[n1][n2] * n2 * z_pow[n2 - 1];
        }
      }
    }
    if (n1 == 0) {
      for (int d = 0; d < 3; ++d) {
        f12[d] += v[0] * z_factor * r12[d] + u[0] * dz_factor * dz[d];
      }
    } else {
      float real_part_n1 = n1 * real_part;
      float imag_part_n1 = n1 * imag_part;
      for (int d = 0; d < 3; ++d) {
        float real_part_dx = dx[d];
        float imag_part_dy = dy[d];
        complex_product(real_part_n1, imag_part_n1, real_part_dx, imag_part_dy);
        f12[d] += (u[2 * n1 - 1] * real_part_dx + u[2 * n1 - 0] * imag_part_dy) * z_factor;
      }
      complex_product(r12[0], r12[1], real_part, imag_part);
      const float xy_u = u[2 * n1 - 1] * real_part + u[2 * n1 - 0] * imag_part;
      const float xy_v = v[2 * n1 - 1] * real_part + v[2 * n1 - 0] * imag_part;
      for (int d = 0; d < 3; ++d) {
        f12[d] += xy_v * z_factor * r12[d] + xy_u * dz_factor * dz[d];
      }
    }
  }
}


template <int L>
static __device__ void calculate_angular_H(int N, NEP_Charge::ParaMB p, const float* Fp,
  const float* charge_derivative, const float* D, const float* sums, int atom, int n, float* h)
{
  const int degree = L ? L : p.L_max;
  const int num_abc = (degree + 1) * (degree + 1) - 1;
  const float d = D[atom];
    float s[L ? (L + 1) * (L + 1) - 1 : NUM_OF_ABC];
    for (int a = 0; a < num_abc; ++a) h[a] = 0.0f;
    for (int a = 0; a < num_abc; ++a) s[a] = sums[(size_t(n) * num_abc + a) * N + atom];
    for (int l = 1; l <= degree; ++l) {
      const int base = l * l - 1;
      const size_t i = (size_t(p.n_max_radial + 1) + (l - 1) * (p.n_max_angular + 1) + n) * N + atom;
      const float weight = Fp[i] + charge_derivative[i] * d;
      for (int a = 0; a < 2 * l + 1; ++a)
        h[base + a] = (a ? 4.0f : 2.0f) * C3B[base + a] * s[base + a] * weight;
    }
    int L_index = degree;
    if (p.has_q_222) {
      const size_t i = (size_t(p.n_max_radial + 1) + (L_index++) * (p.n_max_angular + 1) + n) * N + atom;
      const float weight = Fp[i] + charge_derivative[i] * d;
      h[3] += weight * (C4B[0] * 3.0f * s[3] * s[3] + C4B[1] * (s[4] * s[4] + s[5] * s[5]) +
                 C4B[2] * (s[6] * s[6] + s[7] * s[7]));
      h[4] += weight * (C4B[1] * s[3] * s[4] * 2.0f - C4B[3] * s[6] * s[4] * 2.0f + C4B[4] * s[5] * s[7]);
      h[5] += weight * (C4B[1] * s[3] * s[5] * 2.0f + C4B[3] * s[6] * s[5] * 2.0f + C4B[4] * s[4] * s[7]);
      h[6] += weight * (C4B[2] * s[3] * s[6] * 2.0f + C4B[3] * (s[5] * s[5] - s[4] * s[4]));
      h[7] += weight * (C4B[2] * s[3] * s[7] * 2.0f + C4B[4] * s[4] * s[5]);
    }
    if (p.has_q_1111) {
      const size_t i = (size_t(p.n_max_radial + 1) + (L_index++) * (p.n_max_angular + 1) + n) * N + atom;
      const float weight = Fp[i] + charge_derivative[i] * d;
      const float s1_sq_plus_s2_sq = s[1] * s[1] + s[2] * s[2];
      h[0] += weight * (C5B[0] * 4.0f * s[0] * s[0] * s[0] + C5B[1] * s1_sq_plus_s2_sq * 2.0f * s[0]);
      h[1] += weight * (C5B[1] * s[0] * s[0] * s[1] * 2.0f + C5B[2] * s1_sq_plus_s2_sq * s[1] * 4.0f);
      h[2] += weight * (C5B[1] * s[0] * s[0] * s[2] * 2.0f + C5B[2] * s1_sq_plus_s2_sq * s[2] * 4.0f);
    }
    if (p.has_q_112) {
      const size_t i = (size_t(p.n_max_radial + 1) + (L_index++) * (p.n_max_angular + 1) + n) * N + atom;
      const float weight = Fp[i] + charge_derivative[i] * d;
      h[3] += weight * (C4B2[0] * s[0] * s[0] + C4B2[2] * (s[1] * s[1] + s[2] * s[2]));
      h[4] += weight * (C4B2[1] * s[0] * s[1]);
      h[5] += weight * (C4B2[1] * s[0] * s[2]);
      h[6] += weight * (C4B2[3] * (s[1] * s[1] - s[2] * s[2]));
      h[7] += weight * (C4B2[4] * s[1] * s[2]);
      h[0] += weight * (C4B2[0] * 2.0f * s[0] * s[3] + C4B2[1] * (s[1] * s[4] + s[2] * s[5]));
      h[1] += weight * (C4B2[1] * s[0] * s[4] + C4B2[2] * s[1] * s[3] * 2.0f + C4B2[3] * s[1] * s[6] * 2.0f + C4B2[4] * s[2] * s[7]);
      h[2] += weight * (C4B2[1] * s[0] * s[5] + C4B2[2] * s[2] * s[3] * 2.0f - C4B2[3] * s[2] * s[6] * 2.0f + C4B2[4] * s[1] * s[7]);
    }
    if ((L == 0 || L >= 3) && p.has_q_123) {
      const size_t i = (size_t(p.n_max_radial + 1) + (L_index++) * (p.n_max_angular + 1) + n) * N + atom;
      const float weight = Fp[i] + charge_derivative[i] * d;
      h[0] += weight * (C4B_123[5] * s[11] * s[6] + C4B_123[5] * s[12] * s[7] + C4B_123[4] * s[10] * s[5] + C4B_123[1] * s[3] * s[8] + C4B_123[4] * s[4] * s[9]);
      h[1] += weight * (-C4B_123[0] * s[10] * s[7] + C4B_123[6] * s[11] * s[4] + C4B_123[6] * s[12] * s[5] + C4B_123[3] * s[13] * s[6]
         + C4B_123[3] * s[14] * s[7]
         - C4B_123[2] * s[4] * s[8]
         + C4B_123[1] * s[3] * s[9]
         - C4B_123[0] * s[6] * s[9]);
      h[2] += weight * (+C4B_123[6] * s[12] * s[4]
         -C4B_123[6] * s[11] * s[5]
         +C4B_123[3] * s[14] * s[6]
         -C4B_123[3] * s[13] * s[7]
         +C4B_123[1] * s[10] * s[3]
         +C4B_123[0] * s[10] * s[6]
         -C4B_123[2] * s[5] * s[8]
         -C4B_123[0] * s[7] * s[9]);
      h[3] += weight * (C4B_123[1] * (s[10] * s[2] + s[0] * s[8] + s[1] * s[9]));
      h[4] += weight * (C4B_123[6] * s[12] * s[2] + C4B_123[4] * s[0] * s[9] + C4B_123[6] * s[1] * s[11] - C4B_123[2] * s[1] * s[8]);
      h[5] += weight * (- C4B_123[6] * s[11] * s[2] + C4B_123[4] * s[10] * s[0] - C4B_123[2] * s[2] * s[8] + C4B_123[6] * s[1] * s[12]);
      h[6] += weight * (+ C4B_123[5] * s[0] * s[11] + C4B_123[3] * s[14] * s[2] + C4B_123[0] * s[10] * s[2] + C4B_123[3] * s[1] * s[13] - C4B_123[0] * s[1] * s[9]);
      h[7] += weight * (+ C4B_123[5] * s[0] * s[12] - C4B_123[3] * s[13] * s[2] - C4B_123[0] * s[10] * s[1] - C4B_123[0] * s[2] * s[9] + C4B_123[3] * s[1] * s[14]);
      h[8] += weight * (C4B_123[1] * s[0] * s[3] - C4B_123[2] * (s[2] * s[5] + s[1] * s[4]));
      h[9] += weight * (C4B_123[4] * s[0] * s[4] + C4B_123[1] * s[1] * s[3] - C4B_123[0] * (s[2] * s[7] + s[1] * s[6]));
      h[10] += weight * (C4B_123[4] * s[0] * s[5] + C4B_123[1] * s[2] * s[3] + C4B_123[0] * (s[2] * s[6] - s[1] * s[7]));
      h[11] += weight * (-C4B_123[6] * s[2] * s[5] + C4B_123[5] * s[0] * s[6] + C4B_123[6] * s[1] * s[4]);
      h[12] += weight * (C4B_123[6] * (s[2] * s[4] + s[1] * s[5]) + C4B_123[5] * s[0] * s[7]);
      h[13] += weight * (C4B_123[3] * ( - s[2] * s[7] + s[1] * s[6] ));
      h[14] += weight * (C4B_123[3] * ( s[2] * s[6] + s[1] * s[7] ));
    }
    if ((L == 0 || L >= 3) && p.has_q_233) {
      const size_t i = (size_t(p.n_max_radial + 1) + (L_index++) * (p.n_max_angular + 1) + n) * N + atom;
      const float weight = Fp[i] + charge_derivative[i] * d;
      h[3] += weight * (C4B_233[0] * (s[8] * s[8])
                 + C4B_233[1] * (s[10]*s[10] + s[9]*s[9])
                 + C4B_233[4] * (-s[13]*s[13] - s[14]*s[14]));
      h[4] += weight * (C4B_233[3] * (s[8] * s[9])
           + C4B_233[8] * (s[11] * s[9] + s[10] * s[12])
           + C4B_233[9] * (s[12] * s[14] + s[13] * s[11]));
      h[5] += weight * (C4B_233[3] * (s[10] * s[8])
           + C4B_233[8] * (s[12] * s[9] - s[10] * s[11])
           + C4B_233[9] * (s[11] * s[14] - s[13] * s[12]));
      h[6] += weight * (C4B_233[2] * (-s[10]*s[10] + s[9]*s[9])
           + C4B_233[5] * (-s[13] * s[9] - s[10] * s[14])
           + C4B_233[7] * (-s[11] * s[8]));
      h[7] += weight * (C4B_233[5] * (-s[14] * s[9] + s[10] * s[13])
           + C4B_233[6] * (s[10] * s[9])
           + C4B_233[7] * (-s[12] * s[8]));
      h[8] += weight * (2.0f * C4B_233[0] * s[3] * s[8]
           + C4B_233[3] * (s[4] * s[9] + s[5] * s[10])
           + C4B_233[7] * (-s[6] * s[11] - s[7] * s[12]));
      h[9] += weight * (2.0f * C4B_233[1] * s[3] * s[9]
           + 2.0f * C4B_233[2] * s[6] * s[9]
           + C4B_233[3] * (s[4] * s[8])
           + C4B_233[5] * (-s[7] * s[14] - s[6] * s[13])
           + C4B_233[6] * (s[7] * s[10])
           + C4B_233[8] * (s[4] * s[11] + s[5] * s[12]));
      h[10] += weight * (2.0f * C4B_233[1] * s[3] * s[10]
           - 2.0f * C4B_233[2] * s[6] * s[10]
           + C4B_233[3] * (s[5] * s[8])
           + C4B_233[5] * (-s[6] * s[14] + s[7] * s[13])
           + C4B_233[6] * (s[7] * s[9])
           + C4B_233[8] * (s[4] * s[12] - s[5] * s[11]));
      h[11] += weight * (C4B_233[7] * (-s[6] * s[8])
           + C4B_233[8] * (s[4] * s[9] - s[5] * s[10])
           + C4B_233[9] * (s[5] * s[14] + s[4] * s[13]));
      h[12] += weight * (C4B_233[7] * (-s[7] * s[8])
           + C4B_233[8] * (s[5] * s[9] + s[4] * s[10])
           + C4B_233[9] * (s[4] * s[14] - s[5] * s[13]));
      h[13] += weight * (-2.0f * C4B_233[4] * s[3] * s[13]
           + C4B_233[5] * (s[7] * s[10] - s[6] * s[9])
           + C4B_233[9] * (s[4] * s[11] - s[5] * s[12]));
      h[14] += weight * (-2.0f * C4B_233[4] * s[3] * s[14]
           + C4B_233[5] * (- s[6] * s[10] - s[7] * s[9])
           + C4B_233[9] * (s[4] * s[12] + s[5] * s[11]));
    }
    if ((L == 0 || L >= 4) && p.has_q_134) {
      const size_t i = (size_t(p.n_max_radial + 1) + (L_index++) * (p.n_max_angular + 1) + n) * N + atom;
      const float weight = Fp[i] + charge_derivative[i] * d;
      h[0] += weight * (C4B_134[1] * s[15] * s[8] +
                 C4B_134[5] * (s[10] * s[17] + s[16] * s[9]) +
                 C4B_134[7] * (s[11] * s[18] + s[12] * s[19]) +
                 C4B_134[8] * (s[13] * s[20] + s[14] * s[21]));
      h[1] += weight * (-C4B_134[0] * s[15] * s[9] +
           C4B_134[2] * (-s[13] * s[18] - s[14] * s[19]) +
           C4B_134[3] * (s[10] * s[19] + s[18] * s[9]) +
           C4B_134[4] * s[16] * s[8] +
           C4B_134[5] * (-s[11] * s[16] - s[12] * s[17]) +
           C4B_134[6] * (s[13] * s[22] + s[14] * s[23]) +
           C4B_134[9] * (s[11] * s[20] + s[12] * s[21]));
      h[2] += weight * (-C4B_134[0] * s[10] * s[15] +
           C4B_134[2] * (-s[14] * s[18] + s[13] * s[19]) +
           C4B_134[3] * (-s[10] * s[18] + s[19] * s[9]) +
           C4B_134[4] * s[17] * s[8] +
           C4B_134[5] * (-s[12] * s[16] + s[11] * s[17]) +
           C4B_134[6] * (-s[14] * s[22] + s[13] * s[23]) +
           C4B_134[9] * (-s[12] * s[20] + s[11] * s[21]));
      h[8] += weight * (C4B_134[1] * s[0] * s[15] +
           C4B_134[4] * (s[1] * s[16] + s[2] * s[17]));
      h[9] += weight * (-C4B_134[0] * s[1] * s[15] +
           C4B_134[3] * (s[1] * s[18] + s[2] * s[19]) +
           C4B_134[5] * s[0] * s[16]);
      h[10] += weight * (-C4B_134[0] * s[15] * s[2] +
           C4B_134[3] * (-s[18] * s[2] + s[1] * s[19]) +
           C4B_134[5] * s[0] * s[17]);
      h[11] += weight * (C4B_134[5] * (-s[1] * s[16] + s[2] * s[17]) +
           C4B_134[7] * s[0] * s[18] +
           C4B_134[9] * (s[1] * s[20] + s[2] * s[21]));
      h[12] += weight * (C4B_134[5] * (-s[1] * s[17] - s[2] * s[16]) +
           C4B_134[7] * s[0] * s[19] +
           C4B_134[9] * (s[1] * s[21] - s[2] * s[20]));
      h[13] += weight * (C4B_134[2] * (-s[1] * s[18] + s[2] * s[19]) +
           C4B_134[6] * (s[1] * s[22] + s[2] * s[23]) +
           C4B_134[8] * s[0] * s[20]);
      h[14] += weight * (C4B_134[2] * (-s[1] * s[19] - s[2] * s[18]) +
           C4B_134[6] * (s[1] * s[23] - s[2] * s[22]) +
           C4B_134[8] * s[0] * s[21]);
      h[15] += weight * (C4B_134[0] * (-s[10] * s[2] - s[1] * s[9]) +
           C4B_134[1] * s[0] * s[8]);
      h[16] += weight * (C4B_134[4] * s[1] * s[8] +
           C4B_134[5] * (s[0] * s[9] - s[1] * s[11] - s[2] * s[12]));
      h[17] += weight * (C4B_134[4] * s[2] * s[8] +
           C4B_134[5] * (s[0] * s[10] - s[1] * s[12] + s[2] * s[11]));
      h[18] += weight * (C4B_134[2] * (-s[1] * s[13] - s[2] * s[14]) +
           C4B_134[3] * (-s[10] * s[2] + s[1] * s[9]) +
           C4B_134[7] * s[0] * s[11]);
      h[19] += weight * (C4B_134[2] * (-s[1] * s[14] + s[2] * s[13]) +
           C4B_134[3] * (s[1] * s[10] + s[2] * s[9]) +
           C4B_134[7] * s[0] * s[12]);
      h[20] += weight * (C4B_134[8] * s[0] * s[13] +
           C4B_134[9] * (s[1] * s[11] - s[2] * s[12]));
      h[21] += weight * (C4B_134[8] * s[0] * s[14] +
           C4B_134[9] * (s[1] * s[12] + s[2] * s[11]));
      h[22] += weight * (C4B_134[6] * (s[1] * s[13] - s[2] * s[14]));
      h[23] += weight * (C4B_134[6] * (s[1] * s[14] + s[2] * s[13]));
    }
}

template <int L>
static __global__ void prepare_angular_H(int N, NEP_Charge::ParaMB p, const float* Fp,
  const float* charge_derivative, const float* D, const float* sums, float* H)
{
  const int atom = blockIdx.x * blockDim.x + threadIdx.x;
  if (atom >= N) return;
  const int degree = L ? L : p.L_max, num_abc = (degree + 1) * (degree + 1) - 1;
  for (int n = 0; n <= p.n_max_angular; ++n) {
    float h[L ? (L + 1) * (L + 1) - 1 : NUM_OF_ABC];
    calculate_angular_H<L>(N, p, Fp, charge_derivative, D, sums, atom, n, h);
    for (int a = 0; a < num_abc; ++a) H[(size_t(atom) * (p.n_max_angular + 1) + n) * num_abc + a] = h[a];
  }
}

template <int L>
static __global__ void prepare_angular_H_coalesced(int N, NEP_Charge::ParaMB p, const float* Fp,
  const float* charge_derivative, const float* D, const float* sums, float* H)
{
  extern __shared__ float tile[];
  const int A = (L + 1) * (L + 1) - 1, slots = (p.n_max_angular + 1) * A;
  const int base = blockIdx.x * 32, lane = threadIdx.x & 31, warp = threadIdx.x / 32;
  const int atom = base + lane;
  if (atom < N) for (int n = warp; n <= p.n_max_angular; n += 4) {
    float h[A];
    calculate_angular_H<L>(N, p, Fp, charge_derivative, D, sums, atom, n, h);
    for (int a = 0; a < A; ++a) tile[lane * slots + n * A + a] = h[a];
  }
  __syncthreads();
  const int valid = N - base < 32 ? N - base : 32;
  for (int i = threadIdx.x; i < valid * slots; i += blockDim.x)
    H[size_t(base) * slots + i] = tile[i];
}

template <int L>
static __global__ void find_force_angular_H(
  int N, const int* NN_sum, const int* NN, const int* NL,
  NEP_Charge::ParaMB p, NEP_Charge::ANN ann, const int* type,
  const float* x, const float* y, const float* z, const float* H,
  float* fx, float* fy, float* fz, float* virial)
{
  constexpr int A = (L + 1) * (L + 1) - 1;
  extern __shared__ float cached_H[];
  const int atom = blockIdx.x * blockDim.x + threadIdx.x;
  if (atom >= N) return;
  for (int n = 0; n <= p.n_max_angular; ++n)
    for (int a = 0; a < A; ++a)
      cached_H[(n * A + a) * blockDim.x + threadIdx.x] =
        H[(size_t(atom) * (p.n_max_angular + 1) + n) * A + a];
  float center[3] = {0.0f}, vrl[6] = {0.0f};
  const int t1 = type[atom];
  for (int j = 0; j < NN[atom]; ++j) {
    const int edge = NN_sum[atom] + j, other = NL[edge], t2 = type[other];
    const float r[3] = {x[edge], y[edge], z[edge]};
    const float d = sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
    const float inv = 1.0f / d, rcinv = 1.0f / p.rc_angular;
    float fc, fcp, fn[MAX_NUM_N], fnp[MAX_NUM_N];
    find_fc_and_fcp(p.rc_angular, rcinv, d, fc, fcp);
    find_fn_and_fnp(p.basis_size_angular, rcinv, d, fc, fcp, fn, fnp);
    float u[A] = {0.0f}, v[A] = {0.0f}, f[3] = {0.0f};
    for (int n = 0; n <= p.n_max_angular; ++n) {
      float gn = 0.0f, gnp = 0.0f;
      for (int k = 0; k <= p.basis_size_angular; ++k) {
        const int c = get_c_index(t1 * p.num_types + t2, n, k,
          p.n_max_angular, p.basis_size_angular, p.num_c_radial);
        gn += fn[k] * ann.c[c];
        gnp += fnp[k] * ann.c[c];
      }
      #pragma unroll
      for (int a = 0; a < A; ++a) {
        const float h = cached_H[(n * A + a) * blockDim.x + threadIdx.x];
        u[a] += h * gn;
        v[a] += h * gnp;
      }
    }
    const float unit[3] = {r[0] * inv, r[1] * inv, r[2] * inv};
    qnep_accumulate_uv<1>(inv, u, v, unit, f);
    if (L >= 2) qnep_accumulate_uv<2>(inv, u + 3, v + 3, unit, f);
    if (L >= 3) qnep_accumulate_uv<3>(inv, u + 8, v + 8, unit, f);
    if (L >= 4) qnep_accumulate_uv<4>(inv, u + 15, v + 15, unit, f);
    for (int k = 0; k < 3; ++k) center[k] += f[k];
    atomicAdd(&fx[other], -f[0]); atomicAdd(&fy[other], -f[1]); atomicAdd(&fz[other], -f[2]);
    vrl[0] -= r[0] * f[0]; vrl[1] -= r[1] * f[1]; vrl[2] -= r[2] * f[2];
    vrl[3] -= r[0] * f[1]; vrl[4] -= r[1] * f[2]; vrl[5] -= r[2] * f[0];
  }
  atomicAdd(&fx[atom], center[0]); atomicAdd(&fy[atom], center[1]); atomicAdd(&fz[atom], center[2]);
  for (int k = 0; k < 6; ++k) virial[size_t(k) * N + atom] += vrl[k];
}

#ifndef USE_HIP
static __global__ void prepare_angular_edges(int edges, NEP_Charge::ParaMB p,
  const float* x, const float* y, const float* z, float* cache)
{
  const int edge = blockIdx.x * blockDim.x + threadIdx.x;
  if (edge >= edges) return;
  const float d = sqrt(x[edge] * x[edge] + y[edge] * y[edge] + z[edge] * z[edge]);
  const float rcinv = 1.0f / p.rc_angular;
  float fc, fcp, fn[MAX_NUM_N], fnp[MAX_NUM_N];
  find_fc_and_fcp(p.rc_angular, rcinv, d, fc, fcp);
  find_fn_and_fnp(p.basis_size_angular, rcinv, d, fc, fcp, fn, fnp);
  const int basis = p.basis_size_angular + 1;
  for (int k = 0; k < basis; ++k) {
    cache[size_t(k) * edges + edge] = fn[k];
    cache[size_t(basis + k) * edges + edge] = fnp[k];
  }
  cache[size_t(2 * basis) * edges + edge] = 1.0f / d;
}

template <int L>
static __device__ __forceinline__ void qnep_contract_order(
  int nmax, int A, const float* H, const float* gn, const float* gnp,
  float inv, const float* unit, float* f)
{
  constexpr int base = L * L - 1;
  float u[2 * L + 1] = {0.0f}, v[2 * L + 1] = {0.0f};
  #pragma unroll
  for (int n = 0; n < 9; ++n) if (n <= nmax)
    #pragma unroll
    for (int a = 0; a < 2 * L + 1; ++a) {
      const float h = H[n * A + base + a];
      u[a] += h * gn[n];
      v[a] += h * gnp[n];
    }
  qnep_accumulate_uv<L>(inv, u, v, unit, f);
}

template <int L, bool cached>
static __global__ void find_force_angular_H_warp(
  int N, const int* NN_sum, const int* NN, const int* NL,
  NEP_Charge::ParaMB p, NEP_Charge::ANN ann, const int* type,
  const float* x, const float* y, const float* z, const float* H, const float* edges_cache, int edges,
  float* fx, float* fy, float* fz, float* virial)
{
  constexpr int A = (L + 1) * (L + 1) - 1;
  extern __shared__ float shared_H[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
  const int atom = blockIdx.x * 4 + warp;
  if (atom >= N) return;
  const int slots = (p.n_max_angular + 1) * A;
  float* cache = shared_H + warp * slots;
  for (int i = lane; i < slots; i += 32) cache[i] = H[size_t(atom) * slots + i];
  __syncwarp();
  float sums[9] = {0.0f};
  const int t1 = type[atom];
  for (int j = lane; j < NN[atom]; j += 32) {
    const int edge = NN_sum[atom] + j, other = NL[edge], t2 = type[other];
    const float r[3] = {x[edge], y[edge], z[edge]};
    float inv, fn[MAX_NUM_N], fnp[MAX_NUM_N];
    if (cached) inv = edges_cache[size_t(2 * (p.basis_size_angular + 1)) * edges + edge];
    else {
      const float d = sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
      inv = 1.0f / d;
      const float rcinv = 1.0f / p.rc_angular;
      float fc, fcp;
      find_fc_and_fcp(p.rc_angular, rcinv, d, fc, fcp);
      find_fn_and_fnp(p.basis_size_angular, rcinv, d, fc, fcp, fn, fnp);
    }
    float gn[9] = {0.0f}, gnp[9] = {0.0f};
    for (int k = 0; k <= p.basis_size_angular; ++k) {
      const float f = cached ? edges_cache[size_t(k) * edges + edge] : fn[k];
      const float fp = cached ? edges_cache[size_t(p.basis_size_angular + 1 + k) * edges + edge] : fnp[k];
      #pragma unroll
      for (int n = 0; n < 9; ++n) if (n <= p.n_max_angular) {
        const int c = get_c_index(t1 * p.num_types + t2, n, k,
          p.n_max_angular, p.basis_size_angular, p.num_c_radial);
        gn[n] += f * ann.c[c];
        gnp[n] += fp * ann.c[c];
      }
    }
    const float unit[3] = {r[0] * inv, r[1] * inv, r[2] * inv};
    float f[3] = {0.0f};
    qnep_contract_order<1>(p.n_max_angular, A, cache, gn, gnp, inv, unit, f);
    if (L >= 2) qnep_contract_order<2>(p.n_max_angular, A, cache, gn, gnp, inv, unit, f);
    if (L >= 3) qnep_contract_order<3>(p.n_max_angular, A, cache, gn, gnp, inv, unit, f);
    if (L >= 4) qnep_contract_order<4>(p.n_max_angular, A, cache, gn, gnp, inv, unit, f);
    sums[0] += f[0]; sums[1] += f[1]; sums[2] += f[2];
    atomicAdd(&fx[other], -f[0]); atomicAdd(&fy[other], -f[1]); atomicAdd(&fz[other], -f[2]);
    sums[3] -= r[0] * f[0]; sums[4] -= r[1] * f[1]; sums[5] -= r[2] * f[2];
    sums[6] -= r[0] * f[1]; sums[7] -= r[1] * f[2]; sums[8] -= r[2] * f[0];
  }
  for (int offset = 16; offset > 0; offset /= 2)
    #pragma unroll
    for (int k = 0; k < 9; ++k) sums[k] += __shfl_down_sync(0xffffffff, sums[k], offset);
  if (lane == 0) {
    atomicAdd(&fx[atom], sums[0]); atomicAdd(&fy[atom], sums[1]); atomicAdd(&fz[atom], sums[2]);
    for (int k = 0; k < 6; ++k) virial[size_t(k) * N + atom] += sums[k + 3];
  }
}
template <int L>
static __device__ __forceinline__ void qnep_accumulate_uv_shared(
  const float* u, const float* v, const float* r12, const float* dx, const float* dy, const float* dz, const float* z_pow, const float* re, const float* im, float* f12)
{
  #pragma unroll
  for (int n1 = 0; n1 <= L; ++n1) {
    int n2_start = (L + n1) % 2 == 0 ? 0 : 1;
    float z_factor = 0.0f;
    float dz_factor = 0.0f;
    #pragma unroll
    for (int n2 = n2_start; n2 <= L - n1; n2 += 2) {
      if (L == 1) {
        z_factor += Z_COEFFICIENT_1[n1][n2] * z_pow[n2];
        if (n2 > 0) {
          dz_factor += Z_COEFFICIENT_1[n1][n2] * n2 * z_pow[n2 - 1];
        }
      }
      if (L == 2) {
        z_factor += Z_COEFFICIENT_2[n1][n2] * z_pow[n2];
        if (n2 > 0) {
          dz_factor += Z_COEFFICIENT_2[n1][n2] * n2 * z_pow[n2 - 1];
        }
      }
      if (L == 3) {
        z_factor += Z_COEFFICIENT_3[n1][n2] * z_pow[n2];
        if (n2 > 0) {
          dz_factor += Z_COEFFICIENT_3[n1][n2] * n2 * z_pow[n2 - 1];
        }
      }
      if (L == 4) {
        z_factor += Z_COEFFICIENT_4[n1][n2] * z_pow[n2];
        if (n2 > 0) {
          dz_factor += Z_COEFFICIENT_4[n1][n2] * n2 * z_pow[n2 - 1];
        }
      }
      if (L == 5) {
        z_factor += Z_COEFFICIENT_5[n1][n2] * z_pow[n2];
        if (n2 > 0) {
          dz_factor += Z_COEFFICIENT_5[n1][n2] * n2 * z_pow[n2 - 1];
        }
      }
      if (L == 6) {
        z_factor += Z_COEFFICIENT_6[n1][n2] * z_pow[n2];
        if (n2 > 0) {
          dz_factor += Z_COEFFICIENT_6[n1][n2] * n2 * z_pow[n2 - 1];
        }
      }
      if (L == 7) {
        z_factor += Z_COEFFICIENT_7[n1][n2] * z_pow[n2];
        if (n2 > 0) {
          dz_factor += Z_COEFFICIENT_7[n1][n2] * n2 * z_pow[n2 - 1];
        }
      }
      if (L == 8) {
        z_factor += Z_COEFFICIENT_8[n1][n2] * z_pow[n2];
        if (n2 > 0) {
          dz_factor += Z_COEFFICIENT_8[n1][n2] * n2 * z_pow[n2 - 1];
        }
      }
    }
    if (n1 == 0) {
      for (int d = 0; d < 3; ++d) {
        f12[d] += v[0] * z_factor * r12[d] + u[0] * dz_factor * dz[d];
      }
    } else {
      float real_part_n1 = n1 * re[n1 - 1];
      float imag_part_n1 = n1 * im[n1 - 1];
      for (int d = 0; d < 3; ++d) {
        float real_part_dx = dx[d];
        float imag_part_dy = dy[d];
        complex_product(real_part_n1, imag_part_n1, real_part_dx, imag_part_dy);
        f12[d] += (u[2 * n1 - 1] * real_part_dx + u[2 * n1 - 0] * imag_part_dy) * z_factor;
      }

      const float xy_u = u[2 * n1 - 1] * re[n1] + u[2 * n1 - 0] * im[n1];
      const float xy_v = v[2 * n1 - 1] * re[n1] + v[2 * n1 - 0] * im[n1];
      for (int d = 0; d < 3; ++d) {
        f12[d] += xy_v * z_factor * r12[d] + xy_u * dz_factor * dz[d];
      }
    }
  }
}


template <int L>
static __device__ __forceinline__ void qnep_contract_order_shared(
  int nmax, int A, const float* H, const float* gn, const float* gnp,
  const float* unit, const float* dx, const float* dy, const float* dz, const float* zp, const float* re, const float* im, float* f)
{
  constexpr int base = L * L - 1;
  float u[2 * L + 1] = {0.0f}, v[2 * L + 1] = {0.0f};
  #pragma unroll
  for (int n = 0; n < 9; ++n) if (n <= nmax)
    #pragma unroll
    for (int a = 0; a < 2 * L + 1; ++a) {
      const float h = H[n * A + base + a];
      u[a] += h * gn[n];
      v[a] += h * gnp[n];
    }
  qnep_accumulate_uv_shared<L>(u, v, unit, dx, dy, dz, zp, re, im, f);
}

struct QnepAngularBatchViews {
  const float* H[4];
  const float* c[4];
  float* force[4];
  float* virial[4];
};

template <int L, int B, bool Cached, bool SharedC>
static __global__ void find_force_angular_H_warp_batched(
  int N, const int* NN_sum, const int* NN, const int* NL,
  NEP_Charge::ParaMB p, const int* type,
  const float* x, const float* y, const float* z, const float* edges_cache, int edges,
  QnepAngularBatchViews views)
{
  constexpr int A = (L + 1) * (L + 1) - 1;
  extern __shared__ float shared_H[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
  const int atom = blockIdx.x * 4 + warp;

  const int slots = (p.n_max_angular + 1) * A;
  const int c_count = p.num_types * p.num_types * (p.n_max_angular + 1) * (p.basis_size_angular + 1);
  float* shared_c = shared_H + 4 * B * slots;
  if (SharedC) {
    for (int i = threadIdx.x; i < B * c_count; i += blockDim.x)
      shared_c[i] = views.c[i / c_count][p.num_c_radial + i % c_count];
    __syncthreads();
  }
  if (atom >= N) return;
  float* cache = shared_H + warp * B * slots;
  for (int i = lane; i < B * slots; i += 32) cache[i] = views.H[i / slots][size_t(atom) * slots + i % slots];
  __syncwarp();
  float sums[B][9] = {};
  const int t1 = type[atom];
  const float rcinv = 1.0f / p.rc_angular;
  for (int j = lane; j < NN[atom]; j += 32) {
    const int edge = NN_sum[atom] + j, other = NL[edge], t2 = type[other];
    const int pair_type = t1 * p.num_types + t2;
    const float r[3] = {x[edge], y[edge], z[edge]};
    float inv, fn[MAX_NUM_N], fnp[MAX_NUM_N];
    if (Cached) {
      inv = edges_cache[size_t(2 * (p.basis_size_angular + 1)) * edges + edge];
      for (int k = 0; k <= p.basis_size_angular; ++k) {
        fn[k] = edges_cache[size_t(k) * edges + edge];
        fnp[k] = edges_cache[size_t(p.basis_size_angular + 1 + k) * edges + edge];
      }
    }
    else {
      const float d = sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
      inv = 1.0f / d;
      float fc, fcp;
      find_fc_and_fcp(p.rc_angular, rcinv, d, fc, fcp);
      find_fn_and_fnp(p.basis_size_angular, rcinv, d, fc, fcp, fn, fnp);
    }
    const float unit[3] = {r[0] * inv, r[1] * inv, r[2] * inv};
    const float dx[3] = {(1.0f-unit[0]*unit[0])*inv, -unit[0]*unit[1]*inv, -unit[0]*unit[2]*inv};
    const float dy[3] = {-unit[0]*unit[1]*inv, (1.0f-unit[1]*unit[1])*inv, -unit[1]*unit[2]*inv};
    const float dz[3] = {-unit[0]*unit[2]*inv, -unit[1]*unit[2]*inv, (1.0f-unit[2]*unit[2])*inv};
    float zp[L+1] = {1.0f}, re[L+1] = {1.0f}, im[L+1] = {};
    #pragma unroll
    for (int m = 1; m <= L; ++m) {
      zp[m] = unit[2] * zp[m-1];
      re[m] = re[m-1]; im[m] = im[m-1];
      complex_product(unit[0], unit[1], re[m], im[m]);
    }
    #pragma unroll
    for (int q = 0; q < B; ++q) {
    float gn[9] = {0.0f}, gnp[9] = {0.0f};
    for (int k = 0; k <= p.basis_size_angular; ++k) {
      const float f = fn[k];
      const float fp = fnp[k];
      #pragma unroll
      for (int n = 0; n < 9; ++n) if (n <= p.n_max_angular) {
        const int c = get_c_index(pair_type, n, k,
          p.n_max_angular, p.basis_size_angular, p.num_c_radial);
        const float cv = SharedC ? shared_c[q * c_count + c - p.num_c_radial] : __ldg(&views.c[q][c]);
        gn[n] += f * cv;
        gnp[n] += fp * cv;
      }
    }
    float f[3] = {0.0f};
    qnep_contract_order_shared<1>(p.n_max_angular, A, cache + q * slots, gn, gnp, unit, dx, dy, dz, zp, re, im, f);
    if (L >= 2) qnep_contract_order_shared<2>(p.n_max_angular, A, cache + q * slots, gn, gnp, unit, dx, dy, dz, zp, re, im, f);
    if (L >= 3) qnep_contract_order_shared<3>(p.n_max_angular, A, cache + q * slots, gn, gnp, unit, dx, dy, dz, zp, re, im, f);
    if (L >= 4) qnep_contract_order_shared<4>(p.n_max_angular, A, cache + q * slots, gn, gnp, unit, dx, dy, dz, zp, re, im, f);
    sums[q][0] += f[0]; sums[q][1] += f[1]; sums[q][2] += f[2];
    atomicAdd(&views.force[q][other], -f[0]); atomicAdd(&views.force[q][N + other], -f[1]); atomicAdd(&views.force[q][2 * N + other], -f[2]);
    sums[q][3] -= r[0] * f[0]; sums[q][4] -= r[1] * f[1]; sums[q][5] -= r[2] * f[2];
    sums[q][6] -= r[0] * f[1]; sums[q][7] -= r[1] * f[2]; sums[q][8] -= r[2] * f[0];
    }
  }
  for (int offset = 16; offset > 0; offset /= 2) {
    #pragma unroll
    for (int q = 0; q < B; ++q) {
      #pragma unroll
      for (int k = 0; k < 9; ++k) sums[q][k] += __shfl_down_sync(0xffffffff, sums[q][k], offset);
    }
  }
  if (lane == 0) for (int q = 0; q < B; ++q) {
    atomicAdd(&views.force[q][atom], sums[q][0]); atomicAdd(&views.force[q][N + atom], sums[q][1]); atomicAdd(&views.force[q][2 * N + atom], sums[q][2]);
    for (int k = 0; k < 6; ++k) views.virial[q][size_t(k) * N + atom] += sums[q][k + 3];
  }
}



#endif

template <bool use_H>
static __global__ void find_force_angular(
  const int N,
  const int* g_NN_sum,
  const int* g_NN,
  const int* g_NL,
  const NEP_Charge::ParaMB paramb,
  const NEP_Charge::ANN annmb,
  const int* g_type,
  const float* g_x12,
  const float* g_y12,
  const float* g_z12,
  const float* g_Fp,
  const float* g_charge_derivative,
  const float* g_D_real,
  const float* g_sum_fxyz,
  const float* g_H,
  float* g_fx,
  float* g_fy,
  float* g_fz,
  float* g_virial)
{
  int n1 = threadIdx.x + blockIdx.x * blockDim.x;
  if (n1 < N) {

    float s_virial_xx = 0.0f;
    float s_virial_yy = 0.0f;
    float s_virial_zz = 0.0f;
    float s_virial_xy = 0.0f;
    float s_virial_yz = 0.0f;
    float s_virial_zx = 0.0f;

    float Fp[MAX_DIM_ANGULAR] = {0.0f};
    float sum_fxyz[NUM_OF_ABC * MAX_NUM_N];
    if (!use_H) for (int d = 0; d < paramb.dim_angular; ++d) {
      float tmp = g_Fp[(paramb.n_max_radial + 1 + d) * N + n1] 
        + g_charge_derivative[(paramb.n_max_radial + 1 + d) * N + n1] * g_D_real[n1];
      Fp[d] = tmp;
    }
    int num_abc = (paramb.L_max + 1) * (paramb.L_max + 1) - 1;
    if (!use_H) for (int n = 0; n <= paramb.n_max_angular; ++n) {
      for (int abc = 0; abc < num_abc; ++abc) {
        sum_fxyz[n * NUM_OF_ABC + abc] =
          g_sum_fxyz[(n * num_abc + abc) * N + n1];
      }
    }
    int neighbor_number = g_NN[n1];
    int t1 = g_type[n1];
    float center_force[3] = {0.0f};
    for (int i1 = 0; i1 < neighbor_number; ++i1) {
      int index = g_NN_sum[n1] + i1;
      int n2 = g_NL[index];
      float r12[3] = {g_x12[index], g_y12[index], g_z12[index]};
      float d12 = sqrt(r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2]);
      float fc12, fcp12;
      int t2 = g_type[n2];
      float rc = paramb.rc_angular;
      float rcinv = 1.0f / rc;
      find_fc_and_fcp(rc, rcinv, d12, fc12, fcp12);
      float f12[3] = {0.0f};

      float fn12[MAX_NUM_N];
      float fnp12[MAX_NUM_N];
      find_fn_and_fnp(paramb.basis_size_angular, rcinv, d12, fc12, fcp12, fn12, fnp12);
      float u[NUM_OF_ABC] = {0.0f}, v[NUM_OF_ABC] = {0.0f};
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
          gn12 += fn12[k] * annmb.c[c_index];
          gnp12 += fnp12[k] * annmb.c[c_index];
        }
        if (use_H) {
          for (int a = 0; a < num_abc; ++a) {
            const float h = g_H[(size_t(n1) * (paramb.n_max_angular + 1) + n) * num_abc + a];
            u[a] += h * gn12;
            v[a] += h * gnp12;
          }
        } else {
          accumulate_f12(paramb.L_max, paramb.has_q_222, paramb.has_q_1111, paramb.has_q_112, paramb.has_q_123, paramb.has_q_233, paramb.has_q_134,
            paramb.num_L, n, paramb.n_max_angular + 1, d12, r12, gn12, gnp12, Fp, sum_fxyz, f12);
        }
      }
      if (use_H) {
        const float inv = 1.0f / d12;
        const float unit[3] = {r12[0] * inv, r12[1] * inv, r12[2] * inv};
        if (paramb.L_max >= 1) qnep_accumulate_uv<1>(inv, u, v, unit, f12);
        if (paramb.L_max >= 2) qnep_accumulate_uv<2>(inv, u + 3, v + 3, unit, f12);
        if (paramb.L_max >= 3) qnep_accumulate_uv<3>(inv, u + 8, v + 8, unit, f12);
        if (paramb.L_max >= 4) qnep_accumulate_uv<4>(inv, u + 15, v + 15, unit, f12);
        if (paramb.L_max >= 5) qnep_accumulate_uv<5>(inv, u + 24, v + 24, unit, f12);
        if (paramb.L_max >= 6) qnep_accumulate_uv<6>(inv, u + 35, v + 35, unit, f12);
        if (paramb.L_max >= 7) qnep_accumulate_uv<7>(inv, u + 48, v + 48, unit, f12);
        if (paramb.L_max >= 8) qnep_accumulate_uv<8>(inv, u + 63, v + 63, unit, f12);
      }

      center_force[0] += f12[0];
      center_force[1] += f12[1];
      center_force[2] += f12[2];
      atomicAdd(&g_fx[n2], -f12[0]);
      atomicAdd(&g_fy[n2], -f12[1]);
      atomicAdd(&g_fz[n2], -f12[2]);

      s_virial_xx -= r12[0] * f12[0];
      s_virial_yy -= r12[1] * f12[1];
      s_virial_zz -= r12[2] * f12[2];
      s_virial_xy -= r12[0] * f12[1];
      s_virial_yz -= r12[1] * f12[2];
      s_virial_zx -= r12[2] * f12[0];
    }
    atomicAdd(&g_fx[n1], center_force[0]);
    atomicAdd(&g_fy[n1], center_force[1]);
    atomicAdd(&g_fz[n1], center_force[2]);
    g_virial[n1] += s_virial_xx;
    g_virial[n1 + N] += s_virial_yy;
    g_virial[n1 + N * 2] += s_virial_zz;
    g_virial[n1 + N * 3] += s_virial_xy;
    g_virial[n1 + N * 4] += s_virial_yz;
    g_virial[n1 + N * 5] += s_virial_zx;
  }
}

static __global__ void find_bec_radial(
  const int N,
  const int* g_NN_sum,
  const int* g_NN,
  const int* g_NL,
  const NEP_Charge::ParaMB paramb,
  const NEP_Charge::ANN annmb,
  const int* g_type,
  const float* g_x12,
  const float* g_y12,
  const float* g_z12,
  const float* g_charge_derivative,
  float* g_bec)
{
  int n1 = threadIdx.x + blockIdx.x * blockDim.x;
  if (n1 < N) {
    int neighbor_number = g_NN[n1];
    int t1 = g_type[n1];
    float center_bec[9] = {0.0f};
    for (int i1 = 0; i1 < neighbor_number; ++i1) {
      int index = g_NN_sum[n1] + i1;
      int n2 = g_NL[index];
      int t2 = g_type[n2];
      float r12[3] = {g_x12[index], g_y12[index], g_z12[index]};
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
          gnp12 += fnp12[k] * annmb.c[c_index];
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

      center_bec[0] += bec_xx;
      center_bec[1] += bec_xy;
      center_bec[2] += bec_xz;
      center_bec[3] += bec_yx;
      center_bec[4] += bec_yy;
      center_bec[5] += bec_yz;
      center_bec[6] += bec_zx;
      center_bec[7] += bec_zy;
      center_bec[8] += bec_zz;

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
    atomicAdd(&g_bec[n1 + 0 * N], center_bec[0]);
    atomicAdd(&g_bec[n1 + 1 * N], center_bec[1]);
    atomicAdd(&g_bec[n1 + 2 * N], center_bec[2]);
    atomicAdd(&g_bec[n1 + 3 * N], center_bec[3]);
    atomicAdd(&g_bec[n1 + 4 * N], center_bec[4]);
    atomicAdd(&g_bec[n1 + 5 * N], center_bec[5]);
    atomicAdd(&g_bec[n1 + 6 * N], center_bec[6]);
    atomicAdd(&g_bec[n1 + 7 * N], center_bec[7]);
    atomicAdd(&g_bec[n1 + 8 * N], center_bec[8]);
  }
}

static __global__ void find_bec_angular(
  const int N,
  const int* g_NN_sum,
  const int* g_NN,
  const int* g_NL,
  const NEP_Charge::ParaMB paramb,
  const NEP_Charge::ANN annmb,
  const int* g_type,
  const float* g_x12,
  const float* g_y12,
  const float* g_z12,
  const float* g_charge_derivative,
  const float* g_sum_fxyz,
  float* g_bec)
{
  int n1 = threadIdx.x + blockIdx.x * blockDim.x;
  if (n1 < N) {
    float Fp[MAX_DIM_ANGULAR] = {0.0f};
    float sum_fxyz[NUM_OF_ABC * MAX_NUM_N];
    for (int d = 0; d < paramb.dim_angular; ++d) {
      Fp[d] = g_charge_derivative[(paramb.n_max_radial + 1 + d) * N + n1];
    }
    int num_abc = (paramb.L_max + 1) * (paramb.L_max + 1) - 1;
    for (int n = 0; n <= paramb.n_max_angular; ++n) {
      for (int abc = 0; abc < num_abc; ++abc) {
        sum_fxyz[n * NUM_OF_ABC + abc] =
          g_sum_fxyz[(n * num_abc + abc) * N + n1];
      }
    }
    int neighbor_number = g_NN[n1];
    int t1 = g_type[n1];
    float center_bec[9] = {0.0f};
    for (int i1 = 0; i1 < neighbor_number; ++i1) {
      int index = g_NN_sum[n1] + i1;
      int n2 = g_NL[index];
      float r12[3] = {g_x12[index], g_y12[index], g_z12[index]};
      float d12 = sqrt(r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2]);
      float fc12, fcp12;
      int t2 = g_type[n2];
      float rc = paramb.rc_angular;
      float rcinv = 1.0f / rc;
      find_fc_and_fcp(rc, rcinv, d12, fc12, fcp12);
      float f12[3] = {0.0f};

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
          gn12 += fn12[k] * annmb.c[c_index];
          gnp12 += fnp12[k] * annmb.c[c_index];
        }
        accumulate_f12(paramb.L_max, paramb.has_q_222, paramb.has_q_1111, paramb.has_q_112, paramb.has_q_123, paramb.has_q_233, paramb.has_q_134, 
          paramb.num_L, n, paramb.n_max_angular + 1, d12, r12, gn12, gnp12, Fp, sum_fxyz, f12);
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

      center_bec[0] += bec_xx;
      center_bec[1] += bec_xy;
      center_bec[2] += bec_xz;
      center_bec[3] += bec_yx;
      center_bec[4] += bec_yy;
      center_bec[5] += bec_yz;
      center_bec[6] += bec_zx;
      center_bec[7] += bec_zy;
      center_bec[8] += bec_zz;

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
    atomicAdd(&g_bec[n1 + 0 * N], center_bec[0]);
    atomicAdd(&g_bec[n1 + 1 * N], center_bec[1]);
    atomicAdd(&g_bec[n1 + 2 * N], center_bec[2]);
    atomicAdd(&g_bec[n1 + 3 * N], center_bec[3]);
    atomicAdd(&g_bec[n1 + 4 * N], center_bec[4]);
    atomicAdd(&g_bec[n1 + 5 * N], center_bec[5]);
    atomicAdd(&g_bec[n1 + 6 * N], center_bec[6]);
    atomicAdd(&g_bec[n1 + 7 * N], center_bec[7]);
    atomicAdd(&g_bec[n1 + 8 * N], center_bec[8]);
  }
}

struct QnepLongRangeBatchViews {
  const float* charge[4];
  const float* S_real[4];
  const float* S_imag[4];
  double* reciprocal_energy[4];
  float* reciprocal_virial[4];
  float* D[4];
  float* force[4];
  float* virial[4];
  double* energy[4];
};

template <int B>
static __global__ void find_charge_reciprocal_totals_batched(
  const int Nc, const float alpha_factor, const int* pbc, const int* offsets,
  const float* kx, const float* ky, const float* kz, const float* G,
  QnepLongRangeBatchViews views)
{
  const int nc = blockIdx.x * blockDim.x + threadIdx.x;
  if (nc >= Nc || !pbc[nc]) return;
  double e[B] = {};
  float v[B][6] = {};
  for (int k = offsets[nc]; k < offsets[nc + 1]; ++k) {
    const float x = kx[k], y = ky[k], z = kz[k];
    const float g = G[k];
    const float factor = 2.0f * alpha_factor + 2.0f / (x * x + y * y + z * z);
    #pragma unroll
    for (int p = 0; p < B; ++p) {
      const float sr = views.S_real[p][k], si = views.S_imag[p][k];
      const float gss = g * (sr * sr + si * si);
      e[p] += gss;
      v[p][0] += gss * (1.0f - factor * x * x);
      v[p][1] += gss * (1.0f - factor * y * y);
      v[p][2] += gss * (1.0f - factor * z * z);
      v[p][3] -= gss * (factor * x * y);
      v[p][4] -= gss * (factor * y * z);
      v[p][5] -= gss * (factor * z * x);
    }
  }
  #pragma unroll
  for (int p = 0; p < B; ++p) {
    views.reciprocal_energy[p][nc] = e[p];
    for (int d = 0; d < 6; ++d) views.reciprocal_virial[p][nc * 6 + d] = v[p][d];
  }
}

template <int B>
static __global__ void find_force_charge_long_range_batched(
  const int N, const float alpha, const float two_alpha_over_sqrt_pi,
  const int* Na, const int* Na_sum, const int* g_pbc,
  const float* g_x, const float* g_y, const float* g_z,
  const int* g_kpoint_offset, const float* g_kx, const float* g_ky,
  const float* g_kz, const float* g_G, QnepLongRangeBatchViews views)
{
  const int N1 = Na_sum[blockIdx.x];
  const int N2 = N1 + Na[blockIdx.x];
  const int is_periodic = g_pbc[blockIdx.x];
  const int kpoint_begin = g_kpoint_offset[blockIdx.x];
  const int num_kpoints = g_kpoint_offset[blockIdx.x + 1] - kpoint_begin;
  for (int n = N1 + threadIdx.x + blockIdx.y * blockDim.x;
       n < N2; n += gridDim.y * blockDim.x) {
    const float x = g_x[n], y = g_y[n], z = g_z[n];
    if (is_periodic) {
      float force[B][3] = {};
      float D[B] = {};
      for (int nk = 0; nk < num_kpoints; ++nk) {
        const int k = kpoint_begin + nk;
        const float kx = g_kx[k], ky = g_ky[k], kz = g_kz[k];
        const float kr = kx * x + ky * y + kz * z;
        const float G = g_G[k];
        float sin_kr, cos_kr;
        sincosf(kr, &sin_kr, &cos_kr);
        #pragma unroll
        for (int p = 0; p < B; ++p) {
          const float sr = views.S_real[p][k], si = views.S_imag[p][k];
          const float imag_term = G * (sr * sin_kr + si * cos_kr);
          D[p] += G * (sr * cos_kr - si * sin_kr);
          force[p][0] += kx * imag_term;
          force[p][1] += ky * imag_term;
          force[p][2] += kz * imag_term;
        }
      }
      #pragma unroll
      for (int p = 0; p < B; ++p) {
        views.energy[p][n] += K_C_SP * views.reciprocal_energy[p][blockIdx.x] / (N2 - N1);
        for (int d = 0; d < 6; ++d) {
          views.virial[p][n + N * d] += K_C_SP * views.reciprocal_virial[p][blockIdx.x * 6 + d] / (N2 - N1);
        }
        views.D[p][n] = 2.0f * K_C_SP * D[p];
        const float charge_factor = K_C_SP * 2.0f * views.charge[p][n];
        views.force[p][n] += charge_factor * force[p][0];
        views.force[p][n + N] += charge_factor * force[p][1];
        views.force[p][n + 2 * N] += charge_factor * force[p][2];
      }
    } else {
      const float alpha_squared = alpha * alpha;
      float q1[B], D[B], force[B][3] = {}, virial[B][6] = {};
      double energy[B];
      #pragma unroll
      for (int p = 0; p < B; ++p) {
        q1[p] = views.charge[p][n];
        energy[p] = 0.5 * q1[p] * q1[p] * two_alpha_over_sqrt_pi;
        D[p] = q1[p] * two_alpha_over_sqrt_pi;
      }
      for (int n2 = N1; n2 < N2; ++n2) {
        if (n2 == n) continue;
        const float x12 = g_x[n2] - x, y12 = g_y[n2] - y, z12 = g_z[n2] - z;
        const float d12sq = x12 * x12 + y12 * y12 + z12 * z12;
        const float d12 = sqrt(d12sq);
        const float d12inv = 1.0f / d12;
        const float exp_alpha = exp(-alpha_squared * d12sq);
        const float erf_r = erf(alpha * d12) * d12inv;
        #pragma unroll
        for (int p = 0; p < B; ++p) {
          const float q2 = views.charge[p][n2];
          const float qq = q1[p] * q2;
          const float f2 = -K_C_SP * qq *
            (erf_r - two_alpha_over_sqrt_pi * exp_alpha) / d12sq;
          const float f12[3] = {x12 * f2, y12 * f2, z12 * f2};
          energy[p] += 0.5 * qq * erf_r;
          D[p] += q2 * erf_r;
          force[p][0] += f12[0];
          force[p][1] += f12[1];
          force[p][2] += f12[2];
          virial[p][0] -= 0.5f * x12 * f12[0];
          virial[p][1] -= 0.5f * y12 * f12[1];
          virial[p][2] -= 0.5f * z12 * f12[2];
          virial[p][3] -= 0.5f * x12 * f12[1];
          virial[p][4] -= 0.5f * y12 * f12[2];
          virial[p][5] -= 0.5f * z12 * f12[0];
        }
      }
      #pragma unroll
      for (int p = 0; p < B; ++p) {
        views.energy[p][n] += K_C_SP * energy[p];
        for (int d = 0; d < 6; ++d) views.virial[p][n + N * d] += virial[p][d];
        views.D[p][n] = K_C_SP * D[p];
        views.force[p][n] += force[p][0];
        views.force[p][n + N] += force[p][1];
        views.force[p][n + 2 * N] += force[p][2];
      }
    }
  }
}

static __global__ void find_charge_reciprocal_totals(
  const int Nc, const float alpha_factor, const int* pbc, const int* offsets,
  const float* kx, const float* ky, const float* kz, const float* G,
  const float* S_real, const float* S_imag, double* energy, float* virial)
{
  const int nc = blockIdx.x * blockDim.x + threadIdx.x;
  if (nc >= Nc || !pbc[nc]) return;
  double e = 0.0;
  float v[6] = {0.0f};
  for (int k = offsets[nc]; k < offsets[nc + 1]; ++k) {
    const float x = kx[k], y = ky[k], z = kz[k];
    const float gss = G[k] * (S_real[k] * S_real[k] + S_imag[k] * S_imag[k]);
    const float factor = 2.0f * alpha_factor + 2.0f / (x * x + y * y + z * z);
    e += gss;
    v[0] += gss * (1.0f - factor * x * x);
    v[1] += gss * (1.0f - factor * y * y);
    v[2] += gss * (1.0f - factor * z * z);
    v[3] -= gss * (factor * x * y);
    v[4] -= gss * (factor * y * z);
    v[5] -= gss * (factor * z * x);
  }
  energy[nc] = e;
  for (int d = 0; d < 6; ++d) virial[nc * 6 + d] = v[d];
}

static __global__ void find_force_charge_long_range(
  const int N,
  const float alpha,
  const float two_alpha_over_sqrt_pi,
  const int* Na,
  const int* Na_sum,
  const int* g_pbc,
  const float* g_charge,
  const float* g_x,
  const float* g_y,
  const float* g_z,
  const int* g_kpoint_offset,
  const float* g_kx,
  const float* g_ky,
  const float* g_kz,
  const float* g_G,
  const float* g_S_real,
  const float* g_S_imag,
  const double* g_reciprocal_energy,
  const float* g_reciprocal_virial,
  float* g_D_real,
  float* g_fx,
  float* g_fy,
  float* g_fz,
  float* g_virial,
  double* g_pe)
{
  int N1 = Na_sum[blockIdx.x];
  int N2 = N1 + Na[blockIdx.x];
  const int is_periodic = g_pbc[blockIdx.x];
  const int kpoint_begin = g_kpoint_offset[blockIdx.x];
  const int num_kpoints = g_kpoint_offset[blockIdx.x + 1] - kpoint_begin;
  for (int n = N1 + threadIdx.x + blockIdx.y * blockDim.x;
       n < N2; n += gridDim.y * blockDim.x) {
      if (is_periodic) {
        float temp_force_sum[3] = {0.0f};
        float temp_D_real_sum = 0.0f;
        for (int nk = 0; nk < num_kpoints; ++nk) {
          const int nc_nk = kpoint_begin + nk;
          const float kx = g_kx[nc_nk];
          const float ky = g_ky[nc_nk];
          const float kz = g_kz[nc_nk];
          const float kr = kx * g_x[n] + ky * g_y[n] + kz * g_z[n];
          const float G = g_G[nc_nk];
          const float S_real = g_S_real[nc_nk];
          const float S_imag = g_S_imag[nc_nk];
          float sin_kr, cos_kr;
          sincosf(kr, &sin_kr, &cos_kr);
          const float imag_term = G * (S_real * sin_kr + S_imag * cos_kr);
          temp_D_real_sum += G * (S_real * cos_kr - S_imag * sin_kr);
          temp_force_sum[0] += kx * imag_term;
          temp_force_sum[1] += ky * imag_term;
          temp_force_sum[2] += kz * imag_term;
        }
        g_pe[n] += K_C_SP * g_reciprocal_energy[blockIdx.x] / (N2 - N1);
        for (int d = 0; d < 6; ++d) {
          g_virial[n + N * d] += K_C_SP * g_reciprocal_virial[blockIdx.x * 6 + d] / (N2 - N1);
        }
        g_D_real[n] = 2.0f * K_C_SP * temp_D_real_sum;
        const float charge_factor = K_C_SP * 2.0f * g_charge[n];
        g_fx[n] += charge_factor * temp_force_sum[0];
        g_fy[n] += charge_factor * temp_force_sum[1];
        g_fz[n] += charge_factor * temp_force_sum[2];
      } else {
        const float q1 = g_charge[n];
        const float alpha_squared = alpha * alpha;
        // The r=0 limit of erf(alpha*r)/r gives the positive self term.
        double temp_energy_sum = 0.5 * q1 * q1 * two_alpha_over_sqrt_pi;
        float temp_D_real_sum = q1 * two_alpha_over_sqrt_pi;
        float temp_force_sum[3] = {0.0f};
        float temp_virial_sum[6] = {0.0f};
        for (int n2 = N1; n2 < N2; ++n2) {
          if (n2 == n) {
            continue;
          }
          const float x12 = g_x[n2] - g_x[n];
          const float y12 = g_y[n2] - g_y[n];
          const float z12 = g_z[n2] - g_z[n];
          const float d12sq = x12 * x12 + y12 * y12 + z12 * z12;
          const float d12 = sqrt(d12sq);
          const float d12inv = 1.0f / d12;
          const float q2 = g_charge[n2];
          const float qq = q1 * q2;
          const float exp_alpha = exp(-alpha_squared * d12sq);
          const float erf_r = erf(alpha * d12) * d12inv;
          const float f2 = -K_C_SP * qq *
            (erf_r - two_alpha_over_sqrt_pi * exp_alpha) / d12sq;
          const float f12[3] = {x12 * f2, y12 * f2, z12 * f2};

          temp_energy_sum += 0.5 * qq * erf_r;
          temp_D_real_sum += q2 * erf_r;
          temp_force_sum[0] += f12[0];
          temp_force_sum[1] += f12[1];
          temp_force_sum[2] += f12[2];
          temp_virial_sum[0] -= 0.5f * x12 * f12[0];
          temp_virial_sum[1] -= 0.5f * y12 * f12[1];
          temp_virial_sum[2] -= 0.5f * z12 * f12[2];
          temp_virial_sum[3] -= 0.5f * x12 * f12[1];
          temp_virial_sum[4] -= 0.5f * y12 * f12[2];
          temp_virial_sum[5] -= 0.5f * z12 * f12[0];
        }
        g_pe[n] += K_C_SP * temp_energy_sum;
        for (int d = 0; d < 6; ++d) {
          g_virial[n + N * d] += temp_virial_sum[d];
        }
        g_D_real[n] = K_C_SP * temp_D_real_sum;
        g_fx[n] += temp_force_sum[0];
        g_fy[n] += temp_force_sum[1];
        g_fz[n] += temp_force_sum[2];
      }
  }
}

static __global__ void prepare_real_coefficients(
  int count, float alpha, float two_alpha_over_sqrt_pi,
  const float* x, const float* y, const float* z, float* erfc_r, float* f2_coeff)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  float d = sqrt(x[i] * x[i] + y[i] * y[i] + z[i] * z[i]);
  float inv = 1.0f / d;
  float e = erfc(alpha * d) * inv;
  erfc_r[i] = e;
  f2_coeff[i] = (e + two_alpha_over_sqrt_pi * exp(-alpha * alpha * d * d)) *
    (-0.5f * K_C_SP) * inv * inv;
}

static __global__ void find_force_charge_real_space(
  const int N,
  const bool single_cell_neighbors,
  const float alpha,
  const float two_alpha_over_sqrt_pi,
  const int* g_NN_sum,
  const int* g_NN,
  const int* g_NL,
  const float* __restrict__ g_charge,
  const float* __restrict__ g_x12,
  const float* __restrict__ g_y12,
  const float* __restrict__ g_z12,
  const float* cached_erfc,
  const float* cached_f2,
  float* g_fx,
  float* g_fy,
  float* g_fz,
  float* g_virial,
  double* g_pe,
  float* g_D_real)
{
  int n1 = threadIdx.x + blockIdx.x * blockDim.x;
  if (n1 < N) {
    float s_virial_xx = 0.0f;
    float s_virial_yy = 0.0f;
    float s_virial_zz = 0.0f;
    float s_virial_xy = 0.0f;
    float s_virial_yz = 0.0f;
    float s_virial_zx = 0.0f;
    float center_force[3] = {0.0f};
    float q1 = g_charge[n1];
    double s_pe = -two_alpha_over_sqrt_pi * 0.5 * q1 * q1; // self energy part
    float D_real = -q1 * two_alpha_over_sqrt_pi; // self energy part

    int neighbor_number = g_NN[n1];
    for (int i1 = 0; i1 < neighbor_number; ++i1) {
      int index = g_NN_sum[n1] + i1;
      int n2 = g_NL[index];
      float q2 = g_charge[n2];
      float qq = q1 * q2;
      float r12[3] = {g_x12[index], g_y12[index], g_z12[index]};
      float erfc_r, f2;
      if (cached_erfc) {
        erfc_r = cached_erfc[index];
        f2 = cached_f2[index] * qq;
      } else {
        float d12 = sqrt(r12[0] * r12[0] + r12[1] * r12[1] + r12[2] * r12[2]);
        float d12inv = 1.0f / d12;
        erfc_r = erfc(alpha * d12) * d12inv;
        f2 = erfc_r + two_alpha_over_sqrt_pi * exp(-alpha * alpha * d12 * d12);
        f2 *= -0.5f * K_C_SP * qq * d12inv * d12inv;
      }
      D_real += q2 * erfc_r;
      float f12[3] = {r12[0] * f2, r12[1] * f2, r12[2] * f2};

      s_pe += 0.5 * qq * erfc_r;
      if (single_cell_neighbors) {
        center_force[0] += 2.0f * f12[0];
        center_force[1] += 2.0f * f12[1];
        center_force[2] += 2.0f * f12[2];
      } else {
        atomicAdd(&g_fx[n1], f12[0]);
        atomicAdd(&g_fy[n1], f12[1]);
        atomicAdd(&g_fz[n1], f12[2]);
        atomicAdd(&g_fx[n2], -f12[0]);
        atomicAdd(&g_fy[n2], -f12[1]);
        atomicAdd(&g_fz[n2], -f12[2]);
      }
      s_virial_xx -= r12[0] * f12[0];
      s_virial_yy -= r12[1] * f12[1];
      s_virial_zz -= r12[2] * f12[2];
      s_virial_xy -= r12[0] * f12[1];
      s_virial_yz -= r12[1] * f12[2];
      s_virial_zx -= r12[2] * f12[0];
    }
    if (single_cell_neighbors) {
      g_fx[n1] += center_force[0];
      g_fy[n1] += center_force[1];
      g_fz[n1] += center_force[2];
    }
    g_D_real[n1] += K_C_SP * D_real;
    g_virial[n1 + N * 0] += s_virial_xx;
    g_virial[n1 + N * 1] += s_virial_yy;
    g_virial[n1 + N * 2] += s_virial_zz;
    g_virial[n1 + N * 3] += s_virial_xy;
    g_virial[n1 + N * 4] += s_virial_yz;
    g_virial[n1 + N * 5] += s_virial_zx;
    g_pe[n1] += K_C_SP * s_pe;
  }
}

#ifndef USE_HIP
static __global__ void find_force_charge_real_space_cooperative(
  int N, const int* atom_symmetric,
  float alpha, float two_alpha_over_sqrt_pi,
  const int* NN_sum, const int* NN, const int* NL, const float* charge,
  const float* x, const float* y, const float* z, const float* cached_erfc,
  const float* cached_f2, float* fx, float* fy, float* fz, float* virial,
  double* pe, float* D)
{
  const int lane = threadIdx.x & 31;
  const int n1 = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (n1 >= N) return;
  const float q1 = charge[n1];
  const bool fast = atom_symmetric && atom_symmetric[n1];
  const int count = NN[n1], start = NN_sum[n1];
  float dsum = 0.0f, cx = 0.0f, cy = 0.0f, cz = 0.0f;
  float vxx = 0.0f, vyy = 0.0f, vzz = 0.0f, vxy = 0.0f, vyz = 0.0f, vzx = 0.0f;
  double esum = 0.0;
  for (int j = lane; j < count; j += 32) {
    const int index = start + j;
    const int n2 = NL[index];
    const float q2 = charge[n2], qq = q1 * q2;
    const float rx = x[index], ry = y[index], rz = z[index];
    float er, f2;
    if (cached_erfc) {
      er = cached_erfc[index];
      f2 = cached_f2[index] * qq;
    } else {
      const float d = sqrt(rx * rx + ry * ry + rz * rz);
      const float inv = 1.0f / d;
      er = erfc(alpha * d) * inv;
      f2 = er + two_alpha_over_sqrt_pi * exp(-alpha * alpha * d * d);
      f2 *= -0.5f * K_C_SP * qq * inv * inv;
    }
    dsum += q2 * er;
    esum += double(qq) * er;
    const float xf = rx * f2, yf = ry * f2, zf = rz * f2;
    if (fast && n2 != n1) {
      cx += 2.0f * xf; cy += 2.0f * yf; cz += 2.0f * zf;
    } else if (!fast) {
      cx += xf; cy += yf; cz += zf;
      atomicAdd(&fx[n2], -xf); atomicAdd(&fy[n2], -yf); atomicAdd(&fz[n2], -zf);
    }
    vxx -= rx * xf; vyy -= ry * yf; vzz -= rz * zf;
    vxy -= rx * yf; vyz -= ry * zf; vzx -= rz * xf;
  }
  for (int offset = 16; offset; offset /= 2) {
    dsum += __shfl_down_sync(0xffffffff, dsum, offset);
    esum += __shfl_down_sync(0xffffffff, esum, offset);
    cx += __shfl_down_sync(0xffffffff, cx, offset);
    cy += __shfl_down_sync(0xffffffff, cy, offset);
    cz += __shfl_down_sync(0xffffffff, cz, offset);
    vxx += __shfl_down_sync(0xffffffff, vxx, offset);
    vyy += __shfl_down_sync(0xffffffff, vyy, offset);
    vzz += __shfl_down_sync(0xffffffff, vzz, offset);
    vxy += __shfl_down_sync(0xffffffff, vxy, offset);
    vyz += __shfl_down_sync(0xffffffff, vyz, offset);
    vzx += __shfl_down_sync(0xffffffff, vzx, offset);
  }
  if (lane == 0) {
    if (fast) { fx[n1] += cx; fy[n1] += cy; fz[n1] += cz; }
    else { atomicAdd(&fx[n1], cx); atomicAdd(&fy[n1], cy); atomicAdd(&fz[n1], cz); }
    D[n1] += K_C_SP * (dsum - q1 * two_alpha_over_sqrt_pi);
    pe[n1] += K_C_SP * (0.5 * esum - two_alpha_over_sqrt_pi * 0.5 * q1 * q1);
    virial[n1] += vxx; virial[n1 + N] += vyy; virial[n1 + N * 2] += vzz;
    virial[n1 + N * 3] += vxy; virial[n1 + N * 4] += vyz; virial[n1 + N * 5] += vzx;
  }
}
#endif

static __device__ void cross_product(const float a[3], const float b[3], float c[3])
{
  c[0] =  a[1] * b [2] - a[2] * b [1];
  c[1] =  a[2] * b [0] - a[0] * b [2];
  c[2] =  a[0] * b [1] - a[1] * b [0];
}

static __device__ float get_area(const float* a, const float* b)
{
  const float s1 = a[1] * b[2] - a[2] * b[1];
  const float s2 = a[2] * b[0] - a[0] * b[2];
  const float s3 = a[0] * b[1] - a[1] * b[0];
  return sqrt(s1 * s1 + s2 * s2 + s3 * s3);
}

static __global__ void find_k_and_G(
  const int Nc,
  const float alpha,
  const float alpha_factor,
  const float* g_box,
  const int* g_pbc,
  const int* g_kpoint_offset,
  int* g_kpoint_count,
  float* g_kx,
  float* g_ky,
  float* g_kz,
  float* g_G)
{
  int nc = threadIdx.x + blockIdx.x * blockDim.x; // structure index
  if (nc < Nc) {
    if (!g_pbc[nc]) {
      if (g_kpoint_count != nullptr) {
        g_kpoint_count[nc] = 0;
      }
      return;
    }
    const float* box = g_box + 9 * nc;
    const float det = box[0] * (box[4] * box[8] - box[5] * box[7]) +
                      box[1] * (box[5] * box[6] - box[3] * box[8]) +
                      box[2] * (box[3] * box[7] - box[4] * box[6]);
    const float a1[3] = {box[0], box[3], box[6]};
    const float a2[3] = {box[1], box[4], box[7]};
    const float a3[3] = {box[2], box[5], box[8]};
    float b1[3] = {0.0f};
    float b2[3] = {0.0f};
    float b3[3] = {0.0f};
    cross_product(a2, a3, b1);
    cross_product(a3, a1, b2);
    cross_product(a1, a2, b3);
    
    const float two_pi = 6.2831853f;
    const float two_pi_over_det = two_pi / det;
    for (int d = 0; d < 3; ++d) {
      b1[d] *= two_pi_over_det;
      b2[d] *= two_pi_over_det;
      b3[d] *= two_pi_over_det;
    }

    const float volume_k = two_pi * two_pi * two_pi / abs(det);
    int n1_max = alpha * two_pi * get_area(b2, b3) / volume_k;
    int n2_max = alpha * two_pi * get_area(b3, b1) / volume_k;
    int n3_max = alpha * two_pi * get_area(b1, b2) / volume_k;
    float ksq_max = two_pi * two_pi * alpha * alpha;

    int nk = 0;
    for (int n1 = 0; n1 <= n1_max; ++n1) {
      for (int n2 = - n2_max; n2 <= n2_max; ++n2) {
        for (int n3 = - n3_max; n3 <= n3_max; ++n3) {
          if (n1 == 0 && (n2 < 0 || (n2 == 0 && n3 <= 0))) continue;
          const float kx = n1 * b1[0] + n2 * b2[0] + n3 * b3[0];
          const float ky = n1 * b1[1] + n2 * b2[1] + n3 * b3[1];
          const float kz = n1 * b1[2] + n2 * b2[2] + n3 * b3[2];
          const float ksq = kx * kx + ky * ky + kz * kz;
          if (ksq < ksq_max) {
            if (g_kx != nullptr) {
              const int nc_nk = g_kpoint_offset[nc] + nk;
              g_kx[nc_nk] = kx;
              g_ky[nc_nk] = ky;
              g_kz[nc_nk] = kz;
              g_G[nc_nk] =
                2.0f * abs(two_pi_over_det) / ksq * exp(-ksq * alpha_factor);
            }
            ++nk;
          }
        }
      }
    }
    if (g_kpoint_count != nullptr) {
      g_kpoint_count[nc] = nk;
    }
  }
}

void NEP_Charge::ensure_kpoint_capacity(size_t capacity, int device_id)
{
  NEP_Charge_Data& data = nep_data[device_id];
  if (capacity <= data.kx.size()) return;
  size_t free_bytes = 0, total_bytes = 0;
  CHECK(gpuMemGetInfo(&free_bytes, &total_bytes));
  const size_t scratch = fallback_neighbor_bytes(device_id);
  if (scratch > free_bytes || capacity > (free_bytes - scratch) / (6 * sizeof(float))) {
    evict_optional(device_id);
  }
  data.kx.resize(capacity);
  data.ky.resize(capacity);
  data.kz.resize(capacity);
  data.G.resize(capacity);
  data.S_real.resize(capacity);
  data.S_imag.resize(capacity);
}

void NEP_Charge::prepare_kpoints(Dataset& dataset, int device_id)
{
  NEP_Charge_Data& data = nep_data[device_id];

  // Training datasets and their boxes are immutable after construction.
  if (data.kpoint_dataset == &dataset && data.kpoint_legacy == legacy_all) {
    return;
  }
  data.kpoint_dataset = nullptr;
  data.kpoint_legacy = legacy_all;
  data.active_kpoint_offset = nullptr;
  data.active_kpoint_capacity = 0;
  data.active_kx = data.active_ky = data.active_kz = data.active_G = nullptr;

  for (const auto& cached : data.kpoint_cache) {
    if (legacy_all || cached.dataset != &dataset || (!cached.gpu_offsets && cached.offsets.empty())) continue;
    const size_t count = cached.count;
    const size_t capacity = count ? count : 1;
    if (cached.gpu_offsets) {
      data.kpoint_dataset = &dataset;
      if (capacity > data.S_real.size()) {
        size_t free_bytes = 0, total_bytes = 0;
        CHECK(gpuMemGetInfo(&free_bytes, &total_bytes));
        const size_t scratch = fallback_neighbor_bytes(device_id);
        if (scratch > free_bytes || capacity > (free_bytes - scratch) / (2 * sizeof(float)))
          evict_optional(device_id);
        data.S_real.resize(capacity); data.S_imag.resize(capacity);
      }
      data.active_kpoint_offset = cached.gpu_offsets->data();
      data.active_kpoint_capacity = capacity;
      data.active_kx = cached.gpu_kx->data(); data.active_ky = cached.gpu_ky->data();
      data.active_kz = cached.gpu_kz->data(); data.active_G = cached.gpu_G->data();
      data.kpoint_dataset = &dataset;
      return;
    }
    ensure_kpoint_capacity(capacity, device_id);
    data.kpoint_offset.copy_from_host(cached.offsets.data(), cached.offsets.size());
    if (count) {
      data.kx.copy_from_host(cached.kx.data(), count);
      data.ky.copy_from_host(cached.ky.data(), count);
      data.kz.copy_from_host(cached.kz.data(), count);
      data.G.copy_from_host(cached.G.data(), count);
    }
    data.active_kpoint_offset = data.kpoint_offset.data();
    data.active_kpoint_capacity = capacity;
    data.active_kx = data.kx.data(); data.active_ky = data.ky.data();
    data.active_kz = data.kz.data(); data.active_G = data.G.data();
    data.kpoint_dataset = &dataset;
    return;
  }
  data.kpoint_cache.erase(std::remove_if(data.kpoint_cache.begin(), data.kpoint_cache.end(),
    [](const NEP_Charge_Data::KpointCache& cached) { return !cached.gpu_offsets && cached.offsets.empty(); }),
    data.kpoint_cache.end());

  const int grid_size = (dataset.Nc - 1) / 64 + 1;
  find_k_and_G<<<grid_size, 64>>>(
    dataset.Nc,
    charge_para.alpha,
    charge_para.alpha_factor,
    dataset.box_original.data(),
    dataset.pbc.data(),
    nullptr,
    data.kpoint_offset.data(),
    nullptr,
    nullptr,
    nullptr,
    nullptr);
  GPU_CHECK_KERNEL

  const int total_num_kpoints = update_nep_kpoint_offsets(dataset.Nc, data.kpoint_offset);

  const int required_capacity =
    total_num_kpoints > 0 ? total_num_kpoints : 1;
  ensure_kpoint_capacity(static_cast<size_t>(required_capacity), device_id);

  find_k_and_G<<<grid_size, 64>>>(
    dataset.Nc,
    charge_para.alpha,
    charge_para.alpha_factor,
    dataset.box_original.data(),
    dataset.pbc.data(),
    data.kpoint_offset.data(),
    nullptr,
    data.kx.data(),
    data.ky.data(),
    data.kz.data(),
    data.G.data());
  GPU_CHECK_KERNEL
  data.kpoint_dataset = &dataset;
  data.active_kpoint_offset = data.kpoint_offset.data();
  data.active_kpoint_capacity = static_cast<size_t>(required_capacity);
  data.active_kx = data.kx.data(); data.active_ky = data.ky.data();
  data.active_kz = data.kz.data(); data.active_G = data.G.data();
  const size_t cache_bytes = (static_cast<size_t>(dataset.Nc) + 1) * sizeof(int) +
    static_cast<size_t>(total_num_kpoints) * 4 * sizeof(float);
  const size_t cache_limit = size_t(512) * 1024 * 1024;
  if (cache_training_data && dataset.batch_index >= 0 && !legacy_all) {
    NEP_Charge_Data::KpointCache cached;
    cached.dataset = &dataset;
    cached.count = size_t(total_num_kpoints);
    if (cache_bytes <= cache_limit - data.kpoint_cache_bytes) {
      cached.offsets.resize(dataset.Nc + 1);
      cached.kx.resize(total_num_kpoints); cached.ky.resize(total_num_kpoints);
      cached.kz.resize(total_num_kpoints); cached.G.resize(total_num_kpoints);
      data.kpoint_offset.copy_to_host(cached.offsets.data(), cached.offsets.size());
      if (total_num_kpoints) {
        data.kx.copy_to_host(cached.kx.data(), total_num_kpoints);
        data.ky.copy_to_host(cached.ky.data(), total_num_kpoints);
        data.kz.copy_to_host(cached.kz.data(), total_num_kpoints);
        data.G.copy_to_host(cached.G.data(), total_num_kpoints);
      }
      data.kpoint_cache_bytes += cache_bytes;
    }
    if (cache_fits(cache_bytes + 4 * sizeof(float), device_id)) {
      const size_t count = total_num_kpoints ? total_num_kpoints : 1;
      std::unique_ptr<GPU_Vector<int>> offsets(new GPU_Vector<int>);
      std::unique_ptr<GPU_Vector<float>> x(new GPU_Vector<float>), y(new GPU_Vector<float>),
        z(new GPU_Vector<float>), g(new GPU_Vector<float>);
      if (offsets->try_allocate(dataset.Nc + 1) && x->try_allocate(count) && y->try_allocate(count) &&
          z->try_allocate(count) && g->try_allocate(count)) {
        CHECK(gpuMemcpy(offsets->data(), data.kpoint_offset.data(), (dataset.Nc + 1) * sizeof(int), gpuMemcpyDeviceToDevice));
        if (total_num_kpoints) {
          const size_t bytes = size_t(total_num_kpoints) * sizeof(float);
          CHECK(gpuMemcpy(x->data(), data.kx.data(), bytes, gpuMemcpyDeviceToDevice));
          CHECK(gpuMemcpy(y->data(), data.ky.data(), bytes, gpuMemcpyDeviceToDevice));
          CHECK(gpuMemcpy(z->data(), data.kz.data(), bytes, gpuMemcpyDeviceToDevice));
          CHECK(gpuMemcpy(g->data(), data.G.data(), bytes, gpuMemcpyDeviceToDevice));
        }
        cached.gpu_offsets = std::move(offsets); cached.gpu_kx = std::move(x); cached.gpu_ky = std::move(y);
        cached.gpu_kz = std::move(z); cached.gpu_G = std::move(g);
        data.scratch_device = device_id;
      }
    }
    if (cached.gpu_offsets || !cached.offsets.empty()) data.kpoint_cache.push_back(std::move(cached));
  }
}

void NEP_Charge::compute_descriptors(
  const ANN& ann, const Dataset& data, const NEP_Neighbor& neighbors,
  NEP_Charge_Data& storage, bool angular_sums_ready)
{
  const int block_size = 32;
  const int grid_size = (data.N - 1) / block_size + 1;

  const float* radial_moments = nullptr;
  const float* angular_moments = nullptr;
#ifndef USE_CJ
  if (cache_training_data && !legacy_all && !legacy_sr && data.batch_index >= 0 &&
      neighbor_cache[data.device_id].size() + uncached_neighbors[data.device_id].size() >=
        training->train_set.size()) {
    bool high_priority_ready = true;
    for (const auto& cached : neighbor_cache[data.device_id])
      high_priority_ready = high_priority_ready && (paramb.charge_mode != 1 ||
        cached->coefficients_attempted || cached->dataset->total_NN_radial == 0);
    if (high_priority_ready) {
      for (auto& cached : neighbor_cache[data.device_id]) {
        if (cached->dataset != &data || cached->neighbor.get() != &neighbors) continue;
        if (!cached->moment_radial_attempted) {
          QnepProfileScope build("cache_build");
          cached->moment_radial_attempted = true;
          size_t count = size_t(data.N);
          const size_t width = size_t(paramb.num_types) * size_t(paramb.basis_size_radial + 1);
          if (width && count <= size_t(-1) / width &&
              (count *= width) <= size_t(-1) / sizeof(float) &&
              cache_fits(count * sizeof(float), data.device_id)) {
            std::unique_ptr<GPU_Vector<float>> moment(new GPU_Vector<float>);
            if (moment->try_allocate(count)) {
              prepare_radial_moments<<<(data.N - 1) / 128 + 1, 128>>>(
                data.N, data.NN_radial_sum.data(), data.NN_radial.data(), neighbors.NL_radial.data(),
                paramb, data.type.data(), neighbors.x12_radial.data(), neighbors.y12_radial.data(),
                neighbors.z12_radial.data(), moment->data());
              GPU_CHECK_KERNEL
              cached->moment_radial = std::move(moment);
            }
          }
        }
        if (cached->moment_radial) radial_moments = cached->moment_radial->data();
        bool radial_ready = true;
        for (const auto& other : neighbor_cache[data.device_id])
          radial_ready = radial_ready && other->moment_radial_attempted;
        if (radial_ready && !cached->moment_angular_attempted) {
          QnepProfileScope build("cache_build");
          cached->moment_angular_attempted = true;
          size_t count = size_t(data.N);
          const size_t width = size_t(paramb.num_types) * size_t(paramb.basis_size_angular + 1) *
            size_t((paramb.L_max + 1) * (paramb.L_max + 1) - 1);
          if (width && count <= size_t(-1) / width &&
              (count *= width) <= size_t(-1) / sizeof(float) &&
              cache_fits(count * sizeof(float), data.device_id)) {
            std::unique_ptr<GPU_Vector<float>> moment(new GPU_Vector<float>);
            if (moment->try_allocate(count)) {
              const dim3 blocks((data.N - 1) / 128 + 1,
                paramb.num_types * (paramb.basis_size_angular + 1));
              prepare_angular_moments<<<blocks, 128>>>(
                data.N, data.NN_angular_sum.data(), data.NN_angular.data(), neighbors.NL_angular.data(),
                paramb, data.type.data(), neighbors.x12_angular.data(), neighbors.y12_angular.data(),
                neighbors.z12_angular.data(), moment->data());
              GPU_CHECK_KERNEL
              cached->moment_angular = std::move(moment);
            }
          }
        }
        if (cached->moment_angular) angular_moments = cached->moment_angular->data();
        if (cached->moment_angular_attempted && !cached->moments_reported &&
            QnepProfile::instance().is_enabled()) {
          cached->moments_reported = true;
          printf("qNEP moments: device %d batch %d radial=%s %.2f MiB angular=%s %.2f MiB\n",
            data.device_id, data.batch_index, radial_moments ? "yes" : "no",
            cached->moment_radial ? double(cached->moment_radial->size()) * sizeof(float) / 1048576.0 : 0.0,
            angular_moments ? "yes" : "no",
            cached->moment_angular ? double(cached->moment_angular->size()) * sizeof(float) / 1048576.0 : 0.0);
        }
        break;
      }
    }
  }
#endif
  size_t timer = QnepProfile::instance().begin("desc_radial");
  if (radial_moments) {
    descriptors_from_radial_moments<<<(data.N - 1) / 128 + 1, 128>>>(
      data.N, paramb, ann, data.type.data(), radial_moments, storage.descriptors.data());
    GPU_CHECK_KERNEL
  } else if (compiled_kernel_) {
    compiled_kernel_->common.launch_descriptor_radial(
      data.N,
      data.NN_radial_sum.data(),
      data.NN_radial.data(),
      neighbors.NL_radial.data(),
      data.type.data(),
      neighbors.x12_radial.data(),
      neighbors.y12_radial.data(),
      neighbors.z12_radial.data(),
      storage.active_parameters,
      storage.descriptors.data());
  } else {
    find_descriptors_radial<<<(data.N + 127) / 128, 128>>>(
      data.N,
      data.NN_radial_sum.data(),
      data.NN_radial.data(),
      neighbors.NL_radial.data(),
      paramb,
      ann,
      data.type.data(),
      neighbors.x12_radial.data(),
      neighbors.y12_radial.data(),
      neighbors.z12_radial.data(),
      storage.descriptors.data());
    GPU_CHECK_KERNEL
  }

  QnepProfile::instance().end(timer);
  timer = QnepProfile::instance().begin("desc_angular");
  if (angular_moments) {
    const int num_abc = (paramb.L_max + 1) * (paramb.L_max + 1) - 1;
    if (!angular_sums_ready) {
      angular_sums_from_moments<<<dim3((data.N - 1) / 128 + 1, num_abc), 128>>>(
        data.N, paramb, ann, data.type.data(), angular_moments, storage.sum_fxyz.data());
      GPU_CHECK_KERNEL
    }
#define QNEP_LAUNCH_DESC_SUMS(L) descriptors_from_angular_sums<L><<<(data.N - 1) / 128 + 1, 128>>>( \
      data.N, paramb, storage.sum_fxyz.data(), storage.descriptors.data())
    if (paramb.L_max == 2) { QNEP_LAUNCH_DESC_SUMS(2); }
    else if (paramb.L_max == 3) { QNEP_LAUNCH_DESC_SUMS(3); }
    else if (paramb.L_max == 4) { QNEP_LAUNCH_DESC_SUMS(4); }
    else { QNEP_LAUNCH_DESC_SUMS(0); }
#undef QNEP_LAUNCH_DESC_SUMS
    GPU_CHECK_KERNEL
  } else if (compiled_kernel_) {
    compiled_kernel_->common.launch_descriptor_angular(
      data.N,
      data.NN_angular_sum.data(),
      data.NN_angular.data(),
      neighbors.NL_angular.data(),
      data.type.data(),
      neighbors.x12_angular.data(),
      neighbors.y12_angular.data(),
      neighbors.z12_angular.data(),
      storage.active_parameters,
      storage.descriptors.data(),
      storage.sum_fxyz.data());
  } else {
    find_descriptors_angular<<<grid_size, block_size>>>(
      data.N,
      data.NN_angular_sum.data(),
      data.NN_angular.data(),
      neighbors.NL_angular.data(),
      paramb,
      ann,
      data.type.data(),
      neighbors.x12_angular.data(),
      neighbors.y12_angular.data(),
      neighbors.z12_angular.data(),
      storage.descriptors.data(),
      storage.sum_fxyz.data());
    GPU_CHECK_KERNEL
  }
  QnepProfile::instance().end(timer);
}

void NEP_Charge::evaluate_ann(
  const ANN& ann, Dataset& data,
  NEP_Charge_Data& storage, const float* q_scaler)
{
  auto& charge_dataset = charge_data.get(data);
  const int block_size = 128;
  const int grid_size = (data.N - 1) / block_size + 1;

  if (compiled_kernel_) {
    compiled_kernel_->launch_ann_charge(
      data.N,
      data.type.data(),
      storage.descriptors.data(),
      q_scaler,
      storage.active_parameters,
      data.energy.data(),
      storage.Fp.data(),
      charge_dataset.charge.data(),
      storage.charge_derivative.data());
  } else {
    apply_ann<<<grid_size, block_size>>>(
      data.N,
      paramb,
      ann,
      data.type.data(),
      storage.descriptors.data(),
      q_scaler,
      data.energy.data(),
      storage.Fp.data(),
      charge_dataset.charge.data(),
      storage.charge_derivative.data());
    GPU_CHECK_KERNEL
  }
}

void NEP_Charge::compute_bec(
  const ANN& ann, Dataset& data, const NEP_Neighbor& neighbors,
  NEP_Charge_Data& storage)
{
  auto& charge_dataset = charge_data.get(data);
  const int block_size = 32;
  const int grid_size = (data.N - 1) / block_size + 1;

  // get BEC (the diagonal part)
  initialize_nep_bec(data, charge_dataset);

  // get BEC (radial descriptor part)
  if (compiled_kernel_) {
    compiled_kernel_->bec.launch_bec_radial(
      data.N,
      data.NN_radial_sum.data(),
      data.NN_radial.data(),
      neighbors.NL_radial.data(),
      data.type.data(),
      neighbors.x12_radial.data(),
      neighbors.y12_radial.data(),
      neighbors.z12_radial.data(),
      storage.active_parameters,
      storage.charge_derivative.data(),
      charge_dataset.bec.data());
  } else {
    find_bec_radial<<<(data.N + 127) / 128, 128>>>(
      data.N,
      data.NN_radial_sum.data(),
      data.NN_radial.data(),
      neighbors.NL_radial.data(),
      paramb,
      ann,
      data.type.data(),
      neighbors.x12_radial.data(),
      neighbors.y12_radial.data(),
      neighbors.z12_radial.data(),
      storage.charge_derivative.data(),
      charge_dataset.bec.data());
    GPU_CHECK_KERNEL
  }

  // get BEC (angular descriptor part)
  if (compiled_kernel_) {
    compiled_kernel_->bec.launch_bec_angular(
      data.N,
      data.NN_angular_sum.data(),
      data.NN_angular.data(),
      neighbors.NL_angular.data(),
      data.type.data(),
      neighbors.x12_angular.data(),
      neighbors.y12_angular.data(),
      neighbors.z12_angular.data(),
      storage.active_parameters,
      storage.charge_derivative.data(),
      storage.sum_fxyz.data(),
      charge_dataset.bec.data());
  } else {
    find_bec_angular<<<grid_size, block_size>>>(
      data.N,
      data.NN_angular_sum.data(),
      data.NN_angular.data(),
      neighbors.NL_angular.data(),
      paramb,
      ann,
      data.type.data(),
      neighbors.x12_angular.data(),
      neighbors.y12_angular.data(),
      neighbors.z12_angular.data(),
      storage.charge_derivative.data(),
      storage.sum_fxyz.data(),
      charge_dataset.bec.data());
    GPU_CHECK_KERNEL
  }

  // scale q to q * sqrt(epsilon_inf)
  scale_nep_bec(data, charge_dataset, ann.sqrt_epsilon_inf);
}

void NEP_Charge::compute_charge_long_range(
  Dataset& data, NEP_Charge_Data& storage)
{
  auto& charge_dataset = charge_data.get(data);
  size_t timer = QnepProfile::instance().begin("ewald_sf");
  find_charge_reciprocal_totals<<<(data.Nc + 127) / 128, 128>>>(
    data.Nc, charge_para.alpha_factor, data.pbc.data(), storage.active_kpoint_offset,
    storage.active_kx, storage.active_ky, storage.active_kz, storage.active_G,
    storage.S_real.data(), storage.S_imag.data(), storage.reciprocal_energy.data(),
    storage.reciprocal_virial.data());
  GPU_CHECK_KERNEL
  QnepProfile::instance().end(timer);
  timer = QnepProfile::instance().begin("ewald_lr");
  const int atom_tiles = (data.max_Na - 1) / 128 + 1;
  const dim3 grid(data.Nc, atom_tiles < 65535 ? atom_tiles : 65535);
  find_force_charge_long_range<<<grid, 128>>>(
    data.N,
    charge_para.alpha,
    charge_para.two_alpha_over_sqrt_pi,
    data.Na.data(),
    data.Na_sum.data(),
    data.pbc.data(),
    charge_dataset.charge_shifted.data(),
    data.r.data(),
    data.r.data() + data.N,
    data.r.data() + data.N * 2,
    storage.active_kpoint_offset,
    storage.active_kx,
    storage.active_ky,
    storage.active_kz,
    storage.active_G,
    storage.S_real.data(),
    storage.S_imag.data(),
    storage.reciprocal_energy.data(),
    storage.reciprocal_virial.data(),
    storage.D_real.data(),
    data.force.data(),
    data.force.data() + data.N,
    data.force.data() + data.N * 2,
    data.virial.data(),
    data.energy.data());
  GPU_CHECK_KERNEL
  QnepProfile::instance().end(timer);
}

void NEP_Charge::prepare_radial_symmetry(Dataset& data, const NEP_Neighbor& neighbors)
{
  for (auto& entry : neighbor_cache[data.device_id]) {
    if (entry->dataset != &data || entry->neighbor.get() != &neighbors) continue;
#ifndef USE_HIP
    if (!legacy_all && !entry->radial_symmetry_attempted) {
      QnepProfileScope build("cache_build");
      entry->radial_symmetry_attempted = true;
      const size_t count = size_t(data.N) + size_t(data.Nc);
      if (data.total_NN_radial > 0 && count <= size_t(-1) / sizeof(int) &&
          cache_fits(count * sizeof(int), data.device_id)) {
        std::unique_ptr<GPU_Vector<int>> atoms(new GPU_Vector<int>),
          structures(new GPU_Vector<int>);
        if (atoms->try_allocate(data.N) &&
            structures->try_allocate(data.Nc)) {
          init_radial_symmetry<<<(data.Nc + 127) / 128, 128>>>(data.Nc, structures->data());
          GPU_CHECK_KERNEL
          find_reverse_radial<<<(data.N + 127) / 128, 128>>>(data.N, data.Nc, data.Na_sum.data(),
            data.NN_radial_sum.data(), data.NN_radial.data(), neighbors.NL_radial.data(),
            neighbors.x12_radial.data(), neighbors.y12_radial.data(), neighbors.z12_radial.data(),
            structures->data());
          GPU_CHECK_KERNEL
          radial_symmetry_atoms<<<(data.N + 127) / 128, 128>>>(data.N, data.Nc, data.Na_sum.data(),
            structures->data(), atoms->data());
          GPU_CHECK_KERNEL
          entry->radial_symmetric_atom = std::move(atoms);
          entry->radial_symmetric_structure = std::move(structures);
        }
      }
    }
#endif
    break;
  }
}

void NEP_Charge::compute_charge_real_space(
  Dataset& data, const NEP_Neighbor& neighbors,
  NEP_Charge_Data& storage)
{
  auto& charge_dataset = charge_data.get(data);
  const int block_size = 128;
  const int grid_size = (data.N - 1) / block_size + 1;

  const float* erfc_r = nullptr;
  const float* f2_coeff = nullptr;
  const int* radial_symmetric_atom = nullptr;
  const int* radial_symmetric_structure = nullptr;
  for (auto& entry : neighbor_cache[data.device_id]) {
    if (entry->dataset != &data || entry->neighbor.get() != &neighbors) continue;
    if (!entry->coefficients_attempted && data.total_NN_radial > 0) {
      QnepProfileScope build("cache_build");
      entry->coefficients_attempted = true;
      const size_t needed = static_cast<size_t>(data.total_NN_radial) * 2 * sizeof(float);
      if (cache_fits(needed, data.device_id)) {
        std::unique_ptr<GPU_Vector<float>> e(new GPU_Vector<float>), f(new GPU_Vector<float>);
        if (e->try_allocate(data.total_NN_radial) && f->try_allocate(data.total_NN_radial)) {
          prepare_real_coefficients<<<(data.total_NN_radial + 127) / 128, 128>>>(
            data.total_NN_radial, charge_para.alpha, charge_para.two_alpha_over_sqrt_pi,
            neighbors.x12_radial.data(), neighbors.y12_radial.data(), neighbors.z12_radial.data(),
            e->data(), f->data());
          GPU_CHECK_KERNEL
          entry->erfc_r = std::move(e);
          entry->f2_coeff = std::move(f);
        }
      }
    }
    if (entry->erfc_r) {
      erfc_r = entry->erfc_r->data();
      f2_coeff = entry->f2_coeff->data();
    }
    break;
  }

  prepare_radial_symmetry(data, neighbors);
  for (const auto& entry : neighbor_cache[data.device_id]) {
    if (entry->dataset == &data && entry->neighbor.get() == &neighbors && entry->radial_symmetric_atom) {
      radial_symmetric_atom = entry->radial_symmetric_atom->data();
      radial_symmetric_structure = entry->radial_symmetric_structure->data();
      break;
    }
  }

  auto& reported = reported_real_path[data.device_id];
  if (QnepProfile::instance().is_active() &&
      std::find(reported.begin(), reported.end(), &data) == reported.end()) {
    reported.push_back(&data);
    std::vector<int> nn(data.N);
    std::vector<int> symmetric(data.Nc, 0);
    std::vector<unsigned char> single(data.N);
    data.NN_radial.copy_to_host(nn.data(), data.N);
    if (radial_symmetric_structure)
      CHECK(gpuMemcpy(symmetric.data(), radial_symmetric_structure, size_t(data.Nc) * sizeof(int), gpuMemcpyDeviceToHost));
    for (int i = 0; i < data.Nc; ++i) {
      const auto& structure = data.structures[i];
      const bool safe = !structure.pbc || (structure.num_cell[0] == 1 &&
        structure.num_cell[1] == 1 && structure.num_cell[2] == 1);
      std::fill(single.begin() + data.Na_sum_cpu[i],
        single.begin() + data.Na_sum_cpu[i] + data.Na_cpu[i], safe);
    }
    bool cooperative = false;
#ifndef USE_HIP
    cooperative = !legacy_all;
#endif
    size_t atomic_edges = 0;
    int max_nn = 0, single_structures = 0;
    for (int i = 0; i < data.N; ++i) {
      const int structure = int(std::upper_bound(data.Na_sum_cpu.begin(), data.Na_sum_cpu.end(), i) - data.Na_sum_cpu.begin()) - 1;
      if (cooperative ? (radial_symmetric_structure ? !symmetric[structure] : true) : !data.single_cell_neighbors)
        atomic_edges += static_cast<size_t>(nn[i]);
      max_nn = std::max(max_nn, nn[i]);
    }
    for (int i = 0; i < data.Nc; ++i)
      if (single[data.Na_sum_cpu[i]]) ++single_structures;
    const int symmetric_structures = int(std::count(symmetric.begin(), symmetric.end(), 1));
    printf("qNEP real path: device %d batch %d variant=%s coefficient_cache=%s %.2f MiB, "
      "single=%d multi=%d symmetric_structures=%d asymmetric_structures=%d symmetry_cache=%s edges=%d mean=%.2f max=%d atomic_edge_fraction=%.6f\n",
      data.device_id, data.batch_index, cooperative ? "cooperative" : "legacy", erfc_r ? "yes" : "no",
      erfc_r ? double(data.total_NN_radial) * 2 * sizeof(float) / 1048576.0 : 0.0,
      single_structures, data.Nc - single_structures, symmetric_structures,
      radial_symmetric_structure ? data.Nc - symmetric_structures : 0, radial_symmetric_structure ? "yes" : "no", data.total_NN_radial,
      data.N ? double(data.total_NN_radial) / data.N : 0.0, max_nn,
      data.total_NN_radial ? double(atomic_edges) / data.total_NN_radial : 0.0);
  }

  QnepProfileScope profile("ewald_real");
#ifndef USE_HIP
  if (!legacy_all) {
    find_force_charge_real_space_cooperative<<<(data.N - 1) / 4 + 1, 128>>>(
      data.N, radial_symmetric_atom,
      charge_para.alpha, charge_para.two_alpha_over_sqrt_pi,
      data.NN_radial_sum.data(), data.NN_radial.data(), neighbors.NL_radial.data(),
      charge_dataset.charge_shifted.data(), neighbors.x12_radial.data(), neighbors.y12_radial.data(),
      neighbors.z12_radial.data(), erfc_r, f2_coeff, data.force.data(), data.force.data() + data.N,
      data.force.data() + data.N * 2, data.virial.data(), data.energy.data(), storage.D_real.data());
    GPU_CHECK_KERNEL
    return;
  }
#endif
  find_force_charge_real_space<<<grid_size, block_size>>>(
    data.N,
    data.single_cell_neighbors,
    charge_para.alpha,
    charge_para.two_alpha_over_sqrt_pi,
    data.NN_radial_sum.data(),
    data.NN_radial.data(),
    neighbors.NL_radial.data(),
    charge_dataset.charge_shifted.data(),
    neighbors.x12_radial.data(),
    neighbors.y12_radial.data(),
    neighbors.z12_radial.data(),
    erfc_r,
    f2_coeff,
    data.force.data(),
    data.force.data() + data.N,
    data.force.data() + data.N * 2,
    data.virial.data(),
    data.energy.data(),
    storage.D_real.data());
  GPU_CHECK_KERNEL
}

void NEP_Charge::compute_forces(
  const ANN& ann, Dataset& data, const NEP_Neighbor& neighbors,
  NEP_Charge_Data& storage, bool skip_radial)
{
  const char* radial_gather_setting = std::getenv("GPUMD_QNEP_RADIAL_GATHER");
  if (!radial_gather_setting || std::strcmp(radial_gather_setting, "0") != 0)
    prepare_radial_symmetry(data, neighbors);
  const int block_size = 32;
  const int grid_size = (data.N - 1) / block_size + 1;
  const float* radial_W = nullptr;
  const float* radial_fnp = nullptr;
  float* angular_H = nullptr;
  bool force_decided = false;
  const char* angular_setting = std::getenv("GPUMD_QNEP_ANGULAR_FORCE");
  const bool angular_legacy = angular_setting && std::strcmp(angular_setting, "legacy") == 0;
  const bool angular_warp_requested = !angular_setting || std::strcmp(angular_setting, "h") != 0;
#ifndef USE_CJ
  if (cache_training_data && !legacy_all && !legacy_sr && data.batch_index >= 0 &&
      neighbor_cache[data.device_id].size() + uncached_neighbors[data.device_id].size() >=
        training->train_set.size()) {
    bool moments_ready = true;
    for (const auto& cached : neighbor_cache[data.device_id])
      moments_ready = moments_ready && cached->moment_angular_attempted;
    if (moments_ready) {
      force_decided = true;
      if (!storage.max_training_atoms)
        for (const auto& batch : training->train_set)
          storage.max_training_atoms = std::max(storage.max_training_atoms, size_t(batch[data.device_id].N));
      const size_t capacity_atoms = storage.max_training_atoms;
      const size_t angular_width = size_t(paramb.n_max_angular + 1) *
        size_t((paramb.L_max + 1) * (paramb.L_max + 1) - 1);
      if (!angular_legacy && angular_width && capacity_atoms <= size_t(-1) / angular_width) {
        const size_t needed = size_t(data.N) * angular_width;
        for (size_t count : {storage.sum_fxyz.size(), size_t(data.N) * angular_width}) {
          if (storage.angular_H && storage.angular_H->size() >= needed) break;
          if (storage.angular_H_failed_size && count >= storage.angular_H_failed_size) continue;
          if (count <= size_t(-1) / sizeof(float) && cache_fits(count * sizeof(float), data.device_id)) {
            std::unique_ptr<GPU_Vector<float>> buffer(new GPU_Vector<float>);
            if (buffer->try_allocate(count)) {
              storage.angular_H = std::move(buffer);
              storage.scratch_device = data.device_id;
              break;
            }
          }
          storage.angular_H_failed_size = count;
        }
        if (storage.angular_H && storage.angular_H->size() >= needed)
          angular_H = storage.angular_H->data();
      }
      const size_t width = size_t(paramb.num_types) * size_t(paramb.basis_size_radial + 1);
      if (width && capacity_atoms <= size_t(-1) / width) {
        const size_t needed = size_t(data.N) * width;
        for (size_t atoms : {capacity_atoms, size_t(data.N)}) {
          const size_t count = atoms * width;
          if (storage.radial_W && storage.radial_W->size() >= needed) break;
          if (storage.radial_W_failed_size && count >= storage.radial_W_failed_size) continue;
          if (count <= size_t(-1) / sizeof(float) && cache_fits(count * sizeof(float), data.device_id)) {
            std::unique_ptr<GPU_Vector<float>> buffer(new GPU_Vector<float>);
            if (buffer->try_allocate(count)) {
              storage.radial_W = std::move(buffer);
              storage.scratch_device = data.device_id;
              break;
            }
          }
          storage.radial_W_failed_size = count;
        }
        if (storage.radial_W && storage.radial_W->size() >= needed) {
          radial_W = storage.radial_W->data();
          for (auto& cached : neighbor_cache[data.device_id]) {
            if (cached->dataset != &data || cached->neighbor.get() != &neighbors) continue;
            const char* fnp_setting = std::getenv("GPUMD_QNEP_RADIAL_FNP_CACHE");
            if ((!fnp_setting || std::strcmp(fnp_setting, "0") != 0) && !cached->radial_fnp_attempted) {
              QnepProfileScope build("cache_build");
              cached->radial_fnp_attempted = true;
              const size_t edges = size_t(data.total_NN_radial);
              const size_t basis = size_t(paramb.basis_size_radial + 1);
              if (edges && basis && edges <= size_t(-1) / basis &&
                  edges * basis <= size_t(-1) / sizeof(float) &&
                  cache_fits(edges * basis * sizeof(float), data.device_id)) {
                std::unique_ptr<GPU_Vector<float>> buffer(new GPU_Vector<float>);
                if (buffer->try_allocate(edges * basis)) {
                  prepare_radial_fnp<<<(data.total_NN_radial - 1) / 128 + 1, 128>>>(
                    data.total_NN_radial, paramb, neighbors.x12_radial.data(),
                    neighbors.y12_radial.data(), neighbors.z12_radial.data(), buffer->data());
                  GPU_CHECK_KERNEL
                  cached->radial_fnp_over_d = std::move(buffer);
                }
              }
              if (QnepProfile::instance().is_enabled())
                printf("qNEP radial edge cache: device %d batch %d used=%s %.2f MiB\n",
                  data.device_id, data.batch_index, cached->radial_fnp_over_d ? "yes" : "no",
                  cached->radial_fnp_over_d ? double(cached->radial_fnp_over_d->size()) * sizeof(float) / 1048576.0 : 0.0);
            }
            if (cached->radial_fnp_over_d) radial_fnp = cached->radial_fnp_over_d->data();
            break;
          }
        }
      }
    }
  }
#endif
  storage.radial_W_used = radial_W != nullptr;
  storage.angular_H_used = angular_H != nullptr;
  bool radial_warp = false;
#ifndef USE_HIP
  radial_warp = qnep_use_radial_warp(data.N, data.total_NN_radial, paramb.num_types,
    paramb.basis_size_radial, radial_W && radial_fnp);
#endif
  bool angular_warp = false;
  const size_t angular_per_atom = size_t(paramb.n_max_angular + 1) *
    ((paramb.L_max + 1) * (paramb.L_max + 1) - 1) * sizeof(float);
#ifndef USE_HIP
  angular_warp = angular_H && angular_warp_requested && paramb.L_max >= 2 &&
    paramb.L_max <= 4 && paramb.n_max_angular <= 8 && 4 * angular_per_atom <= 48 * 1024;
#endif
  const float* angular_edges = nullptr;
#if !defined(USE_HIP) && !defined(USE_CJ)
  const char* edge_setting = std::getenv("GPUMD_QNEP_ANGULAR_EDGE_CACHE");
  if (angular_warp && (edge_setting && std::strcmp(edge_setting, "1") == 0)) {
    for (auto& cached : neighbor_cache[data.device_id]) {
      if (cached->dataset != &data || cached->neighbor.get() != &neighbors) continue;
      if (!cached->angular_edges_attempted) {
        QnepProfileScope build("cache_build");
        cached->angular_edges_attempted = true;
        const size_t edges = size_t(data.total_NN_angular);
        const size_t width = size_t(2 * (paramb.basis_size_angular + 1) + 1);
        if (edges && edges <= size_t(-1) / width && edges * width <= size_t(-1) / sizeof(float) &&
            cache_fits(edges * width * sizeof(float), data.device_id)) {
          std::unique_ptr<GPU_Vector<float>> buffer(new GPU_Vector<float>);
          if (buffer->try_allocate(edges * width)) {
            prepare_angular_edges<<<(data.total_NN_angular - 1) / 128 + 1, 128>>>(
              data.total_NN_angular, paramb, neighbors.x12_angular.data(), neighbors.y12_angular.data(),
              neighbors.z12_angular.data(), buffer->data());
            GPU_CHECK_KERNEL
            cached->angular_edges = std::move(buffer);
          }
        }
        if (QnepProfile::instance().is_enabled())
          printf("qNEP angular edge cache: device %d batch %d angular_edge_cache=%s %.2f MiB\n",
            data.device_id, data.batch_index, cached->angular_edges ? "yes" : "no",
            cached->angular_edges ? double(cached->angular_edges->size()) * sizeof(float) / 1048576.0 : 0.0);
      }
      if (cached->angular_edges) angular_edges = cached->angular_edges->data();
      break;
    }
  }
#endif
  storage.angular_warp_used = angular_warp;
  storage.angular_edges_used = angular_edges != nullptr;
  const int* radial_symmetric = nullptr;
#ifndef USE_HIP
  const char* gather_setting = std::getenv("GPUMD_QNEP_RADIAL_GATHER");
  if (radial_warp && (!gather_setting || std::strcmp(gather_setting, "0") != 0))
    for (const auto& entry : neighbor_cache[data.device_id])
      if (entry->dataset == &data && entry->neighbor.get() == &neighbors && entry->radial_symmetric_atom) {
        radial_symmetric = entry->radial_symmetric_atom->data();
        break;
      }
#endif
  storage.radial_gather_used = radial_symmetric != nullptr;
  const size_t angular_shared = angular_H && paramb.L_max >= 2 && paramb.L_max <= 4 ?
    angular_per_atom * (angular_warp ? 4 : (angular_per_atom * 64 <= 48 * 1024 ? 64 : 32)) : 0;
  auto& reported_force = reported_force_path[data.device_id];
  if (force_decided && QnepProfile::instance().is_active() &&
      std::find(reported_force.begin(), reported_force.end(), &data) == reported_force.end()) {
    reported_force.push_back(&data);
    printf("qNEP force path: device %d batch %d radial_W=%s %.2f MiB radial_fnp=%s radial_warp=%s radial_gather=%s angular_H=%s %.2f MiB angular_mode=%s shared_bytes=%zu angular_edge_cache=%s\n",
      data.device_id, data.batch_index, radial_W ? "yes" : "no",
      radial_W ? double(storage.radial_W->size()) * sizeof(float) / 1048576.0 : 0.0,
      radial_fnp ? "yes" : "no", radial_warp ? "yes" : "no", radial_symmetric ? "yes" : "no", angular_H ? "yes" : "no",
      angular_H ? double(storage.angular_H->size()) * sizeof(float) / 1048576.0 : 0.0,
      angular_H ? (angular_warp ? "warp" : "h") : "legacy", angular_shared, angular_edges ? "yes" : "no");
  }
  size_t timer;
  if (!skip_radial) {
  timer = QnepProfile::instance().begin("force_radial");
  if (radial_W) {
    prepare_radial_W<<<(data.N - 1) / 128 + 1, 128>>>(data.N, paramb, ann,
      data.type.data(), storage.Fp.data(), storage.charge_derivative.data(),
      storage.D_real.data(), storage.radial_W->data());
    GPU_CHECK_KERNEL
  }
  #ifndef USE_HIP
  const size_t radial_shared = size_t(4) * paramb.num_types * (paramb.basis_size_radial + 1) * sizeof(float);
  if (radial_warp) {
    find_force_radial_cached_warp<<<(data.N - 1) / 4 + 1, 128, radial_shared>>>(
      data.N, data.NN_radial_sum.data(), data.NN_radial.data(), neighbors.NL_radial.data(),
      paramb, data.type.data(), neighbors.x12_radial.data(), neighbors.y12_radial.data(),
      neighbors.z12_radial.data(), radial_W, radial_fnp, data.total_NN_radial, radial_symmetric,
      data.force.data(), data.force.data() + data.N, data.force.data() + 2 * data.N, data.virial.data());
    GPU_CHECK_KERNEL
  } else
  #endif
  if (compiled_kernel_ && !radial_W) {
    compiled_kernel_->launch_force_charge_radial(
      data.N,
      data.NN_radial_sum.data(),
      data.NN_radial.data(),
      neighbors.NL_radial.data(),
      data.type.data(),
      neighbors.x12_radial.data(),
      neighbors.y12_radial.data(),
      neighbors.z12_radial.data(),
      storage.active_parameters,
      storage.Fp.data(),
      storage.charge_derivative.data(),
      storage.D_real.data(),
      data.force.data(),
      data.force.data() + data.N,
      data.force.data() + data.N * 2,
      data.virial.data());
  } else {
    find_force_radial<<<(data.N + 127) / 128, 128>>>(
      data.N,
      data.NN_radial_sum.data(),
      data.NN_radial.data(),
      neighbors.NL_radial.data(),
      paramb,
      ann,
      data.type.data(),
      neighbors.x12_radial.data(),
      neighbors.y12_radial.data(),
      neighbors.z12_radial.data(),
      storage.Fp.data(),
      storage.charge_derivative.data(),
      storage.D_real.data(),
      radial_W,
      radial_fnp,
      data.total_NN_radial,
      data.force.data(),
      data.force.data() + data.N,
      data.force.data() + data.N * 2,
      data.virial.data());
    GPU_CHECK_KERNEL
  }

  QnepProfile::instance().end(timer);
  }
  timer = QnepProfile::instance().begin("force_angular");
  if (angular_H) {
#if !defined(USE_HIP) && !defined(USE_CJ)
    const size_t tile_bytes = size_t(32) * angular_per_atom;
    if (paramb.L_max >= 2 && paramb.L_max <= 4 && tile_bytes <= 48 * 1024) {
#define QNEP_LAUNCH_PREPARE_COALESCED(L) prepare_angular_H_coalesced<L><<<(data.N - 1) / 32 + 1, 128, tile_bytes>>>( \
      data.N, paramb, storage.Fp.data(), storage.charge_derivative.data(), storage.D_real.data(), \
      storage.sum_fxyz.data(), angular_H)
      if (paramb.L_max == 2) { QNEP_LAUNCH_PREPARE_COALESCED(2); }
      else if (paramb.L_max == 3) { QNEP_LAUNCH_PREPARE_COALESCED(3); }
      else { QNEP_LAUNCH_PREPARE_COALESCED(4); }
#undef QNEP_LAUNCH_PREPARE_COALESCED
    } else
#endif
    {
#define QNEP_LAUNCH_PREPARE_H(L) prepare_angular_H<L><<<(data.N - 1) / 128 + 1, 128>>>(data.N, paramb, \
      storage.Fp.data(), storage.charge_derivative.data(), storage.D_real.data(), \
      storage.sum_fxyz.data(), angular_H)
    if (paramb.L_max == 2) { QNEP_LAUNCH_PREPARE_H(2); }
    else if (paramb.L_max == 3) { QNEP_LAUNCH_PREPARE_H(3); }
    else if (paramb.L_max == 4) { QNEP_LAUNCH_PREPARE_H(4); }
    else { QNEP_LAUNCH_PREPARE_H(0); }
#undef QNEP_LAUNCH_PREPARE_H
    }
    GPU_CHECK_KERNEL
  }
  if (compiled_kernel_ && !angular_H) {
    compiled_kernel_->launch_force_charge_angular(
      data.N,
      data.NN_angular_sum.data(),
      data.NN_angular.data(),
      neighbors.NL_angular.data(),
      data.type.data(),
      neighbors.x12_angular.data(),
      neighbors.y12_angular.data(),
      neighbors.z12_angular.data(),
      storage.active_parameters,
      storage.Fp.data(),
      storage.charge_derivative.data(),
      storage.D_real.data(),
      storage.sum_fxyz.data(),
      data.force.data(),
      data.force.data() + data.N,
      data.force.data() + data.N * 2,
      data.virial.data());
  }
#ifndef USE_HIP
  else if (angular_warp) {
#define QNEP_LAUNCH_ANGULAR_WARP_IMPL(L, C) find_force_angular_H_warp<L, C><<<(data.N - 1) / 4 + 1, 128, angular_shared>>>( \
      data.N, data.NN_angular_sum.data(), data.NN_angular.data(), neighbors.NL_angular.data(), \
      paramb, ann, data.type.data(), neighbors.x12_angular.data(), neighbors.y12_angular.data(), \
      neighbors.z12_angular.data(), angular_H, angular_edges, data.total_NN_angular, data.force.data(), data.force.data() + data.N, \
      data.force.data() + data.N * 2, data.virial.data())
#define QNEP_LAUNCH_ANGULAR_WARP(L) if (angular_edges) { QNEP_LAUNCH_ANGULAR_WARP_IMPL(L, true); } else { QNEP_LAUNCH_ANGULAR_WARP_IMPL(L, false); }
    if (paramb.L_max == 2) { QNEP_LAUNCH_ANGULAR_WARP(2); }
    else if (paramb.L_max == 3) { QNEP_LAUNCH_ANGULAR_WARP(3); }
    else { QNEP_LAUNCH_ANGULAR_WARP(4); }
#undef QNEP_LAUNCH_ANGULAR_WARP
#undef QNEP_LAUNCH_ANGULAR_WARP_IMPL
    GPU_CHECK_KERNEL
  }
#endif
  else if (angular_H) {
    if (paramb.L_max >= 2 && paramb.L_max <= 4) {
      const int count = (paramb.L_max + 1) * (paramb.L_max + 1) - 1;
      const size_t per_thread = size_t(count) * (paramb.n_max_angular + 1) * sizeof(float);
      const int threads = per_thread * 64 <= 48 * 1024 ? 64 : 32;
      const size_t shared_bytes = per_thread * threads;
#define QNEP_LAUNCH_ANGULAR_H(L) \
      find_force_angular_H<L><<<(data.N - 1) / threads + 1, threads, shared_bytes>>>( \
        data.N, data.NN_angular_sum.data(), data.NN_angular.data(), neighbors.NL_angular.data(), \
        paramb, ann, data.type.data(), neighbors.x12_angular.data(), neighbors.y12_angular.data(), \
        neighbors.z12_angular.data(), angular_H, data.force.data(), data.force.data() + data.N, \
        data.force.data() + data.N * 2, data.virial.data())
      if (paramb.L_max == 2) { QNEP_LAUNCH_ANGULAR_H(2); }
      else if (paramb.L_max == 3) { QNEP_LAUNCH_ANGULAR_H(3); }
      else { QNEP_LAUNCH_ANGULAR_H(4); }
#undef QNEP_LAUNCH_ANGULAR_H
    } else find_force_angular<true><<<grid_size, block_size>>>(
      data.N, data.NN_angular_sum.data(), data.NN_angular.data(), neighbors.NL_angular.data(),
      paramb, ann, data.type.data(), neighbors.x12_angular.data(), neighbors.y12_angular.data(),
      neighbors.z12_angular.data(), storage.Fp.data(), storage.charge_derivative.data(),
      storage.D_real.data(), storage.sum_fxyz.data(), angular_H, data.force.data(),
      data.force.data() + data.N, data.force.data() + data.N * 2, data.virial.data());
    GPU_CHECK_KERNEL
  } else {
    find_force_angular<false><<<grid_size, block_size>>>(
      data.N,
      data.NN_angular_sum.data(),
      data.NN_angular.data(),
      neighbors.NL_angular.data(),
      paramb,
      ann,
      data.type.data(),
      neighbors.x12_angular.data(),
      neighbors.y12_angular.data(),
      neighbors.z12_angular.data(),
      storage.Fp.data(),
      storage.charge_derivative.data(),
      storage.D_real.data(),
      storage.sum_fxyz.data(),
      nullptr,
      data.force.data(),
      data.force.data() + data.N,
      data.force.data() + data.N * 2,
      data.virial.data());
    GPU_CHECK_KERNEL
  }
  QnepProfile::instance().end(timer);
}

size_t NEP_Charge::fallback_neighbor_bytes(int device_id) const
{
  size_t max_radial = 0, max_angular = 0;
  for (const auto& batch : training->train_set) {
    max_radial = std::max(max_radial, static_cast<size_t>(batch[device_id].total_NN_radial));
    max_angular = std::max(max_angular, static_cast<size_t>(batch[device_id].total_NN_angular));
  }
  if (training->has_test_set) {
    max_radial = std::max(max_radial, static_cast<size_t>(training->test_set[device_id].total_NN_radial));
    max_angular = std::max(max_angular, static_cast<size_t>(training->test_set[device_id].total_NN_angular));
  }
  return neighbor[device_id].additional_bytes(*model_parameters, max_radial, max_angular);
}

void NEP_Charge::evict_optional(int device_id)
{
  auto& data = nep_data[device_id];
  if (device_id == 0 && !candidate_slots_active) {
    candidate_slots.clear();
    batch_S_real.reset(); batch_S_imag.reset(); batch_reciprocal_energy.reset(); batch_reciprocal_virial.reset();
    batch_k_capacity = batch_nc_capacity = batch_failed_k = batch_failed_nc = 0;
    batch_lr_width = batch_failed_width = 0;
    candidate_attempted_width = 0;
    candidate_attempted_W_size = 0;
  }
  for (auto& cached : data.kpoint_cache) {
    if (cached.dataset == data.kpoint_dataset) continue;
    cached.gpu_offsets.reset(); cached.gpu_kx.reset(); cached.gpu_ky.reset();
    cached.gpu_kz.reset(); cached.gpu_G.reset();
  }
  nep_data[device_id].radial_W.reset();
  nep_data[device_id].angular_H.reset();
  nep_data[device_id].radial_W_failed_size = 0;
  nep_data[device_id].angular_H_failed_size = 0;
  neighbor_cache[device_id].clear();
}

bool NEP_Charge::cache_fits(size_t needed, int device_id) const
{
  const size_t scratch = fallback_neighbor_bytes(device_id);
  size_t free_bytes = 0, total_bytes = 0;
  if (gpuMemGetInfo(&free_bytes, &total_bytes) != gpuSuccess) return false;
  const size_t reserve = std::max(size_t(4) * 1024 * 1024 * 1024, total_bytes / 4);
  return free_bytes > reserve && free_bytes - reserve > scratch &&
    free_bytes - reserve - scratch >= needed;
}

NEP_Neighbor& NEP_Charge::select_neighbor(NEP_Charge_Parameters& para, Dataset& data, int device_id)
{
  NEP_Neighbor* selected_neighbor = &neighbor[device_id];
  if (cache_training_data && data.batch_index >= 0) {
    for (auto& entry : neighbor_cache[device_id]) {
      if (entry->dataset == &data) return *entry->neighbor;
    }
    bool attempted = false;
    for (const Dataset* rejected : uncached_neighbors[device_id]) {
      if (rejected == &data) attempted = true;
    }
    if (!attempted) {
      const size_t needed = (static_cast<size_t>(data.total_NN_radial) + data.total_NN_angular) *
        (sizeof(int) + 3 * sizeof(float)) +
        (para.rc_radial.size() + para.rc_angular.size()) * sizeof(float);
      if (cache_fits(needed, device_id)) {
        std::unique_ptr<NeighborCacheEntry> entry(new NeighborCacheEntry);
        entry->device = device_id;
        entry->dataset = &data;
        entry->neighbor.reset(new NEP_Neighbor);
        if (entry->neighbor->try_allocate(para, data)) {
          selected_neighbor = entry->neighbor.get();
          neighbor_cache[device_id].push_back(std::move(entry));
        }
      }
      if (selected_neighbor == &neighbor[device_id]) uncached_neighbors[device_id].push_back(&data);
    }
  }
  if (selected_neighbor == &neighbor[device_id] &&
      (!neighbor_cache[device_id].empty() || nep_data[device_id].radial_W || nep_data[device_id].angular_H)) {
    const size_t needed = selected_neighbor->additional_bytes(
      para, static_cast<size_t>(data.total_NN_radial), static_cast<size_t>(data.total_NN_angular));
    if (needed) {
      size_t free_bytes = 0, total_bytes = 0;
      CHECK(gpuMemGetInfo(&free_bytes, &total_bytes));
      if (needed > free_bytes) evict_optional(device_id);
    }
  }
  return *selected_neighbor;
}

void NEP_Charge::apply_zbl(Dataset& data, const NEP_Neighbor& neighbors)
{
  for (auto& entry : neighbor_cache[data.device_id]) {
    if (entry->dataset != &data || entry->neighbor.get() != &neighbors) continue;
    if (!entry->zbl_attempted) {
      entry->zbl_attempted = true;
      const size_t n = data.N;
      const size_t needed = n * (9 * sizeof(float) + sizeof(double));
      if (cache_fits(needed, data.device_id)) {
        std::unique_ptr<GPU_Vector<float>> f(new GPU_Vector<float>), v(new GPU_Vector<float>);
        std::unique_ptr<GPU_Vector<double>> e(new GPU_Vector<double>);
        if (f->try_allocate(n * 3) && v->try_allocate(n * 6) && e->try_allocate(n)) {
          CHECK(gpuMemset(f->data(), 0, n * 3 * sizeof(float)));
          CHECK(gpuMemset(v->data(), 0, n * 6 * sizeof(float)));
          CHECK(gpuMemset(e->data(), 0, n * sizeof(double)));
          calculate_nep_zbl(zbl, data, neighbors, f->data(), v->data(), e->data());
          entry->zbl_force = std::move(f);
          entry->zbl_virial = std::move(v);
          entry->zbl_energy = std::move(e);
        }
      }
    }
    if (entry->zbl_force) {
      add_cached_nep_zbl(data, entry->zbl_force->data(), entry->zbl_virial->data(), entry->zbl_energy->data());
      return;
    }
    break;
  }
  add_nep_zbl(zbl, data, neighbors);
}

void NEP_Charge::compute_candidate_front(const ANN& ann, Dataset& data,
  NEP_Charge_Dataset& charge_dataset, const NEP_Neighbor& neighbors,
  NEP_Charge_Data& storage, const float* scaler, bool has_bec, bool include_long_range)
{
  zero_nep_long_range_outputs(data);

  { QnepProfileScope profile("ann");
    evaluate_ann(ann, data, storage, scaler); }

  // enforce total charge is the target
  { QnepProfileScope profile("charge_shift"); enforce_nep_total_charge(data, charge_dataset); }

  if (has_bec) {
    QnepProfileScope profile("bec");
    compute_bec(ann, data, neighbors, storage);
  }

  if (!include_long_range) return;
  // Long range: reciprocal-space Ewald for PPP and direct erf summation for FFF.
  { QnepProfileScope profile("ewald_sf"); compute_nep_structure_factor(
    data, charge_dataset.charge_shifted.data(), storage.active_kpoint_offset,
    storage.active_kx, storage.active_ky, storage.active_kz,
    storage.S_real.data(), storage.S_imag.data()); }

  compute_charge_long_range(data, storage);

}

void NEP_Charge::find_force(
  NEP_Charge_Parameters& para,
  const float* parameters,
  std::vector<Dataset>& dataset,
  bool calculate_q_scaler,
  int device_in_this_iter, bool device_parameters)
{
  for (int device_id = 0; device_id < device_in_this_iter; ++device_id) {
    CHECK(gpuSetDevice(device_id));
    auto& storage = nep_data[device_id];
    auto& ann = annmb[device_id];
    if (device_parameters) {
      storage.active_parameters = parameters + device_id * para.number_of_variables;
    } else {
      storage.parameters.copy_from_host(
        parameters + device_id * para.number_of_variables);
      storage.active_parameters = storage.parameters.data();
    }
    bind_parameters(storage.active_parameters, ann);
  }

  for (int device_id = 0; device_id < device_in_this_iter; ++device_id) {
    CHECK(gpuSetDevice(device_id));
    auto& data = dataset[device_id];
    auto& charge_dataset = charge_data.get(data);
    if (!calculate_q_scaler) {
      QnepProfileScope profile("kpoints");
      prepare_kpoints(data, device_id);
    }
    const size_t neighbor_timer = QnepProfile::instance().begin("neighbors");
    auto& neighbors = select_neighbor(para, data, device_id);
    neighbors.prepare(para, data, device_id);
    QnepProfile::instance().end(neighbor_timer);
    auto& storage = nep_data[device_id];
    const auto& ann = annmb[device_id];

    compute_descriptors(ann, data, neighbors, storage);

    if (para.prediction == 1 && para.output_descriptor >= 1) {
      output_nep_descriptors(
        data, ann.dim, para.output_descriptor, para.q_scaler_cpu, storage.descriptors);
    }

    if (calculate_q_scaler) {
      update_nep_q_scaler(
        data.N, ann.dim, storage.descriptors.data(),
        para.q_scaler_gpu[device_id].data(), para.q_scaler_max[device_id].data(),
        para.q_scaler_min[device_id].data());
      continue;
    }

    compute_candidate_front(ann, data, charge_dataset, neighbors, storage,
      para.q_scaler_gpu[device_id].data(), para.has_bec);

    // mode 1 has real space
    if (paramb.charge_mode == 1) {
      compute_charge_real_space(data, neighbors, storage);
    }

    // Chain rule correction: D_real -= mean(D_real) per structure
    subtract_nep_charge_derivative_mean(data, storage.D_real.data());

    compute_forces(ann, data, neighbors, storage);

    if (zbl.enabled) {
      QnepProfileScope profile("zbl");
      apply_zbl(data, neighbors);
    }
  }
}

void NEP_Charge::configure(NEP_Charge_Parameters& para)
{
  para.file_tag = std::string(para.enable_zbl ? "nep4_zbl" : "nep4") + ("_charge" + std::to_string(para.charge_mode));
  calculate_nep_model_parameters(para, 0, 1, 2, 1);
}

void NEP_Charge::initialize_parameters(
  std::mt19937& rng,
  std::vector<float>& mu, std::vector<float>& sigma)
{
  NEP_Charge_Parameters& para = *model_parameters;
  NEP_Initialization initialization = initialize_nep_mu_and_sigma(para, rng, mu, sigma, 2);
  if (initialization == NEP_Initialization::RANDOM) {
    // make sure the initial charges are zero
    for (int t = 0; t < para.num_types; ++t) {
      int charge_begin =
        para.number_of_variables_ann_1 * t + (para.dim + 2) * para.num_neurons1;
      int charge_end = charge_begin + para.num_neurons1;
      for (int n = charge_begin; n < charge_end; ++n) {
        mu[n] = 0.0f;
      }
    }
    mu[para.number_of_variables_ann_1 * para.num_types] = 2.0f; // initial sqrt(epsilon_inf)
  } else if (initialization == NEP_Initialization::RESTART && para.flip_charge) {
    for (int t = 0; t < para.num_types; ++t) {
      int charge_begin =
        para.number_of_variables_ann_1 * t + (para.dim + 2) * para.num_neurons1;
      int charge_end = charge_begin + para.num_neurons1;
      for (int n = charge_begin; n < charge_end; ++n) {
        mu[n] = -mu[n];
      }
    }
  }
}

void NEP_Charge::parameter_groups(std::vector<int>& groups)
{
  NEP_Charge_Parameters& para = *model_parameters;
  find_nep_type_of_variable(para, groups, 2, 1);
  para.sigma_groups.assign(para.number_of_variables, 1);
  std::fill(para.sigma_groups.begin(), para.sigma_groups.begin() + para.number_of_variables_ann, 0);
  const auto& ann = annmb[0];
  const int stride = ann.num_neurons1 * (ann.dim + 3);
  for (int t = 0; t < para.num_types; ++t) {
    int first = t * stride + ann.num_neurons1 * (ann.dim + 2);
    std::fill(para.sigma_groups.begin() + first, para.sigma_groups.begin() + first + ann.num_neurons1, 2);
  }
}

void NEP_Charge::read_model(float* parameters)
{
  read_nep_model("nep.txt", *model_parameters, parameters);
}

void NEP_Charge::write_restart(
  const char* filename, const std::vector<float>& mu, const std::vector<float>& sigma)
{
  write_nep_restart(filename, *model_parameters, mu, sigma);
}

NEP_Charge::NEP_Charge(const ParameterInput& input)
  : model_parameters(new NEP_Charge_Parameters)
{
  const char* legacy = std::getenv("GPUMD_QNEP_LEGACY");
  const char* legacy_short = std::getenv("GPUMD_QNEP_LEGACY_SR");
  const char* compare = std::getenv("GPUMD_QNEP_COMPARE");
  legacy_all = legacy && std::strcmp(legacy, "1") == 0;
  legacy_sr = legacy_short && std::strcmp(legacy_short, "1") == 0;
  compare_requested = compare && std::strcmp(compare, "1") == 0;
  if (compare_requested && (legacy_all || legacy_sr))
    printf("qNEP fixed candidate compare disabled by legacy environment switch\n");
  auto& para = *model_parameters;
  para.charge_mode = input.charge_mode;
  para.flip_charge = input.flip_charge;
  para.read(input);
  if (para.num_hidden_layers == 2) {
    PRINT_INPUT_ERROR("Can only use one hidden layer.");
  }
  if (para.has_multiple_cutoffs) {
    PRINT_INPUT_ERROR("Can only use uniform cutoff for qNEP.");
  }
  configure(para);
  para.finish_reading(input, "potential", para.charge_mode == 1 ?
    "use NEP-Charge and include both real-space and k-space." :
    "use NEP-Charge and include k-space only.");
}

int NEP_Charge::prepare_data()
{
  NEP_Charge_Parameters& para = *model_parameters;
  NEP_Charge_Reader reader(para, energy_difference, charge_data);
  training.reset(new NEP_Training(para, reader));
  initialize(para, training->N, training->Nc, training->device_count);
  if (para.prediction == 0) {
    energy_loss.initialize(para);
    fitness_charge.resize(para.population_size * (para.num_types + 1));
    fitness_bec.resize(para.population_size * (para.num_types + 1));
    training->open_loss_file(para,
      " rmse_energy_train rmse_force_train rmse_virial_train rmse_charge_train rmse_bec_train"
      " rmse_energy_test rmse_force_test rmse_virial_test rmse_charge_test rmse_bec_test",
      para.has_ediff_combinations);
  }
  return training->num_batches;
}

void NEP_Charge::prepare_training()
{
  NEP_Charge_Parameters& para = *model_parameters;
  if (para.fine_tune || para.import_q_scaler) return;
  int devices = training->device_count;
  std::vector<float> dummy_solution(para.number_of_variables * devices, para.initial_para);
  for (int batch = 0; batch < training->num_batches; ++batch) {
    find_force(para, dummy_solution.data(), training->train_set[batch],
      true, devices);
  }
}

bool NEP_Charge::supports_device_population() const
{
  return training && training->device_count == 1;
}

bool NEP_Charge::CandidateSlot::allocate(const NEP_Charge_Data& storage)
{
  radial_W.reset(new GPU_Vector<float>);
  return storage.radial_W && Fp.try_allocate(storage.Fp.size()) &&
    charge_derivative.try_allocate(storage.charge_derivative.size()) &&
    sum_fxyz.try_allocate(storage.sum_fxyz.size()) && D_real.try_allocate(storage.D_real.size()) &&
    charge.try_allocate(storage.D_real.size()) && charge_shifted.try_allocate(storage.D_real.size()) &&
    force.try_allocate(storage.D_real.size() * 3) && virial.try_allocate(storage.D_real.size() * 6) &&
    energy.try_allocate(storage.D_real.size()) && radial_W->try_allocate(storage.radial_W->size());
}

bool NEP_Charge::prepare_batch_long_range(size_t k_count, size_t nc_count, int width)
{
  if (batch_S_real && batch_lr_width >= width && batch_k_capacity >= k_count && batch_nc_capacity >= nc_count) return true;
  if (batch_failed_k && width >= batch_failed_width && k_count >= batch_failed_k && nc_count >= batch_failed_nc) return false;
  const size_t k = std::max(k_count, batch_k_capacity), nc = std::max(nc_count, batch_nc_capacity);
  const int count = width;
  auto attempt = [&](size_t attempt_k, size_t attempt_nc) {
    if (attempt_k > size_t(-1) / (size_t(count) * 2 * sizeof(float)) ||
        attempt_nc > size_t(-1) / (size_t(count) * (6 * sizeof(float) + sizeof(double)))) return false;
    const size_t kb = attempt_k * count * 2 * sizeof(float);
    const size_t nb = attempt_nc * count * (6 * sizeof(float) + sizeof(double));
    if (kb > size_t(-1) - nb || !cache_fits(kb + nb, 0)) return false;
    std::unique_ptr<GPU_Vector<float>> sr(new GPU_Vector<float>), si(new GPU_Vector<float>),
      virial(new GPU_Vector<float>);
    std::unique_ptr<GPU_Vector<double>> energy(new GPU_Vector<double>);
    if (!sr->try_allocate(size_t(count) * attempt_k) || !si->try_allocate(size_t(count) * attempt_k) ||
        !energy->try_allocate(size_t(count) * attempt_nc) || !virial->try_allocate(size_t(count) * 6 * attempt_nc)) return false;
    batch_S_real = std::move(sr); batch_S_imag = std::move(si);
    batch_reciprocal_energy = std::move(energy); batch_reciprocal_virial = std::move(virial);
    batch_k_capacity = attempt_k; batch_nc_capacity = attempt_nc;
    batch_lr_width = count;
    batch_failed_k = batch_failed_nc = 0; batch_failed_width = 0;
    return true;
  };
  if (attempt(k, nc) || ((k != k_count || nc != nc_count) && attempt(k_count, nc_count))) return true;
  batch_failed_k = k_count; batch_failed_nc = nc_count; batch_failed_width = width;
  return false;
}

int NEP_Charge::prepare_candidate_slots(int requested)
{
  auto& storage = nep_data[0];
  if (!storage.radial_W) return 1;
  if (int(candidate_slots.size()) >= requested && candidate_slots[0]->radial_W->size() >= storage.radial_W->size())
    return requested;
  if (candidate_attempted_width >= requested && candidate_attempted_W_size == storage.radial_W->size())
    return candidate_slots.size() >= 2 ? std::min(requested, int(candidate_slots.size())) : 1;
  candidate_slots.clear();
  candidate_attempted_width = requested;
  candidate_attempted_W_size = storage.radial_W->size();
  const size_t floats = storage.Fp.size() + storage.charge_derivative.size() + storage.sum_fxyz.size() +
    storage.D_real.size() * 12 + storage.radial_W->size();
  const size_t bytes = floats * sizeof(float) + storage.D_real.size() * sizeof(double);
  for (int count = requested; count >= 2; count /= 2) {
    if (bytes > size_t(-1) / count || !cache_fits(bytes * count, 0)) continue;
    for (int p = 0; p < count; ++p) {
      std::unique_ptr<CandidateSlot> slot(new CandidateSlot);
      if (!slot->allocate(storage)) { candidate_slots.clear(); break; }
      candidate_slots.push_back(std::move(slot));
    }
    if (int(candidate_slots.size()) == count) {
      return count;
    }
  }
  return 1;
}

void NEP_Charge::CandidateSlot::swap_with(NEP_Charge_Data& storage, Dataset& data,
  NEP_Charge_Dataset& charge_data)
{
  Fp.swap(storage.Fp); charge_derivative.swap(storage.charge_derivative);
  sum_fxyz.swap(storage.sum_fxyz); D_real.swap(storage.D_real);
  charge.swap(charge_data.charge); charge_shifted.swap(charge_data.charge_shifted);
  force.swap(data.force); virial.swap(data.virial); energy.swap(data.energy);
  radial_W.swap(storage.radial_W);
}

NEP_Charge::~NEP_Charge()
{
  if (gpu_energy_loss || !candidate_slots.empty() || batch_S_real || fast_engine_.is_initialized()) {
    int previous = 0;
    CHECK(gpuGetDevice(&previous)); CHECK(gpuSetDevice(0));
    fast_engine_.release();
    candidate_slots.clear();
    batch_S_real.reset(); batch_S_imag.reset(); batch_reciprocal_energy.reset(); batch_reciprocal_virial.reset();
    gpu_energy_loss.reset(); gpu_force_loss.reset(); gpu_virial_loss.reset();
    gpu_charge_loss.reset(); gpu_bec_loss.reset(); gpu_energy_shift.reset(); gpu_ediff_loss.reset();
    CHECK(gpuSetDevice(previous));
  }
}

bool NEP_Charge::configure_device_loss(bool requested)
{
  auto rollback = [&]() {
    CHECK(gpuSetDevice(0));
    gpu_energy_loss.reset(); gpu_force_loss.reset(); gpu_virial_loss.reset();
    gpu_charge_loss.reset(); gpu_bec_loss.reset(); gpu_energy_shift.reset(); gpu_ediff_loss.reset();
    if (training && model_parameters->has_ediff_combinations)
      for (int batch = 0; batch < training->num_batches; ++batch)
        energy_difference.clear_device_cache(training->train_set[batch][0]);
    device_loss = false;
    device_setup_finished = true;
  };
  if (!requested) {
    if (!device_setup_finished || gpu_energy_loss) rollback();
    return false;
  }
  if (device_setup_finished) return device_loss = bool(gpu_energy_loss);
  if (!supports_device_population() || legacy_all) return false;
  device_loss = true;
  if (device_loss && model_parameters->has_ediff_combinations) {
    CHECK(gpuSetDevice(0));
    for (int batch = 0; batch < training->num_batches; ++batch) {
      auto& data = training->train_set[batch][0];
      if (!cache_fits(energy_difference.device_cache_bytes(batch), 0) ||
          !energy_difference.prepare_device_cache(data)) { device_loss = false; break; }
    }
  }
  if (device_loss) {
    CHECK(gpuSetDevice(0));
    const size_t count = size_t(model_parameters->population_size) * (model_parameters->num_types + 1);
    const size_t bytes = (count * 8 + size_t(model_parameters->population_size) * 2) * sizeof(double);
    if (cache_fits(bytes, 0)) {
      std::unique_ptr<GPU_Vector<double>> e(new GPU_Vector<double>), f(new GPU_Vector<double>),
        v(new GPU_Vector<double>), q(new GPU_Vector<double>), z(new GPU_Vector<double>), shift(new GPU_Vector<double>),
        ediff(new GPU_Vector<double>);
      if (e->try_allocate(count) && f->try_allocate(count) && v->try_allocate(count) &&
          q->try_allocate(count) && z->try_allocate(count) && shift->try_allocate(model_parameters->population_size) &&
          ediff->try_allocate(model_parameters->population_size)) {
        gpu_energy_loss = std::move(e); gpu_force_loss = std::move(f); gpu_virial_loss = std::move(v);
        gpu_charge_loss = std::move(q); gpu_bec_loss = std::move(z); gpu_energy_shift = std::move(shift);
        gpu_ediff_loss = std::move(ediff);
      }
    }
  }
  device_loss = device_loss && bool(gpu_energy_loss);
  if (!device_loss) { rollback(); return false; }
  device_setup_finished = true;

#if !defined(USE_HIP) && !defined(USE_CJ)
  const char* fast_env = std::getenv("GPUMD_QNEP_FAST_ENGINE");
  const bool fast_enabled = !fast_env || std::strcmp(fast_env, "0") != 0;
  if (fast_enabled && !legacy_all && !legacy_sr && !model_parameters->has_bec &&
      paramb.L_max >= 1 && paramb.L_max <= 4 && paramb.n_max_angular <= 8 && paramb.n_max_radial <= 12) {
    const auto& p = *model_parameters;
    NEP_Fast_Model_Spec spec;
    spec.is_charge = true;
    spec.charge_mode = paramb.charge_mode;
    spec.has_temperature = false;
    spec.num_types = paramb.num_types;
    spec.dim = p.dim;
    spec.dim_radial = p.dim_radial;
    spec.dim_angular = p.dim_angular;
    spec.n_max_radial = paramb.n_max_radial;
    spec.n_max_angular = paramb.n_max_angular;
    spec.basis_size_radial = paramb.basis_size_radial;
    spec.basis_size_angular = paramb.basis_size_angular;
    spec.L_max = paramb.L_max;
    spec.num_L = paramb.num_L;
    spec.has_q_222 = paramb.has_q_222;
    spec.has_q_1111 = paramb.has_q_1111;
    spec.has_q_112 = paramb.has_q_112;
    spec.has_q_123 = paramb.has_q_123;
    spec.has_q_233 = paramb.has_q_233;
    spec.has_q_134 = paramb.has_q_134;
    spec.num_hidden_layers = 1;
    spec.num_neurons1 = p.num_neurons1;
    spec.num_neurons2 = 0;
    spec.one_ann_no_bias = p.number_of_variables_ann_1;
    spec.number_of_variables_ann = p.number_of_variables_ann;
    spec.number_of_variables = p.number_of_variables;
    spec.num_c_radial = paramb.num_c_radial;
    spec.population_size = p.population_size;
    for (int t = 0; t < paramb.num_types; ++t) {
      spec.rc_radial[t] = paramb.rc_radial;
      spec.rc_angular[t] = paramb.rc_angular;
    }
    spec.charge_alpha = charge_para.alpha;
    spec.charge_alpha_factor = charge_para.alpha_factor;
    spec.two_alpha_over_sqrt_pi = charge_para.two_alpha_over_sqrt_pi;
    spec.lambda_e = p.lambda_e;
    spec.lambda_f = p.lambda_f;
    spec.lambda_v = p.lambda_v;
    spec.lambda_shear = p.lambda_shear;
    spec.lambda_q = p.lambda_q;
    spec.lambda_d = p.has_ediff_combinations ? p.lambda_d : 0.0;
    spec.force_delta = p.force_delta;
    spec.has_ediff = p.has_ediff_combinations;
    spec.zbl_enabled = zbl.enabled;
    spec.zbl_flexible = zbl.flexible;
    spec.zbl_typewise = zbl.use_typewise_cutoff_zbl;
    spec.zbl_typewise_factor = zbl.typewise_cutoff_zbl_factor;
    spec.zbl_rc_inner = zbl.rc_inner;
    spec.zbl_rc_outer = zbl.rc_outer;
    for (int i = 0; i < 550; ++i) spec.zbl_para[i] = zbl.para[i];
    for (int t = 0; t < paramb.num_types; ++t) spec.atomic_numbers[t] = zbl.atomic_numbers[t];
    fast_engine_active_ = fast_engine_.initialize(spec, training->N, training->Nc);
  }
#endif
  return device_loss;
}

static __global__ void add_device_charge_loss(int count, int population, double le, double lf, double lv, double lq, double lz, double ld,
  const double* energy, const double* force, const double* virial, const double* charge, const double* bec, const double* ediff,
  double* total)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    const double e = le * energy[i], f = lf * force[i];
    const double v = lv != 0.0 ? lv * virial[i] : 0.0;
    const double q = lq != 0.0 ? lq * charge[i] : 0.0;
    const double z = lz != 0.0 ? lz * bec[i] : 0.0;
    total[i] = total[i] + e + f + v;
    total[i] = total[i] + q + z;
    if (ld != 0.0) total[i] += ld * ediff[i % population];
  }
}

void NEP_Charge::accumulate_device_fitness(double* total)
{
  if (fast_engine_active_) {
    fast_engine_.accumulate_fitness(total);
    return;
  }
  const auto& p = *model_parameters;
  const int count = p.population_size * (p.num_types + 1);
  add_device_charge_loss<<<(count + 255) / 256, 256>>>(count, p.population_size, p.lambda_e, p.lambda_f, p.lambda_v,
    p.lambda_q, p.has_bec ? p.lambda_z : 0.0, p.has_ediff_combinations ? p.lambda_d : 0.0,
    gpu_energy_loss->data(), gpu_force_loss->data(), gpu_virial_loss->data(), gpu_charge_loss->data(),
    gpu_bec_loss->data(), gpu_ediff_loss->data(), total);
  GPU_CHECK_KERNEL
}

void NEP_Charge::evaluate(int batch, const float* population)
{
  evaluate_population(batch, population, false);
}

void NEP_Charge::evaluate_device(int batch, const float* population)
{
  evaluate_population(batch, population, true);
}

template <typename T>
static std::vector<T> qnep_compare_snapshot(GPU_Vector<T>& data, size_t count)
{
  std::vector<T> values(count);
  data.copy_to_host(values.data(), count);
  return values;
}

template <typename T>
static void qnep_compare_report(const char* name, const std::vector<T>& reference,
  GPU_Vector<T>& data)
{
  const auto values = qnep_compare_snapshot(data, reference.size());
  double abs_max = 0.0, rel_max = 0.0;
  size_t nonfinite = 0;
  for (size_t i = 0; i < values.size(); ++i) {
    if (!std::isfinite(double(values[i])) || !std::isfinite(double(reference[i]))) {
      ++nonfinite;
      continue;
    }
    const double delta = std::abs(values[i] - reference[i]);
    const double scale = std::max(std::abs(values[i]), std::abs(reference[i]));
    abs_max = std::max(abs_max, delta);
    rel_max = std::max(rel_max, delta / std::max(scale, 1.0e-30));
  }
  printf("  %-20s max_abs=%.9g max_rel=%.9g nonfinite=%zu\n", name, abs_max, rel_max, nonfinite);
}

static void qnep_compare_rmse(const char* name, const std::vector<double>& a,
  const std::vector<double>& b)
{
  double maximum = 0.0;
  size_t nonfinite = 0;
  for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) ++nonfinite;
    else maximum = std::max(maximum, std::abs(a[i] - b[i]));
  }
  printf("  %-20s max_abs=%.9g nonfinite=%zu\n", name, maximum, nonfinite);
}

void NEP_Charge::capture_comparison(Dataset& data, bool reference)
{
  auto& charge = charge_data.get(data);
  const size_t n = size_t(data.N);
  if (!reference) {
    compare_energy = qnep_compare_snapshot(data.energy, n);
    compare_force = qnep_compare_snapshot(data.force, n * 3);
    compare_virial = qnep_compare_snapshot(data.virial, n * 6);
    compare_charge = qnep_compare_snapshot(charge.charge_shifted, n);
    compare_raw_charge = qnep_compare_snapshot(charge.charge, n);
    if (model_parameters->has_bec) compare_bec = qnep_compare_snapshot(charge.bec, n * 9);
  } else {
    printf("qNEP fixed candidate compare: generation=%d candidate=0 GPU=0 batch_candidates=%d\n", compare_generation, compare_candidate_width);
    qnep_compare_report("energy", compare_energy, data.energy);
    qnep_compare_report("force", compare_force, data.force);
    qnep_compare_report("virial", compare_virial, data.virial);
    qnep_compare_report("charge_shifted", compare_charge, charge.charge_shifted);
    qnep_compare_report("charge_raw", compare_raw_charge, charge.charge);
    if (model_parameters->has_bec) qnep_compare_report("BEC", compare_bec, charge.bec);
    std::vector<double>().swap(compare_energy);
    std::vector<float>().swap(compare_force); std::vector<float>().swap(compare_virial);
    std::vector<float>().swap(compare_charge); std::vector<float>().swap(compare_raw_charge);
    std::vector<float>().swap(compare_bec);
  }
}

void NEP_Charge::set_generation(int generation, int batch)
{
  compare_generation = generation;
  compare_selected = false;
  if (!compare_requested || legacy_all || legacy_sr) return;
  compare_ready = profile_batch_ready(batch);
  const char* list = std::getenv("GPUMD_QNEP_COMPARE_GENS");
  if (!list || !*list) {
    compare_selected = !compare_done && compare_ready;
    if (compare_selected) compare_done = true;
    return;
  }
  while (*list) {
    char* end = nullptr;
    const long value = std::strtol(list, &end, 10);
    if (end == list) break;
    if (value == generation) compare_selected = true;
    if (*end != ',') break;
    list = end + 1;
  }
}

int NEP_Charge::frozen_descriptor_start_index() const
{
  return fast_engine_.is_initialized() ? model_parameters->number_of_variables_ann : -1;
}

void NEP_Charge::set_frozen_descriptor_step(bool frozen, unsigned long long descriptor_version)
{
  fast_engine_.set_frozen_c_step(frozen, descriptor_version);
}

void NEP_Charge::compare_fitness(int batch, const float* population, const float* gpu_population, const double* gpu_total,
  const double* base, std::vector<int>& reference_index)
{
  if (!compare_selected) return;
  const bool profile_active = QnepProfile::instance().is_active();
  QnepProfile::instance().pause();
  const int size = model_parameters->population_size, groups = model_parameters->num_types + 1;
  const size_t count = size_t(size) * groups;
  std::vector<double> optimized(count), reference(base, base + count);
  CHECK(gpuSetDevice(0));
  if (gpu_total) CHECK(gpuMemcpy(optimized.data(), gpu_total, count * sizeof(double), gpuMemcpyDeviceToHost));
  else { optimized = reference; accumulate_fitness(optimized.data()); }
  auto saved_energy = energy_loss;
  auto saved_charge = fitness_charge;
  auto saved_bec = fitness_bec;
  const int used_width = candidate_batch_used;
  printf("qNEP compare path: first_width=%d radial_fnp_cache=%s desc_angular_batch=%d "
    "ewald_lr_batch=%d angular_batch=%d angular_H_reuse=%s angular_edge_cache=%s\n",
    candidate_first_width, candidate_radial_cache ? "yes" : "no",
    candidate_desc_batch ? candidate_first_width : 1, candidate_lr_batch ? candidate_first_width : 1,
    candidate_angular_width, candidate_h_reuse ? "yes" : "no", candidate_angular_edges ? "yes" : "no");
  if (fast_engine_active_) {
    compare_energy = fast_engine_.last_energy();
    compare_force = fast_engine_.last_force();
    compare_virial = fast_engine_.last_virial();
    compare_charge = fast_engine_.last_charge_shifted();
    compare_raw_charge = fast_engine_.last_charge_raw();
  }
  const bool saved_device_loss = device_loss;
  const bool saved_fast = fast_engine_active_;
  device_loss = false;
  fast_engine_active_ = false;
  legacy_all = true;
  const bool device_population = supports_device_population();
  evaluate_population(batch, device_population ? gpu_population : population, device_population);
  legacy_all = false;
  fast_engine_active_ = saved_fast;
  device_loss = saved_device_loss;
  accumulate_fitness(reference.data());
  energy_loss = std::move(saved_energy); fitness_charge = std::move(saved_charge); fitness_bec = std::move(saved_bec);
  printf("qNEP generation compare: generation=%d batch=%d candidates=%d batch_candidates=%d cache_ready=%s loss=%s\n",
    compare_generation, batch, size, used_width, compare_ready ? "yes" : "no (fallback)", gpu_total ? "GPU" : "CPU");
  qnep_compare_rmse("total fitness", optimized, reference);
  reference_index.resize(count);
  for (int group = 0; group < groups; ++group) {
    std::vector<int> expected(size);
    for (int i = 0; i < size; ++i) expected[i] = i;
    const auto less = [](double a, double b) {
      return (std::isnan(b) && !std::isnan(a)) || (!std::isnan(a) && !std::isnan(b) && a < b);
    };
    if (gpu_total) std::stable_sort(expected.begin(), expected.end(), [&](int a, int b) { return less(reference[group * size + a], reference[group * size + b]); });
    else for (int i = 1; i < size; ++i) {
      const int key = expected[i]; int j = i - 1;
      while (j >= 0 && reference[group * size + expected[j]] > reference[group * size + key]) {
        expected[j + 1] = expected[j]; --j;
      }
      expected[j + 1] = key;
    }
    for (int i = 0; i < size; ++i) reference_index[group * size + i] = expected[i];
  }
  CHECK(gpuSetDevice(0));
  if (profile_active) QnepProfile::instance().resume();
}

void NEP_Charge::evaluate_device_candidate(Dataset& data, int candidate, int device_id)
{
  NEP_Charge_Parameters& para = *model_parameters;
  const int stride = para.population_size;
  double unused_shift = 0.0;
  data.get_rmse_energy(para, unused_shift, true, true, device_id, gpu_energy_loss->data() + candidate,
    stride, gpu_energy_shift->data() + candidate);
  data.get_rmse_force(para, true, device_id, gpu_force_loss->data() + candidate, stride);
  if (para.lambda_v != 0.0f)
    data.get_rmse_virial(para, true, device_id, 6, gpu_virial_loss->data() + candidate, stride);
  if (para.lambda_q != 0.0f)
    charge_data.get(data).get_rmse_charge(para, data, device_id, gpu_charge_loss->data() + candidate, stride);
  if (para.has_bec && para.lambda_z != 0.0f)
    charge_data.get(data).get_rmse_bec(para, data, device_id, gpu_bec_loss->data() + candidate, stride);
  if (para.has_ediff_combinations)
    energy_difference.get_rmse_train_device(data, gpu_ediff_loss->data() + candidate);
}

int NEP_Charge::evaluate_candidate_batch(int batch, const float* population, int remaining)
{
#if defined(USE_HIP) || defined(USE_CJ)
  return 0;
#else
  auto& para = *model_parameters;
  const char* setting = std::getenv("GPUMD_QNEP_BATCH_CANDIDATES");
  int requested = !setting ? 4 : (std::strcmp(setting, "4") == 0 ? 4 :
    (std::strcmp(setting, "2") == 0 ? 2 : 1));
  const char* gather = std::getenv("GPUMD_QNEP_RADIAL_GATHER");
  if (requested == 1 || remaining < 2 || !device_loss || legacy_all || legacy_sr ||
      para.has_bec || !profile_batch_ready(batch)) return 0;
  CHECK(gpuSetDevice(0));
  Dataset& data = training->train_set[batch][0];
  auto& storage = nep_data[0];
  auto& charge = charge_data.get(data);
  { QnepProfileScope profile("kpoints"); prepare_kpoints(data, 0); }
  const size_t neighbor_timer = QnepProfile::instance().begin("neighbors");
  auto& neighbors = select_neighbor(para, data, 0);
  neighbors.prepare(para, data, 0);
  QnepProfile::instance().end(neighbor_timer);
  NeighborCacheEntry* entry = nullptr;
  for (auto& cached : neighbor_cache[0])
    if (cached->dataset == &data && cached->neighbor.get() == &neighbors) { entry = cached.get(); break; }
  const bool use_gather = !gather || std::strcmp(gather, "0") != 0;
  if (!entry || (paramb.charge_mode == 1 && (!entry->erfc_r || !entry->f2_coeff)) ||
      !storage.radial_W ||
      storage.radial_W->size() < size_t(data.N) * paramb.num_types * (paramb.basis_size_radial + 1) ||
      !qnep_use_radial_warp(data.N, data.total_NN_radial, paramb.num_types,
        paramb.basis_size_radial, true)) return 0;
  while (requested > remaining) requested /= 2;
  while (requested >= 2 && size_t(4) * requested * paramb.num_types *
      (paramb.basis_size_radial + 1) * sizeof(float) > 48 * 1024) requested /= 2;
  if (requested < 2) return 0;
  const int width = prepare_candidate_slots(requested);
  if (width < 2) return 0;
  const bool long_range_batch = prepare_batch_long_range(storage.active_kpoint_capacity, size_t(data.Nc), width);
  candidate_slots_active = true;
  auto& ann = annmb[0];
  QnepBatchPointers views = {};
  const bool angular_batch = entry->moment_angular && paramb.n_max_angular <= 8;
  if (angular_batch) {
    for (int p = 0; p < width; ++p) {
      bind_parameters(population + size_t(p) * para.number_of_variables, ann);
      views.c[p] = ann.c;
      views.sum_fxyz[p] = candidate_slots[p]->sum_fxyz.data();
    }
    QnepProfileScope profile("desc_angular");
    const int num_abc = (paramb.L_max + 1) * (paramb.L_max + 1) - 1;
    const dim3 grid((data.N - 1) / 128 + 1, num_abc);
    if (width == 4)
      angular_sums_from_moments_batched<4><<<grid, 128>>>(data.N, paramb, data.type.data(), entry->moment_angular->data(), views);
    else
      angular_sums_from_moments_batched<2><<<grid, 128>>>(data.N, paramb, data.type.data(), entry->moment_angular->data(), views);
    GPU_CHECK_KERNEL
  }
  for (int p = 0; p < width; ++p) {
    auto& slot = *candidate_slots[p];
    slot.swap_with(storage, data, charge);
    storage.active_parameters = population + size_t(p) * para.number_of_variables;
    bind_parameters(storage.active_parameters, ann);
    compute_descriptors(ann, data, neighbors, storage, angular_batch);
    compute_candidate_front(ann, data, charge, neighbors, storage, para.q_scaler_gpu[0].data(), false, !long_range_batch);
    slot.swap_with(storage, data, charge);
  }
  for (int p = 0; p < width; ++p) {
    auto& slot = *candidate_slots[p];
    views.charge[p] = slot.charge_shifted.data(); views.W[p] = slot.radial_W->data();
    views.D[p] = slot.D_real.data(); views.force[p] = slot.force.data();
    views.virial[p] = slot.virial.data(); views.energy[p] = slot.energy.data();
  }
  if (long_range_batch) {
    QnepLongRangeBatchViews lr = {};
    float* sr[4] = {}, *si[4] = {};
    const float* charges[4] = {};
    for (int p = 0; p < width; ++p) {
      charges[p] = lr.charge[p] = views.charge[p];
      sr[p] = batch_S_real->data() + size_t(p) * batch_k_capacity;
      si[p] = batch_S_imag->data() + size_t(p) * batch_k_capacity;
      lr.S_real[p] = sr[p]; lr.S_imag[p] = si[p];
      lr.reciprocal_energy[p] = batch_reciprocal_energy->data() + size_t(p) * batch_nc_capacity;
      lr.reciprocal_virial[p] = batch_reciprocal_virial->data() + size_t(p) * 6 * batch_nc_capacity;
      lr.D[p] = views.D[p]; lr.force[p] = views.force[p];
      lr.virial[p] = views.virial[p]; lr.energy[p] = views.energy[p];
    }
    {
      QnepProfileScope profile("ewald_sf");
      compute_nep_structure_factor_batched(data, width, charges, storage.active_kpoint_offset,
        storage.active_kx, storage.active_ky, storage.active_kz, sr, si);
#define QNEP_TOTALS(B) find_charge_reciprocal_totals_batched<B><<<(data.Nc + 127) / 128, 128>>>( \
        data.Nc, charge_para.alpha_factor, data.pbc.data(), storage.active_kpoint_offset, \
        storage.active_kx, storage.active_ky, storage.active_kz, storage.active_G, lr)
      if (width == 4) { QNEP_TOTALS(4); } else { QNEP_TOTALS(2); }
#undef QNEP_TOTALS
      GPU_CHECK_KERNEL
    }
    {
      QnepProfileScope profile("ewald_lr");
      const int tiles = (data.max_Na - 1) / 128 + 1;
      const dim3 grid(data.Nc, tiles < 65535 ? tiles : 65535);
#define QNEP_LR(B) find_force_charge_long_range_batched<B><<<grid, 128>>>( \
        data.N, charge_para.alpha, charge_para.two_alpha_over_sqrt_pi, data.Na.data(), data.Na_sum.data(), \
        data.pbc.data(), data.r.data(), data.r.data() + data.N, data.r.data() + 2 * data.N, \
        storage.active_kpoint_offset, storage.active_kx, storage.active_ky, storage.active_kz, storage.active_G, lr)
      if (width == 4) { QNEP_LR(4); } else { QNEP_LR(2); }
#undef QNEP_LR
      GPU_CHECK_KERNEL
    }
  }
  if (paramb.charge_mode == 1) {
    QnepProfileScope profile("ewald_real");
#define QNEP_REAL_BATCH(B) find_force_charge_real_space_batched<B><<<(data.N - 1) / 4 + 1, 128>>>( \
    data.N, data.NN_radial_sum.data(), data.NN_radial.data(), neighbors.NL_radial.data(), \
    entry->radial_symmetric_atom ? entry->radial_symmetric_atom->data() : nullptr, neighbors.x12_radial.data(), \
    neighbors.y12_radial.data(), neighbors.z12_radial.data(), entry->erfc_r->data(), entry->f2_coeff->data(), \
    charge_para.two_alpha_over_sqrt_pi, views)
    if (width == 4) { QNEP_REAL_BATCH(4); } else { QNEP_REAL_BATCH(2); }
#undef QNEP_REAL_BATCH
    GPU_CHECK_KERNEL
  }
  for (int p = 0; p < width; ++p) {
    auto& slot = *candidate_slots[p];
    slot.swap_with(storage, data, charge);
    storage.active_parameters = population + size_t(p) * para.number_of_variables;
    bind_parameters(storage.active_parameters, ann);
    subtract_nep_charge_derivative_mean(data, storage.D_real.data());
    { QnepProfileScope profile("force_radial");
      prepare_radial_W<<<(data.N - 1) / 128 + 1, 128>>>(data.N, paramb, ann,
        data.type.data(), storage.Fp.data(), storage.charge_derivative.data(), storage.D_real.data(), storage.radial_W->data());
      GPU_CHECK_KERNEL
    }
    slot.swap_with(storage, data, charge);
  }
  {
    QnepProfileScope profile("force_radial");
    const size_t shared = size_t(4) * width * paramb.num_types * (paramb.basis_size_radial + 1) * sizeof(float);
#define QNEP_RADIAL_BATCH(B, C) find_force_radial_batched<B, C><<<(data.N - 1) / 4 + 1, 128, shared>>>( \
    data.N, data.total_NN_radial, paramb, data.NN_radial_sum.data(), data.NN_radial.data(), \
    neighbors.NL_radial.data(), data.type.data(), \
    entry->radial_symmetric_atom ? entry->radial_symmetric_atom->data() : nullptr, use_gather, \
    neighbors.x12_radial.data(), neighbors.y12_radial.data(), neighbors.z12_radial.data(), entry->radial_fnp_over_d ? entry->radial_fnp_over_d->data() : nullptr, views)
    if (entry->radial_fnp_over_d) {
      if (width == 4) { QNEP_RADIAL_BATCH(4, true); } else { QNEP_RADIAL_BATCH(2, true); }
    } else {
      if (width == 4) { QNEP_RADIAL_BATCH(4, false); } else { QNEP_RADIAL_BATCH(2, false); }
    }
#undef QNEP_RADIAL_BATCH
    GPU_CHECK_KERNEL
  }
  const char* angular_setting = std::getenv("GPUMD_QNEP_ANGULAR_FORCE");
  const char* angular_batch_setting = std::getenv("GPUMD_QNEP_ANGULAR_BATCH");
  int angular_width = !angular_batch_setting ? width :
    (std::strcmp(angular_batch_setting, "4") == 0 ? 4 :
     (std::strcmp(angular_batch_setting, "2") == 0 ? 2 : 1));
  angular_width = std::min(angular_width, width);
  const size_t h_slots = size_t(paramb.n_max_angular + 1) *
    size_t((paramb.L_max + 1) * (paramb.L_max + 1) - 1);
  while (angular_width >= 2 && size_t(4) * angular_width * h_slots * sizeof(float) > 48 * 1024)
    angular_width /= 2;
  bool angular_done = angular_width >= 2 && storage.angular_H &&
    storage.angular_H->size() >= size_t(data.N) * h_slots &&
    paramb.L_max >= 2 && paramb.L_max <= 4 && paramb.n_max_angular <= 8 &&
    (!angular_setting || (std::strcmp(angular_setting, "legacy") != 0 && std::strcmp(angular_setting, "h") != 0)) &&
    size_t(32) * h_slots * sizeof(float) <= 48 * 1024;
  for (int p = 0; p < width && angular_done; ++p)
    angular_done = candidate_slots[p]->sum_fxyz.size() == storage.angular_H->size();
  if (angular_done) {
    QnepProfileScope profile("force_angular");
    for (int p = 0; p < width; ++p) {
      auto& slot = *candidate_slots[p];
      const size_t tile_bytes = size_t(32) * h_slots * sizeof(float);
#define QNEP_BATCH_PREPARE_H(L) prepare_angular_H_coalesced<L><<<(data.N - 1) / 32 + 1, 128, tile_bytes>>>( \
        data.N, paramb, slot.Fp.data(), slot.charge_derivative.data(), slot.D_real.data(), \
        slot.sum_fxyz.data(), storage.angular_H->data())
      if (paramb.L_max == 2) { QNEP_BATCH_PREPARE_H(2); }
      else if (paramb.L_max == 3) { QNEP_BATCH_PREPARE_H(3); }
      else { QNEP_BATCH_PREPARE_H(4); }
#undef QNEP_BATCH_PREPARE_H
      GPU_CHECK_KERNEL
      slot.sum_fxyz.swap(*storage.angular_H);
    }
    const float* edge_cache = entry->angular_edges ? entry->angular_edges->data() : nullptr;
    const size_t c_count = size_t(paramb.num_types) * paramb.num_types *
      (paramb.n_max_angular + 1) * (paramb.basis_size_angular + 1);
    const size_t h_bytes = size_t(4) * angular_width * h_slots * sizeof(float);
    const size_t c_bytes = size_t(angular_width) * c_count * sizeof(float);
    const bool shared_c = h_bytes + c_bytes <= 32 * 1024;
    const size_t shared_bytes = h_bytes + (shared_c ? c_bytes : 0);
    for (int first_p = 0; first_p < width; first_p += angular_width) {
      QnepAngularBatchViews av = {};
      for (int q = 0; q < angular_width; ++q) {
        const int p = first_p + q;
        bind_parameters(population + size_t(p) * para.number_of_variables, ann);
        av.c[q] = ann.c; av.H[q] = candidate_slots[p]->sum_fxyz.data();
        av.force[q] = views.force[p]; av.virial[q] = views.virial[p];
      }
#define QNEP_ANGULAR_IMPL(L, B, C, S) find_force_angular_H_warp_batched<L, B, C, S><<< \
        (data.N - 1) / 4 + 1, 128, shared_bytes>>>(data.N, data.NN_angular_sum.data(), \
        data.NN_angular.data(), neighbors.NL_angular.data(), paramb, data.type.data(), \
        neighbors.x12_angular.data(), neighbors.y12_angular.data(), neighbors.z12_angular.data(), \
        edge_cache, data.total_NN_angular, av)
#define QNEP_ANGULAR_CACHE(L, B, S) if (edge_cache) { QNEP_ANGULAR_IMPL(L, B, true, S); } \
        else { QNEP_ANGULAR_IMPL(L, B, false, S); }
#define QNEP_ANGULAR_SHARED(L, B) if (shared_c) { QNEP_ANGULAR_CACHE(L, B, true); } \
        else { QNEP_ANGULAR_CACHE(L, B, false); }
#define QNEP_ANGULAR_WIDTH(L) if (angular_width == 4) { QNEP_ANGULAR_SHARED(L, 4); } \
        else { QNEP_ANGULAR_SHARED(L, 2); }
      if (paramb.L_max == 2) { QNEP_ANGULAR_WIDTH(2); }
      else if (paramb.L_max == 3) { QNEP_ANGULAR_WIDTH(3); }
      else { QNEP_ANGULAR_WIDTH(4); }
#undef QNEP_ANGULAR_WIDTH
#undef QNEP_ANGULAR_SHARED
#undef QNEP_ANGULAR_CACHE
#undef QNEP_ANGULAR_IMPL
      GPU_CHECK_KERNEL
    }
  }
  const int first = para.population_size - remaining;
  if (first == 0) {
    candidate_first_width = width;
    candidate_desc_batch = angular_batch;
    candidate_lr_batch = long_range_batch;
    candidate_angular_width = angular_done ? angular_width : 1;
    candidate_h_reuse = angular_done;
    candidate_radial_cache = bool(entry->radial_fnp_over_d);
    candidate_angular_edges = angular_done && bool(entry->angular_edges);
  }
  for (int p = 0; p < width; ++p) {
    auto& slot = *candidate_slots[p];
    slot.swap_with(storage, data, charge);
    storage.active_parameters = population + size_t(p) * para.number_of_variables;
    bind_parameters(storage.active_parameters, ann);
    if (!angular_done) compute_forces(ann, data, neighbors, storage, true);
    if (first + p == 0 && !angular_done) candidate_angular_edges = storage.angular_edges_used;
    if (zbl.enabled) { QnepProfileScope profile("zbl"); apply_zbl(data, neighbors); }
    if (first + p == 0 && compare_selected) {
      compare_candidate_width = width;
      capture_comparison(data, false);
    }
    { QnepProfileScope profile("loss_reduce"); evaluate_device_candidate(data, first + p, 0); }
    slot.swap_with(storage, data, charge);
  }
  candidate_slots_active = false;
  candidate_batch_used = std::max(candidate_batch_used, width);
  return width;
#endif
}

void NEP_Charge::evaluate_population(int batch, const float* population, bool device_population)
{
  NEP_Charge_Parameters& para = *model_parameters;
  int devices = training->device_count;
  cache_training_data = true;
  candidate_batch_used = 1;
  candidate_first_width = candidate_angular_width = 1;
  candidate_desc_batch = candidate_lr_batch = candidate_h_reuse = false;
  candidate_radial_cache = candidate_angular_edges = false;
  if (devices == 1 && device_population && device_loss && fast_engine_active_) {
    Dataset& data = training->train_set[batch][0];
    fast_engine_.evaluate_batch(
      data, &charge_data.get(data), &energy_difference, nullptr,
      para.q_scaler_gpu[0].data(), population, gpu_energy_shift->data(), compare_selected);
    last_fast_batch_ = batch;
    candidate_batch_used = fast_engine_.active_batch_width();
    candidate_first_width = candidate_batch_used;
    compare_candidate_width = candidate_batch_used;
    cache_training_data = false;
    return;
  }
  for (int first = 0; first < para.population_size;) {
    if (devices == 1 && device_population) {
      const int done = evaluate_candidate_batch(batch,
        population + size_t(first) * para.number_of_variables, para.population_size - first);
      if (done) { first += done; continue; }
    }
    int count = std::min(devices, para.population_size - first);
    find_force(para, population + first * para.number_of_variables,
      training->train_set[batch], false, count, device_population);
    if (first == 0 && !legacy_all) {
      const auto& storage = nep_data[0];
      candidate_angular_edges = storage.angular_edges_used;
      for (const auto& cached : neighbor_cache[0])
        if (cached->dataset == &training->train_set[batch][0]) {
          candidate_radial_cache = storage.radial_W_used && bool(cached->radial_fnp_over_d);
          break;
        }
    }
    if (first == 0 && compare_selected) {
      CHECK(gpuSetDevice(0));
      if (!legacy_all) compare_candidate_width = 1;
      capture_comparison(training->train_set[batch][0], legacy_all);
    }
    for (int device = 0; device < count; ++device) {
      Dataset& data = training->train_set[batch][device];
      if (QnepProfile::instance().is_active()) CHECK(gpuSetDevice(device));
      QnepProfileScope profile("loss_reduce");
      if (device_loss) {
        evaluate_device_candidate(data, first + device, device);
        continue;
      }
      energy_loss.evaluate(para, data, energy_difference, batch, first + device, device);
      std::vector<double> rmse_charge_array(para.num_types + 1, 0.0);
      if (para.lambda_q != 0.0f)
        rmse_charge_array = charge_data.get(data).get_rmse_charge(para, data, device);
      auto rmse_bec_array = charge_data.get(data).get_rmse_bec(para, data, device);
      for (int t = 0; t <= para.num_types; ++t) {
        int index = first + device + t * para.population_size;
        fitness_charge[index] = para.lambda_q * rmse_charge_array[t];
        fitness_bec[index] = para.lambda_z * rmse_bec_array[t];
      }
    }
    first += devices;
  }
  if (QnepProfile::instance().is_active()) {
    size_t candidate_batch_bytes = 0;
    for (const auto& slot : candidate_slots) {
      candidate_batch_bytes += (slot->Fp.size() + slot->charge_derivative.size() + slot->sum_fxyz.size() +
        slot->D_real.size() + slot->charge.size() + slot->charge_shifted.size() + slot->force.size() +
        slot->virial.size() + slot->radial_W->size()) * sizeof(float) + slot->energy.size() * sizeof(double);
    }
    if (batch_S_real) candidate_batch_bytes += batch_S_real->size() * sizeof(float);
    if (batch_S_imag) candidate_batch_bytes += batch_S_imag->size() * sizeof(float);
    if (batch_reciprocal_virial) candidate_batch_bytes += batch_reciprocal_virial->size() * sizeof(float);
    if (batch_reciprocal_energy) candidate_batch_bytes += batch_reciprocal_energy->size() * sizeof(double);
    printf("qNEP batch path: batch_candidates=%d first_width=%d workspace=%.2f MiB "
      "radial_fnp_cache=%s desc_angular_batch=%d ewald_lr_batch=%d angular_batch=%d "
      "angular_H_reuse=%s angular_edge_cache=%s\n", candidate_batch_used, candidate_first_width,
      double(candidate_batch_bytes) / 1048576.0, candidate_radial_cache ? "yes" : "no",
      candidate_desc_batch ? candidate_first_width : 1, candidate_lr_batch ? candidate_first_width : 1,
      candidate_angular_width, candidate_h_reuse ? "yes" : "no", candidate_angular_edges ? "yes" : "no");
  }
  cache_training_data = false;
}

bool NEP_Charge::profile_batch_ready(int batch) const
{
  if (fast_engine_active_) return true;
  if (legacy_all || legacy_sr) return true;
  const int devices = std::min(training->device_count, model_parameters->population_size);
  for (int device = 0; device < devices; ++device) {
    const Dataset* data = &training->train_set[batch][device];
    const auto& entries = neighbor_cache[device];
    const auto& rejected = uncached_neighbors[device];
#ifndef USE_CJ
    if (entries.size() + rejected.size() < training->train_set.size()) return false;
#endif
    const NeighborCacheEntry* selected = nullptr;
    for (const auto& entry : entries) {
#ifndef USE_CJ
      if (paramb.charge_mode == 1 && entry->dataset->total_NN_radial && !entry->coefficients_attempted) return false;
      if (!entry->moment_angular_attempted) return false;
#endif
      if (entry->dataset == data) selected = entry.get();
    }
    if (!selected && std::find(rejected.begin(), rejected.end(), data) == rejected.end()) return false;
#ifdef USE_CJ
    if (selected && paramb.charge_mode == 1 && data->total_NN_radial &&
        !selected->coefficients_attempted) return false;
#endif
#ifndef USE_CJ
    const auto& storage = nep_data[device];
    const size_t w = size_t(data->N) * size_t(paramb.num_types) * size_t(paramb.basis_size_radial + 1);
    const size_t h = size_t(data->N) * size_t(paramb.n_max_angular + 1) *
      size_t((paramb.L_max + 1) * (paramb.L_max + 1) - 1);
    const bool w_ready = !w || (storage.radial_W && storage.radial_W->size() >= w);
    if (!w_ready && (!storage.radial_W_failed_size || w < storage.radial_W_failed_size)) return false;
    const char* angular_setting = std::getenv("GPUMD_QNEP_ANGULAR_FORCE");
    if ((!angular_setting || std::strcmp(angular_setting, "legacy") != 0) && h && (!storage.angular_H || storage.angular_H->size() < h) &&
        (!storage.angular_H_failed_size || h < storage.angular_H_failed_size)) return false;
    const char* fnp_setting = std::getenv("GPUMD_QNEP_RADIAL_FNP_CACHE");
    if ((!fnp_setting || std::strcmp(fnp_setting, "0") != 0) &&
        w_ready && w && selected && !selected->radial_fnp_attempted) return false;
#ifndef USE_HIP
    const char* radial_gather_setting = std::getenv("GPUMD_QNEP_RADIAL_GATHER");
    if ((!radial_gather_setting || std::strcmp(radial_gather_setting, "0") != 0) && selected &&
        !selected->radial_symmetry_attempted) return false;
    const char* edge_setting = std::getenv("GPUMD_QNEP_ANGULAR_EDGE_CACHE");
    const size_t shared = size_t(4) * (paramb.n_max_angular + 1) *
      ((paramb.L_max + 1) * (paramb.L_max + 1) - 1) * sizeof(float);
    const bool use_warp = (!angular_setting || (std::strcmp(angular_setting, "legacy") != 0 &&
      std::strcmp(angular_setting, "h") != 0)) && storage.angular_H && storage.angular_H->size() >= h &&
      paramb.L_max >= 2 && paramb.L_max <= 4 && paramb.n_max_angular <= 8 && shared <= 48 * 1024;
    if (use_warp && (edge_setting && std::strcmp(edge_setting, "1") == 0) && selected &&
        !selected->angular_edges_attempted) return false;
#endif
#endif
  }
  return true;
}

void NEP_Charge::accumulate_fitness(double* fitness_total)
{
  NEP_Charge_Parameters& para = *model_parameters;
  energy_loss.accumulate_fitness(para, fitness_total);
  for (int i = 0; i < para.population_size * (para.num_types + 1); ++i) {
    fitness_total[i] = fitness_total[i] + fitness_charge[i] + fitness_bec[i];
  }
  energy_loss.accumulate_energy_difference(para, fitness_total);
}

void NEP_Charge::print_training_header()
{
  print_nep_charge_header(model_parameters->has_ediff_combinations);
}

void NEP_Charge::report_error(const TrainingReport& report)
{
  NEP_Charge_Parameters& para = *model_parameters;
  find_force(para, report.parameters, training->train_set[report.batch], false, 1);
  Dataset& train_data = training->train_set[report.batch][0];
  NEP_Energy_Error train = energy_loss.get_error(
    para, train_data, energy_difference, true, report.batch);
  float charge_train = charge_data.get(train_data).get_rmse_charge(para, train_data, 0).back();
  float bec_train = charge_data.get(train_data).get_rmse_bec(para, train_data, 0).back();
  float charge_test = 0.0f;
  float bec_test = 0.0f;
  // Correct the last bias parameter in the energy network before evaluating the test set.
  report.parameters[para.number_of_variables_ann - 1] += train.energy_shift;
  NEP_Energy_Error test;
  if (training->has_test_set) {
    find_force(para, report.parameters, training->test_set, false, 1);
    Dataset& test_data = training->test_set[0];
    test = energy_loss.get_error(para, test_data, energy_difference, false, 0);
    charge_test = charge_data.get(test_data).get_rmse_charge(para, test_data, 0).back();
    bec_test = charge_data.get(test_data).get_rmse_bec(para, test_data, 0).back();
  }
  training->write_model(para, report);
  if (!report.alternative.empty()) {
    const auto& error = training->has_test_set ? test : train;
    printf("%s %s RMSE: energy %.7g force %.7g virial %.7g charge %.7g bec %.7g ediff %.7g\n",
      report.alternative.c_str(), training->has_test_set ? "validation" : "train-only",
      error.energy, error.force, error.virial, training->has_test_set ? charge_test : charge_train,
      training->has_test_set ? bec_test : bec_train, error.ediff);
    return;
  }
  write_nep_charge_error(stdout, report, train, test,
    charge_train, bec_train, charge_test, bec_test, para.has_ediff_combinations);
  write_nep_charge_error(training->fid_loss_out, report, train, test,
    charge_train, bec_train, charge_test, bec_test, para.has_ediff_combinations);
  if (training->has_test_set) {
    Dataset& data = training->test_set[0];
    copy_nep_energy_predictions(data);
    copy_nep_charge_predictions(charge_data.get(data), para.has_bec);
    std::vector<std::pair<Dataset*, int>> structures;
    for (int nc = 0; nc < data.Nc; ++nc) {
      structures.emplace_back(&data, nc);
    }
    write_nep_energy_predictions("test", structures);
    write_nep_charge_predictions("test", structures, charge_data, para.has_bec);
  }
}

void NEP_Charge::apply_prediction_energy_bias(int batch, int candidate, float* parameters)
{
  if (fast_engine_active_ && batch == last_fast_batch_ && gpu_energy_shift &&
      gpu_energy_shift->size() > size_t(candidate)) {
    double shift = 0.0;
    CHECK(gpuSetDevice(0));
    gpu_energy_shift->copy_to_host(&shift, 1, candidate);
    parameters[model_parameters->number_of_variables_ann - 1] += float(shift);
    return;
  }
  NEP_Charge_Parameters& para = *model_parameters;
  find_force(para, parameters, training->train_set[batch], false, 1);
  double shift = 0.0;
  training->train_set[batch][0].get_rmse_energy(para, shift, true, true, 0);
  parameters[para.number_of_variables_ann - 1] += shift;
}

void NEP_Charge::predict(float* parameters)
{
  NEP_Charge_Parameters& para = *model_parameters;
  for (int batch = 0; batch < training->num_batches; ++batch) {
    find_force(para, parameters, training->train_set[batch], false, 1);
    Dataset& data = training->train_set[batch][0];
    copy_nep_energy_predictions(data);
    copy_nep_charge_predictions(charge_data.get(data), para.has_bec);
  }
  std::vector<std::pair<Dataset*, int>> structures;
  training->get_prediction_order(structures);
  write_nep_energy_predictions("train", structures);
  write_nep_charge_predictions("train", structures, charge_data, para.has_bec);
}
