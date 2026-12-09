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

#include "nep_fast_engine.cuh"
#include "nep_common.cuh"
#include "nep_long_range.cuh"
#include "main_nep/qnep_profile.cuh"
#include "utilities/error.cuh"
#include "utilities/nep_utilities.cuh"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <numeric>

#if !defined(USE_HIP) && !defined(USE_CJ)

namespace {

struct FastKernelSpec {
  bool is_charge;
  int charge_mode;
  bool has_temperature;
  int num_types;
  int dim;
  int dim_radial;
  int dim_angular;
  int n_max_radial;
  int n_max_angular;
  int basis_size_radial;
  int basis_size_angular;
  int L_max;
  int num_L;
  int has_q_222;
  int has_q_1111;
  int has_q_112;
  int has_q_123;
  int has_q_233;
  int has_q_134;
  int num_hidden_layers;
  int num_neurons1;
  int num_neurons2;
  int one_ann_no_bias;
  int number_of_variables_ann;
  int number_of_variables;
  int num_c_radial;
  float rc_radial[NUM_ELEMENTS];
  float rc_angular[NUM_ELEMENTS];
};

template <typename T>
static void free_vec(GPU_Vector<T>& v)
{
  GPU_Vector<T> empty;
  v.swap(empty);
}

static FastKernelSpec to_kernel_spec(const NEP_Fast_Model_Spec& s)
{
  FastKernelSpec k = {};
  k.is_charge = s.is_charge;
  k.charge_mode = s.charge_mode;
  k.has_temperature = s.has_temperature;
  k.num_types = s.num_types;
  k.dim = s.dim;
  k.dim_radial = s.dim_radial;
  k.dim_angular = s.dim_angular;
  k.n_max_radial = s.n_max_radial;
  k.n_max_angular = s.n_max_angular;
  k.basis_size_radial = s.basis_size_radial;
  k.basis_size_angular = s.basis_size_angular;
  k.L_max = s.L_max;
  k.num_L = s.num_L;
  k.has_q_222 = s.has_q_222;
  k.has_q_1111 = s.has_q_1111;
  k.has_q_112 = s.has_q_112;
  k.has_q_123 = s.has_q_123;
  k.has_q_233 = s.has_q_233;
  k.has_q_134 = s.has_q_134;
  k.num_hidden_layers = s.num_hidden_layers;
  k.num_neurons1 = s.num_neurons1;
  k.num_neurons2 = s.num_neurons2;
  k.one_ann_no_bias = s.one_ann_no_bias;
  k.number_of_variables_ann = s.number_of_variables_ann;
  k.number_of_variables = s.number_of_variables;
  k.num_c_radial = s.num_c_radial;
  for (int t = 0; t < s.num_types; ++t) {
    k.rc_radial[t] = s.rc_radial[t];
    k.rc_angular[t] = s.rc_angular[t];
  }
  return k;
}

static size_t get_vram_reserve_bytes(size_t total_bytes)
{
  if (const char* env = std::getenv("GPUMD_NEP_MAX_VRAM_MB")) {
    const long mb = std::atol(env);
    if (mb > 0) {
      const size_t cap = size_t(mb) * 1024ULL * 1024ULL;
      return (total_bytes > cap) ? (total_bytes - cap) : (256ULL * 1024ULL * 1024ULL);
    }
  }
  if (const char* env = std::getenv("GPUMD_NEP_VRAM_RESERVE_MB")) {
    const long mb = std::atol(env);
    if (mb > 0) return size_t(mb) * 1024ULL * 1024ULL;
  }
  const size_t min_res = 384ULL * 1024ULL * 1024ULL;
  const size_t max_res = 4096ULL * 1024ULL * 1024ULL;
  return std::min(max_res, std::max(min_res, total_bytes / 8));
}

// ============================================================================
// 1. One-time per-batch geometric & electrostatics cache builders
// ============================================================================

static __global__ void build_radial_cache_kernel(
  int N, int edges, FastKernelSpec p,
  const int* type_order, const int* inv_type_order, const int* type_offsets,
  const int* NN_sum, const int* NN, const int* NL, const int* type,
  const float* x, const float* y, const float* z,
  float* const* M_rad_ptrs, float* R_own, float* V_rad, float* radial_fnp_over_d)
{
  const int g = blockIdx.x * blockDim.x + threadIdx.x;
  const int t2_target = blockIdx.y;
  if (g >= N || t2_target >= p.num_types) return;
  const int atom = type_order[g];
  const int t1 = type[atom];
  const int g_local = g - type_offsets[t1];
  const int K_R = p.basis_size_radial + 1;
  const int width = p.num_types * K_R;
  float* M_rad = M_rad_ptrs[t1];

  double m_acc[MAX_NUM_N];
  double r_acc[MAX_NUM_N * 3];
  double v_acc[MAX_NUM_N * 6];
  for (int i = 0; i < K_R; ++i) m_acc[i] = 0.0;
  for (int i = 0; i < K_R * 3; ++i) r_acc[i] = 0.0;
  for (int i = 0; i < K_R * 6; ++i) v_acc[i] = 0.0;

  const int start = NN_sum[atom];
  const int count = NN[atom];
  for (int j = 0; j < count; ++j) {
    const int e = start + j;
    const int other = NL[e];
    const int t2 = type[other];
    if (t2 != t2_target) continue;
    const float rx = x[e], ry = y[e], rz = z[e];
    const float d = sqrtf(rx * rx + ry * ry + rz * rz);
    const float d_inv = 1.0f / d;
    const float rc = 0.5f * (p.rc_radial[t1] + p.rc_radial[t2]);
    const float rcinv = 1.0f / rc;
    float fc, fcp, fn[MAX_NUM_N], fnp[MAX_NUM_N];
    find_fc_and_fcp(rc, rcinv, d, fc, fcp);
    find_fn_and_fnp(p.basis_size_radial, rcinv, d, fc, fcp, fn, fnp);

    for (int k = 0; k < K_R; ++k) {
      const float fnp_d = fnp[k] * d_inv;
      radial_fnp_over_d[size_t(e) * K_R + k] = fnp_d;
      m_acc[k] += double(fn[k]);
      const double fx = double(fnp_d) * double(rx);
      const double fy = double(fnp_d) * double(ry);
      const double fz = double(fnp_d) * double(rz);
      if (other != atom) {
        r_acc[k * 3 + 0] += fx;
        r_acc[k * 3 + 1] += fy;
        r_acc[k * 3 + 2] += fz;
      }
      v_acc[k * 6 + 0] -= double(rx) * fx;
      v_acc[k * 6 + 1] -= double(ry) * fy;
      v_acc[k * 6 + 2] -= double(rz) * fz;
      v_acc[k * 6 + 3] -= double(rx) * fy;
      v_acc[k * 6 + 4] -= double(ry) * fz;
      v_acc[k * 6 + 5] -= double(rz) * fx;
    }
  }

  const int base_slot = t2_target * K_R;
  for (int k = 0; k < K_R; ++k) {
    const int i = base_slot + k;
    M_rad[size_t(g_local) * width + i] = float(m_acc[k]);
    R_own[(size_t(atom) * width + i) * 3 + 0] = float(r_acc[k * 3 + 0]);
    R_own[(size_t(atom) * width + i) * 3 + 1] = float(r_acc[k * 3 + 1]);
    R_own[(size_t(atom) * width + i) * 3 + 2] = float(r_acc[k * 3 + 2]);
    for (int d = 0; d < 6; ++d) {
      V_rad[(size_t(atom) * width + i) * 6 + d] = float(v_acc[k * 6 + d]);
    }
  }
}

static __global__ void build_angular_moments_kernel(
  int N, FastKernelSpec p,
  const int* type_order, const int* type_offsets,
  const int* NN_sum, const int* NN, const int* NL, const int* type,
  const float* x, const float* y, const float* z,
  float* const* M_ang_ptrs, float* angular_edges, bool store_edges)
{
  const int g = blockIdx.x * blockDim.x + threadIdx.x;
  if (g >= N) return;
  const int atom = type_order[g];
  const int t1 = type[atom];
  const int g_local = g - type_offsets[t1];
  const int K_A = p.basis_size_angular + 1;
  const int A = (p.L_max + 1) * (p.L_max + 1) - 1;
  const int width = p.num_types * K_A;
  float* M_ang = M_ang_ptrs[t1];

  const int start = NN_sum[atom];
  const int count = NN[atom];

  // Accumulate per-(t2, k, a) in double
  for (int t2_target = 0; t2_target < p.num_types; ++t2_target) {
    for (int k = 0; k < K_A; ++k) {
      double acc[24] = {};
      for (int j = 0; j < count; ++j) {
        const int e = start + j;
        const int t2 = type[NL[e]];
        if (t2 != t2_target) continue;
        const float rx = x[e], ry = y[e], rz = z[e];
        const float d = sqrtf(rx * rx + ry * ry + rz * rz);
        const float rc = 0.5f * (p.rc_angular[t1] + p.rc_angular[t2]);
        const float rcinv = 1.0f / rc;
        float fc, fcp, fn[MAX_NUM_N], fnp[MAX_NUM_N], ylm[NUM_OF_ABC] = {};
        if (store_edges && t2_target == t2 && k == 0) {
          find_fc_and_fcp(rc, rcinv, d, fc, fcp);
          find_fn_and_fnp(p.basis_size_angular, rcinv, d, fc, fcp, fn, fnp);
          const size_t base = size_t(e) * (2 * K_A + 1);
          for (int kk = 0; kk < K_A; ++kk) {
            angular_edges[base + kk] = fn[kk];
            angular_edges[base + K_A + kk] = fnp[kk];
          }
          angular_edges[base + 2 * K_A] = 1.0f / d;
        } else {
          find_fc(rc, rcinv, d, fc);
          find_fn(p.basis_size_angular, rcinv, d, fc, fn);
        }
        accumulate_s(p.L_max, d, rx, ry, rz, fn[k], ylm);
        for (int a = 0; a < A; ++a) acc[a] += double(ylm[a]);
      }
      const int col = t2_target * K_A + k;
      for (int a = 0; a < A; ++a) {
        M_ang[size_t(g_local * A + a) * width + col] = float(acc[a]);
      }
    }
  }
}

static __global__ void init_symmetry_flags(int Nc, int* sym)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < Nc) sym[i] = 1;
}

static __device__ int find_structure_id(int atom, int Nc, const int* Na_sum)
{
  int lo = 0, hi = Nc;
  while (lo + 1 < hi) {
    const int mid = lo + (hi - lo) / 2;
    if (Na_sum[mid] <= atom) lo = mid; else hi = mid;
  }
  return lo;
}

static __global__ void check_reverse_edges_kernel(
  int N, int Nc, const int* Na_sum, const int* NN_sum, const int* NN, const int* NL,
  const float* x, const float* y, const float* z, int* sym, int* rev_edge)
{
  const int atom = blockIdx.x * blockDim.x + threadIdx.x;
  if (atom >= N) return;
  const int s = find_structure_id(atom, Nc, Na_sum);
  for (int j = 0; j < NN[atom]; ++j) {
    const int e = NN_sum[atom] + j, other = NL[e];
    if (other == atom) {
      if (rev_edge) rev_edge[e] = -1;
      continue;
    }
    int lo = NN_sum[other], hi = lo + NN[other];
    const int end = hi;
    while (lo < hi) {
      const int mid = lo + (hi - lo) / 2;
      if (NL[mid] < atom) lo = mid + 1; else hi = mid;
    }
    int count = 0;
    int found_k = -1;
    for (int k = lo; k < end && NL[k] == atom; ++k) {
      const float dx = x[e] + x[k], dy = y[e] + y[k], dz = z[e] + z[k];
      if (dx * dx + dy * dy + dz * dz < 1.0e-8f) {
        ++count;
        found_k = k;
      }
    }
    if (count == 1) {
      if (rev_edge) rev_edge[e] = found_k;
    } else {
      atomicExch(&sym[s], 0);
      if (rev_edge) rev_edge[e] = -1;
    }
  }
}

static __global__ void expand_symmetry_to_atoms(
  int N, int Nc, const int* Na_sum, const int* sym, int* atom_sym)
{
  const int atom = blockIdx.x * blockDim.x + threadIdx.x;
  if (atom < N) atom_sym[atom] = sym[find_structure_id(atom, Nc, Na_sum)];
}

// Build Green's tensors for structures in green_struct_ids
static __global__ void build_greens_long_range_kernel(
  int num_green, const int* green_struct_ids,
  const int* Na, const int* Na_sum, const int* pbc,
  const float* r_x, const float* r_y, const float* r_z,
  const int* k_offsets, const float* kx, const float* ky, const float* kz, const float* G,
  float alpha, float alpha_factor, float two_alpha_over_sqrt_pi, int charge_mode,
  const int* phi_offsets, const int* psi_offsets, const int* vir_offsets,
  float* green_Phi, float* green_Psi, float* green_Vir, bool build_vir)
{
  const int idx = blockIdx.x;
  if (idx >= num_green) return;
  const int nc = green_struct_ids[idx];
  const int na = Na[nc];
  const int N1 = Na_sum[nc];
  const int is_pbc = pbc[nc];
  const int phi_base = phi_offsets[idx];
  const int psi_base = psi_offsets[idx];
  const int vir_base = build_vir ? vir_offsets[idx] : 0;
  const int mat_size = na * na;

  const int k_begin = is_pbc ? k_offsets[nc] : 0;
  const int k_end = is_pbc ? k_offsets[nc + 1] : 0;
  const float alpha_sq = alpha * alpha;

  for (int ij = threadIdx.x; ij < mat_size; ij += blockDim.x) {
    const int i = ij / na;
    const int j = ij % na;
    const float xi = r_x[N1 + i], yi = r_y[N1 + i], zi = r_z[N1 + i];
    const float xj = r_x[N1 + j], yj = r_y[N1 + j], zj = r_z[N1 + j];
    const float dx = xi - xj, dy = yi - yj, dz = zi - zj; // r_i - r_j

    double phi = 0.0;
    double px = 0.0, py = 0.0, pz = 0.0;
    double v0 = 0.0, v1 = 0.0, v2 = 0.0, v3 = 0.0, v4 = 0.0, v5 = 0.0;

    if (is_pbc) {
      for (int k = k_begin; k < k_end; ++k) {
        const float kxv = kx[k], kyv = ky[k], kzv = kz[k], g = G[k];
        const float kr = kxv * dx + kyv * dy + kzv * dz;
        float s, c;
        sincosf(kr, &s, &c);
        const double gc = double(g) * double(c);
        const double gs = double(g) * double(s);
        phi += 2.0 * double(K_C_SP) * gc;
        px += 2.0 * double(K_C_SP) * double(kxv) * gs;
        py += 2.0 * double(K_C_SP) * double(kyv) * gs;
        pz += 2.0 * double(K_C_SP) * double(kzv) * gs;
        if (build_vir) {
          const float ksq = kxv * kxv + kyv * kyv + kzv * kzv;
          const float f = 2.0f * alpha_factor + 2.0f / ksq;
          const double gck = double(K_C_SP) * gc;
          v0 += gck * double(1.0f - f * kxv * kxv);
          v1 += gck * double(1.0f - f * kyv * kyv);
          v2 += gck * double(1.0f - f * kzv * kzv);
          v3 -= gck * double(f * kxv * kyv);
          v4 -= gck * double(f * kyv * kzv);
          v5 -= gck * double(f * kzv * kxv);
        }
      }
      if (charge_mode == 1 && i == j) {
        phi -= double(K_C_SP) * double(two_alpha_over_sqrt_pi);
      }
    } else {
      if (i == j) {
        phi += double(K_C_SP) * double(two_alpha_over_sqrt_pi);
        if (charge_mode == 1) {
          phi -= double(K_C_SP) * double(two_alpha_over_sqrt_pi);
        }
      } else {
        // r12 = r_j - r_i = -dx, -dy, -dz
        const float r12x = -dx, r12y = -dy, r12z = -dz;
        const float d12sq = r12x * r12x + r12y * r12y + r12z * r12z;
        const float d12 = sqrtf(d12sq);
        const float d12inv = 1.0f / d12;
        const float exp_a = expf(-alpha_sq * d12sq);
        const float erf_r = erff(alpha * d12) * d12inv;
        const float f2 = -K_C_SP * (erf_r - two_alpha_over_sqrt_pi * exp_a) / d12sq;
        phi += double(K_C_SP) * double(erf_r);
        px += double(r12x) * double(f2);
        py += double(r12y) * double(f2);
        pz += double(r12z) * double(f2);
        if (build_vir) {
          v0 -= 0.5 * double(r12x) * double(r12x) * double(f2);
          v1 -= 0.5 * double(r12y) * double(r12y) * double(f2);
          v2 -= 0.5 * double(r12z) * double(r12z) * double(f2);
          v3 -= 0.5 * double(r12x) * double(r12y) * double(f2);
          v4 -= 0.5 * double(r12y) * double(r12z) * double(f2);
          v5 -= 0.5 * double(r12z) * double(r12x) * double(f2);
        }
      }
    }

    green_Phi[phi_base + ij] = float(phi);
    green_Psi[psi_base + 0 * mat_size + ij] = float(px);
    green_Psi[psi_base + 1 * mat_size + ij] = float(py);
    green_Psi[psi_base + 2 * mat_size + ij] = float(pz);
    if (build_vir) {
      green_Vir[vir_base + 0 * mat_size + ij] = float(v0);
      green_Vir[vir_base + 1 * mat_size + ij] = float(v1);
      green_Vir[vir_base + 2 * mat_size + ij] = float(v2);
      green_Vir[vir_base + 3 * mat_size + ij] = float(v3);
      green_Vir[vir_base + 4 * mat_size + ij] = float(v4);
      green_Vir[vir_base + 5 * mat_size + ij] = float(v5);
    }
  }
}

static __global__ void add_greens_real_space_edges_kernel(
  int num_green, const int* green_struct_ids,
  const int* Na, const int* Na_sum, const int* NN_sum, const int* NN, const int* NL,
  const float* x12, const float* y12, const float* z12,
  float alpha, float two_alpha_over_sqrt_pi,
  const int* phi_offsets, const int* psi_offsets, const int* vir_offsets,
  float* green_Phi, float* green_Psi, float* green_Vir, bool build_vir)
{
  const int idx = blockIdx.x;
  if (idx >= num_green) return;
  const int nc = green_struct_ids[idx];
  const int na = Na[nc];
  const int N1 = Na_sum[nc];
  const int phi_base = phi_offsets[idx];
  const int psi_base = psi_offsets[idx];
  const int vir_base = build_vir ? vir_offsets[idx] : 0;
  const int mat_size = na * na;

  for (int i = threadIdx.x; i < na; i += blockDim.x) {
    const int atom = N1 + i;
    const int start = NN_sum[atom];
    const int count = NN[atom];
    for (int m = 0; m < count; ++m) {
      const int e = start + m;
      const int j = NL[e] - N1;
      const float rx = x12[e], ry = y12[e], rz = z12[e];
      const float d = sqrtf(rx * rx + ry * ry + rz * rz);
      const float inv = 1.0f / d;
      const float er = erfcf(alpha * d) * inv;
      const float f2 = (er + two_alpha_over_sqrt_pi * expf(-alpha * alpha * d * d)) *
        (-0.5f * K_C_SP) * inv * inv;
      const float fx = rx * f2, fy = ry * f2, fz = rz * f2;

      atomicAdd(&green_Phi[phi_base + i * na + j], K_C_SP * er);
      atomicAdd(&green_Psi[psi_base + 0 * mat_size + i * na + j], fx);
      atomicAdd(&green_Psi[psi_base + 1 * mat_size + i * na + j], fy);
      atomicAdd(&green_Psi[psi_base + 2 * mat_size + i * na + j], fz);
      atomicAdd(&green_Psi[psi_base + 0 * mat_size + j * na + i], -fx);
      atomicAdd(&green_Psi[psi_base + 1 * mat_size + j * na + i], -fy);
      atomicAdd(&green_Psi[psi_base + 2 * mat_size + j * na + i], -fz);
      if (build_vir) {
        atomicAdd(&green_Vir[vir_base + 0 * mat_size + i * na + j], -rx * fx);
        atomicAdd(&green_Vir[vir_base + 1 * mat_size + i * na + j], -ry * fy);
        atomicAdd(&green_Vir[vir_base + 2 * mat_size + i * na + j], -rz * fz);
        atomicAdd(&green_Vir[vir_base + 3 * mat_size + i * na + j], -rx * fy);
        atomicAdd(&green_Vir[vir_base + 4 * mat_size + i * na + j], -ry * fz);
        atomicAdd(&green_Vir[vir_base + 5 * mat_size + i * na + j], -rz * fx);
      }
    }
  }
}

// ============================================================================
// 2. Parameter packing kernel (gpu_population -> candidate-minor buffers)
// ============================================================================

static __global__ void pack_candidates_kernel(
  int B, FastKernelSpec p, const float* pop,
  float* C_rad_packed, float* C_ang_packed,
  float* C_rad_cm, float* C_ang_cm,
  float* ann_W0, float* ann_b0, float* ann_W1, float* ann_b1, float* ann_W2, float* ann_b2)
{
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = B * p.number_of_variables;
  if (tid >= total) return;
  const int cand = tid / p.number_of_variables;
  const int v = tid % p.number_of_variables;
  const float val = pop[tid];

  if (v < p.number_of_variables_ann) {
    const int per_type = p.one_ann_no_bias;
    const int t = v / per_type;
    if (t < p.num_types) {
      const int rem = v % per_type;
      const int w0_sz = p.num_neurons1 * p.dim;
      if (rem < w0_sz) {
        // [t, cand, neu1, dim] -> col-major [dim, neu1] per (t, cand)
        const int n = rem / p.dim;
        const int d = rem % p.dim;
        ann_W0[((size_t(t) * B + cand) * p.num_neurons1 + n) * p.dim + d] = val;
      } else if (rem < w0_sz + p.num_neurons1) {
        ann_b0[(size_t(t) * B + cand) * p.num_neurons1 + (rem - w0_sz)] = val;
      } else if (p.num_hidden_layers == 1) {
        const int n_out = p.is_charge ? 2 : 1;
        const int w1_rem = rem - w0_sz - p.num_neurons1;
        const int out_idx = w1_rem / p.num_neurons1;
        const int neu_idx = w1_rem % p.num_neurons1;
        // [t, cand, out, neu1]
        ann_W1[((size_t(t) * B + cand) * n_out + out_idx) * p.num_neurons1 + neu_idx] = val;
      } else {
        const int r2 = rem - w0_sz - p.num_neurons1;
        const int w1_sz = p.num_neurons1 * p.num_neurons2;
        if (r2 < w1_sz) {
          const int n2 = r2 / p.num_neurons1;
          const int m1 = r2 % p.num_neurons1;
          // [t, cand, n2, m1] -> col-major [neu1, neu2] per (t, cand)
          ann_W1[((size_t(t) * B + cand) * p.num_neurons2 + n2) * p.num_neurons1 + m1] = val;
        } else if (r2 < w1_sz + p.num_neurons2) {
          ann_b1[(size_t(t) * B + cand) * p.num_neurons2 + (r2 - w1_sz)] = val;
        } else {
          ann_W2[(size_t(t) * B + cand) * p.num_neurons2 + (r2 - w1_sz - p.num_neurons2)] = val;
        }
      }
    } else {
      // global bias (and sqrt_epsilon_inf for charge)
      const int g_off = v - p.num_types * per_type;
      if (p.num_hidden_layers == 2) {
        if (g_off == 0) ann_b2[cand] = val;
      } else if (p.is_charge) {
        if (g_off == 1) ann_b1[cand] = val; // g_off==0 is sqrt_epsilon_inf
      } else {
        if (g_off == 0) ann_b1[cand] = val;
      }
    }
    return;
  }

  const int cv = v - p.number_of_variables_ann;
  if (cv < p.num_c_radial) {
    const int K_R = p.basis_size_radial + 1;
    const int N_R = p.n_max_radial + 1;
    const int stride_pair = N_R * K_R;
    const int pair = cv / stride_pair;
    const int rem = cv % stride_pair;
    const int n = rem / K_R;
    const int k = rem % K_R;
    const int t1 = pair / p.num_types;
    const int t2 = pair % p.num_types;
    // C_rad_packed[t1] is row-major [T*K_R, N_R * B] -> col = n*B + cand
    const size_t t_stride = size_t(p.num_types * K_R) * size_t(N_R * B);
    C_rad_packed[size_t(t1) * t_stride + size_t(t2 * K_R + k) * (N_R * B) + n * B + cand] = val;
    // C_rad_cm: [pair, n, k, B]
    C_rad_cm[size_t(cv) * B + cand] = val;
  } else {
    const int av = cv - p.num_c_radial;
    const int K_A = p.basis_size_angular + 1;
    const int N_A = p.n_max_angular + 1;
    const int stride_pair = N_A * K_A;
    const int pair = av / stride_pair;
    const int rem = av % stride_pair;
    const int n = rem / K_A;
    const int k = rem % K_A;
    const int t1 = pair / p.num_types;
    const int t2 = pair % p.num_types;
    const size_t t_stride = size_t(p.num_types * K_A) * size_t(N_A * B);
    C_ang_packed[size_t(t1) * t_stride + size_t(t2 * K_A + k) * (N_A * B) + n * B + cand] = val;
    C_ang_cm[size_t(av) * B + cand] = val;
  }
}

static __global__ void pack_ann_only_kernel(
  int B, FastKernelSpec p, const float* pop,
  float* ann_W0, float* ann_b0, float* ann_W1, float* ann_b1, float* ann_W2, float* ann_b2)
{
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int ann_vars = p.number_of_variables_ann;
  const int total = B * ann_vars;
  if (tid >= total) return;
  const int cand = tid / ann_vars;
  const int v = tid % ann_vars;
  const float val = pop[size_t(cand) * p.number_of_variables + v];

  const int per_type = p.one_ann_no_bias;
  const int t = v / per_type;
  if (t < p.num_types) {
    const int rem = v % per_type;
    const int w0_sz = p.num_neurons1 * p.dim;
    if (rem < w0_sz) {
      const int n = rem / p.dim;
      const int d = rem % p.dim;
      ann_W0[((size_t(t) * B + cand) * p.num_neurons1 + n) * p.dim + d] = val;
    } else if (rem < w0_sz + p.num_neurons1) {
      ann_b0[(size_t(t) * B + cand) * p.num_neurons1 + (rem - w0_sz)] = val;
    } else if (p.num_hidden_layers == 1) {
      const int n_out = p.is_charge ? 2 : 1;
      const int w1_rem = rem - w0_sz - p.num_neurons1;
      const int out_idx = w1_rem / p.num_neurons1;
      const int neu_idx = w1_rem % p.num_neurons1;
      ann_W1[((size_t(t) * B + cand) * n_out + out_idx) * p.num_neurons1 + neu_idx] = val;
    } else {
      const int r2 = rem - w0_sz - p.num_neurons1;
      const int w1_sz = p.num_neurons1 * p.num_neurons2;
      if (r2 < w1_sz) {
        const int n2 = r2 / p.num_neurons1;
        const int m1 = r2 % p.num_neurons1;
        ann_W1[((size_t(t) * B + cand) * p.num_neurons2 + n2) * p.num_neurons1 + m1] = val;
      } else if (r2 < w1_sz + p.num_neurons2) {
        ann_b1[(size_t(t) * B + cand) * p.num_neurons2 + (r2 - w1_sz)] = val;
      } else {
        ann_W2[(size_t(t) * B + cand) * p.num_neurons2 + (r2 - w1_sz - p.num_neurons2)] = val;
      }
    }
  } else {
    const int g_off = v - p.num_types * per_type;
    if (p.num_hidden_layers == 2) {
      if (g_off == 0) ann_b2[cand] = val;
    } else if (p.is_charge) {
      if (g_off == 1) ann_b1[cand] = val;
    } else {
      if (g_off == 0) ann_b1[cand] = val;
    }
  }
}

// ============================================================================
// 3. Descriptor scaling + angular invariants (candidate-parallel warps)
// ============================================================================

template <int L>
static __global__ void descriptors_from_angular_sums_batched(
  int N, int B, FastKernelSpec p,
  const int* type_order, const float* Q_rad, const float* S_ang,
  const float* q_scaler, const float* temperature, float* Q_scaled)
{
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int g = blockIdx.x * 4 + warp;
  const int p0 = blockIdx.y * 32;
  const int cand = p0 + lane;
  if (g >= N || cand >= B) return;

  const int N_R = p.n_max_radial + 1;
  const int N_A = p.n_max_angular + 1;
  constexpr int A = (L + 1) * (L + 1) - 1;

  // Scale radial descriptors
  for (int n = 0; n < N_R; ++n) {
    const float qv = Q_rad[(size_t(g) * N_R + n) * B + cand];
    Q_scaled[(size_t(g) * p.dim + n) * B + cand] = qv * q_scaler[n];
  }

  // Compute angular invariants per n
  for (int n = 0; n < N_A; ++n) {
    float s[A];
    #pragma unroll
    for (int a = 0; a < A; ++a) {
      s[a] = S_ang[((size_t(g) * A + a) * N_A + n) * B + cand];
    }
    float q[14] = {};
    find_q(L, p.has_q_222, p.has_q_1111, p.has_q_112,
      (L >= 3) && p.has_q_123, (L >= 3) && p.has_q_233, (L >= 4) && p.has_q_134,
      1, 0, s, q);
    for (int l = 0; l < p.num_L; ++l) {
      const int d = N_R + l * N_A + n;
      Q_scaled[(size_t(g) * p.dim + d) * B + cand] = q[l] * q_scaler[d];
    }
  }

  if (p.has_temperature) {
    const int atom = type_order[g];
    const int d = p.dim - 1;
    Q_scaled[(size_t(g) * p.dim + d) * B + cand] = temperature[atom] * q_scaler[d];
  }
}

// ============================================================================
// 4. cuBLAS Batched ANN (0-stack shared-memory transpose + GEMM + activation)
// ============================================================================

static __global__ void transpose_Q_to_cm_kernel(
  int g0, int nt, int ld_nt, int B, int dim,
  const float* Q_scaled, float* Q_cm_t)
{
  __shared__ float sh[32][33];
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int d = blockIdx.z;
  const int g_base = blockIdx.x * 32;
  const int c_base = blockIdx.y * 32;

  #pragma unroll
  for (int i = 0; i < 32; i += 8) {
    const int g_loc = g_base + ty + i;
    const int cand = c_base + tx;
    if (g_loc < nt && cand < B) {
      sh[ty + i][tx] = Q_scaled[(size_t(g0 + g_loc) * dim + d) * B + cand];
    }
  }
  __syncthreads();

  #pragma unroll
  for (int i = 0; i < 32; i += 8) {
    const int g_loc = g_base + tx;
    const int cand = c_base + ty + i;
    if (g_loc < nt && cand < B) {
      Q_cm_t[(size_t(cand) * dim + d) * ld_nt + g_loc] = sh[tx][ty + i];
    }
  }
}

static __global__ void transpose_Fp_from_cm_kernel(
  int g0, int nt, int ld_nt, int B, int dim,
  const float* q_scaler, const float* Fp_cm_t, float* Fp_out)
{
  __shared__ float sh[32][33];
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int d = blockIdx.z;
  const int g_base = blockIdx.x * 32;
  const int c_base = blockIdx.y * 32;

  #pragma unroll
  for (int i = 0; i < 32; i += 8) {
    const int g_loc = g_base + tx;
    const int cand = c_base + ty + i;
    if (g_loc < nt && cand < B) {
      sh[ty + i][tx] = Fp_cm_t[(size_t(cand) * dim + d) * ld_nt + g_loc];
    }
  }
  __syncthreads();

  const float qs = q_scaler[d];
  #pragma unroll
  for (int i = 0; i < 32; i += 8) {
    const int g_loc = g_base + ty + i;
    const int cand = c_base + tx;
    if (g_loc < nt && cand < B) {
      Fp_out[(size_t(g0 + g_loc) * dim + d) * B + cand] = sh[tx][ty + i] * qs;
    }
  }
}

static __global__ void ann_act_one_layer_batched(
  int g0, int nt, int ld_nt, int B, int neu1, bool is_charge,
  const int* type_order,
  const float* b0_t, const float* W1_t, const float* b1,
  float* Z1_t, float* dq_dZ1_t,
  double* energy, float* charge_out)
{
  const int g_local = blockIdx.x * blockDim.x + threadIdx.x;
  const int cand = blockIdx.y;
  if (g_local >= nt || cand >= B) return;

  const int atom = type_order[g0 + g_local];
  const int n_out = is_charge ? 2 : 1;
  const float* b0_c = b0_t + size_t(cand) * neu1;
  const float* W1_c = W1_t + size_t(cand) * n_out * neu1;
  float* Z1_c = Z1_t + size_t(cand) * neu1 * ld_nt;
  float* dq_c = is_charge ? (dq_dZ1_t + size_t(cand) * neu1 * ld_nt) : nullptr;

  float E = 0.0f;
  float chg = 0.0f;
  for (int n = 0; n < neu1; ++n) {
    const size_t idx = size_t(n) * ld_nt + g_local;
    const float x1 = tanhf(Z1_c[idx] - b0_c[n]);
    const float tanh_der = 1.0f - x1 * x1;
    const float w1_e = W1_c[n];
    E += w1_e * x1;
    Z1_c[idx] = w1_e * tanh_der;
    if (is_charge) {
      const float w1_q = W1_c[neu1 + n];
      chg += w1_q * x1;
      dq_c[idx] = w1_q * tanh_der;
    }
  }
  E -= b1[cand];
  energy[size_t(atom) * B + cand] = double(E);
  if (is_charge) charge_out[size_t(atom) * B + cand] = chg;
}

static __global__ void ann_act_tanh_bias_batched(
  int nt, int ld_nt, int B, int neu1,
  const float* b0_t, const float* Z1_t, float* X1_t)
{
  const int g_local = blockIdx.x * blockDim.x + threadIdx.x;
  const int cand = blockIdx.y;
  if (g_local >= nt || cand >= B) return;

  const float* b0_c = b0_t + size_t(cand) * neu1;
  const float* Z1_c = Z1_t + size_t(cand) * neu1 * ld_nt;
  float* X1_c = X1_t + size_t(cand) * neu1 * ld_nt;
  for (int n = 0; n < neu1; ++n) {
    const size_t idx = size_t(n) * ld_nt + g_local;
    X1_c[idx] = tanhf(Z1_c[idx] - b0_c[n]);
  }
}

static __global__ void ann_act_2layer_out_batched(
  int g0, int nt, int ld_nt, int B, int neu2,
  const int* type_order,
  const float* b1_t, const float* W2_t, const float* b2,
  float* Z2_t, double* energy)
{
  const int g_local = blockIdx.x * blockDim.x + threadIdx.x;
  const int cand = blockIdx.y;
  if (g_local >= nt || cand >= B) return;

  const int atom = type_order[g0 + g_local];
  const float* b1_c = b1_t + size_t(cand) * neu2;
  const float* W2_c = W2_t + size_t(cand) * neu2;
  float* Z2_c = Z2_t + size_t(cand) * neu2 * ld_nt;

  float E = 0.0f;
  for (int n = 0; n < neu2; ++n) {
    const size_t idx = size_t(n) * ld_nt + g_local;
    const float x2 = tanhf(Z2_c[idx] - b1_c[n]);
    const float w2n = W2_c[n];
    E += w2n * x2;
    Z2_c[idx] = w2n * (1.0f - x2 * x2);
  }
  E -= b2[cand];
  energy[size_t(atom) * B + cand] = double(E);
}

static __global__ void ann_mul_tanh_deriv_batched(
  int nt, int ld_nt, int B, int neu1,
  const float* X1_t, float* dE_dX1_t)
{
  const int g_local = blockIdx.x * blockDim.x + threadIdx.x;
  const int cand = blockIdx.y;
  if (g_local >= nt || cand >= B) return;

  const float* X1_c = X1_t + size_t(cand) * neu1 * ld_nt;
  float* dE_c = dE_dX1_t + size_t(cand) * neu1 * ld_nt;
  for (int n = 0; n < neu1; ++n) {
    const size_t idx = size_t(n) * ld_nt + g_local;
    const float x1 = X1_c[idx];
    dE_c[idx] *= (1.0f - x1 * x1);
  }
}

// ============================================================================
// 5. Fused Green's Tensor Electrostatics (charge_shift + E + F + V + D_centered)
// ============================================================================

static __global__ void apply_greens_electrostatics_batched(
  int num_green, int B, const int* green_struct_ids,
  const int* Na, const int* Na_sum, const float* charge_ref,
  const int* phi_offsets, const int* psi_offsets, const int* vir_offsets,
  const float* green_Phi, const float* green_Psi, const float* green_Vir, bool has_vir,
  const float* charge_raw, float* charge_shifted,
  float* D_real, double* elec_energy, float* elec_virial, float* force)
{
  const int idx = blockIdx.x;
  if (idx >= num_green) return;
  const int nc = green_struct_ids[idx];
  const int na = Na[nc];
  const int N1 = Na_sum[nc];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int cand = blockIdx.y * 32 + lane;
  const bool valid_cand = cand < B;

  extern __shared__ float smem[];
  float* sh_q = smem; // [na * 32]
  float* sh_reduce = smem + na * 32; // [4 * 32] floats (or 64 doubles)
  double* sh_red_d = reinterpret_cast<double*>(sh_reduce);

  // Step 1: sum raw charge
  float q_sum = 0.0f;
  if (valid_cand) {
    for (int i = warp; i < na; i += 4) {
      q_sum += charge_raw[size_t(N1 + i) * B + cand];
    }
  }
  sh_reduce[warp * 32 + lane] = q_sum;
  __syncthreads();
  if (warp == 0 && valid_cand) {
    const float tot = sh_reduce[0 * 32 + lane] + sh_reduce[1 * 32 + lane] +
                      sh_reduce[2 * 32 + lane] + sh_reduce[3 * 32 + lane];
    sh_reduce[lane] = (charge_ref[nc] - tot) / float(na);
  }
  __syncthreads();
  const float shift = sh_reduce[lane];

  if (valid_cand) {
    for (int i = warp; i < na; i += 4) {
      const float qs = charge_raw[size_t(N1 + i) * B + cand] + shift;
      sh_q[i * 32 + lane] = qs;
      if (charge_shifted) charge_shifted[size_t(N1 + i) * B + cand] = qs;
    }
  }
  __syncthreads();

  const int phi_base = phi_offsets[idx];
  const int psi_base = psi_offsets[idx];
  const int vir_base = has_vir ? vir_offsets[idx] : 0;
  const int mat_size = na * na;

  double e_acc = 0.0;
  float d_acc = 0.0f;
  float v_acc[6] = {};

  if (valid_cand) {
    for (int i = warp; i < na; i += 4) {
      float d_i = 0.0f, fx_i = 0.0f, fy_i = 0.0f, fz_i = 0.0f;
      float v0_i = 0.0f, v1_i = 0.0f, v2_i = 0.0f, v3_i = 0.0f, v4_i = 0.0f, v5_i = 0.0f;
      const int row_phi = phi_base + i * na;
      const int row_px = psi_base + 0 * mat_size + i * na;
      const int row_py = psi_base + 1 * mat_size + i * na;
      const int row_pz = psi_base + 2 * mat_size + i * na;
      for (int j = 0; j < na; ++j) {
        const float qj = sh_q[j * 32 + lane];
        d_i += green_Phi[row_phi + j] * qj;
        fx_i += green_Psi[row_px + j] * qj;
        fy_i += green_Psi[row_py + j] * qj;
        fz_i += green_Psi[row_pz + j] * qj;
        if (has_vir) {
          v0_i += green_Vir[vir_base + 0 * mat_size + i * na + j] * qj;
          v1_i += green_Vir[vir_base + 1 * mat_size + i * na + j] * qj;
          v2_i += green_Vir[vir_base + 2 * mat_size + i * na + j] * qj;
          v3_i += green_Vir[vir_base + 3 * mat_size + i * na + j] * qj;
          v4_i += green_Vir[vir_base + 4 * mat_size + i * na + j] * qj;
          v5_i += green_Vir[vir_base + 5 * mat_size + i * na + j] * qj;
        }
      }
      const float qi = sh_q[i * 32 + lane];
      D_real[size_t(N1 + i) * B + cand] = d_i;
      d_acc += d_i;
      e_acc += 0.5 * double(qi) * double(d_i);
      force[(size_t(N1 + i) * 3 + 0) * B + cand] += qi * fx_i;
      force[(size_t(N1 + i) * 3 + 1) * B + cand] += qi * fy_i;
      force[(size_t(N1 + i) * 3 + 2) * B + cand] += qi * fz_i;
      if (has_vir) {
        v_acc[0] += qi * v0_i;
        v_acc[1] += qi * v1_i;
        v_acc[2] += qi * v2_i;
        v_acc[3] += qi * v3_i;
        v_acc[4] += qi * v4_i;
        v_acc[5] += qi * v5_i;
      }
    }
  }

  // Reduce d_acc across 4 warps
  sh_reduce[warp * 32 + lane] = d_acc;
  __syncthreads();
  if (warp == 0 && valid_cand) {
    const float tot_d = sh_reduce[0 * 32 + lane] + sh_reduce[1 * 32 + lane] +
                        sh_reduce[2 * 32 + lane] + sh_reduce[3 * 32 + lane];
    sh_reduce[lane] = tot_d / float(na);
  }
  __syncthreads();
  const float mean_d = sh_reduce[lane];

  if (valid_cand) {
    for (int i = warp; i < na; i += 4) {
      D_real[size_t(N1 + i) * B + cand] -= mean_d;
    }
  }
  __syncthreads();

  // Reduce e_acc in double
  sh_red_d[warp * 32 + lane] = e_acc;
  __syncthreads();
  if (warp == 0 && valid_cand) {
    elec_energy[size_t(nc) * B + cand] =
      sh_red_d[0 * 32 + lane] + sh_red_d[1 * 32 + lane] +
      sh_red_d[2 * 32 + lane] + sh_red_d[3 * 32 + lane];
  }
  if (has_vir) {
    for (int d = 0; d < 6; ++d) {
      __syncthreads();
      sh_reduce[warp * 32 + lane] = v_acc[d];
      __syncthreads();
      if (warp == 0 && valid_cand) {
        elec_virial[(size_t(nc) * 6 + d) * B + cand] =
          sh_reduce[0 * 32 + lane] + sh_reduce[1 * 32 + lane] +
          sh_reduce[2 * 32 + lane] + sh_reduce[3 * 32 + lane];
      }
    }
  }
}

// ============================================================================
// 5b. Fallback electrostatics for structures with Na > green_max_na
// ============================================================================

static __global__ void fallback_charge_shift_kernel(
  int num_fb, int B, const int* fb_ids, const int* Na, const int* Na_sum,
  const float* charge_ref, const float* charge_raw, float* charge_shifted)
{
  const int idx = blockIdx.x;
  if (idx >= num_fb) return;
  const int nc = fb_ids[idx];
  const int na = Na[nc], N1 = Na_sum[nc];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int cand = blockIdx.y * 32 + lane;
  const bool valid = cand < B;
  __shared__ float sh_red[4 * 32];
  float sum = 0.0f;
  if (valid) {
    for (int i = warp; i < na; i += 4) sum += charge_raw[size_t(N1 + i) * B + cand];
  }
  sh_red[warp * 32 + lane] = sum;
  __syncthreads();
  if (warp == 0 && valid) {
    const float tot = sh_red[0 * 32 + lane] + sh_red[1 * 32 + lane] + sh_red[2 * 32 + lane] + sh_red[3 * 32 + lane];
    sh_red[lane] = (charge_ref[nc] - tot) / float(na);
  }
  __syncthreads();
  const float shift = sh_red[lane];
  if (valid) {
    for (int i = warp; i < na; i += 4) {
      charge_shifted[size_t(N1 + i) * B + cand] = charge_raw[size_t(N1 + i) * B + cand] + shift;
    }
  }
}

static __global__ void fallback_structure_factor_kernel(
  int num_fb, int B, const int* fb_ids, const int* Na, const int* Na_sum, const int* pbc,
  const float* charge_shifted, const float* rx, const float* ry, const float* rz,
  const int* k_offsets, const float* kx, const float* ky, const float* kz,
  float* S_real, float* S_imag)
{
  const int idx = blockIdx.x;
  if (idx >= num_fb) return;
  const int nc = fb_ids[idx];
  if (!pbc[nc]) return;
  const int N1 = Na_sum[nc], N2 = N1 + Na[nc];
  const int k0 = k_offsets[nc], k1 = k_offsets[nc + 1];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int cand = blockIdx.y * 32 + lane;
  const bool valid = cand < B;
  for (int k = k0 + warp; k < k1; k += 4) {
    const float kxv = kx[k], kyv = ky[k], kzv = kz[k];
    float sr = 0.0f, si = 0.0f;
    if (valid) {
      for (int n = N1; n < N2; ++n) {
        float s, c;
        sincosf(kxv * rx[n] + kyv * ry[n] + kzv * rz[n], &s, &c);
        const float q = charge_shifted[size_t(n) * B + cand];
        sr += q * c;
        si -= q * s;
      }
      S_real[size_t(k) * B + cand] = sr;
      S_imag[size_t(k) * B + cand] = si;
    }
  }
}

static __global__ void fallback_reciprocal_totals_kernel(
  int num_fb, int B, const int* fb_ids, float alpha_factor, const int* pbc,
  const int* k_offsets, const float* kx, const float* ky, const float* kz, const float* G,
  const float* S_real, const float* S_imag, double* elec_energy, float* elec_virial)
{
  const int idx = blockIdx.x;
  if (idx >= num_fb) return;
  const int nc = fb_ids[idx];
  const int cand = blockIdx.y * 32 + (threadIdx.x & 31);
  if (cand >= B || !pbc[nc]) return;
  double e = 0.0;
  float v[6] = {};
  for (int k = k_offsets[nc]; k < k_offsets[nc + 1]; ++k) {
    const float x = kx[k], y = ky[k], z = kz[k], g = G[k];
    const float f = 2.0f * alpha_factor + 2.0f / (x * x + y * y + z * z);
    const float sr = S_real[size_t(k) * B + cand], si = S_imag[size_t(k) * B + cand];
    const float gss = g * (sr * sr + si * si);
    e += double(gss);
    v[0] += gss * (1.0f - f * x * x);
    v[1] += gss * (1.0f - f * y * y);
    v[2] += gss * (1.0f - f * z * z);
    v[3] -= gss * (f * x * y);
    v[4] -= gss * (f * y * z);
    v[5] -= gss * (f * z * x);
  }
  elec_energy[size_t(nc) * B + cand] = K_C_SP * e;
  for (int d = 0; d < 6; ++d) elec_virial[(size_t(nc) * 6 + d) * B + cand] = K_C_SP * v[d];
}

static __global__ void fallback_long_range_atoms_kernel(
  int num_fb, int B, const int* fb_ids,
  float alpha, float two_alpha_over_sqrt_pi,
  const int* Na, const int* Na_sum, const int* pbc,
  const float* rx, const float* ry, const float* rz,
  const int* k_offsets, const float* kx, const float* ky, const float* kz, const float* G,
  const float* S_real, const float* S_imag, const float* charge_shifted,
  float* D_real, float* force, double* elec_energy, float* elec_virial)
{
  const int idx = blockIdx.x;
  if (idx >= num_fb) return;
  const int nc = fb_ids[idx];
  const int na = Na[nc], N1 = Na_sum[nc], N2 = N1 + na;
  const int is_pbc = pbc[nc];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int cand = blockIdx.y * 32 + lane;
  const bool valid = cand < B;

  if (is_pbc) {
    const int k0 = k_offsets[nc], k1 = k_offsets[nc + 1];
    for (int n = N1 + warp; n < N2; n += 4) {
      if (!valid) continue;
      const float x = rx[n], y = ry[n], z = rz[n];
      float fx = 0.0f, fy = 0.0f, fz = 0.0f, d = 0.0f;
      for (int k = k0; k < k1; ++k) {
        const float kxv = kx[k], kyv = ky[k], kzv = kz[k], g = G[k];
        float s, c;
        sincosf(kxv * x + kyv * y + kzv * z, &s, &c);
        const float sr = S_real[size_t(k) * B + cand], si = S_imag[size_t(k) * B + cand];
        const float imag = g * (sr * s + si * c);
        d += g * (sr * c - si * s);
        fx += kxv * imag; fy += kyv * imag; fz += kzv * imag;
      }
      D_real[size_t(n) * B + cand] = 2.0f * K_C_SP * d;
      const float qf = 2.0f * K_C_SP * charge_shifted[size_t(n) * B + cand];
      force[(size_t(n) * 3 + 0) * B + cand] += qf * fx;
      force[(size_t(n) * 3 + 1) * B + cand] += qf * fy;
      force[(size_t(n) * 3 + 2) * B + cand] += qf * fz;
    }
  } else {
    const float alpha_sq = alpha * alpha;
    __shared__ double sh_e[4 * 32];
    __shared__ float sh_v[4 * 32];
    double e_sum = 0.0;
    float v_sum[6] = {};
    for (int n = N1 + warp; n < N2; n += 4) {
      if (!valid) continue;
      const float x = rx[n], y = ry[n], z = rz[n];
      const float q1 = charge_shifted[size_t(n) * B + cand];
      double en = 0.5 * double(q1) * double(q1) * double(two_alpha_over_sqrt_pi);
      float d = q1 * two_alpha_over_sqrt_pi, fx = 0.0f, fy = 0.0f, fz = 0.0f;
      for (int n2 = N1; n2 < N2; ++n2) {
        if (n2 == n) continue;
        const float x12 = rx[n2] - x, y12 = ry[n2] - y, z12 = rz[n2] - z;
        const float d12sq = x12 * x12 + y12 * y12 + z12 * z12;
        const float d12 = sqrtf(d12sq), inv = 1.0f / d12;
        const float erf_r = erff(alpha * d12) * inv;
        const float exp_a = expf(-alpha_sq * d12sq);
        const float q2 = charge_shifted[size_t(n2) * B + cand];
        const float qq = q1 * q2;
        const float f2 = -K_C_SP * qq * (erf_r - two_alpha_over_sqrt_pi * exp_a) / d12sq;
        const float f12x = x12 * f2, f12y = y12 * f2, f12z = z12 * f2;
        en += 0.5 * double(qq) * double(erf_r);
        d += q2 * erf_r;
        fx += f12x; fy += f12y; fz += f12z;
        v_sum[0] -= 0.5f * x12 * f12x; v_sum[1] -= 0.5f * y12 * f12y; v_sum[2] -= 0.5f * z12 * f12z;
        v_sum[3] -= 0.5f * x12 * f12y; v_sum[4] -= 0.5f * y12 * f12z; v_sum[5] -= 0.5f * z12 * f12x;
      }
      e_sum += K_C_SP * en;
      D_real[size_t(n) * B + cand] = K_C_SP * d;
      force[(size_t(n) * 3 + 0) * B + cand] += fx;
      force[(size_t(n) * 3 + 1) * B + cand] += fy;
      force[(size_t(n) * 3 + 2) * B + cand] += fz;
    }
    sh_e[warp * 32 + lane] = e_sum;
    __syncthreads();
    if (warp == 0 && valid) {
      elec_energy[size_t(nc) * B + cand] =
        sh_e[0 * 32 + lane] + sh_e[1 * 32 + lane] + sh_e[2 * 32 + lane] + sh_e[3 * 32 + lane];
    }
    for (int d = 0; d < 6; ++d) {
      __syncthreads();
      sh_v[warp * 32 + lane] = v_sum[d];
      __syncthreads();
      if (warp == 0 && valid) {
        elec_virial[(size_t(nc) * 6 + d) * B + cand] =
          sh_v[0 * 32 + lane] + sh_v[1 * 32 + lane] + sh_v[2 * 32 + lane] + sh_v[3 * 32 + lane];
      }
    }
  }
}

static __global__ void fallback_real_space_and_dmean_kernel(
  int num_fb, int B, const int* fb_ids, int charge_mode, float two_alpha_over_sqrt_pi,
  const int* Na, const int* Na_sum, const int* NN_sum, const int* NN, const int* NL,
  const float* x12, const float* y12, const float* z12, const float* erfc_r, const float* f2_coeff,
  const float* charge_shifted, float* D_real, float* force, double* elec_energy, float* elec_virial)
{
  const int idx = blockIdx.x;
  if (idx >= num_fb) return;
  const int nc = fb_ids[idx];
  const int na = Na[nc], N1 = Na_sum[nc], N2 = N1 + na;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int cand = blockIdx.y * 32 + lane;
  const bool valid = cand < B;
  __shared__ double sh_e[4 * 32];
  __shared__ float sh_f[4 * 32];
  double e_sum = 0.0;
  float v_sum[6] = {};
  float d_tot = 0.0f;

  if (charge_mode == 1 && valid) {
    for (int n = N1 + warp; n < N2; n += 4) {
      const float q1 = charge_shifted[size_t(n) * B + cand];
      double sp = -0.5 * double(two_alpha_over_sqrt_pi) * double(q1) * double(q1);
      float dr = -q1 * two_alpha_over_sqrt_pi;
      float cx = 0.0f, cy = 0.0f, cz = 0.0f;
      for (int m = 0; m < NN[n]; ++m) {
        const int e = NN_sum[n] + m, n2 = NL[e];
        const float q2 = charge_shifted[size_t(n2) * B + cand], qq = q1 * q2;
        const float er = erfc_r[e], f2 = f2_coeff[e] * qq;
        const float rx = x12[e], ry = y12[e], rz = z12[e];
        const float fx = rx * f2, fy = ry * f2, fz = rz * f2;
        dr += q2 * er;
        sp += 0.5 * double(qq) * double(er);
        cx += fx; cy += fy; cz += fz;
        atomicAdd(&force[(size_t(n2) * 3 + 0) * B + cand], -fx);
        atomicAdd(&force[(size_t(n2) * 3 + 1) * B + cand], -fy);
        atomicAdd(&force[(size_t(n2) * 3 + 2) * B + cand], -fz);
        v_sum[0] -= rx * fx; v_sum[1] -= ry * fy; v_sum[2] -= rz * fz;
        v_sum[3] -= rx * fy; v_sum[4] -= ry * fz; v_sum[5] -= rz * fx;
      }
      atomicAdd(&force[(size_t(n) * 3 + 0) * B + cand], cx);
      atomicAdd(&force[(size_t(n) * 3 + 1) * B + cand], cy);
      atomicAdd(&force[(size_t(n) * 3 + 2) * B + cand], cz);
      const float d_new = D_real[size_t(n) * B + cand] + K_C_SP * dr;
      D_real[size_t(n) * B + cand] = d_new;
      d_tot += d_new;
      e_sum += K_C_SP * sp;
    }
  } else if (valid) {
    for (int n = N1 + warp; n < N2; n += 4) d_tot += D_real[size_t(n) * B + cand];
  }

  if (charge_mode == 1) {
    sh_e[warp * 32 + lane] = e_sum;
    __syncthreads();
    if (warp == 0 && valid) {
      elec_energy[size_t(nc) * B + cand] +=
        sh_e[0 * 32 + lane] + sh_e[1 * 32 + lane] + sh_e[2 * 32 + lane] + sh_e[3 * 32 + lane];
    }
    for (int d = 0; d < 6; ++d) {
      __syncthreads();
      sh_f[warp * 32 + lane] = v_sum[d];
      __syncthreads();
      if (warp == 0 && valid) {
        elec_virial[(size_t(nc) * 6 + d) * B + cand] +=
          sh_f[0 * 32 + lane] + sh_f[1 * 32 + lane] + sh_f[2 * 32 + lane] + sh_f[3 * 32 + lane];
      }
    }
  }
  __syncthreads();
  sh_f[warp * 32 + lane] = d_tot;
  __syncthreads();
  if (warp == 0 && valid) {
    sh_f[lane] = (sh_f[0 * 32 + lane] + sh_f[1 * 32 + lane] + sh_f[2 * 32 + lane] + sh_f[3 * 32 + lane]) / float(na);
  }
  __syncthreads();
  const float mean_d = sh_f[lane];
  if (valid) {
    for (int n = N1 + warp; n < N2; n += 4) D_real[size_t(n) * B + cand] -= mean_d;
  }
}

// ============================================================================
// 6. Batched Radial W + Own Force + Virial, and Reaction Force Gather
// ============================================================================

template <bool NeedVirial>
static __global__ void prepare_radial_W_and_own_batched(
  int N, int B, FastKernelSpec p,
  const int* type_order, const int* type,
  const float* Fp, const float* q_deriv, const float* D_real,
  const float* C_rad_cm, const float* R_own, const float* V_rad,
  float* W_rad, float* force, float* virial)
{
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int g = blockIdx.x * 4 + warp;
  const int cand = blockIdx.y * 32 + lane;
  if (g >= N || cand >= B) return;

  const int atom = type_order[g];
  const int t1 = type[atom];
  const int N_R = p.n_max_radial + 1;
  const int K_R = p.basis_size_radial + 1;
  const int width = p.num_types * K_R;
  const float d_val = p.is_charge ? D_real[size_t(atom) * B + cand] : 0.0f;

  float weight[13];
  for (int n = 0; n < N_R; ++n) {
    const size_t idx = (size_t(g) * p.dim + n) * B + cand;
    weight[n] = Fp[idx] + (p.is_charge ? q_deriv[idx] * d_val : 0.0f);
  }

  float fx = 0.0f, fy = 0.0f, fz = 0.0f;
  float v[6] = {};
  for (int t2 = 0; t2 < p.num_types; ++t2) {
    const int pair = t1 * p.num_types + t2;
    for (int k = 0; k < K_R; ++k) {
      float w = 0.0f;
      for (int n = 0; n < N_R; ++n) {
        const int c_idx = get_c_index(pair, n, k, p.n_max_radial, p.basis_size_radial);
        w += weight[n] * C_rad_cm[size_t(c_idx) * B + cand];
      }
      const int slot = t2 * K_R + k;
      W_rad[(size_t(atom) * width + slot) * B + cand] = w;
      const size_t geom_idx = size_t(atom) * width + slot;
      fx += w * R_own[geom_idx * 3 + 0];
      fy += w * R_own[geom_idx * 3 + 1];
      fz += w * R_own[geom_idx * 3 + 2];
      if (NeedVirial) {
        for (int d = 0; d < 6; ++d) v[d] += w * V_rad[geom_idx * 6 + d];
      }
    }
  }

  force[(size_t(atom) * 3 + 0) * B + cand] += fx;
  force[(size_t(atom) * 3 + 1) * B + cand] += fy;
  force[(size_t(atom) * 3 + 2) * B + cand] += fz;
  if (NeedVirial) {
    for (int d = 0; d < 6; ++d) virial[(size_t(atom) * 6 + d) * B + cand] += v[d];
  }
}

static __global__ void find_force_radial_reaction_batched(
  int N, int B, FastKernelSpec p,
  const int* NN_sum, const int* NN, const int* NL, const int* type,
  const int* radial_sym, const float* x12, const float* y12, const float* z12,
  const float* fnp_over_d, const float* W_rad, float* force)
{
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int atom = blockIdx.x * 4 + warp;
  const int cand = blockIdx.y * 32 + lane;
  if (atom >= N || cand >= B) return;

  const int t1 = type[atom];
  const int K_R = p.basis_size_radial + 1;
  const int width = p.num_types * K_R;
  const bool fast = radial_sym && radial_sym[atom];
  const int start = NN_sum[atom];
  const int count = NN[atom];

  float fx = 0.0f, fy = 0.0f, fz = 0.0f;
  for (int j = 0; j < count; ++j) {
    const int e = start + j;
    const int other = NL[e];
    if (other == atom) continue;
    const float rx = x12[e], ry = y12[e], rz = z12[e];
    if (fast) {
      float react = 0.0f;
      const size_t w_base = (size_t(other) * width + size_t(t1) * K_R) * B + cand;
      for (int k = 0; k < K_R; ++k) {
        react += fnp_over_d[size_t(e) * K_R + k] * W_rad[w_base + size_t(k) * B];
      }
      fx += react * rx;
      fy += react * ry;
      fz += react * rz;
    } else {
      const int t2 = type[other];
      float own = 0.0f;
      const size_t w_base = (size_t(atom) * width + size_t(t2) * K_R) * B + cand;
      for (int k = 0; k < K_R; ++k) {
        own += fnp_over_d[size_t(e) * K_R + k] * W_rad[w_base + size_t(k) * B];
      }
      atomicAdd(&force[(size_t(other) * 3 + 0) * B + cand], -own * rx);
      atomicAdd(&force[(size_t(other) * 3 + 1) * B + cand], -own * ry);
      atomicAdd(&force[(size_t(other) * 3 + 2) * B + cand], -own * rz);
    }
  }
  if (fast) {
    force[(size_t(atom) * 3 + 0) * B + cand] += fx;
    force[(size_t(atom) * 3 + 1) * B + cand] += fy;
    force[(size_t(atom) * 3 + 2) * B + cand] += fz;
  }
}

// ============================================================================
// 7. Batched Angular H + Candidate-Parallel Warp Angular Force
// ============================================================================

template <int L>
static __global__ void prepare_angular_H_batched(
  int N, int B, FastKernelSpec p,
  const int* type_order, const float* Fp, const float* q_deriv, const float* D_real,
  float* S_ang)
{
  constexpr int A = (L + 1) * (L + 1) - 1;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int g = blockIdx.x * 4 + warp;
  const int cand = blockIdx.y * 32 + lane;
  if (g >= N || cand >= B) return;

  const int atom = type_order[g];
  const int N_A = p.n_max_angular + 1;
  const int N_R = p.n_max_radial + 1;
  const float d_val = p.is_charge ? D_real[size_t(atom) * B + cand] : 0.0f;

  for (int n = 0; n < N_A; ++n) {
    float s[A], h[A];
    #pragma unroll
    for (int a = 0; a < A; ++a) {
      s[a] = S_ang[((size_t(g) * A + a) * N_A + n) * B + cand];
      h[a] = 0.0f;
    }
    for (int l = 1; l <= L; ++l) {
      const int base = l * l - 1;
      const size_t fi = (size_t(g) * p.dim + N_R + (l - 1) * N_A + n) * B + cand;
      const float weight = Fp[fi] + (p.is_charge ? q_deriv[fi] * d_val : 0.0f);
      for (int a = 0; a < 2 * l + 1; ++a) {
        h[base + a] = (a ? 4.0f : 2.0f) * C3B[base + a] * s[base + a] * weight;
      }
    }
    int L_index = L;
    if (p.has_q_222) {
      const size_t fi = (size_t(g) * p.dim + N_R + (L_index++) * N_A + n) * B + cand;
      const float weight = Fp[fi] + (p.is_charge ? q_deriv[fi] * d_val : 0.0f);
      h[3] += weight * (C4B[0] * 3.0f * s[3] * s[3] + C4B[1] * (s[4] * s[4] + s[5] * s[5]) +
                 C4B[2] * (s[6] * s[6] + s[7] * s[7]));
      h[4] += weight * (C4B[1] * s[3] * s[4] * 2.0f - C4B[3] * s[6] * s[4] * 2.0f + C4B[4] * s[5] * s[7]);
      h[5] += weight * (C4B[1] * s[3] * s[5] * 2.0f + C4B[3] * s[6] * s[5] * 2.0f + C4B[4] * s[4] * s[7]);
      h[6] += weight * (C4B[2] * s[3] * s[6] * 2.0f + C4B[3] * (s[5] * s[5] - s[4] * s[4]));
      h[7] += weight * (C4B[2] * s[3] * s[7] * 2.0f + C4B[4] * s[4] * s[5]);
    }
    if (p.has_q_1111) {
      const size_t fi = (size_t(g) * p.dim + N_R + (L_index++) * N_A + n) * B + cand;
      const float weight = Fp[fi] + (p.is_charge ? q_deriv[fi] * d_val : 0.0f);
      const float s1_sq_plus_s2_sq = s[1] * s[1] + s[2] * s[2];
      h[0] += weight * (C5B[0] * 4.0f * s[0] * s[0] * s[0] + C5B[1] * s1_sq_plus_s2_sq * 2.0f * s[0]);
      h[1] += weight * (C5B[1] * s[0] * s[0] * s[1] * 2.0f + C5B[2] * s1_sq_plus_s2_sq * s[1] * 4.0f);
      h[2] += weight * (C5B[1] * s[0] * s[0] * s[2] * 2.0f + C5B[2] * s1_sq_plus_s2_sq * s[2] * 4.0f);
    }
    if (p.has_q_112) {
      const size_t fi = (size_t(g) * p.dim + N_R + (L_index++) * N_A + n) * B + cand;
      const float weight = Fp[fi] + (p.is_charge ? q_deriv[fi] * d_val : 0.0f);
      h[3] += weight * (C4B2[0] * s[0] * s[0] + C4B2[2] * (s[1] * s[1] + s[2] * s[2]));
      h[4] += weight * (C4B2[1] * s[0] * s[1]);
      h[5] += weight * (C4B2[1] * s[0] * s[2]);
      h[6] += weight * (C4B2[3] * (s[1] * s[1] - s[2] * s[2]));
      h[7] += weight * (C4B2[4] * s[1] * s[2]);
      h[0] += weight * (C4B2[0] * 2.0f * s[0] * s[3] + C4B2[1] * (s[1] * s[4] + s[2] * s[5]));
      h[1] += weight * (C4B2[1] * s[0] * s[4] + C4B2[2] * s[1] * s[3] * 2.0f + C4B2[3] * s[1] * s[6] * 2.0f + C4B2[4] * s[2] * s[7]);
      h[2] += weight * (C4B2[1] * s[0] * s[5] + C4B2[2] * s[2] * s[3] * 2.0f - C4B2[3] * s[2] * s[6] * 2.0f + C4B2[4] * s[1] * s[7]);
    }
    if (L >= 3 && p.has_q_123) {
      const size_t fi = (size_t(g) * p.dim + N_R + (L_index++) * N_A + n) * B + cand;
      const float weight = Fp[fi] + (p.is_charge ? q_deriv[fi] * d_val : 0.0f);
      h[0] += weight * (C4B_123[5] * s[11] * s[6] + C4B_123[5] * s[12] * s[7] + C4B_123[4] * s[10] * s[5] + C4B_123[1] * s[3] * s[8] + C4B_123[4] * s[4] * s[9]);
      h[1] += weight * (-C4B_123[0] * s[10] * s[7] + C4B_123[6] * s[11] * s[4] + C4B_123[6] * s[12] * s[5] + C4B_123[3] * s[13] * s[6]
         + C4B_123[3] * s[14] * s[7] - C4B_123[2] * s[4] * s[8] + C4B_123[1] * s[3] * s[9] - C4B_123[0] * s[6] * s[9]);
      h[2] += weight * (+C4B_123[6] * s[12] * s[4] - C4B_123[6] * s[11] * s[5] + C4B_123[3] * s[14] * s[6] - C4B_123[3] * s[13] * s[7]
         + C4B_123[1] * s[10] * s[3] + C4B_123[0] * s[10] * s[6] - C4B_123[2] * s[5] * s[8] - C4B_123[0] * s[7] * s[9]);
      h[3] += weight * (C4B_123[1] * (s[10] * s[2] + s[0] * s[8] + s[1] * s[9]));
      h[4] += weight * (C4B_123[6] * s[12] * s[2] + C4B_123[4] * s[0] * s[9] + C4B_123[6] * s[1] * s[11] - C4B_123[2] * s[1] * s[8]);
      h[5] += weight * (-C4B_123[6] * s[11] * s[2] + C4B_123[4] * s[10] * s[0] - C4B_123[2] * s[2] * s[8] + C4B_123[6] * s[1] * s[12]);
      h[6] += weight * (+C4B_123[5] * s[0] * s[11] + C4B_123[3] * s[14] * s[2] + C4B_123[0] * s[10] * s[2] + C4B_123[3] * s[1] * s[13] - C4B_123[0] * s[1] * s[9]);
      h[7] += weight * (+C4B_123[5] * s[0] * s[12] - C4B_123[3] * s[13] * s[2] - C4B_123[0] * s[10] * s[1] - C4B_123[0] * s[2] * s[9] + C4B_123[3] * s[1] * s[14]);
      h[8] += weight * (C4B_123[1] * s[0] * s[3] - C4B_123[2] * (s[2] * s[5] + s[1] * s[4]));
      h[9] += weight * (C4B_123[4] * s[0] * s[4] + C4B_123[1] * s[1] * s[3] - C4B_123[0] * (s[2] * s[7] + s[1] * s[6]));
      h[10] += weight * (C4B_123[4] * s[0] * s[5] + C4B_123[1] * s[2] * s[3] + C4B_123[0] * (s[2] * s[6] - s[1] * s[7]));
      h[11] += weight * (-C4B_123[6] * s[2] * s[5] + C4B_123[5] * s[0] * s[6] + C4B_123[6] * s[1] * s[4]);
      h[12] += weight * (C4B_123[6] * (s[2] * s[4] + s[1] * s[5]) + C4B_123[5] * s[0] * s[7]);
      h[13] += weight * (C4B_123[3] * (-s[2] * s[7] + s[1] * s[6]));
      h[14] += weight * (C4B_123[3] * (s[2] * s[6] + s[1] * s[7]));
    }
    if (L >= 3 && p.has_q_233) {
      const size_t fi = (size_t(g) * p.dim + N_R + (L_index++) * N_A + n) * B + cand;
      const float weight = Fp[fi] + (p.is_charge ? q_deriv[fi] * d_val : 0.0f);
      h[3] += weight * (C4B_233[0] * (s[8] * s[8]) + C4B_233[1] * (s[10] * s[10] + s[9] * s[9]) + C4B_233[4] * (-s[13] * s[13] - s[14] * s[14]));
      h[4] += weight * (C4B_233[3] * (s[8] * s[9]) + C4B_233[8] * (s[11] * s[9] + s[10] * s[12]) + C4B_233[9] * (s[12] * s[14] + s[13] * s[11]));
      h[5] += weight * (C4B_233[3] * (s[10] * s[8]) + C4B_233[8] * (s[12] * s[9] - s[10] * s[11]) + C4B_233[9] * (s[11] * s[14] - s[13] * s[12]));
      h[6] += weight * (C4B_233[2] * (-s[10] * s[10] + s[9] * s[9]) + C4B_233[5] * (-s[13] * s[9] - s[10] * s[14]) + C4B_233[7] * (-s[11] * s[8]));
      h[7] += weight * (C4B_233[5] * (-s[14] * s[9] + s[10] * s[13]) + C4B_233[6] * (s[10] * s[9]) + C4B_233[7] * (-s[12] * s[8]));
      h[8] += weight * (2.0f * C4B_233[0] * s[3] * s[8] + C4B_233[3] * (s[4] * s[9] + s[5] * s[10]) + C4B_233[7] * (-s[6] * s[11] - s[7] * s[12]));
      h[9] += weight * (2.0f * C4B_233[1] * s[3] * s[9] + 2.0f * C4B_233[2] * s[6] * s[9] + C4B_233[3] * (s[4] * s[8])
           + C4B_233[5] * (-s[7] * s[14] - s[6] * s[13]) + C4B_233[6] * (s[7] * s[10]) + C4B_233[8] * (s[4] * s[11] + s[5] * s[12]));
      h[10] += weight * (2.0f * C4B_233[1] * s[3] * s[10] - 2.0f * C4B_233[2] * s[6] * s[10] + C4B_233[3] * (s[5] * s[8])
           + C4B_233[5] * (-s[6] * s[14] + s[7] * s[13]) + C4B_233[6] * (s[7] * s[9]) + C4B_233[8] * (s[4] * s[12] - s[5] * s[11]));
      h[11] += weight * (C4B_233[7] * (-s[6] * s[8]) + C4B_233[8] * (s[4] * s[9] - s[5] * s[10]) + C4B_233[9] * (s[5] * s[14] + s[4] * s[13]));
      h[12] += weight * (C4B_233[7] * (-s[7] * s[8]) + C4B_233[8] * (s[5] * s[9] + s[4] * s[10]) + C4B_233[9] * (s[4] * s[14] - s[5] * s[13]));
      h[13] += weight * (-2.0f * C4B_233[4] * s[3] * s[13] + C4B_233[5] * (s[7] * s[10] - s[6] * s[9]) + C4B_233[9] * (s[4] * s[11] - s[5] * s[12]));
      h[14] += weight * (-2.0f * C4B_233[4] * s[3] * s[14] + C4B_233[5] * (-s[6] * s[10] - s[7] * s[9]) + C4B_233[9] * (s[4] * s[12] + s[5] * s[11]));
    }
    if (L >= 4 && p.has_q_134) {
      const size_t fi = (size_t(g) * p.dim + N_R + (L_index++) * N_A + n) * B + cand;
      const float weight = Fp[fi] + (p.is_charge ? q_deriv[fi] * d_val : 0.0f);
      h[0] += weight * (C4B_134[1] * s[15] * s[8] + C4B_134[5] * (s[10] * s[17] + s[16] * s[9]) + C4B_134[7] * (s[11] * s[18] + s[12] * s[19]) + C4B_134[8] * (s[13] * s[20] + s[14] * s[21]));
      h[1] += weight * (-C4B_134[0] * s[15] * s[9] + C4B_134[2] * (-s[13] * s[18] - s[14] * s[19]) + C4B_134[3] * (s[10] * s[19] + s[18] * s[9]) + C4B_134[4] * s[16] * s[8] + C4B_134[5] * (-s[11] * s[16] - s[12] * s[17]) + C4B_134[6] * (s[13] * s[22] + s[14] * s[23]) + C4B_134[9] * (s[11] * s[20] + s[12] * s[21]));
      h[2] += weight * (-C4B_134[0] * s[10] * s[15] + C4B_134[2] * (-s[14] * s[18] + s[13] * s[19]) + C4B_134[3] * (-s[10] * s[18] + s[19] * s[9]) + C4B_134[4] * s[17] * s[8] + C4B_134[5] * (-s[12] * s[16] + s[11] * s[17]) + C4B_134[6] * (-s[14] * s[22] + s[13] * s[23]) + C4B_134[9] * (-s[12] * s[20] + s[11] * s[21]));
      h[8] += weight * (C4B_134[1] * s[0] * s[15] + C4B_134[4] * (s[1] * s[16] + s[2] * s[17]));
      h[9] += weight * (-C4B_134[0] * s[1] * s[15] + C4B_134[3] * (s[1] * s[18] + s[2] * s[19]) + C4B_134[5] * s[0] * s[16]);
      h[10] += weight * (-C4B_134[0] * s[15] * s[2] + C4B_134[3] * (-s[18] * s[2] + s[1] * s[19]) + C4B_134[5] * s[0] * s[17]);
      h[11] += weight * (C4B_134[5] * (-s[1] * s[16] + s[2] * s[17]) + C4B_134[7] * s[0] * s[18] + C4B_134[9] * (s[1] * s[20] + s[2] * s[21]));
      h[12] += weight * (C4B_134[5] * (-s[1] * s[17] - s[2] * s[16]) + C4B_134[7] * s[0] * s[19] + C4B_134[9] * (s[1] * s[21] - s[2] * s[20]));
      h[13] += weight * (C4B_134[2] * (-s[1] * s[18] + s[2] * s[19]) + C4B_134[6] * (s[1] * s[22] + s[2] * s[23]) + C4B_134[8] * s[0] * s[20]);
      h[14] += weight * (C4B_134[2] * (-s[1] * s[19] - s[2] * s[18]) + C4B_134[6] * (s[1] * s[23] - s[2] * s[22]) + C4B_134[8] * s[0] * s[21]);
      h[15] += weight * (C4B_134[0] * (-s[10] * s[2] - s[1] * s[9]) + C4B_134[1] * s[0] * s[8]);
      h[16] += weight * (C4B_134[4] * s[1] * s[8] + C4B_134[5] * (s[0] * s[9] - s[1] * s[11] - s[2] * s[12]));
      h[17] += weight * (C4B_134[4] * s[2] * s[8] + C4B_134[5] * (s[0] * s[10] - s[1] * s[12] + s[2] * s[11]));
      h[18] += weight * (C4B_134[2] * (-s[1] * s[13] - s[2] * s[14]) + C4B_134[3] * (-s[10] * s[2] + s[1] * s[9]) + C4B_134[7] * s[0] * s[11]);
      h[19] += weight * (C4B_134[2] * (-s[1] * s[14] + s[2] * s[13]) + C4B_134[3] * (s[1] * s[10] + s[2] * s[9]) + C4B_134[7] * s[0] * s[12]);
      h[20] += weight * (C4B_134[8] * s[0] * s[13] + C4B_134[9] * (s[1] * s[11] - s[2] * s[12]));
      h[21] += weight * (C4B_134[8] * s[0] * s[14] + C4B_134[9] * (s[1] * s[12] + s[2] * s[11]));
      h[22] += weight * (C4B_134[6] * (s[1] * s[13] - s[2] * s[14]));
      h[23] += weight * (C4B_134[6] * (s[1] * s[14] + s[2] * s[13]));
    }

    #pragma unroll
    for (int a = 0; a < A; ++a) {
      S_ang[((size_t(g) * A + a) * N_A + n) * B + cand] = h[a];
    }
  }
}

template <int L>
static __global__ void build_frozen_Q_cm_kernel(
  int N, FastKernelSpec p,
  const int* type_order, const int* type, const int* type_offsets,
  const float* Q_rad, const float* S_ang, const float* q_scaler, const float* temperature,
  float* Q_frozen_cm)
{
  const int g = blockIdx.x * blockDim.x + threadIdx.x;
  if (g >= N) return;
  const int atom = type_order[g];
  const int t1 = type[atom];
  const int g_local = g - type_offsets[t1];
  const int nt = type_offsets[t1 + 1] - type_offsets[t1];
  const int ld_nt = ((nt + 31) / 32) * 32;
  size_t t_base = 0;
  for (int u = 0; u < t1; ++u) {
    const int nu = type_offsets[u + 1] - type_offsets[u];
    if (nu > 0) t_base += size_t(((nu + 31) / 32) * 32) * p.dim;
  }

  const int N_R = p.n_max_radial + 1;
  const int N_A = p.n_max_angular + 1;
  constexpr int A = (L + 1) * (L + 1) - 1;

  for (int n = 0; n < N_R; ++n) {
    Q_frozen_cm[t_base + size_t(n) * ld_nt + g_local] =
      Q_rad[size_t(g) * N_R + n] * q_scaler[n];
  }
  for (int n = 0; n < N_A; ++n) {
    float s[A];
    #pragma unroll
    for (int a = 0; a < A; ++a) s[a] = S_ang[(size_t(g) * A + a) * N_A + n];
    float q[14] = {};
    find_q(L, p.has_q_222, p.has_q_1111, p.has_q_112,
      (L >= 3) && p.has_q_123, (L >= 3) && p.has_q_233, (L >= 4) && p.has_q_134,
      1, 0, s, q);
    for (int l = 0; l < p.num_L; ++l) {
      const int d = N_R + l * N_A + n;
      Q_frozen_cm[t_base + size_t(d) * ld_nt + g_local] = q[l] * q_scaler[d];
    }
  }
  if (p.has_temperature) {
    const int d = p.dim - 1;
    Q_frozen_cm[t_base + size_t(d) * ld_nt + g_local] = temperature[atom] * q_scaler[d];
  }
}

static __global__ void build_frozen_radial_jacobian_kernel(
  int N, int dim_nt, FastKernelSpec p, bool need_vir,
  const int* NN_sum, const int* NN, const int* NL, const int* type, const int* radial_sym,
  const float* C_rad_cm, const float* R_own, const float* V_rad, const float* radial_fnp_over_d,
  float* J_own, float* J_vir, float* J_edge_rad)
{
  const int atom = blockIdx.x * blockDim.x + threadIdx.x;
  if (atom >= N) return;
  const int t1 = type[atom];
  const int N_R = p.n_max_radial + 1;
  const int K_R = p.basis_size_radial + 1;
  const int width = p.num_types * K_R;

  for (int n = 0; n < N_R; ++n) {
    float ox = 0.0f, oy = 0.0f, oz = 0.0f;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f, v4 = 0.0f, v5 = 0.0f;
    for (int t2 = 0; t2 < p.num_types; ++t2) {
      const int pair = t1 * p.num_types + t2;
      for (int k = 0; k < K_R; ++k) {
        const float c = C_rad_cm[get_c_index(pair, n, k, p.n_max_radial, p.basis_size_radial)];
        const size_t geom_idx = size_t(atom) * width + t2 * K_R + k;
        ox += c * R_own[geom_idx * 3 + 0];
        oy += c * R_own[geom_idx * 3 + 1];
        oz += c * R_own[geom_idx * 3 + 2];
        if (need_vir) {
          v0 += c * V_rad[geom_idx * 6 + 0];
          v1 += c * V_rad[geom_idx * 6 + 1];
          v2 += c * V_rad[geom_idx * 6 + 2];
          v3 += c * V_rad[geom_idx * 6 + 3];
          v4 += c * V_rad[geom_idx * 6 + 4];
          v5 += c * V_rad[geom_idx * 6 + 5];
        }
      }
    }
    const size_t j_base = size_t(atom) * dim_nt + n;
    J_own[j_base * 3 + 0] = ox;
    J_own[j_base * 3 + 1] = oy;
    J_own[j_base * 3 + 2] = oz;
    if (need_vir) {
      J_vir[j_base * 6 + 0] = v0;
      J_vir[j_base * 6 + 1] = v1;
      J_vir[j_base * 6 + 2] = v2;
      J_vir[j_base * 6 + 3] = v3;
      J_vir[j_base * 6 + 4] = v4;
      J_vir[j_base * 6 + 5] = v5;
    }
  }

  const bool fast = radial_sym && radial_sym[atom];
  const int start = NN_sum[atom];
  const int count = NN[atom];
  for (int j = 0; j < count; ++j) {
    const int e = start + j;
    const int other = NL[e];
    const int t2 = type[other];
    const int pair = fast ? (t2 * p.num_types + t1) : (t1 * p.num_types + t2);
    for (int n = 0; n < N_R; ++n) {
      float acc = 0.0f;
      for (int k = 0; k < K_R; ++k) {
        const float c = C_rad_cm[get_c_index(pair, n, k, p.n_max_radial, p.basis_size_radial)];
        acc += c * radial_fnp_over_d[size_t(e) * K_R + k];
      }
      J_edge_rad[size_t(e) * N_R + n] = acc;
    }
  }
}

template <int L>
static __device__ __forceinline__ void compute_angular_D_for_l(
  const FastKernelSpec& p, int target_l, const float* s, float* h)
{
  constexpr int A = (L + 1) * (L + 1) - 1;
  #pragma unroll
  for (int a = 0; a < A; ++a) h[a] = 0.0f;
  if (target_l < L) {
    const int l = target_l + 1;
    const int base = l * l - 1;
    for (int a = 0; a < 2 * l + 1; ++a) {
      h[base + a] = (a ? 4.0f : 2.0f) * C3B[base + a] * s[base + a];
    }
    return;
  }
  int L_index = L;
  if (p.has_q_222) {
    if (L_index++ == target_l) {
      h[3] = C4B[0] * 3.0f * s[3] * s[3] + C4B[1] * (s[4] * s[4] + s[5] * s[5]) + C4B[2] * (s[6] * s[6] + s[7] * s[7]);
      h[4] = C4B[1] * s[3] * s[4] * 2.0f - C4B[3] * s[6] * s[4] * 2.0f + C4B[4] * s[5] * s[7];
      h[5] = C4B[1] * s[3] * s[5] * 2.0f + C4B[3] * s[6] * s[5] * 2.0f + C4B[4] * s[4] * s[7];
      h[6] = C4B[2] * s[3] * s[6] * 2.0f + C4B[3] * (s[5] * s[5] - s[4] * s[4]);
      h[7] = C4B[2] * s[3] * s[7] * 2.0f + C4B[4] * s[4] * s[5];
      return;
    }
  }
  if (p.has_q_1111) {
    if (L_index++ == target_l) {
      const float s1_sq_plus_s2_sq = s[1] * s[1] + s[2] * s[2];
      h[0] = C5B[0] * 4.0f * s[0] * s[0] * s[0] + C5B[1] * s1_sq_plus_s2_sq * 2.0f * s[0];
      h[1] = C5B[1] * s[0] * s[0] * s[1] * 2.0f + C5B[2] * s1_sq_plus_s2_sq * s[1] * 4.0f;
      h[2] = C5B[1] * s[0] * s[0] * s[2] * 2.0f + C5B[2] * s1_sq_plus_s2_sq * s[2] * 4.0f;
      return;
    }
  }
  if (p.has_q_112) {
    if (L_index++ == target_l) {
      h[3] = C4B2[0] * s[0] * s[0] + C4B2[2] * (s[1] * s[1] + s[2] * s[2]);
      h[4] = C4B2[1] * s[0] * s[1];
      h[5] = C4B2[1] * s[0] * s[2];
      h[6] = C4B2[3] * (s[1] * s[1] - s[2] * s[2]);
      h[7] = C4B2[4] * s[1] * s[2];
      h[0] = C4B2[0] * 2.0f * s[0] * s[3] + C4B2[1] * (s[1] * s[4] + s[2] * s[5]);
      h[1] = C4B2[1] * s[0] * s[4] + C4B2[2] * s[1] * s[3] * 2.0f + C4B2[3] * s[1] * s[6] * 2.0f + C4B2[4] * s[2] * s[7];
      h[2] = C4B2[1] * s[0] * s[5] + C4B2[2] * s[2] * s[3] * 2.0f - C4B2[3] * s[2] * s[6] * 2.0f + C4B2[4] * s[1] * s[7];
      return;
    }
  }
  if (L >= 3 && p.has_q_123) {
    if (L_index++ == target_l) {
      h[0] = C4B_123[5] * s[11] * s[6] + C4B_123[5] * s[12] * s[7] + C4B_123[4] * s[10] * s[5] + C4B_123[1] * s[3] * s[8] + C4B_123[4] * s[4] * s[9];
      h[1] = -C4B_123[0] * s[10] * s[7] + C4B_123[6] * s[11] * s[4] + C4B_123[6] * s[12] * s[5] + C4B_123[3] * s[13] * s[6]
         + C4B_123[3] * s[14] * s[7] - C4B_123[2] * s[4] * s[8] + C4B_123[1] * s[3] * s[9] - C4B_123[0] * s[6] * s[9];
      h[2] = +C4B_123[6] * s[12] * s[4] - C4B_123[6] * s[11] * s[5] + C4B_123[3] * s[14] * s[6] - C4B_123[3] * s[13] * s[7]
         + C4B_123[1] * s[10] * s[3] + C4B_123[0] * s[10] * s[6] - C4B_123[2] * s[5] * s[8] - C4B_123[0] * s[7] * s[9];
      h[3] = C4B_123[1] * (s[10] * s[2] + s[0] * s[8] + s[1] * s[9]);
      h[4] = C4B_123[6] * s[12] * s[2] + C4B_123[4] * s[0] * s[9] + C4B_123[6] * s[1] * s[11] - C4B_123[2] * s[1] * s[8];
      h[5] = -C4B_123[6] * s[11] * s[2] + C4B_123[4] * s[10] * s[0] - C4B_123[2] * s[2] * s[8] + C4B_123[6] * s[1] * s[12];
      h[6] = +C4B_123[5] * s[0] * s[11] + C4B_123[3] * s[14] * s[2] + C4B_123[0] * s[10] * s[2] + C4B_123[3] * s[1] * s[13] - C4B_123[0] * s[1] * s[9];
      h[7] = +C4B_123[5] * s[0] * s[12] - C4B_123[3] * s[13] * s[2] - C4B_123[0] * s[10] * s[1] - C4B_123[0] * s[2] * s[9] + C4B_123[3] * s[1] * s[14];
      h[8] = C4B_123[1] * s[0] * s[3] - C4B_123[2] * (s[2] * s[5] + s[1] * s[4]);
      h[9] = C4B_123[4] * s[0] * s[4] + C4B_123[1] * s[1] * s[3] - C4B_123[0] * (s[2] * s[7] + s[1] * s[6]);
      h[10] = C4B_123[4] * s[0] * s[5] + C4B_123[1] * s[2] * s[3] + C4B_123[0] * (s[2] * s[6] - s[1] * s[7]);
      h[11] = -C4B_123[6] * s[2] * s[5] + C4B_123[5] * s[0] * s[6] + C4B_123[6] * s[1] * s[4];
      h[12] = C4B_123[6] * (s[2] * s[4] + s[1] * s[5]) + C4B_123[5] * s[0] * s[7];
      h[13] = C4B_123[3] * (-s[2] * s[7] + s[1] * s[6]);
      h[14] = C4B_123[3] * (s[2] * s[6] + s[1] * s[7]);
      return;
    }
  }
  if (L >= 3 && p.has_q_233) {
    if (L_index++ == target_l) {
      h[3] = C4B_233[0] * (s[8] * s[8]) + C4B_233[1] * (s[10] * s[10] + s[9] * s[9]) + C4B_233[4] * (-s[13] * s[13] - s[14] * s[14]);
      h[4] = C4B_233[3] * (s[8] * s[9]) + C4B_233[8] * (s[11] * s[9] + s[10] * s[12]) + C4B_233[9] * (s[12] * s[14] + s[13] * s[11]);
      h[5] = C4B_233[3] * (s[10] * s[8]) + C4B_233[8] * (s[12] * s[9] - s[10] * s[11]) + C4B_233[9] * (s[11] * s[14] - s[13] * s[12]);
      h[6] = C4B_233[2] * (-s[10] * s[10] + s[9] * s[9]) + C4B_233[5] * (-s[13] * s[9] - s[10] * s[14]) + C4B_233[7] * (-s[11] * s[8]);
      h[7] = C4B_233[5] * (-s[14] * s[9] + s[10] * s[13]) + C4B_233[6] * (s[10] * s[9]) + C4B_233[7] * (-s[12] * s[8]);
      h[8] = 2.0f * C4B_233[0] * s[3] * s[8] + C4B_233[3] * (s[4] * s[9] + s[5] * s[10]) + C4B_233[7] * (-s[6] * s[11] - s[7] * s[12]);
      h[9] = 2.0f * C4B_233[1] * s[3] * s[9] + 2.0f * C4B_233[2] * s[6] * s[9] + C4B_233[3] * (s[4] * s[8])
           + C4B_233[5] * (-s[7] * s[14] - s[6] * s[13]) + C4B_233[6] * (s[7] * s[10]) + C4B_233[8] * (s[4] * s[11] + s[5] * s[12]);
      h[10] = 2.0f * C4B_233[1] * s[3] * s[10] - 2.0f * C4B_233[2] * s[6] * s[10] + C4B_233[3] * (s[5] * s[8])
           + C4B_233[5] * (-s[6] * s[14] + s[7] * s[13]) + C4B_233[6] * (s[7] * s[9]) + C4B_233[8] * (s[4] * s[12] - s[5] * s[11]);
      h[11] = C4B_233[7] * (-s[6] * s[8]) + C4B_233[8] * (s[4] * s[9] - s[5] * s[10]) + C4B_233[9] * (s[5] * s[14] + s[4] * s[13]);
      h[12] = C4B_233[7] * (-s[7] * s[8]) + C4B_233[8] * (s[5] * s[9] + s[4] * s[10]) + C4B_233[9] * (s[4] * s[14] - s[5] * s[13]);
      h[13] = -2.0f * C4B_233[4] * s[3] * s[13] + C4B_233[5] * (s[7] * s[10] - s[6] * s[9]) + C4B_233[9] * (s[4] * s[11] - s[5] * s[12]);
      h[14] = -2.0f * C4B_233[4] * s[3] * s[14] + C4B_233[5] * (-s[6] * s[10] - s[7] * s[9]) + C4B_233[9] * (s[4] * s[12] + s[5] * s[11]);
      return;
    }
  }
  if (L >= 4 && p.has_q_134 && L_index == target_l) {
    h[0] = C4B_134[1] * s[15] * s[8] + C4B_134[5] * (s[10] * s[17] + s[16] * s[9]) + C4B_134[7] * (s[11] * s[18] + s[12] * s[19]) + C4B_134[8] * (s[13] * s[20] + s[14] * s[21]);
    h[1] = -C4B_134[0] * s[15] * s[9] + C4B_134[2] * (-s[13] * s[18] - s[14] * s[19]) + C4B_134[3] * (s[10] * s[19] + s[18] * s[9]) + C4B_134[4] * s[16] * s[8] + C4B_134[5] * (-s[11] * s[16] - s[12] * s[17]) + C4B_134[6] * (s[13] * s[22] + s[14] * s[23]) + C4B_134[9] * (s[11] * s[20] + s[12] * s[21]);
    h[2] = -C4B_134[0] * s[10] * s[15] + C4B_134[2] * (-s[14] * s[18] + s[13] * s[19]) + C4B_134[3] * (-s[10] * s[18] + s[19] * s[9]) + C4B_134[4] * s[17] * s[8] + C4B_134[5] * (-s[12] * s[16] + s[11] * s[17]) + C4B_134[6] * (-s[14] * s[22] + s[13] * s[23]) + C4B_134[9] * (-s[12] * s[20] + s[11] * s[21]);
    h[8] = C4B_134[1] * s[0] * s[15] + C4B_134[4] * (s[1] * s[16] + s[2] * s[17]);
    h[9] = -C4B_134[0] * s[1] * s[15] + C4B_134[3] * (s[1] * s[18] + s[2] * s[19]) + C4B_134[5] * s[0] * s[16];
    h[10] = -C4B_134[0] * s[15] * s[2] + C4B_134[3] * (-s[18] * s[2] + s[1] * s[19]) + C4B_134[5] * s[0] * s[17];
    h[11] = C4B_134[5] * (-s[1] * s[16] + s[2] * s[17]) + C4B_134[7] * s[0] * s[18] + C4B_134[9] * (s[1] * s[20] + s[2] * s[21]);
    h[12] = C4B_134[5] * (-s[1] * s[17] - s[2] * s[16]) + C4B_134[7] * s[0] * s[19] + C4B_134[9] * (s[1] * s[21] - s[2] * s[20]);
    h[13] = C4B_134[2] * (-s[1] * s[18] + s[2] * s[19]) + C4B_134[6] * (s[1] * s[22] + s[2] * s[23]) + C4B_134[8] * s[0] * s[20];
    h[14] = C4B_134[2] * (-s[1] * s[19] - s[2] * s[18]) + C4B_134[6] * (s[1] * s[23] - s[2] * s[22]) + C4B_134[8] * s[0] * s[21];
    h[15] = C4B_134[0] * (-s[10] * s[2] - s[1] * s[9]) + C4B_134[1] * s[0] * s[8];
    h[16] = C4B_134[4] * s[1] * s[8] + C4B_134[5] * (s[0] * s[9] - s[1] * s[11] - s[2] * s[12]);
    h[17] = C4B_134[4] * s[2] * s[8] + C4B_134[5] * (s[0] * s[10] - s[1] * s[12] + s[2] * s[11]);
    h[18] = C4B_134[2] * (-s[1] * s[13] - s[2] * s[14]) + C4B_134[3] * (-s[10] * s[2] + s[1] * s[9]) + C4B_134[7] * s[0] * s[11];
    h[19] = C4B_134[2] * (-s[1] * s[14] + s[2] * s[13]) + C4B_134[3] * (s[1] * s[10] + s[2] * s[9]) + C4B_134[7] * s[0] * s[12];
    h[20] = C4B_134[8] * s[0] * s[13] + C4B_134[9] * (s[1] * s[11] - s[2] * s[12]);
    h[21] = C4B_134[8] * s[0] * s[14] + C4B_134[9] * (s[1] * s[12] + s[2] * s[11]);
    h[22] = C4B_134[6] * (s[1] * s[13] - s[2] * s[14]);
    h[23] = C4B_134[6] * (s[1] * s[14] + s[2] * s[13]);
  }
}

__device__ __forceinline__ void store_j_val(float* p, size_t idx, float v) { p[idx] = v; }
__device__ __forceinline__ void store_j_val(__half* p, size_t idx, float v) { p[idx] = __float2half(v); }
__device__ __forceinline__ float load_j_val(const float* p, size_t idx) { return __ldg(&p[idx]); }
__device__ __forceinline__ float load_j_val(const __half* p, size_t idx) { return __half2float(__ldg(&p[idx])); }

template <int L, typename JAngT>
static __global__ void build_frozen_angular_jacobian_kernel(
  int N, int dim_nt, int dim_ang, FastKernelSpec p, bool need_vir,
  const int* inv_type_order, const int* NN_sum, const int* NN, const int* NL, const int* type,
  const float* x12, const float* y12, const float* z12,
  const float* edges_cache, const float* edge_geom, const float* C_ang_cm, const float* S_ang,
  float* J_own, float* J_vir, JAngT* J_edge_ang)
{
  constexpr int A = (L + 1) * (L + 1) - 1;
  const int atom = blockIdx.x * blockDim.x + threadIdx.x;
  const int m = blockIdx.y;
  if (atom >= N || m >= dim_ang) return;

  const int g = inv_type_order[atom];
  const int t1 = type[atom];
  const int N_R = p.n_max_radial + 1;
  const int N_A = p.n_max_angular + 1;
  const int K_A = p.basis_size_angular + 1;
  const int start = NN_sum[atom];
  const int count = NN[atom];
  const int l_idx = m / N_A;
  const int n = m % N_A;
  const int col = N_R + m;

  float s[A];
  #pragma unroll
  for (int a = 0; a < A; ++a) s[a] = S_ang[(size_t(g) * A + a) * N_A + n];

  float D[A];
  compute_angular_D_for_l<L>(p, l_idx, s, D);

  float ox = 0.0f, oy = 0.0f, oz = 0.0f;
  float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f, v4 = 0.0f, v5 = 0.0f;

  for (int j = 0; j < count; ++j) {
    const int e = start + j;
    const int other = NL[e];
    const int t2 = type[other];
    const float rx = x12[e], ry = y12[e], rz = z12[e];

    float fn[MAX_NUM_N], fnp[MAX_NUM_N], inv;
    if (edges_cache) {
      const size_t ebase = size_t(e) * (2 * K_A + 1);
      for (int k = 0; k < K_A; ++k) {
        fn[k] = edges_cache[ebase + k];
        fnp[k] = edges_cache[ebase + K_A + k];
      }
      inv = edges_cache[ebase + 2 * K_A];
    } else {
      const float d = sqrtf(rx * rx + ry * ry + rz * rz);
      inv = 1.0f / d;
      const float rc = 0.5f * (p.rc_angular[t1] + p.rc_angular[t2]);
      const float rcinv = 1.0f / rc;
      float fc, fcp;
      find_fc_and_fcp(rc, rcinv, d, fc, fcp);
      find_fn_and_fnp(p.basis_size_angular, rcinv, d, fc, fcp, fn, fnp);
    }
    const float ux = rx * inv, uy = ry * inv, uz = rz * inv;

    float gn = 0.0f, gnp = 0.0f;
    const int pair_own = t1 * p.num_types + t2;
    for (int k = 0; k < K_A; ++k) {
      const float cvo = C_ang_cm[get_c_index(pair_own, n, k, p.n_max_angular, p.basis_size_angular, 0)];
      gn = fmaf(fn[k], cvo, gn);
      gnp = fmaf(fnp[k], cvo, gnp);
    }

    float p_val = 0.0f, qx = 0.0f, qy = 0.0f, qz = 0.0f;
    const size_t gbase = size_t(e) * 4 * A;
    #pragma unroll
    for (int a = 0; a < A; ++a) {
      const float da = D[a];
      p_val = fmaf(da, edge_geom[gbase + a], p_val);
      qx = fmaf(da, edge_geom[gbase + A + a], qx);
      qy = fmaf(da, edge_geom[gbase + 2 * A + a], qy);
      qz = fmaf(da, edge_geom[gbase + 3 * A + a], qz);
    }

    const float f0 = fmaf(gnp * p_val, ux, gn * qx);
    const float f1 = fmaf(gnp * p_val, uy, gn * qy);
    const float f2 = fmaf(gnp * p_val, uz, gn * qz);
    const size_t je = (size_t(e) * dim_ang + m) * 3;
    store_j_val(J_edge_ang, je + 0, f0);
    store_j_val(J_edge_ang, je + 1, f1);
    store_j_val(J_edge_ang, je + 2, f2);

    if (other != atom) {
      ox += f0; oy += f1; oz += f2;
    }
    if (need_vir) {
      v0 -= rx * f0; v1 -= ry * f1; v2 -= rz * f2;
      v3 -= rx * f1; v4 -= ry * f2; v5 -= rz * f0;
    }
  }

  const size_t j_base = size_t(atom) * dim_nt + col;
  J_own[j_base * 3 + 0] = ox;
  J_own[j_base * 3 + 1] = oy;
  J_own[j_base * 3 + 2] = oz;
  if (need_vir) {
    J_vir[j_base * 6 + 0] = v0;
    J_vir[j_base * 6 + 1] = v1;
    J_vir[j_base * 6 + 2] = v2;
    J_vir[j_base * 6 + 3] = v3;
    J_vir[j_base * 6 + 4] = v4;
    J_vir[j_base * 6 + 5] = v5;
  }
}

static __global__ void combine_fp_qderiv_kernel(
  int N, int B, int dim, int dim_nt,
  const int* type_order, const float* D_real, const float* q_deriv, float* Fp)
{
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int g = blockIdx.x * 4 + warp;
  const int cand = blockIdx.y * 32 + lane;
  if (g >= N || cand >= B) return;
  const int atom = type_order[g];
  const float d_val = D_real[size_t(atom) * B + cand];
  for (int col = 0; col < dim_nt; ++col) {
    const size_t idx = (size_t(g) * dim + col) * B + cand;
    Fp[idx] = fmaf(d_val, q_deriv[idx], Fp[idx]);
  }
}

template <bool NeedVirial, typename JAngT>
static __global__ void frozen_c_force_kernel(
  int N, int B, int dim_nt, int N_R, int dim_ang, FastKernelSpec p,
  const int* inv_type_order,
  const int* NN_rad_sum, const int* NN_rad, const int* NL_rad, const int* rad_sym,
  const float* x12_rad, const float* y12_rad, const float* z12_rad,
  const int* NN_ang_sum, const int* NN_ang, const int* NL_ang, const int* ang_sym,
  const float* Fp,
  const float* J_own, const float* J_vir, const float* J_edge_rad, const JAngT* J_edge_ang,
  float* f_edge, float* force, float* virial)
{
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int atom = blockIdx.x * 4 + warp;
  const int cand = blockIdx.y * 32 + lane;
  if (atom >= N || cand >= B) return;

  __shared__ float sh_fp[4][32][32];
  const int g = inv_type_order[atom];
  float fx = 0.0f, fy = 0.0f, fz = 0.0f;
  float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f, v4 = 0.0f, v5 = 0.0f;

  for (int col = 0; col < dim_nt; ++col) {
    const float fp = Fp[(size_t(g) * p.dim + col) * B + cand];
    const size_t j_base = size_t(atom) * dim_nt + col;
    fx = fmaf(fp, __ldg(&J_own[j_base * 3 + 0]), fx);
    fy = fmaf(fp, __ldg(&J_own[j_base * 3 + 1]), fy);
    fz = fmaf(fp, __ldg(&J_own[j_base * 3 + 2]), fz);
    if (NeedVirial) {
      v0 = fmaf(fp, __ldg(&J_vir[j_base * 6 + 0]), v0);
      v1 = fmaf(fp, __ldg(&J_vir[j_base * 6 + 1]), v1);
      v2 = fmaf(fp, __ldg(&J_vir[j_base * 6 + 2]), v2);
      v3 = fmaf(fp, __ldg(&J_vir[j_base * 6 + 3]), v3);
      v4 = fmaf(fp, __ldg(&J_vir[j_base * 6 + 4]), v4);
      v5 = fmaf(fp, __ldg(&J_vir[j_base * 6 + 5]), v5);
    }
  }

  const bool fast_rad = rad_sym && rad_sym[atom];
  const int r_start = NN_rad_sum[atom];
  const int r_count = NN_rad[atom];
  for (int j = 0; j < r_count; ++j) {
    const int e = r_start + j;
    const int other = NL_rad[e];
    if (other == atom) continue;
    if (fast_rad) {
      const int g_other = inv_type_order[other];
      float react = 0.0f;
      for (int n = 0; n < N_R; ++n) {
        react = fmaf(__ldg(&J_edge_rad[size_t(e) * N_R + n]), Fp[(size_t(g_other) * p.dim + n) * B + cand], react);
      }
      fx = fmaf(react, x12_rad[e], fx);
      fy = fmaf(react, y12_rad[e], fy);
      fz = fmaf(react, z12_rad[e], fz);
    } else {
      float own = 0.0f;
      for (int n = 0; n < N_R; ++n) {
        own = fmaf(__ldg(&J_edge_rad[size_t(e) * N_R + n]), Fp[(size_t(g) * p.dim + n) * B + cand], own);
      }
      atomicAdd(&force[(size_t(other) * 3 + 0) * B + cand], -own * x12_rad[e]);
      atomicAdd(&force[(size_t(other) * 3 + 1) * B + cand], -own * y12_rad[e]);
      atomicAdd(&force[(size_t(other) * 3 + 2) * B + cand], -own * z12_rad[e]);
    }
  }

  const bool fast_ang = ang_sym && ang_sym[atom];
  const int a_start = NN_ang_sum[atom];
  const int a_count = NN_ang[atom];
  const int cached_ang = (dim_ang < 32) ? dim_ang : 32;
  if (a_count > 0 && cached_ang > 0) {
    for (int m = 0; m < cached_ang; ++m) {
      sh_fp[warp][m][lane] = Fp[(size_t(g) * p.dim + N_R + m) * B + cand];
    }
  }
  for (int j = 0; j < a_count; ++j) {
    const int e = a_start + j;
    const int other = NL_ang[e];
    float ox = 0.0f, oy = 0.0f, oz = 0.0f;
    for (int m = 0; m < cached_ang; ++m) {
      const float fp = sh_fp[warp][m][lane];
      const size_t je = (size_t(e) * dim_ang + m) * 3;
      ox = fmaf(fp, load_j_val(J_edge_ang, je + 0), ox);
      oy = fmaf(fp, load_j_val(J_edge_ang, je + 1), oy);
      oz = fmaf(fp, load_j_val(J_edge_ang, je + 2), oz);
    }
    for (int m = cached_ang; m < dim_ang; ++m) {
      const float fp = Fp[(size_t(g) * p.dim + N_R + m) * B + cand];
      const size_t je = (size_t(e) * dim_ang + m) * 3;
      ox = fmaf(fp, load_j_val(J_edge_ang, je + 0), ox);
      oy = fmaf(fp, load_j_val(J_edge_ang, je + 1), oy);
      oz = fmaf(fp, load_j_val(J_edge_ang, je + 2), oz);
    }
    if (f_edge && fast_ang) {
      f_edge[(size_t(e) * 3 + 0) * B + cand] = ox;
      f_edge[(size_t(e) * 3 + 1) * B + cand] = oy;
      f_edge[(size_t(e) * 3 + 2) * B + cand] = oz;
    } else if (other != atom) {
      atomicAdd(&force[(size_t(other) * 3 + 0) * B + cand], -ox);
      atomicAdd(&force[(size_t(other) * 3 + 1) * B + cand], -oy);
      atomicAdd(&force[(size_t(other) * 3 + 2) * B + cand], -oz);
    }
  }

  if (fast_rad && (f_edge && fast_ang)) {
    force[(size_t(atom) * 3 + 0) * B + cand] += fx;
    force[(size_t(atom) * 3 + 1) * B + cand] += fy;
    force[(size_t(atom) * 3 + 2) * B + cand] += fz;
  } else {
    atomicAdd(&force[(size_t(atom) * 3 + 0) * B + cand], fx);
    atomicAdd(&force[(size_t(atom) * 3 + 1) * B + cand], fy);
    atomicAdd(&force[(size_t(atom) * 3 + 2) * B + cand], fz);
  }
  if (NeedVirial) {
    virial[(size_t(atom) * 6 + 0) * B + cand] += v0;
    virial[(size_t(atom) * 6 + 1) * B + cand] += v1;
    virial[(size_t(atom) * 6 + 2) * B + cand] += v2;
    virial[(size_t(atom) * 6 + 3) * B + cand] += v3;
    virial[(size_t(atom) * 6 + 4) * B + cand] += v4;
    virial[(size_t(atom) * 6 + 5) * B + cand] += v5;
  }
}

template <int l_val>
static __device__ __forceinline__ void fill_Y_and_gradY_l(
  const float* dx, const float* dy, const float* dz,
  const float* zp, const float* re, const float* im,
  float* Y, float* Gx, float* Gy, float* Gz)
{
  constexpr int base = l_val * l_val - 1;
  #pragma unroll
  for (int n1 = 0; n1 <= l_val; ++n1) {
    const int n2_start = (l_val + n1) % 2 == 0 ? 0 : 1;
    float z_factor = 0.0f, dz_factor = 0.0f;
    #pragma unroll
    for (int n2 = n2_start; n2 <= l_val - n1; n2 += 2) {
      float coef = 0.0f;
      if (l_val == 1) coef = Z_COEFFICIENT_1[n1][n2];
      else if (l_val == 2) coef = Z_COEFFICIENT_2[n1][n2];
      else if (l_val == 3) coef = Z_COEFFICIENT_3[n1][n2];
      else if (l_val == 4) coef = Z_COEFFICIENT_4[n1][n2];
      z_factor += coef * zp[n2];
      if (n2 > 0) dz_factor += coef * n2 * zp[n2 - 1];
    }
    if (n1 == 0) {
      Y[base] = z_factor;
      Gx[base] = dz_factor * dz[0];
      Gy[base] = dz_factor * dz[1];
      Gz[base] = dz_factor * dz[2];
    } else {
      const int a_re = base + 2 * n1 - 1;
      const int a_im = base + 2 * n1;
      const float r_n = re[n1];
      const float i_n = im[n1];
      Y[a_re] = r_n * z_factor;
      Y[a_im] = i_n * z_factor;
      const float real_n1 = n1 * re[n1 - 1];
      const float imag_n1 = n1 * im[n1 - 1];
      float rdx0 = dx[0], idy0 = dy[0];
      complex_product(real_n1, imag_n1, rdx0, idy0);
      Gx[a_re] = rdx0 * z_factor + r_n * dz_factor * dz[0];
      Gx[a_im] = idy0 * z_factor + i_n * dz_factor * dz[0];
      float rdx1 = dx[1], idy1 = dy[1];
      complex_product(real_n1, imag_n1, rdx1, idy1);
      Gy[a_re] = rdx1 * z_factor + r_n * dz_factor * dz[1];
      Gy[a_im] = idy1 * z_factor + i_n * dz_factor * dz[1];
      float rdx2 = dx[2], idy2 = dy[2];
      complex_product(real_n1, imag_n1, rdx2, idy2);
      Gz[a_re] = rdx2 * z_factor + r_n * dz_factor * dz[2];
      Gz[a_im] = idy2 * z_factor + i_n * dz_factor * dz[2];
    }
  }
}

template <int L>
static __device__ __forceinline__ void compute_Y_and_gradY(
  const float* dx, const float* dy, const float* dz,
  const float* zp, const float* re, const float* im,
  float* Y, float* Gx, float* Gy, float* Gz)
{
  if (L >= 1) fill_Y_and_gradY_l<1>(dx, dy, dz, zp, re, im, Y, Gx, Gy, Gz);
  if (L >= 2) fill_Y_and_gradY_l<2>(dx, dy, dz, zp, re, im, Y, Gx, Gy, Gz);
  if (L >= 3) fill_Y_and_gradY_l<3>(dx, dy, dz, zp, re, im, Y, Gx, Gy, Gz);
  if (L >= 4) fill_Y_and_gradY_l<4>(dx, dy, dz, zp, re, im, Y, Gx, Gy, Gz);
}

template <int L>
static __global__ void build_angular_edge_geom_kernel(
  int edges, int K_A,
  const float* x12, const float* y12, const float* z12, const float* edges_cache,
  float* edge_geom)
{
  const int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= edges) return;
  constexpr int A = (L + 1) * (L + 1) - 1;
  const float rx = x12[e], ry = y12[e], rz = z12[e];
  const float inv = edges_cache
    ? edges_cache[size_t(e) * (2 * K_A + 1) + 2 * K_A]
    : rsqrtf(rx * rx + ry * ry + rz * rz);
  const float u0 = rx * inv, u1 = ry * inv, u2 = rz * inv;
  const float dx[3] = {(1.0f - u0 * u0) * inv, -u0 * u1 * inv, -u0 * u2 * inv};
  const float dy[3] = {-u0 * u1 * inv, (1.0f - u1 * u1) * inv, -u1 * u2 * inv};
  const float dz[3] = {-u0 * u2 * inv, -u1 * u2 * inv, (1.0f - u2 * u2) * inv};
  float zp[L + 1] = {1.0f}, re[L + 1] = {1.0f}, im[L + 1] = {};
  #pragma unroll
  for (int m = 1; m <= L; ++m) {
    zp[m] = u2 * zp[m - 1];
    re[m] = re[m - 1]; im[m] = im[m - 1];
    complex_product(u0, u1, re[m], im[m]);
  }
  float Y[A], Gx[A], Gy[A], Gz[A];
  compute_Y_and_gradY<L>(dx, dy, dz, zp, re, im, Y, Gx, Gy, Gz);
  const size_t gbase = size_t(e) * 4 * A;
  for (int a = 0; a < A; ++a) {
    edge_geom[gbase + a] = Y[a];
    edge_geom[gbase + A + a] = Gx[a];
    edge_geom[gbase + 2 * A + a] = Gy[a];
    edge_geom[gbase + 3 * A + a] = Gz[a];
  }
}

template <int L, int FixedNA, bool NeedVirial>
static __global__ void find_force_angular_cached(
  int N, int B, FastKernelSpec p,
  const int* inv_type_order,
  const int* NN_sum, const int* NN, const int* NL, const int* type, const int* ang_sym,
  const float* x12, const float* y12, const float* z12,
  const float* edges_cache, const float* edge_geom,
  const float* C_ang_cm, const float* H_ang,
  float* f_edge, float* force, float* virial)
{
  constexpr int A = (L + 1) * (L + 1) - 1;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int atom = blockIdx.x;
  const int cand = blockIdx.y * 32 + lane;
  if (atom >= N) return;

  extern __shared__ float smem[];
  float* sh_fn  = smem;                                       // [4 * MAX_NUM_N]
  float* sh_fnp = sh_fn  + 4 * MAX_NUM_N;                     // [4 * MAX_NUM_N]
  float* sh_Y   = sh_fnp + 4 * MAX_NUM_N;                     // [4 * A]
  float* sh_Gx  = sh_Y   + 4 * A;                             // [4 * A]
  float* sh_Gy  = sh_Gx  + 4 * A;                             // [4 * A]
  float* sh_Gz  = sh_Gy  + 4 * A;                             // [4 * A]
  float* sh_H   = sh_Gz  + 4 * A;                             // [N_A * A * 32]

  const int t1 = type[atom];
  const int g = inv_type_order[atom];
  const int K_A = p.basis_size_angular + 1;
  const int N_A = p.n_max_angular + 1;
  const bool fast = (f_edge != nullptr) && ang_sym && ang_sym[atom];
  const bool valid_cand = cand < B;
  const float* H_atom = H_ang + size_t(g) * A * N_A * B;

  // Cooperative transposed load of H_atom[(a * N_A + n) * B + cand] -> sh_H[(n * A + a) * 32 + lane]
  const int total_na = N_A * A;
  for (int idx = warp; idx < total_na; idx += 4) {
    const int a = idx / N_A;
    const int n = idx % N_A;
    sh_H[(n * A + a) * 32 + lane] = valid_cand ? H_atom[size_t(idx) * B + cand] : 0.0f;
  }
  __syncthreads();

  const int start = NN_sum[atom];
  const int count = NN[atom];
  float fx = 0.0f, fy = 0.0f, fz = 0.0f;
  float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f, v4 = 0.0f, v5 = 0.0f;

  for (int j = warp; j < count; j += 4) {
    const int e = start + j;
    const int other = NL[e];
    const int t2 = type[other];
    const float rx = x12[e], ry = y12[e], rz = z12[e];
    const size_t ebase = size_t(e) * (2 * K_A + 1);
    const size_t gbase = size_t(e) * 4 * A;

    if (lane < K_A) {
      sh_fn[warp * MAX_NUM_N + lane] = edges_cache[ebase + lane];
      sh_fnp[warp * MAX_NUM_N + lane] = edges_cache[ebase + K_A + lane];
    }
    if (lane < A) {
      sh_Y[warp * A + lane]  = edge_geom[gbase + lane];
      sh_Gx[warp * A + lane] = edge_geom[gbase + A + lane];
      sh_Gy[warp * A + lane] = edge_geom[gbase + 2 * A + lane];
      sh_Gz[warp * A + lane] = edge_geom[gbase + 3 * A + lane];
    }
    const float inv = edges_cache[ebase + 2 * K_A];
    const float ux = rx * inv, uy = ry * inv, uz = rz * inv;
    __syncwarp();

    if (valid_cand) {
      const int pair_own = t1 * p.num_types + t2;
      float f_rad = 0.0f, f0 = 0.0f, f1 = 0.0f, f2 = 0.0f;
      const float* wY  = sh_Y  + warp * A;
      const float* wGx = sh_Gx + warp * A;
      const float* wGy = sh_Gy + warp * A;
      const float* wGz = sh_Gz + warp * A;

      if (FixedNA == 5) {
        float gn0 = 0.0f, gn1 = 0.0f, gn2 = 0.0f, gn3 = 0.0f, gn4 = 0.0f;
        float gnp0 = 0.0f, gnp1 = 0.0f, gnp2 = 0.0f, gnp3 = 0.0f, gnp4 = 0.0f;
        const size_t c0 = size_t(pair_own) * 5 * K_A;
        for (int k = 0; k < K_A; ++k) {
          const float fk  = sh_fn[warp * MAX_NUM_N + k];
          const float fpk = sh_fnp[warp * MAX_NUM_N + k];
          const float cv0 = __ldg(&C_ang_cm[(c0 + 0 * K_A + k) * B + cand]);
          const float cv1 = __ldg(&C_ang_cm[(c0 + 1 * K_A + k) * B + cand]);
          const float cv2 = __ldg(&C_ang_cm[(c0 + 2 * K_A + k) * B + cand]);
          const float cv3 = __ldg(&C_ang_cm[(c0 + 3 * K_A + k) * B + cand]);
          const float cv4 = __ldg(&C_ang_cm[(c0 + 4 * K_A + k) * B + cand]);
          gn0 = fmaf(fk, cv0, gn0); gnp0 = fmaf(fpk, cv0, gnp0);
          gn1 = fmaf(fk, cv1, gn1); gnp1 = fmaf(fpk, cv1, gnp1);
          gn2 = fmaf(fk, cv2, gn2); gnp2 = fmaf(fpk, cv2, gnp2);
          gn3 = fmaf(fk, cv3, gn3); gnp3 = fmaf(fpk, cv3, gnp3);
          gn4 = fmaf(fk, cv4, gn4); gnp4 = fmaf(fpk, cv4, gnp4);
        }
        #pragma unroll 1
        for (int a = 0; a < A; ++a) {
          const float h0 = sh_H[(0 * A + a) * 32 + lane];
          const float h1 = sh_H[(1 * A + a) * 32 + lane];
          const float h2 = sh_H[(2 * A + a) * 32 + lane];
          const float h3 = sh_H[(3 * A + a) * 32 + lane];
          const float h4 = sh_H[(4 * A + a) * 32 + lane];
          const float ua = fmaf(h4, gn4, fmaf(h3, gn3, fmaf(h2, gn2, fmaf(h1, gn1, h0 * gn0))));
          const float va = fmaf(h4, gnp4, fmaf(h3, gnp3, fmaf(h2, gnp2, fmaf(h1, gnp1, h0 * gnp0))));
          f_rad = fmaf(va, wY[a],  f_rad);
          f0    = fmaf(ua, wGx[a], f0);
          f1    = fmaf(ua, wGy[a], f1);
          f2    = fmaf(ua, wGz[a], f2);
        }
      } else {
        for (int n = 0; n < N_A; ++n) {
          float gn = 0.0f, gnp = 0.0f;
          const size_t c_base = (size_t(pair_own) * N_A + n) * K_A;
          for (int k = 0; k < K_A; ++k) {
            const float cvo = C_ang_cm[(c_base + k) * B + cand];
            gn  = fmaf(sh_fn[warp * MAX_NUM_N + k],  cvo, gn);
            gnp = fmaf(sh_fnp[warp * MAX_NUM_N + k], cvo, gnp);
          }
          float p_val = 0.0f, qx = 0.0f, qy = 0.0f, qz = 0.0f;
          const float* sh_Hn = sh_H + size_t(n) * A * 32 + lane;
          #pragma unroll 1
          for (int a = 0; a < A; ++a) {
            const float h = sh_Hn[a * 32];
            p_val = fmaf(h, wY[a],  p_val);
            qx    = fmaf(h, wGx[a], qx);
            qy    = fmaf(h, wGy[a], qy);
            qz    = fmaf(h, wGz[a], qz);
          }
          f_rad = fmaf(gnp, p_val, f_rad);
          f0    = fmaf(gn,  qx,    f0);
          f1    = fmaf(gn,  qy,    f1);
          f2    = fmaf(gn,  qz,    f2);
        }
      }
      f0 = fmaf(f_rad, ux, f0);
      f1 = fmaf(f_rad, uy, f1);
      f2 = fmaf(f_rad, uz, f2);

      fx += f0; fy += f1; fz += f2;
      if (fast) {
        if (other != atom) {
          f_edge[(size_t(e) * 3 + 0) * B + cand] = f0;
          f_edge[(size_t(e) * 3 + 1) * B + cand] = f1;
          f_edge[(size_t(e) * 3 + 2) * B + cand] = f2;
        }
      } else {
        atomicAdd(&force[(size_t(other) * 3 + 0) * B + cand], -f0);
        atomicAdd(&force[(size_t(other) * 3 + 1) * B + cand], -f1);
        atomicAdd(&force[(size_t(other) * 3 + 2) * B + cand], -f2);
      }
      if (NeedVirial) {
        v0 -= rx * f0; v1 -= ry * f1; v2 -= rz * f2;
        v3 -= rx * f1; v4 -= ry * f2; v5 -= rz * f0;
      }
    }
    __syncwarp();
  }

  __syncthreads();
  // Reuse smem as reduction buffer [4][NeedVirial ? 9 : 3][32]
  if (valid_cand) {
    smem[(warp * (NeedVirial ? 9 : 3) + 0) * 32 + lane] = fx;
    smem[(warp * (NeedVirial ? 9 : 3) + 1) * 32 + lane] = fy;
    smem[(warp * (NeedVirial ? 9 : 3) + 2) * 32 + lane] = fz;
    if (NeedVirial) {
      smem[(warp * 9 + 3) * 32 + lane] = v0;
      smem[(warp * 9 + 4) * 32 + lane] = v1;
      smem[(warp * 9 + 5) * 32 + lane] = v2;
      smem[(warp * 9 + 6) * 32 + lane] = v3;
      smem[(warp * 9 + 7) * 32 + lane] = v4;
      smem[(warp * 9 + 8) * 32 + lane] = v5;
    }
  }
  __syncthreads();

  if (warp == 0 && valid_cand) {
    constexpr int stride = NeedVirial ? 9 : 3;
    float tfx = 0.0f, tfy = 0.0f, tfz = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
      tfx += smem[(w * stride + 0) * 32 + lane];
      tfy += smem[(w * stride + 1) * 32 + lane];
      tfz += smem[(w * stride + 2) * 32 + lane];
    }
    if (fast) {
      force[(size_t(atom) * 3 + 0) * B + cand] += tfx;
      force[(size_t(atom) * 3 + 1) * B + cand] += tfy;
      force[(size_t(atom) * 3 + 2) * B + cand] += tfz;
    } else {
      atomicAdd(&force[(size_t(atom) * 3 + 0) * B + cand], tfx);
      atomicAdd(&force[(size_t(atom) * 3 + 1) * B + cand], tfy);
      atomicAdd(&force[(size_t(atom) * 3 + 2) * B + cand], tfz);
    }
    if (NeedVirial) {
      for (int d = 0; d < 6; ++d) {
        float tv = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) tv += smem[(w * 9 + 3 + d) * 32 + lane];
        virial[(size_t(atom) * 6 + d) * B + cand] += tv;
      }
    }
  }
}

template <int L, bool Cached, bool NeedVirial>
static __global__ void find_force_angular_fallback(
  int N, int B, FastKernelSpec p,
  const int* inv_type_order,
  const int* NN_sum, const int* NN, const int* NL, const int* type, const int* ang_sym,
  const float* x12, const float* y12, const float* z12, const float* edges_cache,
  const float* C_ang_cm, const float* H_ang,
  float* f_edge, float* force, float* virial)
{
  constexpr int A = (L + 1) * (L + 1) - 1;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int atom = blockIdx.x * 2 + warp;
  const int cand = blockIdx.y * 32 + lane;
  if (atom >= N) return;

  __shared__ float sh_fn[2][MAX_NUM_N];
  __shared__ float sh_fnp[2][MAX_NUM_N];
  __shared__ float sh_unit[2][3];
  __shared__ float sh_Y[2][A];
  __shared__ float sh_Gx[2][A];
  __shared__ float sh_Gy[2][A];
  __shared__ float sh_Gz[2][A];

  const int t1 = type[atom];
  const int g = inv_type_order[atom];
  const int K_A = p.basis_size_angular + 1;
  const int N_A = p.n_max_angular + 1;
  const bool fast = (f_edge != nullptr) && ang_sym && ang_sym[atom];
  const bool valid_cand = cand < B;
  const float* H_atom = H_ang + size_t(g) * A * N_A * B;
  const int start = NN_sum[atom];
  const int count = NN[atom];

  float fx = 0.0f, fy = 0.0f, fz = 0.0f;
  float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f, v4 = 0.0f, v5 = 0.0f;

  for (int j = 0; j < count; ++j) {
    const int e = start + j;
    const int other = NL[e];
    const int t2 = type[other];
    const float rx = x12[e], ry = y12[e], rz = z12[e];

    if (Cached) {
      const size_t base = size_t(e) * (2 * K_A + 1);
      if (lane < K_A) {
        sh_fn[warp][lane] = edges_cache[base + lane];
        sh_fnp[warp][lane] = edges_cache[base + K_A + lane];
      }
      if (lane == 0) {
        const float inv = edges_cache[base + 2 * K_A];
        const float u0 = rx * inv, u1 = ry * inv, u2 = rz * inv;
        sh_unit[warp][0] = u0; sh_unit[warp][1] = u1; sh_unit[warp][2] = u2;
        const float dx[3] = {(1.0f - u0 * u0) * inv, -u0 * u1 * inv, -u0 * u2 * inv};
        const float dy[3] = {-u0 * u1 * inv, (1.0f - u1 * u1) * inv, -u1 * u2 * inv};
        const float dz[3] = {-u0 * u2 * inv, -u1 * u2 * inv, (1.0f - u2 * u2) * inv};
        float zp[L + 1] = {1.0f}, re[L + 1] = {1.0f}, im[L + 1] = {};
        #pragma unroll
        for (int m = 1; m <= L; ++m) {
          zp[m] = u2 * zp[m - 1];
          re[m] = re[m - 1]; im[m] = im[m - 1];
          complex_product(u0, u1, re[m], im[m]);
        }
        compute_Y_and_gradY<L>(dx, dy, dz, zp, re, im, sh_Y[warp], sh_Gx[warp], sh_Gy[warp], sh_Gz[warp]);
      }
    } else {
      if (lane == 0) {
        const float d = sqrtf(rx * rx + ry * ry + rz * rz);
        const float inv = 1.0f / d;
        const float rc = 0.5f * (p.rc_angular[t1] + p.rc_angular[t2]);
        const float rcinv = 1.0f / rc;
        float fc, fcp, fn[MAX_NUM_N], fnp[MAX_NUM_N];
        find_fc_and_fcp(rc, rcinv, d, fc, fcp);
        find_fn_and_fnp(p.basis_size_angular, rcinv, d, fc, fcp, fn, fnp);
        for (int k = 0; k < K_A; ++k) {
          sh_fn[warp][k] = fn[k];
          sh_fnp[warp][k] = fnp[k];
        }
        const float u0 = rx * inv, u1 = ry * inv, u2 = rz * inv;
        sh_unit[warp][0] = u0; sh_unit[warp][1] = u1; sh_unit[warp][2] = u2;
        const float dx[3] = {(1.0f - u0 * u0) * inv, -u0 * u1 * inv, -u0 * u2 * inv};
        const float dy[3] = {-u0 * u1 * inv, (1.0f - u1 * u1) * inv, -u1 * u2 * inv};
        const float dz[3] = {-u0 * u2 * inv, -u1 * u2 * inv, (1.0f - u2 * u2) * inv};
        float zp[L + 1] = {1.0f}, re[L + 1] = {1.0f}, im[L + 1] = {};
        #pragma unroll
        for (int m = 1; m <= L; ++m) {
          zp[m] = u2 * zp[m - 1];
          re[m] = re[m - 1]; im[m] = im[m - 1];
          complex_product(u0, u1, re[m], im[m]);
        }
        compute_Y_and_gradY<L>(dx, dy, dz, zp, re, im, sh_Y[warp], sh_Gx[warp], sh_Gy[warp], sh_Gz[warp]);
      }
    }
    __syncwarp();

    if (valid_cand) {
      const int pair_own = t1 * p.num_types + t2;
      float f_rad = 0.0f;
      float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f;

      for (int n0 = 0; n0 < N_A; n0 += 5) {
        const int n_cnt = (N_A - n0 < 5) ? (N_A - n0) : 5;
        float gn[5] = {}, gnp[5] = {};
        for (int k = 0; k < K_A; ++k) {
          const float fk = sh_fn[warp][k];
          const float fpk = sh_fnp[warp][k];
          for (int m = 0; m < n_cnt; ++m) {
            const int co = get_c_index(pair_own, n0 + m, k, p.n_max_angular, p.basis_size_angular, 0);
            const float cvo = C_ang_cm[size_t(co) * B + cand];
            gn[m] = fmaf(fk, cvo, gn[m]);
            gnp[m] = fmaf(fpk, cvo, gnp[m]);
          }
        }
        for (int a = 0; a < A; ++a) {
          float ua = 0.0f, va = 0.0f;
          const float* H_a = H_atom + (size_t(a) * N_A + n0) * B + cand;
          for (int m = 0; m < n_cnt; ++m) {
            const float h = H_a[size_t(m) * B];
            ua = fmaf(h, gn[m], ua);
            va = fmaf(h, gnp[m], va);
          }
          f_rad = fmaf(va, sh_Y[warp][a], f_rad);
          f0 = fmaf(ua, sh_Gx[warp][a], f0);
          f1 = fmaf(ua, sh_Gy[warp][a], f1);
          f2 = fmaf(ua, sh_Gz[warp][a], f2);
        }
      }
      f0 = fmaf(f_rad, sh_unit[warp][0], f0);
      f1 = fmaf(f_rad, sh_unit[warp][1], f1);
      f2 = fmaf(f_rad, sh_unit[warp][2], f2);

      fx += f0;
      fy += f1;
      fz += f2;
      if (fast) {
        if (other != atom) {
          f_edge[(size_t(e) * 3 + 0) * B + cand] = f0;
          f_edge[(size_t(e) * 3 + 1) * B + cand] = f1;
          f_edge[(size_t(e) * 3 + 2) * B + cand] = f2;
        }
      } else {
        atomicAdd(&force[(size_t(other) * 3 + 0) * B + cand], -f0);
        atomicAdd(&force[(size_t(other) * 3 + 1) * B + cand], -f1);
        atomicAdd(&force[(size_t(other) * 3 + 2) * B + cand], -f2);
      }
      if (NeedVirial) {
        v0 -= rx * f0; v1 -= ry * f1; v2 -= rz * f2;
        v3 -= rx * f1; v4 -= ry * f2; v5 -= rz * f0;
      }
    }
    __syncwarp();
  }

  if (!valid_cand) return;
  if (fast) {
    force[(size_t(atom) * 3 + 0) * B + cand] += fx;
    force[(size_t(atom) * 3 + 1) * B + cand] += fy;
    force[(size_t(atom) * 3 + 2) * B + cand] += fz;
  } else {
    atomicAdd(&force[(size_t(atom) * 3 + 0) * B + cand], fx);
    atomicAdd(&force[(size_t(atom) * 3 + 1) * B + cand], fy);
    atomicAdd(&force[(size_t(atom) * 3 + 2) * B + cand], fz);
  }
  if (NeedVirial) {
    virial[(size_t(atom) * 6 + 0) * B + cand] += v0;
    virial[(size_t(atom) * 6 + 1) * B + cand] += v1;
    virial[(size_t(atom) * 6 + 2) * B + cand] += v2;
    virial[(size_t(atom) * 6 + 3) * B + cand] += v3;
    virial[(size_t(atom) * 6 + 4) * B + cand] += v4;
    virial[(size_t(atom) * 6 + 5) * B + cand] += v5;
  }
}

static __global__ void gather_angular_reaction_kernel(
  int N, int B,
  const int* NN_sum, const int* NN, const int* ang_sym, const int* rev_edge,
  const float* f_edge, float* force)
{
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int atom = blockIdx.x * 4 + warp;
  const int cand = blockIdx.y * 32 + lane;
  if (atom >= N || cand >= B) return;
  if (!ang_sym[atom]) return;

  const int start = NN_sum[atom];
  const int count = NN[atom];
  float fx = 0.0f, fy = 0.0f, fz = 0.0f;
  for (int j = 0; j < count; ++j) {
    const int re = rev_edge[start + j];
    if (re >= 0) {
      fx -= f_edge[(size_t(re) * 3 + 0) * B + cand];
      fy -= f_edge[(size_t(re) * 3 + 1) * B + cand];
      fz -= f_edge[(size_t(re) * 3 + 2) * B + cand];
    }
  }
  force[(size_t(atom) * 3 + 0) * B + cand] += fx;
  force[(size_t(atom) * 3 + 1) * B + cand] += fy;
  force[(size_t(atom) * 3 + 2) * B + cand] += fz;
}

static __global__ void add_cached_zbl_batched(
  int N, int B, const double* ze, const float* zf, const float* zv,
  double* energy, float* force, float* virial)
{
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int atom = blockIdx.x * 4 + warp;
  const int cand = blockIdx.y * 32 + lane;
  if (atom >= N || cand >= B) return;
  energy[size_t(atom) * B + cand] += ze[atom];
  force[(size_t(atom) * 3 + 0) * B + cand] += zf[atom];
  force[(size_t(atom) * 3 + 1) * B + cand] += zf[N + atom];
  force[(size_t(atom) * 3 + 2) * B + cand] += zf[2 * N + atom];
  for (int d = 0; d < 6; ++d) {
    virial[(size_t(atom) * 6 + d) * B + cand] += zv[size_t(d) * N + atom];
  }
}

// ============================================================================
// 8. Batched Device-Side Loss Reductions (over [Nc, B] and [P*(T+1)])
// ============================================================================

static __global__ void batched_energy_residual_kernel(
  int Nc, int B, const int* Na, const int* Na_sum,
  const double* energy, const double* elec_energy, const double* energy_ref,
  double* residual, double* struct_etot, bool has_elec, bool save_etot)
{
  const int nc = blockIdx.x;
  if (nc >= Nc) return;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int cand = blockIdx.y * 32 + lane;
  const bool valid = cand < B;
  const int na = Na[nc], N1 = Na_sum[nc], N2 = N1 + na;
  __shared__ double sh[4 * 32];
  double sum = 0.0;
  if (valid) {
    for (int n = N1 + warp; n < N2; n += 4) sum += energy[size_t(n) * B + cand];
  }
  sh[warp * 32 + lane] = sum;
  __syncthreads();
  if (warp == 0 && valid) {
    double tot = sh[0 * 32 + lane] + sh[1 * 32 + lane] + sh[2 * 32 + lane] + sh[3 * 32 + lane];
    if (has_elec) tot += elec_energy[size_t(nc) * B + cand];
    if (save_etot) struct_etot[size_t(nc) * B + cand] = tot;
    residual[size_t(nc) * B + cand] = tot / double(na) - energy_ref[nc];
  }
}

static __global__ void batched_energy_shift_kernel(
  int Nc, int B, const double* residual, const float* e_weight, double* shift_out)
{
  const int cand = blockIdx.x * 32 + threadIdx.x;
  if (cand >= B) return;
  double sum = 0.0, wsum = 0.0;
  for (int nc = 0; nc < Nc; ++nc) {
    const double w = double(e_weight[nc]);
    sum += residual[size_t(nc) * B + cand] * w;
    wsum += w;
  }
  shift_out[cand] = wsum > 0.0 ? sum / wsum : sum;
}

static __global__ void batched_energy_sq_kernel(
  int Nc, int B, const double* shift, const float* e_weight, double* residual)
{
  const int nc = blockIdx.x;
  const int cand = blockIdx.y * 32 + threadIdx.x;
  if (nc >= Nc || cand >= B) return;
  const double d = residual[size_t(nc) * B + cand] - shift[cand];
  residual[size_t(nc) * B + cand] = d * d * double(e_weight[nc]);
}

static __global__ void batched_force_error_kernel(
  int Nc, int B, float force_delta,
  const int* Na, const int* Na_sum, const int* type, const float* type_weight,
  const float* force, const float* force_ref, int N, double* struct_err)
{
  const int nc = blockIdx.x;
  if (nc >= Nc) return;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int cand = blockIdx.y * 32 + lane;
  const bool valid = cand < B;
  const int N1 = Na_sum[nc], N2 = N1 + Na[nc];
  __shared__ double sh[4 * 32];
  double sum = 0.0;
  if (valid) {
    for (int n = N1 + warp; n < N2; n += 4) {
      const float fx_r = force_ref[n];
      const float fy_r = force_ref[n + N];
      const float fz_r = force_ref[n + 2 * N];
      const double dx = double(force[(size_t(n) * 3 + 0) * B + cand]) - double(fx_r);
      const double dy = double(force[(size_t(n) * 3 + 1) * B + cand]) - double(fy_r);
      const double dz = double(force[(size_t(n) * 3 + 2) * B + cand]) - double(fz_r);
      double d2 = dx * dx + dy * dy + dz * dz;
      const float tw = type_weight[type[n]];
      d2 *= double(tw) * double(tw);
      if (force_delta > 0.0f) {
        const float fmag = sqrtf(fx_r * fx_r + fy_r * fy_r + fz_r * fz_r);
        d2 *= double(force_delta) / double(force_delta + fmag);
      }
      sum += d2;
    }
  }
  sh[warp * 32 + lane] = sum;
  __syncthreads();
  if (warp == 0 && valid) {
    struct_err[size_t(nc) * B + cand] =
      sh[0 * 32 + lane] + sh[1 * 32 + lane] + sh[2 * 32 + lane] + sh[3 * 32 + lane];
  }
}

static __global__ void batched_virial_error_kernel(
  int Nc, int B, float shear_weight,
  const int* Na, const int* Na_sum,
  const float* virial, const float* elec_virial, const float* virial_ref,
  bool has_elec, double* struct_err)
{
  const int nc = blockIdx.x;
  if (nc >= Nc) return;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int cand = blockIdx.y * 32 + lane;
  const bool valid = cand < B;
  const int na = Na[nc], N1 = Na_sum[nc], N2 = N1 + na;
  __shared__ double sh[4 * 32];
  double v_sum[6] = {};
  if (valid) {
    for (int n = N1 + warp; n < N2; n += 4) {
      for (int d = 0; d < 6; ++d) v_sum[d] += double(virial[(size_t(n) * 6 + d) * B + cand]);
    }
  }
  double err = 0.0;
  for (int d = 0; d < 6; ++d) {
    sh[warp * 32 + lane] = v_sum[d];
    __syncthreads();
    if (warp == 0 && valid) {
      double tot = sh[0 * 32 + lane] + sh[1 * 32 + lane] + sh[2 * 32 + lane] + sh[3 * 32 + lane];
      if (has_elec) tot += double(elec_virial[(size_t(nc) * 6 + d) * B + cand]);
      const double diff = tot / double(na) - double(virial_ref[size_t(d) * Nc + nc]);
      err += (d >= 3) ? (double(shear_weight) * diff * diff) : (diff * diff);
    }
    __syncthreads();
  }
  if (warp == 0 && valid) struct_err[size_t(nc) * B + cand] = err;
}

static __global__ void batched_charge_error_kernel(
  int Nc, int B, const int* Na, const int* Na_sum,
  const float* charge_raw, const float* charge_ref, double* struct_err)
{
  const int nc = blockIdx.x;
  if (nc >= Nc) return;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int cand = blockIdx.y * 32 + lane;
  const bool valid = cand < B;
  const int na = Na[nc], N1 = Na_sum[nc], N2 = N1 + na;
  __shared__ double sh[4 * 32];
  double sum = 0.0;
  if (valid) {
    for (int n = N1 + warp; n < N2; n += 4) sum += double(charge_raw[size_t(n) * B + cand]);
  }
  sh[warp * 32 + lane] = sum;
  __syncthreads();
  if (warp == 0 && valid) {
    const double tot = sh[0 * 32 + lane] + sh[1 * 32 + lane] + sh[2 * 32 + lane] + sh[3 * 32 + lane];
    const double diff = (tot - double(charge_ref[nc])) / double(na);
    struct_err[size_t(nc) * B + cand] = diff * diff;
  }
}

// Mode: 0 = structure (energy/charge), 1 = force, 2 = virial
static __global__ void batched_reduce_and_add_fitness_kernel(
  int Nc, int B, int pop_size, int p_offset, int num_types,
  double lambda, int mode, int components,
  const int* Na, const unsigned char* has_type, const unsigned char* valid_mask,
  const float* weight, const double* struct_err, bool use_weight, double* fitness_total)
{
  const int t = blockIdx.x;
  const int cand = blockIdx.y * 32 + threadIdx.x;
  if (t > num_types || cand >= B) return;
  double sum = 0.0, count = 0.0;
  for (int nc = 0; nc < Nc; ++nc) {
    if (!has_type[t * Nc + nc] || (valid_mask && !valid_mask[nc])) continue;
    double val = struct_err[size_t(nc) * B + cand];
    if (use_weight) val *= double(weight[nc]) * double(weight[nc]);
    sum += val;
    count += (mode == 1) ? 3.0 * double(Na[nc]) : ((mode == 2) ? double(components) : 1.0);
  }
  const double rmse = count > 0.0 ? sqrt(sum / count) : 0.0;
  fitness_total[t * pop_size + p_offset + cand] += lambda * rmse;
}

static __global__ void batched_ediff_and_add_fitness_kernel(
  int B, int pop_size, int p_offset, int num_types, double lambda_d,
  int groups, const int* offsets, const int* indices,
  const double* coefficients, const double* references, const double* weights,
  const double* struct_etot, double* fitness_total)
{
  const int cand = blockIdx.x * 32 + threadIdx.x;
  if (cand >= B) return;
  double sum = 0.0;
  for (int g = 0; g < groups; ++g) {
    double diff = -references[g];
    for (int i = offsets[g]; i < offsets[g + 1]; ++i) {
      diff += coefficients[i] * struct_etot[size_t(indices[i]) * B + cand];
    }
    sum += weights[g] * diff * diff;
  }
  const double rmse = groups ? sqrt(sum / double(groups)) : 0.0;
  const double add = lambda_d * rmse;
  for (int t = 0; t <= num_types; ++t) {
    fitness_total[t * pop_size + p_offset + cand] += add;
  }
}

static __global__ void prepare_real_coeff_fast_kernel(
  int count, float alpha, float two_alpha_over_sqrt_pi,
  const float* x, const float* y, const float* z, float* erfc_r, float* f2_coeff)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const float d = sqrtf(x[i] * x[i] + y[i] * y[i] + z[i] * z[i]);
  const float inv = 1.0f / d;
  const float e = erfcf(alpha * d) * inv;
  erfc_r[i] = e;
  f2_coeff[i] = (e + two_alpha_over_sqrt_pi * expf(-alpha * alpha * d * d)) *
    (-0.5f * K_C_SP) * inv * inv;
}

static __global__ void add_model_loss_to_fitness_kernel(int count, const double* model_loss, double* total)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) total[i] += model_loss[i];
}

} // namespace

#endif // !USE_HIP && !USE_CJ

NEP_Fast_Engine::~NEP_Fast_Engine()
{
  release();
}

void NEP_Fast_Engine::release()
{
#if !defined(USE_HIP) && !defined(USE_CJ)
  if (!initialized_ && !cublas_ && caches_.empty()) return;
  int previous = 0;
  CHECK(gpuGetDevice(&previous));
  CHECK(gpuSetDevice(0));
  caches_.clear();
  free_vec(C_rad_packed_); free_vec(C_ang_packed_);
  free_vec(C_rad_cm_); free_vec(C_ang_cm_);
  free_vec(ann_W0_); free_vec(ann_b0_); free_vec(ann_W1_); free_vec(ann_b1_); free_vec(ann_W2_); free_vec(ann_b2_);
  free_vec(Q_rad_); free_vec(S_ang_); free_vec(Q_scaled_);
  free_vec(Q_cm_); free_vec(Z1_cm_); free_vec(Z2_cm_);
  free_vec(Fp_); free_vec(q_deriv_); free_vec(q_deriv_cm_);
  free_vec(W_rad_);
  free_vec(f_edge_);
  free_vec(elec_energy_); free_vec(elec_virial_);
  free_vec(S_real_); free_vec(S_imag_); free_vec(rec_energy_); free_vec(rec_virial_);
  free_vec(struct_err_); free_vec(struct_etot_); free_vec(loss_tmp_); free_vec(model_loss_);
  free_vec(Q_frozen_cm_); free_vec(J_own_); free_vec(J_vir_); free_vec(J_edge_rad_); free_vec(J_edge_ang_);
  free_vec(J_edge_ang_h_);
  frozen_c_dataset_ = nullptr;
  frozen_c_cache_valid_ = false;
  frozen_c_cache_has_vir_ = false;
  frozen_c_cache_version_ = 0;
  frozen_c_active_ = false;
  frozen_c_version_ = 0;
  use_frozen_fp16_ = false;
  if (done_event_) {
    cudaEventDestroy(done_event_);
    done_event_ = nullptr;
  }
  if (start_event_) {
    cudaEventDestroy(start_event_);
    start_event_ = nullptr;
  }
  if (stream_) {
    cudaStreamDestroy(stream_);
    stream_ = nullptr;
  }
  if (cublas_) {
    cublasDestroy(cublas_);
    cublas_ = nullptr;
  }
  initialized_ = false;
  batch_width_ = 0;
  CHECK(gpuSetDevice(previous));
#endif
}

bool NEP_Fast_Engine::cache_fits(size_t needed, size_t extra_reserve, int device_id)
{
#if defined(USE_HIP) || defined(USE_CJ)
  (void)needed; (void)extra_reserve; (void)device_id;
  return false;
#else
  int previous = 0;
  if (gpuGetDevice(&previous) != gpuSuccess) return false;
  if (gpuSetDevice(device_id) != gpuSuccess) return false;
  size_t free_bytes = 0, total_bytes = 0;
  const gpuError_t err = gpuMemGetInfo(&free_bytes, &total_bytes);
  gpuSetDevice(previous);
  if (err != gpuSuccess) return false;
  const size_t reserve = get_vram_reserve_bytes(total_bytes) + extra_reserve;
  return free_bytes > reserve && (free_bytes - reserve) >= needed;
#endif
}

#if !defined(USE_HIP) && !defined(USE_CJ)
void NEP_Fast_Engine::invalidate_graphs_for(const Dataset* ds)
{
  for (auto& c : caches_) {
    if (c->dataset != ds) continue;
    if (c->graph_exec) { cudaGraphExecDestroy(c->graph_exec); c->graph_exec = nullptr; }
    if (c->graph) { cudaGraphDestroy(c->graph); c->graph = nullptr; }
    c->graph_valid = false;
    if (c->frozen_graph_exec) { cudaGraphExecDestroy(c->frozen_graph_exec); c->frozen_graph_exec = nullptr; }
    if (c->frozen_graph) { cudaGraphDestroy(c->frozen_graph); c->frozen_graph = nullptr; }
    c->frozen_graph_valid = false;
  }
  if (frozen_c_cache_valid_ && frozen_c_dataset_ == ds) {
    frozen_c_cache_valid_ = false;
    frozen_c_dataset_ = nullptr;
  }
}

bool NEP_Fast_Engine::ensure_vram_for(size_t needed, size_t extra_reserve, const BatchCache* pinned)
{
  if (cache_fits(needed, extra_reserve, 0)) return true;

  // Tier 1: drop optional angular edge caches from LRU BatchCaches first
  while (!cache_fits(needed, extra_reserve, 0)) {
    BatchCache* victim = nullptr;
    for (auto& c : caches_) {
      if (c.get() == pinned) continue;
      if (!c->has_angular_geom && !c->has_angular_edges) continue;
      if (!victim || c->last_used_step < victim->last_used_step) {
        victim = c.get();
      }
    }
    if (!victim) break;
    free_vec(victim->angular_edge_geom);
    free_vec(victim->angular_edges);
    victim->has_angular_geom = false;
    victim->has_angular_edges = false;
    invalidate_graphs_for(victim->dataset);
  }

  // Tier 2: evict entire LRU BatchCache entries if still needed
  while (!cache_fits(needed, extra_reserve, 0)) {
    auto victim_it = caches_.end();
    for (auto it = caches_.begin(); it != caches_.end(); ++it) {
      if (it->get() == pinned) continue;
      if (victim_it == caches_.end() || (*it)->last_used_step < (*victim_it)->last_used_step) {
        victim_it = it;
      }
    }
    if (victim_it == caches_.end()) break;
    invalidate_graphs_for((*victim_it)->dataset);
    caches_.erase(victim_it);
  }

  return cache_fits(needed, extra_reserve, 0);
}
#endif

bool NEP_Fast_Engine::initialize(const NEP_Fast_Model_Spec& spec, int max_atoms, int max_configs)
{
#if defined(USE_HIP) || defined(USE_CJ)
  (void)spec; (void)max_atoms; (void)max_configs;
  return false;
#else
  release();
  if (spec.L_max < 1 || spec.L_max > 4 || spec.n_max_angular > 8 || spec.n_max_radial > 12) {
    return false;
  }
  CHECK(gpuSetDevice(0));
  spec_ = spec;
  max_atoms_ = std::max(max_atoms, 1);
  max_configs_ = std::max(max_configs, 1);

  if (cublasCreate(&cublas_) != CUBLAS_STATUS_SUCCESS) {
    cublas_ = nullptr;
    return false;
  }
  const char* cmp_nep = std::getenv("GPUMD_NEP_COMPARE");
  const char* cmp_qnep = std::getenv("GPUMD_QNEP_COMPARE");
  const bool compare_mode = (cmp_nep && std::strcmp(cmp_nep, "1") == 0) ||
                            (cmp_qnep && std::strcmp(cmp_qnep, "1") == 0);
  int cc_major = 0;
  cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, 0);

  const char* tf32_env = std::getenv("GPUMD_NEP_TF32");
  if (tf32_env && std::strcmp(tf32_env, "0") == 0) {
    cublasSetMathMode(cublas_, CUBLAS_DEFAULT_MATH);
  } else if ((tf32_env && std::strcmp(tf32_env, "1") == 0) || (!compare_mode && cc_major >= 8)) {
    cublasSetMathMode(cublas_, CUBLAS_TF32_TENSOR_OP_MATH);
  } else {
    cublasSetMathMode(cublas_, CUBLAS_DEFAULT_MATH);
  }

  const char* fp16_env = std::getenv("GPUMD_NEP_FROZEN_FP16");
  if (compare_mode || (fp16_env && std::strcmp(fp16_env, "0") == 0)) {
    use_frozen_fp16_ = false;
  } else if (fp16_env && std::strcmp(fp16_env, "1") == 0) {
    use_frozen_fp16_ = true;
  } else {
    use_frozen_fp16_ = (cc_major >= 7);
  }
  CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
  CHECK(cudaEventCreateWithFlags(&start_event_, cudaEventDisableTiming));
  CHECK(cudaEventCreateWithFlags(&done_event_, cudaEventDisableTiming));
  if (cublasSetStream(cublas_, stream_) != CUBLAS_STATUS_SUCCESS) {
    release();
    return false;
  }

  int max_B = 32;
  int req_B = spec_.population_size;
  if (const char* env = std::getenv("GPUMD_NEP_BATCH_WIDTH")) {
    const int v = std::atoi(env);
    if (v > 0) {
      req_B = std::min(req_B, v);
      max_B = 64;
    }
  }
  req_B = std::min(req_B, max_B);

  int chosen = 0;
  for (int b = req_B; b >= 4; b = (b > 32 ? 32 : (b > 16 ? 16 : (b > 8 ? 8 : (b > 4 ? 4 : 0))))) {
    if (allocate_workspace(b)) {
      chosen = b;
      break;
    }
    if (b == 4) break;
  }
  if (chosen == 0) {
    release();
    return false;
  }
  batch_width_ = chosen;
  initialized_ = true;
  return true;
#endif
}

#if !defined(USE_HIP) && !defined(USE_CJ)
bool NEP_Fast_Engine::allocate_workspace(int B)
{
  const size_t N = size_t(max_atoms_);
  const size_t Nc = size_t(max_configs_);
  const size_t T = size_t(spec_.num_types);
  const size_t N_R = size_t(spec_.n_max_radial + 1);
  const size_t K_R = size_t(spec_.basis_size_radial + 1);
  const size_t N_A = size_t(spec_.n_max_angular + 1);
  const size_t K_A = size_t(spec_.basis_size_angular + 1);
  const size_t A = size_t((spec_.L_max + 1) * (spec_.L_max + 1) - 1);
  const size_t dim = size_t(spec_.dim);
  const size_t neu1 = size_t(spec_.num_neurons1);
  const size_t neu2 = size_t(spec_.num_neurons2);
  const size_t n_out = spec_.is_charge ? 2 : 1;

  const size_t N_pad = N + 32 * T;
  const size_t z2_per_atom =
    (spec_.num_hidden_layers == 2) ? (neu2 + neu1) : (spec_.is_charge ? neu1 : 0);

  size_t floats =
    T * T * K_R * N_R * B * 2 +
    T * T * K_A * N_A * B * 2 +
    T * neu1 * dim * B +
    T * neu1 * B +
    (spec_.num_hidden_layers == 2 ? (T * neu2 * neu1 * B + T * neu2 * B + T * neu2 * B + B) : (T * n_out * neu1 * B + B)) +
    N * N_R * B +
    N * A * N_A * B +
    N * dim * B * (spec_.is_charge ? 3 : 2) +
    N_pad * dim * B * (spec_.is_charge ? 2 : 1) +
    N_pad * (neu1 + z2_per_atom) * B +
    N * 3 * B +
    N * 6 * B +
    N * T * K_R * B +
    (spec_.is_charge ? (N * 3 * B + Nc * 6 * B) : 0);
  size_t doubles = N * B + Nc * B * (spec_.is_charge ? 3 : 2) + B;
  size_t bytes = floats * sizeof(float) + doubles * sizeof(double);
  if (!cache_fits(bytes, 0, 0)) return false;

  bool ok =
    C_rad_packed_.try_allocate(T * T * K_R * N_R * B) &&
    C_ang_packed_.try_allocate(T * T * K_A * N_A * B) &&
    C_rad_cm_.try_allocate(T * T * N_R * K_R * B) &&
    C_ang_cm_.try_allocate(T * T * N_A * K_A * B) &&
    ann_W0_.try_allocate(T * neu1 * dim * B) &&
    ann_b0_.try_allocate(T * neu1 * B) &&
    ann_W1_.try_allocate(spec_.num_hidden_layers == 2 ? T * neu2 * neu1 * B : T * n_out * neu1 * B) &&
    ann_b1_.try_allocate(spec_.num_hidden_layers == 2 ? T * neu2 * B : size_t(B)) &&
    Q_rad_.try_allocate(N * N_R * B) &&
    S_ang_.try_allocate(N * A * N_A * B) &&
    Q_scaled_.try_allocate(N * dim * B) &&
    Q_cm_.try_allocate(N_pad * dim * B) &&
    Z1_cm_.try_allocate(N_pad * neu1 * B) &&
    (z2_per_atom == 0 || Z2_cm_.try_allocate(N_pad * z2_per_atom * B)) &&
    Fp_.try_allocate(N * dim * B) &&
    energy_.try_allocate(N * B) &&
    force_.try_allocate(N * 3 * B) &&
    virial_.try_allocate(N * 6 * B) &&
    W_rad_.try_allocate(N * T * K_R * B) &&
    struct_err_.try_allocate(Nc * B) &&
    struct_etot_.try_allocate(Nc * B) &&
    loss_tmp_.try_allocate(B) &&
    model_loss_.try_allocate(size_t(spec_.num_types + 1) * spec_.population_size);

  if (ok && spec_.num_hidden_layers == 2) {
    ok = ann_W2_.try_allocate(T * neu2 * B) && ann_b2_.try_allocate(B);
  }
  if (ok && spec_.is_charge) {
    ok = q_deriv_.try_allocate(N * dim * B) &&
         q_deriv_cm_.try_allocate(N_pad * dim * B) &&
         charge_raw_.try_allocate(N * B) &&
         charge_shifted_.try_allocate(N * B) &&
         D_real_.try_allocate(N * B) &&
         elec_energy_.try_allocate(Nc * B) &&
         elec_virial_.try_allocate(Nc * 6 * B);
  }
  return ok;
}

void NEP_Fast_Engine::build_greens_cache(BatchCache& cache, Dataset& dataset)
{
  int green_max_na = 256;
  if (const char* env = std::getenv("GPUMD_QNEP_GREEN_MAX_NA")) {
    green_max_na = std::max(0, std::atoi(env));
  }
  const bool build_vir = (spec_.lambda_v != 0.0);

  std::vector<int> g_ids, fb_ids, phi_off, psi_off, vir_off;
  size_t total_phi = 0, total_psi = 0, total_vir = 0;
  for (int nc = 0; nc < dataset.Nc; ++nc) {
    const int na = dataset.Na_cpu[nc];
    if (na <= green_max_na) {
      g_ids.push_back(nc);
      phi_off.push_back(int(total_phi));
      psi_off.push_back(int(total_psi));
      vir_off.push_back(int(total_vir));
      const size_t m = size_t(na) * na;
      total_phi += m;
      total_psi += 3 * m;
      total_vir += build_vir ? 6 * m : 0;
    } else {
      fb_ids.push_back(nc);
    }
  }

  // Check VRAM for Green's tensors; if too large, demote largest structures to fallback
  size_t green_bytes = (total_phi + total_psi + total_vir) * sizeof(float);
  while (!g_ids.empty() && !cache_fits(green_bytes, 64ULL * 1024ULL * 1024ULL, 0)) {
    // Drop last structure
    const int nc = g_ids.back();
    g_ids.pop_back();
    phi_off.pop_back(); psi_off.pop_back(); vir_off.pop_back();
    fb_ids.push_back(nc);
    const size_t m = size_t(dataset.Na_cpu[nc]) * dataset.Na_cpu[nc];
    total_phi -= m;
    total_psi -= 3 * m;
    total_vir -= build_vir ? 6 * m : 0;
    green_bytes = (total_phi + total_psi + total_vir) * sizeof(float);
  }

  cache.num_green_structs = int(g_ids.size());
  cache.num_fallback_structs = int(fb_ids.size());
  cache.has_greens = cache.num_green_structs > 0;
  cache.all_greens = cache.num_fallback_structs == 0;
  cache.green_max_na = green_max_na;

  // Build k-points once (needed for building Green's tensors and/or fallback)
  cache.kpoint_offset.resize(dataset.Nc + 1);
  // Compute k-points on host/GPU using existing find_k_and_G logic via CPU for simplicity & exactness
  // Wait: let's compute k-points on GPU using a small local kernel or host loop matching find_k_and_G!
  // Host loop over Nc structures is tiny (<1ms) and exact, and avoids duplicating find_k_and_G.
  std::vector<int> k_offsets(dataset.Nc + 1, 0);
  std::vector<float> h_kx, h_ky, h_kz, h_G;
  const float two_pi = 6.2831853f;
  for (int nc = 0; nc < dataset.Nc; ++nc) {
    k_offsets[nc] = int(h_kx.size());
    if (!dataset.structures[nc].pbc) continue;
    const float* box = dataset.structures[nc].box_original;
    const float det = box[0] * (box[4] * box[8] - box[5] * box[7]) +
                      box[1] * (box[5] * box[6] - box[3] * box[8]) +
                      box[2] * (box[3] * box[7] - box[4] * box[6]);
    const float a1[3] = {box[0], box[3], box[6]};
    const float a2[3] = {box[1], box[4], box[7]};
    const float a3[3] = {box[2], box[5], box[8]};
    auto cross = [](const float u[3], const float v[3], float w[3]) {
      w[0] = u[1] * v[2] - u[2] * v[1];
      w[1] = u[2] * v[0] - u[0] * v[2];
      w[2] = u[0] * v[1] - u[1] * v[0];
    };
    auto area = [](const float u[3], const float v[3]) {
      const float s1 = u[1] * v[2] - u[2] * v[1];
      const float s2 = u[2] * v[0] - u[0] * v[2];
      const float s3 = u[0] * v[1] - u[1] * v[0];
      return std::sqrt(s1 * s1 + s2 * s2 + s3 * s3);
    };
    float b1[3], b2[3], b3[3];
    cross(a2, a3, b1); cross(a3, a1, b2); cross(a1, a2, b3);
    const float two_pi_over_det = two_pi / det;
    for (int d = 0; d < 3; ++d) {
      b1[d] *= two_pi_over_det; b2[d] *= two_pi_over_det; b3[d] *= two_pi_over_det;
    }
    const float vol_k = two_pi * two_pi * two_pi / std::abs(det);
    const int n1_max = int(spec_.charge_alpha * two_pi * area(b2, b3) / vol_k);
    const int n2_max = int(spec_.charge_alpha * two_pi * area(b3, b1) / vol_k);
    const int n3_max = int(spec_.charge_alpha * two_pi * area(b1, b2) / vol_k);
    const float ksq_max = two_pi * two_pi * spec_.charge_alpha * spec_.charge_alpha;
    for (int n1 = 0; n1 <= n1_max; ++n1) {
      for (int n2 = -n2_max; n2 <= n2_max; ++n2) {
        for (int n3 = -n3_max; n3 <= n3_max; ++n3) {
          if (n1 == 0 && (n2 < 0 || (n2 == 0 && n3 <= 0))) continue;
          const float kx = n1 * b1[0] + n2 * b2[0] + n3 * b3[0];
          const float ky = n1 * b1[1] + n2 * b2[1] + n3 * b3[1];
          const float kz = n1 * b1[2] + n2 * b2[2] + n3 * b3[2];
          const float ksq = kx * kx + ky * ky + kz * kz;
          if (ksq < ksq_max) {
            h_kx.push_back(kx); h_ky.push_back(ky); h_kz.push_back(kz);
            h_G.push_back(2.0f * std::abs(two_pi_over_det) / ksq * std::exp(-ksq * spec_.charge_alpha_factor));
          }
        }
      }
    }
  }
  k_offsets[dataset.Nc] = int(h_kx.size());
  cache.total_kpoints = int(h_kx.size());
  cache.kpoint_offset.copy_from_host(k_offsets.data());
  const size_t kcap = std::max(size_t(1), h_kx.size());
  cache.kx.resize(kcap); cache.ky.resize(kcap); cache.kz.resize(kcap); cache.G.resize(kcap);
  if (!h_kx.empty()) {
    cache.kx.copy_from_host(h_kx.data()); cache.ky.copy_from_host(h_ky.data());
    cache.kz.copy_from_host(h_kz.data()); cache.G.copy_from_host(h_G.data());
  }

  if (cache.has_greens) {
    cache.green_struct_ids.resize(g_ids.size());
    cache.green_struct_ids.copy_from_host(g_ids.data());
    cache.green_phi_offsets.resize(phi_off.size());
    cache.green_phi_offsets.copy_from_host(phi_off.data());
    cache.green_psi_offsets.resize(psi_off.size());
    cache.green_psi_offsets.copy_from_host(psi_off.data());
    if (build_vir) {
      cache.green_vir_offsets.resize(vir_off.size());
      cache.green_vir_offsets.copy_from_host(vir_off.data());
      cache.green_Vir.resize(std::max(size_t(1), total_vir));
    }
    cache.green_Phi.resize(std::max(size_t(1), total_phi));
    cache.green_Psi.resize(std::max(size_t(1), total_psi));

    build_greens_long_range_kernel<<<cache.num_green_structs, 256>>>(
      cache.num_green_structs, cache.green_struct_ids.data(),
      dataset.Na.data(), dataset.Na_sum.data(), dataset.pbc.data(),
      dataset.r.data(), dataset.r.data() + dataset.N, dataset.r.data() + 2 * dataset.N,
      cache.kpoint_offset.data(), cache.kx.data(), cache.ky.data(), cache.kz.data(), cache.G.data(),
      spec_.charge_alpha, spec_.charge_alpha_factor, spec_.two_alpha_over_sqrt_pi, spec_.charge_mode,
      cache.green_phi_offsets.data(), cache.green_psi_offsets.data(),
      build_vir ? cache.green_vir_offsets.data() : nullptr,
      cache.green_Phi.data(), cache.green_Psi.data(),
      build_vir ? cache.green_Vir.data() : nullptr, build_vir);
    GPU_CHECK_KERNEL

    if (spec_.charge_mode == 1 && dataset.total_NN_radial > 0) {
      add_greens_real_space_edges_kernel<<<cache.num_green_structs, 128>>>(
        cache.num_green_structs, cache.green_struct_ids.data(),
        dataset.Na.data(), dataset.Na_sum.data(),
        dataset.NN_radial_sum.data(), dataset.NN_radial.data(), cache.neighbor->NL_radial.data(),
        cache.neighbor->x12_radial.data(), cache.neighbor->y12_radial.data(), cache.neighbor->z12_radial.data(),
        spec_.charge_alpha, spec_.two_alpha_over_sqrt_pi,
        cache.green_phi_offsets.data(), cache.green_psi_offsets.data(),
        build_vir ? cache.green_vir_offsets.data() : nullptr,
        cache.green_Phi.data(), cache.green_Psi.data(),
        build_vir ? cache.green_Vir.data() : nullptr, build_vir);
      GPU_CHECK_KERNEL
    }
  }

  if (!cache.all_greens) {
    cache.fallback_struct_ids.resize(fb_ids.size());
    cache.fallback_struct_ids.copy_from_host(fb_ids.data());
    if (S_real_.size() < kcap * batch_width_) {
      S_real_.resize(kcap * batch_width_);
      S_imag_.resize(kcap * batch_width_);
    }
    if (spec_.charge_mode == 1 && dataset.total_NN_radial > 0) {
      cache.real_erfc_r.resize(dataset.total_NN_radial);
      cache.real_f2_coeff.resize(dataset.total_NN_radial);
      prepare_real_coeff_fast_kernel<<<(dataset.total_NN_radial + 127) / 128, 128>>>(
        dataset.total_NN_radial, spec_.charge_alpha, spec_.two_alpha_over_sqrt_pi,
        cache.neighbor->x12_radial.data(), cache.neighbor->y12_radial.data(), cache.neighbor->z12_radial.data(),
        cache.real_erfc_r.data(), cache.real_f2_coeff.data());
      GPU_CHECK_KERNEL
      cache.has_real_coeff = true;
    }
  } else {
    // Free k-points if all structures are in Green's cache!
    free_vec(cache.kpoint_offset); free_vec(cache.kx); free_vec(cache.ky); free_vec(cache.kz); free_vec(cache.G);
  }
}

NEP_Fast_Engine::BatchCache* NEP_Fast_Engine::get_or_build_cache(Dataset& dataset, const float*)
{
  for (auto& c : caches_) {
    if (c->dataset == &dataset) {
      c->last_used_step = ++cache_access_counter_;
      return c.get();
    }
  }
  QnepProfileScope scope("cache_build");
  std::unique_ptr<BatchCache> cache(new BatchCache);
  cache->last_used_step = ++cache_access_counter_;
  cache->dataset = &dataset;
  cache->N = dataset.N;
  cache->Nc = dataset.Nc;
  cache->total_NN_radial = dataset.total_NN_radial;
  cache->total_NN_angular = dataset.total_NN_angular;

  // Build type-grouped permutation on CPU
  std::vector<int> h_type(dataset.N);
  dataset.type.copy_to_host(h_type.data());
  std::vector<int> counts(spec_.num_types, 0);
  for (int i = 0; i < dataset.N; ++i) ++counts[h_type[i]];
  cache->type_offsets_cpu.assign(spec_.num_types + 1, 0);
  for (int t = 0; t < spec_.num_types; ++t) cache->type_offsets_cpu[t + 1] = cache->type_offsets_cpu[t] + counts[t];
  std::vector<int> cursor = cache->type_offsets_cpu;
  std::vector<int> h_order(dataset.N), h_inv(dataset.N);
  for (int i = 0; i < dataset.N; ++i) {
    const int g = cursor[h_type[i]]++;
    h_order[g] = i;
    h_inv[i] = g;
  }
  cache->type_offsets_gpu.resize(spec_.num_types + 1);
  cache->type_offsets_gpu.copy_from_host(cache->type_offsets_cpu.data());
  cache->type_order.resize(dataset.N);
  cache->type_order.copy_from_host(h_order.data());
  cache->inv_type_order.resize(dataset.N);
  cache->inv_type_order.copy_from_host(h_inv.data());

  // Essential neighbor & descriptor dimensions
  const FastKernelSpec kspec = to_kernel_spec(spec_);
  const size_t K_R = size_t(spec_.basis_size_radial + 1);
  const size_t K_A = size_t(spec_.basis_size_angular + 1);
  const size_t A = size_t((spec_.L_max + 1) * (spec_.L_max + 1) - 1);
  const size_t rad_width = size_t(spec_.num_types) * K_R;
  const size_t ang_width = size_t(spec_.num_types) * K_A;

  // Build neighbor list
  NEP_Parameters dummy_para;
  dummy_para.rc_radial.assign(spec_.rc_radial, spec_.rc_radial + spec_.num_types);
  dummy_para.rc_angular.assign(spec_.rc_angular, spec_.rc_angular + spec_.num_types);
  cache->neighbor.reset(new NEP_Neighbor);
  if (!cache->neighbor->try_allocate(dummy_para, dataset)) return nullptr;
  cache->neighbor->prepare(dummy_para, dataset, 0);

  // Check if any structure has virial
  cache->need_virial = false;
  if (spec_.lambda_v != 0.0 && dataset.Nc > 0) {
    std::vector<unsigned char> h_has_vir(dataset.Nc, 0);
    dataset.has_virial_gpu.copy_to_host(h_has_vir.data());
    for (unsigned char v : h_has_vir) {
      if (v != 0) {
        cache->need_virial = true;
        break;
      }
    }
  }

  // Symmetry checks for radial & angular
  {
    GPU_Vector<int> sym_struct(dataset.Nc);
    if (dataset.total_NN_radial > 0) {
      cache->radial_symmetric_atom.resize(dataset.N);
      init_symmetry_flags<<<(dataset.Nc + 127) / 128, 128>>>(dataset.Nc, sym_struct.data());
      check_reverse_edges_kernel<<<(dataset.N + 127) / 128, 128>>>(
        dataset.N, dataset.Nc, dataset.Na_sum.data(), dataset.NN_radial_sum.data(), dataset.NN_radial.data(),
        cache->neighbor->NL_radial.data(), cache->neighbor->x12_radial.data(),
        cache->neighbor->y12_radial.data(), cache->neighbor->z12_radial.data(), sym_struct.data(), nullptr);
      expand_symmetry_to_atoms<<<(dataset.N + 127) / 128, 128>>>(
        dataset.N, dataset.Nc, dataset.Na_sum.data(), sym_struct.data(), cache->radial_symmetric_atom.data());
    }
    if (dataset.total_NN_angular > 0) {
      cache->angular_symmetric_atom.resize(dataset.N);
      cache->angular_reverse_edge.resize(dataset.total_NN_angular);
      init_symmetry_flags<<<(dataset.Nc + 127) / 128, 128>>>(dataset.Nc, sym_struct.data());
      check_reverse_edges_kernel<<<(dataset.N + 127) / 128, 128>>>(
        dataset.N, dataset.Nc, dataset.Na_sum.data(), dataset.NN_angular_sum.data(), dataset.NN_angular.data(),
        cache->neighbor->NL_angular.data(), cache->neighbor->x12_angular.data(),
        cache->neighbor->y12_angular.data(), cache->neighbor->z12_angular.data(),
        sym_struct.data(), cache->angular_reverse_edge.data());
      expand_symmetry_to_atoms<<<(dataset.N + 127) / 128, 128>>>(
        dataset.N, dataset.Nc, dataset.Na_sum.data(), sym_struct.data(), cache->angular_symmetric_atom.data());
    }
    GPU_CHECK_KERNEL
  }

  // Allocate & build radial cache
  cache->M_rad.resize(spec_.num_types);
  cache->M_ang.resize(spec_.num_types);
  std::vector<float*> h_m_rad_ptrs(spec_.num_types, nullptr), h_m_ang_ptrs(spec_.num_types, nullptr);
  for (int t = 0; t < spec_.num_types; ++t) {
    const size_t nt = size_t(counts[t]);
    if (nt == 0) continue;
    if (!cache->M_rad[t].try_allocate(nt * rad_width) ||
        !cache->M_ang[t].try_allocate(nt * A * ang_width)) return nullptr;
    h_m_rad_ptrs[t] = cache->M_rad[t].data();
    h_m_ang_ptrs[t] = cache->M_ang[t].data();
  }
  if (!cache->R_own.try_allocate(size_t(dataset.N) * rad_width * 3) ||
      !cache->V_rad.try_allocate(size_t(dataset.N) * rad_width * 6) ||
      !cache->radial_fnp_over_d.try_allocate(std::max(size_t(1), size_t(dataset.total_NN_radial)) * K_R)) {
    return nullptr;
  }

  const size_t ang_edge_floats = std::max(size_t(1), size_t(dataset.total_NN_angular)) * (2 * K_A + 1);
  if (cache_fits(ang_edge_floats * sizeof(float), 64ULL * 1024ULL * 1024ULL, 0) &&
      cache->angular_edges.try_allocate(ang_edge_floats)) {
    cache->has_angular_edges = true;
  }

  GPU_Vector<float*> d_m_rad_ptrs(spec_.num_types), d_m_ang_ptrs(spec_.num_types);
  d_m_rad_ptrs.copy_from_host(h_m_rad_ptrs.data());
  d_m_ang_ptrs.copy_from_host(h_m_ang_ptrs.data());

  build_radial_cache_kernel<<<dim3((dataset.N + 127) / 128, spec_.num_types), 128>>>(
    dataset.N, dataset.total_NN_radial, kspec,
    cache->type_order.data(), cache->inv_type_order.data(), cache->type_offsets_gpu.data(),
    dataset.NN_radial_sum.data(), dataset.NN_radial.data(), cache->neighbor->NL_radial.data(),
    dataset.type.data(), cache->neighbor->x12_radial.data(), cache->neighbor->y12_radial.data(),
    cache->neighbor->z12_radial.data(), d_m_rad_ptrs.data(),
    cache->R_own.data(), cache->V_rad.data(), cache->radial_fnp_over_d.data());
  GPU_CHECK_KERNEL

  build_angular_moments_kernel<<<(dataset.N + 127) / 128, 128>>>(
    dataset.N, kspec,
    cache->type_order.data(), cache->type_offsets_gpu.data(),
    dataset.NN_angular_sum.data(), dataset.NN_angular.data(), cache->neighbor->NL_angular.data(),
    dataset.type.data(), cache->neighbor->x12_angular.data(), cache->neighbor->y12_angular.data(),
    cache->neighbor->z12_angular.data(), d_m_ang_ptrs.data(),
    cache->has_angular_edges ? cache->angular_edges.data() : nullptr, cache->has_angular_edges);
  GPU_CHECK_KERNEL

  if (dataset.total_NN_angular > 0) {
    const size_t geom_floats = size_t(dataset.total_NN_angular) * 4 * A;
    if (cache_fits(geom_floats * sizeof(float), 64ULL * 1024ULL * 1024ULL, 0) &&
        cache->angular_edge_geom.try_allocate(geom_floats)) {
      const float* ecache = cache->has_angular_edges ? cache->angular_edges.data() : nullptr;
      const int egrid = (dataset.total_NN_angular + 127) / 128;
      if (spec_.L_max == 1) build_angular_edge_geom_kernel<1><<<egrid, 128>>>(dataset.total_NN_angular, int(K_A), cache->neighbor->x12_angular.data(), cache->neighbor->y12_angular.data(), cache->neighbor->z12_angular.data(), ecache, cache->angular_edge_geom.data());
      else if (spec_.L_max == 2) build_angular_edge_geom_kernel<2><<<egrid, 128>>>(dataset.total_NN_angular, int(K_A), cache->neighbor->x12_angular.data(), cache->neighbor->y12_angular.data(), cache->neighbor->z12_angular.data(), ecache, cache->angular_edge_geom.data());
      else if (spec_.L_max == 3) build_angular_edge_geom_kernel<3><<<egrid, 128>>>(dataset.total_NN_angular, int(K_A), cache->neighbor->x12_angular.data(), cache->neighbor->y12_angular.data(), cache->neighbor->z12_angular.data(), ecache, cache->angular_edge_geom.data());
      else build_angular_edge_geom_kernel<4><<<egrid, 128>>>(dataset.total_NN_angular, int(K_A), cache->neighbor->x12_angular.data(), cache->neighbor->y12_angular.data(), cache->neighbor->z12_angular.data(), ecache, cache->angular_edge_geom.data());
      GPU_CHECK_KERNEL
      cache->has_angular_geom = true;
    }
  }

  // ZBL cache
  if (spec_.zbl_enabled) {
    NEP_ZBL zbl;
    zbl.enabled = true;
    zbl.flexible = spec_.zbl_flexible;
    zbl.use_typewise_cutoff_zbl = spec_.zbl_typewise;
    zbl.typewise_cutoff_zbl_factor = spec_.zbl_typewise_factor;
    zbl.rc_inner = spec_.zbl_rc_inner;
    zbl.rc_outer = spec_.zbl_rc_outer;
    zbl.num_types = spec_.num_types;
    for (int i = 0; i < 550; ++i) zbl.para[i] = spec_.zbl_para[i];
    for (int i = 0; i < spec_.num_types; ++i) zbl.atomic_numbers[i] = spec_.atomic_numbers[i];
    cache->zbl_energy.resize(dataset.N);
    cache->zbl_force.resize(dataset.N * 3);
    cache->zbl_virial.resize(dataset.N * 6);
    CHECK(gpuMemset(cache->zbl_energy.data(), 0, dataset.N * sizeof(double)));
    CHECK(gpuMemset(cache->zbl_force.data(), 0, dataset.N * 3 * sizeof(float)));
    CHECK(gpuMemset(cache->zbl_virial.data(), 0, dataset.N * 6 * sizeof(float)));
    calculate_nep_zbl(zbl, dataset, *cache->neighbor,
      cache->zbl_force.data(), cache->zbl_virial.data(), cache->zbl_energy.data());
    cache->has_zbl = true;
  }

  // qNEP electrostatics Green's cache
  if (spec_.is_charge) {
    build_greens_cache(*cache, dataset);
  }

  BatchCache* ptr = cache.get();
  caches_.push_back(std::move(cache));
  return ptr;
}

bool NEP_Fast_Engine::build_frozen_c_cache(
  BatchCache& cache,
  Dataset& dataset,
  const float* temperature_gpu,
  const float* q_scaler_gpu,
  const float* gpu_population,
  bool need_vir)
{
  if (dataset.total_NN_angular > 0 && !cache.has_angular_geom) return false;
  QnepProfileScope prof("frozen_c_cache");

  const int N = dataset.N;
  const int T = spec_.num_types;
  const int N_R = spec_.n_max_radial + 1;
  const int K_R = spec_.basis_size_radial + 1;
  const int N_A = spec_.n_max_angular + 1;
  const int K_A = spec_.basis_size_angular + 1;
  const int A = (spec_.L_max + 1) * (spec_.L_max + 1) - 1;
  const int dim_ang = spec_.num_L * N_A;
  const int dim_nt = N_R + dim_ang;
  const size_t N_pad = size_t(N) + 32 * size_t(T);

  const size_t q_floats = N_pad * size_t(spec_.dim);
  const size_t j_own_floats = size_t(N) * dim_nt * 3;
  const size_t j_vir_floats = need_vir ? (size_t(N) * dim_nt * 6) : 0;
  const size_t j_rad_floats = std::max(size_t(1), size_t(dataset.total_NN_radial)) * N_R;
  const size_t j_ang_floats = std::max(size_t(1), size_t(dataset.total_NN_angular)) * dim_ang * 3;

  const size_t need_bytes =
    (Q_frozen_cm_.size() < q_floats ? q_floats * sizeof(float) : 0) +
    (J_own_.size() < j_own_floats ? j_own_floats * sizeof(float) : 0) +
    (need_vir && J_vir_.size() < j_vir_floats ? j_vir_floats * sizeof(float) : 0) +
    (J_edge_rad_.size() < j_rad_floats ? j_rad_floats * sizeof(float) : 0) +
    (use_frozen_fp16_
      ? (J_edge_ang_h_.size() < j_ang_floats ? j_ang_floats * sizeof(__half) : 0)
      : (J_edge_ang_.size() < j_ang_floats ? j_ang_floats * sizeof(float) : 0));
  if (need_bytes > 0 && !cache_fits(need_bytes, 64ULL * 1024ULL * 1024ULL, 0)) {
    return false;
  }
  if (!Q_frozen_cm_.try_allocate(q_floats) ||
      !J_own_.try_allocate(j_own_floats) ||
      (need_vir && !J_vir_.try_allocate(j_vir_floats)) ||
      !J_edge_rad_.try_allocate(j_rad_floats) ||
      (use_frozen_fp16_ ? !J_edge_ang_h_.try_allocate(j_ang_floats) : !J_edge_ang_.try_allocate(j_ang_floats))) {
    return false;
  }

  const FastKernelSpec kspec = to_kernel_spec(spec_);
  const float one = 1.0f, zero = 0.0f;
  cublasSetStream(cublas_, 0);

  // Pack candidate 0's c parameters with B = 1
  pack_candidates_kernel<<<(spec_.number_of_variables + 255) / 256, 256>>>(
    1, kspec, gpu_population,
    C_rad_packed_.data(), C_ang_packed_.data(),
    C_rad_cm_.data(), C_ang_cm_.data(),
    ann_W0_.data(), ann_b0_.data(), ann_W1_.data(), ann_b1_.data(),
    spec_.num_hidden_layers == 2 ? ann_W2_.data() : nullptr,
    spec_.num_hidden_layers == 2 ? ann_b2_.data() : nullptr);
  GPU_CHECK_KERNEL

  // Compute B = 1 radial and angular descriptor sums into Q_rad_ / S_ang_
  const size_t c_rad_t_stride = size_t(T * K_R) * size_t(N_R);
  const size_t c_ang_t_stride = size_t(T * K_A) * size_t(N_A);
  for (int t = 0; t < T; ++t) {
    const int nt = cache.type_offsets_cpu[t + 1] - cache.type_offsets_cpu[t];
    if (nt == 0) continue;
    const int g0 = cache.type_offsets_cpu[t];
    cublasSgemm(cublas_, CUBLAS_OP_N, CUBLAS_OP_N,
      N_R, nt, T * K_R, &one,
      C_rad_packed_.data() + size_t(t) * c_rad_t_stride, N_R,
      cache.M_rad[t].data(), T * K_R, &zero,
      Q_rad_.data() + size_t(g0) * N_R, N_R);
    cublasSgemm(cublas_, CUBLAS_OP_N, CUBLAS_OP_N,
      N_A, nt * A, T * K_A, &one,
      C_ang_packed_.data() + size_t(t) * c_ang_t_stride, N_A,
      cache.M_ang[t].data(), T * K_A, &zero,
      S_ang_.data() + size_t(g0) * A * N_A, N_A);
  }

  const int ngrid = (N + 127) / 128;
  if (spec_.L_max == 1) build_frozen_Q_cm_kernel<1><<<ngrid, 128>>>(N, kspec, cache.type_order.data(), dataset.type.data(), cache.type_offsets_gpu.data(), Q_rad_.data(), S_ang_.data(), q_scaler_gpu, temperature_gpu, Q_frozen_cm_.data());
  else if (spec_.L_max == 2) build_frozen_Q_cm_kernel<2><<<ngrid, 128>>>(N, kspec, cache.type_order.data(), dataset.type.data(), cache.type_offsets_gpu.data(), Q_rad_.data(), S_ang_.data(), q_scaler_gpu, temperature_gpu, Q_frozen_cm_.data());
  else if (spec_.L_max == 3) build_frozen_Q_cm_kernel<3><<<ngrid, 128>>>(N, kspec, cache.type_order.data(), dataset.type.data(), cache.type_offsets_gpu.data(), Q_rad_.data(), S_ang_.data(), q_scaler_gpu, temperature_gpu, Q_frozen_cm_.data());
  else build_frozen_Q_cm_kernel<4><<<ngrid, 128>>>(N, kspec, cache.type_order.data(), dataset.type.data(), cache.type_offsets_gpu.data(), Q_rad_.data(), S_ang_.data(), q_scaler_gpu, temperature_gpu, Q_frozen_cm_.data());
  GPU_CHECK_KERNEL

  build_frozen_radial_jacobian_kernel<<<ngrid, 128>>>(
    N, dim_nt, kspec, need_vir,
    dataset.NN_radial_sum.data(), dataset.NN_radial.data(), cache.neighbor->NL_radial.data(),
    dataset.type.data(), cache.radial_symmetric_atom.data(),
    C_rad_cm_.data(), cache.R_own.data(), cache.V_rad.data(), cache.radial_fnp_over_d.data(),
    J_own_.data(), need_vir ? J_vir_.data() : nullptr, J_edge_rad_.data());
  GPU_CHECK_KERNEL

  if (dataset.total_NN_angular > 0) {
    const float* ecache = cache.has_angular_edges ? cache.angular_edges.data() : nullptr;
#define FROZEN_ANG_JAC_T(L, JTYPE, JPTR) build_frozen_angular_jacobian_kernel<L, JTYPE><<<dim3(ngrid, dim_ang), 128>>>( \
      N, dim_nt, dim_ang, kspec, need_vir, \
      cache.inv_type_order.data(), dataset.NN_angular_sum.data(), dataset.NN_angular.data(), \
      cache.neighbor->NL_angular.data(), dataset.type.data(), \
      cache.neighbor->x12_angular.data(), cache.neighbor->y12_angular.data(), cache.neighbor->z12_angular.data(), \
      ecache, cache.angular_edge_geom.data(), C_ang_cm_.data(), S_ang_.data(), \
      J_own_.data(), need_vir ? J_vir_.data() : nullptr, JPTR)
    if (use_frozen_fp16_) {
      if (spec_.L_max == 1) FROZEN_ANG_JAC_T(1, __half, J_edge_ang_h_.data());
      else if (spec_.L_max == 2) FROZEN_ANG_JAC_T(2, __half, J_edge_ang_h_.data());
      else if (spec_.L_max == 3) FROZEN_ANG_JAC_T(3, __half, J_edge_ang_h_.data());
      else FROZEN_ANG_JAC_T(4, __half, J_edge_ang_h_.data());
    } else {
      if (spec_.L_max == 1) FROZEN_ANG_JAC_T(1, float, J_edge_ang_.data());
      else if (spec_.L_max == 2) FROZEN_ANG_JAC_T(2, float, J_edge_ang_.data());
      else if (spec_.L_max == 3) FROZEN_ANG_JAC_T(3, float, J_edge_ang_.data());
      else FROZEN_ANG_JAC_T(4, float, J_edge_ang_.data());
    }
#undef FROZEN_ANG_JAC_T
    GPU_CHECK_KERNEL
  }

  frozen_c_dataset_ = &dataset;
  frozen_c_cache_valid_ = true;
  frozen_c_cache_has_vir_ = need_vir;
  frozen_c_cache_version_ = frozen_c_version_;
  return true;
}
#endif

void NEP_Fast_Engine::evaluate_batch(
  Dataset& dataset,
  NEP_Charge_Dataset* charge_dataset,
  EnergyDifference* energy_difference,
  const float* temperature_gpu,
  const float* q_scaler_gpu,
  const float* gpu_population,
  double* gpu_energy_shift,
  bool capture_first_candidate)
{
#if defined(USE_HIP) || defined(USE_CJ)
  (void)dataset; (void)charge_dataset; (void)energy_difference; (void)temperature_gpu;
  (void)q_scaler_gpu; (void)gpu_population;
  (void)gpu_energy_shift; (void)capture_first_candidate;
#else
  CHECK(gpuSetDevice(0));
  BatchCache* cache = get_or_build_cache(dataset, q_scaler_gpu);
  if (!cache) return;

  const FastKernelSpec kspec = to_kernel_spec(spec_);
  const int N = dataset.N;
  const int Nc = dataset.Nc;
  const int N_R = spec_.n_max_radial + 1;
  const int K_R = spec_.basis_size_radial + 1;
  const int N_A = spec_.n_max_angular + 1;
  const int K_A = spec_.basis_size_angular + 1;
  const int A = (spec_.L_max + 1) * (spec_.L_max + 1) - 1;
  const float one = 1.0f, zero = 0.0f;

  // Pre-fetch ediff device cache before graph capture
  int ediff_groups = 0;
  const int* ediff_offsets = nullptr;
  const int* ediff_indices = nullptr;
  const double* ediff_coefficients = nullptr;
  const double* ediff_references = nullptr;
  const double* ediff_weights = nullptr;
  bool has_ediff_cache = false;
  if (spec_.has_ediff && energy_difference && spec_.lambda_d != 0.0) {
    has_ediff_cache = energy_difference->get_device_cache(
      dataset, ediff_groups, ediff_offsets, ediff_indices,
      ediff_coefficients, ediff_references, ediff_weights) && ediff_groups > 0;
  }

  const bool need_vir = cache->need_virial || capture_first_candidate;
  if (frozen_c_active_) {
    const bool cache_ok = frozen_c_cache_valid_ &&
      frozen_c_dataset_ == &dataset &&
      frozen_c_cache_version_ == frozen_c_version_ &&
      (!need_vir || frozen_c_cache_has_vir_);
    if (!cache_ok) {
      build_frozen_c_cache(*cache, dataset, temperature_gpu, q_scaler_gpu, gpu_population, need_vir);
    }
  }
  const bool use_frozen = frozen_c_active_ && frozen_c_cache_valid_ &&
    frozen_c_dataset_ == &dataset &&
    frozen_c_cache_version_ == frozen_c_version_ &&
    (!need_vir || frozen_c_cache_has_vir_);

  // Pre-allocate f_edge_ before graph capture
  const int max_B = std::min(batch_width_, spec_.population_size);
  if (dataset.total_NN_angular > 0) {
    const size_t max_f_edge_elems = size_t(dataset.total_NN_angular) * 3 * max_B;
    if (f_edge_.size() < max_f_edge_elems &&
        cache_fits(max_f_edge_elems * sizeof(float), 32ULL * 1024ULL * 1024ULL, 0)) {
      f_edge_.try_allocate(max_f_edge_elems);
    }
  }
  const bool has_f_edge = (dataset.total_NN_angular == 0) ||
    (f_edge_.size() >= size_t(dataset.total_NN_angular) * 3 * max_B);

  const char* cg_env = std::getenv("GPUMD_NEP_CUDA_GRAPH");
  const bool cg_enabled = !(cg_env && std::strcmp(cg_env, "0") == 0);
  const bool use_graph = cg_enabled && !capture_first_candidate && !QnepProfile::instance().is_active();
  cudaStream_t active_stream = use_graph ? stream_ : 0;
  cublasSetStream(cublas_, active_stream);
  GraphKey key{
    &dataset, charge_dataset, energy_difference,
    temperature_gpu, q_scaler_gpu, gpu_population, gpu_energy_shift,
    batch_width_, has_f_edge};

  cudaGraph_t* g_ptr = use_frozen ? &cache->frozen_graph : &cache->graph;
  cudaGraphExec_t* gexec_ptr = use_frozen ? &cache->frozen_graph_exec : &cache->graph_exec;
  GraphKey* gkey_ptr = use_frozen ? &cache->frozen_graph_key : &cache->graph_key;
  bool* gvalid_ptr = use_frozen ? &cache->frozen_graph_valid : &cache->graph_valid;

  if (use_graph) {
    CHECK(cudaEventRecord(start_event_, 0));
    CHECK(cudaStreamWaitEvent(stream_, start_event_, 0));
    if (*gvalid_ptr && *gkey_ptr == key) {
      CHECK(cudaGraphLaunch(*gexec_ptr, stream_));
      CHECK(cudaEventRecord(done_event_, stream_));
      CHECK(cudaStreamWaitEvent(0, done_event_, 0));
      return;
    }
    if (*gexec_ptr) {
      cudaGraphExecDestroy(*gexec_ptr);
      *gexec_ptr = nullptr;
    }
    if (*g_ptr) {
      cudaGraphDestroy(*g_ptr);
      *g_ptr = nullptr;
    }
    *gvalid_ptr = false;
    CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
  }

  CHECK(cudaMemsetAsync(model_loss_.data(), 0, size_t(spec_.num_types + 1) * spec_.population_size * sizeof(double), active_stream));
  double* gpu_fitness_total = model_loss_.data();

  for (int p0 = 0; p0 < spec_.population_size; p0 += batch_width_) {
    const int B = std::min(batch_width_, spec_.population_size - p0);
    const float* pop_slice = gpu_population + size_t(p0) * spec_.number_of_variables;

    if (use_frozen) {
      // 1. Pack ANN parameters only
      {
        const int total = B * spec_.number_of_variables_ann;
        pack_ann_only_kernel<<<(total + 255) / 256, 256, 0, active_stream>>>(
          B, kspec, pop_slice,
          ann_W0_.data(), ann_b0_.data(), ann_W1_.data(), ann_b1_.data(),
          spec_.num_hidden_layers == 2 ? ann_W2_.data() : nullptr,
          spec_.num_hidden_layers == 2 ? ann_b2_.data() : nullptr);
        GPU_CHECK_KERNEL
      }

      // 2-3. Frozen-c Batched ANN (single cublasSgemm for layer 0 across all B candidates)
      {
        QnepProfileScope prof("ann");
        const int dim = spec_.dim;
        const int neu1 = spec_.num_neurons1;
        const int neu2 = spec_.num_neurons2;
        const int n_out = spec_.is_charge ? 2 : 1;
        const size_t N_pad = size_t(N) + 32 * size_t(spec_.num_types);
        size_t q1_off = 0, q_off = 0, z1_off = 0, z2_off = 0, x1_off = 0;
        for (int t = 0; t < spec_.num_types; ++t) {
          const int nt = cache->type_offsets_cpu[t + 1] - cache->type_offsets_cpu[t];
          if (nt == 0) continue;
          const int ld_nt = ((nt + 31) / 32) * 32;
          const int g0 = cache->type_offsets_cpu[t];
          const float* Q_frozen_t = Q_frozen_cm_.data() + q1_off;
          float* Q_t = Q_cm_.data() + q_off;
          float* Z1_t = Z1_cm_.data() + z1_off;
          const float* W0_t = ann_W0_.data() + size_t(t) * B * neu1 * dim;
          const float* b0_t = ann_b0_.data() + size_t(t) * B * neu1;

          // Z1_t [nt, neu1*B] = Q_frozen_t [nt, dim] * W0_t [dim, neu1*B]
          cublasSgemm(
            cublas_, CUBLAS_OP_N, CUBLAS_OP_N,
            nt, neu1 * B, dim,
            &one,
            Q_frozen_t, ld_nt,
            W0_t, dim,
            &zero,
            Z1_t, ld_nt);

          const dim3 tgrid((nt + 31) / 32, (B + 31) / 32, dim);
          const dim3 tblock(32, 8);
          const dim3 agrid((nt + 127) / 128, B);
          if (spec_.num_hidden_layers == 2) {
            float* Z2_t = Z2_cm_.data() + z2_off;
            float* X1_t = Z2_cm_.data() + N_pad * neu2 * B + x1_off;
            const float* W1_t = ann_W1_.data() + size_t(t) * B * neu2 * neu1;
            const float* b1_t = ann_b1_.data() + size_t(t) * B * neu2;
            const float* W2_t = ann_W2_.data() + size_t(t) * B * neu2;

            ann_act_tanh_bias_batched<<<agrid, 128, 0, active_stream>>>(nt, ld_nt, B, neu1, b0_t, Z1_t, X1_t);
            cublasSgemmStridedBatched(
              cublas_, CUBLAS_OP_N, CUBLAS_OP_N,
              nt, neu2, neu1,
              &one,
              X1_t, ld_nt, static_cast<long long>(ld_nt) * neu1,
              W1_t, neu1, static_cast<long long>(neu1) * neu2,
              &zero,
              Z2_t, ld_nt, static_cast<long long>(ld_nt) * neu2,
              B);
            ann_act_2layer_out_batched<<<agrid, 128, 0, active_stream>>>(
              g0, nt, ld_nt, B, neu2, cache->type_order.data(), b1_t, W2_t, ann_b2_.data(),
              Z2_t, energy_.data());
            cublasSgemmStridedBatched(
              cublas_, CUBLAS_OP_N, CUBLAS_OP_T,
              nt, neu1, neu2,
              &one,
              Z2_t, ld_nt, static_cast<long long>(ld_nt) * neu2,
              W1_t, neu1, static_cast<long long>(neu1) * neu2,
              &zero,
              Z1_t, ld_nt, static_cast<long long>(ld_nt) * neu1,
              B);
            ann_mul_tanh_deriv_batched<<<agrid, 128, 0, active_stream>>>(nt, ld_nt, B, neu1, X1_t, Z1_t);
          } else {
            float* dq_t = spec_.is_charge ? (Z2_cm_.data() + z1_off) : nullptr;
            const float* W1_t = ann_W1_.data() + size_t(t) * B * n_out * neu1;
            ann_act_one_layer_batched<<<agrid, 128, 0, active_stream>>>(
              g0, nt, ld_nt, B, neu1, spec_.is_charge, cache->type_order.data(),
              b0_t, W1_t, ann_b1_.data(), Z1_t, dq_t,
              energy_.data(), spec_.is_charge ? charge_raw_.data() : nullptr);
            if (spec_.is_charge) {
              float* q_cm_t = q_deriv_cm_.data() + q_off;
              cublasSgemmStridedBatched(
                cublas_, CUBLAS_OP_N, CUBLAS_OP_T,
                nt, dim, neu1,
                &one,
                dq_t, ld_nt, static_cast<long long>(ld_nt) * neu1,
                W0_t, dim, static_cast<long long>(dim) * neu1,
                &zero,
                q_cm_t, ld_nt, static_cast<long long>(ld_nt) * dim,
                B);
              transpose_Fp_from_cm_kernel<<<tgrid, tblock, 0, active_stream>>>(
                g0, nt, ld_nt, B, dim, q_scaler_gpu, q_cm_t, q_deriv_.data());
            }
          }

          cublasSgemmStridedBatched(
            cublas_, CUBLAS_OP_N, CUBLAS_OP_T,
            nt, dim, neu1,
            &one,
            Z1_t, ld_nt, static_cast<long long>(ld_nt) * neu1,
            W0_t, dim, static_cast<long long>(dim) * neu1,
            &zero,
            Q_t, ld_nt, static_cast<long long>(ld_nt) * dim,
            B);
          transpose_Fp_from_cm_kernel<<<tgrid, tblock, 0, active_stream>>>(
            g0, nt, ld_nt, B, dim, q_scaler_gpu, Q_t, Fp_.data());

          q1_off += size_t(ld_nt) * dim;
          q_off  += size_t(ld_nt) * dim * B;
          z1_off += size_t(ld_nt) * neu1 * B;
          z2_off += size_t(ld_nt) * neu2 * B;
          x1_off += size_t(ld_nt) * neu1 * B;
        }
        GPU_CHECK_KERNEL
      }
    } else {
    // 1. Pack parameters
    {
      const int total = B * spec_.number_of_variables;
      pack_candidates_kernel<<<(total + 255) / 256, 256, 0, active_stream>>>(
        B, kspec, pop_slice,
        C_rad_packed_.data(), C_ang_packed_.data(),
        C_rad_cm_.data(), C_ang_cm_.data(),
        ann_W0_.data(), ann_b0_.data(), ann_W1_.data(), ann_b1_.data(),
        spec_.num_hidden_layers == 2 ? ann_W2_.data() : nullptr,
        spec_.num_hidden_layers == 2 ? ann_b2_.data() : nullptr);
      GPU_CHECK_KERNEL
    }

    // 2. Descriptors via cuBLAS SGEMM per type
    {
      QnepProfileScope prof("desc_radial");
      const size_t c_rad_t_stride = size_t(spec_.num_types * K_R) * size_t(N_R * B);
      for (int t = 0; t < spec_.num_types; ++t) {
        const int nt = cache->type_offsets_cpu[t + 1] - cache->type_offsets_cpu[t];
        if (nt == 0) continue;
        const int g0 = cache->type_offsets_cpu[t];
        cublasSgemm(cublas_, CUBLAS_OP_N, CUBLAS_OP_N,
          N_R * B, nt, spec_.num_types * K_R,
          &one,
          C_rad_packed_.data() + size_t(t) * c_rad_t_stride, N_R * B,
          cache->M_rad[t].data(), spec_.num_types * K_R,
          &zero,
          Q_rad_.data() + size_t(g0) * N_R * B, N_R * B);
      }
    }
    {
      QnepProfileScope prof("desc_angular");
      const size_t c_ang_t_stride = size_t(spec_.num_types * K_A) * size_t(N_A * B);
      for (int t = 0; t < spec_.num_types; ++t) {
        const int nt = cache->type_offsets_cpu[t + 1] - cache->type_offsets_cpu[t];
        if (nt == 0) continue;
        const int g0 = cache->type_offsets_cpu[t];
        cublasSgemm(cublas_, CUBLAS_OP_N, CUBLAS_OP_N,
          N_A * B, nt * A, spec_.num_types * K_A,
          &one,
          C_ang_packed_.data() + size_t(t) * c_ang_t_stride, N_A * B,
          cache->M_ang[t].data(), spec_.num_types * K_A,
          &zero,
          S_ang_.data() + size_t(g0) * A * N_A * B, N_A * B);
      }
      const dim3 grid((N + 3) / 4, (B + 31) / 32);
      if (spec_.L_max == 1) descriptors_from_angular_sums_batched<1><<<grid, 128, 0, active_stream>>>(N, B, kspec, cache->type_order.data(), Q_rad_.data(), S_ang_.data(), q_scaler_gpu, temperature_gpu, Q_scaled_.data());
      else if (spec_.L_max == 2) descriptors_from_angular_sums_batched<2><<<grid, 128, 0, active_stream>>>(N, B, kspec, cache->type_order.data(), Q_rad_.data(), S_ang_.data(), q_scaler_gpu, temperature_gpu, Q_scaled_.data());
      else if (spec_.L_max == 3) descriptors_from_angular_sums_batched<3><<<grid, 128, 0, active_stream>>>(N, B, kspec, cache->type_order.data(), Q_rad_.data(), S_ang_.data(), q_scaler_gpu, temperature_gpu, Q_scaled_.data());
      else descriptors_from_angular_sums_batched<4><<<grid, 128, 0, active_stream>>>(N, B, kspec, cache->type_order.data(), Q_rad_.data(), S_ang_.data(), q_scaler_gpu, temperature_gpu, Q_scaled_.data());
      GPU_CHECK_KERNEL
    }

    // 3. cuBLAS Batched ANN (ld_nt aligned to 32 floats)
    {
      QnepProfileScope prof("ann");
      const int dim = spec_.dim;
      const int neu1 = spec_.num_neurons1;
      const int neu2 = spec_.num_neurons2;
      const int n_out = spec_.is_charge ? 2 : 1;
      const size_t N_pad = size_t(N) + 32 * size_t(spec_.num_types);
      size_t q_off = 0, z1_off = 0, z2_off = 0, x1_off = 0;
      for (int t = 0; t < spec_.num_types; ++t) {
        const int nt = cache->type_offsets_cpu[t + 1] - cache->type_offsets_cpu[t];
        if (nt == 0) continue;
        const int ld_nt = ((nt + 31) / 32) * 32;
        const int g0 = cache->type_offsets_cpu[t];
        float* Q_t = Q_cm_.data() + q_off;
        float* Z1_t = Z1_cm_.data() + z1_off;
        const float* W0_t = ann_W0_.data() + size_t(t) * B * neu1 * dim;
        const float* b0_t = ann_b0_.data() + size_t(t) * B * neu1;

        const dim3 tgrid((nt + 31) / 32, (B + 31) / 32, dim);
        const dim3 tblock(32, 8);
        transpose_Q_to_cm_kernel<<<tgrid, tblock, 0, active_stream>>>(
          g0, nt, ld_nt, B, dim, Q_scaled_.data(), Q_t);

        // Z1_t = Q_t [nt, dim] * W0_t [dim, neu1]
        cublasSgemmStridedBatched(
          cublas_, CUBLAS_OP_N, CUBLAS_OP_N,
          nt, neu1, dim,
          &one,
          Q_t, ld_nt, static_cast<long long>(ld_nt) * dim,
          W0_t, dim, static_cast<long long>(dim) * neu1,
          &zero,
          Z1_t, ld_nt, static_cast<long long>(ld_nt) * neu1,
          B);

        const dim3 agrid((nt + 127) / 128, B);
        if (spec_.num_hidden_layers == 2) {
          float* Z2_t = Z2_cm_.data() + z2_off;
          float* X1_t = Z2_cm_.data() + N_pad * neu2 * B + x1_off;
          const float* W1_t = ann_W1_.data() + size_t(t) * B * neu2 * neu1;
          const float* b1_t = ann_b1_.data() + size_t(t) * B * neu2;
          const float* W2_t = ann_W2_.data() + size_t(t) * B * neu2;

          ann_act_tanh_bias_batched<<<agrid, 128, 0, active_stream>>>(nt, ld_nt, B, neu1, b0_t, Z1_t, X1_t);
          cublasSgemmStridedBatched(
            cublas_, CUBLAS_OP_N, CUBLAS_OP_N,
            nt, neu2, neu1,
            &one,
            X1_t, ld_nt, static_cast<long long>(ld_nt) * neu1,
            W1_t, neu1, static_cast<long long>(neu1) * neu2,
            &zero,
            Z2_t, ld_nt, static_cast<long long>(ld_nt) * neu2,
            B);
          ann_act_2layer_out_batched<<<agrid, 128, 0, active_stream>>>(
            g0, nt, ld_nt, B, neu2, cache->type_order.data(), b1_t, W2_t, ann_b2_.data(),
            Z2_t, energy_.data());
          cublasSgemmStridedBatched(
            cublas_, CUBLAS_OP_N, CUBLAS_OP_T,
            nt, neu1, neu2,
            &one,
            Z2_t, ld_nt, static_cast<long long>(ld_nt) * neu2,
            W1_t, neu1, static_cast<long long>(neu1) * neu2,
            &zero,
            Z1_t, ld_nt, static_cast<long long>(ld_nt) * neu1,
            B);
          ann_mul_tanh_deriv_batched<<<agrid, 128, 0, active_stream>>>(nt, ld_nt, B, neu1, X1_t, Z1_t);
        } else {
          float* dq_t = spec_.is_charge ? (Z2_cm_.data() + z1_off) : nullptr;
          const float* W1_t = ann_W1_.data() + size_t(t) * B * n_out * neu1;
          ann_act_one_layer_batched<<<agrid, 128, 0, active_stream>>>(
            g0, nt, ld_nt, B, neu1, spec_.is_charge, cache->type_order.data(),
            b0_t, W1_t, ann_b1_.data(), Z1_t, dq_t,
            energy_.data(), spec_.is_charge ? charge_raw_.data() : nullptr);
          if (spec_.is_charge) {
            float* q_cm_t = q_deriv_cm_.data() + q_off;
            cublasSgemmStridedBatched(
              cublas_, CUBLAS_OP_N, CUBLAS_OP_T,
              nt, dim, neu1,
              &one,
              dq_t, ld_nt, static_cast<long long>(ld_nt) * neu1,
              W0_t, dim, static_cast<long long>(dim) * neu1,
              &zero,
              q_cm_t, ld_nt, static_cast<long long>(ld_nt) * dim,
              B);
            transpose_Fp_from_cm_kernel<<<tgrid, tblock, 0, active_stream>>>(
              g0, nt, ld_nt, B, dim, q_scaler_gpu, q_cm_t, q_deriv_.data());
          }
        }

        // Fp_t = dE_dZ1_t [nt, neu1] * W0_t^T [neu1, dim] (reuse Q_t)
        cublasSgemmStridedBatched(
          cublas_, CUBLAS_OP_N, CUBLAS_OP_T,
          nt, dim, neu1,
          &one,
          Z1_t, ld_nt, static_cast<long long>(ld_nt) * neu1,
          W0_t, dim, static_cast<long long>(dim) * neu1,
          &zero,
          Q_t, ld_nt, static_cast<long long>(ld_nt) * dim,
          B);
        transpose_Fp_from_cm_kernel<<<tgrid, tblock, 0, active_stream>>>(
          g0, nt, ld_nt, B, dim, q_scaler_gpu, Q_t, Fp_.data());

        q_off  += size_t(ld_nt) * dim * B;
        z1_off += size_t(ld_nt) * neu1 * B;
        z2_off += size_t(ld_nt) * neu2 * B;
        x1_off += size_t(ld_nt) * neu1 * B;
      }
      GPU_CHECK_KERNEL
    }
    } // end if (!use_frozen)

    // Zero forces & virials
    CHECK(cudaMemsetAsync(force_.data(), 0, size_t(N) * 3 * B * sizeof(float), active_stream));
    if (need_vir) {
      CHECK(cudaMemsetAsync(virial_.data(), 0, size_t(N) * 6 * B * sizeof(float), active_stream));
    }

    // 4. qNEP Electrostatics (Green's Tensors + Fallback)
    if (spec_.is_charge) {
      if (cache->has_greens) {
        QnepProfileScope prof("ewald_lr");
        const int max_na_green = std::min(dataset.max_Na, cache->green_max_na);
        const size_t sh_bytes = (size_t(max_na_green) * 32 + 4 * 32 * 2) * sizeof(float);
        const dim3 grid(cache->num_green_structs, (B + 31) / 32);
        apply_greens_electrostatics_batched<<<grid, 128, sh_bytes, active_stream>>>(
          cache->num_green_structs, B, cache->green_struct_ids.data(),
          dataset.Na.data(), dataset.Na_sum.data(), charge_dataset->charge_ref_gpu.data(),
          cache->green_phi_offsets.data(), cache->green_psi_offsets.data(),
          spec_.lambda_v != 0.0 ? cache->green_vir_offsets.data() : nullptr,
          cache->green_Phi.data(), cache->green_Psi.data(),
          spec_.lambda_v != 0.0 ? cache->green_Vir.data() : nullptr, spec_.lambda_v != 0.0,
          charge_raw_.data(), capture_first_candidate ? charge_shifted_.data() : nullptr,
          D_real_.data(), elec_energy_.data(), elec_virial_.data(), force_.data());
        GPU_CHECK_KERNEL
      }
      if (!cache->all_greens) {
        const dim3 grid(cache->num_fallback_structs, (B + 31) / 32);
        fallback_charge_shift_kernel<<<grid, 128, 0, active_stream>>>(
          cache->num_fallback_structs, B, cache->fallback_struct_ids.data(),
          dataset.Na.data(), dataset.Na_sum.data(), charge_dataset->charge_ref_gpu.data(),
          charge_raw_.data(), charge_shifted_.data());
        fallback_structure_factor_kernel<<<grid, 128, 0, active_stream>>>(
          cache->num_fallback_structs, B, cache->fallback_struct_ids.data(),
          dataset.Na.data(), dataset.Na_sum.data(), dataset.pbc.data(),
          charge_shifted_.data(), dataset.r.data(), dataset.r.data() + N, dataset.r.data() + 2 * N,
          cache->kpoint_offset.data(), cache->kx.data(), cache->ky.data(), cache->kz.data(),
          S_real_.data(), S_imag_.data());
        fallback_reciprocal_totals_kernel<<<grid, 32, 0, active_stream>>>(
          cache->num_fallback_structs, B, cache->fallback_struct_ids.data(),
          spec_.charge_alpha_factor, dataset.pbc.data(),
          cache->kpoint_offset.data(), cache->kx.data(), cache->ky.data(), cache->kz.data(), cache->G.data(),
          S_real_.data(), S_imag_.data(), elec_energy_.data(), elec_virial_.data());
        fallback_long_range_atoms_kernel<<<grid, 128, 0, active_stream>>>(
          cache->num_fallback_structs, B, cache->fallback_struct_ids.data(),
          spec_.charge_alpha, spec_.two_alpha_over_sqrt_pi,
          dataset.Na.data(), dataset.Na_sum.data(), dataset.pbc.data(),
          dataset.r.data(), dataset.r.data() + N, dataset.r.data() + 2 * N,
          cache->kpoint_offset.data(), cache->kx.data(), cache->ky.data(), cache->kz.data(), cache->G.data(),
          S_real_.data(), S_imag_.data(), charge_shifted_.data(),
          D_real_.data(), force_.data(), elec_energy_.data(), elec_virial_.data());
        fallback_real_space_and_dmean_kernel<<<grid, 128, 0, active_stream>>>(
          cache->num_fallback_structs, B, cache->fallback_struct_ids.data(),
          spec_.charge_mode, spec_.two_alpha_over_sqrt_pi,
          dataset.Na.data(), dataset.Na_sum.data(),
          dataset.NN_radial_sum.data(), dataset.NN_radial.data(), cache->neighbor->NL_radial.data(),
          cache->neighbor->x12_radial.data(), cache->neighbor->y12_radial.data(), cache->neighbor->z12_radial.data(),
          cache->has_real_coeff ? cache->real_erfc_r.data() : nullptr,
          cache->has_real_coeff ? cache->real_f2_coeff.data() : nullptr,
          charge_shifted_.data(), D_real_.data(), force_.data(), elec_energy_.data(), elec_virial_.data());
        GPU_CHECK_KERNEL
      }
    }

    if (use_frozen) {
      const dim3 grid((N + 3) / 4, (B + 31) / 32);
      const int dim_ang = spec_.num_L * N_A;
      const int dim_nt = N_R + dim_ang;
      if (spec_.is_charge) {
        combine_fp_qderiv_kernel<<<grid, 128, 0, active_stream>>>(
          N, B, spec_.dim, dim_nt, cache->type_order.data(), D_real_.data(), q_deriv_.data(), Fp_.data());
      }
      {
        QnepProfileScope prof("force_frozen_c");
        float* f_edge_ptr = has_f_edge ? f_edge_.data() : nullptr;
#define FROZEN_FORCE_LAUNCH(NV, JTYPE, JPTR) \
        frozen_c_force_kernel<NV, JTYPE><<<grid, 128, 0, active_stream>>>( \
          N, B, dim_nt, N_R, dim_ang, kspec, cache->inv_type_order.data(), \
          dataset.NN_radial_sum.data(), dataset.NN_radial.data(), cache->neighbor->NL_radial.data(), cache->radial_symmetric_atom.data(), \
          cache->neighbor->x12_radial.data(), cache->neighbor->y12_radial.data(), cache->neighbor->z12_radial.data(), \
          dataset.NN_angular_sum.data(), dataset.NN_angular.data(), cache->neighbor->NL_angular.data(), cache->angular_symmetric_atom.data(), \
          Fp_.data(), J_own_.data(), NV ? J_vir_.data() : nullptr, J_edge_rad_.data(), JPTR, \
          f_edge_ptr, force_.data(), virial_.data())
        if (use_frozen_fp16_) {
          if (need_vir) FROZEN_FORCE_LAUNCH(true, __half, J_edge_ang_h_.data());
          else FROZEN_FORCE_LAUNCH(false, __half, J_edge_ang_h_.data());
        } else {
          if (need_vir) FROZEN_FORCE_LAUNCH(true, float, J_edge_ang_.data());
          else FROZEN_FORCE_LAUNCH(false, float, J_edge_ang_.data());
        }
#undef FROZEN_FORCE_LAUNCH
        GPU_CHECK_KERNEL
        if (dataset.total_NN_angular > 0 && f_edge_ptr) {
          gather_angular_reaction_kernel<<<grid, 128, 0, active_stream>>>(
            N, B, dataset.NN_angular_sum.data(), dataset.NN_angular.data(),
            cache->angular_symmetric_atom.data(), cache->angular_reverse_edge.data(),
            f_edge_ptr, force_.data());
          GPU_CHECK_KERNEL
        }
      }
    } else {
    // 5. Radial Forces & Virials
    {
      QnepProfileScope prof("force_radial");
      const dim3 grid((N + 3) / 4, (B + 31) / 32);
      if (need_vir) {
        prepare_radial_W_and_own_batched<true><<<grid, 128, 0, active_stream>>>(
          N, B, kspec, cache->type_order.data(), dataset.type.data(),
          Fp_.data(), spec_.is_charge ? q_deriv_.data() : nullptr,
          spec_.is_charge ? D_real_.data() : nullptr,
          C_rad_cm_.data(), cache->R_own.data(), cache->V_rad.data(),
          W_rad_.data(), force_.data(), virial_.data());
      } else {
        prepare_radial_W_and_own_batched<false><<<grid, 128, 0, active_stream>>>(
          N, B, kspec, cache->type_order.data(), dataset.type.data(),
          Fp_.data(), spec_.is_charge ? q_deriv_.data() : nullptr,
          spec_.is_charge ? D_real_.data() : nullptr,
          C_rad_cm_.data(), cache->R_own.data(), cache->V_rad.data(),
          W_rad_.data(), force_.data(), virial_.data());
      }
      GPU_CHECK_KERNEL
      if (dataset.total_NN_radial > 0) {
        find_force_radial_reaction_batched<<<grid, 128, 0, active_stream>>>(
          N, B, kspec, dataset.NN_radial_sum.data(), dataset.NN_radial.data(),
          cache->neighbor->NL_radial.data(), dataset.type.data(),
          cache->radial_symmetric_atom.data(),
          cache->neighbor->x12_radial.data(), cache->neighbor->y12_radial.data(), cache->neighbor->z12_radial.data(),
          cache->radial_fnp_over_d.data(), W_rad_.data(), force_.data());
        GPU_CHECK_KERNEL
      }
    }

    // 6. Angular H (in-place in S_ang_) + Candidate-Parallel Angular Forces
    {
      const dim3 grid((N + 3) / 4, (B + 31) / 32);
      {
        QnepProfileScope prof("force_ang_h");
        if (spec_.L_max == 1) prepare_angular_H_batched<1><<<grid, 128, 0, active_stream>>>(N, B, kspec, cache->type_order.data(), Fp_.data(), q_deriv_.data(), D_real_.data(), S_ang_.data());
        else if (spec_.L_max == 2) prepare_angular_H_batched<2><<<grid, 128, 0, active_stream>>>(N, B, kspec, cache->type_order.data(), Fp_.data(), q_deriv_.data(), D_real_.data(), S_ang_.data());
        else if (spec_.L_max == 3) prepare_angular_H_batched<3><<<grid, 128, 0, active_stream>>>(N, B, kspec, cache->type_order.data(), Fp_.data(), q_deriv_.data(), D_real_.data(), S_ang_.data());
        else prepare_angular_H_batched<4><<<grid, 128, 0, active_stream>>>(N, B, kspec, cache->type_order.data(), Fp_.data(), q_deriv_.data(), D_real_.data(), S_ang_.data());
        GPU_CHECK_KERNEL
      }

      if (dataset.total_NN_angular > 0) {
        float* f_edge_ptr = has_f_edge ? f_edge_.data() : nullptr;
        const float* ecache = cache->has_angular_edges ? cache->angular_edges.data() : nullptr;

        const size_t sh_floats = std::max(
          size_t(8 * MAX_NUM_N + 16 * A + N_A * A * 32),
          size_t(4 * (need_vir ? 9 : 3) * 32));
        const size_t sh_bytes = sh_floats * sizeof(float);
        const bool use_cached = cache->has_angular_edges && cache->has_angular_geom && (sh_bytes <= 46080);

        {
          QnepProfileScope prof("force_ang_own");
          if (use_cached) {
            const dim3 cgrid(N, (B + 31) / 32);
#define FAST_ANG_CACHED(L, FNA, V) find_force_angular_cached<L, FNA, V><<<cgrid, 128, sh_bytes, active_stream>>>( \
              N, B, kspec, cache->inv_type_order.data(), dataset.NN_angular_sum.data(), dataset.NN_angular.data(), \
              cache->neighbor->NL_angular.data(), dataset.type.data(), cache->angular_symmetric_atom.data(), \
              cache->neighbor->x12_angular.data(), cache->neighbor->y12_angular.data(), cache->neighbor->z12_angular.data(), \
              ecache, cache->angular_edge_geom.data(), C_ang_cm_.data(), S_ang_.data(), f_edge_ptr, force_.data(), virial_.data())
            if (N_A == 5) {
              if (need_vir) {
                if (spec_.L_max == 1) FAST_ANG_CACHED(1, 5, true);
                else if (spec_.L_max == 2) FAST_ANG_CACHED(2, 5, true);
                else if (spec_.L_max == 3) FAST_ANG_CACHED(3, 5, true);
                else FAST_ANG_CACHED(4, 5, true);
              } else {
                if (spec_.L_max == 1) FAST_ANG_CACHED(1, 5, false);
                else if (spec_.L_max == 2) FAST_ANG_CACHED(2, 5, false);
                else if (spec_.L_max == 3) FAST_ANG_CACHED(3, 5, false);
                else FAST_ANG_CACHED(4, 5, false);
              }
            } else {
              if (need_vir) {
                if (spec_.L_max == 1) FAST_ANG_CACHED(1, 0, true);
                else if (spec_.L_max == 2) FAST_ANG_CACHED(2, 0, true);
                else if (spec_.L_max == 3) FAST_ANG_CACHED(3, 0, true);
                else FAST_ANG_CACHED(4, 0, true);
              } else {
                if (spec_.L_max == 1) FAST_ANG_CACHED(1, 0, false);
                else if (spec_.L_max == 2) FAST_ANG_CACHED(2, 0, false);
                else if (spec_.L_max == 3) FAST_ANG_CACHED(3, 0, false);
                else FAST_ANG_CACHED(4, 0, false);
              }
            }
#undef FAST_ANG_CACHED
          } else {
            const dim3 fgrid((N + 1) / 2, (B + 31) / 32);
#define FAST_ANG_LAUNCH(L, C, V) find_force_angular_fallback<L, C, V><<<fgrid, 64, 0, active_stream>>>( \
              N, B, kspec, cache->inv_type_order.data(), dataset.NN_angular_sum.data(), dataset.NN_angular.data(), \
              cache->neighbor->NL_angular.data(), dataset.type.data(), cache->angular_symmetric_atom.data(), \
              cache->neighbor->x12_angular.data(), cache->neighbor->y12_angular.data(), cache->neighbor->z12_angular.data(), \
              ecache, C_ang_cm_.data(), S_ang_.data(), f_edge_ptr, force_.data(), virial_.data())
            if (need_vir) {
              if (cache->has_angular_edges) {
                if (spec_.L_max == 1) FAST_ANG_LAUNCH(1, true, true);
                else if (spec_.L_max == 2) FAST_ANG_LAUNCH(2, true, true);
                else if (spec_.L_max == 3) FAST_ANG_LAUNCH(3, true, true);
                else FAST_ANG_LAUNCH(4, true, true);
              } else {
                if (spec_.L_max == 1) FAST_ANG_LAUNCH(1, false, true);
                else if (spec_.L_max == 2) FAST_ANG_LAUNCH(2, false, true);
                else if (spec_.L_max == 3) FAST_ANG_LAUNCH(3, false, true);
                else FAST_ANG_LAUNCH(4, false, true);
              }
            } else {
              if (cache->has_angular_edges) {
                if (spec_.L_max == 1) FAST_ANG_LAUNCH(1, true, false);
                else if (spec_.L_max == 2) FAST_ANG_LAUNCH(2, true, false);
                else if (spec_.L_max == 3) FAST_ANG_LAUNCH(3, true, false);
                else FAST_ANG_LAUNCH(4, true, false);
              } else {
                if (spec_.L_max == 1) FAST_ANG_LAUNCH(1, false, false);
                else if (spec_.L_max == 2) FAST_ANG_LAUNCH(2, false, false);
                else if (spec_.L_max == 3) FAST_ANG_LAUNCH(3, false, false);
                else FAST_ANG_LAUNCH(4, false, false);
              }
            }
#undef FAST_ANG_LAUNCH
          }
          GPU_CHECK_KERNEL
        }
        if (f_edge_ptr) {
          QnepProfileScope prof("force_ang_react");
          gather_angular_reaction_kernel<<<grid, 128, 0, active_stream>>>(
            N, B, dataset.NN_angular_sum.data(), dataset.NN_angular.data(),
            cache->angular_symmetric_atom.data(), cache->angular_reverse_edge.data(),
            f_edge_ptr, force_.data());
          GPU_CHECK_KERNEL
        }
      }
    }
    } // end if (!use_frozen)

    // 7. Cached ZBL
    if (cache->has_zbl) {
      QnepProfileScope prof("zbl");
      const dim3 grid((N + 3) / 4, (B + 31) / 32);
      add_cached_zbl_batched<<<grid, 128, 0, active_stream>>>(
        N, B, cache->zbl_energy.data(), cache->zbl_force.data(), cache->zbl_virial.data(),
        energy_.data(), force_.data(), virial_.data());
      GPU_CHECK_KERNEL
    }

    // Capture comparison snapshot for candidate 0 if requested
    if (p0 == 0 && capture_first_candidate) {
      CHECK(cudaStreamSynchronize(active_stream));
      cmp_energy_.resize(N);
      cmp_force_.resize(size_t(N) * 3);
      cmp_virial_.resize(size_t(N) * 6);
      std::vector<double> h_e(size_t(N) * B);
      std::vector<float> h_f(size_t(N) * 3 * B), h_v(size_t(N) * 6 * B);
      energy_.copy_to_host(h_e.data(), size_t(N) * B);
      force_.copy_to_host(h_f.data(), size_t(N) * 3 * B);
      virial_.copy_to_host(h_v.data(), size_t(N) * 6 * B);
      for (int i = 0; i < N; ++i) {
        cmp_energy_[i] = h_e[size_t(i) * B];
        cmp_force_[i] = h_f[(size_t(i) * 3 + 0) * B];
        cmp_force_[N + i] = h_f[(size_t(i) * 3 + 1) * B];
        cmp_force_[2 * N + i] = h_f[(size_t(i) * 3 + 2) * B];
        for (int d = 0; d < 6; ++d) cmp_virial_[size_t(d) * N + i] = h_v[(size_t(i) * 6 + d) * B];
      }
      if (spec_.is_charge) {
        std::vector<double> h_ee(size_t(Nc) * B);
        std::vector<float> h_ev(size_t(Nc) * 6 * B), h_qr(size_t(N) * B), h_qs(size_t(N) * B);
        elec_energy_.copy_to_host(h_ee.data(), size_t(Nc) * B);
        elec_virial_.copy_to_host(h_ev.data(), size_t(Nc) * 6 * B);
        charge_raw_.copy_to_host(h_qr.data(), size_t(N) * B);
        charge_shifted_.copy_to_host(h_qs.data(), size_t(N) * B);
        cmp_charge_raw_.resize(N);
        cmp_charge_shifted_.resize(N);
        for (int i = 0; i < N; ++i) {
          cmp_charge_raw_[i] = h_qr[size_t(i) * B];
          cmp_charge_shifted_[i] = h_qs[size_t(i) * B];
        }
        for (int nc = 0; nc < Nc; ++nc) {
          const int na = dataset.Na_cpu[nc], N1 = dataset.Na_sum_cpu[nc];
          for (int i = 0; i < na; ++i) {
            cmp_energy_[N1 + i] += h_ee[size_t(nc) * B] / na;
            for (int d = 0; d < 6; ++d) cmp_virial_[size_t(d) * N + N1 + i] += h_ev[(size_t(nc) * 6 + d) * B] / na;
          }
        }
      }
    }

    // 8. Batched Device-Side Loss Reductions
    {
      QnepProfileScope prof("loss_reduce");
      const dim3 sgrid(Nc, (B + 31) / 32);
      const dim3 rgrid(spec_.num_types + 1, (B + 31) / 32);
      const dim3 bgrid((B + 31) / 32);

      // Energy
      batched_energy_residual_kernel<<<sgrid, 128, 0, active_stream>>>(
        Nc, B, dataset.Na.data(), dataset.Na_sum.data(),
        energy_.data(), spec_.is_charge ? elec_energy_.data() : nullptr,
        dataset.energy_ref_gpu.data(), struct_err_.data(), struct_etot_.data(),
        spec_.is_charge, spec_.has_ediff);
      batched_energy_shift_kernel<<<bgrid, 32, 0, active_stream>>>(
        Nc, B, struct_err_.data(), dataset.energy_weight_gpu.data(), gpu_energy_shift + p0);
      batched_energy_sq_kernel<<<sgrid, 32, 0, active_stream>>>(
        Nc, B, gpu_energy_shift + p0, dataset.energy_weight_gpu.data(), struct_err_.data());
      batched_reduce_and_add_fitness_kernel<<<rgrid, 32, 0, active_stream>>>(
        Nc, B, spec_.population_size, p0, spec_.num_types,
        spec_.lambda_e, 0, 1, dataset.Na.data(), dataset.has_type_gpu.data(), nullptr,
        dataset.weight_gpu.data(), struct_err_.data(), true, gpu_fitness_total);

      // Force
      batched_force_error_kernel<<<sgrid, 128, 0, active_stream>>>(
        Nc, B, spec_.force_delta, dataset.Na.data(), dataset.Na_sum.data(),
        dataset.type.data(), dataset.type_weight_gpu.data(),
        force_.data(), dataset.force_ref_gpu.data(), N, struct_err_.data());
      batched_reduce_and_add_fitness_kernel<<<rgrid, 32, 0, active_stream>>>(
        Nc, B, spec_.population_size, p0, spec_.num_types,
        spec_.lambda_f, 1, 3, dataset.Na.data(), dataset.has_type_gpu.data(), nullptr,
        dataset.weight_gpu.data(), struct_err_.data(), true, gpu_fitness_total);

      // Virial
      if (cache->need_virial) {
        const float shear_w = float(spec_.lambda_shear * spec_.lambda_shear);
        batched_virial_error_kernel<<<sgrid, 128, 0, active_stream>>>(
          Nc, B, shear_w, dataset.Na.data(), dataset.Na_sum.data(),
          virial_.data(), spec_.is_charge ? elec_virial_.data() : nullptr,
          dataset.virial_ref_gpu.data(), spec_.is_charge, struct_err_.data());
        batched_reduce_and_add_fitness_kernel<<<rgrid, 32, 0, active_stream>>>(
          Nc, B, spec_.population_size, p0, spec_.num_types,
          spec_.lambda_v, 2, 6, dataset.Na.data(), dataset.has_type_gpu.data(),
          dataset.has_virial_gpu.data(), dataset.weight_gpu.data(), struct_err_.data(), true, gpu_fitness_total);
      }

      // Charge (uses UNSHIFTED charge_raw)
      if (spec_.is_charge && spec_.lambda_q != 0.0) {
        batched_charge_error_kernel<<<sgrid, 128, 0, active_stream>>>(
          Nc, B, dataset.Na.data(), dataset.Na_sum.data(),
          charge_raw_.data(), charge_dataset->charge_ref_gpu.data(), struct_err_.data());
        batched_reduce_and_add_fitness_kernel<<<rgrid, 32, 0, active_stream>>>(
          Nc, B, spec_.population_size, p0, spec_.num_types,
          spec_.lambda_q, 0, 1, dataset.Na.data(), dataset.has_type_gpu.data(), nullptr,
          dataset.weight_gpu.data(), struct_err_.data(), false, gpu_fitness_total);
      }

      // Energy difference
      if (has_ediff_cache) {
        batched_ediff_and_add_fitness_kernel<<<bgrid, 32, 0, active_stream>>>(
          B, spec_.population_size, p0, spec_.num_types, spec_.lambda_d,
          ediff_groups, ediff_offsets, ediff_indices,
          ediff_coefficients, ediff_references, ediff_weights,
          struct_etot_.data(), gpu_fitness_total);
      }
      GPU_CHECK_KERNEL
    }
  }

  if (use_graph) {
    CHECK(cudaStreamEndCapture(stream_, g_ptr));
    CHECK(cudaGraphInstantiate(gexec_ptr, *g_ptr, nullptr, nullptr, 0));
    *gkey_ptr = key;
    *gvalid_ptr = true;
    CHECK(cudaGraphLaunch(*gexec_ptr, stream_));
    CHECK(cudaEventRecord(done_event_, stream_));
    CHECK(cudaStreamWaitEvent(0, done_event_, 0));
  }
#endif
}

void NEP_Fast_Engine::accumulate_fitness(double* gpu_fitness_total)
{
#if defined(USE_HIP) || defined(USE_CJ)
  (void)gpu_fitness_total;
#else
  if (!initialized_) return;
  const int count = (spec_.num_types + 1) * spec_.population_size;
  add_model_loss_to_fitness_kernel<<<(count + 255) / 256, 256>>>(count, model_loss_.data(), gpu_fitness_total);
  GPU_CHECK_KERNEL
#endif
}
