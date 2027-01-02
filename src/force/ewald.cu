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
The k-space part of the Ewald summation
------------------------------------------------------------------------------*/

#include "ewald.cuh"
#include "utilities/common.cuh"
#include "utilities/gpu_macro.cuh"
#include <cmath>
#include <vector>

Ewald::Ewald()
{
  // nothing
}

Ewald::~Ewald()
{
  // nothing
}

void Ewald::initialize(const float alpha_input)
{
  alpha = alpha_input;
  alpha_factor = 0.25f / (alpha * alpha);
  batch_k_valid_ = false;
  het_initialized_ = false;
  het_total_kpoints_ = 0;
  kx.resize(num_kpoints_max);
  ky.resize(num_kpoints_max);
  kz.resize(num_kpoints_max);
  G.resize(num_kpoints_max);
  S_real.resize(num_kpoints_max);
  S_imag.resize(num_kpoints_max);
}

static void cross_product(const float a[3], const float b[3], float c[3])
{
  c[0] =  a[1] * b [2] - a[2] * b [1];
  c[1] =  a[2] * b [0] - a[0] * b [2];
  c[2] =  a[0] * b [1] - a[1] * b [0];
}

static float get_area(const float* a, const float* b)
{
  const float s1 = a[1] * b[2] - a[2] * b[1];
  const float s2 = a[2] * b[0] - a[0] * b[2];
  const float s3 = a[0] * b[1] - a[1] * b[0];
  return sqrt(s1 * s1 + s2 * s2 + s3 * s3);
}

static void append_k_and_G(
  const double* box,
  const float alpha,
  const float alpha_factor,
  std::vector<float>& cpu_kx,
  std::vector<float>& cpu_ky,
  std::vector<float>& cpu_kz,
  std::vector<float>& cpu_G)
{
  float a1[3] = {0.0f};
  float a2[3] = {0.0f};
  float a3[3] = {0.0f};
  float det = box[0] * (box[4] * box[8] - box[5] * box[7]) +
    box[1] * (box[5] * box[6] - box[3] * box[8]) +
    box[2] * (box[3] * box[7] - box[4] * box[6]);
  a1[0] = box[0];
  a1[1] = box[3];
  a1[2] = box[6];
  a2[0] = box[1];
  a2[1] = box[4];
  a2[2] = box[7];
  a3[0] = box[2];
  a3[1] = box[5];
  a3[2] = box[8];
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

  for (int n1 = 0; n1 <= n1_max; ++n1) {
    for (int n2 = - n2_max; n2 <= n2_max; ++n2) {
      for (int n3 = - n3_max; n3 <= n3_max; ++n3) {
        const int nsq = n1 * n1 + n2 * n2 + n3 * n3;
        if (nsq == 0 || (n1 == 0 && n2 < 0) || (n1 == 0 && n2 == 0 && n3 < 0)) continue;
        const float kx = n1 * b1[0] + n2 * b2[0] + n3 * b3[0];
        const float ky = n1 * b1[1] + n2 * b2[1] + n3 * b3[1];
        const float kz = n1 * b1[2] + n2 * b2[2] + n3 * b3[2];
        const float ksq = kx * kx + ky * ky + kz * kz;
        if (ksq < ksq_max) {
          cpu_kx.emplace_back(kx);
          cpu_ky.emplace_back(ky);
          cpu_kz.emplace_back(kz);
          const float G = abs(two_pi_over_det) / ksq * exp(-ksq * alpha_factor);
          cpu_G.emplace_back(2.0f * G);
        }
      }
    }
  }
}

void Ewald::find_k_and_G(const double* box)
{
  std::vector<float> cpu_kx;
  std::vector<float> cpu_ky;
  std::vector<float> cpu_kz;
  std::vector<float> cpu_G;
  append_k_and_G(box, alpha, alpha_factor, cpu_kx, cpu_ky, cpu_kz, cpu_G);

  num_kpoints = int(cpu_kx.size());

  if (num_kpoints > num_kpoints_max || kx.size() < size_t(num_kpoints)) {
    num_kpoints_max = num_kpoints;
    kx.resize(num_kpoints_max);
    ky.resize(num_kpoints_max);
    kz.resize(num_kpoints_max);
    G.resize(num_kpoints_max);
    S_real.resize(num_kpoints_max);
    S_imag.resize(num_kpoints_max);
  }

  kx.copy_from_host(cpu_kx.data(), num_kpoints);
  ky.copy_from_host(cpu_ky.data(), num_kpoints);
  kz.copy_from_host(cpu_kz.data(), num_kpoints);
  G.copy_from_host(cpu_G.data(), num_kpoints);
}

void Ewald::setup_heterogeneous(const Box& box)
{
  std::vector<float> cpu_kx;
  std::vector<float> cpu_ky;
  std::vector<float> cpu_kz;
  std::vector<float> cpu_G;
  std::vector<int> offsets(box.batch_count + 1, 0);
  std::vector<int> kpoint_lane;

  for (int b = 0; b < box.batch_count; ++b) {
    offsets[b] = int(cpu_kx.size());
    append_k_and_G(box.batch_boxes_host[b].cpu_h, alpha, alpha_factor, cpu_kx, cpu_ky, cpu_kz, cpu_G);
    const int added = int(cpu_kx.size()) - offsets[b];
    for (int k = 0; k < added; ++k) {
      kpoint_lane.push_back(b);
    }
  }
  offsets[box.batch_count] = int(cpu_kx.size());
  het_total_kpoints_ = int(cpu_kx.size());

  if (het_kpoint_offsets_.size() != offsets.size()) het_kpoint_offsets_.resize(offsets.size());
  het_kpoint_offsets_.copy_from_host(offsets.data());
  if (het_total_kpoints_ > 0) {
    if (kx.size() < cpu_kx.size()) kx.resize(cpu_kx.size());
    if (ky.size() < cpu_kx.size()) ky.resize(cpu_kx.size());
    if (kz.size() < cpu_kx.size()) kz.resize(cpu_kx.size());
    if (G.size() < cpu_kx.size()) G.resize(cpu_kx.size());
    if (het_kpoint_lane_.size() < cpu_kx.size()) het_kpoint_lane_.resize(cpu_kx.size());
    if (S_real.size() < cpu_kx.size()) S_real.resize(cpu_kx.size());
    if (S_imag.size() < cpu_kx.size()) S_imag.resize(cpu_kx.size());
    kx.copy_from_host(cpu_kx.data(), het_total_kpoints_);
    ky.copy_from_host(cpu_ky.data(), het_total_kpoints_);
    kz.copy_from_host(cpu_kz.data(), het_total_kpoints_);
    G.copy_from_host(cpu_G.data(), het_total_kpoints_);
    het_kpoint_lane_.copy_from_host(kpoint_lane.data(), het_total_kpoints_);
  }
  het_initialized_ = true;
}

static __global__ void find_structure_factor(
  const int num_kpoints,
  const int N1,
  const int N2,
  const int batch_count,
  const float* g_charge,
  const double* g_x,
  const double* g_y,
  const double* g_z,
  const float* g_kx,
  const float* g_ky,
  const float* g_kz,
  float* g_S_real,
  float* g_S_imag)
{
  int nk = blockIdx.x * blockDim.x + threadIdx.x;
  if (nk < num_kpoints) {
    float S_real = 0.0f;
    float S_imag = 0.0f;
    const int lane_size = (N2 - N1) / batch_count;
    const int lane = blockIdx.y;
    for (int n = N1 + lane * lane_size; n < N1 + (lane + 1) * lane_size; ++n) {
      float kr = g_kx[nk] * float(g_x[n]) + g_ky[nk] * float(g_y[n]) + g_kz[nk] * float(g_z[n]);
      const float charge = g_charge[n];
      float sin_kr, cos_kr;
      sincosf(kr, &sin_kr, &cos_kr);
      S_real += charge * cos_kr;
      S_imag -= charge * sin_kr;
    }
    g_S_real[size_t(lane) * num_kpoints + nk] = S_real;
    g_S_imag[size_t(lane) * num_kpoints + nk] = S_imag;
  }
}

static __global__ void find_force_charge_reciprocal_space(
  const int N,
  const int N1,
  const int N2,
  const int num_kpoints,
  const int batch_count,
  const float alpha_factor,
  const float* g_charge,
  const double* g_x,
  const double* g_y,
  const double* g_z,
  const float* g_kx,
  const float* g_ky,
  const float* g_kz,
  const float* g_G,
  const float* g_S_real,
  const float* g_S_imag,
  float* g_D_real,
  double* g_fx,
  double* g_fy,
  double* g_fz,
  double* g_virial,
  double* g_pe)
{
  __shared__ float s_kx[64], s_ky[64], s_kz[64], s_G[64], s_Sr[64], s_Si[64], s_alpha_k[64];
  const int lane_size = (N2 - N1) / batch_count;
  const int n_first = blockIdx.x * blockDim.x + N1;
  const int n_last = min(n_first + int(blockDim.x) - 1, N2 - 1);
  const int lane_first = (n_first < N2) ? (n_first - N1) / lane_size : 0;
  const bool same_lane = (n_first < N2) && (lane_first == (n_last - N1) / lane_size);

  int n = n_first + threadIdx.x;
  const bool active = n < N2;
  const float q = active ? g_charge[n] : 0.0f;
  // Use the same coordinates as the structure factor so both phases agree.
  const float x = active ? float(g_x[n]) : 0.0f;
  const float y = active ? float(g_y[n]) : 0.0f;
  const float z = active ? float(g_z[n]) : 0.0f;
  const int lane = active ? (n - N1) / lane_size : 0;
  float temp_energy_sum = 0.0f;
  float temp_virial_sum[6] = {0.0f};
  float temp_force_sum[3] = {0.0f};
  float temp_D_real_sum = 0.0f;

  for (int nk_base = 0; nk_base < num_kpoints; nk_base += 64) {
    const int nk_load = nk_base + threadIdx.x;
    if (nk_load < num_kpoints) {
      s_kx[threadIdx.x] = g_kx[nk_load];
      s_ky[threadIdx.x] = g_ky[nk_load];
      s_kz[threadIdx.x] = g_kz[nk_load];
      s_G[threadIdx.x] = g_G[nk_load];
      if (g_virial) {
        const float kx = s_kx[threadIdx.x], ky = s_ky[threadIdx.x], kz = s_kz[threadIdx.x];
        s_alpha_k[threadIdx.x] = 2.0f * alpha_factor + 2.0f / (kx * kx + ky * ky + kz * kz);
      }
      if (same_lane) {
        const size_t s_idx = size_t(lane_first) * num_kpoints + nk_load;
        s_Sr[threadIdx.x] = g_S_real[s_idx];
        s_Si[threadIdx.x] = g_S_imag[s_idx];
      }
    }
    __syncthreads();
    if (active) {
      const int tile_size = min(64, num_kpoints - nk_base);
      for (int j = 0; j < tile_size; ++j) {
        const float kx = s_kx[j];
        const float ky = s_ky[j];
        const float kz = s_kz[j];
        const float kr = kx * x + ky * y + kz * z;
        const float G = s_G[j];
        const float S_real = same_lane ? s_Sr[j] : g_S_real[size_t(lane) * num_kpoints + nk_base + j];
        const float S_imag = same_lane ? s_Si[j] : g_S_imag[size_t(lane) * num_kpoints + nk_base + j];
        float sin_kr, cos_kr;
        sincosf(kr, &sin_kr, &cos_kr);
        const float imag_term = G * (S_real * sin_kr + S_imag * cos_kr);
        const float GSE = G * (S_real * cos_kr - S_imag * sin_kr);
        const float qGSE = q * GSE;
        if (g_pe) temp_energy_sum += qGSE;
        if (g_virial) {
          const float alpha_k_factor = s_alpha_k[j];
          temp_virial_sum[0] += qGSE * (1.0f - alpha_k_factor * kx * kx); // xx
          temp_virial_sum[1] += qGSE * (1.0f - alpha_k_factor * ky * ky); // yy
          temp_virial_sum[2] += qGSE * (1.0f - alpha_k_factor * kz * kz); // zz
          temp_virial_sum[3] -= qGSE * (alpha_k_factor * kx * ky); // xy
          temp_virial_sum[4] -= qGSE * (alpha_k_factor * ky * kz); // yz
          temp_virial_sum[5] -= qGSE * (alpha_k_factor * kz * kx); // zx
        }
        temp_D_real_sum += GSE;
        temp_force_sum[0] += kx * imag_term;
        temp_force_sum[1] += ky * imag_term;
        temp_force_sum[2] += kz * imag_term;
      }
    }
    __syncthreads();
  }
  if (active) {
    if (g_pe) g_pe[n] += K_C_SP * temp_energy_sum;
    if (g_virial) {
      g_virial[n + 0 * N] += K_C_SP * temp_virial_sum[0];
      g_virial[n + 1 * N] += K_C_SP * temp_virial_sum[1];
      g_virial[n + 2 * N] += K_C_SP * temp_virial_sum[2];
      g_virial[n + 3 * N] += K_C_SP * temp_virial_sum[3];
      g_virial[n + 4 * N] += K_C_SP * temp_virial_sum[5];
      g_virial[n + 5 * N] += K_C_SP * temp_virial_sum[4];
      g_virial[n + 6 * N] += K_C_SP * temp_virial_sum[3];
      g_virial[n + 7 * N] += K_C_SP * temp_virial_sum[5];
      g_virial[n + 8 * N] += K_C_SP * temp_virial_sum[4];
    }
    g_D_real[n] = 2.0f * K_C_SP * temp_D_real_sum;
    const float charge_factor = K_C_SP * 2.0f * q;
    g_fx[n] += charge_factor * temp_force_sum[0];
    g_fy[n] += charge_factor * temp_force_sum[1];
    g_fz[n] += charge_factor * temp_force_sum[2];
  }
}

static __global__ void find_structure_factor_het(
  const int total_kpoints,
  const int N1,
  const int N2,
  const int batch_count,
  const int* g_kpoint_lane,
  const int* g_lane_offsets,
  const float* g_charge,
  const double* g_x,
  const double* g_y,
  const double* g_z,
  const float* g_kx,
  const float* g_ky,
  const float* g_kz,
  float* g_S_real,
  float* g_S_imag)
{
  const int nk = blockIdx.x * blockDim.x + threadIdx.x;
  if (nk < total_kpoints) {
    const int lane = g_kpoint_lane[nk];
    const int lane_size = (N2 - N1) / batch_count;
    const int start = N1 + (g_lane_offsets ? g_lane_offsets[lane] : lane * lane_size);
    const int end = N1 + (g_lane_offsets ? g_lane_offsets[lane + 1] : (lane + 1) * lane_size);
    float S_real = 0.0f;
    float S_imag = 0.0f;
    const float kx = g_kx[nk];
    const float ky = g_ky[nk];
    const float kz = g_kz[nk];
    for (int n = start; n < end; ++n) {
      const float kr = kx * float(g_x[n]) + ky * float(g_y[n]) + kz * float(g_z[n]);
      const float charge = g_charge[n];
      float sin_kr, cos_kr;
      sincosf(kr, &sin_kr, &cos_kr);
      S_real += charge * cos_kr;
      S_imag -= charge * sin_kr;
    }
    g_S_real[nk] = S_real;
    g_S_imag[nk] = S_imag;
  }
}

static __global__ void find_force_charge_reciprocal_space_het(
  const int N,
  const int N1,
  const int N2,
  const Box box,
  const int* g_kpoint_offsets,
  const float alpha_factor,
  const float* g_charge,
  const double* g_x,
  const double* g_y,
  const double* g_z,
  const float* g_kx,
  const float* g_ky,
  const float* g_kz,
  const float* g_G,
  const float* g_S_real,
  const float* g_S_imag,
  float* g_D_real,
  double* g_fx,
  double* g_fy,
  double* g_fz,
  double* g_virial,
  double* g_pe)
{
  __shared__ float s_kx[64], s_ky[64], s_kz[64], s_G[64], s_Sr[64], s_Si[64], s_alpha[64];
  const int first = blockIdx.x * blockDim.x + N1;
  const int n = first + threadIdx.x;
  const bool active = n < N2;
  const int lane = active ? get_batch_lane(box, n, N) : 0;
  __shared__ int first_lane, last_lane;
  if (threadIdx.x == 0) { first_lane = box.batch_count; last_lane = -1; }
  __syncthreads();
  if (active) { atomicMin(&first_lane, lane); atomicMax(&last_lane, lane); }
  __syncthreads();
  const int nk_begin = g_kpoint_offsets[lane], nk_end = g_kpoint_offsets[lane + 1];
  const int tile_begin = g_kpoint_offsets[first_lane], tile_end = g_kpoint_offsets[last_lane + 1];
  const float q = active ? g_charge[n] : 0.0f;
  const float x = active ? float(g_x[n]) : 0.0f, y = active ? float(g_y[n]) : 0.0f,
              z = active ? float(g_z[n]) : 0.0f;
  float temp_energy_sum = 0.0f;
  float temp_virial_sum[6] = {0.0f};
  float temp_force_sum[3] = {0.0f};
  float temp_D_real_sum = 0.0f;
  for (int base = tile_begin; base < tile_end; base += 64) {
    const int nk = base + threadIdx.x;
    if (nk < tile_end) {
      const float kx = g_kx[nk], ky = g_ky[nk], kz = g_kz[nk];
      s_kx[threadIdx.x] = kx; s_ky[threadIdx.x] = ky; s_kz[threadIdx.x] = kz;
      s_G[threadIdx.x] = g_G[nk]; s_Sr[threadIdx.x] = g_S_real[nk]; s_Si[threadIdx.x] = g_S_imag[nk];
      if (g_virial) s_alpha[threadIdx.x] = 2.0f * alpha_factor + 2.0f / (kx * kx + ky * ky + kz * kz);
    }
    __syncthreads();
    if (active) for (int j = max(0, nk_begin - base); j < min(64, nk_end - base); ++j) {
      const float kx = s_kx[j], ky = s_ky[j], kz = s_kz[j];
      const float kr = kx * x + ky * y + kz * z;
      const float G = s_G[j];
      const float S_real = s_Sr[j];
      const float S_imag = s_Si[j];
      float sin_kr, cos_kr;
      sincosf(kr, &sin_kr, &cos_kr);
      const float imag_term = G * (S_real * sin_kr + S_imag * cos_kr);
      const float GSE = G * (S_real * cos_kr - S_imag * sin_kr);
      const float qGSE = q * GSE;
      if (g_pe) temp_energy_sum += qGSE;
      if (g_virial) {
        const float alpha_k_factor = s_alpha[j];
        temp_virial_sum[0] += qGSE * (1.0f - alpha_k_factor * kx * kx);
        temp_virial_sum[1] += qGSE * (1.0f - alpha_k_factor * ky * ky);
        temp_virial_sum[2] += qGSE * (1.0f - alpha_k_factor * kz * kz);
        temp_virial_sum[3] -= qGSE * (alpha_k_factor * kx * ky);
        temp_virial_sum[4] -= qGSE * (alpha_k_factor * ky * kz);
        temp_virial_sum[5] -= qGSE * (alpha_k_factor * kz * kx);
      }
      temp_D_real_sum += GSE;
      temp_force_sum[0] += kx * imag_term;
      temp_force_sum[1] += ky * imag_term;
      temp_force_sum[2] += kz * imag_term;
    }
    __syncthreads();
  }
  if (active) {    if (g_pe) g_pe[n] += K_C_SP * temp_energy_sum;
    if (g_virial) {
      g_virial[n + 0 * N] += K_C_SP * temp_virial_sum[0];
      g_virial[n + 1 * N] += K_C_SP * temp_virial_sum[1];
      g_virial[n + 2 * N] += K_C_SP * temp_virial_sum[2];
      g_virial[n + 3 * N] += K_C_SP * temp_virial_sum[3];
      g_virial[n + 4 * N] += K_C_SP * temp_virial_sum[5];
      g_virial[n + 5 * N] += K_C_SP * temp_virial_sum[4];
      g_virial[n + 6 * N] += K_C_SP * temp_virial_sum[3];
      g_virial[n + 7 * N] += K_C_SP * temp_virial_sum[5];
      g_virial[n + 8 * N] += K_C_SP * temp_virial_sum[4];
    }
    g_D_real[n] = 2.0f * K_C_SP * temp_D_real_sum;
    const float charge_factor = K_C_SP * 2.0f * q;
    g_fx[n] += charge_factor * temp_force_sum[0];
    g_fy[n] += charge_factor * temp_force_sum[1];
    g_fz[n] += charge_factor * temp_force_sum[2];
  }
}

void Ewald::find_force(
  const int N,
  const int N1,
  const int N2,
  const Box& box,
  const GPU_Vector<float>& charge,
  const GPU_Vector<double>& position_per_atom,
  GPU_Vector<float>& D_real,
  GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& virial_per_atom,
  GPU_Vector<double>& potential_per_atom)
{
  if (box.batch_boxes_host != nullptr) {
    batch_k_valid_ = false;
    if (!het_initialized_ || box.npt_batch) {
      setup_heterogeneous(box);
    }
    if (het_total_kpoints_ > 0) {
      find_structure_factor_het<<<(het_total_kpoints_ - 1) / 64 + 1, 64>>>(
        het_total_kpoints_,
        N1,
        N2,
        box.batch_count,
        het_kpoint_lane_.data(),
        box.batch_lane_offsets_device,
        charge.data(),
        position_per_atom.data(),
        position_per_atom.data() + N,
        position_per_atom.data() + N * 2,
        kx.data(),
        ky.data(),
        kz.data(),
        S_real.data(),
        S_imag.data());
      GPU_CHECK_KERNEL

      find_force_charge_reciprocal_space_het<<<(N2 - N1 - 1) / 64 + 1, 64>>>(
        N,
        N1,
        N2,
        box,
        het_kpoint_offsets_.data(),
        alpha_factor,
        charge.data(),
        position_per_atom.data(),
        position_per_atom.data() + N,
        position_per_atom.data() + N * 2,
        kx.data(),
        ky.data(),
        kz.data(),
        G.data(),
        S_real.data(),
        S_imag.data(),
        D_real.data(),
        force_per_atom.data(),
        force_per_atom.data() + N,
        force_per_atom.data() + N * 2,
        box.native_force_batch && !box.batch_sample_virial ? nullptr : virial_per_atom.data(),
        box.needs_potential() ? potential_per_atom.data() : nullptr);
      GPU_CHECK_KERNEL
    } else {
      CHECK(gpuMemset(D_real.data() + N1, 0, size_t(N2 - N1) * sizeof(float)));
    }
    return;
  }

  het_initialized_ = false;
  bool reuse_k = batch_k_valid_;
  for (int i = 0; i < 9 && reuse_k; ++i) reuse_k = batch_cell_[i] == box.cpu_h[i];
  if (!reuse_k) {
    find_k_and_G(box.cpu_h);
    batch_k_valid_ = true;
    for (int i = 0; i < 9; ++i) batch_cell_[i] = box.cpu_h[i];
  }
  if (S_real.size() < size_t(num_kpoints) * box.batch_count) {
    S_real.resize(size_t(num_kpoints) * box.batch_count);
    S_imag.resize(size_t(num_kpoints) * box.batch_count);
  }
  find_structure_factor<<<dim3((num_kpoints - 1) / 64 + 1, box.batch_count), 64>>>(
    num_kpoints,
    N1,
    N2,
    box.batch_count,
    charge.data(),
    position_per_atom.data(),
    position_per_atom.data() + N,
    position_per_atom.data() + N * 2,
    kx.data(),
    ky.data(),
    kz.data(),
    S_real.data(),
    S_imag.data());
  GPU_CHECK_KERNEL

  find_force_charge_reciprocal_space<<<(N - 1) / 64 + 1, 64>>>(
    N,
    N1,
    N2,
    num_kpoints,
    box.batch_count,
    alpha_factor,
    charge.data(),
    position_per_atom.data(),
    position_per_atom.data() + N,
    position_per_atom.data() + N * 2,
    kx.data(),
    ky.data(),
    kz.data(),
    G.data(),
    S_real.data(),
    S_imag.data(),
    D_real.data(),
    force_per_atom.data(),
    force_per_atom.data() + N,
    force_per_atom.data() + N * 2,
    box.native_force_batch && !box.batch_sample_virial ? nullptr : virial_per_atom.data(),
    box.needs_potential() ? potential_per_atom.data() : nullptr);
  GPU_CHECK_KERNEL
}
