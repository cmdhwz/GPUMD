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

/*-----------------------------------------------------------------------------------------------100
Quantum Heat Current (compute_qhc)
  Carrier quantum time-filtered physical Hardy heat current J_0 = B(y, u) with:
  1. Zero per-atom virial overhead during TRPMD/RPMD/PIMD MD (captures centroid q, v only).
  2. Symmetric quantum FIR kernel h(omega) = sqrt((x/2)/sinh(x/2)), x = beta*hbar*omega.
  3. Native micro-batched P=1 GPU replay reusing GPUMD Force + full per-atom virial.
  4. Multi-species zero-species-flux Schur projection + cuFFT Green-Kubo + multi-block EH.
--------------------------------------------------------------------------------------------------*/

#include "qhc.cuh"
#include "force/force.cuh"
#include "integrate/integrate.cuh"
#include "utilities/common.cuh"
#include "utilities/compact_nep.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/read_file.cuh"
#include "utilities/run_input.cuh"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <climits>
#include <vector>

#ifndef USE_HIP
#include <cufft.h>
#endif

namespace
{
constexpr double QHC_HBAR_EV_FS = 0.6582119569;
constexpr double QHC_K_B_EV_K = 8.617343e-5;
constexpr double QHC_MAX_RAM_BYTES = 1024.0 * 1024.0 * 1024.0; // 1 GiB
constexpr int QHC_FIR_GRID = 65536;
constexpr int QHC_MAX_SPECIES = 32;

__device__ inline void qhc_apply_mic_scalar(const Box& box, double& dx, double& dy, double& dz)
{
  double sx = box.cpu_h[9] * dx + box.cpu_h[10] * dy + box.cpu_h[11] * dz;
  double sy = box.cpu_h[12] * dx + box.cpu_h[13] * dy + box.cpu_h[14] * dz;
  double sz = box.cpu_h[15] * dx + box.cpu_h[16] * dy + box.cpu_h[17] * dz;
  if (box.pbc_x) sx -= nearbyint(sx);
  if (box.pbc_y) sy -= nearbyint(sy);
  if (box.pbc_z) sz -= nearbyint(sz);
  dx = box.cpu_h[0] * sx + box.cpu_h[1] * sy + box.cpu_h[2] * sz;
  dy = box.cpu_h[3] * sx + box.cpu_h[4] * sy + box.cpu_h[5] * sz;
  dz = box.cpu_h[6] * sx + box.cpu_h[7] * sy + box.cpu_h[8] * sz;
}

__global__ void gpu_qhc_unwrap_qv(
  const int n,
  const int input_stride,
  const Box box,
  const int initialized,
  const bool copy_velocity,
  const double* pos,
  const double* vel,
  double* __restrict__ prev_q,
  double* dst_q,
  double* dst_v)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int iy = i + n;
  const int iz = i + 2 * n;
  double qx = pos[i];
  double qy = pos[size_t(i) + input_stride];
  double qz = pos[size_t(i) + 2 * size_t(input_stride)];
  if (initialized) {
    double px = prev_q[i];
    double py = prev_q[iy];
    double pz = prev_q[iz];
    double dx = qx - px;
    double dy = qy - py;
    double dz = qz - pz;
    qhc_apply_mic_scalar(box, dx, dy, dz);
    qx = px + dx;
    qy = py + dy;
    qz = pz + dz;
  }
  prev_q[i] = qx;
  prev_q[iy] = qy;
  prev_q[iz] = qz;
  dst_q[i] = qx;
  dst_q[iy] = qy;
  dst_q[iz] = qz;
  if (copy_velocity) {
    dst_v[i] = vel[i];
    dst_v[iy] = vel[size_t(i) + input_stride];
    dst_v[iz] = vel[size_t(i) + 2 * size_t(input_stride)];
  }
}

// Drift-preserving symmetric FIR filter directly into batched SoA layout [3 * B * N].
// raw_ring holds R >= B + 2*W frames in layout [frame][0=q,1=v][xyz][atom].
__global__ void gpu_qhc_fir_filter(
  const int n,
  const int batch,
  const int half_w,
  const int ring_frames,
  const int center_base,
  const double* __restrict__ raw_ring,
  const double* __restrict__ h,
  double* __restrict__ y_out,
  double* __restrict__ u_out,
  const int active_lanes)
{
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = n * batch;
  if (idx >= total) return;
  const int b = idx / n;
  const int i = idx - b * n;
  const int eff_b = (b < active_lanes) ? b : (active_lanes - 1);
  const int center = (center_base + eff_b) % ring_frames;
  const size_t stride_frame = size_t(6) * n;
  const size_t stride_v = size_t(3) * n;
  const double h0 = h[half_w];

  for (int d = 0; d < 3; ++d) {
    const size_t off_q = size_t(d) * n + i;
    const size_t off_v = stride_v + off_q;
    const double q0 = raw_ring[size_t(center) * stride_frame + off_q];
    double y_val = q0;
    double u_val = h0 * raw_ring[size_t(center) * stride_frame + off_v];
    for (int j = 1; j <= half_w; ++j) {
      int fp = center + j;
      if (fp >= ring_frames) fp -= ring_frames;
      int fm = center - j;
      if (fm < 0) fm += ring_frames;
      const double hj = h[half_w + j];
      const double qp = raw_ring[size_t(fp) * stride_frame + off_q];
      const double qm = raw_ring[size_t(fm) * stride_frame + off_q];
      y_val += hj * (qp - 2.0 * q0 + qm);
      const double vp = raw_ring[size_t(fp) * stride_frame + off_v];
      const double vm = raw_ring[size_t(fm) * stride_frame + off_v];
      u_val += hj * (vp + vm);
    }
    const size_t out_idx = size_t(d) * total + size_t(b) * n + i;
    y_out[out_idx] = y_val;
    u_out[out_idx] = u_val;
  }
}

__global__ void gpu_qhc_species_current(
  const int n,
  const int batch,
  const int active_lanes,
  const int n_species,
  const int start_frame,
  const int* __restrict__ types,
  const double* __restrict__ u,
  double* __restrict__ n_all)
{
  const int d = blockIdx.x;
  const int b = blockIdx.y;
  if (b >= active_lanes) return;
  const int tid = threadIdx.x;
  __shared__ double sh[QHC_MAX_SPECIES * 128];
  for (int s = 0; s < n_species; ++s) sh[s * 128 + tid] = 0.0;
  const size_t total = size_t(n) * batch;
  const double* ud = u + size_t(d) * total + size_t(b) * n;
  for (int i = tid; i < n; i += blockDim.x) {
    const int s = types[i];
    if (s >= 0 && s < n_species) sh[s * 128 + tid] += ud[i];
  }
  __syncthreads();
  for (int off = 64; off > 0; off >>= 1) {
    if (tid < off) {
      for (int s = 0; s < n_species; ++s)
        sh[s * 128 + tid] += sh[s * 128 + tid + off];
    }
    __syncthreads();
  }
  if (tid < n_species) {
    const size_t f = size_t(start_frame) + b;
    n_all[(f * size_t(n_species) + size_t(tid)) * 3 + d] = sh[tid * 128];
  }
}

// Exact Hardy physical heat current reduction directly from per-atom PE, virial, and u.
// GPUMD virial SoA layout: xx=0, yy=1, zz=2, xy=3, xz=4, yz=5, yx=6, zx=7, zy=8.
__global__ void gpu_qhc_reduce_hardy(
  const int n,
  const int batch,
  const int active_lanes,
  const int start_frame,
  const double* __restrict__ mass,
  const double* __restrict__ pe,
  const double* __restrict__ virial,
  const double* __restrict__ u,
  double* __restrict__ j_all)
{
  const int d = blockIdx.x;
  const int b = blockIdx.y;
  if (b >= active_lanes) return;
  const int tid = threadIdx.x;
  const size_t total = size_t(n) * batch;
  const size_t lane_off = size_t(b) * n;
  const double* ux = u + lane_off;
  const double* uy = u + total + lane_off;
  const double* uz = u + 2 * total + lane_off;
  const double* pe_b = pe + lane_off;
  const double* s0 = virial + (d == 0 ? 0 : (d == 1 ? 6 : 7)) * total + lane_off;
  const double* s1 = virial + (d == 0 ? 3 : (d == 1 ? 1 : 8)) * total + lane_off;
  const double* s2 = virial + (d == 0 ? 4 : (d == 1 ? 5 : 2)) * total + lane_off;

  double acc = 0.0;
  for (int i = tid; i < n; i += blockDim.x) {
    const double vx = ux[i];
    const double vy = uy[i];
    const double vz = uz[i];
    const double e = 0.5 * mass[i] * (vx * vx + vy * vy + vz * vz) + pe_b[i];
    const double vd = (d == 0) ? vx : ((d == 1) ? vy : vz);
    acc += e * vd + s0[i] * vx + s1[i] * vy + s2[i] * vz;
  }
  __shared__ double sh[256];
  sh[tid] = acc;
  __syncthreads();
  for (int off = 128; off > 0; off >>= 1) {
    if (tid < off) sh[tid] += sh[tid + off];
    __syncthreads();
  }
  if (tid == 0) {
    const size_t f = size_t(start_frame) + b;
    j_all[f * 3 + d] = sh[0];
  }
}

std::vector<double> build_quantum_fir(double temperature_K, double dt_sample_fs, int half_w, double& max_abs_err)
{
  const int n_freq = QHC_FIR_GRID / 2 + 1;
  const double beta_hbar = QHC_HBAR_EV_FS / (QHC_K_B_EV_K * temperature_K);
  std::vector<double> target(n_freq, 0.0);
  std::vector<double> omega(n_freq, 0.0);
  target[0] = 1.0;
  for (int k = 1; k < n_freq; ++k) {
    const double w = 2.0 * PI * double(k) / (double(QHC_FIR_GRID) * dt_sample_fs);
    omega[k] = w;
    const double x = 0.5 * beta_hbar * w;
    if (x < 1e-6) {
      target[k] = std::sqrt(1.0 - x * x / 6.0);
    } else if (x > 300.0) {
      target[k] = 0.0;
    } else {
      target[k] = std::sqrt(x / std::sinh(x));
    }
  }

  std::vector<double> full(QHC_FIR_GRID, 0.0);
#ifndef USE_HIP
  std::vector<cufftDoubleComplex> spec(n_freq);
  for (int k = 0; k < n_freq; ++k) {
    spec[k].x = target[k];
    spec[k].y = 0.0;
  }
  cufftDoubleComplex* d_spec = nullptr;
  double* d_time = nullptr;
  CHECK(cudaMalloc(&d_spec, sizeof(cufftDoubleComplex) * n_freq));
  CHECK(cudaMalloc(&d_time, sizeof(double) * QHC_FIR_GRID));
  CHECK(cudaMemcpy(d_spec, spec.data(), sizeof(cufftDoubleComplex) * n_freq, cudaMemcpyHostToDevice));
  cufftHandle plan;
  if (cufftPlan1d(&plan, QHC_FIR_GRID, CUFFT_Z2D, 1) != CUFFT_SUCCESS)
    PRINT_INPUT_ERROR("QHC: cufftPlan1d(Z2D) failed for FIR kernel.");
  if (cufftExecZ2D(plan, d_spec, d_time) != CUFFT_SUCCESS)
    PRINT_INPUT_ERROR("QHC: cufftExecZ2D failed for FIR kernel.");
  if (cufftDestroy(plan) != CUFFT_SUCCESS) PRINT_INPUT_ERROR("QHC: FIR inverse FFT cleanup failed.");
  CHECK(cudaMemcpy(full.data(), d_time, sizeof(double) * QHC_FIR_GRID, cudaMemcpyDeviceToHost));
  for (double& v : full) v /= double(QHC_FIR_GRID);
#else
  for (int t = 0; t <= half_w; ++t) {
    double s = target[0];
    for (int k = 1; k < n_freq - 1; ++k) s += 2.0 * target[k] * std::cos(omega[k] * t * dt_sample_fs);
    s += target[n_freq - 1] * std::cos(PI * t);
    full[t] = s / double(QHC_FIR_GRID);
    if (t > 0) full[QHC_FIR_GRID - t] = full[t];
  }
#endif

  std::vector<double> h(2 * half_w + 1, 0.0);
  h[half_w] = full[0];
  double sum = h[half_w];
  for (int j = 1; j <= half_w; ++j) {
    const double sym = 0.5 * (full[j] + full[QHC_FIR_GRID - j]);
    h[half_w + j] = sym;
    h[half_w - j] = sym;
    sum += 2.0 * sym;
  }
  const double inv_sum = 1.0 / sum;
  for (double& v : h) v *= inv_sum;

  max_abs_err = 0.0;
#ifndef USE_HIP
  std::fill(full.begin(), full.end(), 0.0);
  full[0] = h[half_w];
  for (int j = 1; j <= half_w; ++j) full[j] = full[QHC_FIR_GRID - j] = h[half_w + j];
  CHECK(cudaMemcpy(d_time, full.data(), sizeof(double) * QHC_FIR_GRID, cudaMemcpyHostToDevice));
  if (cufftPlan1d(&plan, QHC_FIR_GRID, CUFFT_D2Z, 1) != CUFFT_SUCCESS)
    PRINT_INPUT_ERROR("QHC: cufftPlan1d(D2Z) failed for FIR error.");
  if (cufftExecD2Z(plan, d_time, d_spec) != CUFFT_SUCCESS)
    PRINT_INPUT_ERROR("QHC: cufftExecD2Z failed for FIR error.");
  CHECK(cudaMemcpy(spec.data(), d_spec, sizeof(cufftDoubleComplex) * n_freq, cudaMemcpyDeviceToHost));
  for (int k = 0; k < n_freq; ++k) max_abs_err = std::max(max_abs_err, std::abs(spec[k].x - target[k]));
  if (cufftDestroy(plan) != CUFFT_SUCCESS) PRINT_INPUT_ERROR("QHC: FIR forward FFT cleanup failed.");
  CHECK(cudaFree(d_spec));
  CHECK(cudaFree(d_time));
#else
  for (int k = 0; k < n_freq; ++k) {
    double r = h[half_w];
    const double wdt = omega[k] * dt_sample_fs;
    for (int j = 1; j <= half_w; ++j) r += 2.0 * h[half_w + j] * std::cos(wdt * double(j));
    const double err = std::abs(r - target[k]);
    if (err > max_abs_err) max_abs_err = err;
  }
#endif
  return h;
}

// Symmetric Jacobi eigendecomposition for small S x S matrices (S <= 32).
void jacobi_eigen(int n, std::vector<double>& a, std::vector<double>& eigvals, std::vector<double>& eigvecs)
{
  eigvecs.assign(n * n, 0.0);
  for (int i = 0; i < n; ++i) eigvecs[i * n + i] = 1.0;
  double max_diag = 0.0;
  for (int i = 0; i < n; ++i) max_diag = std::max(max_diag, std::abs(a[i * n + i]));
  for (int iter = 0; iter < 100 * n * n; ++iter) {
    int p = 0, q = 1;
    double max_off = 0.0;
    for (int i = 0; i < n; ++i)
      for (int j = i + 1; j < n; ++j) {
        double v = std::abs(a[i * n + j]);
        if (v > max_off) { max_off = v; p = i; q = j; }
      }
    if (max_off == 0.0 || max_off <= 1e-15 * max_diag) break;
    double app = a[p * n + p], aqq = a[q * n + q], apq = a[p * n + q];
    double tau = (aqq - app) / (2.0 * apq);
    double t = (tau >= 0.0 ? 1.0 : -1.0) / (std::abs(tau) + std::sqrt(1.0 + tau * tau));
    double c = 1.0 / std::sqrt(1.0 + t * t);
    double s = t * c;
    a[p * n + p] = app - t * apq;
    a[q * n + q] = aqq + t * apq;
    a[p * n + q] = 0.0;
    a[q * n + p] = 0.0;
    for (int r = 0; r < n; ++r) {
      if (r == p || r == q) continue;
      double arp = a[r * n + p], arq = a[r * n + q];
      a[r * n + p] = a[p * n + r] = c * arp - s * arq;
      a[r * n + q] = a[q * n + r] = s * arp + c * arq;
    }
    for (int r = 0; r < n; ++r) {
      double vrp = eigvecs[r * n + p], vrq = eigvecs[r * n + q];
      eigvecs[r * n + p] = c * vrp - s * vrq;
      eigvecs[r * n + q] = s * vrp + c * vrq;
    }
  }
  eigvals.resize(n);
  for (int i = 0; i < n; ++i) eigvals[i] = a[i * n + i];
}

struct SchurResult {
  int rank = 0;
  std::vector<double> beta;
  double kappa_proj = 0.0;
  double kappa_raw = 0.0;
};

SchurResult compute_schur(
  const std::vector<double>& j_all,
  const std::vector<double>& n_all,
  int nd_valid,
  int n_species,
  bool project_species,
  int tau_frames,
  double factor_scale)
{
  SchurResult res;
  res.beta.assign(n_species, 0.0);
  const int n_blocks = (nd_valid - 1) / tau_frames;
  if (n_blocks < 2) return res;
  const int m = n_blocks * 3;
  std::vector<double> bj(m, 0.0);
  std::vector<double> bn(size_t(m) * n_species, 0.0);
  double mean_j[3] = {0.0, 0.0, 0.0};
  std::vector<double> mean_n(size_t(n_species) * 3, 0.0);
  for (int b = 0; b < n_blocks; ++b) {
    for (int d = 0; d < 3; ++d) {
      double sj = 0.0;
      for (int t = 0; t < tau_frames; ++t) {
        const size_t f0 = size_t(b * tau_frames + t);
        const size_t f1 = f0 + 1;
        sj += 0.5 * (j_all[f0 * 3 + d] + j_all[f1 * 3 + d]);
      }
      bj[b * 3 + d] = sj;
      mean_j[d] += sj;
      for (int s = 0; s < n_species; ++s) {
        double sn = 0.0;
        for (int t = 0; t < tau_frames; ++t) {
          const size_t f0 = size_t(b * tau_frames + t);
          const size_t f1 = f0 + 1;
          sn += 0.5 * (n_all[(f0 * n_species + s) * 3 + d] + n_all[(f1 * n_species + s) * 3 + d]);
        }
        bn[size_t(b * 3 + d) * n_species + s] = sn;
        mean_n[size_t(s) * 3 + d] += sn;
      }
    }
  }
  for (int d = 0; d < 3; ++d) mean_j[d] /= double(n_blocks);
  for (double& v : mean_n) v /= double(n_blocks);
  for (int b = 0; b < n_blocks; ++b) {
    for (int d = 0; d < 3; ++d) {
      bj[b * 3 + d] -= mean_j[d];
      for (int s = 0; s < n_species; ++s)
        bn[size_t(b * 3 + d) * n_species + s] -= mean_n[size_t(s) * 3 + d];
    }
  }

  double j_var = 0.0;
  for (int i = 0; i < m; ++i) j_var += bj[i] * bj[i];
  res.kappa_raw = factor_scale * (j_var / double(m));

  if (!project_species) {
    res.rank = 0;
    res.kappa_proj = res.kappa_raw;
    return res;
  }

  std::vector<double> lnn(n_species * n_species, 0.0);
  std::vector<double> lnj(n_species, 0.0);
  for (int i = 0; i < m; ++i) {
    const double* ni = &bn[size_t(i) * n_species];
    const double ji = bj[i];
    for (int r = 0; r < n_species; ++r) {
      lnj[r] += ni[r] * ji;
      for (int c = 0; c < n_species; ++c) lnn[r * n_species + c] += ni[r] * ni[c];
    }
  }
  std::vector<double> a = lnn, eigvals, eigvecs;
  jacobi_eigen(n_species, a, eigvals, eigvecs);
  double max_eig = 0.0;
  for (double v : eigvals) if (v > max_eig) max_eig = v;
  const double tol = 1e-8 * max_eig;
  for (int k = 0; k < n_species; ++k) {
    if (eigvals[k] > tol) {
      ++res.rank;
      double dot = 0.0;
      for (int r = 0; r < n_species; ++r) dot += eigvecs[r * n_species + k] * lnj[r];
      const double scale = dot / eigvals[k];
      for (int r = 0; r < n_species; ++r) res.beta[r] += eigvecs[r * n_species + k] * scale;
    }
  }
  double proj_var = 0.0;
  for (int i = 0; i < m; ++i) {
    const double* ni = &bn[size_t(i) * n_species];
    double y = bj[i];
    for (int s = 0; s < n_species; ++s) y -= ni[s] * res.beta[s];
    proj_var += y * y;
  }
  res.kappa_proj = factor_scale * (proj_var / double(m));
  return res;
}

bool is_native_nep_batch_safe(const std::vector<std::string>& replay_lines, const Box& box)
{
  if (box.cpu_h[1] != 0.0 || box.cpu_h[2] != 0.0 || box.cpu_h[3] != 0.0 ||
      box.cpu_h[5] != 0.0 || box.cpu_h[6] != 0.0 || box.cpu_h[7] != 0.0)
    return false;
  int pot_count = 0;
  std::string pot_file;
  for (const auto& line : replay_lines) {
    const auto tokens = get_tokens_without_comments(line);
    if (tokens.empty()) continue;
    if (tokens[0] == "dftd3") return false;
    if (tokens[0] == "potential") {
      ++pot_count;
      if (tokens.size() != 2) return false;
      pot_file = tokens[1];
    }
  }
  if (pot_count != 1 || pot_file.empty()) return false;
  std::ifstream f(pot_file);
  if (!f) return false;
  std::string header;
  f >> header;
  return header == "nep4" || header == "nep4_zbl" || header == "nep4_charge1" ||
    header == "nep4_charge2" || header == "nep4_zbl_charge1" || header == "nep4_zbl_charge2";
}

size_t next_pow2(size_t x)
{
  size_t p = 1;
  while (p < x) p <<= 1;
  return p;
}

#ifndef USE_HIP
__global__ void gpu_qhc_power_spectrum(cufftDoubleComplex* spec, size_t count)
{
  const size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (k < count) {
    const double x = spec[k].x, y = spec[k].y;
    spec[k].x = x * x + y * y;
    spec[k].y = 0.0;
  }
}
#endif

void compute_hac_fft(
  const std::vector<double>& j_perp,
  int n_frames,
  int nc,
  std::vector<double>& hac_out)
{
  hac_out.assign(size_t(nc) * 3, 0.0);
  const size_t nfft = next_pow2(size_t(2) * size_t(n_frames));
  const size_t nspec = nfft / 2 + 1;
  if (nfft > INT_MAX) PRINT_INPUT_ERROR("QHC: HAC FFT size exceeds cuFFT limits.");
  double mean[3] = {0.0, 0.0, 0.0};
  for (int i = 0; i < n_frames; ++i)
    for (int d = 0; d < 3; ++d) mean[d] += j_perp[size_t(i) * 3 + d];
  for (int d = 0; d < 3; ++d) mean[d] /= double(n_frames);

#ifndef USE_HIP
  std::vector<double> buf(nfft, 0.0);
  double* d_in = nullptr;
  cufftDoubleComplex* d_spec = nullptr;
  CHECK(cudaMalloc(&d_in, sizeof(double) * nfft));
  CHECK(cudaMalloc(&d_spec, sizeof(cufftDoubleComplex) * nspec));
  cufftHandle fwd, inv;
  if (cufftPlan1d(&fwd, static_cast<int>(nfft), CUFFT_D2Z, 1) != CUFFT_SUCCESS ||
      cufftPlan1d(&inv, static_cast<int>(nfft), CUFFT_Z2D, 1) != CUFFT_SUCCESS)
    PRINT_INPUT_ERROR("QHC: cuFFT plan creation failed for HAC.");
  for (int d = 0; d < 3; ++d) {
    std::fill(buf.begin(), buf.end(), 0.0);
    for (int i = 0; i < n_frames; ++i) buf[i] = j_perp[size_t(i) * 3 + d] - mean[d];
    CHECK(cudaMemcpy(d_in, buf.data(), sizeof(double) * nfft, cudaMemcpyHostToDevice));
    if (cufftExecD2Z(fwd, d_in, d_spec) != CUFFT_SUCCESS)
      PRINT_INPUT_ERROR("QHC: forward HAC FFT failed.");
    gpu_qhc_power_spectrum<<<(nspec + 255) / 256, 256>>>(d_spec, nspec);
    GPU_CHECK_KERNEL
    if (cufftExecZ2D(inv, d_spec, d_in) != CUFFT_SUCCESS)
      PRINT_INPUT_ERROR("QHC: inverse HAC FFT failed.");
    CHECK(cudaMemcpy(buf.data(), d_in, sizeof(double) * nfft, cudaMemcpyDeviceToHost));
    const double inv_nfft = 1.0 / double(nfft);
    for (int lag = 0; lag < nc; ++lag)
      hac_out[size_t(lag) * 3 + d] = buf[lag] * inv_nfft / double(n_frames - lag);
  }
  if (cufftDestroy(fwd) != CUFFT_SUCCESS || cufftDestroy(inv) != CUFFT_SUCCESS)
    PRINT_INPUT_ERROR("QHC: HAC FFT cleanup failed.");
  CHECK(cudaFree(d_in));
  CHECK(cudaFree(d_spec));
#else
  for (int d = 0; d < 3; ++d) {
    for (int lag = 0; lag < nc; ++lag) {
      double s = 0.0;
      const int cnt = n_frames - lag;
      for (int i = 0; i < cnt; ++i)
        s += (j_perp[size_t(i) * 3 + d] - mean[d]) * (j_perp[size_t(i + lag) * 3 + d] - mean[d]);
      hac_out[size_t(lag) * 3 + d] = s / double(cnt);
    }
  }
#endif
}
} // namespace

QHC::QHC(const std::vector<std::string>& tokens)
{
  action_name = "compute_qhc";
  parse(tokens);
}

QHC::~QHC()
{
  release_buffers();
  cleanup_tmp_file();
}

void QHC::parse(const std::vector<std::string>& tokens)
{
  const int n = static_cast<int>(tokens.size());
  if (n < 4 || n > 8) {
    PRINT_INPUT_ERROR("compute_qhc expects interval Nc output_interval [half_width_fs] [save_stream] [temperature K].");
  }
  if (!is_valid_int(tokens[1].c_str(), &sample_interval) || sample_interval <= 0 ||
      !is_valid_int(tokens[2].c_str(), &Nc) || Nc <= 0 ||
      !is_valid_int(tokens[3].c_str(), &output_interval) || output_interval <= 0) {
    PRINT_INPUT_ERROR("compute_qhc interval, Nc, and output_interval must be positive integers.");
  }
  half_width_fs = 0;
  save_stream = false;
  bool have_width = false;
  for (int i = 4; i < n; ++i) {
    if (tokens[i] == "save_stream" && !save_stream) {
      save_stream = true;
    } else if (tokens[i] == "temperature" && explicit_temperature_ == 0.0 && i + 1 < n) {
      if (!is_valid_real(tokens[++i], &explicit_temperature_) || !std::isfinite(explicit_temperature_) || explicit_temperature_ <= 0.0)
        PRINT_INPUT_ERROR("QHC temperature must be finite and positive.");
    } else if (!have_width && is_valid_int(tokens[i].c_str(), &half_width_fs) && half_width_fs >= 0) {
      have_width = true;
    } else {
      PRINT_INPUT_ERROR("Invalid optional parameter in compute_qhc.");
    }
  }
}

void QHC::release_buffers()
{
  if (stage_host_) {
#ifndef USE_HIP
    cudaFreeHost(stage_host_);
#else
    std::free(stage_host_);
#endif
    stage_host_ = nullptr;
  }
}

void QHC::cleanup_tmp_file()
{
  if (tmp_centroid_file_) {
    std::fclose(tmp_centroid_file_);
    tmp_centroid_file_ = nullptr;
  }
}

void QHC::pre_run(
  const int number_of_steps,
  const double time_step,
  Integrate& integrate,
  std::vector<Group>& group,
  Atom& atom,
  Box& box,
  Force& /*force*/)
{
  groups_ = &group;
  n_atoms_ = atom.number_of_atoms;
  total_expected_frames_ = number_of_steps / sample_interval + 1;
  captured_frames_ = 0;
  staged_frames_ = 0;
  classical_unwrap_initialized_ = false;
  release_buffers();
  cleanup_tmp_file();
  ram_frames_.clear();

  const size_t frame_doubles = size_t(6) * size_t(n_atoms_);
  const size_t budget = size_t(QHC_MAX_RAM_BYTES) / size_t(simultaneous_);
  stage_frames_ = int(std::min(size_t(STAGE_FRAMES), std::max(size_t(1), budget / (2 * frame_doubles * sizeof(double)))));
  const size_t stage_doubles = size_t(stage_frames_) * frame_doubles;
  stage_gpu_.resize(stage_doubles);
  prev_q_gpu_.resize(size_t(3) * size_t(n_atoms_));

#ifndef USE_HIP
  CHECK(cudaHostAlloc(&stage_host_, stage_doubles * sizeof(double), cudaHostAllocDefault));
#else
  stage_host_ = static_cast<double*>(std::malloc(stage_doubles * sizeof(double)));
#endif

  const double total_bytes = double(total_expected_frames_) * double(frame_doubles) * sizeof(double);
  use_disk_ = total_bytes + double(stage_doubles * sizeof(double)) > double(budget);
  if (use_disk_) {
    tmp_centroid_file_ = std::tmpfile();
    if (!tmp_centroid_file_) PRINT_INPUT_ERROR("QHC: cannot create temporary centroid file.");
  } else {
    ram_frames_.reserve(size_t(total_expected_frames_) * frame_doubles);
  }

  capture_frame(integrate, box, atom);
  const bool nve = integrate.get_type() == EnsembleType::NVE;
  target_temperature_ = explicit_temperature_ > 0.0 ? explicit_temperature_ : default_temperature_;
  if (!nve) {
    if (default_temperature_ <= 0.0 && integrate.get_type() != EnsembleType::RPMD && integrate.get_type() != EnsembleType::TRPMD &&
        integrate.get_temperature1() != integrate.get_temperature2())
      PRINT_INPUT_ERROR("QHC requires a constant target temperature.");
    const double actual = default_temperature_ > 0.0 ? default_temperature_ : integrate.get_temperature2();
    if (explicit_temperature_ > 0.0 && std::abs(explicit_temperature_ - actual) > 1e-10 * std::max(1.0, std::abs(actual)))
      PRINT_INPUT_ERROR("QHC explicit temperature disagrees with ensemble temperature.");
    target_temperature_ = actual;
  }
  if (nve && target_temperature_ <= 0.0) {
    std::vector<double> mass(n_atoms_), velocity(size_t(3) * n_atoms_);
    atom.mass.copy_to_host(mass.data());
    CHECK(cudaMemcpy(velocity.data(), stage_gpu_.data() + size_t(3) * n_atoms_, velocity.size() * sizeof(double), cudaMemcpyDeviceToHost));
    double ke = 0.0;
    for (int i = 0; i < n_atoms_; ++i)
      for (int d = 0; d < 3; ++d) ke += 0.5 * mass[i] * velocity[size_t(d) * n_atoms_ + i] * velocity[size_t(d) * n_atoms_ + i];
    target_temperature_ = 2.0 * ke / (3.0 * n_atoms_ * K_B);
  }
  const double dt_fs = time_step * sample_interval * TIME_UNIT_CONVERSION;
  if (!std::isfinite(target_temperature_) || target_temperature_ <= 0.0 || !std::isfinite(dt_fs) || dt_fs <= 0.0)
    PRINT_INPUT_ERROR("QHC requires a positive finite temperature and timestep.");
  const double width = half_width_fs > 0 ? std::round(double(half_width_fs) / dt_fs) :
    std::ceil(12.5 * QHC_HBAR_EV_FS / (QHC_K_B_EV_K * target_temperature_ * dt_fs));
  if (!std::isfinite(width) || width >= QHC_FIR_GRID / 2)
    PRINT_INPUT_ERROR("QHC FIR half-width must be less than 32768 frames.");
  half_w_ = std::max(1, static_cast<int>(width));
}

void QHC::capture_frame(Integrate& integrate, Box& box, Atom& atom)
{
  const size_t frame_doubles = size_t(6) * size_t(n_atoms_);
  double* dst_q = stage_gpu_.data() + size_t(staged_frames_) * frame_doubles;
  double* dst_v = dst_q + size_t(3) * size_t(n_atoms_);
  const bool centroid = integrate.sample_pimd_centroid_qv(atom, dst_q, dst_v, box);
  if (packed_ && (centroid || offset_ < 0 || offset_ > packed_->number_of_atoms - n_atoms_))
    PRINT_INPUT_ERROR("QHC: invalid packed classical atom source.");
  const int stride = packed_ ? packed_->number_of_atoms : n_atoms_;
  const double* pos = packed_ ? packed_->position_per_atom.data() + offset_ : atom.position_per_atom.data();
  const double* vel = packed_ ? packed_->velocity_per_atom.data() + offset_ : atom.velocity_per_atom.data();
  gpu_qhc_unwrap_qv<<<(n_atoms_ + 127) / 128, 128>>>(
    n_atoms_, stride, box, classical_unwrap_initialized_ ? 1 : 0, !centroid,
    centroid ? dst_q : pos, centroid ? dst_v : vel,
    prev_q_gpu_.data(), dst_q, dst_v);
  GPU_CHECK_KERNEL
  classical_unwrap_initialized_ = true;
  ++staged_frames_;
  ++captured_frames_;
  if (staged_frames_ == stage_frames_) flush_stage();
}

void QHC::flush_stage()
{
  if (staged_frames_ <= 0) return;
  const size_t count = size_t(staged_frames_) * size_t(6) * size_t(n_atoms_);
  CHECK(cudaMemcpy(stage_host_, stage_gpu_.data(), count * sizeof(double), cudaMemcpyDeviceToHost));
  if (use_disk_) {
    if (std::fwrite(stage_host_, sizeof(double), count, tmp_centroid_file_) != count)
      PRINT_INPUT_ERROR("QHC: failed writing temporary centroid frames.");
  } else {
    ram_frames_.insert(ram_frames_.end(), stage_host_, stage_host_ + count);
  }
  staged_frames_ = 0;
}

void QHC::end_of_step(
  const int /*number_of_steps*/,
  int step,
  const int /*fixed_group*/,
  const int /*move_group*/,
  const double /*global_time*/,
  const double /*temperature*/,
  Integrate& integrate,
  Box& box,
  std::vector<Group>& /*group*/,
  GPU_Vector<double>& /*thermo*/,
  Atom& atom,
  Force& /*force*/)
{
  if ((step + 1) % sample_interval != 0) return;
  capture_frame(integrate, box, atom);
}

void QHC::post_run(
  Atom& atom,
  Box& box,
  Integrate& integrate,
  const int /*number_of_steps*/,
  const double time_step,
  const double temperature)
{
  flush_stage();
  if (use_disk_ && std::fflush(tmp_centroid_file_) != 0)
    PRINT_INPUT_ERROR("QHC: failed flushing temporary centroid file.");
  release_buffers();
  GPU_Vector<double>().swap(stage_gpu_);
  GPU_Vector<double>().swap(prev_q_gpu_);
  const double t_target = target_temperature_;
  const double dt_sample_nat = time_step * double(sample_interval);
  const double dt_sample_fs = dt_sample_nat * TIME_UNIT_CONVERSION;
  const int half_w = half_w_;

  const int nd_raw = captured_frames_;
  const int nd_valid = nd_raw - 2 * half_w;
  if (nd_valid < 2) {
    printf("QHC: warning - only %d raw frames captured for half-width %d frames; no QHC output will be written.\n",
      nd_raw, half_w);
    release_buffers();
    cleanup_tmp_file();
    return;
  }

  double fir_err = 0.0;
  std::vector<double> h_cpu = build_quantum_fir(t_target, dt_sample_fs, half_w, fir_err);
  GPU_Vector<double> h_gpu(h_cpu.size());
  h_gpu.copy_from_host(h_cpu.data());

  // Determine number of species and copy per-atom mass/type.
  std::vector<int> type_host(n_atoms_);
  atom.type.copy_to_host(type_host.data());
  int max_type = 0;
  for (int t : type_host) if (t > max_type) max_type = t;
  const int n_species = max_type + 1;
  const bool project_species = !type_host.empty() &&
    std::any_of(type_host.begin() + 1, type_host.end(), [&](int t) { return t != type_host[0]; });
  if (n_species > QHC_MAX_SPECIES) PRINT_INPUT_ERROR("QHC: too many species (>32).");

  // Choose native replay micro-batch width B.
  int batch = 1;
  const char* env_batch = std::getenv("GPUMD_QHC_REPLAY_BATCH");
  const bool batch_safe = use_wpe_ || is_native_nep_batch_safe(replay_lines_, box);
  if (env_batch != nullptr) {
    if (!is_valid_int(env_batch, &batch) || batch < 1)
      PRINT_INPUT_ERROR("GPUMD_QHC_REPLAY_BATCH must be a positive integer.");
    if (!batch_safe && batch > 1) batch = 1;
  } else if (batch_safe) {
    size_t free_mem = 0, total_mem = 0;
#ifndef USE_HIP
    if (cudaMemGetInfo(&free_mem, &total_mem) == cudaSuccess) {
      const int by_atoms = std::max(1, 16384 / std::max(1, n_atoms_));
      const size_t per_lane = 30ULL * 1024ULL * 1024ULL + 16384ULL * size_t(n_atoms_);
      const double fixed = double(2 * half_w) * 6.0 * n_atoms_ * sizeof(double) +
        double(nd_valid) * (3.0 + 3.0 * n_species) * sizeof(double);
      const double available_lanes = (0.35 * double(free_mem) - fixed) / double(per_lane);
      const int by_mem = static_cast<int>(std::max(1.0, std::min(16.0, available_lanes)));
      batch = std::max(1, std::min({by_atoms, by_mem, 16, nd_valid}));
    }
#endif
  }
  batch = std::min(batch, nd_valid);
  if (n_atoms_ <= 0 || batch > (INT_MAX / 9) / n_atoms_ || batch > INT_MAX - 2 * half_w || batch > 65535)
    PRINT_INPUT_ERROR("QHC replay batch exceeds integer or GPU grid limits.");
#ifndef USE_HIP
  {
    size_t free_mem = 0, total_mem = 0;
    if (cudaMemGetInfo(&free_mem, &total_mem) == cudaSuccess) {
      const double required = double(batch + 2 * half_w) * 6.0 * n_atoms_ * sizeof(double) +
        double(nd_valid) * (3.0 + 3.0 * n_species) * sizeof(double);
      if (required > double(free_mem)) PRINT_INPUT_ERROR("QHC replay ring and output streams exceed available GPU memory.");
    }
  }
#endif
#ifdef GPUMD_WPE_ENABLED
  if (use_wpe_ && batch > WPE_MAX_QUEUE_LANES)
    PRINT_INPUT_ERROR("QHC replay batch exceeds WPE queue capacity.");
#endif

  // Build synthetic RunInput for P=1 replay with per-atom virial enabled.
  std::vector<std::string> synth_lines = replay_lines_;
  if (synth_lines.empty()) PRINT_INPUT_ERROR("QHC: missing potential line for P=1 replay.");
  synth_lines.emplace_back("compute_hac 1 1 1");
  RunInput replay_input(synth_lines);

  Box replay_box = box;
  replay_box.batch_mode = (batch > 1);
  replay_box.native_force_batch = (batch > 1 && !use_wpe_);
  replay_box.virial_mode = 2;
  replay_box.batch_count = batch;
  replay_box.batch_sample_virial = true;
  replay_box.batch_pppm_total_only = false;
  replay_box.batch_report_energy = true;
  replay_box.skip_force_virial = false;
  replay_box.skip_force_energy = false;
  replay_box.skip_force = !use_wpe_;
  replay_box.batch_boxes_host = nullptr;
  replay_box.batch_boxes_device = nullptr;
  replay_box.batch_atom_lane = nullptr;
  replay_box.batch_lane_offsets_host = nullptr;
  replay_box.batch_lane_offsets_device = nullptr;

  const int n_rep = n_atoms_ * batch;
  std::vector<int> type_rep_host(n_rep);
  for (int b = 0; b < batch; ++b)
    std::copy(type_host.begin(), type_host.end(), type_rep_host.begin() + size_t(b) * n_atoms_);
  GPU_Vector<int> type_rep_dev(n_rep);
  type_rep_dev.copy_from_host(type_rep_host.data());
  std::vector<Group> empty_groups;

  Force replay_force;
  replay_force.set_temperature_range(integrate.get_temperature2(), integrate.get_temperature2(), 1);
#ifdef GPUMD_WPE_ENABLED
  replay_force.set_nve_batch_native(!use_wpe_);
#endif
  for (const auto& line : replay_input.lines()) {
    if (!line.tokens.empty() && line.tokens[0] == "potential") {
      std::vector<std::string> tokens = line.tokens;
      if (tokens.size() >= 2) tokens[1] = get_compact_nep_filename(tokens[1]);
      replay_force.parse_potential(tokens, replay_box, n_rep, replay_input);
    } else if (line.tokens.size() >= 2 && line.tokens[0] == "dump_observer") {
      replay_force.set_multiple_potentials_mode(line.tokens[1]);
    }
  }
#ifdef GPUMD_WPE_ENABLED
  if (use_wpe_) {
    for (const auto& line : replay_input.lines()) {
      if (!line.tokens.empty() && (line.tokens[0] == "potential" || line.tokens[0] == "kspace")) {
        std::vector<std::string> tokens = line.tokens;
        if (tokens.size() >= 2 && tokens[0] == "potential")
          tokens[1] = get_compact_nep_filename(tokens[1]);
        replay_force.wpe_process_command(tokens, n_rep, replay_box, false, true);
      }
    }
    replay_force.wpe_process_command({"ensemble", "nve"}, n_rep, replay_box, false, true);
    replay_force.wpe_process_command({"compute_hac", "1", "1", "1"}, n_rep, replay_box, false, true);
    replay_force.wpe_process_command({"run", "1"}, n_rep, replay_box, false, true);
  }
#endif

  GPU_Vector<double> y_dev(size_t(3) * n_rep);
  GPU_Vector<double> u_dev(size_t(3) * n_rep);
  GPU_Vector<double> pe_dev(n_rep);
  GPU_Vector<double> f_dev(size_t(3) * n_rep);
  GPU_Vector<double> vir_dev(size_t(9) * n_rep);
  GPU_Vector<double> j_all_dev(size_t(nd_valid) * 3);
  GPU_Vector<double> n_all_dev(size_t(nd_valid) * size_t(n_species) * 3);

  const int ring_frames = batch + 2 * half_w;
  const size_t frame_doubles = size_t(6) * size_t(n_atoms_);
  GPU_Vector<double> ring_dev(size_t(ring_frames) * frame_doubles);
  std::vector<double> upload_buf;
  if (use_disk_) upload_buf.resize(size_t(batch + 2 * half_w) * frame_doubles);
  if (use_disk_ && std::fseek(tmp_centroid_file_, 0, SEEK_SET) != 0)
    PRINT_INPUT_ERROR("QHC: seek failed on temporary centroid file.");
  int disk_next_frame = 0;

  auto upload_range = [&](int raw_start, int count, int dst_ring_slot) {
    const int first = std::min(count, ring_frames - dst_ring_slot);
    const int second = count - first;
    const double* src = nullptr;
    if (use_disk_) {
      if (raw_start != disk_next_frame) PRINT_INPUT_ERROR("QHC: nonsequential temporary frame read.");
      const size_t total = size_t(count) * frame_doubles;
      if (std::fread(upload_buf.data(), sizeof(double), total, tmp_centroid_file_) != total)
        PRINT_INPUT_ERROR("QHC: read failed on temporary centroid file.");
      disk_next_frame += count;
      src = upload_buf.data();
    } else {
      src = ram_frames_.data() + size_t(raw_start) * frame_doubles;
    }
    CHECK(cudaMemcpy(ring_dev.data() + size_t(dst_ring_slot) * frame_doubles,
      src, size_t(first) * frame_doubles * sizeof(double), cudaMemcpyHostToDevice));
    if (second > 0) {
      CHECK(cudaMemcpy(ring_dev.data(), src + size_t(first) * frame_doubles,
        size_t(second) * frame_doubles * sizeof(double), cudaMemcpyHostToDevice));
    }
  };

  CHECK(gpuDeviceSynchronize());
  const auto t_replay_start = std::chrono::steady_clock::now();

  // Prime the sliding-window ring with [0, ring_frames).
  upload_range(0, ring_frames, 0);
  int ring_base = 0;
  int ring_raw_start = 0;

  for (int start = 0; start < nd_valid; start += batch) {
    const int active = std::min(batch, nd_valid - start);
    if (start > 0) {
      const int adv = (start + active + 2 * half_w) - (ring_raw_start + ring_frames);
      if (adv > 0) {
        upload_range(ring_raw_start + ring_frames, adv, ring_base);
        ring_base = (ring_base + adv) % ring_frames;
        ring_raw_start += adv;
      }
    }
    const int center_base = (ring_base + (start - ring_raw_start) + half_w) % ring_frames;

    gpu_qhc_fir_filter<<<(n_rep + 255) / 256, 256>>>(
      n_atoms_, batch, half_w, ring_frames, center_base,
      ring_dev.data(), h_gpu.data(), y_dev.data(), u_dev.data(), active);
    GPU_CHECK_KERNEL

    gpu_qhc_species_current<<<dim3(3, active), 128>>>(
      n_atoms_, batch, active, n_species, start,
      atom.type.data(), u_dev.data(), n_all_dev.data());
    GPU_CHECK_KERNEL

    replay_force.compute(replay_box, y_dev, type_rep_dev, batch == 1 ? *groups_ : empty_groups, pe_dev, f_dev, vir_dev);

    gpu_qhc_reduce_hardy<<<dim3(3, active), 256>>>(
      n_atoms_, batch, active, start,
      atom.mass.data(), pe_dev.data(), vir_dev.data(), u_dev.data(), j_all_dev.data());
    GPU_CHECK_KERNEL
  }

  CHECK(gpuDeviceSynchronize());
  replay_force.finalize();
  const double replay_seconds =
    std::chrono::duration<double>(std::chrono::steady_clock::now() - t_replay_start).count();

  std::vector<double> j_all(size_t(nd_valid) * 3);
  std::vector<double> n_all(size_t(nd_valid) * size_t(n_species) * 3);
  j_all_dev.copy_to_host(j_all.data());
  n_all_dev.copy_to_host(n_all.data());

  // Release heavy raw storage immediately.
  ram_frames_.clear();
  ram_frames_.shrink_to_fit();
  release_buffers();
  cleanup_tmp_file();

  // Multi-block Einstein-Helfand Schur projection.
  const double vol = box.get_volume();
  const double gk_prefactor = KAPPA_UNIT_CONVERSION / (K_B * t_target * t_target * vol);
  const std::vector<double> tau_ps_grid = {0.5, 1.0, 2.0, 4.0, 5.0};

  struct BlockRow { double nominal_ps; int frames; int blocks; SchurResult r; };
  std::vector<BlockRow> block_rows;
  for (double tau_ps : tau_ps_grid) {
    const int tau_frames = std::max(1, static_cast<int>(std::llround(tau_ps * 1000.0 / dt_sample_fs)));
    const int n_blocks = (nd_valid - 1) / tau_frames;
    if (n_blocks < 2) continue;
    const double scale = gk_prefactor * dt_sample_nat / (2.0 * double(tau_frames));
    block_rows.push_back({tau_ps, tau_frames, n_blocks, compute_schur(j_all, n_all, nd_valid, n_species, project_species, tau_frames, scale)});
  }

  // Reference projection coefficients for GK curve (prefer 1.0 ps, else largest available block, else frame-level).
  SchurResult ref_schur;
  int projection_frames = 0;
  if (!block_rows.empty()) {
    size_t best = 0;
    double best_dist = 1e9;
    for (size_t i = 0; i < block_rows.size(); ++i) {
      const double dist = std::abs(block_rows[i].nominal_ps - 1.0);
      if (dist < best_dist) { best_dist = dist; best = i; }
    }
    ref_schur = block_rows[best].r;
    projection_frames = block_rows[best].frames;
  } else {
    const int tau_f = std::max(1, (nd_valid - 1) / 4);
    const double scale = gk_prefactor * dt_sample_nat / (2.0 * double(tau_f));
    ref_schur = compute_schur(j_all, n_all, nd_valid, n_species, project_species, tau_f, scale);
    projection_frames = tau_f;
    printf("QHC: no standard projection blocks fit; using %d-frame fallback.\n", tau_f);
  }

  std::vector<double> j_perp(size_t(nd_valid) * 3, 0.0);
  for (int i = 0; i < nd_valid; ++i) {
    for (int d = 0; d < 3; ++d) {
      double val = j_all[size_t(i) * 3 + d];
      for (int s = 0; s < n_species; ++s)
        val -= n_all[(size_t(i) * n_species + s) * 3 + d] * ref_schur.beta[s];
      j_perp[size_t(i) * 3 + d] = val;
    }
  }

  const int nc_eff = std::min(Nc, nd_valid);
  std::vector<double> hac;
  compute_hac_fft(j_perp, nd_valid, nc_eff, hac);

  int segment = 1;
  std::string stem;
  for (;;) {
    stem = suffix_ + (segment == 1 ? "" : "_" + std::to_string(segment));
    std::ifstream a(output_directory_ + "qhc" + stem + ".out", std::ios::binary);
    std::ifstream b(output_directory_ + "qhc_blocks" + stem + ".out", std::ios::binary);
    std::ifstream c(output_directory_ + "qhc_stream" + stem + ".bin", std::ios::binary);
    if (!a && !b && !c) break;
    ++segment;
  }
  const std::string qhc_path = output_directory_ + "qhc" + stem + ".out";
  FILE* fq = std::fopen(qhc_path.c_str(), "wx");
  if (!fq) PRINT_INPUT_ERROR("QHC: cannot exclusively create output file.");
  fprintf(fq, "# compute_qhc_version 1\n");
  fprintf(fq, "# replay_backend %s\n", use_wpe_ ? "wpe" : "native");
  fprintf(fq, "# raw_storage %s\n", use_disk_ ? "disk" : "ram");
  fprintf(fq, "# projection_block_frames %d\n", projection_frames);
  fprintf(fq, "# temperature_K %.17g\n", t_target);
  fprintf(fq, "# volume_A3 %.17g\n", vol);
  fprintf(fq, "# dt_sample_fs %.17g\n", dt_sample_fs);
  fprintf(fq, "# half_width_frames %d\n", half_w);
  fprintf(fq, "# half_width_fs %.17g\n", half_w * dt_sample_fs);
  fprintf(fq, "# fir_max_abs_err %.6e\n", fir_err);
  fprintf(fq, "# valid_frames %d\n", nd_valid);
  fprintf(fq, "# species_count %d\n", n_species);
  fprintf(fq, "# effective_rank %d\n", ref_schur.rank);
  fprintf(fq, "# beta_species");
  for (double b : ref_schur.beta) fprintf(fq, " %.17g", b);
  fprintf(fq, "\n# replay_batch_width %d\n", batch);
  fprintf(fq, "# replay_seconds %.6f\n", replay_seconds);
  fprintf(fq, "# replay_configs_per_s %.2f\n", double(nd_valid) / std::max(replay_seconds, 1e-9));
  fprintf(fq, "# t_ps hac_x hac_y hac_z rtc_x rtc_y rtc_z rtc_iso\n");

  std::vector<double> rtc(size_t(nc_eff) * 3, 0.0);
  const double dt_factor = dt_sample_nat * 0.5 * gk_prefactor;
  for (int lag = 1; lag < nc_eff; ++lag) {
    for (int d = 0; d < 3; ++d) {
      rtc[size_t(lag) * 3 + d] = rtc[size_t(lag - 1) * 3 + d] +
        dt_factor * (hac[size_t(lag - 1) * 3 + d] + hac[size_t(lag) * 3 + d]);
    }
  }
  for (int lag = 0; lag < nc_eff; lag += output_interval) {
    const int stop = std::min(nc_eff, lag + output_interval);
    const int cnt = stop - lag;
    double ha[3] = {0.0, 0.0, 0.0}, ra[3] = {0.0, 0.0, 0.0};
    for (int k = lag; k < stop; ++k) {
      for (int d = 0; d < 3; ++d) {
        ha[d] += hac[size_t(k) * 3 + d];
        ra[d] += rtc[size_t(k) * 3 + d];
      }
    }
    const double inv = 1.0 / double(cnt);
    const double t_ps = double(lag + stop - 1) * 0.5 * dt_sample_fs * 1e-3;
    const double iso = (ra[0] + ra[1] + ra[2]) * inv / 3.0;
    fprintf(fq, "%.8f %.12e %.12e %.12e %.12e %.12e %.12e %.12e\n",
      t_ps, ha[0] * inv, ha[1] * inv, ha[2] * inv,
      ra[0] * inv, ra[1] * inv, ra[2] * inv, iso);
  }
  const bool q_failed = std::ferror(fq) != 0;
  if (std::fclose(fq) != 0 || q_failed) PRINT_INPUT_ERROR("QHC: failed writing output file.");

  // Write qhc_blocks.out
  const std::string blk_path = output_directory_ + "qhc_blocks" + stem + ".out";
  FILE* fb = std::fopen(blk_path.c_str(), "wx");
  if (!fb) PRINT_INPUT_ERROR("QHC: cannot exclusively create blocks file.");
  fprintf(fb, "# tau_ps blocks rank kappa_J0_projected kappa_J0_unprojected\n");
  for (const auto& row : block_rows) {
    fprintf(fb, "%.12g %d %d %.12e %.12e\n",
      row.frames * dt_sample_fs / 1000.0, row.blocks, row.r.rank, row.r.kappa_proj, row.r.kappa_raw);
  }
  const bool b_failed = std::ferror(fb) != 0;
  if (std::fclose(fb) != 0 || b_failed) PRINT_INPUT_ERROR("QHC: failed writing blocks file.");

  // Write optional compact binary stream qhc_stream.bin
  if (save_stream) {
    const std::string st_path = output_directory_ + "qhc_stream" + stem + ".bin";
    FILE* fs = std::fopen(st_path.c_str(), "wbx");
    if (!fs) PRINT_INPUT_ERROR("QHC: cannot exclusively create stream file.");
    const char magic[4] = {'Q', 'H', 'C', '1'};
    const int32_t header_i[4] = {1, nd_valid, n_species, half_w};
    const double header_d[3] = {dt_sample_fs, t_target, vol};
    std::fwrite(magic, 1, 4, fs);
    std::fwrite(header_i, sizeof(int32_t), 4, fs);
    std::fwrite(header_d, sizeof(double), 3, fs);
    for (int i = 0; i < nd_valid; ++i) {
      std::fwrite(&j_all[size_t(i) * 3], sizeof(double), 3, fs);
      std::fwrite(&n_all[size_t(i) * size_t(n_species) * 3], sizeof(double), size_t(n_species) * 3, fs);
    }
    const bool failed = std::ferror(fs) != 0;
    if (std::fclose(fs) != 0 || failed) PRINT_INPUT_ERROR("QHC: failed writing stream.");
  }

  printf("    QHC replay finished: %d valid frames, B=%d, %.2f s (%.1f configs/s), FIR err=%.2e, rank=%d\n",
    nd_valid, batch, replay_seconds, double(nd_valid) / std::max(replay_seconds, 1e-9), fir_err, ref_schur.rank);
}
