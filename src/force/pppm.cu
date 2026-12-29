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
The k-space part of the PPPM method.
------------------------------------------------------------------------------*/

#include "pppm.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace{

constexpr int max_mesh_points = 512 * 512 * 512;

bool is_good_K(int n)
{
  const int primes[4] = {2, 3, 5, 7};
  for (int p : primes) {
    while (n % p == 0) {
      n /= p;
    }
  }
  return n == 1;
}

int get_best_K(const double required)
{
  int n = static_cast<int>(std::ceil(std::fmin(required, max_mesh_points)));
  if (n < 16) {
    n = 16;
  }
  if (n % 2 != 0) {
    ++n;
  }
  while (!is_good_K(n)) {
    n += 2;
  }
  return n;
}

__constant__ float sinc_coeff[6] = {1.0f, -1.6666667e-1f, 8.3333333e-3f, -1.9841270e-4f, 2.7557319e-6f, -2.5052108e-8f};
__constant__ float G_coeff[5] = {1.0000000e+00f, -1.6666667e+00f, 7.7777778e-01f, -8.9947090e-02f, 7.0546737e-04f};
__constant__ float W_coeff[5][5] = {
  {2.6041667e-03f, -2.0833333e-02f, 6.2500000e-02f, -8.3333333e-02f, 4.1666667e-02f},
  {1.9791667e-01f, -4.5833333e-01f, 2.5000000e-01f, 1.6666667e-01f, -1.6666667e-01f},
  {5.9895833e-01f, 0.0000000e+00f, -6.2500000e-01f, 0.0000000e+00f, 2.5000000e-01f},
  {1.9791667e-01f, 4.5833333e-01f, 2.5000000e-01f, -1.6666667e-01f, -1.6666667e-01f},
  {2.6041667e-03f, 2.0833333e-02f, 6.2500000e-02f, 8.3333333e-02f, 4.1666667e-02f}
};

__device__ inline float sinc(const float x)
{
  float y = 0.0f;
  if (x * x <= 1.0f) {
    float term = 1.0f;
    for (int i = 0; i < 6; ++i) {
      y += sinc_coeff[i] * term;
      term *= x * x;
    }
  } else {
    y = sin(x) / x;
  }
  return y;
}

void __global__ find_k_and_G_opt(
  const PPPM::Para para,
  float* g_kx,
  float* g_ky,
  float* g_kz,
  float* g_G)
{
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < para.K0K1K2) {
    int nk[3];
    nk[2] = n / para.K0K1;
    nk[1] = (n - nk[2] * para.K0K1) / para.K[0];
    nk[0] = n % para.K[0];

    // Eqs. (2.25) and (2.26) in V. Ballenegger, J. J. Cerda, and C. Holm, JCTC 8, 936 (2012)
    float denominator[3] = {0.0f};
    for (int d = 0; d < 3; ++d) {
      if (nk[d] >= para.K_half[d]) {
        nk[d] -= para.K[d];
      }
      float t = sin(0.5f * para.two_pi_over_K[d] * nk[d]);
      t *= t;
      t = (((G_coeff[4] * t + G_coeff[3]) * t + G_coeff[2]) * t + G_coeff[1]) * t + G_coeff[0];
      denominator[d] = t * t;
    }
    const float kx = nk[0] * para.b[0][0] + nk[1] * para.b[1][0] + nk[2] * para.b[2][0];
    const float ky = nk[0] * para.b[0][1] + nk[1] * para.b[1][1] + nk[2] * para.b[2][1];
    const float kz = nk[0] * para.b[0][2] + nk[1] * para.b[1][2] + nk[2] * para.b[2][2];
    g_kx[n] = kx;
    g_ky[n] = ky;
    g_kz[n] = kz;
    const float ksq = kx * kx + ky * ky + kz * kz;

    // Eqs. (2.21) and (2.25) in V. Ballenegger, J. J. Cerda, and C. Holm, JCTC 8, 936 (2012)
    float numerator = sinc(0.5f * para.two_pi_over_K[0] * nk[0]);
    numerator *= sinc(0.5f * para.two_pi_over_K[1] * nk[1]);
    numerator *= sinc(0.5f * para.two_pi_over_K[2] * nk[2]);
    numerator = numerator * numerator * numerator * numerator * numerator;
    numerator *= numerator;

    // Eqs. (2.25) in V. Ballenegger, J. J. Cerda, and C. Holm, JCTC 8, 936 (2012)
    if (ksq == 0.0f) {
      g_G[n] = 0.0f;
    } else {
      float G_opt = numerator * para.two_pi_over_V / ksq * exp(-ksq * para.alpha_factor);
      G_opt /= denominator[0] * denominator[1] * denominator[2];
      g_G[n] = G_opt;
    }
  }
}

void __global__ set_mesh_to_zero(const PPPM::Para para, gpufftComplex* g_mesh)
{
  g_mesh += size_t(blockIdx.y) * para.K0K1K2;
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < para.K0K1K2) {
    g_mesh[n].x = 0.0f;
    g_mesh[n].y = 0.0f;
  }
}

__device__ inline int get_index_within_mesh(const int K, const int n)
{
  int y = n;
  if (n >= K) {
    y = n - K;
  } else if (n < 0) {
    y = n + K;
  }
  if (y < 0 || y >= K) {
    y %= K;
    if (y < 0) y += K;
  }
  return y;
}

__global__ void find_mesh(
  const int N1,
  const int N2,
  const PPPM::Para para,
  const Box box,
  const float* g_charge,
  const double* g_x,
  const double* g_y,
  const double* g_z,
  gpufftComplex* g_mesh)
{
  const int lane_size = (N2 - N1) / box.batch_count;
  const int n = blockIdx.x * blockDim.x + threadIdx.x + N1 + blockIdx.y * lane_size;
  g_mesh += size_t(blockIdx.y) * para.K0K1K2;
  if (n < N1 + (blockIdx.y + 1) * lane_size) {
    const double x = g_x[n];
    const double y = g_y[n];
    const double z = g_z[n];
    const float q = g_charge[n];
    const float sx = (box.cpu_h[9] * x + box.cpu_h[10] * y + box.cpu_h[11] * z) * para.K[0];
    const float sy = (box.cpu_h[12] * x + box.cpu_h[13] * y + box.cpu_h[14] * z) * para.K[1];
    const float sz = (box.cpu_h[15] * x + box.cpu_h[16] * y + box.cpu_h[17] * z) * para.K[2];
    const int ix = int(sx + 0.5f); // can be 0, ..., K[0]
    const int iy = int(sy + 0.5f); // can be 0, ..., K[1]
    const int iz = int(sz + 0.5f); // can be 0, ..., K[2]
    const float dx = sx - ix; // (-0.5, 0.5)
    const float dy = sy - iy; // (-0.5, 0.5)
    const float dz = sz - iz; // (-0.5, 0.5)
    // Appendix E in M. Deserno and C. Holm, JCP 109, 7678 (1998)
    float Wx[5] = {0.0f};
    float Wy[5] = {0.0f};
    float Wz[5] = {0.0f};
    for (int d = 0; d < 5; ++d) {
      Wx[d] = (((W_coeff[d][4] * dx + W_coeff[d][3]) * dx + W_coeff[d][2]) * dx + W_coeff[d][1]) * dx + W_coeff[d][0];
      Wy[d] = (((W_coeff[d][4] * dy + W_coeff[d][3]) * dy + W_coeff[d][2]) * dy + W_coeff[d][1]) * dy + W_coeff[d][0];
      Wz[d] = (((W_coeff[d][4] * dz + W_coeff[d][3]) * dz + W_coeff[d][2]) * dz + W_coeff[d][1]) * dz + W_coeff[d][0];
    }
    for (int n0 = -2; n0 <= 2; ++n0) {
      const int neighbor0 = get_index_within_mesh(para.K[0], ix + n0);  // can be 0, ..., K[0]-1
      for (int n1 = -2; n1 <= 2; ++n1) {
        const int neighbor1 = get_index_within_mesh(para.K[1], iy + n1);  // can be 0, ..., K[1]-1
        for (int n2 = -2; n2 <= 2; ++n2) {
          const int neighbor2 = get_index_within_mesh(para.K[2], iz + n2);  // can be 0, ..., K[2]-1
          const int neighbor012 = neighbor0 + para.K[0] * (neighbor1 + para.K[1] * neighbor2);
          const float W = Wx[n0 + 2] * Wy[n1 + 2] * Wz[n2 + 2];
          atomicAdd(&g_mesh[neighbor012].x, q * W);
        }
      }
    }
  }
}

__device__ inline void write_mesh_virial(const PPPM::Para para, const int n,
  const float kx, const float ky, const float kz, const float G, const gpufftComplex S,
  gpufftComplex* g_mesh_virial_xx, gpufftComplex* g_mesh_virial_yy,
  gpufftComplex* g_mesh_virial_zz, gpufftComplex* g_mesh_virial_xy,
  gpufftComplex* g_mesh_virial_yz, gpufftComplex* g_mesh_virial_zx)
{
  const float ksq = kx * kx + ky * ky + kz * kz;
  if (ksq != 0.0f) {
    const float alpha_k_factor = 2.0f * para.alpha_factor + 2.0f / ksq;
    const float GSx = G * S.x;
    const float GSy = G * S.y;
    float B = 1.0f - alpha_k_factor * kx * kx;
    g_mesh_virial_xx[n] = {B * GSx, B * GSy};
    B = 1.0f - alpha_k_factor * ky * ky;
    g_mesh_virial_yy[n] = {B * GSx, B * GSy};
    B = 1.0f - alpha_k_factor * kz * kz;
    g_mesh_virial_zz[n] = {B * GSx, B * GSy};
    B = -alpha_k_factor * kx * ky;
    g_mesh_virial_xy[n] = {B * GSx, B * GSy};
    B = -alpha_k_factor * ky * kz;
    g_mesh_virial_yz[n] = {B * GSx, B * GSy};
    B = -alpha_k_factor * kz * kx;
    g_mesh_virial_zx[n] = {B * GSx, B * GSy};
  } else {
    // The k = 0 mode must be reset explicitly because mesh_virial is reused in-place
    // across steps and later overwritten by inverse FFT output.
    g_mesh_virial_xx[n] = {0.0f, 0.0f};
    g_mesh_virial_yy[n] = {0.0f, 0.0f};
    g_mesh_virial_zz[n] = {0.0f, 0.0f};
    g_mesh_virial_xy[n] = {0.0f, 0.0f};
    g_mesh_virial_yz[n] = {0.0f, 0.0f};
    g_mesh_virial_zx[n] = {0.0f, 0.0f};
  }
}

void __global__ ik_times_mesh_times_G(
  const PPPM::Para para,
  const float* g_kx,
  const float* g_ky,
  const float* g_kz,
  const float* g_G,
  const gpufftComplex* g_mesh_fft,
  gpufftComplex* g_mesh_G,
  gpufftComplex* g_mesh_fft_x,
  gpufftComplex* g_mesh_fft_y,
  gpufftComplex* g_mesh_fft_z)
{
  g_mesh_fft += size_t(blockIdx.y) * para.K0K1K2;
  g_mesh_G += size_t(blockIdx.y) * para.K0K1K2;
  g_mesh_fft_x += size_t(blockIdx.y) * para.K0K1K2;
  g_mesh_fft_y += size_t(blockIdx.y) * para.K0K1K2;
  g_mesh_fft_z += size_t(blockIdx.y) * para.K0K1K2;
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < para.K0K1K2) {
    const float kx = g_kx[n];
    const float ky = g_ky[n];
    const float kz = g_kz[n];
    const float G = g_G[n];
    gpufftComplex mesh_fft = g_mesh_fft[n];
    g_mesh_G[n] = {mesh_fft.x * G, mesh_fft.y * G};
    g_mesh_fft_x[n] = {mesh_fft.y * kx * G, -mesh_fft.x * kx * G};
    g_mesh_fft_y[n] = {mesh_fft.y * ky * G, -mesh_fft.x * ky * G};
    g_mesh_fft_z[n] = {mesh_fft.y * kz * G, -mesh_fft.x * kz * G};

  }
}

void __global__ find_mesh_virial(
  const PPPM::Para para,
  const float* g_kx,
  const float* g_ky,
  const float* g_kz,
  const float* g_G,
  const gpufftComplex* g_S,
  gpufftComplex* g_mesh_virial_xx,
  gpufftComplex* g_mesh_virial_yy,
  gpufftComplex* g_mesh_virial_zz,
  gpufftComplex* g_mesh_virial_xy,
  gpufftComplex* g_mesh_virial_yz,
  gpufftComplex* g_mesh_virial_zx)
{
  g_S += size_t(blockIdx.y) * para.K0K1K2;
  g_mesh_virial_xx += size_t(blockIdx.y) * para.K0K1K2;
  g_mesh_virial_yy += size_t(blockIdx.y) * para.K0K1K2;
  g_mesh_virial_zz += size_t(blockIdx.y) * para.K0K1K2;
  g_mesh_virial_xy += size_t(blockIdx.y) * para.K0K1K2;
  g_mesh_virial_yz += size_t(blockIdx.y) * para.K0K1K2;
  g_mesh_virial_zx += size_t(blockIdx.y) * para.K0K1K2;
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < para.K0K1K2) {
    const float kx = g_kx[n];
    const float ky = g_ky[n];
    const float kz = g_kz[n];
    write_mesh_virial(para, n, kx, ky, kz, g_G[n], g_S[n],
      g_mesh_virial_xx, g_mesh_virial_yy, g_mesh_virial_zz,
      g_mesh_virial_xy, g_mesh_virial_yz, g_mesh_virial_zx);
  }
}

__global__ void find_force_from_field(
  const int N1,
  const int N2,
  const PPPM::Para para,
  const Box box,
  const float* g_charge,
  const double* g_x,
  const double* g_y,
  const double* g_z,
  const gpufftComplex* g_mesh_G,
  const gpufftComplex* g_mesh_fft_x_ifft,
  const gpufftComplex* g_mesh_fft_y_ifft,
  const gpufftComplex* g_mesh_fft_z_ifft,
  float* g_D_real,
  double* g_fx,
  double* g_fy,
  double* g_fz,
  double* g_pe)
{
  const int lane_size = (N2 - N1) / box.batch_count;
  const int n = blockIdx.x * blockDim.x + threadIdx.x + N1 + blockIdx.y * lane_size;
  g_mesh_G += size_t(blockIdx.y) * para.K0K1K2;
  g_mesh_fft_x_ifft += size_t(blockIdx.y) * para.K0K1K2;
  g_mesh_fft_y_ifft += size_t(blockIdx.y) * para.K0K1K2;
  g_mesh_fft_z_ifft += size_t(blockIdx.y) * para.K0K1K2;
  if (n < N1 + (blockIdx.y + 1) * lane_size) {
    const double x = g_x[n];
    const double y = g_y[n];
    const double z = g_z[n];
    const float q = K_C_SP * g_charge[n] * 2.0f;
    const float sx = (box.cpu_h[9] * x + box.cpu_h[10] * y + box.cpu_h[11] * z) * para.K[0];
    const float sy = (box.cpu_h[12] * x + box.cpu_h[13] * y + box.cpu_h[14] * z) * para.K[1];
    const float sz = (box.cpu_h[15] * x + box.cpu_h[16] * y + box.cpu_h[17] * z) * para.K[2];
    const int ix = int(sx + 0.5f); // can be 0, ..., K[0]
    const int iy = int(sy + 0.5f); // can be 0, ..., K[1]
    const int iz = int(sz + 0.5f); // can be 0, ..., K[2]
    const float dx = sx - ix; // (-0.5, 0.5)
    const float dy = sy - iy; // (-0.5, 0.5)
    const float dz = sz - iz; // (-0.5, 0.5)
    // Appendix E in M. Deserno and C. Holm, JCP 109, 7678 (1998)
    float Wx[5] = {0.0f};
    float Wy[5] = {0.0f};
    float Wz[5] = {0.0f};
    for (int d = 0; d < 5; ++d) {
      Wx[d] = (((W_coeff[d][4] * dx + W_coeff[d][3]) * dx + W_coeff[d][2]) * dx + W_coeff[d][1]) * dx + W_coeff[d][0];
      Wy[d] = (((W_coeff[d][4] * dy + W_coeff[d][3]) * dy + W_coeff[d][2]) * dy + W_coeff[d][1]) * dy + W_coeff[d][0];
      Wz[d] = (((W_coeff[d][4] * dz + W_coeff[d][3]) * dz + W_coeff[d][2]) * dz + W_coeff[d][1]) * dz + W_coeff[d][0];
    }
    float D_real = 0.0f;
    float E[3] = {0.0f, 0.0f, 0.0f};
    for (int n0 = -2; n0 <= 2; ++n0) {
      const int neighbor0 = get_index_within_mesh(para.K[0], ix + n0);  // can be 0, ..., K[0]-1
      for (int n1 = -2; n1 <= 2; ++n1) {
        const int neighbor1 = get_index_within_mesh(para.K[1], iy + n1);  // can be 0, ..., K[1]-1
        for (int n2 = -2; n2 <= 2; ++n2) {
          const int neighbor2 = get_index_within_mesh(para.K[2], iz + n2);  // can be 0, ..., K[2]-1
          const int neighbor012 = neighbor0 + para.K[0] * (neighbor1 + para.K[1] * neighbor2);
          const float W = Wx[n0 + 2] * Wy[n1 + 2] * Wz[n2 + 2];
          D_real += W * g_mesh_G[neighbor012].x;
          E[0] += W * g_mesh_fft_x_ifft[neighbor012].x;
          E[1] += W * g_mesh_fft_y_ifft[neighbor012].x;
          E[2] += W * g_mesh_fft_z_ifft[neighbor012].x;
        }
      }
    }
    g_D_real[n] = 2.0f * K_C_SP * D_real;
    if (g_pe) g_pe[n] += (K_C_SP * g_charge[n]) * D_real;
    g_fx[n] += q * E[0];
    g_fy[n] += q * E[1];
    g_fz[n] += q * E[2];
  } 
}

// H(A)(k)=(A(k)+conj(A(-k)))/2. IFFT(H(A)+i H(B)) = Re(ifft(A))+i Re(ifft(B)).
// Project the *discrete* fields, including Nyquist planes and self-paired modes.
__device__ inline void ten_fields(
  const PPPM::Para& p, float x, float y, float z, float g, gpufftComplex s, gpufftComplex* h)
{
  h[0] = {s.x * g, s.y * g};
  h[1] = {s.y * x * g, -s.x * x * g};
  h[2] = {s.y * y * g, -s.x * y * g};
  h[3] = {s.y * z * g, -s.x * z * g};
  write_mesh_virial(p, 0, x, y, z, g, s, h + 4, h + 5, h + 6, h + 7, h + 8, h + 9);
}

__global__ void pack_fields(
  const PPPM::Para p, const float* x, const float* y, const float* z,
  const float* g, const gpufftComplex* s, gpufftComplex* out)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= p.K0K1K2) return;
  int c = i / p.K0K1, b = (i - c * p.K0K1) / p.K[0], a = i - c * p.K0K1 - b * p.K[0];
  int j = (a ? p.K[0] - a : 0) + (b ? p.K[1] - b : 0) * p.K[0] +
          (c ? p.K[2] - c : 0) * p.K0K1;
  const size_t begin = size_t(blockIdx.y) * p.K0K1K2, stride = size_t(gridDim.y) * p.K0K1K2;
  gpufftComplex u[10], v[10];
  ten_fields(p, x[i], y[i], z[i], g[i], s[begin + i], u);
  ten_fields(p, x[j], y[j], z[j], g[j], s[begin + j], v);
#pragma unroll
  for (int t = 0; t < 10; t += 2) {
    out[begin + i + (t / 2) * stride] = {
      0.5f * ((u[t].x + v[t].x) - (u[t + 1].y - v[t + 1].y)),
      0.5f * ((u[t].y - v[t].y) + (u[t + 1].x + v[t + 1].x))};
  }
}

template <bool packed>
__global__ void find_force_virial_potential_from_field(
  const int N,
  const int N1,
  const int N2,
  const PPPM::Para para,
  const Box box,
  const float* g_charge,
  const double* g_x,
  const double* g_y,
  const double* g_z,
  const gpufftComplex* g_mesh_G,
  const gpufftComplex* g_mesh_fft_x_ifft,
  const gpufftComplex* g_mesh_fft_y_ifft,
  const gpufftComplex* g_mesh_fft_z_ifft,
  const gpufftComplex* g_mesh_virial_xx,
  const gpufftComplex* g_mesh_virial_yy,
  const gpufftComplex* g_mesh_virial_zz,
  const gpufftComplex* g_mesh_virial_xy,
  const gpufftComplex* g_mesh_virial_yz,
  const gpufftComplex* g_mesh_virial_zx,
  float* g_D_real,
  double* g_fx,
  double* g_fy,
  double* g_fz,
  double* g_virial,
  double* g_pe)
{
  const int lane_size = (N2 - N1) / box.batch_count;
  const int n = blockIdx.x * blockDim.x + threadIdx.x + N1 + blockIdx.y * lane_size;
  g_mesh_G += size_t(blockIdx.y) * para.K0K1K2;
  g_mesh_fft_x_ifft += size_t(blockIdx.y) * para.K0K1K2;
  g_mesh_fft_y_ifft += size_t(blockIdx.y) * para.K0K1K2;
  g_mesh_fft_z_ifft += size_t(blockIdx.y) * para.K0K1K2;
  g_mesh_virial_xx += size_t(blockIdx.y) * para.K0K1K2;
  g_mesh_virial_yy += size_t(blockIdx.y) * para.K0K1K2;
  g_mesh_virial_zz += size_t(blockIdx.y) * para.K0K1K2;
  g_mesh_virial_xy += size_t(blockIdx.y) * para.K0K1K2;
  g_mesh_virial_yz += size_t(blockIdx.y) * para.K0K1K2;
  g_mesh_virial_zx += size_t(blockIdx.y) * para.K0K1K2;
  if (n < N1 + (blockIdx.y + 1) * lane_size) {
    const double x = g_x[n];
    const double y = g_y[n];
    const double z = g_z[n];
    const float q = K_C_SP * g_charge[n];
    const float sx = (box.cpu_h[9] * x + box.cpu_h[10] * y + box.cpu_h[11] * z) * para.K[0];
    const float sy = (box.cpu_h[12] * x + box.cpu_h[13] * y + box.cpu_h[14] * z) * para.K[1];
    const float sz = (box.cpu_h[15] * x + box.cpu_h[16] * y + box.cpu_h[17] * z) * para.K[2];
    const int ix = int(sx + 0.5f); // can be 0, ..., K[0]
    const int iy = int(sy + 0.5f); // can be 0, ..., K[1]
    const int iz = int(sz + 0.5f); // can be 0, ..., K[2]
    const float dx = sx - ix; // (-0.5, 0.5)
    const float dy = sy - iy; // (-0.5, 0.5)
    const float dz = sz - iz; // (-0.5, 0.5)
    // Appendix E in M. Deserno and C. Holm, JCP 109, 7678 (1998)
    float Wx[5] = {0.0f};
    float Wy[5] = {0.0f};
    float Wz[5] = {0.0f};
    for (int d = 0; d < 5; ++d) {
      Wx[d] = (((W_coeff[d][4] * dx + W_coeff[d][3]) * dx + W_coeff[d][2]) * dx + W_coeff[d][1]) * dx + W_coeff[d][0];
      Wy[d] = (((W_coeff[d][4] * dy + W_coeff[d][3]) * dy + W_coeff[d][2]) * dy + W_coeff[d][1]) * dy + W_coeff[d][0];
      Wz[d] = (((W_coeff[d][4] * dz + W_coeff[d][3]) * dz + W_coeff[d][2]) * dz + W_coeff[d][1]) * dz + W_coeff[d][0];
    }
    float D_real = 0.0f;
    float E[3] = {0.0f, 0.0f, 0.0f};
    float V[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int outer = -2; outer <= 2; ++outer) {
      for (int n1 = -2; n1 <= 2; ++n1) {
        for (int inner = -2; inner <= 2; ++inner) {
          const int n0 = packed ? inner : outer;
          const int n2 = packed ? outer : inner;
          const int neighbor0 = get_index_within_mesh(para.K[0], ix + n0);
          const int neighbor1 = get_index_within_mesh(para.K[1], iy + n1);
          const int neighbor2 = get_index_within_mesh(para.K[2], iz + n2);
          const int neighbor012 = neighbor0 + para.K[0] * (neighbor1 + para.K[1] * neighbor2);
          const float W = Wx[n0 + 2] * Wy[n1 + 2] * Wz[n2 + 2];
          D_real += W * g_mesh_G[neighbor012].x;
          E[0] += W * (packed ? g_mesh_G[neighbor012].y : g_mesh_fft_x_ifft[neighbor012].x);
          E[1] += W * g_mesh_fft_y_ifft[neighbor012].x;
          E[2] += W * (packed ? g_mesh_fft_y_ifft[neighbor012].y : g_mesh_fft_z_ifft[neighbor012].x);
          V[0] += W * g_mesh_virial_xx[neighbor012].x;
          V[1] += W * (packed ? g_mesh_virial_xx[neighbor012].y : g_mesh_virial_yy[neighbor012].x);
          V[2] += W * g_mesh_virial_zz[neighbor012].x;
          V[3] += W * (packed ? g_mesh_virial_zz[neighbor012].y : g_mesh_virial_xy[neighbor012].x);
          V[4] += W * g_mesh_virial_yz[neighbor012].x;
          V[5] += W * (packed ? g_mesh_virial_yz[neighbor012].y : g_mesh_virial_zx[neighbor012].x);
        }
      }
    }
    g_D_real[n] = 2.0f * K_C_SP * D_real;
    g_fx[n] += 2.0f * q * E[0];
    g_fy[n] += 2.0f * q * E[1];
    g_fz[n] += 2.0f * q * E[2];
    // virial order
    // xx xy xz    0 3 4
    // yx yy yz    6 1 5
    // zx zy zz    7 8 2
    g_virial[n + 0 * N] += q * V[0]; // xx
    g_virial[n + 1 * N] += q * V[1]; // yy
    g_virial[n + 2 * N] += q * V[2]; // zz
    g_virial[n + 3 * N] += q * V[3]; // xy
    g_virial[n + 6 * N] += q * V[3]; // yx
    g_virial[n + 5 * N] += q * V[4]; // yz
    g_virial[n + 8 * N] += q * V[4]; // zy
    g_virial[n + 4 * N] += q * V[5]; // xz
    g_virial[n + 7 * N] += q * V[5]; // zx
    g_pe[n] += q * D_real;
  } 
}

void __global__ find_potential_and_virial(
  const int N,
  const int N1,
  const int N2,
  const int batch_count,
  const PPPM::Para para,
  const gpufftComplex* g_S,
  const float* g_kx,
  const float* g_ky,
  const float* g_kz,
  const float* g_G,
  double* g_virial,
  double* g_pe)
{
  const int lane_size = (N2 - N1) / batch_count;
  g_S += size_t(blockIdx.y) * para.K0K1K2;
  const int tid = threadIdx.x;
  int number_of_batches = (para.K0K1K2 - 1) / 1024 + 1;
  __shared__ float s_data[1024];
  float data = 0.0f;

  for (int batch = 0; batch < number_of_batches; ++batch) {
    const int n = tid + batch * 1024;
    if (n < para.K0K1K2) {
      gpufftComplex S = g_S[n];
      const float GSS = g_G[n] * (S.x * S.x + S.y * S.y);
      const float kx = g_kx[n];
      const float ky = g_ky[n];
      const float kz = g_kz[n];
      const float ksq = kx * kx + ky * ky + kz * kz;
      if (ksq != 0.0f) {
        const float alpha_k_factor = 2.0f * para.alpha_factor + 2.0f / ksq;
        switch (blockIdx.x) {
          case 0:
          data += GSS * (1.0f - alpha_k_factor * kx * kx); // xx
          break;
          case 1:
          data += GSS * (1.0f - alpha_k_factor * ky * ky); // yy
          break;
          case 2:
          data += GSS * (1.0f - alpha_k_factor * kz * kz); // zz
          break;
          case 3:
          data -= GSS * (alpha_k_factor * kx * ky); // xy
          break;
          case 4:
          data -= GSS * (alpha_k_factor * ky * kz); // yz
          break;
          case 5:
          data -= GSS * (alpha_k_factor * kz * kx); // zx
          break;
          case 6:
          data += GSS; // potential
          break;
          default:
          break;
        }
      }
    }
  }
  s_data[tid] = data;
  __syncthreads();

  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (tid < offset) {
      s_data[tid] += s_data[tid + offset];
    }
    __syncthreads();
  }

  number_of_batches = (lane_size - 1) / 1024 + 1;
  for (int batch = 0; batch < number_of_batches; ++batch) {
    const int n = N1 + blockIdx.y * lane_size + tid + batch * 1024;
    if (n < N1 + (blockIdx.y + 1) * lane_size) {
      // virial order
      // xx xy xz    0 3 4
      // yx yy yz    6 1 5
      // zx zy zz    7 8 2
      switch (blockIdx.x) {
        case 0:
          g_virial[n + 0 * N] += s_data[0] * para.potential_factor; // xx
          break;
        case 1:
          g_virial[n + 1 * N] += s_data[0] * para.potential_factor; // yy
          break;
        case 2:
          g_virial[n + 2 * N] += s_data[0] * para.potential_factor; // zz
          break;
        case 3:
          g_virial[n + 3 * N] += s_data[0] * para.potential_factor; // xy
          g_virial[n + 6 * N] += s_data[0] * para.potential_factor; // yx
          break;
        case 4:
          g_virial[n + 5 * N] += s_data[0] * para.potential_factor; // yz
          g_virial[n + 8 * N] += s_data[0] * para.potential_factor; // zy
          break;
        case 5:
          g_virial[n + 4 * N] += s_data[0] * para.potential_factor; // xz
          g_virial[n + 7 * N] += s_data[0] * para.potential_factor; // zx
          break;
        case 6:
          g_pe[n] += s_data[0] * para.potential_factor;
          break;
        default:
          break;
      }
    }
  }
}

void __global__ find_k_and_G_opt_het(
  const int K0K1K2,
  const PPPM::Para* g_paras,
  float* g_kx,
  float* g_ky,
  float* g_kz,
  float* g_G)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < K0K1K2) {
    const PPPM::Para para = g_paras[blockIdx.y];
    const size_t offset = size_t(blockIdx.y) * K0K1K2 + n;
    int nk[3];
    nk[2] = n / para.K0K1;
    nk[1] = (n - nk[2] * para.K0K1) / para.K[0];
    nk[0] = n % para.K[0];

    float denominator[3] = {0.0f};
    for (int d = 0; d < 3; ++d) {
      if (nk[d] >= para.K_half[d]) {
        nk[d] -= para.K[d];
      }
      float t = sin(0.5f * para.two_pi_over_K[d] * nk[d]);
      t *= t;
      t = (((G_coeff[4] * t + G_coeff[3]) * t + G_coeff[2]) * t + G_coeff[1]) * t + G_coeff[0];
      denominator[d] = t * t;
    }
    const float kx = nk[0] * para.b[0][0] + nk[1] * para.b[1][0] + nk[2] * para.b[2][0];
    const float ky = nk[0] * para.b[0][1] + nk[1] * para.b[1][1] + nk[2] * para.b[2][1];
    const float kz = nk[0] * para.b[0][2] + nk[1] * para.b[1][2] + nk[2] * para.b[2][2];
    g_kx[offset] = kx;
    g_ky[offset] = ky;
    g_kz[offset] = kz;
    const float ksq = kx * kx + ky * ky + kz * kz;

    float numerator = sinc(0.5f * para.two_pi_over_K[0] * nk[0]);
    numerator *= sinc(0.5f * para.two_pi_over_K[1] * nk[1]);
    numerator *= sinc(0.5f * para.two_pi_over_K[2] * nk[2]);
    numerator = numerator * numerator * numerator * numerator * numerator;
    numerator *= numerator;

    if (ksq == 0.0f) {
      g_G[offset] = 0.0f;
    } else {
      float G_opt = numerator * para.two_pi_over_V / ksq * exp(-ksq * para.alpha_factor);
      G_opt /= denominator[0] * denominator[1] * denominator[2];
      g_G[offset] = G_opt;
    }
  }
}

void __global__ set_mesh_to_zero_het(const int K0K1K2, gpufftComplex* g_mesh)
{
  g_mesh += size_t(blockIdx.y) * K0K1K2;
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < K0K1K2) {
    g_mesh[n].x = 0.0f;
    g_mesh[n].y = 0.0f;
  }
}

__global__ void find_mesh_het(
  const PPPM::Para* g_paras,
  const Box* g_boxes,
  const int* g_atom_starts,
  const int* g_atom_counts,
  const float* g_charge,
  const double* g_x,
  const double* g_y,
  const double* g_z,
  gpufftComplex* g_mesh)
{
  const int local_n = blockIdx.x * blockDim.x + threadIdx.x;
  const int count = g_atom_counts[blockIdx.y];
  if (local_n < count) {
    const PPPM::Para para = g_paras[blockIdx.y];
    const Box& box = g_boxes[blockIdx.y];
    const int n = g_atom_starts[blockIdx.y] + local_n;
    g_mesh += size_t(blockIdx.y) * para.K0K1K2;

    const double x = g_x[n];
    const double y = g_y[n];
    const double z = g_z[n];
    const float q = g_charge[n];
    const float sx = (box.cpu_h[9] * x + box.cpu_h[10] * y + box.cpu_h[11] * z) * para.K[0];
    const float sy = (box.cpu_h[12] * x + box.cpu_h[13] * y + box.cpu_h[14] * z) * para.K[1];
    const float sz = (box.cpu_h[15] * x + box.cpu_h[16] * y + box.cpu_h[17] * z) * para.K[2];
    const int ix = int(sx + 0.5f);
    const int iy = int(sy + 0.5f);
    const int iz = int(sz + 0.5f);
    const float dx = sx - ix;
    const float dy = sy - iy;
    const float dz = sz - iz;
    float Wx[5] = {0.0f};
    float Wy[5] = {0.0f};
    float Wz[5] = {0.0f};
    for (int d = 0; d < 5; ++d) {
      Wx[d] = (((W_coeff[d][4] * dx + W_coeff[d][3]) * dx + W_coeff[d][2]) * dx + W_coeff[d][1]) * dx + W_coeff[d][0];
      Wy[d] = (((W_coeff[d][4] * dy + W_coeff[d][3]) * dy + W_coeff[d][2]) * dy + W_coeff[d][1]) * dy + W_coeff[d][0];
      Wz[d] = (((W_coeff[d][4] * dz + W_coeff[d][3]) * dz + W_coeff[d][2]) * dz + W_coeff[d][1]) * dz + W_coeff[d][0];
    }
    for (int n0 = -2; n0 <= 2; ++n0) {
      const int neighbor0 = get_index_within_mesh(para.K[0], ix + n0);
      for (int n1 = -2; n1 <= 2; ++n1) {
        const int neighbor1 = get_index_within_mesh(para.K[1], iy + n1);
        for (int n2 = -2; n2 <= 2; ++n2) {
          const int neighbor2 = get_index_within_mesh(para.K[2], iz + n2);
          const int neighbor012 = neighbor0 + para.K[0] * (neighbor1 + para.K[1] * neighbor2);
          const float W = Wx[n0 + 2] * Wy[n1 + 2] * Wz[n2 + 2];
          atomicAdd(&g_mesh[neighbor012].x, q * W);
        }
      }
    }
  }
}

void __global__ ik_times_mesh_times_G_het(
  const int K0K1K2,
  const int geometry_stride,
  const float* g_kx,
  const float* g_ky,
  const float* g_kz,
  const float* g_G,
  const gpufftComplex* g_mesh_fft,
  gpufftComplex* g_mesh_G,
  gpufftComplex* g_mesh_fft_x,
  gpufftComplex* g_mesh_fft_y,
  gpufftComplex* g_mesh_fft_z)
{
  const size_t offset = size_t(blockIdx.y) * K0K1K2;
  g_kx += size_t(blockIdx.y) * geometry_stride;
  g_ky += size_t(blockIdx.y) * geometry_stride;
  g_kz += size_t(blockIdx.y) * geometry_stride;
  g_G += size_t(blockIdx.y) * geometry_stride;
  g_mesh_fft += offset;
  g_mesh_G += offset;
  g_mesh_fft_x += offset;
  g_mesh_fft_y += offset;
  g_mesh_fft_z += offset;
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < K0K1K2) {
    const float kx = g_kx[n];
    const float ky = g_ky[n];
    const float kz = g_kz[n];
    const float G = g_G[n];
    const gpufftComplex mesh_fft = g_mesh_fft[n];
    g_mesh_G[n] = {mesh_fft.x * G, mesh_fft.y * G};
    g_mesh_fft_x[n] = {mesh_fft.y * kx * G, -mesh_fft.x * kx * G};
    g_mesh_fft_y[n] = {mesh_fft.y * ky * G, -mesh_fft.x * ky * G};
    g_mesh_fft_z[n] = {mesh_fft.y * kz * G, -mesh_fft.x * kz * G};
  }
}

void __global__ find_mesh_virial_het(
  const int K0K1K2,
  const int geometry_stride,
  const PPPM::Para* g_paras,
  const float* g_kx,
  const float* g_ky,
  const float* g_kz,
  const float* g_G,
  const gpufftComplex* g_S,
  gpufftComplex* g_mesh_virial_xx,
  gpufftComplex* g_mesh_virial_yy,
  gpufftComplex* g_mesh_virial_zz,
  gpufftComplex* g_mesh_virial_xy,
  gpufftComplex* g_mesh_virial_yz,
  gpufftComplex* g_mesh_virial_zx)
{
  const size_t offset = size_t(blockIdx.y) * K0K1K2;
  g_kx += size_t(blockIdx.y) * geometry_stride;
  g_ky += size_t(blockIdx.y) * geometry_stride;
  g_kz += size_t(blockIdx.y) * geometry_stride;
  g_G += size_t(blockIdx.y) * geometry_stride;
  g_S += offset;
  g_mesh_virial_xx += offset;
  g_mesh_virial_yy += offset;
  g_mesh_virial_zz += offset;
  g_mesh_virial_xy += offset;
  g_mesh_virial_yz += offset;
  g_mesh_virial_zx += offset;
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < K0K1K2) {
    const PPPM::Para para = g_paras[blockIdx.y];
    const float kx = g_kx[n];
    const float ky = g_ky[n];
    const float kz = g_kz[n];
    const float ksq = kx * kx + ky * ky + kz * kz;
    if (ksq != 0.0f) {
      const float alpha_k_factor = 2.0f * para.alpha_factor + 2.0f / ksq;
      const float G = g_G[n];
      const gpufftComplex S = g_S[n];
      const float GSx = G * S.x;
      const float GSy = G * S.y;
      float B = 1.0f - alpha_k_factor * kx * kx;
      g_mesh_virial_xx[n] = {B * GSx, B * GSy};
      B = 1.0f - alpha_k_factor * ky * ky;
      g_mesh_virial_yy[n] = {B * GSx, B * GSy};
      B = 1.0f - alpha_k_factor * kz * kz;
      g_mesh_virial_zz[n] = {B * GSx, B * GSy};
      B = -alpha_k_factor * kx * ky;
      g_mesh_virial_xy[n] = {B * GSx, B * GSy};
      B = -alpha_k_factor * ky * kz;
      g_mesh_virial_yz[n] = {B * GSx, B * GSy};
      B = -alpha_k_factor * kz * kx;
      g_mesh_virial_zx[n] = {B * GSx, B * GSy};
    } else {
      g_mesh_virial_xx[n] = {0.0f, 0.0f};
      g_mesh_virial_yy[n] = {0.0f, 0.0f};
      g_mesh_virial_zz[n] = {0.0f, 0.0f};
      g_mesh_virial_xy[n] = {0.0f, 0.0f};
      g_mesh_virial_yz[n] = {0.0f, 0.0f};
      g_mesh_virial_zx[n] = {0.0f, 0.0f};
    }
  }
}

__global__ void find_force_from_field_het(
  const PPPM::Para* g_paras,
  const Box* g_boxes,
  const int* g_atom_starts,
  const int* g_atom_counts,
  const float* g_charge,
  const double* g_x,
  const double* g_y,
  const double* g_z,
  const gpufftComplex* g_mesh_G,
  const gpufftComplex* g_mesh_fft_x_ifft,
  const gpufftComplex* g_mesh_fft_y_ifft,
  const gpufftComplex* g_mesh_fft_z_ifft,
  float* g_D_real,
  double* g_fx,
  double* g_fy,
  double* g_fz)
{
  const int local_n = blockIdx.x * blockDim.x + threadIdx.x;
  const int count = g_atom_counts[blockIdx.y];
  if (local_n < count) {
    const PPPM::Para para = g_paras[blockIdx.y];
    const Box& box = g_boxes[blockIdx.y];
    const int n = g_atom_starts[blockIdx.y] + local_n;
    const size_t offset = size_t(blockIdx.y) * para.K0K1K2;
    g_mesh_G += offset;
    g_mesh_fft_x_ifft += offset;
    g_mesh_fft_y_ifft += offset;
    g_mesh_fft_z_ifft += offset;

    const double x = g_x[n];
    const double y = g_y[n];
    const double z = g_z[n];
    const float q = K_C_SP * g_charge[n] * 2.0f;
    const float sx = (box.cpu_h[9] * x + box.cpu_h[10] * y + box.cpu_h[11] * z) * para.K[0];
    const float sy = (box.cpu_h[12] * x + box.cpu_h[13] * y + box.cpu_h[14] * z) * para.K[1];
    const float sz = (box.cpu_h[15] * x + box.cpu_h[16] * y + box.cpu_h[17] * z) * para.K[2];
    const int ix = int(sx + 0.5f);
    const int iy = int(sy + 0.5f);
    const int iz = int(sz + 0.5f);
    const float dx = sx - ix;
    const float dy = sy - iy;
    const float dz = sz - iz;
    float Wx[5] = {0.0f};
    float Wy[5] = {0.0f};
    float Wz[5] = {0.0f};
    for (int d = 0; d < 5; ++d) {
      Wx[d] = (((W_coeff[d][4] * dx + W_coeff[d][3]) * dx + W_coeff[d][2]) * dx + W_coeff[d][1]) * dx + W_coeff[d][0];
      Wy[d] = (((W_coeff[d][4] * dy + W_coeff[d][3]) * dy + W_coeff[d][2]) * dy + W_coeff[d][1]) * dy + W_coeff[d][0];
      Wz[d] = (((W_coeff[d][4] * dz + W_coeff[d][3]) * dz + W_coeff[d][2]) * dz + W_coeff[d][1]) * dz + W_coeff[d][0];
    }
    float D_real = 0.0f;
    float E[3] = {0.0f, 0.0f, 0.0f};
    for (int n0 = -2; n0 <= 2; ++n0) {
      const int neighbor0 = get_index_within_mesh(para.K[0], ix + n0);
      for (int n1 = -2; n1 <= 2; ++n1) {
        const int neighbor1 = get_index_within_mesh(para.K[1], iy + n1);
        for (int n2 = -2; n2 <= 2; ++n2) {
          const int neighbor2 = get_index_within_mesh(para.K[2], iz + n2);
          const int neighbor012 = neighbor0 + para.K[0] * (neighbor1 + para.K[1] * neighbor2);
          const float W = Wx[n0 + 2] * Wy[n1 + 2] * Wz[n2 + 2];
          D_real += W * g_mesh_G[neighbor012].x;
          E[0] += W * g_mesh_fft_x_ifft[neighbor012].x;
          E[1] += W * g_mesh_fft_y_ifft[neighbor012].x;
          E[2] += W * g_mesh_fft_z_ifft[neighbor012].x;
        }
      }
    }
    g_D_real[n] = 2.0f * K_C_SP * D_real;
    g_fx[n] += q * E[0];
    g_fy[n] += q * E[1];
    g_fz[n] += q * E[2];
  }
}

__global__ void find_force_virial_potential_from_field_het(
  const int N,
  const PPPM::Para* g_paras,
  const Box* g_boxes,
  const int* g_atom_starts,
  const int* g_atom_counts,
  const float* g_charge,
  const double* g_x,
  const double* g_y,
  const double* g_z,
  const gpufftComplex* g_mesh_G,
  const gpufftComplex* g_mesh_fft_x_ifft,
  const gpufftComplex* g_mesh_fft_y_ifft,
  const gpufftComplex* g_mesh_fft_z_ifft,
  const gpufftComplex* g_mesh_virial_xx,
  const gpufftComplex* g_mesh_virial_yy,
  const gpufftComplex* g_mesh_virial_zz,
  const gpufftComplex* g_mesh_virial_xy,
  const gpufftComplex* g_mesh_virial_yz,
  const gpufftComplex* g_mesh_virial_zx,
  float* g_D_real,
  double* g_fx,
  double* g_fy,
  double* g_fz,
  double* g_virial,
  double* g_pe)
{
  const int local_n = blockIdx.x * blockDim.x + threadIdx.x;
  const int count = g_atom_counts[blockIdx.y];
  if (local_n < count) {
    const PPPM::Para para = g_paras[blockIdx.y];
    const Box& box = g_boxes[blockIdx.y];
    const int n = g_atom_starts[blockIdx.y] + local_n;
    const size_t offset = size_t(blockIdx.y) * para.K0K1K2;
    g_mesh_G += offset;
    g_mesh_fft_x_ifft += offset;
    g_mesh_fft_y_ifft += offset;
    g_mesh_fft_z_ifft += offset;
    g_mesh_virial_xx += offset;
    g_mesh_virial_yy += offset;
    g_mesh_virial_zz += offset;
    g_mesh_virial_xy += offset;
    g_mesh_virial_yz += offset;
    g_mesh_virial_zx += offset;

    const double x = g_x[n];
    const double y = g_y[n];
    const double z = g_z[n];
    const float q = K_C_SP * g_charge[n];
    const float sx = (box.cpu_h[9] * x + box.cpu_h[10] * y + box.cpu_h[11] * z) * para.K[0];
    const float sy = (box.cpu_h[12] * x + box.cpu_h[13] * y + box.cpu_h[14] * z) * para.K[1];
    const float sz = (box.cpu_h[15] * x + box.cpu_h[16] * y + box.cpu_h[17] * z) * para.K[2];
    const int ix = int(sx + 0.5f);
    const int iy = int(sy + 0.5f);
    const int iz = int(sz + 0.5f);
    const float dx = sx - ix;
    const float dy = sy - iy;
    const float dz = sz - iz;
    float Wx[5] = {0.0f};
    float Wy[5] = {0.0f};
    float Wz[5] = {0.0f};
    for (int d = 0; d < 5; ++d) {
      Wx[d] = (((W_coeff[d][4] * dx + W_coeff[d][3]) * dx + W_coeff[d][2]) * dx + W_coeff[d][1]) * dx + W_coeff[d][0];
      Wy[d] = (((W_coeff[d][4] * dy + W_coeff[d][3]) * dy + W_coeff[d][2]) * dy + W_coeff[d][1]) * dy + W_coeff[d][0];
      Wz[d] = (((W_coeff[d][4] * dz + W_coeff[d][3]) * dz + W_coeff[d][2]) * dz + W_coeff[d][1]) * dz + W_coeff[d][0];
    }
    float D_real = 0.0f;
    float E[3] = {0.0f, 0.0f, 0.0f};
    float V[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int n0 = -2; n0 <= 2; ++n0) {
      const int neighbor0 = get_index_within_mesh(para.K[0], ix + n0);
      for (int n1 = -2; n1 <= 2; ++n1) {
        const int neighbor1 = get_index_within_mesh(para.K[1], iy + n1);
        for (int n2 = -2; n2 <= 2; ++n2) {
          const int neighbor2 = get_index_within_mesh(para.K[2], iz + n2);
          const int neighbor012 = neighbor0 + para.K[0] * (neighbor1 + para.K[1] * neighbor2);
          const float W = Wx[n0 + 2] * Wy[n1 + 2] * Wz[n2 + 2];
          D_real += W * g_mesh_G[neighbor012].x;
          E[0] += W * g_mesh_fft_x_ifft[neighbor012].x;
          E[1] += W * g_mesh_fft_y_ifft[neighbor012].x;
          E[2] += W * g_mesh_fft_z_ifft[neighbor012].x;
          V[0] += W * g_mesh_virial_xx[neighbor012].x;
          V[1] += W * g_mesh_virial_yy[neighbor012].x;
          V[2] += W * g_mesh_virial_zz[neighbor012].x;
          V[3] += W * g_mesh_virial_xy[neighbor012].x;
          V[4] += W * g_mesh_virial_yz[neighbor012].x;
          V[5] += W * g_mesh_virial_zx[neighbor012].x;
        }
      }
    }
    g_D_real[n] = 2.0f * K_C_SP * D_real;
    g_fx[n] += 2.0f * q * E[0];
    g_fy[n] += 2.0f * q * E[1];
    g_fz[n] += 2.0f * q * E[2];
    g_virial[n + 0 * N] += q * V[0];
    g_virial[n + 1 * N] += q * V[1];
    g_virial[n + 2 * N] += q * V[2];
    g_virial[n + 3 * N] += q * V[3];
    g_virial[n + 6 * N] += q * V[3];
    g_virial[n + 5 * N] += q * V[4];
    g_virial[n + 8 * N] += q * V[4];
    g_virial[n + 4 * N] += q * V[5];
    g_virial[n + 7 * N] += q * V[5];
    g_pe[n] += q * D_real;
  }
}

void __global__ find_potential_and_virial_het(
  const int N,
  const int geometry_stride,
  const PPPM::Para* g_paras,
  const int* g_atom_starts,
  const int* g_atom_counts,
  const gpufftComplex* g_S,
  const float* g_kx,
  const float* g_ky,
  const float* g_kz,
  const float* g_G,
  double* g_virial,
  double* g_pe)
{
  const PPPM::Para para = g_paras[blockIdx.y];
  const int atom_start = g_atom_starts[blockIdx.y];
  const int lane_size = g_atom_counts[blockIdx.y];
  const size_t offset = size_t(blockIdx.y) * para.K0K1K2;
  g_S += offset;
  g_kx += size_t(blockIdx.y) * geometry_stride;
  g_ky += size_t(blockIdx.y) * geometry_stride;
  g_kz += size_t(blockIdx.y) * geometry_stride;
  g_G += size_t(blockIdx.y) * geometry_stride;
  const int tid = threadIdx.x;
  int number_of_batches = (para.K0K1K2 - 1) / 1024 + 1;
  __shared__ float s_data[1024];
  float data = 0.0f;

  for (int batch = 0; batch < number_of_batches; ++batch) {
    const int n = tid + batch * 1024;
    if (n < para.K0K1K2) {
      const gpufftComplex S = g_S[n];
      const float GSS = g_G[n] * (S.x * S.x + S.y * S.y);
      const float kx = g_kx[n];
      const float ky = g_ky[n];
      const float kz = g_kz[n];
      const float ksq = kx * kx + ky * ky + kz * kz;
      if (ksq != 0.0f) {
        const float alpha_k_factor = 2.0f * para.alpha_factor + 2.0f / ksq;
        switch (blockIdx.x) {
          case 0:
            data += GSS * (1.0f - alpha_k_factor * kx * kx);
            break;
          case 1:
            data += GSS * (1.0f - alpha_k_factor * ky * ky);
            break;
          case 2:
            data += GSS * (1.0f - alpha_k_factor * kz * kz);
            break;
          case 3:
            data -= GSS * (alpha_k_factor * kx * ky);
            break;
          case 4:
            data -= GSS * (alpha_k_factor * ky * kz);
            break;
          case 5:
            data -= GSS * (alpha_k_factor * kz * kx);
            break;
          case 6:
            data += GSS;
            break;
          default:
            break;
        }
      }
    }
  }
  s_data[tid] = data;
  __syncthreads();

  for (int s_offset = blockDim.x >> 1; s_offset > 0; s_offset >>= 1) {
    if (tid < s_offset) {
      s_data[tid] += s_data[tid + s_offset];
    }
    __syncthreads();
  }

  number_of_batches = (lane_size - 1) / 1024 + 1;
  for (int batch = 0; batch < number_of_batches; ++batch) {
    const int n = atom_start + tid + batch * 1024;
    if (n < atom_start + lane_size) {
      switch (blockIdx.x) {
        case 0:
          g_virial[n + 0 * N] += s_data[0] * para.potential_factor;
          break;
        case 1:
          g_virial[n + 1 * N] += s_data[0] * para.potential_factor;
          break;
        case 2:
          g_virial[n + 2 * N] += s_data[0] * para.potential_factor;
          break;
        case 3:
          g_virial[n + 3 * N] += s_data[0] * para.potential_factor;
          g_virial[n + 6 * N] += s_data[0] * para.potential_factor;
          break;
        case 4:
          g_virial[n + 5 * N] += s_data[0] * para.potential_factor;
          g_virial[n + 8 * N] += s_data[0] * para.potential_factor;
          break;
        case 5:
          g_virial[n + 4 * N] += s_data[0] * para.potential_factor;
          g_virial[n + 7 * N] += s_data[0] * para.potential_factor;
          break;
        case 6:
          g_pe[n] += s_data[0] * para.potential_factor;
          break;
        default:
          break;
      }
    }
  }
}

}

PPPM::PPPM()
{
  // nothing
}

PPPM::~PPPM()
{
  destroy_plans();
}

void PPPM::destroy_heterogeneous_groups()
{
  for (auto& g_ptr : het_groups_) {
    HeterogeneousGroup& g = *g_ptr;
    if (g.plan_initialized) {
      gpufftDestroy(g.plan);
      gpufftDestroy(g.plan_fields);
      g.plan_initialized = false;
    }
    if (g.plan_virial_initialized) {
      gpufftDestroy(g.plan_virial);
      g.plan_virial_initialized = false;
    }
    if (g.event_initialized) {
      CHECK(gpuEventDestroy(g.done_event));
      g.event_initialized = false;
    }
    if (g.stream_initialized) {
      CHECK(gpuStreamDestroy(g.stream));
      g.stream_initialized = false;
    }
  }
  het_groups_.clear();
  if (het_start_event_initialized_) {
    CHECK(gpuEventDestroy(het_start_event_));
    het_start_event_initialized_ = false;
  }
  het_initialized_ = false;
}

void PPPM::destroy_plans()
{
  destroy_heterogeneous_groups();
  if (plan_initialized) {
    gpufftDestroy(plan);
    gpufftDestroy(plan_fields);
    plan_initialized = false;
  }
  if (plan_virial_initialized) {
    gpufftDestroy(plan_virial);
    plan_virial_initialized = false;
  }
}

void PPPM::allocate_memory(const bool batch_mode, const bool hnemd_mode)
{
  destroy_plans();
  batch_k_valid_ = false;
  kx.resize(para.K0K1K2);
  ky.resize(para.K0K1K2);
  kz.resize(para.K0K1K2);
  G.resize(para.K0K1K2);
  const size_t batch_mesh = size_t(para.K0K1K2) * batch_count;
  mesh.resize(batch_mesh);
  hnemd_plan_mode = hnemd_mode;
  for (int d = 0; d < 3; ++d) plan_mesh_[d] = para.K[d];
  mesh_fields.resize((hnemd_mode ? 5 : 4) * batch_mesh);
  if (hnemd_mode) { GPU_Vector<gpufftComplex> empty; mesh_virial.swap(empty); }
  // para.K[2] is the slowest changing dimension; para.K[0] is the fastest changing dimension
  int n[3] = {para.K[2], para.K[1], para.K[0]};
  if (gpufftPlanMany(&plan, 3, n, NULL, 1, para.K0K1K2, NULL, 1, para.K0K1K2, GPUFFT_C2C, batch_count) != GPUFFT_SUCCESS) {
    std::cout << "GPUFFT error: Plan creation failed" << std::endl;
    exit(1);
  }
  if (gpufftPlanMany(&plan_fields, 3, n, NULL, 1, para.K0K1K2, NULL, 1, para.K0K1K2, GPUFFT_C2C, (hnemd_mode ? 5 : 4) * batch_count) != GPUFFT_SUCCESS) {
    gpufftDestroy(plan);
    std::cout << "GPUFFT error: field plan creation failed" << std::endl;
    exit(1);
  }
  plan_initialized = true;

  if (!hnemd_mode && (need_peratom_virial || batch_mode)) {
    mesh_virial.resize(6 * batch_mesh);
    if (gpufftPlanMany(&plan_virial, 3, n, NULL, 1, para.K0K1K2, NULL, 1, para.K0K1K2, GPUFFT_C2C, 6 * batch_count) != GPUFFT_SUCCESS) {
      std::cout << "GPUFFT error: plan_virial creation failed" << std::endl;
      exit(1);
    }
    plan_virial_initialized = true;
  }
}

void PPPM::initialize(
  const float alpha_input, const bool need_peratom_virial_input, const double mesh_spacing_input)
{
  destroy_plans();
  batch_k_valid_ = false;
  para = {};
  mesh_spacing = mesh_spacing_input;
  need_peratom_virial = need_peratom_virial_input;
  para.alpha = alpha_input;
  para.alpha_factor = 0.25f / (para.alpha * para.alpha);
}

void PPPM::find_para(const int N, const Box& box)
{
  const float two_pi = 6.2831853f;
  const double volume = box.get_volume();
  para.two_pi_over_V = two_pi / volume;
  for (int d = 0; d < 3; ++d) {
    const double required = volume / box.get_area(d) / mesh_spacing;
    if (required > para.K[d]) {
      para.K[d] = get_best_K(required);
    }
    para.K_half[d] = para.K[d] / 2;
    para.two_pi_over_K[d] = two_pi / para.K[d];
  }
  const double number_of_points = double(para.K[0]) * para.K[1] * para.K[2];
  if (number_of_points > max_mesh_points) {
    PRINT_INPUT_ERROR("PPPM mesh is too large; increase spacing or reduce the box size.");
  }
  const bool full_virial = box.batch_mode ? box.batch_sample_virial && !box.batch_pppm_total_only : need_peratom_virial;
  const bool hnemd_mode = full_virial && !box.npt_batch &&
    ((box.native_force_batch && box.hnemd_batch) || box.single_fixed_cell_md);
  if (number_of_points != para.K0K1K2 || para.K[0] != plan_mesh_[0] ||
      para.K[1] != plan_mesh_[1] || para.K[2] != plan_mesh_[2] ||
      box.batch_count != batch_count || !plan_initialized ||
      (hnemd_mode != hnemd_plan_mode) ||
      (box.batch_mode && !hnemd_mode && !plan_virial_initialized)) {
    batch_count = box.batch_count;
    para.K0K1 = para.K[0] * para.K[1];
    para.K0K1K2 = static_cast<int>(number_of_points);
    allocate_memory(box.batch_mode, hnemd_mode);
  }
  para.potential_factor = K_C_SP / N;
  for (int d = 0; d < 3; ++d) {
    para.b[0][d] = two_pi * (float)box.cpu_h[9 + d];
    para.b[1][d] = two_pi * (float)box.cpu_h[12 + d];
    para.b[2][d] = two_pi * (float)box.cpu_h[15 + d];
  }
}

void PPPM::print_mesh(const int N1, const int N2, const Box& box, const GPU_Vector<float>& charge)
{
  const double volume = box.get_volume();
  char mesh_line[256];
  std::snprintf(mesh_line, sizeof(mesh_line),
    "PPPM mesh: %d x %d x %d (target spacing %.17g A; actual spacing %.17g %.17g %.17g A).\n",
    para.K[0],
    para.K[1],
    para.K[2],
    mesh_spacing,
    volume / box.get_area(0) / para.K[0],
    volume / box.get_area(1) / para.K[1],
    volume / box.get_area(2) / para.K[2]);
  static std::set<std::string> batch_meshes;
  if (!box.batch_mode || batch_meshes.insert(mesh_line).second) std::fputs(mesh_line, stdout);

  // Root-mean-square force error for ik differentiation and five-point charge assignment
  // with the optimal influence function, Eq. (38) of M. Deserno and C. Holm, JCP 109, 7694 (1998).
  // The coefficients are a_m^(5) of Table II therein.
  // Eq. (38) holds for a cubic box. Here it is evaluated per direction with the thickness of the
  // cell as L, and the root mean square of the three values is reported.
  const double coefficients[5] = {
    1.0 / 23232.0,
    7601.0 / 13628160.0,
    143.0 / 69120.0,
    517231.0 / 106536960.0,
    106640677.0 / 11737571328.0};
  const int number_of_charges = N2 - N1;
  std::vector<float> q(number_of_charges);
  CHECK(gpuMemcpy(
    q.data(), charge.data() + N1, sizeof(float) * number_of_charges, gpuMemcpyDeviceToHost));
  double sum_of_squared_charges = 0.0;
  for (const float q_i : q) {
    sum_of_squared_charges += double(q_i) * q_i;
  }
  const double alpha = para.alpha;
  double squared_error = 0.0;
  for (int d = 0; d < 3; ++d) {
    const double thickness = volume / box.get_area(d);
    const double h_alpha = thickness / para.K[d] * alpha;
    double sum = 0.0;
    for (int m = 0; m < 5; ++m) {
      sum += coefficients[m] * std::pow(h_alpha, 2 * m);
    }
    const double error =
      K_C_SP * sum_of_squared_charges * std::pow(h_alpha, 5) *
      std::sqrt(alpha * thickness * std::sqrt(2.0 * PI) * sum / number_of_charges) /
      (thickness * thickness);
    squared_error += error * error;
  }
  printf("PPPM force error estimate: %.3e eV/A.\n", std::sqrt(squared_error / 3.0));
}

void PPPM::setup_heterogeneous(
  const int N1,
  const int N2,
  const Box& box,
  const GPU_Vector<float>& charge)
{
  (void)charge;
  const float two_pi = 6.2831853f;
  const int total_atoms = N2 - N1;

  std::vector<Para> lane_paras(box.batch_count);
  std::vector<Box> lane_boxes(box.batch_count);
  std::vector<int> lane_starts(box.batch_count);
  std::vector<int> lane_counts(box.batch_count);
  std::map<std::array<int, 3>, std::vector<int>> mesh_groups;

  // As in single-cell find_para(), retain each trajectory's mesh on compression.
  // Its history follows the physical lane when a change of mesh regroups the FFTs.
  if (box.npt_batch) {
    for (const auto& group : het_groups_)
      for (int lane : group->lanes)
        std::copy_n(group->K, 3, lane_paras[lane].K);
  }
  for (int b = 0; b < box.batch_count; ++b) {
    const Box& lane_box = box.batch_boxes_host[b];
    const int lane_begin = N1 + get_lane_begin_host(box, b, total_atoms);
    const int lane_count = get_lane_size_host(box, b, total_atoms);

    Para& lane_para = lane_paras[b];
    lane_para.alpha = para.alpha;
    lane_para.alpha_factor = para.alpha_factor;
    const double volume = lane_box.get_volume();
    lane_para.two_pi_over_V = two_pi / volume;
    for (int d = 0; d < 3; ++d) {
      const double required = volume / lane_box.get_area(d) / mesh_spacing;
      if (required > lane_para.K[d]) lane_para.K[d] = get_best_K(required);
      lane_para.K_half[d] = lane_para.K[d] / 2;
      lane_para.two_pi_over_K[d] = two_pi / lane_para.K[d];
    }
    const double number_of_points =
      double(lane_para.K[0]) * lane_para.K[1] * lane_para.K[2];
    if (number_of_points > max_mesh_points) {
      PRINT_INPUT_ERROR("PPPM mesh is too large; increase spacing or reduce the box size.");
    }
    lane_para.K0K1 = lane_para.K[0] * lane_para.K[1];
    lane_para.K0K1K2 = static_cast<int>(number_of_points);
    lane_para.potential_factor = K_C_SP / lane_count;
    for (int d = 0; d < 3; ++d) {
      lane_para.b[0][d] = two_pi * (float)lane_box.cpu_h[9 + d];
      lane_para.b[1][d] = two_pi * (float)lane_box.cpu_h[12 + d];
      lane_para.b[2][d] = two_pi * (float)lane_box.cpu_h[15 + d];
    }

    lane_boxes[b] = lane_box;
    lane_starts[b] = lane_begin;
    lane_counts[b] = lane_count;
    const std::array<int, 3> key = {{lane_para.K[0], lane_para.K[1], lane_para.K[2]}};
    mesh_groups[key].push_back(b);
  }

  auto shared_geometry = [&](const std::vector<int>& lanes) {
    if (box.npt_batch) return false;
    const Box& first = lane_boxes[lanes[0]];
    for (int b : lanes)
      if (!std::equal(first.cpu_h, first.cpu_h + 18, lane_boxes[b].cpu_h)) return false;
    return true;
  };

  auto refresh_geometry = [&](HeterogeneousGroup& g, const std::vector<int>& lanes) {
    std::vector<Para> parameters;
    std::vector<Box> cells;
    parameters.reserve(lanes.size());
    cells.reserve(lanes.size());
    for (int b : lanes) {
      parameters.push_back(lane_paras[b]);
      cells.push_back(lane_boxes[b]);
    }
    g.paras.copy_from_host(parameters.data());
    g.boxes.copy_from_host(cells.data());
    const int geometry_count = g.kx.size() == size_t(g.K0K1K2) ? 1 : g.count;
    find_k_and_G_opt_het<<<dim3((g.K0K1K2 - 1) / 64 + 1, geometry_count), 64>>>(
      g.K0K1K2, g.paras.data(), g.kx.data(), g.ky.data(), g.kz.data(), g.G.data());
    GPU_CHECK_KERNEL
  };

  bool reuse = het_initialized_ && het_groups_.size() == mesh_groups.size();
  size_t index = 0;
  for (const auto& entry : mesh_groups) {
    if (!reuse) break;
    const auto& group = *het_groups_[index++];
    const size_t geometry_size = size_t(group.K0K1K2) *
      (shared_geometry(entry.second) ? 1 : entry.second.size());
    reuse = group.lanes == entry.second && std::equal(entry.first.begin(), entry.first.end(), group.K) &&
      group.kx.size() == geometry_size;
  }
  if (reuse) {
    for (auto& group : het_groups_) refresh_geometry(*group, group->lanes);
    return;
  }
  const bool first_layout = !het_initialized_;
  destroy_heterogeneous_groups();
  CHECK(gpuEventCreateWithFlags(&het_start_event_, gpuEventDisableTiming));
  het_start_event_initialized_ = true;

  for (const auto& entry : mesh_groups) {
    const std::array<int, 3>& key = entry.first;
    const std::vector<int>& lanes = entry.second;
    std::unique_ptr<HeterogeneousGroup> g(new HeterogeneousGroup());
    g->K[0] = key[0];
    g->K[1] = key[1];
    g->K[2] = key[2];
    g->K0K1 = key[0] * key[1];
    g->K0K1K2 = g->K0K1 * key[2];
    g->count = static_cast<int>(lanes.size());

    g->lanes = lanes;
    std::vector<int> group_starts(g->count);
    std::vector<int> group_counts(g->count);
    int max_atoms = 1;
    for (int i = 0; i < g->count; ++i) {
      const int b = lanes[i];
      group_starts[i] = lane_starts[b];
      group_counts[i] = lane_counts[b];
      max_atoms = std::max(max_atoms, lane_counts[b]);
    }
    g->max_atoms_in_lane = max_atoms;
    g->paras.resize(g->count);
    g->boxes.resize(g->count);
    g->atom_starts.resize(g->count);
    g->atom_starts.copy_from_host(group_starts.data());
    g->atom_counts.resize(g->count);
    g->atom_counts.copy_from_host(group_counts.data());

    const size_t batch_mesh = size_t(g->K0K1K2) * g->count;
    const size_t geometry_mesh = shared_geometry(lanes) ? g->K0K1K2 : batch_mesh;
    g->kx.resize(geometry_mesh);
    g->ky.resize(geometry_mesh);
    g->kz.resize(geometry_mesh);
    g->G.resize(geometry_mesh);
    g->mesh.resize(batch_mesh);
    g->mesh_fields.resize(4 * batch_mesh);
    g->mesh_virial.resize(6 * batch_mesh);

    CHECK(gpuStreamCreateWithFlags(&g->stream, gpuStreamNonBlocking));
    g->stream_initialized = true;
    CHECK(gpuEventCreateWithFlags(&g->done_event, gpuEventDisableTiming));
    g->event_initialized = true;

    int n[3] = {g->K[2], g->K[1], g->K[0]};
    if (gpufftPlanMany(&g->plan, 3, n, NULL, 1, g->K0K1K2, NULL, 1, g->K0K1K2, GPUFFT_C2C, g->count) != GPUFFT_SUCCESS) {
      std::cout << "GPUFFT error: heterogeneous plan creation failed" << std::endl;
      exit(1);
    }
    if (gpufftPlanMany(&g->plan_fields, 3, n, NULL, 1, g->K0K1K2, NULL, 1, g->K0K1K2, GPUFFT_C2C, 4 * g->count) != GPUFFT_SUCCESS) {
      gpufftDestroy(g->plan);
      std::cout << "GPUFFT error: heterogeneous field plan creation failed" << std::endl;
      exit(1);
    }
    g->plan_initialized = true;
    if (gpufftPlanMany(&g->plan_virial, 3, n, NULL, 1, g->K0K1K2, NULL, 1, g->K0K1K2, GPUFFT_C2C, 6 * g->count) != GPUFFT_SUCCESS) {
      std::cout << "GPUFFT error: heterogeneous plan_virial creation failed" << std::endl;
      exit(1);
    }
    g->plan_virial_initialized = true;

    if (gpufftSetStream(g->plan, g->stream) != GPUFFT_SUCCESS ||
        gpufftSetStream(g->plan_fields, g->stream) != GPUFFT_SUCCESS ||
        gpufftSetStream(g->plan_virial, g->stream) != GPUFFT_SUCCESS) {
      std::cout << "GPUFFT error: gpufftSetStream failed" << std::endl;
      exit(1);
    }

    refresh_geometry(*g, lanes);

    if (first_layout || !box.npt_batch) printf(
      "PPPM heterogeneous batch group (%d trajectories): mesh %d x %d x %d (target spacing %.17g A).\n",
      g->count,
      g->K[0],
      g->K[1],
      g->K[2],
      mesh_spacing);

    het_groups_.push_back(std::move(g));
  }

  het_initialized_ = true;
}

void PPPM::find_force_heterogeneous(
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
  if (!het_initialized_ || box.npt_batch) {
    setup_heterogeneous(N1, N2, box, charge);
  }
  const bool full_virial = box.batch_mode ? box.batch_sample_virial && !box.batch_pppm_total_only
                                        : need_peratom_virial;

  CHECK(gpuEventRecord(het_start_event_, 0));

  for (auto& g_ptr : het_groups_) {
    HeterogeneousGroup& g = *g_ptr;
    const size_t batch_mesh = size_t(g.K0K1K2) * g.count;
    const int geometry_stride = g.kx.size() == size_t(g.K0K1K2) ? 0 : g.K0K1K2;
    CHECK(gpuStreamWaitEvent(g.stream, het_start_event_, 0));

    set_mesh_to_zero_het<<<dim3((g.K0K1K2 - 1) / 64 + 1, g.count), 64, 0, g.stream>>>(
      g.K0K1K2, g.mesh.data());
    GPU_CHECK_KERNEL

    find_mesh_het<<<dim3((g.max_atoms_in_lane - 1) / 64 + 1, g.count), 64, 0, g.stream>>>(
      g.paras.data(),
      g.boxes.data(),
      g.atom_starts.data(),
      g.atom_counts.data(),
      charge.data(),
      position_per_atom.data(),
      position_per_atom.data() + N,
      position_per_atom.data() + N * 2,
      g.mesh.data());
    GPU_CHECK_KERNEL

    if (gpufftExecC2C(g.plan, g.mesh.data(), g.mesh.data(), GPUFFT_FORWARD) != GPUFFT_SUCCESS) {
      std::cout << "GPUFFT error: ExecC2C Forward failed" << std::endl;
      exit(1);
    }

    ik_times_mesh_times_G_het<<<dim3((g.K0K1K2 - 1) / 64 + 1, g.count), 64, 0, g.stream>>>(
      g.K0K1K2,
      geometry_stride,
      g.kx.data(),
      g.ky.data(),
      g.kz.data(),
      g.G.data(),
      g.mesh.data(),
      g.mesh_fields.data(),
      g.mesh_fields.data() + 1 * batch_mesh,
      g.mesh_fields.data() + 2 * batch_mesh,
      g.mesh_fields.data() + 3 * batch_mesh);
    GPU_CHECK_KERNEL

    if (full_virial) {
      find_mesh_virial_het<<<dim3((g.K0K1K2 - 1) / 64 + 1, g.count), 64, 0, g.stream>>>(
        g.K0K1K2,
        geometry_stride,
        g.paras.data(),
        g.kx.data(),
        g.ky.data(),
        g.kz.data(),
        g.G.data(),
        g.mesh.data(),
        g.mesh_virial.data() + batch_mesh * 0,
        g.mesh_virial.data() + batch_mesh * 1,
        g.mesh_virial.data() + batch_mesh * 2,
        g.mesh_virial.data() + batch_mesh * 3,
        g.mesh_virial.data() + batch_mesh * 4,
        g.mesh_virial.data() + batch_mesh * 5);
      GPU_CHECK_KERNEL
    }

    if (gpufftExecC2C(g.plan_fields, g.mesh_fields.data(), g.mesh_fields.data(), GPUFFT_INVERSE) != GPUFFT_SUCCESS) {
      std::cout << "GPUFFT error: ExecC2C Inverse failed" << std::endl;
      exit(1);
    }

    if (full_virial) {
      if (gpufftExecC2C(g.plan_virial, g.mesh_virial.data(), g.mesh_virial.data(), GPUFFT_INVERSE) != GPUFFT_SUCCESS) {
        std::cout << "GPUFFT error: ExecC2C Inverse failed" << std::endl;
        exit(1);
      }

      find_force_virial_potential_from_field_het<<<dim3((g.max_atoms_in_lane - 1) / 64 + 1, g.count), 64, 0, g.stream>>>(
        N,
        g.paras.data(),
        g.boxes.data(),
        g.atom_starts.data(),
        g.atom_counts.data(),
        charge.data(),
        position_per_atom.data(),
        position_per_atom.data() + N,
        position_per_atom.data() + N * 2,
        g.mesh_fields.data() + 0 * batch_mesh,
        g.mesh_fields.data() + 1 * batch_mesh,
        g.mesh_fields.data() + 2 * batch_mesh,
        g.mesh_fields.data() + 3 * batch_mesh,
        g.mesh_virial.data() + batch_mesh * 0,
        g.mesh_virial.data() + batch_mesh * 1,
        g.mesh_virial.data() + batch_mesh * 2,
        g.mesh_virial.data() + batch_mesh * 3,
        g.mesh_virial.data() + batch_mesh * 4,
        g.mesh_virial.data() + batch_mesh * 5,
        D_real.data(),
        force_per_atom.data(),
        force_per_atom.data() + N,
        force_per_atom.data() + N * 2,
        virial_per_atom.data(),
        potential_per_atom.data());
      GPU_CHECK_KERNEL
    } else {
      find_force_from_field_het<<<dim3((g.max_atoms_in_lane - 1) / 64 + 1, g.count), 64, 0, g.stream>>>(
        g.paras.data(),
        g.boxes.data(),
        g.atom_starts.data(),
        g.atom_counts.data(),
        charge.data(),
        position_per_atom.data(),
        position_per_atom.data() + N,
        position_per_atom.data() + N * 2,
        g.mesh_fields.data() + 0 * batch_mesh,
        g.mesh_fields.data() + 1 * batch_mesh,
        g.mesh_fields.data() + 2 * batch_mesh,
        g.mesh_fields.data() + 3 * batch_mesh,
        D_real.data(),
        force_per_atom.data(),
        force_per_atom.data() + N,
        force_per_atom.data() + N * 2);
      GPU_CHECK_KERNEL

      if (!box.native_force_batch || box.batch_pppm_total_only) {
        find_potential_and_virial_het<<<dim3(7, g.count), 1024, 0, g.stream>>>(
          N,
          geometry_stride,
          g.paras.data(),
          g.atom_starts.data(),
          g.atom_counts.data(),
          g.mesh.data(),
          g.kx.data(),
          g.ky.data(),
          g.kz.data(),
          g.G.data(),
          virial_per_atom.data(),
          potential_per_atom.data());
        GPU_CHECK_KERNEL
      }
    }

    CHECK(gpuEventRecord(g.done_event, g.stream));
  }

  for (auto& g_ptr : het_groups_) {
    CHECK(gpuStreamWaitEvent(0, g_ptr->done_event, 0));
  }
}

void PPPM::find_force(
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
    find_force_heterogeneous(
      N, N1, N2, box, charge, position_per_atom, D_real,
      force_per_atom, virial_per_atom, potential_per_atom);
    return;
  }

  const bool first_mesh = !plan_initialized;
  find_para(N / box.batch_count, box);
  const size_t batch_mesh = size_t(para.K0K1K2) * batch_count;
  const int lane_size = (N2 - N1) / batch_count;
  const bool full_virial = box.batch_mode ? box.batch_sample_virial && !box.batch_pppm_total_only
                                        : need_peratom_virial;
  if (first_mesh) {
    print_mesh(N1, N1 + lane_size, box, charge);
  }

  bool reuse_k = batch_k_valid_;
  for (int i = 0; i < 18 && reuse_k; ++i) reuse_k = batch_cell_[i] == box.cpu_h[i];
  if (!reuse_k) {
    find_k_and_G_opt<<<(para.K0K1K2 - 1) / 64 + 1, 64>>>(
      para, kx.data(), ky.data(), kz.data(), G.data());
    GPU_CHECK_KERNEL
    batch_k_valid_ = true;
    for (int i = 0; i < 18; ++i) batch_cell_[i] = box.cpu_h[i];
  }

  set_mesh_to_zero<<<dim3((para.K0K1K2 - 1) / 64 + 1, batch_count), 64>>>(para, mesh.data());
  GPU_CHECK_KERNEL

  find_mesh<<<dim3((lane_size - 1) / 64 + 1, batch_count), 64>>>(
    N1,
    N2,
    para,
    box,
    charge.data(),
    position_per_atom.data(),
    position_per_atom.data() + N,
    position_per_atom.data() + N * 2,
    mesh.data());
  GPU_CHECK_KERNEL

  if (gpufftExecC2C(plan, mesh.data(), mesh.data(), GPUFFT_FORWARD) != GPUFFT_SUCCESS) {
    std::cout << "GPUFFT error: ExecC2C Forward failed" << std::endl;
    exit(1);
  }

  gpufftComplex* field_output = mesh_fields.data();
  if (hnemd_plan_mode) {
    pack_fields<<<dim3((para.K0K1K2 + 127) / 128, batch_count), 128>>>(
      para, kx.data(), ky.data(), kz.data(), G.data(), mesh.data(), field_output);
    GPU_CHECK_KERNEL
    if (gpufftExecC2C(plan_fields, field_output, field_output, GPUFFT_INVERSE) != GPUFFT_SUCCESS) {
      PRINT_INPUT_ERROR("PPPM packed inverse FFT failed.");
    }
    find_force_virial_potential_from_field<true><<<dim3((lane_size - 1) / 64 + 1, batch_count), 64>>>(
      N, N1, N2, para, box, charge.data(), position_per_atom.data(), position_per_atom.data() + N,
      position_per_atom.data() + 2 * N, field_output, field_output, field_output + batch_mesh,
      field_output + batch_mesh, field_output + 2 * batch_mesh, field_output + 2 * batch_mesh,
      field_output + 3 * batch_mesh, field_output + 3 * batch_mesh, field_output + 4 * batch_mesh,
      field_output + 4 * batch_mesh, D_real.data(), force_per_atom.data(), force_per_atom.data() + N,
      force_per_atom.data() + 2 * N, virial_per_atom.data(), potential_per_atom.data());
    GPU_CHECK_KERNEL
    return;
  }
  gpufftComplex* virial_output = mesh_virial.data();

  ik_times_mesh_times_G<<<dim3((para.K0K1K2 - 1) / 64 + 1, batch_count), 64>>>(
    para,
    kx.data(),
    ky.data(),
    kz.data(),
    G.data(),
    mesh.data(),
    field_output + 0 * batch_mesh,
    field_output + 1 * batch_mesh,
    field_output + 2 * batch_mesh,
    field_output + 3 * batch_mesh);
  GPU_CHECK_KERNEL

  if (full_virial) {
    find_mesh_virial<<<dim3((para.K0K1K2 - 1) / 64 + 1, batch_count), 64>>>(
      para,
      kx.data(),
      ky.data(),
      kz.data(),
      G.data(),
      mesh.data(),
      virial_output + batch_mesh * 0,
      virial_output + batch_mesh * 1,
      virial_output + batch_mesh * 2,
      virial_output + batch_mesh * 3,
      virial_output + batch_mesh * 4,
      virial_output + batch_mesh * 5);
    GPU_CHECK_KERNEL
  }

  if (gpufftExecC2C(plan_fields, field_output, field_output, GPUFFT_INVERSE) != GPUFFT_SUCCESS) {
    std::cout << "GPUFFT error: ExecC2C Inverse failed" << std::endl;
    exit(1);
  }

  if (full_virial) {
    if (gpufftExecC2C(plan_virial, mesh_virial.data(), mesh_virial.data(), GPUFFT_INVERSE) != GPUFFT_SUCCESS) {
      std::cout << "GPUFFT error: ExecC2C Inverse failed" << std::endl;
      exit(1);
    }

    // get force, virial, and potential in single kernel
    find_force_virial_potential_from_field<false><<<dim3((lane_size - 1) / 64 + 1, batch_count), 64>>>(
      N,
      N1,
      N2,
      para,
      box,
      charge.data(),
      position_per_atom.data(),
      position_per_atom.data() + N,
      position_per_atom.data() + N * 2,
      field_output + 0 * batch_mesh,
      field_output + 1 * batch_mesh,
      field_output + 2 * batch_mesh,
      field_output + 3 * batch_mesh,
      virial_output + batch_mesh * 0,
      virial_output + batch_mesh * 1,
      virial_output + batch_mesh * 2,
      virial_output + batch_mesh * 3,
      virial_output + batch_mesh * 4,
      virial_output + batch_mesh * 5,
      D_real.data(),
      force_per_atom.data(),
      force_per_atom.data() + N,
      force_per_atom.data() + N * 2,
      virial_per_atom.data(),
      potential_per_atom.data());
    GPU_CHECK_KERNEL
  } else {
    // get force only
    find_force_from_field<<<dim3((lane_size - 1) / 64 + 1, batch_count), 64>>>(
      N1,
      N2,
      para,
      box,
      charge.data(),
      position_per_atom.data(),
      position_per_atom.data() + N,
      position_per_atom.data() + N * 2,
      field_output + 0 * batch_mesh,
      field_output + 1 * batch_mesh,
      field_output + 2 * batch_mesh,
      field_output + 3 * batch_mesh,
      D_real.data(),
      force_per_atom.data(),
      force_per_atom.data() + N,
      force_per_atom.data() + N * 2,
      box.native_force_batch && box.batch_report_energy ? potential_per_atom.data() : nullptr);
    GPU_CHECK_KERNEL

    // then get average potential and virial when needed by the caller
    if (!box.native_force_batch || box.batch_pppm_total_only) {
      find_potential_and_virial<<<dim3(7, batch_count), 1024>>>(
        N,
        batch_count == 1 ? 0 : N1,
        batch_count == 1 ? N : N2,
        batch_count,
        para,
        mesh.data(),
        kx.data(),
        ky.data(),
        kz.data(),
        G.data(),
        virial_per_atom.data(),
        potential_per_atom.data());
      GPU_CHECK_KERNEL
    }
  }
}
