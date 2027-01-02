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
The k-space part of the InterfacePPPM method.
------------------------------------------------------------------------------*/

#include "interface_pppm.cuh"
#include "pppm_mesh.cuh"
#ifndef USE_HIP
#include "interface_pppm_fft.cuh"
#endif
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include <cmath>
#include <cstdio>
#include <iostream>
#include <vector>

namespace{

__host__ __device__ inline bool pppm_axis_aligned(const InterfacePPPM::Para& p)
{
  return p.b[0][1] == 0.0f && p.b[0][2] == 0.0f &&
         p.b[1][0] == 0.0f && p.b[1][2] == 0.0f &&
         p.b[2][0] == 0.0f && p.b[2][1] == 0.0f;
}

__device__ inline void pppm_read_k(
  const InterfacePPPM::Para& p, size_t n, const float* kx, const float* ky, const float* kz,
  float& x, float& y, float& z)
{
  const bool compact = p.z_count && pppm_axis_aligned(p);
  x = kx[compact ? n % p.K0K1 : n];
  y = ky[compact ? n % p.K0K1 : n];
  z = kz[compact ? n / p.K0K1 : n];
}

static bool is_good_K(int n)
{
  const int primes[4] = {2, 3, 5, 7};
  for (int p : primes) {
    while (n % p == 0) {
      n /= p;
    }
  }
  return n == 1;
}

static int get_best_K(const double required)
{
  if (!std::isfinite(required) || required > INT_MAX - 256) {
    PRINT_INPUT_ERROR("PPPM mesh axis exceeds supported index range.");
  }
  int n = static_cast<int>(std::ceil(required));
  if (n < 16) {
    n = 16;
  }
  if (n % 2 != 0) {
    ++n;
  }
  while (!is_good_K(n)) {
    if (n > INT_MAX - 258) PRINT_INPUT_ERROR("PPPM mesh axis exceeds supported index range.");
    n += 2;
  }
  return n;
}

static __constant__ float sinc_coeff[6] = {1.0f, -1.6666667e-1f, 8.3333333e-3f, -1.9841270e-4f, 2.7557319e-6f, -2.5052108e-8f};
static __constant__ float G_coeff[5] = {1.0000000e+00f, -1.6666667e+00f, 7.7777778e-01f, -8.9947090e-02f, 7.0546737e-04f};
static __constant__ float W_coeff[5][5] = {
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

static void __global__ find_k_and_G_opt(
  const InterfacePPPM::Para para,
  float* g_kx,
  float* g_ky,
  float* g_kz,
  float* g_G)
{
  size_t n = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (n < para.K0K1K2) {
    int nk[3];
    nk[2] = n / para.K0K1;
    const size_t xy = n - nk[2] * para.K0K1 + para.xy_begin;
    nk[1] = xy / para.K[0];
    nk[0] = xy % para.K[0];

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
    if (para.z_count && pppm_axis_aligned(para)) {
      if (n < para.K0K1) { g_kx[n] = kx; g_ky[n] = ky; }
      if (n % para.K0K1 == 0) g_kz[n / para.K0K1] = kz;
    } else {
      g_kx[n] = kx;
      g_ky[n] = ky;
      g_kz[n] = kz;
    }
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

static void __global__ set_mesh_to_zero(const InterfacePPPM::Para para, gpufftComplex* g_mesh)
{
  const size_t n = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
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

// Local storage is [owned z][two right halo planes][two left halo planes].
__device__ inline int slab_layer(const InterfacePPPM::Para& para, int z)
{
  if (!para.z_count) return z;
  z -= para.z_begin;
  if (z < 0) z += para.K[2];
  if (z >= para.K[2] - 2) z -= para.K[2] - (para.z_count + 4);
  return z;
}

static __global__ void find_mesh(
  const int N1,
  const int N2,
  const InterfacePPPM::Para para,
  const Box box,
  const float* g_charge,
  const double* g_x,
  const double* g_y,
  const double* g_z,
  gpufftComplex* g_mesh)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x + N1;
  if (n < N2) {
    const double x = g_x[n];
    const double y = g_y[n];
    const double z = g_z[n];
    const float q = g_charge[n];
    if (q == 0.0f) return; // Masked prefix probes do not deposit charge.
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
    int nx[5], ny[5], nz[5];
    for (int d = 0; d < 5; ++d) {
      nx[d] = get_index_within_mesh(para.K[0], ix + d - 2);
      ny[d] = get_index_within_mesh(para.K[1], iy + d - 2);
      nz[d] = get_index_within_mesh(para.K[2], iz + d - 2);
    }
    for (int n2 = 0; n2 < 5; ++n2) {
      const int layer = slab_layer(para, nz[n2]);
      if (para.z_count && layer >= para.z_count) continue;
      for (int n1 = 0; n1 < 5; ++n1) {
        for (int n0 = 0; n0 < 5; ++n0) {
          const size_t index = nx[n0] + size_t(para.K[0]) * (ny[n1] + size_t(para.K[1]) * layer);
          const float W = Wx[n0] * Wy[n1] * Wz[n2];
          atomicAdd(&g_mesh[index].x, q * W);
        }
      }
    }
  }
}

static void __global__ ik_times_mesh_times_G(
  const InterfacePPPM::Para para,
  const float* g_kx,
  const float* g_ky,
  const float* g_kz,
  const float* g_G,
  gpufftComplex* g_mesh_fft,
  gpufftComplex* g_mesh_fft_x,
  gpufftComplex* g_mesh_fft_y,
  gpufftComplex* g_mesh_fft_z, bool packed)
{
  const size_t n = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (n < para.K0K1K2) {
    float kx, ky, kz;
    pppm_read_k(para, n, g_kx, g_ky, g_kz, kx, ky, kz);
    const float G = g_G[n];
    gpufftComplex mesh_fft = g_mesh_fft[n];
    if (packed) {
      // Axis-aligned G is even. The odd derivative vanishes on its own Nyquist plane.
      const int z = int(n / para.K0K1);
      const size_t xy = n % para.K0K1 + para.xy_begin;
      if (xy % para.K[0] == para.K_half[0]) kx = 0;
      if (xy / para.K[0] == para.K_half[1]) ky = 0;
      if (z == para.K_half[2]) kz = 0;
      const float a = mesh_fft.x * G, b = mesh_fft.y * G;
      g_mesh_fft[n] = {a + a*kx, b + b*kx};
      g_mesh_fft_x[n] = {b*ky + a*kz, b*kz - a*ky};
      return;
    }
    g_mesh_fft_x[n] = {mesh_fft.y * kx * G, -mesh_fft.x * kx * G};
    g_mesh_fft_y[n] = {mesh_fft.y * ky * G, -mesh_fft.x * ky * G};
    g_mesh_fft_z[n] = {mesh_fft.y * kz * G, -mesh_fft.x * kz * G};
    g_mesh_fft[n] = {mesh_fft.x * G, mesh_fft.y * G};
  }
}

static void __global__ find_mesh_virial(
  const InterfacePPPM::Para para,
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
  const size_t n = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (n < para.K0K1K2) {
    float kx, ky, kz;
    pppm_read_k(para, n, g_kx, g_ky, g_kz, kx, ky, kz);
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
}

static __global__ void find_force_from_field(
  const int N1,
  const int N2,
  const InterfacePPPM::Para para,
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
  const int n = blockIdx.x * blockDim.x + threadIdx.x + N1;
  if (n < N2) {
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
    int nx[5], ny[5], nz[5];
    for (int d = 0; d < 5; ++d) {
      nx[d] = get_index_within_mesh(para.K[0], ix + d - 2);
      ny[d] = get_index_within_mesh(para.K[1], iy + d - 2);
      nz[d] = get_index_within_mesh(para.K[2], iz + d - 2);
    }
    for (int i2 = 0; i2 < 5; ++i2) {
      const size_t base2 = size_t(para.K[1]) * slab_layer(para, nz[i2]);
      for (int i1 = 0; i1 < 5; ++i1) {
        const float Wyz = Wy[i1] * Wz[i2];
        const size_t base12 = size_t(para.K[0]) * (ny[i1] + base2);
        for (int i0 = 0; i0 < 5; ++i0) {
          const size_t neighbor012 = nx[i0] + base12;
          const float W = Wx[i0] * Wyz;
          D_real += W * g_mesh_G[neighbor012].x;
          if (!g_mesh_fft_y_ifft) {
            E[0] += W * g_mesh_G[neighbor012].y;
            E[1] += W * g_mesh_fft_x_ifft[neighbor012].x;
            E[2] += W * g_mesh_fft_x_ifft[neighbor012].y;
          } else {
            E[0] += W * g_mesh_fft_x_ifft[neighbor012].x;
            E[1] += W * g_mesh_fft_y_ifft[neighbor012].x;
            E[2] += W * g_mesh_fft_z_ifft[neighbor012].x;
          }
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

static __global__ void find_force_virial_potential_from_field(
  const int N,
  const int N1,
  const int N2,
  const InterfacePPPM::Para para,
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
  double* g_pe,
  bool compact_virial)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x + N1;
  if (n < N2) {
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
    int nx[5], ny[5], nz[5];
    for (int d = 0; d < 5; ++d) {
      nx[d] = get_index_within_mesh(para.K[0], ix + d - 2);
      ny[d] = get_index_within_mesh(para.K[1], iy + d - 2);
      nz[d] = get_index_within_mesh(para.K[2], iz + d - 2);
    }
    for (int i2 = 0; i2 < 5; ++i2) {
      const size_t base2 = size_t(para.K[1]) * slab_layer(para, nz[i2]);
      for (int i1 = 0; i1 < 5; ++i1) {
        const float Wyz = Wy[i1] * Wz[i2];
        const size_t base12 = size_t(para.K[0]) * (ny[i1] + base2);
        for (int i0 = 0; i0 < 5; ++i0) {
          const size_t neighbor012 = nx[i0] + base12;
          const float W = Wx[i0] * Wyz;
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
    // virial order
    // xx xy xz    0 3 4
    // yx yy yz    6 1 5
    // zx zy zz    7 8 2
    g_virial[n + 0 * N] += q * V[0]; // xx
    g_virial[n + 1 * N] += q * V[1]; // yy
    g_virial[n + 2 * N] += q * V[2]; // zz
    g_virial[n + 3 * N] += q * V[3]; // xy
    g_virial[n + 5 * N] += q * V[4]; // yz
    g_virial[n + 4 * N] += q * V[5]; // xz
    if (!compact_virial) {
      g_virial[n + 6 * N] += q * V[3]; // yx
      g_virial[n + 8 * N] += q * V[4]; // zy
      g_virial[n + 7 * N] += q * V[5]; // zx
    }
    g_pe[n] += q * D_real;
  } 
}

static void __global__ find_potential_and_virial(
  const int N,
  const InterfacePPPM::Para para,
  const gpufftComplex* g_S,
  const float* g_kx,
  const float* g_ky,
  const float* g_kz,
  const float* g_G,
  double* g_virial,
  double* g_pe, bool include_energy)
{
  const int tid = threadIdx.x;
  __shared__ float s_data[7][1024];
  float data[7] = {0.0f};
  for (size_t n = tid; n < para.K0K1K2; n += 1024) {
    const gpufftComplex S = g_S[n];
    const float GSS = g_G[n] * (S.x * S.x + S.y * S.y);
    float kx, ky, kz;
    pppm_read_k(para, n, g_kx, g_ky, g_kz, kx, ky, kz);
    const float ksq = kx * kx + ky * ky + kz * kz;
    if (ksq != 0.0f) {
      const float a = 2.0f * para.alpha_factor + 2.0f / ksq;
      data[0] += GSS * (1.0f - a * kx * kx);
      data[1] += GSS * (1.0f - a * ky * ky);
      data[2] += GSS * (1.0f - a * kz * kz);
      data[3] -= GSS * (a * kx * ky);
      data[4] -= GSS * (a * ky * kz);
      data[5] -= GSS * (a * kz * kx);
      data[6] += GSS;
    }
  }
  for (int c = 0; c < 7; ++c) s_data[c][tid] = data[c];
  __syncthreads();
  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (tid < offset) {
      for (int c = 0; c < 7; ++c) s_data[c][tid] += s_data[c][tid + offset];
    }
    __syncthreads();
  }
  for (int n = tid; n < N; n += 1024) {
    g_virial[n + 0 * N] += s_data[0][0] * para.potential_factor;
    g_virial[n + 1 * N] += s_data[1][0] * para.potential_factor;
    g_virial[n + 2 * N] += s_data[2][0] * para.potential_factor;
    g_virial[n + 3 * N] += s_data[3][0] * para.potential_factor;
    g_virial[n + 6 * N] += s_data[3][0] * para.potential_factor;
    g_virial[n + 5 * N] += s_data[4][0] * para.potential_factor;
    g_virial[n + 8 * N] += s_data[4][0] * para.potential_factor;
    g_virial[n + 4 * N] += s_data[5][0] * para.potential_factor;
    g_virial[n + 7 * N] += s_data[5][0] * para.potential_factor;
    if (include_energy) g_pe[n] += s_data[6][0] * para.potential_factor;
  }
}

}

#ifndef USE_HIP
#include "interface_pppm_distributed.cuh"
#endif

void InterfacePPPM::configure_devices(const std::vector<int>& ids)
{
  if (plan_initialized || distributed) PRINT_INPUT_ERROR("Configure PPPM devices before the first force call.");
#ifdef USE_HIP
  if (ids.size() > 1) PRINT_INPUT_ERROR("Distributed PPPM requires CUDA.");
#endif
  devices = ids;
}

InterfacePPPM::InterfacePPPM()
{
  // nothing
}

InterfacePPPM::~InterfacePPPM()
{
  destroy_plans();
}

void InterfacePPPM::destroy_plans()
{
  if (plan_initialized) {
    gpufftDestroy(plan);
    plan_initialized = false;
  }
  if (plan_virial_initialized) {
    gpufftDestroy(plan_virial);
    plan_virial_initialized = false;
  }
}

void InterfacePPPM::allocate_memory()
{
  destroy_plans();
  kx.resize(para.K0K1K2);
  ky.resize(para.K0K1K2);
  kz.resize(para.K0K1K2);
  G.resize(para.K0K1K2);
  mesh.resize(para.K0K1K2);
  mesh_x.resize(para.K0K1K2);
  mesh_y.resize(para.K0K1K2);
  mesh_z.resize(para.K0K1K2);
  // para.K[2] is the slowest changing dimension; para.K[0] is the fastest changing dimension
  if (gpufftPlan3d(&plan, para.K[2], para.K[1], para.K[0], GPUFFT_C2C) != GPUFFT_SUCCESS) {
    std::cout << "GPUFFT error: Plan creation failed" << std::endl;
    exit(1);
  }
  plan_initialized = true;

  if (need_peratom_virial) {
    mesh_virial.resize(para.K0K1K2 * 6);
    if (para.K0K1K2 <= INT_MAX / 6) {
      int n[3] = {para.K[2], para.K[1], para.K[0]};
      const int distance = static_cast<int>(para.K0K1K2);
      if (gpufftPlanMany(&plan_virial, 3, n, NULL, 1, distance, NULL, 1, distance, GPUFFT_C2C, 6) != GPUFFT_SUCCESS) {
        std::cout << "GPUFFT error: plan_virial creation failed" << std::endl;
        exit(1);
      }
      plan_virial_initialized = true;
    }
  }
}

void InterfacePPPM::initialize(
  const float alpha_input, const bool need_peratom_virial_input, const double mesh_spacing_input)
{
  destroy_plans();
  distributed.reset();
  para = {};
  mesh_spacing = mesh_spacing_input;
  need_peratom_virial = need_peratom_virial_input;
  para.alpha = alpha_input;
  para.alpha_factor = 0.25f / (para.alpha * para.alpha);
}

void InterfacePPPM::find_para(const int N, const Box& box)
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
  for (int d = 0; d < 3; ++d) {
    para.b[0][d] = two_pi * (float)box.cpu_h[9 + d];
    para.b[1][d] = two_pi * (float)box.cpu_h[12 + d];
    para.b[2][d] = two_pi * (float)box.cpu_h[15 + d];
  }
  PPPMMesh metadata;
  if (!pppm_mesh_metadata(para.K, sizeof(gpufftComplex), metadata)) {
    PRINT_INPUT_ERROR("PPPM mesh size or allocation overflows.");
  }
  if (metadata.points != para.K0K1K2 || (!plan_initialized && !distributed)
#ifndef USE_HIP
      || (distributed && distributed->compact_k != pppm_axis_aligned(para))
#endif
      ) {
    int device;
#ifdef USE_HIP
    CHECK(hipGetDevice(&device));
#else
    CHECK(cudaGetDevice(&device));
#endif
    gpuDeviceProp properties;
    CHECK(gpuGetDeviceProperties(&properties, device));
    if (devices.size() < 2 && metadata.blocks > static_cast<size_t>(properties.maxGridSize[0])) {
      PRINT_INPUT_ERROR("PPPM mesh exceeds the GPU kernel launch limit.");
    }
    para.K0K1 = metadata.stride;
    para.K0K1K2 = metadata.points;
#ifndef USE_HIP
    if (devices.size() > 1) {
      distributed.reset();
      distributed = std::make_shared<Distributed>(devices, para, need_peratom_virial);
    } else
#endif
      allocate_memory();
  }
  para.potential_factor = K_C_SP / N;
}

void InterfacePPPM::print_mesh(const int N1, const int N2, const Box& box, const GPU_Vector<float>& charge)
{
  const double volume = box.get_volume();
  printf(
    "PPPM mesh: %d x %d x %d (target spacing %.17g A; actual spacing %.17g %.17g %.17g A).\n",
    para.K[0],
    para.K[1],
    para.K[2],
    mesh_spacing,
    volume / box.get_area(0) / para.K[0],
    volume / box.get_area(1) / para.K[1],
    volume / box.get_area(2) / para.K[2]);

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

void InterfacePPPM::find_force(
  const int N,
  const int N1,
  const int N2,
  const Box& box,
  const GPU_Vector<float>& charge,
  const GPU_Vector<double>& position_per_atom,
  GPU_Vector<float>& D_real,
  GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& virial_per_atom,
  GPU_Vector<double>& potential_per_atom,
  const float* probe_charge, const bool field_only, const bool same_frame)
{
  const bool first_mesh = !plan_initialized && !distributed;
  const Para previous_para = para;
  if (!probe_charge || !same_frame || first_mesh) find_para(N, box);
  bool mesh_changed = first_mesh || previous_para.two_pi_over_V != para.two_pi_over_V;
  for (int d = 0; d < 3; ++d) {
    mesh_changed = mesh_changed || previous_para.K[d] != para.K[d];
    for (int e = 0; e < 3; ++e)
      mesh_changed = mesh_changed || previous_para.b[d][e] != para.b[d][e];
  }
  const bool skip_energy_virial = probe_charge || field_only;
  if (first_mesh && !probe_charge) {
    print_mesh(N1, N2, box, charge);
  }
#ifndef USE_HIP
  if (distributed) {
    if (N1 != 0 || N2 != N) PRINT_INPUT_ERROR("Distributed PPPM expects the whole periodic cell.");
    distributed->solve(para, box, N, position_per_atom.data(), charge.data(), probe_charge,
      mesh_changed, skip_energy_virial, same_frame, D_real.data(), force_per_atom.data(),
      virial_per_atom.data(), potential_per_atom.data());
    return;
  }
#endif

  if (mesh_changed) {
    find_k_and_G_opt<<<(para.K0K1K2 - 1) / 64 + 1, 64>>>(
      para,
      kx.data(),
      ky.data(),
      kz.data(),
      G.data());
    GPU_CHECK_KERNEL
  }

  set_mesh_to_zero<<<(para.K0K1K2 - 1) / 64 + 1, 64>>>(para, mesh.data());
  GPU_CHECK_KERNEL

  find_mesh<<<(N - 1) / 64 + 1, 64>>>(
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

  if (need_peratom_virial && !skip_energy_virial) {
    find_mesh_virial<<<(para.K0K1K2 - 1) / 64 + 1, 64>>>(
      para,
      kx.data(),
      ky.data(),
      kz.data(),
      G.data(),
      mesh.data(),
      mesh_virial.data() + para.K0K1K2 * 0,
      mesh_virial.data() + para.K0K1K2 * 1,
      mesh_virial.data() + para.K0K1K2 * 2,
      mesh_virial.data() + para.K0K1K2 * 3,
      mesh_virial.data() + para.K0K1K2 * 4,
      mesh_virial.data() + para.K0K1K2 * 5);
    GPU_CHECK_KERNEL
  }

  if (!need_peratom_virial && !skip_energy_virial) {
    find_potential_and_virial<<<1, 1024>>>(
      N,
      para,
      mesh.data(),
      kx.data(),
      ky.data(),
      kz.data(),
      G.data(),
      virial_per_atom.data(),
      potential_per_atom.data(), false);
    GPU_CHECK_KERNEL
  }

  const bool packed = pppm_axis_aligned(para) && (!need_peratom_virial || skip_energy_virial);
  ik_times_mesh_times_G<<<(para.K0K1K2 - 1) / 64 + 1, 64>>>(
    para,
    kx.data(),
    ky.data(),
    kz.data(),
    G.data(),
    mesh.data(),
    mesh_x.data(),
    mesh_y.data(),
    mesh_z.data(), packed);
  GPU_CHECK_KERNEL

  if (gpufftExecC2C(plan, mesh.data(), mesh.data(), GPUFFT_INVERSE) != GPUFFT_SUCCESS) {
    std::cout << "GPUFFT error: ExecC2C Inverse failed" << std::endl;
    exit(1);
  }

  if (gpufftExecC2C(plan, mesh_x.data(), mesh_x.data(), GPUFFT_INVERSE) != GPUFFT_SUCCESS) {
    std::cout << "GPUFFT error: ExecC2C Inverse failed" << std::endl;
    exit(1);
  }

  if (!packed && gpufftExecC2C(plan, mesh_y.data(), mesh_y.data(), GPUFFT_INVERSE) != GPUFFT_SUCCESS) {
    std::cout << "GPUFFT error: ExecC2C Inverse failed" << std::endl;
    exit(1);
  }

  if (!packed && gpufftExecC2C(plan, mesh_z.data(), mesh_z.data(), GPUFFT_INVERSE) != GPUFFT_SUCCESS) {
    std::cout << "GPUFFT error: ExecC2C Inverse failed" << std::endl;
    exit(1);
  }

  if (need_peratom_virial && !skip_energy_virial) {
    const int transforms = plan_virial_initialized ? 1 : 6;
    for (int component = 0; component < transforms; ++component) {
      gpufftComplex* component_mesh = mesh_virial.data() + para.K0K1K2 * component;
      if (gpufftExecC2C(plan_virial_initialized ? plan_virial : plan, component_mesh, component_mesh, GPUFFT_INVERSE) != GPUFFT_SUCCESS) {
        std::cout << "GPUFFT error: ExecC2C Inverse failed" << std::endl;
        exit(1);
      }
    }

    // get force, virial, and potential in single kernel
    find_force_virial_potential_from_field<<<(N - 1) / 64 + 1, 64>>>(
      N,
      N1,
      N2,
      para,
      box,
      charge.data(),
      position_per_atom.data(),
      position_per_atom.data() + N,
      position_per_atom.data() + N * 2,
      mesh.data(),
      mesh_x.data(),
      mesh_y.data(),
      mesh_z.data(),
      mesh_virial.data() + para.K0K1K2 * 0,
      mesh_virial.data() + para.K0K1K2 * 1,
      mesh_virial.data() + para.K0K1K2 * 2,
      mesh_virial.data() + para.K0K1K2 * 3,
      mesh_virial.data() + para.K0K1K2 * 4,
      mesh_virial.data() + para.K0K1K2 * 5,
      D_real.data(),
      force_per_atom.data(),
      force_per_atom.data() + N,
      force_per_atom.data() + N * 2,
      virial_per_atom.data(),
      potential_per_atom.data(), false);
    GPU_CHECK_KERNEL
  } else {
    // get force only
    find_force_from_field<<<(N - 1) / 64 + 1, 64>>>(
      N1,
      N2,
      para,
      box,
      probe_charge ? probe_charge : charge.data(),
      position_per_atom.data(),
      position_per_atom.data() + N,
      position_per_atom.data() + N * 2,
      mesh.data(),
      mesh_x.data(),
      packed ? nullptr : mesh_y.data(),
      packed ? nullptr : mesh_z.data(),
      D_real.data(),
      force_per_atom.data(),
      force_per_atom.data() + N,
      force_per_atom.data() + N * 2,
      skip_energy_virial ? nullptr : potential_per_atom.data());
    GPU_CHECK_KERNEL
  }
}
