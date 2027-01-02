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

#ifdef USE_HIP
#define gpufftExecR2C hipfftExecR2C
#define gpufftExecC2R hipfftExecC2R
#define GPUFFT_R2C HIPFFT_R2C
#define GPUFFT_C2R HIPFFT_C2R
#else
#define gpufftExecR2C cufftExecR2C
#define gpufftExecC2R cufftExecC2R
#define GPUFFT_R2C CUFFT_R2C
#define GPUFFT_C2R CUFFT_C2R
#endif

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

// The real grid and its half spectrum share the same storage, padded along x.
__host__ __device__ static inline int half_mesh(const PPPM::Para& p)
{
  return (p.K[0] / 2 + 1) * p.K[1] * p.K[2];
}

template<bool real>
__device__ static inline float field_value(const gpufftComplex* field, int i)
{
  return real ? reinterpret_cast<const float*>(field)[i] : field[i].x;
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
  gpufftComplex* g_mesh, bool real)
{
  const int lane_size = (N2 - N1) / box.batch_count;
  const int n = blockIdx.x * blockDim.x + threadIdx.x + N1 + blockIdx.y * lane_size;
  g_mesh += size_t(blockIdx.y) * (real ? half_mesh(para) : para.K0K1K2);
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
    int nx[5], ny[5], nz[5];
    for (int d = 0; d < 5; ++d) {
      nx[d] = get_index_within_mesh(para.K[0], ix + d - 2);
      ny[d] = get_index_within_mesh(para.K[1], iy + d - 2);
      nz[d] = get_index_within_mesh(para.K[2], iz + d - 2);
    }
    for (int n2 = 0; n2 < 5; ++n2) {
      for (int n1 = 0; n1 < 5; ++n1) {
        for (int n0 = 0; n0 < 5; ++n0) {
          const int neighbor012 = nx[n0] + (real ? 2 * (para.K[0] / 2 + 1) : para.K[0]) * (ny[n1] + para.K[1] * nz[n2]);
          const float W = Wx[n0] * Wy[n1] * Wz[n2];
          if (real) atomicAdd(reinterpret_cast<float*>(g_mesh) + neighbor012, q * W);
          else atomicAdd(&g_mesh[neighbor012].x, q * W);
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

template <bool packed>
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
  g_mesh_G += size_t(blockIdx.y) * (packed ? half_mesh(para) : para.K0K1K2);
  g_mesh_fft_x_ifft += size_t(blockIdx.y) * (packed ? half_mesh(para) : para.K0K1K2);
  g_mesh_fft_y_ifft += size_t(blockIdx.y) * (packed ? half_mesh(para) : para.K0K1K2);
  g_mesh_fft_z_ifft += size_t(blockIdx.y) * (packed ? half_mesh(para) : para.K0K1K2);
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
    int nx[5], ny[5], nz[5];
    for (int d = 0; d < 5; ++d) {
      nx[d] = get_index_within_mesh(para.K[0], ix + d - 2);
      ny[d] = get_index_within_mesh(para.K[1], iy + d - 2);
      nz[d] = get_index_within_mesh(para.K[2], iz + d - 2);
    }
    const int stride0 = packed ? 2 * (para.K[0] / 2 + 1) : para.K[0];
    for (int i2 = 0; i2 < 5; ++i2) {
      const int base2 = para.K[1] * nz[i2];
      for (int i1 = 0; i1 < 5; ++i1) {
        const float Wyz = Wy[i1] * Wz[i2];
        const int base12 = stride0 * (ny[i1] + base2);
        for (int i0 = 0; i0 < 5; ++i0) {
          const int neighbor012 = nx[i0] + base12;
          const float W = Wx[i0] * Wyz;
          D_real += W * field_value<packed>(g_mesh_G, neighbor012);
          E[0] += W * field_value<packed>(g_mesh_fft_x_ifft, neighbor012);
          E[1] += W * field_value<packed>(g_mesh_fft_y_ifft, neighbor012);
          E[2] += W * field_value<packed>(g_mesh_fft_z_ifft, neighbor012);
        }
      }
    }
    g_D_real[n] = 2.0f * K_C_SP * D_real;
    if (g_pe) g_pe[n] += (K_C_SP * g_charge[n]) * D_real;
    if (g_fx) {
      g_fx[n] += q * E[0];
      g_fy[n] += q * E[1];
      g_fz[n] += q * E[2];
    }
  } 
}

// H(A)(k)=(A(k)+conj(A(-k)))/2. IFFT(H(A)+i H(B)) = Re(ifft(A))+i Re(ifft(B)).
// Project the *discrete* fields, including Nyquist planes and self-paired modes.
template <int Fields>
__device__ inline void mesh_fields_at_k(
  const PPPM::Para& p, float x, float y, float z, float g, gpufftComplex s, gpufftComplex* h)
{
  h[0] = {s.x * g, s.y * g};
  if (Fields == 7) {
    write_mesh_virial(p, 0, x, y, z, g, s, h + 1, h + 2, h + 3, h + 4, h + 5, h + 6);
    return;
  }
  h[1] = {s.y * x * g, -s.x * x * g};
  h[2] = {s.y * y * g, -s.x * y * g};
  h[3] = {s.y * z * g, -s.x * z * g};
  if (Fields == 10) write_mesh_virial(p, 0, x, y, z, g, s, h + 4, h + 5, h + 6, h + 7, h + 8, h + 9);
}

template<int Fields>
static __global__ void real_fields(PPPM::Para p, const float* x, const float* y, const float* z,
  const float* g, const gpufftComplex* spectrum, gpufftComplex* out)
{
  const int m = blockDim.x * blockIdx.x + threadIdx.x, half = half_mesh(p);
  if (m >= half) return;
  const int pitch = p.K[0] / 2 + 1;
  const int a = m % pitch, b = m / pitch % p.K[1], c = m / pitch / p.K[1];
  const int i = a + b * p.K[0] + c * p.K0K1;
  const int j = (a ? p.K[0]-a : 0) + (b ? p.K[1]-b : 0) * p.K[0] + (c ? p.K[2]-c : 0) * p.K0K1;
  const size_t idx = size_t(blockIdx.y) * half + m;
  const auto s = spectrum[idx];
  gpufftComplex u[Fields], v[Fields];
  mesh_fields_at_k<Fields>(p, x[i], y[i], z[i], g[i], s, u);
  mesh_fields_at_k<Fields>(p, x[j], y[j], z[j], g[j], {s.x, -s.y}, v);
  // Project both discrete wavevectors, including Nyquist and self-conjugate modes.
  for (int d = 0; d < Fields; ++d)
    out[idx + size_t(d) * gridDim.y * half] = {0.5f*(u[d].x+v[d].x), 0.5f*(u[d].y-v[d].y)};
}

template <bool heterogeneous, bool full = true>
__global__ void pack_fields(
  const PPPM::Para p0, const PPPM::Para* paras, const int geometry_repeat,
  const float* x, const float* y, const float* z,
  const float* g, const gpufftComplex* s, gpufftComplex* out)
{
  const PPPM::Para p = heterogeneous ? paras[blockIdx.y] : p0;
  if (heterogeneous) {
    const size_t offset = size_t(blockIdx.y / geometry_repeat) * p.K0K1K2;
    x += offset;
    y += offset;
    z += offset;
    g += offset;
  }
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= p.K0K1K2) return;
  int c = i / p.K0K1, b = (i - c * p.K0K1) / p.K[0], a = i - c * p.K0K1 - b * p.K[0];
  int j = (a ? p.K[0] - a : 0) + (b ? p.K[1] - b : 0) * p.K[0] +
          (c ? p.K[2] - c : 0) * p.K0K1;
  const size_t begin = size_t(blockIdx.y) * p.K0K1K2, stride = size_t(gridDim.y) * p.K0K1K2;
  gpufftComplex u[full ? 10 : 4], v[full ? 10 : 4];
  mesh_fields_at_k<full ? 10 : 4>(p, x[i], y[i], z[i], g[i], s[begin + i], u);
  mesh_fields_at_k<full ? 10 : 4>(p, x[j], y[j], z[j], g[j], s[begin + j], v);
#pragma unroll
  for (int t = 0; t < (full ? 10 : 4); t += 2) {
    out[begin + i + (t / 2) * stride] = {
      0.5f * ((u[t].x + v[t].x) - (u[t + 1].y - v[t + 1].y)),
      0.5f * ((u[t].y - v[t].y) + (u[t + 1].x + v[t + 1].x))};
  }
}

template <bool packed, bool NeedForce = true>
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
  g_mesh_G += size_t(blockIdx.y) * (packed ? half_mesh(para) : para.K0K1K2);
  if (NeedForce) {
    g_mesh_fft_x_ifft += size_t(blockIdx.y) * (packed ? half_mesh(para) : para.K0K1K2);
    g_mesh_fft_y_ifft += size_t(blockIdx.y) * (packed ? half_mesh(para) : para.K0K1K2);
    g_mesh_fft_z_ifft += size_t(blockIdx.y) * (packed ? half_mesh(para) : para.K0K1K2);
  }
  g_mesh_virial_xx += size_t(blockIdx.y) * (packed ? half_mesh(para) : para.K0K1K2);
  g_mesh_virial_yy += size_t(blockIdx.y) * (packed ? half_mesh(para) : para.K0K1K2);
  g_mesh_virial_zz += size_t(blockIdx.y) * (packed ? half_mesh(para) : para.K0K1K2);
  g_mesh_virial_xy += size_t(blockIdx.y) * (packed ? half_mesh(para) : para.K0K1K2);
  g_mesh_virial_yz += size_t(blockIdx.y) * (packed ? half_mesh(para) : para.K0K1K2);
  g_mesh_virial_zx += size_t(blockIdx.y) * (packed ? half_mesh(para) : para.K0K1K2);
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
    int nx[5], ny[5], nz[5];
    for (int d = 0; d < 5; ++d) {
      nx[d] = get_index_within_mesh(para.K[0], ix + d - 2);
      ny[d] = get_index_within_mesh(para.K[1], iy + d - 2);
      nz[d] = get_index_within_mesh(para.K[2], iz + d - 2);
    }
    const int stride0 = packed ? 2 * (para.K[0] / 2 + 1) : para.K[0];
    for (int i2 = 0; i2 < 5; ++i2) {
      const int base2 = para.K[1] * nz[i2];
      for (int i1 = 0; i1 < 5; ++i1) {
        const float Wyz = Wy[i1] * Wz[i2];
        const int base12 = stride0 * (ny[i1] + base2);
        for (int i0 = 0; i0 < 5; ++i0) {
          const int neighbor012 = nx[i0] + base12;
          const float W = Wx[i0] * Wyz;
          D_real += W * field_value<packed>(g_mesh_G, neighbor012);
          if (NeedForce) {
            E[0] += W * field_value<packed>(g_mesh_fft_x_ifft, neighbor012);
            E[1] += W * field_value<packed>(g_mesh_fft_y_ifft, neighbor012);
            E[2] += W * field_value<packed>(g_mesh_fft_z_ifft, neighbor012);
          }
          V[0] += W * field_value<packed>(g_mesh_virial_xx, neighbor012);
          V[1] += W * field_value<packed>(g_mesh_virial_yy, neighbor012);
          V[2] += W * field_value<packed>(g_mesh_virial_zz, neighbor012);
          V[3] += W * field_value<packed>(g_mesh_virial_xy, neighbor012);
          V[4] += W * field_value<packed>(g_mesh_virial_yz, neighbor012);
          V[5] += W * field_value<packed>(g_mesh_virial_zx, neighbor012);
        }
      }
    }
    g_D_real[n] = 2.0f * K_C_SP * D_real;
    if (NeedForce) {
      g_fx[n] += 2.0f * q * E[0];
      g_fy[n] += 2.0f * q * E[1];
      g_fz[n] += 2.0f * q * E[2];
    }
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
  double* g_pe, bool real)
{
  const int lane_size = (N2 - N1) / batch_count;
  g_S += size_t(blockIdx.y) * (real ? half_mesh(para) : para.K0K1K2);
  const int tid = threadIdx.x;
  int number_of_batches = (para.K0K1K2 - 1) / 1024 + 1;
  __shared__ float s_data[7][1024];
  float data[7] = {0.0f};
  for (int batch = 0; batch < number_of_batches; ++batch) {
    const int n = tid + batch * 1024;
    if (n < para.K0K1K2) {
      int index = n;
      if (real) {
        int a = n % para.K[0], b = n / para.K[0] % para.K[1], c = n / para.K0K1;
        if (a > para.K[0] / 2) {
          a = para.K[0] - a;
          if (b) b = para.K[1] - b;
          if (c) c = para.K[2] - c;
        }
        index = a + (para.K[0] / 2 + 1) * (b + para.K[1] * c);
      }
      const gpufftComplex S = g_S[index];
      const float GSS = g_G[n] * (S.x * S.x + S.y * S.y);
      const float kx = g_kx[n], ky = g_ky[n], kz = g_kz[n];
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
  }
  for (int c = 0; c < 7; ++c) s_data[c][tid] = data[c];
  __syncthreads();
  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (tid < offset) {
      for (int c = 0; c < 7; ++c) s_data[c][tid] += s_data[c][tid + offset];
    }
    __syncthreads();
  }
  number_of_batches = (lane_size - 1) / 1024 + 1;
  for (int batch = 0; batch < number_of_batches; ++batch) {
    const int n = N1 + blockIdx.y * lane_size + tid + batch * 1024;
    if (n < N1 + (blockIdx.y + 1) * lane_size) {
      g_virial[n + 0 * N] += s_data[0][0] * para.potential_factor;
      g_virial[n + 1 * N] += s_data[1][0] * para.potential_factor;
      g_virial[n + 2 * N] += s_data[2][0] * para.potential_factor;
      g_virial[n + 3 * N] += s_data[3][0] * para.potential_factor;
      g_virial[n + 6 * N] += s_data[3][0] * para.potential_factor;
      g_virial[n + 5 * N] += s_data[4][0] * para.potential_factor;
      g_virial[n + 8 * N] += s_data[4][0] * para.potential_factor;
      g_virial[n + 4 * N] += s_data[5][0] * para.potential_factor;
      g_virial[n + 7 * N] += s_data[5][0] * para.potential_factor;
      g_pe[n] += s_data[6][0] * para.potential_factor;
    }
  }
}

void __global__ find_k_and_G_opt_het(
  const int K0K1K2,
  const int geometry_repeat,
  const PPPM::Para* g_paras,
  float* g_kx,
  float* g_ky,
  float* g_kz,
  float* g_G)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < K0K1K2) {
    const PPPM::Para para = g_paras[blockIdx.y * geometry_repeat];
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
    int nx[5], ny[5], nz[5];
    for (int d = 0; d < 5; ++d) {
      nx[d] = get_index_within_mesh(para.K[0], ix + d - 2);
      ny[d] = get_index_within_mesh(para.K[1], iy + d - 2);
      nz[d] = get_index_within_mesh(para.K[2], iz + d - 2);
    }
    for (int n2 = 0; n2 < 5; ++n2) {
      for (int n1 = 0; n1 < 5; ++n1) {
        for (int n0 = 0; n0 < 5; ++n0) {
          const int neighbor012 = nx[n0] + para.K[0] * (ny[n1] + para.K[1] * nz[n2]);
          const float W = Wx[n0] * Wy[n1] * Wz[n2];
          atomicAdd(&g_mesh[neighbor012].x, q * W);
        }
      }
    }
  }
}

void __global__ ik_times_mesh_times_G_het(
  const int K0K1K2,
  const int geometry_repeat,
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
  const size_t geometry_offset = size_t(blockIdx.y / geometry_repeat) * K0K1K2;
  g_kx += geometry_offset;
  g_ky += geometry_offset;
  g_kz += geometry_offset;
  g_G += geometry_offset;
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
  const int geometry_repeat,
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
  const size_t geometry_offset = size_t(blockIdx.y / geometry_repeat) * K0K1K2;
  g_kx += geometry_offset;
  g_ky += geometry_offset;
  g_kz += geometry_offset;
  g_G += geometry_offset;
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

template <bool packed>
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
  double* g_fz,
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
    int nx[5], ny[5], nz[5];
    for (int d = 0; d < 5; ++d) {
      nx[d] = get_index_within_mesh(para.K[0], ix + d - 2);
      ny[d] = get_index_within_mesh(para.K[1], iy + d - 2);
      nz[d] = get_index_within_mesh(para.K[2], iz + d - 2);
    }
    for (int i2 = 0; i2 < 5; ++i2) {
      const int base2 = para.K[1] * nz[i2];
      for (int i1 = 0; i1 < 5; ++i1) {
        const float Wyz = Wy[i1] * Wz[i2];
        const int base12 = para.K[0] * (ny[i1] + base2);
        for (int i0 = 0; i0 < 5; ++i0) {
          const int neighbor012 = nx[i0] + base12;
          const float W = Wx[i0] * Wyz;
          D_real += W * g_mesh_G[neighbor012].x;
          E[0] += W * (packed ? g_mesh_G[neighbor012].y : g_mesh_fft_x_ifft[neighbor012].x);
          E[1] += W * g_mesh_fft_y_ifft[neighbor012].x;
          E[2] += W * (packed ? g_mesh_fft_y_ifft[neighbor012].y : g_mesh_fft_z_ifft[neighbor012].x);
        }
      }
    }
    g_D_real[n] = 2.0f * K_C_SP * D_real;
    if (g_pe) g_pe[n] += (K_C_SP * g_charge[n]) * D_real;
    if (g_fx) {
      g_fx[n] += q * E[0];
      g_fy[n] += q * E[1];
      g_fz[n] += q * E[2];
    }
  }
}

template <bool packed>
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
    int nx[5], ny[5], nz[5];
    for (int d = 0; d < 5; ++d) {
      nx[d] = get_index_within_mesh(para.K[0], ix + d - 2);
      ny[d] = get_index_within_mesh(para.K[1], iy + d - 2);
      nz[d] = get_index_within_mesh(para.K[2], iz + d - 2);
    }
    for (int i2 = 0; i2 < 5; ++i2) {
      const int base2 = para.K[1] * nz[i2];
      for (int i1 = 0; i1 < 5; ++i1) {
        const float Wyz = Wy[i1] * Wz[i2];
        const int base12 = para.K[0] * (ny[i1] + base2);
        for (int i0 = 0; i0 < 5; ++i0) {
          const int neighbor012 = nx[i0] + base12;
          const float W = Wx[i0] * Wyz;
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
    if (g_fx) {
      g_fx[n] += 2.0f * q * E[0];
      g_fy[n] += 2.0f * q * E[1];
      g_fz[n] += 2.0f * q * E[2];
    }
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
  const int geometry_repeat,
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
  const size_t geometry_offset = size_t(blockIdx.y / geometry_repeat) * para.K0K1K2;
  g_kx += geometry_offset;
  g_ky += geometry_offset;
  g_kz += geometry_offset;
  g_G += geometry_offset;
  const int tid = threadIdx.x;
  int number_of_batches = (para.K0K1K2 - 1) / 1024 + 1;
  __shared__ float s_data[7][1024];
  float data[7] = {0.0f};
  for (int batch = 0; batch < number_of_batches; ++batch) {
    const int n = tid + batch * 1024;
    if (n < para.K0K1K2) {
      const gpufftComplex S = g_S[n];
      const float GSS = g_G[n] * (S.x * S.x + S.y * S.y);
      const float kx = g_kx[n], ky = g_ky[n], kz = g_kz[n];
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
  }
  for (int c = 0; c < 7; ++c) s_data[c][tid] = data[c];
  __syncthreads();
  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (tid < offset) {
      for (int c = 0; c < 7; ++c) s_data[c][tid] += s_data[c][tid + offset];
    }
    __syncthreads();
  }
  number_of_batches = (lane_size - 1) / 1024 + 1;
  for (int batch = 0; batch < number_of_batches; ++batch) {
    const int n = atom_start + tid + batch * 1024;
    if (n < atom_start + lane_size) {
      g_virial[n + 0 * N] += s_data[0][0] * para.potential_factor;
      g_virial[n + 1 * N] += s_data[1][0] * para.potential_factor;
      g_virial[n + 2 * N] += s_data[2][0] * para.potential_factor;
      g_virial[n + 3 * N] += s_data[3][0] * para.potential_factor;
      g_virial[n + 6 * N] += s_data[3][0] * para.potential_factor;
      g_virial[n + 5 * N] += s_data[4][0] * para.potential_factor;
      g_virial[n + 8 * N] += s_data[4][0] * para.potential_factor;
      g_virial[n + 4 * N] += s_data[5][0] * para.potential_factor;
      g_virial[n + 7 * N] += s_data[5][0] * para.potential_factor;
      g_pe[n] += s_data[6][0] * para.potential_factor;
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
    plan_initialized = false;
  }
  if (plan_fields_initialized) {
    gpufftDestroy(plan_fields);
    plan_fields_initialized = false;
    plan_fields_count_ = 0;
  }
  if (plan_virial_initialized) {
    gpufftDestroy(plan_virial);
    plan_virial_initialized = false;
  }
}

void PPPM::allocate_memory(const bool batch_mode, const bool hnemd_mode, const bool no_force_fields)
{
  destroy_plans();
  batch_k_valid_ = false;
  kx.resize(para.K0K1K2);
  ky.resize(para.K0K1K2);
  kz.resize(para.K0K1K2);
  G.resize(para.K0K1K2);
  const size_t batch_mesh = size_t(para.K0K1K2) * batch_count;
  const size_t half_batch = size_t(half_mesh(para)) * batch_count;
  mesh.resize(hnemd_mode ? half_batch : batch_mesh);
  hnemd_plan_mode = hnemd_mode;
  for (int d = 0; d < 3; ++d) plan_mesh_[d] = para.K[d];
  const int fields_n = no_force_fields ? 7 : 10;
  const bool need_fields_plan = batch_mode || need_peratom_virial;
  const bool need_force_plan = hnemd_mode ? !no_force_fields : (batch_mode || !need_peratom_virial);
  const size_t real_field_slots = need_fields_plan
    ? (no_force_fields ? 7 : (need_peratom_virial && !batch_mode ? 10 : 4))
    : 4;
  mesh_fields.resize(hnemd_mode ? real_field_slots * half_batch : 4 * batch_mesh);
  if (hnemd_mode) { GPU_Vector<gpufftComplex> empty; mesh_virial.swap(empty); }
  // para.K[2] is the slowest changing dimension; para.K[0] is the fastest changing dimension
  int n[3] = {para.K[2], para.K[1], para.K[0]};
  if (hnemd_mode) {
    const int half = half_mesh(para);
    int complex_shape[] = {n[0], n[1], n[2] / 2 + 1};
    int real_shape[] = {n[0], n[1], 2 * complex_shape[2]};
    if (gpufftPlanMany(&plan, 3, n, real_shape, 1, 2*half, complex_shape, 1, half, GPUFFT_R2C, batch_count) != GPUFFT_SUCCESS ||
        (need_fields_plan && gpufftPlanMany(&plan_fields, 3, n, complex_shape, 1, half, real_shape, 1, 2*half, GPUFFT_C2R, fields_n*batch_count) != GPUFFT_SUCCESS) ||
        (need_force_plan && gpufftPlanMany(&plan_virial, 3, n, complex_shape, 1, half, real_shape, 1, 2*half, GPUFFT_C2R, 4*batch_count) != GPUFFT_SUCCESS))
      PRINT_INPUT_ERROR("PPPM real FFT plan creation failed.");
    plan_initialized = true;
    plan_fields_initialized = need_fields_plan;
    plan_fields_count_ = need_fields_plan ? fields_n : 0;
    plan_virial_initialized = need_force_plan;
    return;
  }
  if (gpufftPlanMany(&plan, 3, n, NULL, 1, para.K0K1K2, NULL, 1, para.K0K1K2, GPUFFT_C2C, batch_count) != GPUFFT_SUCCESS) {
    std::cout << "GPUFFT error: Plan creation failed" << std::endl;
    exit(1);
  }
  if (gpufftPlanMany(&plan_fields, 3, n, NULL, 1, para.K0K1K2, NULL, 1, para.K0K1K2, GPUFFT_C2C, 4 * batch_count) != GPUFFT_SUCCESS) {
    gpufftDestroy(plan);
    std::cout << "GPUFFT error: field plan creation failed" << std::endl;
    exit(1);
  }
  plan_initialized = true;
  plan_fields_initialized = true;

  if (need_peratom_virial || batch_mode) {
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
  const bool full_virial = box.batch_mode ? (box.batch_sample_virial && !box.batch_pppm_total_only)
                                        : (need_peratom_virial && box.needs_virial() && !box.batch_pppm_total_only);
  const bool no_force_fields = full_virial && box.skip_force;
  const int desired_fields_count = no_force_fields ? 7 : 10;
  const bool hnemd_mode = (box.batch_boxes_host == nullptr);
  const bool need_virial_plan = hnemd_mode ? (!full_virial || !no_force_fields) : box.batch_mode;
  if (number_of_points != para.K0K1K2 || para.K[0] != plan_mesh_[0] ||
      para.K[1] != plan_mesh_[1] || para.K[2] != plan_mesh_[2] ||
      box.batch_count != batch_count || !plan_initialized ||
      (hnemd_mode != hnemd_plan_mode) ||
      (full_virial && (!plan_fields_initialized || (hnemd_mode && plan_fields_count_ != desired_fields_count))) ||
      (need_virial_plan && !plan_virial_initialized)) {
    batch_count = box.batch_count;
    para.K0K1 = para.K[0] * para.K[1];
    para.K0K1K2 = static_cast<int>(number_of_points);
    allocate_memory(box.batch_mode, hnemd_mode, no_force_fields);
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

static __global__ void refresh_npt_geometry(
  int count, int first, int atoms_per_lane, const Box* source,
  PPPM::Para* paras, Box* boxes, int* starts, int* counts)
{
  const int lane = blockIdx.x * blockDim.x + threadIdx.x;
  if (lane >= count) return;
  const Box cell = source[lane];
  const double* h = cell.cpu_h;
  const double volume = fabs(
    h[0] * (h[4] * h[8] - h[5] * h[7]) +
    h[1] * (h[5] * h[6] - h[3] * h[8]) +
    h[2] * (h[3] * h[7] - h[4] * h[6]));
  PPPM::Para p = paras[lane];
  const float two_pi = 6.2831853f;
  p.two_pi_over_V = two_pi / volume;
  p.potential_factor = K_C_SP / atoms_per_lane;
  for (int d = 0; d < 3; ++d) {
    p.b[0][d] = two_pi * (float)h[9 + d];
    p.b[1][d] = two_pi * (float)h[12 + d];
    p.b[2][d] = two_pi * (float)h[15 + d];
  }
  paras[lane] = p;
  boxes[lane] = cell;
  starts[lane] = first + lane * atoms_per_lane;
  counts[lane] = atoms_per_lane;
}

void PPPM::setup_heterogeneous(
  const int N1,
  const int N2,
  const Box& box,
  const bool packed)
{
  const float two_pi = 6.2831853f;
  const int total_atoms = N2 - N1;

  if (het_initialized_ && box.npt_batch && packed && het_packed_mode_ &&
      box.batch_boxes_device && box.batch_boxes_host && box.batch_count > 0 &&
      total_atoms > 0 && total_atoms % box.batch_count == 0 && het_groups_.size() == 1) {
    auto& g = *het_groups_[0];
    const int lane_size = total_atoms / box.batch_count;
    bool reuse = g.count == box.batch_count && g.lanes.size() == size_t(box.batch_count) &&
      g.K0K1K2 > 0 && g.kx.size() == size_t(g.K0K1K2) * g.count &&
      g.paras.size() == size_t(g.count) && g.boxes.size() == size_t(g.count) &&
      g.atom_starts.size() == size_t(g.count) && g.atom_counts.size() == size_t(g.count);
    for (int b = 0; b < box.batch_count && reuse; ++b) {
      const Box& cell = box.batch_boxes_host[b];
      reuse = g.lanes[b] == b && get_lane_begin_host(box, b, total_atoms) == b * lane_size &&
        get_lane_size_host(box, b, total_atoms) == lane_size;
      const double volume = cell.get_volume();
      for (int d = 0; d < 3 && reuse; ++d)
        reuse = volume / cell.get_area(d) / mesh_spacing <= g.K[d];
    }
    if (reuse) {
      g.max_atoms_in_lane = lane_size;
      refresh_npt_geometry<<<(g.count + 63) / 64, 64>>>(g.count, N1, lane_size,
        box.batch_boxes_device, g.paras.data(), g.boxes.data(),
        g.atom_starts.data(), g.atom_counts.data());
      GPU_CHECK_KERNEL
      find_k_and_G_opt_het<<<dim3((g.K0K1K2 - 1) / 64 + 1, g.count), 64>>>(
        g.K0K1K2, 1, g.paras.data(), g.kx.data(), g.ky.data(), g.kz.data(), g.G.data());
      GPU_CHECK_KERNEL
      return;
    }
  }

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

  auto geometry_repeat = [&](const std::vector<int>& lanes) {
    const Box& first = lane_boxes[lanes[0]];
    size_t repeat = 1;
    while (repeat < lanes.size() &&
           std::equal(first.cpu_h, first.cpu_h + 18, lane_boxes[lanes[repeat]].cpu_h)) ++repeat;
    if (lanes.size() % repeat != 0) return size_t(1);
    for (size_t i = 0; i < lanes.size(); ++i) {
      const Box& reference = lane_boxes[lanes[(i / repeat) * repeat]];
      if (!std::equal(reference.cpu_h, reference.cpu_h + 18, lane_boxes[lanes[i]].cpu_h)) return size_t(1);
    }
    return repeat;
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
    const int geometry_count = static_cast<int>(g.kx.size() / g.K0K1K2);
    const int repeat = g.count / geometry_count;
    find_k_and_G_opt_het<<<dim3((g.K0K1K2 - 1) / 64 + 1, geometry_count), 64>>>(
      g.K0K1K2, repeat, g.paras.data(), g.kx.data(), g.ky.data(), g.kz.data(), g.G.data());
    GPU_CHECK_KERNEL
  };

  bool reuse = het_initialized_ && het_packed_mode_ == packed && het_groups_.size() == mesh_groups.size();
  size_t index = 0;
  for (const auto& entry : mesh_groups) {
    if (!reuse) break;
    const auto& group = *het_groups_[index++];
    const size_t geometry_size = size_t(group.K0K1K2) *
      (entry.second.size() / geometry_repeat(entry.second));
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
    const size_t geometry_mesh = size_t(g->K0K1K2) * (lanes.size() / geometry_repeat(lanes));
    g->kx.resize(geometry_mesh);
    g->ky.resize(geometry_mesh);
    g->kz.resize(geometry_mesh);
    g->G.resize(geometry_mesh);
    g->mesh.resize(batch_mesh);
    g->mesh_fields.resize((packed ? 2 : 4) * batch_mesh);
    if (!packed) g->mesh_virial.resize(6 * batch_mesh);

    CHECK(gpuStreamCreateWithFlags(&g->stream, gpuStreamNonBlocking));
    g->stream_initialized = true;
    CHECK(gpuEventCreateWithFlags(&g->done_event, gpuEventDisableTiming));
    g->event_initialized = true;

    int n[3] = {g->K[2], g->K[1], g->K[0]};
    if (gpufftPlanMany(&g->plan, 3, n, NULL, 1, g->K0K1K2, NULL, 1, g->K0K1K2, GPUFFT_C2C, g->count) != GPUFFT_SUCCESS) {
      std::cout << "GPUFFT error: heterogeneous plan creation failed" << std::endl;
      exit(1);
    }
    if (gpufftPlanMany(&g->plan_fields, 3, n, NULL, 1, g->K0K1K2, NULL, 1, g->K0K1K2, GPUFFT_C2C, (packed ? 5 : 4) * g->count) != GPUFFT_SUCCESS) {
      gpufftDestroy(g->plan);
      std::cout << "GPUFFT error: heterogeneous field plan creation failed" << std::endl;
      exit(1);
    }
    g->plan_initialized = true;
    // Packed groups reuse plan_virial for the two-field force-only inverse.
    if (gpufftPlanMany(&g->plan_virial, 3, n, NULL, 1, g->K0K1K2, NULL, 1, g->K0K1K2, GPUFFT_C2C, (packed ? 2 : 6) * g->count) != GPUFFT_SUCCESS) {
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

  het_packed_mode_ = packed;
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
  const bool full_virial = box.batch_mode ? box.batch_sample_virial && !box.batch_pppm_total_only
                                        : need_peratom_virial;
  const bool packed = box.native_force_batch;
  double* fx = box.skip_force ? nullptr : force_per_atom.data();
  double* fy = box.skip_force ? nullptr : force_per_atom.data() + N;
  double* fz = box.skip_force ? nullptr : force_per_atom.data() + 2 * N;
  if (!het_initialized_ || box.npt_batch || packed != het_packed_mode_) {
    setup_heterogeneous(N1, N2, box, packed);
  }

  CHECK(gpuEventRecord(het_start_event_, 0));

  for (auto& g_ptr : het_groups_) {
    HeterogeneousGroup& g = *g_ptr;
    const size_t batch_mesh = size_t(g.K0K1K2) * g.count;
    if (packed && full_virial && g.mesh_fields.size() < 5 * batch_mesh)
      g.mesh_fields.resize(5 * batch_mesh);
    const int geometry_repeat = g.count / static_cast<int>(g.kx.size() / g.K0K1K2);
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

    if (packed) {
      if (full_virial) {
        pack_fields<true, true><<<dim3((g.K0K1K2 + 127) / 128, g.count), 128, 0, g.stream>>>(
          Para{}, g.paras.data(), geometry_repeat, g.kx.data(), g.ky.data(), g.kz.data(),
          g.G.data(), g.mesh.data(), g.mesh_fields.data());
      } else {
        pack_fields<true, false><<<dim3((g.K0K1K2 + 127) / 128, g.count), 128, 0, g.stream>>>(
          Para{}, g.paras.data(), geometry_repeat, g.kx.data(), g.ky.data(), g.kz.data(),
          g.G.data(), g.mesh.data(), g.mesh_fields.data());
      }
      GPU_CHECK_KERNEL
      if (gpufftExecC2C(full_virial ? g.plan_fields : g.plan_virial, g.mesh_fields.data(), g.mesh_fields.data(), GPUFFT_INVERSE) != GPUFFT_SUCCESS) {
        std::cout << "GPUFFT error: packed inverse FFT failed" << std::endl;
        exit(1);
      }
      if (full_virial) {
        find_force_virial_potential_from_field_het<true><<<dim3((g.max_atoms_in_lane - 1) / 64 + 1, g.count), 64, 0, g.stream>>>(
          N, g.paras.data(), g.boxes.data(), g.atom_starts.data(), g.atom_counts.data(),
          charge.data(), position_per_atom.data(), position_per_atom.data() + N, position_per_atom.data() + 2 * N,
          g.mesh_fields.data(), g.mesh_fields.data(), g.mesh_fields.data() + batch_mesh,
          g.mesh_fields.data() + batch_mesh, g.mesh_fields.data() + 2 * batch_mesh,
          g.mesh_fields.data() + 2 * batch_mesh, g.mesh_fields.data() + 3 * batch_mesh,
          g.mesh_fields.data() + 3 * batch_mesh, g.mesh_fields.data() + 4 * batch_mesh,
          g.mesh_fields.data() + 4 * batch_mesh, D_real.data(), fx,
          fy, fz, virial_per_atom.data(), potential_per_atom.data());
        GPU_CHECK_KERNEL
      } else {
        find_force_from_field_het<true><<<dim3((g.max_atoms_in_lane - 1) / 64 + 1, g.count), 64, 0, g.stream>>>(
          g.paras.data(), g.boxes.data(), g.atom_starts.data(), g.atom_counts.data(),
          charge.data(), position_per_atom.data(), position_per_atom.data() + N, position_per_atom.data() + 2 * N,
          g.mesh_fields.data(), g.mesh_fields.data(), g.mesh_fields.data() + batch_mesh,
          g.mesh_fields.data() + batch_mesh, D_real.data(), fx,
          fy, fz,
          (box.batch_report_energy && !box.batch_pppm_total_only) ? potential_per_atom.data() : nullptr);
        GPU_CHECK_KERNEL
        if (box.batch_pppm_total_only) {
          find_potential_and_virial_het<<<dim3(1, g.count), 1024, 0, g.stream>>>(
            N, geometry_repeat, g.paras.data(), g.atom_starts.data(), g.atom_counts.data(),
            g.mesh.data(), g.kx.data(), g.ky.data(), g.kz.data(), g.G.data(),
            virial_per_atom.data(), potential_per_atom.data());
          GPU_CHECK_KERNEL
        }
      }
      CHECK(gpuEventRecord(g.done_event, g.stream));
      continue;
    }

    ik_times_mesh_times_G_het<<<dim3((g.K0K1K2 - 1) / 64 + 1, g.count), 64, 0, g.stream>>>(
      g.K0K1K2,
      geometry_repeat,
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
        geometry_repeat,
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

      find_force_virial_potential_from_field_het<false><<<dim3((g.max_atoms_in_lane - 1) / 64 + 1, g.count), 64, 0, g.stream>>>(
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
        fx,
        fy,
        fz,
        virial_per_atom.data(),
        potential_per_atom.data());
      GPU_CHECK_KERNEL
    } else {
      find_force_from_field_het<false><<<dim3((g.max_atoms_in_lane - 1) / 64 + 1, g.count), 64, 0, g.stream>>>(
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
        fx,
        fy,
        fz,
        (box.batch_report_energy && !box.batch_pppm_total_only) ? potential_per_atom.data() : nullptr);
      GPU_CHECK_KERNEL

      if (!box.native_force_batch || box.batch_pppm_total_only) {
        find_potential_and_virial_het<<<dim3(1, g.count), 1024, 0, g.stream>>>(
          N,
          geometry_repeat,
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
  const bool full_virial = box.batch_mode ? (box.batch_sample_virial && !box.batch_pppm_total_only)
                                        : (need_peratom_virial && box.needs_virial() && !box.batch_pppm_total_only);
  const bool no_force_fields = full_virial && box.skip_force;
  double* fx = box.skip_force ? nullptr : force_per_atom.data();
  double* fy = box.skip_force ? nullptr : force_per_atom.data() + N;
  double* fz = box.skip_force ? nullptr : force_per_atom.data() + N * 2;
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

  if (hnemd_plan_mode) {
    CHECK(gpuMemset(mesh.data(), 0, mesh.size() * sizeof(gpufftComplex)));
  } else {
    set_mesh_to_zero<<<dim3((para.K0K1K2 - 1) / 64 + 1, batch_count), 64>>>(para, mesh.data());
    GPU_CHECK_KERNEL
  }

  find_mesh<<<dim3((lane_size - 1) / 64 + 1, batch_count), 64>>>(
    N1,
    N2,
    para,
    box,
    charge.data(),
    position_per_atom.data(),
    position_per_atom.data() + N,
    position_per_atom.data() + N * 2,
    mesh.data(), hnemd_plan_mode);
  GPU_CHECK_KERNEL

  const size_t half_batch = size_t(half_mesh(para)) * batch_count;
  const size_t required_fields = size_t(no_force_fields ? 7 : 10) * half_batch;
  if (hnemd_plan_mode && full_virial && mesh_fields.size() < required_fields)
    mesh_fields.resize(required_fields);
  gpufftComplex* field_output = mesh_fields.data();
  if (hnemd_plan_mode) {
    if (gpufftExecR2C(plan, reinterpret_cast<float*>(mesh.data()), mesh.data()) != GPUFFT_SUCCESS)
      PRINT_INPUT_ERROR("PPPM real forward FFT failed.");
    const dim3 grid((half_mesh(para) + 127) / 128, batch_count);
    if (full_virial) {
      if (no_force_fields)
        real_fields<7><<<grid,128>>>(para, kx.data(), ky.data(), kz.data(), G.data(), mesh.data(), field_output);
      else
        real_fields<10><<<grid,128>>>(para, kx.data(), ky.data(), kz.data(), G.data(), mesh.data(), field_output);
    } else {
      real_fields<4><<<grid,128>>>(para, kx.data(), ky.data(), kz.data(), G.data(), mesh.data(), field_output);
    }
    GPU_CHECK_KERNEL
    if (gpufftExecC2R(full_virial ? plan_fields : plan_virial, field_output,
                      reinterpret_cast<float*>(field_output)) != GPUFFT_SUCCESS)
      PRINT_INPUT_ERROR("PPPM real inverse FFT failed.");
  } else if (gpufftExecC2C(plan, mesh.data(), mesh.data(), GPUFFT_FORWARD) != GPUFFT_SUCCESS) {
    PRINT_INPUT_ERROR("PPPM complex forward FFT failed.");
  }

  if (hnemd_plan_mode && full_virial) {
    if (no_force_fields) {
      find_force_virial_potential_from_field<true, false><<<dim3((lane_size - 1) / 64 + 1, batch_count), 64>>>(
        N, N1, N2, para, box, charge.data(), position_per_atom.data(), position_per_atom.data() + N,
        position_per_atom.data() + 2 * N, field_output, nullptr, nullptr, nullptr,
        field_output + 1 * half_batch, field_output + 2 * half_batch,
        field_output + 3 * half_batch, field_output + 4 * half_batch,
        field_output + 5 * half_batch, field_output + 6 * half_batch,
        D_real.data(), nullptr, nullptr, nullptr, virial_per_atom.data(), potential_per_atom.data());
    } else {
      find_force_virial_potential_from_field<true, true><<<dim3((lane_size - 1) / 64 + 1, batch_count), 64>>>(
        N, N1, N2, para, box, charge.data(), position_per_atom.data(), position_per_atom.data() + N,
        position_per_atom.data() + 2 * N, field_output, field_output + half_batch,
        field_output + 2 * half_batch, field_output + 3 * half_batch,
        field_output + 4 * half_batch, field_output + 5 * half_batch,
        field_output + 6 * half_batch, field_output + 7 * half_batch,
        field_output + 8 * half_batch, field_output + 9 * half_batch,
        D_real.data(), force_per_atom.data(), force_per_atom.data() + N,
        force_per_atom.data() + 2 * N, virial_per_atom.data(), potential_per_atom.data());
    }
    GPU_CHECK_KERNEL
    return;
  }
  gpufftComplex* virial_output = mesh_virial.data();

  if (!hnemd_plan_mode) {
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
    const bool run_total_virial_pe = (!box.native_force_batch && box.needs_virial()) || box.batch_pppm_total_only;
    const bool write_field_pe = (!run_total_virial_pe) &&
      ((box.native_force_batch && box.batch_report_energy) || (!box.native_force_batch && box.needs_potential()));
    // get force only
    if (hnemd_plan_mode) {
      find_force_from_field<true><<<dim3((lane_size - 1) / 64 + 1, batch_count), 64>>>(
        N1, N2, para, box, charge.data(), position_per_atom.data(), position_per_atom.data() + N,
        position_per_atom.data() + 2 * N, field_output, field_output + half_batch,
        field_output + 2 * half_batch, field_output + 3 * half_batch,
        D_real.data(), fx, fy, fz,
        write_field_pe ? potential_per_atom.data() : nullptr);
    } else {
      find_force_from_field<false><<<dim3((lane_size - 1) / 64 + 1, batch_count), 64>>>(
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
        fx,
        fy,
        fz,
        write_field_pe ? potential_per_atom.data() : nullptr);
    }
    GPU_CHECK_KERNEL

    // then get average potential and virial when needed by the caller
    if (run_total_virial_pe) {
      find_potential_and_virial<<<dim3(1, batch_count), 1024>>>(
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
        potential_per_atom.data(), hnemd_plan_mode);
      GPU_CHECK_KERNEL
    }
  }
}
