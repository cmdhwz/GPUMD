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

#pragma once
#include "utilities/nep_utilities.cuh"

// Fold the q222 derivative into the L=2 weights before visiting neighbors.
static __device__ __forceinline__ void weight_q222(const float* f, const float* raw, float* weighted)
{
  calculate_s_one<1, 24>(0, 1, f, raw, weighted);
  calculate_s_one<2, 24>(0, 1, f, raw, weighted + 3);
  calculate_s_one<3, 24>(0, 1, f, raw, weighted + 8);
  calculate_s_one<4, 24>(0, 1, f, raw, weighted + 15);
  float a = raw[3], b = raw[4], c = raw[5], d = raw[6], e = raw[7];
  weighted[3] += f[4] * (3.0f * C4B[0] * a * a + C4B[1] * (b*b + c*c) + C4B[2] * (d*d + e*e));
  weighted[4] += f[4] * (2.0f * C4B[1] * a*b - 2.0f * C4B[3] * d*b + C4B[4] * c*e);
  weighted[5] += f[4] * (2.0f * C4B[1] * a*c + 2.0f * C4B[3] * d*c + C4B[4] * b*e);
  weighted[6] += f[4] * (2.0f * C4B[2] * a*d + C4B[3] * (c*c - b*b));
  weighted[7] += f[4] * (2.0f * C4B[2] * a*e + C4B[4] * b*c);
}

template <int L, int channels>
static __device__ __forceinline__ void accumulate_b4(
  const float* tile, const int fp_rows, const float* gn, const float* gp,
  const float inv, const float* u, float* f12)
{
  float a[2 * L + 1] = {}, b[2 * L + 1] = {};
#pragma unroll
  for (int j = 0; j < 2 * L + 1; ++j) {
#pragma unroll
    for (int n = 0; n < channels; ++n) {
      const float w = tile[(fp_rows + n * 24 + L * L - 1 + j) * 32 + threadIdx.x];
      a[j] += w * gn[n];
      b[j] += w * gp[n];
    }
  }
  accumulate_f12_one<L>(inv, 1.0f, 0.0f, a, u, f12);
  accumulate_f12_one<L>(inv, 0.0f, 1.0f, b, u, f12);
}
