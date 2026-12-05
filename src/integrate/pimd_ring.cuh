#pragma once
#include <cassert>
#include <cmath>
#include <cstdio>
#include "../model/box.cuh"
static __device__ void pimd_ring_abort()
{
#ifdef USE_HIP
  __builtin_trap();
#else
  asm volatile("trap;");
#endif
}

static __device__ void pimd_inverse_row_norms(const Box& box, double* row_norm)
{
  for (int d = 0; d < 3; ++d) {
    const double* row = box.cpu_h + 9 + 3*d;
    row_norm[d] = sqrt(row[0]*row[0] + row[1]*row[1] + row[2]*row[2]);
  }
}
// Find the closest Cartesian image, including for strongly sheared cells.
static __device__ void pimd_minimum_image(const Box& box, const double* row_norm, double* dr)
{
  const int periodic[3] = {box.pbc_x, box.pbc_y, box.pbc_z};
  if (box.is_orthogonal) {
    for (int d = 0; d < 3; ++d) {
      if (periodic[d]) dr[d] -= box.cpu_h[4*d] * nearbyint(dr[d] * box.cpu_h[9+4*d]);
    }
    return;
  }
  double s[3];
  for (int d = 0; d < 3; ++d) {
    const double* row = box.cpu_h + 9 + 3 * d;
    s[d] = row[0] * dr[0] + row[1] * dr[1] + row[2] * dr[2];
    if (periodic[d]) s[d] -= nearbyint(s[d]);
  }
  double best[3];
  for (int d = 0; d < 3; ++d) {
    best[d] = box.cpu_h[3*d] * s[0] + box.cpu_h[3*d+1] * s[1] + box.cpu_h[3*d+2] * s[2];
  }
  double best2 = best[0]*best[0] + best[1]*best[1] + best[2]*best[2];
  const bool local = (!periodic[0] || best2 * row_norm[0] * row_norm[0] < 0.25) &&
                     (!periodic[1] || best2 * row_norm[1] * row_norm[1] < 0.25) &&
                     (!periodic[2] || best2 * row_norm[2] * row_norm[2] < 0.25);
  if (!local) {
    const double radius = sqrt(best2);
    int lo[3], hi[3];
    for (int d = 0; d < 3; ++d) {
      const double bound = row_norm[d] * radius + 1e-12;
      if (periodic[d] && (!isfinite(bound) || bound > 2147483645.0)) {
        printf("PIMD ring: invalid or excessively ill-conditioned box.\n");
        assert(false && "PIMD ring invalid box");
        pimd_ring_abort();
      }
      lo[d] = periodic[d] ? (int)ceil(s[d] - bound) : 0;
      hi[d] = periodic[d] ? (int)floor(s[d] + bound) : 0;
    }
    for (int i = lo[0]; i <= hi[0]; ++i) {
      for (int j = lo[1]; j <= hi[1]; ++j) {
        for (int k = lo[2]; k <= hi[2]; ++k) {
          double v[3];
          for (int d = 0; d < 3; ++d) {
            v[d] = box.cpu_h[3*d]*(s[0]-i) + box.cpu_h[3*d+1]*(s[1]-j) + box.cpu_h[3*d+2]*(s[2]-k);
          }
          const double r2 = v[0]*v[0] + v[1]*v[1] + v[2]*v[2];
          if (r2 < best2) {
            best2 = r2;
            for (int d = 0; d < 3; ++d) best[d] = v[d];
          }
        }
      }
    }
  }
  for (int d = 0; d < 3; ++d) dr[d] = best[d];
}

