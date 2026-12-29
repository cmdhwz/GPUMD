#pragma once
#include "model/box.cuh"
#include "utilities/common.cuh"
#include "utilities/gpu_macro.cuh"

// Berendsen drift with optional stochastic cell rescaling. Thermo stores xy, xz, yz;
// the last three target pressures and moduli are in yz, xz, xy order.
static __device__ void update_batch_cell(
  Box& box, int components, const double* target, const double* coupling,
  const double* thermo, double temperature, gpurandState* rng, double* mu)
{
  const double* h = box.cpu_h;
  const double volume = fabs(h[0]*(h[4]*h[8]-h[5]*h[7])+h[1]*(h[5]*h[6]-h[3]*h[8])+h[2]*(h[3]*h[7]-h[4]*h[6]));
  for (int i = 0; i < 9; ++i) mu[i] = i % 4 == 0 ? 1.0 : 0.0;
  if (components == 1) {
    const double p = (thermo[2] + thermo[3] + thermo[4]) / 3.0;
    double scale = 1.0 - coupling[0] * (target[0] - p);
    if (rng) scale += sqrt(0.666666666666667 * coupling[0] * K_B * temperature / volume) * gpurand_normal_double(rng);
    mu[0] = mu[4] = mu[8] = scale;
  } else {
    const int pbc[3] = {box.pbc_x, box.pbc_y, box.pbc_z};
    for (int d = 0; d < 3; ++d) if (components == 6 || pbc[d]) {
      mu[4*d] = 1.0 - coupling[d] * (target[d] - thermo[2+d]);
      if (rng) mu[4*d] += sqrt(2.0 * coupling[d] * K_B * temperature / volume) * gpurand_normal_double(rng);
    }
    if (components == 6) {
      const int rc[3] = {5, 2, 1};
      const int cr[3] = {7, 6, 3};
      for (int d = 0; d < 3; ++d) {
        const int q = d + 3;
        double value = -coupling[q] * (target[q] - thermo[7-d]);
        if (rng) value += sqrt(coupling[q] * K_B * temperature / volume) * gpurand_normal_double(rng);
        mu[rc[d]] = mu[cr[d]] = value;
      }
    }
  }
  double next[9];
  for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) {
    next[3*r+c] = 0.0;
    for (int k = 0; k < 3; ++k) next[3*r+c] += mu[3*r+k] * h[3*k+c];
  }
  const double det = next[0]*(next[4]*next[8]-next[5]*next[7])+next[1]*(next[5]*next[6]-next[3]*next[8])+next[2]*(next[3]*next[7]-next[4]*next[6]);
  bool valid = isfinite(det) && fabs(det) > 1e-20 && isfinite(volume) && volume > 0.0;
  for (int i = 0; i < 9; ++i) valid = valid && isfinite(mu[i]) && isfinite(next[i]);
  if (components != 6) valid = valid && mu[0] > 0.0 && mu[4] > 0.0 && mu[8] > 0.0;
  else {
    const double minor2 = mu[0] * mu[4] - mu[1] * mu[3];
    const double det_mu = mu[0]*(mu[4]*mu[8]-mu[5]*mu[7])+mu[1]*(mu[5]*mu[6]-mu[3]*mu[8])+mu[2]*(mu[3]*mu[7]-mu[4]*mu[6]);
    valid = valid && mu[0] > 0.0 && minor2 > 0.0 && det_mu > 0.0 && isfinite(det_mu);
  }
  if (!valid) { box.cpu_h[0] = nan(""); mu[0] = nan(""); return; }
  for (int i = 0; i < 9; ++i) box.cpu_h[i] = next[i];
  box.cpu_h[9]=(next[4]*next[8]-next[5]*next[7])/det; box.cpu_h[10]=(next[2]*next[7]-next[1]*next[8])/det; box.cpu_h[11]=(next[1]*next[5]-next[2]*next[4])/det;
  box.cpu_h[12]=(next[5]*next[6]-next[3]*next[8])/det; box.cpu_h[13]=(next[0]*next[8]-next[2]*next[6])/det; box.cpu_h[14]=(next[2]*next[3]-next[0]*next[5])/det;
  box.cpu_h[15]=(next[3]*next[7]-next[4]*next[6])/det; box.cpu_h[16]=(next[1]*next[6]-next[0]*next[7])/det; box.cpu_h[17]=(next[0]*next[4]-next[1]*next[3])/det;
  box.is_orthogonal = next[1] == 0 && next[2] == 0 && next[3] == 0 && next[5] == 0 && next[6] == 0 && next[7] == 0;
  for (int i = 0; i < 18; ++i) box.float_h[i] = box.cpu_h[i];
  const double* g = box.cpu_h + 9;
  box.thickness_x = 1.0 / sqrt(g[0]*g[0] + g[1]*g[1] + g[2]*g[2]);
  box.thickness_y = 1.0 / sqrt(g[3]*g[3] + g[4]*g[4] + g[5]*g[5]);
  box.thickness_z = 1.0 / sqrt(g[6]*g[6] + g[7]*g[7] + g[8]*g[8]);
}
