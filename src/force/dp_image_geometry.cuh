// Linked-cell geometry for canonical graphs with explicit periodic images.
// Each frame has N atoms, SoA coordinates, and a private N-element cell head.
#pragma once

namespace
{
struct DPImageCells {
  int nx, ny, nz;
  double reach[3];
};

__device__ int dp_image_bin(double s, int n, bool periodic)
{
  if (periodic) {
    s -= floor(s);
  }
  s = fmax(0.0, fmin(s, 0.9999999999999999));
  return int(s * n);
}

__device__ bool dp_image_atom_bin(
  const double* pos, int n, int i, const Box& box, DPImageCells cells, int& x, int& y, int& z)
{
  const double* h = box.cpu_h;
  const double rx = pos[i], ry = pos[i + n], rz = pos[i + 2 * n];
  const double sx = h[9] * rx + h[10] * ry + h[11] * rz;
  const double sy = h[12] * rx + h[13] * ry + h[14] * rz;
  const double sz = h[15] * rx + h[16] * ry + h[17] * rz;
  if (!isfinite(sx) || !isfinite(sy) || !isfinite(sz)) {
    return false;
  }
  x = dp_image_bin(sx, cells.nx, box.pbc_x);
  y = dp_image_bin(sy, cells.ny, box.pbc_y);
  z = dp_image_bin(sz, cells.nz, box.pbc_z);
  return true;
}

__global__ void dp_image_prepare_cells(
  const int n, const Box box, const double rc, DPImageCells* cells, int* invalid)
{
  if (blockIdx.x || threadIdx.x) {
    return;
  }
  bool valid = n > 0 && isfinite(rc) && rc > 0;
  const double* h = box.cpu_h;
  for (int k = 0; k < 18; ++k) {
    valid = valid && isfinite(h[k]);
  }
  const double det = h[0] * (h[4] * h[8] - h[5] * h[7]) - h[1] * (h[3] * h[8] - h[5] * h[6]) +
                     h[2] * (h[3] * h[7] - h[4] * h[6]);
  valid = valid && isfinite(det) && det != 0;
  int bins[3] = {1, 1, 1};
  double reaches[3] = {};
  for (int d = 0; d < 3 && valid; ++d) {
    const double a = h[9 + 3 * d], b = h[10 + 3 * d], c = h[11 + 3 * d];
    const double reach = rc * sqrt(a * a + b * b + c * c);
    if (!isfinite(reach) || reach <= 0 || reach > double(INT_MAX) / 4) {
      valid = false;
      break;
    }
    reaches[d] = reach + 1e-12;
    const double raw = nextafter(1.0 / reach, 0.0);
    bins[d] = raw >= n ? n : (raw < 1 ? 1 : int(raw));
  }
  if (!valid) {
    *cells = {0, 0, 0, {0.0, 0.0, 0.0}};
    atomicExch(invalid, 1);
    return;
  }
  while (double(bins[0]) * bins[1] * bins[2] > n) {
    int d = bins[1] > bins[0] ? 1 : 0;
    if (bins[2] > bins[d]) {
      d = 2;
    }
    bins[d] = (bins[d] + 1) / 2;
  }
  *cells = {bins[0], bins[1], bins[2], {reaches[0], reaches[1], reaches[2]}};
}

__global__ void dp_image_build_cells(int n,
                                     Box box,
                                     const DPImageCells* cells_ptr,
                                     double* const* positions,
                                     int* head,
                                     int* next,
                                     int* invalid)
{
  const int frame = blockIdx.y;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  const size_t base = static_cast<size_t>(frame) * n;
  next[base + i] = -2;
  const DPImageCells cells = *cells_ptr;
  if (!cells.nx) {
    return;
  }
  int x, y, z;
  if (!dp_image_atom_bin(positions[frame], n, i, box, cells, x, y, z)) {
    atomicExch(invalid, 1);
    return;
  }
  const int cell = (x * cells.ny + y) * cells.nz + z;
  next[base + i] = atomicExch(head + base + cell, i);
}

__device__ int dp_image_neighbor_bin(int center, int delta, int n, bool periodic)
{
  int x = center + delta;
  if (periodic) {
    if (x < 0) {
      x += n;
    }
    if (x >= n) {
      x -= n;
    }
  }
  return x >= 0 && x < n ? x : -1;
}

// Count and fill traverse exactly the same images. The caller checks the
// 64-bit scan total against all 32-bit graph index limits before filling.
template <bool Fill>
__global__ void dp_image_edges(int n,
                               Box box,
                               const DPImageCells* cells_ptr,
                               double rc,
                               double* const* positions,
                               const int* type,
                               const int* pair_keep,
                               int stride,
                               const int* head,
                               const int* next,
                               int* invalid,
                               int64_t* counts,
                               const int64_t* offsets,
                               int* source,
                               float* vec,
                               int* source_count)
{
  const int frame = blockIdx.y;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  const size_t base = static_cast<size_t>(frame) * n;
  const DPImageCells cells = *cells_ptr;
  if (!cells.nx || next[base + i] == -2) {
    if (!Fill) {
      counts[base + i] = 0;
    }
    return;
  }
  const double* pos = positions[frame];
  const double* h = box.cpu_h;
  const double* reach = cells.reach;
  int bx, by, bz;
  if (!dp_image_atom_bin(pos, n, i, box, cells, bx, by, bz)) {
    if (!Fill) {
      counts[base + i] = 0;
    }
    atomicExch(invalid, 1);
    return;
  }
  const int xlo = box.pbc_x && cells.nx <= 2 ? 0 : -1;
  const int ylo = box.pbc_y && cells.ny <= 2 ? 0 : -1;
  const int zlo = box.pbc_z && cells.nz <= 2 ? 0 : -1;
  const int xhi = box.pbc_x && cells.nx == 1 ? 0 : 1;
  const int yhi = box.pbc_y && cells.ny == 1 ? 0 : 1;
  const int zhi = box.pbc_z && cells.nz == 1 ? 0 : 1;
  int64_t count = 0;
  for (int ix = xlo; ix <= xhi; ++ix) {
    for (int iy = ylo; iy <= yhi; ++iy) {
      for (int iz = zlo; iz <= zhi; ++iz) {
        const int xbin = dp_image_neighbor_bin(bx, ix, cells.nx, box.pbc_x);
        const int ybin = dp_image_neighbor_bin(by, iy, cells.ny, box.pbc_y);
        const int zbin = dp_image_neighbor_bin(bz, iz, cells.nz, box.pbc_z);
        if (xbin < 0 || ybin < 0 || zbin < 0) {
          continue;
        }
        const int cell = (xbin * cells.ny + ybin) * cells.nz + zbin;
        for (int j = head[base + cell]; j != -1; j = next[base + j]) {
          if (pair_keep && !pair_keep[type[i] * stride + type[j]]) {
            continue;
          }
          double x = pos[j] - pos[i], y = pos[j + n] - pos[i + n],
                 z = pos[j + 2 * n] - pos[i + 2 * n];
          double sx = h[9] * x + h[10] * y + h[11] * z, sy = h[12] * x + h[13] * y + h[14] * z,
                 sz = h[15] * x + h[16] * y + h[17] * z;
          if (!isfinite(sx) || !isfinite(sy) || !isfinite(sz)) {
            atomicExch(invalid, 1);
            continue;
          }
          const double cx = box.pbc_x ? nearbyint(sx) : 0.0;
          const double cy = box.pbc_y ? nearbyint(sy) : 0.0;
          const double cz = box.pbc_z ? nearbyint(sz) : 0.0;
          x -= h[0] * cx + h[1] * cy + h[2] * cz;
          y -= h[3] * cx + h[4] * cy + h[5] * cz;
          z -= h[6] * cx + h[7] * cy + h[8] * cz;
          sx -= cx;
          sy -= cy;
          sz -= cz;
          if (!isfinite(x) || !isfinite(y) || !isfinite(z) || !isfinite(sx) || !isfinite(sy) ||
              !isfinite(sz)) {
            atomicExch(invalid, 1);
            continue;
          }
          const int alo = box.pbc_x ? int(ceil(-sx - reach[0])) : 0;
          const int ahi = box.pbc_x ? int(floor(-sx + reach[0])) : 0;
          const int blo = box.pbc_y ? int(ceil(-sy - reach[1])) : 0;
          const int bhi = box.pbc_y ? int(floor(-sy + reach[1])) : 0;
          const int clo = box.pbc_z ? int(ceil(-sz - reach[2])) : 0;
          const int chi = box.pbc_z ? int(floor(-sz + reach[2])) : 0;
          for (int a = alo; a <= ahi; ++a) {
            for (int b = blo; b <= bhi; ++b) {
              for (int c = clo; c <= chi; ++c) {
                if (i == j && a == 0 && b == 0 && c == 0) {
                  continue;
                }
                const double dx = x + h[0] * a + h[1] * b + h[2] * c;
                const double dy = y + h[3] * a + h[4] * b + h[5] * c;
                const double dz = z + h[6] * a + h[7] * b + h[8] * c;
                if (dx * dx + dy * dy + dz * dz < rc * rc) {
                  if (Fill) {
                    const int64_t edge = offsets[base + i] + count;
                    source[edge] = static_cast<int>(base + j);
                    vec[3 * edge] = float(dx);
                    vec[3 * edge + 1] = float(dy);
                    vec[3 * edge + 2] = float(dz);
                    if (source_count) {
                      atomicAdd(source_count + base + j, 1);
                    }
                  }
                  if (++count > INT_MAX / 3 - 2) {
                    atomicExch(invalid, 1);
                    if (!Fill) {
                      counts[base + i] = 0;
                    }
                    return;
                  }
                }
              }
            }
          }
        }
      }
    }
  }
  if (!Fill) {
    counts[base + i] = count;
  }
}

__global__ void dp_image_finish_count(
  int n, const int64_t* counts, const int64_t* offsets, const int* invalid, int64_t* result)
{
  if (!threadIdx.x && !blockIdx.x) {
    *result = *invalid ? -1 : offsets[n - 1] + counts[n - 1];
  }
}

__global__ void dp_image_prepare_rows(int n,
                                      int frames,
                                      int64_t edges,
                                      const int* type,
                                      const int* source_offsets,
                                      int* source_cursor,
                                      int64_t* model_type,
                                      int64_t* source_rows,
                                      int64_t* destination_rows,
                                      int64_t* n_node)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int nodes = n * frames;
  if (i < nodes) {
    model_type[i] = type[i % n];
    if (source_rows) {
      source_rows[i] = source_offsets[i];
      source_cursor[i] = source_offsets[i];
    }
  }
  if (i < frames) {
    n_node[i] = n;
  }
  if (i == 0) {
    destination_rows[nodes] = edges;
    if (source_rows) {
      source_rows[nodes] = edges;
    }
  }
}
} // namespace
