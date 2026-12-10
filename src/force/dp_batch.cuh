// Compact canonical graphs for independent frames, including all periodic images.
namespace {
template<typename T>
void dp_grow(GPU_Vector<T>& v, size_t n)
{
  if (v.size() < n) {
    v.resize(n + n / 2);
  }
}

__device__ int dp_bin(double s, int n, bool periodic)
{
  if (periodic) {
    s -= floor(s);
  }
  s = fmax(0.0, fmin(s, 0.9999999999999999));
  return int(s * n);
}
__device__ bool dp_atom_bin(const double* pos, int n, int i, const Box& box,
 DPFrameCells cells, int& x, int& y, int& z) {
  const double* h=box.cpu_h;
  const double rx=pos[i], ry=pos[i+n], rz=pos[i+2*n];
  const double sx=h[9]*rx+h[10]*ry+h[11]*rz;
  const double sy=h[12]*rx+h[13]*ry+h[14]*rz;
  const double sz=h[15]*rx+h[16]*ry+h[17]*rz;
  if (!isfinite(sx) || !isfinite(sy) || !isfinite(sz)) return false;
  x=dp_bin(sx,cells.nx,box.pbc_x);
  y=dp_bin(sy,cells.ny,box.pbc_y);
  z=dp_bin(sz,cells.nz,box.pbc_z);
  return true;
}
__global__ void dp_prepare_frame_cells(int nf, const int* offsets, const Box* input,
 int beads, double rc, Box* boxes, DPFrameCells* cells, int* invalid)
{
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= nf) return;
  const Box box = input[b / beads];
  boxes[b] = box;
  const double* h = box.cpu_h;
  const int count = offsets[b + 1] - offsets[b];
  bool valid = count > 0;
  for (int k = 0; k < 18; ++k) valid = valid && isfinite(h[k]);
  const double volume = h[0]*(h[4]*h[8]-h[5]*h[7]) -
    h[1]*(h[3]*h[8]-h[5]*h[6]) + h[2]*(h[3]*h[7]-h[4]*h[6]);
  valid = valid && isfinite(volume) && volume != 0;
  int bins[3] = {1, 1, 1};
  double reaches[3] = {};
  for (int d = 0; d < 3 && valid; ++d) {
    const double a = h[9+3*d], c = h[10+3*d], e = h[11+3*d];
    const double reach = rc * sqrt(a*a+c*c+e*e);
    if (!isfinite(reach) || reach <= 0 || reach > double(INT_MAX)/4) { valid = false; break; }
    reaches[d] = reach + 1e-12;
    const double raw = nextafter(1.0/reach, 0.0);
    bins[d] = raw >= count ? count : (raw < 1 ? 1 : int(raw));
  }
  if (!valid) {
    cells[b] = {0, 0, 0, offsets[b], {0, 0, 0}};
    atomicExch(invalid, 1);
    return;
  }
  while (double(bins[0])*bins[1]*bins[2] > count && count > 0) {
    int d = bins[1] > bins[0] ? 1 : 0;
    if (bins[2] > bins[d]) d = 2;
    bins[d] = (bins[d] + 1) / 2;
  }
  cells[b] = {bins[0], bins[1], bins[2], offsets[b], {reaches[0], reaches[1], reaches[2]}};
}
__global__ void dp_build_cells(int total, const int* frame_offsets, const Box* boxes, const DPFrameCells* all_cells,
 const double* pos, const int* types, int nt, int* invalid, int* head, int* next) {
  int frame=blockIdx.y, begin=frame_offsets[frame], end=frame_offsets[frame+1];
  Box box=boxes[frame]; DPFrameCells cells=all_cells[frame];
  int i=begin+blockIdx.x*blockDim.x+threadIdx.x;
  if (i >= end) {
    return;
  }
  next[i] = -2;
  if (cells.nx == 0) return;
  if(types[i]<0 || types[i]>=nt || !isfinite(pos[i]) ||
     !isfinite(pos[i+total]) || !isfinite(pos[i+2*total])) {
    atomicExch(invalid,1);
    return;
  }
  int x,y,z;
  if (!dp_atom_bin(pos,total,i,box,cells,x,y,z)) {
    atomicExch(invalid,1);
    return;
  }
  int cell=cells.base+(x*cells.ny+y)*cells.nz+z;
  next[i]=atomicExch(head+cell,i);
}
__device__ int dp_neighbor_bin(int center, int k, int n, bool periodic) {
  int x=center+k;
  if(periodic) { if(x<0) x+=n; if(x>=n) x-=n; }
  return x>=0 && x<n ? x : -1;
}
template<bool Fill>
__global__ void dp_frame_edges(int total, const int* frame_offsets, const Box* boxes, const DPFrameCells* all_cells,
 double rc, const int* types, const int* excluded, int nt, const double* pos,
 const int* head, const int* next, int* invalid, int64_t* counts, const int64_t* offsets,
 int* source, float* vec, int* source_count)
{
  int frame=blockIdx.y, begin=frame_offsets[frame], end=frame_offsets[frame+1];
  Box box=boxes[frame]; DPFrameCells cells=all_cells[frame];
  int i=begin+blockIdx.x*blockDim.x+threadIdx.x;
  if (i >= end) {
    return;
  }
  if (cells.nx == 0 || next[i] == -2) { if (!Fill) counts[i] = 0; return; }
  int64_t count=0;
  const double* h=box.cpu_h;
  const double* reach=cells.reach;
  int bx,by,bz;
  if (!dp_atom_bin(pos,total,i,box,cells,bx,by,bz)) {
    if (!Fill) counts[i] = 0;
    atomicExch(invalid,1);
    return;
  }
  // One representative of each wrapped bin, including the two-bin case.
  int xlo=box.pbc_x && cells.nx<=2 ? 0 : -1;
  int ylo=box.pbc_y && cells.ny<=2 ? 0 : -1;
  int zlo=box.pbc_z && cells.nz<=2 ? 0 : -1;
  int xhi=box.pbc_x && cells.nx==1 ? 0 : 1;
  int yhi=box.pbc_y && cells.ny==1 ? 0 : 1;
  int zhi=box.pbc_z && cells.nz==1 ? 0 : 1;
  for(int ix=xlo;ix<=xhi;++ix) for(int iy=ylo;iy<=yhi;++iy) for(int iz=zlo;iz<=zhi;++iz) {
    int xbin=dp_neighbor_bin(bx,ix,cells.nx,box.pbc_x);
    int ybin=dp_neighbor_bin(by,iy,cells.ny,box.pbc_y);
    int zbin=dp_neighbor_bin(bz,iz,cells.nz,box.pbc_z);
    if (xbin < 0 || ybin < 0 || zbin < 0) {
      continue;
    }
    int cell=cells.base+(xbin*cells.ny+ybin)*cells.nz+zbin;
    for(int j=head[cell];j!=-1;j=next[j]) {
      if (excluded[types[i] * nt + types[j]]) {
        continue;
      }
      double x=pos[j]-pos[i],y=pos[j+total]-pos[i+total],z=pos[j+2*total]-pos[i+2*total];
      double sx=h[9]*x+h[10]*y+h[11]*z, sy=h[12]*x+h[13]*y+h[14]*z,
             sz=h[15]*x+h[16]*y+h[17]*z;
      if (!isfinite(x) || !isfinite(y) || !isfinite(z) ||
          !isfinite(sx) || !isfinite(sy) || !isfinite(sz)) {
        atomicExch(invalid,1);
        continue;
      }
      double cx=box.pbc_x ? nearbyint(sx) : 0.0;
      double cy=box.pbc_y ? nearbyint(sy) : 0.0;
      double cz=box.pbc_z ? nearbyint(sz) : 0.0;
      x-=h[0]*cx+h[1]*cy+h[2]*cz;
      y-=h[3]*cx+h[4]*cy+h[5]*cz;
      z-=h[6]*cx+h[7]*cy+h[8]*cz;
      sx-=cx; sy-=cy; sz-=cz;
      if (!isfinite(x) || !isfinite(y) || !isfinite(z) ||
          !isfinite(sx) || !isfinite(sy) || !isfinite(sz)) {
        atomicExch(invalid,1);
        continue;
      }
      int alo=box.pbc_x ? int(ceil(-sx-reach[0])) : 0;
      int ahi=box.pbc_x ? int(floor(-sx+reach[0])) : 0;
      int blo=box.pbc_y ? int(ceil(-sy-reach[1])) : 0;
      int bhi=box.pbc_y ? int(floor(-sy+reach[1])) : 0;
      int clo=box.pbc_z ? int(ceil(-sz-reach[2])) : 0;
      int chi=box.pbc_z ? int(floor(-sz+reach[2])) : 0;
      for(int a=alo;a<=ahi;++a) for(int b=blo;b<=bhi;++b)
        for(int c=clo;c<=chi;++c) {
          if (i == j && a == 0 && b == 0 && c == 0) {
            continue;
          }
          double dx=x+h[0]*a+h[1]*b+h[2]*c;
          double dy=y+h[3]*a+h[4]*b+h[5]*c;
          double dz=z+h[6]*a+h[7]*b+h[8]*c;
          if(dx*dx+dy*dy+dz*dz<rc*rc) {
            if(Fill) {
              const int64_t edge = offsets[i] + count;
              source[edge] = j;
              vec[size_t(3) * edge] = float(dx);
              vec[size_t(3) * edge + 1] = float(dy);
              vec[size_t(3) * edge + 2] = float(dz);
              if (source_count) atomicAdd(source_count + j, 1);
            }
            ++count;
          }
        }
    }
  }
  if (!Fill) {
    counts[i] = count;
  }
}
__global__ void dp_frame_rows(int n, int64_t ne, const int* type, const int64_t* offset,
 int64_t* model_type, int64_t* rows, int64_t* source_rows) {
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<n) { model_type[i]=type[i]; rows[i]=offset[i]; }
 if(i==n-1) { rows[n]=ne; if (source_rows) source_rows[n]=ne; }
}
__global__ void dp_finish_edge_count(int n, const int64_t* offsets, const int64_t* counts,
 const int* invalid, int64_t* result) {
 if (threadIdx.x == 0) result[0] = *invalid ? -1 : offsets[n-1]+counts[n-1];
}

// ============================================================================
// Skin-cached candidate CSR + cooperative sub-warp filtering for fixed boxes
// ============================================================================
__device__ __forceinline__ int64_t dp_pack_shift(int64_t a, int64_t b, int64_t c)
{
  constexpr int64_t bias = 1LL << 20;
  constexpr uint64_t mask = (1ULL << 21) - 1ULL;
  return static_cast<int64_t>(
    (static_cast<uint64_t>(a + bias) & mask) |
    ((static_cast<uint64_t>(b + bias) & mask) << 21) |
    ((static_cast<uint64_t>(c + bias) & mask) << 42));
}

__device__ __forceinline__ void dp_unpack_shift(int64_t packed, int& a, int& b, int& c)
{
  constexpr int bias = 1 << 20;
  constexpr uint64_t mask = (1ULL << 21) - 1ULL;
  const uint64_t u = static_cast<uint64_t>(packed);
  a = static_cast<int>(u & mask) - bias;
  b = static_cast<int>((u >> 21) & mask) - bias;
  c = static_cast<int>((u >> 42) & mask) - bias;
}

__global__ void dp_fill_model_type_once(int n, const int* __restrict__ type, int64_t* model_type)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) model_type[i] = static_cast<int64_t>(type[i]);
}

__global__ void dp_fill_atom_frame(const int* __restrict__ frame_offsets, int* atom_frame)
{
  const int frame = blockIdx.y;
  const int begin = frame_offsets[frame], end = frame_offsets[frame + 1];
  const int i = begin + blockIdx.x * blockDim.x + threadIdx.x;
  if (i < end) atom_frame[i] = frame;
}

__global__ void dp_check_drift(
  int n, double half_skin_sq, const double* __restrict__ pos, const double* __restrict__ pos_ref,
  int* need_rebuild)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const double x = pos[i], y = pos[i + n], z = pos[i + 2 * n];
  const double dx = x - pos_ref[i];
  const double dy = y - pos_ref[i + n];
  const double dz = z - pos_ref[i + 2 * n];
  const double d2 = dx * dx + dy * dy + dz * dz;
  if (!isfinite(d2) || d2 > half_skin_sq) {
    atomicExch(need_rebuild, 1);
  }
}

template<bool Fill>
__global__ void dp_cand_edges(
  int total, const int* __restrict__ frame_offsets, const Box* __restrict__ boxes,
  const DPFrameCells* __restrict__ all_cells, double rc_cand, const int* __restrict__ types,
  const int* __restrict__ excluded, int nt, const double* __restrict__ pos,
  const int* __restrict__ head, const int* __restrict__ next, int* invalid,
  double* pos_ref, int* cand_counts, const int* __restrict__ cand_offsets,
  int* cand_j, int64_t* cand_abc)
{
  const int frame = blockIdx.y;
  const int begin = frame_offsets[frame], end = frame_offsets[frame + 1];
  const Box box = boxes[frame];
  const DPFrameCells cells = all_cells[frame];
  const int i = begin + blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= end) return;
  if (!Fill) {
    pos_ref[i] = pos[i];
    pos_ref[i + total] = pos[i + total];
    pos_ref[i + 2 * total] = pos[i + 2 * total];
  }
  if (cells.nx == 0 || next[i] == -2) {
    if (!Fill) cand_counts[i] = 0;
    return;
  }
  const double* h = box.cpu_h;
  const double* reach = cells.reach;
  int bx, by, bz;
  if (!dp_atom_bin(pos, total, i, box, cells, bx, by, bz)) {
    if (!Fill) cand_counts[i] = 0;
    atomicExch(invalid, 1);
    return;
  }
  const double xi = pos[i], yi = pos[i + total], zi = pos[i + 2 * total];
  const int ti = types[i];
  const double rc_cand_sq = rc_cand * rc_cand;
  int count = 0;
  const int xlo = box.pbc_x && cells.nx <= 2 ? 0 : -1;
  const int ylo = box.pbc_y && cells.ny <= 2 ? 0 : -1;
  const int zlo = box.pbc_z && cells.nz <= 2 ? 0 : -1;
  const int xhi = box.pbc_x && cells.nx == 1 ? 0 : 1;
  const int yhi = box.pbc_y && cells.ny == 1 ? 0 : 1;
  const int zhi = box.pbc_z && cells.nz == 1 ? 0 : 1;
  const int base_off = Fill ? cand_offsets[i] : 0;
  for (int ix = xlo; ix <= xhi; ++ix)
    for (int iy = ylo; iy <= yhi; ++iy)
      for (int iz = zlo; iz <= zhi; ++iz) {
        const int xbin = dp_neighbor_bin(bx, ix, cells.nx, box.pbc_x);
        const int ybin = dp_neighbor_bin(by, iy, cells.ny, box.pbc_y);
        const int zbin = dp_neighbor_bin(bz, iz, cells.nz, box.pbc_z);
        if (xbin < 0 || ybin < 0 || zbin < 0) continue;
        const int cell = cells.base + (xbin * cells.ny + ybin) * cells.nz + zbin;
        for (int j = head[cell]; j != -1; j = next[j]) {
          if (excluded[ti * nt + types[j]]) continue;
          const double rx = pos[j] - xi;
          const double ry = pos[j + total] - yi;
          const double rz = pos[j + 2 * total] - zi;
          const double sx0 = h[9] * rx + h[10] * ry + h[11] * rz;
          const double sy0 = h[12] * rx + h[13] * ry + h[14] * rz;
          const double sz0 = h[15] * rx + h[16] * ry + h[17] * rz;
          if (!isfinite(rx) || !isfinite(ry) || !isfinite(rz) ||
              !isfinite(sx0) || !isfinite(sy0) || !isfinite(sz0)) {
            atomicExch(invalid, 1);
            continue;
          }
          const double cx = box.pbc_x ? nearbyint(sx0) : 0.0;
          const double cy = box.pbc_y ? nearbyint(sy0) : 0.0;
          const double cz = box.pbc_z ? nearbyint(sz0) : 0.0;
          const double sx = sx0 - cx, sy = sy0 - cy, sz = sz0 - cz;
          if (!isfinite(sx) || !isfinite(sy) || !isfinite(sz)) {
            atomicExch(invalid, 1);
            continue;
          }
          const int alo = box.pbc_x ? int(ceil(-sx - reach[0])) : 0;
          const int ahi = box.pbc_x ? int(floor(-sx + reach[0])) : 0;
          const int blo = box.pbc_y ? int(ceil(-sy - reach[1])) : 0;
          const int bhi = box.pbc_y ? int(floor(-sy + reach[1])) : 0;
          const int clo = box.pbc_z ? int(ceil(-sz - reach[2])) : 0;
          const int chi = box.pbc_z ? int(floor(-sz + reach[2])) : 0;
          const int64_t icx = static_cast<int64_t>(cx);
          const int64_t icy = static_cast<int64_t>(cy);
          const int64_t icz = static_cast<int64_t>(cz);
          for (int a = alo; a <= ahi; ++a)
            for (int b = blo; b <= bhi; ++b)
              for (int c = clo; c <= chi; ++c) {
                const int64_t A = static_cast<int64_t>(a) - icx;
                const int64_t B = static_cast<int64_t>(b) - icy;
                const int64_t C = static_cast<int64_t>(c) - icz;
                if (i == j && A == 0 && B == 0 && C == 0) continue;
                if (A <= -(1LL << 20) || A >= (1LL << 20) ||
                    B <= -(1LL << 20) || B >= (1LL << 20) ||
                    C <= -(1LL << 20) || C >= (1LL << 20)) {
                  atomicExch(invalid, 1);
                  continue;
                }
                const double dx = rx + (h[0] * double(A) + h[1] * double(B) + h[2] * double(C));
                const double dy = ry + (h[3] * double(A) + h[4] * double(B) + h[5] * double(C));
                const double dz = rz + (h[6] * double(A) + h[7] * double(B) + h[8] * double(C));
                if (dx * dx + dy * dy + dz * dz < rc_cand_sq) {
                  if (Fill) {
                    const int slot = base_off + count;
                    cand_j[slot] = j;
                    cand_abc[slot] = dp_pack_shift(A, B, C);
                  }
                  ++count;
                }
              }
        }
      }
  if (!Fill) {
    cand_counts[i] = count;
  }
}

__global__ void dp_finish_cand_count(
  int n, int* cand_offsets, const int* __restrict__ cand_counts, const int* __restrict__ invalid,
  int* total_out)
{
  if (threadIdx.x == 0) {
    const int tot = *invalid ? -1 : (cand_offsets[n - 1] + cand_counts[n - 1]);
    cand_offsets[n] = tot > 0 ? tot : 0;
    total_out[0] = tot;
  }
}

// Cooperative 16-thread sub-warp (half-warp) candidate filtering: count edges within rc
template<bool IsOrtho>
__global__ void dp_filter_cand_count(
  int n, double rc2, const Box* __restrict__ boxes, const int* __restrict__ atom_frame,
  const double* __restrict__ pos,
  const int* __restrict__ cand_offsets, const int* __restrict__ cand_j,
  const int64_t* __restrict__ cand_abc, int* counts)
{
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int atom = tid >> 4;
  const int lane = threadIdx.x & 31;
  const int half_warp = lane >> 4;
  const int sub_lane = lane & 15;
  if (atom >= n) return;
  const double xi = pos[atom], yi = pos[atom + n], zi = pos[atom + 2 * n];
  const int begin = cand_offsets[atom];
  const int end = cand_offsets[atom + 1];
  const double* h = boxes[atom_frame[atom]].cpu_h;
  int count = 0;
  for (int c = begin + sub_lane; c < end; c += 16) {
    const int j = cand_j[c];
    int A, B, C;
    dp_unpack_shift(cand_abc[c], A, B, C);
    double dx, dy, dz;
    if (IsOrtho) {
      dx = (pos[j] - xi) + h[0] * double(A);
      dy = (pos[j + n] - yi) + h[4] * double(B);
      dz = (pos[j + 2 * n] - zi) + h[8] * double(C);
    } else {
      dx = (pos[j] - xi) + (h[0] * double(A) + h[1] * double(B) + h[2] * double(C));
      dy = (pos[j + n] - yi) + (h[3] * double(A) + h[4] * double(B) + h[5] * double(C));
      dz = (pos[j + 2 * n] - zi) + (h[6] * double(A) + h[7] * double(B) + h[8] * double(C));
    }
    if (dx * dx + dy * dy + dz * dz < rc2) ++count;
  }
#ifdef USE_HIP
  __shared__ int s_cnt[BLOCK_SIZE_FORCE];
  s_cnt[threadIdx.x] = count;
  __syncthreads();
  for (int offset = 8; offset > 0; offset >>= 1) {
    if (sub_lane < offset) s_cnt[threadIdx.x] += s_cnt[threadIdx.x + offset];
    __syncthreads();
  }
  if (sub_lane == 0) counts[atom] = s_cnt[threadIdx.x];
#else
  const unsigned mask = half_warp ? 0xffff0000u : 0x0000ffffu;
  for (int offset = 8; offset > 0; offset >>= 1) {
    count += __shfl_down_sync(mask, count, offset, 16);
  }
  if (sub_lane == 0) counts[atom] = count;
#endif
}

__global__ void dp_frame_rows_device(
  int n, int edge_storage, const int* __restrict__ offsets, const int* __restrict__ counts,
  int64_t* dest_rows, int* source_cursor, int64_t* edge_total, int* sync_flags)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const int off = offsets[i];
    dest_rows[i] = static_cast<int64_t>(off);
    if (source_cursor) source_cursor[i] = off;
  }
  if (i == n - 1) {
    const int64_t ne = static_cast<int64_t>(offsets[n - 1]) + static_cast<int64_t>(counts[n - 1]);
    dest_rows[n] = ne;
    edge_total[0] = ne;
    if (sync_flags) {
      const int req = (ne > edge_storage || edge_storage < 2)
        ? static_cast<int>(ne > 2 ? ne : 2) : 0;
      sync_flags[1] = req;
    }
  }
}

// Cooperative 16-thread sub-warp (half-warp) edge fill + optional direct symmetric source_order
template<bool IsOrtho, bool DirectSourceOrder, bool CountSource>
__global__ void dp_filter_cand_fill(
  int n, int storage, double rc2, const Box* __restrict__ boxes, const int* __restrict__ atom_frame,
  const double* __restrict__ pos,
  const int* __restrict__ cand_offsets, const int* __restrict__ cand_j,
  const int64_t* __restrict__ cand_abc, const int* __restrict__ edge_offsets,
  int* source, float* vec, int* source_cursor_or_count, int64_t* source_order)
{
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int atom = tid >> 4;
  const int lane = threadIdx.x & 31;
  const int half_warp = lane >> 4;
  const int sub_lane = lane & 15;
  if (atom >= n) return;
  const double xi = pos[atom], yi = pos[atom + n], zi = pos[atom + 2 * n];
  const int begin = cand_offsets[atom];
  const int end = cand_offsets[atom + 1];
  const int row_base = edge_offsets[atom];
  const double* h = boxes[atom_frame[atom]].cpu_h;
  int written = 0;
#ifdef USE_HIP
  __shared__ int s_keep[BLOCK_SIZE_FORCE];
#else
  const unsigned mask = half_warp ? 0xffff0000u : 0x0000ffffu;
#endif
  for (int base = begin; base < end; base += 16) {
    const int c = base + sub_lane;
    bool keep = false;
    int j = 0;
    double dx = 0.0, dy = 0.0, dz = 0.0;
    if (c < end) {
      j = cand_j[c];
      int A, B, C;
      dp_unpack_shift(cand_abc[c], A, B, C);
      if (IsOrtho) {
        dx = (pos[j] - xi) + h[0] * double(A);
        dy = (pos[j + n] - yi) + h[4] * double(B);
        dz = (pos[j + 2 * n] - zi) + h[8] * double(C);
      } else {
        dx = (pos[j] - xi) + (h[0] * double(A) + h[1] * double(B) + h[2] * double(C));
        dy = (pos[j + n] - yi) + (h[3] * double(A) + h[4] * double(B) + h[5] * double(C));
        dz = (pos[j + 2 * n] - zi) + (h[6] * double(A) + h[7] * double(B) + h[8] * double(C));
      }
      keep = (dx * dx + dy * dy + dz * dz < rc2);
    }
    int local_off = 0;
    int chunk_cnt = 0;
#ifdef USE_HIP
    s_keep[threadIdx.x] = keep ? 1 : 0;
    __syncthreads();
    const int group_base = threadIdx.x - sub_lane;
    for (int k = 0; k < sub_lane; ++k) local_off += s_keep[group_base + k];
    for (int k = 0; k < 16; ++k) chunk_cnt += s_keep[group_base + k];
    __syncthreads();
#else
    const unsigned ballot = __ballot_sync(mask, keep);
    const unsigned sub_ballot = half_warp ? (ballot >> 16) : (ballot & 0xffffu);
    local_off = __popc(sub_ballot & ((1u << sub_lane) - 1u));
    chunk_cnt = __popc(sub_ballot);
#endif
    if (keep) {
      const int edge = row_base + written + local_off;
      if (edge < storage) {
        source[edge] = j;
        vec[static_cast<size_t>(edge) * 3] = static_cast<float>(dx);
        vec[static_cast<size_t>(edge) * 3 + 1] = static_cast<float>(dy);
        vec[static_cast<size_t>(edge) * 3 + 2] = static_cast<float>(dz);
        if (DirectSourceOrder) {
          const int pos_idx = atomicAdd(source_cursor_or_count + j, 1);
          if (pos_idx < storage) source_order[pos_idx] = static_cast<int64_t>(edge);
        } else if (CountSource) {
          atomicAdd(source_cursor_or_count + j, 1);
        }
      }
    }
    written += chunk_cnt;
  }
}

__global__ void dp_prepare_source_rows_device(
  int n, const int64_t* __restrict__ edge_total, const int* __restrict__ source_offset,
  int64_t* source_row_ptr, int* source_cursor)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const int off = source_offset[i];
    source_row_ptr[i] = static_cast<int64_t>(off);
    source_cursor[i] = off;
  }
  if (i == n - 1) {
    source_row_ptr[n] = edge_total[0];
  }
}

__global__ void dp_build_source_order_device(
  const int64_t* __restrict__ edge_total, const int* __restrict__ source,
  int* source_cursor, int64_t* source_order)
{
  const int nedge = static_cast<int>(edge_total[0]);
  for (int edge = blockIdx.x * blockDim.x + threadIdx.x; edge < nedge;
       edge += blockDim.x * gridDim.x) {
    const int position = atomicAdd(source_cursor + source[edge], 1);
    source_order[position] = static_cast<int64_t>(edge);
  }
}

__global__ void dp_fill_canonical_guards_device(
  const int64_t* __restrict__ edge_total, int* prev_ne, int storage, bool full_reset,
  int* source, float* edge_vec, int64_t* source_order, int* sync_flags)
{
  const int begin = static_cast<int>(edge_total[0]);
  const int end = full_reset ? storage : (prev_ne[0] < storage ? prev_ne[0] : storage);
  for (int edge = begin + blockIdx.x * blockDim.x + threadIdx.x; edge < end;
       edge += blockDim.x * gridDim.x) {
    source[edge] = 0;
    edge_vec[static_cast<size_t>(edge) * 3] = 0.0f;
    edge_vec[static_cast<size_t>(edge) * 3 + 1] = 0.0f;
    edge_vec[static_cast<size_t>(edge) * 3 + 2] = 0.0f;
    if (source_order) source_order[edge] = static_cast<int64_t>(edge);
  }
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    prev_ne[0] = begin;
    if (sync_flags) {
      sync_flags[0] = 0;
      sync_flags[1] = 0;
    }
  }
}

// ============================================================================
// Thick-box fast path (thickness > 2 * (rc + skin), L <= 256 A):
// - Contiguous cell-sorted half-width grid with corner-sphere pruning
// - Aligned centered float4 wrapped positions (FP32 ALU + 16 B/atom)
// - Full 32-thread warp filtering + cand_j-only CSR (4 bytes/cand)
// ============================================================================
__device__ __forceinline__ float4 dp_wrap_atom_f(
  const double* __restrict__ pos, int n, int i, const Box& box, bool is_ortho)
{
  const double x = pos[i], y = pos[i + n], z = pos[i + 2 * n];
  const double* h = box.cpu_h;
  if (is_ortho) {
    const double wx = box.pbc_x ? (x - h[0] * floor(x * h[9]) - 0.5 * h[0]) : x;
    const double wy = box.pbc_y ? (y - h[4] * floor(y * h[13]) - 0.5 * h[4]) : y;
    const double wz = box.pbc_z ? (z - h[8] * floor(z * h[17]) - 0.5 * h[8]) : z;
    return make_float4(static_cast<float>(wx), static_cast<float>(wy), static_cast<float>(wz), 0.0f);
  }
  double sx = h[9] * x + h[10] * y + h[11] * z;
  double sy = h[12] * x + h[13] * y + h[14] * z;
  double sz = h[15] * x + h[16] * y + h[17] * z;
  if (box.pbc_x) sx -= floor(sx) + 0.5;
  if (box.pbc_y) sy -= floor(sy) + 0.5;
  if (box.pbc_z) sz -= floor(sz) + 0.5;
  return make_float4(
    static_cast<float>(h[0] * sx + h[1] * sy + h[2] * sz),
    static_cast<float>(h[3] * sx + h[4] * sy + h[5] * sz),
    static_cast<float>(h[6] * sx + h[7] * sy + h[8] * sz),
    0.0f);
}

__device__ __forceinline__ void dp_apply_mic_f(const Box& box, float& x12, float& y12, float& z12)
{
  const double* h = box.cpu_h;
  float sx = static_cast<float>(h[9]) * x12 + static_cast<float>(h[10]) * y12 + static_cast<float>(h[11]) * z12;
  float sy = static_cast<float>(h[12]) * x12 + static_cast<float>(h[13]) * y12 + static_cast<float>(h[14]) * z12;
  float sz = static_cast<float>(h[15]) * x12 + static_cast<float>(h[16]) * y12 + static_cast<float>(h[17]) * z12;
  if (box.pbc_x) sx -= nearbyintf(sx);
  if (box.pbc_y) sy -= nearbyintf(sy);
  if (box.pbc_z) sz -= nearbyintf(sz);
  x12 = static_cast<float>(h[0]) * sx + static_cast<float>(h[1]) * sy + static_cast<float>(h[2]) * sz;
  y12 = static_cast<float>(h[3]) * sx + static_cast<float>(h[4]) * sy + static_cast<float>(h[5]) * sz;
  z12 = static_cast<float>(h[6]) * sx + static_cast<float>(h[7]) * sy + static_cast<float>(h[8]) * sz;
}

template<bool IsOrtho>
__global__ void dp_wrap_pos4_and_check_drift(
  int n, double half_skin_sq, const Box* __restrict__ boxes, const int* __restrict__ atom_frame,
  const double* __restrict__ pos,
  const double* __restrict__ pos_ref, float4* pos4, int* need_rebuild)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const Box box = boxes[atom_frame[i]];
  const double x = pos[i], y = pos[i + n], z = pos[i + 2 * n];
  const double dx = x - pos_ref[i];
  const double dy = y - pos_ref[i + n];
  const double dz = z - pos_ref[i + 2 * n];
  const double d2 = dx * dx + dy * dy + dz * dz;
  const float4 wp = dp_wrap_atom_f(pos, n, i, box, IsOrtho);
  pos4[i] = wp;
  if (!isfinite(d2) || d2 > half_skin_sq || !isfinite(wp.x) || !isfinite(wp.y) || !isfinite(wp.z)) {
    atomicExch(need_rebuild, 1);
  }
}

template<bool IsOrtho>
__global__ void dp_thick_count_cells(
  int total, const int* __restrict__ frame_offsets, const Box* __restrict__ boxes,
  const DPThickGrid* __restrict__ grids,
  const double* __restrict__ pos, const int* __restrict__ types, int nt,
  int* invalid, double* pos_ref, float4* pos4, int* atom_cell, int* cell_counts)
{
  const int frame = blockIdx.y;
  const int begin = frame_offsets[frame], end = frame_offsets[frame + 1];
  const int i = begin + blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= end) return;
  const Box box = boxes[frame];
  const DPThickGrid tg = grids[frame];
  const double x = pos[i], y = pos[i + total], z = pos[i + 2 * total];
  pos_ref[i] = x;
  pos_ref[i + total] = y;
  pos_ref[i + 2 * total] = z;
  if (types[i] < 0 || types[i] >= nt || !isfinite(x) || !isfinite(y) || !isfinite(z)) {
    atomicExch(invalid, 1);
    atom_cell[i] = -1;
    return;
  }
  const double* h = box.cpu_h;
  double sx, sy, sz;
  if (IsOrtho) {
    sx = x * h[9];
    sy = y * h[13];
    sz = z * h[17];
    if (box.pbc_x) sx -= floor(sx);
    if (box.pbc_y) sy -= floor(sy);
    if (box.pbc_z) sz -= floor(sz);
    pos4[i] = make_float4(
      static_cast<float>(box.pbc_x ? (sx - 0.5) * h[0] : x),
      static_cast<float>(box.pbc_y ? (sy - 0.5) * h[4] : y),
      static_cast<float>(box.pbc_z ? (sz - 0.5) * h[8] : z),
      0.0f);
  } else {
    sx = h[9] * x + h[10] * y + h[11] * z;
    sy = h[12] * x + h[13] * y + h[14] * z;
    sz = h[15] * x + h[16] * y + h[17] * z;
    if (box.pbc_x) sx -= floor(sx);
    if (box.pbc_y) sy -= floor(sy);
    if (box.pbc_z) sz -= floor(sz);
    const double cx = box.pbc_x ? (sx - 0.5) : sx;
    const double cy = box.pbc_y ? (sy - 0.5) : sy;
    const double cz = box.pbc_z ? (sz - 0.5) : sz;
    pos4[i] = make_float4(
      static_cast<float>(h[0] * cx + h[1] * cy + h[2] * cz),
      static_cast<float>(h[3] * cx + h[4] * cy + h[5] * cz),
      static_cast<float>(h[6] * cx + h[7] * cy + h[8] * cz),
      0.0f);
  }
  if (!isfinite(sx) || !isfinite(sy) || !isfinite(sz)) {
    atomicExch(invalid, 1);
    atom_cell[i] = -1;
    return;
  }
  const int bx = dp_bin(sx, tg.nx, box.pbc_x);
  const int by = dp_bin(sy, tg.ny, box.pbc_y);
  const int bz = dp_bin(sz, tg.nz, box.pbc_z);
  const int cell = tg.cell_base + (bx * tg.ny + by) * tg.nz + bz;
  atom_cell[i] = cell;
  atomicAdd(cell_counts + cell, 1);
}

__global__ void dp_thick_init_cell_cursor(
  int total_cells, int* cell_offsets, const int* __restrict__ cell_counts, int* cell_cursor)
{
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c < total_cells) {
    cell_cursor[c] = cell_offsets[c];
  }
  if (c == total_cells - 1) {
    cell_offsets[total_cells] = cell_offsets[total_cells - 1] + cell_counts[total_cells - 1];
  }
}

__global__ void dp_thick_scatter_cells(
  int n, const int* __restrict__ atom_cell, const float4* __restrict__ pos4,
  const int* __restrict__ types, int* cell_cursor,
  float4* sorted_pos4, int* sorted_id, int* sorted_type)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int cell = atom_cell[i];
  if (cell < 0) return;
  const int slot = atomicAdd(cell_cursor + cell, 1);
  sorted_pos4[slot] = pos4[i];
  sorted_id[slot] = i;
  sorted_type[slot] = types[i];
}

template<bool Fill, bool IsOrtho, bool HasExclude>
__global__ void dp_thick_cand_edges(
  const int* __restrict__ frame_offsets, const Box* __restrict__ boxes,
  const DPThickGrid* __restrict__ grids, float rc_cand_sq,
  const int* __restrict__ types, const int* __restrict__ excluded, int nt,
  const float4* __restrict__ pos4, const int* __restrict__ atom_cell,
  const int* __restrict__ cell_offsets, const float4* __restrict__ sorted_pos4,
  const int* __restrict__ sorted_id, const int* __restrict__ sorted_type,
  int* cand_counts, const int* __restrict__ cand_offsets, int* cand_j)
{
  const int frame = blockIdx.y;
  const int begin = frame_offsets[frame], end = frame_offsets[frame + 1];
  const int i = begin + blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= end) return;
  const int raw_cell = atom_cell[i];
  if (raw_cell < 0) {
    if (!Fill) cand_counts[i] = 0;
    return;
  }
  const Box box = boxes[frame];
  const DPThickGrid tg = grids[frame];
  const int frame_cell_base = tg.cell_base;
  const int local_cell = raw_cell - frame_cell_base;
  const int bz = local_cell % tg.nz;
  const int tmp = local_cell / tg.nz;
  const int by = tmp % tg.ny;
  const int bx = tmp / tg.ny;
  const float4 pi = pos4[i];
  const int ti = HasExclude ? types[i] : 0;
  const float Lx = static_cast<float>(box.cpu_h[0]);
  const float Ly = static_cast<float>(box.cpu_h[4]);
  const float Lz = static_cast<float>(box.cpu_h[8]);
  const float hLx = 0.5f * Lx, hLy = 0.5f * Ly, hLz = 0.5f * Lz;
  const float wx = static_cast<float>(tg.wx);
  const float wy = static_cast<float>(tg.wy);
  const float wz = static_cast<float>(tg.wz);
  const int xlo = (box.pbc_x && tg.nx <= 2 && tg.sx == 1) ? 0 : -tg.sx;
  const int ylo = (box.pbc_y && tg.ny <= 2 && tg.sy == 1) ? 0 : -tg.sy;
  const int zlo = (box.pbc_z && tg.nz <= 2 && tg.sz == 1) ? 0 : -tg.sz;
  const int xhi = (box.pbc_x && tg.nx == 1) ? 0 : tg.sx;
  const int yhi = (box.pbc_y && tg.ny == 1) ? 0 : tg.sy;
  const int zhi = (box.pbc_z && tg.nz == 1) ? 0 : tg.sz;
  const int base_off = Fill ? cand_offsets[i] : 0;
  int count = 0;
  for (int ix = xlo; ix <= xhi; ++ix) {
    const int xbin = dp_neighbor_bin(bx, ix, tg.nx, box.pbc_x);
    if (xbin < 0) continue;
    const float dcx = (IsOrtho && (ix > 1 || ix < -1)) ? (float(abs(ix) - 1) * wx) : 0.0f;
    const float dcx2 = dcx * dcx;
    if (IsOrtho && dcx2 >= rc_cand_sq) continue;
    for (int iy = ylo; iy <= yhi; ++iy) {
      const int ybin = dp_neighbor_bin(by, iy, tg.ny, box.pbc_y);
      if (ybin < 0) continue;
      const float dcy = (IsOrtho && (iy > 1 || iy < -1)) ? (float(abs(iy) - 1) * wy) : 0.0f;
      const float dcxy2 = dcx2 + dcy * dcy;
      if (IsOrtho && dcxy2 >= rc_cand_sq) continue;
      for (int iz = zlo; iz <= zhi; ++iz) {
        const float dcz = (IsOrtho && (iz > 1 || iz < -1)) ? (float(abs(iz) - 1) * wz) : 0.0f;
        if (IsOrtho && dcxy2 + dcz * dcz >= rc_cand_sq) continue;
        const int zbin = dp_neighbor_bin(bz, iz, tg.nz, box.pbc_z);
        if (zbin < 0) continue;
        const int cell = frame_cell_base + (xbin * tg.ny + ybin) * tg.nz + zbin;
        const int c_begin = cell_offsets[cell];
        const int c_end = cell_offsets[cell + 1];
        for (int k = c_begin; k < c_end; ++k) {
          const int j = sorted_id[k];
          if (j == i) continue;
          if (HasExclude && excluded[ti * nt + sorted_type[k]]) continue;
          const float4 pj = sorted_pos4[k];
          float dx = pj.x - pi.x;
          float dy = pj.y - pi.y;
          float dz = pj.z - pi.z;
          if (IsOrtho) {
            if (box.pbc_x) { if (dx > hLx) dx -= Lx; else if (dx < -hLx) dx += Lx; }
            if (box.pbc_y) { if (dy > hLy) dy -= Ly; else if (dy < -hLy) dy += Ly; }
            if (box.pbc_z) { if (dz > hLz) dz -= Lz; else if (dz < -hLz) dz += Lz; }
          } else {
            dp_apply_mic_f(box, dx, dy, dz);
          }
          if (dx * dx + dy * dy + dz * dz < rc_cand_sq) {
            if (Fill) cand_j[base_off + count] = j;
            ++count;
          }
        }
      }
    }
  }
  if (!Fill) cand_counts[i] = count;
}

template<bool IsOrtho>
__global__ void dp_filter_thick_count(
  int n, float rc2, const Box* __restrict__ boxes, const int* __restrict__ atom_frame,
  const float4* __restrict__ pos4,
  const int* __restrict__ cand_offsets, const int* __restrict__ cand_j, int* counts)
{
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int atom = tid >> 5;
  const int lane = threadIdx.x & 31;
  if (atom >= n) return;
  const Box box = boxes[atom_frame[atom]];
  const float4 pi = __ldg(pos4 + atom);
  const int begin = cand_offsets[atom];
  const int end = cand_offsets[atom + 1];
  const float Lx = static_cast<float>(box.cpu_h[0]);
  const float Ly = static_cast<float>(box.cpu_h[4]);
  const float Lz = static_cast<float>(box.cpu_h[8]);
  const float hLx = 0.5f * Lx, hLy = 0.5f * Ly, hLz = 0.5f * Lz;
  int count = 0;
  for (int base = begin; base < end; base += 32) {
    const int c = base + lane;
    bool keep = false;
    if (c < end) {
      const float4 pj = __ldg(pos4 + __ldg(cand_j + c));
      float dx = pj.x - pi.x;
      float dy = pj.y - pi.y;
      float dz = pj.z - pi.z;
      if (IsOrtho) {
        if (box.pbc_x) { if (dx > hLx) dx -= Lx; else if (dx < -hLx) dx += Lx; }
        if (box.pbc_y) { if (dy > hLy) dy -= Ly; else if (dy < -hLy) dy += Ly; }
        if (box.pbc_z) { if (dz > hLz) dz -= Lz; else if (dz < -hLz) dz += Lz; }
      } else {
        dp_apply_mic_f(box, dx, dy, dz);
      }
      keep = (dx * dx + dy * dy + dz * dz < rc2);
    }
    count += __popc(__ballot_sync(0xffffffffu, keep));
  }
  if (lane == 0) counts[atom] = count;
}

template<bool IsOrtho, bool DirectSourceOrder, bool CountSource>
__global__ void dp_filter_thick_fill(
  int n, int storage, float rc2, const Box* __restrict__ boxes, const int* __restrict__ atom_frame,
  const float4* __restrict__ pos4,
  const int* __restrict__ cand_offsets, const int* __restrict__ cand_j,
  const int* __restrict__ edge_offsets, int* source, float* vec,
  int* source_cursor_or_count, int64_t* source_order)
{
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int atom = tid >> 5;
  const int lane = threadIdx.x & 31;
  if (atom >= n) return;
  const Box box = boxes[atom_frame[atom]];
  const float4 pi = __ldg(pos4 + atom);
  const int begin = cand_offsets[atom];
  const int end = cand_offsets[atom + 1];
  const int row_base = edge_offsets[atom];
  const float Lx = static_cast<float>(box.cpu_h[0]);
  const float Ly = static_cast<float>(box.cpu_h[4]);
  const float Lz = static_cast<float>(box.cpu_h[8]);
  const float hLx = 0.5f * Lx, hLy = 0.5f * Ly, hLz = 0.5f * Lz;
  int written = 0;
  for (int base = begin; base < end; base += 32) {
    const int c = base + lane;
    bool keep = false;
    int j = 0;
    float dx = 0.0f, dy = 0.0f, dz = 0.0f;
    if (c < end) {
      j = __ldg(cand_j + c);
      const float4 pj = __ldg(pos4 + j);
      dx = pj.x - pi.x;
      dy = pj.y - pi.y;
      dz = pj.z - pi.z;
      if (IsOrtho) {
        if (box.pbc_x) { if (dx > hLx) dx -= Lx; else if (dx < -hLx) dx += Lx; }
        if (box.pbc_y) { if (dy > hLy) dy -= Ly; else if (dy < -hLy) dy += Ly; }
        if (box.pbc_z) { if (dz > hLz) dz -= Lz; else if (dz < -hLz) dz += Lz; }
      } else {
        dp_apply_mic_f(box, dx, dy, dz);
      }
      keep = (dx * dx + dy * dy + dz * dz < rc2);
    }
    const unsigned ballot = __ballot_sync(0xffffffffu, keep);
    const int local_off = __popc(ballot & ((1u << lane) - 1u));
    const int chunk_cnt = __popc(ballot);
    if (keep) {
      const int edge = row_base + written + local_off;
      if (edge < storage) {
        source[edge] = j;
        vec[static_cast<size_t>(edge) * 3] = dx;
        vec[static_cast<size_t>(edge) * 3 + 1] = dy;
        vec[static_cast<size_t>(edge) * 3 + 2] = dz;
        if (DirectSourceOrder) {
          const int pos_idx = atomicAdd(source_cursor_or_count + j, 1);
          if (pos_idx < storage) source_order[pos_idx] = static_cast<int64_t>(edge);
        } else if (CountSource) {
          atomicAdd(source_cursor_or_count + j, 1);
        }
      }
    }
    written += chunk_cnt;
  }
}
}
bool DP::compute_frame_batch(
 const std::vector<Box>& boxes, const std::vector<int>& offsets,
 const GPU_Vector<int>& type, const GPU_Vector<double>& position,
 GPU_Vector<double>& potential, GPU_Vector<double>& force, GPU_Vector<double>& virial,
 const Box* device_replica_boxes, int beads_per_replica, bool need_atomic_virial, bool fixed_geometry)
{
 if (!fixed_geometry || !device_replica_boxes || beads_per_replica != 1) {
   batch_fixed_input = nullptr;
   batch_cand_valid_ = false;
 }
 frame_virial_frames_ = 0;
 const int n=static_cast<int>(type.size()), nf=static_cast<int>(boxes.size());
 const int nt=deep_pot.numb_types();
 if (!deep_pot.supports_canonical_graph_gpu_batch_v2() ||
     !deep_pot.has_canonical_graph_exclusion_metadata() || deep_pot.canonical_graph_requires_halo() ||
     (need_atomic_virial && !deep_pot.supports_atomic_virial())) return false;
 const bool need_source_csr = need_atomic_virial || deep_pot.canonical_graph_requires_source_csr();
 if (batch_excluded_host.empty()) {
   const auto keep = deep_pot.get_pair_exclude_table();
   batch_excluded_host.assign(size_t(nt) * nt, 0);
   batch_excluded_symmetric_ = true;
   if (!keep.empty()) {
     if (keep.size() != size_t(nt + 1) * (nt + 1)) return false;
     for (int i=0; i<nt; ++i) for (int j=0; j<nt; ++j)
       batch_excluded_host[size_t(i)*nt+j] = !keep[size_t(i)*(nt+1)+j];
     for (int i=0; i<nt; ++i) for (int j=i+1; j<nt; ++j)
       if (batch_excluded_host[size_t(i)*nt+j] != batch_excluded_host[size_t(j)*nt+i])
         batch_excluded_symmetric_ = false;
   }
 }
 if (nf<1 || nf>65535 || n<1 || n>INT_MAX/9 ||
     !std::isfinite(rc) || rc<=0 || offsets.size()!=boxes.size()+1 ||
     offsets.front()!=0 || offsets.back()!=n || position.size()!=size_t(n)*3 ||
     potential.size()!=size_t(n) || force.size()!=size_t(n)*3 || virial.size()!=size_t(n)*9 ||
     batch_excluded_host.size()!=size_t(nt)*nt || beads_per_replica < 1 ||
     (device_replica_boxes && nf % beads_per_replica != 0)) return false;
 const bool offsets_changed = batch_offsets_host != offsets;
 std::vector<int64_t> frame_counts;
 int max_frame_atoms=batch_max_frame_atoms;
 if (offsets_changed) {
   frame_counts.resize(nf);
   max_frame_atoms=0;
   for(int b=0;b<nf;++b) {
     if(offsets[b]<0 || offsets[b+1]<=offsets[b] || offsets[b+1]>n) return false;
     int count=offsets[b+1]-offsets[b]; frame_counts[b]=count; if(count>max_frame_atoms) max_frame_atoms=count;
   }
   batch_cand_valid_ = false;
   batch_cand_cells_ready_ = false;
   batch_cand_storage_ = 0;
   batch_guards_init_ = false;
   batch_guards_has_src_order_ = false;
   batch_model_type_src_ = nullptr;
 }
 if(batch_excluded.size()==0) {
   batch_excluded.resize(size_t(nt)*nt);
   batch_excluded.copy_from_host(batch_excluded_host.data());
 }
 if (need_source_csr) { dp_grow(batch_src_count,n); dp_grow(batch_source_cursor,n); }
 dp_grow(batch_counts,n); dp_grow(batch_edge_offsets,n); dp_grow(batch_model_type,n);
 dp_grow(batch_dest_rows,n+1); if (need_source_csr) dp_grow(batch_source_rows,n+1);
 dp_grow(batch_node_counts,nf);
 dp_grow(batch_head,n); dp_grow(batch_next,n); dp_grow(batch_invalid,1);
 dp_grow(batch_frame_offsets,nf+1); dp_grow(batch_boxes,nf); dp_grow(batch_cells,nf);
 if (offsets_changed) {
   batch_frame_offsets.copy_from_host(offsets.data(),nf+1);
   batch_node_counts.copy_from_host(frame_counts.data(),nf);
   batch_offsets_host = offsets;
   batch_max_frame_atoms = max_frame_atoms;
 }

 // Fast path for fixed-geometry transport/NVT batches (supports both uniform
 // and heterogeneous per-frame fixed boxes): skin-cached candidate CSR +
 // FP32 float4 thick-box warp filtering + tight edge storage (~1.08x ne) +
 // single fused drift/overflow sync.
 const bool use_cand_fast_path = fixed_geometry && device_replica_boxes && beads_per_replica == 1;
 if (use_cand_fast_path) {
   const bool want_frame_virial = frame_virial_requested_ && !need_atomic_virial;
   const double skin = rc < 2.4 ? 0.25 * rc : 0.8;
   const double rc_cand = rc + skin;
   const double half_skin_sq = 0.25 * skin * skin;
   const int grid = (n + BLOCK_SIZE_FORCE - 1) / BLOCK_SIZE_FORCE;
   const int subwarp_grid = (n * 16 + BLOCK_SIZE_FORCE - 1) / BLOCK_SIZE_FORCE;
   const int warp_grid = (n * 32 + BLOCK_SIZE_FORCE - 1) / BLOCK_SIZE_FORCE;
   const dim3 frame_grid((max_frame_atoms + BLOCK_SIZE_FORCE - 1) / BLOCK_SIZE_FORCE, nf);
   dp_grow(batch_energy, n); dp_grow(batch_force_rm, size_t(n) * 3);
   if (need_atomic_virial) dp_grow(batch_virial_rm, size_t(n) * 9);
   if (want_frame_virial && frame_virial_.size() < size_t(nf) * 9) frame_virial_.resize(size_t(nf) * 9);
   dp_grow(batch_edge_total, 1);
   dp_grow(batch_cand_cells, nf);
   dp_grow(batch_pos_ref, size_t(n) * 3);
   dp_grow(batch_cand_counts, n); dp_grow(batch_cand_offsets, n + 1);
   dp_grow(batch_counts32, n); dp_grow(batch_edge_offsets32, n);
   dp_grow(batch_need_rebuild, 2); dp_grow(batch_cand_total, 1); dp_grow(batch_prev_ne, 1);
   dp_grow(batch_atom_frame, n);
   dp_grow(batch_thick_grids, nf);
   if (!batch_rebuild_host_) {
#ifdef USE_HIP
     CHECK(hipHostMalloc(&batch_rebuild_host_, 2 * sizeof(int)));
#else
     CHECK(cudaHostAlloc(&batch_rebuild_host_, 2 * sizeof(int), cudaHostAllocDefault));
#endif
   }
   if (batch_scan32_n_ != n) {
     size_t bytes = 0;
     CHECK(cub::DeviceScan::ExclusiveSum(nullptr, bytes, batch_counts32.data(), batch_edge_offsets32.data(), n));
     batch_scan32_bytes_ = bytes ? bytes : 1;
     batch_scan32_n_ = n;
     dp_grow(batch_cub_scratch, batch_scan32_bytes_);
   }
   if (batch_model_type_src_ != type.data() || offsets_changed) {
     dp_fill_model_type_once<<<grid, BLOCK_SIZE_FORCE>>>(n, type.data(), batch_model_type.data());
     dp_fill_atom_frame<<<frame_grid, BLOCK_SIZE_FORCE>>>(batch_frame_offsets.data(), batch_atom_frame.data());
     GPU_CHECK_KERNEL
     batch_model_type_src_ = type.data();
   }
   bool box_changed = !batch_cand_cells_ready_ || batch_cand_boxes_cache_.size() != boxes.size();
   for (int b = 0; !box_changed && b < nf; ++b) {
     const Box& bx = boxes[b];
     const Box& old = batch_cand_boxes_cache_[b];
     box_changed = bx.pbc_x != old.pbc_x || bx.pbc_y != old.pbc_y || bx.pbc_z != old.pbc_z ||
       std::memcmp(bx.cpu_h, old.cpu_h, sizeof(bx.cpu_h)) != 0;
   }
   if (batch_fixed_input != device_replica_boxes || box_changed) {
     batch_cand_valid_ = false;
     batch_cand_cells_ready_ = false;
   }
   bool is_ortho = true;
   bool is_thick = true;
   for (int b = 0; b < nf; ++b) {
     const Box& bx = boxes[b];
     if (bx.cpu_h[1] != 0.0 || bx.cpu_h[2] != 0.0 || bx.cpu_h[3] != 0.0 ||
         bx.cpu_h[5] != 0.0 || bx.cpu_h[6] != 0.0 || bx.cpu_h[7] != 0.0) {
       is_ortho = false;
     }
     const double vol = bx.get_volume();
     if (!std::isfinite(vol) || vol <= 0.0) {
       is_thick = false;
     } else {
       const double tx = vol / bx.get_area(0);
       const double ty = vol / bx.get_area(1);
       const double tz = vol / bx.get_area(2);
       if ((bx.pbc_x && !(tx > 2.0 * rc_cand + 1e-6)) ||
           (bx.pbc_y && !(ty > 2.0 * rc_cand + 1e-6)) ||
           (bx.pbc_z && !(tz > 2.0 * rc_cand + 1e-6)) ||
           tx > 256.0 || ty > 256.0 || tz > 256.0) {
         is_thick = false;
       }
     }
   }
   if (is_thick) {
     dp_grow(batch_pos4, size_t(n) * 4);
   }
   const double rc2 = rc * rc;
   const float rc2_f = static_cast<float>(rc2);
   const bool direct_src_order = need_source_csr && batch_excluded_symmetric_;
   auto launch_count_and_rows = [&]() {
     if (is_thick) {
       const auto* pos4 = reinterpret_cast<const float4*>(batch_pos4.data());
       if (is_ortho) {
         dp_filter_thick_count<true><<<warp_grid, BLOCK_SIZE_FORCE>>>(
           n, rc2_f, device_replica_boxes, batch_atom_frame.data(), pos4, batch_cand_offsets.data(), batch_cand_j.data(), batch_counts32.data());
       } else {
         dp_filter_thick_count<false><<<warp_grid, BLOCK_SIZE_FORCE>>>(
           n, rc2_f, device_replica_boxes, batch_atom_frame.data(), pos4, batch_cand_offsets.data(), batch_cand_j.data(), batch_counts32.data());
       }
     } else if (is_ortho) {
       dp_filter_cand_count<true><<<subwarp_grid, BLOCK_SIZE_FORCE>>>(
         n, rc2, device_replica_boxes, batch_atom_frame.data(), position.data(), batch_cand_offsets.data(),
         batch_cand_j.data(), batch_cand_abc.data(), batch_counts32.data());
     } else {
       dp_filter_cand_count<false><<<subwarp_grid, BLOCK_SIZE_FORCE>>>(
         n, rc2, device_replica_boxes, batch_atom_frame.data(), position.data(), batch_cand_offsets.data(),
         batch_cand_j.data(), batch_cand_abc.data(), batch_counts32.data());
     }
     GPU_CHECK_KERNEL
     size_t scan_bytes = batch_scan32_bytes_;
     CHECK(cub::DeviceScan::ExclusiveSum(
       batch_cub_scratch.data(), scan_bytes, batch_counts32.data(), batch_edge_offsets32.data(), n));
     dp_frame_rows_device<<<grid, BLOCK_SIZE_FORCE>>>(
       n, batch_cand_storage_, batch_edge_offsets32.data(), batch_counts32.data(),
       batch_dest_rows.data(), direct_src_order ? batch_source_cursor.data() : nullptr,
       batch_edge_total.data(), batch_need_rebuild.data());
     GPU_CHECK_KERNEL
   };
   bool need_rebuild = !batch_cand_valid_;
   bool already_counted = false;
   int overflow_ne = 0;
   if (!need_rebuild) {
     if (is_thick) {
       auto* pos4 = reinterpret_cast<float4*>(batch_pos4.data());
       if (is_ortho) {
         dp_wrap_pos4_and_check_drift<true><<<grid, BLOCK_SIZE_FORCE>>>(
           n, half_skin_sq, device_replica_boxes, batch_atom_frame.data(),
           position.data(), batch_pos_ref.data(), pos4, batch_need_rebuild.data());
       } else {
         dp_wrap_pos4_and_check_drift<false><<<grid, BLOCK_SIZE_FORCE>>>(
           n, half_skin_sq, device_replica_boxes, batch_atom_frame.data(),
           position.data(), batch_pos_ref.data(), pos4, batch_need_rebuild.data());
       }
     } else {
       dp_check_drift<<<grid, BLOCK_SIZE_FORCE>>>(
         n, half_skin_sq, position.data(), batch_pos_ref.data(), batch_need_rebuild.data());
     }
     GPU_CHECK_KERNEL
     launch_count_and_rows();
#ifdef USE_HIP
     CHECK(hipMemcpyAsync(batch_rebuild_host_, batch_need_rebuild.data(), 2 * sizeof(int), hipMemcpyDeviceToHost, 0));
     CHECK(hipStreamSynchronize(0));
#else
     CHECK(cudaMemcpyAsync(batch_rebuild_host_, batch_need_rebuild.data(), 2 * sizeof(int), cudaMemcpyDeviceToHost, 0));
     CHECK(cudaStreamSynchronize(0));
#endif
     need_rebuild = (batch_rebuild_host_[0] != 0);
     overflow_ne = batch_rebuild_host_[1];
     already_counted = !need_rebuild;
   }
   bool cand_ok = true;
   if (need_rebuild) {
     CHECK(gpuMemset(batch_need_rebuild.data(), 0, 2 * sizeof(int)));
   }
   if (need_rebuild && is_thick) {
     // Build contiguous cell-sorted half-width grids per frame
     std::vector<DPThickGrid> host_grids(nf);
     int total_cells = 0;
     const int max_cells_per_frame = std::max(1, 262144 / nf);
     for (int b = 0; b < nf; ++b) {
       const Box& bx = boxes[b];
       const double vol = bx.get_volume();
       const double th[3] = {vol / bx.get_area(0), vol / bx.get_area(1), vol / bx.get_area(2)};
       int bins[3] = {1, 1, 1}, st[3] = {1, 1, 1};
       for (int d = 0; d < 3; ++d) {
         const int n2 = static_cast<int>(std::nextafter(2.0 * th[d] / rc_cand, 0.0));
         if (n2 >= 5) {
           bins[d] = std::min(n2, 64);
           st[d] = 2;
         } else {
           const int n1 = std::max(1, static_cast<int>(std::nextafter(th[d] / rc_cand, 0.0)));
           bins[d] = std::min(n1, 64);
           st[d] = 1;
         }
       }
       while (double(bins[0]) * bins[1] * bins[2] > double(max_cells_per_frame)) {
         int d = bins[1] > bins[0] ? 1 : 0;
         if (bins[2] > bins[d]) d = 2;
         bins[d] = std::max(1, bins[d] / 2);
         if (bins[d] < 5) {
           const int n1 = std::max(1, static_cast<int>(std::nextafter(th[d] / rc_cand, 0.0)));
           bins[d] = std::min(bins[d], n1);
           st[d] = 1;
         }
       }
       host_grids[b] = {bins[0], bins[1], bins[2], st[0], st[1], st[2], total_cells,
                        bx.cpu_h[0] / bins[0], bx.cpu_h[4] / bins[1], bx.cpu_h[8] / bins[2]};
       total_cells += bins[0] * bins[1] * bins[2];
     }
     if (!batch_cand_cells_ready_) {
       batch_thick_grids.copy_from_host(host_grids.data(), nf);
     }
     dp_grow(batch_sorted_pos4, size_t(n) * 4);
     dp_grow(batch_sorted_id, n);
     dp_grow(batch_sorted_type, n);
     dp_grow(batch_atom_cell, n);
     dp_grow(batch_cell_counts, total_cells);
     dp_grow(batch_cell_offsets, total_cells + 1);
     dp_grow(batch_cell_cursor, total_cells);
     if (batch_cell_scan_n_ != total_cells) {
       size_t bytes = 0;
       CHECK(cub::DeviceScan::ExclusiveSum(
         nullptr, bytes, batch_cell_counts.data(), batch_cell_offsets.data(), total_cells));
       batch_cell_scan_bytes_ = bytes ? bytes : 1;
       batch_cell_scan_n_ = total_cells;
       dp_grow(batch_cub_scratch, std::max(batch_scan32_bytes_, batch_cell_scan_bytes_));
     }
     CHECK(gpuMemset(batch_invalid.data(), 0, sizeof(int)));
     CHECK(gpuMemset(batch_cell_counts.data(), 0, sizeof(int) * total_cells));
     auto* pos4 = reinterpret_cast<float4*>(batch_pos4.data());
     auto* sorted_pos4 = reinterpret_cast<float4*>(batch_sorted_pos4.data());
     if (is_ortho) {
       dp_thick_count_cells<true><<<frame_grid, BLOCK_SIZE_FORCE>>>(
         n, batch_frame_offsets.data(), device_replica_boxes, batch_thick_grids.data(),
         position.data(), type.data(), nt,
         batch_invalid.data(), batch_pos_ref.data(), pos4, batch_atom_cell.data(), batch_cell_counts.data());
     } else {
       dp_thick_count_cells<false><<<frame_grid, BLOCK_SIZE_FORCE>>>(
         n, batch_frame_offsets.data(), device_replica_boxes, batch_thick_grids.data(),
         position.data(), type.data(), nt,
         batch_invalid.data(), batch_pos_ref.data(), pos4, batch_atom_cell.data(), batch_cell_counts.data());
     }
     GPU_CHECK_KERNEL
     size_t cscan_bytes = batch_cell_scan_bytes_;
     CHECK(cub::DeviceScan::ExclusiveSum(
       batch_cub_scratch.data(), cscan_bytes, batch_cell_counts.data(), batch_cell_offsets.data(), total_cells));
     dp_thick_init_cell_cursor<<<(total_cells + BLOCK_SIZE_FORCE - 1) / BLOCK_SIZE_FORCE, BLOCK_SIZE_FORCE>>>(
       total_cells, batch_cell_offsets.data(), batch_cell_counts.data(), batch_cell_cursor.data());
     GPU_CHECK_KERNEL
     dp_thick_scatter_cells<<<grid, BLOCK_SIZE_FORCE>>>(
       n, batch_atom_cell.data(), pos4, type.data(), batch_cell_cursor.data(),
       sorted_pos4, batch_sorted_id.data(), batch_sorted_type.data());
     GPU_CHECK_KERNEL
     bool has_exclude = false;
     for (int v : batch_excluded_host) if (v) { has_exclude = true; break; }
     const float rc_cand_f = static_cast<float>(rc_cand) + 1e-3f;
     const float rc_cand_sq = rc_cand_f * rc_cand_f;
     auto launch_thick_cand = [&](bool fill) {
       if (fill) {
         if (is_ortho && !has_exclude)
           dp_thick_cand_edges<true, true, false><<<frame_grid, BLOCK_SIZE_FORCE>>>(
             batch_frame_offsets.data(), device_replica_boxes, batch_thick_grids.data(), rc_cand_sq, type.data(), batch_excluded.data(), nt,
             pos4, batch_atom_cell.data(), batch_cell_offsets.data(), sorted_pos4,
             batch_sorted_id.data(), batch_sorted_type.data(), batch_cand_counts.data(),
             batch_cand_offsets.data(), batch_cand_j.data());
         else if (is_ortho)
           dp_thick_cand_edges<true, true, true><<<frame_grid, BLOCK_SIZE_FORCE>>>(
             batch_frame_offsets.data(), device_replica_boxes, batch_thick_grids.data(), rc_cand_sq, type.data(), batch_excluded.data(), nt,
             pos4, batch_atom_cell.data(), batch_cell_offsets.data(), sorted_pos4,
             batch_sorted_id.data(), batch_sorted_type.data(), batch_cand_counts.data(),
             batch_cand_offsets.data(), batch_cand_j.data());
         else if (!has_exclude)
           dp_thick_cand_edges<true, false, false><<<frame_grid, BLOCK_SIZE_FORCE>>>(
             batch_frame_offsets.data(), device_replica_boxes, batch_thick_grids.data(), rc_cand_sq, type.data(), batch_excluded.data(), nt,
             pos4, batch_atom_cell.data(), batch_cell_offsets.data(), sorted_pos4,
             batch_sorted_id.data(), batch_sorted_type.data(), batch_cand_counts.data(),
             batch_cand_offsets.data(), batch_cand_j.data());
         else
           dp_thick_cand_edges<true, false, true><<<frame_grid, BLOCK_SIZE_FORCE>>>(
             batch_frame_offsets.data(), device_replica_boxes, batch_thick_grids.data(), rc_cand_sq, type.data(), batch_excluded.data(), nt,
             pos4, batch_atom_cell.data(), batch_cell_offsets.data(), sorted_pos4,
             batch_sorted_id.data(), batch_sorted_type.data(), batch_cand_counts.data(),
             batch_cand_offsets.data(), batch_cand_j.data());
       } else {
         if (is_ortho && !has_exclude)
           dp_thick_cand_edges<false, true, false><<<frame_grid, BLOCK_SIZE_FORCE>>>(
             batch_frame_offsets.data(), device_replica_boxes, batch_thick_grids.data(), rc_cand_sq, type.data(), batch_excluded.data(), nt,
             pos4, batch_atom_cell.data(), batch_cell_offsets.data(), sorted_pos4,
             batch_sorted_id.data(), batch_sorted_type.data(), batch_cand_counts.data(),
             nullptr, nullptr);
         else if (is_ortho)
           dp_thick_cand_edges<false, true, true><<<frame_grid, BLOCK_SIZE_FORCE>>>(
             batch_frame_offsets.data(), device_replica_boxes, batch_thick_grids.data(), rc_cand_sq, type.data(), batch_excluded.data(), nt,
             pos4, batch_atom_cell.data(), batch_cell_offsets.data(), sorted_pos4,
             batch_sorted_id.data(), batch_sorted_type.data(), batch_cand_counts.data(),
             nullptr, nullptr);
         else if (!has_exclude)
           dp_thick_cand_edges<false, false, false><<<frame_grid, BLOCK_SIZE_FORCE>>>(
             batch_frame_offsets.data(), device_replica_boxes, batch_thick_grids.data(), rc_cand_sq, type.data(), batch_excluded.data(), nt,
             pos4, batch_atom_cell.data(), batch_cell_offsets.data(), sorted_pos4,
             batch_sorted_id.data(), batch_sorted_type.data(), batch_cand_counts.data(),
             nullptr, nullptr);
         else
           dp_thick_cand_edges<false, false, true><<<frame_grid, BLOCK_SIZE_FORCE>>>(
             batch_frame_offsets.data(), device_replica_boxes, batch_thick_grids.data(), rc_cand_sq, type.data(), batch_excluded.data(), nt,
             pos4, batch_atom_cell.data(), batch_cell_offsets.data(), sorted_pos4,
             batch_sorted_id.data(), batch_sorted_type.data(), batch_cand_counts.data(),
             nullptr, nullptr);
       }
     };
     launch_thick_cand(false);
     GPU_CHECK_KERNEL
     size_t scan_bytes = batch_scan32_bytes_;
     CHECK(cub::DeviceScan::ExclusiveSum(
       batch_cub_scratch.data(), scan_bytes, batch_cand_counts.data(), batch_cand_offsets.data(), n));
     dp_finish_cand_count<<<1, 1>>>(
       n, batch_cand_offsets.data(), batch_cand_counts.data(), batch_invalid.data(), batch_cand_total.data());
     GPU_CHECK_KERNEL
     int total_cands = 0;
     CHECK(gpuMemcpy(&total_cands, batch_cand_total.data(), sizeof(int), gpuMemcpyDeviceToHost));
     if (total_cands < 0 || total_cands > INT_MAX / 3 - 2) {
       cand_ok = false;
       batch_cand_valid_ = false;
       batch_cand_cells_ready_ = false;
     } else {
       dp_grow(batch_cand_j, total_cands > 0 ? size_t(total_cands) : 1);
       launch_thick_cand(true);
       GPU_CHECK_KERNEL
       batch_cand_valid_ = true;
       batch_cand_cells_ready_ = true;
       batch_cand_boxes_cache_ = boxes;
       batch_fixed_input = device_replica_boxes;
     }
   } else if (need_rebuild) {
     CHECK(gpuMemset(batch_head.data(), 0xff, sizeof(int) * n));
     CHECK(gpuMemset(batch_invalid.data(), 0, sizeof(int)));
     if (!batch_cand_cells_ready_) {
       dp_prepare_frame_cells<<<(nf + BLOCK_SIZE_FORCE - 1) / BLOCK_SIZE_FORCE, BLOCK_SIZE_FORCE>>>(
         nf, batch_frame_offsets.data(), device_replica_boxes, 1, rc_cand,
         batch_boxes.data(), batch_cand_cells.data(), batch_invalid.data());
       GPU_CHECK_KERNEL
       batch_cand_cells_ready_ = true;
     }
     dp_build_cells<<<frame_grid, BLOCK_SIZE_FORCE>>>(
       n, batch_frame_offsets.data(), batch_boxes.data(), batch_cand_cells.data(),
       position.data(), type.data(), nt, batch_invalid.data(), batch_head.data(), batch_next.data());
     GPU_CHECK_KERNEL
     dp_cand_edges<false><<<frame_grid, BLOCK_SIZE_FORCE>>>(
       n, batch_frame_offsets.data(), batch_boxes.data(), batch_cand_cells.data(), rc_cand,
       type.data(), batch_excluded.data(), nt, position.data(), batch_head.data(), batch_next.data(),
       batch_invalid.data(), batch_pos_ref.data(), batch_cand_counts.data(), nullptr, nullptr, nullptr);
     GPU_CHECK_KERNEL
     size_t scan_bytes = batch_scan32_bytes_;
     CHECK(cub::DeviceScan::ExclusiveSum(
       batch_cub_scratch.data(), scan_bytes, batch_cand_counts.data(), batch_cand_offsets.data(), n));
     dp_finish_cand_count<<<1, 1>>>(
       n, batch_cand_offsets.data(), batch_cand_counts.data(), batch_invalid.data(), batch_cand_total.data());
     GPU_CHECK_KERNEL
     int total_cands = 0;
     CHECK(gpuMemcpy(&total_cands, batch_cand_total.data(), sizeof(int), gpuMemcpyDeviceToHost));
     if (total_cands < 0 || total_cands > INT_MAX / 3 - 2) {
       cand_ok = false;
       batch_cand_valid_ = false;
       batch_cand_cells_ready_ = false;
     } else {
       dp_grow(batch_cand_j, total_cands > 0 ? size_t(total_cands) : 1);
       dp_grow(batch_cand_abc, total_cands > 0 ? size_t(total_cands) : 1);
       dp_cand_edges<true><<<frame_grid, BLOCK_SIZE_FORCE>>>(
         n, batch_frame_offsets.data(), batch_boxes.data(), batch_cand_cells.data(), rc_cand,
         type.data(), batch_excluded.data(), nt, position.data(), batch_head.data(), batch_next.data(),
         batch_invalid.data(), batch_pos_ref.data(), batch_cand_counts.data(), batch_cand_offsets.data(),
         batch_cand_j.data(), batch_cand_abc.data());
       GPU_CHECK_KERNEL
       batch_cand_valid_ = true;
       batch_cand_boxes_cache_ = boxes;
       batch_fixed_input = device_replica_boxes;
     }
   }
   if (cand_ok) {
     if (!already_counted) {
       launch_count_and_rows();
#ifdef USE_HIP
       CHECK(hipMemcpyAsync(batch_rebuild_host_ + 1, batch_need_rebuild.data() + 1, sizeof(int), hipMemcpyDeviceToHost, 0));
       CHECK(hipStreamSynchronize(0));
#else
       CHECK(cudaMemcpyAsync(batch_rebuild_host_ + 1, batch_need_rebuild.data() + 1, sizeof(int), cudaMemcpyDeviceToHost, 0));
       CHECK(cudaStreamSynchronize(0));
#endif
       overflow_ne = batch_rebuild_host_[1];
     }
     if (overflow_ne > 0 || batch_cand_storage_ < 2) {
       const size_t quantum = 1024;
       const size_t cnt = static_cast<size_t>(overflow_ne > 2 ? overflow_ne : 2);
       const size_t extra = cnt / 12; // ~8.3% headroom: tight for DeePMD, stable for GraphReplay
       const size_t desired = ((cnt + extra + quantum - 1) / quantum) * quantum;
       const size_t limit = static_cast<size_t>(std::numeric_limits<int>::max() / 3);
       batch_cand_storage_ = static_cast<int>(desired <= limit ? desired : cnt);
       batch_guards_init_ = false;
       batch_guards_has_src_order_ = false;
     }
     const int storage = batch_cand_storage_;
     if (batch_source.size() < static_cast<size_t>(storage) ||
         batch_edge_vec.size() < static_cast<size_t>(storage) * 3 ||
         (need_source_csr && canonical_source_order_.size() < static_cast<size_t>(storage))) {
       batch_guards_init_ = false;
       batch_guards_has_src_order_ = false;
     }
     dp_grow(batch_source, storage);
     if (need_source_csr) dp_grow(canonical_source_order_, storage);
     dp_grow(batch_edge_vec, size_t(storage) * 3);
     if (need_source_csr && !direct_src_order) {
       CHECK(gpuMemset(batch_src_count.data(), 0, sizeof(int) * n));
     }
     if (is_thick) {
       const auto* pos4 = reinterpret_cast<const float4*>(batch_pos4.data());
       if (is_ortho) {
         if (direct_src_order) {
           dp_filter_thick_fill<true, true, false><<<warp_grid, BLOCK_SIZE_FORCE>>>(
             n, storage, rc2_f, device_replica_boxes, batch_atom_frame.data(), pos4, batch_cand_offsets.data(), batch_cand_j.data(),
             batch_edge_offsets32.data(), batch_source.data(), batch_edge_vec.data(),
             batch_source_cursor.data(), canonical_source_order_.data());
         } else if (need_source_csr) {
           dp_filter_thick_fill<true, false, true><<<warp_grid, BLOCK_SIZE_FORCE>>>(
             n, storage, rc2_f, device_replica_boxes, batch_atom_frame.data(), pos4, batch_cand_offsets.data(), batch_cand_j.data(),
             batch_edge_offsets32.data(), batch_source.data(), batch_edge_vec.data(),
             batch_src_count.data(), nullptr);
         } else {
           dp_filter_thick_fill<true, false, false><<<warp_grid, BLOCK_SIZE_FORCE>>>(
             n, storage, rc2_f, device_replica_boxes, batch_atom_frame.data(), pos4, batch_cand_offsets.data(), batch_cand_j.data(),
             batch_edge_offsets32.data(), batch_source.data(), batch_edge_vec.data(),
             nullptr, nullptr);
         }
       } else {
         if (direct_src_order) {
           dp_filter_thick_fill<false, true, false><<<warp_grid, BLOCK_SIZE_FORCE>>>(
             n, storage, rc2_f, device_replica_boxes, batch_atom_frame.data(), pos4, batch_cand_offsets.data(), batch_cand_j.data(),
             batch_edge_offsets32.data(), batch_source.data(), batch_edge_vec.data(),
             batch_source_cursor.data(), canonical_source_order_.data());
         } else if (need_source_csr) {
           dp_filter_thick_fill<false, false, true><<<warp_grid, BLOCK_SIZE_FORCE>>>(
             n, storage, rc2_f, device_replica_boxes, batch_atom_frame.data(), pos4, batch_cand_offsets.data(), batch_cand_j.data(),
             batch_edge_offsets32.data(), batch_source.data(), batch_edge_vec.data(),
             batch_src_count.data(), nullptr);
         } else {
           dp_filter_thick_fill<false, false, false><<<warp_grid, BLOCK_SIZE_FORCE>>>(
             n, storage, rc2_f, device_replica_boxes, batch_atom_frame.data(), pos4, batch_cand_offsets.data(), batch_cand_j.data(),
             batch_edge_offsets32.data(), batch_source.data(), batch_edge_vec.data(),
             nullptr, nullptr);
         }
       }
     } else if (is_ortho) {
       if (direct_src_order) {
         dp_filter_cand_fill<true, true, false><<<subwarp_grid, BLOCK_SIZE_FORCE>>>(
           n, storage, rc2, device_replica_boxes, batch_atom_frame.data(), position.data(), batch_cand_offsets.data(),
           batch_cand_j.data(), batch_cand_abc.data(), batch_edge_offsets32.data(),
           batch_source.data(), batch_edge_vec.data(), batch_source_cursor.data(),
           canonical_source_order_.data());
       } else if (need_source_csr) {
         dp_filter_cand_fill<true, false, true><<<subwarp_grid, BLOCK_SIZE_FORCE>>>(
           n, storage, rc2, device_replica_boxes, batch_atom_frame.data(), position.data(), batch_cand_offsets.data(),
           batch_cand_j.data(), batch_cand_abc.data(), batch_edge_offsets32.data(),
           batch_source.data(), batch_edge_vec.data(), batch_src_count.data(), nullptr);
       } else {
         dp_filter_cand_fill<true, false, false><<<subwarp_grid, BLOCK_SIZE_FORCE>>>(
           n, storage, rc2, device_replica_boxes, batch_atom_frame.data(), position.data(), batch_cand_offsets.data(),
           batch_cand_j.data(), batch_cand_abc.data(), batch_edge_offsets32.data(),
           batch_source.data(), batch_edge_vec.data(), nullptr, nullptr);
       }
     } else {
       if (direct_src_order) {
         dp_filter_cand_fill<false, true, false><<<subwarp_grid, BLOCK_SIZE_FORCE>>>(
           n, storage, rc2, device_replica_boxes, batch_atom_frame.data(), position.data(), batch_cand_offsets.data(),
           batch_cand_j.data(), batch_cand_abc.data(), batch_edge_offsets32.data(),
           batch_source.data(), batch_edge_vec.data(), batch_source_cursor.data(),
           canonical_source_order_.data());
       } else if (need_source_csr) {
         dp_filter_cand_fill<false, false, true><<<subwarp_grid, BLOCK_SIZE_FORCE>>>(
           n, storage, rc2, device_replica_boxes, batch_atom_frame.data(), position.data(), batch_cand_offsets.data(),
           batch_cand_j.data(), batch_cand_abc.data(), batch_edge_offsets32.data(),
           batch_source.data(), batch_edge_vec.data(), batch_src_count.data(), nullptr);
       } else {
         dp_filter_cand_fill<false, false, false><<<subwarp_grid, BLOCK_SIZE_FORCE>>>(
           n, storage, rc2, device_replica_boxes, batch_atom_frame.data(), position.data(), batch_cand_offsets.data(),
           batch_cand_j.data(), batch_cand_abc.data(), batch_edge_offsets32.data(),
           batch_source.data(), batch_edge_vec.data(), nullptr, nullptr);
       }
     }
     GPU_CHECK_KERNEL
     if (need_source_csr && !direct_src_order) {
       size_t scan_bytes = batch_scan32_bytes_;
       CHECK(cub::DeviceScan::ExclusiveSum(
         batch_cub_scratch.data(), scan_bytes, batch_src_count.data(), batch_source_cursor.data(), n));
       dp_prepare_source_rows_device<<<grid, BLOCK_SIZE_FORCE>>>(
         n, batch_edge_total.data(), batch_source_cursor.data(),
         batch_source_rows.data(), batch_src_count.data());
       GPU_CHECK_KERNEL
       const int order_grid = std::min((storage + BLOCK_SIZE_FORCE - 1) / BLOCK_SIZE_FORCE, 1024);
       dp_build_source_order_device<<<order_grid, BLOCK_SIZE_FORCE>>>(
         batch_edge_total.data(), batch_source.data(), batch_src_count.data(), canonical_source_order_.data());
       GPU_CHECK_KERNEL
     }
     const bool full_guard_reset = !batch_guards_init_ || (need_source_csr && !batch_guards_has_src_order_);
     const int guard_grid = full_guard_reset
       ? std::min((storage + BLOCK_SIZE_FORCE - 1) / BLOCK_SIZE_FORCE, 256)
       : 32;
     dp_fill_canonical_guards_device<<<guard_grid, BLOCK_SIZE_FORCE>>>(
       batch_edge_total.data(), batch_prev_ne.data(), storage, full_guard_reset,
       batch_source.data(), batch_edge_vec.data(),
       need_source_csr ? canonical_source_order_.data() : nullptr,
       batch_need_rebuild.data());
     GPU_CHECK_KERNEL
     batch_guards_init_ = true;
     if (need_source_csr) batch_guards_has_src_order_ = true;
     const std::int64_t* src_rows_ptr =
       need_source_csr ? (direct_src_order ? batch_dest_rows.data() : batch_source_rows.data()) : nullptr;
     begin_canonical_graph();
     deep_pot.compute_canonical_graph_gpu_batch_v2(
       batch_energy.data(), batch_force_rm.data(),
       want_frame_virial ? frame_virial_.data() : nullptr,
       need_atomic_virial ? batch_virial_rm.data() : nullptr, batch_model_type.data(),
       batch_source.data(), DP_CANONICAL_INDEX32, batch_edge_vec.data(), batch_dest_rows.data(),
       src_rows_ptr, need_source_csr ? canonical_source_order_.data() : nullptr,
       batch_node_counts.data(), batch_node_counts.data(), nf, n, storage,
       reinterpret_cast<void*>(canonical_stream_));
     end_canonical_graph();
     if (want_frame_virial) {
       if (virial_unit_cvt_factor != 1.0) {
         dp_scale_frame_virial<<<(nf * 9 - 1) / 128 + 1, 128>>>(
           frame_virial_.data(), nf * 9, virial_unit_cvt_factor);
         GPU_CHECK_KERNEL
       }
       frame_virial_frames_ = nf;
     }
     dp_scatter_outputs<<<grid, BLOCK_SIZE_FORCE>>>(
       n, batch_energy.data(), batch_force_rm.data(),
       need_atomic_virial ? batch_virial_rm.data() : nullptr,
       ener_unit_cvt_factor, force_unit_cvt_factor, virial_unit_cvt_factor,
       potential.data(), force.data(), virial.data());
     GPU_CHECK_KERNEL
     return true;
   }
 }

 if (device_replica_boxes) {
   batch_boxes_host_cache.clear();
 } else {
   bool changed = batch_boxes_host_cache.size() != boxes.size();
   for (int b=0; !changed && b<nf; ++b) {
     const Box& a=boxes[b]; const Box& old=batch_boxes_host_cache[b];
     changed = a.pbc_x!=old.pbc_x || a.pbc_y!=old.pbc_y || a.pbc_z!=old.pbc_z ||
       std::memcmp(a.cpu_h,old.cpu_h,sizeof(a.cpu_h)) != 0;
   }
   if (changed) {
     batch_boxes.copy_from_host(boxes.data(),nf);
     batch_boxes_host_cache=boxes;
   }
 }
 const dim3 frame_grid((max_frame_atoms+BLOCK_SIZE_FORCE-1)/BLOCK_SIZE_FORCE,nf);
 dp_grow(batch_energy,n); dp_grow(batch_force_rm,size_t(n)*3);
 if (need_atomic_virial) dp_grow(batch_virial_rm,size_t(n)*9);
 CHECK(gpuMemset(batch_head.data(),0xff,sizeof(int)*n));
 CHECK(gpuMemset(batch_invalid.data(),0,sizeof(int)));
 bool reuse_geometry = fixed_geometry && device_replica_boxes && beads_per_replica == 1 &&
   !offsets_changed && batch_fixed_input == device_replica_boxes;
 batch_fixed_input = nullptr;
 if (!reuse_geometry) {
   dp_prepare_frame_cells<<<(nf+BLOCK_SIZE_FORCE-1)/BLOCK_SIZE_FORCE,BLOCK_SIZE_FORCE>>>(
     nf,batch_frame_offsets.data(),device_replica_boxes ? device_replica_boxes : batch_boxes.data(),
     device_replica_boxes ? beads_per_replica : 1,rc,batch_boxes.data(),batch_cells.data(),batch_invalid.data());
   GPU_CHECK_KERNEL
 }
 dp_build_cells<<<frame_grid,BLOCK_SIZE_FORCE>>>(n,batch_frame_offsets.data(),batch_boxes.data(),batch_cells.data(),
   position.data(),type.data(),nt,batch_invalid.data(),batch_head.data(),batch_next.data());
 GPU_CHECK_KERNEL
 dp_frame_edges<false><<<frame_grid,BLOCK_SIZE_FORCE>>>(n,batch_frame_offsets.data(),batch_boxes.data(),batch_cells.data(),rc,
   type.data(),batch_excluded.data(),nt,position.data(),batch_head.data(),batch_next.data(),batch_invalid.data(),
   batch_counts.data(),nullptr,nullptr,nullptr,nullptr);
 GPU_CHECK_KERNEL
 dp_grow(batch_edge_total,1);
 size_t scan64_bytes=0, scan32_bytes=0;
 CHECK(cub::DeviceScan::ExclusiveSum(nullptr,scan64_bytes,batch_counts.data(),batch_edge_offsets.data(),n));
 if (need_source_csr)
   CHECK(cub::DeviceScan::ExclusiveSum(nullptr,scan32_bytes,batch_src_count.data(),batch_source_cursor.data(),n));
 size_t scratch_bytes=scan64_bytes>scan32_bytes ? scan64_bytes : scan32_bytes;
 dp_grow(batch_cub_scratch,scratch_bytes ? scratch_bytes : 1);
 CHECK(cub::DeviceScan::ExclusiveSum(batch_cub_scratch.data(),scan64_bytes,batch_counts.data(),batch_edge_offsets.data(),n));
 dp_finish_edge_count<<<1,1>>>(n,batch_edge_offsets.data(),batch_counts.data(),batch_invalid.data(),batch_edge_total.data());
 GPU_CHECK_KERNEL
 int64_t ne = 0;
 batch_edge_total.copy_to_host(&ne, 1);
 if (ne < 0 || ne > INT_MAX - 2) {
   return false;
 }
 if (fixed_geometry && device_replica_boxes && beads_per_replica == 1) {
   batch_fixed_input = device_replica_boxes;
 }
 const int storage=choose_canonical_edge_storage(static_cast<int>(ne)), grid=(n+BLOCK_SIZE_FORCE-1)/BLOCK_SIZE_FORCE;
 dp_grow(batch_source,storage); if (need_source_csr) dp_grow(canonical_source_order_,storage);
 dp_grow(batch_edge_vec,size_t(storage)*3);
 if (need_source_csr) CHECK(gpuMemset(batch_src_count.data(),0,sizeof(int)*n));
 dp_frame_rows<<<grid,BLOCK_SIZE_FORCE>>>(n,ne,type.data(),batch_edge_offsets.data(),batch_model_type.data(),batch_dest_rows.data(),need_source_csr ? batch_source_rows.data() : nullptr);
 GPU_CHECK_KERNEL
 dp_frame_edges<true><<<frame_grid,BLOCK_SIZE_FORCE>>>(n,batch_frame_offsets.data(),batch_boxes.data(),batch_cells.data(),rc,
   type.data(),batch_excluded.data(),nt,position.data(),batch_head.data(),batch_next.data(),batch_invalid.data(),
   batch_counts.data(),batch_edge_offsets.data(),batch_source.data(),batch_edge_vec.data(),need_source_csr ? batch_src_count.data() : nullptr);
 GPU_CHECK_KERNEL
 if (need_source_csr) {
   CHECK(cub::DeviceScan::ExclusiveSum(batch_cub_scratch.data(),scan32_bytes,batch_src_count.data(),batch_source_cursor.data(),n));
   dp_prepare_canonical_source_rows<<<grid,BLOCK_SIZE_FORCE>>>(n, int(ne), 0, 0,
     batch_source_cursor.data(), batch_source_rows.data(), batch_src_count.data());
   GPU_CHECK_KERNEL
 }
 if (need_source_csr && ne) {
   const int edge_grid = int((ne + BLOCK_SIZE_FORCE - 1) / BLOCK_SIZE_FORCE);
   dp_build_canonical_source_order<<<edge_grid,BLOCK_SIZE_FORCE>>>(
     int(ne), 0, batch_source.data(), batch_src_count.data(), canonical_source_order_.data());
   GPU_CHECK_KERNEL
 }
 if (storage > ne) {
   dp_fill_canonical_guards<<<(storage-int(ne)-1)/BLOCK_SIZE_FORCE+1, BLOCK_SIZE_FORCE>>>(
     int(ne), storage, batch_source.data(), batch_edge_vec.data(), need_source_csr ? canonical_source_order_.data() : nullptr);
   GPU_CHECK_KERNEL
 }
 begin_canonical_graph();
 deep_pot.compute_canonical_graph_gpu_batch_v2(batch_energy.data(), batch_force_rm.data(), nullptr,
   need_atomic_virial ? batch_virial_rm.data() : nullptr, batch_model_type.data(), batch_source.data(), DP_CANONICAL_INDEX32,
   batch_edge_vec.data(), batch_dest_rows.data(), need_source_csr ? batch_source_rows.data() : nullptr,
   need_source_csr ? canonical_source_order_.data() : nullptr,
   batch_node_counts.data(), batch_node_counts.data(), nf, n, storage, reinterpret_cast<void*>(canonical_stream_));
 end_canonical_graph();
 dp_scatter_outputs<<<grid,BLOCK_SIZE_FORCE>>>(n,batch_energy.data(),batch_force_rm.data(),need_atomic_virial ? batch_virial_rm.data() : nullptr,
   ener_unit_cvt_factor,force_unit_cvt_factor,virial_unit_cvt_factor,potential.data(),force.data(),virial.data());
 GPU_CHECK_KERNEL
 return true;
}
