// Compact canonical graphs for independent frames, including all periodic images.
namespace {
template<class T>
auto dp_batch_call(T& p, double* e, double* f, double* v, const int64_t* t,
 const uint32_t* s, const float* d, const int64_t* dr, const int64_t* sr,
 const uint32_t* so, const int64_t* nn, const int64_t* nl, int nf, int n, int64_t ne, int)
 -> decltype(p.compute_canonical_graph_gpu_batch(e,f,v,t,s,d,dr,sr,so,nn,nl,nf,n,ne), bool())
{ p.compute_canonical_graph_gpu_batch(e,f,v,t,s,d,dr,sr,so,nn,nl,nf,n,ne); return true; }
template<class T>
bool dp_batch_call(T&, double*, double*, double*, const int64_t*, const uint32_t*,
 const float*, const int64_t*, const int64_t*, const uint32_t*, const int64_t*,
 const int64_t*, int, int, int64_t, long) { return false; }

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
  for (int d = 0; d < 3 && valid; ++d) {
    const double a = h[9+3*d], c = h[10+3*d], e = h[11+3*d];
    const double reach = rc * sqrt(a*a+c*c+e*e);
    if (!isfinite(reach) || reach <= 0 || reach > double(INT_MAX)/4) { valid = false; break; }
    const double raw = nextafter(1.0/reach, 0.0);
    bins[d] = raw >= count ? count : (raw < 1 ? 1 : int(raw));
  }
  if (!valid) {
    cells[b] = {0, 0, 0, offsets[b]};
    atomicExch(invalid, 1);
    return;
  }
  while (double(bins[0])*bins[1]*bins[2] > count && count > 0) {
    int d = bins[1] > bins[0] ? 1 : 0;
    if (bins[2] > bins[d]) d = 2;
    bins[d] = (bins[d] + 1) / 2;
  }
  cells[b] = {bins[0], bins[1], bins[2], offsets[b]};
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
  double reach[3];
  for(int k=0;k<3;++k) {
    double a=h[9+3*k],b=h[10+3*k],c=h[11+3*k];
    reach[k]=rc*sqrt(a*a+b*b+c*c)+1e-12;
  }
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
              vec[3 * edge] = float(dx);
              vec[3 * edge + 1] = float(dy);
              vec[3 * edge + 2] = float(dz);
              atomicAdd(source_count + j, 1);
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
 if(i==n-1) { rows[n]=ne; source_rows[n]=ne; }
}
__global__ void dp_edge_sequence(int ne, int* sequence) {
 const int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
 if(i<ne) sequence[i]=int(i);
}
__global__ void dp_finish_edge_count(int n, const int64_t* offsets, const int64_t* counts,
 const int* invalid, int64_t* result) {
 if (threadIdx.x == 0) result[0] = *invalid ? -1 : offsets[n-1]+counts[n-1];
}
}
bool DP::compute_frame_batch(
 const std::vector<Box>& boxes, const std::vector<int>& offsets,
 const GPU_Vector<int>& type, const GPU_Vector<double>& position,
 GPU_Vector<double>& potential, GPU_Vector<double>& force, GPU_Vector<double>& virial,
 const Box* device_replica_boxes, int beads_per_replica)
{
 const int n=static_cast<int>(type.size()), nf=static_cast<int>(boxes.size());
 const int nt=deep_pot.numb_types();
 if (batch_excluded_host.empty() && !dp_read_metadata(batch_model_path.c_str(), nt, batch_excluded_host))
   PRINT_INPUT_ERROR("Cannot validate atomic virial and pair exclusions from the DeePMD PT2 metadata.");
 if (!deep_pot.uses_canonical_graph_inference() || deep_pot.dim_fparam() != 0 ||
     deep_pot.dim_aparam() != 0 || deep_pot.numb_types_spin() != 0 || deep_pot.dim_chg_spin() != 0)
   PRINT_INPUT_ERROR("dp_batch on requires a compact canonical graph without extra frame, atom or spin inputs.");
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
 }
 if(batch_excluded.size()==0) {
   batch_excluded.resize(size_t(nt)*nt);
   batch_excluded.copy_from_host(batch_excluded_host.data());
 }
 dp_grow(batch_src_count,n);
 dp_grow(batch_counts,n); dp_grow(batch_edge_offsets,n); dp_grow(batch_model_type,n);
 dp_grow(batch_dest_rows,n+1); dp_grow(batch_source_rows,n+1);
 dp_grow(batch_node_counts,nf); dp_grow(batch_local_counts,nf);
 dp_grow(batch_head,n); dp_grow(batch_next,n); dp_grow(batch_invalid,1);
 dp_grow(batch_frame_offsets,nf+1); dp_grow(batch_boxes,nf); dp_grow(batch_cells,nf);
 if (offsets_changed) {
   batch_frame_offsets.copy_from_host(offsets.data(),nf+1);
   batch_node_counts.copy_from_host(frame_counts.data(),nf);
   batch_local_counts.copy_from_host(frame_counts.data(),nf);
   batch_offsets_host = offsets;
   batch_max_frame_atoms = max_frame_atoms;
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
 dp_grow(batch_energy,n); dp_grow(batch_force_rm,size_t(n)*3); dp_grow(batch_virial_rm,size_t(n)*9);
 CHECK(gpuMemset(batch_head.data(),0xff,sizeof(int)*n));
 CHECK(gpuMemset(batch_invalid.data(),0,sizeof(int)));
 dp_prepare_frame_cells<<<(nf+BLOCK_SIZE_FORCE-1)/BLOCK_SIZE_FORCE,BLOCK_SIZE_FORCE>>>(
   nf,batch_frame_offsets.data(),device_replica_boxes ? device_replica_boxes : batch_boxes.data(),
   device_replica_boxes ? beads_per_replica : 1,rc,batch_boxes.data(),batch_cells.data(),batch_invalid.data());
 GPU_CHECK_KERNEL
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
 CHECK(cub::DeviceScan::ExclusiveSum(nullptr,scan32_bytes,batch_src_count.data(),batch_source_rows.data(),n));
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
 const int storage=ne<2 ? 2 : int(ne), grid=(n+BLOCK_SIZE_FORCE-1)/BLOCK_SIZE_FORCE;
 dp_grow(batch_source,storage); dp_grow(batch_source_order,storage); dp_grow(batch_edge_vec,size_t(storage)*3);
 CHECK(gpuMemset(batch_src_count.data(),0,sizeof(int)*n));
 dp_frame_rows<<<grid,BLOCK_SIZE_FORCE>>>(n,ne,type.data(),batch_edge_offsets.data(),batch_model_type.data(),batch_dest_rows.data(),batch_source_rows.data());
 GPU_CHECK_KERNEL
 dp_frame_edges<true><<<frame_grid,BLOCK_SIZE_FORCE>>>(n,batch_frame_offsets.data(),batch_boxes.data(),batch_cells.data(),rc,
   type.data(),batch_excluded.data(),nt,position.data(),batch_head.data(),batch_next.data(),batch_invalid.data(),
   batch_counts.data(),batch_edge_offsets.data(),batch_source.data(),batch_edge_vec.data(),batch_src_count.data());
 GPU_CHECK_KERNEL
 CHECK(cub::DeviceScan::ExclusiveSum(batch_cub_scratch.data(),scan32_bytes,batch_src_count.data(),batch_source_rows.data(),n));
 if (ne) {
   const int edge_grid = int((ne + BLOCK_SIZE_FORCE - 1) / BLOCK_SIZE_FORCE);
   dp_grow(batch_sorted_source,storage); dp_grow(batch_edge_sequence,storage);
   dp_edge_sequence<<<edge_grid, BLOCK_SIZE_FORCE>>>(int(ne),batch_edge_sequence.data());
   GPU_CHECK_KERNEL
   size_t sort_bytes=0;
   CHECK(cub::DeviceRadixSort::SortPairs(nullptr,sort_bytes,batch_source.data(),batch_sorted_source.data(),
     batch_edge_sequence.data(),batch_source_order.data(),int(ne)));
   dp_grow(batch_cub_scratch,sort_bytes ? sort_bytes : 1);
   CHECK(cub::DeviceRadixSort::SortPairs(batch_cub_scratch.data(),sort_bytes,batch_source.data(),batch_sorted_source.data(),
     batch_edge_sequence.data(),batch_source_order.data(),int(ne)));
 }
 if (storage > ne) {
   dp_fill_canonical_guards<<<1, BLOCK_SIZE_FORCE>>>(
     int(ne), storage, batch_source.data(), batch_edge_vec.data(), batch_source_order.data());
   GPU_CHECK_KERNEL
 }
 if(!dp_batch_call(deep_pot,batch_energy.data(),batch_force_rm.data(),batch_virial_rm.data(),batch_model_type.data(),
   reinterpret_cast<uint32_t*>(batch_source.data()),batch_edge_vec.data(),batch_dest_rows.data(),batch_source_rows.data(),
   reinterpret_cast<uint32_t*>(batch_source_order.data()),batch_node_counts.data(),batch_local_counts.data(),nf,n,storage,0)) return false;
 dp_scatter_outputs<<<grid,BLOCK_SIZE_FORCE>>>(n,batch_energy.data(),batch_force_rm.data(),batch_virial_rm.data(),
   ener_unit_cvt_factor,force_unit_cvt_factor,virial_unit_cvt_factor,potential.data(),force.data(),virial.data());
 GPU_CHECK_KERNEL
 return true;
}
