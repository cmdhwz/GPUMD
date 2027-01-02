// Included by pppm.cu after the single-device kernels.
#pragma once

// A particle is interpolated by one owner. Only sources whose five-point
// assignment stencil straddles a slab boundary also travel to a neighbor.
static __global__ void pppm_select_slab(
  InterfacePPPM::Para p, Box box, int N, const double* pos, int* indices, int* counts)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  const float z = (box.cpu_h[15] * pos[i] + box.cpu_h[16] * pos[N+i] +
                   box.cpu_h[17] * pos[2*N+i]) * p.K[2];
  const int layer = get_index_within_mesh(p.K[2], int(z + 0.5f) - p.z_begin);
  if (layer < p.z_count) indices[atomicAdd(counts, 1)] = i;
  else if (layer < p.z_count + 2 || layer >= p.K[2] - 2)
    indices[N - 1 - atomicAdd(counts + 1, 1)] = i;
}

static __global__ void pppm_pack_slab(
  int N, int owned, int count, const int* indices, const double* x, const float* q,
  double* pos, float* charge)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const int j = indices[i < owned ? i : N - 1 - (i - owned)];
  if (pos) for (int d = 0; d < 3; ++d) pos[d*count+i] = x[d*N+j];
  charge[i] = q[j];
}

static __global__ void pppm_scatter_field(
  int N, int owned, const int* indices, const float* D, const double* values,
  float* global_D, double* force, double* virial, double* energy, bool atomic_virial, bool local_energy)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= owned) return;
  const int j = indices[i];
  global_D[j] = D[i];
  for (int d = 0; d < 3; ++d) force[d*N+j] += values[d*owned+i];
  if (atomic_virial) {
    for (int d = 0; d < 9; ++d) virial[d*N+j] += values[((d < 6 ? d : d-3)+3)*owned+i];
    energy[j] += values[9*owned+i];
  } else if (local_energy) {
    energy[j] += values[3*owned+i];
  }
}

static __global__ void pppm_add_average(int N, const double* average, double* v)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  for (int d = 0; d < 9; ++d) v[d*N+i] += average[d];
}

struct InterfacePPPM::Distributed {
  struct Rank {
    int device, owned = 0, count = 0;
    size_t stride;
    Para p;
    GPU_Vector<float> kx, ky, kz, G, q, masked, D;
    GPU_Vector<double> pos, output, average;
    GPU_Vector<gpufftComplex> fields;
    gpufftComplex* field(int d) { return fields.data() + d * stride; }
  };
  PPPMFFT fft;
  std::vector<std::shared_ptr<Rank>> ranks;
  std::vector<gpufftComplex*> buffers;
  GPU_Vector<int> indices, counts;
  GPU_Vector<double> staging, averages;
  GPU_Vector<float> charges;
  std::vector<int> sizes;
  const float* unmasked = nullptr;
  bool per_atom;
  bool compact_k;

  Distributed(const std::vector<int>& ids, const Para& global, bool atomic_virial)
    : fft(ids, global.K[0], global.K[1], global.K[2]), buffers(ids.size()),
      counts(2*ids.size()), sizes(2*ids.size()), per_atom(atomic_virial),
      compact_k(pppm_axis_aligned(global))
  {
    const int components = per_atom ? 10 : (compact_k ? 2 : 4);
    for (int r = 0; r < int(ids.size()); ++r) {
      if (fft.nz(r) < 2) PRINT_INPUT_ERROR("PPPM needs at least two z layers per GPU.");
      CHECK(cudaSetDevice(ids[r]));
      ranks.emplace_back(new Rank, [](Rank* w) {
        CHECK(cudaSetDevice(w->device));
        delete w;
        CHECK(cudaSetDevice(0));
      });
      auto& w = *ranks.back();
      w.device = ids[r];
      const size_t modes = fft.nxy(r) * global.K[2];
      w.stride = std::max(fft.capacity(r), (size_t(fft.nz(r)) + 4) * global.K0K1);
      cudaDeviceProp properties;
      CHECK(cudaGetDeviceProperties(&properties, w.device));
      if ((modes-1)/64+1 > size_t(properties.maxGridSize[0]) ||
          w.stride > SIZE_MAX / sizeof(gpufftComplex) / components)
        PRINT_INPUT_ERROR("Distributed PPPM slab exceeds device or allocation limit.");
      w.kx.resize(compact_k ? fft.nxy(r) : modes);
      w.ky.resize(compact_k ? fft.nxy(r) : modes);
      w.kz.resize(compact_k ? size_t(global.K[2]) : modes);
      w.G.resize(modes);
      w.fields.resize(components * w.stride);
      if (!per_atom) w.average.resize(10);
      printf("PPPM rank %d GPU %d: z [%d,%d), xy [%zu,%zu), %zu local Fourier modes.\n",
        r, w.device, fft.z0(r), fft.z0(r)+fft.nz(r), fft.xy0(r), fft.xy0(r)+fft.nxy(r), modes);
    }
    CHECK(cudaSetDevice(0));
    if (!per_atom) averages.resize(10);
  }

  template<typename T> static void reserve(GPU_Vector<T>& v, size_t n)
  {
    if (v.size() < n) v.resize(n + n / 16);
  }

  static void copy(void* dst, int to, const void* src, int from, size_t bytes)
  {
    if (to == from) {
      CHECK(cudaSetDevice(to));
      CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice));
    } else CHECK(cudaMemcpyPeer(dst, to, src, from, bytes));
  }

  void solve(const Para& global, const Box& box, int N, const double* x, const float* q,
    const float* probe, bool changed, bool skip, bool same_frame,
    float* D, double* force, double* virial, double* pe)
  {
    const bool atomic_virial = per_atom && !skip;
    const bool average = !per_atom && !skip;
    const bool packed = compact_k && !atomic_virial;
    const int components = atomic_virial ? 10 : (packed ? 2 : 4);
    const int outputs = atomic_virial ? 10 : (average ? 4 : 3);
    const int nr = int(ranks.size());
    const size_t xy = global.K0K1;
    const bool reuse = same_frame && probe && probe == unmasked && !changed;
    if (!reuse) {
      reserve(indices, size_t(N)*nr);
      counts.fill(0);
      for (int r = 0; r < nr; ++r) {
        auto& p = ranks[r]->p;
        p = global;
        p.z_begin = fft.z0(r);
        p.z_count = fft.nz(r);
        p.xy_begin = fft.xy0(r);
        p.K0K1 = fft.nxy(r);
        p.K0K1K2 = p.K0K1 * global.K[2];
        pppm_select_slab<<<(N+127)/128,128>>>(p, box, N, x, indices.data()+size_t(r)*N, counts.data()+2*r);
        GPU_CHECK_KERNEL
      }
      counts.copy_to_host(sizes.data());
      unmasked = probe ? nullptr : q;
    }
    // The unweighted coordinates and charges are invariant across all SHC probes.
    for (int r = 0; r < nr; ++r) {
      auto& w = *ranks[r];
      const int own = w.owned = sizes[2*r];
      const int n = w.count = own + sizes[2*r+1];
      if (!n) continue;
      CHECK(cudaSetDevice(w.device));
      reserve(w.pos, 3ull*n);
      reserve(w.q, n);
      if (probe) reserve(w.masked, n);
      reserve(w.D, own);
      reserve(w.output, size_t(outputs)*own);
      CHECK(cudaSetDevice(0));
      if (r != 0) {
        reserve(staging, std::max(3ull*size_t(n), 1ull*outputs*own));
        reserve(charges, n);
      }
      const int* map = indices.data()+size_t(r)*N;
      if (!reuse) {
        pppm_pack_slab<<<(n+127)/128,128>>>(N,own,n,map,x,probe ? probe : q,
          r == 0 ? w.pos.data() : staging.data(), r == 0 ? w.q.data() : charges.data());
        GPU_CHECK_KERNEL
        if (r != 0) {
          copy(w.pos.data(),w.device,staging.data(),0,3ull*n*sizeof(double));
          copy(w.q.data(),w.device,charges.data(),0,n*sizeof(float));
        }
      }
      if (probe) {
        pppm_pack_slab<<<(n+127)/128,128>>>(N,own,n,map,x,q,nullptr,
          r == 0 ? w.masked.data() : charges.data());
        GPU_CHECK_KERNEL
        if (r != 0) copy(w.masked.data(),w.device,charges.data(),0,n*sizeof(float));
      }
    }
    for (int r = 0; r < nr; ++r) {
      auto& w = *ranks[r];
      CHECK(cudaSetDevice(w.device));
      if (changed) {
        find_k_and_G_opt<<<(w.p.K0K1K2+63)/64,64>>>(w.p,w.kx.data(),w.ky.data(),w.kz.data(),w.G.data());
        GPU_CHECK_KERNEL
      }
      buffers[r] = w.field(0);
      CHECK(cudaMemset(buffers[r],0,xy*w.p.z_count*sizeof(gpufftComplex)));
      const int n = w.count;
      if (n) {
        const double* pos = w.pos.data();
        find_mesh<<<(n+63)/64,64>>>(0,n,w.p,box,probe ? w.masked.data() : w.q.data(),
          pos,pos+n,pos+2*n,buffers[r]);
        GPU_CHECK_KERNEL
      }
    }
    fft.forward(buffers);
    for (auto& ptr : ranks) {
      auto& w = *ptr;
      CHECK(cudaSetDevice(w.device));
      const size_t blocks = (w.p.K0K1K2+63)/64;
      if (atomic_virial) {
        find_mesh_virial<<<blocks,64>>>(w.p,w.kx.data(),w.ky.data(),w.kz.data(),w.G.data(),
          w.field(0),w.field(4),w.field(5),w.field(6),w.field(7),w.field(8),w.field(9));
        GPU_CHECK_KERNEL
      } else if (average) {
        w.average.fill(0.0);
        find_potential_and_virial<<<1,1024>>>(1,w.p,w.field(0),w.kx.data(),w.ky.data(),
          w.kz.data(),w.G.data(),w.average.data(),w.average.data()+9,false);
        GPU_CHECK_KERNEL
      }
      ik_times_mesh_times_G<<<blocks,64>>>(w.p,w.kx.data(),w.ky.data(),w.kz.data(),w.G.data(),
        w.field(0),w.field(1),packed ? nullptr : w.field(2),packed ? nullptr : w.field(3),packed);
      GPU_CHECK_KERNEL
    }
    for (int d = 0; d < components; ++d) {
      for (int r = 0; r < nr; ++r) buffers[r] = ranks[r]->field(d);
      fft.inverse(buffers);
    }
    // A two-layer boundary exchange preserves the original 5x5x5 interpolation order.
    for (int r = 0; r < nr; ++r) {
      auto& w = *ranks[r];
      auto& left = *ranks[(r+nr-1)%nr];
      auto& right = *ranks[(r+1)%nr];
      auto* end = w.field(0) + xy*w.p.z_count;
      const size_t width = 2*xy*sizeof(gpufftComplex);
      fft.copy_2d_async(end, r, w.stride*sizeof(gpufftComplex), right.field(0),
        (r+1)%nr, right.stride*sizeof(gpufftComplex), width, components);
      fft.copy_2d_async(end+2*xy, r, w.stride*sizeof(gpufftComplex),
        left.field(0)+xy*(left.p.z_count-2), (r+nr-1)%nr,
        left.stride*sizeof(gpufftComplex), width, components);
    }
    fft.synchronize();
    for (auto& ptr : ranks) {
      auto& w = *ptr;
      const int n = w.owned;
      if (!n) continue;
      CHECK(cudaSetDevice(w.device));
      const double* pos = w.pos.data();
      double* f = w.output.data();
      CHECK(cudaMemset(f,0,size_t(outputs)*n*sizeof(double)));
      if (atomic_virial) {
        find_force_virial_potential_from_field<<<(n+63)/64,64>>>(n,0,n,w.p,box,w.q.data(),
          pos,pos+w.count,pos+2*w.count,w.field(0),w.field(1),w.field(2),w.field(3),
          w.field(4),w.field(5),w.field(6),w.field(7),w.field(8),w.field(9),
          w.D.data(),f,f+n,f+2*n,f+3*n,f+9*n,true);
      } else {
        find_force_from_field<<<(n+63)/64,64>>>(0,n,w.p,box,w.q.data(),pos,pos+w.count,pos+2*w.count,
          w.field(0),w.field(1),packed ? nullptr : w.field(2),packed ? nullptr : w.field(3),
          w.D.data(),f,f+n,f+2*n,average ? f+3*n : nullptr);
      }
      GPU_CHECK_KERNEL
    }
    double total[10] = {};
    for (int r = 0; r < nr; ++r) {
      auto& w = *ranks[r];
      if (average) {
        CHECK(cudaSetDevice(w.device));
        double part[10];
        w.average.copy_to_host(part);
        for (int i = 0; i < 10; ++i) total[i] += part[i];
      }
      CHECK(cudaSetDevice(0));
      const int n = w.owned;
      if (!n) continue;
      if (r != 0) {
        copy(staging.data(),0,w.output.data(),w.device,size_t(outputs)*n*sizeof(double));
        copy(charges.data(),0,w.D.data(),w.device,n*sizeof(float));
      }
      pppm_scatter_field<<<(n+127)/128,128>>>(N,n,indices.data()+size_t(r)*N,
        r == 0 ? w.D.data() : charges.data(), r == 0 ? w.output.data() : staging.data(),
        D,force,virial,pe,atomic_virial,average);
      GPU_CHECK_KERNEL
    }
    if (average) {
      averages.copy_from_host(total);
      pppm_add_average<<<(N+127)/128,128>>>(N,averages.data(),virial);
      GPU_CHECK_KERNEL
    }
  }
};
