#include "slab_dynamics.cuh"
#include "interface_geometry.cuh"
#include "compact_writer.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/read_file.cuh"
#include <algorithm>
#include <cmath>
#include <climits>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#ifndef USE_HIP
#include <cublas_v2.h>
#include <cuda_runtime.h>
#endif

namespace {
using Tokens = std::vector<std::string>;
void require(bool ok, const char* message)
{
  if (!ok) PRINT_INPUT_ERROR(message);
}
int positive(const std::string& s)
{
  int n;
  require(is_valid_int(s, &n) && n > 0, "Expected positive slab sampling parameter.");
  return n;
}
double number(const std::string& s)
{
  double x;
  require(is_valid_real(s, &x) && std::isfinite(x), "Invalid slab coordinate.");
  return x;
}
std::vector<Tokens> rows(const std::string& path)
{
  std::ifstream in(path);
  std::vector<Tokens> result;
  std::string line, token;
  while (std::getline(in, line)) {
    std::istringstream row(line.substr(0, line.find('#')));
    Tokens t;
    while (row >> token) t.push_back(token);
    if (!t.empty()) result.push_back(t);
  }
  require(in.eof() && !result.empty(), "Cannot read slab or wave vector list.");
  return result;
}
struct Slab { std::string name; double lo, hi; };

__device__ __forceinline__ double2 phase_eval(double rx, double ry, double rz, double3 q)
{
  double2 p;
  sincos(-(rx * q.x + ry * q.y + rz * q.z), &p.y, &p.x);
  return p;
}

__global__ void phase_table_bucket_colmajor(
  int n_bucket, int offset, int q_start, int q_count,
  const double* rx, const double* ry, const double* rz,
  const double3* q, double* phi)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int k = blockIdx.y;
  if (i >= n_bucket || k >= q_count) return;
  const int site = offset + i;
  const double2 p = phase_eval(rx[site], ry[site], rz[site], q[q_start + k]);
  const size_t ld = static_cast<size_t>(n_bucket);
  phi[static_cast<size_t>(2 * k) * ld + i] = p.x;
  phi[static_cast<size_t>(2 * k + 1) * ld + i] = p.y;
}

template<bool U>
__global__ void gather_slab_vu_soa(
  int n_sel, int stride, int cols_per_frame, int frame_idx, Box box,
  double inv_hx, double inv_hy, double inv_hz,
  const int* bucket_id_of_site, const int* site_local_idx,
  const size_t* stage_bucket_offset, const int* stage_bucket_ld,
  const int* site_ids, const double* w_v, const double* w_u,
  const double* rx, const double* ry, const double* rz,
  const double* x, const double* v, double* stage)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_sel) return;
  const int nb = bucket_id_of_site[i];
  const int local = site_local_idx[i];
  const size_t ld = static_cast<size_t>(stage_bucket_ld[nb]);
  double* out_b = stage + stage_bucket_offset[nb] + static_cast<size_t>(frame_idx * cols_per_frame) * ld + local;
  const int id = site_ids[i];
  const double wv = w_v[i];
  const double inv_h[3] = {inv_hx, inv_hy, inv_hz};
  const double h[3] = {box.cpu_h[0], box.cpu_h[4], box.cpu_h[8]};
  const int periodic[3] = {box.pbc_x, box.pbc_y, box.pbc_z};
  const double r0[3] = {U ? rx[i] : 0.0, U ? ry[i] : 0.0, U ? rz[i] : 0.0};
  const double wu = U ? w_u[i] : 0.0;
#pragma unroll
  for (int d = 0; d < 3; ++d) {
    const size_t j = static_cast<size_t>(id) + static_cast<size_t>(d) * stride;
    out_b[static_cast<size_t>(d) * ld] = wv * v[j];
    if (U) {
      double u = x[j] - r0[d];
      if (periodic[d]) u -= nearbyint(u * inv_h[d]) * h[d];
      out_b[static_cast<size_t>(3 + d) * ld] = wu * u;
    }
  }
}

template<bool U>
__global__ void scatter_nmd_tile(
  int nf, int cols_per_frame, int frame_base, int total_buckets, int orig_b,
  int q_total, int q_start, int q_count,
  const double* dgemm_out, double* out_v, double* out_u)
{
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  const int f = blockIdx.y;
  if (k >= q_count || f >= nf) return;
  const size_t rows = static_cast<size_t>(2 * q_count);
  const size_t frame_stride = static_cast<size_t>(total_buckets) * q_total * 6;
  const size_t dst_base = static_cast<size_t>(frame_base + f) * frame_stride +
                          (static_cast<size_t>(orig_b) * q_total + q_start + k) * 6;
  const int col0 = f * cols_per_frame;
#pragma unroll
  for (int d = 0; d < 3; ++d) {
    const size_t src_v = static_cast<size_t>(col0 + d) * rows + static_cast<size_t>(2 * k);
    out_v[dst_base + 2 * d] = dgemm_out[src_v];
    out_v[dst_base + 2 * d + 1] = dgemm_out[src_v + 1];
    if (U) {
      const size_t src_u = static_cast<size_t>(col0 + 3 + d) * rows + static_cast<size_t>(2 * k);
      out_u[dst_base + 2 * d] = dgemm_out[src_u];
      out_u[dst_base + 2 * d + 1] = dgemm_out[src_u + 1];
    }
  }
}

#ifdef USE_HIP
template<int C>
__device__ void reduce_hip(double (&sum)[C], double* output)
{
  __shared__ double partial[C][128];
  int t = threadIdx.x;
  for (int c = 0; c < C; ++c) partial[c][t] = sum[c];
  __syncthreads();
  for (int s = 64; s; s /= 2) {
    if (t < s) for (int c = 0; c < C; ++c) partial[c][t] += partial[c][t + s];
    __syncthreads();
  }
  if (t < C) output[t] = partial[t][0];
}

template<bool U>
__global__ void project_soa_hip(
  int stride, Box box, double inv_hx, double inv_hy, double inv_hz,
  const int* offsets, const int* site_ids,
  const double* w_v, const double* w_u,
  const double* rx, const double* ry, const double* rz,
  const double3* q, const double* x, const double* v, double* out, double* disp)
{
  int b = blockIdx.x, k = blockIdx.y;
  double vs[6] = {}, us[6] = {};
  const double inv_h[3] = {inv_hx, inv_hy, inv_hz};
  const double h[3] = {box.cpu_h[0], box.cpu_h[4], box.cpu_h[8]};
  const int periodic[3] = {box.pbc_x, box.pbc_y, box.pbc_z};
  for (int i = offsets[b] + threadIdx.x; i < offsets[b + 1]; i += blockDim.x) {
    const double2 p = phase_eval(rx[i], ry[i], rz[i], q[k]);
    const int id = site_ids[i];
    const double wv = w_v[i];
    const double wu = U ? w_u[i] : 0.0;
    const double r0[3] = {U ? rx[i] : 0.0, U ? ry[i] : 0.0, U ? rz[i] : 0.0};
    for (int d = 0; d < 3; ++d) {
      const size_t j = static_cast<size_t>(id) + static_cast<size_t>(d) * stride;
      double val = wv * v[j];
      vs[2 * d] += val * p.x; vs[2 * d + 1] += val * p.y;
      if (U) {
        double u = x[j] - r0[d];
        if (periodic[d]) u -= nearbyint(u * inv_h[d]) * h[d];
        us[2 * d] += wu * u * p.x; us[2 * d + 1] += wu * u * p.y;
      }
    }
  }
  size_t index = (size_t(b) * gridDim.y + k) * 6;
  reduce_hip(vs, out + index);
  if (U) {
    __syncthreads();
    reduce_hip(us, disp + index);
  }
}
#endif

void write_steps_vec(CompactWriter& writer, FILE* file, int used, int end_step, int interval)
{
  std::vector<char> bytes(static_cast<size_t>(used) * sizeof(int64_t));
  int64_t* ticks = reinterpret_cast<int64_t*>(bytes.data());
  for (int i = 0; i < used; ++i) ticks[i] = static_cast<int64_t>(end_step) + 1 - static_cast<int64_t>(used - 1 - i) * interval;
  writer.write(file, std::move(bytes));
}

template<class T> struct Frames {
#ifndef USE_HIP
  GPU_Vector<T> data[2];
  T* pinned[2] = {nullptr, nullptr};
  cudaEvent_t copy_done[2] = {nullptr, nullptr};
  bool copy_pending[2] = {false, false};
  int pending_count[2] = {0, 0};
  int pending_step[2] = {0, 0};
  int pending_interval = 1;
  int active = 0;
  FILE* file = nullptr;
  FILE* steps_file = nullptr;
  size_t width = 0;
  size_t cap_bytes = 0;
  ~Frames()
  {
    for (int s = 0; s < 2; ++s) {
      if (copy_done[s]) cudaEventDestroy(copy_done[s]);
      if (pinned[s]) cudaFreeHost(pinned[s]);
    }
  }
  void open(CompactWriter& writer, const std::string& path, size_t size, int capacity, FILE* sfile = nullptr, int interval = 1)
  {
    width = size;
    steps_file = sfile;
    pending_interval = interval;
    cap_bytes = width * static_cast<size_t>(capacity) * sizeof(T);
    for (int s = 0; s < 2; ++s) {
      data[s].resize(width * static_cast<size_t>(capacity));
      CHECK(cudaHostAlloc(reinterpret_cast<void**>(&pinned[s]), cap_bytes, cudaHostAllocDefault));
      CHECK(cudaEventCreateWithFlags(&copy_done[s], cudaEventDisableTiming));
    }
    file = writer.open(path);
  }
  T* active_data() { return data[active].data(); }
  void wait_slot(CompactWriter& writer, int slot)
  {
    if (!copy_pending[slot]) return;
    CHECK(cudaEventSynchronize(copy_done[slot]));
    const size_t nbytes = static_cast<size_t>(pending_count[slot]) * width * sizeof(T);
    std::vector<char> bytes(nbytes);
    std::memcpy(bytes.data(), pinned[slot], nbytes);
    writer.write(file, std::move(bytes));
    if (steps_file) write_steps_vec(writer, steps_file, pending_count[slot], pending_step[slot], pending_interval);
    copy_pending[slot] = false;
  }
  void flush_async(CompactWriter& writer, int count, int end_step, cudaStream_t copy_stream)
  {
    if (count <= 0) return;
    wait_slot(writer, active);
    const size_t nbytes = static_cast<size_t>(count) * width * sizeof(T);
    CHECK(cudaMemcpyAsync(pinned[active], data[active].data(), nbytes, cudaMemcpyDeviceToHost, copy_stream));
    CHECK(cudaEventRecord(copy_done[active], copy_stream));
    copy_pending[active] = true;
    pending_count[active] = count;
    pending_step[active] = end_step;
    active ^= 1;
    if (copy_stream && copy_pending[active]) {
      CHECK(cudaStreamWaitEvent(0, copy_done[active], 0));
    }
  }
  void finish(CompactWriter& writer)
  {
    // Drain oldest pending slot first to preserve frame order.
    wait_slot(writer, active);
    wait_slot(writer, active ^ 1);
  }
#else
  GPU_Vector<T> data;
  FILE* file = nullptr;
  FILE* steps_file = nullptr;
  int pending_interval = 1;
  size_t width = 0;
  void open(CompactWriter& writer, const std::string& path, size_t size, int capacity, FILE* sfile = nullptr, int interval = 1)
  {
    width = size;
    steps_file = sfile;
    pending_interval = interval;
    data.resize(width * capacity);
    file = writer.open(path);
  }
  T* active_data() { return data.data(); }
  void flush_sync(CompactWriter& writer, int count, int end_step)
  {
    std::vector<char> bytes(count * width * sizeof(T));
    CHECK(gpuMemcpy(bytes.data(), data.data(), bytes.size(), gpuMemcpyDeviceToHost));
    writer.write(file, std::move(bytes));
    if (steps_file) write_steps_vec(writer, steps_file, count, end_step, pending_interval);
  }
  void finish(CompactWriter&) {}
#endif
};

template<bool Stress, bool SplitK>
__global__ void local_fields(int n, int chunks, const int* offsets, const int* ids, const double* m,
  const double* v, const double* w, double* output, double scale)
{
  const int b = SplitK ? blockIdx.y : blockIdx.x;
  const int chunk = SplitK ? blockIdx.x : 0;
  const int start = offsets[b];
  const int end = offsets[b + 1];
  const int step = SplitK ? (chunks * blockDim.x) : blockDim.x;
  double sum[Stress ? 3 : 2] = {};
  for (int k = start + chunk * blockDim.x + threadIdx.x; k < end; k += step) {
    const int i = ids[k];
    if (Stress) {
      for (int d = 0; d < 3; ++d) {
        const size_t j = static_cast<size_t>(d) * n + i;
        sum[d] += m[i] * v[j] * v[j] + w[j];
      }
    } else {
      sum[0] += w[7ull * n + i] * v[i] + w[8ull * n + i] * v[n + i];
      sum[1] += w[2ull * n + i] * v[2ull * n + i];
    }
  }
  constexpr int width = Stress ? 3 : 2;
#ifndef USE_HIP
  for (int offset = 16; offset > 0; offset /= 2) {
    for (int d = 0; d < width; ++d) sum[d] += __shfl_down_sync(0xffffffffu, sum[d], offset);
  }
  __shared__ double partial[width][4];
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
  if (!lane) for (int d = 0; d < width; ++d) partial[d][warp] = sum[d];
  __syncthreads();
  if (warp == 0) {
    for (int d = 0; d < width; ++d) {
      double val = lane < 4 ? partial[d][lane] : 0.0;
      for (int offset = 2; offset > 0; offset /= 2) val += __shfl_down_sync(0xffffffffu, val, offset);
      if (!lane) {
        if (Stress || SplitK) atomicAdd(output + width * b + d, Stress ? val : scale * val);
        else output[width * b + d] = scale * val;
      }
    }
  }
#else
  __shared__ double partial[3][128];
  const int t = threadIdx.x;
  for (int d = 0; d < width; ++d) partial[d][t] = sum[d];
  __syncthreads();
  for (int s = 64; s; s /= 2) {
    if (t < s) for (int d = 0; d < width; ++d) partial[d][t] += partial[d][t + s];
    __syncthreads();
  }
  if (t < width) {
    if (Stress || SplitK) atomicAdd(output + width * b + t, Stress ? partial[t][0] : scale * partial[t][0]);
    else output[width * b + t] = scale * partial[t][0];
  }
#endif
}

struct SlabSharedTarget : Action {
  std::unique_ptr<CompactWriter> owned_writer;
  CompactWriter* writer = nullptr;
  void* stats_stream = nullptr;
  CompactWriter* ensure_writer()
  {
    if (!writer) {
      owned_writer.reset(new CompactWriter);
      writer = owned_writer.get();
    }
    return writer;
  }
};

struct Fields : SlabSharedTarget {
  std::shared_ptr<InterfaceGeometry> geo;
  std::string path;
  int interval, bins = 0, first, count, capacity, used = 0, block = 0, chunks = 1;
  double lo = 0, hi = 0, scale = 0;
  GPU_Vector<int> ids, offsets;
  std::vector<int> starts;
  Frames<double> flux;
  GPU_Vector<double> stress;
  std::vector<double> stress_host;
  FILE* file = nullptr;
  FILE* steps_file = nullptr;
#ifndef USE_HIP
  cudaEvent_t ready_event = nullptr;
  ~Fields() override { if (ready_event) cudaEventDestroy(ready_event); }
#endif
  Fields(const Tokens& t, std::string dir, int begin, int n, std::shared_ptr<InterfaceGeometry> g,
         CompactWriter* shared_w, void* st)
    : geo(g), first(begin), count(n)
  {
    writer = shared_w;
    stats_stream = st;
    action_name = geo ? "interface_stress" : t[0];
    path = dir + (geo ? "interface_stress.out" : "local_flux_series");
    if (!geo) require(t.size() == 5 || t.size() == 6, "Use compute_local_flux_series interval bins z_min z_max [flush_frames].");
    interval = positive(t[1]);
    capacity = geo ? positive(t[2]) : t.size() == 6 ? positive(t[5]) : 500;
    if (!geo) {
      bins = positive(t[2]); lo = number(t[3]); hi = number(t[4]);
      require(hi > lo, "Empty local flux range.");
    }
  }
  Tokens interface_output_paths() const override
  {
    return geo ? Tokens{path} : Tokens{path + ".bin", path + "_meta.json", path + "_steps.bin"};
  }
  void pre_run(int steps, double dt, Integrate&, std::vector<Group>&, Atom& atom, Box& box, Force&) override
  {
    CompactWriter& w = *ensure_writer();
    require(box.is_orthogonal && steps >= interval, "Invalid local field cell or interval.");
    if (geo) {
      require(geo->axis() == 2, "interface_stress requires axis z.");
      bins = geo->bin_count(); count = int(geo->atom_bin().size());
    } else if (!count) count = atom.number_of_atoms;
    require(bins <= count, "Too many local field bins.");
    std::vector<std::vector<int>> lists(bins);
    std::vector<double> z(count);
    if (!geo) atom.position_per_atom.copy_to_host(z.data(), count, 2 * atom.number_of_atoms + first);
    for (int i = 0; i < count; ++i) {
      int b;
      if (geo) {
        if (geo->atom_fixed()[i] || geo->atom_moving()[i]) continue;
        b = geo->atom_bin()[i];
      } else {
        if (box.pbc_z) z[i] -= floor(z[i] / box.cpu_h[8]) * box.cpu_h[8];
        if (z[i] < lo || z[i] >= hi) continue;
        b = std::min(bins - 1, int((z[i] - lo) * bins / (hi - lo)));
      }
      if (b >= 0) lists[b].push_back(first + i);
    }
    std::vector<int> flat;
    for (auto& list : lists) {
      starts.push_back(int(flat.size()));
      flat.insert(flat.end(), list.begin(), list.end());
    }
    require(!flat.empty(), "No atoms in local field window.");
    starts.push_back(int(flat.size()));
    ids.resize(flat.size()); ids.copy_from_host(flat.data());
    offsets.resize(starts.size()); offsets.copy_from_host(starts.data());
    const int avg_per_bin = int(flat.size()) / std::max(1, bins);
    chunks = (avg_per_bin >= 512 && bins < 64) ? std::max(1, std::min(16, (128 + bins - 1) / bins)) : 1;
#ifndef USE_HIP
    if (!ready_event) CHECK(cudaEventCreateWithFlags(&ready_event, cudaEventDisableTiming));
#endif
    if (geo) {
      stress.resize(3 * bins, 0.0);
      stress_host.resize(3 * bins, 0.0);
      file = w.open(path);
      const std::string header = "# tensile positive GPa, compression negative\n# block bin center_A volume_A3 atoms samples xx yy zz\n";
      w.write(file, std::vector<char>(header.begin(), header.end()));
    } else {
      const double volume = box.cpu_h[0] * box.cpu_h[4] * (hi - lo) / bins;
      scale = 1.602176634e7 / TIME_UNIT_CONVERSION / volume;
      capacity = std::min({capacity, steps / interval, std::max(1, 2097152 / bins)});
      steps_file = w.open(path + "_steps.bin");
      flux.open(w, path + ".bin", 2 * bins, capacity, steps_file, interval);
      std::ostringstream meta;
      meta << std::setprecision(17) << "{\"version\":1,\"units\":\"GW/m^2\",\"binary_dtype\":\"float64\","
        "\"record_layout\":\"frame,bin,[xy,z]\",\"dt_fs\":" << dt * TIME_UNIT_CONVERSION
        << ",\"sample_interval\":" << interval << ",\"volume_A3\":" << volume
        << ",\"Wv_to_GW_m2\":" << scale << ",\"edges_A\":[";
      for (int b = 0; b <= bins; ++b) meta << (b ? "," : "") << lo + b * (hi - lo) / bins;
      meta << "]}\n";
      auto text = meta.str();
      w.write(w.open(path + "_meta.json"), std::vector<char>(text.begin(), text.end()));
    }
  }
  void end_of_step(int runs, int step, int, int, double, double, Integrate&, Box&,
                   std::vector<Group>&, GPU_Vector<double>&, Atom& atom, Force&) override
  {
    if ((step + 1) % interval) return;
    if (geo) {
      if (chunks > 1)
        local_fields<true, true><<<dim3(chunks, bins), 128>>>(atom.number_of_atoms, chunks, offsets.data(), ids.data(), atom.mass.data(),
          atom.velocity_per_atom.data(), atom.virial_per_atom.data(), stress.data(), 0);
      else
        local_fields<true, false><<<bins, 128>>>(atom.number_of_atoms, 1, offsets.data(), ids.data(), atom.mass.data(),
          atom.velocity_per_atom.data(), atom.virial_per_atom.data(), stress.data(), 0);
    } else {
      double* dst = flux.active_data() + static_cast<size_t>(used) * flux.width;
      if (chunks > 1) {
#ifndef USE_HIP
        CHECK(cudaMemsetAsync(dst, 0, flux.width * sizeof(double), 0));
#else
        CHECK(gpuMemset(dst, 0, flux.width * sizeof(double)));
#endif
        local_fields<false, true><<<dim3(chunks, bins), 128>>>(atom.number_of_atoms, chunks, offsets.data(), ids.data(), atom.mass.data(),
          atom.velocity_per_atom.data(), atom.virial_per_atom.data(), dst, scale);
      } else {
        local_fields<false, false><<<bins, 128>>>(atom.number_of_atoms, 1, offsets.data(), ids.data(), atom.mass.data(),
          atom.velocity_per_atom.data(), atom.virial_per_atom.data(), dst, scale);
      }
    }
    GPU_CHECK_KERNEL
    if (++used < capacity && runs - step - 1 >= interval) return;
    CompactWriter& w = *ensure_writer();
    if (geo) {
      stress.copy_to_host(stress_host.data());
#ifndef USE_HIP
      CHECK(cudaMemsetAsync(stress.data(), 0, stress.size() * sizeof(double), 0));
#else
      stress.fill(0.0);
#endif
      std::string text;
      text.reserve(static_cast<size_t>(bins) * 160);
      char line[256];
      for (int b = 0; b < bins; ++b) {
        const auto& bin = geo->bins()[b];
        const double vol = geo->cross_section_A2() * (bin.upper_A - bin.lower_A);
        const double inv = -PRESSURE_UNIT_CONVERSION / (vol * used);
        const int len = std::snprintf(line, sizeof(line),
          "%d %d %.16g %.16g %d %d %.16g %.16g %.16g\n",
          block, b, 0.5 * (bin.lower_A + bin.upper_A), vol, starts[b + 1] - starts[b], used,
          stress_host[3 * b] * inv, stress_host[3 * b + 1] * inv, stress_host[3 * b + 2] * inv);
        if (len > 0) text.append(line, static_cast<size_t>(std::min(len, int(sizeof(line) - 1))));
      }
      w.write(file, std::vector<char>(text.begin(), text.end()));
      ++block;
    } else {
#ifndef USE_HIP
      cudaStream_t st = stats_stream ? static_cast<cudaStream_t>(stats_stream) : 0;
      if (st) {
        CHECK(cudaEventRecord(ready_event, 0));
        CHECK(cudaStreamWaitEvent(st, ready_event, 0));
      }
      flux.flush_async(w, used, step, st);
#else
      flux.flush_sync(w, used, step);
#endif
    }
    used = 0;
  }
  void post_run(Atom&, Box&, Integrate&, int, double, double) override
  {
    if (!geo && writer) flux.finish(*writer);
  }
};

__global__ void gather_slab(int n, const int* ids, int stride, const double* x,
                            const double* v, const double* f, float* out)
{
  __shared__ float tile[128][10];
  const int tid = threadIdx.x;
  const int block_base = blockIdx.x * 128;
  const int i = block_base + tid;
  if (i < n) {
    const int id = ids[i];
    const float vscale = 1000.0f / static_cast<float>(TIME_UNIT_CONVERSION);
#pragma unroll
    for (int d = 0; d < 3; ++d) {
      const size_t j = static_cast<size_t>(id) + static_cast<size_t>(d) * stride;
      tile[tid][d] = static_cast<float>(x[j]);
      tile[tid][3 + d] = static_cast<float>(v[j]) * vscale;
      tile[tid][6 + d] = static_cast<float>(f[j]);
    }
  }
  __syncthreads();
  const int count = min(128, n - block_base);
  const int total = count * 9;
  float* dst = out + 9ull * block_base;
  for (int idx = tid; idx < total; idx += 128) {
    const int a = idx / 9;
    const int c = idx - a * 9;
    dst[idx] = tile[a][c];
  }
}

struct SlabDynamics : SlabSharedTarget {
  Tokens cmd;
  std::string dir, prefix, ref;
  int first, n, interval, capacity = 500, used = 0, buckets = 0, q_count = 0;
  bool output_u = true;
  bool micro = false;
  bool full_phase = false;
  int batch_frames = 1;
  int staged_frames = 0;
  int stage_slot = 0;
  int stage_frame_base = 0;
  int cols_per_frame = 3;
  int n_sel = 0;
  int q_tile = 1;
  std::vector<int> nonempty_buckets;
  std::vector<int> bucket_offset_h, bucket_size_h;
  std::vector<size_t> phi_bucket_offset_h;
  std::vector<size_t> stage_bucket_offset_h;
  GPU_Vector<int> site_ids;
  GPU_Vector<double> site_wv, site_wu, site_rx, site_ry, site_rz;
  GPU_Vector<int> offsets, bucket_id_of_site, site_local_idx, stage_bucket_ld;
  GPU_Vector<size_t> stage_bucket_offset;
  GPU_Vector<double3> wave;
  GPU_Vector<double> phi_all;
  GPU_Vector<double> dgemm_out;
  GPU_Vector<double> vu_stage[2];
#ifndef USE_HIP
  cublasHandle_t blas = nullptr;
  bool blas_ready = false;
  cudaEvent_t gather_done[2] = {nullptr, nullptr};
  cudaEvent_t stage_done[2] = {nullptr, nullptr};
  bool stage_pending[2] = {false, false};
  cudaEvent_t micro_event = nullptr;
  ~SlabDynamics() override
  {
    for (int s = 0; s < 2; ++s) {
      if (gather_done[s]) cudaEventDestroy(gather_done[s]);
      if (stage_done[s]) cudaEventDestroy(stage_done[s]);
    }
    if (micro_event) cudaEventDestroy(micro_event);
    if (blas_ready) cublasDestroy(blas);
  }
#endif
  Frames<double> v, u;
  GPU_Vector<int> ids;
  Frames<float> trajectory;
  FILE* steps_file = nullptr;

  SlabDynamics(const Tokens& t, std::string directory, int begin, int count,
               CompactWriter* shared_w, void* st)
    : cmd(t), dir(directory), first(begin), n(count)
  {
    writer = shared_w;
    stats_stream = st;
    action_name = t[0];
    require(t.size() >= 4 && t.size() % 2 == 0, "Expected slab command, interval, two arguments and optional key/value pairs.");
    interval = positive(t[1]);
    micro = action_name == "dump_interface_slab";
    prefix = micro ? "interface_slab" : "slab_nmd";
    for (size_t i = 4; i < t.size(); i += 2) {
      auto value = t[i + 1];
      if (t[i] == "prefix") prefix = value;
      else if (t[i] == "flush_frames") capacity = positive(value);
      else if (!micro && t[i] == "ref_file") ref = value;
      else if (!micro && t[i] == "output_u" && (value == "0" || value == "1")) output_u = value == "1";
      else PRINT_INPUT_ERROR("Invalid slab option.");
    }
    require(!prefix.empty() && prefix.find_first_of("/\\:") == prefix.npos, "Use a plain slab output prefix.");
    prefix = dir + prefix;
  }
  Tokens interface_output_paths() const override
  {
    if (micro) return {prefix + "_meta.json", prefix + ".bin", prefix + "_steps.bin"};
    Tokens names{prefix + "_meta.json", prefix + "_v.bin", prefix + "_steps.bin"};
    if (output_u) names.push_back(prefix + "_u.bin");
    return names;
  }
  std::string input(const std::string& path) const
  {
    return !dir.empty() && std::ifstream(dir + path).good() ? dir + path : path;
  }
  void pre_run(int runs, double dt, Integrate&, std::vector<Group>&, Atom& atom, Box& box, Force&) override
  {
    CompactWriter& w = *ensure_writer();
    require(box.is_orthogonal && runs >= interval, "Slab sampling needs an orthogonal cell and a complete sample.");
    const int stride = atom.number_of_atoms;
    if (!n) n = stride;
    std::vector<double3> r(n);
    if (ref.empty()) {
      std::vector<double> data(n);
      for (int d = 0; d < 3; ++d) {
        atom.position_per_atom.copy_to_host(data.data(), n, first + d * stride);
        for (int i = 0; i < n; ++i) (d == 0 ? r[i].x : d == 1 ? r[i].y : r[i].z) = data[i];
      }
    } else {
      std::ifstream in(input(ref));
      std::string line, name;
      int count;
      require((in >> count) && count == n, "Reference atom count mismatch.");
      std::getline(in, line); std::getline(in, line);
      for (int i = 0; i < n; ++i) {
        std::getline(in, line);
        std::istringstream row(line);
        require((row >> name >> r[i].x >> r[i].y >> r[i].z) && name == atom.cpu_atom_symbol[first + i],
                "Expected reference rows: species x y z in model atom order.");
      }
    }
    for (auto& p : r) {
      require(std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z), "Nonfinite slab reference.");
      if (ref.empty() && box.pbc_z) p.z -= floor(p.z / box.cpu_h[8]) * box.cpu_h[8];
    }
    std::ostringstream meta;
    meta << std::setprecision(17) << "{\"version\":1,\"binary_dtype\":\"" << (micro ? "float32" : "float64") << "\",\"dt_fs\":"
         << dt * TIME_UNIT_CONVERSION << ",\"sample_interval\":" << interval
         << ",\"ref_mode\":\"" << (ref.empty() ? "initial" : "file") << "\"";
    if (micro) {
      const double lo = number(cmd[2]), hi = number(cmd[3]);
      std::vector<int> selected;
      meta << ",\"units\":{\"position\":\"A\",\"velocity\":\"A/ps\",\"force\":\"eV/A\",\"mass\":\"amu\"},"
              "\"velocity_to_A_ps\":" << 1000.0 / TIME_UNIT_CONVERSION << ","
              "\"record_layout\":\"frame,atom,[x,y,z,vx,vy,vz,fx,fy,fz]\",\"atom_ids\":[";
      for (int i = 0; i < n; ++i) if (r[i].z >= lo && r[i].z < hi) {
        if (!selected.empty()) meta << ',';
        meta << i;
        selected.push_back(i + first);
      }
      require(!selected.empty(), "No atoms in interface slab.");
      meta << "],\"species\":[";
      for (int i : selected) meta << (i == selected.front() ? "" : ",") << "\"" << atom.cpu_atom_symbol[i] << "\"";
      meta << "],\"masses\":[";
      for (int i : selected) meta << (i == selected.front() ? "" : ",") << atom.cpu_mass[i];
      meta << "],\"initial_pos\":[";
      for (int i : selected) {
        const auto p = r[i - first];
        meta << (i == selected.front() ? "" : ",") << "[" << p.x << "," << p.y << "," << p.z << "]";
      }
      meta << "]}\n";
      ids.resize(selected.size()); ids.copy_from_host(selected.data());
      capacity = std::min({capacity, runs / interval, int(std::max<size_t>(1, (32ull << 20) / (36 * ids.size())))});
      steps_file = w.open(prefix + "_steps.bin");
      trajectory.open(w, prefix + ".bin", 9 * ids.size(), capacity, steps_file, interval);
#ifndef USE_HIP
      if (!micro_event) CHECK(cudaEventCreateWithFlags(&micro_event, cudaEventDisableTiming));
#endif
      const auto json = meta.str();
      w.write(w.open(prefix + "_meta.json"), std::vector<char>(json.begin(), json.end()));
      return;
    }
    std::vector<Slab> slabs;
    for (auto t : rows(input(cmd[2]))) {
      require(t.size() == 3 && t[0].find_first_of("\"\\") == t[0].npos, "Expected slab name z_min z_max.");
      slabs.push_back({t[0], number(t[1]), number(t[2])});
      require(slabs.back().lo < slabs.back().hi, "Invalid slab bounds.");
    }
    std::vector<double3> q;
    meta << ",\"phase_convention\":\"exp(-i*q*r0)_C_type\",\"units\":{\"time\":\"fs\",\"length\":\"A\","
            "\"velocity\":\"A/ps\",\"mass\":\"amu\",\"q\":\"1/A\"},\"qpoints\":[";
    for (auto t : rows(input(cmd[3]))) {
      if (q.empty() && t == Tokens{"units", "invA"}) continue;
      require(t.size() == 3, "Expected qx qy qz.");
      q.push_back({number(t[0]), number(t[1]), number(t[2])});
      auto p = q.back();
      meta << (q.size() > 1 ? "," : "") << "[" << p.x << "," << p.y << "," << p.z << "]";
    }
    require(!q.empty() && q.size() <= 65535, "Invalid q list size.");
    q_count = int(q.size());
    wave.resize(q.size()); wave.copy_from_host(q.data());
    Tokens species;
    std::vector<double> masses;
    meta << "],\"species\":[";
    for (int i = first; i < first + n; ++i) {
      const auto& s = atom.cpu_atom_symbol[i];
      auto it = std::find(species.begin(), species.end(), s);
      if (it == species.end()) {
        if (!species.empty()) meta << ',';
        species.push_back(s); masses.push_back(atom.cpu_mass[i]);
        meta << "{\"symbol\":\"" << s << "\",\"mass\":" << masses.back() << "}";
      } else require(masses[it - species.begin()] == atom.cpu_mass[i], "Nonuniform mass within slab species.");
    }
    meta << "],\"slabs\":[";
    std::vector<int> starts{0};
    std::vector<int> h_ids;
    std::vector<double> h_wv, h_wu, h_rx, h_ry, h_rz;
    const double vscale = 1000.0 / TIME_UNIT_CONVERSION;
    for (const auto& slab : slabs) {
      meta << (starts.size() > 1 ? "," : "") << "{\"name\":\"" << slab.name << "\",\"z_min\":" << slab.lo
           << ",\"z_max\":" << slab.hi << ",\"counts\":[";
      bool al = false, ga = false;
      size_t before = h_ids.size();
      for (const auto& s : species) {
        for (int i = 0; i < n; ++i) {
          if (r[i].z >= slab.lo && r[i].z < slab.hi && atom.cpu_atom_symbol[first + i] == s) {
            h_ids.push_back(first + i);
            const double w_base = std::sqrt(atom.cpu_mass[first + i]);
            h_wu.push_back(w_base);
            h_wv.push_back(w_base * vscale);
            h_rx.push_back(r[i].x);
            h_ry.push_back(r[i].y);
            h_rz.push_back(r[i].z);
          }
        }
        const size_t count = h_ids.size() - starts.back();
        if (count && s == "Al") al = true;
        if (count && s == "Ga") ga = true;
        if (count) {
          const double inv_sqrt_n = 1.0 / std::sqrt(double(count));
          for (size_t i = starts.back(); i < h_ids.size(); ++i) {
            h_wu[i] *= inv_sqrt_n;
            h_wv[i] *= inv_sqrt_n;
          }
        }
        meta << (s == species.front() ? "" : ",") << count;
        require(h_ids.size() < INT_MAX, "Too many slab atoms.");
        starts.push_back(int(h_ids.size()));
      }
      require(h_ids.size() > before, "Empty NMD slab.");
      meta << "],\"pure_material\":" << (al && ga ? "false" : "true") << "}";
    }
    buckets = int(starts.size() - 1);
    n_sel = int(h_ids.size());
    offsets.resize(starts.size()); offsets.copy_from_host(starts.data());
    site_ids.resize(n_sel); site_ids.copy_from_host(h_ids.data());
    site_wv.resize(n_sel); site_wv.copy_from_host(h_wv.data());
    if (output_u) { site_wu.resize(n_sel); site_wu.copy_from_host(h_wu.data()); }
    for (int b = 0; b < buckets; ++b) {
      if (starts[b + 1] > starts[b]) {
        nonempty_buckets.push_back(b);
        bucket_offset_h.push_back(starts[b]);
        bucket_size_h.push_back(starts[b + 1] - starts[b]);
      }
    }
    const size_t full_phi_elems = static_cast<size_t>(n_sel) * static_cast<size_t>(2 * q_count);
    full_phase = full_phi_elems < (512ull << 20) / sizeof(double);
    if (output_u || !full_phase) {
      site_rx.resize(n_sel); site_rx.copy_from_host(h_rx.data());
      site_ry.resize(n_sel); site_ry.copy_from_host(h_ry.data());
      site_rz.resize(n_sel); site_rz.copy_from_host(h_rz.data());
    }
    meta << "],\"output_u\":" << (output_u ? "true" : "false")
         << ",\"record_layout\":\"frame,slab,species,q,xyz,re_im\",\"steps_dtype\":\"int64\"}\n";
    size_t width = static_cast<size_t>(buckets) * static_cast<size_t>(q_count) * 6;
    capacity = std::min({capacity, runs / interval, int(std::max<size_t>(1, (32ull << 20) / (8 * width)))});
    steps_file = w.open(prefix + "_steps.bin");
    v.open(w, prefix + "_v.bin", width, capacity, steps_file, interval);
    if (output_u) u.open(w, prefix + "_u.bin", width, capacity);
#ifndef USE_HIP
    cols_per_frame = output_u ? 6 : 3;
    const size_t max_stage_bytes = 64ull << 20;
    const size_t per_frame_bytes = static_cast<size_t>(n_sel) * cols_per_frame * sizeof(double);
    batch_frames = std::max(1, std::min({capacity, 16, int(max_stage_bytes / std::max<size_t>(1, 2 * per_frame_bytes))}));
    std::vector<int> h_bid(n_sel, 0), h_local(n_sel, 0);
    stage_bucket_offset_h.resize(nonempty_buckets.size(), 0);
    size_t stage_total = 0;
    int max_nb = 1;
    for (size_t nb = 0; nb < nonempty_buckets.size(); ++nb) {
      const int off = bucket_offset_h[nb];
      const int sz = bucket_size_h[nb];
      max_nb = std::max(max_nb, sz);
      stage_bucket_offset_h[nb] = stage_total;
      stage_total += static_cast<size_t>(sz) * static_cast<size_t>(cols_per_frame) * static_cast<size_t>(batch_frames);
      for (int j = 0; j < sz; ++j) {
        h_bid[off + j] = int(nb);
        h_local[off + j] = j;
      }
    }
    bucket_id_of_site.resize(n_sel); bucket_id_of_site.copy_from_host(h_bid.data());
    site_local_idx.resize(n_sel); site_local_idx.copy_from_host(h_local.data());
    stage_bucket_offset.resize(stage_bucket_offset_h.size()); stage_bucket_offset.copy_from_host(stage_bucket_offset_h.data());
    stage_bucket_ld.resize(bucket_size_h.size()); stage_bucket_ld.copy_from_host(bucket_size_h.data());
    vu_stage[0].resize(stage_total);
    vu_stage[1].resize(stage_total);
    for (int s = 0; s < 2; ++s) {
      if (!gather_done[s]) CHECK(cudaEventCreateWithFlags(&gather_done[s], cudaEventDisableTiming));
      if (!stage_done[s]) CHECK(cudaEventCreateWithFlags(&stage_done[s], cudaEventDisableTiming));
      stage_pending[s] = false;
    }
    if (!blas_ready) {
      if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS)
        PRINT_INPUT_ERROR("Cannot initialize slab NMD cuBLAS handle.");
      if (stats_stream && cublasSetStream(blas, static_cast<cudaStream_t>(stats_stream)) != CUBLAS_STATUS_SUCCESS)
        PRINT_INPUT_ERROR("Cannot bind slab NMD cuBLAS stream.");
      blas_ready = true;
    }
    if (full_phase) {
      q_tile = q_count;
      phi_all.resize(full_phi_elems);
      phi_bucket_offset_h.resize(nonempty_buckets.size(), 0);
      size_t cursor = 0;
      GPU_Vector<double> tmp_rx, tmp_ry, tmp_rz;
      tmp_rx.resize(n_sel); tmp_rx.copy_from_host(h_rx.data());
      tmp_ry.resize(n_sel); tmp_ry.copy_from_host(h_ry.data());
      tmp_rz.resize(n_sel); tmp_rz.copy_from_host(h_rz.data());
      for (size_t nb = 0; nb < nonempty_buckets.size(); ++nb) {
        phi_bucket_offset_h[nb] = cursor;
        const int sz = bucket_size_h[nb];
        phase_table_bucket_colmajor<<<dim3((sz + 127) / 128, q_count), 128>>>(
          sz, bucket_offset_h[nb], 0, q_count,
          tmp_rx.data(), tmp_ry.data(), tmp_rz.data(), wave.data(), phi_all.data() + cursor);
        GPU_CHECK_KERNEL
        cursor += static_cast<size_t>(sz) * static_cast<size_t>(2 * q_count);
      }
    } else {
      const size_t tile_bytes = 32ull << 20;
      q_tile = std::max(1, std::min(q_count, int(tile_bytes / (static_cast<size_t>(max_nb) * 2 * sizeof(double)))));
      phi_all.resize(static_cast<size_t>(max_nb) * static_cast<size_t>(2 * q_tile));
    }
    dgemm_out.resize(static_cast<size_t>(2 * q_tile) * static_cast<size_t>(cols_per_frame) * static_cast<size_t>(batch_frames));
    staged_frames = 0;
    stage_slot = 0;
    stage_frame_base = 0;
#else
    if (!output_u) {
      site_rx.resize(n_sel); site_rx.copy_from_host(h_rx.data());
      site_ry.resize(n_sel); site_ry.copy_from_host(h_ry.data());
      site_rz.resize(n_sel); site_rz.copy_from_host(h_rz.data());
    }
#endif
    auto json = meta.str();
    w.write(w.open(prefix + "_meta.json"), std::vector<char>(json.begin(), json.end()));
  }

#ifndef USE_HIP
  void submit_stage(int end_step, bool flush_after)
  {
    if (staged_frames <= 0) return;
    cudaStream_t st = stats_stream ? static_cast<cudaStream_t>(stats_stream) : 0;
    const int nf = staged_frames;
    const int slot = stage_slot;
    if (st) {
      CHECK(cudaEventRecord(gather_done[slot], 0));
      CHECK(cudaStreamWaitEvent(st, gather_done[slot], 0));
    }
    const size_t slice_offset = static_cast<size_t>(stage_frame_base) * v.width;
    const size_t slice_bytes = static_cast<size_t>(nf) * v.width * sizeof(double);
    CHECK(cudaMemsetAsync(v.active_data() + slice_offset, 0, slice_bytes, st));
    if (output_u) CHECK(cudaMemsetAsync(u.active_data() + slice_offset, 0, slice_bytes, st));
    const double one = 1.0, zero = 0.0;
    const int n_cols = cols_per_frame * nf;
    for (size_t nb = 0; nb < nonempty_buckets.size(); ++nb) {
      const int orig_b = nonempty_buckets[nb];
      const int sz = bucket_size_h[nb];
      const double* M_b = vu_stage[slot].data() + stage_bucket_offset_h[nb];
      if (full_phase) {
        const double* Phi_b = phi_all.data() + phi_bucket_offset_h[nb];
        if (cublasDgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, 2 * q_count, n_cols, sz,
                        &one, Phi_b, sz, M_b, sz, &zero, dgemm_out.data(), 2 * q_count) != CUBLAS_STATUS_SUCCESS)
          PRINT_INPUT_ERROR("Slab NMD DGEMM failed.");
        const dim3 sg((q_count + 127) / 128, nf);
        if (output_u)
          scatter_nmd_tile<true><<<sg, 128, 0, st>>>(nf, cols_per_frame, stage_frame_base, buckets, orig_b,
            q_count, 0, q_count, dgemm_out.data(), v.active_data(), u.active_data());
        else
          scatter_nmd_tile<false><<<sg, 128, 0, st>>>(nf, cols_per_frame, stage_frame_base, buckets, orig_b,
            q_count, 0, q_count, dgemm_out.data(), v.active_data(), nullptr);
        GPU_CHECK_KERNEL
      } else {
        for (int q0 = 0; q0 < q_count; q0 += q_tile) {
          const int qc = std::min(q_tile, q_count - q0);
          phase_table_bucket_colmajor<<<dim3((sz + 127) / 128, qc), 128, 0, st>>>(
            sz, bucket_offset_h[nb], q0, qc,
            site_rx.data(), site_ry.data(), site_rz.data(), wave.data(), phi_all.data());
          GPU_CHECK_KERNEL
          if (cublasDgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, 2 * qc, n_cols, sz,
                          &one, phi_all.data(), sz, M_b, sz, &zero, dgemm_out.data(), 2 * qc) != CUBLAS_STATUS_SUCCESS)
            PRINT_INPUT_ERROR("Slab NMD tiled DGEMM failed.");
          const dim3 sg((qc + 127) / 128, nf);
          if (output_u)
            scatter_nmd_tile<true><<<sg, 128, 0, st>>>(nf, cols_per_frame, stage_frame_base, buckets, orig_b,
              q_count, q0, qc, dgemm_out.data(), v.active_data(), u.active_data());
          else
            scatter_nmd_tile<false><<<sg, 128, 0, st>>>(nf, cols_per_frame, stage_frame_base, buckets, orig_b,
              q_count, q0, qc, dgemm_out.data(), v.active_data(), nullptr);
          GPU_CHECK_KERNEL
        }
      }
    }
    if (st) {
      CHECK(cudaEventRecord(stage_done[slot], st));
      stage_pending[slot] = true;
    }
    staged_frames = 0;
    stage_slot ^= 1;
    stage_frame_base += nf;
    if (flush_after) {
      CompactWriter& w = *ensure_writer();
      v.flush_async(w, used, end_step, st);
      if (output_u) u.flush_async(w, used, end_step, st);
      used = 0;
      stage_frame_base = 0;
    }
  }
#endif

  void end_of_step(int runs, int step, int, int, double, double, Integrate&, Box& box,
                   std::vector<Group>&, GPU_Vector<double>&, Atom& atom, Force&) override
  {
    if ((step + 1) % interval) return;
    CompactWriter& w = *ensure_writer();
    if (micro) {
      gather_slab<<<(ids.size() + 127) / 128, 128>>>(int(ids.size()), ids.data(), atom.number_of_atoms,
        atom.position_per_atom.data(), atom.velocity_per_atom.data(), atom.force_per_atom.data(),
        trajectory.active_data() + static_cast<size_t>(used) * trajectory.width);
      GPU_CHECK_KERNEL
      if (++used == capacity || runs - step - 1 < interval) {
#ifndef USE_HIP
        cudaStream_t st = stats_stream ? static_cast<cudaStream_t>(stats_stream) : 0;
        if (st) {
          CHECK(cudaEventRecord(micro_event, 0));
          CHECK(cudaStreamWaitEvent(st, micro_event, 0));
        }
        trajectory.flush_async(w, used, step, st);
#else
        trajectory.flush_sync(w, used, step);
#endif
        used = 0;
      }
      return;
    }
#ifndef USE_HIP
    if (staged_frames == 0 && stage_pending[stage_slot] && stats_stream) {
      CHECK(cudaStreamWaitEvent(0, stage_done[stage_slot], 0));
      stage_pending[stage_slot] = false;
    }
    const double inv_hx = 1.0 / box.cpu_h[0], inv_hy = 1.0 / box.cpu_h[4], inv_hz = 1.0 / box.cpu_h[8];
    const int gblocks = (n_sel + 255) / 256;
    if (output_u)
      gather_slab_vu_soa<true><<<gblocks, 256>>>(n_sel, atom.number_of_atoms, cols_per_frame, staged_frames,
        box, inv_hx, inv_hy, inv_hz, bucket_id_of_site.data(), site_local_idx.data(),
        stage_bucket_offset.data(), stage_bucket_ld.data(), site_ids.data(),
        site_wv.data(), site_wu.data(), site_rx.data(), site_ry.data(), site_rz.data(),
        atom.position_per_atom.data(), atom.velocity_per_atom.data(), vu_stage[stage_slot].data());
    else
      gather_slab_vu_soa<false><<<gblocks, 256>>>(n_sel, atom.number_of_atoms, cols_per_frame, staged_frames,
        box, inv_hx, inv_hy, inv_hz, bucket_id_of_site.data(), site_local_idx.data(),
        stage_bucket_offset.data(), stage_bucket_ld.data(), site_ids.data(),
        site_wv.data(), nullptr, nullptr, nullptr, nullptr,
        nullptr, atom.velocity_per_atom.data(), vu_stage[stage_slot].data());
    GPU_CHECK_KERNEL
    ++staged_frames;
    ++used;
    const bool flush_now = (used == capacity) || (runs - step - 1 < interval);
    if (staged_frames == batch_frames || flush_now) {
      submit_stage(step, flush_now);
    }
#else
    const dim3 grid(buckets, q_count);
    auto* out = v.active_data() + static_cast<size_t>(used) * v.width;
    const double inv_hx = 1.0 / box.cpu_h[0], inv_hy = 1.0 / box.cpu_h[4], inv_hz = 1.0 / box.cpu_h[8];
    if (output_u)
      project_soa_hip<true><<<grid, 128>>>(atom.number_of_atoms, box, inv_hx, inv_hy, inv_hz,
        offsets.data(), site_ids.data(), site_wv.data(), site_wu.data(),
        site_rx.data(), site_ry.data(), site_rz.data(), wave.data(),
        atom.position_per_atom.data(), atom.velocity_per_atom.data(), out, u.active_data() + static_cast<size_t>(used) * v.width);
    else
      project_soa_hip<false><<<grid, 128>>>(atom.number_of_atoms, box, inv_hx, inv_hy, inv_hz,
        offsets.data(), site_ids.data(), site_wv.data(), nullptr,
        site_rx.data(), site_ry.data(), site_rz.data(), wave.data(),
        nullptr, atom.velocity_per_atom.data(), out, nullptr);
    GPU_CHECK_KERNEL
    if (++used == capacity || runs - step - 1 < interval) {
      v.flush_sync(w, used, step);
      if (output_u) u.flush_sync(w, used, step);
      used = 0;
    }
#endif
  }

  void post_run(Atom&, Box&, Integrate&, int, double, double) override
  {
#ifndef USE_HIP
    if (stats_stream) {
      CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stats_stream)));
      stats_stream = nullptr;
    }
#endif
    if (!writer) return;
    if (micro) {
      trajectory.finish(*writer);
    } else {
      v.finish(*writer);
      if (output_u) u.finish(*writer);
    }
  }
};
} // namespace

void set_slab_shared_resources(Action* action, CompactWriter* writer, void* stats_stream)
{
  auto* target = dynamic_cast<SlabSharedTarget*>(action);
  if (!target) return;
  if (writer) target->writer = writer;
  if (stats_stream) target->stats_stream = stats_stream;
}

std::unique_ptr<Action> slab_action(const Tokens& t, const std::string& dir, int first, int n,
                                    CompactWriter* shared_writer, void* stats_stream)
{
  if (t[0] == "compute_local_flux_series")
    return std::unique_ptr<Action>(new Fields(t, dir, first, n, nullptr, shared_writer, stats_stream));
  return std::unique_ptr<Action>(new SlabDynamics(t, dir, first, n, shared_writer, stats_stream));
}

std::unique_ptr<Action> stress_action(const Tokens& t, std::shared_ptr<InterfaceGeometry> geo,
                                      const std::string& dir, int first,
                                      CompactWriter* shared_writer, void* stats_stream)
{
  return std::unique_ptr<Action>(new Fields(t, dir, first, 0, geo, shared_writer, stats_stream));
}
