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
Spectral heat current (SHC) calculations. Reference:
[1] Z. Fan, H. Dong, A. Harju, T. Ala-Nissila, Homogeneous nonequilibrium
molecular dynamics method for heat transport and spectral decomposition
with many-body potentials, Phys. Rev. B 99, 064308 (2019).
------------------------------------------------------------------------------*/

#include "model/group.cuh"
#include "force/force.cuh"
#include "parse_utilities.cuh"
#include "shc.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/read_file.cuh"
#include "utilities/batch_diagnostics.cuh"
#include <algorithm>

const int BLOCK_SIZE_SHC = 128;
const int SHC_ORIGIN_BLOCK = 32;
const int SHC_DIRECT_ORIGINS = 4;

struct SHC::LaneGroup {
  int interval, nc, size, origins = 0, pending = 0, last = 0, frames, block, shift;
  bool blocked;
  int claimed_step = -1;
  std::vector<int> lanes, starts, directions;
  std::vector<HnemdLane> settings;
  GPU_Vector<int> device_starts, device_directions;
  GPU_Vector<double> sx, sy, sz, vx, vy, vz, kin, kon, kip, kop;
  GPU_Vector<float> stress, velocity, products;
};
SHC::~SHC() = default;

void SHC::pre_run(
  const int number_of_steps,
  const double time_step,
  Integrate& integrate,
  std::vector<Group>& group,
  Atom& atom,
  Box& box,
  Force& force)
{
  if (!compute) {
    return;
  }

  batch = box.hnemd_batch;
  if (batch) {
    pre_run_lanes(number_of_steps, atom, box);
    return;
  }
  if (Nc > number_of_steps / sample_interval) {
    PRINT_INPUT_ERROR(
      "The number of SHC correlation steps should not exceed the number of sampled frames.\n");
  }

  num_time_origins = 0;
  if (-1 == group_method) {
    group_size = atom.number_of_atoms;
    group_num = 1;
  } else {
    if (group_id == -1) {
      group_size = atom.number_of_atoms;
      group_num = group[group_method].number;
    } else {
      group_size = group[group_method].cpu_size[group_id];
      group_num = 1;
    }
  }

  const int frames = group_id == -1 ? Nc : Nc + SHC_DIRECT_ORIGINS - 1;
  const size_t history_size = size_t(group_size) * frames;
  vx.resize(history_size);
  vy.resize(history_size);
  vz.resize(history_size);
  sx.resize(history_size);
  sy.resize(history_size);
  sz.resize(history_size);
  ki_negative.resize(Nc * group_num, 0.0);
  ko_negative.resize(Nc * group_num, 0.0);
  ki_positive.resize(Nc * group_num, 0.0);
  ko_positive.resize(Nc * group_num, 0.0);
  ki.resize((Nc * 2 - 1) * group_num);
  ko.resize((Nc * 2 - 1) * group_num);
  ki.assign((Nc * 2 - 1) * group_num, 0.0);
  ko.assign((Nc * 2 - 1) * group_num, 0.0);
  shc_i.resize(size_t(num_omega) * group_num);
  shc_o.resize(size_t(num_omega) * group_num);
  shc_i.assign(size_t(num_omega) * group_num, 0.0);
  shc_o.assign(size_t(num_omega) * group_num, 0.0);
}

static __global__ void gpu_copy_all_shc(
  int n, double* sx, double* sy, double* sz, double* vx, double* vy, double* vz,
  const double* sx_in, const double* sy_in, const double* sz_in,
  const double* vx_in, const double* vy_in, const double* vz_in)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    sx[i] = sx_in[i]; sy[i] = sy_in[i]; sz[i] = sz_in[i];
    vx[i] = vx_in[i]; vy[i] = vy_in[i]; vz[i] = vz_in[i];
  }
}

static __device__ void reduce_shc_pair(
  double a, double b, double c, double d, double* kin, double* kon, double* kip, double* kop)
{
  const int tid = threadIdx.x;
  __shared__ double sums[4][BLOCK_SIZE_SHC];
  sums[0][tid] = a; sums[1][tid] = b;
  sums[2][tid] = c; sums[3][tid] = d;
  __syncthreads();
#ifdef USE_HIP
  for (int stride = BLOCK_SIZE_SHC / 2; stride > 0; stride >>= 1) {
    if (tid < stride)
      for (int j = 0; j < 4; ++j) sums[j][tid] += sums[j][tid + stride];
    __syncthreads();
  }
#else
  for (int stride = BLOCK_SIZE_SHC / 2; stride >= 32; stride >>= 1) {
    if (tid < stride)
      for (int j = 0; j < 4; ++j) sums[j][tid] += sums[j][tid + stride];
    __syncthreads();
  }
  if (tid < 32) {
    double v[4];
    for (int j = 0; j < 4; ++j) v[j] = sums[j][tid];
    for (int stride = 16; stride > 0; stride >>= 1)
      for (int j = 0; j < 4; ++j) v[j] += __shfl_down_sync(0xffffffff, v[j], stride);
    if (tid == 0) for (int j = 0; j < 4; ++j) sums[j][0] = v[j];
  }
#endif
  if (tid == 0) {
    const size_t lag = size_t(blockIdx.y) * gridDim.x + blockIdx.x;
    kin[lag] += sums[0][0]; kon[lag] += sums[1][0];
    kip[lag] += sums[2][0]; kop[lag] += sums[3][0];
  }
}

// Neighboring lags reuse the same history frames. Keep the original FP64 reduction
// tree for each origin and add the results in chronological order.
template<int Origins = 1>
static __global__ void gpu_find_k_pair(
  int n, int frames, int current,
  const double* sx, const double* sy, const double* sz,
  const double* vx, const double* vy, const double* vz,
  double* kin, double* kon, double* kip, double* kop)
{
  const size_t base = size_t(blockIdx.y) * n * frames;
  double a[Origins] = {}, b[Origins] = {}, c[Origins] = {}, d[Origins] = {};
  for (int i = threadIdx.x; i < n; i += BLOCK_SIZE_SHC) {
    #pragma unroll
    for (int j = 0; j < Origins; ++j) {
      int t = current - (Origins - 1) + j;
      if (t < 0) t += frames;
      const int f = t - int(blockIdx.x);
      const size_t now = base + size_t(t) * n + i;
      const size_t past = base + size_t(f < 0 ? f + frames : f) * n + i;
      a[j] += sx[now] * vx[past] + sy[now] * vy[past];
      b[j] += sz[now] * vz[past];
      c[j] += vx[now] * sx[past] + vy[now] * sy[past];
      d[j] += vz[now] * sz[past];
    }
  }
  #pragma unroll
  for (int j = 0; j < Origins; ++j) {
    if (j) __syncthreads();
    reduce_shc_pair(a[j], b[j], c[j], d[j], kin, kon, kip, kop);
  }
}

static __global__ void gpu_accumulate_block_shc(
  int nc, int history_frames, int origins, int origin_start, size_t plane, const float* products,
  double* kin, double* kon, double* kip, double* kop)
{
  const int lag = blockIdx.x * blockDim.x + threadIdx.x;
  if (lag >= nc) return;
  const int lane = blockIdx.y;
  products += size_t(lane) * 4 * plane;
  double sums[4] = {0.0, 0.0, 0.0, 0.0};
  for (int origin = 0; origin < origins; ++origin) {
    const size_t index = size_t(origin) * history_frames + (origin_start + origin + history_frames - lag) % history_frames;
    for (int k = 0; k < 4; ++k) sums[k] += double(products[size_t(k) * plane + index]);
  }
  const size_t index = size_t(lane) * nc + lag;
  kin[index] += sums[0]; kon[index] += sums[1];
  kip[index] += sums[2]; kop[index] += sums[3];
}

static __global__ void gpu_copy_lane_group(
  int total, int n, int frames, int frame, const int* starts, const int* directions,
  const double* virial, const double* velocity, const WpeBatchPointers* wpe, double* sx, double* sy, double* sz,
  double* vx, double* vy, double* vz, float* stress, float* velocities, bool blocked)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x, lane = blockIdx.y;
  if (i >= n) return;
  const int tensor[3][3] = {{0, 3, 4}, {6, 1, 5}, {7, 8, 2}};
  const size_t source = size_t(starts[lane]) + i;
  const int direction = directions[lane];
  const double* lane_virial = wpe ? wpe[starts[lane] / n].virial : virial;
  const size_t virial_source = wpe ? size_t(i) : source;
  const int virial_stride = wpe ? n : total;
  if (blocked) {
    const size_t target = size_t(lane) * 3 * n * frames + size_t(frame) * 3 * n + i;
    for (int c = 0; c < 3; ++c) {
      stress[target + size_t(c) * n] = float(lane_virial[size_t(tensor[direction][c]) * virial_stride + virial_source]);
      velocities[target + size_t(c) * n] = float(velocity[size_t(c) * total + source]);
    }
  } else {
    const size_t target = size_t(lane) * n * frames + size_t(frame) * n + i;
    sx[target] = lane_virial[size_t(tensor[direction][0]) * virial_stride + virial_source];
    sy[target] = lane_virial[size_t(tensor[direction][1]) * virial_stride + virial_source];
    sz[target] = lane_virial[size_t(tensor[direction][2]) * virial_stride + virial_source];
    vx[target] = velocity[source];
    vy[target] = velocity[size_t(total) + source];
    vz[target] = velocity[size_t(total) * 2 + source];
  }
}

void SHC::pre_run_lanes(int steps, Atom& atom, Box& box)
{
  if (group_method != -1 || (!atom.hnemd_lanes.empty() &&
      atom.hnemd_lanes.size() != size_t(box.batch_count)) ||
      atom.batch_outputs.size() != size_t(box.batch_count) || box.batch_count < 1 ||
      ((box.batch_lane_offsets_host == nullptr) != (box.batch_lane_offsets_device == nullptr)))
    PRINT_INPUT_ERROR("Invalid SHC batch metadata.");
  lane_groups.clear();
  const int total = atom.number_of_atoms;
  if (!box.batch_lane_offsets_host && total % box.batch_count != 0)
    PRINT_INPUT_ERROR("Invalid SHC batch lane offsets.");
  for (int lane = 0; lane < box.batch_count; ++lane) {
    const int start = box.batch_lane_offsets_host ? box.batch_lane_offsets_host[lane] : lane * (total / box.batch_count);
    const int end = box.batch_lane_offsets_host ? box.batch_lane_offsets_host[lane + 1] : (lane + 1) * (total / box.batch_count);
    if (start < 0 || end <= start || end > total || (lane == 0 && start != 0) ||
        (lane == box.batch_count - 1 && end != total)) PRINT_INPUT_ERROR("Invalid SHC batch lane offsets.");
    HnemdLane cfg;
    if (atom.hnemd_lanes.empty()) {
      cfg.sample_interval = sample_interval;
      cfg.Nc = Nc;
      cfg.shc_direction = lane % 3;
      cfg.num_omega = num_omega;
      cfg.max_omega = max_omega;
    } else {
      cfg = atom.hnemd_lanes[lane];
    }
    if (!cfg.sample_interval) continue;
    if (cfg.sample_interval < 1 || cfg.sample_interval > 50 || cfg.Nc < 100 || cfg.Nc > 1000 ||
        cfg.shc_direction < 0 || cfg.shc_direction > 2 || cfg.num_omega < 0 || cfg.max_omega <= 0 ||
        cfg.Nc > steps / cfg.sample_interval) PRINT_INPUT_ERROR("Invalid SHC lane parameters or insufficient frames.");
    LaneGroup* g = nullptr;
    for (auto& entry : lane_groups)
      if (entry->interval == cfg.sample_interval && entry->nc == cfg.Nc && entry->size == end - start) {
        g = entry.get();
        break;
      }
    if (!g) {
      lane_groups.emplace_back(new LaneGroup);
      g = lane_groups.back().get();
      g->interval = cfg.sample_interval;
      g->nc = cfg.Nc;
      g->size = end - start;
    }
    g->lanes.push_back(lane);
    g->starts.push_back(start);
    g->directions.push_back(cfg.shc_direction);
    g->settings.push_back(cfg);
  }
  for (auto& entry : lane_groups) {
    auto& g = *entry;
    const int count = int(g.lanes.size());
    g.device_starts.resize(count);
    g.device_starts.copy_from_host(g.starts.data());
    g.device_directions.resize(count);
    g.device_directions.copy_from_host(g.directions.data());
    g.kin.resize(size_t(g.nc) * count, 0.0);
    g.kon.resize(size_t(g.nc) * count, 0.0);
    g.kip.resize(size_t(g.nc) * count, 0.0);
    g.kop.resize(size_t(g.nc) * count, 0.0);
    // Larger blocks amortize history reads for long correlations. The shift keeps origins contiguous.
    const int available = steps / g.interval - g.nc + 1;
    g.block = g.nc >= 512 && available >= 128 ? 128 : SHC_ORIGIN_BLOCK;
    g.blocked = available >= SHC_ORIGIN_BLOCK;
    g.frames = g.blocked ? ((g.nc + g.block - 2) / g.block + 1) * g.block : g.nc;
    g.shift = g.blocked ? g.frames - g.block - (g.nc - 1) : 0;
    const size_t history = size_t(count) * g.size * g.frames;
    if (g.blocked) {
      g.stress.resize(3 * history, 0.0f);
      g.velocity.resize(3 * history, 0.0f);
      g.products.resize(size_t(count) * 4 * g.frames * g.block);
      if (!blas_created) {
        if (gpublasCreate(&blas_handle) != GPUBLAS_STATUS_SUCCESS)
          PRINT_INPUT_ERROR("Could not create SHC BLAS handle.");
#ifndef USE_HIP
#if CUDART_VERSION >= 11000
        if (cublasSetMathMode(blas_handle, CUBLAS_PEDANTIC_MATH) != CUBLAS_STATUS_SUCCESS)
#else
        if (cublasSetMathMode(blas_handle, CUBLAS_DEFAULT_MATH) != CUBLAS_STATUS_SUCCESS)
#endif
          PRINT_INPUT_ERROR("Could not set SHC BLAS precision.");
#endif
        blas_created = true;
      }
      printf("    SHC batch correlation: FP32 blocked GEMM, FP64 accumulation, block %d, history %d, %d equal-sized lanes.\n",
        g.block, g.frames, count);
    } else {
      printf("    SHC batch correlation: FP64 direct, %d equal-sized lanes.\n", count);
      g.sx.resize(history);
      g.sy.resize(history);
      g.sz.resize(history);
      g.vx.resize(history);
      g.vy.resize(history);
      g.vz.resize(history);
    }
  }
  const bool mixed = lane_groups.size() != 1 || int(lane_groups[0]->lanes.size()) != box.batch_count;
  const bool blocked = std::any_of(lane_groups.begin(), lane_groups.end(),
    [](const std::unique_ptr<LaneGroup>& g) { return g->blocked; });
  if (mixed && blocked) {
    std::vector<ShcLaneDescriptor> descriptors(box.batch_count);
    for (auto& entry : lane_groups) {
      auto& g = *entry;
      if (!g.blocked) continue;
      for (size_t i = 0; i < g.lanes.size(); ++i) {
        auto& d = descriptors[g.lanes[i]];
        d.stress = g.stress.data() + i * size_t(3) * g.size * g.frames;
        d.velocity = g.velocity.data() + i * size_t(3) * g.size * g.frames;
        d.direction = g.directions[i]; d.interval = g.interval;
        d.shift = g.shift; d.frames = g.frames;
      }
    }
    lane_descriptors.resize(descriptors.size());
    lane_descriptors.copy_from_host(descriptors.data());
  }
}

void SHC::flush_lane_group(LaneGroup& g)
{
  const int origins = g.pending;
  if (!origins) return;
  const int first = g.last - origins + 1;
  const int origin_start = (first + g.shift) % g.frames;
  const int n = g.size, count = int(g.lanes.size());
  const size_t plane = size_t(g.frames) * g.block;
  const long long input_stride = static_cast<long long>(3) * n * g.frames;
  const long long result_stride = static_cast<long long>(4) * plane;
  const float alpha = 1.0f, beta = 0.0f;
  for (int k = 0; k < 4; ++k) {
    const bool out = k % 2 != 0, positive = k >= 2;
    const int offset = out ? 2 * n : 0, components = out ? n : 2 * n;
    const float* a = (positive ? g.stress.data() : g.velocity.data()) + offset;
    const float* b = (positive ? g.velocity.data() : g.stress.data()) + size_t(origin_start) * 3 * n + offset;
    float* result = g.products.data() + size_t(k) * plane;
    if (gpublasSgemmStridedBatched(blas_handle, GPUBLAS_OP_T, GPUBLAS_OP_N,
          g.frames, origins, components, &alpha, a, 3 * n, input_stride, b, 3 * n,
          input_stride, &beta, result, g.frames, result_stride, count) != GPUBLAS_STATUS_SUCCESS)
      PRINT_INPUT_ERROR("SHC blocked batched correlation GEMM failed.");
  }
  gpu_accumulate_block_shc<<<dim3((g.nc - 1) / BLOCK_SIZE_SHC + 1, count), BLOCK_SIZE_SHC>>>(
    g.nc, g.frames, origins, origin_start, plane, g.products.data(), g.kin.data(), g.kon.data(), g.kip.data(), g.kop.data());
  GPU_CHECK_KERNEL
  g.pending = 0;
}

ShcLaneFrame SHC::claim_lane_frame(int step, int lane_count)
{
  if (!compute || !batch || lane_groups.empty()) return {};
  if (lane_groups.size() != 1 || int(lane_groups[0]->lanes.size()) != lane_count) {
    bool active = false;
    for (auto& entry : lane_groups) {
      auto& group = *entry;
      if (group.blocked && (step + 1) % group.interval == 0) {
        group.claimed_step = step;
        active = true;
      }
    }
    ShcLaneFrame frame;
    if (active) frame.lanes = lane_descriptors.data();
    return frame;
  }
  auto& g = *lane_groups[0];
  if (!g.blocked || (step + 1) % g.interval) return {};
  const size_t offset = size_t((step / g.interval + g.shift) % g.frames) * 3 * g.size;
  g.claimed_step = step;
  ShcLaneFrame frame;
  frame.stress = g.stress.data() + offset;
  frame.velocity = g.velocity.data() + offset;
  frame.directions = g.device_directions.data();
  frame.lane_stride = size_t(3) * g.size * g.frames;
  return frame;
}

void SHC::step_lanes(int step, Atom& atom, Force& force)
{
  for (auto& entry : lane_groups) {
    auto& g = *entry;
    if ((step + 1) % g.interval) continue;
    const int sample = step / g.interval, count = int(g.lanes.size());
    if (g.claimed_step != step) {
      gpu_copy_lane_group<<<dim3((g.size - 1) / BLOCK_SIZE_SHC + 1, count), BLOCK_SIZE_SHC>>>(
        atom.number_of_atoms, g.size, g.frames,
        (sample + g.shift) % g.frames,
        g.device_starts.data(), g.device_directions.data(),
        atom.virial_per_atom.data(), atom.velocity_per_atom.data(), force.hnemd_wpe_lanes(),
        g.blocked ? nullptr : g.sx.data(), g.blocked ? nullptr : g.sy.data(), g.blocked ? nullptr : g.sz.data(),
        g.blocked ? nullptr : g.vx.data(), g.blocked ? nullptr : g.vy.data(), g.blocked ? nullptr : g.vz.data(),
        g.blocked ? g.stress.data() : nullptr, g.blocked ? g.velocity.data() : nullptr, g.blocked);
      GPU_CHECK_KERNEL
    }
    if (sample < g.nc - 1) continue;
    ++g.origins;
    if (g.blocked) {
      ++g.pending;
      g.last = sample;
      if (g.pending == g.block) flush_lane_group(g);
    } else {
      gpu_find_k_pair<<<dim3(g.nc, count), BLOCK_SIZE_SHC>>>(g.size, g.nc, sample % g.nc,
        g.sx.data(), g.sy.data(), g.sz.data(), g.vx.data(), g.vy.data(), g.vz.data(),
        g.kin.data(), g.kon.data(), g.kip.data(), g.kop.data());
      GPU_CHECK_KERNEL
    }
  }
}


void SHC::post_run_lanes(Atom& atom, Box& box, double time_step)
{
  for (auto& entry : lane_groups) {
    auto& g = *entry;
    if (g.blocked) {
      flush_lane_group(g);
    }
    const size_t count = g.lanes.size(), terms = size_t(g.nc) * count;
    std::vector<double> kin(terms), kon(terms), kip(terms), kop(terms);
    g.kin.copy_to_host(kin.data());
    g.kon.copy_to_host(kon.data());
    g.kip.copy_to_host(kip.data());
    g.kop.copy_to_host(kop.data());
    const double scalar = 1000.0 / TIME_UNIT_CONVERSION / g.origins;
    const double dt = time_step * g.interval * TIME_UNIT_CONVERSION / 1000.0;
    // Reuse the cosine grid across directions with the same sampling and spectrum.
    // Bound host storage for unusually dense frequency grids.
    const auto& grid = g.settings.front();
    std::vector<double> cosines;
    if (count > 1 && grid.num_omega > 0 && size_t(grid.num_omega) * g.nc <= 1024 * 1024) {
      const double dw = grid.max_omega / grid.num_omega;
      cosines.resize(size_t(grid.num_omega) * g.nc);
      for (int w = 0; w < grid.num_omega; ++w)
        for (int lag = 1; lag < g.nc; ++lag)
          cosines[size_t(w) * g.nc + lag] = cos((w + 1) * dw * lag * dt);
    }
    for (size_t j = 0; j < count; ++j) {
      const int lane = g.lanes[j];
      const auto& cfg = g.settings[j];
      const double dw = cfg.num_omega ? cfg.max_omega / cfg.num_omega : 0.0;
      const bool cached = !cosines.empty() && cfg.num_omega == grid.num_omega &&
                          cfg.max_omega == grid.max_omega;
      std::vector<double> ki(2 * g.nc - 1), ko(2 * g.nc - 1);
      for (int lag = 0; lag < g.nc; ++lag) {
        const size_t at = j * g.nc + lag;
        const double window = (cos(PI * lag / g.nc) + 1.0) * 0.5;
        ki[g.nc - 1 + lag] = kip[at] * scalar * window;
        ko[g.nc - 1 + lag] = kop[at] * scalar * window;
        if (lag) {
          ki[g.nc - 1 - lag] = kin[at] * scalar * window;
          ko[g.nc - 1 - lag] = kon[at] * scalar * window;
        }
      }
      const std::string filename = hnemd_output_path(atom.batch_outputs[lane], "shc");
      FILE* fid = my_fopen(filename.c_str(), "a");
      fprintf(fid, "# compute_shc %d %d %d %d %g\n", g.interval, g.nc, cfg.shc_direction, cfg.num_omega, cfg.max_omega);
      fprintf(fid, "# format_version 1\n# num_atoms %d\n", g.size);
      const Box& output_box = box.batch_boxes_host ? box.batch_boxes_host[lane] : box;
      fprintf(fid, "# cell %.10e %.10e %.10e %.10e %.10e %.10e %.10e %.10e %.10e\n",
        output_box.cpu_h[0], output_box.cpu_h[3], output_box.cpu_h[6], output_box.cpu_h[1],
        output_box.cpu_h[4], output_box.cpu_h[7], output_box.cpu_h[2], output_box.cpu_h[5], output_box.cpu_h[8]);
      fprintf(fid, "# dt_output %.10e ps\n# num_correlation_rows %d\n# num_frequency_rows %d\n",
        dt, 2 * g.nc - 1, cfg.num_omega);
      fprintf(fid, "# columns_correlation time_ps ki ko\n# columns_shc omega_rad_per_ps shc_i shc_o\n");
      for (int t = 0; t < 2 * g.nc - 1; ++t)
        fprintf(fid, "%g %g %g\n", (t + 1 - g.nc) * dt, ki[t], ko[t]);
      for (int w = 0; w < cfg.num_omega; ++w) {
        double si = ki[g.nc - 1];
        double so = ko[g.nc - 1];
        for (int lag = 1; lag < g.nc; ++lag) {
          const double c = cached ? cosines[size_t(w) * g.nc + lag] : cos((w + 1) * dw * lag * dt);
          si += (ki[g.nc - 1 - lag] + ki[g.nc - 1 + lag]) * c;
          so += (ko[g.nc - 1 - lag] + ko[g.nc - 1 + lag]) * c;
        }
        fprintf(fid, "%g %g %g\n", (w + 1) * dw, si * 2.0 * dt, so * 2.0 * dt);
      }
      const bool failed = ferror(fid) != 0;
      if (fclose(fid) != 0 || failed) PRINT_INPUT_ERROR("Failed to write SHC output.");
    }
  }
  lane_groups.clear();
  if (blas_created) {
    if (gpublasDestroy(blas_handle) != GPUBLAS_STATUS_SUCCESS)
      PRINT_INPUT_ERROR("Could not destroy SHC BLAS handle.");
    blas_created = false;
  }
}

static __global__ void gpu_copy_data(
  const int group_size,
  const int offset,
  const int* g_group_contents,
  double* g_sx_o,
  double* g_sy_o,
  double* g_sz_o,
  double* g_vx_o,
  double* g_vy_o,
  double* g_vz_o,
  const double* g_sx_i,
  const double* g_sy_i,
  const double* g_sz_i,
  const double* g_vx_i,
  const double* g_vy_i,
  const double* g_vz_i)
{
  int n = threadIdx.x + blockIdx.x * blockDim.x;

  if (n < group_size) {
    int m = g_group_contents[offset + n];
    g_sx_o[n] = g_sx_i[m];
    g_sy_o[n] = g_sy_i[m];
    g_sz_o[n] = g_sz_i[m];
    g_vx_o[n] = g_vx_i[m];
    g_vy_o[n] = g_vy_i[m];
    g_vz_o[n] = g_vz_i[m];
  }
}

void SHC::end_of_step(
  const int number_of_steps,
  int step,
  const int fixed_group,
  const int move_group,
  const double global_time,
  const double temperature,
  Integrate& integrate,
  Box& box,
  std::vector<Group>& group,
  GPU_Vector<double>& thermo,
  Atom& atom,
  Force& force)
{
  if (!compute) {
    return;
  }
  if (batch) {
    step_lanes(step, atom, force);
    return;
  }
  if ((step + 1) % sample_interval != 0) {
    return;
  }
  int sample_step = step / sample_interval; // 0, 1, ..., Nc-1, Nc, Nc+1, ...
  const int frames = group_id == -1 ? Nc : Nc + SHC_DIRECT_ORIGINS - 1;
  const int correlation_step = sample_step % frames;
  const size_t offset = size_t(correlation_step) * group_size;

  const int N = atom.number_of_atoms;
  const int tensor[3][3] = {0, 3, 4, 6, 1, 5, 7, 8, 2};
  const double* sx_tmp = atom.virial_per_atom.data() + N * tensor[direction][0];
  const double* sy_tmp = atom.virial_per_atom.data() + N * tensor[direction][1];
  const double* sz_tmp = atom.virial_per_atom.data() + N * tensor[direction][2];
  const double* vx_tmp = atom.velocity_per_atom.data();
  const double* vy_tmp = atom.velocity_per_atom.data() + N;
  const double* vz_tmp = atom.velocity_per_atom.data() + N * 2;

  if (-1 == group_method) {
    gpu_copy_all_shc<<<(N - 1) / BLOCK_SIZE_SHC + 1, BLOCK_SIZE_SHC>>>(
      N, sx.data() + offset, sy.data() + offset, sz.data() + offset,
      vx.data() + offset, vy.data() + offset, vz.data() + offset,
      sx_tmp, sy_tmp, sz_tmp, vx_tmp, vy_tmp, vz_tmp);
    GPU_CHECK_KERNEL
  } else {
    if (group_id == -1) {
      for (int n = 1; n < group_num; ++n) {
        int offset_s = Nc * group[group_method].cpu_size_sum[n] +
                       correlation_step * group[group_method].cpu_size[n];
        gpu_copy_data<<<
          (group[group_method].cpu_size[n] - 1) / BLOCK_SIZE_SHC + 1,
          BLOCK_SIZE_SHC>>>(
          group[group_method].cpu_size[n],
          group[group_method].cpu_size_sum[n],
          group[group_method].contents.data(),
          sx.data() + offset_s,
          sy.data() + offset_s,
          sz.data() + offset_s,
          vx.data() + offset_s,
          vy.data() + offset_s,
          vz.data() + offset_s,
          sx_tmp,
          sy_tmp,
          sz_tmp,
          vx_tmp,
          vy_tmp,
          vz_tmp);
        GPU_CHECK_KERNEL
      }
    } else {
      gpu_copy_data<<<(group_size - 1) / BLOCK_SIZE_SHC + 1, BLOCK_SIZE_SHC>>>(
        group_size,
        group[group_method].cpu_size_sum[group_id],
        group[group_method].contents.data(),
        sx.data() + offset,
        sy.data() + offset,
        sz.data() + offset,
        vx.data() + offset,
        vy.data() + offset,
        vz.data() + offset,
        sx_tmp,
        sy_tmp,
        sz_tmp,
        vx_tmp,
        vy_tmp,
        vz_tmp);
    }
    GPU_CHECK_KERNEL
  }

  if (sample_step >= Nc - 1) {
    ++num_time_origins;

    if (group_id == -1) {
      for (int n = 1; n < group_num; ++n) {
        int offset_s = Nc * group[group_method].cpu_size_sum[n];
        gpu_find_k_pair<<<Nc, BLOCK_SIZE_SHC>>>(
          group[group_method].cpu_size[n], Nc, correlation_step,
          sx.data() + offset_s, sy.data() + offset_s, sz.data() + offset_s,
          vx.data() + offset_s, vy.data() + offset_s, vz.data() + offset_s,
          ki_negative.data() + Nc * n, ko_negative.data() + Nc * n,
          ki_positive.data() + Nc * n, ko_positive.data() + Nc * n);
        GPU_CHECK_KERNEL
      }
    } else if (num_time_origins <=
               (number_of_steps / sample_interval - Nc + 1) / SHC_DIRECT_ORIGINS * SHC_DIRECT_ORIGINS) {
      if (num_time_origins % SHC_DIRECT_ORIGINS) return;
      gpu_find_k_pair<SHC_DIRECT_ORIGINS><<<Nc, BLOCK_SIZE_SHC>>>(
        group_size, frames, correlation_step,
        sx.data(), sy.data(), sz.data(), vx.data(), vy.data(), vz.data(),
        ki_negative.data(), ko_negative.data(), ki_positive.data(), ko_positive.data());
      GPU_CHECK_KERNEL
    } else {
      gpu_find_k_pair<<<Nc, BLOCK_SIZE_SHC>>>(
        group_size, frames, correlation_step,
        sx.data(), sy.data(), sz.data(), vx.data(), vy.data(), vz.data(),
        ki_negative.data(), ko_negative.data(), ki_positive.data(), ko_positive.data());
      GPU_CHECK_KERNEL
    }
  }
}

void SHC::average_k()
{
  std::vector<double> ki_negative_cpu(Nc * group_num);
  std::vector<double> ko_negative_cpu(Nc * group_num);
  std::vector<double> ki_positive_cpu(Nc * group_num);
  std::vector<double> ko_positive_cpu(Nc * group_num);
  ki_negative.copy_to_host(ki_negative_cpu.data());
  ko_negative.copy_to_host(ko_negative_cpu.data());
  ki_positive.copy_to_host(ki_positive_cpu.data());
  ko_positive.copy_to_host(ko_positive_cpu.data());

  const double scalar = 1000.0 / TIME_UNIT_CONVERSION / num_time_origins;
  for (int n = group_id == -1 ? 1 : 0; n < group_num; ++n) {
    const int offset_k = (Nc * 2 - 1) * n;
    const int offset_n = Nc * n;
    for (int nc = 0; nc < Nc - 1; ++nc) {
      ki[nc + offset_k] = ki_negative_cpu[Nc - nc - 1 + offset_n] * scalar;
      ko[nc + offset_k] = ko_negative_cpu[Nc - nc - 1 + offset_n] * scalar;
    }
    for (int nc = 0; nc < Nc; ++nc) {
      ki[nc + Nc - 1 + offset_k] = ki_positive_cpu[nc + offset_n] * scalar;
      ko[nc + Nc - 1 + offset_k] = ko_positive_cpu[nc + offset_n] * scalar;
    }
  }
}

void SHC::find_shc(const double dt_in_ps, const double d_omega)
{
  std::vector<double> cosines(Nc);
  for (int n = group_id == -1 ? 1 : 0; n < group_num; ++n) {
    const int offset_k = (Nc * 2 - 1) * n;
    for (int nc = 0; nc < Nc * 2 - 1; ++nc) {
      const double hann_window = (cos(PI * (nc + 1 - Nc) / Nc) + 1.0) * 0.5;
      ki[nc + offset_k] *= hann_window;
      ko[nc + offset_k] *= hann_window;
    }
    const size_t offset_s = size_t(num_omega) * n;
    for (int nw = 0; nw < num_omega; ++nw) {
      const double omega = (nw + 1) * d_omega;
      for (int lag = 0; lag < Nc; ++lag)
        cosines[lag] = cos(omega * (lag * dt_in_ps));
      for (int nc = 0; nc < Nc * 2 - 1; nc++) {
        const double cos_factor = cosines[std::abs(nc + 1 - Nc)];
        shc_i[nw + offset_s] += ki[nc + offset_k] * cos_factor;
        shc_o[nw + offset_s] += ko[nc + offset_k] * cos_factor;
      }
      shc_i[nw + offset_s] *= 2.0 * dt_in_ps;
      shc_o[nw + offset_s] *= 2.0 * dt_in_ps;
    }
  }
}

void SHC::post_run(
  Atom& atom,
  Box& box,
  Integrate& integrate,
  const int number_of_steps,
  const double time_step,
  const double temperature)
{
  if (!compute) {
    return;
  }

  if (batch) {
    post_run_lanes(atom, box, time_step);
    compute = 0;
    group_method = -1;
    return;
  }
  const double dt_in_ps = time_step * sample_interval * TIME_UNIT_CONVERSION / 1000.0;
  const double d_omega = num_omega ? max_omega / num_omega : 0.0;

  average_k();
  find_shc(dt_in_ps, d_omega);
  {
    const int lane = 0;
    FILE* fid = my_fopen("shc.out", "a");
    fprintf(fid, "# compute_shc %d %d %d %d %g", sample_interval, Nc, direction, num_omega, max_omega);
    if (group_method >= 0)
      fprintf(fid, " group %d %d", group_method, group_id);
    fprintf(fid, "\n");
    fprintf(fid, "# format_version 1\n");
    fprintf(fid, "# num_atoms %d\n", atom.number_of_atoms);
    const Box& output_box = box;
    fprintf(
      fid,
      "# cell %.10e %.10e %.10e %.10e %.10e %.10e %.10e %.10e %.10e\n",
      output_box.cpu_h[0], output_box.cpu_h[3], output_box.cpu_h[6],
      output_box.cpu_h[1], output_box.cpu_h[4], output_box.cpu_h[7],
      output_box.cpu_h[2], output_box.cpu_h[5], output_box.cpu_h[8]);
    fprintf(fid, "# dt_output %.10e ps\n", dt_in_ps);
    fprintf(fid, "# num_correlation_rows %d\n", Nc * 2 - 1);
    fprintf(fid, "# num_frequency_rows %d\n", num_omega);
    if (group_id == -1)
      fprintf(fid, "# num_output_groups %d\n", group_num - 1);
    fprintf(fid, "# columns_correlation time_ps ki ko\n");
    fprintf(fid, "# columns_shc omega_THz shc_i shc_o\n");
    const int first = group_id == -1 ? 1 : lane;
    const int limit = group_id == -1 ? group_num : lane + 1;
    for (int n = first; n < limit; ++n) {
      const size_t k = size_t(n) * (2 * Nc - 1);
      const size_t w = size_t(n) * num_omega;
      for (int nc = 0; nc < 2 * Nc - 1; ++nc)
        fprintf(fid, "%g %g %g\n", (nc + 1 - Nc) * dt_in_ps, ki[k + nc], ko[k + nc]);
      for (int nw = 0; nw < num_omega; ++nw)
        fprintf(fid, "%g %g %g\n", (nw + 1) * d_omega, shc_i[w + nw], shc_o[w + nw]);
    }
    const bool write_failed = ferror(fid) != 0;
    if (fclose(fid) != 0 || write_failed) PRINT_INPUT_ERROR("Failed to write SHC output.");
  }

  compute = 0;
  group_method = -1;
}

void SHC::parse(
  const std::vector<std::string>& tokens, const std::vector<Group>& groups)
{
  const int num_param = tokens.size();
  printf("Compute SHC.\n");
  compute = 1;

  if ((num_param != 6) && (num_param != 9)) {
    PRINT_INPUT_ERROR("compute_shc should have 5 or 8 parameters.");
  }

  if (!is_valid_int(tokens[1], &sample_interval)) {
    PRINT_INPUT_ERROR("Sampling interval for SHC should be an integer.");
  }
  if (sample_interval < 1) {
    PRINT_INPUT_ERROR("Sampling interval for SHC should >= 1.");
  }
  if (sample_interval > 50) {
    PRINT_INPUT_ERROR("Sampling interval for SHC should <= 50 (trust me).");
  }
  printf("    sampling interval for SHC is %d.\n", sample_interval);

  if (!is_valid_int(tokens[2], &Nc)) {
    PRINT_INPUT_ERROR("Nc for SHC should be an integer.");
  }
  if (Nc < 100) {
    PRINT_INPUT_ERROR("Nc for SHC should >= 100 (trust me).");
  }
  if (Nc > 1000) {
    PRINT_INPUT_ERROR("Nc for SHC should <= 1000 (trust me).");
  }
  printf("    number of correlation data is %d.\n", Nc);

  if (!is_valid_int(tokens[3], &direction)) {
    PRINT_INPUT_ERROR("direction for SHC should be an integer.");
  }
  if (direction == 0) {
    printf("    transport direction is x.\n");
  } else if (direction == 1) {
    printf("    transport direction is y.\n");
  } else if (direction == 2) {
    printf("    transport direction is z.\n");
  } else {
    PRINT_INPUT_ERROR("Transport direction should be x or y or z.");
  }

  if (!is_valid_int(tokens[4], &num_omega)) {
    PRINT_INPUT_ERROR("num_omega for SHC should be an integer.");
  }
  if (num_omega < 0) {
    PRINT_INPUT_ERROR("num_omega for SHC should >= 0.");
  }
  printf("    num_omega for SHC is %d.\n", num_omega);

  if (!is_valid_real(tokens[5], &max_omega)) {
    PRINT_INPUT_ERROR("max_omega for SHC should be a number.");
  }
  if (max_omega <= 0) {
    PRINT_INPUT_ERROR("max_omega for SHC should > 0.");
  }
  printf("    max_omega for SHC is %g.\n", max_omega);

  for (int k = 6; k < num_param; k++) {
    if (tokens[k] == "group") {
      parse_group(tokens, true, groups, k, group_method, group_id);
    } else {
      PRINT_INPUT_ERROR("Unrecognized argument in compute_shc.\n");
    }
  }

  if (group_id == -1) {
    printf(
      "    compute SHC for all group IDs except for group ID 0 in grouping method %d.\n",
      group_method);
  }
  if (group_id < -1) {
    PRINT_INPUT_ERROR("group ID should >= -1 for computing SHC.");
  }
}

SHC::SHC(
  const std::vector<std::string>& tokens, const std::vector<Group>& groups)
{
  parse(tokens, groups);
  action_name = "compute_shc";
}
