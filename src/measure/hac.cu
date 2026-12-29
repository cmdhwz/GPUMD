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
Calculate the heat current autocorrelation (HAC) function.
------------------------------------------------------------------------------*/

#include "compute_heat.cuh"
#include "hac.cuh"
#include "utilities/common.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/read_file.cuh"
#ifndef USE_HIP
#include <cufft.h>
#endif
#include <algorithm>
#include <vector>
#include <cstdio>

#define NUM_OF_HEAT_COMPONENTS 5
#define DIM 3

// Allocate memory for recording heat current data
void HAC::pre_run(
  const int number_of_steps,
  const double time_step,
  Integrate& integrate,
  std::vector<Group>& group,
  Atom& atom,
  Box& box,
  Force& force)
{
  if (compute) {
    int number_of_frames = number_of_steps / sample_interval;
    if (Nc > number_of_frames) {
      PRINT_INPUT_ERROR(
        "The number of HAC correlation steps should not exceed the number of sampled frames.\n");
    }
    if (hac_terms) ku_all.resize(size_t(box.batch_count) * 6 * number_of_frames);
    heat_all.resize(size_t(box.batch_count) * NUM_OF_HEAT_COMPONENTS * number_of_frames);
    atom.heat_per_atom.resize(size_t(atom.number_of_atoms) * NUM_OF_HEAT_COMPONENTS);
  }
}

// sum up the per-atom heat current to get the total heat current
static __global__ void
gpu_sum_heat(const int N, const int lanes, const int Nd, const int nd, const double* g_heat, double* g_heat_all, const int* offsets)
{
  const int tid = threadIdx.x;
  const int lane = blockIdx.y;
  const int lane_begin = offsets ? offsets[lane] : lane * (N / lanes);
  const int lane_size = offsets ? offsets[lane + 1] - lane_begin : N / lanes;
  const int number_of_batches = (lane_size - 1) / 1024 + 1;

  __shared__ double s_data[1024];
  s_data[tid] = 0.0;

  for (int batch = 0; batch < number_of_batches; ++batch) {
    const size_t n = size_t(tid) + size_t(batch) * 1024;
    if (n < size_t(lane_size)) {
      s_data[tid] += g_heat[n + size_t(lane_begin) + size_t(N) * blockIdx.x];
    }
  }

  __syncthreads();

  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (tid < offset) {
      s_data[tid] += s_data[tid + offset];
    }
    __syncthreads();
  }
  if (tid == 0) {
    const size_t component = size_t(lane) * NUM_OF_HEAT_COMPONENTS + blockIdx.x;
    g_heat_all[component * Nd + nd] = s_data[0];
  }
}

static __global__ void gpu_sum_batch_ku(
  int N, int lanes, int Nd, int nd, const double* mass, const double* potential,
  const double* velocity, double* ku, const int* offsets)
{
  const int lane = blockIdx.y, component = blockIdx.x, direction = component % 3;
  const int lane_begin = offsets ? offsets[lane] : lane * (N / lanes);
  const int lane_size = offsets ? offsets[lane + 1] - lane_begin : N / lanes;
  const int tid = threadIdx.x;
  __shared__ double sum[1024];
  double value = 0.0;
  for (int i = tid; i < lane_size; i += blockDim.x) {
    const size_t n = size_t(lane_begin) + i;
    const double vx = velocity[n], vy = velocity[n + size_t(N)], vz = velocity[n + size_t(N) * 2];
    const double energy = component < 3 ? 0.5 * mass[n] * (vx*vx + vy*vy + vz*vz) : potential[n];
    value += energy * velocity[n + size_t(N) * direction];
  }
  sum[tid] = value;
  __syncthreads();
  for (int offset = blockDim.x / 2; offset; offset /= 2) {
    if (tid < offset) sum[tid] += sum[tid + offset];
    __syncthreads();
  }
  if (!tid) ku[(size_t(lane) * 6 + component) * Nd + nd] = sum[0];
}

// sample heat current data for HAC calculations.
void HAC::end_of_step(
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
  if (!compute)
    return;
  if ((step + 1) % sample_interval != 0)
    return;

  const int N = atom.number_of_atoms;

  compute_heat(atom.virial_per_atom, atom.velocity_per_atom, atom.heat_per_atom);

  int nd = (step + 1) / sample_interval - 1;
  int Nd = number_of_steps / sample_interval;
  gpu_sum_heat<<<dim3(NUM_OF_HEAT_COMPONENTS, box.batch_count), 1024>>>(
    N, box.batch_count, Nd, nd, atom.heat_per_atom.data(), heat_all.data(),
    box.batch_lane_offsets_device);
  GPU_CHECK_KERNEL
  if (hac_terms) {
    gpu_sum_batch_ku<<<dim3(6, box.batch_count), 1024>>>(
      N, box.batch_count, Nd, nd, atom.mass.data(), atom.potential_per_atom.data(),
      atom.velocity_per_atom.data(), ku_all.data(), box.batch_lane_offsets_device);
    GPU_CHECK_KERNEL
  }
}

// Calculate the Heat current Auto-Correlation function (HAC)
static __global__ void gpu_find_hac(const int Nc, const int Nd, const double* g_heat, double* g_hac)
{
  g_heat += size_t(blockIdx.y) * NUM_OF_HEAT_COMPONENTS * Nd;
  g_hac += size_t(blockIdx.y) * NUM_OF_HEAT_COMPONENTS * Nc;

  __shared__ double s_hac_xi[128];
  __shared__ double s_hac_xo[128];
  __shared__ double s_hac_yi[128];
  __shared__ double s_hac_yo[128];
  __shared__ double s_hac_z[128];

  int tid = threadIdx.x;
  int bid = blockIdx.x;
  int number_of_data = Nd - bid;
  int number_of_batches = (number_of_data - 1) / 128 + 1;

  s_hac_xi[tid] = 0.0;
  s_hac_xo[tid] = 0.0;
  s_hac_yi[tid] = 0.0;
  s_hac_yo[tid] = 0.0;
  s_hac_z[tid] = 0.0;

  for (int batch = 0; batch < number_of_batches; ++batch) {
    size_t index = size_t(tid) + size_t(batch) * 128;
    if (index < size_t(number_of_data)) {
      s_hac_xi[tid] += g_heat[index + size_t(Nd) * 0] * g_heat[index + bid + size_t(Nd) * 0] +
                       g_heat[index + size_t(Nd) * 0] * g_heat[index + bid + size_t(Nd) * 1];
      s_hac_xo[tid] += g_heat[index + size_t(Nd) * 1] * g_heat[index + bid + size_t(Nd) * 1] +
                       g_heat[index + size_t(Nd) * 1] * g_heat[index + bid + size_t(Nd) * 0];
      s_hac_yi[tid] += g_heat[index + size_t(Nd) * 2] * g_heat[index + bid + size_t(Nd) * 2] +
                       g_heat[index + size_t(Nd) * 2] * g_heat[index + bid + size_t(Nd) * 3];
      s_hac_yo[tid] += g_heat[index + size_t(Nd) * 3] * g_heat[index + bid + size_t(Nd) * 3] +
                       g_heat[index + size_t(Nd) * 3] * g_heat[index + bid + size_t(Nd) * 2];
      s_hac_z[tid] += g_heat[index + size_t(Nd) * 4] * g_heat[index + bid + size_t(Nd) * 4];
    }
  }
  __syncthreads();


  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (tid < offset) {
      s_hac_xi[tid] += s_hac_xi[tid + offset];
      s_hac_xo[tid] += s_hac_xo[tid + offset];
      s_hac_yi[tid] += s_hac_yi[tid + offset];
      s_hac_yo[tid] += s_hac_yo[tid + offset];
      s_hac_z[tid] += s_hac_z[tid + offset];
    }
    __syncthreads();
  }

  if (tid == 0) {
    g_hac[bid + size_t(Nc) * 0] = s_hac_xi[0] / number_of_data;
    g_hac[bid + size_t(Nc) * 1] = s_hac_xo[0] / number_of_data;
    g_hac[bid + size_t(Nc) * 2] = s_hac_yi[0] / number_of_data;
    g_hac[bid + size_t(Nc) * 3] = s_hac_yo[0] / number_of_data;
    g_hac[bid + size_t(Nc) * 4] = s_hac_z[0] / number_of_data;
  }
}

#ifndef USE_HIP
static __global__ void hac_fft_pack(int Nd, int length, const double* heat, cufftDoubleComplex* data)
{
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  const int component = blockIdx.y;
  if (t < length) {
    data[size_t(component) * length + t].x = t < Nd ? heat[size_t(component) * Nd + t] : 0.0;
    data[size_t(component) * length + t].y = 0.0;
  }
}

static __global__ void hac_fft_product(int length, cufftDoubleComplex* data)
{
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= length) return;
  cufftDoubleComplex v[5];
  for (int i = 0; i < 5; ++i) v[i] = data[size_t(i) * length + t];
  for (int i = 0; i < 5; ++i) {
    const int other = i < 4 ? (i ^ 1) : i;
    const double bx = i < 4 ? v[i].x + v[other].x : v[i].x;
    const double by = i < 4 ? v[i].y + v[other].y : v[i].y;
    data[size_t(i) * length + t].x = v[i].x * bx + v[i].y * by;
    data[size_t(i) * length + t].y = v[i].x * by - v[i].y * bx;
  }
}

static __global__ void hac_fft_store(int Nd, int Nc, int length, const cufftDoubleComplex* data, double* hac)
{
  const int lag = blockIdx.x * blockDim.x + threadIdx.x;
  const int component = blockIdx.y;
  if (lag < Nc)
    hac[size_t(component) * Nc + lag] = data[size_t(component) * length + lag].x / length / (Nd - lag);
}

static bool find_hac_fft(int Nd, int Nc, int lanes, const double* heat, double* hac)
{
  if (Nd < 4096 || Nc < 1024) return false;
  size_t length = 1;
  while (length < size_t(Nd) + Nc - 1 && length <= (size_t(1) << 21)) length *= 2;
  // shortcut: cap FFT buffers at 512 MiB, raise only after validating available GPU memory.
  if (length < size_t(Nd) + Nc - 1 || length > (size_t(1) << 22)) return false;
  cufftHandle plan;
  if (cufftCreate(&plan) != CUFFT_SUCCESS) return false;
  size_t workspace_size = 0;
  int n = static_cast<int>(length);
  if (cufftSetAutoAllocation(plan, 0) != CUFFT_SUCCESS ||
      cufftMakePlanMany(plan, 1, &n, nullptr, 1, n, nullptr, 1, n, CUFFT_Z2Z, 5, &workspace_size) != CUFFT_SUCCESS) {
    cufftDestroy(plan);
    return false;
  }
  const size_t data_size = 5 * length * sizeof(cufftDoubleComplex);
  size_t free_bytes = 0, total_bytes = 0;
  if (workspace_size > (size_t(512) << 20) || data_size > (size_t(512) << 20) - workspace_size ||
      cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess || data_size + workspace_size > free_bytes / 2) {
    cufftDestroy(plan);
    return false;
  }
  cufftDoubleComplex* data = nullptr;
  void* workspace = nullptr;
  if (cudaMalloc(reinterpret_cast<void**>(&data), data_size) != cudaSuccess ||
      (workspace_size && cudaMalloc(&workspace, workspace_size) != cudaSuccess)) {
    if (data) cudaFree(data);
    if (workspace) cudaFree(workspace);
    cufftDestroy(plan);
    cudaGetLastError();
    return false;
  }
  if (cufftSetWorkArea(plan, workspace) != CUFFT_SUCCESS)
    PRINT_INPUT_ERROR("Cannot set HAC FFT workspace.");
  printf("    HAC FFT: length %d, samples %d, lags %d, lanes %d.\n", n, Nd, Nc, lanes);
  for (int lane = 0; lane < lanes; ++lane) {
    hac_fft_pack<<<dim3((n + 255) / 256, 5), 256>>>(Nd, n, heat + size_t(lane) * 5 * Nd, data);
    GPU_CHECK_KERNEL
    if (cufftExecZ2Z(plan, data, data, CUFFT_FORWARD) != CUFFT_SUCCESS)
      PRINT_INPUT_ERROR("HAC forward FFT failed.");
    hac_fft_product<<<(n + 255) / 256, 256>>>(n, data);
    GPU_CHECK_KERNEL
    if (cufftExecZ2Z(plan, data, data, CUFFT_INVERSE) != CUFFT_SUCCESS)
      PRINT_INPUT_ERROR("HAC inverse FFT failed.");
    hac_fft_store<<<dim3((Nc + 255) / 256, 5), 256>>>(Nd, Nc, n, data, hac + size_t(lane) * 5 * Nc);
    GPU_CHECK_KERNEL
  }
  CHECK(cudaDeviceSynchronize());
  if (cufftDestroy(plan) != CUFFT_SUCCESS) PRINT_INPUT_ERROR("Cannot destroy HAC FFT plan.");
  CHECK(cudaFree(data));
  if (workspace) CHECK(cudaFree(workspace));
  return true;
}
#endif
static __global__ void gpu_find_batch_terms(
  int Nc, int Nd, const double* ku, const double* heat, double* result)
{
  const int lag = blockIdx.x, lane = blockIdx.y, dir = blockIdx.z, tid = threadIdx.x;
  ku += size_t(lane) * 6 * Nd;
  heat += size_t(lane) * 5 * Nd;
  __shared__ double sums[5][128];
  double accum[5] = {};
  const int w0 = dir == 0 ? 0 : (dir == 1 ? 2 : 4);
  const double* k = ku + size_t(dir) * Nd;
  const double* u = k + size_t(3) * Nd;
  const double* w = heat + size_t(w0) * Nd;
  for (size_t a = tid; a < size_t(Nd - lag); a += blockDim.x) {
    const size_t b = a + lag;
    double w_a = w[a], w_b = w[b];
    // W has in-plane and out-of-plane components for x and y.
    if (dir < 2) {
      w_a += w[Nd + a];
      w_b += w[Nd + b];
    }
    accum[0] += k[a] * k[b];
    accum[1] += u[a] * u[b];
    accum[2] += k[a] * u[b] + u[a] * k[b];
    accum[3] += k[a] * w_b + w_a * k[b];
    accum[4] += u[a] * w_b + w_a * u[b];
  }
  for (int c = 0; c < 5; ++c) sums[c][tid] = accum[c];
  __syncthreads();
  for (int offset = 64; offset; offset /= 2) {
    if (tid < offset) {
      for (int c = 0; c < 5; ++c) sums[c][tid] += sums[c][tid + offset];
    }
    __syncthreads();
  }
  if (!tid) {
    for (int c = 0; c < 5; ++c)
      result[((size_t(lane) * 5 + c) * 3 + dir) * Nc + lag] = sums[c][0] / (Nd - lag);
  }
}

// Calculate the Running Thermal Conductivity (RTC) from the HAC
static void find_rtc(const int Nc, const double factor, const double* hac, double* rtc)
{
  for (int k = 0; k < NUM_OF_HEAT_COMPONENTS; k++) {
    for (int nc = 1; nc < Nc; nc++) {
      const size_t index = size_t(Nc) * k + nc;
      rtc[index] = rtc[index - 1] + (hac[index - 1] + hac[index]) * factor;
    }
  }
}

// One real trajectory. WW comes from the existing in/out HAC; the other
// five terms are stored in (term, direction, lag) order.
static void write_hac_terms(
  FILE* file, int nc, int window, double dt_ps, double temperature, double volume,
  const double* hac, const double* terms)
{
  const bool compressed = window > 1 && nc > 1;
  fprintf(file, "# hac_terms_version %d\n# temperature_K %.17g\n# volume_A3 %.17g\n"
    "# sample_dt_ps %.17g\n# n_lags %d\n", compressed ? 2 : 1, temperature, volume, dt_ps, nc);
  if (compressed) {
    const int rows = 1 + (nc - 2) / window;
    const int last_width = nc - 1 - (rows - 1) * window;
    fprintf(file, "# integration trapezoid_mean\n# time_axis right_edge\n"
      "# window_intervals %d\n# last_window_intervals %d\n# n_windows %d\n",
      window, last_width, rows);
  }
  fprintf(file, "# columns time_ps KK_x KK_y KK_z UU_x UU_y UU_z WW_x WW_y WW_z "
    "KU_x KU_y KU_z KW_x KW_y KW_z UW_x UW_y UW_z\n");

  // Adjacent windows share a half-weight endpoint. Version 1 writes raw
  // samples, including lag zero, unchanged.
  for (int left = 0; left < (compressed ? nc - 1 : nc);) {
    const int width = compressed ? std::min(window, nc - 1 - left) : 0;
    const int right = left + width;
    fprintf(file, "%.17e", right * dt_ps);
    for (int group = 0; group < 6; ++group) {
      for (int dir = 0; dir < 3; ++dir) {
        const auto value = [&](int lag) {
          if (group == 2) {
            const size_t offset = size_t(2 * dir) * nc + lag;
            return dir < 2 ? hac[offset] + hac[offset + nc] : hac[offset];
          }
          const int term = group < 2 ? group : group - 1;
          return terms[size_t(3 * term + dir) * nc + lag];
        };
        double mean = value(left);
        if (compressed) {
          mean = 0.5 * (mean + value(right));
          for (int lag = left + 1; lag < right; ++lag) mean += value(lag);
          mean /= width;
        }
        fprintf(file, " %.17e", mean);
      }
    }
    fprintf(file, "\n");
    left = compressed ? right : left + 1;
  }
}

// Calculate HAC (heat current auto-correlation function)
// and RTC (running thermal conductivity)
void HAC::post_run(
  Atom& atom,
  Box& box,
  Integrate& integrate,
  const int number_of_steps,
  const double time_step,
  const double temperature)
{
  if (!compute)
    return;
  if (box.batch_mode) {
    printf("    Computing HAC%s for %d trajectories (%d lags).\n",
      hac_terms ? " and heat-current terms" : "", box.batch_count, Nc);
    fflush(stdout);
  } else {
    print_line_1();
    printf("Start to calculate HAC and related quantities.\n");
  }

  const int Nd = number_of_steps / sample_interval;
  const double dt = time_step * sample_interval;
  const double dt_in_ps = dt * TIME_UNIT_CONVERSION / 1000.0; // ps

  const size_t stride = size_t(Nc) * NUM_OF_HEAT_COMPONENTS;
  GPU_Vector<double> hac_gpu(stride * box.batch_count);
  std::vector<double> correlations(hac_gpu.size());
  std::vector<double> rtc(stride, 0.0);
  GPU_Vector<double> terms_gpu;
  std::vector<double> terms;
  if (hac_terms) {
    terms_gpu.resize(size_t(box.batch_count) * 15 * Nc);
    terms.resize(terms_gpu.size());
  }
  bool used_fft = false;
#ifndef USE_HIP
  if (!hac_terms) used_fft = find_hac_fft(Nd, Nc, box.batch_count, heat_all.data(), hac_gpu.data());
#endif
  if (!used_fft) {
    gpu_find_hac<<<dim3(Nc, box.batch_count), 128>>>(Nc, Nd, heat_all.data(), hac_gpu.data());
    GPU_CHECK_KERNEL
  }
  if (hac_terms) {
    gpu_find_batch_terms<<<dim3(Nc, box.batch_count, 3), 128>>>(
      Nc, Nd, ku_all.data(), heat_all.data(), terms_gpu.data());
    GPU_CHECK_KERNEL
  }
  hac_gpu.copy_to_host(correlations.data());
  if (hac_terms) terms_gpu.copy_to_host(terms.data());

  if (!atom.batch_hac_temperatures.empty() &&
      atom.batch_hac_temperatures.size() != static_cast<size_t>(box.batch_count))
    PRINT_INPUT_ERROR("Invalid batch HAC temperatures.");
  for (int lane = 0; lane < box.batch_count; ++lane) {
    const double lane_temperature = atom.batch_hac_temperatures.empty() ? temperature : atom.batch_hac_temperatures[lane];
    const double lane_volume = box.batch_boxes_host ? box.batch_boxes_host[lane].get_volume() : box.get_volume();
    const double factor = dt * 0.5 * KAPPA_UNIT_CONVERSION /
      (K_B * lane_temperature * lane_temperature * lane_volume);
    const double* hac_cpu = correlations.data() + lane * stride;
    find_rtc(Nc, factor, hac_cpu, rtc.data());

    const std::string filename = atom.batch_outputs.empty() ? "hac.out" : atom.batch_outputs[lane];
    FILE* fid = my_fopen(filename.c_str(), atom.batch_outputs.empty() ? "a" : "w");
    for (int nc = 0; nc < Nc;) {
      const int window = (output_interval < Nc - nc) ? output_interval : Nc - nc;
      double hac_ave[NUM_OF_HEAT_COMPONENTS] = {0.0};
      double rtc_ave[NUM_OF_HEAT_COMPONENTS] = {0.0};
      for (int k = 0; k < NUM_OF_HEAT_COMPONENTS; k++) {
        for (int m = 0; m < window; m++) {
          const size_t count = size_t(Nc) * k + nc + m;
          hac_ave[k] += hac_cpu[count];
          rtc_ave[k] += rtc[count];
        }
      }
      for (int m = 0; m < NUM_OF_HEAT_COMPONENTS; m++) {
        hac_ave[m] /= window;
        rtc_ave[m] /= window;
      }
      fprintf(fid, "%25.15e", (nc + (window - 1) * 0.5) * dt_in_ps);
      for (int m = 0; m < NUM_OF_HEAT_COMPONENTS; m++) {
        fprintf(fid, "%25.15e", hac_ave[m]);
      }
      for (int m = 0; m < NUM_OF_HEAT_COMPONENTS; m++) {
        fprintf(fid, "%25.15e", rtc_ave[m]);
      }
      fprintf(fid, "\n");
      nc += window;
    }
    if (ferror(fid) || fclose(fid) != 0) {
      PRINT_INPUT_ERROR("Failed to write HAC output.");
    }
    if (hac_terms) {
      const size_t separator = filename.find_last_of("/\\");
      const std::string terms_filename = separator != std::string::npos && filename.substr(separator + 1) == "hac.out"
        ? filename.substr(0, separator + 1) + "hac_terms.out" : "hac_terms_" + filename.substr(4);
      FILE* term_file = my_fopen(terms_filename.c_str(), "w");
      write_hac_terms(term_file, Nc, output_interval, dt_in_ps, lane_temperature, lane_volume,
        hac_cpu, terms.data() + size_t(lane) * 15 * Nc);
      const bool terms_failed = ferror(term_file) != 0;
      if (fclose(term_file) != 0 || terms_failed) PRINT_INPUT_ERROR("Failed to write HAC terms output.");
    }
    // Report only completed files, at most three intermediate updates per batch.
    if (box.batch_count >= 8 && lane + 1 < box.batch_count &&
        4 * (lane + 1) / box.batch_count > 4 * lane / box.batch_count) {
      printf("    HAC written for %d/%d trajectories in this batch.\n", lane + 1, box.batch_count);
      fflush(stdout);
    }
  }

  if (!box.batch_mode) {
    printf("HAC and related quantities are calculated.\n");
    print_line_2();
  }

  compute = 0;
}

void HAC::parse(const std::vector<std::string>& tokens)
{
  const int num_param = tokens.size();
  compute = 1;

  printf("Compute HAC.\n");

  if (num_param != 4) {
    PRINT_INPUT_ERROR("compute_hac should have 3 parameters.\n");
  }

  if (!is_valid_int(tokens[1], &sample_interval)) {
    PRINT_INPUT_ERROR("sample interval for HAC should be an integer number.\n");
  }
  if (sample_interval <= 0) {
    PRINT_INPUT_ERROR("sample interval for HAC should be positive.\n");
  }
  printf("    sample interval is %d.\n", sample_interval);

  if (!is_valid_int(tokens[2], &Nc)) {
    PRINT_INPUT_ERROR("Nc for HAC should be an integer number.\n");
  }
  if (Nc <= 0) {
    PRINT_INPUT_ERROR("Nc for HAC should be positive.\n");
  }
  printf("    Nc is %d\n", Nc);

  if (!is_valid_int(tokens[3], &output_interval)) {
    PRINT_INPUT_ERROR("output_interval for HAC should be an integer number.\n");
  }
  if (output_interval <= 0) {
    PRINT_INPUT_ERROR("output_interval for HAC should be positive.\n");
  }
  printf("    output_interval is %d\n", output_interval);
}

HAC::HAC(const std::vector<std::string>& tokens)
{
  parse(tokens);
  action_name = "compute_hac";
}
