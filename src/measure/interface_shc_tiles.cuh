#pragma once

#ifndef USE_HIP
#include <cuda_runtime.h>
#include <climits>
#include <cstdlib>
#include <cublas_v2.h>

// A matrix entry is an old frame dotted with one of the new endpoints.
static __global__ void sum_shc_diagonals(
  int nc, int rows, int endpoints, const double* dots, double* result)
{
  const int lag = blockIdx.x * blockDim.x + threadIdx.x + 1;
  if (lag >= nc) return;
  double sum = 0;
  for (int j = 0; j < endpoints; ++j) {
    const int i = rows - endpoints + j - lag;
    if (i >= 0) sum += dots[size_t(j) * rows + i];
  }
  result[lag] += sum;
}

static __global__ void sum_shc_diagonals_polarized(
  int nc, int rows, int endpoints, int reverse,
  const double* dots_inplane, const double* dots_normal,
  double* result, double* pol)
{
  const int lag = blockIdx.x * blockDim.x + threadIdx.x;
  if (lag >= nc) return;
  if (lag == 0 && reverse) return;
  double xy = 0.0, zz = 0.0;
  for (int j = 0; j < endpoints; ++j) {
    const int i = rows - endpoints + j - lag;
    if (i >= 0) {
      const size_t idx = size_t(j) * rows + i;
      xy += dots_inplane[idx];
      zz += dots_normal[idx];
    }
  }
  const size_t pidx = size_t(lag) * 4 + (reverse ? 1 : 0);
  pol[pidx] += xy;
  pol[pidx + 2] += zz;
  if (lag > 0) result[lag] += xy + zz;
}

class InterfaceSHCGemm {
  cublasHandle_t handle_;
  cudaStream_t stream_ = nullptr;
  bool split_ = false;
  GPU_Vector<double> dots_;
  GPU_Vector<double> dots_normal_;
public:
  static constexpr int width = 16;
  explicit InterfaceSHCGemm(int history, bool split = false, void* stats_stream = nullptr)
    : stream_(static_cast<cudaStream_t>(stats_stream)), split_(split)
  {
    dots_.resize(size_t(history) * width);
    if (split_) dots_normal_.resize(size_t(history) * width);
    if (cublasCreate(&handle_) != CUBLAS_STATUS_SUCCESS)
      PRINT_INPUT_ERROR("Cannot initialize interface SHC cuBLAS handle.");
    if (stream_ && cublasSetStream(handle_, stream_) != CUBLAS_STATUS_SUCCESS)
      PRINT_INPUT_ERROR("Cannot bind interface SHC cuBLAS stream.");
  }
  ~InterfaceSHCGemm() { cublasDestroy(handle_); }

  void sample(int end, int block_samples, int nc, int history, int atoms, bool charge,
              const std::vector<int>& offsets, const double* coeff, const double* velocity,
              double* plus, double* minus, int axis = 2, double* pol = nullptr)
  {
    if (end % width && end != block_samples) return;
    const int endpoints = (end - 1) % width + 1;
    const int rows = std::min(end, nc - 1 + endpoints);
    const int first = (end - rows) % history, current = (end - endpoints) % history;
    const int selected = offsets.back(), velocities = charge ? atoms : selected;
    const double one = 1, zero = 0;
    for (size_t p = 0; p + 1 < offsets.size(); ++p) {
      const int count = offsets[p + 1] - offsets[p];
      if (!count) continue;
      for (int reverse = 0; reverse < 2; ++reverse) {
        const int a = reverse ? velocities : selected, b = reverse ? selected : velocities;
        const double* c = coeff + offsets[p];
        const double* v = velocity + (charge ? 0 : offsets[p]);
        // Endpoints stay contiguous because the ring length is a multiple of width.
        for (int row = 0; row < rows;) {
          const int start = row ? 0 : first;
          const int m = std::min(rows - row, history - start);
          bool inplane_started = false;
          for (int d = 0; d < 3; ++d) {
            const double* old = (reverse ? v : c) + (size_t(start) * 3 + d) * a;
            const double* now = (reverse ? c : v) + (size_t(current) * 3 + d) * b;
            double* target = (split_ && d == axis) ? dots_normal_.data() : dots_.data();
            const double beta = (split_ ? (d == axis ? 0.0 : (inplane_started ? 1.0 : 0.0)) : (d ? 1.0 : 0.0));
            if (split_ && d != axis) inplane_started = true;
            if (cublasDgemm(handle_, CUBLAS_OP_T, CUBLAS_OP_N, m, endpoints, count,
                            &one, old, 3*a, now, 3*b, &beta, target + row, rows)
                != CUBLAS_STATUS_SUCCESS)
              PRINT_INPUT_ERROR("Interface SHC correlation DGEMM failed.");
          }
          row += m;
        }
        if (split_ && pol) {
          sum_shc_diagonals_polarized<<<(nc + 127) / 128, 128, 0, stream_>>>(
            nc, rows, endpoints, reverse, dots_.data(), dots_normal_.data(),
            (reverse ? minus : plus) + p * nc, pol + 4 * p * nc);
        } else {
          sum_shc_diagonals<<<(nc + 127) / 128, 128, 0, stream_>>>(
            nc, rows, endpoints, dots_.data(), (reverse ? minus : plus) + p * nc);
        }
        GPU_CHECK_KERNEL
      }
    }
  }
};

__global__ void interface_shc_tile_kernel(const double* data, double* sums, int atoms, int planes,
  int nc, int frames, int first_endpoint)
{
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t count = size_t(atoms) * planes;
  const int plane = i < count ? int(i / atoms) : -1;
  const int atom = plane >= 0 ? int(i % atoms) : 0;
  const size_t first = i & ~size_t(31);
  const bool single_plane = first + 31 < count && first / atoms == (first + 31) / atoms;
  const size_t row = size_t(atoms) * 3, frame = size_t(planes + 1) * row;
  for (int lag = 1; lag < nc; ++lag) {
    double plus = 0.0, minus = 0.0;
    for (int e = first_endpoint; e < frames; ++e) {
      if (e < lag || plane < 0) continue;
      const size_t now = size_t(e) * frame + size_t(atom) * 3;
      const size_t old = size_t(e - lag) * frame + size_t(atom) * 3;
      for (int d = 0; d < 3; ++d) {
        plus += data[old + size_t(plane) * row + d] * data[now + size_t(planes) * row + d];
        minus += data[now + size_t(plane) * row + d] * data[old + size_t(planes) * row + d];
      }
    }
    reduce_plane_values(plane, plus, minus, single_plane,
      sums + lag, sums + size_t(planes) * nc + lag, nc);
  }
}

class InterfaceSHCTiles {
  struct Device { cudaStream_t stream = nullptr; double* data = nullptr; double* sums = nullptr; };
  int n_, planes_, nc_, tile_, batch_, window_, devices_;
  size_t frame_values_, sum_values_;
  double* host_ = nullptr;
  std::vector<Device> gpu_;
  std::vector<double> partial_;
  bool pending_ = false;
public:
  static int option(const char* name) {
    const char* s = std::getenv(name);
    if (!s) return 0;
    char* end = nullptr;
    errno = 0;
    long v = std::strtol(s, &end, 10);
    if (errno || end == s || *end || v <= 0 || v > INT_MAX)
      PRINT_INPUT_ERROR("SHC tile environment options must be positive integers.\n");
    return int(v);
  }
  InterfaceSHCTiles(int n, int planes, int nc, int tile, int devices)
    : n_(n), planes_(planes), nc_(nc), tile_(std::min(n, tile)), batch_(std::min(nc, 64)),
      window_(nc - 1 + batch_), devices_(devices),
      frame_values_(checked_product(checked_product(size_t(planes) + 1, size_t(n)), 3)),
      sum_values_(checked_product(checked_product(size_t(planes), size_t(nc)), 2)),
      gpu_(devices), partial_(sum_values_)
  {
    const size_t host_bytes = checked_product(checked_product(size_t(window_), frame_values_), sizeof(double));
    const size_t scratch_bytes = checked_product(checked_product(checked_product(size_t(window_), size_t(planes) + 1), checked_product(size_t(tile_), 3)), sizeof(double));
    const size_t sums_bytes = checked_product(sum_values_, sizeof(double));
    CHECK(cudaHostAlloc(reinterpret_cast<void**>(&host_), host_bytes, cudaHostAllocPortable));
    for (int d = 0; d < devices_; ++d) {
      CHECK(cudaSetDevice(d));
      CHECK(cudaStreamCreateWithFlags(&gpu_[d].stream, cudaStreamNonBlocking));
      CHECK(cudaMalloc(reinterpret_cast<void**>(&gpu_[d].data), scratch_bytes));
      CHECK(cudaMalloc(reinterpret_cast<void**>(&gpu_[d].sums), sums_bytes));
      CHECK(cudaMemsetAsync(gpu_[d].sums, 0, sums_bytes, gpu_[d].stream));
    }
    CHECK(cudaSetDevice(0));
    printf("Interface SHC tiled history: pinned host %zu bytes; each of %d GPUs scratch %zu bytes and partial sums %zu bytes; host reduction %zu bytes.\n", host_bytes, devices_, scratch_bytes, sums_bytes, sums_bytes);
  }
  ~InterfaceSHCTiles() {
    for (int d = 0; d < devices_; ++d) {
      cudaSetDevice(d);
      cudaStreamSynchronize(gpu_[d].stream);
      cudaFree(gpu_[d].data);
      cudaFree(gpu_[d].sums);
      cudaStreamDestroy(gpu_[d].stream);
    }
    cudaFreeHost(host_);
    cudaSetDevice(0);
  }
  void sample(int t, int block_samples, const double* coeff, const double* velocity) {
    if (pending_) {
      for (int d = 0; d < devices_; ++d) {
        CHECK(cudaSetDevice(d));
        CHECK(cudaStreamSynchronize(gpu_[d].stream));
      }
      CHECK(cudaSetDevice(0));
      pending_ = false;
    }
    double* dst = host_ + size_t(t % window_) * frame_values_;
    const size_t coeff_values = checked_product(checked_product(size_t(planes_), size_t(n_)), 3);
    CHECK(cudaMemcpy(dst, coeff, coeff_values * sizeof(double), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(dst + coeff_values, velocity, size_t(n_) * 3 * sizeof(double), cudaMemcpyDeviceToHost));
    if ((t + 1) % batch_ && t + 1 != block_samples) return;
    const int endpoints = (t + 1) % batch_ ? (t + 1) % batch_ : batch_;
    const int start = std::max(0, t - endpoints + 1 - (nc_ - 1));
    const int frames = t - start + 1, first_endpoint = t - endpoints + 1 - start;
    const size_t source_pitch = size_t(n_) * 3 * sizeof(double);
    for (int base = 0; base < n_; ) {
      for (int d = 0; d < devices_ && base < n_; ++d) {
        CHECK(cudaSetDevice(d));
        // Copies and kernels reuse this device's scratch in the same stream.
        const int count = std::min(tile_, n_ - base);
        const size_t pitch = size_t(count) * 3 * sizeof(double);
        const int first_frames = std::min(frames, window_ - start % window_);
        const double* src = host_ + size_t(start % window_) * frame_values_ + size_t(base) * 3;
        CHECK(cudaMemcpy2DAsync(gpu_[d].data, pitch, src, source_pitch, pitch,
          size_t(first_frames) * (planes_ + 1), cudaMemcpyHostToDevice, gpu_[d].stream));
        if (first_frames < frames) {
          src = host_ + size_t(base) * 3;
          double* out = gpu_[d].data + size_t(first_frames) * (planes_ + 1) * count * 3;
          CHECK(cudaMemcpy2DAsync(out, pitch, src, source_pitch, pitch,
            size_t(frames - first_frames) * (planes_ + 1), cudaMemcpyHostToDevice, gpu_[d].stream));
        }
        const size_t work = size_t(count) * planes_;
        interface_shc_tile_kernel<<<unsigned((work + 127) / 128), 128, 0, gpu_[d].stream>>>(
          gpu_[d].data, gpu_[d].sums, count, planes_, nc_, frames, first_endpoint);
        CHECK(cudaGetLastError());
        base += count;
      }
    }
    CHECK(cudaSetDevice(0));
    pending_ = true;
  }
  void finish(double* plus, double* minus) {
    const size_t half = sum_values_ / 2;
    std::fill(plus, plus + half, 0.0);
    std::fill(minus, minus + half, 0.0);
    for (int d = 0; d < devices_; ++d) {
      CHECK(cudaSetDevice(d));
      CHECK(cudaStreamSynchronize(gpu_[d].stream));
      CHECK(cudaMemcpy(partial_.data(), gpu_[d].sums, sum_values_ * sizeof(double), cudaMemcpyDeviceToHost));
      for (size_t i = 0; i < half; ++i) { plus[i] += partial_[i]; minus[i] += partial_[half + i]; }
      CHECK(cudaMemsetAsync(gpu_[d].sums, 0, sum_values_ * sizeof(double), gpu_[d].stream));
    }
    CHECK(cudaSetDevice(0));
    pending_ = false;
  }
};
#endif
