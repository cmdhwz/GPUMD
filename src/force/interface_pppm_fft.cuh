#pragma once
#include <cuda_runtime.h>
#include <cufft.h>
#include <algorithm>
#include <climits>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

class PPPMFFT {
  struct Rank {
    int device = 0, zbegin = 0, zcount = 0;
    size_t xybegin = 0, xycount = 0, capacity = 0, max_pitch = 0;
    cufftComplex* scratch = nullptr;
    void* workspace = nullptr;
    cudaEvent_t ready = nullptr;
    cufftHandle xyplan = 0, zplan = 0;
  };
  int nx_, ny_, nz_;
  size_t xy_;
  std::vector<Rank> ranks_;
  std::vector<std::vector<bool>> peer_;
  static void cuda_check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
  }
  static void fft_check(cufftResult e) {
    if (e != CUFFT_SUCCESS) throw std::runtime_error("cuFFT error " + std::to_string(int(e)));
  }
  static size_t multiply(size_t a, size_t b) {
    if (a && b > std::numeric_limits<size_t>::max() / a) throw std::overflow_error("PPPM FFT size overflow");
    return a * b;
  }
  static size_t part(size_t total, size_t r, size_t count) {
    return (total / count) * r + std::min(r, total % count);
  }
  void cleanup() noexcept {
    for (auto& r : ranks_) {
      cudaSetDevice(r.device);
      if (r.xyplan) cufftDestroy(r.xyplan);
      if (r.zplan) cufftDestroy(r.zplan);
      if (r.scratch) cudaFree(r.scratch);
      if (r.workspace) cudaFree(r.workspace);
      if (r.ready) cudaEventDestroy(r.ready);
      r.xyplan = r.zplan = 0; r.scratch = nullptr; r.workspace = nullptr; r.ready = nullptr;
    }
    cudaSetDevice(0);
  }
  void sync() {
    for (const auto& r : ranks_) { cuda_check(cudaSetDevice(r.device)); cuda_check(cudaStreamSynchronize(nullptr)); }
  }
  void barrier() {
    for (const auto& r : ranks_) {
      cuda_check(cudaSetDevice(r.device));
      cuda_check(cudaEventRecord(r.ready, nullptr));
    }
    for (const auto& dst : ranks_) {
      cuda_check(cudaSetDevice(dst.device));
      for (const auto& src : ranks_)
        if (dst.device != src.device) cuda_check(cudaStreamWaitEvent(nullptr, src.ready, 0));
    }
  }
  void transpose(const std::vector<cufftComplex*>& buffers, bool to_pencil) {
    barrier();
    for (size_t s = 0; s < ranks_.size(); ++s) for (size_t p = 0; p < ranks_.size(); ++p) {
      const Rank& slab = ranks_[s]; const Rank& pencil = ranks_[p];
      const size_t slab_pitch = multiply(xy_, sizeof(cufftComplex));
      const size_t pencil_pitch = multiply(pencil.xycount, sizeof(cufftComplex));
      cufftComplex* slab_ptr = to_pencil ? buffers[s] + pencil.xybegin : slab.scratch + pencil.xybegin;
      cufftComplex* pencil_ptr = to_pencil ? pencil.scratch + size_t(slab.zbegin) * pencil.xycount
                                          : buffers[p] + size_t(slab.zbegin) * pencil.xycount;
      void* dst = to_pencil ? static_cast<void*>(pencil_ptr) : static_cast<void*>(slab_ptr);
      const void* src = to_pencil ? static_cast<const void*>(slab_ptr) : static_cast<const void*>(pencil_ptr);
      const size_t dst_pitch = to_pencil ? pencil_pitch : slab_pitch;
      const size_t src_pitch = to_pencil ? slab_pitch : pencil_pitch;
      copy_2d_async(dst, to_pencil ? p : s, dst_pitch, src, to_pencil ? s : p,
                    src_pitch, pencil_pitch, slab.zcount);
    }
    barrier();
  }
  void execute(const std::vector<cufftComplex*>& buffers, bool inverse) {
    if (buffers.size() != ranks_.size()) throw std::invalid_argument("PPPM FFT buffer count mismatch");
    for (auto* p : buffers) if (!p) throw std::invalid_argument("PPPM FFT null buffer");
    try {
      for (size_t i = 0; i < ranks_.size(); ++i) {
        auto& r = ranks_[i]; cuda_check(cudaSetDevice(r.device));
        fft_check(cufftExecC2C(inverse ? r.zplan : r.xyplan, buffers[i], buffers[i], inverse ? CUFFT_INVERSE : CUFFT_FORWARD));
      }
      transpose(buffers, !inverse);
      for (size_t i = 0; i < ranks_.size(); ++i) {
        auto& r = ranks_[i]; cuda_check(cudaSetDevice(r.device));
        fft_check(cufftExecC2C(inverse ? r.xyplan : r.zplan, r.scratch, buffers[i], inverse ? CUFFT_INVERSE : CUFFT_FORWARD));
      }
      barrier(); cuda_check(cudaSetDevice(0));
    } catch (...) { cudaSetDevice(0); throw; }
  }
public:
  void copy_2d_async(void* dst, size_t dst_rank, size_t dst_pitch, const void* src,
                     size_t src_rank, size_t src_pitch, size_t width, size_t rows) {
    const Rank& dest = ranks_.at(dst_rank);
    const Rank& source = ranks_.at(src_rank);
    cuda_check(cudaSetDevice(dest.device));
    const size_t pitch_limit = std::min(dest.max_pitch, source.max_pitch);
    if (dst_pitch > pitch_limit || src_pitch > pitch_limit || !peer_[dst_rank][src_rank]) {
      for (size_t row = 0; row < rows; ++row) {
        char* d = static_cast<char*>(dst) + row * dst_pitch;
        const char* s = static_cast<const char*>(src) + row * src_pitch;
        if (dest.device == source.device)
          cuda_check(cudaMemcpyAsync(d, s, width, cudaMemcpyDeviceToDevice, nullptr));
        else cuda_check(cudaMemcpyPeerAsync(d, dest.device, s, source.device, width, nullptr));
      }
    } else if (dest.device == source.device) {
      cuda_check(cudaMemcpy2DAsync(dst, dst_pitch, src, src_pitch, width, rows,
                                   cudaMemcpyDeviceToDevice, nullptr));
    } else {
      cudaMemcpy3DPeerParms params = {};
      params.srcPtr = make_cudaPitchedPtr(const_cast<void*>(src), src_pitch, src_pitch, rows);
      params.dstPtr = make_cudaPitchedPtr(dst, dst_pitch, dst_pitch, rows);
      params.srcDevice = source.device;
      params.dstDevice = dest.device;
      params.extent = make_cudaExtent(width, rows, 1);
      cuda_check(cudaMemcpy3DPeerAsync(&params, nullptr));
    }
  }
  void synchronize() {
    try { sync(); cuda_check(cudaSetDevice(0)); }
    catch (...) { cudaSetDevice(0); throw; }
  }
  PPPMFFT(const std::vector<int>& devices, int nx, int ny, int nz) : nx_(nx), ny_(ny), nz_(nz), xy_(0) {
    if (devices.size() < 2 || devices[0] != 0 || nx <= 0 || ny <= 0 || nz <= 0)
      throw std::invalid_argument("Invalid PPPM FFT devices or dimensions");
    xy_ = multiply(size_t(nx), size_t(ny));
    if (devices.size() > size_t(nz) || devices.size() > xy_ || xy_ > size_t(LLONG_MAX))
      throw std::invalid_argument("Too many PPPM FFT ranks or grid too large");
    ranks_.resize(devices.size());
    peer_.assign(devices.size(), std::vector<bool>(devices.size(), true));
    try {
      for (size_t i = 0; i < devices.size(); ++i) {
        Rank& r = ranks_[i]; r.device = devices[i];
        r.zbegin = int(part(nz, i, devices.size())); r.zcount = int(part(nz, i+1, devices.size())) - r.zbegin;
        r.xybegin = part(xy_, i, devices.size()); r.xycount = part(xy_, i+1, devices.size()) - r.xybegin;
        r.capacity = std::max(multiply(size_t(r.zcount), xy_), multiply(size_t(nz), r.xycount));
        if (r.capacity > size_t(LLONG_MAX)) throw std::overflow_error("PPPM FFT stride exceeds cuFFT 64-bit range");
        cuda_check(cudaSetDevice(r.device));
        cudaDeviceProp properties;
        cuda_check(cudaGetDeviceProperties(&properties, r.device));
        r.max_pitch = properties.memPitch;
        cuda_check(cudaEventCreateWithFlags(&r.ready, cudaEventDisableTiming));
        for (size_t j = 0; j < devices.size(); ++j) if (devices[j] != r.device) {
          int accessible = 0;
          cuda_check(cudaDeviceCanAccessPeer(&accessible, r.device, devices[j]));
          peer_[i][j] = accessible != 0;
        }
        cuda_check(cudaMalloc(reinterpret_cast<void**>(&r.scratch), multiply(r.capacity, sizeof(cufftComplex))));
        long long dims2[] = {ny, nx}; long long embed2[] = {ny, nx}; size_t work = 0;
        fft_check(cufftCreate(&r.xyplan));
        fft_check(cufftSetAutoAllocation(r.xyplan, 0));
        fft_check(cufftMakePlanMany64(r.xyplan, 2, dims2, embed2, 1, static_cast<long long>(xy_), embed2, 1, static_cast<long long>(xy_), CUFFT_C2C, r.zcount, &work));
        const size_t xywork = work;
        long long dims1[] = {nz}, embed1[] = {nz};
        fft_check(cufftCreate(&r.zplan));
        fft_check(cufftSetAutoAllocation(r.zplan, 0));
        fft_check(cufftMakePlanMany64(r.zplan, 1, dims1, embed1, static_cast<long long>(r.xycount), 1, embed1, static_cast<long long>(r.xycount), 1, CUFFT_C2C, static_cast<long long>(r.xycount), &work));
        const size_t workspace_size = std::max(xywork, work);
        if (workspace_size) {
          cuda_check(cudaMalloc(&r.workspace, workspace_size));
          fft_check(cufftSetWorkArea(r.xyplan, r.workspace));
          fft_check(cufftSetWorkArea(r.zplan, r.workspace));
        }
      }
      cuda_check(cudaSetDevice(0));
    } catch (...) { cleanup(); throw; }
  }
  ~PPPMFFT() { cleanup(); }
  PPPMFFT(const PPPMFFT&) = delete;
  PPPMFFT& operator=(const PPPMFFT&) = delete;
  int z0(int r) const { return ranks_.at(r).zbegin; }
  int nz(int r) const { return ranks_.at(r).zcount; }
  size_t xy0(int r) const { return ranks_.at(r).xybegin; }
  size_t nxy(int r) const { return ranks_.at(r).xycount; }
  size_t capacity(int r) const { return ranks_.at(r).capacity; }
  void forward(const std::vector<cufftComplex*>& buffers) { execute(buffers, false); }
  void inverse(const std::vector<cufftComplex*>& buffers) { execute(buffers, true); }
};
