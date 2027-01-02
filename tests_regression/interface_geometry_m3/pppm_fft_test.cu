// nvcc -std=c++14 -Isrc ../pack/interface_domains_20261227/fft_test.cu -lcufft -o fft_test
#include "force/interface_pppm_fft.cuh"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK_CUDA(x) do { cudaError_t e = (x); if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e)); return 1; } } while (0)
#define CHECK_FFT(x) do { cufftResult e = (x); if (e != CUFFT_SUCCESS) { std::fprintf(stderr, "%s: cuFFT %d\n", #x, int(e)); return 1; } } while (0)

int main(int argc, char** argv)
{
  constexpr int nx = 7, ny = 5, nz = 8;
  if (argc > 2 || (argc == 2 && std::string(argv[1]) != "2" && std::string(argv[1]) != "3")) {
    std::fprintf(stderr, "Usage: %s [2|3] (real GPUs; default uses 3 logical ranks)\n", argv[0]);
    return 1;
  }
  const int ranks = argc == 2 ? std::atoi(argv[1]) : 3;
  std::vector<int> devices(ranks, 0);
  if (argc == 2) for (int r = 0; r < ranks; ++r) devices[r] = r;
  constexpr size_t xy = nx * ny, total = xy * nz;
  try {
    if (argc == 2) for (int i = 0; i < ranks; ++i) {
      CHECK_CUDA(cudaSetDevice(devices[i]));
      for (int j = 0; j < ranks; ++j) if (i != j) {
        int accessible = 0;
        CHECK_CUDA(cudaDeviceCanAccessPeer(&accessible, devices[i], devices[j]));
        if (accessible) {
          cudaError_t status = cudaDeviceEnablePeerAccess(devices[j], 0);
          if (status == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
          else CHECK_CUDA(status);
        }
      }
    }
    PPPMFFT fft(devices, nx, ny, nz);
    std::vector<cufftComplex> input(total), reference(total), actual(total);
    for (size_t i = 0; i < total; ++i)
      input[i] = {float(int(i % 13) - 6) / 7.0f, float(int(i % 11) - 5) / 9.0f};
    cufftComplex* full = nullptr;
    CHECK_CUDA(cudaSetDevice(0));
    CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&full), total * sizeof(cufftComplex)));
    CHECK_CUDA(cudaMemcpy(full, input.data(), total * sizeof(cufftComplex), cudaMemcpyHostToDevice));
    std::vector<cufftComplex*> buffers(ranks, nullptr);
    for (int r = 0; r < ranks; ++r) {
      CHECK_CUDA(cudaSetDevice(devices[r]));
      CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&buffers[r]), fft.capacity(r) * sizeof(cufftComplex)));
      CHECK_CUDA(cudaMemcpy(buffers[r], input.data() + size_t(fft.z0(r))*xy,
                            size_t(fft.nz(r))*xy*sizeof(cufftComplex), cudaMemcpyHostToDevice));
    }
    CHECK_CUDA(cudaSetDevice(0));
    cufftHandle plan;
    CHECK_FFT(cufftPlan3d(&plan, nz, ny, nx, CUFFT_C2C));
    CHECK_FFT(cufftExecC2C(plan, full, full, CUFFT_FORWARD));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(reference.data(), full, total*sizeof(cufftComplex), cudaMemcpyDeviceToHost));
    fft.forward(buffers);
    for (int r = 0; r < ranks; ++r) {
      CHECK_CUDA(cudaSetDevice(devices[r]));
      std::vector<cufftComplex> part(size_t(nz)*fft.nxy(r));
      CHECK_CUDA(cudaMemcpy(part.data(), buffers[r], part.size()*sizeof(cufftComplex), cudaMemcpyDeviceToHost));
      for (int z = 0; z < nz; ++z) for (size_t x = 0; x < fft.nxy(r); ++x)
        actual[size_t(z)*xy + fft.xy0(r) + x] = part[size_t(z)*fft.nxy(r)+x];
    }
    double max_forward = 0.0;
    for (size_t i = 0; i < total; ++i) {
      const double err = std::hypot(double(actual[i].x)-reference[i].x, double(actual[i].y)-reference[i].y);
      if (!std::isfinite(err)) return 1;
      max_forward = std::max(max_forward, err);
    }
    fft.inverse(buffers);
    CHECK_CUDA(cudaSetDevice(0));
    CHECK_FFT(cufftExecC2C(plan, full, full, CUFFT_INVERSE));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(reference.data(), full, total*sizeof(cufftComplex), cudaMemcpyDeviceToHost));
    for (int r = 0; r < ranks; ++r) {
      CHECK_CUDA(cudaSetDevice(devices[r]));
      CHECK_CUDA(cudaMemcpy(actual.data()+size_t(fft.z0(r))*xy, buffers[r],
                            size_t(fft.nz(r))*xy*sizeof(cufftComplex), cudaMemcpyDeviceToHost));
    }
    double max_inverse = 0.0, max_roundtrip = 0.0;
    for (size_t i = 0; i < total; ++i) {
      const double err = std::hypot(double(actual[i].x)-reference[i].x, double(actual[i].y)-reference[i].y) / total;
      const double original = std::hypot(double(actual[i].x)/total-input[i].x, double(actual[i].y)/total-input[i].y);
      if (!std::isfinite(err) || !std::isfinite(original)) return 1;
      max_inverse = std::max(max_inverse, err); max_roundtrip = std::max(max_roundtrip, original);
    }
    for (int r = 0; r < ranks; ++r) { CHECK_CUDA(cudaSetDevice(devices[r])); CHECK_CUDA(cudaFree(buffers[r])); }
    CHECK_CUDA(cudaSetDevice(0));
    CHECK_CUDA(cudaFree(full)); CHECK_FFT(cufftDestroy(plan));
    std::printf("max forward absolute=%g, inverse normalized difference=%g, roundtrip=%g\n", max_forward, max_inverse, max_roundtrip);
    if (max_forward > 1e-4 || max_inverse > 1e-4 || max_roundtrip > 1e-4) return 1;
    std::printf("PASS: %d %s ranks, uneven z and xy partitions\n", ranks, argc == 2 ? "GPU" : "logical");
  } catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
  return 0;
}
