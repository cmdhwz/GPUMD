// nvcc -std=c++14 -Isrc tests_regression/interface_geometry_m3/pppm_distributed_test.cu src/force/interface_pppm.cu src/model/box.cu -lcufft -o pppm_distributed_test
#include "force/interface_pppm.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

constexpr int N = 24;

struct Buffers {
  GPU_Vector<float> charge, probe, D;
  GPU_Vector<double> position, force, virial, energy;
  Buffers() : charge(N), probe(N), D(N), position(3*N), force(3*N), virial(9*N), energy(N) {}
};
struct Results {
  std::vector<float> D;
  std::vector<double> force, virial, energy;
  Results() : D(N), force(3*N), virial(9*N), energy(N) {}
};

static bool compare(const char* name, const std::vector<double>& a, const std::vector<double>& b,
                    const std::vector<double>& initial)
{
  double diff = 0, norm = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return false;
    const double x = a[i] - initial[i], y = b[i] - initial[i];
    diff += (x-y)*(x-y); norm += x*x;
  }
  const double error = norm > 0 ? std::sqrt(diff / norm) : std::sqrt(diff);
  std::printf("  %s %s L2 = %.9g\n", name, norm > 0 ? "relative" : "absolute (zero reference)", error);
  return std::isfinite(error) && error <= 1e-4;
}
static bool compare_D(const std::vector<float>& a, const std::vector<float>& b)
{
  std::vector<double> x(a.begin(), a.end()), y(b.begin(), b.end()), zero(a.size(), 0.0);
  return compare("D", x, y, zero);
}
static Results run(InterfacePPPM& solver, Buffers& b, const Box& box, const std::vector<float>& charge,
                   const std::vector<float>& probe, const std::vector<double>& position,
                   const Results& initial, bool use_probe, bool field_only,
                   bool probe_is_charge = false)
{
  b.charge.copy_from_host(charge.data()); b.probe.copy_from_host(probe.data());
  b.position.copy_from_host(position.data());
  b.D.copy_from_host(initial.D.data()); b.force.copy_from_host(initial.force.data());
  b.virial.copy_from_host(initial.virial.data()); b.energy.copy_from_host(initial.energy.data());
  solver.find_force(N, 0, N, box, b.charge, b.position, b.D, b.force, b.virial, b.energy,
                    use_probe ? (probe_is_charge ? b.charge.data() : b.probe.data()) : nullptr, field_only);
  Results out;
  b.D.copy_to_host(out.D.data()); b.force.copy_to_host(out.force.data());
  b.virial.copy_to_host(out.virial.data()); b.energy.copy_to_host(out.energy.data());
  return out;
}

int main(int argc, char** argv)
{
  if (argc > 2 || (argc == 2 && std::strcmp(argv[1], "2") && std::strcmp(argv[1], "3"))) {
    std::fprintf(stderr, "Usage: %s [2|3] (real GPUs; default uses 3 logical ranks)\n", argv[0]);
    return 1;
  }
  const int ranks = argc == 2 ? argv[1][0] - '0' : 3;
  std::vector<int> devices(ranks, 0);
  if (argc == 2) {
    int available = 0;
    CHECK(cudaGetDeviceCount(&available));
    if (available < ranks) {
      std::fprintf(stderr, "Requested %d GPUs, found %d\n", ranks, available);
      return 1;
    }
    for (int i = 0; i < ranks; ++i) {
      devices[i] = i;
      CHECK(cudaSetDevice(i));
      for (int j = 0; j < ranks; ++j) if (i != j) {
        int accessible = 0;
        CHECK(cudaDeviceCanAccessPeer(&accessible, i, j));
        if (accessible) {
          cudaError_t status = cudaDeviceEnablePeerAccess(j, 0);
          if (status == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
          else CHECK(status);
        }
      }
    }
    CHECK(cudaSetDevice(0));
  }
  Box box{};
  box.cpu_h[0] = 19.0; box.cpu_h[4] = 22.0; box.cpu_h[8] = 25.0;
  box.get_inverse(); box.set_is_orthogonal();
  std::vector<float> charge(N), probe(N), zero_charge(N, 0.0f);
  std::vector<double> position(3*N);
  Results initial;
  for (int i = 0; i < N; ++i) {
    charge[i] = (i % 2 ? -1.0f : 1.0f) * (0.2f + 0.01f * (i % 7));
    probe[i] = (i % 3 == 0) ? 0.0f : (0.1f + 0.02f * (i % 5));
    initial.D[i] = 3.0f;
    initial.energy[i] = 0.2 + 0.001*i;
  }
  for (int i = 0; i < 3*N; ++i) initial.force[i] = 0.1 + 0.0001*i;
  for (int i = 0; i < 9*N; ++i) initial.virial[i] = -0.2 + 0.0001*i;
  bool ok = true;
  for (int peratom = 0; peratom < 2; ++peratom) {
    InterfacePPPM single, split;
    single.initialize(0.35f, peratom != 0, 1.0);
    split.initialize(0.35f, peratom != 0, 1.0);
    split.configure_devices(devices);
    Buffers single_buffers, split_buffers;
    for (int step = 0; step < 3; ++step) {
      for (int i = 0; i < N; ++i) {
        position[i] = std::fmod(0.31 + 2.13*i + 0.03*step, 19.0);
        position[N+i] = std::fmod(0.47 + 3.17*i + 0.07*step, 22.0);
        const double z[] = {0.01, 24.99, 25.0*10/28-0.01, 25.0*10/28+0.01,
                            25.0*19/28-0.01, 25.0*19/28+0.01};
        position[2*N+i] = std::fmod(z[i % 6] + step*0.04 + (i/6)*0.17, 25.0);
      }
      for (int mode = 0; mode < 4; ++mode) {
        const bool use_probe = mode == 1 || mode == 3;
        const bool field_only = mode == 2;
        const auto& q = mode == 3 ? zero_charge : charge;
        std::printf("peratom=%d step=%d mode=%d\n", peratom, step, mode);
        Results a = run(single, single_buffers, box, q, probe, position, initial, use_probe, field_only);
        Results b = run(split, split_buffers, box, q, probe, position, initial, use_probe, field_only);
        ok = compare_D(a.D, b.D) && ok;
        ok = compare("force", a.force, b.force, initial.force) && ok;
        ok = compare("energy", a.energy, b.energy, initial.energy) && ok;
        ok = compare("virial", a.virial, b.virial, initial.virial) && ok;
        if (use_probe || field_only) {
          if (a.energy != initial.energy || b.energy != initial.energy ||
              a.virial != initial.virial || b.virial != initial.virial) {
            std::fprintf(stderr, "Probe or field-only changed energy or virial\n"); ok = false;
          }
        }
      }
    }
    // Probe uses the same charge pointer as the previous normal solve, but both
    // contents and coordinates change; a default call must not reuse that frame.
    run(single, single_buffers, box, charge, probe, position, initial, false, false);
    run(split, split_buffers, box, charge, probe, position, initial, false, false);
    std::vector<float> modified_charge = charge;
    std::vector<double> modified_position = position;
    for (int i = 0; i < N; ++i) {
      modified_charge[i] *= 0.6f + 0.01f * i;
      modified_position[2*N+i] = std::fmod(modified_position[2*N+i] + 8.0, 25.0);
    }
    Results a = run(single, single_buffers, box, modified_charge, probe, modified_position,
                    initial, true, false, true);
    Results b = run(split, split_buffers, box, modified_charge, probe, modified_position,
                    initial, true, false, true);
    std::puts("probe with modified coordinates and same charge pointer");
    ok = compare_D(a.D, b.D) && ok;
    ok = compare("force", a.force, b.force, initial.force) && ok;
    ok = compare("energy", a.energy, b.energy, initial.energy) && ok;
    ok = compare("virial", a.virial, b.virial, initial.virial) && ok;
  }
  std::puts(ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
