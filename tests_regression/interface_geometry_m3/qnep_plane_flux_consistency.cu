#ifdef NDEBUG
#undef NDEBUG
#endif
#include "force/interface_nep_charge.cuh"
#include "model/box.cuh"
#include "utilities/run_input.cuh"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <type_traits>

int main(int argc, char** argv)
{
  assert(argc == 4);
  constexpr int N = 40 * 27;
  constexpr double a = 8.01812369098979, L = 3 * a;
  std::ifstream input(argv[2]);
  std::string line;
  std::getline(input, line);
  assert(std::stoi(line) == 40);
  std::getline(input, line);
  std::vector<int> species(N);
  std::vector<double> x(3*N);
  for (int i = 0; i < 40; ++i) {
    double r[3];
    assert(input >> line >> r[0] >> r[1] >> r[2]);
    assert(line == "Ba" || line == "Ti" || line == "O");
    for (int cell = 0; cell < 27; ++cell) {
      const int j = cell*40+i;
      species[j] = line == "Ba" ? 0 : line == "Ti" ? 1 : 2;
      for (int d = 0, m = cell; d < 3; ++d, m /= 3)
        x[d*N+j] = std::fmod(r[d] + (m%3)*a + 0.5 + 0.01*std::sin(13*j+d), L);
    }
  }
  Box box{};
  box.cpu_h[0] = box.cpu_h[4] = box.cpu_h[8] = L;
  box.pbc_x = box.pbc_y = box.pbc_z = 1;
  box.get_inverse();
  box.set_is_orthogonal();
  RunInput commands({std::string("kspace ") + argv[3], "compute_interface_shc"});
  InterfaceNEP_Charge nep(argv[1], N, commands);
  nep.N1 = 0;
  nep.N2 = N;
  assert(nep.uses_large_box_for_interface_flux(box));
  GPU_Vector<int> type(N), error(1);
  type.copy_from_host(species.data(), N);
  GPU_Vector<double> ref(3*N), pos(3*N), force(3*N), energy(N), virial(9*N), planes(2), coeff(6*N);
  NEPPlaneFluxView view{};
  view.enabled = 1;
  view.axis = 2;
  view.atom_count = N;
  view.plane_count = 2;
  for (int d = 0; d < 3; ++d) {
    view.box_lengths[d] = L;
    view.pbc[d] = 1;
  }
  view.max_reference_displacement = 1;
  view.reference_positions = ref.data();
  view.plane_positions = planes.data();
  view.coefficients = coeff.data();
  view.error_flag = error.data();
  auto evaluate = [&](const std::vector<double>& y) {
    pos.copy_from_host(y.data(), 3*N);
    energy.fill(0.0);
    force.fill(0.0);
    virial.fill(0.0);
    nep.compute(box, type, pos, energy, force, virial);
  };
  auto capture = [&](double shift, bool reuse = false) {
    const double cuts[] = {shift, a+shift};
    planes.copy_from_host(cuts, 2);
    auto y = x;
    for (int j = 2*N; j < 3*N; ++j) y[j] = std::fmod(y[j]+shift, L);
    if (reuse) nep.configure_winding_plane_reuse(y.data() + 2*N, N, L, {cuts[0], cuts[1]});
    ref.copy_from_host(y.data(), 3*N);
    error.fill(0);
    nep.set_plane_flux_view(view, shift == 0);
    evaluate(y);
    nep.clear_plane_flux_view();
    std::vector<double> result(6*N);
    coeff.copy_to_host(result.data(), 6*N);
    int status;
    error.copy_to_host(&status, 1);
    assert(status == 0);
    return result;
  };
  const auto c = capture(0);
  // A rigid shift by one winding sector maps the seam to an interior plane.
  const auto shifted = capture(L/5);
  // Exercise the same scheduling and independent FFT plans even on one physical GPU.
  nep.configure_probe_devices({0, 0}, N);
  const auto distributed = capture(L/5);
  double worker_norm = 0, worker_diff = 0;
  for (int k = 0; k < 6*N; ++k) {
    worker_norm += shifted[k]*shifted[k];
    worker_diff += (shifted[k]-distributed[k])*(shifted[k]-distributed[k]);
  }
  std::printf("auxiliary probes relative L2 %.9g\n", std::sqrt(worker_diff/worker_norm));
  assert(worker_norm > 0.0 && std::sqrt(worker_diff/worker_norm) < 1e-4);
  nep.configure_probe_devices({0}, N);
  const auto shifted_reused = capture(L/5, true);
  double reuse_norm = 0, reuse_diff = 0;
  for (int k = 0; k < 6*N; ++k) {
    reuse_norm += shifted[k]*shifted[k];
    reuse_diff += (shifted[k]-shifted_reused[k])*(shifted[k]-shifted_reused[k]);
  }
  std::printf("winding reuse relative L2 %.9g\n", std::sqrt(reuse_diff/reuse_norm));
  assert(reuse_norm > 0.0 && std::sqrt(reuse_diff/reuse_norm) < 1e-4);
  double norm = 0, diff = 0;
  for (int k = 0; k < 6*N; ++k) {
    norm += c[k]*c[k];
    diff += (c[k]-shifted[k])*(c[k]-shifted[k]);
  }
  std::printf("sector translation relative L2 %.9g\n", std::sqrt(diff/norm));
  assert(norm > 0.0 && std::sqrt(diff/norm) < 1e-4);
  // Move only exterior atoms so the slab has no internal v.F term.
  std::vector<double> direction(3*N, 0.0), pe(N);
  double predicted = 0.0;
  for (int j = 0; j < N; ++j) {
    if (x[2*N+j] < a) continue;
    for (int d = 0; d < 3; ++d) {
      const int k = 3*j+d;
      const double gradient = c[k] - c[k+3*N];
      direction[d*N+j] = std::copysign(1.0, gradient);
      predicted += std::abs(gradient);
    }
  }
  auto slab = [&](double h) {
    auto y = x;
    for (int k = 0; k < 3*N; ++k) y[k] += h*direction[k];
    evaluate(y);
    energy.copy_to_host(pe.data(), N);
    double sum = 0;
    for (int j = 0; j < N; ++j) if (x[2*N+j] < a) sum += pe[j];
    return sum;
  };
  assert(predicted > 1e-2);
  for (double h : {0.004, 0.008}) {
    const double fd = (slab(h)-slab(-h))/(2*h);
    std::printf("h %.4g predicted %.12g finite difference %.12g\n", h, predicted, fd);
    assert(std::abs(predicted-fd) <= 2e-4 + 2e-2*std::abs(fd));
  }
  std::ifstream model(argv[1]);
  std::string model_type;
  model >> model_type;
  const bool charge1 = model_type == "nep4_charge1" || model_type == "nep4_zbl_charge1";
  const bool charge2 = model_type == "nep4_charge2" || model_type == "nep4_zbl_charge2";
  if (charge2 || (InterfaceNEP_Charge::requested_smoothing() && charge1)) {
    assert(nep.smoothing() == charge1);
    evaluate(x);
    std::vector<double> forces(3*N), virials(9*N);
    force.copy_to_host(forces.data(), 3*N);
    virial.copy_to_host(virials.data(), 9*N);
    double directional_force = 0, trace = 0;
    for (int j = 0; j < N; ++j) {
      for (int d = 0; d < 3; ++d) {
        directional_force += std::abs(forces[d*N+j]);
        trace += virials[d*N+j];
      }
    }
    auto total = [&](double h, bool scale_box) {
      auto y = x;
      for (int d = 0; d < 3; ++d) {
        for (int j = 0; j < N; ++j)
          y[d*N+j] += h * (scale_box ? x[d*N+j] : std::copysign(1.0, forces[d*N+j]));
        box.cpu_h[d*3+d] = scale_box ? L * (1+h) : L;
      }
      box.get_inverse();
      box.set_is_orthogonal();
      evaluate(y);
      energy.copy_to_host(pe.data(), N);
      double sum = 0;
      for (double value : pe) sum += value;
      return sum;
    };
    for (double h : {0.001, 0.002}) {
      const double directional_fd = (total(h, false) - total(-h, false)) / (2*h);
      const double strain_fd = (total(h, true) - total(-h, true)) / (2*h);
      std::printf("qNEP h %.4g directional FD %.12g -force %.12g strain FD %.12g -virial trace %.12g\n",
        h, directional_fd, -directional_force, strain_fd, -trace);
      assert(std::abs(directional_fd + directional_force) <= 2e-4 + 2e-2*std::abs(directional_fd));
      assert(std::abs(strain_fd + trace) <= 2e-4 + 2e-2*std::abs(strain_fd));
    }
    box.cpu_h[0] = box.cpu_h[4] = box.cpu_h[8] = L;
    box.get_inverse();
    box.set_is_orthogonal();
  }
  if (!nep.distributed()) return 0;
  const std::string count = std::getenv("GPUMD_QNEP_GPUS");
  auto set_count = [](const char* value) {
#ifdef _WIN32
    assert(_putenv_s("GPUMD_QNEP_GPUS", value) == 0);
#else
    assert(setenv("GPUMD_QNEP_GPUS", value, 1) == 0);
#endif
  };
  set_count("1");
  InterfaceNEP_Charge single(argv[1], N, commands);
  set_count(count.c_str());
  single.N1 = 0;
  single.N2 = N;
  GPU_Vector<double> single_energy(N), single_force(3*N), single_virial(9*N);
  auto compare = [](const char* field, auto& reference, auto& actual) {
    using T = std::decay_t<decltype(*reference.data())>;
    std::vector<T> r(reference.size()), v(actual.size());
    assert(r.size() == v.size());
    reference.copy_to_host(r.data());
    actual.copy_to_host(v.data());
    double sum = 0, norm = 0;
    for (size_t i = 0; i < r.size(); ++i) {
      const double delta = double(r[i]) - v[i];
      sum += delta * delta;
      norm += double(r[i]) * r[i];
    }
    const double error = std::sqrt(norm ? sum / norm : sum);
    std::printf("  %s L2 %.9g\n", field, error);
    assert(error <= 1e-4);
  };
  // Equal box lengths select x. Reuse the domain map across the skin and periodic seam.
  int step = 0;
  for (double shift : {0.0, 0.45, 0.70, 5.2, 5.2, 5.2}) {
    if (++step == 5) {
      species[0] = (species[0] + 1) % 3;
      type.copy_from_host(species.data());
    }
    auto y = x;
    for (int i = 0; i < N; ++i) y[i] = std::fmod(x[i] + shift, L);
    if (step == 6) y[0] = -1e-16; // Adding L rounds to L, which is outside all half-open domains.
    evaluate(y);
    single_energy.fill(0.0);
    single_force.fill(0.0);
    single_virial.fill(0.0);
    single.compute(box, type, pos, single_energy, single_force, single_virial);
    std::printf("domain migration step %d shift %.2f A\n", step, shift);
    compare("charge", single.get_charge_reference(), nep.get_charge_reference());
    compare("energy", single_energy, energy);
    compare("force", single_force, force);
    compare("virial", single_virial, virial);
  }
}
