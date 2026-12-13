#include "transport_batch.cuh"
#include "run.cuh"
#include "force/dp.cuh"
#include "measure/hac.cuh"
#include "model/read_xyz.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/read_file.cuh"
#include "utilities/run_input.cuh"
#include <algorithm>
#include <chrono>
#include <cerrno>
#include <cmath>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <regex>
#include <set>
#include <string>
#include <vector>
#include <sys/stat.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <dirent.h>
#endif

namespace {
using Tokens = std::vector<std::string>;
struct Settings {
  bool hnemd = false, batch = true, hac_terms = false, hac_terms_seen = false;
  bool dual_graph = false, dual_graph_seen = false;
  int width = 1, steps = 0, diagnostics_interval = -1;
  double temperature = 0, dt = 1.0 / TIME_UNIT_CONVERSION;
  std::string source, temperature_text;
  Tokens potential, ensemble;
  std::vector<Tokens> measurements;
  std::vector<std::string> warmup;
};

#ifdef USE_DEEPMD
__global__ void transport_batch_energy(int n, int total, const double* mass,
  const double* velocity, const double* potential, double* result)
{
  const int lane = blockIdx.x, tid = threadIdx.x;
  __shared__ double ke[256], pe[256];
  ke[tid] = pe[tid] = 0;
  for (int i = tid; i < n; i += blockDim.x) {
    const int j = lane*n+i;
    const double x = velocity[j], y = velocity[total+j], z = velocity[2*total+j];
    ke[tid] += 0.5*mass[j]*(x*x+y*y+z*z);
    pe[tid] += potential[j];
  }
  __syncthreads();
  for (int offset = blockDim.x/2; offset; offset /= 2) {
    if (tid < offset) { ke[tid] += ke[tid+offset]; pe[tid] += pe[tid+offset]; }
    __syncthreads();
  }
  if (!tid) { result[2*lane] = ke[0]; result[2*lane+1] = pe[0]; }
}

void run_wave(const Settings& s, const RunInput& input, DP& dp,
              const std::vector<std::string>& files, const std::vector<std::string>& outputs,
              const Atom& reference, const Box& reference_box,
              const std::vector<Group>& reference_groups, const std::string& reference_file,
              int wave_index, int total_waves, size_t completed_files, size_t total_files,
              const std::chrono::steady_clock::time_point& batch_begin)
{
  const int count = static_cast<int>(files.size());
  std::vector<std::unique_ptr<Atom>> source;
  std::vector<Box> boxes;
  int ntypes = 0, n = 0;
  for (int lane = 0; lane < count; ++lane) {
    source.emplace_back(new Atom);
    Atom& a = *source.back();
    Box b{};
    if (files[lane] == reference_file) {
      a.number_of_atoms = reference.number_of_atoms;
      a.cpu_type = reference.cpu_type;
      a.cpu_type_size = reference.cpu_type_size;
      a.cpu_mass = reference.cpu_mass;
      a.cpu_charge = reference.cpu_charge;
      a.cpu_atom_symbol = reference.cpu_atom_symbol;
      a.cpu_position_per_atom = reference.cpu_position_per_atom;
      a.cpu_velocity_per_atom = reference.cpu_velocity_per_atom;
      b = reference_box;
      ntypes = static_cast<int>(a.cpu_type_size.size());
    } else {
      int has_velocity = 0, types = 0;
      std::vector<Group> groups;
      initialize_batch_frame(input, {files[lane], "", 0, 0}, has_velocity, types, b, groups, a, false);
      if (!has_velocity) PRINT_INPUT_ERROR("Transport batch restarts require velocities.");
      bool same_groups = groups.size() == reference_groups.size();
      for (size_t g = 0; same_groups && g < groups.size(); ++g)
        same_groups = groups[g].cpu_label == reference_groups[g].cpu_label;
      if (!same_groups || a.cpu_atom_symbol != reference.cpu_atom_symbol ||
          a.cpu_mass != reference.cpu_mass || a.cpu_charge != reference.cpu_charge ||
          types != static_cast<int>(reference.cpu_type_size.size()))
        PRINT_INPUT_ERROR("Transport restarts require identical species, masses, charges and groups.");
      ntypes = types;
    }
    if (!lane) n = a.number_of_atoms;
    if (n < 2 || a.number_of_atoms != n || n != reference.number_of_atoms || n > INT_MAX / 9 / count)
      PRINT_INPUT_ERROR("Transport batch requires equal valid atom counts.");
    b.set_is_orthogonal();
    {
      const Box& first = reference_box;
      if (b.pbc_x != first.pbc_x || b.pbc_y != first.pbc_y || b.pbc_z != first.pbc_z)
        PRINT_INPUT_ERROR("Transport batch requires identical cells.");
      for (int k = 0; k < 9; ++k)
        if (b.cpu_h[k] != first.cpu_h[k]) PRINT_INPUT_ERROR("Transport batch requires identical cells.");
    }
    boxes.push_back(b);
  }
  Atom atom;
  const int total = n * count;
  atom.number_of_atoms = total;
  atom.batch_outputs = outputs;
  atom.cpu_type_size.assign(ntypes, 0);
  atom.cpu_position_per_atom.resize(3 * total);
  atom.cpu_velocity_per_atom.resize(3 * total);
  for (int lane = 0; lane < count; ++lane) {
    const Atom& a = *source[lane];
    atom.cpu_type.insert(atom.cpu_type.end(), a.cpu_type.begin(), a.cpu_type.end());
    atom.cpu_mass.insert(atom.cpu_mass.end(), a.cpu_mass.begin(), a.cpu_mass.end());
    atom.cpu_charge.insert(atom.cpu_charge.end(), a.cpu_charge.begin(), a.cpu_charge.end());
    atom.cpu_atom_symbol.insert(atom.cpu_atom_symbol.end(), a.cpu_atom_symbol.begin(), a.cpu_atom_symbol.end());
    for (int t : a.cpu_type) ++atom.cpu_type_size[t];
    for (int d = 0; d < 3; ++d) {
      std::copy_n(a.cpu_position_per_atom.begin() + d*n, n, atom.cpu_position_per_atom.begin() + d*total + lane*n);
      std::copy_n(a.cpu_velocity_per_atom.begin() + d*n, n, atom.cpu_velocity_per_atom.begin() + d*total + lane*n);
    }
  }
  Box box = boxes.front();
  box.batch_count = count;
  box.transport_batch = true;
  box.hnemd_batch = s.hnemd;
  std::vector<int> offsets(count + 1);
  for (int i = 0; i <= count; ++i) offsets[i] = i * n;
  GPU_Vector<Box> device_boxes(count);
  device_boxes.copy_from_host(boxes.data());
  dp.reset_frame_geometry_cache();
  dp.reset_frame_geometry_cache();
  std::vector<Group> groups;
  GPU_Vector<double> thermo;
  allocate_memory_gpu(groups, atom, thermo);
  Integrate integrate{};
  Force force;
  Measure measure;
  Tokens ensemble = s.ensemble;
  if (!s.hnemd) ensemble.push_back(s.temperature_text);
  integrate.parse_ensemble(ensemble, atom, box, groups);
  for (const auto& tokens : s.measurements)
    if (!measure.parse_action(tokens, ntypes, integrate, groups, atom, box, force, s.potential[1]))
      PRINT_INPUT_ERROR("Unsupported transport batch measurement.");
  int sample_interval = 0;
  for (const auto& action : measure.get_actions()) {
    auto* hac = dynamic_cast<HAC*>(action.get());
    if (hac) {
      hac->set_batch_terms(s.hac_terms);
      if (hac->compute) sample_interval = hac->sample_interval;
    }
  }
  integrate.initialize(s.dt, atom, box, groups);
  measure.pre_run(s.steps, s.dt, integrate, groups, atom, box, force);
  bool use_dual_graph = false;
  if (s.dual_graph) {
    if (!dp.supports_atomic_virial())
      PRINT_INPUT_ERROR("nve_batch HAC requires DeePMD atomic virial support.");
    if (sample_interval > 1) {
      use_dual_graph = dp.enable_batch_dual_graph();
      if (!use_dual_graph)
        printf("Warning: dp_dual_graph unavailable; retaining atomic virials on every step.\n");
    }
  }
  long long calls = 0, atomic_calls = 0;
  auto compute = [&](bool atomic_virial) {
    ++calls;
    if (atomic_virial) ++atomic_calls;
    bool ok = s.batch ? dp.compute_frame_batch(boxes, offsets, atom.type, atom.position_per_atom,
      atom.potential_per_atom, atom.force_per_atom, atom.virial_per_atom, device_boxes.data(), 1, atomic_virial, true)
      : dp.compute_frame_reference(boxes, offsets, atom.type, atom.position_per_atom,
      atom.potential_per_atom, atom.force_per_atom, atom.virial_per_atom);
    if (!ok) PRINT_INPUT_ERROR("DeePMD cannot evaluate the requested transport batch backend.");
  };
  // The default single-graph path keeps atomic_virial stable across steps.
  const bool keep_virial = s.hnemd || (s.batch && sample_interval > 0 && !use_dual_graph);
  compute(keep_virial);
  measure.setup_force(s.dt, integrate, groups, atom, box, force);
  static bool diagnostics_started = false;
  FILE* diagnostics = nullptr;
  if (s.diagnostics_interval != 0) {
    diagnostics = std::fopen("batch_diagnostics.out", diagnostics_started ? "a" : "w");
    if (!diagnostics) PRINT_INPUT_ERROR("Cannot open batch_diagnostics.out.");
    diagnostics_started = true;
  }
  for (int lane = 0; diagnostics && lane < count; ++lane) {
    double mass = 0, momentum[3] = {};
    for (int i = lane*n; i < (lane+1)*n; ++i) {
      mass += atom.cpu_mass[i];
      for (int d = 0; d < 3; ++d)
        momentum[d] += atom.cpu_mass[i] * atom.cpu_velocity_per_atom[d*total+i];
    }
    std::fprintf(diagnostics, "%s lane %d (%s): v_cm = (%.10g, %.10g, %.10g) A/fs\n",
      s.hnemd ? "hnemd_batch" : "nve_batch", lane+1, outputs[lane].c_str(),
      momentum[0]/mass/TIME_UNIT_CONVERSION, momentum[1]/mass/TIME_UNIT_CONVERSION,
      momentum[2]/mass/TIME_UNIT_CONVERSION);
  }
  const bool report_nve_energy = diagnostics && !s.hnemd;
  std::vector<double> initial_energy(report_nve_energy ? count : 0),
    energies(report_nve_energy ? 2*count : 0);
  GPU_Vector<double> device_energy;
  if (report_nve_energy) device_energy.resize(2*count);
  auto report_energy = [&](int step) {
    transport_batch_energy<<<count, 256>>>(n, total, atom.mass.data(),
      atom.velocity_per_atom.data(), atom.potential_per_atom.data(), device_energy.data());
    GPU_CHECK_KERNEL
    device_energy.copy_to_host(energies.data());
    for (int lane = 0; lane < count; ++lane) {
      const double ke = energies[2*lane], pe = energies[2*lane+1];
      const double total_energy = ke + pe;
      if (!step) initial_energy[lane] = total_energy;
      const double delta = total_energy - initial_energy[lane];
      std::fprintf(diagnostics, "nve_batch step %d lane %d (%s): T=%.10g K KE=%.12g eV PE=%.12g eV E_tot=%.12g eV delta_E=%.12g eV",
        step, lane+1, outputs[lane].c_str(), 2*ke/(3*n*K_B), ke, pe, total_energy, delta);
      if (initial_energy[lane] != 0) std::fprintf(diagnostics, " relative_delta_E=%.12g\n", delta/std::abs(initial_energy[lane]));
      else std::fprintf(diagnostics, " relative_delta_E=undefined (initial E_tot is zero)\n");
    }
    std::fflush(diagnostics);
  };
  if (report_nve_energy) report_energy(0);
  const char* mode_name = s.hnemd ? "hnemd_batch" : "nve_batch";
  printf("%s wave %d/%d (lanes %zu-%zu / %zu): running %d steps...\n",
    mode_name, wave_index, total_waves, completed_files + 1, completed_files + count,
    total_files, s.steps);
  std::fflush(stdout);
  CHECK(gpuDeviceSynchronize());
  const auto loop_begin = std::chrono::steady_clock::now();
  const long long total_traj_steps = static_cast<long long>(total_files) * s.steps;
  for (int step = 0; step < s.steps; ++step) {
    integrate.compute1(s.dt, step, s.steps, groups, box, atom, thermo);
    measure.post_integrate1(step, s.dt, integrate, groups, atom, box, force);
    measure.pre_force(step, s.dt, integrate, groups, atom, box, force);
    compute(keep_virial || (sample_interval && (step + 1) % sample_interval == 0));
    measure.post_force(step, s.dt, (step + 1) * s.dt, integrate, groups, atom, box, force);
    integrate.compute2(s.dt, step, s.steps, groups, box, atom, thermo, force);
    measure.end_of_step(s.steps, step, integrate.get_fixed_group(), integrate.get_move_group(),
      (step + 1) * s.dt, s.hnemd ? integrate.get_temperature2() : s.temperature,
      integrate, box, groups, thermo, atom, force);
    const bool tenth_milestone = 10LL * (step + 1) / s.steps > 10LL * step / s.steps;
    if (report_nve_energy && (s.diagnostics_interval < 0
        ? tenth_milestone
        : (step + 1) % s.diagnostics_interval == 0)) report_energy(step + 1);
    if (tenth_milestone) {
      const double elapsed = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - batch_begin).count();
      const long long done_traj_steps =
        static_cast<long long>(completed_files) * s.steps +
        static_cast<long long>(count) * (step + 1);
      const double wave_pct = 100.0 * (step + 1) / s.steps;
      const double total_pct = total_traj_steps > 0 ? 100.0 * done_traj_steps / total_traj_steps : 100.0;
      const double eta = done_traj_steps > 0 && done_traj_steps < total_traj_steps
        ? elapsed * static_cast<double>(total_traj_steps - done_traj_steps) / done_traj_steps
        : 0.0;
      printf("%s progress: wave %d/%d step %d/%d (%.0f%%) | total %.1f%% (%.2f/%zu traj) | elapsed %.1f s, ETA %.1f s\n",
        mode_name, wave_index, total_waves, step + 1, s.steps, wave_pct,
        total_pct, static_cast<double>(done_traj_steps) / s.steps, total_files, elapsed, eta);
      std::fflush(stdout);
    }
  }
  CHECK(gpuDeviceSynchronize());
  const double loop_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now()-loop_begin).count();
  measure.post_run(atom, box, integrate, s.steps, s.dt, s.temperature);
  integrate.finalize(atom, box);
  if (diagnostics) std::fclose(diagnostics);
  printf("transport batch: %s, %d lanes, %lld dispatches, %lld model calls, step loop %.6g s.\n",
    s.batch ? "DP batch" : "DP reference", count, calls, s.batch ? calls : calls*count, loop_seconds);
  if (s.dual_graph)
    printf("dp_dual_graph: %s, %lld atomic-virial and %lld without-atomic-virial calls.\n",
      use_dual_graph ? "enabled" : (sample_interval == 1 ? "not needed (interval 1)" : "unavailable"),
      atomic_calls, calls - atomic_calls);
}
#endif
} // namespace

bool execute_transport_batch(const RunInput& input)
{
  const auto* nve = input.find_first("nve_batch");
  const auto* hnemd = input.find_first("hnemd_batch");
  if (!nve && !hnemd) return false;
#ifndef USE_DEEPMD
  PRINT_INPUT_ERROR("Transport batch requires a GPUMD build with USE_DEEPMD.");
  return true;
#else
  if (nve && hnemd) PRINT_INPUT_ERROR("Only one transport batch command is allowed.");
  const auto* command = nve ? nve : hnemd;
  Settings s;
  s.hnemd = hnemd != nullptr;
  if (s.hnemd) {
    if (command->tokens.size() < 2 || command->tokens.size() > 3 ||
        (command->tokens.size() == 3 && command->tokens[2] != "native"))
      PRINT_INPUT_ERROR("Use hnemd_batch <restart.xyz|current> [native].");
    s.source = command->tokens[1];
    s.width = 3;
  } else {
    if (command->tokens.size() < 4 || command->tokens.size() > 5 ||
        !is_valid_int(command->tokens[1], &s.width) || s.width <= 0 || s.width > 65535 ||
        !is_valid_real(command->tokens[3], &s.temperature) ||
        !std::isfinite(s.temperature) || s.temperature <= 0 ||
        (command->tokens.size() == 5 && command->tokens[4] != "native"))
      PRINT_INPUT_ERROR("Use nve_batch <width> <restart directory> <Tref> [native].");
    s.source = command->tokens[2];
    s.temperature_text = command->tokens[3];
  }
  bool seen = false, ran = false, dp_seen = false, time_seen = false;
  int warmup_runs = 0, warmup_ensembles = 0;
  for (const auto& line : input.lines()) {
    const Tokens& t = line.tokens;
    if (t.empty()) continue;
    if (&line == command) { seen = true; continue; }
    if (!seen) {
      if (!s.hnemd || warmup_runs) PRINT_INPUT_ERROR("Invalid command before transport batch.");
      if (t[0] == "run") ++warmup_runs;
      else if (t[0] == "ensemble") {
        ++warmup_ensembles;
        if (t.size() < 2 || t[1].compare(0, 4, "nvt_") != 0)
          PRINT_INPUT_ERROR("HNEMD warmup requires an NVT ensemble.");
      } else if (t[0] != "potential" && t[0] != "time_step" && t[0] != "velocity" &&
                 t[0] != "dump_thermo" && t[0] != "dump_restart")
        PRINT_INPUT_ERROR("Unsupported HNEMD warmup command.");
      s.warmup.push_back(line.raw_line);
      if (t[0] != "potential" && t[0] != "time_step") continue;
    }
    if (ran) PRINT_INPUT_ERROR("run must be the last transport batch command.");
    if (t[0] == "potential") {
      if (!s.potential.empty() || t.size() != 3)
        PRINT_INPUT_ERROR("Transport batch supports only potential <DP settings> <model>.");
      s.potential = t;
    } else if (t[0] == "time_step") {
      double dt = 0;
      if (time_seen || t.size() != 2 || !is_valid_real(t[1], &dt) || !std::isfinite(dt) || dt <= 0)
        PRINT_INPUT_ERROR("Transport batch requires a positive fixed time_step.");
      time_seen = true;
      s.dt = dt / TIME_UNIT_CONVERSION;
    } else if (t[0] == "dp_batch") {
      if (dp_seen || t.size() != 2 || (t[1] != "on" && t[1] != "off"))
        PRINT_INPUT_ERROR("Use dp_batch on|off once.");
      dp_seen = true;
      s.batch = t[1] == "on";
    } else if (t[0] == "hac_terms") {
      if (s.hnemd || s.hac_terms_seen || t.size() != 2 || (t[1] != "on" && t[1] != "off"))
        PRINT_INPUT_ERROR("Use hac_terms on|off once in nve_batch.");
      s.hac_terms_seen = true;
      s.hac_terms = t[1] == "on";
    } else if (t[0] == "dp_dual_graph") {
      if (s.hnemd || s.dual_graph_seen || t.size() != 2 || (t[1] != "on" && t[1] != "off"))
        PRINT_INPUT_ERROR("Use dp_dual_graph on|off once in nve_batch.");
      s.dual_graph_seen = true;
      s.dual_graph = t[1] == "on";
    } else if (t[0] == "batch_diagnostics_interval") {
      if (s.diagnostics_interval >= 0 || t.size() != 2)
        PRINT_INPUT_ERROR("Use batch_diagnostics_interval <nonnegative integer> once.");
      char* end = nullptr;
      errno = 0;
      const long interval = std::strtol(t[1].c_str(), &end, 0);
      if (errno || end == t[1].c_str() || *end || interval < 0 || interval > INT_MAX)
        PRINT_INPUT_ERROR("Use batch_diagnostics_interval <nonnegative integer> once.");
      s.diagnostics_interval = static_cast<int>(interval);
    } else if (t[0] == "ensemble") {
      if (!s.ensemble.empty()) PRINT_INPUT_ERROR("Transport batch requires one ensemble.");
      s.ensemble = t;
    } else if (t[0] == "compute_hac" || t[0] == "compute_hnemd" || t[0] == "compute_shc") {
      s.measurements.push_back(t);
    } else if (t[0] == "run") {
      if (t.size() != 2 || !is_valid_int(t[1], &s.steps) || s.steps <= 0)
        PRINT_INPUT_ERROR("Transport batch requires a positive run length.");
      ran = true;
    } else PRINT_INPUT_ERROR("Unsupported transport batch command.");
  }
  if (s.potential.empty() || s.ensemble.empty() || !ran)
    PRINT_INPUT_ERROR("Transport batch requires a potential, ensemble and run.");
  if (s.dual_graph && !s.batch)
    PRINT_INPUT_ERROR("dp_dual_graph on requires dp_batch on.");
  if (s.hnemd) {
    if ((!s.warmup.empty() && (s.source != "current" || warmup_runs != 1 || warmup_ensembles != 1)) ||
        (s.warmup.empty() && s.source == "current"))
      PRINT_INPUT_ERROR("HNEMD current requires one preceding NVT warmup run.");
    double end = 0, tau = 0;
    if (s.ensemble.size() != 5 || s.ensemble[1] != "nvt_nhc" ||
        !is_valid_real(s.ensemble[2], &s.temperature) || !is_valid_real(s.ensemble[3], &end) ||
        !is_valid_real(s.ensemble[4], &tau) || !std::isfinite(s.temperature) ||
        !std::isfinite(end) || !std::isfinite(tau) || s.temperature <= 0 || end != s.temperature || tau < 1)
      PRINT_INPUT_ERROR("HNEMD batch requires ensemble nvt_nhc T T tau.");
    int hnemds = 0, shcs = 0;
    for (const auto& m : s.measurements) {
      if (m[0] == "compute_hnemd") {
        ++hnemds;
        int interval; double x, y, z;
        if (m.size() != 5 || !is_valid_int(m[1], &interval) || interval <= 0 ||
            !is_valid_real(m[2], &x) || !is_valid_real(m[3], &y) || !is_valid_real(m[4], &z) ||
            !std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) || x <= 0 || y != 0 || z != 0)
          PRINT_INPUT_ERROR("Use compute_hnemd <interval> <positive field> 0 0.");
      } else if (m[0] == "compute_shc") {
        ++shcs;
        if (m.size() != 6 || m[3] != "0") PRINT_INPUT_ERROR("Batch SHC requires direction 0.");
      } else PRINT_INPUT_ERROR("Unsupported HNEMD batch measurement.");
    }
    if (hnemds != 1 || shcs > 1) PRINT_INPUT_ERROR("HNEMD batch requires one compute_hnemd and at most one compute_shc.");
  } else {
    if (s.ensemble.size() != 2 || s.ensemble[1] != "nve" || s.measurements.size() != 1 ||
        s.measurements[0][0] != "compute_hac")
      PRINT_INPUT_ERROR("NVE batch requires ensemble nve and one compute_hac.");
  }
  std::ifstream settings_file(s.potential[1]);
  const auto header = get_tokens(settings_file);
  if (header.empty() || header[0] != "dp") PRINT_INPUT_ERROR("Transport batch supports only DeePMD settings.");
  std::vector<std::string> files, outputs;
  Atom reference;
  Box reference_box{};
  std::vector<Group> reference_groups;
  if (s.hnemd) {
    if (!s.warmup.empty()) {
      RunInput warmup(s.warmup);
      Run run(warmup);
      run.snapshot(reference, reference_box);
    }
    files.assign(3, s.source);
    outputs = {"x", "y", "z"};
  } else {
    std::vector<std::string> names;
#ifdef _WIN32
    WIN32_FIND_DATAA entry;
    HANDLE search = FindFirstFileA((s.source + "/*").c_str(), &entry);
    if (search == INVALID_HANDLE_VALUE) PRINT_INPUT_ERROR("Cannot read restart directory.");
    do {
      const std::string name = entry.cFileName;
      if (!(entry.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) && name.size() >= 4 &&
          name.compare(name.size()-4, 4, ".xyz") == 0) names.push_back(name);
    } while (FindNextFileA(search, &entry));
    const DWORD error = GetLastError();
    FindClose(search);
    if (error != ERROR_NO_MORE_FILES) PRINT_INPUT_ERROR("Cannot enumerate restart directory.");
#else
    DIR* dir = opendir(s.source.c_str());
    if (!dir) PRINT_INPUT_ERROR("Cannot read restart directory.");
    for (;;) {
      errno = 0;
      dirent* entry = readdir(dir);
      if (!entry) {
        const int error = errno;
        closedir(dir);
        if (error) PRINT_INPUT_ERROR("Cannot enumerate restart directory.");
        break;
      }
      const std::string name = entry->d_name;
      if (name.size() < 4 || name.compare(name.size()-4, 4, ".xyz") != 0) continue;
      struct stat info;
      if (stat((s.source + "/" + name).c_str(), &info))
        PRINT_INPUT_ERROR("Cannot inspect restart file.");
      if (!S_ISREG(info.st_mode)) continue;
      names.push_back(name);
    }
#endif
    if (names.empty()) PRINT_INPUT_ERROR("No restart .xyz files found.");
    const std::regex pattern("^restart_step_([0-9]+)\\.xyz$");
    std::sort(names.begin(), names.end(), [&](const std::string& a, const std::string& b) {
      std::smatch am, bm;
      bool aa = std::regex_match(a, am, pattern), bb = std::regex_match(b, bm, pattern);
      if (aa != bb) return aa;
      if (aa) {
        std::string x = am[1], y = bm[1];
        auto xi = x.find_first_not_of('0'), yi = y.find_first_not_of('0');
        x = xi == x.npos ? "0" : x.substr(xi); y = yi == y.npos ? "0" : y.substr(yi);
        if (x.size() != y.size()) return x.size() < y.size();
        if (x != y) return x < y;
      }
      return a < b;
    });
    const std::regex named("^restart_step_([0-9]{10})\\.xyz$");
#ifdef _WIN32
    auto output_less = [](const std::wstring& a, const std::wstring& b) {
      return CompareStringOrdinal(a.c_str(), -1, b.c_str(), -1, TRUE) == CSTR_LESS_THAN;
    };
    std::set<std::wstring, decltype(output_less)> used(output_less);
#else
    std::set<std::string> used;
#endif
    for (const auto& name : names) {
      std::smatch match;
      std::string output = std::regex_match(name, match, named) ? "hac_step_" + match[1].str() + ".out"
        : "hac_file_" + name.substr(0, name.size()-4) + ".out";
      bool duplicate = false;
      if (output.size() <= 255) {
#ifdef _WIN32
        const int length = MultiByteToWideChar(CP_ACP, 0, output.c_str(), -1, nullptr, 0);
        if (!length) PRINT_INPUT_ERROR("Cannot convert batch output filename.");
        std::wstring wide(length, L'\0');
        if (!MultiByteToWideChar(CP_ACP, 0, output.c_str(), -1, &wide[0], length))
          PRINT_INPUT_ERROR("Cannot convert batch output filename.");
        duplicate = !used.insert(wide).second;
#else
        duplicate = !used.insert(output).second;
#endif
      }
      if (output.size() > 255 || duplicate)
        output = "hac_index_" + std::to_string(files.size()) + ".out";
      if (s.hac_terms && output.size() + 6 > 255)
        PRINT_INPUT_ERROR("HAC terms output filename is too long.");
      files.push_back(s.source + "/" + name);
      outputs.push_back(output);
    }
    printf("nve_batch: %zu restart files; HAC outputs use step, filename, or index names.\n", files.size());
  }
  if (s.warmup.empty()) {
    int has_velocity = 0, ntypes = 0;
    initialize_batch_frame(input, {files.front(), "", 0, 0}, has_velocity, ntypes,
      reference_box, reference_groups, reference);
    if (!has_velocity) PRINT_INPUT_ERROR("Transport batch restarts require velocities.");
  }
  const int largest = reference.number_of_atoms;
  if (largest < 2) PRINT_INPUT_ERROR("Invalid transport restart atom count.");
  reference_box.set_is_orthogonal();
  std::string settings_name = s.potential[1];
  DP dp(s.potential[2].c_str(), largest, get_atom_symbols(settings_name));
  const int total_waves = static_cast<int>((files.size() + static_cast<size_t>(s.width) - 1) / static_cast<size_t>(s.width));
  const auto batch_begin = std::chrono::steady_clock::now();
  int wave_index = 0;
  for (size_t first = 0; first < files.size(); first += s.width) {
    ++wave_index;
    const size_t last = std::min(first + static_cast<size_t>(s.width), files.size());
    run_wave(s, input, dp, {files.begin()+first, files.begin()+last},
      {outputs.begin()+first, outputs.begin()+last},
      reference, reference_box, reference_groups, files.front(),
      wave_index, total_waves, first, files.size(), batch_begin);
  }
  return true;
#endif
}
