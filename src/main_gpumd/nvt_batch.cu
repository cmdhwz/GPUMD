#include "nvt_batch.cuh"
#include "pimd_batch.cuh"
#include "velocity.cuh"
#include "force/dp.cuh"
#include "force/force.cuh"
#include "integrate/ensemble_lan.cuh"
#include "integrate/integrate.cuh"
#include "measure/dump_restart.cuh"
#include "measure/dump_thermo.cuh"
#include "measure/dump_xyz.cuh"
#include "model/atom.cuh"
#include "model/box.cuh"
#include "model/group.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/read_file.cuh"
#include "utilities/run_input.cuh"
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <memory>
#include <set>
#include <string>
#include <vector>
#include <sys/stat.h>
#ifdef _WIN32
#include <windows.h>
#endif

namespace {
#ifdef USE_DEEPMD
using Tokens = std::vector<std::string>;
struct Segment {
  int steps = 0;
  double dt = 1.0 / TIME_UNIT_CONVERSION, t1 = 0, t2 = 0, tau = 0;
  Tokens ensemble;
  std::vector<Tokens> outputs;
};
struct Settings {
  int width = 128;
  double initial = 300;
  unsigned long long seed = static_cast<unsigned long long>(std::time(nullptr));
  bool batch = true;
  std::string source;
  Tokens potential;
  std::vector<Segment> segments;
};
struct Lane {
  Atom atom;
  Box box{};
  std::vector<Group> groups;
  GPU_Vector<double> thermo;
  std::vector<std::unique_ptr<Action>> actions;
  std::vector<int> intervals, fields;
};
enum { POSITION = 1, FORCE = 2, THERMO = 4 };

bool valid_filename(const std::string& s) {
  if (s.empty() || s == "." || s == ".." || s.back() == '.' || s.back() == ' ' ||
      s.find_first_of("/\\:*?\"<>|") != std::string::npos) return false;
  for (unsigned char c : s) if (c < 32) return false;
  return true;
}
double positive(const std::string& s) {
  double x = 0;
  if (!is_valid_real(s, &x) || !std::isfinite(x) || x <= 0)
    PRINT_INPUT_ERROR("nvt_batch requires positive finite parameters.");
  return x;
}
int positive_int(const std::string& s) {
  char* end = nullptr; errno = 0;
  long x = std::strtol(s.c_str(), &end, 10);
  if (errno || end == s.c_str() || *end || x <= 0 || x > INT_MAX)
    PRINT_INPUT_ERROR("nvt_batch requires a positive integer.");
  return static_cast<int>(x);
}
using FileId = std::pair<unsigned long long, unsigned long long>;
bool check_output_file(const std::string& path) {
#ifdef _WIN32
  HANDLE file = CreateFileA(path.c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
    nullptr, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS, nullptr);
  if (file == INVALID_HANDLE_VALUE) {
    if (GetLastError() != ERROR_FILE_NOT_FOUND)
      PRINT_INPUT_ERROR("Cannot inspect nvt_batch output path.");
    return false;
  }
  BY_HANDLE_FILE_INFORMATION info{};
  const bool ok = GetFileInformationByHandle(file, &info) != 0;
  CloseHandle(file);
  if (!ok) PRINT_INPUT_ERROR("Cannot inspect nvt_batch output path.");
  if (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)
    PRINT_INPUT_ERROR("nvt_batch output paths cannot be reparse points.");
  return true;
#else
  struct stat info{};
  if (lstat(path.c_str(), &info) != 0) {
    if (errno != ENOENT) PRINT_INPUT_ERROR("Cannot inspect nvt_batch output path.");
    return false;
  }
  if (S_ISLNK(info.st_mode)) PRINT_INPUT_ERROR("nvt_batch output paths cannot be symbolic links.");
  return true;
#endif
}
bool file_id(const std::string& path, FileId& id) {
#ifdef _WIN32
  HANDLE file = CreateFileA(path.c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                            nullptr, OPEN_EXISTING, 0, nullptr);
  if (file == INVALID_HANDLE_VALUE) return false;
  BY_HANDLE_FILE_INFORMATION info{};
  const bool ok = GetFileInformationByHandle(file, &info) != 0;
  CloseHandle(file);
  if (ok) id = {info.dwVolumeSerialNumber,
    (static_cast<unsigned long long>(info.nFileIndexHigh) << 32) | info.nFileIndexLow};
  return ok;
#else
  struct stat info{};
  if (stat(path.c_str(), &info) != 0) return false;
  id = {static_cast<unsigned long long>(info.st_dev), static_cast<unsigned long long>(info.st_ino)};
  return true;
#endif
}

__global__ void wrap_snapshot(int n, Box box, double* p) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n || (!box.pbc_x && !box.pbc_y && !box.pbc_z)) return;
  const double x = p[i], y = p[i+n], z = p[i+2*n];
  double sx = box.cpu_h[9]*x + box.cpu_h[10]*y + box.cpu_h[11]*z;
  double sy = box.cpu_h[12]*x + box.cpu_h[13]*y + box.cpu_h[14]*z;
  double sz = box.cpu_h[15]*x + box.cpu_h[16]*y + box.cpu_h[17]*z;
  if (box.pbc_x) sx -= floor(sx);
  if (box.pbc_y) sy -= floor(sy);
  if (box.pbc_z) sz -= floor(sz);
  p[i] = box.cpu_h[0]*sx + box.cpu_h[1]*sy + box.cpu_h[2]*sz;
  p[i+n] = box.cpu_h[3]*sx + box.cpu_h[4]*sy + box.cpu_h[5]*sz;
  p[i+2*n] = box.cpu_h[6]*sx + box.cpu_h[7]*sy + box.cpu_h[8]*sz;
}
void copy_lane(const GPU_Vector<double>& from, GPU_Vector<double>& to, int total, int offset, int n, int components) {
  for (int d = 0; d < components; ++d)
    CHECK(gpuMemcpy(to.data() + d*n, from.data() + d*total + offset, n*sizeof(double), gpuMemcpyDeviceToDevice));
}
void run_wave(const Settings& s, const RunInput& input, DP& dp,
              const std::vector<BatchInput>& inputs, size_t first, size_t last,
              size_t wave_idx, size_t total_waves) {
  std::vector<std::unique_ptr<Lane>> lanes;
  std::vector<Box> boxes;
  std::vector<int> offsets(1, 0);
  Atom packed;
  for (size_t i = first; i < last; ++i) {
    lanes.emplace_back(new Lane);
    Lane& lane = *lanes.back();
    int has_velocity = 0, types = 0;
    initialize_batch_frame(input, inputs[i], has_velocity, types, lane.box, lane.groups, lane.atom, i == 0);
    const int n = lane.atom.number_of_atoms;
    if (n < 2 || n > INT_MAX/9 - offsets.back()) PRINT_INPUT_ERROR("Invalid nvt_batch atom count.");
    const double volume = lane.box.get_volume();
    if (!std::isfinite(volume) || volume <= 0)
      PRINT_INPUT_ERROR("nvt_batch requires a finite positive cell volume.");
    if (!has_velocity) Velocity{}.initialize_batch_cpu(s.initial, lane.atom, s.seed, static_cast<int>(i));
    lane.box.set_is_orthogonal();
    boxes.push_back(lane.box);
    offsets.push_back(offsets.back()+n);
    packed.cpu_type.insert(packed.cpu_type.end(), lane.atom.cpu_type.begin(), lane.atom.cpu_type.end());
    packed.cpu_mass.insert(packed.cpu_mass.end(), lane.atom.cpu_mass.begin(), lane.atom.cpu_mass.end());
    packed.cpu_charge.insert(packed.cpu_charge.end(), lane.atom.cpu_charge.begin(), lane.atom.cpu_charge.end());
    packed.cpu_atom_symbol.insert(packed.cpu_atom_symbol.end(), lane.atom.cpu_atom_symbol.begin(), lane.atom.cpu_atom_symbol.end());
    if (packed.cpu_type_size.empty()) packed.cpu_type_size.assign(types, 0);
    if (static_cast<int>(packed.cpu_type_size.size()) != types) PRINT_INPUT_ERROR("Inconsistent DeePMD types.");
    for (int t : lane.atom.cpu_type) ++packed.cpu_type_size[t];
  }
  const int total = offsets.back();
  packed.number_of_atoms = total;
  packed.cpu_position_per_atom.resize(3*total);
  packed.cpu_velocity_per_atom.resize(3*total);
  for (size_t j = 0; j < lanes.size(); ++j) {
    const Atom& a = lanes[j]->atom;
    for (int d = 0; d < 3; ++d) {
      std::copy_n(a.cpu_position_per_atom.begin()+d*a.number_of_atoms, a.number_of_atoms,
                  packed.cpu_position_per_atom.begin()+d*total+offsets[j]);
      std::copy_n(a.cpu_velocity_per_atom.begin()+d*a.number_of_atoms, a.number_of_atoms,
                  packed.cpu_velocity_per_atom.begin()+d*total+offsets[j]);
    }
  }
  std::vector<Group> empty_groups;
  GPU_Vector<double> unused_thermo;
  allocate_memory_gpu(empty_groups, packed, unused_thermo);
  GPU_Vector<Box> device_boxes(boxes.size());
  device_boxes.copy_from_host(boxes.data());
  dp.reset_frame_geometry_cache();
  Ensemble_LAN lan(s.segments.front().ensemble, empty_groups);
  lan.initialize_batch(offsets, s.seed, first);
  Box dummy_box = boxes.front();
  Force force;
  bool any_outputs = false;
  for (const auto& seg : s.segments)
    if (!seg.outputs.empty()) { any_outputs = true; break; }
  if (any_outputs) {
    for (size_t j = 0; j < lanes.size(); ++j) {
      Lane& l = *lanes[j];
      allocate_memory_gpu(l.groups, l.atom, l.thermo);
    }
  }
  auto compute = [&](bool virial) {
    bool ok = s.batch ? dp.compute_frame_batch(boxes, offsets, packed.type, packed.position_per_atom,
      packed.potential_per_atom, packed.force_per_atom, packed.virial_per_atom, device_boxes.data(), 1, virial, true)
      : dp.compute_frame_reference(boxes, offsets, packed.type, packed.position_per_atom,
      packed.potential_per_atom, packed.force_per_atom, packed.virial_per_atom);
    if (!ok) PRINT_INPUT_ERROR("DeePMD cannot evaluate nvt_batch.");
  };
  long long wave_total_steps = 0;
  for (const auto& seg : s.segments) wave_total_steps += seg.steps;
  auto seg_uses_frame_virial = [&](const Segment& seg) {
    if (!s.batch) return false;
    bool has_thermo = false;
    for (const auto& tok : seg.outputs) {
      if (tok[0] == "dump_xyz") return false;
      if (tok[0] == "dump_thermo") has_thermo = true;
    }
    return has_thermo;
  };
  dp.set_frame_virial_requested(seg_uses_frame_virial(s.segments.front()));
  compute(false);
  CHECK(gpuDeviceSynchronize());
  const auto begin = std::chrono::steady_clock::now();
  long long total_steps = 0;
  int next_milestone = 1;
  double elapsed_time = 0.0;
  std::printf("nvt_batch: wave %zu/%zu (trajectories %zu-%zu/%zu, %zu lanes, %lld steps).\n",
    wave_idx, total_waves, first + 1, last, inputs.size(), lanes.size(), wave_total_steps);
  std::fflush(stdout);
  for (size_t seg_idx = 0; seg_idx < s.segments.size(); ++seg_idx) {
    const Segment& seg = s.segments[seg_idx];
    lan.set_batch_coupling(seg.tau);
    Integrate integrate;
    integrate.parse_ensemble(seg.ensemble, packed, dummy_box, empty_groups);
    for (size_t j = 0; j < lanes.size(); ++j) {
      Lane& l = *lanes[j];
      l.actions.clear(); l.intervals.clear(); l.fields.clear();
      for (auto tokens : seg.outputs) {
        int field = 0;
        std::unique_ptr<Action> action;
        if (tokens[0] == "dump_thermo") {
          auto* d = new Dump_Thermo(tokens); d->set_output_directory(inputs[first+j].output_dir + "/");
          action.reset(d); field = THERMO;
        } else if (tokens[0] == "dump_restart") {
          auto* d = new Dump_Restart(tokens); d->set_output_directory(inputs[first+j].output_dir + "/");
          action.reset(d); field = POSITION;
        } else {
          tokens[2] = inputs[first+j].output_dir + "/" + tokens[2];
          action.reset(new Dump_XYZ(tokens, l.groups, l.atom, false)); field = POSITION | THERMO;
          if (std::find(tokens.begin()+3, tokens.end(), "force") != tokens.end()) field |= FORCE;
        }
        l.intervals.push_back(positive_int(tokens[1])); l.fields.push_back(field);
        l.actions.push_back(std::move(action));
        l.actions.back()->pre_run(seg.steps, seg.dt, integrate, l.groups, l.atom, l.box, force);
      }
    }
    const bool use_frame_virial = seg_uses_frame_virial(seg);
    dp.set_frame_virial_requested(use_frame_virial);
    int min_thermo_interval = INT_MAX;
    for (size_t k = 0; k < lanes.front()->actions.size(); ++k)
      if (lanes.front()->fields[k] & THERMO)
        min_thermo_interval = std::min(min_thermo_interval, lanes.front()->intervals[k]);
    const bool keep_atomic_virial = s.batch && !use_frame_virial && min_thermo_interval <= 200;
    for (int step = 0; step < seg.steps; ++step) {
      int fields = 0;
      for (size_t k = 0; k < lanes.front()->actions.size(); ++k)
        if ((step+1) % lanes.front()->intervals[k] == 0) fields |= lanes.front()->fields[k];
      const double target = seg.t1 + (seg.t2-seg.t1) * static_cast<double>(step) / seg.steps;
      integrate.get_ensemble()->temperature = target;
      lan.advance_batch(true, seg.dt, target, packed);
      compute(!use_frame_virial && (keep_atomic_virial || (fields & THERMO) != 0));
      lan.advance_batch(false, seg.dt, target, packed);
      elapsed_time += seg.dt;
      const long long done_steps = total_steps + step + 1;
      if (wave_total_steps >= 10 && next_milestone <= 10 &&
          done_steps * 10 >= wave_total_steps * next_milestone) {
        while (next_milestone <= 10 && done_steps * 10 >= wave_total_steps * next_milestone) {
          ++next_milestone;
        }
        const double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
        const double eta_s = done_steps > 0 ? elapsed_s * double(wave_total_steps - done_steps) / double(done_steps) : 0.0;
        const double pct = 100.0 * double(done_steps) / double(wave_total_steps);
        std::printf("nvt_batch: wave %zu/%zu | %lld/%lld steps (%.0f%%) | elapsed %.1f s | ETA %.1f s\n",
          wave_idx, total_waves, done_steps, wave_total_steps, pct, elapsed_s, eta_s);
        std::fflush(stdout);
      }
      if (!fields) continue;
      const double* fv = use_frame_virial ? dp.frame_virial(static_cast<int>(lanes.size())) : nullptr;
      for (size_t j = 0; j < lanes.size(); ++j) {
        Lane& l = *lanes[j]; const int n = l.atom.number_of_atoms, off = offsets[j];
        if (fields & POSITION) {
          copy_lane(packed.position_per_atom, l.atom.position_per_atom, total, off, n, 3);
          wrap_snapshot<<<(n-1)/128+1, 128>>>(n, l.box, l.atom.position_per_atom.data());
          GPU_CHECK_KERNEL
        }
        copy_lane(packed.velocity_per_atom, l.atom.velocity_per_atom, total, off, n, 3);
        if (fields & FORCE) copy_lane(packed.force_per_atom, l.atom.force_per_atom, total, off, n, 3);
        if (fields & THERMO) {
          copy_lane(packed.potential_per_atom, l.atom.potential_per_atom, total, off, n, 1);
          if (fv) {
            lan.set_dp_frame_virial(fv + j * 9);
          } else {
            lan.set_dp_frame_virial(nullptr);
            copy_lane(packed.virial_per_atom, l.atom.virial_per_atom, total, off, n, 9);
          }
          lan.find_thermo(l.box.get_volume(), l.groups, l.atom.mass, l.atom.potential_per_atom,
                          l.atom.velocity_per_atom, l.atom.virial_per_atom, l.thermo);
        }
        for (size_t k = 0; k < l.actions.size(); ++k)
          if ((step+1) % l.intervals[k] == 0)
            l.actions[k]->end_of_step(seg.steps, step, -1, -1, elapsed_time, target,
                                      integrate, l.box, l.groups, l.thermo, l.atom, force);
      }
      lan.set_dp_frame_virial(nullptr);
    }
    for (auto& l : lanes) {
      for (auto& a : l->actions)
        a->post_run(l->atom, l->box, integrate, seg.steps, seg.dt, seg.t2);
      l->actions.clear(); l->intervals.clear(); l->fields.clear();
    }
    total_steps += seg.steps;
  }
  dp.set_frame_virial_requested(false);
  CHECK(gpuDeviceSynchronize());
  const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
  const long long dispatches = total_steps + 1;
  std::printf("nvt_batch: %s, %zu lanes, %zu segment(s), %lld dispatches, %lld model calls, step loop %.6g s.\n",
    s.batch ? "DP batch" : "DP reference", lanes.size(), s.segments.size(), dispatches,
    s.batch ? dispatches : dispatches*static_cast<long long>(lanes.size()), seconds);
}
#endif
} // namespace

bool execute_nvt_batch(const RunInput& input) {
  const auto* command = input.find_first("nvt_batch");
  if (!command) return false;
#ifndef USE_DEEPMD
  PRINT_INPUT_ERROR("nvt_batch requires a DeePMD build.");
  return true;
#else
  Settings s;
  if (command->tokens.size() == 3) s.width = positive_int(command->tokens[1]);
  else if (command->tokens.size() != 2) PRINT_INPUT_ERROR("Use nvt_batch [width] <directory|multiframe.xyz>.");
  if (s.width > 65535) PRINT_INPUT_ERROR("nvt_batch width exceeds 65535.");
  s.source = command->tokens.back();
  bool seen = false, velocity = false, dp_seen = false;
  Segment cur;
  bool seg_has_cmd = false, seg_ensemble = false, seg_timestep = false;
  std::set<std::string> seg_names{"model.xyz", "restart.xyz", "thermo.out"};
  std::set<std::string> all_output_names, all_backup_dirs;
  for (const auto& line : input.lines()) {
    const auto& t = line.tokens; if (t.empty()) continue;
    if (&line == command) { if (seen) PRINT_INPUT_ERROR("Duplicate nvt_batch."); seen = true; continue; }
    if (!seen) PRINT_INPUT_ERROR("nvt_batch must be the first command.");
    if (t[0] == "potential") {
      if (!s.segments.empty() || !s.potential.empty() || t.size() != 3)
        PRINT_INPUT_ERROR("Use potential <dp settings> <model> once before the first run.");
      s.potential = t;
    } else if (t[0] == "velocity") {
      if (!s.segments.empty() || velocity || (t.size() != 2 && t.size() != 4))
        PRINT_INPUT_ERROR("Use velocity T [seed N] once before the first run.");
      velocity = true; s.initial = positive(t[1]);
      if (t.size() == 4) {
        char* end = nullptr; errno = 0; const long seed = std::strtol(t[3].c_str(), &end, 10);
        if (t[2] != "seed" || errno || end == t[3].c_str() || *end || seed < 0 || seed > INT_MAX)
          PRINT_INPUT_ERROR("Invalid velocity seed.");
        s.seed = static_cast<unsigned long long>(seed);
      }
    } else if (t[0] == "dp_batch") {
      if (!s.segments.empty() || dp_seen || t.size() != 2 || (t[1] != "on" && t[1] != "off"))
        PRINT_INPUT_ERROR("Use dp_batch on|off once before the first run.");
      dp_seen = true; s.batch = t[1] == "on";
    } else if (t[0] == "ensemble") {
      if (seg_ensemble || t.size() != 5 || t[1] != "nvt_lan")
        PRINT_INPUT_ERROR("Use ensemble nvt_lan T_start T_stop tau at most once per run segment.");
      cur.t1 = positive(t[2]); cur.t2 = positive(t[3]); cur.tau = positive(t[4]);
      if (cur.tau < 1) PRINT_INPUT_ERROR("nvt_lan tau must be at least 1.");
      cur.ensemble = t;
      seg_ensemble = true; seg_has_cmd = true;
    } else if (t[0] == "time_step") {
      if (seg_timestep || t.size() != 2)
        PRINT_INPUT_ERROR("Use time_step at most once per run segment.");
      cur.dt = positive(t[1]) / TIME_UNIT_CONVERSION;
      seg_timestep = true; seg_has_cmd = true;
    } else if (t[0] == "dump_thermo" || t[0] == "dump_restart" || t[0] == "dump_xyz") {
      if ((t[0] == "dump_thermo" && t.size() != 2) ||
          (t[0] == "dump_restart" && t.size() != 2 && t.size() != 3) ||
          (t[0] == "dump_xyz" && t.size() < 3))
        PRINT_INPUT_ERROR("Invalid nvt_batch output command.");
      positive_int(t[1]);
      if (t[0] == "dump_xyz") {
        if (!valid_filename(t[2])) PRINT_INPUT_ERROR("nvt_batch dump_xyz requires a plain filename.");
        std::string name = t[2]; std::transform(name.begin(), name.end(), name.begin(),
          [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (!seg_names.insert(name).second) PRINT_INPUT_ERROR("nvt_batch output filenames collide within a run segment.");
        for (size_t i = 3; i < t.size(); ++i)
          if (t[i] == "charge" || t[i] == "bec" || t[i] == "unwrapped_position")
            PRINT_INPUT_ERROR("Unsupported nvt_batch XYZ quantity.");
        all_output_names.insert(t[2]);
      } else {
        for (const auto& old : cur.outputs) if (old[0] == t[0]) PRINT_INPUT_ERROR("Duplicate nvt_batch output in a run segment.");
        if (t[0] == "dump_restart" && t.size() == 3) {
          if (!valid_filename(t[2])) PRINT_INPUT_ERROR("nvt_batch dump_restart backup directory must be a plain directory name.");
          std::string name = t[2]; std::transform(name.begin(), name.end(), name.begin(),
            [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
          if (!seg_names.insert(name).second) PRINT_INPUT_ERROR("nvt_batch backup directory collides with an output filename.");
          all_backup_dirs.insert(t[2]);
        }
        all_output_names.insert(t[0] == "dump_thermo" ? "thermo.out" : "restart.xyz");
      }
      cur.outputs.push_back(t);
      seg_has_cmd = true;
    } else if (t[0] == "run") {
      if (t.size() != 2) PRINT_INPUT_ERROR("Use run <steps>.");
      if (cur.ensemble.empty()) PRINT_INPUT_ERROR("nvt_batch requires ensemble nvt_lan before run.");
      cur.steps = positive_int(t[1]);
      s.segments.push_back(cur);
      cur.steps = 0;
      cur.outputs.clear();
      seg_has_cmd = false; seg_ensemble = false; seg_timestep = false;
      seg_names = {"model.xyz", "restart.xyz", "thermo.out"};
    } else PRINT_INPUT_ERROR("Unsupported nvt_batch command.");
  }
  if (s.segments.empty() || s.potential.empty() || seg_has_cmd)
    PRINT_INPUT_ERROR("nvt_batch requires potential, ensemble, and run (with no trailing commands after the last run).");
  std::ifstream settings(s.potential[1]); auto header = get_tokens(settings);
  if (header.empty() || header[0] != "dp") PRINT_INPUT_ERROR("nvt_batch requires DeePMD settings.");
  const auto inputs = discover_batch_inputs(s.source);
  if (inputs.front().xyz_path == s.source) {
    ensure_batch_directory(s.source + ".frames");
    for (const auto& item : inputs) ensure_batch_directory(item.output_dir);
  }
  check_batch_output_directories(inputs);
  std::set<FileId> input_ids, output_ids;
  FileId id;
  for (const auto& path : {s.potential[1], s.potential[2], std::string("run.in")})
    if (file_id(path, id)) input_ids.insert(id);
  for (const auto& source : inputs) if (file_id(source.xyz_path, id)) input_ids.insert(id);
  for (const auto& item : inputs) for (const auto& name : all_output_names) {
    const std::string path = item.output_dir + "/" + name;
    if (check_output_file(path)) {
      if (!file_id(path, id)) PRINT_INPUT_ERROR("Cannot inspect nvt_batch output file identity.");
      if (input_ids.count(id)) PRINT_INPUT_ERROR("nvt_batch output collides with an input file.");
      if (!output_ids.insert(id).second) PRINT_INPUT_ERROR("nvt_batch outputs refer to the same file.");
    }
  }
  for (const auto& item : inputs) for (const auto& dir : all_backup_dirs) {
    const std::string path = item.output_dir + "/" + dir;
    if (check_output_file(path)) {
      if (!file_id(path, id)) PRINT_INPUT_ERROR("Cannot inspect nvt_batch backup directory identity.");
      if (input_ids.count(id)) PRINT_INPUT_ERROR("nvt_batch backup directory collides with an input file.");
      if (!output_ids.insert(id).second) PRINT_INPUT_ERROR("nvt_batch backup directories refer to the same path.");
    }
  }
  int largest = 0; for (const auto& item : inputs) {
    if (item.number_of_atoms < 2 || item.number_of_atoms > INT_MAX/9) PRINT_INPUT_ERROR("Invalid nvt_batch atom count.");
    largest = std::max(largest, item.number_of_atoms);
  }
  std::string settings_file = s.potential[1];
  DP dp(s.potential[2].c_str(), largest, get_atom_symbols(settings_file));
  std::vector<std::pair<size_t, size_t>> waves;
  for (size_t first = 0; first < inputs.size();) {
    size_t last = first; long long count = 0;
    while (last < inputs.size() && last-first < static_cast<size_t>(s.width) && count+inputs[last].number_of_atoms <= INT_MAX/9)
      count += inputs[last++].number_of_atoms;
    waves.emplace_back(first, last); first = last;
  }
  for (size_t w = 0; w < waves.size(); ++w) {
    run_wave(s, input, dp, inputs, waves[w].first, waves[w].second, w + 1, waves.size());
  }
  return true;
#endif
}
