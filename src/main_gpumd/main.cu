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

#include "deposition.cuh"
#include "batch_pressure.cuh"
#include "measure/slab_dynamics.cuh"
#include "pimd_batch.cuh"
#include "run.cuh"
#include "utilities/error.cuh"
#include "utilities/batch_diagnostics.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/main_common.cuh"
#include "utilities/run_input.cuh"
#include "utilities/read_file.cuh"
#include <algorithm>
#include <cmath>
#include <climits>
#include <cerrno>
#include <regex>
#include <fstream>
#include <iomanip>
#include <map>
#include <memory>
#include <sstream>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <cstring>
#include <random>
#include <set>
#include <cctype>
#include "model/read_xyz.cuh"
#include "model/atom.cuh"
#include "model/group.cuh"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dirent.h>
#include <sys/stat.h>
#endif

void print_welcome_information();

static BatchShard shard;

#if defined(__GLIBC__)
// GPUMD and WPE write mesh and model information directly to libc stdout.
class BatchMeshLog {
  FILE* destination = stdout;
  FILE* filter = nullptr;
  std::set<std::string> meshes;
  std::set<std::string> summaries;
  std::string summary;
  bool filter_summaries = false;
  bool concise_models = false;
  bool line_start = true;

  static bool summary_line(const std::string& line)
  {
    const char* prefixes[] = {
      "    type ", "    has the ", "    radial cutoff = ", "    angular cutoff = ",
      "    cutoff = ", "    (", "    MN_radial = ", "    enlarged MN_radial = ",
      "    enlarged MN_angular = ", "    n_max_radial = ", "    n_max_angular = ",
      "    basis_size_radial = ", "    basis_size_angular = ", "    l_max_3body = ",
      "    has_q_", "    ANN = ", "    number of neural network parameters = ",
      "    number of descriptor parameters = ", "    total number of parameters = "
    };
    for (const char* prefix : prefixes)
      if (line.compare(0, std::strlen(prefix), prefix) == 0) return true;
    return false;
  }

  static ssize_t write(void* cookie, const char* data, size_t size)
  {
    auto& log = *static_cast<BatchMeshLog*>(cookie);
    const char* end = data + size;
    while (data < end) {
      const char* newline = static_cast<const char*>(std::memchr(data, '\n', end - data));
      size_t length = newline ? size_t(newline + 1 - data) : size_t(end - data);
      if (log.filter_summaries && log.line_start && newline) {
        constexpr char nep_header[] = "Use the NEP4 potential with ";
        constexpr char charge_header[] = "Use the NEP4-Charge";
        constexpr char summary_end[] = "    total number of parameters = ";
        const std::string line(data, length);
        const bool start = line.compare(0, sizeof(nep_header) - 1, nep_header) == 0 ||
          line.compare(0, sizeof(charge_header) - 1, charge_header) == 0;
        if (log.summary.empty() && start) {
          log.summary = line;
          data += length;
          continue;
        }
        if (!log.summary.empty() && summary_line(line)) {
          log.summary += line;
          if (line.compare(0, sizeof(summary_end) - 1, summary_end) == 0) {
            if (log.summaries.insert(log.summary).second) {
              if (!log.concise_models) {
                if (std::fwrite(log.summary.data(), 1, log.summary.size(), log.destination) != log.summary.size()) return 0;
              } else {
                size_t first = 0;
                while (first < log.summary.size()) {
                  const size_t last = log.summary.find('\n', first) + 1;
                  const std::string part = log.summary.substr(first, last - first);
                  if (first == 0 || part.find("    radial cutoff = ") == 0 ||
                      part.find("    angular cutoff = ") == 0 || part.find("    cutoff = ") == 0 ||
                      part.find("    ANN = ") == 0 || part.find("    total number of parameters = ") == 0)
                    if (std::fwrite(part.data(), 1, part.size(), log.destination) != part.size()) return 0;
                  first = last;
                }
              }
            }
            log.summary.clear();
          }
          data += length;
          continue;
        }
      }
      if (!log.summary.empty()) {
        if (std::fwrite(log.summary.data(), 1, log.summary.size(), log.destination) != log.summary.size()) return 0;
        log.summary.clear();
      }
      constexpr char engine[] = "Potential engine: Wisevolve Potential Engine ";
      if (log.filter_summaries && log.line_start && newline && length >= sizeof(engine) &&
          std::memcmp(data, engine, sizeof(engine) - 1) == 0 && !log.summaries.emplace(data, length).second) {
        data += length;
        continue;
      }
      constexpr char prefix[] = "PPPM mesh: ";
      bool duplicate = log.line_start && newline && length >= sizeof(prefix) &&
        std::memcmp(data, prefix, sizeof(prefix) - 1) == 0 &&
        !log.meshes.emplace(data, length).second;
      if (!duplicate && std::fwrite(data, 1, length, log.destination) != length) return 0;
      log.line_start = newline != nullptr;
      data += length;
    }
    return std::fflush(log.destination) == 0 ? static_cast<ssize_t>(size) : 0;
  }

public:
  explicit BatchMeshLog(bool enabled, bool deduplicate_models, bool concise = false)
    : filter_summaries(deduplicate_models), concise_models(concise)
  {
    if (!enabled) return;
    cookie_io_functions_t io{};
    io.write = write;
    filter = fopencookie(this, "w", io);
    if (filter) {
      std::fflush(destination);
      std::setvbuf(filter, nullptr, _IOLBF, 0);
      stdout = filter;
    }
  }
  ~BatchMeshLog()
  {
    if (filter) {
      std::fflush(filter);
      if (!summary.empty()) std::fwrite(summary.data(), 1, summary.size(), destination);
      stdout = destination;
      std::fclose(filter);
    }
  }
};
#endif

void ensure_batch_directory(const std::string& path)
{
#ifdef _WIN32
  if (!CreateDirectoryA(path.c_str(), nullptr) && GetLastError() != ERROR_ALREADY_EXISTS)
    PRINT_INPUT_ERROR(("Cannot create batch output directory: " + path).c_str());
  DWORD attributes = GetFileAttributesA(path.c_str());
  if (attributes == INVALID_FILE_ATTRIBUTES || !(attributes & FILE_ATTRIBUTE_DIRECTORY))
    PRINT_INPUT_ERROR(("Invalid batch output directory: " + path).c_str());
#else
  if (mkdir(path.c_str(), 0777) != 0 && errno != EEXIST)
    PRINT_INPUT_ERROR(("Cannot create batch output directory: " + path).c_str());
  struct stat info;
  if (stat(path.c_str(), &info) != 0 || !S_ISDIR(info.st_mode))
    PRINT_INPUT_ERROR(("Invalid batch output directory: " + path).c_str());
#endif
}

static std::string batch_output_name(std::string name)
{
#ifdef _WIN32
  std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return std::tolower(c); });
#endif
  return name;
}

struct BatchOutputName { std::string name; int interval; std::string kind = ""; };

static bool wall_enabled(const std::vector<std::string>& tokens, bool require_log = false)
{
  double k = 0;
  int interval = 1000;
  return tokens.size() >= 5 && tokens[0] == "restrain_oh" &&
    is_valid_real(tokens[4], &k) && k > 0 &&
    (!require_log || tokens.size() < 7 || tokens[5] == "only" || tokens[6] == "only" ||
     (is_valid_int(tokens[6], &interval) && interval != 0));
}

static std::set<std::string> wall_selection(
  const std::vector<std::string>& t, const std::set<std::string>& names)
{
  const auto only = std::find(t.begin(), t.end(), "only");
  if (only == t.end()) return {};
  if (names.empty())
    PRINT_INPUT_ERROR("restrain_oh only requires batch cases, restart stems or driven HNEMD axes.");
  if (only - t.begin() < 5 || only + 1 == t.end())
    PRINT_INPUT_ERROR("restrain_oh requires wall parameters and at least one name after only.");
  std::set<std::string> selected;
  for (auto it = only + 1; it != t.end(); ++it) {
    if (!names.count(*it) || !selected.insert(*it).second)
      PRINT_INPUT_ERROR(("Unknown or repeated restrain_oh selection: " + *it).c_str());
  }
  return selected;
}

static void check_wall_selection(const RunInput& input, const std::vector<BatchInput>& cases)
{
  if (!input.contains("restrain_oh")) return;
  std::set<std::string> names;
  for (const auto& item : cases) names.insert(batch_case_name(item.output_dir));
  const auto* command = input.find_first("hnemd_batch");
  for (const auto& line : input.lines()) {
    if (&line == command && cases.empty()) names = {"x", "y", "z"};
    const auto& t = line.tokens;
    if (!t.empty() && t[0] == "restrain_oh") wall_selection(t, names);
  }
}

static bool batch_output_names_overlap(const BatchOutputName& left, int left_steps, const BatchOutputName& right, int right_steps)
{
  const std::string& a = left.name;
  const std::string& b = right.name;
  const bool aw = left.interval > 0 && !a.empty() && a.back() == '*';
  const bool bw = right.interval > 0 && !b.empty() && b.back() == '*';
  const std::string ap = aw ? a.substr(0, a.size() - 1) : a;
  const std::string bp = bw ? b.substr(0, b.size() - 1) : b;
  auto matches = [](const std::string& prefix, const std::string& name, int interval, int steps) {
    if (name.size() <= prefix.size() || name.compare(0, prefix.size(), prefix) != 0 || name[prefix.size()] == '0') return false;
    long long value = 0;
    for (size_t i = prefix.size(); i < name.size(); ++i) {
      if (!std::isdigit(static_cast<unsigned char>(name[i]))) return false;
      value = value * 10 + name[i] - '0';
      if (value > steps) return false;
    }
    return value > 0 && value % interval == 0;
  };
  if (!aw && !bw) return ap == bp;
  if (!aw) return matches(bp, ap, right.interval, right_steps);
  if (!bw) return matches(ap, bp, left.interval, left_steps);
  if (ap == bp) {
    long long a = left.interval, b = right.interval;
    while (b) { const long long r = a % b; a = b; b = r; }
    return (static_cast<long long>(left.interval) / a) * right.interval <= std::min(left_steps, right_steps);
  }
  const bool a_short = ap.size() < bp.size();
  const std::string& shorter = a_short ? ap : bp;
  const std::string& longer = a_short ? bp : ap;
  const int short_interval = a_short ? left.interval : right.interval;
  const int long_interval = a_short ? right.interval : left.interval;
  const int short_steps = a_short ? left_steps : right_steps;
  const int long_steps = a_short ? right_steps : left_steps;
  if (longer.compare(0, shorter.size(), shorter) != 0) return false;
  const std::string digits = longer.substr(shorter.size());
  if (digits.empty() || digits[0] == '0' || digits.size() > 10) return false;
  long long prefix = 0;
  for (char c : digits) {
    if (!std::isdigit(static_cast<unsigned char>(c))) return false;
    prefix = prefix * 10 + c - '0';
    if (prefix > short_steps) return false;
  }
  // The longer template writes m, while the shorter writes prefix*10^k+m.
  for (long long power = 10, lower = 1; power <= 10000000000LL; lower = power, power *= 10) {
    if (prefix > short_steps / power) break;
    const long long offset = prefix * power;
    const long long upper = std::min(std::min(power - 1, static_cast<long long>(short_steps) - offset), static_cast<long long>(long_steps));
    if (upper < lower) continue;
    const bool stride_is_short = short_interval >= long_interval;
    const long long stride = stride_is_short ? short_interval : long_interval;
    const long long other = stride_is_short ? long_interval : short_interval;
    const long long residue = stride_is_short ? (stride - offset % stride) % stride : 0;
    long long m = lower + (residue - lower % stride + stride) % stride;
    for (long long attempts = 0; m <= upper && attempts < other; ++attempts, m += stride) {
      if (stride_is_short ? m % other == 0 : (m + offset) % other == 0) return true;
    }
  }
  return false;
}

void check_batch_output_directories(const std::vector<BatchInput>& inputs)
{
#ifdef _WIN32
  std::set<std::pair<DWORD, unsigned long long>> seen;
  for (const auto& input : inputs) {
    HANDLE h = CreateFileA(input.output_dir.c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
      nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
    BY_HANDLE_FILE_INFORMATION info;
    if (h == INVALID_HANDLE_VALUE) PRINT_INPUT_ERROR("Cannot inspect batch output directory.");
    const bool ok = GetFileInformationByHandle(h, &info) != 0;
    CloseHandle(h);
    if (!ok) PRINT_INPUT_ERROR("Cannot inspect batch output directory identity.");
    const auto id = std::make_pair(info.dwVolumeSerialNumber,
      (static_cast<unsigned long long>(info.nFileIndexHigh) << 32) | info.nFileIndexLow);
    if (!seen.insert(id).second) PRINT_INPUT_ERROR("Batch output directories refer to the same directory.");
  }
#else
  std::set<std::pair<dev_t, ino_t>> seen;
  for (const auto& input : inputs) {
    struct stat info;
    if (stat(input.output_dir.c_str(), &info) != 0 || !S_ISDIR(info.st_mode))
      PRINT_INPUT_ERROR("Cannot inspect batch output directory.");
    if (!seen.insert(std::make_pair(info.st_dev, info.st_ino)).second)
      PRINT_INPUT_ERROR("Batch output directories refer to the same directory.");
  }
#endif
}

static NptPressureRange parse_npt_pressure(const std::vector<std::string>& tokens, int components)
{
  const auto targets = batch_pressure_targets(tokens, components);
  NptPressureRange range{};
  for (int d = 0; d < components; ++d) {
    range.start[d] = get_double_from_token(targets[d], __FILE__, __LINE__) / PRESSURE_UNIT_CONVERSION;
    range.stop[d] = get_double_from_token(targets[components + d], __FILE__, __LINE__) / PRESSURE_UNIT_CONVERSION;
  }
  return range;
}

static double batch_qnep_cutoff(const RunInput& input)
{
  const auto* potential = input.find_first("potential");
  if (!potential || potential->tokens.size() != 2) return 0;
  std::ifstream model(potential->tokens[1]);
  if (!model) return 0;
  auto tokens = get_tokens(model);
  if (tokens.empty()) return 0;
  const std::string kind = tokens[0];
  const bool zbl = kind == "nep4_zbl_charge1" || kind == "nep4_zbl_charge2";
  if (!zbl && kind != "nep4_charge1" && kind != "nep4_charge2") return 0;
  if (zbl) get_tokens(model);
  tokens = get_tokens(model);
  double cutoff = 0;
  if (tokens.size() != 5 || !is_valid_real(tokens[1], &cutoff) || !std::isfinite(cutoff) || cutoff <= 0) return 0;
  return static_cast<float>(cutoff);
}

static bool execute_structure_batch(const RunInput& input)
{
  const auto* command = input.find_first("npt_batch");
  if (!command) command = input.find_first("nvt_batch");
  if (!command) return false;
#if defined(USE_NEPCG)
  PRINT_INPUT_ERROR("Structure batch is not supported by the NEPCG backend.");
#endif
  for (const auto& line : input.lines()) {
    if (!line.tokens.empty()) {
      if (&line != command) PRINT_INPUT_ERROR("Structure batch must be the first effective command.");
      break;
    }
  }
  size_t maximum = 128;
  size_t argument_count = command->tokens.size();
  StructureBackend backend = StructureBackend::Auto;
  bool restart_input = false;
  if (command->tokens[0] == "nvt_batch" && argument_count >= 3 &&
      (command->tokens.back() == "native" || command->tokens.back() == "wpe")) {
    const std::string& first = command->tokens[1];
    const bool looks_like_size = !first.empty() &&
      ((first[0] >= '0' && first[0] <= '9') ||
       ((first[0] == '+' || first[0] == '-') && first.size() > 1 &&
        first[1] >= '0' && first[1] <= '9'));
    if (argument_count != 3 || !looks_like_size) {
      backend = command->tokens.back() == "native" ? StructureBackend::Native : StructureBackend::Wpe;
#ifndef GPUMD_WPE_ENABLED
      if (backend == StructureBackend::Wpe)
        PRINT_INPUT_ERROR("nvt_batch wpe requires a WPE build. Use native with standard gpumd.");
#endif
      --argument_count;
    }
  }
  if (command->tokens[0] == "nvt_batch" && argument_count >= 3 &&
      command->tokens[argument_count - 1] == "restart") {
    const std::string& first = command->tokens[1];
    const bool looks_like_size = !first.empty() &&
      ((first[0] >= '0' && first[0] <= '9') ||
       ((first[0] == '+' || first[0] == '-') && first.size() > 1 &&
        first[1] >= '0' && first[1] <= '9'));
    if (argument_count != 3 || !looks_like_size) {
      restart_input = true;
      --argument_count;
    }
  }
  if (argument_count == 3) {
    const char* value = command->tokens[1].c_str();
    char* end;
    errno = 0;
    const long requested = std::strtol(value, &end, 0);
    if (errno || end == value || *end || requested < 1 || requested > 65535)
      PRINT_INPUT_ERROR("Structure batch size must be an integer in [1, 65535].");
    maximum = static_cast<size_t>(requested);
  } else if (argument_count != 2) {
    PRINT_INPUT_ERROR("Use nvt_batch [batch size] <source> [restart] [native|wpe] or npt_batch [batch size] <source>.");
  }
  const auto& source = command->tokens[argument_count - 1];
  const auto inputs = discover_batch_inputs(source, restart_input);
  check_wall_selection(input, inputs);
  NptPressureSchedule pressures;
  BatchTemperatureSchedule temperatures;
  std::map<std::string, int> case_ids;
  if (input.contains("npt_pressure") || input.contains("batch_temperature")) {
    for (size_t i = 0; i < inputs.size(); ++i) {
      case_ids.emplace(batch_case_name(inputs[i].output_dir), static_cast<int>(i));
    }
  }
  int pressure_components = 0;
  std::vector<std::string> lines;
  int potentials = 0, ensembles = 0, runs = 0;
  int chosen_seed = 0;
  bool thermo_seen = false, restart_seen = false;
  bool velocity_seen = false, pending = false, fix_seen = false;
  bool heat_output_seen = false, geometry_seen = false, shc_seen = false, wall_active = false;
  bool compact_seen = false, compact_data_seen = false, checkpoint_ever_seen = false;
  bool nve_stage = false, heat_stage = false, heat_seen = false, prior_npt = false, hac_seen = false, hac_terms_seen = false;
  int hac_interval = 0, hac_nc = 0;
  int run_steps = 0;
  unsigned long long steps_per_trajectory = 0;
  std::string backup_directory;
  std::set<std::string> backup_directories;
  std::vector<std::pair<BatchOutputName, int>> previous_outputs;
  std::vector<BatchOutputName> output_names = {{"model.xyz", 0}, {"restart.xyz", 0}, {"thermo.out", 0}};
  for (const auto& line : input.lines()) {
    if (wall_enabled(line.tokens, true)) {
      output_names.push_back({"oh_wall.out", 0, ""});
      break;
    }
  }
  if (input.contains("compute_proton_hopping")) {
    output_names.push_back({"proton_hopping.out", 0, ""});
    output_names.push_back({"proton_events.out", 0, ""});
    bool detail = false, geometry = false;
    for (const auto& line : input.lines()) {
      if (line.tokens.empty() || line.tokens[0] != "compute_proton_hopping") continue;
      for (size_t i = 5; i < line.tokens.size(); ++i) {
        detail = detail || line.tokens[i] == "detail";
        geometry = geometry || line.tokens[i] == "geometry";
      }
    }
    if (detail) {
      output_names.push_back({"proton_initial.out", 0, ""});
      output_names.push_back({"proton_segments.out", 0, ""});
    }
    if (geometry) output_names.push_back({"proton_geometry.out", 0, ""});
  }
  if (input.contains("compute_hac")) {
    output_names.push_back({"hac.out", 0, ""});
    output_names.push_back({"hac_terms.out", 0, ""});
  }
  const size_t reserved_outputs = output_names.size();
  double initial_temperature = 300.0;
  const double cutoff = batch_qnep_cutoff(input);
  const bool normalize_pppm = backend == StructureBackend::Wpe && cutoff > 0 && input.contains("compute_interface_shc");
  for (const auto& line : input.lines()) {
    if (line.tokens.empty() || &line == command) continue;
    const auto& t = line.tokens;
    pending = true;
    if (t[0] == "dump_thermo" || t[0] == "dump_restart") {
      int interval = 0;
      if ((t[0] == "dump_thermo" && t.size() != 2) ||
          (t[0] == "dump_restart" && t.size() != 2 && t.size() != 3) ||
          !is_valid_int(t[1], &interval) || interval <= 0)
        PRINT_INPUT_ERROR("Invalid batch output command.");
      bool& seen = t[0] == "dump_thermo" ? thermo_seen : restart_seen;
      if (seen) PRINT_INPUT_ERROR(("Duplicate " + command->tokens[0] + " output command.").c_str());
      seen = true;
      if (t[0] == "dump_restart" && t.size() == 3) {
        backup_directory = batch_output_name(t[2]);
        if (backup_directory.empty() || backup_directory == "." || backup_directory == ".." ||
            backup_directory.find_first_of("/\\:") != std::string::npos ||
            backup_directory.back() == '.' || backup_directory.back() == ' ')
          PRINT_INPUT_ERROR("Invalid batch restart backup directory.");
        for (unsigned char c : backup_directory) if (c < 32)
          PRINT_INPUT_ERROR("Invalid batch restart backup directory.");
        if (!backup_directories.insert(backup_directory).second)
          PRINT_INPUT_ERROR("Structure batch restart backup directory must differ between runs.");
      }
    } else if (t[0] == "dump_xyz" || t[0] == "dump_netcdf") {
      if (t.size() < 3 || t[2].empty() || t[2].find_first_of("/\\:") != std::string::npos || t[2].back() == '.' || t[2].back() == ' ')
        PRINT_INPUT_ERROR(("Structure batch " + t[0] + " requires a filename without a directory.").c_str());
      const std::string name = batch_output_name(t[2]);
      int interval = 0;
      if (!is_valid_int(t[1], &interval) || interval <= 0) PRINT_INPUT_ERROR("Invalid batch output interval.");
      if (t[0] == "dump_netcdf" && name.find('*') != std::string::npos) PRINT_INPUT_ERROR("Structure batch dump_netcdf does not support wildcard filenames.");
      output_names.push_back({name, interval, t[0]});
    }
    if (t[0] == "potential") {
      ++potentials;
      if (t.size() != 2 || potentials != 1 || runs) PRINT_INPUT_ERROR("Structure batch requires one potential file before the first run.");
    } else if (t[0] == "ensemble") {
      ++ensembles;
      if (nve_stage) PRINT_INPUT_ERROR("The NVE stage must be the final structure-batch stage.");
      nve_stage = t.size() == 2 && t[1] == "nve";
      heat_stage = t.size() >= 2 && t[1] == "heat_lan";
      if (heat_seen && !heat_stage)
        PRINT_INPUT_ERROR("Only heat_lan stages may follow a heat_lan stage.");
      if (heat_stage && (command->tokens[0] != "nvt_batch" || prior_npt || t.size() != 7))
        PRINT_INPUT_ERROR("Batch heat_lan requires group baths in nvt_batch without NPT.");
      if (heat_stage) heat_seen = true;
      if (heat_stage) {
        double temperature, coupling, delta;
        if (!is_valid_real(t[2], &temperature) || !is_valid_real(t[3], &coupling) ||
            !is_valid_real(t[4], &delta) || !std::isfinite(temperature) ||
            !std::isfinite(coupling) || !std::isfinite(delta) || temperature <= 0 ||
            coupling < 1 || std::abs(delta) >= temperature)
          PRINT_INPUT_ERROR("Invalid batch heat_lan temperatures or coupling.");
      }
      if (nve_stage) {
        if (command->tokens[0] != "nvt_batch" || runs == 0 || prior_npt)
          PRINT_INPUT_ERROR("NVE requires a preceding NVT run in nvt_batch.");
      }
      temperatures.emplace_back();
      pressure_components = 0;
      if (t.size() >= 2 && (t[1] == "npt_scr" || t[1] == "npt_ber")) {
        prior_npt = true;
        if ((t.size() != 8 && t.size() != 12 && t.size() != 18) ||
            (t[1] != "npt_ber" && t[1] != "npt_scr"))
          PRINT_INPUT_ERROR("npt_batch requires ensemble npt_ber or npt_scr with 1, 3 or 6 pressures.");
        for (size_t i = 5; i < t.size(); ++i) {
          double value;
          if (!is_valid_real(t[i], &value) || !std::isfinite(value))
            PRINT_INPUT_ERROR("Nonfinite npt_batch pressure parameter.");
        }
        pressure_components = (t.size() - 6) / 2;
        pressures.emplace_back();
      } else if (!nve_stage && !heat_stage && (t.size() != 5 || t[1] != "nvt_lan")) {
        PRINT_INPUT_ERROR("nvt_batch requires ensemble nvt_lan.");
      }
      if (ensembles != 1) PRINT_INPUT_ERROR("Structure batch requires one ensemble per run.");
      for (int i = 2; !nve_stage && !heat_stage && i < 5; ++i) {
        double value = 0;
        if (!is_valid_real(t[i], &value) || !std::isfinite(value) || value <= 0 || (i == 4 && value < 1))
          PRINT_INPUT_ERROR("Invalid batch ensemble parameters.");
      }
    } else if (t[0] == "batch_temperature") {
      double start, stop;
      if (ensembles != 1 || nve_stage || heat_stage || t.size() != 4 || !is_valid_real(t[2], &start) ||
          !is_valid_real(t[3], &stop) || !std::isfinite(start) || !std::isfinite(stop) ||
          start <= 0 || stop <= 0)
        PRINT_INPUT_ERROR("Use batch_temperature <case> <positive start K> <positive stop K> after ensemble.");
      const auto id = case_ids.find(t[1]);
      if (id == case_ids.end()) PRINT_INPUT_ERROR(("Unknown batch_temperature case: " + t[1]).c_str());
      if (!temperatures.back().emplace(id->second, std::make_pair(start, stop)).second)
        PRINT_INPUT_ERROR(("Duplicate batch_temperature for " + t[1]).c_str());
      continue;
    } else if (t[0] == "fix") {
      if (fix_seen || (t.size() != 2 && t.size() != 3)) PRINT_INPUT_ERROR("Invalid or duplicate batch fix command.");
      fix_seen = true;
    } else if (t[0] == "nemd_output") {
      int merge = 0;
      if (!heat_stage || ensembles != 1 || compact_seen || geometry_seen || t.size() != 3 ||
          t[1] != "compact" || !is_valid_int(t[2], &merge) || merge <= 0)
        PRINT_INPUT_ERROR("Use nemd_output compact <positive merge> once after heat_lan and before geometry.");
      compact_seen = true;
    } else if (t[0] == "nemd_checkpoint") {
      int interval = 0;
      if (!heat_stage || !compact_seen || checkpoint_ever_seen || t.size() != 2 ||
          !is_valid_int(t[1], &interval) || interval <= 0)
        PRINT_INPUT_ERROR("Use nemd_checkpoint <positive interval> once after nemd_output in one heat_lan stage.");
      checkpoint_ever_seen = true;
      for (const char* name : {"nemd_slot0.bin", "nemd_slot1.bin", "nemd_slot0.bin.tmp", "nemd_slot1.bin.tmp"})
        output_names.push_back({name, 0, "checkpoint"});
    } else if (slab_command(t[0])) {
      heat_output_seen = true;
      for (const auto& path : slab_action(t)->interface_output_paths())
        output_names.push_back({batch_output_name(path), 0, "slab"});
    } else if (t[0] == "compute" || t[0] == "interface_geometry" || t[0] == "compute_interface_profile" || t[0] == "compute_interface_dos" || t[0] == "compute_interface_shc") {
      heat_output_seen = true;
      if (t[0] == "compute") {
        if (t.size() != 5 || t[4] != "temperature") PRINT_INPUT_ERROR("Batch heat compute supports temperature only.");
        output_names.push_back({"compute.out", 0, "compute"});
      } else if (t[0] == "interface_geometry") {
        if (t.size() != 3 || t[2].empty() || t[2].find_first_of("/\\:") != std::string::npos) PRINT_INPUT_ERROR("Invalid batch interface geometry prefix.");
        if (compact_seen && (t[2] == "." || t[2] == ".." || t[2].find_first_of(" \t*?\"<>|") != std::string::npos || t[2].back() == '.'))
          PRINT_INPUT_ERROR("Invalid compact interface geometry prefix.");
        if (compact_seen) for (unsigned char c : t[2]) if (c < 32) PRINT_INPUT_ERROR("Invalid compact interface geometry prefix.");
        if (geometry_seen) PRINT_INPUT_ERROR("Duplicate batch interface geometry.");
        geometry_seen = true;
        for (const char* suffix : {"_geometry.json", "_groups.dat", "_bins.dat"})
          output_names.push_back({batch_output_name(t[2] + suffix), 0, "geometry"});
      } else if (t[0] == "compute_interface_dos" || t[0] == "compute_interface_shc") {
        const bool shc = t[0] == "compute_interface_shc";
        compact_data_seen = true;
        if (!geometry_seen || !spectrum_prefix(t))
          PRINT_INPUT_ERROR("Invalid batch spectrum command or missing earlier geometry.");
        if (shc && shc_seen) PRINT_INPUT_ERROR("Only one batch interface SHC is allowed per run.");
        shc_seen = shc_seen || shc;
        const auto& prefix = t[spectrum_prefix(t)];
        if (!shc && t.size() == 15)
          output_names.push_back({batch_output_name(prefix + "_composition.out"), 0, "spectrum"});
        if (shc && t.size() > spectrum_prefix(t)+1 && t.back() == "1")
          output_names.push_back({batch_output_name(prefix + "_pol.out"), 0, "spectrum"});
        if (prefix.empty() || prefix == "." || prefix == ".." || prefix.find_first_of("/\\:*?\"<>|") != std::string::npos || prefix.back() == '.' || prefix.back() == ' ')
          PRINT_INPUT_ERROR("Invalid batch interface spectrum prefix.");
        for (unsigned char c : prefix) if (c < 32) PRINT_INPUT_ERROR("Invalid batch interface spectrum prefix.");
        if (compact_seen) {
          output_names.push_back({batch_output_name(prefix + (shc ? "_shc.bin" : "_vacf.bin")), 0, "spectrum"});
        } else if (shc) {
          for (const char* suffix : {"_plane_flux.out", "_shc_correlation.out", "_shc.out", "_shc_blocks.out"})
            output_names.push_back({batch_output_name(prefix + suffix), 0, "spectrum"});
        } else {
          for (const char* suffix : {"_vacf.out", "_vdos.out"})
            output_names.push_back({batch_output_name(prefix + suffix), 0, "spectrum"});
        }
      } else {
        compact_data_seen = true;
        if (!geometry_seen) PRINT_INPUT_ERROR("Batch interface profile requires earlier geometry.");
        if ((t.size() != 5 && !(t.size() == 7 && t[5] == "stress" && (t[6] == "0" || t[6] == "1"))) ||
            t[4].empty() || t[4].find_first_of("/\\:") != std::string::npos) PRINT_INPUT_ERROR("Invalid batch interface profile filename.");
        if (t.size() == 7 && t[6] == "1") output_names.push_back({"interface_stress.out", 0, "stress"});
        if (compact_seen && (t[4] == "." || t[4] == ".." || t[4].find_first_of("*?\"<>|") != std::string::npos || t[4].back() == '.' || t[4].back() == ' '))
          PRINT_INPUT_ERROR("Invalid compact interface profile filename.");
        if (compact_seen) for (unsigned char c : t[4]) if (c < 32) PRINT_INPUT_ERROR("Invalid compact interface profile filename.");
        output_names.push_back({batch_output_name(t[4]), 0, "profile"});
      }
    } else if (t[0] == "compute_qhc") {
      if (command->tokens[0] != "nvt_batch" || ensembles != 1 || heat_stage || prior_npt)
        PRINT_INPUT_ERROR("compute_qhc requires a fixed-cell nvt_batch NVT or NVE stage.");
    } else if (t[0] == "compute_hac") {
      int output_interval = 0;
      if (!nve_stage || ensembles != 1 || hac_seen || t.size() != 4 ||
          !is_valid_int(t[1], &hac_interval) || hac_interval <= 0 ||
          !is_valid_int(t[2], &hac_nc) || hac_nc <= 0 ||
          !is_valid_int(t[3], &output_interval) || output_interval <= 0)
        PRINT_INPUT_ERROR("Use compute_hac <interval> <Nc> <output interval> once after the final NVE ensemble.");
      hac_seen = true;
    } else if (t[0] == "hac_terms") {
      if (!nve_stage || ensembles != 1 || hac_terms_seen || t.size() != 2 ||
          (t[1] != "on" && t[1] != "off"))
        PRINT_INPUT_ERROR("Use hac_terms on|off once after the final NVE ensemble.");
      hac_terms_seen = true;
    } else if (t[0] == "npt_pressure") {
      if (ensembles != 1 || !pressure_components || t.size() < 2)
        PRINT_INPUT_ERROR("Place npt_pressure <case> <start> <stop> after ensemble and before run.");
      const auto id = case_ids.find(t[1]);
      if (id == case_ids.end()) PRINT_INPUT_ERROR(("Unknown npt_pressure case: " + t[1]).c_str());
      const auto range = parse_npt_pressure(t, pressure_components);
      if (!pressures.back().emplace(id->second, range).second)
        PRINT_INPUT_ERROR(("Duplicate npt_pressure for case " + t[1] + " in one run.").c_str());
      printf("npt_batch run %d, %s target pressure (GPa):", runs + 1, t[1].c_str());
      for (int d = 0; d < pressure_components; ++d)
        printf(" %g->%g", range.start[d] * PRESSURE_UNIT_CONVERSION, range.stop[d] * PRESSURE_UNIT_CONVERSION);
      printf("\n");
      continue; // This is an integrator schedule, not a potential-engine command.
    } else if (t[0] == "run") {
      ++runs;
      if (t.size() != 2 || !is_valid_int(t[1], &run_steps) || run_steps <= 0)
        PRINT_INPUT_ERROR("Invalid batch run length.");
      if (potentials != 1 || ensembles != 1) PRINT_INPUT_ERROR("Structure batch requires a potential and ensemble before each run.");
      if (fix_seen && (command->tokens[0] != "nvt_batch" || nve_stage || pressure_components))
        PRINT_INPUT_ERROR("Batch fix requires nvt_lan or heat_lan in nvt_batch.");
      if (shc_seen && wall_active) PRINT_INPUT_ERROR("Batch interface SHC rejects restrain_oh external forces.");
      if (compact_seen && (!geometry_seen || !compact_data_seen)) PRINT_INPUT_ERROR("Compact output requires geometry and profile or spectra.");
      if (heat_output_seen && !heat_stage) PRINT_INPUT_ERROR("Batch heat outputs require a heat_lan stage.");
      if (hac_terms_seen && !hac_seen) PRINT_INPUT_ERROR("hac_terms requires compute_hac in the same run.");
      if (hac_seen && hac_nc > run_steps / hac_interval)
        PRINT_INPUT_ERROR("HAC correlation length exceeds the number of sampled frames.");
      if (steps_per_trajectory > ULLONG_MAX - static_cast<unsigned long long>(run_steps))
        PRINT_INPUT_ERROR("Structure batch total step count is too large.");
      steps_per_trajectory += static_cast<unsigned long long>(run_steps);
      if (!backup_directory.empty()) output_names.push_back({backup_directory, 0});
      for (size_t i = reserved_outputs; i < output_names.size(); ++i) {
        for (size_t j = 0; j < i; ++j)
          if (batch_output_names_overlap(output_names[i], run_steps, output_names[j], run_steps))
            PRINT_INPUT_ERROR(("Conflicting " + command->tokens[0] + " output filenames.").c_str());
        for (const auto& old : previous_outputs)
          if (!(output_names[i].name == old.first.name && output_names[i].kind == "compute" && old.first.kind == "compute") &&
              (output_names[i].name != old.first.name || output_names[i].interval == 0 ||
               old.first.interval == 0 || output_names[i].kind != old.first.kind || output_names[i].name.back() == '*') &&
              batch_output_names_overlap(output_names[i], run_steps, old.first, old.second))
            PRINT_INPUT_ERROR(("Conflicting " + command->tokens[0] + " output filenames across runs.").c_str());
        previous_outputs.push_back({output_names[i], run_steps});
      }
      output_names.resize(reserved_outputs);
      backup_directory.clear();
      thermo_seen = restart_seen = false;
      heat_output_seen = geometry_seen = shc_seen = false;
      compact_seen = compact_data_seen = false;
      fix_seen = false;
      ensembles = 0;
      pending = false;
    } else if (t[0] == "restrain_oh") {
      wall_active = wall_enabled(t);
    } else if (t[0] == "time_step") {
      double dt = 0;
      if (t.size() != 2 || !is_valid_real(t[1], &dt) || !std::isfinite(dt) || dt <= 0)
        PRINT_INPUT_ERROR("Structure batch requires a fixed positive time_step.");
    } else if (t[0] == "velocity") {
      if (runs || velocity_seen) PRINT_INPUT_ERROR("Structure batch velocity must occur at most once before the first run.");
      velocity_seen = true;
      if ((t.size() != 2 && t.size() != 4) || !is_valid_real(t[1], &initial_temperature) ||
          !std::isfinite(initial_temperature) || initial_temperature <= 0)
        PRINT_INPUT_ERROR("Invalid batch velocity command.");
      chosen_seed = 0;
      if (t.size() == 4 && (t[2] != "seed" || !is_valid_int(t[3], &chosen_seed) || chosen_seed <= 0))
        PRINT_INPUT_ERROR("Invalid batch velocity seed.");
    } else if (t[0] != "dump_xyz" && t[0] != "dump_netcdf" && t[0] != "compute_proton_hopping" && t[0] != "restrain_oh" && t[0] != "dump_thermo" && t[0] != "dump_restart" && t[0] != "kspace") {
      PRINT_INPUT_ERROR("Command is not supported in this structure batch.");
    }
    lines.push_back(normalize_pppm && t[0] == "kspace" && t.size() == 2 && t[1] == "pppm"
      ? "kspace pppm 1.0" : line.raw_line);
    if (normalize_pppm && t[0] == "potential" && !input.contains("kspace"))
      lines.push_back("kspace pppm 1.0");
  }
  if (potentials != 1 || !runs || pending)
    PRINT_INPUT_ERROR("Structure batch requires a potential and complete ensemble/run segments.");
  if (backend == StructureBackend::Wpe && !heat_seen && !input.contains("compute_qhc"))
    PRINT_INPUT_ERROR("Explicit nvt_batch wpe requires a heat_lan stage.");
#ifdef GPUMD_WPE_ENABLED
  if (backend == StructureBackend::Wpe) maximum = std::min(maximum, size_t(WPE_MAX_QUEUE_LANES));
#endif
  RunInput batch_input(lines);
  if (restart_input || (heat_seen && cutoff > 0)) {
    if (restart_input && velocity_seen) PRINT_INPUT_ERROR("Batch restart cannot reinitialize velocities.");
    for (const auto& frame : inputs) {
      Atom atom; Box box{}; std::vector<Group> groups; int velocity = 0, types = 0;
      initialize_batch_frame(batch_input, frame, velocity, types, box, groups, atom, false);
      if (heat_seen && cutoff > 0 && (!box.pbc_x || !box.pbc_y || !box.pbc_z))
        PRINT_INPUT_ERROR("Batch heat_lan qNEP requires periodic boundaries.");
      if (!restart_input) continue;
      if (!velocity) PRINT_INPUT_ERROR("Every batch restart must contain velocities.");
      std::ifstream file(frame.xyz_path); std::string text;
      for (int i = 0; i < frame.number_of_atoms + 2; ++i)
        if (!std::getline(file, text)) PRINT_INPUT_ERROR("Incomplete batch restart.");
      while (std::getline(file, text)) if (text.find_first_not_of(" \t\r") != std::string::npos)
        PRINT_INPUT_ERROR("Batch restart must contain exactly one frame.");
    }
  }
  if (inputs.front().xyz_path == source) {
    ensure_batch_directory(source + ".frames");
    for (const auto& frame : inputs) ensure_batch_directory(frame.output_dir);
  }
  check_batch_output_directories(inputs);
  printf("%s: %zu structures, up to %zu trajectories per GPU batch.\n", command->tokens[0].c_str(),
         inputs.size(), std::min(maximum, inputs.size()));
  const unsigned long long base_seed = chosen_seed ? chosen_seed :
    (static_cast<unsigned long long>(std::random_device{}()) << 32) ^ std::random_device{}();
  StructureBatchProgress progress;
  progress.name = command->tokens[0];
  progress.stages = runs;
  std::vector<int> order;
  for (size_t i = 0; i < inputs.size(); ++i)
    if (shard.owns(i)) order.push_back(static_cast<int>(i));
  progress.total = static_cast<long double>(steps_per_trajectory) * order.size();
  progress.batches = order.size() / maximum + (order.size() % maximum != 0);
  size_t split = 0;
  if (cutoff > 0) {
    if (backend == StructureBackend::Auto) backend = StructureBackend::Native;
    if (maximum > 1 && order.size() > maximum) {
      std::vector<int> small, large;
      for (int id : order) (batch_small_box(inputs[id], cutoff) ? small : large).push_back(id);
      const size_t separate_batches = (small.size() + maximum - 1) / maximum +
                                      (large.size() + maximum - 1) / maximum;
      if (!small.empty() && !large.empty() && separate_batches == progress.batches) {
        split = small.size();
      }
      order = small;
      order.insert(order.end(), large.begin(), large.end());
    }
  }
  for (size_t first = 0; first < order.size();) {
    size_t last = std::min(first + maximum, order.size());
    if (first < split && last > split) last = split;
    ++progress.batch;
    progress.lanes = last - first;
    std::vector<BatchInput> selected;
    std::vector<int> ids;
    for (size_t i = first; i < last; ++i) {
      ids.push_back(order[i]);
      selected.push_back(inputs[order[i]]);
    }
    Run run(batch_input, selected, ids, base_seed, initial_temperature, pressures, temperatures, backend, &progress);
    first = last;
  }
  return true;
}

static bool batch_native_backend(const std::vector<std::string>& tokens, size_t backend_index)
{
  const std::string& name = tokens[0];
#if defined(USE_NEPCG)
  PRINT_INPUT_ERROR((name + " is not supported by the NEPCG backend.").c_str());
#endif
#ifdef GPUMD_WPE_ENABLED
  bool native = false;
#else
  bool native = true;
#endif
  if (tokens.size() > backend_index) {
    if (tokens[backend_index] == "native") native = true;
    else if (tokens[backend_index] == "wpe") native = false;
    else PRINT_INPUT_ERROR((name + " backend must be wpe or native.").c_str());
  }
#ifndef GPUMD_WPE_ENABLED
  if (!native) PRINT_INPUT_ERROR((name + " wpe backend requires a WPE build. Replace wpe with native to use GPUMD's built-in backend.").c_str());
#endif
  return native;
}

static std::vector<std::string> list_restart_names(const std::string& directory)
{
  std::vector<std::string> names;
#ifdef _WIN32
  WIN32_FIND_DATAA entry;
  HANDLE search = FindFirstFileA((directory + "/*").c_str(), &entry);
  if (search == INVALID_HANDLE_VALUE)
    PRINT_INPUT_ERROR(("Cannot read restart directory: " + directory).c_str());
  do {
    const std::string name = entry.cFileName;
    if (name.size() >= 4 && name.compare(name.size() - 4, 4, ".xyz") == 0 &&
        !(entry.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY))
      names.push_back(name);
  } while (FindNextFileA(search, &entry));
  const DWORD search_error = GetLastError();
  FindClose(search);
  if (search_error != ERROR_NO_MORE_FILES)
    PRINT_INPUT_ERROR(("Failed to enumerate restart directory: " + directory).c_str());
#else
  DIR* dir = opendir(directory.c_str());
  if (!dir) PRINT_INPUT_ERROR(("Cannot read restart directory: " + directory).c_str());
  for (;;) {
    errno = 0;
    struct dirent* entry = readdir(dir);
    if (!entry) {
      const int read_error = errno;
      closedir(dir);
      if (read_error) PRINT_INPUT_ERROR(("Failed to enumerate restart directory: " + directory).c_str());
      break;
    }
    const std::string name = entry->d_name;
    if (name.size() < 4 || name.compare(name.size() - 4, 4, ".xyz") != 0) continue;
    const std::string path = directory + "/" + name;
    struct stat info;
    if (stat(path.c_str(), &info) != 0)
      PRINT_INPUT_ERROR(("Cannot inspect restart file: " + path).c_str());
    if (S_ISREG(info.st_mode)) names.push_back(name);
  }
#endif
  if (names.empty()) PRINT_INPUT_ERROR(("No .xyz files in restart directory: " + directory).c_str());
  const std::regex pattern("^restart_step_([0-9]+)\\.xyz$");
  std::sort(names.begin(), names.end(), [&pattern](const std::string& a, const std::string& b) {
    std::smatch am, bm;
    const bool a_step = std::regex_match(a, am, pattern), b_step = std::regex_match(b, bm, pattern);
    if (a_step != b_step) return a_step;
    if (a_step) {
      const std::string ad = am[1].str(), bd = bm[1].str();
      const size_t ai = ad.find_first_not_of('0'), bi = bd.find_first_not_of('0');
      const std::string av = ai == std::string::npos ? "0" : ad.substr(ai);
      const std::string bv = bi == std::string::npos ? "0" : bd.substr(bi);
      if (av.size() != bv.size()) return av.size() < bv.size();
      if (av != bv) return av < bv;
    }
    return a < b;
  });
  return names;
}

static bool execute_nve_batch(const RunInput& input)
{
  const auto* command = input.find_first("nve_batch");
  if (!command) return false;
  for (const auto& line : input.lines()) {
    if (!line.tokens.empty()) {
      if (&line != command) PRINT_INPUT_ERROR("nve_batch must be the first effective command.");
      break;
    }
  }
  int batch_size = 0;
  double temperature = 0;
  if ((command->tokens.size() != 4 && command->tokens.size() != 5) || !is_valid_int(command->tokens[1], &batch_size) ||
      batch_size <= 0 || batch_size > 65535 || !is_valid_real(command->tokens[3], &temperature) ||
      !std::isfinite(temperature) || temperature <= 0)
    PRINT_INPUT_ERROR("Use nve_batch <positive batch size> <restart directory> <positive T_ref> [wpe|native].");
  bool native_backend = batch_native_backend(command->tokens, 4);
  std::vector<std::string> lines;
  bool terms_seen = false, terms_enabled = false, hopping_detail = false, wall_active = false, wall_log = false;
  int potentials = 0, ensembles = 0, runs = 0, hacs = 0, qhcs = 0, thermos = 0, hoppings = 0, walls = 0, timesteps = 0, kspaces = 0, dp_batches = 0;
  for (const auto& line : input.lines()) {
    if (line.tokens.empty() || &line == command) continue;
    const auto& t = line.tokens;
    if (runs) PRINT_INPUT_ERROR("run must be the last nve_batch command.");
    if (t[0] == "potential") {
      ++potentials;
      if (t.size() != 2 && !(native_backend && t.size() == 3))
        PRINT_INPUT_ERROR("nve_batch potential requires a model file, or DeepMD setting and model files with native backend.");
    }
    else if (t[0] == "ensemble") {
      ++ensembles;
      if (t.size() != 2 || t[1] != "nve") PRINT_INPUT_ERROR("nve_batch requires ensemble nve.");
    } else if (t[0] == "run") ++runs;
    else if (t[0] == "compute_hac") ++hacs;
    else if (t[0] == "compute_qhc") ++qhcs;
    else if (t[0] == "dump_thermo") {
      int interval;
      if (++thermos > 1 || t.size() != 2 || !is_valid_int(t[1], &interval) || interval <= 0)
        PRINT_INPUT_ERROR("Use dump_thermo <positive interval> once in nve_batch.");
    }
    else if (t[0] == "compute_proton_hopping") {
      ++hoppings;
      hopping_detail = std::find(t.begin() + 1, t.end(), "detail") != t.end();
    }
    else if (t[0] == "restrain_oh") {
      ++walls;
      wall_active = wall_enabled(t);
      wall_log = wall_enabled(t, true);
    }
    else if (t[0] == "hac_terms") {
      if (terms_seen || t.size() != 2 || (t[1] != "on" && t[1] != "off"))
        PRINT_INPUT_ERROR("Use hac_terms on|off once in nve_batch.");
      terms_seen = true;
      terms_enabled = t[1] == "on";
    }
    else if (t[0] == "time_step") {
      ++timesteps;
      double dt = 0;
      if (t.size() != 2 || !is_valid_real(t[1], &dt) || !std::isfinite(dt) || dt <= 0)
        PRINT_INPUT_ERROR("nve_batch requires a fixed positive time_step.");
    } else if (t[0] == "kspace") ++kspaces;
    else if (t[0] == "dp_batch") {
      if (++dp_batches != 1 || !native_backend || t.size() != 2 || (t[1] != "on" && t[1] != "off"))
        PRINT_INPUT_ERROR("dp_batch requires native backend and one on or off value.");
    }
    else PRINT_INPUT_ERROR("Command is not supported with nve_batch.");
    lines.push_back(line.raw_line);
  }
  if (potentials != 1 || ensembles != 1 || runs != 1 || hacs > 1 || qhcs > 1 || hoppings > 1 || walls > 1 ||
      (!hacs && !qhcs && !thermos && !hoppings && !wall_active) || (terms_seen && !hacs) || timesteps > 1 || kspaces > 1)
    PRINT_INPUT_ERROR("nve_batch requires one potential, ensemble nve and run, and at least one measurement or restrain_oh; hac_terms requires compute_hac.");
  const std::string directory = command->tokens[2];
  const auto names = list_restart_names(directory);
  std::set<std::string> selected;
  if (const auto* wall = input.find_first("restrain_oh")) {
    std::set<std::string> stems;
    for (const auto& name : names) stems.insert(name.substr(0, name.size() - 4));
    selected = wall_selection(wall->tokens, stems);
  }
  std::vector<std::string> files, outputs;
#ifdef _WIN32
  auto output_less = [](const std::wstring& a, const std::wstring& b) {
    return CompareStringOrdinal(a.c_str(), -1, b.c_str(), -1, TRUE) == CSTR_LESS_THAN;
  };
  std::set<std::wstring, decltype(output_less)> used_outputs(output_less);
#else
  std::set<std::string> used_outputs;
#endif
  const std::regex output_pattern("^restart_step_([0-9]{10})\\.xyz$");
  const size_t extra = hoppings ? (hopping_detail ? 12 : 11) : (terms_enabled ? 6 : (wall_log ? 4 : (thermos ? 3 : 0)));
  const size_t name_limit = 255 - std::max(extra, qhcs ? size_t(18) : size_t(0)); // QHC may append an integer segment
  for (const auto& name : names) {
    const std::string path = directory + "/" + name;
    std::ifstream backup(path, std::ios::binary);
    if (!backup) PRINT_INPUT_ERROR(("Unreadable restart file: " + path).c_str());
    std::smatch match;
    std::string output = std::regex_match(name, match, output_pattern)
      ? "hac_step_" + match[1].str() + ".out"
      : "hac_file_" + name.substr(0, name.size() - 4) + ".out";
    bool duplicate = false;
    if (output.size() <= name_limit) {
#ifdef _WIN32
      const int length = MultiByteToWideChar(CP_ACP, 0, output.c_str(), -1, nullptr, 0);
      if (!length) PRINT_INPUT_ERROR("Cannot convert nve_batch output filename.");
      std::wstring wide_output(length, L'\0');
      if (!MultiByteToWideChar(CP_ACP, 0, output.c_str(), -1, &wide_output[0], length))
        PRINT_INPUT_ERROR("Cannot convert nve_batch output filename.");
      duplicate = !used_outputs.insert(wide_output).second;
#else
      duplicate = !used_outputs.insert(output).second;
#endif
    }
    if (output.size() > name_limit || duplicate)
      output = "hac_index_" + std::to_string(files.size()) + ".out";
    outputs.push_back(output);
    files.push_back(path);
  }
  RunInput batch_input(lines);
  const bool qnep = batch_qnep_cutoff(batch_input) > 0;
  if (command->tokens.size() == 4 && qnep)
    native_backend = true;
  printf("nve_batch force backend: %s\n", native_backend ? "native" : "wpe");
#ifdef GPUMD_WPE_ENABLED
  if (!native_backend) batch_size = std::min(batch_size, WPE_MAX_QUEUE_LANES);
#endif
  std::vector<std::vector<size_t>> groups;
  if (qnep || (native_backend && batch_input.find_first("potential")->tokens.size() == 2)) {
    std::map<std::string, size_t> group_index;
    for (size_t i = 0; i < files.size(); ++i) {
      const std::string key = batch_binding_key({files[i], "", 0, 0});
      auto result = group_index.emplace(key, groups.size());
      if (result.second) groups.emplace_back();
      groups[result.first->second].push_back(i);
    }
  } else {
    groups.emplace_back();
    for (size_t i = 0; i < files.size(); ++i) groups.back().push_back(i);
  }
  size_t batches = 0;
  for (const auto& group : groups) batches += (group.size() - 1) / batch_size + 1;
  printf("nve_batch: %zu trajectories, %zu batches, T_ref %g K, hac_terms %s. Details in batch_diagnostics.out.\n",
    files.size(), batches, temperature, terms_enabled ? "on" : "off");
  FILE* diagnostics = batch_diagnostics_file();
  size_t batch = 0, completed = 0;
  for (const auto& group : groups) {
    for (size_t first = 0; first < group.size(); first += batch_size) {
      const size_t last = std::min(first + static_cast<size_t>(batch_size), group.size());
      std::vector<std::string> paths, output_names;
      ++batch;
      printf("nve_batch %zu/%zu: trajectories %zu-%zu of %zu.\n", batch, batches, completed + 1, completed + last - first, files.size());
      fflush(stdout);
      fprintf(diagnostics, "nve_batch %zu/%zu\n", batch, batches);
      for (size_t i = first; i < last; ++i) {
        const size_t id = group[i];
        paths.push_back(files[id]);
        output_names.push_back(outputs[id]);
        if (qhcs)
          fprintf(diagnostics, "nve_batch: %s -> qhc%s (base name)\n", files[id].c_str(), outputs[id].substr(3).c_str());
        if (thermos)
          fprintf(diagnostics, "nve_batch: %s -> thermo%s\n", files[id].c_str(), outputs[id].substr(3).c_str());
        if (hacs || hoppings) {
          const std::string reported_output = hacs ? outputs[id] : "proton_hopping" + outputs[id].substr(3);
          fprintf(diagnostics, "nve_batch: %s -> %s\n", files[id].c_str(), reported_output.c_str());
        }
        if (wall_active) {
          const bool on = selected.empty() || selected.count(names[id].substr(0, names[id].size() - 4));
          const std::string label = !on ? "(wall off)" : wall_log ?
            "-> oh_wall" + outputs[id].substr(3) : "(wall logging disabled)";
          fprintf(diagnostics, "nve_batch: %s %s\n", files[id].c_str(), label.c_str());
        }
      }
      fflush(diagnostics);
      Run run(batch_input, paths, output_names, temperature, files[group.front()], native_backend);
      completed += last - first;
      if (hacs)
        printf("nve_batch %zu/%zu complete. HAC written for %zu/%zu trajectories.\n", batch, batches, completed, files.size());
      else
        printf("nve_batch %zu/%zu complete. %zu/%zu trajectories finished.\n", batch, batches, completed, files.size());
      fflush(stdout);
    }
  }
  return true;
}

static void parse_lane_drive(const std::vector<std::string>& t, size_t i, HnemdLane& lane)
{
  if (t.size() != i + 4 || !is_valid_int(t[i], &lane.output_interval) || lane.output_interval <= 0 ||
      !is_valid_real(t[i+1], &lane.fe_x) || !is_valid_real(t[i+2], &lane.fe_y) ||
      !is_valid_real(t[i+3], &lane.fe_z) || !std::isfinite(lane.fe_x) ||
      !std::isfinite(lane.fe_y) || !std::isfinite(lane.fe_z) ||
      (lane.fe_x != 0) + (lane.fe_y != 0) + (lane.fe_z != 0) != 1)
    PRINT_INPUT_ERROR("Single-direction HNEMD requires a positive output interval and exactly one nonzero field component.");
}

static void parse_lane_shc(const std::vector<std::string>& t, size_t i, HnemdLane& lane)
{
  if (t.size() != i + 5 || !is_valid_int(t[i], &lane.sample_interval) ||
      lane.sample_interval < 1 || lane.sample_interval > 50 ||
      !is_valid_int(t[i+1], &lane.Nc) || lane.Nc < 100 || lane.Nc > 1000 ||
      !is_valid_int(t[i+2], &lane.shc_direction) || lane.shc_direction < 0 || lane.shc_direction > 2 ||
      !is_valid_int(t[i+3], &lane.num_omega) || lane.num_omega < 0 ||
      !is_valid_real(t[i+4], &lane.max_omega) || !std::isfinite(lane.max_omega) || lane.max_omega <= 0)
    PRINT_INPUT_ERROR("SHC requires interval 1-50, Nc 100-1000, direction 0-2, nonnegative frequency count and positive max_omega.");
}

static double validate_hnemd_stage(const RunInput& batch_input, bool native_backend, HnemdLane* defaults = nullptr)
{
  int potentials = 0, ensembles = 0, runs = 0, hnemds = 0, timesteps = 0, kspaces = 0, dp_batches = 0;
  bool has_shc = false, has_wpe_check_interval = false, has_terms = false;
  double temperature = 0;
  for (const auto& line : batch_input.lines()) {
    const auto& t = line.tokens;
    if (runs) PRINT_INPUT_ERROR("run must be the last hnemd_batch command.");
    if (t[0] == "potential") {
      ++potentials;
      if (t.size() != 2 && !(native_backend && t.size() == 3))
        PRINT_INPUT_ERROR("hnemd_batch potential requires a model file, or DeepMD setting and model files with native backend.");
    } else if (t[0] == "ensemble") {
      ++ensembles;
      double end_temperature = 0, tau = 0;
      if (t.size() != 5 || t[1] != "nvt_nhc" ||
          !is_valid_real(t[2], &temperature) || !is_valid_real(t[3], &end_temperature) ||
          !is_valid_real(t[4], &tau) || !std::isfinite(temperature) ||
          !std::isfinite(end_temperature) || !std::isfinite(tau) ||
          temperature <= 0 || end_temperature != temperature || tau < 1)
        PRINT_INPUT_ERROR("hnemd_batch requires ensemble nvt_nhc T T tau with T > 0 and tau >= 1.");
    } else if (t[0] == "compute_hnemd") {
      ++hnemds;
      if (defaults) {
        parse_lane_drive(t, 1, *defaults);
        continue;
      }
      int interval = 0;
      double field = 0, y = 0, z = 0;
      if (t.size() != 5 || !is_valid_int(t[1], &interval) || interval <= 0 ||
          !is_valid_real(t[2], &field) || !is_valid_real(t[3], &y) || !is_valid_real(t[4], &z) ||
          !std::isfinite(field) || !std::isfinite(y) || !std::isfinite(z) || field <= 0 || y != 0 || z != 0)
        PRINT_INPUT_ERROR("hnemd_batch requires compute_hnemd <positive interval> <positive F> 0 0.");
    } else if (t[0] == "hnemd_terms") {
      if (has_terms || t.size() != 2 || (t[1] != "on" && t[1] != "off"))
        PRINT_INPUT_ERROR("Use hnemd_terms on|off once per driven run.");
      has_terms = true;
    } else if (t[0] == "compute_shc") {
      if (has_shc) PRINT_INPUT_ERROR("hnemd_batch accepts only one compute_shc per run.");
      if (defaults) {
        parse_lane_shc(t, 1, *defaults);
        has_shc = true;
        continue;
      }
      int direction = -1;
      double omega = 0;
      if (t.size() != 6 || !is_valid_int(t[3], &direction) || direction != 0)
        PRINT_INPUT_ERROR("Use compute_shc <sample_interval> <Nc> 0 <num_omega> <max_omega> for the three whole-cell drive directions.");
      if (!is_valid_real(t[5], &omega) || !std::isfinite(omega))
        PRINT_INPUT_ERROR("SHC max_omega must be finite.");
      has_shc = true;
    } else if (t[0] == "run") {
      ++runs;
      int steps = 0;
      if (t.size() != 2 || !is_valid_int(t[1], &steps) || steps <= 0)
        PRINT_INPUT_ERROR("hnemd_batch requires a positive run length.");
    } else if (t[0] == "time_step") {
      ++timesteps;
      double dt = 0;
      if (t.size() != 2 || !is_valid_real(t[1], &dt) || !std::isfinite(dt) || dt <= 0)
        PRINT_INPUT_ERROR("hnemd_batch requires a fixed positive time_step.");
    } else if (t[0] == "dp_batch") {
      if (++dp_batches != 1 || !native_backend || t.size() != 2 || (t[1] != "on" && t[1] != "off"))
        PRINT_INPUT_ERROR("dp_batch requires native backend and one on or off value.");
    } else if (t[0] == "wpe_batch_check_interval") {
      int interval = 0;
      if (native_backend || has_wpe_check_interval || t.size() != 2 ||
          !is_valid_int(t[1], &interval) || interval < 0)
        PRINT_INPUT_ERROR("Use wpe_batch_check_interval <nonnegative integer> once with the WPE HNEMD backend.");
      has_wpe_check_interval = true;
    } else if (t[0] == "compute_proton_hopping" && defaults && native_backend) {
      // Single-direction native lanes have separate output directories.
    } else if (t[0] == "restrain_oh") {
      // Validated when the wall is configured for the driven lanes.
    } else if (t[0] == "kspace") {
      ++kspaces;
      double spacing = 0;
      if (t.size() < 2 || t.size() > 3 ||
          (t[1] != "ewald" && t[1] != "pppm") ||
          (t[1] == "ewald" && t.size() != 2) ||
          (t.size() == 3 && (!is_valid_real(t[2], &spacing) || !(spacing >= 0.2 && spacing <= 2.0))))
        PRINT_INPUT_ERROR("kspace requires ewald or pppm [spacing between 0.2 and 2.0].");
    }
    else PRINT_INPUT_ERROR("Command is not supported with hnemd_batch.");
  }
  if (potentials != 1 || ensembles != 1 || runs != 1 || hnemds != 1 || timesteps > 1 || kspaces > 1)
    PRINT_INPUT_ERROR("hnemd_batch requires one potential, ensemble, compute_hnemd and run, and at most one time_step and kspace.");
  return temperature;
}

// Measure creates one action per keyword. The action reads its per-lane values from Atom.
static RunInput driven_input(const RunInput& input, const std::vector<HnemdLane>& lanes)
{
  std::vector<std::string> lines;
  for (const auto& line : input.lines()) {
    if (line.tokens.empty() || line.tokens[0] == "compute_shc") continue;
    if (line.tokens[0] == "run") {
      for (const auto& lane : lanes) {
        if (!lane.sample_interval) continue;
        std::ostringstream shc;
        shc << "compute_shc " << lane.sample_interval << " " << lane.Nc << " " << lane.shc_direction
            << " " << lane.num_omega << " " << std::setprecision(17) << lane.max_omega;
        lines.push_back(shc.str());
        break;
      }
    }
    lines.push_back(line.raw_line);
  }
  return RunInput(lines);
}

static bool execute_hnemd_structure_batch(
  const RunInput& input, const RunInputLine& command, int maximum)
{
  const bool single = command.tokens.size() >= 4 && command.tokens[3] == "single";
  const size_t backend_index = single ? 4 : 3;
  if (command.tokens.size() > backend_index + 1)
    PRINT_INPUT_ERROR("Use hnemd_batch <count> <source> [single] [wpe|native].");
  const int directions = single ? 1 : 3;
  if (maximum < 1 || maximum > 65535 / directions)
    PRINT_INPUT_ERROR("hnemd_batch requires 1 to 65535 total driven trajectories per wave.");
  for (const auto& line : input.lines()) {
    if (line.tokens.empty()) continue;
    if (&line != &command)
      PRINT_INPUT_ERROR("Multi-structure hnemd_batch must be the first effective command.");
    break;
  }

  const auto& source = command.tokens[2];
  const bool explicit_backend = command.tokens.size() > backend_index;
  bool native_backend = batch_native_backend(command.tokens, backend_index);
  const auto* potential = input.find_first("potential");
  if (potential && potential->tokens.size() == 3) {
#ifndef USE_DEEPMD
    PRINT_INPUT_ERROR("Multi-structure HNEMD with DeepMD requires a DeepMD build.");
#endif
    if (explicit_backend && !native_backend)
      PRINT_INPUT_ERROR("Multi-structure HNEMD with DeepMD requires the native backend.");
    native_backend = true;
  }
  const bool group_wpe = explicit_backend && !native_backend;

  const auto cases = discover_batch_inputs(source);
  check_wall_selection(input, cases);
  std::map<std::string, int> case_ids;
  std::vector<int> rng_ids(cases.size());
  std::set<int> used_ids;
  for (size_t i = 0; i < cases.size(); ++i) {
    const std::string name = batch_case_name(cases[i].output_dir);
    case_ids.emplace(name, static_cast<int>(i));
    // Stable FNV-1a case IDs keep a sample's RNG stream unchanged when regrouped or run alone.
    unsigned int hash = 2166136261u;
    for (unsigned char c : name) hash = (hash ^ c) * 16777619u;
    rng_ids[i] = single ? static_cast<int>(hash & 0x7fffffffu) : static_cast<int>(i);
    if (!used_ids.insert(rng_ids[i]).second)
      PRINT_INPUT_ERROR(("HNEMD random stream ID collision. Rename case " + name).c_str());
  }
  std::map<std::pair<int, std::string>, const RunInputLine*> overrides;
  size_t warmup_ensemble_line = 0;
  int warmup_steps = 0;
  double warmup_tau = 0;
  bool driven_done = false;
  std::vector<std::string> warmup_lines, common, driven_lines;
  std::string inherited_time_step;
  std::vector<const RunInputLine*> temperature_lines;
  bool warmup_done = false, velocity_seen = false, thermo_seen = false;
  int warmup_ensembles = 0, warmup_potentials = 0, chosen_seed = 0;
  double initial_temperature = 300.0;
  for (const auto& line : input.lines()) {
    if (&line == &command || line.tokens.empty()) continue;
    const auto& t = line.tokens;
    if (single && (t[0] == "batch_hnemd" || t[0] == "batch_shc" || t[0] == "batch_nvt")) {
      if ((t[0] == "batch_nvt") == warmup_done || driven_done)
        PRINT_INPUT_ERROR("Use batch_nvt before the warmup run and batch_hnemd/batch_shc before the driven run.");
      if (t.size() < 3 || !case_ids.count(t[1]))
        PRINT_INPUT_ERROR(("Missing or unknown case in " + line.raw_line).c_str());
      if (!overrides.emplace(std::make_pair(case_ids.at(t[1]), t[0]), &line).second)
        PRINT_INPUT_ERROR(("Duplicate " + t[0] + " for " + t[1]).c_str());
      continue;
    }
    if (warmup_done) {
      if (t[0] == "run") driven_done = true;
      driven_lines.push_back(line.raw_line);
      continue;
    }
    if (t[0] == "potential") {
      if (++warmup_potentials != 1 || (t.size() != 2 && !(native_backend && t.size() == 3)))
        PRINT_INPUT_ERROR("Multi-structure HNEMD requires one shared potential before warmup.");
      common.push_back(line.raw_line);
    } else if (t[0] == "kspace") {
      common.push_back(line.raw_line);
    } else if (t[0] == "time_step") {
      double dt = 0;
      if (!inherited_time_step.empty() || t.size() != 2 || !is_valid_real(t[1], &dt) ||
          !std::isfinite(dt) || dt <= 0)
        PRINT_INPUT_ERROR("HNEMD warmup requires a fixed positive time_step.");
      inherited_time_step = line.raw_line;
    } else if (t[0] == "velocity") {
      if (velocity_seen || (t.size() != 2 && t.size() != 4) ||
          !is_valid_real(t[1], &initial_temperature) || !std::isfinite(initial_temperature) ||
          initial_temperature <= 0)
        PRINT_INPUT_ERROR("Invalid HNEMD warmup velocity command.");
      if (t.size() == 4 && (t[2] != "seed" || !is_valid_int(t[3], &chosen_seed) || chosen_seed <= 0))
        PRINT_INPUT_ERROR("Invalid HNEMD warmup velocity seed.");
      velocity_seen = true;
    } else if (t[0] == "ensemble") {
      double start = 0, stop = 0, tau = 0;
      if (++warmup_ensembles != 1 || t.size() != 5 || t[1] != "nvt_lan" ||
          !is_valid_real(t[2], &start) || !is_valid_real(t[3], &stop) ||
          !is_valid_real(t[4], &tau) || !std::isfinite(start) || !std::isfinite(stop) ||
          !std::isfinite(tau) || start <= 0 || stop <= 0 || tau < 1)
        PRINT_INPUT_ERROR("HNEMD warmup requires ensemble nvt_lan T_start T_stop tau.");
      warmup_ensemble_line = warmup_lines.size();
      warmup_tau = tau;
    } else if (t[0] == "restrain_oh") {
      // The binding is carried from warmup into each driven lane.
    } else if (t[0] == "batch_temperature") {
      temperature_lines.push_back(&line);
      continue;
    } else if (t[0] == "dump_thermo") {
      int interval = 0;
      if (thermo_seen || t.size() != 2 || !is_valid_int(t[1], &interval) || interval <= 0)
        PRINT_INPUT_ERROR("HNEMD warmup accepts one positive dump_thermo interval.");
      thermo_seen = true;
    } else if (t[0] == "run") {
      int steps = 0;
      if (warmup_potentials != 1 || warmup_ensembles != 1 || t.size() != 2 ||
          !is_valid_int(t[1], &steps) || steps <= 0)
        PRINT_INPUT_ERROR("HNEMD warmup requires one potential, one ensemble, and a positive run length.");
      warmup_done = true;
      warmup_steps = steps;
    } else {
      PRINT_INPUT_ERROR("Command is not supported in multi-structure HNEMD warmup.");
    }
    warmup_lines.push_back(line.raw_line);
  }
  if (!warmup_done)
    PRINT_INPUT_ERROR("Multi-structure HNEMD requires a warmup run and a driven run.");

  if (!inherited_time_step.empty() && !RunInput(driven_lines).contains("time_step"))
    common.push_back(inherited_time_step);
  common.insert(common.end(), driven_lines.begin(), driven_lines.end());
  const RunInput batch_input(common);
  HnemdLane defaults;
  const double temperature = validate_hnemd_stage(batch_input, native_backend, single ? &defaults : nullptr);
  BatchTemperatureSchedule temperatures(1);
  for (const auto* line : temperature_lines) {
    const auto& t = line->tokens;
    double start = 0, stop = 0;
    if (t.size() != 4 || !is_valid_real(t[2], &start) || !is_valid_real(t[3], &stop) ||
        !std::isfinite(start) || !std::isfinite(stop) || start <= 0 || stop <= 0)
      PRINT_INPUT_ERROR("Use batch_temperature <case> <positive start K> <positive stop K>.");
    const auto item = case_ids.find(t[1]);
    if (item == case_ids.end())
      PRINT_INPUT_ERROR("Unknown batch_temperature case in HNEMD warmup.");
    if (!temperatures[0].emplace(rng_ids[item->second], std::make_pair(start, stop)).second)
      PRINT_INPUT_ERROR("Duplicate batch_temperature case in HNEMD warmup.");
  }

  using Schedule = std::pair<int, double>;
  std::vector<Schedule> schedules(cases.size(), {warmup_steps, warmup_tau});
  std::vector<HnemdLane> settings(cases.size(), defaults);
  for (const auto& entry : overrides) {
    const int id = entry.first.first;
    const auto& t = entry.second->tokens;
    if (t[0] == "batch_nvt") {
      auto& s = schedules[id];
      if (t.size() != 4 || !is_valid_int(t[2], &s.first) || s.first <= 0 ||
          !is_valid_real(t[3], &s.second) || !std::isfinite(s.second) || s.second < 1)
        PRINT_INPUT_ERROR("Use batch_nvt <case> <positive steps> <tau >= 1>.");
    } else if (t[0] == "batch_hnemd") {
      parse_lane_drive(t, 2, settings[id]);
    } else if (t.size() == 3 && t[2] == "off") {
      settings[id].sample_interval = 0;
    } else {
      parse_lane_shc(t, 2, settings[id]);
    }
  }
  int steps = 0;
  is_valid_int(batch_input.find_first("run")->tokens[1], &steps);
  double dt_fs = 1.0;
  if (const auto* dt = batch_input.find_first("time_step")) is_valid_real(dt->tokens[1], &dt_fs);
  for (size_t i = 0; i < cases.size(); ++i) {
    const auto& lane = settings[i];
    if (lane.sample_interval) {
      if (steps / lane.sample_interval < lane.Nc)
        PRINT_INPUT_ERROR(("Too few SHC frames for " + cases[i].output_dir).c_str());
      const double nyquist = 1000.0 * PI / (lane.sample_interval * dt_fs);
      if (lane.num_omega && lane.max_omega > nyquist)
        printf("Warning: %s SHC max_omega exceeds the Nyquist limit of %g rad/ps.\n",
               cases[i].output_dir.c_str(), nyquist);
    }
  }
  if (cases.front().xyz_path == source) {
    ensure_batch_directory(source + ".frames");
    for (const auto& item : cases) ensure_batch_directory(item.output_dir);
  }
  check_batch_output_directories(cases);
  const unsigned long long seed = chosen_seed ? chosen_seed :
    (static_cast<unsigned long long>(std::random_device{}()) << 32) ^ std::random_device{}();
  const size_t width = native_backend ? maximum : std::min(maximum, WPE_MAX_QUEUE_LANES / directions);
  printf("hnemd_batch: %zu structures, up to %zu structures per GPU wave.\n", cases.size(), width);
  const auto& ensemble = input.find_first("ensemble")->tokens;
  auto run_wave = [&](const std::vector<int>& indices) {
    // Only the warmup needs equal schedules. Preserve case IDs across both stages.
    std::map<Schedule, std::vector<int>> scheduled;
    for (size_t i = 0; i < indices.size(); ++i) scheduled[schedules[indices[i]]].push_back(i);
    std::vector<std::unique_ptr<HnemdWarmupState>> storage;
    std::vector<const HnemdWarmupState*> states(indices.size());
    std::vector<int> local(indices.size());
    for (const auto& batch : scheduled) {
      std::ostringstream lan;
      lan << "ensemble nvt_lan " << ensemble[2] << " " << ensemble[3] << " "
          << std::setprecision(17) << batch.first.second;
      warmup_lines[warmup_ensemble_line] = lan.str();
      warmup_lines.back() = "run " + std::to_string(batch.first.first);
      storage.emplace_back(new HnemdWarmupState);
      std::vector<BatchInput> selected;
      std::vector<int> ids;
      for (int lane : batch.second) {
        const int index = indices[lane];
        states[lane] = storage.back().get();
        local[lane] = selected.size();
        selected.push_back(cases[index]);
        ids.push_back(rng_ids[index]);
      }
      Run warmup(RunInput(warmup_lines), selected, ids, seed, initial_temperature, {}, temperatures,
        native_backend ? StructureBackend::Native : StructureBackend::Auto);
      warmup.take_hnemd_warmup(*storage.back());
    }
    auto same_binding = [&](int a, int b) {
      return states[a]->same_binding(local[a], *states[b], local[b]);
    };
    std::vector<std::vector<int>> groups(1);
    bool use_native = native_backend;
    for (int lane = 0; lane < static_cast<int>(indices.size()); ++lane) {
      if (group_wpe) {
        auto target = std::find_if(groups.begin(), groups.end(), [&](const std::vector<int>& group) {
          return group.empty() || same_binding(group.front(), lane);
        });
        if (target == groups.end()) groups.push_back({lane});
        else target->push_back(lane);
      } else {
        if (lane > 0 && !use_native && !same_binding(0, lane)) use_native = true;
        groups.front().push_back(lane);
      }
    }
    for (const auto& group : groups) {
      std::vector<const HnemdWarmupState*> warmups;
      std::vector<int> source_lanes;
      std::vector<std::string> output_lanes;
      std::vector<HnemdLane> lanes;
      for (int lane : group) {
        if (single) {
          const auto& cfg = settings[indices[lane]];
          const char axis = cfg.fe_x != 0 ? 'x' : cfg.fe_y != 0 ? 'y' : 'z';
          lanes.push_back(cfg);
          warmups.push_back(states[lane]);
          source_lanes.push_back(local[lane]);
          output_lanes.push_back(cases[indices[lane]].output_dir + "/" + axis);
          printf("HNEMD %s: field (%g %g %g) /A, interval %d, SHC interval %d.\n",
                 cases[indices[lane]].output_dir.c_str(), cfg.fe_x, cfg.fe_y, cfg.fe_z,
                 cfg.output_interval, cfg.sample_interval);
          continue;
        }
        for (char axis : {'x', 'y', 'z'}) {
          warmups.push_back(states[lane]);
          source_lanes.push_back(local[lane]);
          output_lanes.push_back(cases[indices[lane]].output_dir + "/" + axis);
        }
      }
      printf("hnemd_batch: %zu equilibrated structures, %zu driven trajectories; force backend: %s.\n",
             group.size(), source_lanes.size(), use_native ? "native" : "wpe");
      Run driven(warmups, source_lanes, output_lanes, temperature, use_native, lanes);
      if (&group == &groups.back()) storage.clear();
      if (single) driven.run_hnemd(driven_input(batch_input, lanes));
      else driven.run_hnemd(batch_input);
    }
  };
  if (((native_backend && !single) || group_wpe) && width > 1) {
    // Align queue boundaries with compatible models before slicing the input into waves.
    std::map<std::string, std::vector<int>> queues;
    for (size_t id = 0; id < cases.size(); ++id) {
      if (!shard.owns(id)) continue;
      auto& queue = queues[batch_binding_key(cases[id], !native_backend)];
      queue.push_back(id);
      if (queue.size() == width) {
        run_wave(queue);
        queue.clear();
      }
    }
    for (const auto& entry : queues)
      if (!entry.second.empty()) run_wave(entry.second);
  } else {
    std::vector<int> indices;
    for (size_t i = shard.rank; i < cases.size(); i += shard.count) {
      indices.push_back(i);
      if (indices.size() == width) {
        run_wave(indices);
        indices.clear();
      }
    }
    if (!indices.empty()) run_wave(indices);
  }
  return true;
}

static bool execute_hnemd_restart_replicas(const RunInput& input, const RunInputLine& command, int maximum)
{
  if (command.tokens.size() != 5 || command.tokens[3] != "replicas" ||
      (command.tokens[4] != "native" && command.tokens[4] != "wpe") ||
      maximum < 1 || maximum > 65535 / 3)
    PRINT_INPUT_ERROR("Use hnemd_batch <count> <restart_directory> replicas native|wpe.");
  for (const auto& line : input.lines()) {
    if (line.tokens.empty()) continue;
    if (&line != &command) PRINT_INPUT_ERROR("Restart replicas must be the first effective command.");
    break;
  }
  const bool native_backend = batch_native_backend(command.tokens, 4);
  std::vector<std::string> lines;
  for (const auto& line : input.lines())
    if (&line != &command && !line.tokens.empty()) lines.push_back(line.raw_line);
  const RunInput batch_input(lines);
  const double temperature = validate_hnemd_stage(batch_input, native_backend);
  const std::string directory = command.tokens[2];
  const auto names = list_restart_names(directory);
  std::vector<BatchInput> cases;
  std::set<std::string> used;
  for (const auto& name : names) {
    const std::string stem = name.substr(0, name.size() - 4);
    if (stem.empty() || stem == "." || stem == ".." || !used.insert(batch_output_name(stem)).second)
      PRINT_INPUT_ERROR("Restart output directory names collide.");
    const std::string output = directory + "/" + stem;
    ensure_batch_directory(output);
    cases.push_back({directory + "/" + name, output, 0, 0});
  }
  check_wall_selection(input, cases);
  check_batch_output_directories(cases);
  std::map<std::string, std::vector<size_t>> groups;
  for (size_t i = 0; i < cases.size(); ++i)
    if (shard.owns(i)) groups[batch_restart_key(batch_input, cases[i].xyz_path)].push_back(i);
  const size_t width = native_backend ? maximum : std::min(maximum, WPE_MAX_QUEUE_LANES / 3);
  for (const auto& entry : groups) {
    const auto& group = entry.second;
    for (size_t first = 0; first < group.size(); first += width) {
      std::vector<std::string> paths, outputs;
      for (size_t j = first; j < std::min(first + width, group.size()); ++j) {
        const auto& item = cases[group[j]];
        for (char axis : {'x', 'y', 'z'}) {
          paths.push_back(item.xyz_path);
          outputs.push_back(item.output_dir + "/" + axis);
        }
      }
      Run run(batch_input, paths, outputs, temperature, paths.front(), native_backend, true);
    }
  }
  return true;
}
static bool execute_hnemd_batch(const RunInput& input)
{
  const auto* command = input.find_first("hnemd_batch");
  if (!command) return false;
  int maximum = 0;
  if (command->tokens.size() >= 4 && command->tokens[3] == "replicas" &&
      is_valid_int(command->tokens[1], &maximum))
    return execute_hnemd_restart_replicas(input, *command, maximum);
  if (command->tokens.size() >= 3 && command->tokens.size() <= 5 &&
      is_valid_int(command->tokens[1], &maximum))
    return execute_hnemd_structure_batch(input, *command, maximum);
  if (command->tokens.size() != 2 && command->tokens.size() != 3)
    PRINT_INPUT_ERROR("Use hnemd_batch <restart.xyz|current> [wpe|native] or hnemd_batch <count> <source> [single] [wpe|native].");
  const bool native_backend = batch_native_backend(command->tokens, 2);
  check_wall_selection(input, {});
  std::vector<std::string> lines;
  std::vector<std::string> warmup_lines;
  int warmup_runs = 0, warmup_ensembles = 0;
  for (const auto& line : input.lines()) {
    if (line.tokens.empty() || &line == command) continue;
    if (line.line_number > command->line_number) {
      lines.push_back(line.raw_line);
      continue;
    }
    const auto& t = line.tokens;
    if (warmup_runs) PRINT_INPUT_ERROR("The warmup run must immediately precede hnemd_batch.");
    if (t[0] == "run") {
      int steps = 0;
      if (t.size() != 2 || !is_valid_int(t[1], &steps) || steps <= 0)
        PRINT_INPUT_ERROR("hnemd_batch warmup requires a positive run length.");
      ++warmup_runs;
    } else if (t[0] == "ensemble") {
      ++warmup_ensembles;
      if (t.size() < 2 || t[1].compare(0, 4, "nvt_") != 0)
        PRINT_INPUT_ERROR("hnemd_batch warmup requires an NVT ensemble.");
    } else if (t[0] != "potential" && t[0] != "time_step" && t[0] != "kspace" && t[0] != "restrain_oh" &&
               t[0] != "velocity" && t[0] != "dump_thermo" && t[0] != "dump_restart")
      PRINT_INPUT_ERROR("Unsupported hnemd_batch warmup command.");
    warmup_lines.push_back(line.raw_line);
    if (t[0] == "potential" || t[0] == "time_step" || t[0] == "kspace")
      lines.push_back(line.raw_line);
  }
  const bool warmup = !warmup_lines.empty();
  if (warmup && (command->tokens[1] != "current" || warmup_runs != 1 || warmup_ensembles != 1))
    PRINT_INPUT_ERROR("Warmup requires one NVT run followed by hnemd_batch current.");
  if (!warmup && command->tokens[1] == "current")
    PRINT_INPUT_ERROR("hnemd_batch current requires a preceding warmup run.");
  const RunInput batch_input(lines);
  const double temperature = validate_hnemd_stage(batch_input, native_backend);
  printf("hnemd_batch force backend: %s\n", native_backend ? "native" : "wpe");
  const std::vector<std::string> files(3, command->tokens[1]);
  const std::vector<std::string> outputs = {"x", "y", "z"};
  Atom state;
  Box state_box{};
  OhWallState state_wall;
  if (warmup) {
    RunInput warmup_input(warmup_lines);
    Run warmup_run(warmup_input, {}, {}, 0.0, {}, native_backend);
    warmup_run.snapshot(state, state_box, &state_wall);
  }
  Run run(batch_input, files, outputs, temperature, command->tokens[1], native_backend, true,
          warmup ? &state : nullptr, warmup ? &state_box : nullptr, warmup ? &state_wall : nullptr);
  return true;
}

int main(int argc, char* argv[])
{
  if (argc == 2 && !strcmp(argv[1], "--batch-shard-info")) {
    puts("gpumd-batch-shard-v1");
    return 0;
  }
  if (argc >= 2 && !strcmp(argv[1], "--batch-shard")) {
    if (argc != 4 || !is_valid_int(argv[2], &shard.rank) || !is_valid_int(argv[3], &shard.count) ||
        shard.rank < 0 || shard.count <= shard.rank)
      PRINT_INPUT_ERROR("Use --batch-shard <zero-based rank> <worker count>.");
    set_batch_diagnostics_shard(shard.rank, shard.count);
    printf("Independent batch worker %d of %d.\n", shard.rank + 1, shard.count);
  }
  print_welcome_information();
  print_compile_information();
  print_gpu_information();

  print_line_1();
  printf("Started running GPUMD.\n");
  print_line_2();

  CHECK(gpuDeviceSynchronize());
  const auto time_begin = std::chrono::steady_clock::now();

  RunInput run_input("run.in");
  if (shard.count > 1) {
    const auto* h = run_input.find_first("hnemd_batch");
    int width;
    if (h ? (h->tokens.size() < 3 || !is_valid_int(h->tokens[1], &width)) :
        !(run_input.contains("pimd_batch") || run_input.contains("nvt_batch") ||
          run_input.contains("npt_batch")))
      PRINT_INPUT_ERROR("Sharding needs a multi-case pimd_batch, nvt_batch, npt_batch or hnemd_batch.");
    if (run_input.contains("nve_batch") || run_input.contains("deposition"))
      PRINT_INPUT_ERROR("Unsupported combination with --batch-shard.");
  }
  if (!run_input.contains("hnemd_batch") && !run_input.contains("nve_batch") &&
      !run_input.contains("nvt_batch") && !run_input.contains("npt_batch"))
    check_wall_selection(run_input, {});
#if defined(__GLIBC__)
  const bool nve_batch = run_input.contains("nve_batch");
#ifdef GPUMD_WPE_ENABLED
  const bool transport = nve_batch || run_input.contains("hnemd_batch");
#else
  const bool transport = nve_batch;
#endif
  const bool structure = run_input.contains("nvt_batch") || run_input.contains("npt_batch") ||
                         run_input.contains("pimd_batch");
  BatchMeshLog mesh_log(transport || structure, transport || structure, structure && !transport);
#endif
  Deposition deposition;
  if (execute_pimd_batch(run_input, shard) || execute_hnemd_batch(run_input) || execute_structure_batch(run_input) || execute_nve_batch(run_input)) {
    // Each batch has already been run with a fresh Run and potential.
  } else if (!deposition.has_deposition(run_input)) {
    Run run(run_input);
  } else {
    deposition.initialize(run_input);
    for (int i = 0; i < deposition.num_subruns; ++i) {
      RunInput subrun_input = deposition.prepare_subrun(i);
      Run run(subrun_input);
    }
  }

  CHECK(gpuDeviceSynchronize());
  const auto time_finish = std::chrono::steady_clock::now();
  const std::chrono::duration<double> time_used = time_finish - time_begin;

  print_line_1();
  printf("Time used = %f s.\n", time_used.count());
  print_line_2();

  print_line_1();
  printf("Finished running GPUMD.\n");
  print_line_2();

  return EXIT_SUCCESS;
}

void print_welcome_information()
{
  printf("\n");
  printf("***************************************************************\n");
  printf("*                 Welcome to use GPUMD                        *\n");
  printf("*     (Graphics Processing Units Molecular Dynamics)          *\n");
  printf("*                   version 5.9.1                             *\n");
  printf("*              This is the gpumd executable                   *\n");
  printf("***************************************************************\n");
  printf("\n");
}
