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
#include "run.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/main_common.cuh"
#include "utilities/run_input.cuh"
#include "utilities/read_file.cuh"
#include <algorithm>
#include <cmath>
#include <cerrno>
#include <regex>
#include <fstream>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <cstring>
#include <map>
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

static void ensure_batch_directory(const std::string& path)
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

struct BatchOutputName { std::string name; int interval; };

static bool batch_output_names_overlap(const BatchOutputName& left, const BatchOutputName& right, int steps)
{
  const std::string& a = left.name;
  const std::string& b = right.name;
  const bool aw = left.interval > 0 && !a.empty() && a.back() == '*';
  const bool bw = right.interval > 0 && !b.empty() && b.back() == '*';
  const std::string ap = aw ? a.substr(0, a.size() - 1) : a;
  const std::string bp = bw ? b.substr(0, b.size() - 1) : b;
  auto matches = [steps](const std::string& prefix, const std::string& name, int interval) {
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
  if (!aw) return matches(bp, ap, right.interval);
  if (!bw) return matches(ap, bp, left.interval);
  if (ap == bp) return true;
  const bool a_short = ap.size() < bp.size();
  const std::string& shorter = a_short ? ap : bp;
  const std::string& longer = a_short ? bp : ap;
  const int short_interval = a_short ? left.interval : right.interval;
  const int long_interval = a_short ? right.interval : left.interval;
  if (longer.compare(0, shorter.size(), shorter) != 0) return false;
  const std::string digits = longer.substr(shorter.size());
  if (digits.empty() || digits[0] == '0' || digits.size() > 10) return false;
  long long prefix = 0;
  for (char c : digits) {
    if (!std::isdigit(static_cast<unsigned char>(c))) return false;
    prefix = prefix * 10 + c - '0';
    if (prefix > steps) return false;
  }
  // The longer template writes m, while the shorter writes prefix*10^k+m.
  for (long long power = 10, lower = 1; power <= 10000000000LL; lower = power, power *= 10) {
    if (prefix > steps / power) break;
    const long long offset = prefix * power;
    const long long upper = std::min(power - 1, static_cast<long long>(steps) - offset);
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

static void check_batch_output_directories(const std::vector<BatchInput>& inputs)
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

static bool execute_nvt_batch(const RunInput& input)
{
  const auto* command = input.find_first("nvt_batch");
  if (!command) return false;
#ifndef GPUMD_WPE_ENABLED
  PRINT_INPUT_ERROR("nvt_batch requires gpumd-wpe.");
#endif
  for (const auto& line : input.lines()) {
    if (!line.tokens.empty()) {
      if (&line != command) PRINT_INPUT_ERROR("nvt_batch must be the first effective command.");
      break;
    }
  }
  int maximum = 0;
  if (command->tokens.size() != 3 || !is_valid_int(command->tokens[1], &maximum) || maximum < 1 || maximum > 128)
    PRINT_INPUT_ERROR("Use nvt_batch <batch size 1..128> <parent directory or multiframe.xyz>.");
  std::vector<std::string> lines;
  int potentials = 0, ensembles = 0, runs = 0;
  int chosen_seed = 0;
  bool thermo_seen = false, restart_seen = false;
  int run_steps = 0;
  std::string backup_directory;
  std::vector<BatchOutputName> output_names = {{"model.xyz", 0}, {"restart.xyz", 0}, {"thermo.out", 0}};
  double initial_temperature = 300.0;
  for (const auto& line : input.lines()) {
    if (line.tokens.empty() || &line == command) continue;
    const auto& t = line.tokens;
    if (runs) PRINT_INPUT_ERROR("run must be the last nvt_batch command.");
    if (t[0] == "dump_thermo" || t[0] == "dump_restart") {
      bool& seen = t[0] == "dump_thermo" ? thermo_seen : restart_seen;
      if (seen) PRINT_INPUT_ERROR("Duplicate nvt_batch output command.");
      seen = true;
      if (t[0] == "dump_restart" && t.size() == 3) backup_directory = batch_output_name(t[2]);
    } else if (t[0] == "dump_xyz") {
      if (t.size() < 3 || t[2].empty() || t[2].find_first_of("/\\:") != std::string::npos || t[2].back() == '.' || t[2].back() == ' ')
        PRINT_INPUT_ERROR("nvt_batch dump_xyz requires a filename without a directory.");
      const std::string name = batch_output_name(t[2]);
      int interval = 0;
      if (!is_valid_int(t[1], &interval) || interval <= 0) PRINT_INPUT_ERROR("Invalid nvt_batch output interval.");
      output_names.push_back({name, interval});
    }
    if (t[0] == "potential") {
      ++potentials;
      if (t.size() != 2) PRINT_INPUT_ERROR("nvt_batch requires one potential file.");
    } else if (t[0] == "ensemble") {
      ++ensembles;
      if (t.size() != 5 || t[1] != "nvt_lan") PRINT_INPUT_ERROR("nvt_batch requires ensemble nvt_lan.");
    } else if (t[0] == "run") {
      ++runs;
      if (t.size() != 2 || !is_valid_int(t[1], &run_steps) || run_steps <= 0)
        PRINT_INPUT_ERROR("Invalid nvt_batch run length.");
    } else if (t[0] == "time_step") {
      double dt = 0;
      if (t.size() != 2 || !is_valid_real(t[1], &dt) || !std::isfinite(dt) || dt <= 0)
        PRINT_INPUT_ERROR("nvt_batch requires a fixed positive time_step.");
    } else if (t[0] == "velocity") {
      if ((t.size() != 2 && t.size() != 4) || !is_valid_real(t[1], &initial_temperature) ||
          !std::isfinite(initial_temperature) || initial_temperature <= 0)
        PRINT_INPUT_ERROR("Invalid nvt_batch velocity command.");
      chosen_seed = 0;
      if (t.size() == 4 && (t[2] != "seed" || !is_valid_int(t[3], &chosen_seed) || chosen_seed <= 0))
        PRINT_INPUT_ERROR("Invalid nvt_batch velocity seed.");
    } else if (t[0] != "dump_xyz" && t[0] != "dump_thermo" && t[0] != "dump_restart" && t[0] != "kspace") {
      PRINT_INPUT_ERROR("Command is not supported with nvt_batch.");
    }
    lines.push_back(line.raw_line);
  }
  if (potentials != 1 || ensembles != 1 || runs != 1)
    PRINT_INPUT_ERROR("nvt_batch requires one potential, ensemble nvt_lan and run.");
  if (!backup_directory.empty()) output_names.push_back({backup_directory, 0});
  for (size_t i = 3; i < output_names.size(); ++i)
    for (size_t j = 0; j < i; ++j)
      if (batch_output_names_overlap(output_names[i], output_names[j], run_steps))
        PRINT_INPUT_ERROR("Conflicting nvt_batch output filenames.");
  RunInput batch_input(lines);
  const auto inputs = discover_batch_inputs(command->tokens[2]);
  if (inputs.front().xyz_path == command->tokens[2]) {
    ensure_batch_directory(command->tokens[2] + ".frames");
    for (const auto& frame : inputs) ensure_batch_directory(frame.output_dir);
  }
  check_batch_output_directories(inputs);
  const unsigned long long base_seed = chosen_seed ? chosen_seed :
    (static_cast<unsigned long long>(std::random_device{}()) << 32) ^ std::random_device{}();
  std::map<int, std::vector<int>> groups;
  for (size_t i = 0; i < inputs.size(); ++i) {
    groups[inputs[i].number_of_atoms].push_back(static_cast<int>(i));
  }
  for (const auto& group : groups) {
    for (size_t first = 0; first < group.second.size(); first += maximum) {
      const size_t last = std::min(first + static_cast<size_t>(maximum), group.second.size());
      std::vector<BatchInput> selected;
      std::vector<int> ids;
      for (size_t i = first; i < last; ++i) {
        ids.push_back(group.second[i]);
        selected.push_back(inputs[group.second[i]]);
      }
      Run run(batch_input, selected, ids, base_seed, initial_temperature);
    }
  }
  return true;
}

static bool execute_nve_batch(const RunInput& input)
{
  const auto* command = input.find_first("nve_batch");
  if (!command) return false;
#if defined(USE_NEPCG)
  PRINT_INPUT_ERROR("nve_batch is not supported by the NEPCG backend.");
#endif
  for (const auto& line : input.lines()) {
    if (!line.tokens.empty()) {
      if (&line != command) PRINT_INPUT_ERROR("nve_batch must be the first effective command.");
      break;
    }
  }
  int batch_size = 0;
  double temperature = 0;
  if (command->tokens.size() != 4 || !is_valid_int(command->tokens[1], &batch_size) ||
      batch_size <= 0 || batch_size > 65535 || !is_valid_real(command->tokens[3], &temperature) ||
      !std::isfinite(temperature) || temperature <= 0)
    PRINT_INPUT_ERROR("Use nve_batch <positive batch size> <restart directory> <positive T_ref>.");
  std::vector<std::string> lines;
  int potentials = 0, ensembles = 0, runs = 0, hacs = 0, timesteps = 0, kspaces = 0;
  for (const auto& line : input.lines()) {
    if (line.tokens.empty() || &line == command) continue;
    const auto& t = line.tokens;
    if (runs) PRINT_INPUT_ERROR("run must be the last nve_batch command.");
    if (t[0] == "potential") {
      ++potentials;
      if (t.size() != 2) PRINT_INPUT_ERROR("nve_batch potential requires exactly one file.");
    }
    else if (t[0] == "ensemble") {
      ++ensembles;
      if (t.size() != 2 || t[1] != "nve") PRINT_INPUT_ERROR("nve_batch requires ensemble nve.");
    } else if (t[0] == "run") ++runs;
    else if (t[0] == "compute_hac") ++hacs;
    else if (t[0] == "time_step") {
      ++timesteps;
      double dt = 0;
      if (t.size() != 2 || !is_valid_real(t[1], &dt) || !std::isfinite(dt) || dt <= 0)
        PRINT_INPUT_ERROR("nve_batch requires a fixed positive time_step.");
    } else if (t[0] == "kspace") ++kspaces;
    else PRINT_INPUT_ERROR("Command is not supported with nve_batch.");
    lines.push_back(line.raw_line);
  }
  if (potentials != 1 || ensembles != 1 || runs != 1 || hacs != 1 || timesteps > 1 || kspaces > 1)
    PRINT_INPUT_ERROR("nve_batch requires one potential, ensemble nve, compute_hac and run, and at most one time_step.");
  const std::string directory = command->tokens[2];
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
  std::sort(names.begin(), names.end());
  if (names.empty()) PRINT_INPUT_ERROR(("No .xyz files in restart directory: " + directory).c_str());
  const std::regex pattern("^restart_step_([0-9]{10})\\.xyz$");
  std::vector<std::string> files, outputs;
  for (const auto& name : names) {
    const std::string path = directory + "/" + name;
    std::ifstream backup(path, std::ios::binary);
    if (!backup) PRINT_INPUT_ERROR(("Unreadable restart file: " + path).c_str());
    std::smatch match;
    std::string output = std::regex_match(name, match, pattern)
      ? "hac_step_" + match[1].str() + ".out"
      : "hac_file_" + name.substr(0, name.size() - 4) + ".out";
    if (output.size() > 255) output = "hac_index_" + std::to_string(files.size()) + ".out";
    printf("nve_batch: %s -> %s\n", path.c_str(), output.c_str());
    outputs.push_back(output);
    files.push_back(path);
  }
  RunInput batch_input(lines);
  for (size_t first = 0; first < files.size(); first += batch_size) {
    const size_t last = std::min(first + static_cast<size_t>(batch_size), files.size());
    std::vector<std::string> paths(files.begin() + first, files.begin() + last);
    std::vector<std::string> output_names(outputs.begin() + first, outputs.begin() + last);
    Run run(batch_input, paths, output_names, temperature, files.front());
  }
  return true;
}

int main(int argc, char* argv[])
{
  print_welcome_information();
  print_compile_information();
  print_gpu_information();

  print_line_1();
  printf("Started running GPUMD.\n");
  print_line_2();

  CHECK(gpuDeviceSynchronize());
  const auto time_begin = std::chrono::high_resolution_clock::now();

  RunInput run_input("run.in");
  Deposition deposition;
  if (execute_nvt_batch(run_input) || execute_nve_batch(run_input)) {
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
  const auto time_finish = std::chrono::high_resolution_clock::now();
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
