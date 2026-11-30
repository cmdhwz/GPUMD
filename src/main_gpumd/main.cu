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
#include <climits>
#include <cerrno>
#include <regex>
#include <fstream>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <cstring>

void print_welcome_information();

static bool execute_nve_batch(const RunInput& input)
{
  const auto* command = input.find_first("nve_batch");
  if (!command) return false;
#if defined(GPUMD_WPE_ENABLED) || defined(USE_NEPCG)
  PRINT_INPUT_ERROR("nve_batch requires the native atomistic NEP or qNEP backend.");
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
  std::vector<std::pair<int, std::string>> files;
  const std::regex pattern("^restart_step_([0-9]{10})\\.xyz$");
  const std::string manifest_path = directory + "/restart_manifest.txt";
  std::ifstream manifest(manifest_path);
  if (!manifest) PRINT_INPUT_ERROR(("Cannot open restart backup manifest: " + manifest_path).c_str());
  std::string name;
  while (std::getline(manifest, name)) {
    if (manifest.eof()) PRINT_INPUT_ERROR("Incomplete restart backup manifest entry.");
    if (!name.empty() && name.back() == '\r') name.pop_back();
    std::smatch match;
    if (!std::regex_match(name, match, pattern))
      PRINT_INPUT_ERROR("Invalid entry in restart backup manifest.");
    const std::string digits = match[1].str();
    errno = 0;
    const long long step = std::strtoll(digits.c_str(), nullptr, 10);
    if (errno || step <= 0 || step > INT_MAX)
      PRINT_INPUT_ERROR("Invalid restart backup step number.");
    const std::string path = directory + "/" + name;
    std::ifstream backup(path, std::ios::binary);
    if (!backup) PRINT_INPUT_ERROR(("Missing or unreadable restart backup: " + path).c_str());
    files.emplace_back(static_cast<int>(step), path);
  }
  if (manifest.bad()) PRINT_INPUT_ERROR("Failed to read restart backup manifest.");
  std::sort(files.begin(), files.end());
  if (files.empty()) PRINT_INPUT_ERROR("Restart backup manifest is empty.");
  for (size_t i = 1; i < files.size(); ++i)
    if (files[i-1].first == files[i].first) PRINT_INPUT_ERROR("Duplicate restart backup step number.");
  RunInput batch_input(lines);
  for (size_t first = 0; first < files.size(); first += batch_size) {
    std::vector<std::string> paths;
    std::vector<int> steps;
    for (size_t i = first; i < files.size() && i - first < static_cast<size_t>(batch_size); ++i) {
      steps.push_back(files[i].first);
      paths.push_back(files[i].second);
    }
    Run run(batch_input, paths, steps, temperature, files.front().second);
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
  if (execute_nve_batch(run_input)) {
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
