#pragma once
#include "utilities/error.cuh"
#include "utilities/read_file.cuh"
#include <cmath>
#include <string>
#include <vector>

inline std::string batch_case_name(const std::string& output_dir)
{
  return output_dir.substr(output_dir.rfind('/') + 1);
}

// Preserve the input tokens so that PIMD can use its ordinary ensemble parser and checkpoint protocol.
inline std::vector<std::string> batch_pressure_targets(
  const std::vector<std::string>& tokens, int components)
{
  const bool scalar = tokens.size() == 4;
  if (!scalar && tokens.size() != 2u + 2 * components)
    PRINT_INPUT_ERROR("Use npt_pressure <case> followed by the starting and stopping pressures in GPa.");
  for (size_t i = 2; i < tokens.size(); ++i) {
    double value;
    if (!is_valid_real(tokens[i], &value) || !std::isfinite(value))
      PRINT_INPUT_ERROR(("Invalid npt_pressure for " + tokens[1] + ": pressures must be finite.").c_str());
  }
  if (!scalar) return std::vector<std::string>(tokens.begin() + 2, tokens.end());
  std::vector<std::string> targets(2 * components, "0");
  for (int d = 0; d < components && d < 3; ++d) {
    targets[d] = tokens[2];
    targets[components + d] = tokens[3];
  }
  return targets;
}
