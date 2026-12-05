/* DeePMD type indices are meaningful only in the exported model order. */
#pragma once
#include <sstream>
#include <string>
#include <vector>

inline std::string dp_type_map_error(
  const std::vector<std::string>& settings, const std::vector<std::string>& model, int model_count)
{
  std::ostringstream error;
  if (settings.empty() || settings.size() > static_cast<size_t>(model_count) ||
      model.size() != static_cast<size_t>(model_count)) {
    error << "Cannot validate DeePMD type order: settings [";
  } else {
    size_t mismatch = 0;
    while (mismatch < settings.size() && settings[mismatch] == model[mismatch]) ++mismatch;
    if (mismatch == settings.size()) return {};
    error << "DeePMD type mismatch at position " << mismatch + 1 << ": settings [";
  }
  for (size_t i = 0; i < settings.size(); ++i) error << (i ? " " : "") << settings[i];
  error << "]; model [";
  for (size_t i = 0; i < model.size(); ++i) error << (i ? " " : "") << model[i];
  error << "] (model type count " << model_count << ").";
  return error.str();
}
