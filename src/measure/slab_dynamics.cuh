#pragma once
#include "action.cuh"
#include <memory>

inline size_t spectrum_prefix(const std::vector<std::string>& t)
{
  if (t[0] == "compute_interface_shc") {
    const size_t i = t.size() >= 9 && t[7] == "com" ? 8 : 7;
    if (t.size() == i+1 || (t.size() == i+3 && t[i+1] == "split_polarization" &&
        (t.back() == "0" || t.back() == "1"))) return i;
  } else if (t.size() == 10 || (t.size() == 15 && t[10] == "interface_aligned")) return 9;
  return 0;
}

inline bool slab_command(const std::string& key)
{
  return key == "compute_slab_nmd" || key == "compute_local_flux_series" || key == "dump_interface_slab";
}

class CompactWriter;
std::unique_ptr<Action> slab_action(const std::vector<std::string>& tokens,
  const std::string& directory = "", int begin = 0, int count = 0,
  CompactWriter* shared_writer = nullptr, void* stats_stream = nullptr);
class InterfaceGeometry;
std::unique_ptr<Action> stress_action(const std::vector<std::string>& tokens,
  std::shared_ptr<InterfaceGeometry> geometry, const std::string& directory = "", int begin = 0,
  CompactWriter* shared_writer = nullptr, void* stats_stream = nullptr);
void set_slab_shared_resources(Action* action, CompactWriter* writer, void* stats_stream);
