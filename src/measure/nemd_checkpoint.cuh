#pragma once

#include "compact_writer.cuh"
#include "model/atom.cuh"
#include "model/box.cuh"
#include "model/group.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

inline std::vector<std::vector<char>> build_nemd_checkpoint_meta(
  const std::vector<int>& offsets,
  const std::vector<std::vector<Group>>& groups,
  const Atom& atom)
{
  const size_t lanes = groups.size();
  const int total = atom.number_of_atoms;
  if (!lanes || offsets.size() != lanes + 1 || offsets.front() != 0 || offsets.back() != total ||
      total <= 0 || atom.cpu_atom_symbol.size() != size_t(total) || atom.cpu_mass.size() != size_t(total)) {
    PRINT_INPUT_ERROR("Invalid NEMD checkpoint metadata state.\n");
  }
  std::vector<std::vector<char>> meta(lanes);
  for (size_t lane = 0; lane < lanes; ++lane) {
    const int first = offsets[lane], last = offsets[lane + 1], count = last - first;
    if (first < 0 || count <= 0 || last > total) PRINT_INPUT_ERROR("Invalid NEMD checkpoint lane.\n");
    std::vector<char>& bytes = meta[lane];
    bytes.reserve(size_t(count) * (24 + groups[lane].size() * sizeof(std::int32_t)));
    const auto append = [&bytes](const void* ptr, size_t n) {
      const char* data = static_cast<const char*>(ptr);
      bytes.insert(bytes.end(), data, data + n);
    };
    for (int i = first; i < last; ++i) {
      const std::string& symbol = atom.cpu_atom_symbol[i];
      if (symbol.empty() || symbol.size() > 16 || !std::isfinite(atom.cpu_mass[i]) || atom.cpu_mass[i] <= 0)
        PRINT_INPUT_ERROR("Invalid NEMD checkpoint atom metadata.\n");
      const std::uint32_t length = static_cast<std::uint32_t>(symbol.size());
      append(&length, sizeof(length)); append(symbol.data(), length);
      append(&atom.cpu_mass[i], sizeof(double));
    }
    const std::uint32_t group_count = static_cast<std::uint32_t>(groups[lane].size());
    append(&group_count, sizeof(group_count));
    for (const Group& group : groups[lane]) {
      if (group.number <= 0 || group.number > count || group.cpu_label.size() != size_t(count)) PRINT_INPUT_ERROR("Invalid NEMD checkpoint groups.\n");
      for (int label : group.cpu_label) {
        if (label < 0 || label >= group.number) PRINT_INPUT_ERROR("Invalid NEMD checkpoint group label.\n");
        const std::int32_t value = label; append(&value, sizeof(value));
      }
    }
  }
  return meta;
}

inline void write_nemd_checkpoint(
  CompactWriter& writer, const std::vector<std::string>& directories,
  const std::vector<int>& offsets, const std::vector<Box>& boxes,
  const std::vector<std::vector<Group>>& groups, Atom& atom,
  const double* energy_device, int step, int slot,
  const std::vector<std::vector<char>>* cached_meta = nullptr)
{
  const size_t lanes = directories.size();
  const int total = atom.number_of_atoms;
  const std::uint16_t endian = 1;
  if (!lanes || offsets.size() != lanes + 1 || boxes.size() != lanes || groups.size() != lanes ||
      offsets.front() != 0 || offsets.back() != total || total <= 0 ||
      atom.cpu_atom_symbol.size() != size_t(total) || atom.cpu_mass.size() != size_t(total) ||
      (cached_meta && cached_meta->size() != lanes) ||
      !energy_device || step <= 0 || (slot != 0 && slot != 1) ||
      *reinterpret_cast<const unsigned char*>(&endian) != 1) {
    PRINT_INPUT_ERROR("Invalid NEMD checkpoint state or unsupported byte order.\n");
  }
  std::vector<double> position(size_t(total) * 3), velocity(size_t(total) * 3), energy(2 * lanes);
  atom.position_per_atom.copy_to_host(position.data());
  atom.velocity_per_atom.copy_to_host(velocity.data());
  CHECK(gpuMemcpy(energy.data(), energy_device, energy.size() * sizeof(double), gpuMemcpyDeviceToHost));
  for (size_t lane = 0; lane < lanes; ++lane) {
    const int first = offsets[lane], last = offsets[lane + 1], count = last - first;
    const Box& box = boxes[lane];
    if (first < 0 || count <= 0 || last > total || directories[lane].empty() ||
        (box.pbc_x != 0 && box.pbc_x != 1) || (box.pbc_y != 0 && box.pbc_y != 1) ||
        (box.pbc_z != 0 && box.pbc_z != 1) || !std::isfinite(energy[2 * lane]) ||
        !std::isfinite(energy[2 * lane + 1])) {
      PRINT_INPUT_ERROR("Invalid NEMD checkpoint lane.\n");
    }
    const size_t meta_size = cached_meta ? (*cached_meta)[lane].size()
      : size_t(count) * (24 + groups[lane].size() * sizeof(std::int32_t));
    std::vector<char> bytes;
    bytes.reserve(128 + meta_size + size_t(count) * 6 * sizeof(double));
    const auto append = [&bytes](const void* ptr, size_t n) {
      const char* data = static_cast<const char*>(ptr);
      bytes.insert(bytes.end(), data, data + n);
    };
    const char magic[8] = {'N','E','M','D','C','P','1','\0'};
    append(magic, sizeof(magic));
    const std::int64_t numbers[] = {step, count};
    const std::int32_t pbc[] = {box.pbc_x, box.pbc_y, box.pbc_z};
    append(numbers, sizeof(numbers)); append(pbc, sizeof(pbc));
    for (int i = 0; i < 9; ++i) {
      if (!std::isfinite(box.cpu_h[i])) PRINT_INPUT_ERROR("Invalid NEMD checkpoint box.\n");
      append(&box.cpu_h[i], sizeof(double));
    }
    append(energy.data() + 2 * lane, 2 * sizeof(double));
    if (cached_meta) {
      append((*cached_meta)[lane].data(), (*cached_meta)[lane].size());
    } else {
      for (int i = first; i < last; ++i) {
        const std::string& symbol = atom.cpu_atom_symbol[i];
        if (symbol.empty() || symbol.size() > 16 || !std::isfinite(atom.cpu_mass[i]) || atom.cpu_mass[i] <= 0)
          PRINT_INPUT_ERROR("Invalid NEMD checkpoint atom metadata.\n");
        const std::uint32_t length = static_cast<std::uint32_t>(symbol.size());
        append(&length, sizeof(length)); append(symbol.data(), length);
        append(&atom.cpu_mass[i], sizeof(double));
      }
      const std::uint32_t group_count = static_cast<std::uint32_t>(groups[lane].size());
      append(&group_count, sizeof(group_count));
      for (const Group& group : groups[lane]) {
        if (group.number <= 0 || group.number > count || group.cpu_label.size() != size_t(count)) PRINT_INPUT_ERROR("Invalid NEMD checkpoint groups.\n");
        for (int label : group.cpu_label) {
          if (label < 0 || label >= group.number) PRINT_INPUT_ERROR("Invalid NEMD checkpoint group label.\n");
          const std::int32_t value = label; append(&value, sizeof(value));
        }
      }
    }
    std::vector<double> lane_values(static_cast<size_t>(count), 0.0);
    const double natural_to_A_per_fs = 1.0 / TIME_UNIT_CONVERSION;
    for (int field = 0; field < 2; ++field) {
      const std::vector<double>& values = field ? velocity : position;
      for (int d = 0; d < 3; ++d) {
        for (int i = 0; i < count; ++i) {
          const double value = values[size_t(d) * total + first + i] * (field ? natural_to_A_per_fs : 1.0);
          if (!std::isfinite(value)) PRINT_INPUT_ERROR("Non-finite NEMD checkpoint atom state.\n");
          lane_values[i] = value;
        }
        append(lane_values.data(), lane_values.size() * sizeof(double));
      }
    }
    writer.replace(directories[lane] + "/nemd_slot" + std::to_string(slot) + ".bin", std::move(bytes));
  }
}
