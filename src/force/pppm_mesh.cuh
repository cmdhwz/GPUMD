#pragma once
#include <cstddef>
#include <climits>
#include <limits>

struct PPPMMesh {
  size_t stride;
  size_t points;
  size_t blocks;
};

inline bool pppm_mesh_metadata(const int k[3], size_t element_size, PPPMMesh& result)
{
  const size_t max = std::numeric_limits<size_t>::max();
  if (k[0] <= 0 || k[1] <= 0 || k[2] <= 0 || element_size == 0) return false;
  if (size_t(k[0]) > max / size_t(k[1])) return false;
  result.stride = size_t(k[0]) * k[1];
  if (result.stride > max / size_t(k[2])) return false;
  result.points = result.stride * k[2];
  if (element_size > max / 6 || result.points > max / (6 * element_size)) return false;
  result.blocks = (result.points - 1) / 64 + 1;
  return true;
}
