#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../../src/force/pppm_mesh.cuh"
#include <cassert>
#include <limits>

int main()
{
  PPPMMesh m{};
  const int normal[] = {16, 32, 64};
  assert(pppm_mesh_metadata(normal, 8, m) && m.points == 32768 && m.stride == 512 && m.blocks == 512);
  const int large[] = {288, 288, 2268};
  assert(pppm_mesh_metadata(large, 8, m) && m.points == 188116992);
  const int sequential[] = {1024, 1024, 512};
  assert(pppm_mesh_metadata(sequential, 8, m) && m.points > INT_MAX / 6);
  const int overflow[] = {INT_MAX, INT_MAX, INT_MAX};
  assert(!pppm_mesh_metadata(overflow, 8, m));
  assert(!pppm_mesh_metadata(normal, std::numeric_limits<size_t>::max(), m));
}
