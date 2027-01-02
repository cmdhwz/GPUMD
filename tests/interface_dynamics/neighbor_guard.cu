// From repository root: nvcc -std=c++14 -Isrc tests/interface_dynamics/neighbor_guard.cu src/force/neighbor.cu src/model/box.cu src/utilities/error.cu -o neighbor_guard
#include "force/neighbor.cuh"
#include <cassert>
#include <cstdio>

int main()
{
  Box box{};
  box.cpu_h[0] = box.cpu_h[4] = box.cpu_h[8] = 24.0;
  box.get_inverse();
  box.set_is_orthogonal();
  box.single_fixed_cell_md = true;
  Neighbor neighbor;
  neighbor.initialize(4.0, 2, 8);
  GPU_Vector<int> type(2, 0);
  GPU_Vector<double> positions(6);
  for (double d : {0.0, 0.01, 0.6}) {
    const double host_positions[] = {5.0 + d, 10.1 - d, 5.0, 5.0, 5.0, 5.0};
    positions.copy_from_host(host_positions);
    neighbor.find_neighbor_global(4.0, box, type, positions, true, true);
    int counts[2];
    neighbor.NN.copy_to_host(counts);
    const int expected = d == 0.6 ? 1 : 0;
    assert(counts[0] == expected && counts[1] == expected);
  }
  std::puts("neighbor_guard PASS");
}
