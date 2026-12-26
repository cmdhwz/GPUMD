#pragma once
#include "model/box.cuh"
#include "utilities/error.cuh"
#include <climits>
#include <cstddef>
#include <cstdio>

// A device trap remains active in release builds, unlike assert.
static __device__ __forceinline__ void check_neighbor_capacity(int count, int capacity)
{
  if (count >= capacity) {
    printf("Neighbor capacity exceeded: %d >= %d\n", count, capacity);
#ifdef USE_HIP
    __builtin_trap();
#else
    asm volatile("trap;");
#endif
  }
}

template <typename Buffers>
static void allocate_small_box_neighbors(Buffers& data, size_t atoms, const Box& box, const int* cells)
{
  size_t capacity = 2000;
  if (box.batch_mode) {
    size_t candidates = atoms / box.batch_count;
    for (int i = 0; i < 3 && candidates < capacity; ++i) candidates *= cells[i];
    if (candidates < capacity) capacity = candidates;
  }
  const size_t slots = atoms * capacity;
  if (data.NN_radial.size() == atoms && data.NL_radial.size() == slots && data.NL_angular.size() == slots) return;
  if (box.batch_mode) {
    const size_t bytes = 2 * atoms * sizeof(int) + slots * (2 * sizeof(int) + 6 * sizeof(float));
    printf("Small-box neighbor storage for %d trajectories: %.1f MiB.\n",
           box.batch_count, bytes / 1048576.0);
  }
  data.NN_radial.resize(atoms);
  data.NL_radial.resize(slots);
  data.NN_angular.resize(atoms);
  data.NL_angular.resize(slots);
  data.r12.resize(slots * 6);
}

template <typename Buffers, typename ExpandedBox>
static void allocate_small_box_neighbors_het(
  Buffers& data, size_t atoms, const Box& box, const ExpandedBox* eboxes)
{
  size_t capacity = 2000;
  if (box.batch_mode) {
    size_t max_candidates = 0;
    for (int b = 0; b < box.batch_count; ++b) {
      size_t candidates = static_cast<size_t>(get_lane_size_host(box, b, static_cast<int>(atoms)));
      for (int i = 0; i < 3 && candidates < capacity; ++i) {
        candidates *= static_cast<size_t>(eboxes[b].num_cells[i]);
      }
      if (candidates > max_candidates) {
        max_candidates = candidates;
      }
    }
    if (max_candidates < capacity) {
      capacity = max_candidates;
    }
  }
  const size_t slots = atoms * capacity;
  if (data.NN_radial.size() == atoms && data.NL_radial.size() == slots) return;
  if (box.batch_mode) {
    const size_t bytes = 2 * atoms * sizeof(int) + slots * (2 * sizeof(int) + 6 * sizeof(float));
    printf("Small-box neighbor storage for %d trajectories: %.1f MiB.\n",
           box.batch_count, bytes / 1048576.0);
  }
  data.NN_radial.resize(atoms);
  data.NL_radial.resize(slots);
  data.NN_angular.resize(atoms);
  data.NL_angular.resize(slots);
  data.r12.resize(slots * 6);
}

// The descriptor and large-box force kernels use signed 32-bit component strides.
template <typename Parameters>
static void check_nep_index_range(int atoms, int dimension, const Parameters& p)
{
  const int components = (p.n_max_angular + 1) * ((p.L_max + 1) * (p.L_max + 1) - 1);
  const int limit = INT_MAX / atoms;
  if (dimension > limit || components > limit || p.MN_angular > limit || p.MN_radial > limit) {
    PRINT_INPUT_ERROR("NEP atom and component counts exceed the kernel index range.");
  }
}
