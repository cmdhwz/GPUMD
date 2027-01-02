#pragma once

constexpr int PROTON_RING_R_BINS = 102;
constexpr size_t PROTON_RING_JOINT_SIZE = 2 * 202 * PROTON_RING_R_BINS;

struct ProtonRingBlockView {
  unsigned long long* valid_steps;
  unsigned long long* centroid;
  unsigned long long* bead;

  __device__ void record(int channel, int interval, bool contiguous, float dc, float r,
                         const float* deltas, const float* distances, int beads) const
  {
    if (contiguous) atomicAdd(valid_steps + channel, static_cast<unsigned long long>(interval));
    const int rb = r < 0 ? 0 : r >= 5 ? 101 : 1 + int(r*20);
    const size_t base = static_cast<size_t>(channel)*202*PROTON_RING_R_BINS;
    atomicAdd(centroid + base + proton_ring_bin(dc)*PROTON_RING_R_BINS + rb, 1ULL);
    for (int b = 0; b < beads; ++b) {
      const float d = distances[b];
      const int br = d < 0 ? 0 : d >= 5 ? 101 : 1 + int(d*20);
      atomicAdd(bead + base + proton_ring_bin(deltas[b])*PROTON_RING_R_BINS + br, 1ULL);
    }
  }
};
