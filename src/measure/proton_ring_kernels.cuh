#pragma once
#include "model/box.cuh"
#include "proton_ring_clips.cuh"
#include <cmath>

struct ProtonRingPair { int hydrogen, first, second, channel; };
struct ProtonRingGeometry {
  float delta_centroid, mean_delta, variance_delta;
  float first_distance, second_distance, endpoint_distance;
  int valid_beads;
  unsigned char valid;
};
struct ProtonRingFilter { float rmin, rmax, rho, cos_angle, gap; int enabled; };
struct ProtonRingContact { float enter, exit, cos_angle; int enabled; };

constexpr int PROTON_RING_BINS = 202;
struct ProtonRingState {
  unsigned long long centroid_hist[PROTON_RING_BINS];
  unsigned long long bead_hist[PROTON_RING_BINS];
  unsigned long long valid_frames, invalid_frames, two_well, centered, channel_good;
  unsigned long long valid_steps, left_steps, right_steps;
  double sum_distance, sum_variance;
  int stable, pending, pending_count, active, onset, first_opposite;
  int probe_frames, deloc_frames, centered_frames;
  int last_valid_step, gap_open, gap_start, blocked, repair_count, conflict;
  int contact_active, contact_start;
  int contact_min_step;
  float contact_min_distance;
};
struct ProtonRingEvent {
  int pair, start, first_opposite, confirmation, end, outcome, direction;
  int probe_frames, deloc_frames, centered_frames;
  float delta, distance, variance;
  int nearest_na, nearest_cl;
  float distance_na, distance_cl;
  int contact_min_step;
  float contact_min_distance;
};

static __device__ int proton_ring_bin(float x)
{
  if (x < -2.0f) return 0;
  if (x >= 2.0f) return 201;
  return 1 + int((x + 2.0f) * 50.0f);
}

#include "proton_ring_blocks.cuh"

static __device__ void proton_ring_mic(const Box& box, double& x, double& y, double& z)
{
  if (box.is_orthogonal) {
    if (box.pbc_x) x -= nearbyint(x / box.cpu_h[0]) * box.cpu_h[0];
    if (box.pbc_y) y -= nearbyint(y / box.cpu_h[4]) * box.cpu_h[4];
    if (box.pbc_z) z -= nearbyint(z / box.cpu_h[8]) * box.cpu_h[8];
  } else {
    apply_mic(box, x, y, z);
  }
}

static __device__ void proton_ring_atom_centroid(
  int atom, int n, int beads, const double* const* positions, const Box& box, double* out)
{
  const double* base = positions[0];
  double sum[3] = {0, 0, 0};
  for (int s = 0; s < beads; ++s) {
    const double* p = positions[s];
    double x = p[atom]-base[atom], y = p[atom+n]-base[atom+n], z = p[atom+2*n]-base[atom+2*n];
    proton_ring_mic(box, x, y, z);
    sum[0] += x; sum[1] += y; sum[2] += z;
  }
  for (int d = 0; d < 3; ++d) out[d] = base[atom+d*n] + sum[d]/beads;
}

static __device__ void proton_ring_emit(
  ProtonRingEvent e, const ProtonRingPair* pairs, int n, int beads, const int* types, const int* ions, int nions,
  const double* const* positions, const Box& box, ProtonRingEvent* events, int* count)
{
  e.nearest_na = e.nearest_cl = -1;
  e.distance_na = e.distance_cl = NAN;
  if (e.outcome < 7 || e.outcome > 9) {
    e.contact_min_step = -1; e.contact_min_distance = NAN;
  }
  const ProtonRingPair p = pairs[e.pair];
  double h[3];
  if (nions) proton_ring_atom_centroid(p.hydrogen, n, beads, positions, box, h);
  for (int k = 0; k < nions; ++k) {
    const int j = ions[k];
    if (types[j] == 2 && p.channel == 1 && j == p.second) continue;
    double ion[3]; proton_ring_atom_centroid(j, n, beads, positions, box, ion);
    double x = h[0]-ion[0], y = h[1]-ion[1], z = h[2]-ion[2];
    proton_ring_mic(box, x, y, z);
    const float r = float(sqrt(x*x+y*y+z*z));
    int& id = types[j] == 3 ? e.nearest_na : e.nearest_cl;
    float& distance = types[j] == 3 ? e.distance_na : e.distance_cl;
    if (isfinite(r) && (id < 0 || r < distance)) { id = j; distance = r; }
  }
  events[atomicAdd(count, 1)] = e;
}

static __device__ void proton_ring_centroid_one(
  int n, int beads, const double* const* positions, Box host_box, const Box* device_box,
  double* centroid, int i)
{
  if(i>=n) return;
  const Box& box=device_box ? *device_box : host_box;
  const double* base=positions[0];
  double sum[3]={0,0,0};
  for(int s=0;s<beads;++s) {
    const double* p=positions[s];
    double x=p[i]-base[i], y=p[i+n]-base[i+n], z=p[i+2*n]-base[i+2*n];
    proton_ring_mic(box,x,y,z);
    sum[0]+=x;sum[1]+=y;sum[2]+=z;
  }
  for(int d=0;d<3;++d) centroid[i+d*n]=base[i+d*n]+sum[d]/beads;
}

static __device__ float proton_ring_candidate(
  const Box& box,const double* pos,int n,int h,int a,int b,const ProtonRingFilter& f)
{
  if(!f.enabled) return 1e30f;
  double x=pos[h]-pos[a],y=pos[h+n]-pos[a+n],z=pos[h+2*n]-pos[a+2*n];
  double u=pos[h]-pos[b],v=pos[h+n]-pos[b+n],w=pos[h+2*n]-pos[b+2*n];
  proton_ring_mic(box,x,y,z);proton_ring_mic(box,u,v,w);
  const double da=sqrt(x*x+y*y+z*z),db=sqrt(u*u+v*v+w*w);
  const double dx=x-u,dy=y-v,dz=z-w,r=sqrt(dx*dx+dy*dy+dz*dz);
  if(!(da>0 && db>0 && r>=f.rmin && r<=f.rmax)) return 1e30f;
  const double along=(da*da+r*r-db*db)/(2*r);
  const double rho2=fmax(0.0,da*da-along*along);
  const double angle=(da*da+db*db-r*r)/(2*da*db);
  if(along<0 || along>r || rho2>f.rho*f.rho || angle>f.cos_angle) return 1e30f;
  return float(da+db-r);
}

static __device__ void proton_ring_recheck_one(
  int n, int npairs, const int* types, const ProtonRingPair* pairs,
  const ProtonRingFilter* filters, const double* pos, Box host_box,
  const Box* device_box, ProtonRingState* states, int i)
{
  if(i>=npairs) return;
  const Box& box=device_box ? *device_box : host_box;
  const ProtonRingPair p=pairs[i];
  const float reference=proton_ring_candidate(box,pos,n,p.hydrogen,p.first,p.second,filters[p.channel]);
  if(reference>=1e29f) { states[i].conflict=0; return; }
  int changed=0;
  for(int j=0;j<n && !changed;++j) {
    if(j==p.first || j==p.second || (types[j]!=1 && types[j]!=2)) continue;
    const int channel=types[j]==2 ? 1 : 0;
    const float alt=proton_ring_candidate(box,pos,n,p.hydrogen,p.first,j,filters[channel]);
    if(alt<1e29f && alt<=reference+filters[channel].gap) changed=1;
    if(p.channel==0) {
      const float alt2=proton_ring_candidate(box,pos,n,p.hydrogen,p.second,j,filters[channel]);
      if(alt2<1e29f && alt2<=reference+filters[channel].gap) changed=1;
    } else if(p.channel==1 && types[j]==1) {
      const float alt2=proton_ring_candidate(box,pos,n,p.hydrogen,j,p.second,filters[1]);
      if(alt2<1e29f && alt2<=reference+filters[1].gap) changed=1;
    }
  }
  states[i].conflict=changed;
}

static __device__ void proton_ring_geometry_one(
  int npairs, int natoms, int beads, const ProtonRingPair* pairs,
  const double* const* positions, Box host_box, const Box* device_box,
  const ProtonRingFilter* filters, ProtonRingGeometry* result, float* delta_beads, float* distance_beads, int i)
{
  if (i >= npairs) return;
  const Box& box = device_box ? *device_box : host_box;
  const ProtonRingPair p = pairs[i];
  double reference[6] = {0, 0, 0, 0, 0, 0};
  double sum[6] = {0, 0, 0, 0, 0, 0};
  double delta_sum = 0, delta_square = 0;
  int valid_beads = 0;
  bool valid = true;
  for (int s = 0; s < beads; ++s) {
    const double* pos = positions[s];
    double r[6];
    for (int d = 0; d < 3; ++d) {
      r[d] = pos[p.hydrogen + d * natoms] - pos[p.first + d * natoms];
      r[3+d] = pos[p.hydrogen + d * natoms] - pos[p.second + d * natoms];
    }
    proton_ring_mic(box, r[0], r[1], r[2]);
    proton_ring_mic(box, r[3], r[4], r[5]);
    const float a = sqrtf(float(r[0]*r[0] + r[1]*r[1] + r[2]*r[2]));
    const float b = sqrtf(float(r[3]*r[3] + r[4]*r[4] + r[5]*r[5]));
    const float delta = a - b;
    const double dx = r[0]-r[3], dy = r[1]-r[4], dz = r[2]-r[5];
    const float distance = sqrtf(float(dx*dx+dy*dy+dz*dz));
    const float along = distance > 0 ? (a*a+distance*distance-b*b)/(2*distance) : -1;
    const float rho2 = fmaxf(0.0f,a*a-along*along);
    const float angle_cos = a*b > 0 ? (a*a+b*b-distance*distance)/(2*a*b) : 1;
    const ProtonRingFilter f = filters[p.channel];
    valid_beads += f.enabled && distance >= f.rmin && distance <= f.rmax &&
      along >= 0 && along <= distance && rho2 <= f.rho*f.rho && angle_cos <= f.cos_angle;
    valid = valid && isfinite(delta) && isfinite(distance);
    delta_beads[static_cast<size_t>(i)*beads+s] = delta;
    distance_beads[static_cast<size_t>(i)*beads+s] = distance;
    delta_sum += delta;
    delta_square += double(delta)*delta;
    if (s == 0) {
      for (int k = 0; k < 6; ++k) reference[k] = r[k];
    } else {
      for (int k = 0; k < 6; ++k) r[k] -= reference[k];
      proton_ring_mic(box, r[0], r[1], r[2]);
      proton_ring_mic(box, r[3], r[4], r[5]);
      for (int k = 0; k < 6; ++k) r[k] += reference[k];
    }
    for (int k = 0; k < 6; ++k) sum[k] += r[k];
  }
  for (int k = 0; k < 6; ++k) sum[k] /= beads;
  const double first = sqrt(sum[0]*sum[0]+sum[1]*sum[1]+sum[2]*sum[2]);
  const double second = sqrt(sum[3]*sum[3]+sum[4]*sum[4]+sum[5]*sum[5]);
  const double dx = sum[0]-sum[3], dy = sum[1]-sum[4], dz = sum[2]-sum[5];
  const double mean = delta_sum / beads;
  ProtonRingGeometry out{};
  out.delta_centroid = float(first-second);
  out.mean_delta = float(mean);
  out.variance_delta = float(fmax(0.0, delta_square/beads-mean*mean));
  out.first_distance = float(first);
  out.second_distance = float(second);
  out.endpoint_distance = float(sqrt(dx*dx+dy*dy+dz*dz));
  out.valid_beads = valid_beads;
  out.valid = valid && isfinite(first) && isfinite(second);
  result[i] = out;
}

// Each pair has a private output slot for every sampled frame. The host flushes
// before the bounded ring fills, so transitions cannot be silently dropped.
static __device__ void proton_ring_accumulate_one(
  int npairs, int natoms, int beads, int step, int sample_interval, int hold_samples, float threshold, bool dynamics,
  const ProtonRingPair* pairs, const ProtonRingGeometry* geometry,
  const ProtonRingFilter* filters, const float* deltas, const float* bead_distances, ProtonRingState* states,
  const int* ohcl_index, unsigned long long* ohcl_hist,
  ProtonRingEvent* events, int* event_count, ProtonRingContact contact, RingClipView clips,
  const int* types, const int* ions, int nions, const double* const* positions, Box host_box, const Box* device_box,
  ProtonRingBlockView block, int i)
{
  if (i >= npairs) return;
  const Box& box = device_box ? *device_box : host_box;
  ProtonRingState& s = states[i];
  ProtonRingEvent e{};
  e.pair = -1;
  const ProtonRingGeometry g = geometry[i];
  const ProtonRingFilter f = filters[pairs[i].channel];
  const float a = g.first_distance, b = g.second_distance, r = g.endpoint_distance;
  const float along = r > 0 ? (a*a+r*r-b*b)/(2*r) : -1;
  const float rho2 = fmaxf(0.0f, a*a-along*along);
  const float angle_cos = a*b > 0 ? (a*a+b*b-r*r)/(2*a*b) : 1;
  bool valid = g.valid && f.enabled && r >= f.rmin && r <= f.rmax &&
    along >= 0 && along <= r && rho2 <= f.rho*f.rho && angle_cos <= f.cos_angle && !s.conflict;
  if (!valid) { s.blocked = 1; s.repair_count = 0; }
  else if (s.blocked) {
    if (++s.repair_count < hold_samples) valid = false;
    else { s.blocked=0; s.repair_count=0; }
  }
  clips.record(i, step, g.delta_centroid, g.endpoint_distance,
               deltas + static_cast<size_t>(i)*beads, valid);
  if (!valid) {
    ++s.invalid_frames;
    if (dynamics && s.contact_active) {
      e = {i, s.contact_start, -1, -1, step, 8, 0, 0, 0, 0};
      e.contact_min_step = s.contact_min_step; e.contact_min_distance = s.contact_min_distance;
      e.delta = e.distance = e.variance = NAN;
      s.contact_active = 0;
      s.gap_open = 1; s.gap_start = step;
    } else if (dynamics && !s.gap_open && (s.active || s.last_valid_step > 0)) {
      e = {i, s.active ? s.onset : step, s.active ? s.first_opposite : -1, -1, step,
           s.active ? 3 : 6, s.stable,
           s.active ? s.probe_frames : 0, s.active ? s.deloc_frames : 0,
           s.active ? s.centered_frames : 0};
      s.gap_open = 1; s.gap_start = step;
      e.delta = e.distance = e.variance = NAN;
    }
    s.stable = s.pending = s.pending_count = s.active = 0;
    s.last_valid_step = 0;
    if (e.pair >= 0) proton_ring_emit(e, pairs, natoms, beads, types, ions, nions, positions, box, events, event_count);
    return;
  }
  if (dynamics && s.gap_open) {
    e = {i, s.gap_start, -1, -1, step, 5, 0, 0, 0, 0};
    s.gap_open = 0;
  }
  ++s.valid_frames;
  block.record(pairs[i].channel, sample_interval,
    s.last_valid_step > 0 && step-s.last_valid_step == sample_interval,
    g.delta_centroid, g.endpoint_distance, deltas + static_cast<size_t>(i)*beads,
    bead_distances + static_cast<size_t>(i)*beads, beads);
  s.channel_good += g.valid_beads == beads;
  s.sum_distance += g.endpoint_distance;
  s.sum_variance += g.variance_delta;
  if (pairs[i].channel == 1) {
    const int ia = a < 0 ? 0 : a >= 4 ? 65 : 1+int(a*16);
    const int ib = b < 0 ? 0 : b >= 4 ? 65 : 1+int(b*16);
    ++ohcl_hist[(static_cast<size_t>(ohcl_index[i])*66+ia)*66+ib];
    if (dynamics && contact.enabled) {
      if (!s.contact_active && b <= contact.enter && angle_cos <= contact.cos_angle) {
        s.contact_active = 1; s.contact_start = step;
        s.contact_min_distance = b; s.contact_min_step = step;
      } else if (s.contact_active && (b >= contact.exit || angle_cos > contact.cos_angle)) {
        e = {i, s.contact_start, -1, -1, step, 7, 0, 0, 0, 0};
        e.contact_min_step = s.contact_min_step; e.contact_min_distance = s.contact_min_distance;
        s.contact_active = 0;
      } else if (s.contact_active && b < s.contact_min_distance) {
        s.contact_min_distance = b; s.contact_min_step = step;
      }
    }
  }
  if (s.last_valid_step > 0 && step - s.last_valid_step == sample_interval) {
    s.valid_steps += sample_interval;
    if (s.stable == -1) s.left_steps += sample_interval;
    if (s.stable == 1) s.right_steps += sample_interval;
  }
  s.last_valid_step = step;
  ++s.centroid_hist[proton_ring_bin(g.delta_centroid)];
  int left = 0, right = 0, center = 0, interfaces = 0, previous = 0, first = 0;
  int domains = 0, center_domains = 0, previous_all = 2, first_all = 2;
  for (int b = 0; b < beads; ++b) {
    const float delta = deltas[static_cast<size_t>(i)*beads+b];
    ++s.bead_hist[proton_ring_bin(delta)];
    const int state = delta < -threshold ? -1 : delta > threshold ? 1 : 0;
    if (b == 0) first_all = state;
    if (state != previous_all) { ++domains; center_domains += state == 0; }
    previous_all = state;
    left += state == -1; right += state == 1; center += state == 0;
    if (state) {
      if (!first) first = state;
      if (previous && previous != state) ++interfaces;
      previous = state;
    }
  }
  if (first && previous != first) ++interfaces;
  if (beads > 1 && previous_all == first_all && domains > 1) {
    --domains;
    if (first_all == 0) --center_domains;
  }
  const bool two = g.valid_beads == beads && left * 4 >= beads && right * 4 >= beads &&
    center * 10 <= 3 * beads && interfaces == 2 && domains <= 4 && center_domains <= 2;
  const bool centered = two && fabsf(g.delta_centroid) <= 0.1f;
  if (pairs[i].channel == 0) {
    s.two_well += two;
    s.centered += centered;
  }
  // O-H-Cl distributions are meaningful before a second well is established.
  if (!dynamics || pairs[i].channel != 0) {
    if (e.pair >= 0) {
      e.delta = g.delta_centroid; e.distance = g.endpoint_distance; e.variance = g.variance_delta;
      proton_ring_emit(e, pairs, natoms, beads, types, ions, nions, positions, box, events, event_count);
    }
    return;
  }
  const int state = g.delta_centroid < -threshold ? -1 : g.delta_centroid > threshold ? 1 : 0;
  if (!s.stable) {
    if (state && state == s.pending) ++s.pending_count;
    else { s.pending = state; s.pending_count = state ? 1 : 0; }
    if (s.pending_count >= hold_samples) {
      s.stable = state; s.pending = s.pending_count = 0;
    }
  } else {
    if (!s.active && state != s.stable) {
      s.active = 1; s.onset = step; s.first_opposite = -1;
      s.probe_frames = s.deloc_frames = s.centered_frames = 0;
    }
    if (s.active) {
      ++s.probe_frames;
      s.deloc_frames += two;
      s.centered_frames += centered;
      if (state == s.stable) {
        e = {i, s.onset, s.first_opposite, -1, step, 2, s.stable,
             s.probe_frames, s.deloc_frames, s.centered_frames};
        s.active = s.pending = s.pending_count = 0;
      } else if (state == -s.stable) {
        if (s.first_opposite < 0) s.first_opposite = step;
        if (s.pending == state) ++s.pending_count;
        else { s.pending = state; s.pending_count = 1; }
        if (s.pending_count >= hold_samples) {
          e = {i, s.onset, s.first_opposite, step, step, 1, s.stable,
               s.probe_frames, s.deloc_frames, s.centered_frames};
          s.stable = state; s.active = s.pending = s.pending_count = 0;
        }
      } else {
        s.pending = s.pending_count = 0;
      }
    }
  }
  if (e.pair >= 0) {
    e.delta = g.delta_centroid; e.distance = g.endpoint_distance; e.variance = g.variance_delta;
    proton_ring_emit(e, pairs, natoms, beads, types, ions, nions, positions, box, events, event_count);
  }
}

static __global__ void proton_ring_censor_kernel(
  int npairs, int n, int beads, int step, const ProtonRingPair* pairs, ProtonRingState* states,
  const int* types, const int* ions, int nions, const double* const* positions, Box host_box, const Box* device_box,
  ProtonRingEvent* events, int* count)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= npairs) return;
  ProtonRingState& s = states[i];
  const Box& box = device_box ? *device_box : host_box;
  ProtonRingEvent e{};
  if (s.contact_active) {
    e = {i,s.contact_start,-1,-1,step,9,0,0,0,0};
    e.contact_min_step = s.contact_min_step; e.contact_min_distance = s.contact_min_distance;
  }
  else if (s.active) e = {i,s.onset,s.first_opposite,-1,step,4,s.stable,s.probe_frames,s.deloc_frames,s.centered_frames};
  else return;
  e.delta = e.distance = e.variance = NAN;
  proton_ring_emit(e, pairs, n, beads, types, ions, nions, positions, box, events, count);
  s.contact_active = s.active = 0;
}

struct ProtonRingDescriptor {
  int npairs, natoms, beads, interval, hold, recheck_period, nions;
  float threshold;
  bool dynamics;
  const ProtonRingPair* pairs;
  const ProtonRingFilter* filters;
  ProtonRingGeometry* geometry;
  float *deltas, *distances;
  ProtonRingState* states;
  const int *ohcl_index, *types, *ions;
  unsigned long long* ohcl_hist;
  ProtonRingEvent* events;
  int* event_count;
  ProtonRingContact contact;
  RingClipView clips;
  const double* const* positions;
  double* centroids;
  Box box;
  const Box* device_box;
  ProtonRingBlockView block;
};

static __device__ void proton_ring_centroid_dispatch(const ProtonRingDescriptor& d, int step, int i)
{
  if (step % d.interval || ((step/d.interval-1) % d.recheck_period)) return;
  proton_ring_centroid_one(d.natoms,d.beads,d.positions,d.box,d.device_box,d.centroids,i);
}

static __device__ void proton_ring_recheck_dispatch(const ProtonRingDescriptor& d, int step, int i)
{
  if (step % d.interval || ((step/d.interval-1) % d.recheck_period)) return;
  proton_ring_recheck_one(d.natoms,d.npairs,d.types,d.pairs,d.filters,d.centroids,d.box,d.device_box,d.states,i);
}

static __device__ void proton_ring_geometry_dispatch(const ProtonRingDescriptor& d, int step, int i)
{
  if (step % d.interval) return;
  proton_ring_geometry_one(d.npairs,d.natoms,d.beads,d.pairs,d.positions,d.box,d.device_box,
                           d.filters,d.geometry,d.deltas,d.distances,i);
}

static __device__ void proton_ring_accumulate_dispatch(const ProtonRingDescriptor& d, int step, int i)
{
  if (step % d.interval) return;
  proton_ring_accumulate_one(d.npairs,d.natoms,d.beads,step,d.interval,d.hold,d.threshold,d.dynamics,
    d.pairs,d.geometry,d.filters,d.deltas,d.distances,d.states,d.ohcl_index,d.ohcl_hist,d.events,
    d.event_count,d.contact,d.clips,d.types,d.ions,d.nions,d.positions,d.box,d.device_box,d.block,i);
}

#define PROTON_RING_DISPATCH_KERNEL(name) \
static __global__ void proton_ring_##name##_kernel(ProtonRingDescriptor d, int step) { \
  proton_ring_##name##_dispatch(d,step,blockIdx.x*blockDim.x+threadIdx.x); \
} \
static __global__ void proton_ring_##name##_batch_kernel(const ProtonRingDescriptor* d, int step) { \
  proton_ring_##name##_dispatch(d[blockIdx.y],step,blockIdx.x*blockDim.x+threadIdx.x); \
}
PROTON_RING_DISPATCH_KERNEL(centroid)
PROTON_RING_DISPATCH_KERNEL(recheck)
PROTON_RING_DISPATCH_KERNEL(geometry)
PROTON_RING_DISPATCH_KERNEL(accumulate)
#undef PROTON_RING_DISPATCH_KERNEL
