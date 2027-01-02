#include "oh_wall.cuh"
#include "force.cuh"
#include "utilities/error.cuh"
#include "utilities/read_file.cuh"
#include <algorithm>
#include <cmath>
#include <set>

static __host__ __device__ void wall_mic(const Box& box, double& x, double& y, double& z)
{
  if (box.is_orthogonal) {
    if (box.pbc_x) x -= nearbyint(x / box.cpu_h[0]) * box.cpu_h[0];
    if (box.pbc_y) y -= nearbyint(y / box.cpu_h[4]) * box.cpu_h[4];
    if (box.pbc_z) z -= nearbyint(z / box.cpu_h[8]) * box.cpu_h[8];
  } else apply_mic(box, x, y, z);
}

static __device__ void wall_max(double* address, double value)
{
  unsigned long long* bits = reinterpret_cast<unsigned long long*>(address);
  unsigned long long old = *bits, assumed;
  do {
    assumed = old;
    if (__longlong_as_double(assumed) >= value) break;
    old = atomicCAS(bits, assumed, __double_as_longlong(value));
  } while (old != assumed);
}

static __global__ void wall_kernel(int n, int total, const int* h, const int* o,
  const int* lanes, Box box, const double* pos, double* pe, double* force, double* virial,
  const WpeBatchPointers* wpe, bool need_pe, bool need_virial, double r0, double k,
  int power, double* diagnostics)
{
  int q = blockIdx.x * blockDim.x + threadIdx.x;
  if (q >= n) return;
  int hi = h[q], oi = o[q], lane = lanes[q];
  double x = pos[hi] - pos[oi], y = pos[hi + total] - pos[oi + total];
  double z = pos[hi + 2 * total] - pos[oi + 2 * total];
  wall_mic(get_atom_box(box, hi, total), x, y, z);
  double r = sqrt(x*x + y*y + z*z), delta = r - r0;
  if (diagnostics) wall_max(diagnostics + 4 * lane + 1, r);
  if (delta <= 0) return;
  double magnitude = k * delta;
  if (power >= 3) magnitude *= delta;
  if (power >= 4) magnitude *= delta;
  double energy = magnitude * delta / power;
  double f[3] = {-magnitude * x / r, -magnitude * y / r, -magnitude * z / r};
  double d[3] = {x, y, z};
  int stride = total, hidx = hi, oidx = oi;
  if (wpe) {
    int begin = get_lane_begin(box, lane, total);
    stride = get_lane_end(box, lane, total) - begin;
    hidx -= begin; oidx -= begin;
    force = wpe[lane].force; pe = wpe[lane].potential; virial = wpe[lane].virial;
  }
  for (int a = 0; a < 3; ++a) {
    atomicAdd(force + a * stride + hidx, f[a]);
    atomicAdd(force + a * stride + oidx, -f[a]);
  }
  if (need_pe) {
    atomicAdd(pe + hidx, 0.5 * energy);
    atomicAdd(pe + oidx, 0.5 * energy);
  }
  if (need_virial) {
    const int a[9] = {0, 1, 2, 0, 0, 1, 1, 2, 2};
    const int b[9] = {0, 1, 2, 1, 2, 2, 0, 0, 1};
    for (int c = 0; c < 9; ++c) {
      double v = 0.5 * d[a[c]] * f[b[c]];
      atomicAdd(virial + c * stride + hidx, v);
      atomicAdd(virial + c * stride + oidx, v);
    }
  }
  if (diagnostics) {
    atomicAdd(diagnostics + 4 * lane, 1.0);
    atomicAdd(diagnostics + 4 * lane + 2, energy);
    atomicAdd(diagnostics + 4 * lane + 3, magnitude * magnitude);
  }
}

// A hydrogen-centred site energy. One warp scans its own lane's oxygens.
// Every unordered local O pair contributes, so changing nearest neighbours is smooth.
struct BarrierBond {
  double d[3], r, weight, slope;
};

static __device__ BarrierBond barrier_bond(const Box& box, const double* pos, int n, int h, int o)
{
  BarrierBond b;
  for (int i = 0; i < 3; ++i) b.d[i] = pos[o+i*n] - pos[h+i*n];
  wall_mic(box, b.d[0], b.d[1], b.d[2]);
  b.r = sqrt(b.d[0]*b.d[0] + b.d[1]*b.d[1] + b.d[2]*b.d[2]);
  b.weight = 1.0;
  b.slope = 0.0;
  if (b.r > 1.4 && b.r < 1.7) {
    const double x = (1.7 - b.r) / 0.3;
    b.weight = x*x*x*(10.0 + x*(6.0*x - 15.0));
    b.slope = -100.0*x*x*(1.0-x)*(1.0-x);
  }
  return b;
}

static __device__ void barrier_force(const BarrierBond& bond, double radial, int h, int o,
  int stride, double* force, double* virial)
{
  const int index[3][3] = {{0,3,4},{6,1,5},{7,8,2}};
  for (int i = 0; i < 3; ++i) {
    const double f = radial * bond.d[i] / bond.r;
    atomicAdd(force + i*stride + o, f);
    atomicAdd(force + i*stride + h, -f);
    // GPUMD assigns the virial of a site-energy derivative to its neighbour.
    if (virial) for (int j = 0; j < 3; ++j)
      atomicAdd(virial + index[j][i]*stride + o, bond.d[j]*f);
  }
}

static __device__ void barrier_pair(const BarrierBond& a, const BarrierBond& b,
  int h, int oa, int ob, int stride, double* pe, double* force, double* virial,
  bool need_pe, double sigma, double height, double* diagnostics)
{
  if (a.r >= 1.7 || b.r >= 1.7) return;
  const double z = (a.r - b.r) / sigma;
  const double g = height * exp(-0.5*z*z);
  const double u = g * a.weight * b.weight;
  const double f = u * z / sigma;
  const double fa = f - g * a.slope * b.weight;
  const double fb = -f - g * a.weight * b.slope;
  barrier_force(a, fa, h, oa, stride, force, virial);
  barrier_force(b, fb, h, ob, stride, force, virial);
  if (need_pe) atomicAdd(pe + h, u);
  if (diagnostics) {
    atomicAdd(diagnostics, 1.0);
    wall_max(diagnostics+1, u);
    atomicAdd(diagnostics+2, u);
    atomicAdd(diagnostics+3, fa*fa + fb*fb);
  }
}

static __global__ void fixed_barrier_kernel(int n, int total, const int* h, const int* o,
  const int* lanes, Box box, const double* pos, double* pe, double* force, double* virial,
  const WpeBatchPointers* wpe, bool need_pe, bool need_virial,
  double sigma, double height, double* diagnostics)
{
  const int q = blockIdx.x * blockDim.x + threadIdx.x;
  if (q >= n) return;
  const int hi = h[q], lane = lanes[q], oa = o[2*q], ob = o[2*q+1];
  const Box& cell = get_atom_box(box, hi, total);
  const auto a = barrier_bond(cell, pos, total, hi, oa);
  const auto b = barrier_bond(cell, pos, total, hi, ob);
  int begin = 0, stride = total;
  if (wpe) {
    begin = get_lane_begin(box, lane, total);
    stride = get_lane_end(box, lane, total) - begin;
    force = wpe[lane].force; pe = wpe[lane].potential; virial = wpe[lane].virial;
  }
  barrier_pair(a, b, hi-begin, oa-begin, ob-begin, stride, pe, force,
    need_virial ? virial : nullptr, need_pe, sigma, height, diagnostics ? diagnostics + 4*lane : nullptr);
}

static __global__ void barrier_kernel(int n, int total, const int* h, const int* o,
  const int* offsets, const int* lanes, Box box, const double* pos, double* pe, double* force,
  double* virial, const WpeBatchPointers* wpe, bool need_pe, bool need_virial,
  double sigma, double height, double* diagnostics, const int* nn, const int* nl, const int* is_oxygen)
{
  const int q = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  if (q >= n) return;
  const int hi = h[q], lane = lanes[q], tid = threadIdx.x % 32;
  const Box& cell = get_atom_box(box, hi, total);
  int begin = 0, stride = total;
  if (wpe) {
    begin = get_lane_begin(box, lane, total);
    stride = get_lane_end(box, lane, total) - begin;
    force = wpe[lane].force; pe = wpe[lane].potential; virial = wpe[lane].virial;
  }
  if (!need_virial) virial = nullptr;
  int first = -1;
  const int start = nn ? 0 : offsets[lane];
  const int end = nn ? nn[hi] : offsets[lane+1];
  for (int base = start; base < end; base += 32) {
    const int j = base + tid;
    const int oi = j < end ? (nn ? nl[size_t(j) * total + hi] : o[j]) : -1;
    const bool near_o = oi >= 0 && (!nn || is_oxygen[oi]) && barrier_bond(cell, pos, total, hi, oi).r < 1.7;
    unsigned mask = __ballot_sync(0xffffffffu, near_o);
    while (mask) {
      const int right = base + __ffs(mask) - 1;
      mask &= mask - 1;
      if (first < 0) { first = right; continue; }
      const int oi_right = nn ? nl[size_t(right) * total + hi] : o[right];
      const auto b = barrier_bond(cell, pos, total, hi, oi_right);
      for (int left = first + tid; left < right; left += 32) {
        const int oi_left = nn ? nl[size_t(left) * total + hi] : o[left];
        if (nn && !is_oxygen[oi_left]) continue;
        const auto a = barrier_bond(cell, pos, total, hi, oi_left);
        barrier_pair(a, b, hi-begin, oi_left-begin, oi_right-begin, stride, pe, force,
          virial, need_pe, sigma, height, diagnostics ? diagnostics + 4*lane : nullptr);
      }
    }
  }
}

void OhWall::configure(const std::vector<std::string>& tokens, const Atom& atom,
  const Box& box, const std::vector<int>& offsets, const std::vector<std::string>& case_paths)
{
  std::vector<std::string> t = tokens;
  const auto only = std::find(t.begin(), t.end(), "only");
  std::set<std::string> selected;
  if (only != t.end()) {
    selected.insert(only + 1, t.end());
    t.erase(only, t.end());
  }
  if (t.size() == 2 && t[1] == "off") {
    enabled_ = false;
    if (state.hosts.empty()) state.command.clear();
    else state.command = {"restrain_oh", state.command[1], state.command[2], "1", "0"};
    return;
  }
  fixed_ = t.size() > 3 && t[3] == "barrier_fixed";
  barrier_ = fixed_ || (t.size() > 3 && t[3] == "barrier");
  double rinit = 1.25, r0, stiffness;
  int power = 2, interval = 1000;
  if (barrier_) {
    if (t.size() < 6 || t.size() > 7 || t[1] == t[2] ||
        !is_valid_real(t[4], &stiffness) || !std::isfinite(stiffness) || stiffness < 0 ||
        !is_valid_real(t[5], &r0) || !std::isfinite(r0) || r0 <= 0 ||
        (t.size() == 7 && (!is_valid_int(t[6], &interval) || interval < 0)))
      PRINT_INPUT_ERROR("Use restrain_oh O H barrier|barrier_fixed height_eV sigma_A [log_interval].");
  } else if (t.size() < 5 || t.size() > 8 || t[1] == t[2] ||
      !is_valid_real(t[3], &r0) || !std::isfinite(r0) || r0 <= 0 ||
      !is_valid_real(t[4], &stiffness) || !std::isfinite(stiffness) ||
      (t.size() > 5 && (!is_valid_int(t[5], &power) || power < 2 || power > 4)) ||
      (t.size() > 6 && (!is_valid_int(t[6], &interval) || interval < 0)) ||
      (t.size() > 7 && (!is_valid_real(t[7], &rinit) || !std::isfinite(rinit) || rinit <= 0)))
    PRINT_INPUT_ERROR("restrain_oh needs O H r0 k [power=2..4] [log_interval>=0] [r_init_max>0].");
  if (!state.hosts.empty() && (state.command.size() < 3 || t[1] != state.command[1] || t[2] != state.command[2]))
    PRINT_INPUT_ERROR("restrain_oh cannot change symbols after binding.");
  if (offsets.size() < 2 || offsets.front() != 0 || offsets.back() != atom.number_of_atoms)
    PRINT_INPUT_ERROR("restrain_oh received invalid lane offsets.");
  for (size_t b = 0; b + 1 < offsets.size(); ++b)
    if (offsets[b] >= offsets[b + 1]) PRINT_INPUT_ERROR("restrain_oh received invalid lane offsets.");
  enabled_ = stiffness > 0; r0_ = r0; k_ = stiffness; power_ = power; interval_ = interval;
  if (!enabled_) { state.command = tokens; return; }
  total_ = atom.number_of_atoms;
  size_t lane_count = offsets.size() - 1;
  if (state.hosts.empty()) state.hosts.resize(lane_count);
  if (state.hosts.size() != lane_count) PRINT_INPUT_ERROR("restrain_oh binding lane count changed.");
  if (fixed_ && state.fixed_pairs.empty()) state.fixed_pairs.resize(lane_count);
  if (!state.fixed_pairs.empty() && state.fixed_pairs.size() != lane_count)
    PRINT_INPUT_ERROR("restrain_oh fixed binding lane count changed.");
  std::vector<double> positions;
  std::vector<int> hs, os, fixed_os, lanes, oxygen_offsets(lane_count + 1);
  counts_.assign(lane_count, 0);
  for (size_t b = 0; b < lane_count; ++b) {
    oxygen_offsets[b + 1] = oxygen_offsets[b];
    if (!selected.empty()) {
      const auto& path = box.hnemd_batch ? atom.batch_outputs.at(b) : case_paths.at(b);
      const auto slash = path.rfind('/');
      const auto dir = box.hnemd_batch ? path.substr(0, slash) : path;
      const auto name = dir.substr(dir.rfind('/') + 1);
      if (!selected.count(name)) continue;
    }
    const bool bind = fixed_ ? state.fixed_pairs[b].empty() : !barrier_ && state.hosts[b].empty();
    if (bind && positions.empty()) {
      positions.resize(3 * total_);
      CHECK(gpuMemcpy(positions.data(), atom.position_per_atom.data(), positions.size() * sizeof(double), gpuMemcpyDeviceToHost));
    }
    std::vector<int> oxygens;
    for (int i = offsets[b]; i < offsets[b + 1]; ++i)
      if (atom.cpu_atom_symbol[i] == t[1]) oxygens.push_back(i);
    if (barrier_) {
      if (oxygens.size() < 2) PRINT_INPUT_ERROR("O-H barrier requires at least two oxygens per selected lane.");
      os.insert(os.end(), oxygens.begin(), oxygens.end());
      oxygen_offsets[b + 1] = os.size();
    }
    int hcount = 0;
    for (int i = offsets[b]; i < offsets[b + 1]; ++i) if (atom.cpu_atom_symbol[i] == t[2]) {
      if (barrier_) {
        if (fixed_) {
          if (bind) {
            double best = INFINITY, second = INFINITY, third = INFINITY;
            int first_o = -1, second_o = -1;
            for (int j : oxygens) {
              double x = positions[i] - positions[j], y = positions[i + total_] - positions[j + total_];
              double z = positions[i + 2 * total_] - positions[j + 2 * total_];
              wall_mic(get_lane_box_host(box, static_cast<int>(b)), x, y, z);
              const double r = sqrt(x*x + y*y + z*z);
              if (r < best) { third = second; second = best; second_o = first_o; best = r; first_o = j; }
              else if (r < second) { third = second; second = r; second_o = j; }
              else if (r < third) third = r;
            }
            if (first_o < 0 || second_o < 0 || !std::isfinite(second) || third - second <= 1e-10)
              PRINT_INPUT_ERROR("restrain_oh barrier_fixed cannot find two unambiguous oxygens.");
            state.fixed_pairs[b].push_back(first_o - offsets[b]);
            state.fixed_pairs[b].push_back(second_o - offsets[b]);
          }
          if (2 * hcount + 1 >= static_cast<int>(state.fixed_pairs[b].size()))
            PRINT_INPUT_ERROR("restrain_oh fixed H count changed.");
          for (int k = 0; k < 2; ++k) {
            const int local = state.fixed_pairs[b][2*hcount + k];
            if (local < 0 || local >= offsets[b+1] - offsets[b] || atom.cpu_atom_symbol[offsets[b]+local] != t[1])
              PRINT_INPUT_ERROR("restrain_oh fixed oxygen is invalid.");
            fixed_os.push_back(offsets[b] + local);
          }
        }
        ++hcount; hs.push_back(i); lanes.push_back(static_cast<int>(b));
        continue;
      }
      int host = -1;
      if (bind) {
        double best = 1e100, second = 1e100;
        for (int j : oxygens) {
          double x = positions[i] - positions[j], y = positions[i + total_] - positions[j + total_];
          double z = positions[i + 2 * total_] - positions[j + 2 * total_];
          wall_mic(get_lane_box_host(box, static_cast<int>(b)), x, y, z);
          double r = sqrt(x*x + y*y + z*z);
          if (r < best) { second = best; best = r; host = j - offsets[b]; }
          else if (r < second) second = r;
        }
        if (host < 0 || !std::isfinite(best) || best > rinit || second - best <= 1e-10)
          PRINT_INPUT_ERROR("restrain_oh cannot find a unique initial host within r_init_max.");
        state.hosts[b].push_back(host);
      } else {
        if (hcount >= static_cast<int>(state.hosts[b].size())) PRINT_INPUT_ERROR("restrain_oh H count changed.");
        host = state.hosts[b][hcount];
        if (host < 0 || host >= offsets[b + 1] - offsets[b] || atom.cpu_atom_symbol[offsets[b] + host] != t[1])
          PRINT_INPUT_ERROR("restrain_oh stored host is invalid.");
      }
      ++hcount; hs.push_back(i); os.push_back(offsets[b] + host); lanes.push_back(static_cast<int>(b));
    }
    if (!hcount || (!barrier_ && hcount != static_cast<int>(state.hosts[b].size())))
      PRINT_INPUT_ERROR("restrain_oh requires unchanged H and O atoms in every lane.");
    if (fixed_ && 2 * hcount != static_cast<int>(state.fixed_pairs[b].size()))
      PRINT_INPUT_ERROR("restrain_oh fixed H count changed.");
    counts_[b] = hcount;
  }
  state.command = tokens;
  if (hs.empty()) { enabled_ = false; return; }
  h_.resize(hs.size()); h_.copy_from_host(hs.data());
  o_.resize(os.size()); o_.copy_from_host(os.data());
  if (barrier_) {
    oxygen_offsets_.resize(oxygen_offsets.size());
    oxygen_offsets_.copy_from_host(oxygen_offsets.data());
    std::vector<int> is_oxygen(total_, 0);
    for (int i : os) is_oxygen[i] = 1;
    is_oxygen_.resize(total_);
    is_oxygen_.copy_from_host(is_oxygen.data());
    if (fixed_) {
      fixed_oxygen_.resize(fixed_os.size());
      fixed_oxygen_.copy_from_host(fixed_os.data());
    }
  }
  lanes_.resize(lanes.size()); lanes_.copy_from_host(lanes.data());
  if (interval_) diagnostics_.resize(4 * lane_count);
}

void OhWall::begin_run(const std::vector<std::string>& paths)
{
  step_ = 0;
  if (!enabled_ || !interval_) return;
  if (paths.size() != counts_.size()) PRINT_INPUT_ERROR("restrain_oh needs one log path per lane.");
  for (size_t b = 0; b < paths.size(); ++b) {
    if (!counts_[b]) { logs_.push_back(nullptr); continue; }
    const auto& path = paths[b];
    FILE* f = my_fopen(path.c_str(), "a");
    const char* header = barrier_
      ? "# step local_pairs pairs_per_H max_pair_eV U_barrier_eV radial_norm_rms_eV_A\n"
      : "# step num_hits hit_fraction max_rOH_A U_wall_eV F_wall_rms_eV_A\n";
    if (fputs(header, f) < 0)
      PRINT_INPUT_ERROR("Cannot write restrain_oh log.");
    logs_.push_back(f);
  }
}

void OhWall::finish()
{
  for (FILE* f : logs_) if (f && fclose(f)) PRINT_INPUT_ERROR("Cannot close restrain_oh log.");
  logs_.clear();
}

void OhWall::apply(const Box& box, const GPU_Vector<double>& pos, GPU_Vector<double>& pe,
  GPU_Vector<double>& force, GPU_Vector<double>& virial, const WpeBatchPointers* wpe,
  const int* nn, const int* nl)
{
  if (!enabled_) return;
  bool log = interval_ && step_ > 0 && step_ % interval_ == 0;
  if (log) CHECK(gpuMemset(diagnostics_.data(), 0, 4 * counts_.size() * sizeof(double)));
  int n = static_cast<int>(h_.size());
  const bool need_pe = wpe ? box.batch_report_energy : box.needs_potential();
  const bool need_virial = box.batch_sample_virial || (!wpe && !box.native_force_batch);
  double* diag = log ? diagnostics_.data() : nullptr;
  if (fixed_) {
    fixed_barrier_kernel<<<(n + 127) / 128, 128>>>(n, total_, h_.data(), fixed_oxygen_.data(),
      lanes_.data(), box, pos.data(), pe.data(), force.data(), virial.data(), wpe,
      need_pe, need_virial, r0_, k_, diag);
  } else if (barrier_) {
    barrier_kernel<<<(n + 3) / 4, 128>>>(n, total_, h_.data(), o_.data(), oxygen_offsets_.data(),
      lanes_.data(), box, pos.data(), pe.data(), force.data(), virial.data(), wpe,
      need_pe, need_virial, r0_, k_, diag, nn, nl, is_oxygen_.data());
  } else {
    wall_kernel<<<(n + 127) / 128, 128>>>(n, total_, h_.data(), o_.data(), lanes_.data(), box,
      pos.data(), pe.data(), force.data(), virial.data(), wpe, need_pe, need_virial, r0_, k_, power_, diag);
  }
  GPU_CHECK_KERNEL
  if (log) {
    std::vector<double> d(4 * counts_.size());
    diagnostics_.copy_to_host(d.data());
    for (size_t b = 0; b < counts_.size(); ++b) {
      if (!logs_[b]) continue;
      double hits = d[4 * b];
      if (fprintf(logs_[b], "%d %.0f %.10g %.10g %.10g %.10g\n", step_, hits, hits / counts_[b],
          d[4*b + 1], d[4*b + 2], hits ? sqrt(d[4*b + 3] / hits) : 0.0) < 0 || fflush(logs_[b]))
        PRINT_INPUT_ERROR("Cannot write restrain_oh log.");
    }
  }
  ++step_;
}
