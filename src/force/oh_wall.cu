#include "oh_wall.cuh"
#include "force.cuh"
#include "utilities/error.cuh"
#include "utilities/read_file.cuh"
#include <algorithm>
#include <cmath>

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

void OhWall::configure(const std::vector<std::string>& tokens, const Atom& atom,
  const Box& box, const std::vector<int>& offsets)
{
  std::vector<std::string> t = tokens;
  if (t.size() == 2 && t[1] == "off") {
    enabled_ = false;
    if (state.hosts.empty()) state.command.clear();
    else state.command = {"restrain_oh", state.command[1], state.command[2], "1", "0"};
    return;
  }
  double rinit = 1.25, r0, stiffness;
  int power = 2, interval = 1000;
  if (t.size() < 5 || t.size() > 8 || t[1] == t[2] ||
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
  if (!enabled_ && state.hosts.empty()) { state.command = t; return; }
  total_ = atom.number_of_atoms;
  size_t lane_count = offsets.size() - 1;
  bool bind = state.hosts.empty();
  if (!bind && state.hosts.size() != lane_count) PRINT_INPUT_ERROR("restrain_oh binding lane count changed.");
  std::vector<double> positions;
  if (bind) {
    positions.resize(3 * total_);
    CHECK(gpuMemcpy(positions.data(), atom.position_per_atom.data(), positions.size() * sizeof(double), gpuMemcpyDeviceToHost));
    state.hosts.resize(lane_count);
  }
  std::vector<int> hs, os, lanes;
  counts_.assign(lane_count, 0);
  for (size_t b = 0; b < lane_count; ++b) {
    std::vector<int> oxygens;
    for (int i = offsets[b]; i < offsets[b + 1]; ++i)
      if (atom.cpu_atom_symbol[i] == t[1]) oxygens.push_back(i);
    int hcount = 0;
    for (int i = offsets[b]; i < offsets[b + 1]; ++i) if (atom.cpu_atom_symbol[i] == t[2]) {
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
    if (!hcount || hcount != static_cast<int>(state.hosts[b].size()))
      PRINT_INPUT_ERROR("restrain_oh requires unchanged H and O atoms in every lane.");
    counts_[b] = hcount;
  }
  state.command = t;
  h_.resize(hs.size()); h_.copy_from_host(hs.data());
  o_.resize(os.size()); o_.copy_from_host(os.data());
  lanes_.resize(lanes.size()); lanes_.copy_from_host(lanes.data());
  if (interval_) diagnostics_.resize(4 * lane_count);
}

void OhWall::begin_run(const std::vector<std::string>& paths)
{
  step_ = 0;
  if (!enabled_ || !interval_) return;
  if (paths.size() != counts_.size()) PRINT_INPUT_ERROR("restrain_oh needs one log path per lane.");
  for (const auto& path : paths) {
    FILE* f = my_fopen(path.c_str(), "a");
    if (fprintf(f, "# step num_hits hit_fraction max_rOH_A U_wall_eV F_wall_rms_eV_A\n") < 0)
      PRINT_INPUT_ERROR("Cannot write restrain_oh log.");
    logs_.push_back(f);
  }
}

void OhWall::finish()
{
  for (FILE* f : logs_) if (fclose(f)) PRINT_INPUT_ERROR("Cannot close restrain_oh log.");
  logs_.clear();
}

void OhWall::apply(const Box& box, const GPU_Vector<double>& pos, GPU_Vector<double>& pe,
  GPU_Vector<double>& force, GPU_Vector<double>& virial, const WpeBatchPointers* wpe)
{
  if (!enabled_) return;
  bool log = interval_ && step_ > 0 && step_ % interval_ == 0;
  if (log) CHECK(gpuMemset(diagnostics_.data(), 0, 4 * counts_.size() * sizeof(double)));
  int n = static_cast<int>(h_.size());
  wall_kernel<<<(n + 127) / 128, 128>>>(n, total_, h_.data(), o_.data(), lanes_.data(), box,
    pos.data(), pe.data(), force.data(), virial.data(), wpe,
    wpe ? box.batch_report_energy : box.needs_potential(),
    wpe ? box.batch_sample_virial : (!box.native_force_batch || box.batch_sample_virial),
    r0_, k_, power_, log ? diagnostics_.data() : nullptr);
  GPU_CHECK_KERNEL
  if (log) {
    std::vector<double> d(4 * counts_.size());
    diagnostics_.copy_to_host(d.data());
    for (size_t b = 0; b < counts_.size(); ++b) {
      double hits = d[4 * b];
      if (fprintf(logs_[b], "%d %.0f %.10g %.10g %.10g %.10g\n", step_, hits, hits / counts_[b],
          d[4*b + 1], d[4*b + 2], hits ? sqrt(d[4*b + 3] / hits) : 0.0) < 0 || fflush(logs_[b]))
        PRINT_INPUT_ERROR("Cannot write restrain_oh log.");
    }
  }
  ++step_;
}
