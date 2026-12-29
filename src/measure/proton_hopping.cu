#include "proton_hopping.cuh"
#include "utilities/error.cuh"
#include "utilities/common.cuh"
#include "utilities/read_file.cuh"
#include "force/force.cuh"
#include "force/nep.cuh"
#include "force/nep_charge.cuh"
#include <algorithm>
#include <cmath>
#include <climits>

__device__ void proton_mic(const Box& box, double& x, double& y, double& z)
{
  if (box.is_orthogonal) {
    if (box.pbc_x) x -= nearbyint(x / box.cpu_h[0]) * box.cpu_h[0];
    if (box.pbc_y) y -= nearbyint(y / box.cpu_h[4]) * box.cpu_h[4];
    if (box.pbc_z) z -= nearbyint(z / box.cpu_h[8]) * box.cpu_h[8];
  } else apply_mic(box, x, y, z);
}

__device__ __noinline__ ProtonGeometry proton_geometry(int h, int from, int to, int lane, int total,
  const double* pos, const Box& box, const int* ions, const int* io)
{
  ProtonGeometry g{};
  g.dx = pos[to] - pos[from]; g.dy = pos[to + total] - pos[from + total];
  g.dz = pos[to + 2 * total] - pos[from + 2 * total];
  proton_mic(box, g.dx, g.dy, g.dz);
  double x = pos[h] - pos[from], y = pos[h + total] - pos[from + total];
  double z = pos[h + 2 * total] - pos[from + 2 * total];
  proton_mic(box, x, y, z); g.oh_from = sqrt(x*x + y*y + z*z);
  x = pos[h] - pos[to]; y = pos[h + total] - pos[to + total]; z = pos[h + 2 * total] - pos[to + 2 * total];
  proton_mic(box, x, y, z); g.oh_to = sqrt(x*x + y*y + z*z);
  g.rna_from = g.rcl_from = g.rna_to = g.rcl_to = -1;
  for (int k = io[lane]; k < io[lane + 1]; ++k) {
    int encoded = ions[k], a = abs(encoded) - 1;
    for (int endpoint = 0; endpoint < 2; ++endpoint) {
      int o = endpoint ? to : from;
      x = pos[a] - pos[o]; y = pos[a + total] - pos[o + total]; z = pos[a + 2 * total] - pos[o + 2 * total];
      proton_mic(box, x, y, z); double r = sqrt(x*x + y*y + z*z);
      double* distance = encoded > 0 ? (endpoint ? &g.rna_to : &g.rna_from) : (endpoint ? &g.rcl_to : &g.rcl_from);
      int* id = encoded > 0 ? (endpoint ? &g.na_to : &g.na_from) : (endpoint ? &g.cl_to : &g.cl_from);
      if (*distance < 0 || r < *distance) { *distance = r; *id = a + 1; }
    }
  }
  return g;
}

template <bool Geometry>
__global__ void proton_sample(int n, int total, const double* pos, Box box,
  const int* oxygen, const int* oo, ProtonState* states, int step,
  int dwell, double cutoff, double gap, const int* nn, const int* nl,
  const int* is_oxygen, ProtonEvent* events, int* event_count,
  ProtonChange* changes, ProtonGeometry* onset_geometry, ProtonGeometryEvent* geometry,
  const int* ions, const int* ion_offsets)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  ProtonState& s = states[i];
  const Box& cell = get_atom_box(box, s.h, total);
  double d1 = 1e100, d2 = 1e100;
  int nearest = -1, second = -1;
  int count = nn ? nn[s.h] : oo[s.lane + 1] - oo[s.lane];
  double ix = cell.is_orthogonal && cell.pbc_x ? 1.0 / cell.cpu_h[0] : 0;
  double iy = cell.is_orthogonal && cell.pbc_y ? 1.0 / cell.cpu_h[4] : 0;
  double iz = cell.is_orthogonal && cell.pbc_z ? 1.0 / cell.cpu_h[8] : 0;
  for (int j = 0; j < count; ++j) {
    int o = nn ? nl[static_cast<size_t>(j) * total + s.h] : oxygen[oo[s.lane] + j];
    if (nn && (!is_oxygen[o] || o == nearest || o == second)) continue;
    double x = pos[o] - pos[s.h], y = pos[o + total] - pos[s.h + total];
    double z = pos[o + 2 * total] - pos[s.h + 2 * total];
    if (cell.is_orthogonal) {
      if (cell.pbc_x) x -= nearbyint(x * ix) * cell.cpu_h[0];
      if (cell.pbc_y) y -= nearbyint(y * iy) * cell.cpu_h[4];
      if (cell.pbc_z) z -= nearbyint(z * iz) * cell.cpu_h[8];
    } else apply_mic(cell, x, y, z);
    double d = x*x + y*y + z*z;
    if (d < d1) { d2 = d1; second = nearest; d1 = d; nearest = o; }
    else if (d < d2) { d2 = d; second = o; }
  }
  int candidate = d1 <= cutoff * cutoff && sqrt(d2) - sqrt(d1) >= gap ? nearest : -1;
  if (changes && (step == 0 || candidate != s.candidate)) {
    int index = atomicAdd(event_count + 1, 1);
    changes[index] = {i, candidate};
  }
  if (Geometry && candidate >= 0 && candidate != s.candidate &&
      s.confirmed >= 0 && candidate != s.confirmed)
    onset_geometry[i] = proton_geometry(s.h, s.confirmed, candidate, s.lane, total, pos, cell, ions, ion_offsets);
  if (candidate < 0) { s.candidate = -1; return; }
  if (candidate != s.candidate) { s.candidate = candidate; s.onset = step; }
  if (step - s.onset >= dwell && s.confirmed != candidate) {
    if (s.confirmed >= 0) {
      int index = atomicAdd(event_count, 1);
      events[index] = {i, s.onset, s.confirmed, candidate};
      if (Geometry) {
        geometry[index].onset = onset_geometry[i];
        geometry[index].confirm = dwell == 0 ? onset_geometry[i] :
          proton_geometry(s.h, s.confirmed, candidate, s.lane, total, pos, cell, ions, ion_offsets);
      }
    }
    s.confirmed = candidate;
  }
}

ProtonHopping::ProtonHopping(const std::vector<std::string>& t, const Atom& atom,
  const std::vector<int>& offsets, const std::vector<std::string>& dirs, double dt_fs)
  : dt_fs_(dt_fs), offsets_(offsets)
{
  if (t.size() < 5 || t.size() > 7 || !is_valid_int(t[1], &interval_) || interval_ <= 0 ||
      !is_valid_real(t[2], &max_oh_) || !std::isfinite(max_oh_) || max_oh_ <= 0 ||
      !is_valid_real(t[3], &gap_) || !std::isfinite(gap_) || gap_ < 0 ||
      !is_valid_real(t[4], &dwell_fs_) || !std::isfinite(dwell_fs_) || dwell_fs_ < 0 ||
      (t.size() >= 6 && t[5] != "detail") || (t.size() == 7 && t[6] != "geometry"))
    PRINT_INPUT_ERROR("compute_proton_hopping needs interval > 0, maxOH > 0, gap >= 0, dwell >= 0, optionally followed by detail [geometry].");
  detail_ = t.size() >= 6; geometry_ = t.size() == 7;
  double dwell_samples = std::ceil(dwell_fs_ / (dt_fs_ * interval_) - 1e-9);
  if (!std::isfinite(dwell_samples) || dwell_samples > INT_MAX / interval_)
    PRINT_INPUT_ERROR("compute_proton_hopping dwell is too large.");
  dwell_steps_ = static_cast<int>(std::max(0.0, dwell_samples)) * interval_;
  std::vector<int> oxygen, oo(1, 0), ions, io(1, 0);
  size_t lanes = offsets.size() - 1;
  for (size_t b = 0; b < lanes; ++b) {
    int nh = 0;
    for (int i = offsets[b]; i < offsets[b+1]; ++i) {
      if (geometry_ && atom.cpu_atom_symbol[i] == "Na") ions.push_back(i + 1);
      if (geometry_ && atom.cpu_atom_symbol[i] == "Cl") ions.push_back(-i - 1);
      if (atom.cpu_atom_symbol[i] == "O") { oxygen.push_back(i); o_types_.push_back(atom.cpu_type[i]); }
      if (atom.cpu_atom_symbol[i] == "H") {
        states_.push_back({i, static_cast<int>(b), -1, -1, 0});
        h_types_.push_back(atom.cpu_type[i]);
        ++nh;
      }
    }
    if (oxygen.size() - oo.back() < 2 || nh == 0)
      PRINT_INPUT_ERROR("compute_proton_hopping requires at least two O and one H per lane.");
    oo.push_back(static_cast<int>(oxygen.size()));
    io.push_back(static_cast<int>(ions.size()));
    h_counts_.push_back(nh);
  }
  std::sort(h_types_.begin(), h_types_.end());
  h_types_.erase(std::unique(h_types_.begin(), h_types_.end()), h_types_.end());
  std::sort(o_types_.begin(), o_types_.end());
  o_types_.erase(std::unique(o_types_.begin(), o_types_.end()), o_types_.end());
  std::vector<int> is_oxygen(atom.number_of_atoms, 0);
  for (int i : oxygen) is_oxygen[i] = 1;
  is_oxygen_.resize(is_oxygen.size()); is_oxygen_.copy_from_host(is_oxygen.data());
  events_host_.resize(states_.size()); hopped_.assign(states_.size(), 0);
  events_gpu_.resize(states_.size()); event_count_.resize(detail_ ? 2 : 1);
  if (detail_) {
    changes_gpu_.resize(states_.size()); changes_host_.resize(states_.size());
    candidates_.assign(states_.size(), -2); starts_.resize(states_.size());
    first_o_.assign(states_.size(), -1); first_onset_.assign(states_.size(), -1); first_confirm_.assign(states_.size(), -1);
    segment_rows_.assign(lanes, 0); geometry_rows_.assign(lanes, 0);
  }
  if (geometry_) {
    onset_geometry_.resize(states_.size()); geometry_gpu_.resize(states_.size()); geometry_host_.resize(states_.size());
    if (!ions.empty()) { ions_.resize(ions.size()); ions_.copy_from_host(ions.data()); }
    ion_offsets_.resize(io.size()); ion_offsets_.copy_from_host(io.data());
  }
  oxygen_.resize(oxygen.size()); oxygen_.copy_from_host(oxygen.data());
  oxygen_offsets_.resize(oo.size()); oxygen_offsets_.copy_from_host(oo.data());
  gpu_states_.resize(states_.size()); gpu_states_.copy_from_host(states_.data());
  counts_.assign(lanes, 0); distinct_.assign(lanes, 0);
  for (size_t b = 0; b < lanes; ++b) {
    std::string prefix = dirs.empty() ? "proton_" : dirs[b] + "/proton_";
    std::string suffix = dirs.empty() ? atom.batch_outputs[b].substr(3) : ".out";
    FILE* summary = my_fopen((prefix + "hopping" + suffix).c_str(), "a");
    FILE* events = my_fopen((prefix + "events" + suffix).c_str(), "a");
    long long segment_id = 0;
    if (detail_) {
#ifdef _WIN32
      if (_fseeki64(events, 0, SEEK_END)) PRINT_INPUT_ERROR("Cannot seek proton events.");
      segment_id = _ftelli64(events);
#else
      if (fseeko(events, 0, SEEK_END)) PRINT_INPUT_ERROR("Cannot seek proton events.");
      segment_id = static_cast<long long>(ftello(events));
#endif
    }
    if (segment_id < 0 || fprintf(summary, "# new segment: time_ps total_hops distinct_H hops_per_H_ps\n") < 0 ||
        fprintf(events, "# new segment: onset_ps confirm_ps H_ID from_O to_O\n") < 0)
      PRINT_INPUT_ERROR("Cannot write proton hopping output.");
    summaries_.push_back(summary); events_.push_back(events);
    if (detail_) {
      FILE* initial = my_fopen((prefix + "initial" + suffix).c_str(), "ab");
      FILE* segments = my_fopen((prefix + "segments" + suffix).c_str(), "ab");
      FILE* geometry = geometry_ ? my_fopen((prefix + "geometry" + suffix).c_str(), "ab") : nullptr;
      for (FILE* f : {initial, segments, geometry}) if (f && fprintf(f,
        "# new segment: schema=1 segment_id=%lld dt_fs=%.17g interval_steps=%d maxOH_A=%.17g gap_A=%.17g dwell_fs=%.17g dwell_steps=%d\n",
        segment_id, dt_fs_, interval_, max_oh_, gap_, dwell_fs_, dwell_steps_) < 0)
        PRINT_INPUT_ERROR("Cannot write proton detail header.");
      if (fprintf(initial, "# columns H_ID first_O first_onset_step first_confirm_step\n") < 0 ||
          fprintf(segments, "# columns H_ID candidate_O first_step last_step\n") < 0 ||
          (geometry && fprintf(geometry, "# columns onset_step confirm_step H_ID from_O to_O phase dx_A dy_A dz_A rOH_from_A rOH_to_A Na_from_ID rNa_from_A Cl_from_ID rCl_from_A Na_to_ID rNa_to_A Cl_to_ID rCl_to_A\n") < 0))
        PRINT_INPUT_ERROR("Cannot write proton detail columns.");
      initials_.push_back(initial); segments_.push_back(segments); if (geometry) geometries_.push_back(geometry);
    }
  }
}

void ProtonHopping::sample(int step, const Atom& atom, const Box& box, bool last,
  Force& force, bool use_neighbors)
{
  const int* nn = nullptr; const int* nl = nullptr;
  if (use_neighbors && force.get_number_of_potentials() == 1) {
    Potential& potential = force.get_potential(0);

    if (auto* nep = dynamic_cast<NEP*>(&potential)) {
      bool covers = true;
      for (int h : h_types_) for (int o : o_types_)
        covers = covers && nep->hopping_cutoff(h, o) > max_oh_ + gap_ + 0.01;
      if (covers) {
        bool small = nep->small_box_data.NN_radial.size() > 0;
        nn = small ? nep->small_box_data.NN_radial.data() : nep->nep_data.NN_radial.data();
        nl = small ? nep->small_box_data.NL_radial.data() : nep->nep_data.NL_radial.data();
      }
    } else if (auto* nep = dynamic_cast<NEP_Charge*>(&potential)) {
      bool covers = true;
      for (int h : h_types_) for (int o : o_types_)
        covers = covers && nep->hopping_cutoff(h, o) > max_oh_ + gap_ + 0.01;
      if (covers) {
        bool small = nep->small_box_data.NN_radial.size() > 0;
        nn = small ? nep->small_box_data.NN_radial.data() : nep->nep_data.NN_radial.data();
        nl = small ? nep->small_box_data.NL_radial.data() : nep->nep_data.NL_radial.data();
      }
    }
  }
  int n = static_cast<int>(states_.size()), counters[2] = {0, 0};
  CHECK(gpuMemset(event_count_.data(), 0, sizeof(int) * (detail_ ? 2 : 1)));
  if (geometry_) {
    proton_sample<true><<<(n + 127) / 128, 128>>>(n, atom.number_of_atoms,
      atom.position_per_atom.data(), box, oxygen_.data(), oxygen_offsets_.data(),
      gpu_states_.data(), step, dwell_steps_, max_oh_, gap_, nn, nl,
      is_oxygen_.data(), events_gpu_.data(), event_count_.data(), changes_gpu_.data(),
      onset_geometry_.data(), geometry_gpu_.data(), ions_.size() ? ions_.data() : nullptr,
      ion_offsets_.data());
  } else {
    proton_sample<false><<<(n + 127) / 128, 128>>>(n, atom.number_of_atoms,
      atom.position_per_atom.data(), box, oxygen_.data(), oxygen_offsets_.data(),
      gpu_states_.data(), step, dwell_steps_, max_oh_, gap_, nn, nl,
      is_oxygen_.data(), events_gpu_.data(), event_count_.data(),
      detail_ ? changes_gpu_.data() : nullptr, nullptr, nullptr, nullptr, nullptr);
  }
  GPU_CHECK_KERNEL
  event_count_.copy_to_host(counters);
  int event_count = counters[0];
  if (detail_ && counters[1]) {
    changes_gpu_.copy_to_host(changes_host_.data(), counters[1]);
    for (int j = 0; j < counters[1]; ++j) {
      int i = changes_host_[j].state;
      if (candidates_[i] != -2) close_segment(i, step - interval_);
      candidates_[i] = changes_host_[j].candidate; starts_[i] = step;
    }
  }
  last_step_ = step;
  if (geometry_ && event_count) geometry_gpu_.copy_to_host(geometry_host_.data(), event_count);
  if (event_count) events_gpu_.copy_to_host(events_host_.data(), event_count);
  double time_ps = step * dt_fs_ / 1000.0;
  for (int i = 0; i < event_count; ++i) {
    const auto& event = events_host_[i];
    const auto& state = states_[event.state];
    int b = state.lane;
    ++counts_[b];
    if (!hopped_[event.state]) { ++distinct_[b]; hopped_[event.state] = 1; }
    if (fprintf(events_[b], "%.10g %.10g %d %d %d\n", event.onset * dt_fs_ / 1000.0,
        time_ps, state.h - offsets_[b] + 1, event.from - offsets_[b] + 1,
        event.to - offsets_[b] + 1) < 0)
      PRINT_INPUT_ERROR("Cannot write proton events.");
    if (geometry_) {
      for (int phase = 0; phase < 2; ++phase) {
        const auto& g = phase ? geometry_host_[i].confirm : geometry_host_[i].onset;
        auto id = [&](int a) { return a ? a - offsets_[b] : 0; };
        if (fprintf(geometries_[b], "%d %d %d %d %d %d %.17g %.17g %.17g %.17g %.17g %d %.17g %d %.17g %d %.17g %d %.17g\n",
          event.onset, step, state.h - offsets_[b] + 1, event.from - offsets_[b] + 1, event.to - offsets_[b] + 1,
          phase, g.dx, g.dy, g.dz, g.oh_from, g.oh_to, id(g.na_from), g.rna_from, id(g.cl_from), g.rcl_from,
          id(g.na_to), g.rna_to, id(g.cl_to), g.rcl_to) < 0) PRINT_INPUT_ERROR("Cannot write proton geometry.");
        ++geometry_rows_[b];
      }
    }
  }
  if (last || time_ps - last_report_ps_ >= 1.0 - 1e-10) {
    for (size_t b = 0; b < summaries_.size(); ++b) {
      double rate = time_ps > 0 ? counts_[b] / (h_counts_[b] * time_ps) : 0;
      if (fprintf(summaries_[b], "%.10g %d %d %.10g\n", time_ps, counts_[b], distinct_[b], rate) < 0 ||
          fflush(summaries_[b]) || fflush(events_[b]) ||
          (detail_ && (fflush(initials_[b]) || fflush(segments_[b]) || (geometry_ && fflush(geometries_[b])))))
        PRINT_INPUT_ERROR("Cannot write proton hopping output.");
    }
    last_report_ps_ = time_ps;
  }
}

void ProtonHopping::close_segment(int i, int last_step)
{
  int b = states_[i].lane, candidate = candidates_[i];
  if (fprintf(segments_[b], "%d %d %d %d\n", states_[i].h - offsets_[b] + 1,
      candidate < 0 ? 0 : candidate - offsets_[b] + 1, starts_[i], last_step) < 0)
    PRINT_INPUT_ERROR("Cannot write proton segments.");
  ++segment_rows_[b];
  if (first_o_[i] < 0 && candidate >= 0 && last_step - starts_[i] >= dwell_steps_) {
    first_o_[i] = candidate; first_onset_[i] = starts_[i]; first_confirm_[i] = starts_[i] + dwell_steps_;
  }
}

void ProtonHopping::finish()
{
  if (detail_) {
    for (size_t i = 0; i < states_.size(); ++i) {
      if (candidates_[i] != -2) close_segment(static_cast<int>(i), last_step_);
      int b = states_[i].lane;
      if (fprintf(initials_[b], "%d %d %d %d\n", states_[i].h - offsets_[b] + 1,
          first_o_[i] < 0 ? 0 : first_o_[i] - offsets_[b] + 1, first_onset_[i], first_confirm_[i]) < 0)
        PRINT_INPUT_ERROR("Cannot write proton initial.");
    }
    for (size_t b = 0; b < initials_.size(); ++b) {
      if (fprintf(initials_[b], "# end segment: last_sample_step=%d rows=%d\n", last_step_, h_counts_[b]) < 0 ||
          fprintf(segments_[b], "# end segment: last_sample_step=%d rows=%lld\n", last_step_, segment_rows_[b]) < 0 ||
          (geometry_ && fprintf(geometries_[b], "# end segment: last_sample_step=%d rows=%lld\n", last_step_, geometry_rows_[b]) < 0))
        PRINT_INPUT_ERROR("Cannot write proton detail end.");
    }
    for (auto f : initials_) if (fclose(f)) PRINT_INPUT_ERROR("Cannot close proton initial.");
    for (auto f : segments_) if (fclose(f)) PRINT_INPUT_ERROR("Cannot close proton segments.");
    for (auto f : geometries_) if (fclose(f)) PRINT_INPUT_ERROR("Cannot close proton geometry.");
  }
  for (auto f : summaries_) if (fclose(f)) PRINT_INPUT_ERROR("Cannot close proton hopping output.");
  for (auto f : events_) if (fclose(f)) PRINT_INPUT_ERROR("Cannot close proton events.");
}
