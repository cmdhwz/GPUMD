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

__global__ void proton_sample(int n, int total, const double* pos, Box box,
  const int* oxygen, const int* oo, ProtonState* states, int step,
  int dwell, double cutoff, double gap, const int* nn, const int* nl,
  const int* is_oxygen, ProtonEvent* events, int* event_count)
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
  if (candidate < 0) { s.candidate = -1; return; }
  if (candidate != s.candidate) { s.candidate = candidate; s.onset = step; }
  if (step - s.onset >= dwell && s.confirmed != candidate) {
    if (s.confirmed >= 0) {
      int index = atomicAdd(event_count, 1);
      events[index] = {i, s.onset, s.confirmed, candidate};
    }
    s.confirmed = candidate;
  }
}

ProtonHopping::ProtonHopping(const std::vector<std::string>& t, const Atom& atom,
  const std::vector<int>& offsets, const std::vector<std::string>& dirs, double dt_fs)
  : dt_fs_(dt_fs), offsets_(offsets)
{
  double dwell_fs;
  if (t.size() != 5 || !is_valid_int(t[1], &interval_) || interval_ <= 0 ||
      !is_valid_real(t[2], &max_oh_) || !std::isfinite(max_oh_) || max_oh_ <= 0 ||
      !is_valid_real(t[3], &gap_) || !std::isfinite(gap_) || gap_ < 0 ||
      !is_valid_real(t[4], &dwell_fs) || !std::isfinite(dwell_fs) || dwell_fs < 0)
    PRINT_INPUT_ERROR("compute_proton_hopping needs interval > 0, maxOH > 0, gap >= 0, dwell >= 0.");
  double dwell_samples = std::ceil(dwell_fs / (dt_fs_ * interval_) - 1e-9);
  if (!std::isfinite(dwell_samples) || dwell_samples > INT_MAX / interval_)
    PRINT_INPUT_ERROR("compute_proton_hopping dwell is too large.");
  dwell_steps_ = static_cast<int>(std::max(0.0, dwell_samples)) * interval_;
  std::vector<int> oxygen, oo(1, 0);
  for (size_t b = 0; b < dirs.size(); ++b) {
    int nh = 0;
    for (int i = offsets[b]; i < offsets[b+1]; ++i) {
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
  events_gpu_.resize(states_.size()); event_count_.resize(1);
  oxygen_.resize(oxygen.size()); oxygen_.copy_from_host(oxygen.data());
  oxygen_offsets_.resize(oo.size()); oxygen_offsets_.copy_from_host(oo.data());
  gpu_states_.resize(states_.size()); gpu_states_.copy_from_host(states_.data());
  counts_.assign(dirs.size(), 0); distinct_.assign(dirs.size(), 0);
  for (const auto& dir : dirs) {
    FILE* summary = my_fopen((dir + "/proton_hopping.out").c_str(), "a");
    FILE* events = my_fopen((dir + "/proton_events.out").c_str(), "a");
    if (fprintf(summary, "# new segment: time_ps total_hops distinct_H hops_per_H_ps\n") < 0 ||
        fprintf(events, "# new segment: onset_ps confirm_ps H_ID from_O to_O\n") < 0)
      PRINT_INPUT_ERROR("Cannot write proton hopping output.");
    summaries_.push_back(summary); events_.push_back(events);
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
  int n = static_cast<int>(states_.size()), event_count = 0;
  CHECK(gpuMemset(event_count_.data(), 0, sizeof(int)));
  proton_sample<<<(n + 127) / 128, 128>>>(n, atom.number_of_atoms,
    atom.position_per_atom.data(), box, oxygen_.data(), oxygen_offsets_.data(),
    gpu_states_.data(), step, dwell_steps_, max_oh_, gap_, nn, nl,
    is_oxygen_.data(), events_gpu_.data(), event_count_.data());
  GPU_CHECK_KERNEL
  event_count_.copy_to_host(&event_count);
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
  }
  if (last || time_ps - last_report_ps_ >= 1.0 - 1e-10) {
    for (size_t b = 0; b < summaries_.size(); ++b) {
      double rate = time_ps > 0 ? counts_[b] / (h_counts_[b] * time_ps) : 0;
      if (fprintf(summaries_[b], "%.10g %d %d %.10g\n", time_ps, counts_[b], distinct_[b], rate) < 0 ||
          fflush(summaries_[b]) || fflush(events_[b]))
        PRINT_INPUT_ERROR("Cannot write proton hopping output.");
    }
    last_report_ps_ = time_ps;
  }
}

void ProtonHopping::finish()
{
  for (auto f : summaries_) if (fclose(f)) PRINT_INPUT_ERROR("Cannot close proton hopping output.");
  for (auto f : events_) if (fclose(f)) PRINT_INPUT_ERROR("Cannot close proton events.");
}
