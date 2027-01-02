#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

struct NEPPlaneFluxView
{
  int enabled = 0;
  int atom_count = 0;
  int plane_count = 0;
  int axis = 0;
  int pbc[3] = {0, 0, 0};
  double box_lengths[3] = {0.0, 0.0, 0.0};
  double max_reference_displacement = 0.0;
  const double* reference_positions = nullptr;
  const double* reference_shift = nullptr;
  const double* plane_positions = nullptr;
  const int* plane_offsets = nullptr;
  const int* candidate_offsets = nullptr;
  const int* candidate_planes = nullptr;
  const int* candidate_slots = nullptr;
  const int* selected_atoms = nullptr;
  double* coefficients = nullptr;
  int* error_flag = nullptr;
  int* first_error_step = nullptr;
  int sample_step = -1;
};

struct NEPBatchPlaneFluxLane
{
  NEPPlaneFluxView view;
  int offset = 0;
  int coefficient_values = 0;
};

struct NEPBatchPlaneFlux
{
  int enabled = 0;
  int step = -1;
  int reset_error = 0;
  int lane_count = 0;
  int max_work = 0;
  const NEPBatchPlaneFluxLane* lanes = nullptr;
  const int* atom_lane = nullptr;
  const std::uint16_t* atom_region = nullptr;
};

constexpr int NEP_PLANE_FLUX_ERROR_DISPLACEMENT = 1;
constexpr int NEP_PLANE_FLUX_ERROR_MISSING_SLOT = 2;
constexpr int NEP_PLANE_FLUX_ERROR_NONFINITE = 4;

#if defined(__CUDACC__) || defined(__HIPCC__)
#define NEP_PLANE_FLUX_ERROR_HD __host__ __device__ __forceinline__
#else
#define NEP_PLANE_FLUX_ERROR_HD inline
#endif

NEP_PLANE_FLUX_ERROR_HD void nep_plane_flux_record_error(
  int* error_flag, int* first_error_step, const int error, const int step)
{
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  atomicOr(error_flag, error);
  if (first_error_step) atomicCAS(first_error_step, -1, step);
#else
  if (error_flag) *error_flag |= error;
  if (first_error_step && *first_error_step < 0) *first_error_step = step;
#endif
}

NEP_PLANE_FLUX_ERROR_HD void nep_plane_flux_reset_error(int* error_flag, int* first_error_step)
{
  if (error_flag) *error_flag = 0;
  if (first_error_step) *first_error_step = -1;
}

#undef NEP_PLANE_FLUX_ERROR_HD

#if defined(__CUDACC__) || defined(__HIPCC__)
#define NEP_PLANE_FLUX_HD __host__ __device__
#else
#define NEP_PLANE_FLUX_HD
#endif

NEP_PLANE_FLUX_HD inline int nep_plane_crossing_direction(
  const double x1,
  const double wrapped_x2,
  const double plane,
  const double length,
  const bool periodic)
{
  double displacement = wrapped_x2 - x1;
  if (periodic) displacement -= ::nearbyint(displacement / length) * length;
  const double x2 = x1 + displacement;
  if (periodic) {
    const double midpoint = 0.5 * (x1 + x2);
    const int image = static_cast<int>(::floor((midpoint - plane) / length + 0.5));
    for (int k = image - 1; k <= image + 1; ++k) {
      const double plane_image = plane + k * length;
      if (x1 < plane_image && plane_image <= x2) return 1;
      if (x2 < plane_image && plane_image <= x1) return -1;
    }
    return 0;
  }
  if (x1 < plane && plane <= x2) return 1;
  if (x2 < plane && plane <= x1) return -1;
  return 0;
}

inline bool nep_plane_flux_bounds_valid(
  const double cutoff,
  const double max_displacement,
  const double length,
  const bool periodic)
{
  return !periodic || (std::isfinite(cutoff) && std::isfinite(max_displacement) &&
                       std::isfinite(length) && cutoff > 0.0 && max_displacement >= 0.0 &&
                       length > 0.0 && cutoff + 2.0 * max_displacement < 0.5 * length);
}

inline bool nep_plane_atom_selected(
  const double x,
  const double plane,
  const double length,
  const bool periodic,
  const double cutoff)
{
  double distance = std::abs(x - plane);
  if (periodic) distance = std::min(distance, length - distance);
  return distance <= cutoff;
}

NEP_PLANE_FLUX_HD inline int nep_plane_find_selected_slot(
  const int* selected_atoms,
  const int* plane_offsets,
  const int plane_count,
  const int plane,
  const int atom)
{
  if (!selected_atoms || !plane_offsets || plane < 0 || plane >= plane_count || atom < 0) return -1;
  int lower = plane_offsets[plane];
  int upper = plane_offsets[plane + 1];
  while (lower < upper) {
    const int middle = lower + (upper - lower) / 2;
    if (selected_atoms[middle] < atom) lower = middle + 1;
    else upper = middle;
  }
  return lower < plane_offsets[plane + 1] && selected_atoms[lower] == atom ? lower : -1;
}

NEP_PLANE_FLUX_HD inline int nep_plane_find_slot_fast(
  const NEPPlaneFluxView& view,
  const int plane,
  const int atom)
{
  if (view.candidate_slots && view.candidate_offsets && view.candidate_planes &&
      atom >= 0 && atom < view.atom_count) {
    const int begin = view.candidate_offsets[atom];
    const int end = view.candidate_offsets[atom + 1];
    for (int k = begin; k < end; ++k) {
      if (view.candidate_planes[k] == plane) return view.candidate_slots[k];
    }
    return -1;
  }
  return nep_plane_find_selected_slot(
    view.selected_atoms, view.plane_offsets, view.plane_count, plane, atom);
}

NEP_PLANE_FLUX_HD inline double nep_plane_flux_coefficient_sign(const int crossing_direction)
{
  return -static_cast<double>(crossing_direction);
}

inline bool nep_plane_build_candidate_index(
  const int atom_count,
  const int plane_count,
  const int* selected_atoms,
  const int selected_count,
  const int* plane_offsets,
  std::vector<int>& candidate_offsets,
  std::vector<int>& candidate_planes,
  std::vector<int>* candidate_slots = nullptr)
{
  if (atom_count < 0 || plane_count < 0 || selected_count < 0 || !plane_offsets ||
      (selected_count > 0 && !selected_atoms)) return false;
  const std::size_t offset_count = static_cast<std::size_t>(atom_count) + 1;
  if (offset_count > candidate_offsets.max_size() ||
      static_cast<std::size_t>(atom_count) > std::vector<int>().max_size() ||
      static_cast<std::size_t>(selected_count) > candidate_planes.max_size() ||
      (candidate_slots && static_cast<std::size_t>(selected_count) > candidate_slots->max_size()) ||
      plane_offsets[0] != 0 || plane_offsets[plane_count] != selected_count) return false;

  std::vector<int> counts(static_cast<std::size_t>(atom_count), 0);
  candidate_offsets.assign(offset_count, 0);
  candidate_planes.resize(static_cast<std::size_t>(selected_count));
  if (candidate_slots) candidate_slots->resize(static_cast<std::size_t>(selected_count));
  for (int p = 0; p < plane_count; ++p) {
    if (plane_offsets[p] < 0 || plane_offsets[p] > plane_offsets[p + 1] ||
        plane_offsets[p + 1] > selected_count) return false;
    int previous_atom = -1;
    for (int slot = plane_offsets[p]; slot < plane_offsets[p + 1]; ++slot) {
      const int atom = selected_atoms[slot];
      if (atom <= previous_atom || atom >= atom_count || counts[atom] == std::numeric_limits<int>::max()) return false;
      previous_atom = atom;
      ++counts[atom];
    }
  }
  for (int atom = 0; atom < atom_count; ++atom) {
    const long long next = static_cast<long long>(candidate_offsets[atom]) + counts[atom];
    if (next > std::numeric_limits<int>::max()) return false;
    candidate_offsets[static_cast<std::size_t>(atom) + 1] = static_cast<int>(next);
    counts[atom] = candidate_offsets[atom];
  }
  for (int p = 0; p < plane_count; ++p) {
    for (int slot = plane_offsets[p]; slot < plane_offsets[p + 1]; ++slot) {
      const int atom = selected_atoms[slot];
      const int idx = counts[atom]++;
      candidate_planes[idx] = p;
      if (candidate_slots) (*candidate_slots)[idx] = slot;
    }
  }
  return candidate_offsets.back() == selected_count;
}

inline double interface_shc_spectrum_value(
  const double dt_ps,
  const double omega,
  const double* correlation_plus,
  const double* correlation_minus,
  const int correlation_samples)
{
  double value = correlation_plus[0];
  for (int lag = 1; lag < correlation_samples; ++lag) {
    value += (correlation_plus[lag] + correlation_minus[lag]) *
             std::cos(omega * (lag * dt_ps));
  }
  return dt_ps * value / 3.14159265358979323846;
}

inline double interface_shc_frequency_integral(
  const double dt_ps,
  const double max_omega,
  const double* correlation_plus,
  const double* correlation_minus,
  const int correlation_samples)
{
  double integral = correlation_plus[0] * max_omega;
  for (int lag = 1; lag < correlation_samples; ++lag) {
    const double tau = lag * dt_ps;
    integral += (correlation_plus[lag] + correlation_minus[lag]) * std::sin(max_omega * tau) / tau;
  }
  return dt_ps * integral / 3.14159265358979323846;
}

inline bool interface_shc_frequency_grid_resolved(
  const double sample_dt_ps,
  const double max_omega,
  const int num_omega,
  const int correlation_samples)
{
  if (!std::isfinite(sample_dt_ps) || sample_dt_ps <= 0.0 ||
      !std::isfinite(max_omega) || max_omega <= 0.0 || num_omega < 2 || correlation_samples < 1)
    return false;
  const double max_phase_step =
    max_omega / (num_omega - 1) * (correlation_samples - 1) * sample_dt_ps;
  return std::isfinite(max_phase_step) && max_phase_step <= 3.14159265358979323846;
}

inline double interface_shc_trapezoid_integral(
  const double* values,
  const int num_omega,
  const double max_omega)
{
  if (num_omega < 2) return std::numeric_limits<double>::quiet_NaN();
  double sum = 0.5 * (values[0] + values[num_omega - 1]);
  for (int i = 1; i < num_omega - 1; ++i) sum += values[i];
  return sum * max_omega / (num_omega - 1);
}

#if defined(__CUDACC__) || defined(__HIPCC__)
__device__ __forceinline__ void record_nep_plane_flux(
  const NEPPlaneFluxView view,
  const int n1,
  const int n2,
  const float derivative[3])
{
  const int candidate_begin = view.candidate_offsets[n1];
  const int candidate_end = view.candidate_offsets[n1 + 1];
  if (candidate_begin == candidate_end) return;
  const int N = view.atom_count;
  const double x1 = view.reference_positions[static_cast<size_t>(view.axis) * N + n1];
  const double x2 = view.reference_positions[static_cast<size_t>(view.axis) * N + n2];
  for (int candidate = candidate_begin; candidate < candidate_end; ++candidate) {
    const int p = view.candidate_planes[candidate];
    const int direction = nep_plane_crossing_direction(
      x1, x2, view.plane_positions[p], view.box_lengths[view.axis], view.pbc[view.axis] != 0);
    if (direction == 0) continue;
    const int slot = nep_plane_find_slot_fast(view, p, n2);
    if (slot < 0) {
      nep_plane_flux_record_error(
        view.error_flag, view.first_error_step, NEP_PLANE_FLUX_ERROR_MISSING_SLOT, view.sample_step);
      continue;
    }
    if (!isfinite(derivative[0]) || !isfinite(derivative[1]) || !isfinite(derivative[2])) {
      nep_plane_flux_record_error(
        view.error_flag, view.first_error_step, NEP_PLANE_FLUX_ERROR_NONFINITE, view.sample_step);
      continue;
    }
    const double sign = nep_plane_flux_coefficient_sign(direction);
    for (int d = 0; d < 3; ++d) {
      atomicAdd(&view.coefficients[3 * static_cast<size_t>(slot) + d], sign * derivative[d]);
    }
  }
}

__device__ __forceinline__ void record_batch_nep_plane_flux(
  const NEPBatchPlaneFlux& pf,
  const int lane_idx,
  const int n1_global,
  const int n2_global,
  const float derivative[3])
{
  NEPBatchPlaneFluxLane lane = pf.lanes[lane_idx];
  lane.view.enabled = 1;
  lane.view.sample_step = pf.step;
  const int n1 = n1_global - lane.offset;
  const int n2 = n2_global - lane.offset;
  if (n2 < 0 || n2 >= lane.view.atom_count) {
    nep_plane_flux_record_error(
      lane.view.error_flag, lane.view.first_error_step, NEP_PLANE_FLUX_ERROR_MISSING_SLOT, pf.step);
    return;
  }
  record_nep_plane_flux(lane.view, n1, n2, derivative);
}

__device__ __forceinline__ void validate_nep_plane_flux_one(
  const int n,
  const NEPPlaneFluxView view,
  const double* position_x,
  const double* position_y,
  const double* position_z)
{
  if (!view.enabled || n >= view.atom_count) return;
  const double* current[3] = {position_x, position_y, position_z};
  double displacement_squared = 0.0;
  for (int d = 0; d < 3; ++d) {
    const double position = current[d][n];
    const double reference = view.reference_positions[static_cast<size_t>(d) * view.atom_count + n];
    if (!isfinite(position) || !isfinite(reference)) {
      nep_plane_flux_record_error(
        view.error_flag, view.first_error_step, NEP_PLANE_FLUX_ERROR_NONFINITE, view.sample_step);
      return;
    }
    double delta = position - reference;
    if (view.reference_shift) delta -= view.reference_shift[d];
    if (view.pbc[d]) delta -= nearbyint(delta / view.box_lengths[d]) * view.box_lengths[d];
    displacement_squared += delta * delta;
  }
  if (!isfinite(displacement_squared)) {
    nep_plane_flux_record_error(
      view.error_flag, view.first_error_step, NEP_PLANE_FLUX_ERROR_NONFINITE, view.sample_step);
  } else if (sqrt(displacement_squared) > view.max_reference_displacement) {
    nep_plane_flux_record_error(
      view.error_flag, view.first_error_step, NEP_PLANE_FLUX_ERROR_DISPLACEMENT, view.sample_step);
  }
}
#endif

inline void nep_plane_build_static_regions(
  const std::vector<double>& planes,
  const double length,
  const bool periodic,
  std::vector<double>& cuts)
{
  cuts = planes;
  std::sort(cuts.begin(), cuts.end());
  if (!periodic || cuts.empty() || !std::isfinite(length) || length <= 0.0) return;
  for (int iter = 0; iter < 3; ++iter) {
    bool inserted = false;
    double best_gap = 0.0;
    double best_mid = 0.0;
    const size_t m = cuts.size();
    for (size_t i = 0; i < m; ++i) {
      const double a = cuts[i];
      const double b = (i + 1 < m) ? cuts[i + 1] : cuts[0] + length;
      const double gap = b - a;
      if (gap >= 0.49 * length && gap > best_gap) {
        best_gap = gap;
        best_mid = a + 0.5 * gap;
        if (best_mid >= length) best_mid -= length;
        inserted = true;
      }
    }
    if (!inserted) break;
    cuts.push_back(best_mid);
    std::sort(cuts.begin(), cuts.end());
  }
}

#undef NEP_PLANE_FLUX_HD
