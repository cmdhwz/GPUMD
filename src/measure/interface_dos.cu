/*
    Copyright 2017 Zheyong Fan and GPUMD development team.
    This file is part of GPUMD.
    GPUMD is free software: you can redistribute it and/or modify
    it under the terms of the GNU Lesser General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.
*/

#include "interface_dos.cuh"
#include "compact_writer.cuh"
#include <algorithm>
#include "interface_geometry.cuh"
#include "interface_sampling_time.cuh"
#include "force/nep_plane_flux_view.cuh"
#include "integrate/integrate.cuh"
#include "model/atom.cuh"
#include "model/box.cuh"
#include "model/group.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/read_file.cuh"
#include <cmath>
#include <cstdio>
#include <limits>
#ifndef USE_HIP
#include <cublas_v2.h>
#include <cuda_runtime.h>
#endif

namespace
{
size_t checked_product(const size_t a, const size_t b)
{
  if (a && b > std::numeric_limits<size_t>::max() / a) {
    PRINT_INPUT_ERROR("compute_interface_dos allocation size overflows size_t.\n");
  }
  return a * b;
}

size_t checked_sum(const size_t a, const size_t b)
{
  if (b > std::numeric_limits<size_t>::max() - a) {
    PRINT_INPUT_ERROR("compute_interface_dos allocation byte count overflows size_t.\n");
  }
  return a + b;
}

static __global__ void batch_dos_sample(const BatchDOSBin* bins, int nc, int slot, int valid, double conversion) {
  const BatchDOSBin b = bins[blockIdx.x];
  const int t = threadIdx.x;
  for (int i = b.begin + t; i < b.end; i += blockDim.x) {
    const int atom = b.atoms[i];
    for (int d = 0; d < 3; ++d)
      b.ring[(static_cast<size_t>(slot) * 3 + d) * b.selected + i] =
        b.velocity[static_cast<size_t>(d) * b.stride + atom] * conversion;
  }
  __syncthreads();
  const int warp = t / 32, lane = t % 32;
  for (int channel_lag = warp; channel_lag < 3 * valid; channel_lag += 4) {
    const int d = channel_lag / valid, lag = channel_lag % valid;
    const int previous = interface_ring_previous_slot(slot, lag, nc);
    double sum = 0;
    for (int i = b.begin + lane; i < b.end; i += 32)
      sum += b.ring[(static_cast<size_t>(slot) * 3 + d) * b.selected + i] *
        b.ring[(static_cast<size_t>(previous) * 3 + d) * b.selected + i];
    for (int offset = 16; offset; offset /= 2) {
#ifdef USE_HIP
      sum += __shfl_down(sum, offset, 32);
#else
      sum += __shfl_down_sync(0xffffffffu, sum, offset, 32);
#endif
    }
    if (!lane) b.sum[(static_cast<size_t>(b.bin) * 3 + d) * nc + lag] += sum;
  }
}

__global__ void gpu_normalize_interface_vacf(
  const size_t vacf_size,
  const int correlation_samples,
  const int block_samples,
  const int* atoms_per_bin,
  const double* vacf_sum,
  double* vacf,
  int* error_info)
{
  const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= vacf_size) return;
  const int lag = static_cast<int>(index % correlation_samples);
  const size_t channel = index / correlation_samples;
  const size_t bin = channel / 3;
  const int atom_count = atoms_per_bin[bin];
  const double nan = NAN;
  const double c0 = atom_count > 0
    ? vacf_sum[channel * correlation_samples] /
        (static_cast<double>(block_samples) * atom_count)
    : nan;
  double raw = nan;
  double normalized = nan;
  const int status = interface_vacf_normalize_sample(
    vacf_sum[index], c0, block_samples, lag, atom_count, raw, normalized);
  if (status == INTERFACE_VACF_SAMPLE_INVALID) {
    if (atomicCAS(error_info, 0, 1) == 0) error_info[1] = static_cast<int>(index);
    vacf[index] = nan;
    return;
  }
  vacf[index] = raw;
}

__global__ void gpu_interface_vdos(
  const int bin_count,
  const int correlation_samples,
  const int num_omega,
  const double max_omega,
  const double dt_ps,
  const double* vacf,
  double* vdos)
{
  const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(bin_count) * 3 * num_omega;
  if (index < total) {
    const int omega_id = index % num_omega;
    const size_t channel = index / num_omega;
    const double omega = max_omega * omega_id / (num_omega - 1);
    double spectrum = 0.0;
    for (int lag = 0; lag < correlation_samples; ++lag) {
      const double window = interface_hann_window(lag, correlation_samples);
      const double factor = interface_one_sided_factor(lag);
      spectrum += factor * window * vacf[channel * correlation_samples + lag] *
        cos(omega * lag * dt_ps);
    }
    vdos[index] = spectrum * dt_ps;
  }
}
} // namespace

ComputeInterfaceDOS::ComputeInterfaceDOS(
  const std::vector<std::string>& tokens,
  const std::shared_ptr<InterfaceGeometry>& interface_geometry,
  const int number_of_types)
  : interface_geometry_(interface_geometry), number_of_types_(number_of_types)
{
  action_name = "compute_interface_dos";
  aligned_ = tokens.size() == 15 && tokens[10] == "interface_aligned";
  if (aligned_ && (!is_valid_real(tokens[11], &plane_) || !is_valid_real(tokens[12], &half_width_) ||
      !is_valid_real(tokens[13], &near_width_) || !is_valid_real(tokens[14], &far_width_) ||
      !std::isfinite(plane_) || !std::isfinite(half_width_) || !std::isfinite(near_width_) ||
      !std::isfinite(far_width_) || half_width_ <= 0 || near_width_ <= 0 || far_width_ <= 0))
    PRINT_INPUT_ERROR("Expected interface_aligned z_if W dz_near dz_far with positive finite widths.");
  if ((!aligned_ && tokens.size() != 10) ||
      !is_valid_int(tokens[1], &sample_interval_) ||
      !is_valid_int(tokens[2], &correlation_samples_) ||
      !is_valid_int(tokens[3], &block_samples_) ||
      !is_valid_int(tokens[4], &num_omega_) ||
      !is_valid_real(tokens[5], &max_omega_rad_ps_) ||
      !is_valid_int(tokens[6], &bin_lo_) ||
      !is_valid_int(tokens[7], &bin_hi_) ||
      !is_valid_int(tokens[8], &type_id_)) {
    PRINT_INPUT_ERROR(
      "compute_interface_dos syntax: <sample_interval> <Nc> <block_samples> <num_omega> "
      "<max_omega_rad_ps> <bin_lo> <bin_hi> <type_id|-1> <prefix>.\n");
  }
  if (sample_interval_ <= 0 || correlation_samples_ <= 0 ||
      static_cast<long long>(block_samples_) < 2LL * correlation_samples_ || num_omega_ < 2 ||
      !std::isfinite(max_omega_rad_ps_) || max_omega_rad_ps_ <= 0.0 ||
      type_id_ < -1 || type_id_ >= number_of_types_ || tokens[9].empty()) {
    PRINT_INPUT_ERROR("Invalid compute_interface_dos range or sampling parameter.\n");
  }
  prefix_ = tokens[9];
}

std::vector<int> ComputeInterfaceDOS::aligned_bins(const Atom& atom)
{
  const auto& g = *interface_geometry_;
  const double lo = g.bins()[bin_lo_].lower_A, hi = g.bins()[bin_hi_-1].upper_A;
  if (!(lo < plane_ && plane_ < hi)) PRINT_INPUT_ERROR("DOS interface must be inside the selected window.");
  std::vector<double> edges{plane_};
  auto extend = [&](int sign, double limit, double width) {
    const double start = edges.back();
    if (sign*(limit-start) <= 0) return;
    if (std::abs(limit-start)/width > atom.number_of_atoms)
      PRINT_INPUT_ERROR("Too many aligned DOS bins.");
    for (int k = 1; sign*(limit-start)-k*width > 1e-10*width; ++k)
      edges.push_back(start + sign*k*width);
    edges.push_back(limit);
  };
  extend(-1, std::max(lo,plane_-half_width_), near_width_);
  extend(-1, lo, far_width_);
  std::reverse(edges.begin(),edges.end());
  extend(1, std::min(hi,plane_+half_width_), near_width_);
  extend(1, hi, far_width_);
  bin_lo_ = 0; bin_hi_ = int(edges.size())-1;
  std::vector<int> labels(atom.number_of_atoms,-1), al(bin_hi_), ga(bin_hi_), arsenic(bin_hi_), total(bin_hi_);
  for (int i = 0; i < atom.number_of_atoms; ++i) {
    const double x = g.reference_positions()[3ull*i+g.axis()];
    if (x < lo || x >= hi) continue;
    const int b = int(std::upper_bound(edges.begin(),edges.end(),x)-edges.begin())-1;
    labels[i] = b;
    const auto& s = atom.cpu_atom_symbol[i];
    al[b] += s=="Al"; ga[b] += s=="Ga"; arsenic[b] += s=="As"; ++total[b];
  }
  FILE* f = my_fopen((prefix_+"_composition.out").c_str(),"wx");
  fprintf(f,"# bin lower_A upper_A atoms Al Ga As pure_material cation_per_As\n");
  for (int b = 0; b < bin_hi_; ++b) {
    fprintf(f,"%d %.17g %.17g %d %d %d %d %d %.17g\n",b,edges[b],edges[b+1],total[b],
      al[b],ga[b],arsenic[b],int(total[b]>0 && (!al[b] || !ga[b])),
      arsenic[b] ? double(al[b]+ga[b])/arsenic[b] : std::numeric_limits<double>::quiet_NaN());
  }
  const bool failed = ferror(f);
  if (fclose(f) || failed) PRINT_INPUT_ERROR("Cannot write aligned DOS composition.");
  return labels;
}

void ComputeInterfaceDOS::pre_run(
  const int number_of_steps,
  const double time_step,
  Integrate& integrate,
  std::vector<Group>& group,
  Atom& atom,
  Box& box,
  Force& force)
{
  if (!interface_geometry_ || !interface_geometry_->initialized()) {
    PRINT_INPUT_ERROR("compute_interface_dos requires initialized interface geometry.\n");
  }
  if (is_pimd(integrate.get_type())) {
    PRINT_INPUT_ERROR("compute_interface_dos supports classical MD only; PIMD/RPMD velocities are not accepted.\n");
  }
  if (batch_velocity_ && batch_velocity_stride_ < atom.number_of_atoms) {
    PRINT_INPUT_ERROR("compute_interface_dos batch velocity stride is smaller than the lane atom count.\n");
  }
  if (interface_geometry_->atom_bin().size() != static_cast<size_t>(atom.number_of_atoms)) {
    PRINT_INPUT_ERROR("compute_interface_dos atom count differs from shared geometry.\n");
  }
  if (bin_lo_ < 0 || bin_hi_ <= bin_lo_ || bin_hi_ > interface_geometry_->bin_count()) {
    PRINT_INPUT_ERROR("compute_interface_dos uses a zero-based half-open bin range [lo, hi).\n");
  }
  if (number_of_steps < 0) {
    PRINT_INPUT_ERROR("compute_interface_dos requires a nonnegative run length.\n");
  }
  nominal_step_size_ = time_step;
  double nominal_dt_ps = 0.0;
  if (!interface_sample_interval_ps(
        time_step, TIME_UNIT_CONVERSION, sample_interval_, nominal_dt_ps) ||
      max_omega_rad_ps_ > PI / nominal_dt_ps) {
    PRINT_INPUT_ERROR("compute_interface_dos max omega exceeds the sampling Nyquist limit.\n");
  }
  nominal_sample_dt_ps_ = nominal_dt_ps;
  frequency_grid_underresolved_ = !interface_shc_frequency_grid_resolved(
    nominal_dt_ps, max_omega_rad_ps_, num_omega_, correlation_samples_);
  if (block_samples_ > number_of_steps / sample_interval_) {
    PRINT_INPUT_ERROR("compute_interface_dos block_samples exceeds available samples in this run.\n");
  }

  std::vector<int> local_bins;
  if (aligned_) local_bins = aligned_bins(atom);
  const auto& membership = aligned_ ? local_bins : interface_geometry_->atom_bin();
  const int bins_in_window = bin_hi_ - bin_lo_;
  atoms_per_bin_.resize(bins_in_window, 0);
  for (size_t n = 0; n < interface_geometry_->atom_bin().size(); ++n) {
    const int bin = membership[n];
    if (bin < bin_lo_ || bin >= bin_hi_ || interface_geometry_->atom_bath()[n] != 0 ||
        interface_geometry_->atom_fixed()[n] || interface_geometry_->atom_moving()[n] ||
        (type_id_ >= 0 && interface_geometry_->atom_type()[n] != type_id_)) {
      continue;
    }
    selected_atoms_.emplace_back(static_cast<int>(n));
    selected_local_bins_.emplace_back(bin - bin_lo_);
    ++atoms_per_bin_[bin - bin_lo_];
  }

  const size_t selected_count = selected_atoms_.size();
  const size_t ring_size = checked_product(checked_product(selected_count, correlation_samples_), 3);
  const size_t channels = checked_product(static_cast<size_t>(bins_in_window), 3);
  const size_t vacf_size = checked_product(channels, correlation_samples_);
  const size_t vdos_size = checked_product(channels, num_omega_);
  const size_t total_samples = static_cast<size_t>(number_of_steps) / sample_interval_;
  complete_block_capacity_ = total_samples / block_samples_;
  const size_t cached_vacf_size = checked_product(compact_writer_ ? 1 : complete_block_capacity_, vacf_size);
  const size_t cached_vdos_size = checked_product(compact_writer_ ? 0 : complete_block_capacity_, vdos_size);
  if (selected_count > static_cast<size_t>(std::numeric_limits<int>::max()) ||
      vacf_size > static_cast<size_t>(std::numeric_limits<int>::max()) ||
      ring_size > std::numeric_limits<size_t>::max() / sizeof(double) ||
      vacf_size > std::numeric_limits<size_t>::max() / sizeof(double) ||
      vdos_size > std::numeric_limits<size_t>::max() / sizeof(double) ||
      vdos_size > static_cast<size_t>(std::numeric_limits<int>::max()) * 128) {
    PRINT_INPUT_ERROR("compute_interface_dos allocation size is outside the supported range.\n");
  }
  size_t cpu_cache_bytes = checked_sum(
    checked_product(checked_sum(cached_vacf_size, cached_vdos_size), sizeof(double)),
    checked_product(compact_writer_ ? 0 : complete_block_capacity_, sizeof(InterfaceDOSBlockMetadata)));
  cpu_cache_bytes = checked_sum(
    cpu_cache_bytes,
    checked_product(checked_sum(checked_product(selected_count, 2), bins_in_window), sizeof(int)));
  if (compact_writer_) cpu_cache_bytes = checked_sum(cpu_cache_bytes, checked_product(checked_product(vacf_size, 2), sizeof(double)));
  size_t allocated_elements = checked_sum(ring_size, checked_product(vacf_size, 2));
  allocated_elements = checked_sum(allocated_elements, vdos_size);
  const size_t selection_elements = checked_sum(
    selected_count, checked_sum(bins_in_window, 2));
  allocated_bytes_ = checked_sum(
    checked_product(allocated_elements, sizeof(double)),
    checked_product(selection_elements, sizeof(int)));
  allocated_bytes_ = checked_sum(allocated_bytes_, checked_product(bins_in_window, sizeof(BatchDOSBin)));
  if (cached_vacf_size > std::vector<double>().max_size() ||
      cached_vdos_size > std::vector<double>().max_size() ||
      complete_block_capacity_ > std::vector<InterfaceDOSBlockMetadata>().max_size()) {
    PRINT_INPUT_ERROR("compute_interface_dos host cache exceeds vector capacity.\n");
  }
  if (selected_count) {
    gpu_selected_atoms_.resize(selected_count);
    gpu_velocity_ring_.resize(ring_size);
  }
  gpu_atoms_per_bin_.resize(bins_in_window);
  gpu_atoms_per_bin_.copy_from_host(atoms_per_bin_.data(), bins_in_window);
  gpu_vacf_sum_.resize(vacf_size);
  gpu_vacf_.resize(vacf_size);
  if (selected_count) {
    std::vector<int> offsets(bins_in_window + 1, 0);
    for (int b = 0; b < bins_in_window; ++b) offsets[b + 1] = offsets[b] + atoms_per_bin_[b];
    std::vector<int> positions = offsets, sorted(selected_count);
    for (size_t i = 0; i < selected_count; ++i)
      sorted[positions[selected_local_bins_[i]]++] = selected_atoms_[i];
    gpu_selected_atoms_.copy_from_host(sorted.data(), selected_count);
    std::vector<BatchDOSBin> bins;
    for (int b = 0; b < bins_in_window; ++b)
      if (offsets[b] < offsets[b + 1])
        bins.push_back({gpu_selected_atoms_.data(), batch_velocity_ ? batch_velocity_ : atom.velocity_per_atom.data(),
          gpu_velocity_ring_.data(), gpu_vacf_sum_.data(), offsets[b], offsets[b + 1], int(selected_count),
          batch_velocity_ ? batch_velocity_stride_ : atom.number_of_atoms, b, 0, 0});
    sample_bins_.resize(bins.size());
    sample_bins_.copy_from_host(bins.data());
  }
  gpu_vdos_.resize(vdos_size);
  gpu_error_info_.resize(2);
  cpu_vacf_.resize(cached_vacf_size);
  cpu_vdos_.resize(cached_vdos_size);
  cpu_block_metadata_.resize(compact_writer_ ? 0 : complete_block_capacity_);
  if (compact_writer_) {
    compact_file_ = compact_writer_->open(prefix_ + "_vacf.bin");
    char header[512];
    const int length = std::snprintf(header, sizeof(header), "NEMD1 DOS %zu %d %d %.17g %d %.17g %d %d %d\n", channels, correlation_samples_, block_samples_, nominal_sample_dt_ps_, num_omega_, max_omega_rad_ps_, bin_lo_, bin_hi_, type_id_);
    if (length < 0 || static_cast<size_t>(length) >= sizeof(header)) PRINT_INPUT_ERROR("compute_interface_dos compact header is too long.\n");
    compact_writer_->write(compact_file_, std::vector<char>(header, header + length));
    compact_sum_.assign(vacf_size, 0.0);
    compact_total_.assign(vacf_size, 0.0);
    compact_count_ = 0;
  }
  printf(
    "Interface DOS buffers allocate GPU %zu bytes, CPU %zu bytes (%zu complete blocks).\n",
    allocated_bytes_, cpu_cache_bytes, complete_block_capacity_);

  reset_block();
  samples_in_block_ = 0;
  block_index_ = 0;
  last_step_time_ps_ = 0.0;
  sample_dt_ps_ = 0.0;
  have_step_time_ = false;
  have_sample_dt_ = false;
  active_ = true;
}

void ComputeInterfaceDOS::pre_force(
  const int step,
  const double time_step,
  Integrate&,
  std::vector<Group>&,
  Atom&,
  Box&,
  Force&)
{
  if (!active_ || batch_grouped_) return;
  if (!interface_time_step_matches(time_step, nominal_step_size_)) {
    PRINT_INPUT_ERROR("compute_interface_dos rejects adaptive or changing time steps.\n");
  }
  if (step == 0) {
    if (!interface_sample_interval_ps(
          time_step, TIME_UNIT_CONVERSION, sample_interval_, sample_dt_ps_) ||
        max_omega_rad_ps_ > PI / sample_dt_ps_) {
      PRINT_INPUT_ERROR("compute_interface_dos observed time step exceeds its sampling Nyquist limit.\n");
    }
    frequency_grid_underresolved_ = !interface_shc_frequency_grid_resolved(
      sample_dt_ps_, max_omega_rad_ps_, num_omega_, correlation_samples_);
    have_sample_dt_ = true;
  } else if (!have_sample_dt_) {
    PRINT_INPUT_ERROR("compute_interface_dos did not observe the first integration step.\n");
  }
}

void ComputeInterfaceDOS::end_of_step(
  const int number_of_steps,
  int step,
  const int fixed_group,
  const int move_group,
  const double global_time,
  const double temperature,
  Integrate& integrate,
  Box& box,
  std::vector<Group>& group,
  GPU_Vector<double>& thermo,
  Atom& atom,
  Force& force)
{
  if (!active_ || batch_grouped_) return;
  const double now_ps = global_time * TIME_UNIT_CONVERSION / 1000.0;
  if (!interface_time_ps_is_increasing(now_ps, last_step_time_ps_, have_step_time_)) {
    PRINT_INPUT_ERROR("compute_interface_dos requires finite increasing time.\n");
  }
  last_step_time_ps_ = now_ps;
  have_step_time_ = true;
  if ((step + 1) % sample_interval_ != 0) return;
  if (!have_sample_dt_) PRINT_INPUT_ERROR("compute_interface_dos has no observed sample interval.\n");
  if (samples_in_block_ == 0) block_start_ps_ = now_ps;
  block_end_ps_ = now_ps;
  const int slot = interface_ring_slot(samples_in_block_, correlation_samples_);
  const int valid_lags = interface_valid_lag_count(samples_in_block_, correlation_samples_);
  const int selected_count = static_cast<int>(selected_atoms_.size());
  if (selected_count) {
    batch_dos_sample<<<sample_bins_.size(), 128>>>(
      sample_bins_.data(), correlation_samples_, slot, valid_lags, 1000.0 / TIME_UNIT_CONVERSION);
    GPU_CHECK_KERNEL
  }
  ++samples_in_block_;
  if (samples_in_block_ == block_samples_) {
    cache_complete_block();
    ++block_index_;
    reset_block();
  }
}

void ComputeInterfaceDOS::cache_complete_block()
{
  const int bins_in_window = bin_hi_ - bin_lo_;
  const size_t channels = static_cast<size_t>(bins_in_window) * 3;
  const size_t vacf_size = channels * correlation_samples_;
  const int threads = 128;
  gpu_normalize_interface_vacf<<<static_cast<int>((vacf_size + threads - 1) / threads), threads>>>(
    vacf_size, correlation_samples_, block_samples_, gpu_atoms_per_bin_.data(),
    gpu_vacf_sum_.data(), gpu_vacf_.data(), gpu_error_info_.data());
  GPU_CHECK_KERNEL
  int error_info[2] = {};
  gpu_error_info_.copy_to_host(error_info, 2);
  if (error_info[0] != 0) {
    const int channel = error_info[1] / correlation_samples_;
    const int lag = error_info[1] % correlation_samples_;
    const int local_bin = channel / 3;
    std::fprintf(
      stderr,
      "compute_interface_dos: non-finite populated-bin VACF at bin %d, direction %d, lag %d.\n",
      bin_lo_ + local_bin, channel % 3, lag);
    PRINT_INPUT_ERROR("compute_interface_dos rejected a non-finite block VACF before caching.\n");
  }

  if (compact_writer_) {
    gpu_vacf_.copy_to_host(cpu_vacf_.data(), vacf_size);
    if (!compact_count_) compact_start_ = block_start_ps_;
    compact_end_ = block_end_ps_;
    for (size_t i = 0; i < vacf_size; ++i) { compact_sum_[i] += cpu_vacf_[i]; compact_total_[i] += cpu_vacf_[i]; }
    if (++compact_count_ == compact_merge_) compact_flush();
    return;
  }
  const size_t vdos_size = channels * num_omega_;
  const size_t vacf_offset = static_cast<size_t>(block_index_) * vacf_size;
  gpu_vacf_.copy_to_host(cpu_vacf_.data() + vacf_offset, vacf_size);
  for (int local_bin = 0; local_bin < bins_in_window; ++local_bin) {
    if (atoms_per_bin_[local_bin] == 0) continue;
    for (int d = 0; d < 3; ++d) {
      const size_t channel = static_cast<size_t>(local_bin * 3 + d);
      const size_t raw_base = vacf_offset + channel * correlation_samples_;
      for (int lag = 0; lag < correlation_samples_; ++lag) {
        if (!std::isfinite(cpu_vacf_[raw_base + lag])) {
          PRINT_INPUT_ERROR("compute_interface_dos rejected a non-finite cached VACF for a populated bin.\n");
        }
      }
    }
  }
  cpu_block_metadata_[block_index_].start_ps = block_start_ps_;
  cpu_block_metadata_[block_index_].end_ps = block_end_ps_;
  cpu_block_metadata_[block_index_].samples = samples_in_block_;
  (void)vdos_size;
}

void ComputeInterfaceDOS::compact_flush()
{
  if (!compact_count_) return;
  const size_t channels = static_cast<size_t>(bin_hi_ - bin_lo_) * 3;
  std::vector<char> bytes;
  bytes.reserve(5 * sizeof(double) + channels * sizeof(double) + channels * (correlation_samples_ - 1) * sizeof(float));
  const auto append = [&bytes](const auto& value) { const char* p = reinterpret_cast<const char*>(&value); bytes.insert(bytes.end(), p, p + sizeof(value)); };
  const double nan = std::numeric_limits<double>::quiet_NaN();
  for (double x : {static_cast<double>(compact_count_), compact_start_, compact_end_, nan, nan}) append(x);
  for (size_t c = 0; c < channels; ++c) append(compact_sum_[c * correlation_samples_] / compact_count_);
  for (size_t c = 0; c < channels; ++c) {
    const double c0 = compact_sum_[c * correlation_samples_];
    for (int lag = 1; lag < correlation_samples_; ++lag) {
      const double raw = compact_sum_[c * correlation_samples_ + lag] / compact_count_;
      const float value = static_cast<float>(c0 == 0.0 ? raw : raw * compact_count_ / c0);
      append(value);
    }
  }
  compact_writer_->write(compact_file_, std::move(bytes));
  std::fill(compact_sum_.begin(), compact_sum_.end(), 0.0);
  compact_count_ = 0;
}

void ComputeInterfaceDOS::output_complete_block(const size_t block_index)
{
  const int bins_in_window = bin_hi_ - bin_lo_;
  const size_t channels = static_cast<size_t>(bins_in_window) * 3;
  const size_t vacf_size = channels * correlation_samples_;
  const size_t vdos_size = channels * num_omega_;
  const size_t vacf_offset = block_index * vacf_size;
  const size_t vdos_offset = block_index * vdos_size;
  const InterfaceDOSBlockMetadata& metadata = cpu_block_metadata_[block_index];
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const char* directions[3] = {"x", "y", "z"};
  for (int local_bin = 0; local_bin < bins_in_window; ++local_bin) {
    for (int d = 0; d < 3; ++d) {
      const size_t channel = static_cast<size_t>(local_bin * 3 + d);
      const size_t raw_base = vacf_offset + channel * correlation_samples_;
      const double c0 = cpu_vacf_[raw_base];
      const bool c0_valid = atoms_per_bin_[local_bin] > 0 && std::isfinite(c0);
      const size_t spectrum_base = vdos_offset + channel * num_omega_;
      double frequency_integral = c0 * max_omega_rad_ps_;
      for (int lag = 1; lag < correlation_samples_; ++lag) {
        const double tau = lag * sample_dt_ps_;
        frequency_integral += 2.0 * interface_hann_window(lag, correlation_samples_) *
          cpu_vacf_[raw_base + lag] * std::sin(max_omega_rad_ps_ * tau) / tau;
      }
      frequency_integral *= sample_dt_ps_ / PI;
      const double grid_integral = interface_shc_trapezoid_integral(
        cpu_vdos_.data() + spectrum_base, num_omega_, max_omega_rad_ps_) / PI;
      for (int lag = 0; lag < correlation_samples_; ++lag) {
        const int origins = interface_vacf_origin_count(block_samples_, lag);
        const double raw = cpu_vacf_[raw_base + lag];
        double normalized = nan;
        if (c0_valid && c0 > 0.0 && std::isfinite(raw)) {
          normalized = raw / c0;
          if (!std::isfinite(normalized)) normalized = nan;
        }
        std::fprintf(
          fid_vacf_, "%d %.12g %.12g %d %d %d %d %s %d %.12g %.12g %.12g\n",
          static_cast<int>(block_index), metadata.start_ps, metadata.end_ps, metadata.samples,
          origins, bin_lo_ + local_bin, type_id_, directions[d], lag,
          lag * sample_dt_ps_, raw, normalized);
      }
      for (int omega = 0; omega < num_omega_; ++omega) {
        const double frequency = max_omega_rad_ps_ * omega / (num_omega_ - 1);
        std::fprintf(
          fid_vdos_, "%d %.12g %.12g %d %d %d %d %s %.12g %.12g %.12g %.12g %.12g\n",
          static_cast<int>(block_index), metadata.start_ps, metadata.end_ps, metadata.samples,
          block_samples_, bin_lo_ + local_bin, type_id_, directions[d], frequency, c0,
          frequency_integral, grid_integral, cpu_vdos_[spectrum_base + omega]);
      }
    }
  }
}

void ComputeInterfaceDOS::reset_block()
{
  gpu_vacf_sum_.fill(0.0);
  gpu_error_info_.fill(0);
  samples_in_block_ = 0;
}

void ComputeInterfaceDOS::post_run(
  Atom& atom,
  Box& box,
  Integrate& integrate,
  const int number_of_steps,
  const double time_step,
  const double temperature)
{
  if (samples_in_block_ > 0) {
    printf(
      "compute_interface_dos dropped %d incomplete tail samples after %d complete blocks.\n",
      samples_in_block_, block_index_);
  }
  if (compact_writer_) {
    compact_flush();
    if (block_index_ > 0) {
      const size_t channels = static_cast<size_t>(bin_hi_ - bin_lo_) * 3;
      const size_t vdos_size = channels * num_omega_;
      for (double& x : compact_total_) x /= block_index_;
      gpu_vacf_.copy_from_host(compact_total_.data(), compact_total_.size());
      const int threads = 128;
      gpu_interface_vdos<<<static_cast<int>((vdos_size + threads - 1) / threads), threads>>>(
        bin_hi_ - bin_lo_, correlation_samples_, num_omega_, max_omega_rad_ps_, sample_dt_ps_, gpu_vacf_.data(), gpu_vdos_.data());
      GPU_CHECK_KERNEL
      cpu_vdos_.resize(vdos_size);
      gpu_vdos_.copy_to_host(cpu_vdos_.data(), vdos_size);
      std::vector<char> bytes;
      bytes.reserve(5 * sizeof(double) + vdos_size * sizeof(float));
      const auto append = [&bytes](const auto& value) { const char* p = reinterpret_cast<const char*>(&value); bytes.insert(bytes.end(), p, p + sizeof(value)); };
      const double nan = std::numeric_limits<double>::quiet_NaN();
      for (double x : {0.0, nan, nan, nan, nan}) append(x);
      for (double value : cpu_vdos_) { const float spectrum = static_cast<float>(value); append(spectrum); }
      compact_writer_->write(compact_file_, std::move(bytes));
    }
    active_ = false;
    return;
  }
  const double nominal_dt_ps = nominal_sample_dt_ps_;
  // Compute deferred per-block VDOS once after the MD loop finishes.
  {
    const int bins_in_window = bin_hi_ - bin_lo_;
    const size_t channels = static_cast<size_t>(bins_in_window) * 3;
    const size_t vacf_size = channels * correlation_samples_;
    const size_t vdos_size = channels * num_omega_;
    const int threads = 128;
    const int blocks = static_cast<int>((vdos_size + threads - 1) / threads);
    for (int b = 0; b < block_index_; ++b) {
      const size_t vacf_offset = static_cast<size_t>(b) * vacf_size;
      const size_t vdos_offset = static_cast<size_t>(b) * vdos_size;
      gpu_vacf_.copy_from_host(cpu_vacf_.data() + vacf_offset, vacf_size);
      gpu_interface_vdos<<<blocks, threads>>>(
        bins_in_window, correlation_samples_, num_omega_, max_omega_rad_ps_,
        sample_dt_ps_, gpu_vacf_.data(), gpu_vdos_.data());
      GPU_CHECK_KERNEL
      gpu_vdos_.copy_to_host(cpu_vdos_.data() + vdos_offset, vdos_size);
      for (int local_bin = 0; local_bin < bins_in_window; ++local_bin) {
        if (atoms_per_bin_[local_bin] == 0) continue;
        for (int d = 0; d < 3; ++d) {
          const size_t channel = static_cast<size_t>(local_bin * 3 + d);
          const size_t spectrum_base = vdos_offset + channel * num_omega_;
          for (int omega = 0; omega < num_omega_; ++omega) {
            if (!std::isfinite(cpu_vdos_[spectrum_base + omega])) {
              PRINT_INPUT_ERROR("compute_interface_dos rejected a non-finite cached VDOS for a populated bin.\n");
            }
          }
        }
      }
    }
  }
  const std::string vacf_name = prefix_ + "_vacf.out";
  const std::string vdos_name = prefix_ + "_vdos.out";
  fid_vacf_ = my_fopen(vacf_name.c_str(), "wx");
  fid_vdos_ = my_fopen(vdos_name.c_str(), "wx");
  std::fprintf(fid_vacf_, "# compute_interface_dos_vacf version 1\n# geometry_source %s_geometry.json\n", interface_geometry_->output_prefix().c_str());
  std::fprintf(fid_vacf_, "# classical-MD VACF per selected atom and lag origins; raw correlation and lag0-normalized correlation are both retained\n");
  std::fprintf(fid_vacf_, "# type_id -1 means all types; fixed, moving, and bath atoms excluded; bin range [bin_lo,bin_hi)\n");
  std::fprintf(fid_vacf_, "# sample_interval %d Nc %d block_samples %d selected_type %d bins [%d,%d)\n",
    sample_interval_, correlation_samples_, block_samples_, type_id_, bin_lo_, bin_hi_);
  std::fprintf(fid_vacf_, "# columns block block_start_ps block_end_ps samples origins bin_id type_id direction lag time_ps vacf_raw_A2_ps2 vacf_normalized\n");
  std::fprintf(fid_vdos_, "# compute_interface_dos_vdos version 2\n# geometry_source %s_geometry.json\n", interface_geometry_->output_prefix().c_str());
  std::fprintf(fid_vdos_, "# classical-MD one-sided spectrum S(omega)=dt*[C0+2*sum(lag>0)]; integral_0^Nyquist S dOmega/pi equals C0\n");
  std::fprintf(fid_vdos_, "# sample_interval %d Nc %d block_samples %d num_omega %d max_omega_rad_ps %.12g dt_ps %.12g nyquist_rad_ps %.12g band_limited %d selected_type %d bins [%d,%d)\n",
    sample_interval_, correlation_samples_, block_samples_, num_omega_, max_omega_rad_ps_,
    nominal_dt_ps, PI / nominal_dt_ps, max_omega_rad_ps_ < PI / nominal_dt_ps, type_id_, bin_lo_, bin_hi_);
  std::fprintf(fid_vdos_, "# frequency_grid_underresolved %d; exported_grid_trapezoid is numeric integration of the written rows and may differ from the analytic integral\n", frequency_grid_underresolved_);
  std::fprintf(fid_vdos_, "# columns block block_start_ps block_end_ps samples origins_lag0 bin_id type_id direction omega_rad_ps raw_C0_A2_ps2 analytic_integral_0_max_over_pi exported_grid_trapezoid_0_max_over_pi vdos_A2_ps\n");
  for (int block = 0; block < block_index_; ++block) {
    output_complete_block(static_cast<size_t>(block));
  }
  if (fid_vacf_) std::fflush(fid_vacf_);
  if (fid_vdos_) std::fflush(fid_vdos_);
  if (fid_vacf_) std::fclose(fid_vacf_);
  if (fid_vdos_) std::fclose(fid_vdos_);
  fid_vacf_ = nullptr;
  fid_vdos_ = nullptr;
  active_ = false;
}


struct BatchDOSPackedBin {
  const int* atoms;
  const double* velocity;
  float* ring_fp32;
  double* sum_c0;
  int begin, end, stride, k_cap, nc;
};

static size_t dos_bucket_capacity(int count) {
  static const int fixed[] = {32, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096};
  for (int b : fixed) if (count <= b) return static_cast<size_t>(b);
  size_t cap = 4096;
  while (cap < static_cast<size_t>(count)) cap += cap / 2;
  return cap;
}

static __global__ void batch_dos_snapshot(
  const BatchDOSPackedBin* bins, int H, int frame, double conversion, bool store_ring)
{
  const BatchDOSPackedBin b = bins[blockIdx.x];
  const int t = threadIdx.x;
  const int count = b.end - b.begin;
  double c0_x = 0.0, c0_y = 0.0, c0_z = 0.0;
  const size_t stride = static_cast<size_t>(b.stride);
  const size_t h_cap = static_cast<size_t>(H) * b.k_cap;
  const size_t f_off = static_cast<size_t>(frame) * b.k_cap;
  for (int local = t; local < count; local += blockDim.x) {
    const int atom = b.atoms[b.begin + local];
    const double vx = b.velocity[atom] * conversion;
    const double vy = b.velocity[stride + atom] * conversion;
    const double vz = b.velocity[2 * stride + atom] * conversion;
    c0_x += vx * vx;
    c0_y += vy * vy;
    c0_z += vz * vz;
    if (store_ring) {
      b.ring_fp32[f_off + local] = static_cast<float>(vx);
      b.ring_fp32[h_cap + f_off + local] = static_cast<float>(vy);
      b.ring_fp32[2 * h_cap + f_off + local] = static_cast<float>(vz);
    }
  }
#ifdef USE_HIP
  __shared__ double sh[3][128];
  sh[0][t] = c0_x; sh[1][t] = c0_y; sh[2][t] = c0_z;
  __syncthreads();
  for (int s = 64; s > 0; s /= 2) {
    if (t < s) for (int d = 0; d < 3; ++d) sh[d][t] += sh[d][t + s];
    __syncthreads();
  }
  if (!t) for (int d = 0; d < 3; ++d) b.sum_c0[static_cast<size_t>(d) * b.nc] += sh[d][0];
#else
  for (int offset = 16; offset > 0; offset /= 2) {
    c0_x += __shfl_down_sync(0xffffffffu, c0_x, offset);
    c0_y += __shfl_down_sync(0xffffffffu, c0_y, offset);
    c0_z += __shfl_down_sync(0xffffffffu, c0_z, offset);
  }
  __shared__ double sh[3][4];
  const int warp = t >> 5, lane = t & 31;
  if (!lane) { sh[0][warp] = c0_x; sh[1][warp] = c0_y; sh[2][warp] = c0_z; }
  __syncthreads();
  if (warp == 0) {
    double vx = lane < 4 ? sh[0][lane] : 0.0;
    double vy = lane < 4 ? sh[1][lane] : 0.0;
    double vz = lane < 4 ? sh[2][lane] : 0.0;
    for (int offset = 2; offset > 0; offset /= 2) {
      vx += __shfl_down_sync(0xffffffffu, vx, offset);
      vy += __shfl_down_sync(0xffffffffu, vy, offset);
      vz += __shfl_down_sync(0xffffffffu, vz, offset);
    }
    if (!lane) {
      b.sum_c0[0] += vx;
      b.sum_c0[b.nc] += vy;
      b.sum_c0[2 * static_cast<size_t>(b.nc)] += vz;
    }
  }
#endif
}

static __global__ void batch_dos_sum_diagonals(
  int nc, int rows, int endpoints, int batch_offset, const float* dots, double* const* sum_ptrs)
{
  const int lag = blockIdx.x * blockDim.x + threadIdx.x + 1;
  if (lag >= nc) return;
  const int c = blockIdx.y;
  const float* mat = dots + static_cast<size_t>(c) * rows * endpoints;
  double sum = 0.0;
  for (int j = 0; j < endpoints; ++j) {
    const int i = rows - endpoints + j - lag;
    if (i >= 0) sum += static_cast<double>(mat[static_cast<size_t>(j) * rows + i]);
  }
  sum_ptrs[batch_offset + c][lag] += sum;
}

static __global__ void batch_dos_merge(const BatchDOSBin* bins, int nc, int block_samples, double* merged) {
  const BatchDOSBin b = bins[blockIdx.x];
  const int d = threadIdx.x;
  if (d >= 3) return;
  const int count = b.end - b.begin;
  double* sum = b.sum + static_cast<size_t>(b.bin * 3 + d) * nc;
  const double c0 = count ? sum[0] / (static_cast<double>(block_samples) * count) : NAN;
  for (int lag = 0; lag < nc; ++lag) {
    double raw = NAN, normalized = NAN;
    const int status = interface_vacf_normalize_sample(sum[lag], c0, block_samples, lag, count, raw, normalized);
    if (status == INTERFACE_VACF_SAMPLE_INVALID) merged[b.error_offset + d] = 1.0;
    merged[b.merged_offset + static_cast<size_t>(d) * nc + lag] += raw;
    sum[lag] = 0.0;
  }
}

struct BatchInterfaceDOS::Impl {
#ifndef USE_HIP
  struct Bucket {
    int k_cap = 0;
    int bins = 0;
    int chunk_batch = 1;
    GPU_Vector<float> ring;
    GPU_Vector<float> dots;
    GPU_Vector<double*> sum_ptrs;
  };
  cudaStream_t stats_stream = nullptr;
  cublasHandle_t blas = nullptr;
  bool blas_ready = false;
#endif
  struct Schedule {
    int interval, nc, block, merge, pending = 0;
    int width = 0, ring_length = 0;
    bool use_gemm = false;
    size_t values = 0;
    std::vector<size_t> offsets;
    std::vector<double> host;
    GPU_Vector<double> merged;
    GPU_Vector<BatchDOSBin> nonempty_device;
    std::vector<BatchDOSBin> nonempty;
    std::vector<ComputeInterfaceDOS*> actions;
    std::vector<BatchDOSBin> bins;
    GPU_Vector<BatchDOSBin> device;
#ifndef USE_HIP
    std::vector<Bucket> buckets;
    GPU_Vector<BatchDOSPackedBin> packed_device;
    cudaEvent_t snapshot_done = nullptr;
    cudaEvent_t flush_done[2] = {nullptr, nullptr};
    cudaEvent_t block_done = nullptr;
    bool flush_recorded[2] = {false, false};
    bool block_recorded = false;
    int chunk_seq = 0;
#endif
  };
  std::vector<std::unique_ptr<Schedule>> schedules;
  ~Impl() {
#ifndef USE_HIP
    for (auto& s : schedules) {
      if (s->snapshot_done) cudaEventDestroy(s->snapshot_done);
      if (s->flush_done[0]) cudaEventDestroy(s->flush_done[0]);
      if (s->flush_done[1]) cudaEventDestroy(s->flush_done[1]);
      if (s->block_done) cudaEventDestroy(s->block_done);
    }
    if (blas_ready) cublasDestroy(blas);
#endif
  }
};
BatchInterfaceDOS::BatchInterfaceDOS() : impl_(new Impl) {}
BatchInterfaceDOS::~BatchInterfaceDOS() = default;
void BatchInterfaceDOS::finish() {
#ifndef USE_HIP
  if (impl_ && impl_->stats_stream) CHECK(cudaStreamSynchronize(impl_->stats_stream));
#endif
}
void BatchInterfaceDOS::initialize(const std::vector<ComputeInterfaceDOS*>& actions, void* stats_stream) {
  impl_.reset(new Impl);
#ifndef USE_HIP
  impl_->stats_stream = static_cast<cudaStream_t>(stats_stream);
#endif
  for (auto* a : actions) {
    if (!a || !a->active_ || !a->compact_writer_ || !a->batch_velocity_)
      PRINT_INPUT_ERROR("Batch DOS requires initialized compact batch actions.\n");
    Impl::Schedule* schedule = nullptr;
    for (auto& s : impl_->schedules)
      if (s->interval == a->sample_interval_ && s->nc == a->correlation_samples_ && s->block == a->block_samples_ && s->merge == a->compact_merge_) { schedule = s.get(); break; }
    if (!schedule) {
      std::unique_ptr<Impl::Schedule> s(new Impl::Schedule);
      s->interval = a->sample_interval_; s->nc = a->correlation_samples_; s->block = a->block_samples_; s->merge = a->compact_merge_;
      schedule = s.get(); impl_->schedules.push_back(std::move(s));
    }
    const int bins = a->bin_hi_ - a->bin_lo_;
    schedule->offsets.push_back(schedule->values);
    const size_t base = schedule->values;
    schedule->values += static_cast<size_t>(bins) * 3 * a->correlation_samples_;
    std::vector<int> offsets(bins + 1, 0);
    for (int b : a->selected_local_bins_) ++offsets[b + 1];
    for (int b = 0; b < bins; ++b) offsets[b + 1] += offsets[b];
    for (int b = 0; b < bins; ++b) {
      BatchDOSBin desc = {a->gpu_selected_atoms_.data(), a->batch_velocity_, a->gpu_velocity_ring_.data(),
        a->gpu_vacf_sum_.data(), offsets[b], offsets[b+1], int(a->selected_atoms_.size()), a->batch_velocity_stride_, b, base + static_cast<size_t>(b) * 3 * a->correlation_samples_, 0};
      schedule->bins.push_back(desc);
    }
    a->batch_grouped_ = true;
    schedule->actions.push_back(a);
  }
  for (auto& s : impl_->schedules) if (!s->bins.empty()) {
    for (size_t i = 0; i < s->bins.size(); ++i) {
      s->bins[i].error_offset = s->values + 3 * i;
      if (s->bins[i].end > s->bins[i].begin) s->nonempty.push_back(s->bins[i]);
    }
    s->device.resize(s->bins.size()); s->device.copy_from_host(s->bins.data());
    if (!s->nonempty.empty()) { s->nonempty_device.resize(s->nonempty.size()); s->nonempty_device.copy_from_host(s->nonempty.data()); }
    s->host.resize(s->values + 3 * s->bins.size());
    s->merged.resize(s->host.size(), 0.0);
#ifndef USE_HIP
    if (!s->nonempty.empty()) {
      s->use_gemm = true;
      s->width = s->nc >= 2 ? ((s->nc >= 64 && s->block >= 64) ? 64 : std::min(32, s->block)) : 0;
      s->ring_length = s->width > 0 ? ((s->nc + 3 * s->width - 2) / s->width) * s->width : 0;
      if (s->nc >= 2) {
        std::vector<size_t> caps;
        for (const auto& b : s->nonempty) {
          const size_t cap = dos_bucket_capacity(b.end - b.begin);
          if (std::find(caps.begin(), caps.end(), cap) == caps.end()) caps.push_back(cap);
        }
        std::sort(caps.begin(), caps.end());
        s->buckets.resize(caps.size());
        std::vector<std::vector<int>> bucket_members(caps.size());
        for (size_t i = 0; i < s->nonempty.size(); ++i) {
          const size_t cap = dos_bucket_capacity(s->nonempty[i].end - s->nonempty[i].begin);
          const size_t idx = std::lower_bound(caps.begin(), caps.end(), cap) - caps.begin();
          bucket_members[idx].push_back(static_cast<int>(i));
        }
        std::vector<BatchDOSPackedBin> packed(s->nonempty.size());
        for (size_t bi = 0; bi < caps.size(); ++bi) {
          auto& bucket = s->buckets[bi];
          bucket.k_cap = static_cast<int>(caps[bi]);
          bucket.bins = static_cast<int>(bucket_members[bi].size());
          const int batch_count = 3 * bucket.bins;
          const size_t ring_elems = static_cast<size_t>(batch_count) * s->ring_length * bucket.k_cap;
          bucket.ring.resize(ring_elems, 0.0f);
          std::vector<double*> ptrs(batch_count);
          for (int m = 0; m < bucket.bins; ++m) {
            const int idx = bucket_members[bi][m];
            const auto& b = s->nonempty[idx];
            double* sum_base = b.sum + static_cast<size_t>(b.bin * 3) * s->nc;
            for (int d = 0; d < 3; ++d) ptrs[3 * m + d] = sum_base + static_cast<size_t>(d) * s->nc;
            float* ring_base = bucket.ring.data() + static_cast<size_t>(3 * m) * s->ring_length * bucket.k_cap;
            packed[idx] = {b.atoms, b.velocity, ring_base, sum_base, b.begin, b.end, b.stride, bucket.k_cap, s->nc};
          }
          bucket.sum_ptrs.resize(ptrs.size());
          bucket.sum_ptrs.copy_from_host(ptrs.data());
          const size_t per_batch = static_cast<size_t>(s->ring_length) * s->width;
          const size_t max_elems = 16 * 1024 * 1024;
          bucket.chunk_batch = std::max(1, std::min(batch_count, static_cast<int>(max_elems / per_batch)));
          bucket.dots.resize(static_cast<size_t>(bucket.chunk_batch) * per_batch);
        }
        s->packed_device.resize(packed.size());
        s->packed_device.copy_from_host(packed.data());
        if (!impl_->blas_ready) {
          if (cublasCreate(&impl_->blas) != CUBLAS_STATUS_SUCCESS)
            PRINT_INPUT_ERROR("Cannot initialize batch interface DOS cuBLAS handle.");
#if CUDART_VERSION >= 11000
          if (cublasSetMathMode(impl_->blas, CUBLAS_PEDANTIC_MATH) != CUBLAS_STATUS_SUCCESS)
#else
          if (cublasSetMathMode(impl_->blas, CUBLAS_DEFAULT_MATH) != CUBLAS_STATUS_SUCCESS)
#endif
            PRINT_INPUT_ERROR("Cannot set batch interface DOS cuBLAS math mode.");
          if (impl_->stats_stream && cublasSetStream(impl_->blas, impl_->stats_stream) != CUBLAS_STATUS_SUCCESS)
            PRINT_INPUT_ERROR("Cannot bind batch interface DOS cuBLAS stream.");
          impl_->blas_ready = true;
        }
      } else {
        std::vector<BatchDOSPackedBin> packed(s->nonempty.size());
        for (size_t i = 0; i < s->nonempty.size(); ++i) {
          const auto& b = s->nonempty[i];
          double* sum_base = b.sum + static_cast<size_t>(b.bin * 3) * s->nc;
          packed[i] = {b.atoms, b.velocity, nullptr, sum_base, b.begin, b.end, b.stride, 0, s->nc};
        }
        s->packed_device.resize(packed.size());
        s->packed_device.copy_from_host(packed.data());
      }
      // Free unused FP64 velocity ring buffers now that FP32 packed rings are allocated.
      for (auto* a : s->actions) {
        GPU_Vector<double> empty;
        a->gpu_velocity_ring_.swap(empty);
      }
      CHECK(cudaEventCreateWithFlags(&s->snapshot_done, cudaEventDisableTiming));
      CHECK(cudaEventCreateWithFlags(&s->flush_done[0], cudaEventDisableTiming));
      CHECK(cudaEventCreateWithFlags(&s->flush_done[1], cudaEventDisableTiming));
      CHECK(cudaEventCreateWithFlags(&s->block_done, cudaEventDisableTiming));
    }
#endif
  }
}
void BatchInterfaceDOS::sample(int step, double global_time, double time_step) {
  for (auto& s : impl_->schedules) {
    const bool due = (step + 1) % s->interval == 0;
    if (step != 0 && !due) continue;
    const double now_ps = global_time * TIME_UNIT_CONVERSION / 1000.0;
    for (auto* a : s->actions) {
      if (!interface_time_step_matches(time_step, a->nominal_step_size_))
        PRINT_INPUT_ERROR("compute_interface_dos rejects adaptive or changing time steps.\n");
      if (step == 0) {
        if (!interface_sample_interval_ps(time_step, TIME_UNIT_CONVERSION, a->sample_interval_, a->sample_dt_ps_) ||
            a->max_omega_rad_ps_ > PI / a->sample_dt_ps_)
          PRINT_INPUT_ERROR("compute_interface_dos observed time step exceeds its sampling Nyquist limit.\n");
        a->frequency_grid_underresolved_ = !interface_shc_frequency_grid_resolved(a->sample_dt_ps_, a->max_omega_rad_ps_, a->num_omega_, a->correlation_samples_);
        a->have_sample_dt_ = true;
      } else if (!a->have_sample_dt_) PRINT_INPUT_ERROR("compute_interface_dos did not observe the first integration step.\n");
      if (!interface_time_ps_is_increasing(now_ps, a->last_step_time_ps_, a->have_step_time_))
        PRINT_INPUT_ERROR("compute_interface_dos requires finite increasing time.\n");
      a->last_step_time_ps_ = now_ps; a->have_step_time_ = true;
      if (due) {
        if (!a->samples_in_block_) a->block_start_ps_ = now_ps;
        a->block_end_ps_ = now_ps;
      }
    }
    if (!due) continue;
    const int n = s->actions.front()->samples_in_block_;
#ifndef USE_HIP
    if (s->use_gemm && !s->nonempty.empty()) {
      cudaStream_t st = impl_->stats_stream;
      if (st) {
        if (n == 0 && s->block_recorded) CHECK(cudaStreamWaitEvent(0, s->block_done, 0));
        if (s->width > 0 && n >= 2 * s->width && n % s->width == 0) {
          const int prev_slot = (s->chunk_seq) & 1;
          if (s->flush_recorded[prev_slot]) CHECK(cudaStreamWaitEvent(0, s->flush_done[prev_slot], 0));
        }
      }
      const int frame = s->width > 0 ? (n % s->ring_length) : 0;
      batch_dos_snapshot<<<s->nonempty.size(), 128>>>(
        s->packed_device.data(), s->ring_length, frame, 1000.0 / TIME_UNIT_CONVERSION, s->width > 0);
      GPU_CHECK_KERNEL
      const int end = n + 1;
      const bool do_flush = s->width > 0 && (end % s->width == 0 || end == s->block);
      if (do_flush) {
        if (st) {
          CHECK(cudaEventRecord(s->snapshot_done, 0));
          CHECK(cudaStreamWaitEvent(st, s->snapshot_done, 0));
        }
        const int endpoints = (end - 1) % s->width + 1;
        const int rows = std::min(end, s->nc - 1 + endpoints);
        const int first = (end - rows) % s->ring_length;
        const int current = (end - endpoints) % s->ring_length;
        const float one = 1.0f, zero = 0.0f;
        for (auto& bucket : s->buckets) {
          const int batch_count = 3 * bucket.bins;
          const long long stride_a = static_cast<long long>(s->ring_length) * bucket.k_cap;
          const long long stride_c = static_cast<long long>(rows) * endpoints;
          for (int off = 0; off < batch_count; off += bucket.chunk_batch) {
            const int cb = std::min(bucket.chunk_batch, batch_count - off);
            const float* base = bucket.ring.data() + static_cast<size_t>(off) * stride_a;
            const float* b_ptr = base + static_cast<size_t>(current) * bucket.k_cap;
            for (int row = 0; row < rows;) {
              const int start = row ? 0 : first;
              const int m = std::min(rows - row, s->ring_length - start);
              const float* a_ptr = base + static_cast<size_t>(start) * bucket.k_cap;
              if (cublasSgemmStridedBatched(
                    impl_->blas, CUBLAS_OP_T, CUBLAS_OP_N,
                    m, endpoints, bucket.k_cap, &one,
                    a_ptr, bucket.k_cap, stride_a,
                    b_ptr, bucket.k_cap, stride_a,
                    &zero, bucket.dots.data() + row, rows, stride_c, cb) != CUBLAS_STATUS_SUCCESS) {
                PRINT_INPUT_ERROR("Batch interface DOS correlation SGEMM failed.");
              }
              row += m;
            }
            batch_dos_sum_diagonals<<<dim3((s->nc - 1 + 127) / 128, cb), 128, 0, st>>>(
              s->nc, rows, endpoints, off, bucket.dots.data(), bucket.sum_ptrs.data());
            GPU_CHECK_KERNEL
          }
        }
        if (st) {
          const int slot = s->chunk_seq & 1;
          CHECK(cudaEventRecord(s->flush_done[slot], st));
          s->flush_recorded[slot] = true;
          ++s->chunk_seq;
        }
      }
    } else
#endif
    if (!s->nonempty.empty()) {
      batch_dos_sample<<<s->nonempty.size(), 128>>>(s->nonempty_device.data(), s->nc,
        interface_ring_slot(n, s->nc), interface_valid_lag_count(n, s->nc), 1000.0 / TIME_UNIT_CONVERSION);
      GPU_CHECK_KERNEL
    }
    for (auto* a : s->actions) ++a->samples_in_block_;
    if (s->actions.front()->samples_in_block_ == s->block) {
#ifndef USE_HIP
      cudaStream_t st = s->use_gemm ? impl_->stats_stream : nullptr;
      if (st && s->width == 0 && !s->nonempty.empty()) {
        CHECK(cudaEventRecord(s->snapshot_done, 0));
        CHECK(cudaStreamWaitEvent(st, s->snapshot_done, 0));
      }
#else
      cudaStream_t st = nullptr;
#endif
      if (!s->bins.empty()) {
        batch_dos_merge<<<s->bins.size(), 32, 0, st>>>(s->device.data(), s->nc, s->block, s->merged.data());
        GPU_CHECK_KERNEL
      }
#ifndef USE_HIP
      if (st && s->block_done) {
        CHECK(cudaEventRecord(s->block_done, st));
        s->block_recorded = true;
      }
#endif
      for (auto* a : s->actions) {
        if (!s->pending) a->compact_start_ = a->block_start_ps_;
        a->compact_end_ = a->block_end_ps_;
        ++a->block_index_; a->samples_in_block_ = 0;
      }
      ++s->pending;
      if (s->pending == s->merge || size_t(s->actions.front()->block_index_) == s->actions.front()->complete_block_capacity_) {
#ifndef USE_HIP
        if (st) CHECK(cudaStreamSynchronize(st));
#endif
        s->merged.copy_to_host(s->host.data());
        for (size_t i = s->values; i < s->host.size(); ++i)
          if (s->host[i] != 0.0) PRINT_INPUT_ERROR("compute_interface_dos rejected a non-finite block VACF.\n");
        for (size_t k = 0; k < s->actions.size(); ++k) {
          auto* a = s->actions[k];
          for (size_t i = 0; i < a->compact_sum_.size(); ++i) {
            a->compact_sum_[i] = s->host[s->offsets[k] + i];
            a->compact_total_[i] += a->compact_sum_[i];
          }
          a->compact_count_ = s->pending;
          a->compact_flush();
        }
#ifndef USE_HIP
        if (st) CHECK(cudaMemsetAsync(s->merged.data(), 0, s->merged.size() * sizeof(double), st));
        else
#endif
          s->merged.fill(0.0);
        s->pending = 0;
      }
    }
  }
}
