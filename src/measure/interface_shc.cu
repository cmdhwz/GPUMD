#include "interface_shc.cuh"
#include "compact_writer.cuh"
#include "interface_geometry.cuh"
#include "interface_sampling_time.cuh"
#include "interface_shc_stats.cuh"
#include "force/force.cuh"
#include "force/interface_nep.cuh"
#include "force/nep.cuh"
#include "force/interface_nep_charge.cuh"
#include "integrate/integrate.cuh"
#include "model/atom.cuh"
#include "model/box.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/read_file.cuh"
#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cmath>
#include <limits>
#include <fstream>

namespace
{
constexpr double EV_PER_PS_A2_TO_W_PER_M2 = 1.602176634e13;

size_t checked_product(const size_t a, const size_t b)
{
  if (a && b > std::numeric_limits<size_t>::max() / a) {
    PRINT_INPUT_ERROR("compute_interface_shc allocation overflows size_t.\n");
  }
  return a * b;
}

size_t checked_sum(const size_t a, const size_t b)
{
  if (b > std::numeric_limits<size_t>::max() - a) {
    PRINT_INPUT_ERROR("compute_interface_shc allocation overflows size_t.\n");
  }
  return a + b;
}

void write_plane_id_metadata(FILE* output, const InterfaceGeometry& geometry)
{
  std::fprintf(output, "# plane_id_source sampling_planes_A in geometry JSON; plane_id is its zero-based sorted-coordinate index\n");
  std::fprintf(output, "# sampling_planes_A");
  for (double coordinate : geometry.sampling_planes_A()) {
    std::fprintf(output, " %.17g", coordinate);
  }
  std::fprintf(output, "\n");
}

// Slots are sorted by plane, so matching warp endpoints imply one plane.
__device__ bool single_plane_warp(size_t slot, int selected_count, const int* slot_planes, bool charge_nep, int N)
{
#ifdef USE_HIP
  return false;
#else
  const size_t first = slot & ~static_cast<size_t>(31);
  return first + 31 < static_cast<size_t>(selected_count) &&
    (charge_nep ? first / N == (first + 31) / N : slot_planes[first] == slot_planes[first + 31]);
#endif
}

__device__ void reduce_plane_values(
  int plane, double first, double second, bool single_plane,
  double* first_output, double* second_output, int stride)
{
#ifndef USE_HIP
  if (single_plane) {
    for (int offset = 16; offset > 0; offset /= 2) {
      first += __shfl_down_sync(0xffffffffu, first, offset);
      if (second_output) second += __shfl_down_sync(0xffffffffu, second, offset);
    }
    if ((threadIdx.x & 31) != 0) return;
  }
#endif
  if (plane >= 0) {
    atomicAdd(first_output + static_cast<size_t>(plane) * stride, first);
    if (second_output) atomicAdd(second_output + static_cast<size_t>(plane) * stride, second);
  }
}

__global__ void gpu_store_interface_shc_sample(
  const int selected_count,
  const int plane_count,
  const int total_atoms,
  const int velocity_stride,
  const int ring_slot,
  const bool charge_nep,
  const int* selected_atoms,
  const int* slot_planes,
  const double* coefficients,
  const double* velocity,
  const double velocity_conversion,
  int* error_flag,
  int* first_error_step,
  const int step,
  double* coefficient_history,
  double* velocity_history,
  double* plane_flux_row)
{
  const size_t slot = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const bool single_plane = single_plane_warp(slot, selected_count, slot_planes, charge_nep, total_atoms);
  int plane = slot < static_cast<size_t>(selected_count) ? (charge_nep ? int(slot / total_atoms) : slot_planes[slot]) : -1;
  if (plane >= plane_count) plane = -1;
  double flux = 0.0;
  if (plane >= 0) {
    const int atom = charge_nep ? int(slot % total_atoms) : selected_atoms[slot];
    const int velocity_count = charge_nep ? total_atoms : selected_count;
    const size_t velocity_slot = charge_nep ? static_cast<size_t>(atom) : slot;
    for (int d = 0; d < 3; ++d) {
      const size_t history_index =
        (static_cast<size_t>(ring_slot) * 3 + d) * selected_count + slot;
      const double coefficient = coefficients[slot * 3 + d];
      const double speed = velocity[static_cast<size_t>(d) * velocity_stride + atom] * velocity_conversion;
      if (!isfinite(coefficient) || !isfinite(speed)) {
        nep_plane_flux_record_error(
          error_flag, first_error_step, NEP_PLANE_FLUX_ERROR_NONFINITE, step);
        flux = 0.0;
        break;
      }
      if (coefficient_history) coefficient_history[history_index] = coefficient;
      if (!charge_nep || plane == 0) {
        const size_t velocity_index = coefficient_history
          ? (static_cast<size_t>(ring_slot) * 3 + d) * velocity_count + velocity_slot
          : (static_cast<size_t>(ring_slot) * velocity_count + velocity_slot) * 3 + d;
        velocity_history[velocity_index] = speed;
      }
      flux += coefficient * speed;
    }
  }
  reduce_plane_values(plane, flux, 0.0, single_plane,
    plane_flux_row, nullptr, 1);
}

__global__ void gpu_clear_interface_shc_flux_row(const int plane_count, double* plane_flux_row)
{
  const int plane = blockIdx.x * blockDim.x + threadIdx.x;
  if (plane < plane_count) plane_flux_row[plane] = 0.0;
}

__global__ void gpu_compact_shc_merge(int planes, int nc, int block_samples, double conversion,
  const double* flux, const double* plus, const double* minus, const double* bath,
  double* merged, int* error, int step)
{
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= planes) return;
  const int width = 2 * nc - 1;
  double sum = 0.0;
  for (int i = 0; i < block_samples; ++i) {
    const double value = flux[static_cast<size_t>(i) * planes + p];
    if (!isfinite(value)) nep_plane_flux_record_error(error, error + 1, NEP_PLANE_FLUX_ERROR_NONFINITE, step);
    sum += value;
  }
  merged[static_cast<size_t>(p) * width] += sum / block_samples * conversion;
  for (int lag = 0; lag < nc; ++lag) {
    const size_t i = static_cast<size_t>(p) * nc + lag;
    if (!isfinite(plus[i]) || !isfinite(minus[i]))
      nep_plane_flux_record_error(error, error + 1, NEP_PLANE_FLUX_ERROR_NONFINITE, step);
    if (lag) {
      const double scale = conversion / (block_samples - lag);
      merged[static_cast<size_t>(p) * width + 2 * lag - 1] += plus[i] * scale;
      merged[static_cast<size_t>(p) * width + 2 * lag] += minus[i] * scale;
    }
  }
  if (p == 0) {
    merged[static_cast<size_t>(planes) * width] = bath[0];
    merged[static_cast<size_t>(planes) * width + 1] = bath[1];
  }
}

__global__ void gpu_reset_interface_shc_error(int* error_info)
{
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    nep_plane_flux_reset_error(error_info, error_info + 1);
  }
}

__global__ void gpu_accumulate_interface_shc_correlation(
  const int selected_count,
  const int plane_count,
  const int correlation_samples,
  const int ring_slot,
  const int valid_lags,
  const int total_atoms,
  const bool charge_nep,
  const int* selected_atoms,
  const int* slot_planes,
  const double* coefficient_history,
  const double* velocity_history,
  double* correlation_plus,
  double* correlation_minus)
{
  const size_t selected = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const bool single_plane = single_plane_warp(selected, selected_count, slot_planes, charge_nep, total_atoms);
  int plane = selected < static_cast<size_t>(selected_count) ? (charge_nep ? int(selected / total_atoms) : slot_planes[selected]) : -1;
  if (plane >= plane_count) plane = -1;
  const int velocity_count = charge_nep ? total_atoms : selected_count;
  const size_t velocity_slot = plane >= 0 && charge_nep ? selected % total_atoms : selected;
  const size_t current_base =
    static_cast<size_t>(ring_slot) * 3 * selected_count + selected;
  const size_t current_velocity_base =
    static_cast<size_t>(ring_slot) * 3 * velocity_count + velocity_slot;
  double current_coefficient[3] = {0.0, 0.0, 0.0};
  double current_velocity[3] = {0.0, 0.0, 0.0};
  if (plane >= 0) for (int d = 0; d < 3; ++d) {
    current_coefficient[d] = coefficient_history[current_base + static_cast<size_t>(d) * selected_count];
    current_velocity[d] = velocity_history[current_velocity_base + static_cast<size_t>(d) * velocity_count];
  }

  for (int lag = 1; lag <= valid_lags; ++lag) {
    int old_slot = ring_slot - lag;
    if (old_slot < 0) old_slot += correlation_samples;
    const size_t old_base = static_cast<size_t>(old_slot) * 3 * selected_count + selected;
    const size_t old_velocity_base = static_cast<size_t>(old_slot) * 3 * velocity_count + velocity_slot;
    double positive = 0.0;
    double negative = 0.0;
    if (plane >= 0) for (int d = 0; d < 3; ++d) {
      positive += coefficient_history[old_base + static_cast<size_t>(d) * selected_count] * current_velocity[d];
      negative += current_coefficient[d] * velocity_history[old_velocity_base + static_cast<size_t>(d) * velocity_count];
    }
    reduce_plane_values(plane, positive, negative, single_plane,
      correlation_plus + lag, correlation_minus + lag, correlation_samples);
  }
}
} // namespace

#include "interface_shc_tiles.cuh"

ComputeInterfaceSHC::ComputeInterfaceSHC(
  const std::vector<std::string>& tokens,
  const std::shared_ptr<InterfaceGeometry>& interface_geometry)
  : interface_geometry_(interface_geometry)
{
  action_name = "compute_interface_shc";
  size_t fields = tokens.size();
  if (fields >= 10 && tokens[fields-2] == "split_polarization") {
    if (tokens.back() != "0" && tokens.back() != "1") PRINT_INPUT_ERROR("Expected split_polarization 0|1.");
    split_ = tokens.back() == "1";
    fields -= 2;
  }
  com_guard_ = fields == 9 && tokens[7] == "com";
  if ((!com_guard_ && fields != 8) ||
      !is_valid_int(tokens[1], &sample_interval_) ||
      !is_valid_int(tokens[2], &correlation_samples_) ||
      !is_valid_int(tokens[3], &block_samples_) ||
      !is_valid_int(tokens[4], &num_omega_) ||
      !is_valid_real(tokens[5], &max_omega_rad_ps_) ||
      !is_valid_real(tokens[6], &max_displacement_A_) || tokens[fields-1].empty()) {
    PRINT_INPUT_ERROR(
      "compute_interface_shc syntax: <sample_interval> <Nc> <block_samples> <numomega> "
      "<max_omega_rad_ps> <max_reference_displacement_A> [com] <prefix>.\n");
  }
  if (sample_interval_ <= 0 || correlation_samples_ <= 0 ||
      static_cast<long long>(block_samples_) < 2LL * correlation_samples_ || num_omega_ < 2 ||
      !std::isfinite(max_omega_rad_ps_) || max_omega_rad_ps_ <= 0.0 ||
      !std::isfinite(max_displacement_A_) || max_displacement_A_ < 0.0) {
    PRINT_INPUT_ERROR("Invalid compute_interface_shc sampling or displacement parameter.\n");
  }
  prefix_ = tokens[fields-1];
}

void ComputeInterfaceSHC::set_batch_observer(
  const std::string& potential_file, const RunInput& input, int atom_count,
  const double* bath_energy_device)
{
  if (active_ || batch_observer_ || atom_count <= 0 || !bath_energy_device)
    PRINT_INPUT_ERROR("Invalid batch interface SHC observer configuration.\n");
  std::ifstream model(potential_file);
  std::string kind;
  model >> kind;
  if (kind == "nep4" || kind == "nep4_zbl") {
    lightweight_batch_ = compact_writer_ && batch_type_ && batch_position_;
    batch_nep_ = std::make_shared<InterfaceNEP>(potential_file.c_str(), atom_count, input, lightweight_batch_);
    nep_ = batch_nep_.get();
    nep_->N1 = 0;
    nep_->N2 = atom_count;
  } else if (kind == "nep4_charge1" || kind == "nep4_charge2" ||
             kind == "nep4_zbl_charge1" || kind == "nep4_zbl_charge2") {
    if (InterfaceNEP_Charge::requested_smoothing() || InterfaceNEP_Charge::requested_devices() > 1)
      PRINT_INPUT_ERROR("Batch qNEP interface SHC rejects smoothing and distributed observers.\n");
    batch_charge_nep_ = std::make_shared<InterfaceNEP_Charge>(potential_file.c_str(), atom_count, input);
    charge_nep_ = batch_charge_nep_.get();
    charge_nep_->N1 = 0;
    charge_nep_->N2 = atom_count;
  } else {
    PRINT_INPUT_ERROR("Batch interface SHC supports regular NEP4 and qNEP charge1/charge2 only.\n");
  }
  batch_bath_energy_ = bath_energy_device;
  batch_observer_ = true;
}

void ComputeInterfaceSHC::pre_run(
  const int number_of_steps,
  const double time_step,
  Integrate& integrate,
  std::vector<Group>&,
  Atom& atom,
  Box& box,
  Force& force)
{
  if (!interface_geometry_ || !interface_geometry_->initialized() ||
      interface_geometry_->sampling_planes_A().empty()) {
    PRINT_INPUT_ERROR("compute_interface_shc requires shared geometry with at least one sampling plane.\n");
  }
  const EnsembleType ensemble = integrate.get_type();
  if (ensemble != EnsembleType::NVE && ensemble != EnsembleType::HEAT_LAN &&
      ensemble != EnsembleType::HEAT_NHC && ensemble != EnsembleType::HEAT_BDP &&
      ensemble != EnsembleType::TTM && ensemble != EnsembleType::HEAT_TTM) {
    PRINT_INPUT_ERROR(
      "compute_interface_shc supports only NVE, heat_lan, heat_nhc, heat_bdp, ttm, and heat_ttm ensembles.\n");
  }
  if (integrate.get_move_group() >= 0) {
    PRINT_INPUT_ERROR("compute_interface_shc rejects move groups because they add external work.\n");
  }
  if (!batch_observer_ && force.get_number_of_potentials() != 1) {
    PRINT_INPUT_ERROR("compute_interface_shc requires exactly one potential.\n");
  }
  if (!batch_observer_) {
  nep_ = dynamic_cast<InterfaceNEP*>(force.get_interface_observer());
  if (!nep_) nep_ = dynamic_cast<InterfaceNEP*>(&force.get_potential(0));
  charge_nep_ = dynamic_cast<InterfaceNEP_Charge*>(force.get_interface_observer());
  if (!charge_nep_) charge_nep_ = dynamic_cast<InterfaceNEP_Charge*>(&force.get_potential(0));
  }
  if ((!nep_ || !nep_->supports_interface_plane_flux()) &&
      (!charge_nep_ || !charge_nep_->supports_interface_plane_flux())) {
#ifdef GPUMD_WPE_ENABLED
    PRINT_INPUT_ERROR("compute_interface_shc requires a regular NEP4 reconstruction without DFTD3.\n");
#else
    PRINT_INPUT_ERROR("compute_interface_shc supports only one regular NEP potential without DFTD3.\n");
#endif
  }
  if (!(nep_ ? nep_->uses_large_box_for_interface_flux(box) : charge_nep_->uses_large_box_for_interface_flux(box))) {
    PRINT_INPUT_ERROR("compute_interface_shc rejects the NEP small-box expansion path.\n");
  }
  if (nep_ && nep_->nep_model_type != 0) {
    PRINT_INPUT_ERROR("compute_interface_shc rejects temperature-dependent NEP models.\n");
  }
  const double cutoff = nep_ ? nep_->get_interface_plane_flux_cutoff() : charge_nep_->get_interface_plane_flux_cutoff();
  const std::vector<int>& pbc = interface_geometry_->pbc();
  const double lengths[3] = {box.cpu_h[0], box.cpu_h[4], box.cpu_h[8]};
  for (int d = 0; d < 3; ++d) {
    if (!nep_plane_flux_bounds_valid(cutoff, max_displacement_A_, lengths[d], pbc[d] != 0)) {
      PRINT_INPUT_ERROR("compute_interface_shc requires rc+2*max_displacement < L/2 in every periodic direction.\n");
    }
  }
  if (charge_nep_ && (!pbc[0] || !pbc[1] || !pbc[2] ||
      cutoff + 2.0 * max_displacement_A_ >= 0.4 * lengths[interface_geometry_->axis()])) {
    PRINT_INPUT_ERROR("qNEP interface SHC requires full periodicity and rc+2*max_displacement < 0.4*L along the transport axis.\n");
  }

  nominal_step_size_ = time_step;
  double nominal_sample_dt_ps = 0.0;
  if (!interface_sample_interval_ps(
        time_step, TIME_UNIT_CONVERSION, sample_interval_, nominal_sample_dt_ps) ||
      max_omega_rad_ps_ > PI / nominal_sample_dt_ps) {
    PRINT_INPUT_ERROR("compute_interface_shc max omega exceeds the nominal Nyquist limit.\n");
  }
  nominal_sample_dt_ps_ = nominal_sample_dt_ps;
  if (!interface_shc_frequency_grid_resolved(
        nominal_sample_dt_ps, max_omega_rad_ps_, num_omega_, correlation_samples_)) {
    PRINT_INPUT_ERROR("compute_interface_shc rejects an underresolved frequency grid.\n");
  }
  if (block_samples_ > number_of_steps / sample_interval_) {
    PRINT_INPUT_ERROR("compute_interface_shc block_samples exceeds available samples in this run.\n");
  }

  const int N = atom.number_of_atoms;
  if (lightweight_batch_ && (batch_velocity_stride_ < N || batch_offset_ < 0 ||
      batch_offset_ > batch_velocity_stride_ - N ||
      batch_type_->size() != static_cast<size_t>(batch_velocity_stride_) ||
      batch_position_->size() != 3 * static_cast<size_t>(batch_velocity_stride_)))
    PRINT_INPUT_ERROR("compute_interface_shc invalid batch position or type view.\n");
  if (batch_velocity_ && batch_velocity_stride_ < N) {
    PRINT_INPUT_ERROR("compute_interface_shc batch velocity stride is smaller than the lane atom count.\n");
  }
  if (batch_observer_ && N != (nep_ ? nep_->N2 : charge_nep_->N2))
    PRINT_INPUT_ERROR("Batch interface SHC atom count changed.\n");
  tiles_.reset();
  const std::vector<double>& sampling_planes = interface_geometry_->sampling_planes_A();
  if (sampling_planes.size() > static_cast<size_t>(std::numeric_limits<int>::max() - 127)) {
    PRINT_INPUT_ERROR("compute_interface_shc sampling-plane count exceeds supported indexing.\n");
  }
  const int planes = static_cast<int>(sampling_planes.size());
  if (charge_nep_ && static_cast<size_t>(N) * planes > static_cast<size_t>(std::numeric_limits<int>::max())) {
    PRINT_INPUT_ERROR("qNEP interface SHC atom-plane count exceeds supported indexing.\n");
  }
  const bool tiles_requested = std::getenv("GPUMD_SHC_TILE_ATOMS") || std::getenv("GPUMD_SHC_GPUS");
  if (split_ && (tiles_requested || planes > 65535))
    PRINT_INPUT_ERROR("Polarized SHC requires untiled histories and at most 65535 planes.");
#ifdef USE_HIP
  if (tiles_requested) PRINT_INPUT_ERROR("Tiled interface SHC requires CUDA.\n");
#else
  if (tiles_requested) {
    if (!charge_nep_) PRINT_INPUT_ERROR("Tiled interface SHC requires qNEP.\n");
    int tile = InterfaceSHCTiles::option("GPUMD_SHC_TILE_ATOMS");
    int devices = InterfaceSHCTiles::option("GPUMD_SHC_GPUS");
    if (!devices) devices = 1;
    int available = 0;
    CHECK(cudaGetDeviceCount(&available));
    if (N <= 0 || devices > available || devices > N || correlation_samples_ > INT_MAX - 64)
      PRINT_INPUT_ERROR("Invalid tiled interface SHC GPU count, atom count, or history length.\n");
    std::vector<int> auxiliary;
    for (int d = 1; d < devices; ++d) auxiliary.push_back(d);
    charge_nep_->configure_probe_devices(auxiliary, N);
    const int share = (N + static_cast<long long>(devices) - 1) / devices;
    tile = tile ? std::min(tile, share) : std::min(share, 32768);
    tiles_.reset(new InterfaceSHCTiles(N, planes, correlation_samples_, tile, devices));
  }
#endif
  const std::vector<double>& reference_interleaved = interface_geometry_->reference_positions();
  std::vector<double> reference_soa(checked_product(static_cast<size_t>(N), 3));
  for (int n = 0; n < N; ++n) {
    for (int d = 0; d < 3; ++d) reference_soa[static_cast<size_t>(d) * N + n] = reference_interleaved[3 * n + d];
  }
  if (charge_nep_) charge_nep_->configure_winding_plane_reuse(
    reference_soa.data() + static_cast<size_t>(interface_geometry_->axis()) * N,
    N, lengths[interface_geometry_->axis()], sampling_planes);
  plane_offsets_.reserve(static_cast<size_t>(planes) + 1);
  plane_offsets_.push_back(0);
  const double selection_cutoff = cutoff + 2.0 * max_displacement_A_;
  for (int p = 0; p < planes; ++p) {
    if (!charge_nep_) for (int n = 0; n < N; ++n) {
      const double x = reference_soa[static_cast<size_t>(interface_geometry_->axis()) * N + n];
      if (nep_plane_atom_selected(
            x, sampling_planes[p], lengths[interface_geometry_->axis()],
            pbc[interface_geometry_->axis()] != 0, selection_cutoff)) {
        selected_atoms_.push_back(n);
        slot_planes_.push_back(p);
      }
    }
    if (selected_atoms_.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
      PRINT_INPUT_ERROR("compute_interface_shc selected atom count exceeds supported int indexing.\n");
    }
    plane_offsets_.push_back(charge_nep_ ? static_cast<int>(static_cast<size_t>(p + 1) * N) : static_cast<int>(selected_atoms_.size()));
  }

  const size_t selected_count = charge_nep_ ? checked_product(static_cast<size_t>(N), planes) : selected_atoms_.size();
  if (!charge_nep_ && (!nep_plane_build_candidate_index(
        N, planes, selected_atoms_.data(), static_cast<int>(selected_count), plane_offsets_.data(),
        candidate_offsets_, candidate_planes_, &candidate_slots_) || candidate_planes_.size() != selected_count)) {
    PRINT_INPUT_ERROR("compute_interface_shc failed to build its sparse atom-plane candidate map.\n");
  }
  const size_t candidate_offset_count = checked_sum(static_cast<size_t>(N), 1);
  if (!charge_nep_ && candidate_offsets_.size() != candidate_offset_count) {
    PRINT_INPUT_ERROR("compute_interface_shc sparse candidate offsets have an invalid size.\n");
  }
  const size_t candidate_map_values = checked_sum(candidate_offsets_.size(), candidate_planes_.size());
  const size_t vector_values = checked_product(selected_count, 3);
  if (lightweight_batch_ && correlation_samples_ > std::numeric_limits<int>::max() - 3)
    PRINT_INPUT_ERROR("compute_interface_shc correlation ring is too large.\n");
  int history_length = correlation_samples_ + (lightweight_batch_ ? 3 : 0);
  size_t gemm_bytes = 0;
#ifndef USE_HIP
  gemm_.reset();
  if (!tiles_ && !batch_observer_ && selected_count && correlation_samples_ >= 16 &&
      correlation_samples_ <= INT_MAX - 128 && selected_count <= INT_MAX / 3) {
    constexpr int width = InterfaceSHCGemm::width;
    history_length = ((correlation_samples_ + 2 * width - 2) / width) * width;
    gemm_bytes = checked_product(size_t(history_length) * width, (split_ ? 2 : 1) * sizeof(double));
  }
#endif
  history_length_ = history_length;
  const size_t ring_values = tiles_ ? 0 : checked_product(vector_values, history_length);
  const size_t velocity_ring_values = checked_product(
    checked_product(charge_nep_ ? static_cast<size_t>(N) : selected_count, 3), tiles_ ? 1 : history_length);
  const size_t correlation_values = checked_product(static_cast<size_t>(planes), correlation_samples_);
  const size_t spectrum_values = checked_product(static_cast<size_t>(planes), num_omega_);
  sample_capacity_ = static_cast<size_t>(number_of_steps / sample_interval_);
  complete_block_capacity_ = static_cast<size_t>(interface_shc_complete_block_count(
    static_cast<std::uint64_t>(sample_capacity_), static_cast<std::uint64_t>(block_samples_)));
  compact_full_blocks_ = complete_block_capacity_;
  if (compact_writer_) { sample_capacity_ = block_samples_; complete_block_capacity_ = 1; }
  const size_t block_flux_values = checked_product(static_cast<size_t>(block_samples_), planes);
  const size_t cached_flux_values = checked_product(sample_capacity_, planes);
  const size_t cached_correlation_values = checked_product(
    checked_product(complete_block_capacity_, correlation_values), 2);
  const size_t cached_sample_metadata_bytes = checked_product(
    sample_capacity_, sizeof(int) + 3 * sizeof(double));
  const size_t cached_block_time_bytes = checked_product(
    complete_block_capacity_, 2 * sizeof(double));
  const size_t cached_cpu_bytes = checked_sum(
    checked_sum(checked_product(cached_flux_values, sizeof(double)),
      checked_product(cached_correlation_values, sizeof(double))),
    checked_sum(cached_sample_metadata_bytes, cached_block_time_bytes));
  const size_t fixed_stat_values = checked_sum(
    checked_product(spectrum_values, 2), checked_product(static_cast<size_t>(planes), 6));
  const size_t transform_workspace_values = checked_sum(
    checked_product(static_cast<size_t>(correlation_samples_), 2),
    static_cast<size_t>(num_omega_));
  const size_t all_cpu_buffer_bytes = checked_sum(
    checked_sum(cached_cpu_bytes, checked_product(fixed_stat_values, sizeof(double))),
    checked_product(transform_workspace_values, sizeof(double)));
  const size_t host_mapping_values = checked_sum(
    candidate_map_values,
    checked_sum(checked_product(selected_atoms_.size(), 2), plane_offsets_.size()));
  const size_t cpu_mapping_bytes = checked_product(host_mapping_values, sizeof(int));
  size_t total_cpu_bytes = checked_sum(all_cpu_buffer_bytes, cpu_mapping_bytes);
  if (batch_observer_ && !compact_writer_) total_cpu_bytes = checked_sum(total_cpu_bytes,
    checked_product(static_cast<size_t>(block_samples_), 2 * sizeof(double)));
  size_t gpu_buffer_bytes = checked_product(candidate_map_values, sizeof(int));
  gpu_buffer_bytes = checked_sum(gpu_buffer_bytes,
    checked_product(selected_atoms_.size(), 2 * sizeof(int)));
  gpu_buffer_bytes = checked_sum(gpu_buffer_bytes,
    checked_product(vector_values, sizeof(double)));
  gpu_buffer_bytes = checked_sum(gpu_buffer_bytes,
    checked_product(checked_sum(ring_values, velocity_ring_values), sizeof(double)));
  gpu_buffer_bytes = checked_sum(gpu_buffer_bytes,
    checked_product(checked_product(correlation_values, 2), sizeof(double)));
  gpu_buffer_bytes = checked_sum(gpu_buffer_bytes,
    checked_product(reference_soa.size(), sizeof(double)));
  gpu_buffer_bytes = checked_sum(gpu_buffer_bytes,
    checked_product(block_flux_values, sizeof(double)));
  gpu_buffer_bytes = checked_sum(gpu_buffer_bytes,
    checked_product(sampling_planes.size(), sizeof(double)));
  gpu_buffer_bytes = checked_sum(gpu_buffer_bytes,
    checked_product(plane_offsets_.size(), sizeof(int)));
  gpu_buffer_bytes = checked_sum(gpu_buffer_bytes, 2 * sizeof(int));
  if (split_) {
    const size_t bytes = checked_product(correlation_values, 4*sizeof(double));
    gpu_buffer_bytes = checked_sum(gpu_buffer_bytes, bytes);
    total_cpu_bytes = checked_sum(total_cpu_bytes, checked_product(compact_full_blocks_, bytes));
    pol_blocks_.reserve(checked_product(compact_full_blocks_, bytes/sizeof(double)));
  }
  if (batch_observer_ && !compact_writer_) gpu_buffer_bytes = checked_sum(gpu_buffer_bytes,
    checked_product(checked_product(static_cast<size_t>(block_samples_), 2), sizeof(double)));
  if (spectrum_values > static_cast<size_t>(std::numeric_limits<int>::max())) {
    PRINT_INPUT_ERROR("compute_interface_shc spectrum exceeds supported int indexing.\n");
  }
  if (ring_values > std::numeric_limits<size_t>::max() / sizeof(double) ||
      velocity_ring_values > std::numeric_limits<size_t>::max() / sizeof(double) ||
      correlation_values > std::numeric_limits<size_t>::max() / sizeof(double) ||
      spectrum_values > std::numeric_limits<size_t>::max() / sizeof(double) ||
      !interface_shc_gpu_fill_size_valid(vector_values) ||
      !interface_shc_gpu_fill_size_valid(correlation_values) ||
      !interface_shc_gpu_fill_size_valid(block_flux_values)) {
    PRINT_INPUT_ERROR("compute_interface_shc buffer size overflows or exceeds GPU fill index range.\n");
  }
  const size_t max_int_elements = cached_steps_.max_size();
  const size_t max_double_elements = cached_times_ps_.max_size();
  if (sample_capacity_ > max_int_elements ||
      sample_capacity_ > max_double_elements ||
      selected_count > max_int_elements ||
      candidate_offsets_.size() > max_int_elements ||
      candidate_planes_.size() > max_int_elements ||
      cached_flux_values > max_double_elements ||
      cached_correlation_values > max_double_elements ||
      complete_block_capacity_ > max_double_elements ||
      spectrum_values > max_double_elements ||
      static_cast<size_t>(planes) > max_double_elements) {
    PRINT_INPUT_ERROR("compute_interface_shc cache exceeds host vector capacity.\n");
  }
  allocated_bytes_ = checked_sum(gpu_buffer_bytes, gemm_bytes);
#ifndef USE_HIP
  if (gemm_bytes) gemm_ = std::make_shared<InterfaceSHCGemm>(history_length, split_, stats_stream_);
#endif
  printf("Interface SHC GPU buffers require %zu bytes; CPU mappings and buffered data require %zu bytes.\n",
    allocated_bytes_, total_cpu_bytes);

  gpu_reference_positions_.resize(reference_soa.size());
  gpu_reference_positions_.copy_from_host(reference_soa.data(), reference_soa.size());
  gpu_plane_positions_.resize(sampling_planes.size());
  gpu_plane_positions_.copy_from_host(sampling_planes.data(), sampling_planes.size());
  gpu_plane_offsets_.resize(plane_offsets_.size());
  gpu_plane_offsets_.copy_from_host(plane_offsets_.data(), plane_offsets_.size());
  if (!candidate_offsets_.empty()) {
    gpu_candidate_offsets_.resize(candidate_offsets_.size());
    gpu_candidate_offsets_.copy_from_host(candidate_offsets_.data(), candidate_offsets_.size());
  }
  if (!candidate_planes_.empty()) {
    gpu_candidate_planes_.resize(candidate_planes_.size());
    gpu_candidate_planes_.copy_from_host(candidate_planes_.data(), candidate_planes_.size());
  }
  if (!candidate_slots_.empty()) {
    gpu_candidate_slots_.resize(candidate_slots_.size());
    gpu_candidate_slots_.copy_from_host(candidate_slots_.data(), candidate_slots_.size());
  }
  if (!charge_nep_ && selected_count) {
    gpu_selected_atoms_.resize(selected_count);
    gpu_selected_atoms_.copy_from_host(selected_atoms_.data(), selected_count);
    gpu_slot_planes_.resize(selected_count);
    gpu_slot_planes_.copy_from_host(slot_planes_.data(), selected_count);
  }
  if (vector_values) gpu_coefficients_.resize(vector_values, 0.0);
  gpu_error_info_.resize(2, 0);
  if (ring_values) {
    gpu_coefficient_history_.resize(ring_values);
    CHECK(gpuMemset(gpu_coefficient_history_.data(), 0, checked_product(ring_values, sizeof(double))));
  }
  if (velocity_ring_values) {
    gpu_velocity_history_.resize(velocity_ring_values);
    CHECK(gpuMemset(gpu_velocity_history_.data(), 0, checked_product(velocity_ring_values, sizeof(double))));
  }
  gpu_correlation_plus_.resize(correlation_values, 0.0);
  if (split_) pol_.resize(checked_product(correlation_values, 4), 0.0);
  gpu_correlation_minus_.resize(correlation_values, 0.0);
  gpu_plane_flux_.resize(block_flux_values, 0.0);
  if (batch_observer_ && !compact_writer_) {
    const size_t count = checked_product(static_cast<size_t>(block_samples_), 2);
    gpu_batch_bath_.resize(count);
    batch_bath_host_.resize(count);
  }
  if (compact_writer_) {
    compact_file_ = compact_writer_->open(prefix_ + "_shc.bin");
    char header[512];
    int length = std::snprintf(header, sizeof(header), "NEMD1 SHC %d %d %d %.17g %d %.17g %.17g", planes, correlation_samples_, block_samples_, nominal_sample_dt_ps_, num_omega_, max_omega_rad_ps_, interface_geometry_->cross_section_A2());
    if (length < 0 || static_cast<size_t>(length) >= sizeof(header)) PRINT_INPUT_ERROR("compute_interface_shc compact header is too long.\n");
    std::string line(header, length);
    for (double x : sampling_planes) { length = std::snprintf(header, sizeof(header), " %.17g", x); if (length < 0 || static_cast<size_t>(length) >= sizeof(header)) PRINT_INPUT_ERROR("compute_interface_shc compact plane header is too long.\n"); line.append(header, length); }
    line += '\n';
    compact_writer_->write(compact_file_, std::vector<char>(line.begin(), line.end()));
    compact_sum_.assign(static_cast<size_t>(planes) * (2 * correlation_samples_ - 1), 0.0);
    compact_total_.assign(compact_sum_.size(), 0.0);
    if (batch_observer_ && !tiles_) {
      compact_gpu_host_.resize(compact_sum_.size() + 2);
      compact_gpu_sum_.resize(compact_gpu_host_.size(), 0.0);
    }
    compact_count_ = 0;
  }
  cached_steps_.resize(sample_capacity_);
  cached_times_ps_.resize(sample_capacity_);
  cached_bath_source_eV_.resize(sample_capacity_);
  cached_bath_sink_eV_.resize(sample_capacity_);
  cached_plane_flux_.resize(cached_flux_values);
  cached_correlations_.resize(cached_correlation_values);
  cached_block_start_ps_.resize(complete_block_capacity_);
  cached_block_end_ps_.resize(complete_block_capacity_);
  spectrum_mean_.resize(spectrum_values, 0.0);
  spectrum_m2_.resize(spectrum_values, 0.0);
  c0_mean_.resize(planes, 0.0);
  c0_m2_.resize(planes, 0.0);
  integral_mean_.resize(planes, 0.0);
  integral_m2_.resize(planes, 0.0);
  grid_integral_mean_.resize(planes, 0.0);
  grid_integral_m2_.resize(planes, 0.0);

  view_.enabled = 0;
  view_.atom_count = N;
  view_.plane_count = planes;
  view_.axis = interface_geometry_->axis();
  for (int d = 0; d < 3; ++d) {
    view_.pbc[d] = pbc[d];
    view_.box_lengths[d] = lengths[d];
  }
  view_.max_reference_displacement = max_displacement_A_;
  view_.reference_positions = gpu_reference_positions_.data();
  if (com_guard_) {
    std::vector<double> weights = atom.cpu_mass;
    double total = 0.0;
    for (double m : weights) total += m;
    if (weights.size() != static_cast<size_t>(N) || !(total > 0) || !std::isfinite(total))
      PRINT_INPUT_ERROR("Invalid masses for interface SHC COM guard.");
    for (double& m : weights) m /= total;
    gpu_weights_.resize(N);
    gpu_weights_.copy_from_host(weights.data());
    gpu_shift_.resize(3, 0.0);
    view_.reference_shift = gpu_shift_.data();
    printf("    Interface SHC %s: mass-weighted COM displacement guard.\n", prefix_.c_str());
  }
  view_.plane_positions = gpu_plane_positions_.data();
  view_.plane_offsets = gpu_plane_offsets_.data();
  view_.candidate_offsets = charge_nep_ ? nullptr : gpu_candidate_offsets_.data();
  view_.candidate_planes = charge_nep_ ? nullptr : gpu_candidate_planes_.data();
  view_.candidate_slots = charge_nep_ ? nullptr : gpu_candidate_slots_.data();
  view_.selected_atoms = charge_nep_ ? nullptr : gpu_selected_atoms_.data();
  view_.coefficients = vector_values ? gpu_coefficients_.data() : nullptr;
  view_.error_flag = gpu_error_info_.data();
  view_.first_error_step = gpu_error_info_.data() + 1;
  if (nep_) nep_->set_plane_flux_view(view_);
  else charge_nep_->set_plane_flux_view(view_, sampling_planes.front() == 0.0);
  single_fused_force_ = false;
  if (!batch_observer_ && nep_ && !charge_nep_ && force.get_number_of_potentials() == 1 &&
      dynamic_cast<NEP*>(&force.get_potential(0)) != nullptr) {
    const int axis = view_.axis;
    const bool periodic = view_.pbc[axis] != 0;
    const double length = view_.box_lengths[axis];
    std::vector<double> cuts;
    nep_plane_build_static_regions(sampling_planes, length, periodic, cuts);
    if (cuts.size() + 2 < 65535) {
      const auto& ref = interface_geometry_->reference_positions();
      std::vector<int> h_lane(N, -1);
      std::vector<std::uint16_t> h_region(N, 0);
      for (int i = 0; i < N; ++i) {
        double x = ref[3 * i + axis];
        if (periodic) {
          x -= std::floor(x / length) * length;
          if (x >= length) x = 0.0;
        }
        const size_t r = static_cast<size_t>(std::upper_bound(cuts.begin(), cuts.end(), x) - cuts.begin());
        h_region[i] = static_cast<std::uint16_t>(1 + r);
        if (candidate_offsets_[i] != candidate_offsets_[i + 1]) h_lane[i] = 0;
      }
      single_atom_lane_.resize(N);
      single_atom_lane_.copy_from_host(h_lane.data());
      single_atom_region_.resize(N);
      single_atom_region_.copy_from_host(h_region.data());
      NEPBatchPlaneFluxLane lane_desc{view_, 0, static_cast<int>(gpu_coefficients_.size())};
      single_pf_lane_.resize(1);
      single_pf_lane_.copy_from_host(&lane_desc);
      single_fused_force_ = true;
    }
  }
#ifndef USE_HIP
  if (gemm_ && stats_stream_) {
    if (!gemm_event_) {
      cudaEvent_t ev = nullptr;
      CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
      gemm_event_ = ev;
    }
    if (!gemm_done_event_) {
      cudaEvent_t ev = nullptr;
      CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
      gemm_done_event_ = ev;
    }
  }
#endif
  samples_in_block_ = 0;
  block_index_ = 0;
  spectrum_blocks_ = 0;
  cached_sample_count_ = 0;
  accumulation_start_ps_ = 0.0;
  accumulation_end_ps_ = 0.0;
  accumulation_samples_ = 0;
  have_accumulation_range_ = false;
  last_step_time_ps_ = 0.0;
  sample_dt_ps_ = 0.0;
  have_step_time_ = false;
  active_ = true;
}

// Only the displacement bound moves. Reference plane membership and MD velocities stay fixed.
static __global__ void shc_reference_shift(NEPPlaneFluxView view, const double* position,
                                          int stride, const double* weights, double* shift)
{
  const int d = blockIdx.x, tid = threadIdx.x;
  const double* ref = view.reference_positions + size_t(d) * view.atom_count;
  const double* x = position + size_t(d) * stride;
  // Unwrap displacements around one atom so a common translation across L/2 is continuous.
  const double origin = x[0] - ref[0];
  const double length = view.box_lengths[d];
  double sum = 0.0;
  for (int i = tid; i < view.atom_count; i += blockDim.x) {
    double delta = (x[i] - ref[i]) - origin;
    if (view.pbc[d]) delta -= nearbyint(delta / length) * length;
    sum += weights[i] * delta;
  }
  __shared__ double partial[256];
  partial[tid] = sum;
  __syncthreads();
  for (int offset = 128; offset; offset /= 2) {
    if (tid < offset) partial[tid] += partial[tid + offset];
    __syncthreads();
  }
  if (!tid) shift[d] = origin + partial[0];
}

void ComputeInterfaceSHC::update_reference_shift(const double* position, int stride)
{
  shc_reference_shift<<<3, 256>>>(view_, position, stride, gpu_weights_.data(), gpu_shift_.data());
  GPU_CHECK_KERNEL
}

void ComputeInterfaceSHC::pre_force(
  const int step,
  const double time_step,
  Integrate&,
  std::vector<Group>&,
  Atom& atom,
  Box&,
  Force& force)
{
  if (!active_) return;
  if (!interface_time_step_matches(time_step, nominal_step_size_)) {
    PRINT_INPUT_ERROR("compute_interface_shc rejects adaptive or changing time steps.\n");
  }
  if (step == 0) {
    if (!interface_sample_interval_ps(
          time_step, TIME_UNIT_CONVERSION, sample_interval_, sample_dt_ps_) ||
        max_omega_rad_ps_ > PI / sample_dt_ps_ ||
        !interface_shc_frequency_grid_resolved(
          sample_dt_ps_, max_omega_rad_ps_, num_omega_, correlation_samples_)) {
      PRINT_INPUT_ERROR("compute_interface_shc observed sampling interval or frequency grid is invalid.\n");
    }
  } else if (sample_dt_ps_ <= 0.0) {
    PRINT_INPUT_ERROR("compute_interface_shc did not observe the first integration step.\n");
  }
  view_.enabled = (step + 1) % sample_interval_ == 0;
  NEP* fused_main = (single_fused_force_ && force.get_number_of_potentials() == 1)
    ? dynamic_cast<NEP*>(&force.get_potential(0)) : nullptr;
  if (view_.enabled) {
    view_.sample_step = step + 1;
    if (com_guard_ && !lightweight_batch_)
      update_reference_shift(atom.position_per_atom.data(), view_.atom_count);
    const bool reset_err = batch_precomputed_step_ != step && samples_in_block_ == 0 &&
      (!(batch_observer_ && compact_writer_ && !tiles_) || compact_count_ == 0);
    if (fused_main) {
      NEPBatchPlaneFlux pf{};
      pf.enabled = 1;
      pf.step = step + 1;
      pf.reset_error = reset_err ? 1 : 0;
      pf.lane_count = 1;
      pf.max_work = std::max(view_.atom_count, static_cast<int>(gpu_coefficients_.size()));
      pf.lanes = single_pf_lane_.data();
      pf.atom_lane = single_atom_lane_.data();
      pf.atom_region = single_atom_region_.data();
      fused_main->arm_batch_plane_flux(pf);
    } else {
      if (reset_err) {
        gpu_reset_interface_shc_error<<<1, 1>>>(gpu_error_info_.data());
        GPU_CHECK_KERNEL
      }
      if (batch_precomputed_step_ != step && nep_ && !selected_atoms_.empty()) gpu_coefficients_.fill(0.0);
    }
    armed_ = true;
  } else {
    if (fused_main) fused_main->clear_batch_plane_flux();
    armed_ = false;
  }
  if (nep_) nep_->set_plane_flux_view(view_);
  else charge_nep_->set_plane_flux_view(view_, interface_geometry_->sampling_planes_A().front() == 0.0);
}

void ComputeInterfaceSHC::post_force(
  const int,
  const double,
  Integrate&,
  std::vector<Group>&,
  Atom& atom,
  Box& box,
  Force& force)
{
  if (!active_ || !armed_) return;
  if (single_fused_force_ && force.get_number_of_potentials() == 1) {
    NEP* fused_main = dynamic_cast<NEP*>(&force.get_potential(0));
    if (fused_main) {
      const bool done = fused_main->latest_batch_plane_flux_step() == view_.sample_step;
      fused_main->clear_batch_plane_flux();
      if (done) {
        view_.enabled = 0;
        nep_->set_plane_flux_view(view_);
        armed_ = false;
        return;
      }
      if (nep_ && !selected_atoms_.empty()) gpu_coefficients_.fill(0.0);
    }
  }
  if (batch_precomputed_step_ == view_.sample_step - 1) {
    batch_precomputed_step_ = -1;
    view_.enabled = 0;
    nep_->set_plane_flux_view(view_);
    armed_ = false;
    return;
  }
#ifndef GPUMD_WPE_ENABLED
  if (batch_observer_ || (nep_ && force.get_interface_observer() == nep_))
#endif
  {
    if (nep_) {
      NEP* main = (batch_observer_ || force.get_interface_observer() == nep_) &&
        force.get_number_of_potentials() == 1
        ? dynamic_cast<NEP*>(&force.get_potential(0)) : nullptr;
      const bool has_batch_cache = lightweight_batch_ && batch_type_ && batch_position_ &&
        batch_type_->size() == static_cast<size_t>(batch_velocity_stride_) &&
        batch_position_->size() == 3 * static_cast<size_t>(batch_velocity_stride_);
      const bool cached = main && (
        has_batch_cache
          ? nep_->compute_plane_flux_from_batch(*main, batch_velocity_stride_, batch_offset_,
              atom.number_of_atoms, box, batch_type_->data(), batch_position_->data())
          : (!lightweight_batch_ &&
             nep_->compute_plane_flux_from_batch(*main, atom.number_of_atoms, 0,
               atom.number_of_atoms, box, atom.type.data(), atom.position_per_atom.data())));
      if (!cached) {
        if (lightweight_batch_) {
          const int n = atom.number_of_atoms;
          if (atom.type.size() != static_cast<size_t>(n)) atom.type.resize(n);
          if (atom.position_per_atom.size() != 3 * static_cast<size_t>(n)) atom.position_per_atom.resize(3 * static_cast<size_t>(n));
          if (atom.potential_per_atom.size() != static_cast<size_t>(n)) atom.potential_per_atom.resize(n);
          if (atom.force_per_atom.size() != 3 * static_cast<size_t>(n)) atom.force_per_atom.resize(3 * static_cast<size_t>(n));
          if (atom.virial_per_atom.size() != 9 * static_cast<size_t>(n)) atom.virial_per_atom.resize(9 * static_cast<size_t>(n));
          CHECK(gpuMemcpy(atom.type.data(), batch_type_->data() + batch_offset_, n * sizeof(int), gpuMemcpyDeviceToDevice));
          for (int d = 0; d < 3; ++d) CHECK(gpuMemcpy(atom.position_per_atom.data() + d * n,
            batch_position_->data() + static_cast<size_t>(d) * batch_velocity_stride_ + batch_offset_, n * sizeof(double), gpuMemcpyDeviceToDevice));
        }
        nep_->compute_plane_flux_only(box, atom.type, atom.position_per_atom,
          atom.potential_per_atom, atom.force_per_atom, atom.virial_per_atom);
      }
    }
    else if (!charge_nep_->distributed() && !charge_nep_->smoothing())
      charge_nep_->compute_plane_flux_only(box, atom.type, atom.position_per_atom);
  }
  view_.enabled = 0;
  if (nep_) nep_->set_plane_flux_view(view_);
  else charge_nep_->set_plane_flux_view(view_, interface_geometry_->sampling_planes_A().front() == 0.0);
  armed_ = false;
}

void ComputeInterfaceSHC::end_of_step(
  const int,
  int step,
  const int,
  const int,
  const double global_time,
  const double,
  Integrate& integrate,
  Box&,
  std::vector<Group>&,
  GPU_Vector<double>&,
  Atom& atom,
  Force&)
{
  if (!active_) return;
  const double now_ps = global_time * TIME_UNIT_CONVERSION / 1000.0;
  if (!interface_time_ps_is_increasing(now_ps, last_step_time_ps_, have_step_time_)) {
    PRINT_INPUT_ERROR("compute_interface_shc requires finite increasing time.\n");
  }
  last_step_time_ps_ = now_ps;
  have_step_time_ = true;
  if ((step + 1) % sample_interval_ != 0) return;
  if (sample_dt_ps_ <= 0.0) PRINT_INPUT_ERROR("compute_interface_shc has no observed sample interval.\n");
  capture_sample(step + 1, now_ps, integrate, atom);
}

// One owner per (plane,lag). The two signed lags reuse the same ring history.
static __global__ void polarized_shc(int nc, int now, int ns, int nv, int axis, const int* offsets,
  const double* coeff, const double* vel, double* plus, double* minus, double* pol)
{
  const int lag = blockIdx.x, p = blockIdx.y, t = threadIdx.x;
  const int old = (now + nc - lag) % nc;
  double sums[6] = {};
  for (int i = offsets[p]+t; i < offsets[p+1]; i += blockDim.x) {
    const int j = ns == nv ? i : i-offsets[p];
    #pragma unroll
    for (int d = 0; d < 3; ++d) {
      const int c = d == axis ? 2 : 0;
      const double pos = coeff[(3ull*old+d)*ns+i]*vel[(3ull*now+d)*nv+j];
      const double neg = coeff[(3ull*now+d)*ns+i]*vel[(3ull*old+d)*nv+j];
      sums[c] += pos; sums[c+1] += neg;
      sums[4] += pos; sums[5] += neg;
    }
  }
  __shared__ double sh[6][128];
  for (int c = 0; c < 6; ++c) sh[c][t] = sums[c];
  __syncthreads();
  for (int s = 64; s; s /= 2) {
    if (t < s) for (int c = 0; c < 6; ++c) sh[c][t] += sh[c][t+s];
    __syncthreads();
  }
  size_t i = size_t(p)*nc + lag;
  if (t < 4) pol[4*i+t] += sh[t][0];
  if (t == 0 && lag) {
    plus[i] += sh[4][0];
    minus[i] += sh[5][0];
  }
}

void ComputeInterfaceSHC::capture_sample(
  const int step,
  const double time_ps,
  Integrate& integrate,
  Atom& atom)
{
  const int planes = view_.plane_count;
  const int selected_count = charge_nep_ ? view_.atom_count * view_.plane_count : static_cast<int>(selected_atoms_.size());
  const int ring_slot = tiles_ ? 0 : samples_in_block_ % (gemm_ ? history_length_ : correlation_samples_);
  const int valid_lags = std::min(samples_in_block_, correlation_samples_ - 1);
  std::uint64_t sample_cache_index = 0;
  if (!interface_shc_cache_sample_index(
        static_cast<std::uint64_t>(compact_writer_ ? 0 : block_index_),
        static_cast<std::uint64_t>(samples_in_block_),
        static_cast<std::uint64_t>(block_samples_),
        static_cast<std::uint64_t>(sample_capacity_), sample_cache_index) ||
      sample_cache_index != cached_sample_count_) {
    PRINT_INPUT_ERROR("compute_interface_shc sample cache cursor is inconsistent.\n");
  }
  const size_t block_flux_offset = static_cast<size_t>(samples_in_block_) * planes;
  if (batch_capture_step_ != step) {
  constexpr int clear_threads = 128;
  gpu_clear_interface_shc_flux_row<<<(planes + clear_threads - 1) / clear_threads, clear_threads>>>(
    planes, gpu_plane_flux_.data() + block_flux_offset);
  GPU_CHECK_KERNEL
  if (selected_count) {
#ifndef USE_HIP
    if (gemm_ && stats_stream_ && gemm_done_event_ && samples_in_block_ > 0 &&
        samples_in_block_ % InterfaceSHCGemm::width == 0) {
      CHECK(cudaStreamWaitEvent(0, static_cast<cudaEvent_t>(gemm_done_event_), 0));
    }
#endif
    const int threads = 128;
    const int blocks = (selected_count - 1) / threads + 1;
    gpu_store_interface_shc_sample<<<blocks, threads>>>(
      selected_count,
      planes,
      atom.number_of_atoms,
      batch_velocity_ ? batch_velocity_stride_ : atom.number_of_atoms,
      ring_slot,
      charge_nep_ != nullptr,
      view_.selected_atoms,
      charge_nep_ ? nullptr : gpu_slot_planes_.data(),
      gpu_coefficients_.data(),
      batch_velocity_ ? batch_velocity_ : atom.velocity_per_atom.data(),
      1000.0 / TIME_UNIT_CONVERSION,
      gpu_error_info_.data(),
      gpu_error_info_.data() + 1,
      step,
      tiles_ ? nullptr : gpu_coefficient_history_.data(),
      gpu_velocity_history_.data(),
      gpu_plane_flux_.data() + block_flux_offset);
    GPU_CHECK_KERNEL
#ifndef USE_HIP
    if (gemm_) {
      if (stats_stream_ && gemm_event_) {
        cudaStream_t st = static_cast<cudaStream_t>(stats_stream_);
        cudaEvent_t ev = static_cast<cudaEvent_t>(gemm_event_);
        CHECK(cudaEventRecord(ev, 0));
        CHECK(cudaStreamWaitEvent(st, ev, 0));
      }
      gemm_->sample(samples_in_block_ + 1, block_samples_, correlation_samples_,
        history_length_, atom.number_of_atoms, charge_nep_ != nullptr, plane_offsets_,
        gpu_coefficient_history_.data(), gpu_velocity_history_.data(),
        gpu_correlation_plus_.data(), gpu_correlation_minus_.data(),
        view_.axis, split_ ? pol_.data() : nullptr);
      if (stats_stream_ && gemm_done_event_ &&
          ((samples_in_block_ + 1) % InterfaceSHCGemm::width == 0 || samples_in_block_ + 1 == block_samples_)) {
        CHECK(cudaEventRecord(static_cast<cudaEvent_t>(gemm_done_event_), static_cast<cudaStream_t>(stats_stream_)));
      }
    }
#endif
    if (split_ && !gemm_) polarized_shc<<<dim3(valid_lags+1,planes),128>>>(correlation_samples_,ring_slot,
      selected_count, charge_nep_ ? atom.number_of_atoms : selected_count, view_.axis,
      gpu_plane_offsets_.data(), gpu_coefficient_history_.data(), gpu_velocity_history_.data(),
      gpu_correlation_plus_.data(), gpu_correlation_minus_.data(), pol_.data());
    else if (!tiles_ && !gemm_) gpu_accumulate_interface_shc_correlation<<<blocks, threads>>>(
      selected_count,
      planes,
      correlation_samples_,
      ring_slot,
      valid_lags,
      atom.number_of_atoms,
      charge_nep_ != nullptr,
      view_.selected_atoms,
      charge_nep_ ? nullptr : gpu_slot_planes_.data(),
      gpu_coefficient_history_.data(),
      gpu_velocity_history_.data(),
      gpu_correlation_plus_.data(),
      gpu_correlation_minus_.data());
    GPU_CHECK_KERNEL
#ifndef USE_HIP
    if (tiles_ && (compact_writer_ || static_cast<size_t>(block_index_) < complete_block_capacity_))
      tiles_->sample(samples_in_block_, block_samples_, gpu_coefficients_.data(), gpu_velocity_history_.data());
#endif
  }
  }
  batch_capture_step_ = -1;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  double bath_source = nan;
  double bath_sink = nan;
  const EnsembleType ensemble = integrate.get_type();
  if (batch_observer_ && !compact_writer_) {
    CHECK(gpuMemcpy(gpu_batch_bath_.data() + 2 * static_cast<size_t>(samples_in_block_),
      batch_bath_energy_, 2 * sizeof(double), gpuMemcpyDeviceToDevice));
  } else if (!batch_observer_ && (ensemble == EnsembleType::HEAT_LAN || ensemble == EnsembleType::HEAT_NHC ||
      ensemble == EnsembleType::HEAT_BDP || ensemble == EnsembleType::HEAT_TTM)) {
    const double* energy = integrate.get_energy_transferred();
    bath_source = energy[0];
    bath_sink = energy[1];
  }
  cached_steps_[sample_cache_index] = step;
  cached_times_ps_[sample_cache_index] = time_ps;
  cached_bath_source_eV_[sample_cache_index] = bath_source;
  cached_bath_sink_eV_[sample_cache_index] = bath_sink;
  ++cached_sample_count_;
  if (samples_in_block_ == 0) block_start_ps_ = time_ps;
  block_end_ps_ = time_ps;
  ++samples_in_block_;
  if (samples_in_block_ == block_samples_) {
#ifndef USE_HIP
    if (gemm_ && stats_stream_) CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stats_stream_)));
#endif
    if (split_) {
      const size_t offset = pol_blocks_.size();
      pol_blocks_.resize(offset + pol_.size());
      pol_.copy_to_host(pol_blocks_.data()+offset);
      pol_.fill(0.0);
    }
    if (batch_observer_ && compact_writer_ && !tiles_) {
      if (!compact_count_) compact_start_ = block_start_ps_;
      compact_end_ = block_end_ps_;
      const int planes = view_.plane_count;
      const double conversion = EV_PER_PS_A2_TO_W_PER_M2 / interface_geometry_->cross_section_A2();
#ifndef USE_HIP
      cudaStream_t st = static_cast<cudaStream_t>(stats_stream_);
      if (!st && batch_capture_step_ < 0) {}
#else
      gpuStream_t st = nullptr;
#endif
      gpu_compact_shc_merge<<<(planes + 127) / 128, 128, 0, st>>>(planes, correlation_samples_, block_samples_,
        conversion, gpu_plane_flux_.data(), gpu_correlation_plus_.data(), gpu_correlation_minus_.data(),
        batch_bath_energy_, compact_gpu_sum_.data(), gpu_error_info_.data(), step);
      GPU_CHECK_KERNEL
      ++compact_count_;
      if (compact_count_ == compact_merge_ || static_cast<size_t>(block_index_ + 1) == compact_full_blocks_) {
#ifndef USE_HIP
        if (st) CHECK(cudaStreamSynchronize(st));
#endif
        check_block_error();
        compact_gpu_sum_.copy_to_host(compact_gpu_host_.data());
        for (size_t i = 0; i < compact_sum_.size(); ++i) {
          compact_sum_[i] = compact_gpu_host_[i]; compact_total_[i] += compact_sum_[i];
        }
        compact_source_ = compact_gpu_host_[compact_sum_.size()];
        compact_sink_ = compact_gpu_host_[compact_sum_.size() + 1];
        compact_flush();
#ifndef USE_HIP
        if (st) CHECK(cudaMemsetAsync(compact_gpu_sum_.data(), 0, compact_gpu_sum_.size() * sizeof(double), st));
        else
#endif
          compact_gpu_sum_.fill(0.0);
      }
      cached_sample_count_ = 0;
    } else {
      flush_sample_block(true);
      if (compact_writer_) { compact_block(); cached_sample_count_ = 0; }
    }
    ++block_index_;
    samples_in_block_ = 0;
#ifndef USE_HIP
    if (batch_observer_ && compact_writer_ && !tiles_ && stats_stream_) {
      cudaStream_t st = static_cast<cudaStream_t>(stats_stream_);
      CHECK(cudaMemsetAsync(gpu_correlation_plus_.data(), 0, gpu_correlation_plus_.size() * sizeof(double), st));
      CHECK(cudaMemsetAsync(gpu_correlation_minus_.data(), 0, gpu_correlation_minus_.size() * sizeof(double), st));
    } else
#endif
    {
      gpu_correlation_plus_.fill(0.0);
      gpu_correlation_minus_.fill(0.0);
    }
  }
}

void ComputeInterfaceSHC::check_block_error()
{
  int error_info[2] = {0, -1};
  gpu_error_info_.copy_to_host(error_info, 2);
  if (!error_info[0]) return;
  std::fprintf(stderr, "compute_interface_shc: output %s, displacement frame %s, limit %.9g A.\n",
               prefix_.c_str(), com_guard_ ? "COM" : "lab", max_displacement_A_);
  std::fprintf(stderr, "compute_interface_shc: first sampled error occurred at step %d.\n", error_info[1]);
  if (error_info[0] & NEP_PLANE_FLUX_ERROR_DISPLACEMENT)
    std::fprintf(stderr, "compute_interface_shc: an atom exceeded max_reference_displacement_A.\n");
  if (error_info[0] & NEP_PLANE_FLUX_ERROR_MISSING_SLOT)
    std::fprintf(stderr, "compute_interface_shc: a crossing force bond was absent from its compact plane map.\n");
  if (error_info[0] & NEP_PLANE_FLUX_ERROR_NONFINITE)
    std::fprintf(stderr, "compute_interface_shc: a sampled coordinate, derivative, coefficient, or velocity was non-finite.\n");
  PRINT_INPUT_ERROR("compute_interface_shc failed closed at the end of its buffered sample block.\n");
}

void ComputeInterfaceSHC::flush_sample_block(const bool complete_block)
{
  if (samples_in_block_ <= 0) return;
  check_block_error();

  const int planes = view_.plane_count;
  if (batch_observer_ && compact_writer_ && complete_block) {
    double energy[2];
    CHECK(gpuMemcpy(energy, batch_bath_energy_, 2 * sizeof(double), gpuMemcpyDeviceToHost));
    cached_bath_source_eV_[samples_in_block_ - 1] = energy[0];
    cached_bath_sink_eV_[samples_in_block_ - 1] = energy[1];
  } else if (batch_observer_ && !compact_writer_) {
    gpu_batch_bath_.copy_to_host(batch_bath_host_.data(), 2 * static_cast<size_t>(samples_in_block_));
    const size_t first = cached_sample_count_ - static_cast<size_t>(samples_in_block_);
    for (int i = 0; i < samples_in_block_; ++i) {
      cached_bath_source_eV_[first + i] = batch_bath_host_[2 * i];
      cached_bath_sink_eV_[first + i] = batch_bath_host_[2 * i + 1];
    }
  }
  std::uint64_t flux_offset_u64 = 0;
  std::uint64_t flux_count_u64 = 0;
  if (!interface_shc_cache_flux_span(
        static_cast<std::uint64_t>(compact_writer_ ? 0 : block_index_),
        static_cast<std::uint64_t>(samples_in_block_),
        static_cast<std::uint64_t>(block_samples_),
        static_cast<std::uint64_t>(compact_writer_ ? samples_in_block_ : sample_capacity_),
        static_cast<std::uint64_t>(planes), flux_offset_u64, flux_count_u64)) {
    PRINT_INPUT_ERROR("compute_interface_shc flux cache range is inconsistent.\n");
  }
  const size_t flux_offset = static_cast<size_t>(flux_offset_u64);
  const size_t flux_count = static_cast<size_t>(flux_count_u64);
  gpu_plane_flux_.copy_to_host(cached_plane_flux_.data() + flux_offset, flux_count);
  for (int sample = 0; sample < samples_in_block_; ++sample) {
    for (int p = 0; p < planes; ++p) {
      const size_t cached_flux_index = flux_offset + static_cast<size_t>(sample) * planes + p;
      const double flux = cached_plane_flux_[cached_flux_index];
      if (!std::isfinite(flux)) {
        const size_t output_sample = flux_offset / planes + sample;
        std::fprintf(stderr,
          "compute_interface_shc: non-finite block flux result at step %d, plane %d; no first-force-error step is available.\n",
          cached_steps_[output_sample], p);
        PRINT_INPUT_ERROR("compute_interface_shc rejected a non-finite buffered plane-flux result.\n");
      }
    }
  }

  if (!complete_block) return;
  if (samples_in_block_ != block_samples_ || (!compact_writer_ && static_cast<size_t>(block_index_) >= complete_block_capacity_)) {
    PRINT_INPUT_ERROR("compute_interface_shc complete-block cache cursor is inconsistent.\n");
  }
  const size_t correlation_values = static_cast<size_t>(planes) * correlation_samples_;
  std::uint64_t correlation_offset_u64 = 0;
  if (!interface_shc_cache_correlation_offset(
        static_cast<std::uint64_t>(compact_writer_ ? 0 : block_index_),
        static_cast<std::uint64_t>(complete_block_capacity_),
        static_cast<std::uint64_t>(correlation_values),
        static_cast<std::uint64_t>(cached_correlations_.size()), correlation_offset_u64)) {
    PRINT_INPUT_ERROR("compute_interface_shc correlation cache range is inconsistent.\n");
  }
  const size_t correlation_offset = static_cast<size_t>(correlation_offset_u64);
#ifndef USE_HIP
  if (tiles_) tiles_->finish(cached_correlations_.data() + correlation_offset,
    cached_correlations_.data() + correlation_offset + correlation_values);
  else
#endif
  {
    gpu_correlation_plus_.copy_to_host(
      cached_correlations_.data() + correlation_offset, correlation_values);
    gpu_correlation_minus_.copy_to_host(
      cached_correlations_.data() + correlation_offset + correlation_values, correlation_values);
  }
  for (int p = 0; p < planes; ++p) {
    for (int lag = 0; lag < correlation_samples_; ++lag) {
      const size_t index = correlation_offset + static_cast<size_t>(p) * correlation_samples_ + lag;
      const size_t minus_index = correlation_offset + correlation_values +
                                 static_cast<size_t>(p) * correlation_samples_ + lag;
      if (!std::isfinite(cached_correlations_[index]) ||
          !std::isfinite(cached_correlations_[minus_index])) {
        std::fprintf(stderr,
          "compute_interface_shc: non-finite block correlation result at block %d, plane %d, lag %d; first contributing sample is not tracked for reductions.\n",
          block_index_, p, lag);
        PRINT_INPUT_ERROR("compute_interface_shc rejected a non-finite block-correlation result.\n");
      }
    }
  }
  cached_block_start_ps_[compact_writer_ ? 0 : block_index_] = block_start_ps_;
  cached_block_end_ps_[compact_writer_ ? 0 : block_index_] = block_end_ps_;
}

void ComputeInterfaceSHC::compact_block()
{
  const int planes = view_.plane_count;
  const size_t values = static_cast<size_t>(planes) * correlation_samples_;
  const size_t width = 2 * correlation_samples_ - 1;
  const double conversion = EV_PER_PS_A2_TO_W_PER_M2 / interface_geometry_->cross_section_A2();
  if (!compact_count_) compact_start_ = block_start_ps_;
  compact_end_ = block_end_ps_;
  compact_source_ = cached_bath_source_eV_[block_samples_ - 1];
  compact_sink_ = cached_bath_sink_eV_[block_samples_ - 1];
  for (int p = 0; p < planes; ++p) {
    const size_t base = static_cast<size_t>(p) * width;
    const double c0 = interface_shc_block_mean_flux(cached_plane_flux_.data(), block_samples_, static_cast<size_t>(planes), static_cast<size_t>(p)) * conversion;
    compact_sum_[base] += c0; compact_total_[base] += c0;
    for (int lag = 1; lag < correlation_samples_; ++lag) {
      const size_t i = static_cast<size_t>(p) * correlation_samples_ + lag;
      const double scale = conversion / (block_samples_ - lag);
      const double plus = cached_correlations_[i] * scale, minus = cached_correlations_[values + i] * scale;
      compact_sum_[base + 2 * lag - 1] += plus; compact_total_[base + 2 * lag - 1] += plus;
      compact_sum_[base + 2 * lag] += minus; compact_total_[base + 2 * lag] += minus;
    }
  }
  if (++compact_count_ == compact_merge_) compact_flush();
}

void ComputeInterfaceSHC::compact_flush()
{
  if (!compact_count_) return;
  std::vector<char> bytes;
  bytes.reserve((5 + compact_sum_.size()) * sizeof(double));
  const auto append = [&bytes](const auto& value) { const char* p = reinterpret_cast<const char*>(&value); bytes.insert(bytes.end(), p, p + sizeof(value)); };
  for (double x : {static_cast<double>(compact_count_), compact_start_, compact_end_, compact_source_, compact_sink_}) append(x);
  for (double x : compact_sum_) append(x / compact_count_);
  compact_writer_->write(compact_file_, std::move(bytes));
  std::fill(compact_sum_.begin(), compact_sum_.end(), 0.0);
  compact_count_ = 0;
}

void ComputeInterfaceSHC::output_cached_samples()
{
  const int planes = view_.plane_count;
  const double flux_conversion = EV_PER_PS_A2_TO_W_PER_M2 /
                                 interface_geometry_->cross_section_A2();
  for (size_t sample = 0; sample < cached_sample_count_; ++sample) {
    for (int p = 0; p < planes; ++p) {
      const double raw_flux = cached_plane_flux_[sample * planes + p];
      const double flux = raw_flux * flux_conversion;
      if (!std::isfinite(flux)) {
        std::fprintf(stderr, "compute_interface_shc: non-finite converted flux at step %d, plane %d.\n",
          cached_steps_[sample], p);
        PRINT_INPUT_ERROR("compute_interface_shc rejected a non-finite buffered flux.\n");
      }
      std::fprintf(
        fid_plane_flux_, "%d %.12g %d %.12g %.12g %.12g %.12g\n",
        cached_steps_[sample], cached_times_ps_[sample], p, raw_flux, flux,
        cached_bath_source_eV_[sample], cached_bath_sink_eV_[sample]);
    }
  }
}

void ComputeInterfaceSHC::output_complete_block(const size_t block_index)
{
  const int planes = view_.plane_count;
  const size_t values = static_cast<size_t>(planes) * correlation_samples_;
  const size_t cache_offset = block_index * 2 * values;
  const double* block_correlation_plus = cached_correlations_.data() + cache_offset;
  const double* block_correlation_minus = block_correlation_plus + values;
  std::uint64_t block_flux_offset = 0;
  std::uint64_t block_flux_count = 0;
  if (!interface_shc_cache_flux_span(
        block_index, block_samples_, block_samples_, sample_capacity_, planes,
        block_flux_offset, block_flux_count)) {
    PRINT_INPUT_ERROR("compute_interface_shc block flux span is outside its sample cache.\n");
  }
  if (block_flux_count != static_cast<std::uint64_t>(block_samples_) * planes) {
    PRINT_INPUT_ERROR("compute_interface_shc complete-block flux cache length is inconsistent.\n");
  }
  const double* block_flux =
    cached_plane_flux_.data() + static_cast<size_t>(block_flux_offset);
  const double area = interface_geometry_->cross_section_A2();
  const double flux_conversion = EV_PER_PS_A2_TO_W_PER_M2 / area;
  const int block_number = spectrum_blocks_ + 1;
  std::vector<double> correlation_plus(correlation_samples_);
  std::vector<double> correlation_minus(correlation_samples_, 0.0);
  std::vector<double> block_spectrum(static_cast<size_t>(num_omega_));
  const double block_start_ps = cached_block_start_ps_[block_index];
  const double block_end_ps = cached_block_end_ps_[block_index];
  for (int p = 0; p < planes; ++p) {
    const double mean_flux = interface_shc_block_mean_flux(
      block_flux, block_samples_, static_cast<size_t>(planes), static_cast<size_t>(p)) * flux_conversion;
    if (!std::isfinite(mean_flux)) {
      PRINT_INPUT_ERROR("compute_interface_shc produced a non-finite complete-block mean flux.\n");
    }
    for (int lag = 0; lag < correlation_samples_; ++lag) {
      const int origins = block_samples_ - lag;
      const size_t index = static_cast<size_t>(p) * correlation_samples_ + lag;
      correlation_plus[lag] = lag == 0 ? mean_flux : block_correlation_plus[index] / origins * flux_conversion;
      correlation_minus[lag] = lag == 0 ? 0.0 : block_correlation_minus[index] / origins * flux_conversion;
      if (!std::isfinite(correlation_plus[lag]) || !std::isfinite(correlation_minus[lag])) {
        PRINT_INPUT_ERROR("compute_interface_shc produced a non-finite block correlation.\n");
      }
      std::fprintf(
        fid_correlation_, split_ ? "%d %d %d %.12g %.17g %d\n" : "%d %d %d %.12g %.12g %d\n",
        static_cast<int>(block_index), p, lag, lag * sample_dt_ps_, correlation_plus[lag], origins);
      if (lag > 0) {
        std::fprintf(
          fid_correlation_, split_ ? "%d %d %d %.12g %.17g %d\n" : "%d %d %d %.12g %.12g %d\n",
          static_cast<int>(block_index), p, -lag, -lag * sample_dt_ps_, correlation_minus[lag], origins);
      }
    }
    const double plane_c0 = correlation_plus[0];
    const double plane_integral = interface_shc_frequency_integral(
      sample_dt_ps_, max_omega_rad_ps_, correlation_plus.data(), correlation_minus.data(), correlation_samples_);
    if (!std::isfinite(plane_integral)) {
      PRINT_INPUT_ERROR("compute_interface_shc produced a non-finite analytic spectrum integral.\n");
    }
    for (int omega_id = 0; omega_id < num_omega_; ++omega_id) {
      const double omega = max_omega_rad_ps_ * omega_id / (num_omega_ - 1);
      block_spectrum[omega_id] = interface_shc_spectrum_value(
        sample_dt_ps_, omega, correlation_plus.data(), correlation_minus.data(), correlation_samples_);
      if (!std::isfinite(block_spectrum[omega_id])) {
        PRINT_INPUT_ERROR("compute_interface_shc produced a non-finite spectrum row.\n");
      }
    }
    const double plane_grid_integral = interface_shc_trapezoid_integral(
      block_spectrum.data(), num_omega_, max_omega_rad_ps_);
    if (!std::isfinite(plane_grid_integral)) {
      PRINT_INPUT_ERROR("compute_interface_shc produced a non-finite exported-grid integral.\n");
    }
    for (int omega_id = 0; omega_id < num_omega_; ++omega_id) {
      const double omega = max_omega_rad_ps_ * omega_id / (num_omega_ - 1);
      std::fprintf(
        fid_shc_blocks_, "%d %.12g %.12g %d %d %.12g %.12g %.12g %.12g %.12g %.12g\n",
        static_cast<int>(block_index), block_start_ps, block_end_ps, block_samples_, p, omega,
        plane_c0, mean_flux, plane_integral, plane_grid_integral, block_spectrum[omega_id]);
    }
    const size_t plane_index = static_cast<size_t>(p);
    interface_shc_update_mean_m2(
      plane_c0, block_number, c0_mean_[plane_index], c0_m2_[plane_index]);
    interface_shc_update_mean_m2(
      plane_integral, block_number, integral_mean_[plane_index], integral_m2_[plane_index]);
    interface_shc_update_mean_m2(
      plane_grid_integral, block_number,
      grid_integral_mean_[plane_index], grid_integral_m2_[plane_index]);
    for (int omega_id = 0; omega_id < num_omega_; ++omega_id) {
      const double value = block_spectrum[omega_id];
      const size_t spectrum_id = static_cast<size_t>(p) * num_omega_ + omega_id;
      interface_shc_update_mean_m2(
        value, block_number, spectrum_mean_[spectrum_id], spectrum_m2_[spectrum_id]);
    }
  }
  if (!interface_shc_accumulate_range(
        block_start_ps, block_end_ps, static_cast<std::uint64_t>(block_samples_),
        have_accumulation_range_, accumulation_start_ps_, accumulation_end_ps_, accumulation_samples_)) {
    PRINT_INPUT_ERROR("compute_interface_shc failed to extend the cumulative block range.\n");
  }
  spectrum_blocks_ = block_number;
  for (int p = 0; p < planes; ++p) {
    for (int omega_id = 0; omega_id < num_omega_; ++omega_id) {
      const size_t spectrum_id = static_cast<size_t>(p) * num_omega_ + omega_id;
      const double omega = max_omega_rad_ps_ * omega_id / (num_omega_ - 1);
      std::fprintf(
        fid_shc_, "%d %.12g %.12g %d %.12g %.12g %llu %d %d %.12g %.12g %.12g %.12g %.12g %.12g %.12g %.12g %.12g\n",
        static_cast<int>(block_index), block_start_ps, block_end_ps, block_samples_,
        accumulation_start_ps_, accumulation_end_ps_,
        static_cast<unsigned long long>(accumulation_samples_), spectrum_blocks_, p, omega,
        c0_mean_[p], interface_shc_standard_error(spectrum_blocks_, c0_m2_[p]),
        integral_mean_[p], interface_shc_standard_error(spectrum_blocks_, integral_m2_[p]),
        grid_integral_mean_[p], interface_shc_standard_error(spectrum_blocks_, grid_integral_m2_[p]),
        spectrum_mean_[spectrum_id], interface_shc_standard_error(spectrum_blocks_, spectrum_m2_[spectrum_id]));
    }
  }
}

void ComputeInterfaceSHC::write_polarization()
{
  FILE* f = my_fopen((prefix_+"_pol.out").c_str(), "wx");
  fprintf(f, "# kind block plane lag_or_grid time_ps_or_omega_rad_ps tangential normal\n");
  const int nc = correlation_samples_;
  std::vector<double> a(nc), b(nc), c(nc), d(nc);
  const double scale = EV_PER_PS_A2_TO_W_PER_M2 / interface_geometry_->cross_section_A2();
  for (int k = 0; k < block_index_; ++k) for (int p = 0; p < view_.plane_count; ++p) {
    for (int j = 0; j < nc; ++j) {
      const double* x = pol_blocks_.data()+4*((size_t(k)*view_.plane_count+p)*nc+j);
      const double factor = scale/(block_samples_-j);
      a[j] = x[0]*factor; b[j] = j ? x[1]*factor : 0;
      c[j] = x[2]*factor; d[j] = j ? x[3]*factor : 0;
      fprintf(f,"K %d %d %d %.17g %.17g %.17g\n",k,p,j,j*sample_dt_ps_,a[j],c[j]);
      if (j) fprintf(f,"K %d %d %d %.17g %.17g %.17g\n",k,p,-j,-j*sample_dt_ps_,b[j],d[j]);
    }
    for (int j = 0; j < num_omega_; ++j) {
      const double w = max_omega_rad_ps_*j/(num_omega_-1);
      fprintf(f,"S %d %d %d %.17g %.17g %.17g\n",k,p,j,w,
        interface_shc_spectrum_value(sample_dt_ps_,w,a.data(),b.data(),nc),
        interface_shc_spectrum_value(sample_dt_ps_,w,c.data(),d.data(),nc));
    }
  }
  const bool failed = ferror(f);
  if (fclose(f) || failed) PRINT_INPUT_ERROR("Cannot write SHC polarization.");
}

void ComputeInterfaceSHC::post_run(
  Atom&,
  Box&,
  Integrate&,
  const int,
  const double,
  const double)
{
  if (samples_in_block_ > 0) flush_sample_block(false);
  if (split_) write_polarization();
#ifndef USE_HIP
  if (gemm_event_) { cudaEventDestroy(static_cast<cudaEvent_t>(gemm_event_)); gemm_event_ = nullptr; }
  if (gemm_done_event_) { cudaEventDestroy(static_cast<cudaEvent_t>(gemm_done_event_)); gemm_done_event_ = nullptr; }
#endif
  if (compact_writer_) {
    compact_flush();
    if (block_index_ > 0) {
      std::vector<char> bytes;
      bytes.reserve((5 + static_cast<size_t>(view_.plane_count) * num_omega_) * sizeof(double));
      const auto append = [&bytes](const auto& value) { const char* p = reinterpret_cast<const char*>(&value); bytes.insert(bytes.end(), p, p + sizeof(value)); };
      const double nan = std::numeric_limits<double>::quiet_NaN();
      for (double x : {0.0, nan, nan, nan, nan}) append(x);
      const size_t width = 2 * correlation_samples_ - 1;
      std::vector<double> plus(correlation_samples_), minus(correlation_samples_, 0.0);
      for (int p = 0; p < view_.plane_count; ++p) {
        const size_t base = static_cast<size_t>(p) * width;
        plus[0] = compact_total_[base] / block_index_;
        for (int lag = 1; lag < correlation_samples_; ++lag) { plus[lag] = compact_total_[base + 2 * lag - 1] / block_index_; minus[lag] = compact_total_[base + 2 * lag] / block_index_; }
        for (int w = 0; w < num_omega_; ++w) {
          const double omega = max_omega_rad_ps_ * w / (num_omega_ - 1);
          const double value = interface_shc_spectrum_value(sample_dt_ps_, omega, plus.data(), minus.data(), correlation_samples_);
          append(value);
        }
      }
      compact_writer_->write(compact_file_, std::move(bytes));
    }
    if (samples_in_block_ > 0) printf("compute_interface_shc dropped %d incomplete tail samples after %d complete blocks.\n", samples_in_block_, block_index_);
    if (nep_) nep_->clear_plane_flux_view();
    if (charge_nep_) charge_nep_->clear_plane_flux_view();
    tiles_.reset(); active_ = false;
    return;
  }
  const double nominal_sample_dt_ps = nominal_sample_dt_ps_;
  const std::string plane_flux_name = prefix_ + "_plane_flux.out";
  const std::string correlation_name = prefix_ + "_shc_correlation.out";
  const std::string shc_name = prefix_ + "_shc.out";
  const std::string shc_blocks_name = prefix_ + "_shc_blocks.out";
  fid_plane_flux_ = my_fopen(plane_flux_name.c_str(), "wx");
  fid_correlation_ = my_fopen(correlation_name.c_str(), "wx");
  fid_shc_ = my_fopen(shc_name.c_str(), "wx");
  fid_shc_blocks_ = my_fopen(shc_blocks_name.c_str(), "wx");
  const auto write_transport_metadata = [this](FILE* output) {
    if (batch_observer_)
      std::fprintf(output, "# coefficients: isolated GPUMD observer on native batch coordinates\n");
    if (charge_nep_) {
      std::fprintf(output, "# qNEP includes charge-response terms; periodic winding uses five equal reference sectors; lattice contribution only\n");
      if (charge_nep_->smoothing())
        std::fprintf(output, "# qNEP C4 switch 0.9rc-rc\n");
      if (charge_nep_->interface_uses_pppm())
        std::fprintf(output, "# qNEP solver PPPM spacing_A %.12g\n", charge_nep_->interface_pppm_spacing());
      else std::fprintf(output, "# qNEP solver Ewald\n");
#ifdef GPUMD_WPE_ENABLED
      if (!batch_observer_ && charge_nep_->distributed())
        std::fprintf(output, "# coefficients: GPUMD distributed qNEP main force; WPE is not used for force calculation\n");
      else if (!batch_observer_ && charge_nep_->smoothing())
        std::fprintf(output, "# coefficients: GPUMD single-GPU smoothed qNEP main force; WPE is not used for force calculation\n");
      else if (!batch_observer_)
        std::fprintf(output, "# GPUMD qNEP reconstruction on WPE coordinates; PPPM per-site energy conventions may differ\n");
#endif
    } else {
#ifdef GPUMD_WPE_ENABLED
      if (!batch_observer_)
        std::fprintf(output, "# coefficients: GPUMD NEP reconstruction on WPE coordinates; lattice contribution only\n");
#else
      std::fprintf(output, "# lattice contribution only\n");
#endif
    }
  };
  std::fprintf(fid_plane_flux_, "# compute_interface_shc_plane_flux version 1; Q=sum_j a_j dot v_j; sign follows the configured +axis crossing convention\n");
  write_transport_metadata(fid_plane_flux_);
  std::fprintf(fid_plane_flux_, "# geometry_source %s_geometry.json; area_A2 %.12g; bath counters are cumulative eV with system_to_bath sign\n",
    interface_geometry_->output_prefix().c_str(), interface_geometry_->cross_section_A2());
  write_plane_id_metadata(fid_plane_flux_, *interface_geometry_);
  std::fprintf(fid_plane_flux_, "# columns step time_ps plane_id Q_eV_ps J_W_m2 bath_source_eV bath_sink_eV\n");
  std::fprintf(fid_correlation_, "# compute_interface_shc_correlation version 1; C(+lag)=a(t) dot v(t+lag); C(-lag)=a(t+lag) dot v(t)\n");
  write_transport_metadata(fid_correlation_);
  std::fprintf(
    fid_correlation_,
    "# geometry_source %s_geometry.json; area_A2 %.12g; sample_interval %d; dt_ps %.12g; Nc %d; block_samples %d\n",
    interface_geometry_->output_prefix().c_str(), interface_geometry_->cross_section_A2(),
    sample_interval_, nominal_sample_dt_ps, correlation_samples_, block_samples_);
  write_plane_id_metadata(fid_correlation_, *interface_geometry_);
  std::fprintf(fid_correlation_, "# C0 is the complete-block mean of cached per-sample plane flux\n");
  std::fprintf(fid_correlation_, "# columns block plane_id lag time_ps correlation_W_m2 origins\n");
  std::fprintf(fid_shc_, "# compute_interface_shc_spectrum version 3; j(omega)=dt/pi*[C0+sum_lag>0(C+ + C-)cos(omega*lag*dt)]\n");
  write_transport_metadata(fid_shc_);
  std::fprintf(
    fid_shc_,
    "# geometry_source %s_geometry.json; area_A2 %.12g; sample_interval %d; dt_ps %.12g; Nc %d; numomega %d; window rectangular\n",
    interface_geometry_->output_prefix().c_str(), interface_geometry_->cross_section_A2(),
    sample_interval_, nominal_sample_dt_ps, correlation_samples_, num_omega_);
  std::fprintf(fid_shc_, "# max_omega_rad_ps %.12g nominal_nyquist_rad_ps %.12g band_limited %d frequency_grid_endpoints_included 1\n",
    max_omega_rad_ps_, PI / nominal_sample_dt_ps, max_omega_rad_ps_ < PI / nominal_sample_dt_ps);
  std::fprintf(fid_shc_, "# window rectangular; analytic full-Nyquist integral equals C0; both analytic and exported-grid trapezoid integrals are reported\n");
  write_plane_id_metadata(fid_shc_, *interface_geometry_);
  std::fprintf(fid_shc_, "# columns block block_start_ps block_end_ps block_samples accumulation_start_ps accumulation_end_ps accumulation_samples block_count plane_id omega_rad_ps C0_mean_W_m2 C0_SE_W_m2 analytic_integral_0_max_W_m2 analytic_integral_SE_W_m2 exported_grid_trapezoid_0_max_W_m2 exported_grid_trapezoid_SE_W_m2 jomega_mean_W_m2_per_rad_ps jomega_SE_W_m2_per_rad_ps\n");
  std::fprintf(fid_shc_blocks_, "# compute_interface_shc_block_spectrum version 1; statistics are per complete block only\n");
  write_transport_metadata(fid_shc_blocks_);
  std::fprintf(
    fid_shc_blocks_,
    "# geometry_source %s_geometry.json; area_A2 %.12g; sample_interval %d; dt_ps %.12g; Nc %d; numomega %d; maxomega_rad_ps %.12g; window rectangular\n",
    interface_geometry_->output_prefix().c_str(), interface_geometry_->cross_section_A2(),
    sample_interval_, nominal_sample_dt_ps, correlation_samples_, num_omega_, max_omega_rad_ps_);
  write_plane_id_metadata(fid_shc_blocks_, *interface_geometry_);
  std::fprintf(
    fid_shc_blocks_,
    "# columns block block_start_ps block_end_ps block_samples plane_id omega_rad_ps C0_W_m2 mean_flux_W_m2 analytic_integral_0_max_W_m2 exported_grid_trapezoid_0_max_W_m2 jomega_W_m2_per_rad_ps\n");
  output_cached_samples();
  for (size_t block = 0; block < static_cast<size_t>(block_index_); ++block) {
    output_complete_block(block);
  }
  std::fflush(fid_plane_flux_);
  std::fflush(fid_correlation_);
  std::fflush(fid_shc_);
  std::fflush(fid_shc_blocks_);
  if (samples_in_block_ > 0) {
    printf("compute_interface_shc dropped %d incomplete tail samples after %d complete blocks.\n",
      samples_in_block_, block_index_);
  }
  if (nep_) nep_->clear_plane_flux_view();
  if (charge_nep_) charge_nep_->clear_plane_flux_view();
  tiles_.reset();
  if (fid_plane_flux_) std::fclose(fid_plane_flux_);
  if (fid_correlation_) std::fclose(fid_correlation_);
  if (fid_shc_) std::fclose(fid_shc_);
  if (fid_shc_blocks_) std::fclose(fid_shc_blocks_);
  fid_plane_flux_ = nullptr;
  fid_correlation_ = nullptr;
  fid_shc_ = nullptr;
  fid_shc_blocks_ = nullptr;
  active_ = false;
}

struct SHCBatchHistoryLane {
  int selected, planes;
  const int* atoms;
  const int* slot_planes;
  const double* coefficients;
  const double* velocity;
  double* coefficient_history;
  double* velocity_history;
  double* flux;
  double* plus;
  double* minus;
  int* errors;
};

static __global__ void clear_grouped_shc_flux(const SHCBatchHistoryLane* lanes, int sample)
{
  const auto lane = lanes[blockIdx.y];
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p < lane.planes) lane.flux[static_cast<size_t>(sample) * lane.planes + p] = 0.0;
}

static __global__ void store_grouped_shc_history(const SHCBatchHistoryLane* lanes,
  int stride, int ring_length, int sample, int step, double velocity_conversion)
{
  const auto lane = lanes[blockIdx.y];
  const size_t slot = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const bool single = single_plane_warp(slot, lane.selected, lane.slot_planes, false, 0);
  const int plane = slot < static_cast<size_t>(lane.selected) ? lane.slot_planes[slot] : -1;
  double flux = 0.0;
  if (plane >= 0) {
    const int atom = lane.atoms[slot];
    for (int d = 0; d < 3; ++d) {
      const double coefficient = lane.coefficients[slot * 3 + d];
      const double velocity = lane.velocity[static_cast<size_t>(d) * stride + atom] * velocity_conversion;
      if (!isfinite(coefficient) || !isfinite(velocity)) {
        nep_plane_flux_record_error(lane.errors, lane.errors + 1, NEP_PLANE_FLUX_ERROR_NONFINITE, step);
        flux = 0.0;
        break;
      }
      const size_t index = (static_cast<size_t>(sample % ring_length) * 3 + d) * lane.selected + slot;
      lane.coefficient_history[index] = coefficient;
      lane.velocity_history[index] = velocity;
      flux += coefficient * velocity;
    }
  }
  reduce_plane_values(plane, flux, 0.0, single,
    lane.flux + static_cast<size_t>(sample) * lane.planes, nullptr, 1);
}

static __global__ void correlate_grouped_shc_tile(const SHCBatchHistoryLane* lanes,
  int nc, int ring_length, int sample, int tile_size)
{
  const auto lane = lanes[blockIdx.y];
  const size_t slot = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const bool single = single_plane_warp(slot, lane.selected, lane.slot_planes, false, 0);
  const int plane = slot < static_cast<size_t>(lane.selected) ? lane.slot_planes[slot] : -1;
  double current_coeff[4][3] = {}, current_velocity[4][3] = {};
  const int first = sample - tile_size + 1;
  const int first_slot = first % ring_length;
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    if (t >= tile_size || plane < 0) continue;
    int current_slot = first_slot + t;
    if (current_slot >= ring_length) current_slot -= ring_length;
    const size_t base = static_cast<size_t>(current_slot) * 3 * lane.selected + slot;
#pragma unroll
    for (int d = 0; d < 3; ++d) {
      const size_t index = base + static_cast<size_t>(d) * lane.selected;
      current_coeff[t][d] = lane.coefficient_history[index];
      current_velocity[t][d] = lane.velocity_history[index];
    }
  }
  // Sliding 3-slot register window holding [first - lag + 1, first - lag + 2, first - lag + 3].
  // At lag = 1 this equals current[0..2]; each lag iteration loads only 1 new slot (first - lag).
  double win_c[3][3], win_v[3][3];
#pragma unroll
  for (int k = 0; k < 3; ++k) {
#pragma unroll
    for (int d = 0; d < 3; ++d) {
      win_c[k][d] = current_coeff[k][d];
      win_v[k][d] = current_velocity[k][d];
    }
  }
  const int max_lag = min(nc - 1, sample);
  for (int lag = 1; lag <= max_lag; ++lag) {
    double c0[3] = {}, v0[3] = {};
    if (plane >= 0 && first >= lag) {
      int old0 = first_slot - lag;
      if (old0 < 0) old0 += ring_length;
      const size_t base = static_cast<size_t>(old0) * 3 * lane.selected + slot;
#pragma unroll
      for (int d = 0; d < 3; ++d) {
        const size_t index = base + static_cast<size_t>(d) * lane.selected;
        c0[d] = lane.coefficient_history[index];
        v0[d] = lane.velocity_history[index];
      }
    }
    double positive = 0.0, negative = 0.0;
    if (plane >= 0 && first >= lag) {
#pragma unroll
      for (int d = 0; d < 3; ++d) {
        positive += c0[d] * current_velocity[0][d];
        negative += current_coeff[0][d] * v0[d];
      }
    }
#pragma unroll
    for (int t = 1; t < 4; ++t) {
      if (plane >= 0 && t < tile_size && first + t >= lag) {
#pragma unroll
        for (int d = 0; d < 3; ++d) {
          positive += win_c[t - 1][d] * current_velocity[t][d];
          negative += current_coeff[t][d] * win_v[t - 1][d];
        }
      }
    }
#pragma unroll
    for (int d = 0; d < 3; ++d) {
      win_c[2][d] = win_c[1][d];
      win_c[1][d] = win_c[0][d];
      win_c[0][d] = c0[d];
      win_v[2][d] = win_v[1][d];
      win_v[1][d] = win_v[0][d];
      win_v[0][d] = v0[d];
    }
    reduce_plane_values(plane, positive, negative, single, lane.plus + lag, lane.minus + lag, nc);
  }
}

struct SHCPackedPlane {
  const int* atoms;
  const double* coefficients;
  const double* velocity;
  float* coeff_ring;
  float* vel_ring;
  double* flux;
  int* errors;
  int slot_begin;
  int count;
  int k_cap;
  int plane_id;
  int plane_count;
};

static size_t shc_bucket_capacity(int count3) {
  static const int fixed[] = {32, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144};
  for (int b : fixed) if (count3 <= b) return static_cast<size_t>(b);
  size_t cap = 6144;
  while (cap < static_cast<size_t>(count3)) cap += cap / 2;
  return cap;
}

static __global__ void store_grouped_shc_packed(
  const SHCPackedPlane* planes, int stride, int H, int frame,
  int sample, int step, double velocity_conversion, bool store_ring)
{
  const SHCPackedPlane p = planes[blockIdx.y];
  const int t = threadIdx.x;
  const size_t f_off = static_cast<size_t>(frame) * p.k_cap;
  double flux = 0.0;
  for (int local = blockIdx.x * blockDim.x + t; local < p.count; local += gridDim.x * blockDim.x) {
    const int slot = p.slot_begin + local;
    const int atom = p.atoms[slot];
    const double cx = p.coefficients[slot * 3 + 0];
    const double cy = p.coefficients[slot * 3 + 1];
    const double cz = p.coefficients[slot * 3 + 2];
    const double vx = p.velocity[atom] * velocity_conversion;
    const double vy = p.velocity[static_cast<size_t>(stride) + atom] * velocity_conversion;
    const double vz = p.velocity[2 * static_cast<size_t>(stride) + atom] * velocity_conversion;
    if (!isfinite(cx) || !isfinite(cy) || !isfinite(cz) ||
        !isfinite(vx) || !isfinite(vy) || !isfinite(vz)) {
      nep_plane_flux_record_error(p.errors, p.errors + 1, NEP_PLANE_FLUX_ERROR_NONFINITE, step);
    } else {
      flux += cx * vx + cy * vy + cz * vz;
      if (store_ring) {
        p.coeff_ring[f_off + local] = static_cast<float>(cx);
        p.coeff_ring[f_off + p.count + local] = static_cast<float>(cy);
        p.coeff_ring[f_off + 2 * p.count + local] = static_cast<float>(cz);
        p.vel_ring[f_off + local] = static_cast<float>(vx);
        p.vel_ring[f_off + p.count + local] = static_cast<float>(vy);
        p.vel_ring[f_off + 2 * p.count + local] = static_cast<float>(vz);
      }
    }
  }
#ifdef USE_HIP
  __shared__ double sh[128];
  sh[t] = flux;
  __syncthreads();
  for (int s = 64; s > 0; s /= 2) {
    if (t < s) sh[t] += sh[t + s];
    __syncthreads();
  }
  if (!t) atomicAdd(p.flux + static_cast<size_t>(sample) * p.plane_count + p.plane_id, sh[0]);
#else
  for (int offset = 16; offset > 0; offset /= 2) {
    flux += __shfl_down_sync(0xffffffffu, flux, offset);
  }
  __shared__ double sh[4];
  const int warp = t >> 5, lane = t & 31;
  if (!lane) sh[warp] = flux;
  __syncthreads();
  if (warp == 0) {
    double total = lane < 4 ? sh[lane] : 0.0;
    for (int offset = 2; offset > 0; offset /= 2) {
      total += __shfl_down_sync(0xffffffffu, total, offset);
    }
    if (!lane) atomicAdd(p.flux + static_cast<size_t>(sample) * p.plane_count + p.plane_id, total);
  }
#endif
}

static __global__ void sum_grouped_shc_diagonals(
  int nc, int rows, int endpoints, int batch_offset, const float* dots, double* const* out_ptrs)
{
  const int lag = blockIdx.x * blockDim.x + threadIdx.x + 1;
  if (lag >= nc) return;
  const int p = blockIdx.y;
  const float* mat = dots + static_cast<size_t>(p) * rows * endpoints;
  double sum = 0.0;
  for (int j = 0; j < endpoints; ++j) {
    const int i = rows - endpoints + j - lag;
    if (i >= 0) sum += static_cast<double>(mat[static_cast<size_t>(j) * rows + i]);
  }
  out_ptrs[batch_offset + p][lag] += sum;
}

struct BatchInterfaceSHC::Impl {
#ifndef USE_HIP
  struct Bucket {
    int k_cap = 0;
    int planes = 0;
    int chunk_planes = 1;
    GPU_Vector<float> coeff_ring;
    GPU_Vector<float> vel_ring;
    GPU_Vector<float> dots;
    GPU_Vector<double*> plus_ptrs;
    GPU_Vector<double*> minus_ptrs;
  };
  cudaStream_t stats_stream = nullptr;
  cublasHandle_t blas = nullptr;
  bool blas_ready = false;
#endif
  struct Schedule {
    int interval = 0, nc = 0, block = 0, merge = 0, stride = 0, max_work = 1;
    int width = 0, ring_length = 0, max_plane_atoms = 1;
    bool use_gemm = false;
    bool use_fused_force = false;
    std::vector<ComputeInterfaceSHC*> actions;
    GPU_Vector<InterfaceSHCBatchLane> lanes;
    GPU_Vector<NEPBatchPlaneFluxLane> pf_lanes;
    GPU_Vector<int> atom_lane;
    GPU_Vector<std::uint16_t> atom_region;
    GPU_Vector<Box> boxes;
    GPU_Vector<InterfaceSHCCandidate> candidates;
    GPU_Vector<SHCBatchHistoryLane> history_lanes;
    int max_selected = 1, max_planes = 1;
#ifndef USE_HIP
    std::vector<Bucket> buckets;
    GPU_Vector<SHCPackedPlane> packed_planes;
    int total_packed_planes = 0;
    cudaEvent_t snapshot_done = nullptr;
    cudaEvent_t flush_done[2] = {nullptr, nullptr};
    cudaEvent_t block_done = nullptr;
    bool flush_recorded[2] = {false, false};
    bool block_recorded = false;
    int chunk_seq = 0;
#endif
  };
  std::vector<std::unique_ptr<Schedule>> schedules;
  Schedule* armed_schedule = nullptr;
  int armed_step = -1;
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

BatchInterfaceSHC::BatchInterfaceSHC() : impl_(new Impl) {}
BatchInterfaceSHC::~BatchInterfaceSHC() = default;
void BatchInterfaceSHC::finish() {
#ifndef USE_HIP
  if (impl_ && impl_->stats_stream) CHECK(cudaStreamSynchronize(impl_->stats_stream));
#endif
}
void BatchInterfaceSHC::initialize(const std::vector<ComputeInterfaceSHC*>& actions, const std::vector<Box*>& boxes, void* stats_stream)
{
  if (actions.size() != boxes.size()) PRINT_INPUT_ERROR("Invalid batch SHC geometry list.\n");
  impl_.reset(new Impl);
#ifndef USE_HIP
  impl_->stats_stream = static_cast<cudaStream_t>(stats_stream);
#endif
  std::vector<std::vector<InterfaceSHCBatchLane>> lane_data;
  std::vector<std::vector<NEPBatchPlaneFluxLane>> pf_lane_data;
  std::vector<std::vector<Box>> box_data;
  std::vector<std::vector<InterfaceSHCCandidate>> candidate_data;
  std::vector<std::vector<SHCBatchHistoryLane>> history_data;
  for (size_t i = 0; i < actions.size(); ++i) {
    auto* a = actions[i];
    if (!a || !boxes[i] || !a->active_ || !a->lightweight_batch_ || !a->nep_ || !a->batch_type_ || !a->batch_position_) continue;
    size_t j = 0;
    for (; j < impl_->schedules.size(); ++j) {
      auto& s = *impl_->schedules[j];
      if (s.interval == a->sample_interval_ && s.nc == a->correlation_samples_ && s.block == a->block_samples_ &&
          s.merge == a->compact_merge_ && s.stride == a->batch_velocity_stride_ &&
          s.actions.front()->batch_type_ == a->batch_type_ && s.actions.front()->batch_position_ == a->batch_position_) break;
    }
    if (j == impl_->schedules.size()) {
      std::unique_ptr<Impl::Schedule> s(new Impl::Schedule);
      s->interval = a->sample_interval_; s->nc = a->correlation_samples_; s->block = a->block_samples_;
      s->merge = a->compact_merge_; s->stride = a->batch_velocity_stride_;
      impl_->schedules.push_back(std::move(s));
      lane_data.emplace_back(); pf_lane_data.emplace_back(); box_data.emplace_back(); candidate_data.emplace_back(); history_data.emplace_back();
    }
    auto& schedule = *impl_->schedules[j];
    const int lane = static_cast<int>(schedule.actions.size());
    schedule.actions.push_back(a);
    InterfaceSHCBatchLane desc{a->view_, a->batch_offset_, static_cast<int>(a->gpu_coefficients_.size())};
    NEPBatchPlaneFluxLane pf_desc{a->view_, a->batch_offset_, static_cast<int>(a->gpu_coefficients_.size())};
    lane_data[j].push_back(desc); pf_lane_data[j].push_back(pf_desc); box_data[j].push_back(*boxes[i]);
    const int selected = static_cast<int>(a->selected_atoms_.size());
    SHCBatchHistoryLane history{selected, a->view_.plane_count, a->gpu_selected_atoms_.data(),
      a->gpu_slot_planes_.data(), a->gpu_coefficients_.data(), a->batch_velocity_,
      a->gpu_coefficient_history_.data(), a->gpu_velocity_history_.data(), a->gpu_plane_flux_.data(),
      a->gpu_correlation_plus_.data(), a->gpu_correlation_minus_.data(), a->gpu_error_info_.data()};
    history_data[j].push_back(history);
    schedule.max_selected = std::max(schedule.max_selected, selected);
    schedule.max_planes = std::max(schedule.max_planes, a->view_.plane_count);
    schedule.max_work = std::max(schedule.max_work, std::max(desc.view.atom_count, desc.coefficient_values));
    for (int n = 0; n < desc.view.atom_count; ++n)
      if (a->candidate_offsets_[n] != a->candidate_offsets_[n + 1]) candidate_data[j].push_back({lane, n});
  }
  for (size_t j = 0; j < impl_->schedules.size(); ++j) {
    auto& s = *impl_->schedules[j];
    s.lanes.resize(lane_data[j].size()); s.lanes.copy_from_host(lane_data[j].data());
    s.pf_lanes.resize(pf_lane_data[j].size()); s.pf_lanes.copy_from_host(pf_lane_data[j].data());
    s.boxes.resize(box_data[j].size()); s.boxes.copy_from_host(box_data[j].data());
    if (s.actions.size() <= 65535) {
      s.history_lanes.resize(history_data[j].size()); s.history_lanes.copy_from_host(history_data[j].data());
    }
    if (!candidate_data[j].empty()) { s.candidates.resize(candidate_data[j].size()); s.candidates.copy_from_host(candidate_data[j].data()); }
    // Build static O(1) region table for fused NEP plane-flux capture.
    if (s.actions.size() <= 65535 && s.stride > 0) {
      std::vector<int> host_atom_lane(s.stride, -1);
      std::vector<std::uint16_t> host_atom_region(s.stride, 0);
      size_t region_base = 1;
      bool ok = true;
      for (size_t li = 0; li < s.actions.size() && ok; ++li) {
        auto* a = s.actions[li];
        const int axis = a->view_.axis;
        const bool periodic = a->view_.pbc[axis] != 0;
        const double length = a->view_.box_lengths[axis];
        const auto& planes = a->interface_geometry_->sampling_planes_A();
        std::vector<double> cuts;
        nep_plane_build_static_regions(planes, length, periodic, cuts);
        const size_t num_regions = cuts.size() + 1;
        if (region_base + num_regions >= 65535) { ok = false; break; }
        const auto& ref = a->interface_geometry_->reference_positions();
        const int n_atoms = a->view_.atom_count;
        for (int n = 0; n < n_atoms; ++n) {
          const int g = a->batch_offset_ + n;
          double x = ref[3 * n + axis];
          if (periodic) {
            x -= std::floor(x / length) * length;
            if (x >= length) x = 0.0;
          }
          const size_t r = static_cast<size_t>(std::upper_bound(cuts.begin(), cuts.end(), x) - cuts.begin());
          host_atom_region[g] = static_cast<std::uint16_t>(region_base + r);
          if (a->candidate_offsets_[n] != a->candidate_offsets_[n + 1]) {
            host_atom_lane[g] = static_cast<int>(li);
          }
        }
        region_base += num_regions;
      }
      if (ok) {
        s.atom_lane.resize(host_atom_lane.size());
        s.atom_lane.copy_from_host(host_atom_lane.data());
        s.atom_region.resize(host_atom_region.size());
        s.atom_region.copy_from_host(host_atom_region.data());
        s.use_fused_force = true;
      }
    }
#ifndef USE_HIP
    if (!s.actions.front()->split_ && s.actions.size() <= 65535) {
      struct PlaneRef { ComputeInterfaceSHC* action; int plane_id; int begin; int count; };
      std::vector<PlaneRef> all_planes;
      for (auto* a : s.actions) {
        for (int p = 0; p < a->view_.plane_count; ++p) {
          const int begin = a->plane_offsets_[p];
          const int count = a->plane_offsets_[p + 1] - begin;
          if (count > 0) all_planes.push_back({a, p, begin, count});
        }
      }
      s.use_gemm = true;
      s.width = s.nc >= 2 ? ((s.nc >= 64 && s.block >= 64) ? 64 : std::min(32, s.block)) : 0;
      s.ring_length = s.width > 0 ? ((s.nc + 3 * s.width - 2) / s.width) * s.width : 0;
      s.total_packed_planes = static_cast<int>(all_planes.size());
      if (!all_planes.empty()) {
        std::vector<SHCPackedPlane> packed(all_planes.size());
        if (s.nc >= 2) {
          std::vector<size_t> caps;
          for (const auto& pr : all_planes) {
            s.max_plane_atoms = std::max(s.max_plane_atoms, pr.count);
            const size_t cap = shc_bucket_capacity(3 * pr.count);
            if (std::find(caps.begin(), caps.end(), cap) == caps.end()) caps.push_back(cap);
          }
          std::sort(caps.begin(), caps.end());
          s.buckets.resize(caps.size());
          std::vector<std::vector<int>> members(caps.size());
          for (size_t i = 0; i < all_planes.size(); ++i) {
            const size_t cap = shc_bucket_capacity(3 * all_planes[i].count);
            const size_t bi = std::lower_bound(caps.begin(), caps.end(), cap) - caps.begin();
            members[bi].push_back(static_cast<int>(i));
          }
          for (size_t bi = 0; bi < caps.size(); ++bi) {
            auto& bucket = s.buckets[bi];
            bucket.k_cap = static_cast<int>(caps[bi]);
            bucket.planes = static_cast<int>(members[bi].size());
            const size_t ring_elems = static_cast<size_t>(bucket.planes) * s.ring_length * bucket.k_cap;
            bucket.coeff_ring.resize(ring_elems, 0.0f);
            bucket.vel_ring.resize(ring_elems, 0.0f);
            std::vector<double*> p_ptrs(bucket.planes), m_ptrs(bucket.planes);
            for (int m = 0; m < bucket.planes; ++m) {
              const int idx = members[bi][m];
              const auto& pr = all_planes[idx];
              auto* a = pr.action;
              p_ptrs[m] = a->gpu_correlation_plus_.data() + static_cast<size_t>(pr.plane_id) * s.nc;
              m_ptrs[m] = a->gpu_correlation_minus_.data() + static_cast<size_t>(pr.plane_id) * s.nc;
              float* c_base = bucket.coeff_ring.data() + static_cast<size_t>(m) * s.ring_length * bucket.k_cap;
              float* v_base = bucket.vel_ring.data() + static_cast<size_t>(m) * s.ring_length * bucket.k_cap;
              packed[idx] = {a->gpu_selected_atoms_.data(), a->gpu_coefficients_.data(), a->batch_velocity_,
                c_base, v_base, a->gpu_plane_flux_.data(), a->gpu_error_info_.data(),
                pr.begin, pr.count, bucket.k_cap, pr.plane_id, a->view_.plane_count};
            }
            bucket.plus_ptrs.resize(p_ptrs.size()); bucket.plus_ptrs.copy_from_host(p_ptrs.data());
            bucket.minus_ptrs.resize(m_ptrs.size()); bucket.minus_ptrs.copy_from_host(m_ptrs.data());
            const size_t per_plane = static_cast<size_t>(s.ring_length) * s.width;
            const size_t max_elems = 16 * 1024 * 1024;
            bucket.chunk_planes = std::max(1, std::min(bucket.planes, static_cast<int>(max_elems / per_plane)));
            bucket.dots.resize(static_cast<size_t>(bucket.chunk_planes) * per_plane);
          }
          if (!impl_->blas_ready) {
            if (cublasCreate(&impl_->blas) != CUBLAS_STATUS_SUCCESS)
              PRINT_INPUT_ERROR("Cannot initialize batch interface SHC cuBLAS handle.");
#if CUDART_VERSION >= 11000
            if (cublasSetMathMode(impl_->blas, CUBLAS_PEDANTIC_MATH) != CUBLAS_STATUS_SUCCESS)
#else
            if (cublasSetMathMode(impl_->blas, CUBLAS_DEFAULT_MATH) != CUBLAS_STATUS_SUCCESS)
#endif
              PRINT_INPUT_ERROR("Cannot set batch interface SHC cuBLAS math mode.");
            if (impl_->stats_stream && cublasSetStream(impl_->blas, impl_->stats_stream) != CUBLAS_STATUS_SUCCESS)
              PRINT_INPUT_ERROR("Cannot bind batch interface SHC cuBLAS stream.");
            impl_->blas_ready = true;
          }
        } else {
          for (size_t i = 0; i < all_planes.size(); ++i) {
            const auto& pr = all_planes[i];
            auto* a = pr.action;
            s.max_plane_atoms = std::max(s.max_plane_atoms, pr.count);
            packed[i] = {a->gpu_selected_atoms_.data(), a->gpu_coefficients_.data(), a->batch_velocity_,
              nullptr, nullptr, a->gpu_plane_flux_.data(), a->gpu_error_info_.data(),
              pr.begin, pr.count, 0, pr.plane_id, a->view_.plane_count};
          }
        }
        s.packed_planes.resize(packed.size());
        s.packed_planes.copy_from_host(packed.data());
      }
      // Free unused FP64 history buffers now that packed FP32 rings are allocated.
      for (auto* a : s.actions) {
        a->set_stats_stream(impl_->stats_stream);
        GPU_Vector<double> empty_c, empty_v;
        a->gpu_coefficient_history_.swap(empty_c);
        a->gpu_velocity_history_.swap(empty_v);
      }
      CHECK(cudaEventCreateWithFlags(&s.snapshot_done, cudaEventDisableTiming));
      CHECK(cudaEventCreateWithFlags(&s.flush_done[0], cudaEventDisableTiming));
      CHECK(cudaEventCreateWithFlags(&s.flush_done[1], cudaEventDisableTiming));
      CHECK(cudaEventCreateWithFlags(&s.block_done, cudaEventDisableTiming));
    }
#endif
    printf("Batched interface SHC: %zu observers, %zu candidate centers, interval %d (fused=%d, gemm=%d).\n",
      s.actions.size(), candidate_data[j].size(), s.interval, s.use_fused_force ? 1 : 0, s.use_gemm ? 1 : 0);
  }
}

void BatchInterfaceSHC::prepare_force(int step, Force& force)
{
  for (auto& s : impl_->schedules) {
    if ((step + 1) % s->interval) continue;
    for (auto* a : s->actions)
      if (a->com_guard_)
        a->update_reference_shift(a->batch_position_->data() + a->batch_offset_, s->stride);
  }
  impl_->armed_schedule = nullptr;
  impl_->armed_step = -1;
  if (impl_->schedules.empty() || force.get_number_of_potentials() != 1) return;
  auto* main = dynamic_cast<NEP*>(&force.get_potential(0));
  if (!main) return;
  main->clear_batch_plane_flux();
  for (auto& item : impl_->schedules) {
    auto& s = *item;
    if (!s.use_fused_force || (step + 1) % s.interval != 0) continue;
    auto* first = s.actions.front();
    const bool reset = first->samples_in_block_ == 0 && first->compact_count_ == 0;
    bool aligned = true;
    for (auto* a : s.actions) {
      if (!a->active_ || a->samples_in_block_ != first->samples_in_block_ || a->compact_count_ != first->compact_count_)
        aligned = false;
    }
    if (!aligned) continue;
    NEPBatchPlaneFlux pf{};
    pf.enabled = 1;
    pf.step = step + 1;
    pf.reset_error = reset ? 1 : 0;
    pf.lane_count = static_cast<int>(s.actions.size());
    pf.max_work = s.max_work;
    pf.lanes = s.pf_lanes.data();
    pf.atom_lane = s.atom_lane.data();
    pf.atom_region = s.atom_region.data();
    main->arm_batch_plane_flux(pf);
    impl_->armed_schedule = &s;
    impl_->armed_step = step + 1;
    break;
  }
}

void BatchInterfaceSHC::sample(int step, Force& force)
{
  if (impl_->schedules.empty() || force.get_number_of_potentials() != 1) return;
  auto* main = dynamic_cast<NEP*>(&force.get_potential(0));
  if (!main || !main->latest_native_batch_large_box()) return;
  const int fused_step = main->latest_batch_plane_flux_step();
  for (auto& item : impl_->schedules) {
    auto& s = *item;
    if ((step + 1) % s.interval != 0) continue;
    if (impl_->armed_schedule == &s && fused_step == step + 1) {
      for (auto* a : s.actions) a->batch_precomputed_step_ = step;
      continue;
    }
    auto* first = s.actions.front();
    const bool reset = first->samples_in_block_ == 0 && first->compact_count_ == 0;
    bool aligned = true;
    for (auto* a : s.actions) {
      if (!a->active_ || a->samples_in_block_ != first->samples_in_block_ || a->compact_count_ != first->compact_count_) aligned = false;
    }
    if (!aligned) continue;
    if (first->nep_->compute_plane_flux_group(*main, s.stride, step + 1, reset, s.lanes, s.boxes,
          s.candidates, s.max_work, *first->batch_type_, *first->batch_position_))
      for (auto* a : s.actions) a->batch_precomputed_step_ = step;
  }
}

void BatchInterfaceSHC::capture(int step)
{
  for (auto& item : impl_->schedules) {
    auto& s = *item;
    if ((step + 1) % s.interval != 0 || s.history_lanes.size() == 0 || s.actions.front()->split_) continue;
    const int sample = s.actions.front()->samples_in_block_;
    for (auto* a : s.actions) if (!a->active_ || a->samples_in_block_ != sample)
      PRINT_INPUT_ERROR("Batch SHC histories are not aligned.\n");
    constexpr int threads = 128;
    const dim3 clear_grid((s.max_planes - 1) / threads + 1, s.actions.size());
#ifndef USE_HIP
    if (s.use_gemm) {
      cudaStream_t st = impl_->stats_stream;
      if (st) {
        if (sample == 0 && s.block_recorded) CHECK(cudaStreamWaitEvent(0, s.block_done, 0));
        if (s.width > 0 && sample >= 2 * s.width && sample % s.width == 0) {
          const int prev_slot = s.chunk_seq & 1;
          if (s.flush_recorded[prev_slot]) CHECK(cudaStreamWaitEvent(0, s.flush_done[prev_slot], 0));
        }
      }
      clear_grouped_shc_flux<<<clear_grid, threads>>>(s.history_lanes.data(), sample);
      GPU_CHECK_KERNEL
      if (s.total_packed_planes > 0) {
        const int frame = s.width > 0 ? (sample % s.ring_length) : 0;
        const dim3 snap_grid((s.max_plane_atoms - 1) / threads + 1, s.total_packed_planes);
        store_grouped_shc_packed<<<snap_grid, threads>>>(
          s.packed_planes.data(), s.stride, s.ring_length, frame, sample, step + 1,
          1000.0 / TIME_UNIT_CONVERSION, s.width > 0);
        GPU_CHECK_KERNEL
      }
      const int end = sample + 1;
      const bool do_flush = s.width > 0 && (end % s.width == 0 || end == s.block);
      if (st && (do_flush || end == s.block)) {
        CHECK(cudaEventRecord(s.snapshot_done, 0));
        CHECK(cudaStreamWaitEvent(st, s.snapshot_done, 0));
      }
      if (do_flush && s.total_packed_planes > 0) {
        const int endpoints = (end - 1) % s.width + 1;
        const int rows = std::min(end, s.nc - 1 + endpoints);
        const int first = (end - rows) % s.ring_length;
        const int current = (end - endpoints) % s.ring_length;
        const float one = 1.0f, zero = 0.0f;
        for (auto& bucket : s.buckets) {
          const long long stride_a = static_cast<long long>(s.ring_length) * bucket.k_cap;
          const long long stride_c = static_cast<long long>(rows) * endpoints;
          for (int off = 0; off < bucket.planes; off += bucket.chunk_planes) {
            const int cp = std::min(bucket.chunk_planes, bucket.planes - off);
            const float* c_base = bucket.coeff_ring.data() + static_cast<size_t>(off) * stride_a;
            const float* v_base = bucket.vel_ring.data() + static_cast<size_t>(off) * stride_a;
            for (int reverse = 0; reverse < 2; ++reverse) {
              const float* old_base = reverse ? v_base : c_base;
              const float* now_ptr = (reverse ? c_base : v_base) + static_cast<size_t>(current) * bucket.k_cap;
              for (int row = 0; row < rows;) {
                const int start = row ? 0 : first;
                const int m = std::min(rows - row, s.ring_length - start);
                const float* a_ptr = old_base + static_cast<size_t>(start) * bucket.k_cap;
                if (cublasSgemmStridedBatched(
                      impl_->blas, CUBLAS_OP_T, CUBLAS_OP_N,
                      m, endpoints, bucket.k_cap, &one,
                      a_ptr, bucket.k_cap, stride_a,
                      now_ptr, bucket.k_cap, stride_a,
                      &zero, bucket.dots.data() + row, rows, stride_c, cp) != CUBLAS_STATUS_SUCCESS) {
                  PRINT_INPUT_ERROR("Batch interface SHC correlation SGEMM failed.");
                }
                row += m;
              }
              sum_grouped_shc_diagonals<<<dim3((s.nc - 1 + 127) / 128, cp), 128, 0, st>>>(
                s.nc, rows, endpoints, off, bucket.dots.data(),
                (reverse ? bucket.minus_ptrs.data() : bucket.plus_ptrs.data()));
              GPU_CHECK_KERNEL
            }
          }
        }
        if (st) {
          const int slot = s.chunk_seq & 1;
          CHECK(cudaEventRecord(s.flush_done[slot], st));
          s.flush_recorded[slot] = true;
          ++s.chunk_seq;
        }
      }
      if (st && end == s.block && s.block_done) {
        CHECK(cudaEventRecord(s.block_done, st));
        s.block_recorded = true;
      }
      for (auto* a : s.actions) a->batch_capture_step_ = step + 1;
      continue;
    }
#endif
    clear_grouped_shc_flux<<<clear_grid, threads>>>(s.history_lanes.data(), sample);
    GPU_CHECK_KERNEL
    const dim3 work_grid((s.max_selected - 1) / threads + 1, s.actions.size());
    store_grouped_shc_history<<<work_grid, threads>>>(s.history_lanes.data(), s.stride, s.nc + 3, sample, step + 1,
      1000.0 / TIME_UNIT_CONVERSION);
    GPU_CHECK_KERNEL
    if ((sample + 1) % 4 == 0 || sample + 1 == s.block) {
      const int tile_size = sample % 4 + 1;
      correlate_grouped_shc_tile<<<work_grid, threads>>>(s.history_lanes.data(), s.nc, s.nc + 3, sample, tile_size);
      GPU_CHECK_KERNEL
    }
    for (auto* a : s.actions) a->batch_capture_step_ = step + 1;
  }
}
