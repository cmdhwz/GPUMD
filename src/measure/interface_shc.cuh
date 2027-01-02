#pragma once

#include "action.cuh"
#include "force/nep_plane_flux_view.cuh"
#include <cstdint>
#include "utilities/gpu_vector.cuh"
#include <cstddef>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

class InterfaceGeometry;
class CompactWriter;
class InterfaceNEP;
class InterfaceNEP_Charge;
class InterfaceSHCTiles;
class InterfaceSHCGemm;
class BatchInterfaceSHC;
class RunInput;

class ComputeInterfaceSHC : public Action
{
public:
  ComputeInterfaceSHC(
    const std::vector<std::string>& tokens,
    const std::shared_ptr<InterfaceGeometry>& interface_geometry);

  void set_batch_velocity(const double* first, int stride, int offset) { batch_velocity_ = first; batch_velocity_stride_ = stride; batch_offset_ = offset; }
  void set_batch_inputs(const GPU_Vector<int>* type, const GPU_Vector<double>* position) { batch_type_ = type; batch_position_ = position; }
  bool uses_batch_cache_inputs() const { return lightweight_batch_; }
  void set_compact(CompactWriter* writer, int merge) { compact_writer_ = writer; compact_merge_ = merge; }
  void set_stats_stream(void* stream) { stats_stream_ = stream; }
  void set_batch_observer(const std::string& potential_file, const RunInput& input, int atom_count, const double* bath_energy_device);

  std::vector<std::string> interface_output_paths() const override
  {
    auto paths = compact_writer_ ? std::vector<std::string>{prefix_ + "_shc.bin"} :
      std::vector<std::string>{prefix_ + "_plane_flux.out", prefix_ + "_shc_correlation.out", prefix_ + "_shc.out", prefix_ + "_shc_blocks.out"};
    if (split_) paths.push_back(prefix_ + "_pol.out");
    return paths;
  }

  void pre_run(
    const int number_of_steps,
    const double time_step,
    Integrate& integrate,
    std::vector<Group>& group,
    Atom& atom,
    Box& box,
    Force& force) override;
  void pre_force(
    const int step,
    const double time_step,
    Integrate& integrate,
    std::vector<Group>& group,
    Atom& atom,
    Box& box,
    Force& force) override;
  void post_force(
    const int step,
    const double time_step,
    Integrate& integrate,
    std::vector<Group>& group,
    Atom& atom,
    Box& box,
    Force& force) override;
  void end_of_step(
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
    Force& force) override;
  void post_run(
    Atom& atom,
    Box& box,
    Integrate& integrate,
    const int number_of_steps,
    const double time_step,
    const double temperature) override;

private:
  friend class BatchInterfaceSHC;
  int batch_precomputed_step_ = -1;
  int batch_capture_step_ = -1;
  const GPU_Vector<int>* batch_type_ = nullptr;
  const GPU_Vector<double>* batch_position_ = nullptr;
  bool lightweight_batch_ = false;
  const double* batch_velocity_ = nullptr;
  int batch_velocity_stride_ = 0;
  int batch_offset_ = 0;
  CompactWriter* compact_writer_ = nullptr;
  void* stats_stream_ = nullptr;
  FILE* compact_file_ = nullptr;
  int compact_merge_ = 1, compact_count_ = 0;
  double compact_start_ = 0.0, compact_end_ = 0.0, compact_source_ = 0.0, compact_sink_ = 0.0;
  std::vector<double> compact_sum_, compact_total_;
  GPU_Vector<double> compact_gpu_sum_;
  std::vector<double> compact_gpu_host_;
  size_t compact_full_blocks_ = 0;
  void compact_block();
  void compact_flush();
  std::shared_ptr<InterfaceGeometry> interface_geometry_;
  std::shared_ptr<InterfaceNEP> batch_nep_;
  std::shared_ptr<InterfaceNEP_Charge> batch_charge_nep_;
  const double* batch_bath_energy_ = nullptr;
  bool batch_observer_ = false;
  InterfaceNEP* nep_ = nullptr;
  InterfaceNEP_Charge* charge_nep_ = nullptr;
  int sample_interval_ = 1;
  int correlation_samples_ = 1;
  int block_samples_ = 2;
  int num_omega_ = 2;
  double max_omega_rad_ps_ = 0.0;
  double max_displacement_A_ = 0.0;
  bool com_guard_ = false;
  bool split_ = false;
  GPU_Vector<double> pol_;
  std::vector<double> pol_blocks_;
  void write_polarization();
  bool single_fused_force_ = false;
  GPU_Vector<NEPBatchPlaneFluxLane> single_pf_lane_;
  GPU_Vector<int> single_atom_lane_;
  GPU_Vector<std::uint16_t> single_atom_region_;
  void* gemm_event_ = nullptr;
  void* gemm_done_event_ = nullptr;
  GPU_Vector<double> gpu_weights_, gpu_shift_;
  void update_reference_shift(const double* position, int stride);
  double nominal_step_size_ = 0.0;
  double nominal_sample_dt_ps_ = 0.0;
  double last_step_time_ps_ = 0.0;
  double sample_dt_ps_ = 0.0;
  double block_start_ps_ = 0.0;
  double block_end_ps_ = 0.0;
  double accumulation_start_ps_ = 0.0;
  double accumulation_end_ps_ = 0.0;
  std::uint64_t accumulation_samples_ = 0;
  int samples_in_block_ = 0;
  int block_index_ = 0;
  bool have_step_time_ = false;
  bool have_accumulation_range_ = false;
  bool armed_ = false;
  bool active_ = false;
  std::string prefix_;
  std::vector<int> selected_atoms_;
  std::vector<int> slot_planes_;
  std::vector<int> plane_offsets_;
  std::vector<int> candidate_offsets_;
  std::vector<int> candidate_planes_;
  std::vector<int> candidate_slots_;
  std::vector<int> cached_steps_;
  std::vector<double> cached_times_ps_;
  std::vector<double> cached_bath_source_eV_;
  std::vector<double> cached_bath_sink_eV_;
  std::vector<double> batch_bath_host_;
  std::vector<double> cached_plane_flux_;
  std::vector<double> cached_correlations_;
  std::vector<double> cached_block_start_ps_;
  std::vector<double> cached_block_end_ps_;
  size_t sample_capacity_ = 0;
  size_t complete_block_capacity_ = 0;
  size_t cached_sample_count_ = 0;
  std::vector<double> spectrum_mean_;
  std::vector<double> spectrum_m2_;
  std::vector<double> c0_mean_;
  std::vector<double> c0_m2_;
  std::vector<double> integral_mean_;
  std::vector<double> integral_m2_;
  std::vector<double> grid_integral_mean_;
  std::vector<double> grid_integral_m2_;
  int spectrum_blocks_ = 0;

  GPU_Vector<double> gpu_reference_positions_;
  GPU_Vector<double> gpu_plane_positions_;
  GPU_Vector<int> gpu_plane_offsets_;
  GPU_Vector<int> gpu_candidate_offsets_;
  GPU_Vector<int> gpu_candidate_planes_;
  GPU_Vector<int> gpu_candidate_slots_;
  GPU_Vector<int> gpu_selected_atoms_;
  GPU_Vector<int> gpu_slot_planes_;
  GPU_Vector<double> gpu_coefficients_;
  GPU_Vector<int> gpu_error_info_;
  GPU_Vector<double> gpu_coefficient_history_;
  GPU_Vector<double> gpu_velocity_history_;
  GPU_Vector<double> gpu_correlation_plus_;
  GPU_Vector<double> gpu_correlation_minus_;
  GPU_Vector<double> gpu_plane_flux_;
  GPU_Vector<double> gpu_batch_bath_;
  std::shared_ptr<InterfaceSHCTiles> tiles_;
  std::shared_ptr<InterfaceSHCGemm> gemm_;
  int history_length_ = 0;
  NEPPlaneFluxView view_;
  FILE* fid_plane_flux_ = nullptr;
  FILE* fid_correlation_ = nullptr;
  FILE* fid_shc_ = nullptr;
  FILE* fid_shc_blocks_ = nullptr;
  size_t allocated_bytes_ = 0;

  void capture_sample(
    const int step,
    const double time_ps,
    Integrate& integrate,
    Atom& atom);
  void flush_sample_block(const bool complete_block);
  void output_cached_samples();
  void output_complete_block(const size_t block_index);
  void check_block_error();
};

class BatchInterfaceSHC {
public:
  BatchInterfaceSHC();
  ~BatchInterfaceSHC();
  void initialize(const std::vector<ComputeInterfaceSHC*>& actions, const std::vector<Box*>& boxes, void* stats_stream = nullptr);
  void prepare_force(int step, Force& force);
  void sample(int step, Force& force);
  void capture(int step);
  void finish();
private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
