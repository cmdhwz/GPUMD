/*
    Copyright 2017 Zheyong Fan and GPUMD development team
    This file is part of GPUMD.
    GPUMD is free software: you can redistribute it and/or modify
    it under the terms of the GNU Lesser General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.
    GPUMD is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU Lesser General Public License for more details.
    You should have received a copy of the GNU Lesser General Public License
    along with GPUMD.  If not, see <https://www.gnu.org/licenses/>.
*/

#pragma once
#include "main_nep/dataset.cuh"
#include "main_nep/potential.cuh"
#include "main_nep/common/nep_charge_parameters.cuh"
#include "main_nep/common/nep_training.cuh"
#include "main_nep/common/nep_charge_dataset.cuh"
#include "main_nep/common/energy_difference.cuh"
#include "main_nep/common/nep_common.cuh"
#include "main_nep/common/nep_compiled_kernels.cuh"
#include "main_nep/common/nep_fast_engine.cuh"
#include "utilities/common.cuh"
#include "utilities/gpu_vector.cuh"
#include <memory>
class Dataset;

class NEP_Charge : public Potential
{
public:
  struct ParaMB {
    int charge_mode = 0;
    float rc_radial = 0.0f;     // radial cutoff
    float rc_angular = 0.0f;    // angular cutoff
    int basis_size_radial = 0;
    int basis_size_angular = 0;
    int n_max_radial = 0;  // n_radial = 0, 1, 2, ..., n_max_radial
    int n_max_angular = 0; // n_angular = 0, 1, 2, ..., n_max_angular
    int L_max = 0;         // l = 1, 2, ..., L_max
    int dim_angular;
    int has_q_222;
    int has_q_1111;
    int has_q_112;
    int has_q_123;
    int has_q_233;
    int has_q_134;
    int num_L;
    int num_types = 0;
    int num_types_sq = 0;
    int num_c_radial = 0;
    int version = 4;
  };

  struct ANN {
    int dim = 0;                    // dimension of the descriptor
    int num_neurons1 = 0;           // number of neurons in the hidden layer
    int num_para = 0;               // number of parameters
    const float* w0[NUM_ELEMENTS]; // weight from the input layer to the hidden layer
    const float* b0[NUM_ELEMENTS]; // bias for the hidden layer
    const float* w1[NUM_ELEMENTS]; // weight from the hidden layer to the output layer
    const float* sqrt_epsilon_inf; // sqrt(epsilon_inf) related to BEC
    const float* b1;               // bias for the output layer
    const float* c;                // for elements in descriptor
  };

  struct NEP_Charge_Data {
    struct KpointCache {
      const Dataset* dataset;
      size_t count = 0;
      std::vector<int> offsets;
      std::vector<float> kx, ky, kz, G;
      std::unique_ptr<GPU_Vector<int>> gpu_offsets;
      std::unique_ptr<GPU_Vector<float>> gpu_kx, gpu_ky, gpu_kz, gpu_G;
    };
    GPU_Vector<float> descriptors;       // descriptors
    GPU_Vector<float> charge_derivative; // derivative of charge with respect to descriptor
    GPU_Vector<float> Fp;                // derivative of energy with respect to descriptor
    GPU_Vector<float> sum_fxyz;
    GPU_Vector<float> parameters; // parameters to be optimized
    const float* active_parameters = nullptr;
    GPU_Vector<float> kx;
    GPU_Vector<float> ky;
    GPU_Vector<float> kz;
    GPU_Vector<float> G;
    GPU_Vector<float> S_real;
    GPU_Vector<float> S_imag;
    GPU_Vector<double> reciprocal_energy;
    GPU_Vector<float> reciprocal_virial;
    GPU_Vector<float> D_real;
    std::unique_ptr<GPU_Vector<float>> radial_W;
    std::unique_ptr<GPU_Vector<float>> angular_H;
    size_t radial_W_failed_size = 0;
    size_t angular_H_failed_size = 0;
    size_t max_training_atoms = 0;
    int scratch_device = 0;
    bool radial_W_used = false;
    bool angular_H_used = false;
    bool angular_warp_used = false;
    bool angular_edges_used = false;
    bool radial_gather_used = false;
    ~NEP_Charge_Data() {
      if (radial_W || angular_H || !kpoint_cache.empty()) {
        int previous = scratch_device;
        CHECK(gpuGetDevice(&previous));
        CHECK(gpuSetDevice(scratch_device));
        radial_W.reset();
        angular_H.reset();
        kpoint_cache.clear();
        CHECK(gpuSetDevice(previous));
      }
    }
    GPU_Vector<int> kpoint_offset;
    const int* active_kpoint_offset = nullptr;
    size_t active_kpoint_capacity = 0;
    const float* active_kx = nullptr;
    const float* active_ky = nullptr;
    const float* active_kz = nullptr;
    const float* active_G = nullptr;
    const Dataset* kpoint_dataset = nullptr;
    bool kpoint_legacy = false;
    std::vector<KpointCache> kpoint_cache;
    size_t kpoint_cache_bytes = 0;
  };

  struct Charge_Para {
    float alpha = 0.5f; // 1 / (2 Angstrom)
    float alpha_factor = 1.0f; // 1 / (4 * alpha * alpha)
    float two_alpha_over_sqrt_pi = 0.564189583547756f;
  };

  explicit NEP_Charge(const ParameterInput& input);
  ~NEP_Charge() override;
  int prepare_data() override;
  void prepare_training() override;
  void evaluate(int batch, const float* population) override;
  bool supports_device_population() const override;
  void evaluate_device(int batch, const float* population) override;
  void accumulate_fitness(double* fitness_total) override;
  bool configure_device_loss(bool requested) override;
  void accumulate_device_fitness(double* fitness_total) override;
  void set_generation(int generation, int batch) override;
  int frozen_descriptor_start_index() const override;
  void set_frozen_descriptor_step(bool frozen, unsigned long long descriptor_version) override;
  bool comparison_selected() const override { return compare_selected; }
  void compare_fitness(int batch, const float* population, const float* gpu_population, const double* gpu_total,
    const double* base, std::vector<int>& reference_index) override;
  void print_training_header() override;
  void report_error(const TrainingReport& report) override;
  void apply_prediction_energy_bias(int batch, int candidate, float* parameters) override;
  bool profile_batch_ready(int batch) const override;
  void predict(float* parameters) override;
  Parameters& get_parameters() override { return *model_parameters; }

  void initialize_parameters(
    std::mt19937& rng,
    std::vector<float>& mu, std::vector<float>& sigma) override;
  void parameter_groups(std::vector<int>& groups) override;
  void read_model(float* parameters) override;

  void write_restart(
    const char* filename, const std::vector<float>& mu, const std::vector<float>& sigma) override;

private:
  void configure(NEP_Charge_Parameters& para);
  NEP_Neighbor& select_neighbor(NEP_Charge_Parameters& para, Dataset& data, int device_id);
  size_t fallback_neighbor_bytes(int device_id) const;
  bool cache_fits(size_t needed, int device_id) const;
  void evict_optional(int device_id);
  void apply_zbl(Dataset& data, const NEP_Neighbor& neighbors);
  void evaluate_population(int batch, const float* population, bool device_population);
  void initialize(NEP_Charge_Parameters& para, int N, int Nc, int deviceCount);
  void find_force(
    NEP_Charge_Parameters& para,
    const float* parameters,
    std::vector<Dataset>& dataset,
    bool calculate_q_scaler,
    int deviceCount, bool device_parameters = false);
  std::unique_ptr<NEP_Charge_Parameters> model_parameters;
  std::unique_ptr<NEP_Training> training;
  NEP_Energy_Loss energy_loss;
  NEP_Batch_Data<NEP_Charge_Dataset> charge_data;
  EnergyDifference energy_difference;
  std::vector<double> fitness_charge;
  std::vector<double> fitness_bec;
  bool device_loss = false;
  bool fast_engine_active_ = false;
  int last_fast_batch_ = -1;
  NEP_Fast_Engine fast_engine_;
  std::unique_ptr<GPU_Vector<double>> gpu_energy_loss, gpu_force_loss, gpu_virial_loss, gpu_charge_loss, gpu_bec_loss, gpu_energy_shift;
  std::unique_ptr<GPU_Vector<double>> gpu_ediff_loss;
  bool device_setup_finished = false;
  struct CandidateSlot {
    GPU_Vector<float> Fp, charge_derivative, sum_fxyz, D_real, charge, charge_shifted, force, virial;
    GPU_Vector<double> energy;
    std::unique_ptr<GPU_Vector<float>> radial_W;
    bool allocate(const NEP_Charge_Data& storage);
    void swap_with(NEP_Charge_Data& storage, Dataset& data, NEP_Charge_Dataset& charge);
  };
  std::vector<std::unique_ptr<CandidateSlot>> candidate_slots;
  std::unique_ptr<GPU_Vector<float>> batch_S_real, batch_S_imag, batch_reciprocal_virial;
  std::unique_ptr<GPU_Vector<double>> batch_reciprocal_energy;
  size_t batch_k_capacity = 0, batch_nc_capacity = 0;
  size_t batch_failed_k = 0, batch_failed_nc = 0;
  int batch_lr_width = 0, batch_failed_width = 0;
  bool candidate_slots_active = false;
  int candidate_attempted_width = 0;
  size_t candidate_attempted_W_size = 0;
  int candidate_batch_used = 1;
  int candidate_first_width = 1, candidate_angular_width = 1;
  bool candidate_desc_batch = false, candidate_lr_batch = false, candidate_h_reuse = false;
  bool candidate_radial_cache = false, candidate_angular_edges = false;
  int prepare_candidate_slots(int requested);
  bool prepare_batch_long_range(size_t k_count, size_t nc_count, int width);
  int evaluate_candidate_batch(int batch, const float* population, int remaining);
  NEP_Neighbor neighbor[16];
  struct NeighborCacheEntry {
    int device;
    const Dataset* dataset;
    std::unique_ptr<NEP_Neighbor> neighbor;
    std::unique_ptr<GPU_Vector<float>> erfc_r, f2_coeff;
    std::unique_ptr<GPU_Vector<float>> moment_radial;
    std::unique_ptr<GPU_Vector<float>> moment_angular;
    std::unique_ptr<GPU_Vector<float>> radial_fnp_over_d;
    std::unique_ptr<GPU_Vector<float>> angular_edges;
    std::unique_ptr<GPU_Vector<int>> radial_symmetric_structure, radial_symmetric_atom;
    std::unique_ptr<GPU_Vector<float>> zbl_force, zbl_virial;
    std::unique_ptr<GPU_Vector<double>> zbl_energy;
    bool coefficients_attempted = false;
    bool moment_radial_attempted = false;
    bool moment_angular_attempted = false;
    bool moments_reported = false;
    bool radial_fnp_attempted = false;
    bool angular_edges_attempted = false;
    bool radial_symmetry_attempted = false;
    bool zbl_attempted = false;
    ~NeighborCacheEntry() {
      int previous = device;
      CHECK(gpuGetDevice(&previous));
      CHECK(gpuSetDevice(device));
      erfc_r.reset();
      f2_coeff.reset();
      moment_radial.reset();
      moment_angular.reset();
      radial_fnp_over_d.reset();
      angular_edges.reset();
      radial_symmetric_structure.reset();
      radial_symmetric_atom.reset();
      zbl_force.reset();
      zbl_virial.reset();
      zbl_energy.reset();
      neighbor.reset();
      CHECK(gpuSetDevice(previous));
    }
  };
  void prepare_radial_symmetry(Dataset& data, const NEP_Neighbor& neighbors);
  std::vector<std::unique_ptr<NeighborCacheEntry>> neighbor_cache[16];
  std::vector<const Dataset*> uncached_neighbors[16];
  std::vector<const Dataset*> reported_real_path[16];
  std::vector<const Dataset*> reported_force_path[16];
  bool cache_training_data = false;
  bool legacy_all = false;
  bool legacy_sr = false;
  bool compare_requested = false;
  bool compare_selected = false;
  int compare_generation = 0;
  bool compare_done = false;
  bool compare_ready = false;
  int compare_candidate_width = 1;
  std::vector<double> compare_energy;
  std::vector<float> compare_force, compare_virial, compare_charge, compare_raw_charge, compare_bec;
  void capture_comparison(Dataset& data, bool reference);

  ParaMB paramb;
  ANN annmb[16];
  NEP_Charge_Data nep_data[16];
  NEP_ZBL zbl;
  Charge_Para charge_para;

  struct Compiled_Kernel
  {
    NEP_Compile library;
    NEP_Compiled_Kernels common;
    NEP_Compiled_BEC bec;
    using AnnChargeFunction =
      int (*)(int, const int*, const float*, const float*, const float*,
              double*, float*, float*, float*);
    AnnChargeFunction ann_charge_ = nullptr;
    bool valid = false;
    explicit Compiled_Kernel(const NEP_Compile_Config& config);
    bool is_valid() const { return valid; }
    void launch_ann_charge(
      int N,
      const int* type,
      const float* descriptors,
      const float* q_scaler,
      const float* parameters,
      double* pe,
      float* Fp,
      float* charge,
      float* charge_derivative);
    void launch_force_charge_radial(
      int N, const int* NN_sum, const int* NN, const int* NL, const int* type,
      const float* x12, const float* y12, const float* z12,
      const float* parameters, const float* Fp,
      const float* charge_derivative, const float* D_real,
      float* fx, float* fy, float* fz, float* virial);
    void launch_force_charge_angular(
      int N, const int* NN_sum, const int* NN, const int* NL, const int* type,
      const float* x12, const float* y12, const float* z12,
      const float* parameters, const float* Fp,
      const float* charge_derivative, const float* D_real,
      const float* sum_fxyz,
      float* fx, float* fy, float* fz, float* virial);
  };
  std::unique_ptr<Compiled_Kernel> compiled_kernel_;
  void initialize_model(const NEP_Charge_Parameters& para);
  void initialize_device(const NEP_Charge_Parameters& para, int N, int Nc, int device_id);
  void initialize_compiled_kernel(const NEP_Charge_Parameters& para);
  void bind_parameters(const float* parameters, ANN& ann);
  void prepare_kpoints(Dataset& dataset, int device_id);
  void ensure_kpoint_capacity(size_t capacity, int device_id);
  void compute_descriptors(
    const ANN& ann, const Dataset& data, const NEP_Neighbor& neighbors,
    NEP_Charge_Data& storage, bool angular_sums_ready = false);
  void evaluate_ann(
    const ANN& ann, Dataset& data,
    NEP_Charge_Data& storage, const float* q_scaler);
  void compute_bec(
    const ANN& ann, Dataset& data, const NEP_Neighbor& neighbors,
    NEP_Charge_Data& storage);
  void compute_charge_long_range(
    Dataset& data, NEP_Charge_Data& storage);
  void compute_charge_real_space(
    Dataset& data, const NEP_Neighbor& neighbors,
    NEP_Charge_Data& storage);
  void evaluate_device_candidate(Dataset& data, int candidate, int device_id);
  void compute_candidate_front(const ANN& ann, Dataset& data, NEP_Charge_Dataset& charge_dataset,
    const NEP_Neighbor& neighbors, NEP_Charge_Data& storage, const float* scaler, bool has_bec,
    bool include_long_range = true);
  void compute_forces(
    const ANN& ann, Dataset& data, const NEP_Neighbor& neighbors,
    NEP_Charge_Data& storage, bool skip_radial = false);
};
