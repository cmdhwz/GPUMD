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
#include "main_nep/common/energy_difference.cuh"
#include "main_nep/common/nep_charge_dataset.cuh"
#include "main_nep/common/nep_parameters.cuh"
#include "utilities/common.cuh"
#include "utilities/gpu_vector.cuh"
#include <memory>
#include <vector>
#if !defined(USE_HIP) && !defined(USE_CJ)
#include <cuda_fp16.h>
#endif

#if !defined(USE_HIP) && !defined(USE_CJ)
#include <cublas_v2.h>
#include <cuda_runtime.h>
#endif

struct NEP_Fast_Model_Spec {
  bool is_charge = false;
  int charge_mode = 0; // 1 = real + k-space, 2 = k-space only
  bool has_temperature = false;
  int num_types = 0;
  int dim = 0;
  int dim_radial = 0;
  int dim_angular = 0;
  int n_max_radial = 0;
  int n_max_angular = 0;
  int basis_size_radial = 0;
  int basis_size_angular = 0;
  int L_max = 0;
  int num_L = 0;
  int has_q_222 = 0;
  int has_q_1111 = 0;
  int has_q_112 = 0;
  int has_q_123 = 0;
  int has_q_233 = 0;
  int has_q_134 = 0;
  int num_hidden_layers = 1;
  int num_neurons1 = 0;
  int num_neurons2 = 0;
  int one_ann_no_bias = 0;
  int number_of_variables_ann = 0;
  int number_of_variables = 0;
  int num_c_radial = 0;
  int population_size = 0;
  float rc_radial[NUM_ELEMENTS] = {};
  float rc_angular[NUM_ELEMENTS] = {};
  float charge_alpha = 0.0f;
  float charge_alpha_factor = 0.0f;
  float two_alpha_over_sqrt_pi = 0.0f;
  double lambda_e = 1.0;
  double lambda_f = 1.0;
  double lambda_v = 0.0;
  double lambda_shear = 1.0;
  double lambda_q = 0.0;
  double lambda_d = 0.0;
  float force_delta = 0.0f;
  bool has_ediff = false;
  bool zbl_enabled = false;
  bool zbl_flexible = false;
  bool zbl_typewise = false;
  float zbl_typewise_factor = 0.65f;
  float zbl_rc_inner = 1.0f;
  float zbl_rc_outer = 2.0f;
  float zbl_para[550] = {};
  int atomic_numbers[NUM_ELEMENTS] = {};
};

class NEP_Fast_Engine
{
public:
  NEP_Fast_Engine() = default;
  ~NEP_Fast_Engine();

  NEP_Fast_Engine(const NEP_Fast_Engine&) = delete;
  NEP_Fast_Engine& operator=(const NEP_Fast_Engine&) = delete;

  static bool cache_fits(size_t needed, size_t extra_reserve = 0, int device_id = 0);

  bool initialize(const NEP_Fast_Model_Spec& spec, int max_atoms, int max_configs);
  bool is_initialized() const { return initialized_; }
  int active_batch_width() const { return batch_width_; }

  void set_frozen_c_step(bool frozen, unsigned long long version) {
    frozen_c_active_ = frozen;
    frozen_c_version_ = version;
  }

  void evaluate_batch(
    Dataset& dataset,
    NEP_Charge_Dataset* charge_dataset,
    EnergyDifference* energy_difference,
    const float* temperature_gpu,
    const float* q_scaler_gpu,
    const float* gpu_population,
    double* gpu_energy_shift,
    bool capture_first_candidate = false);

  void accumulate_fitness(double* gpu_fitness_total);
  const double* device_model_loss() const { return model_loss_.data(); }

  void release();

  // Compare buffer accessors (for GPUMD_NEP_COMPARE / GPUMD_QNEP_COMPARE)
  const std::vector<double>& last_energy() const { return cmp_energy_; }
  const std::vector<float>& last_force() const { return cmp_force_; }
  const std::vector<float>& last_virial() const { return cmp_virial_; }
  const std::vector<float>& last_charge_raw() const { return cmp_charge_raw_; }
  const std::vector<float>& last_charge_shifted() const { return cmp_charge_shifted_; }

private:
#if !defined(USE_HIP) && !defined(USE_CJ)
  struct GraphKey {
    const Dataset* dataset = nullptr;
    const NEP_Charge_Dataset* charge_dataset = nullptr;
    const EnergyDifference* ediff = nullptr;
    const float* temp = nullptr;
    const float* q_scaler = nullptr;
    const float* pop = nullptr;
    const double* energy_shift = nullptr;
    int B = 0;
    bool has_f_edge = false;
    bool operator==(const GraphKey& o) const {
      return dataset == o.dataset && charge_dataset == o.charge_dataset &&
             ediff == o.ediff && temp == o.temp && q_scaler == o.q_scaler &&
             pop == o.pop && energy_shift == o.energy_shift && B == o.B &&
             has_f_edge == o.has_f_edge;
    }
  };

  struct BatchCache {
    const Dataset* dataset = nullptr;
    int N = 0;
    int Nc = 0;
    int total_NN_radial = 0;
    int total_NN_angular = 0;
    std::vector<int> type_offsets_cpu;
    GPU_Vector<int> type_offsets_gpu;
    GPU_Vector<int> type_order;     // [N]: grouped -> original atom
    GPU_Vector<int> inv_type_order; // [N]: original atom -> grouped
    std::unique_ptr<NEP_Neighbor> neighbor;
    GPU_Vector<int> radial_symmetric_atom;
    GPU_Vector<int> angular_symmetric_atom;
    GPU_Vector<int> angular_reverse_edge;
    bool need_virial = false;

    std::vector<GPU_Vector<float>> M_rad; // per type: [N_t, T*(K_R+1)] row-major
    std::vector<GPU_Vector<float>> M_ang; // per type: [N_t * A, T*(K_A+1)] row-major
    GPU_Vector<float> R_own;              // [N, T*(K_R+1), 3]
    GPU_Vector<float> V_rad;              // [N, T*(K_R+1), 6]
    GPU_Vector<float> radial_fnp_over_d;  // [edges_rad, K_R+1]
    GPU_Vector<float> angular_edges;      // [edges_ang, 2*(K_A+1)+1] (optional)
    bool has_angular_edges = false;
    GPU_Vector<float> angular_edge_geom;  // [edges_ang, 4 * A] (optional)
    bool has_angular_geom = false;

    // Optional ZBL cache
    GPU_Vector<double> zbl_energy;
    GPU_Vector<float> zbl_force;
    GPU_Vector<float> zbl_virial;
    bool has_zbl = false;

    // qNEP Electrostatics Green's Tensors (for structures with Na <= green_max_na)
    bool has_greens = false;
    bool all_greens = false;
    int green_max_na = 0;
    int num_green_structs = 0;
    int num_fallback_structs = 0;
    GPU_Vector<int> green_struct_ids;     // [num_green_structs]
    GPU_Vector<int> green_phi_offsets;    // [num_green_structs]
    GPU_Vector<int> green_psi_offsets;    // [num_green_structs]
    GPU_Vector<int> green_vir_offsets;    // [num_green_structs]
    GPU_Vector<int> fallback_struct_ids;  // [num_fallback_structs]
    GPU_Vector<float> green_Phi;          // sum(Na^2)
    GPU_Vector<float> green_Psi;          // sum(3 * Na^2)
    GPU_Vector<float> green_Vir;          // sum(6 * Na^2) if lambda_v != 0

    // Fallback k-points (only if !all_greens)
    GPU_Vector<int> kpoint_offset;
    GPU_Vector<float> kx, ky, kz, G;
    int total_kpoints = 0;
    GPU_Vector<float> real_erfc_r, real_f2_coeff;
    bool has_real_coeff = false;

    // Per-batch CUDA Graphs
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    GraphKey graph_key{};
    bool graph_valid = false;
    cudaGraph_t frozen_graph = nullptr;
    cudaGraphExec_t frozen_graph_exec = nullptr;
    GraphKey frozen_graph_key{};
    bool frozen_graph_valid = false;

    // LRU timestamp for cache eviction
    unsigned long long last_used_step = 0;

    ~BatchCache() {
      if (graph_exec) cudaGraphExecDestroy(graph_exec);
      if (graph) cudaGraphDestroy(graph);
      if (frozen_graph_exec) cudaGraphExecDestroy(frozen_graph_exec);
      if (frozen_graph) cudaGraphDestroy(frozen_graph);
    }
  };

  NEP_Fast_Model_Spec spec_{};
  bool initialized_ = false;
  int batch_width_ = 0;
  int max_atoms_ = 0;
  int max_configs_ = 0;
  cublasHandle_t cublas_ = nullptr;
  cudaStream_t stream_ = nullptr;
  cudaEvent_t start_event_ = nullptr;
  cudaEvent_t done_event_ = nullptr;
  bool frozen_c_active_ = false;
  bool use_frozen_fp16_ = false;
  unsigned long long frozen_c_version_ = 0;
  unsigned long long cache_access_counter_ = 0;
  const Dataset* frozen_c_dataset_ = nullptr;
  bool frozen_c_cache_valid_ = false;
  bool frozen_c_cache_has_vir_ = false;
  unsigned long long frozen_c_cache_version_ = 0;
  GPU_Vector<float> Q_frozen_cm_, J_own_, J_vir_, J_edge_rad_, J_edge_ang_;
  GPU_Vector<__half> J_edge_ang_h_;
  std::vector<std::unique_ptr<BatchCache>> caches_;

  // Packed candidate parameters (size B)
  GPU_Vector<float> C_rad_packed_;   // [T, T*(K_R+1), (n_max_R+1)*B]
  GPU_Vector<float> C_ang_packed_;   // [T, T*(K_A+1), (n_max_A+1)*B]
  GPU_Vector<float> C_rad_cm_;       // [T*T, (n_max_R+1), (K_R+1), B]
  GPU_Vector<float> C_ang_cm_;       // [T*T, (n_max_A+1), (K_A+1), B]
  GPU_Vector<float> ann_W0_;         // [T, N_neu1, dim, B]
  GPU_Vector<float> ann_b0_;         // [T, N_neu1, B]
  GPU_Vector<float> ann_W1_;         // [T, N_neu2_or_out, N_neu1, B]
  GPU_Vector<float> ann_b1_;         // [T*N_neu2 + 1, B] (or [B] for 1-layer)
  GPU_Vector<float> ann_W2_;         // [T, N_neu2, B] (2-layer only)
  GPU_Vector<float> ann_b2_;         // [B] (2-layer only)

  // Candidate-minor workspace [..., B]
  GPU_Vector<float> Q_rad_;          // [N, (n_max_R+1), B]
  GPU_Vector<float> S_ang_;          // [N * A, (n_max_A+1), B]
  GPU_Vector<float> Q_scaled_;       // [N, dim, B]
  GPU_Vector<float> Q_cm_;           // [N, dim, B] type-sliced col-major [cand, dim, g_local] (also Fp_cm)
  GPU_Vector<float> Z1_cm_;          // [N, neu1, B] type-sliced col-major [cand, neu1, g_local]
  GPU_Vector<float> Z2_cm_;          // [N, max(neu1, neu2), B] (2-layer or qNEP dq_dZ1)
  GPU_Vector<float> Fp_;             // [N, dim, B]
  GPU_Vector<float> q_deriv_;        // [N, dim, B] (charge only)
  GPU_Vector<float> q_deriv_cm_;     // [N, dim, B] (charge only)
  GPU_Vector<float> charge_raw_;     // [N, B] (charge only)
  GPU_Vector<float> charge_shifted_; // [N, B] (charge only)
  GPU_Vector<float> D_real_;         // [N, B] (charge only)
  GPU_Vector<double> energy_;        // [N, B]
  GPU_Vector<float> force_;          // [N, 3, B]
  GPU_Vector<float> virial_;         // [N, 6, B]
  GPU_Vector<float> W_rad_;          // [N, T*(K_R+1), B]
  GPU_Vector<float> f_edge_;         // [edges_ang, 3, B] optional angular edge buffer
  GPU_Vector<double> elec_energy_;   // [Nc, B] (total per-struct elec energy)
  GPU_Vector<float> elec_virial_;    // [Nc, 6, B] (total per-struct elec virial)

  // Fallback k-space buffers (only allocated if needed)
  GPU_Vector<float> S_real_, S_imag_;
  GPU_Vector<double> rec_energy_;
  GPU_Vector<float> rec_virial_;

  // Loss reduction scratch [Nc, B] and [P*(T+1)]
  GPU_Vector<double> struct_err_;    // [Nc, B]
  GPU_Vector<double> struct_etot_;   // [Nc, B] (for ediff)
  GPU_Vector<double> loss_tmp_;      // [B]
  GPU_Vector<double> model_loss_;    // [(T+1) * P]

  // Compare snapshot
  std::vector<double> cmp_energy_;
  std::vector<float> cmp_force_;
  std::vector<float> cmp_virial_;
  std::vector<float> cmp_charge_raw_;
  std::vector<float> cmp_charge_shifted_;

  BatchCache* get_or_build_cache(Dataset& dataset, const float* q_scaler_gpu);
  void build_greens_cache(BatchCache& cache, Dataset& dataset);
  bool build_frozen_c_cache(
    BatchCache& cache,
    Dataset& dataset,
    const float* temperature_gpu,
    const float* q_scaler_gpu,
    const float* gpu_population,
    bool need_vir);
  bool allocate_workspace(int B);
  void invalidate_graphs_for(const Dataset* ds);
  bool ensure_vram_for(size_t needed, size_t extra_reserve, const BatchCache* pinned = nullptr);
#endif
};
