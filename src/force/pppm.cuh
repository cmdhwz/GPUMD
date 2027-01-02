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
#include "utilities/gpu_vector.cuh"
#include "model/box.cuh"
#include <memory>
#include <vector>
#ifdef USE_HIP
  #include <hipfft/hipfft.h>
#else
  #include <cufft.h>
#endif

class PPPM
{
public:
  PPPM();
  ~PPPM();
  void initialize(
    const float alpha_input, const bool need_peratom_virial_input, const double mesh_spacing_input);
  void find_force(
    const int N,
    const int N1,
    const int N2,
    const Box& box,
    const GPU_Vector<float>& charge,
    const GPU_Vector<double>& position_per_atom,
    GPU_Vector<float>& D_real,
    GPU_Vector<double>& force_per_atom,
    GPU_Vector<double>& virial_per_atom,
    GPU_Vector<double>& potential_per_atom);
  struct Para {
    int K0K1K2;             // total number of mesh points
    int K0K1;               // K[0] * K[1]
    int K[3];               // number of mesh points in the box vector directions
    int K_half[3];          // K/2
    float alpha;            // The Ewald parameter
    float alpha_factor;     // 1 / (4 * alpha * alpha)
    float two_pi_over_V;    // 4pi/(2V)
    float potential_factor; // K_C_SP / N
    float b[3][3];          // b-vectors in reciprocal space
    float two_pi_over_K[3]; // 2 * pi ./ K
  };
private:
  Para para = {};
  bool batch_k_valid_ = false;
  double batch_cell_[18] = {};
  double mesh_spacing = 1.0;
  GPU_Vector<float> kx;
  GPU_Vector<float> ky;
  GPU_Vector<float> kz;
  GPU_Vector<float> G;
  GPU_Vector<gpufftComplex> mesh;
  GPU_Vector<gpufftComplex> mesh_fields;
  gpufftHandle plan_fields;
  int plan_fields_count_ = 0;
  int plan_mesh_[3] = {};
  bool hnemd_plan_mode = false;
  int batch_count = 1;
  gpufftHandle plan;
  bool plan_initialized = false;
  bool plan_fields_initialized = false;
  bool plan_virial_initialized = false;
  void destroy_plans();
  void allocate_memory(const bool batch_mode, const bool hnemd_mode, const bool no_force_fields = false);
  void find_para(const int N, const Box& box);
  void print_mesh(const int N1, const int N2, const Box& box, const GPU_Vector<float>& charge);

  bool need_peratom_virial = false;
  GPU_Vector<gpufftComplex> mesh_virial;
  gpufftHandle plan_virial;

  struct HeterogeneousGroup {
    int K[3] = {0, 0, 0};
    int K0K1 = 0;
    int K0K1K2 = 0;
    int count = 0;
    int max_atoms_in_lane = 0;
    std::vector<int> lanes;
    GPU_Vector<Para> paras;
    GPU_Vector<Box> boxes;
    GPU_Vector<int> atom_starts;
    GPU_Vector<int> atom_counts;
    GPU_Vector<float> kx;
    GPU_Vector<float> ky;
    GPU_Vector<float> kz;
    GPU_Vector<float> G;
    GPU_Vector<gpufftComplex> mesh;
    GPU_Vector<gpufftComplex> mesh_fields;
    GPU_Vector<gpufftComplex> mesh_virial;
    gpuStream_t stream{};
    gpuEvent_t done_event{};
    gpufftHandle plan{};
    gpufftHandle plan_fields{};
    gpufftHandle plan_virial{};
    bool plan_initialized = false;
    bool plan_virial_initialized = false;
    bool stream_initialized = false;
    bool event_initialized = false;
  };
  std::vector<std::unique_ptr<HeterogeneousGroup>> het_groups_;
  gpuEvent_t het_start_event_{};
  bool het_start_event_initialized_ = false;
  bool het_initialized_ = false;
  bool het_packed_mode_ = false;
  void destroy_heterogeneous_groups();
  void setup_heterogeneous(
    const int N1,
    const int N2,
    const Box& box,
    const bool packed);
  void find_force_heterogeneous(
    const int N,
    const int N1,
    const int N2,
    const Box& box,
    const GPU_Vector<float>& charge,
    const GPU_Vector<double>& position_per_atom,
    GPU_Vector<float>& D_real,
    GPU_Vector<double>& force_per_atom,
    GPU_Vector<double>& virial_per_atom,
    GPU_Vector<double>& potential_per_atom);
};
