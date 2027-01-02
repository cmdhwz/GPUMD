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

class InterfacePPPM
{
public:
  InterfacePPPM();
  ~InterfacePPPM();
  void configure_devices(const std::vector<int>& ids);
  void initialize(
    const float alpha_input, const bool need_peratom_virial_input, const double mesh_spacing_input);
  void initialize_probe(const InterfacePPPM& primary)
  {
    initialize(primary.para.alpha, false, primary.mesh_spacing);
    for (int d = 0; d < 3; ++d) para.K[d] = primary.para.K[d];
  }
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
    GPU_Vector<double>& potential_per_atom,
    const float* probe_charge = nullptr, const bool field_only = false,
    const bool same_frame = false);
  struct Para {
    size_t K0K1K2;             // total number of mesh points
    size_t K0K1;               // K[0] * K[1]
    size_t xy_begin;           // global origin of the local Fourier pencils
    int z_begin, z_count;      // real-space slab, zero count for a single GPU
    int K[3];               // number of mesh points in the box vector directions
    int K_half[3];          // K/2
    float alpha;            // The InterfaceEwald parameter
    float alpha_factor;     // 1 / (4 * alpha * alpha)
    float two_pi_over_V;    // 4pi/(2V)
    float potential_factor; // K_C_SP / N
    float b[3][3];          // b-vectors in reciprocal space
    float two_pi_over_K[3]; // 2 * pi ./ K
  };
private:
  struct Distributed;
  std::shared_ptr<Distributed> distributed;
  std::vector<int> devices;
  Para para = {};
  double mesh_spacing = 1.0;
  GPU_Vector<float> kx;
  GPU_Vector<float> ky;
  GPU_Vector<float> kz;
  GPU_Vector<float> G;
  GPU_Vector<gpufftComplex> mesh;
  GPU_Vector<gpufftComplex> mesh_x;
  GPU_Vector<gpufftComplex> mesh_y;
  GPU_Vector<gpufftComplex> mesh_z;
  gpufftHandle plan;
  bool plan_initialized = false;
  bool plan_virial_initialized = false;
  void destroy_plans();
  void allocate_memory();
  void find_para(const int N, const Box& box);
  void print_mesh(const int N1, const int N2, const Box& box, const GPU_Vector<float>& charge);

  bool need_peratom_virial = false;
  GPU_Vector<gpufftComplex> mesh_virial;
  gpufftHandle plan_virial;
};
