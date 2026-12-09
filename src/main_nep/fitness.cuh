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
#include "potential.cuh"
#include "utilities/gpu_vector.cuh"
#include <string>
#include <vector>

class Parameters;

class Fitness
{
public:
  explicit Fitness(Potential& potential);
  ~Fitness();
  Fitness(const Fitness&) = delete;
  Fitness& operator=(const Fitness&) = delete;
  void print_training_header();
  void compute(
    const int generation,
    Parameters& para,
    const float* population,
    const float* gpu_population,
    const int* gpu_type_of_variable,
    double* fitness_total);
  void report_error(
    Parameters& para,
    const int generation,
    const double loss_total,
    const int best_index,
    float* elite,
    const std::string& checkpoint_base);
  void predict(float* elite);
  void report_alternative(Parameters& para, int generation, float* values, const char* filename);
  void get_save_potential_label(Parameters& para, const int generation, std::string& filename);
  int select_batch(int generation) const;
  int get_num_batches() const { return num_batches; }
  void set_batch_dwell(int dwell) { batch_dwell = (dwell > 1) ? dwell : 1; }
  void read_device_best(const Parameters& para, int best, double& total);
  bool uses_device_fitness() const { return device_fitness; }
  double* device_fitness_total() { return gpu_fitness_total->data(); }
  const std::vector<int>& comparison_index() const { return reference_index; }

private:
  Potential& potential;
  int num_batches = 0;
  int batch_dwell = 1;
  int batch_phase_count = 1;
  long long batch_phase_span = 1;
  std::vector<double> fitness_L1;
  std::vector<double> fitness_L2;
  std::vector<double> cost_L1reg;
  std::vector<double> cost_L2reg;
  GPU_Vector<double> gpu_cost_L1reg;
  GPU_Vector<double> gpu_cost_L2reg;
  std::unique_ptr<GPU_Vector<double>> gpu_fitness_total, gpu_fitness_L1, gpu_fitness_L2;
  bool device_fitness_attempted = false;
  bool device_fitness = false;
  std::vector<int> reference_index;
  void regularize(
    Parameters& para,
    const float* gpu_population,
    const int* gpu_type_of_variable,
    double* fitness_total);
};
