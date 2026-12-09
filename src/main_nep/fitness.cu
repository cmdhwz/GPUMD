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

/*----------------------------------------------------------------------------80
Get the fitness
------------------------------------------------------------------------------*/

#include "fitness.cuh"
#include "parameters.cuh"
#include "qnep_profile.cuh"
#include "utilities/error.cuh"
#include <cmath>
#include <ctime>

Fitness::Fitness(Potential& potential) : potential(potential)
{
  Parameters& para = potential.get_parameters();
  num_batches = potential.prepare_data();
  int a = num_batches, b = para.output_interval;
  while (b != 0) {
    int remainder = a % b;
    a = b;
    b = remainder;
  }
  batch_phase_count = a;
  batch_phase_span = static_cast<long long>(num_batches / a) * para.output_interval;
  if (para.prediction == 0) {
    fitness_L1.resize(para.population_size * (para.num_types + 1));
    fitness_L2.resize(para.population_size * (para.num_types + 1));
    cost_L1reg.resize(para.population_size);
    cost_L2reg.resize(para.population_size);
    gpuSetDevice(0);
    gpu_cost_L1reg.resize(para.population_size);
    gpu_cost_L2reg.resize(para.population_size);
  }
}

Fitness::~Fitness()
{
  if (gpu_fitness_total) {
    int previous = 0;
    CHECK(gpuGetDevice(&previous)); CHECK(gpuSetDevice(0));
    gpu_fitness_total.reset(); gpu_fitness_L1.reset(); gpu_fitness_L2.reset();
    CHECK(gpuSetDevice(previous));
  }
}

void Fitness::print_training_header()
{
  potential.print_training_header();
}

int Fitness::select_batch(int generation) const
{
  const int step = (batch_dwell > 1) ? (generation / batch_dwell) : generation;
  if (batch_phase_count == 1) return step % num_batches;
  // The LCM spans whole epochs and report periods; shifting its phase changes
  // reported residue classes while preserving each epoch's batch coverage.
  const long long phase = (step / batch_phase_span) % batch_phase_count;
  return (step % num_batches + phase) % num_batches;
}

static __global__ void gpu_find_L1_L2_all(int variables, int types, int population,
  double lambda1, double lambda2, const int* type_of_variable, const float* values,
  double* l1, double* l2, double* total)
{
  const int p = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
  __shared__ double a[256], b[256];
  double sum1 = 0.0, sum2 = 0.0;
  for (int v = tid; v < variables; v += blockDim.x) {
    if ((t != types && type_of_variable[v] == t) || (t == types && type_of_variable[v] != t)) {
      const float x = values[size_t(p) * variables + v];
      sum1 += abs(x); sum2 += double(x) * x;
    }
  }
  a[tid] = sum1; b[tid] = sum2;
  __syncthreads();
  for (int offset = 128; offset; offset /= 2) {
    if (tid < offset) { a[tid] += a[tid + offset]; b[tid] += b[tid + offset]; }
    __syncthreads();
  }
  if (tid == 0) {
    const double count = t == types ? double(variables) : double(variables) / types;
    const int i = t * population + p;
    l1[i] = lambda1 * a[0] / count; l2[i] = lambda2 * sqrt(b[0] / count);
    total[i] = l1[i] + l2[i];
  }
}

void Fitness::compute(
  const int generation,
  Parameters& para,
  const float* population,
  const float* gpu_population,
  const int* gpu_type_of_variable,
  double* fitness_total)
{
  potential.set_generation(generation + 1, select_batch(generation));
  reference_index.clear();
  device_fitness = potential.configure_device_loss(!device_fitness_attempted || bool(gpu_fitness_total));
  if (device_fitness) {
    CHECK(gpuSetDevice(0));
    const size_t count = size_t(para.population_size) * (para.num_types + 1);
    if (!device_fitness_attempted) {
      device_fitness_attempted = true;
      std::unique_ptr<GPU_Vector<double>> total(new GPU_Vector<double>), l1(new GPU_Vector<double>),
        l2(new GPU_Vector<double>);
      if (total->try_allocate(count) && l1->try_allocate(count) && l2->try_allocate(count)) {
        gpu_fitness_total = std::move(total); gpu_fitness_L1 = std::move(l1); gpu_fitness_L2 = std::move(l2);
      }
    }
    if (!gpu_fitness_total) {
      device_fitness = false;
      potential.configure_device_loss(false);
    }
  }
  if (potential.supports_device_population()) {
    potential.evaluate_device(select_batch(generation), gpu_population);
  } else {
    potential.evaluate(select_batch(generation), population);
  }
  if (QnepProfile::instance().is_active()) CHECK(gpuSetDevice(0));
  if (device_fitness) {
    {
      QnepProfileScope profile("loss_reduce");
      gpu_find_L1_L2_all<<<dim3(para.population_size, para.num_types + 1), 256>>>(
        para.number_of_variables, para.num_types, para.population_size, para.lambda_1, para.lambda_2,
        gpu_type_of_variable, gpu_population, gpu_fitness_L1->data(), gpu_fitness_L2->data(), gpu_fitness_total->data());
      GPU_CHECK_KERNEL
      potential.accumulate_device_fitness(gpu_fitness_total->data());
    }
    if (potential.comparison_selected()) {
      const bool active = QnepProfile::instance().is_active();
      if (active) QnepProfile::instance().pause();
      regularize(para, gpu_population, gpu_type_of_variable, fitness_total);
      potential.compare_fitness(select_batch(generation), population, gpu_population, gpu_fitness_total->data(),
        fitness_total, reference_index);
      if (active) QnepProfile::instance().resume();
    }
    return;
  }
  { QnepProfileScope profile("loss_reduce");
    regularize(para, gpu_population, gpu_type_of_variable, fitness_total); }
  if (potential.comparison_selected())
    potential.compare_fitness(select_batch(generation), population, gpu_population, nullptr, fitness_total, reference_index);
  { QnepProfileScope profile("loss_reduce");
    potential.accumulate_fitness(fitness_total); }
}

static __global__ void gpu_find_L1_L2(
  const int number_of_variables,
  const int g_num_types,
  const int g_type,
  const int* g_type_of_variable,
  const float* g_population,
  double* gpu_cost_L1reg,
  double* gpu_cost_L2reg)
{
  int bid = blockIdx.x;
  int tid = threadIdx.x;
  __shared__ double s_cost_L1reg[1024];
  __shared__ double s_cost_L2reg[1024];
  s_cost_L1reg[tid] = 0.0f;
  s_cost_L2reg[tid] = 0.0f;
  for (int v = tid; v < number_of_variables; v += blockDim.x) {
    const float para = g_population[bid * number_of_variables + v];
    if ((g_type_of_variable[v] == g_type) && (g_type != g_num_types) ||
        (g_type_of_variable[v] != g_type) && (g_type == g_num_types))  {
      s_cost_L1reg[tid] += abs(para);
      s_cost_L2reg[tid] += double(para) * para;
    }
  }
  __syncthreads();

  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (tid < offset) {
      s_cost_L1reg[tid] += s_cost_L1reg[tid + offset];
      s_cost_L2reg[tid] += s_cost_L2reg[tid + offset];
    }
    __syncthreads();
  }

  if (tid == 0) {
    gpu_cost_L1reg[bid] = s_cost_L1reg[0];
    gpu_cost_L2reg[bid] = s_cost_L2reg[0];
  }
}

void Fitness::regularize(
  Parameters& para,
  const float* gpu_population,
  const int* gpu_type_of_variable,
  double* fitness_total)
{
  const int population_size = para.population_size;
  const int number_of_variables = para.number_of_variables;
  gpuSetDevice(0); // normally use GPU-0

  for (int t = 0; t <= para.num_types; ++t) {
    double num_variables = double(para.number_of_variables) / para.num_types;
    if (t == para.num_types) {
      num_variables = para.number_of_variables;
    }

    gpu_find_L1_L2<<<population_size, 1024>>>(
      number_of_variables,
      para.num_types,
      t,
      gpu_type_of_variable,
      gpu_population,
      gpu_cost_L1reg.data(),
      gpu_cost_L2reg.data());
    GPU_CHECK_KERNEL

    gpu_cost_L1reg.copy_to_host(cost_L1reg.data());
    gpu_cost_L2reg.copy_to_host(cost_L2reg.data());

    for (int p = 0; p < population_size; ++p) {
      double cost_L1 = para.lambda_1 * cost_L1reg[p] / num_variables;
      double cost_L2 = para.lambda_2 * sqrt(cost_L2reg[p] / num_variables);
      fitness_total[p + t * population_size] = cost_L1 + cost_L2;
      fitness_L1[p + t * population_size] = cost_L1;
      fitness_L2[p + t * population_size] = cost_L2;
    }
  }
}

void Fitness::get_save_potential_label(Parameters& para, const int generation, std::string& label) {
    if (para.save_potential_format == 1) {
      time_t rawtime;
      time(&rawtime);
      struct tm* timeinfo = localtime(&rawtime);
      char buffer[200];
      strftime(buffer, sizeof(buffer), "nep_y%Y_m%m_d%d_h%H_m%M_s%S_generation", timeinfo);
      label = std::string(buffer) + std::to_string(generation + 1);
    } else {
      label = "nep_gen" + std::to_string(generation + 1);
    }
}

void Fitness::report_error(
  Parameters& para,
  const int generation,
  const double loss_total,
  const int best_index,
  float* elite,
  const std::string& checkpoint_base)
{
  if ((generation + 1) % para.output_interval == 0) {
    int index = para.num_types * para.population_size + best_index;
    TrainingReport report = {generation, select_batch(generation),
                             loss_total, fitness_L1[index], fitness_L2[index], elite, ""};
    if (!checkpoint_base.empty()) {
      report.checkpoint = checkpoint_base + ".txt";
    }
    potential.report_error(report);
  }
  if (para.predict_interval > 0 && (generation + 1) % para.predict_interval == 0) {
    if ((generation + 1) % para.output_interval == 0) {
      predict(elite);
    } else {
      std::vector<float> prediction_parameters(elite, elite + para.number_of_variables);
      potential.apply_prediction_energy_bias(select_batch(generation), best_index, prediction_parameters.data());
      predict(prediction_parameters.data());
    }
  }
}

void Fitness::predict(float* elite)
{
  potential.predict(elite);
}

void Fitness::report_alternative(Parameters& para, int generation, float* values, const char* filename)
{
  TrainingReport report = {generation, select_batch(generation), 0.0f, 0.0f, 0.0f, values, "", filename};
  potential.report_error(report);
}

void Fitness::read_device_best(const Parameters& para, int best, double& total)
{
  const size_t base = size_t(para.num_types) * para.population_size;
  gpu_fitness_total->copy_to_host(&total, 1, base);
  const size_t i = base + best;
  gpu_fitness_L1->copy_to_host(&fitness_L1[i], 1, i);
  gpu_fitness_L2->copy_to_host(&fitness_L2[i], 1, i);
}
