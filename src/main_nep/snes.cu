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
Use the separable natural evolution strategy (SNES) to fit potential parameters.

Reference:

T. Schaul, T. Glasmachers, and J. Schmidhuber,
High Dimensions and Heavy Tails for Natural Evolution Strategies,
https://doi.org/10.1145/2001576.2001692
------------------------------------------------------------------------------*/

#include "fitness.cuh"
#include "potential.cuh"
#include "parameters.cuh"
#include "snes.cuh"
#include "qnep_profile.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include <chrono>
#include <algorithm>
#include <cmath>
#include <cstring>

static __global__ void initialize_curand_states(gpurandState* state, int N, int seed)
{
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < N) {
    gpurand_init(seed, n, 0, &state[n]);
  }
}

SNES::SNES(Parameters& para, Potential& potential) : potential(potential)
{
  maximum_generation = para.maximum_generation;
  number_of_variables = para.number_of_variables;
  population_size = para.population_size;
  eta_mu = para.eta_mu;
  antithetic = para.snes_antithetic;
  output_mean_ema = para.output_mean_ema != 0;
  ema_beta = para.ema_beta;
  const int N = population_size * number_of_variables;
  int num = number_of_variables / para.num_types;
  eta_sigma = (3.0f + std::log(num * 1.0f)) / (5.0f * sqrt(num * 1.0f)) / 2.0f;
  fitness_total.resize(population_size * (para.num_types + 1));
  index.resize(population_size * (para.num_types + 1));
  population.resize(N);
  mu.resize(number_of_variables);
  sigma.resize(number_of_variables);
  utility.resize(population_size);
  initialize_rng(para.seed);

  gpuSetDevice(0); // normally use GPU-0
  gpu_type_of_variable.resize(number_of_variables);
  gpu_index.resize(population_size * (para.num_types + 1));
  gpu_utility.resize(population_size);
  gpu_sigma.resize(number_of_variables);
  gpu_mu.resize(number_of_variables);
  gpu_s.resize(N);
  gpu_population.resize(N);
  curand_states.resize(N);
  initialize_curand_states<<<(N - 1) / 128 + 1, 128>>>(
    curand_states.data(), N, para.seed >= 0 ? para.seed : 1234567);
  GPU_CHECK_KERNEL

  potential.initialize_parameters(rng, mu, sigma);
  gpuSetDevice(0); // normally use GPU-0
  gpu_mu.copy_from_host(mu.data());
  if (output_mean_ema) {
    gpu_ema_mu.resize(number_of_variables);
    gpu_ema_mu.copy_from_host(mu.data());
  }
  gpu_sigma.copy_from_host(sigma.data());

  calculate_utility();
  gpu_utility.copy_from_host(utility.data());
  potential.parameter_groups(type_of_variable);
  gpu_type_of_variable.copy_from_host(type_of_variable.data());
}

void SNES::initialize_rng(const int seed)
{
  if (seed >= 0) {
    rng = std::mt19937(seed);
    return;
  }
#ifdef DEBUG
  rng = std::mt19937(12345678);
#else
  rng = std::mt19937(std::chrono::system_clock::now().time_since_epoch().count());
#endif
};

void SNES::calculate_utility()
{
  float utility_sum = 0.0f;
  for (int n = 0; n < population_size; ++n) {
    utility[n] = std::max(0.0f, std::log(population_size * 0.5f + 1.0f) - std::log(n + 1.0f));
    utility_sum += utility[n];
  }
  for (int n = 0; n < population_size; ++n) {
    utility[n] = utility[n] / utility_sum - 1.0f / population_size;
  }
}

static __global__ void gpu_sort_population(int population, double* values, int* indices)
{
  const int base = blockIdx.x * population;
  for (int i = 0; i < population; ++i) indices[base + i] = i;
  for (int i = 1; i < population; ++i) {
    const double key = values[base + i];
    int j = i - 1;
    while (j >= 0 && ((isnan(values[base + j]) && !isnan(key)) || values[base + j] > key)) {
      values[base + j + 1] = values[base + j];
      indices[base + j + 1] = indices[base + j];
      --j;
    }
    values[base + j + 1] = key;
    indices[base + j + 1] = i;
  }
}

void SNES::run(Parameters& para, Fitness* fitness_function)
{
  print_line_1();
  printf("Started training.\n");
  print_line_2();

  fitness_function->print_training_header();
  potential.prepare_training();

  const char* cmp_nep = std::getenv("GPUMD_NEP_COMPARE");
  const char* cmp_qnep = std::getenv("GPUMD_QNEP_COMPARE");
  const bool compare_mode = (cmp_nep && std::strcmp(cmp_nep, "1") == 0) ||
                            (cmp_qnep && std::strcmp(cmp_qnep, "1") == 0);
  const int num_batches = fitness_function->get_num_batches();
  int frozen_c_interval = (num_batches <= 1) ? 20 : (compare_mode ? 1 : 10);
  if (const char* env = std::getenv("GPUMD_NEP_FROZEN_C_INTERVAL")) {
    frozen_c_interval = std::atoi(env);
  }
  if (num_batches > 1 && frozen_c_interval > 1 && !compare_mode) {
    fitness_function->set_batch_dwell(frozen_c_interval);
  }
  const bool profile_enabled = QnepProfile::instance().is_enabled();
  const int cold_batch = profile_enabled && maximum_generation > 0 ? fitness_function->select_batch(0) : -1;
  bool warm_sampled = false;
  unsigned long long c_version = 1;
  for (int n = 0; n < maximum_generation; ++n) {
    const int frozen_c_start = (n > 0) ? potential.frozen_descriptor_start_index() : -1;
    const bool freeze_c = (frozen_c_start > 0 && frozen_c_interval > 1 && (n % frozen_c_interval != 0));
    const int active_vars = freeze_c ? frozen_c_start : number_of_variables;
    const bool sample = profile_enabled &&
      (n == 0 || (!warm_sampled && fitness_function->select_batch(n) == cold_batch && potential.profile_batch_ready(cold_batch)));
    if (sample) {
      QnepProfile::instance().begin_generation();
      if (n > 0) warm_sampled = true;
    }
    if (sample) CHECK(gpuSetDevice(0));
    { QnepProfileScope profile_population("population"); create_population(active_vars); }
    potential.set_population_mean(gpu_mu.data());
    potential.set_frozen_descriptor_step(freeze_c, c_version);
    fitness_function->compute(
      n,
      para,
      population.data(),
      gpu_population.data(),
      gpu_type_of_variable.data(),
      fitness_total.data());

    if (sample) QnepProfile::instance().pause();
    if (fitness_function->uses_device_fitness()) {
      gpu_sort_population<<<para.num_types + 1, 1>>>(population_size,
        fitness_function->device_fitness_total(), gpu_index.data());
      GPU_CHECK_KERNEL
    } else sort_population(para);

    const bool compare_update_requested = !fitness_function->comparison_index().empty();
    if (compare_update_requested) {
      CHECK(gpuSetDevice(0));
      if (!gpu_compare_mu.size()) {
        gpu_compare_mu.resize(number_of_variables); gpu_compare_sigma.resize(number_of_variables);
        gpu_compare_index.resize(fitness_function->comparison_index().size());
      }
      gpu_compare_mu.copy_from_device(gpu_mu.data()); gpu_compare_sigma.copy_from_device(gpu_sigma.data());
      gpu_compare_index.copy_from_host(fitness_function->comparison_index().data());
    }

    std::string checkpoint_base;
    if (0 == (n + 1) % para.save_potential) {
      fitness_function->get_save_potential_label(para, n, checkpoint_base);
    }

    int best_index = index[para.num_types * population_size];
    const bool reporting = (n + 1) % para.output_interval == 0 ||
      (para.predict_interval > 0 && (n + 1) % para.predict_interval == 0);
    if (fitness_function->uses_device_fitness() && reporting) {
      CHECK(gpuSetDevice(0));
      gpu_index.copy_to_host(&best_index, 1, para.num_types * population_size);
      fitness_function->read_device_best(para, best_index, fitness_total[para.num_types * population_size]);
    }
    if (potential.supports_device_population() && reporting) {
      CHECK(gpuSetDevice(0));
      gpu_population.copy_to_host(population.data() + number_of_variables * best_index,
        number_of_variables, number_of_variables * best_index);
    }
    if (reporting) fitness_function->report_error(
      para,
      n,
      fitness_total[para.num_types * population_size + 0], // already sorted, hence 0
      best_index,
      population.data() + number_of_variables * best_index,
      checkpoint_base);

    if (output_mean_ema && (n + 1) % para.output_interval == 0) {
      std::vector<float> copy(number_of_variables);
      CHECK(gpuSetDevice(0));
      gpu_mu.copy_to_host(copy.data());
      fitness_function->report_alternative(para, n, copy.data(), "nep_mean.txt");
      CHECK(gpuSetDevice(0));
      gpu_ema_mu.copy_to_host(copy.data());
      fitness_function->report_alternative(para, n, copy.data(), "nep_ema.txt");
    }

    if (sample) QnepProfile::instance().resume();
    if (QnepProfile::instance().is_active()) CHECK(gpuSetDevice(0));
    {
      QnepProfileScope profile_update("snes_update");
      update_mu_and_sigma(fitness_function->uses_device_fitness(), active_vars);
    }
    if (!freeze_c) ++c_version;
    if (compare_update_requested) {
      if (sample) QnepProfile::instance().pause();
      compare_update(fitness_function->comparison_index(), n + 1, active_vars);
      if (sample) QnepProfile::instance().resume();
    }
    if (sample) QnepProfile::instance().finish(n == 0 ? "cold" : "warm", n + 1, cold_batch);
    if (0 == (n + 1) % para.output_interval) {
      const char* filename = "nep.restart";
      output_mu_and_sigma(para, filename, true);
    }
    // Optionally save the nep.restart file at the same time as save_potential
    if (!checkpoint_base.empty() && para.save_potential_restart) {
      const std::string restart_file = checkpoint_base + ".restart";
      output_mu_and_sigma(para, restart_file.c_str());
    }
  }
  if (profile_enabled && maximum_generation > 0 && !warm_sampled)
    printf("qNEP profile: no ready warm batch before training ended\n");
}

static __global__ void gpu_create_population(
  const int N,
  const int number_of_variables,
  const int active_vars,
  const float* g_mu,
  const float* g_sigma,
  gpurandState* g_state,
  float* g_s,
  float* g_population)
{
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < N) {
    int v = n % number_of_variables;
    if (v >= active_vars) {
      g_s[n] = 0.0f;
      g_population[n] = g_mu[v];
      return;
    }
    gpurandState state = g_state[n];
    float s = gpurand_normal(&state);
    g_s[n] = s;
    g_population[n] = g_sigma[v] * s + g_mu[v];
    g_state[n] = state;
  }
}

static __global__ void gpu_create_antithetic_population(
  int variables, int active_vars, int paired, int population_size, const float* mu, const float* sigma,
  gpurandState* states, float* samples, float* population)
{
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= variables * population_size) return;
  int candidate = n / variables;
  if (candidate < paired && (candidate & 1)) return;
  int v = n % variables;
  if (v >= active_vars) {
    samples[n] = 0.0f;
    population[n] = mu[v];
    if (candidate < paired) {
      samples[n + variables] = 0.0f;
      population[n + variables] = mu[v];
    }
    return;
  }
  gpurandState state = states[n];
  float s = gpurand_normal(&state);
  states[n] = state;
  samples[n] = s;
  population[n] = mu[v] + sigma[v] * s;
  if (candidate < paired) {
    samples[n + variables] = -s;
    population[n + variables] = mu[v] - sigma[v] * s;
  }
}

void SNES::create_population(int active_vars)
{
  gpuSetDevice(0); // normally use GPU-0
  const int eff_active = (active_vars >= 0 && active_vars <= number_of_variables)
    ? active_vars : number_of_variables;
  const int N = population_size * number_of_variables;
  if (antithetic == 0) {
    gpu_create_population<<<(N - 1) / 128 + 1, 128>>>(
      N,
      number_of_variables,
      eff_active,
      gpu_mu.data(),
      gpu_sigma.data(),
      curand_states.data(),
      gpu_s.data(),
      gpu_population.data());
  } else {
    const int paired = antithetic == 2 ? (population_size / 2) * 2 : (population_size / 4) * 2;
    gpu_create_antithetic_population<<<(N - 1) / 128 + 1, 128>>>(
      number_of_variables, eff_active, paired, population_size, gpu_mu.data(), gpu_sigma.data(),
      curand_states.data(), gpu_s.data(), gpu_population.data());
  }
  GPU_CHECK_KERNEL
  if (!potential.supports_device_population()) gpu_population.copy_to_host(population.data());
}

static void insertion_sort(double array[], int index[], int n)
{
  for (int i = 1; i < n; i++) {
    double key = array[i];
    int j = i - 1;
    while (j >= 0 && array[j] > key) {
      array[j + 1] = array[j];
      index[j + 1] = index[j];
      --j;
    }
    array[j + 1] = key;
    index[j + 1] = i;
  }
}

void SNES::sort_population(Parameters& para)
{
  for (int t = 0; t < para.num_types + 1; ++t) {
    for (int n = 0; n < population_size; ++n) {
      index[t * population_size + n] = n;
    }

    insertion_sort(
      fitness_total.data() + t * population_size,
      index.data() + t * population_size,
      population_size);
  }
}

static __global__ void gpu_update_mu_and_sigma(
  const int population_size,
  const int number_of_variables,
  const int active_vars,
  const float eta_sigma,
  const float eta_mu,
  const int* g_type_of_variable,
  const int* g_index,
  const float* g_utility,
  const float* g_s,
  float* g_mu,
  float* g_sigma)
{
  const int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v < active_vars) {
    const int type = g_type_of_variable[v];
    float gradient_mu = 0.0f, gradient_sigma = 0.0f;
    for (int p = 0; p < population_size; ++p) {
      const int pv = g_index[type * population_size + p] * number_of_variables + v;
      const float utility = g_utility[p];
      const float s = g_s[pv];
      gradient_mu += s * utility;
      gradient_sigma += (s * s - 1.0f) * utility;
    }
    const float sigma = g_sigma[v];
    if (eta_mu == 1.0f) {
      g_mu[v] += sigma * gradient_mu;
    } else {
      g_mu[v] += sigma * (eta_mu * gradient_mu);
    }
    g_sigma[v] = fminf(sigma * exp(eta_sigma * gradient_sigma), 1.0f);
  }
}

static __global__ void gpu_update_ema(int n, float beta, const float* mu, float* ema)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) ema[i] = beta * ema[i] + (1.0f - beta) * mu[i];
}

void SNES::update_mu_and_sigma(bool device_index, int active_vars)
{
  gpuSetDevice(0); // normally use GPU-0
  const int eff_active = (active_vars >= 0 && active_vars <= number_of_variables)
    ? active_vars : number_of_variables;
  if (!device_index) gpu_index.copy_from_host(index.data());
  if (eff_active > 0) {
    gpu_update_mu_and_sigma<<<(eff_active - 1) / 128 + 1, 128>>>(
      population_size,
      number_of_variables,
      eff_active,
      eta_sigma,
      eta_mu,
      gpu_type_of_variable.data(),
      gpu_index.data(),
      gpu_utility.data(),
      gpu_s.data(),
      gpu_mu.data(),
      gpu_sigma.data());
    GPU_CHECK_KERNEL;
  }
  if (output_mean_ema) {
    gpu_update_ema<<<(number_of_variables - 1) / 128 + 1, 128>>>(
      number_of_variables, ema_beta, gpu_mu.data(), gpu_ema_mu.data());
    GPU_CHECK_KERNEL;
  }
}

void SNES::compare_update(const std::vector<int>& reference_index, int generation, int active_vars)
{
  const int eff_active = (active_vars >= 0 && active_vars <= number_of_variables)
    ? active_vars : number_of_variables;
  std::vector<int> actual(reference_index.size());
  gpu_index.copy_to_host(actual.data(), actual.size());
  printf("qNEP actual ranking compare: generation=%d\n", generation);
  for (int group = 0; group < int(actual.size()) / population_size; ++group) {
    const int start = group * population_size;
    int changed = 0;
    for (int p = 0; p < population_size; ++p) changed += actual[start + p] != reference_index[start + p];
    printf("  group=%d ranking_changed=%d best_optimized=%d best_legacy=%d\n",
      group, changed, actual[start], reference_index[start]);
  }
  if (eff_active > 0) {
    gpu_update_mu_and_sigma<<<(eff_active - 1) / 128 + 1, 128>>>(
      population_size, number_of_variables, eff_active, eta_sigma, eta_mu, gpu_type_of_variable.data(),
      gpu_compare_index.data(), gpu_utility.data(), gpu_s.data(), gpu_compare_mu.data(), gpu_compare_sigma.data());
    GPU_CHECK_KERNEL
  }
  std::vector<float> mu_actual(number_of_variables), mu_reference(number_of_variables),
    sigma_actual(number_of_variables), sigma_reference(number_of_variables);
  gpu_mu.copy_to_host(mu_actual.data()); gpu_sigma.copy_to_host(sigma_actual.data());
  gpu_compare_mu.copy_to_host(mu_reference.data()); gpu_compare_sigma.copy_to_host(sigma_reference.data());
  double mu_error = 0.0, sigma_error = 0.0;
  int nonfinite = 0;
  for (int i = 0; i < number_of_variables; ++i) {
    if (!std::isfinite(mu_actual[i]) || !std::isfinite(mu_reference[i]) ||
        !std::isfinite(sigma_actual[i]) || !std::isfinite(sigma_reference[i])) { ++nonfinite; continue; }
    mu_error = std::max(mu_error, std::abs(double(mu_actual[i]) - mu_reference[i]));
    sigma_error = std::max(sigma_error, std::abs(double(sigma_actual[i]) - sigma_reference[i]));
  }
  printf("  SNES update max_abs_mu=%.9g max_abs_sigma=%.9g nonfinite=%d\n", mu_error, sigma_error, nonfinite);
}

void SNES::output_mu_and_sigma(Parameters& para, const char* filename, bool log_sigma)
{
  gpuSetDevice(0); // normally use GPU-0
  gpu_mu.copy_to_host(mu.data());
  gpu_sigma.copy_to_host(sigma.data());
  const char* names[] = {"ANN", "descriptor c", "charge output"};
  for (int group = 0; log_sigma && group < 3; ++group) {
    double sum = 0.0;
    float lo = 1.0f, hi = 0.0f;
    int count = 0;
    for (int i = 0; i < number_of_variables; ++i) {
      if (para.sigma_groups[i] != group) continue;
      sum += sigma[i];
      lo = std::min(lo, sigma[i]);
      hi = std::max(hi, sigma[i]);
      ++count;
    }
    if (count) printf("sigma %s: mean %.7g min %.7g max %.7g\n", names[group], sum / count, lo, hi);
  }
  potential.write_restart(filename, mu, sigma);
}
