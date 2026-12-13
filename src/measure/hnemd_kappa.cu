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
Calculate the thermal conductivity using the HNEMD method.
Reference:
[1] Z. Fan, H. Dong, A. Harju, T. Ala-Nissila, Homogeneous nonequilibrium
molecular dynamics method for heat transport and spectral decomposition
with many-body potentials, Phys. Rev. B 99, 064308 (2019).
------------------------------------------------------------------------------*/

#include "compute_heat.cuh"
#include "hnemd_kappa.cuh"
#include "hnemd_force.cuh"
#include "utilities/common.cuh"
#include "utilities/batch_diagnostics.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/read_file.cuh"
#include <vector>

#define NUM_OF_HEAT_COMPONENTS 5
#define FILE_NAME_LENGTH 200

void HNEMD::pre_run(
  const int number_of_steps,
  const double time_step,
  Integrate& integrate,
  std::vector<Group>& group,
  Atom& atom,
  Box& box,
  Force& force)
{
  if (!compute)
    return;
  if (box.hnemd_batch) {
    int max_atoms = 0;
    for (int lane = 0; lane < box.batch_count; ++lane) {
      int n = get_lane_size_host(box, lane, atom.number_of_atoms);
      if (n > max_atoms) max_atoms = n;
    }
    batch_blocks_ = (max_atoms + 127) / 128;
    const int blocks = batch_blocks_;
    heat_all.resize(box.batch_count * NUM_OF_HEAT_COMPONENTS);
    heat_blocks_.resize(box.batch_count * NUM_OF_HEAT_COMPONENTS * blocks);
    force_sum_.resize(3 * box.batch_count * (1 + blocks));
    if (!atom.hnemd_lanes.empty()) {
      std::vector<double> fields(box.batch_count);
      std::vector<int> axes(box.batch_count);
      std::vector<int> intervals(box.batch_count);
      lane_magnitudes_.resize(box.batch_count);
      next_output_ = 0;
      uniform_interval_ = atom.hnemd_lanes[0].output_interval;
      for (int lane = 0; lane < box.batch_count; ++lane) {
        const auto& settings = atom.hnemd_lanes[lane];
        axes[lane] = settings.fe_x != 0.0 ? 0 : (settings.fe_y != 0.0 ? 1 : 2);
        fields[lane] = axes[lane] == 0 ? settings.fe_x : (axes[lane] == 1 ? settings.fe_y : settings.fe_z);
        lane_magnitudes_[lane] = fabs(fields[lane]);
        intervals[lane] = settings.output_interval;
        if (intervals[lane] != uniform_interval_) uniform_interval_ = 0;
        if (intervals[lane] <= number_of_steps && (next_output_ == 0 || intervals[lane] < next_output_))
          next_output_ = intervals[lane];
      }
      lane_fields_.resize(fields.size());
      lane_fields_.copy_from_host(fields.data());
      lane_axes_.resize(axes.size());
      lane_axes_.copy_from_host(axes.data());
      if (!uniform_interval_) {
        lane_intervals_.resize(intervals.size());
        lane_intervals_.copy_from_host(intervals.data());
      }
    } else {
      fe = fe_x; // The legacy batch input supplies one positive magnitude for all three axes.
      printf("HNEMD drives +x, +y, +z at %g /A; appending to kappa_x.out, kappa_y.out, kappa_z.out.\n", fe);
    }
  } else {
    heat_all.resize(NUM_OF_HEAT_COMPONENTS * output_interval);
    atom.heat_per_atom.resize(atom.number_of_atoms * 5);
    force_sum_.resize(3);
  }
}

void HNEMD::setup_force(
  double time_step, Integrate& integrate, std::vector<Group>& group,
  Atom& atom, Box& box, Force& force)
{
  // The first velocity-Verlet half kick needs the driven force at the initial positions.
  post_force(0, time_step, integrate, group, atom, box, force);
}

void HNEMD::post_force(
  const int step,
  const double time_step,
  Integrate& integrate,
  std::vector<Group>& group,
  Atom& atom,
  Box& box,
  Force& force)
{
  if (!compute)
    return;

  apply_hnemd_force(
    atom.number_of_atoms,
    fe_x,
    fe_y,
    fe_z,
    atom.virial_per_atom,
    atom.force_per_atom,
    force_sum_,
    box.hnemd_batch ? box.batch_count : 1,
    box.hnemd_batch ? &box : nullptr,
    box.hnemd_batch ? batch_blocks_ : 0,
    atom.hnemd_lanes.empty() ? nullptr : lane_fields_.data(),
    atom.hnemd_lanes.empty() ? nullptr : lane_axes_.data());
}

static __global__ void
gpu_sum_heat(const int N, const int step, const double* g_heat, double* g_heat_sum)
{
  // <<<5, 1024>>>
  const int tid = threadIdx.x;
  const int bid = blockIdx.x;
  const int number_of_batches = (N - 1) / 1024 + 1;
  __shared__ double s_data[1024];
  s_data[tid] = 0.0;
  for (int batch = 0; batch < number_of_batches; ++batch) {
    const int n = tid + batch * 1024;
    if (n < N) {
      s_data[tid] += g_heat[n + N * bid];
    }
  }
  __syncthreads();


  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (tid < offset) {
      s_data[tid] += s_data[tid + offset];
    }
    __syncthreads();
  }

  if (tid == 0) {
    g_heat_sum[step * NUM_OF_HEAT_COMPONENTS + bid] = s_data[0];
  }
}

static __global__ void gpu_batch_heat_blocks(
  int N, Box box, int blocks, int step, bool first_sample, const int* intervals,
  const double* virial, const double* velocity, double* partial)
{
  int lane = blockIdx.y;
  int atom = blockIdx.x * blockDim.x + threadIdx.x;
  int begin = get_lane_begin(box, lane, N);
  int lane_atoms = get_lane_end(box, lane, N) - begin;
  int i = begin + atom;
  __shared__ double values[5][128];
  double j[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
  if (atom < lane_atoms) {
    double vx = velocity[i], vy = velocity[N + i], vz = velocity[2 * N + i];
    j[0] = virial[i] * vx + virial[3 * N + i] * vy;
    j[1] = virial[4 * N + i] * vz;
    j[2] = virial[6 * N + i] * vx + virial[N + i] * vy;
    j[3] = virial[5 * N + i] * vz;
    j[4] = virial[7 * N + i] * vx + virial[8 * N + i] * vy + virial[2 * N + i] * vz;
  }
  for (int c = 0; c < 5; ++c) values[c][threadIdx.x] = j[c];
  __syncthreads();
  for (int offset = 64; offset > 0; offset /= 2) {
    if (threadIdx.x < offset) {
      for (int c = 0; c < 5; ++c) values[c][threadIdx.x] += values[c][threadIdx.x + offset];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    // Each block owns its window sums; the first step replaces the preceding window.
    const bool first = intervals ? step % intervals[lane] == 0 : first_sample;
    for (int c = 0; c < 5; ++c) {
      const int index = (lane * 5 + c) * blocks + blockIdx.x;
      partial[index] = first ? values[c][0] : partial[index] + values[c][0];
    }
  }
}

static __global__ void gpu_sum_batch_heat_window(int blocks, const double* partial, double* sums)
{
  int index = blockIdx.x;
  __shared__ double values[128];
  double value = 0.0;
  for (int i = threadIdx.x; i < blocks; i += blockDim.x) value += partial[index * blocks + i];
  values[threadIdx.x] = value;
  __syncthreads();
  for (int offset = 64; offset > 0; offset /= 2) {
    if (threadIdx.x < offset) values[threadIdx.x] += values[threadIdx.x + offset];
    __syncthreads();
  }
  if (threadIdx.x == 0) sums[index] = values[0];
}

void HNEMD::end_of_step(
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
  if (!compute)
    return;
  const int output_flag = ((step + 1) % output_interval == 0);
  const int absolute_step = step;
  step %= output_interval;

  const int N = atom.number_of_atoms;

  if (box.hnemd_batch) {
    const int blocks = batch_blocks_;
    gpu_batch_heat_blocks<<<dim3(blocks, box.batch_count), 128>>>(
      N, box, blocks, absolute_step,
      (atom.hnemd_lanes.empty() || uniform_interval_) &&
        absolute_step % (atom.hnemd_lanes.empty() ? output_interval : uniform_interval_) == 0,
      !atom.hnemd_lanes.empty() && !uniform_interval_ ? lane_intervals_.data() : nullptr,
      atom.virial_per_atom.data(), atom.velocity_per_atom.data(), heat_blocks_.data());
    GPU_CHECK_KERNEL
    if (atom.hnemd_lanes.empty() ? output_flag : absolute_step + 1 == next_output_) {
      gpu_sum_batch_heat_window<<<NUM_OF_HEAT_COMPONENTS * box.batch_count, 128>>>(blocks, heat_blocks_.data(), heat_all.data());
      GPU_CHECK_KERNEL
      std::vector<double> heat_cpu(box.batch_count * NUM_OF_HEAT_COMPONENTS);
      heat_all.copy_to_host(heat_cpu.data());
      for (int lane = 0; lane < box.batch_count; ++lane) {
        int interval = output_interval;
        double magnitude = fe;
        if (!atom.hnemd_lanes.empty()) {
          interval = atom.hnemd_lanes[lane].output_interval;
          if ((absolute_step + 1) % interval != 0) continue;
          magnitude = lane_magnitudes_[lane];
        }
        const double factor = KAPPA_UNIT_CONVERSION / interval /
          (get_lane_box_host(box, lane).get_volume() * temperature * magnitude);
        const std::string filename = hnemd_output_path(atom.batch_outputs[lane], "kappa");
        FILE* fid = my_fopen(filename.c_str(), "a");
        for (int n = 0; n < NUM_OF_HEAT_COMPONENTS; ++n) {
          fprintf(fid, "%25.15f", heat_cpu[lane * NUM_OF_HEAT_COMPONENTS + n] * factor);
        }
        fprintf(fid, "\n");
        int write_error = ferror(fid);
        if (fclose(fid) != 0 || write_error) PRINT_INPUT_ERROR("Cannot write HNEMD output file.\n");
      }
      if (!atom.hnemd_lanes.empty()) {
        next_output_ = 0;
        for (const auto& settings : atom.hnemd_lanes) {
          const int remaining = number_of_steps - (absolute_step + 1);
          const int delta = settings.output_interval - (absolute_step + 1) % settings.output_interval;
          if (delta <= remaining && (next_output_ == 0 || absolute_step + 1 + delta < next_output_))
            next_output_ = absolute_step + 1 + delta;
        }
      }
    }
    return;
  }

  compute_heat(atom.virial_per_atom, atom.velocity_per_atom, atom.heat_per_atom);

  gpu_sum_heat<<<NUM_OF_HEAT_COMPONENTS, 1024>>>(N, step, atom.heat_per_atom.data(), heat_all.data());
  GPU_CHECK_KERNEL

  if (output_flag) {
    const int num = NUM_OF_HEAT_COMPONENTS * output_interval;
    std::vector<double> heat_cpu(num);
    heat_all.copy_to_host(heat_cpu.data());
    double kappa[NUM_OF_HEAT_COMPONENTS];
    for (int n = 0; n < NUM_OF_HEAT_COMPONENTS; n++) {
      kappa[n] = 0.0;
    }
    for (int m = 0; m < output_interval; m++) {
      for (int n = 0; n < NUM_OF_HEAT_COMPONENTS; n++) {
        kappa[n] += heat_cpu[m * NUM_OF_HEAT_COMPONENTS + n];
      }
    }
    double factor = KAPPA_UNIT_CONVERSION / output_interval;
    factor /= (box.get_volume() * temperature * fe);

    FILE* fid = fopen("kappa.out", "a");
    for (int n = 0; n < NUM_OF_HEAT_COMPONENTS; n++) {
      fprintf(fid, "%25.15f", kappa[n] * factor);
    }
    fprintf(fid, "\n");
    fflush(fid);
    fclose(fid);
  }
}

void HNEMD::post_run(
  Atom& atom,
  Box& box,
  Integrate& integrate,
  const int number_of_steps,
  const double time_step,
  const double temperature) { compute = 0; }

HNEMD::HNEMD(const std::vector<std::string>& tokens)
{
  parse(tokens);
  action_name = "compute_hnemd";
}

void HNEMD::parse(const std::vector<std::string>& tokens)
{
  const int num_param = tokens.size();
  compute = 1;

  printf("Compute thermal conductivity using the HNEMD method.\n");

  if (num_param != 5) {
    PRINT_INPUT_ERROR("compute_hnemd should have 4 parameters.\n");
  }

  if (!is_valid_int(tokens[1], &output_interval)) {
    PRINT_INPUT_ERROR("output_interval for HNEMD should be an integer number.\n");
  }
  printf("    output_interval = %d\n", output_interval);
  if (output_interval < 1) {
    PRINT_INPUT_ERROR("output_interval for HNEMD should be larger than 0.\n");
  }
  if (!is_valid_real(tokens[2], &fe_x)) {
    PRINT_INPUT_ERROR("fe_x for HNEMD should be a real number.\n");
  }
  printf("    fe_x = %g /A\n", fe_x);
  if (!is_valid_real(tokens[3], &fe_y)) {
    PRINT_INPUT_ERROR("fe_y for HNEMD should be a real number.\n");
  }
  printf("    fe_y = %g /A\n", fe_y);
  if (!is_valid_real(tokens[4], &fe_z)) {
    PRINT_INPUT_ERROR("fe_z for HNEMD should be a real number.\n");
  }
  printf("    fe_z = %g /A\n", fe_z);

  // magnitude of the vector
  fe = fe_x * fe_x;
  fe += fe_y * fe_y;
  fe += fe_z * fe_z;
  fe = sqrt(fe);
}
