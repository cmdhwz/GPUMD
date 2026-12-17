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
#include "force/force.cuh"
#include <algorithm>
#include "hnemd_kappa.cuh"
#include "shc.cuh"
#include "hnemd_force.cuh"
#include "integrate/integrate.cuh"
#include "utilities/common.cuh"
#include "utilities/batch_diagnostics.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/read_file.cuh"
#include <vector>

#define NUM_OF_HEAT_COMPONENTS 5
constexpr int full_components = NUM_OF_HEAT_COMPONENTS + 6;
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
  if (box.hnemd_batch || full_current) {
    if (full_current) {
      time_step_fs_ = time_step * TIME_UNIT_CONVERSION;
      if (integrate.get_type() != EnsembleType::NVT_NHC ||
          integrate.get_temperature1() != integrate.get_temperature2() || !(integrate.get_temperature1() > 0))
        PRINT_INPUT_ERROR("hnemd_terms on requires constant-temperature nvt_nhc.");
      std::vector<double> inverse_mass(box.batch_count);
      for (int lane = 0; lane < box.batch_count; ++lane) {
        const int start = get_lane_begin_host(box, lane, atom.number_of_atoms);
        const int count = get_lane_size_host(box, lane, atom.number_of_atoms);
        double mass = 0.0;
        for (int i = start; i < start + count; ++i) mass += atom.cpu_mass[i];
        inverse_mass[lane] = count / mass;
      }
      inverse_mean_mass_.resize(box.batch_count);
      inverse_mean_mass_.copy_from_host(inverse_mass.data());
      printf("Full HNEMD thermal drive: kappa files contain W, kappa_terms files contain K, U, W and total.\n");
    }
    int max_atoms = 0;
    for (int lane = 0; lane < box.batch_count; ++lane) {
      int n = get_lane_size_host(box, lane, atom.number_of_atoms);
      if (n > max_atoms) max_atoms = n;
    }
    batch_blocks_ = (max_atoms + 127) / 128;
    const int blocks = batch_blocks_;
    const int components = full_current ? full_components : NUM_OF_HEAT_COMPONENTS;
    const int tiles = box.hnemd_batch ? atom.hnemd_step.tiles.total : (max_atoms + 255) / 256;
    heat_blocks_.resize(size_t(2) * tiles * components);
    force_sum_.resize(size_t(3) * (box.batch_count + (box.hnemd_batch ? 2 * tiles : blocks)));
    if (!atom.hnemd_lanes.empty() || !box.hnemd_batch) {
      HnemdLane ordinary{};
      if (!box.hnemd_batch) {
        if (!std::isfinite(fe) || (fe_x != 0) + (fe_y != 0) + (fe_z != 0) != 1)
          PRINT_INPUT_ERROR("hnemd_terms on requires one nonzero driving field component.");
        ordinary.fe_x = fe_x;
        ordinary.fe_y = fe_y;
        ordinary.fe_z = fe_z;
        ordinary.output_interval = output_interval;
      }
      std::vector<int> axes(box.batch_count);
      std::vector<int> intervals(box.batch_count);
      signed_fields_.resize(box.batch_count);
      next_output_ = 0;
      uniform_interval_ = box.hnemd_batch ? atom.hnemd_lanes[0].output_interval : output_interval;
      for (int lane = 0; lane < box.batch_count; ++lane) {
        const auto& settings = box.hnemd_batch ? atom.hnemd_lanes[lane] : ordinary;
        axes[lane] = settings.fe_x != 0.0 ? 0 : (settings.fe_y != 0.0 ? 1 : 2);
        signed_fields_[lane] = axes[lane] == 0 ? settings.fe_x : (axes[lane] == 1 ? settings.fe_y : settings.fe_z);
        intervals[lane] = settings.output_interval;
        if (intervals[lane] != uniform_interval_) uniform_interval_ = 0;
        if (intervals[lane] <= number_of_steps && (next_output_ == 0 || intervals[lane] < next_output_))
          next_output_ = intervals[lane];
      }
      output_interval = *std::min_element(intervals.begin(), intervals.end());
      lane_fields_.resize(signed_fields_.size());
      lane_fields_.copy_from_host(signed_fields_.data());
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
    // Flush on multiples of the shortest period. No lane can wrap twice between flushes.
    buffer_rows_ = box.hnemd_batch ? std::max(1, std::min(32, number_of_steps / output_interval)) : 1;
    flushed_step_ = 0;
    heat_all.resize(size_t(box.batch_count) * components * buffer_rows_);
    heat_all.fill(0.0);
    heat_cpu_.resize(heat_all.size());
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

  HnemdEnergyDrive energy;
  if (full_current) {
    energy.mass = atom.mass.data();
    energy.velocity = atom.velocity_per_atom.data();
    energy.potential = atom.potential_per_atom.data();
    energy.inverse_mean_mass = inverse_mean_mass_.data();
    energy.kT = K_B * integrate.get_temperature1();
  }
  if (box.hnemd_batch) {
    energy.wpe = force.hnemd_wpe_lanes();
    energy.tiles = atom.hnemd_step.tiles;
    // Only setup_force needs an immediate projection. Later kicks do it in Verlet.
    energy.defer_correction = atom.hnemd_step.mean_force != nullptr;
    atom.hnemd_step.mean_force = force_sum_.data();
    atom.hnemd_step.inverse_mean_mass = energy.inverse_mean_mass;
  }
  apply_hnemd_force(
    atom.number_of_atoms,
    fe_x,
    fe_y,
    fe_z,
    atom.virial_per_atom,
    atom.force_per_atom,
    force_sum_,
    box.hnemd_batch ? box.batch_count : 1,
    (box.hnemd_batch || full_current) ? &box : nullptr,
    batch_blocks_,
    signed_fields_.empty() ? nullptr : lane_fields_.data(),
    signed_fields_.empty() ? nullptr : lane_axes_.data(),
    energy);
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

template <int components>
static __global__ void gpu_batch_heat_blocks(
  int N, Box box, HnemdStep state, int step, bool first_sample, const int* intervals,
  const WpeBatchPointers* wpe, const double* virial, double* velocity, const double* mass,
  const double* potential, double* partial, ShcLaneFrame shc)
{
  const int tid = threadIdx.x;
  const int lane = state.tiles.lane(blockIdx.x);
  const int part = blockIdx.x - state.tiles.begin(lane);
  const int atom = part * blockDim.x + tid;
  const int begin = get_lane_begin(box, lane, N);
  const int lane_atoms = get_lane_end(box, lane, N) - begin;
  const int i = begin + atom;
  __shared__ double values[components][256], ek[256];
  double kinetic = 0.0;
  double j[full_components] = {};
  if (atom < lane_atoms) {
    double vx = velocity[i], vy = velocity[N + i], vz = velocity[2 * N + i];
    if (state.scales) {
      const double scale = state.scales[lane];
      velocity[i] = vx = __dmul_rn(vx, scale);
      velocity[N + i] = vy = __dmul_rn(vy, scale);
      velocity[2 * N + i] = vz = __dmul_rn(vz, scale);
    }
    kinetic = mass[i] * (vx * vx + vy * vy + vz * vz);
    const int stride = wpe ? lane_atoms : N;
    const double* w = wpe ? wpe[lane].virial + atom : virial + i;
    j[0] = w[0] * vx + w[3 * stride] * vy;
    j[1] = w[4 * stride] * vz;
    j[2] = w[6 * stride] * vx + w[stride] * vy;
    j[3] = w[5 * stride] * vz;
    j[4] = w[7 * stride] * vx + w[8 * stride] * vy + w[2 * stride] * vz;
    if (shc.stress) {
      const int d = shc.directions[lane];
      const size_t target = size_t(lane) * shc.lane_stride + atom;
      shc.stress[target] = float(d == 0 ? w[0] : d == 1 ? w[6 * stride] : w[7 * stride]);
      shc.stress[target + lane_atoms] = float(d == 0 ? w[3 * stride] : d == 1 ? w[stride] : w[8 * stride]);
      shc.stress[target + 2 * lane_atoms] = float(d == 0 ? w[4 * stride] : d == 1 ? w[5 * stride] : w[2 * stride]);
      shc.velocity[target] = float(vx);
      shc.velocity[target + lane_atoms] = float(vy);
      shc.velocity[target + 2 * lane_atoms] = float(vz);
    }
    if (components == full_components) {
      const double k = 0.5 * kinetic;
      const double u = wpe ? wpe[lane].potential[atom] : potential[i];
      j[5] = k * vx;
      j[6] = k * vy;
      j[7] = k * vz;
      j[8] = u * vx;
      j[9] = u * vy;
      j[10] = u * vz;
    }
  }
  // Preserve both reduction trees: one 256-thread kinetic sum and two 128-thread heat sums.
  ek[tid] = kinetic;
  for (int c = 0; c < components; ++c) values[c][tid] = j[c];
  __syncthreads();
  for (int offset = 128; offset > 0; offset /= 2) {
    if (tid < offset) ek[tid] += ek[tid + offset];
    if (offset < 128 && (tid % 128) < offset) {
      for (int c = 0; c < components; ++c) values[c][tid] += values[c][tid + offset];
    }
    __syncthreads();
  }
  if (tid == 0 && state.kinetic) state.kinetic[blockIdx.x] = ek[0];
  if (tid % 128 == 0) {
    const bool first = intervals ? step % intervals[lane] == 0 : first_sample;
    const size_t start = size_t(2) * state.tiles.begin(lane) * components;
    const int length = 2 * state.tiles.count(lane);
    for (int c = 0; c < components; ++c) {
      const size_t index = start + c * length + 2 * part + tid / 128;
      partial[index] = first ? values[c][tid] : partial[index] + values[c][tid];
    }
  }
}

static __global__ void gpu_sum_batch_heat_window(
  HnemdTiles tiles, int step, int common_interval, const int* intervals, int components,
  int rows, const double* partial, double* sums)
{
  const int lane = blockIdx.x / components;
  const int interval = intervals ? intervals[lane] : common_interval;
  if ((step + 1) % interval) return;
  const int c = blockIdx.x % components;
  const int length = 2 * tiles.count(lane);
  const size_t start = size_t(2) * tiles.begin(lane) * components + c * length;
  __shared__ double values[128];
  double value = 0.0;
  for (int i = threadIdx.x; i < length; i += blockDim.x) value += partial[start + i];
  values[threadIdx.x] = value;
  __syncthreads();
  for (int offset = 64; offset > 0; offset /= 2) {
    if (threadIdx.x < offset) values[threadIdx.x] += values[threadIdx.x + offset];
    __syncthreads();
  }
  if (threadIdx.x == 0)
    sums[(lane * rows + (step / interval) % rows) * components + c] = values[0];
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

  if (box.hnemd_batch || full_current) {
    HnemdStep state{};
    if (box.hnemd_batch) state = atom.hnemd_step;
    else state.tiles.total = state.tiles.width = (N + 255) / 256;
    const auto* wpe = box.hnemd_batch ? force.hnemd_wpe_lanes() : nullptr;
    const int components = full_current ? full_components : NUM_OF_HEAT_COMPONENTS;
    const int common_interval = atom.hnemd_lanes.empty() ? output_interval : uniform_interval_;
    const bool first = common_interval && absolute_step % common_interval == 0;
    const int* intervals = common_interval ? nullptr : lane_intervals_.data();
    const ShcLaneFrame shc_frame = box.hnemd_batch && shc ? shc->claim_lane_frame(absolute_step, box.batch_count) : ShcLaneFrame{};
    if (full_current) {
      gpu_batch_heat_blocks<full_components><<<state.tiles.total, 256>>>(
        N, box, state, absolute_step, first, intervals, wpe, atom.virial_per_atom.data(),
        atom.velocity_per_atom.data(), atom.mass.data(), atom.potential_per_atom.data(), heat_blocks_.data(), shc_frame);
    } else {
      gpu_batch_heat_blocks<NUM_OF_HEAT_COMPONENTS><<<state.tiles.total, 256>>>(
        N, box, state, absolute_step, first, intervals, wpe, atom.virial_per_atom.data(),
        atom.velocity_per_atom.data(), atom.mass.data(), nullptr, heat_blocks_.data(), shc_frame);
    }
    GPU_CHECK_KERNEL
    if (atom.hnemd_lanes.empty() ? output_flag : absolute_step + 1 == next_output_) {
      gpu_sum_batch_heat_window<<<components * box.batch_count, 128>>>(
        state.tiles, absolute_step, common_interval, intervals, components, buffer_rows_,
        heat_blocks_.data(), heat_all.data());
      GPU_CHECK_KERNEL
      if (output_flag && ((absolute_step + 1) / output_interval) % buffer_rows_ == 0)
        write_windows(atom, box, temperature, absolute_step + 1);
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
    if (absolute_step + 1 == number_of_steps && flushed_step_ < number_of_steps)
      write_windows(atom, box, temperature, number_of_steps);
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

void HNEMD::write_windows(Atom& atom, Box& box, double temperature, int step)
{
  const int components = full_current ? full_components : NUM_OF_HEAT_COMPONENTS;
  bool copied = false;
  for (int lane = 0; lane < box.batch_count; ++lane) {
    const int interval = atom.hnemd_lanes.empty() ? output_interval : atom.hnemd_lanes[lane].output_interval;
    const int begin = flushed_step_ / interval;
    const int end = step / interval;
    if (begin == end) continue;
    if (!copied) {
      heat_all.copy_to_host(heat_cpu_.data());
      copied = true;
    }
    const double field = signed_fields_.empty() ? fe : signed_fields_[lane];
    const double factor = KAPPA_UNIT_CONVERSION / interval /
      (get_lane_box_host(box, lane).get_volume() * temperature * (full_current ? field : fabs(field)));
    const std::string filename = box.hnemd_batch ?
      hnemd_output_path(atom.batch_outputs[lane], "kappa") : "kappa.out";
    FILE* fid = my_fopen(filename.c_str(), "a");
    FILE* terms = nullptr;
    if (full_current) {
      const std::string path = box.hnemd_batch ?
        hnemd_output_path(atom.batch_outputs[lane], "kappa_terms") : "kappa_terms.out";
      terms = my_fopen(path.c_str(), "a");
      if (begin == 0) {
        const char axis = box.hnemd_batch ? atom.batch_outputs[lane].back() :
          (fe_x != 0 ? 'x' : (fe_y != 0 ? 'y' : 'z'));
        fprintf(terms, "# full energy drive %c %.17g /A, interval %d, W/(m K)\n"
          "# time_step_fs %.17g temperature_K %.17g volume_A3 %.17g mode %s\n"
          "# step K_x K_y K_z U_x U_y U_z W_x W_y W_z total_x total_y total_z\n",
          axis, field, interval, time_step_fs_, temperature, get_lane_box_host(box, lane).get_volume(),
          !box.hnemd_batch ? "ordinary" : (atom.hnemd_lanes.empty() ? "xyz" : "single"));
      }
    }
    for (int j = begin; j < end; ++j) {
      const double* row = heat_cpu_.data() + (lane * buffer_rows_ + j % buffer_rows_) * components;
      for (int n = 0; n < NUM_OF_HEAT_COMPONENTS; ++n) fprintf(fid, "%25.15f", row[n] * factor);
      fprintf(fid, "\n");
      if (terms) {
        const double w[] = {row[0] + row[1], row[2] + row[3], row[4]};
        fprintf(terms, "%d", (j + 1) * interval);
        for (int c = 5; c < full_components; ++c) fprintf(terms, " %.15e", row[c] * factor);
        for (int d = 0; d < 3; ++d) fprintf(terms, " %.15e", w[d] * factor);
        for (int d = 0; d < 3; ++d)
          fprintf(terms, " %.15e", (row[5 + d] + row[8 + d] + w[d]) * factor);
        fprintf(terms, "\n");
      }
    }
    const bool failed = ferror(fid) != 0;
    if (fclose(fid) != 0 || failed) PRINT_INPUT_ERROR("Cannot write HNEMD output file.");
    if (terms) {
      const bool terms_failed = ferror(terms) != 0;
      if (fclose(terms) != 0 || terms_failed) PRINT_INPUT_ERROR("Cannot write HNEMD terms file.");
    }
  }
  flushed_step_ = step;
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
