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
Run simulation according to the inputs in the run.in file.
------------------------------------------------------------------------------*/

#include "cohesive.cuh"
#include "force/force.cuh"
#include "integrate/ensemble.cuh"
#include "integrate/integrate.cuh"
#include "measure/measure.cuh"
#include "measure/proton_hopping.cuh"
#include "minimize/minimize.cuh"
#include "model/box.cuh"
#include "model/read_xyz.cuh"
#include "phonon/hessian.cuh"
#include "replicate.cuh"
#include "run.cuh"
#include "utilities/batch_diagnostics.cuh"
#include "utilities/error.cuh"
#include "utilities/compact_nep.cuh"
#include "utilities/common.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/read_file.cuh"
#include "utilities/run_input.cuh"
#include "velocity.cuh"
#include <chrono>
#include <algorithm>
#include <cctype>
#include <climits>
#include <cmath>

static __global__ void gpu_batch_energy(
  int n, int total, const double* mass, const double* velocity,
  const double* potential, double* result)
{
  const int lane = blockIdx.x;
  const int tid = threadIdx.x;
  __shared__ double ke[256], pe[256];
  ke[tid] = 0.0;
  pe[tid] = 0.0;
  for (int i = tid; i < n; i += blockDim.x) {
    const int j = lane * n + i;
    const double vx = velocity[j], vy = velocity[total + j], vz = velocity[2 * total + j];
    ke[tid] += 0.5 * mass[j] * (vx * vx + vy * vy + vz * vz);
    pe[tid] += potential[j];
  }
  __syncthreads();
  for (int offset = blockDim.x / 2; offset > 0; offset /= 2) {
    if (tid < offset) {
      ke[tid] += ke[tid + offset];
      pe[tid] += pe[tid + offset];
    }
    __syncthreads();
  }
  if (tid == 0) {
    result[2 * lane] = ke[0];
    result[2 * lane + 1] = pe[0];
  }
}

// All three directions start at the same state. Return only the COM diagnostics.
static __global__ void gpu_clone_current(int n, int lanes, const double* mass,
  const double* x, const double* v, double* positions, double* velocities, double* momentum)
{
  const int d = blockIdx.x;
  const int tid = threadIdx.x;
  __shared__ double sums[256];
  double value = 0.0;
  for (int i = tid; i < n; i += blockDim.x) {
    const double pos = x[d * n + i], vel = v[d * n + i];
    value += mass[i] * vel;
    for (int lane = 0; lane < lanes; ++lane) {
      const int dst = (d * lanes + lane) * n + i;
      positions[dst] = pos;
      velocities[dst] = vel;
    }
  }
  sums[tid] = value;
  __syncthreads();
  for (int offset = 128; offset; offset >>= 1) {
    if (tid < offset) sums[tid] += sums[tid + offset];
    __syncthreads();
  }
  if (tid == 0) momentum[d] = sums[0];
}

struct HnemdClone {
  const double *position, *velocity;
  int stride, start;
};

static __global__ void gpu_clone_batch_state(
  int total, const HnemdClone* sources, const int* offsets, double* position, double* velocity)
{
  const int lane = blockIdx.y;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int dst = offsets[lane] + i;
  if (dst >= offsets[lane + 1]) return;
  const auto source = sources[lane];
  for (int d = 0; d < 3; ++d) {
    const int src = d * source.stride + source.start + i;
    position[d * total + dst] = source.position[src];
    velocity[d * total + dst] = source.velocity[src];
  }
}

static __global__ void gpu_find_largest_v2(
  int N, int number_of_rounds, double* g_vx, double* g_vy, double* g_vz, double* g_v2_max)
{
  int tid = threadIdx.x;
  __shared__ double s_data[1024];
  s_data[tid] = 0.0;
  for (int round = 0; round < number_of_rounds; ++round) {
    int n = round * 1024 + tid;
    if (n < N) {
      double vx = g_vx[n];
      double vy = g_vy[n];
      double vz = g_vz[n];
      double v2 = vx * vx + vy * vy + vz * vz;
      if (s_data[tid] < v2) {
        s_data[tid] = v2;
      }
    }
  }
  __syncthreads();

  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (tid < offset) {
      if (s_data[tid] < s_data[tid + offset]) {
        s_data[tid] = s_data[tid + offset];
      }
    }
    __syncthreads();
  }

  if (tid == 0) {
    g_v2_max[0] = s_data[0];
  }
}

__device__ double device_v2_max[1];

static void calculate_time_step(
  double max_distance_per_step,
  GPU_Vector<double>& velocity_per_atom,
  double initial_time_step,
  double& time_step)
{
  if (max_distance_per_step <= 0.0) {
    return;
  }
  const int N = velocity_per_atom.size() / 3;
  double* gpu_v2_max;
  CHECK(gpuGetSymbolAddress((void**)&gpu_v2_max, device_v2_max));
  gpu_find_largest_v2<<<1, 1024>>>(
    N,
    (N - 1) / 1024 + 1,
    velocity_per_atom.data(),
    velocity_per_atom.data() + N,
    velocity_per_atom.data() + N * 2,
    gpu_v2_max);
  GPU_CHECK_KERNEL
  double cpu_v2_max[1] = {0.0};
  CHECK(gpuMemcpy(cpu_v2_max, gpu_v2_max, sizeof(double), gpuMemcpyDeviceToHost));
  double cpu_v_max = sqrt(cpu_v2_max[0]);
  double time_step_min = max_distance_per_step / cpu_v_max;

  if (time_step_min < initial_time_step) {
    time_step = time_step_min;
  } else {
    time_step = initial_time_step;
  }
}

static bool parse_initial_replicate(
  const RunInput& run_input, int replicate_size[3])
{
  for (const auto& line : run_input.lines()) {
    if (line.tokens.empty()) {
      continue;
    }
    if (line.tokens[0] != "replicate") {
      return false;
    }
    parse_replicate(line.tokens, replicate_size);
    return true;
  }
  return false;
}

Run::Run(const RunInput& run_input, const std::vector<BatchInput>& inputs, const std::vector<int>& ids,
         unsigned long long seed, double initial_temperature, const NptPressureSchedule& pressures,
         const BatchTemperatureSchedule& temperatures, bool force_native, StructureBatchProgress* progress)
  : structure_progress_(progress), nvt_batch_(true), batch_temperatures_(&temperatures), nvt_ids_(ids), nvt_seed_(seed)
{
  const bool npt = !pressures.empty();
  nvt_lane_offsets_.resize(inputs.size() + 1, 0);
  int total = 0;
  for (size_t b = 0; b < inputs.size(); ++b) {
    const int nb = inputs[b].number_of_atoms;
    if (nb < 2 || nb > INT_MAX / 9 - total) PRINT_INPUT_ERROR("Invalid nvt_batch atom count.");
    total += nb;
    nvt_lane_offsets_[b + 1] = total;
  }
  // total already computed above
  // atom arrays sized to total
  atom.number_of_atoms = total;
  atom.cpu_atom_symbol.resize(total);
  atom.cpu_type.resize(total);
  atom.cpu_mass.resize(total);
  atom.cpu_charge.resize(total);
  atom.cpu_position_per_atom.resize(3 * total);
  atom.cpu_velocity_per_atom.resize(3 * total);
  std::vector<int> atom_lane_host(total);
  for (size_t b = 0; b < inputs.size(); ++b) {
    Atom frame;
    Box cell{};
    std::vector<Group> frame_group;
    int has_velocity = 0;
    int types = 0;
    initialize_batch_frame(run_input, inputs[b], has_velocity, types, cell, frame_group, frame, structure_progress_ == nullptr);
    const int offset = nvt_lane_offsets_[b];
    const int nb = nvt_lane_offsets_[b + 1] - offset;
    if (frame.number_of_atoms != nb) PRINT_INPUT_ERROR("Inconsistent nvt_batch atom count.");
    if (!has_velocity) {
      const auto entry = temperatures.front().find(ids[b]);
      const double start = entry == temperatures.front().end() ? initial_temperature : entry->second.first;
      velocity.initialize_batch_cpu(start, frame, nvt_seed_, ids[b]);
    }
    if (b == 0) number_of_types = types;
    if (types != number_of_types) PRINT_INPUT_ERROR("Inconsistent nvt_batch potential types.");
    const double volume = cell.get_volume();
    cell.thickness_x = volume / cell.get_area(0);
    cell.thickness_y = volume / cell.get_area(1);
    cell.thickness_z = volume / cell.get_area(2);
    cell.set_is_orthogonal();
    nvt_boxes_.push_back(cell);
    nvt_directories_.push_back(inputs[b].output_dir);
    nvt_groups_.push_back(std::move(frame_group));
    std::fill_n(atom_lane_host.begin() + offset, nb, static_cast<int>(b));
    std::copy(frame.cpu_atom_symbol.begin(), frame.cpu_atom_symbol.end(), atom.cpu_atom_symbol.begin() + offset);
    std::copy(frame.cpu_type.begin(), frame.cpu_type.end(), atom.cpu_type.begin() + offset);
    std::copy(frame.cpu_mass.begin(), frame.cpu_mass.end(), atom.cpu_mass.begin() + offset);
    std::copy(frame.cpu_charge.begin(), frame.cpu_charge.end(), atom.cpu_charge.begin() + offset);
    for (int d = 0; d < 3; ++d) {
      std::copy_n(frame.cpu_position_per_atom.begin() + d * nb, nb, atom.cpu_position_per_atom.begin() + d * total + offset);
      std::copy_n(frame.cpu_velocity_per_atom.begin() + d * nb, nb, atom.cpu_velocity_per_atom.begin() + d * total + offset);
    }
  }
  box = nvt_boxes_.front();
  box.batch_mode = true;
  bool same_size = true;
  bool same_cell = true;
  bool same_type = true;
  const int n0 = nvt_lane_offsets_[1] - nvt_lane_offsets_[0];
  for (size_t b = 1; b < inputs.size(); ++b) {
    const int nb = nvt_lane_offsets_[b + 1] - nvt_lane_offsets_[b];
    if (nb != n0) same_size = false;
    const Box& a = nvt_boxes_[0];
    const Box& c = nvt_boxes_[b];
    if (a.pbc_x != c.pbc_x || a.pbc_y != c.pbc_y || a.pbc_z != c.pbc_z ||
        !std::equal(a.cpu_h, a.cpu_h + 9, c.cpu_h)) {
      same_cell = false;
    }
    if (!same_size ||
        !std::equal(atom.cpu_type.begin(), atom.cpu_type.begin() + n0, atom.cpu_type.begin() + nvt_lane_offsets_[b])) {
      same_type = false;
    }
  }
  nvt_lane_offsets_gpu_.resize(nvt_lane_offsets_.size());
  nvt_lane_offsets_gpu_.copy_from_host(nvt_lane_offsets_.data());
  box.batch_count = static_cast<int>(inputs.size());
  box.npt_batch = npt;
  if (npt || (inputs.size() > 1 && (!same_cell || !same_size))) {
    nvt_boxes_gpu_.resize(nvt_boxes_.size());
    nvt_boxes_gpu_.copy_from_host(nvt_boxes_.data());
    nvt_atom_lane_gpu_.resize(total);
    nvt_atom_lane_gpu_.copy_from_host(atom_lane_host.data());
    box.batch_boxes_host = nvt_boxes_.data();
    box.batch_boxes_device = nvt_boxes_gpu_.data();
    box.batch_atom_lane = nvt_atom_lane_gpu_.data();
    box.batch_lane_offsets_host = nvt_lane_offsets_.data();
    box.batch_lane_offsets_device = nvt_lane_offsets_gpu_.data();
  }
  if (npt) npt_.reset(new Batch_NPT(nvt_boxes_, nvt_boxes_gpu_, nvt_ids_, seed, pressures));
  atom.cpu_type_size.assign(number_of_types, 0);
  for (int type : atom.cpu_type) ++atom.cpu_type_size[type];
  first_potential_filename_ = get_first_potential_filename(run_input);
  allocate_memory_gpu(group, atom, thermo);
#ifdef GPUMD_WPE_ENABLED
  box.native_force_batch = force.set_nvt_batch_info(nvt_boxes_, !npt && same_cell && same_size && same_type);
  if (force_native) {
    force.set_nve_batch_native(true);
    box.native_force_batch = true;
  }
#else
  box.native_force_batch = true;
#endif
  execute_run_in(run_input);
}

bool HnemdWarmupState::same_binding(int a, const HnemdWarmupState& other, int b) const
{
  const int na = offsets[a + 1] - offsets[a];
  const int nb = other.offsets[b + 1] - other.offsets[b];
  const Box& x = boxes[a];
  const Box& y = other.boxes[b];
  return na == nb && x.pbc_x == y.pbc_x && x.pbc_y == y.pbc_y && x.pbc_z == y.pbc_z &&
    std::equal(x.cpu_h, x.cpu_h + 9, y.cpu_h) &&
    std::equal(atom.cpu_type.begin() + offsets[a], atom.cpu_type.begin() + offsets[a + 1],
               other.atom.cpu_type.begin() + other.offsets[b]);
}

Run::Run(const std::vector<const HnemdWarmupState*>& warmups, const std::vector<int>& source_lanes,
          const std::vector<std::string>& batch_outputs, double batch_temperature, bool native_batch,
          const std::vector<HnemdLane>& lanes)
{
  if (!lanes.empty() && lanes.size() != source_lanes.size())
    PRINT_INPUT_ERROR("HNEMD lane settings do not match the warmup mapping.");
  atom.hnemd_lanes = lanes;
  if (source_lanes.empty() || source_lanes.size() != batch_outputs.size() || warmups.size() != source_lanes.size())
    PRINT_INPUT_ERROR("Invalid HNEMD warmup handoff.");
  const auto& warmup = *warmups.front();
  const int first = source_lanes.front();
  if (first < 0 || first >= static_cast<int>(warmup.boxes.size()))
    PRINT_INPUT_ERROR("Invalid HNEMD warmup lane.");
  const int n = warmup.offsets[first + 1] - warmup.offsets[first];
  std::vector<HnemdClone> sources;
  int max_atoms = 0;
  nvt_lane_offsets_.push_back(0);
  size_t group_count = 0;
  for (size_t b = 0; b < source_lanes.size(); ++b) {
    const auto& warmup = *warmups[b];
    const int s = source_lanes[b];
    if (s < 0 || s >= static_cast<int>(warmup.boxes.size()))
      PRINT_INPUT_ERROR("Invalid HNEMD warmup lane.");
    const int count = warmup.offsets[s + 1] - warmup.offsets[s];
    max_atoms = std::max(max_atoms, count);
    sources.push_back({warmup.atom.position_per_atom.data(), warmup.atom.velocity_per_atom.data(),
                       warmup.atom.number_of_atoms, warmup.offsets[s]});
    if (count > INT_MAX / 9 - nvt_lane_offsets_.back())
      PRINT_INPUT_ERROR("Invalid total number of batch atoms.");
    if (!native_batch && count != n)
      PRINT_INPUT_ERROR("WPE HNEMD lanes must have equal atom counts.");
    nvt_lane_offsets_.push_back(nvt_lane_offsets_.back() + count);
    group_count = std::max(group_count, warmup.groups[s].size());
  }
  const int total = nvt_lane_offsets_.back();
  atom.number_of_atoms = total;
  atom.batch_outputs = batch_outputs;
  atom.cpu_atom_symbol.resize(total);
  atom.cpu_type.resize(total);
  atom.cpu_mass.resize(total);
  atom.cpu_charge.resize(total);
  atom.cpu_position_per_atom.resize(3 * total);
  atom.cpu_velocity_per_atom.resize(3 * total);
  group.resize(group_count);
  for (size_t g = 0; g < group.size(); ++g) {
    group[g].number = 0;
    group[g].cpu_label.resize(total);
  }
  for (size_t b = 0; b < source_lanes.size(); ++b) {
    const auto& warmup = *warmups[b];
    const int s = source_lanes[b];
    const int src = warmup.offsets[s], dst = nvt_lane_offsets_[b];
    const int count = nvt_lane_offsets_[b + 1] - dst;
    std::copy_n(warmup.atom.cpu_atom_symbol.begin() + src, count, atom.cpu_atom_symbol.begin() + dst);
    std::copy_n(warmup.atom.cpu_type.begin() + src, count, atom.cpu_type.begin() + dst);
    std::copy_n(warmup.atom.cpu_mass.begin() + src, count, atom.cpu_mass.begin() + dst);
    std::copy_n(warmup.atom.cpu_charge.begin() + src, count, atom.cpu_charge.begin() + dst);
    for (size_t g = 0; g < group.size(); ++g) {
      if (g < warmup.groups[s].size()) {
        group[g].number = std::max(group[g].number, warmup.groups[s][g].number);
        std::copy_n(warmup.groups[s][g].cpu_label.begin(), count, group[g].cpu_label.begin() + dst);
      }
    }
    nvt_boxes_.push_back(warmup.boxes[s]);
  }
  for (size_t g = 0; g < group.size(); ++g) {
    group[g].find_size(total, g);
    group[g].find_contents(total);
  }
  number_of_types = warmup.number_of_types;
  atom.cpu_type_size.assign(number_of_types, 0);
  for (int type : atom.cpu_type) ++atom.cpu_type_size[type];
  box = nvt_boxes_.front();
  box.batch_mode = true;
  box.hnemd_batch = true;
  box.batch_count = source_lanes.size();
  box.native_force_batch = native_batch;
  nvt_lane_offsets_gpu_.resize(nvt_lane_offsets_.size());
  nvt_lane_offsets_gpu_.copy_from_host(nvt_lane_offsets_.data());
  bool same_cell = true, same_size = true;
  for (size_t b = 1; b < source_lanes.size(); ++b) {
    const Box& c = nvt_boxes_[b];
    if (box.pbc_x != c.pbc_x || box.pbc_y != c.pbc_y || box.pbc_z != c.pbc_z ||
        !std::equal(box.cpu_h, box.cpu_h + 9, c.cpu_h)) same_cell = false;
    if (nvt_lane_offsets_[b + 1] - nvt_lane_offsets_[b] != n) same_size = false;
  }
  if (!same_cell || !same_size) {
    if (!native_batch) PRINT_INPUT_ERROR("WPE HNEMD lanes must have the same cell.");
    nvt_boxes_gpu_.resize(nvt_boxes_.size());
    nvt_boxes_gpu_.copy_from_host(nvt_boxes_.data());
    std::vector<int> lanes(total);
    for (size_t b = 0; b < source_lanes.size(); ++b)
      std::fill(lanes.begin() + nvt_lane_offsets_[b], lanes.begin() + nvt_lane_offsets_[b + 1], static_cast<int>(b));
    nvt_atom_lane_gpu_.resize(total);
    nvt_atom_lane_gpu_.copy_from_host(lanes.data());
    box.batch_boxes_host = nvt_boxes_.data();
    box.batch_boxes_device = nvt_boxes_gpu_.data();
    box.batch_atom_lane = nvt_atom_lane_gpu_.data();
    box.batch_lane_offsets_host = nvt_lane_offsets_.data();
    box.batch_lane_offsets_device = nvt_lane_offsets_gpu_.data();
  }
#ifdef GPUMD_WPE_ENABLED
  force.set_nve_batch_native(native_batch);
#endif
  integrate.set_batch_temperature(batch_temperature);
  allocate_memory_gpu(group, atom, thermo, false);
  GPU_Vector<HnemdClone> sources_gpu(sources.size());
  sources_gpu.copy_from_host(sources.data());
  gpu_clone_batch_state<<<dim3((max_atoms + 255) / 256, sources.size()), 256>>>(
    total, sources_gpu.data(), nvt_lane_offsets_gpu_.data(),
    atom.position_per_atom.data(), atom.velocity_per_atom.data());
  GPU_CHECK_KERNEL
  oh_wall_.state.command = warmup.oh_wall.command;
  for (size_t b = 0; b < source_lanes.size(); ++b) {
    const auto& source = warmups[b]->oh_wall;
    if (source.command != oh_wall_.state.command)
      PRINT_INPUT_ERROR("Inconsistent restrain_oh warmup settings.");
    if (!source.hosts.empty()) oh_wall_.state.hosts.push_back(source.hosts.at(source_lanes[b]));
  }
  if (!oh_wall_.state.command.empty())
    oh_wall_.configure(oh_wall_.state.command, atom, box, nvt_lane_offsets_);
}

// Keep just the final states while releasing each warmup model and its RNG workspace.
void Run::take_hnemd_warmup(HnemdWarmupState& state)
{
  state.number_of_types = number_of_types;
  state.oh_wall = oh_wall_.state;
  state.boxes.swap(nvt_boxes_);
  state.offsets.swap(nvt_lane_offsets_);
  state.groups.swap(nvt_groups_);
  state.atom.number_of_atoms = atom.number_of_atoms;
  state.atom.cpu_atom_symbol.swap(atom.cpu_atom_symbol);
  state.atom.cpu_type.swap(atom.cpu_type);
  state.atom.cpu_mass.swap(atom.cpu_mass);
  state.atom.cpu_charge.swap(atom.cpu_charge);
  state.atom.position_per_atom.swap(atom.position_per_atom);
  state.atom.velocity_per_atom.swap(atom.velocity_per_atom);
}

void Run::run_hnemd(const RunInput& run_input)
{
  first_potential_filename_ = get_first_potential_filename(run_input);
  execute_run_in(run_input);
}

Run::Run(const RunInput& run_input, const std::vector<std::string>& batch_files, const std::vector<std::string>& batch_outputs, double batch_temperature, const std::string& reference_file, bool native_batch, bool hnemd_batch, const Atom* snapshot, const Box* snapshot_box, const OhWallState* snapshot_wall)
{
#ifdef GPUMD_WPE_ENABLED
  force.set_nve_batch_native(native_batch);
#endif
  const bool nve_batch = !batch_files.empty() && !hnemd_batch;
  if (!nve_batch) {
    print_line_1();
    printf("Started initializing positions and related parameters.\n");
    fflush(stdout);
    print_line_2();
  }

  has_replicate_ = parse_initial_replicate(run_input, replicate_size_);

  if (batch_files.empty()) {
    initialize_position(run_input, has_velocity_in_xyz, number_of_types, box, group, atom);
  } else {
    initialize_batch_position(run_input, batch_files, reference_file, has_velocity_in_xyz, number_of_types, box, group, atom, snapshot, snapshot_box);
    box.batch_mode = true;
    box.hnemd_batch = hnemd_batch;
    box.native_force_batch = native_batch;
    box.batch_count = batch_files.size();
    atom.batch_outputs = batch_outputs;
    integrate.set_batch_temperature(batch_temperature);
  }
  first_potential_filename_ = get_first_potential_filename(run_input);

  if (has_replicate_) {
    Replicate(replicate_size_, box, atom, group);
  }

  if (atom.number_of_atoms < 2) {
    PRINT_INPUT_ERROR("Number of atoms should >= 2.");
  }

  velocity.initialize_cpu(
    has_velocity_in_xyz, 300, atom, false, 123);

  allocate_memory_gpu(group, atom, thermo, !snapshot);
  if (box.batch_mode) {
    printf("Initialized %d trajectories with their restart positions and velocities.\n", box.batch_count);
    const int total = atom.number_of_atoms;
    const int n = total / box.batch_count;
    double snapshot_momentum[3] = {};
    if (snapshot) {
      GPU_Vector<double> momentum(3);
      gpu_clone_current<<<3, 256>>>(n, box.batch_count, atom.mass.data(),
        snapshot->position_per_atom.data(), snapshot->velocity_per_atom.data(),
        atom.position_per_atom.data(), atom.velocity_per_atom.data(), momentum.data());
      GPU_CHECK_KERNEL
      momentum.copy_to_host(snapshot_momentum);
    }
    for (int b = 0; b < box.batch_count; ++b) {
      double mass = 0.0, momentum[3];
      std::copy_n(snapshot_momentum, 3, momentum);
      for (int i = b * n; i < (b + 1) * n; ++i) {
        mass += atom.cpu_mass[i];
        if (!snapshot) {
          for (int d = 0; d < 3; ++d)
            momentum[d] += atom.cpu_mass[i] * atom.cpu_velocity_per_atom[d * total + i];
        }
      }
      fprintf(batch_diagnostics_file(), "%s lane %d (%s): v_cm = (%.10g, %.10g, %.10g) A/fs\n",
        box.hnemd_batch ? "hnemd_batch" : "nve_batch", b + 1, atom.batch_outputs[b].c_str(), momentum[0] / mass / TIME_UNIT_CONVERSION,
        momentum[1] / mass / TIME_UNIT_CONVERSION, momentum[2] / mass / TIME_UNIT_CONVERSION);
    }
  } else if (has_velocity_in_xyz) {
    printf("Initialized velocities with data in model.xyz.\n");
  } else {
    printf("Initialized velocities with default T = 300 K.\n");
  }

  if (!nve_batch) {
    print_line_1();
    printf("Finished initializing positions and related parameters.\n");
    fflush(stdout);
    print_line_2();
  }

  if (snapshot_wall && !snapshot_wall->command.empty()) {
    oh_wall_.state.command = snapshot_wall->command;
    if (!snapshot_wall->hosts.empty())
      oh_wall_.state.hosts.assign(box.batch_count, snapshot_wall->hosts.at(0));
    std::vector<int> offsets;
    for (int b = 0; b <= box.batch_count; ++b)
      offsets.push_back(b * (atom.number_of_atoms / box.batch_count));
    oh_wall_.configure(oh_wall_.state.command, atom, box, offsets);
  }

  execute_run_in(run_input);
}

void Run::snapshot(Atom& output, Box& output_box, OhWallState* output_wall)
{
  output.number_of_atoms = atom.number_of_atoms;
  output.cpu_atom_symbol = atom.cpu_atom_symbol;
  output.cpu_type = atom.cpu_type;
  output.cpu_mass = atom.cpu_mass;
  output.cpu_charge = atom.cpu_charge;
  output.position_per_atom.swap(atom.position_per_atom);
  output.velocity_per_atom.swap(atom.velocity_per_atom);
  output_box = box;
  if (output_wall) *output_wall = oh_wall_.state;
}

void Run::execute_run_in(const RunInput& run_input)
{
  const bool nve_batch = box.batch_mode && !nvt_batch_ && !box.hnemd_batch;
  if (!box.batch_mode && (run_input.contains("compute_proton_hopping") || run_input.contains("restrain_oh"))) {
    std::vector<std::string> names;
    for (const auto& line : run_input.lines()) {
      const auto& t = line.tokens;
      double k = 0;
      int interval = 1000;
      if (t.size() >= 5 && t[0] == "restrain_oh" && is_valid_real(t[4], &k) && k > 0 &&
          (t.size() < 7 || (is_valid_int(t[6], &interval) && interval != 0)))
        names.push_back("oh_wall.out");
      if (t.empty() || t[0] != "compute_proton_hopping") continue;
      names.push_back("proton_hopping.out");
      names.push_back("proton_events.out");
      if (std::find(t.begin() + 1, t.end(), "detail") != t.end()) {
        names.push_back("proton_initial.out");
        names.push_back("proton_segments.out");
      }
      if (std::find(t.begin() + 1, t.end(), "geometry") != t.end())
        names.push_back("proton_geometry.out");
    }
    for (const auto& line : run_input.lines()) {
      const auto& t = line.tokens;
      if (t.size() < 3 || (t[0] != "dump_xyz" && t[0] != "dump_netcdf")) continue;
      std::string name = t[2];
      while (name.size() >= 2 && name[0] == '.' && (name[1] == '/' || name[1] == '\\'))
        name.erase(0, 2);
#ifdef _WIN32
      std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return std::tolower(c); });
#endif
      if (std::find(names.begin(), names.end(), name) != names.end())
        PRINT_INPUT_ERROR("Trajectory output conflicts with proton hopping or O-H wall output.");
    }
  }
  if (!nve_batch) {
    print_line_1();
    printf("Started executing the commands in run.in.\n");
    fflush(stdout);
    print_line_2();
  }

  bool first_effective_command = true;
  for (const auto& line : run_input.lines()) {
    if (!line.tokens.empty()) {
      std::vector<std::string> tokens = line.tokens;
      if (tokens.size() >= 2 && tokens[0] == "potential") {
        tokens[1] = get_compact_nep_filename(tokens[1]);
      }
      if (has_replicate_ && first_effective_command &&
          tokens[0] == "replicate") {
        first_effective_command = false;
        continue;
      }
      first_effective_command = false;
      if (nvt_batch_ && tokens[0] == "velocity") continue;
      if (tokens[0] == "compute_proton_hopping" || (nvt_batch_ && (tokens[0] == "dump_xyz" || tokens[0] == "dump_netcdf" || tokens[0] == "dump_thermo" || tokens[0] == "dump_restart"))) {
        nvt_output_commands_.push_back(tokens);
        continue;
      }
      parse_one_keyword(tokens, run_input);
    }
  }

  if (integrate.has_ensemble()) {
    PRINT_INPUT_ERROR("The last ensemble is not followed by a run.");
  }
  for (const auto& command : nvt_output_commands_) {
    if (command[0] == "compute_proton_hopping")
      PRINT_INPUT_ERROR("compute_proton_hopping must be followed by a run.");
  }

  if (!nve_batch) {
    print_line_1();
    printf("Finished executing the commands in run.in.\n");
    fflush(stdout);
    print_line_2();
  }

}

void Run::compute_force()
{
  if (is_pimd(integrate.get_type())) {
    for (int k = 0; k < integrate.get_number_of_beads(); ++k) {
      force.compute(
        box,
        atom.position_beads[k],
        atom.type,
        group,
        atom.potential_beads[k],
        atom.force_beads[k],
        atom.virial_beads[k],
        atom.velocity_beads[k],
        atom.mass);
    }
  } else {
    force.compute(
      box,
      atom.position_per_atom,
      atom.type,
      group,
      atom.potential_per_atom,
      atom.force_per_atom,
      atom.virial_per_atom,
      atom.velocity_per_atom,
      atom.mass,
      atom.position_image.size() > 0 ? atom.position_image.data() : nullptr,
      oh_wall_.active() ? &oh_wall_ : nullptr);
  }
}

void Run::perform_a_run(const int number_of_steps)
{
  if ((oh_wall_.active() && is_pimd(integrate.get_type())) ||
      (mc_pending_ && !oh_wall_.state.hosts.empty()))
    PRINT_INPUT_ERROR("restrain_oh does not support PIMD or MC type swapping.");
  if (measure.hnemd_terms == 1 &&
      (max_distance_per_step > 0 || !std::isfinite(time_step) || time_step <= 0))
    PRINT_INPUT_ERROR("hnemd_terms on requires a fixed positive time_step.");
  if (nvt_batch_) {
    const auto& overrides = batch_temperatures_->at(batch_stage_++);
    if (!structure_nve_) {
      atom.batch_hac_temperatures.resize(nvt_ids_.size());
      for (size_t b = 0; b < nvt_ids_.size(); ++b) {
        const auto entry = overrides.find(nvt_ids_[b]);
        atom.batch_hac_temperatures[b] = entry == overrides.end() ? integrate.get_temperature2() : entry->second.second;
      }
    }
    const double* targets = nullptr;
    if (!overrides.empty()) {
      std::vector<double> pairs(2 * nvt_ids_.size());
      for (size_t b = 0; b < nvt_ids_.size(); ++b) {
        const auto entry = overrides.find(nvt_ids_[b]);
        pairs[2*b] = entry == overrides.end() ? integrate.get_temperature1() : entry->second.first;
        pairs[2*b+1] = entry == overrides.end() ? integrate.get_temperature2() : entry->second.second;
      }
      if (temperature_pairs_gpu_.size() != pairs.size()) temperature_pairs_gpu_.resize(pairs.size());
      temperature_pairs_gpu_.copy_from_host(pairs.data());
      targets = temperature_pairs_gpu_.data();
    }
    if (box.npt_batch) {
      npt_->set_temperature_pairs(targets);
      integrate.set_batch_npt(*npt_);
    } else if (!structure_nve_) {
      // Keep Langevin draws distinct from the SCR generator in a mixed schedule.
      const auto lan_seed = npt_ ? (nvt_seed_ ^ (1ULL << 63)) : nvt_seed_;
      integrate.set_batch_rng(lan_seed, nvt_ids_, nvt_lane_offsets_, nvt_lane_offsets_gpu_.data(), targets);
    }
  }
  std::unique_ptr<ProtonHopping> proton_hopping;
  {
    auto command = nvt_output_commands_.end();
    for (auto it = nvt_output_commands_.begin(); it != nvt_output_commands_.end(); ++it) {
      if ((*it)[0] != "compute_proton_hopping") continue;
      if (command != nvt_output_commands_.end()) PRINT_INPUT_ERROR("Duplicate compute_proton_hopping command.");
      command = it;
    }
    if (command != nvt_output_commands_.end()) {
      if (max_distance_per_step > 0 || !std::isfinite(time_step) || time_step <= 0)
        PRINT_INPUT_ERROR("compute_proton_hopping requires a fixed positive time_step.");
      if (box.hnemd_batch || is_pimd(integrate.get_type()))
        PRINT_INPUT_ERROR("compute_proton_hopping does not support hnemd_batch or PIMD.");
      std::vector<int> offsets;
      std::vector<std::string> directories;
      if (nvt_batch_) {
        offsets = nvt_lane_offsets_;
        directories = nvt_directories_;
      } else if (box.batch_mode) {
        const int lanes = box.batch_count;
        for (int b = 0; b <= lanes; ++b) offsets.push_back(b * (atom.number_of_atoms / lanes));
      } else {
        offsets = {0, atom.number_of_atoms};
        directories = {"."};
      }
      proton_hopping.reset(new ProtonHopping(*command, atom, offsets, directories,
        time_step * TIME_UNIT_CONVERSION));
      nvt_output_commands_.erase(command);
    }
  }
  const bool structure_hac = nvt_batch_ && structure_nve_ && measure.hac_sample_interval() > 0;
  if (structure_hac) {
    atom.batch_outputs.clear();
    for (const auto& directory : nvt_directories_) atom.batch_outputs.push_back(directory + "/hac.out");
  }
  integrate.initialize(time_step, atom, box, group);
  std::vector<std::unique_ptr<Batch_Output>> batch_outputs;
  if (nvt_batch_) {
    for (int b = 0; b < box.batch_count; ++b) {
      batch_outputs.emplace_back(new Batch_Output(nvt_output_commands_, nvt_directories_[b], atom,
        nvt_lane_offsets_[b], nvt_lane_offsets_[b + 1] - nvt_lane_offsets_[b], nvt_groups_[b]));
    }
  }
  if (!nvt_batch_ || structure_hac) measure.pre_run(number_of_steps, time_step, integrate, group, atom, box, force);

  if (box.batch_mode) box.batch_sample_virial = box.hnemd_batch || box.npt_batch || structure_hac;
  box.batch_pppm_total_only = box.npt_batch;
  box.batch_report_energy = box.batch_mode && !nvt_batch_ &&
    (!box.hnemd_batch || measure.hnemd_terms == 1);
  // setup force for the first integrate step
  // The preceding barostat changed the cell after its last force evaluation.
  const bool active_npt = box.npt_batch;
  box.npt_batch = active_npt || previous_npt_stage_;
  if (oh_wall_.active()) {
    std::vector<std::string> paths;
    if (nvt_batch_) {
      for (const auto& dir : nvt_directories_) paths.push_back(dir + "/oh_wall.out");
    } else if (box.hnemd_batch) {
      for (const auto& name : atom.batch_outputs) paths.push_back(hnemd_output_path(name, "oh_wall"));
    } else if (box.batch_mode) {
      for (const auto& name : atom.batch_outputs) paths.push_back("oh_wall" + name.substr(3));
    } else paths.push_back("oh_wall.out");
    oh_wall_.begin_run(paths);
  }
  compute_force();
  box.npt_batch = active_npt;
  previous_npt_stage_ = active_npt;
  if (box.batch_mode) CHECK(gpuDeviceSynchronize());
  if (nvt_batch_) {
    for (int b = 0; b < box.batch_count; ++b)
      batch_outputs[b]->pre_run(number_of_steps, time_step, integrate, nvt_boxes_[b], force);
  }
  if (!nvt_batch_) {
    atom.update_unwrapped_position(box);
    measure.setup_force(time_step, integrate, group, atom, box, force);
  }

  const bool nve_batch = box.batch_mode && !nvt_batch_ && !box.hnemd_batch;
  GPU_Vector<double> batch_energy;
  std::vector<double> energy_values, initial_energy;
  if (nve_batch) {
    batch_energy.resize(2 * box.batch_count);
    energy_values.resize(2 * box.batch_count);
    initial_energy.resize(box.batch_count);
  }
  auto report_batch_energy = [&](int step) {
    FILE* diagnostics = batch_diagnostics_file();
    const int n = atom.number_of_atoms / box.batch_count;
    gpu_batch_energy<<<box.batch_count, 256>>>(n, atom.number_of_atoms, atom.mass.data(),
      atom.velocity_per_atom.data(), atom.potential_per_atom.data(), batch_energy.data());
    GPU_CHECK_KERNEL
    batch_energy.copy_to_host(energy_values.data());
    for (int b = 0; b < box.batch_count; ++b) {
      const double ke = energy_values[2 * b], pe = energy_values[2 * b + 1];
      const double total = ke + pe;
      if (step == 0) initial_energy[b] = total;
      const double delta = total - initial_energy[b];
      fprintf(diagnostics, "nve_batch step %d lane %d (%s): T=%.10g K KE=%.12g eV PE=%.12g eV E_tot=%.12g eV delta_E=%.12g eV",
        step, b + 1, atom.batch_outputs[b].c_str(), 2 * ke / (3 * n * K_B), ke, pe, total, delta);
      if (initial_energy[b] != 0.0) fprintf(diagnostics, " relative_delta_E=%.12g\n", delta / std::abs(initial_energy[b]));
      else fprintf(diagnostics, " relative_delta_E=undefined (initial E_tot is zero)\n");
    }
    fflush(diagnostics);
  };
  if (nve_batch) report_batch_energy(0);

  if (proton_hopping)
    proton_hopping->sample(0, atom, box, number_of_steps < proton_hopping->interval(),
      force, box.native_force_batch && !npt_);

  double initial_time_step = time_step;

  const auto time_begin = std::chrono::steady_clock::now();

  const int batch_hac_interval = (nve_batch || structure_hac) ? measure.hac_sample_interval() : 0;
  for (int step = 0; step < number_of_steps; ++step) {

    velocity.correct_velocity(step, group, atom);

    calculate_time_step(
      max_distance_per_step, atom.velocity_per_atom, initial_time_step, time_step);
    global_time += time_step;

    integrate.compute1(time_step, step, number_of_steps, group, box, atom, thermo);

    if (!nvt_batch_) measure.post_integrate1(step, time_step, integrate, group, atom, box, force);

    force.advance_temperature();

    const bool report_energy = nve_batch &&
      (10LL * (step + 1) / number_of_steps > 10LL * step / number_of_steps);
    const int output_fields = nvt_batch_ ? batch_outputs.front()->fields_at_step(step) : 0;
    if (box.batch_mode) {
      if (nvt_batch_) {
        const bool hac_sample = structure_hac && (step + 1) % batch_hac_interval == 0;
        box.batch_sample_virial = box.npt_batch || hac_sample || (output_fields & Batch_Output::thermodynamics) != 0;
        box.batch_report_energy = hac_sample && measure.hac_terms;
        box.batch_pppm_total_only = box.npt_batch
          ? !(output_fields & Batch_Output::atomic_energy_or_virial)
          : !hac_sample && box.native_force_batch && output_fields == Batch_Output::thermodynamics;
      } else if (box.hnemd_batch) {
        box.batch_sample_virial = true;
      } else {
        box.batch_sample_virial = batch_hac_interval > 0 && (step + 1) % batch_hac_interval == 0;
        box.batch_report_energy = report_energy || (measure.hac_terms && box.batch_sample_virial);
      }
    }
    if (!nvt_batch_) measure.pre_force(step, time_step, integrate, group, atom, box, force);
    compute_force();

    if (!nvt_batch_) {
      atom.update_unwrapped_position(box);
      measure.post_force(step, time_step, integrate, group, atom, box, force);
    }

    integrate.compute2(time_step, step, number_of_steps, group, box, atom, thermo, force);
    if (proton_hopping && (step + 1) % proton_hopping->interval() == 0)
      proton_hopping->sample(step + 1, atom, box,
        number_of_steps - (step + 1) < proton_hopping->interval(), force,
        box.native_force_batch && !npt_);
    if (!nvt_batch_) atom.update_unwrapped_position(box);

    if (report_energy) report_batch_energy(step + 1);

    if (nvt_batch_) {
      if (output_fields) {
        if (!box.npt_batch && output_fields == Batch_Output::thermodynamics &&
            integrate.get_fixed_group() == -1 && integrate.get_move_group() == -1) {
          Batch_Output::write_batch_thermo(batch_outputs, step, box, nvt_boxes_, atom);
        } else {
          for (int b = 0; b < box.batch_count; ++b)
            batch_outputs[b]->end_of_step(number_of_steps, step, global_time, integrate, nvt_boxes_[b], atom, force, output_fields,
              box.npt_batch ? npt_->thermo(b) : nullptr);
        }
      }
    }
    if (!nvt_batch_ || structure_hac) measure.end_of_step(
      number_of_steps,
      step,
      integrate.get_fixed_group(),
      integrate.get_move_group(),
      global_time,
      integrate.get_temperature2(),
      integrate,
      box,
      group,
      thermo,
      atom,
      force);

    int base = (10 <= number_of_steps) ? (number_of_steps / 10) : 1;
    if (report_energy) {
      printf("    NVE %d/%d steps (%lld%%)\n", step + 1, number_of_steps, 100LL * (step + 1) / number_of_steps);
      fflush(stdout);
    } else if (structure_progress_ &&
               20LL * (step + 1) / number_of_steps > 20LL * step / number_of_steps) {
      CHECK(gpuDeviceSynchronize());
      const long double done = structure_progress_->completed +
        static_cast<long double>(step + 1) * structure_progress_->lanes;
      const long double fraction = done / structure_progress_->total;
      const double elapsed = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - structure_progress_->start).count();
      const double remaining = std::max(0.0, elapsed * static_cast<double>((1 - fraction) / fraction));
      const auto seconds = remaining >= static_cast<double>(ULLONG_MAX) ? ULLONG_MAX :
        static_cast<unsigned long long>(std::ceil(remaining));
      printf("[%s] batch %zu/%zu | stage %zu/%zu | step %d/%d | overall %.2Lf%% | ETA %02llu:%02llu:%02llu\n",
        structure_progress_->name.c_str(), structure_progress_->batch, structure_progress_->batches,
        batch_stage_, structure_progress_->stages, step + 1, number_of_steps,
        fraction >= 1 ? 100.0L : std::min(99.99L, 100 * fraction),
        seconds / 3600, seconds / 60 % 60, seconds % 60);
      fflush(stdout);
    } else if (!nve_batch && !structure_progress_ && (step + 1) % base == 0) {
      printf("    %d steps completed.\n", step + 1);
      fflush(stdout);
    }
  }

  if (structure_progress_) structure_progress_->completed +=
    static_cast<long double>(number_of_steps) * structure_progress_->lanes;
  print_line_1();
  if (box.batch_mode) CHECK(gpuDeviceSynchronize());
  const auto time_finish = std::chrono::steady_clock::now();
  const std::chrono::duration<double> time_used = time_finish - time_begin;

  printf("Time used for this run = %g second.\n", time_used.count());
  double run_speed = atom.number_of_atoms * (number_of_steps * 1.0 / time_used.count());
  printf("Speed of this run = %g atom*step/second.\n", run_speed);
  print_line_2();

  if (nvt_batch_) {
    for (int b = 0; b < box.batch_count; ++b)
      batch_outputs[b]->post_run(number_of_steps, time_step, integrate, nvt_boxes_[b]);
  }
  if (!nvt_batch_ || structure_hac) measure.post_run(
    atom, box, integrate, number_of_steps, time_step, integrate.get_temperature2());

  if (proton_hopping) proton_hopping->finish();
  if (oh_wall_.active()) oh_wall_.finish();
  integrate.finalize(atom, box);
  if (nvt_batch_) {
    nvt_output_commands_.clear();
  }
  velocity.finalize();
  force.finalize();
  max_distance_per_step = 0.0;
  mc_pending_ = false;
}

void Run::parse_one_keyword(
  const std::vector<std::string>& tokens, const RunInput& run_input)
{
  if (tokens[0] == "replicate") {
    PRINT_INPUT_ERROR("replicate must be the first effective command.");
  }

  const int num_param = tokens.size();
  if (nvt_batch_ && tokens[0] == "ensemble") {
    box.npt_batch = tokens[1] == "npt_scr" || tokens[1] == "npt_ber";
    structure_nve_ = tokens[1] == "nve";
  }
  const int max_num_param = 32;
  if (num_param > max_num_param)
    PRINT_INPUT_ERROR("The number of parameters should be less than 32.\n");

  if (tokens[0] == "restrain_oh") {
    std::vector<int> offsets;
    if (nvt_batch_ || (box.hnemd_batch && !nvt_lane_offsets_.empty())) offsets = nvt_lane_offsets_;
    else {
      const int lanes = box.batch_mode ? box.batch_count : 1;
      for (int b = 0; b <= lanes; ++b) offsets.push_back(b * (atom.number_of_atoms / lanes));
    }
    oh_wall_.configure(tokens, atom, box, offsets);
    return;
  }
  if (tokens[0] == "mc") mc_pending_ = true;

  if (tokens[0] == "hnemd_terms") {
    if (measure.hnemd_terms != -1 || tokens.size() != 2 || (tokens[1] != "on" && tokens[1] != "off"))
      PRINT_INPUT_ERROR("Use hnemd_terms on|off once per driven run.");
    measure.hnemd_terms = tokens[1] == "on";
    return;
  }
  if (tokens[0] == "hac_terms") {
    if (!box.batch_mode || box.hnemd_batch || (nvt_batch_ && !structure_nve_))
      PRINT_INPUT_ERROR("hac_terms requires nve_batch or final NVE in nvt_batch.");
    // Validated once for all waves by execute_nve_batch. This is a GPUMD measurement option.
    measure.hac_terms = tokens[1] == "on";
    return;
  }

#ifdef GPUMD_WPE_ENABLED
  if (box.hnemd_batch && tokens[0] == "wpe_batch_check_interval") {
    force.set_wpe_batch_check_interval(get_int_from_token(tokens[1], __FILE__, __LINE__));
    return;
  }
  force.wpe_process_command(tokens, atom.number_of_atoms, box,
    tokens[0] == "run" && !box.batch_mode && (!nvt_output_commands_.empty() || oh_wall_.active()) &&
      is_nep_charge_potential(first_potential_filename_));
#endif

  if (tokens[0] == "potential") {
    force.parse_potential(tokens, box, atom.type.size(), run_input);
  } else if (tokens[0] == "dp_batch") {
    if (!box.batch_mode || !box.native_force_batch || tokens.size() != 2 ||
        (tokens[1] != "on" && tokens[1] != "off"))
      PRINT_INPUT_ERROR("dp_batch requires a native batch and on or off.");
    force.set_deepmd_batch(tokens[1] == "on");
  } else if (tokens[0] == "minimize") {
    Minimize minimize;
    minimize.parse_minimize(
      tokens,
      integrate.get_fixed_group(),
      integrate.get_fixed_grouping_method(),
      force,
      box,
      atom,
      group);
  } else if (tokens[0] == "compute_phonon") {
    Hessian hessian;
    hessian.parse(tokens);
    if (!has_replicate_) {
      PRINT_INPUT_ERROR("replicate keyword not found in run.in file.");
    }
    hessian.compute(force, box, atom, group, replicate_size_);
  } else if (tokens[0] == "compute_cohesive") {
    Cohesive cohesive;
    cohesive.parse(tokens, 0);
    cohesive.compute(box, atom, group, force);
  } else if (tokens[0] == "compute_elastic") {
    Cohesive cohesive;
    cohesive.parse(tokens, 1);
    cohesive.compute(box, atom, group, force);
  } else if (tokens[0] == "change_box") {
    parse_change_box(tokens);
  } else if (tokens[0] == "velocity") {
    parse_velocity(tokens);
  } else if (tokens[0] == "ensemble") {
    integrate.parse_ensemble(tokens, atom, box, group);
  } else if (tokens[0] == "time_step") {
    parse_time_step(tokens);
  } else if (tokens[0] == "correct_velocity") {
    parse_correct_velocity(tokens, group);
  } else if (tokens[0] == "fix") {
    integrate.parse_fix(tokens, group);
  } else if (tokens[0] == "move") {
    integrate.parse_move(tokens, group);
  } else if (tokens[0] == "kspace") {
    if (has_seen_kspace_command) {
      PRINT_INPUT_ERROR("kspace can only appear once.");
    }
    has_seen_kspace_command = true;
  } else if (tokens[0] == "dftd3") {
    if (has_seen_dftd3_command) {
      PRINT_INPUT_ERROR("dftd3 can only appear once.");
    }
    has_seen_dftd3_command = true;
  } else if (tokens[0] == "run") {
    parse_run(tokens);
  } else if (!measure.parse_action(
               tokens,
               number_of_types,
               integrate,
               group,
               atom,
               box,
               force,
               first_potential_filename_)) {
    PRINT_KEYWORD_ERROR(tokens[0].c_str());
  }
}

void Run::parse_velocity(const std::vector<std::string>& tokens)
{
  const int num_param = tokens.size();
  double initial_temperature;
  int seed = 0;
  bool use_seed = false;
  if (!(num_param == 2 || num_param == 4)) {
    PRINT_INPUT_ERROR("velocity should have 1 or 3 parameters.\n");
  }

  if (!is_valid_real(tokens[1], &initial_temperature)) {
    PRINT_INPUT_ERROR("initial temperature should be a real number.\n");
  }
  if (initial_temperature <= 0.0) {
    PRINT_INPUT_ERROR("initial temperature should be a positive number.\n");
  }

  if (num_param == 4) {
    if (tokens[2] != "seed") {
      PRINT_INPUT_ERROR("The second parameter for velocity should be 'seed'.\n");
    }
    use_seed = true;
    if (!is_valid_int(tokens[3], &seed) || seed <= 0) {
      PRINT_INPUT_ERROR("seed should be a positive integer.\n");
    }
  }

  velocity.initialize_cpu(
    has_velocity_in_xyz,
    initial_temperature,
    atom,
    use_seed,
    seed);
  atom.velocity_per_atom.copy_from_host(atom.cpu_velocity_per_atom.data());
  if (!has_velocity_in_xyz) {
    printf("Initialized velocities with input T = %g K.\n", initial_temperature);
  }
}

void Run::parse_correct_velocity(
  const std::vector<std::string>& tokens, const std::vector<Group>& group)
{
  const int num_param = tokens.size();
  printf("Correct linear and angular momenta.\n");

  if (num_param != 2 && num_param != 3) {
    PRINT_INPUT_ERROR("correct_velocity should have 1 or 2 parameters.\n");
  }
  if (!is_valid_int(tokens[1], &velocity.velocity_correction_interval)) {
    PRINT_INPUT_ERROR("velocity correction interval should be an integer.\n");
  }
  if (velocity.velocity_correction_interval < 10) {
    PRINT_INPUT_ERROR("velocity correction interval should >= 10.\n");
  }

  printf("    every %d steps.\n", velocity.velocity_correction_interval);

  if (num_param == 3) {
    if (!is_valid_int(tokens[2], &velocity.velocity_correction_group_method)) {
      PRINT_INPUT_ERROR("velocity correction group method should be an integer.\n");
    }
    if (velocity.velocity_correction_group_method < 0) {
      PRINT_INPUT_ERROR("grouping method should >= 0.\n");
    }
    if (velocity.velocity_correction_group_method >= group.size()) {
      PRINT_INPUT_ERROR("grouping method should < maximum number of grouping methods.\n");
    }
  }

  if (velocity.velocity_correction_group_method < 0) {
    printf("    for the whole system.\n");
  } else {
    printf(
      "    for individual groups in group method %d.\n", velocity.velocity_correction_group_method);
  }

  velocity.do_velocity_correction = true;
}

void Run::parse_time_step(const std::vector<std::string>& tokens)
{
  const int num_param = tokens.size();
  if (num_param != 2 && num_param != 3) {
    PRINT_INPUT_ERROR("time_step should have 1 or 2 parameters.\n");
  }
  if (!is_valid_real(tokens[1], &time_step)) {
    PRINT_INPUT_ERROR("time_step should be a real number.\n");
  }
  printf("Time step for this run is %g fs.\n", time_step);
  time_step /= TIME_UNIT_CONVERSION;
  if (num_param == 3) {
    if (!is_valid_real(tokens[2], &max_distance_per_step)) {
      PRINT_INPUT_ERROR("max distance per step should be a real number.\n");
    }
    if (max_distance_per_step <= 0.0) {
      PRINT_INPUT_ERROR("max distance per step should > 0.\n");
    }
    printf("    max distance per step = %g A.\n", max_distance_per_step);
  }
}

void Run::parse_run(const std::vector<std::string>& tokens)
{
  const int num_param = tokens.size();
  int number_of_steps;
  if (num_param != 2) {
    PRINT_INPUT_ERROR("run should have 1 parameter.\n");
  }
  if (!is_valid_int(tokens[1], &number_of_steps)) {
    PRINT_INPUT_ERROR("number of steps should be an integer.\n");
  }
  if (number_of_steps <= 0) {
    PRINT_INPUT_ERROR("number of steps should be positive.\n");
  }
  if (!integrate.has_ensemble()) {
    PRINT_INPUT_ERROR("An ensemble must be specified before each run.");
  }
  printf("Run %d steps.\n", number_of_steps);

  // set target temperature for temperature-dependent NEP
  force.set_temperature_range(
    integrate.get_temperature1(), integrate.get_temperature2(), number_of_steps);

  perform_a_run(number_of_steps);
}

static __global__ void gpu_deform_atom(
  int N,
  double mu0,
  double mu1,
  double mu2,
  double mu3,
  double mu4,
  double mu5,
  double mu6,
  double mu7,
  double mu8,
  double* g_x,
  double* g_y,
  double* g_z)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N) {
    double x_old = g_x[i];
    double y_old = g_y[i];
    double z_old = g_z[i];
    g_x[i] = mu0 * x_old + mu1 * y_old + mu2 * z_old;
    g_y[i] = mu3 * x_old + mu4 * y_old + mu5 * z_old;
    g_z[i] = mu6 * x_old + mu7 * y_old + mu8 * z_old;
  }
}

void Run::parse_change_box(const std::vector<std::string>& tokens)
{
  const int num_param = tokens.size();
  if (num_param != 2 && num_param != 4 && num_param != 7) {
    PRINT_INPUT_ERROR("change_box can only have 1 or 3 or 6 parameters\n.");
  }

  double deformation_matrix[3][3] = {0.0};

  if (!is_valid_real(tokens[1], &deformation_matrix[0][0])) {
    PRINT_INPUT_ERROR("box change parameter in xx should be a number.");
  }
  deformation_matrix[1][1] = deformation_matrix[2][2] = deformation_matrix[0][0];

  if (num_param >= 4) {
    if (!is_valid_real(tokens[2], &deformation_matrix[1][1])) {
      PRINT_INPUT_ERROR("box change parameter in yy should be a number.");
    }
    if (!is_valid_real(tokens[3], &deformation_matrix[2][2])) {
      PRINT_INPUT_ERROR("box change parameter in zz should be a number.");
    }
  }

  if (num_param == 7) {
    if (!is_valid_real(tokens[4], &deformation_matrix[1][2])) {
      PRINT_INPUT_ERROR("box change parameter in yz should be a number.");
    }
    if (!is_valid_real(tokens[5], &deformation_matrix[0][2])) {
      PRINT_INPUT_ERROR("box change parameter in xz should be a number.");
    }
    if (!is_valid_real(tokens[6], &deformation_matrix[0][1])) {
      PRINT_INPUT_ERROR("box change parameter in xy should be a number.");
    }
    deformation_matrix[1][0] = deformation_matrix[0][1];
    deformation_matrix[2][0] = deformation_matrix[0][2];
    deformation_matrix[2][1] = deformation_matrix[1][2];
  }

  printf("Change box:\n");
  printf("    in xx by %g A.\n", deformation_matrix[0][0]);
  printf("    in yy by %g A.\n", deformation_matrix[1][1]);
  printf("    in zz by %g A.\n", deformation_matrix[2][2]);
  printf("    in yz and zy by strain %g.\n", deformation_matrix[1][2]);
  printf("    in xz and zx by strain %g.\n", deformation_matrix[0][2]);
  printf("    in xy and yz by strain %g.\n", deformation_matrix[0][1]);

  for (int d = 0; d < 3; ++d) {
    deformation_matrix[d][d] =
      (box.cpu_h[d * 3 + d] + deformation_matrix[d][d]) / box.cpu_h[d * 3 + d];
  }

  printf("    Deformation matrix =\n");
  for (int d1 = 0; d1 < 3; ++d1) {
    printf("        ");
    for (int d2 = 0; d2 < 3; ++d2) {
      printf("%g ", deformation_matrix[d1][d2]);
    }
    printf("\n");
  }

  printf("    Original box h = [a, b, c] is\n");
  for (int d1 = 0; d1 < 3; ++d1) {
    printf("        ");
    for (int d2 = 0; d2 < 3; ++d2) {
      printf("%g ", box.cpu_h[d1 * 3 + d2]);
    }
    printf("\n");
  }

  double h_old[9];
  for (int i = 0; i < 9; ++i) {
    h_old[i] = box.cpu_h[i];
  }

  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      double tmp = 0.0;
      for (int k = 0; k < 3; ++k) {
        tmp += deformation_matrix[r][k] * h_old[k * 3 + c];
      }
      box.cpu_h[r * 3 + c] = tmp;
    }
  }
  box.get_inverse();

  const int number_of_atoms = atom.position_per_atom.size() / 3;
  gpu_deform_atom<<<(number_of_atoms - 1) / 128 + 1, 128>>>(
    number_of_atoms,
    deformation_matrix[0][0],
    deformation_matrix[0][1],
    deformation_matrix[0][2],
    deformation_matrix[1][0],
    deformation_matrix[1][1],
    deformation_matrix[1][2],
    deformation_matrix[2][0],
    deformation_matrix[2][1],
    deformation_matrix[2][2],
    atom.position_per_atom.data(),
    atom.position_per_atom.data() + number_of_atoms,
    atom.position_per_atom.data() + number_of_atoms * 2);
  GPU_CHECK_KERNEL

  printf("    Changed box h = [a, b, c] is\n");
  for (int d1 = 0; d1 < 3; ++d1) {
    printf("        ");
    for (int d2 = 0; d2 < 3; ++d2) {
      printf("%g ", box.cpu_h[d1 * 3 + d2]);
    }
    printf("\n");
  }
}
