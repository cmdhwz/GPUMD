#include "batch_heat.cuh"
#include "slab_dynamics.cuh"
#include "compact_writer.cuh"
#include "nemd_checkpoint.cuh"
#include "interface_geometry.cuh"
#include "interface_dos.cuh"
#include "interface_shc.cuh"
#include "interface_profile_math.cuh"
#include "force/force.cuh"
#include "integrate/integrate.cuh"
#include "model/atom.cuh"
#include "model/box.cuh"
#include "model/group.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/read_file.cuh"
#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <sstream>
#include <iomanip>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <vector>

#ifdef USE_HIP
#define gpuMemcpy2DAsync hipMemcpy2DAsync
#else
#define gpuMemcpy2DAsync cudaMemcpy2DAsync
#endif

struct HeatSegment { int begin, end; };
static __global__ void heat_sample(int total, const HeatSegment* segments, int count,
  const int* indices, const double* mass, const double* velocity, const double* potential,
  bool profile, bool drift, InterfaceProfileBlockAccum* accum, int* error,
  double* row, const double* bath, int bath_count)
{
  int b = blockIdx.x;
  if (b >= count) return;
  HeatSegment s = segments[b];
  double ke = 0, pe = 0, m = 0, px = 0, py = 0, pz = 0;
  for (int at = s.begin + threadIdx.x; at < s.end; at += blockDim.x) {
    int i = indices[at];
    double mi = mass[i], x = velocity[i], y = velocity[total+i], z = velocity[2*total+i];
    ke += 0.5*mi*(x*x+y*y+z*z); if (drift) { m += mi; px += mi*x; py += mi*y; pz += mi*z; }
    if (profile) pe += potential[i];
  }
#ifndef USE_HIP
  for (int offset = 16; offset > 0; offset /= 2) {
    ke += __shfl_down_sync(0xffffffffu, ke, offset);
    if (profile) pe += __shfl_down_sync(0xffffffffu, pe, offset);
    if (drift) {
      m += __shfl_down_sync(0xffffffffu, m, offset);
      px += __shfl_down_sync(0xffffffffu, px, offset);
      py += __shfl_down_sync(0xffffffffu, py, offset);
      pz += __shfl_down_sync(0xffffffffu, pz, offset);
    }
  }
  __shared__ double sums[6][4];
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
  if (!lane) {
    sums[0][warp] = ke;
    if (profile) sums[1][warp] = pe;
    if (drift) { sums[2][warp] = m; sums[3][warp] = px; sums[4][warp] = py; sums[5][warp] = pz; }
  }
  __syncthreads();
  if (warp == 0) {
    double v0 = lane < 4 ? sums[0][lane] : 0.0;
    double v1 = (profile && lane < 4) ? sums[1][lane] : 0.0;
    double v2 = (drift && lane < 4) ? sums[2][lane] : 0.0;
    double v3 = (drift && lane < 4) ? sums[3][lane] : 0.0;
    double v4 = (drift && lane < 4) ? sums[4][lane] : 0.0;
    double v5 = (drift && lane < 4) ? sums[5][lane] : 0.0;
    for (int offset = 2; offset > 0; offset /= 2) {
      v0 += __shfl_down_sync(0xffffffffu, v0, offset);
      if (profile) v1 += __shfl_down_sync(0xffffffffu, v1, offset);
      if (drift) {
        v2 += __shfl_down_sync(0xffffffffu, v2, offset);
        v3 += __shfl_down_sync(0xffffffffu, v3, offset);
        v4 += __shfl_down_sync(0xffffffffu, v4, offset);
        v5 += __shfl_down_sync(0xffffffffu, v5, offset);
      }
    }
    if (!lane) {
      sums[0][0] = v0;
      if (profile) sums[1][0] = v1;
      if (drift) { sums[2][0] = v2; sums[3][0] = v3; sums[4][0] = v4; sums[5][0] = v5; }
    }
  }
  __syncthreads();
#else
  __shared__ double sums[6][128];
  int t = threadIdx.x;
  sums[0][t] = ke;
  if (profile) sums[1][t] = pe;
  if (drift) {
    sums[2][t] = m;
    sums[3][t] = px;
    sums[4][t] = py;
    sums[5][t] = pz;
  }
  __syncthreads();
  for (int stride = 64; stride > 0; stride /= 2) {
    if (t < stride) {
      sums[0][t] += sums[0][t + stride];
      if (profile) sums[1][t] += sums[1][t + stride];
      if (drift) for (int j = 2; j < 6; ++j) sums[j][t] += sums[j][t + stride];
    }
    __syncthreads();
  }
#endif
  if (row && b == 0) for (int i = t; i < bath_count; i += blockDim.x) row[i] = bath[i];
  if (t == 0 && interface_profile_accumulate_sample(accum[b], s.end - s.begin, drift,
      sums[0][0], profile ? sums[1][0] : 0.0, drift ? sums[2][0] : 0.0,
      drift ? sums[3][0] : 0.0, drift ? sums[4][0] : 0.0,
      drift ? sums[5][0] : 0.0, K_B) != INTERFACE_PROFILE_SAMPLE_OK) {
    atomicExch(error, 1);
  }
  if (t == 0 && row) {
    row[bath_count + b] = accum[b].temperature_samples ?
      accum[b].temperature_sum / accum[b].temperature_samples : NAN;
    accum[b] = InterfaceProfileBlockAccum{};
  }
}

struct BatchHeatOutput::Impl {
  struct Lane {
    std::vector<std::unique_ptr<Action>> slabs;
    std::string dir;
    std::shared_ptr<InterfaceGeometry> geometry;
    std::unique_ptr<Atom> atom;
    Box* box = nullptr;
    std::vector<Group>* groups = nullptr;
    int offset = 0;
    bool use_global_shc_inputs = false;
    std::vector<std::unique_ptr<Action>> actions;
    std::vector<int> intervals;
    std::vector<bool> is_shc;
    FILE* compute = nullptr;
    FILE* profile = nullptr;
    int group_start = 0, group_count = 0, bin_start = 0, bin_count = 0;
    int p_samples = 0, p_last_step = 0;
    double p_start = 0, p_time = 0, q0 = 0, q1 = 0;
  };
  struct Queue {
    GPU_Vector<double> device;
    std::vector<double> host;
    std::vector<InterfaceProfileBlockMetadata> metadata;
    int width = 0, capacity = 0, count = 0;
  };
  Queue compute_queue, profile_queue;
  BatchInterfaceDOS dos_batch;
  BatchInterfaceSHC shc_batch;
#ifndef USE_HIP
  cudaStream_t stats_stream = nullptr;
#endif
  std::vector<Lane> lanes;
  int compute_interval = 0, compute_block_size = 0, compute_samples = 0;
  int profile_interval = 0, profile_block_size = 0;
  int flux_interval = 0;
  bool stress = false;
  int total = 0, number_of_steps = 0, checkpoint_interval = 0;
  std::vector<std::string> checkpoint_directories;
  std::vector<int> checkpoint_offsets;
  const std::vector<Box>* checkpoint_boxes = nullptr;
  const std::vector<std::vector<Group>>* checkpoint_groups = nullptr;
  std::vector<std::vector<char>> checkpoint_meta;
  bool drift = false;
  int merge = 0;
  std::unique_ptr<CompactWriter> writer;
  GPU_Vector<int> group_indices, bin_indices, error;
  GPU_Vector<HeatSegment> group_segments, bin_segments;
  GPU_Vector<InterfaceProfileBlockAccum> group_accum, bin_accum;
  std::vector<InterfaceProfileBlockAccum> group_results, bin_results;
  std::vector<double> energy;
  const double* energy_device = nullptr;
  void copy_energy() {
    CHECK(gpuMemcpy(energy.data(), energy_device, energy.size()*sizeof(double), gpuMemcpyDeviceToHost));
    for (size_t k=0; k<lanes.size(); ++k) { lanes[k].q0=energy[2*k]; lanes[k].q1=energy[2*k+1]; }
  }
  void check_error() { int e; error.copy_to_host(&e); if (e) PRINT_INPUT_ERROR("Invalid batch heat profile sample.\n"); }
  void drain(Queue& q, bool profile) {
    if (!q.count) return;
    check_error();
    CHECK(gpuMemcpy(q.host.data(), q.device.data(), q.count * q.width * sizeof(double), gpuMemcpyDeviceToHost));
    const int bath_count = 2 * lanes.size();
    for (size_t k = 0; k < lanes.size(); ++k) {
      auto& lane = lanes[k];
      std::vector<char> bytes;
      if (profile) bytes.reserve(size_t(q.count) * (6 * sizeof(double) + size_t(lane.bin_count) * sizeof(float)));
      else bytes.reserve(size_t(q.count) * (size_t(lane.group_count + 2) * 24 + 1));
      auto append = [&bytes](const void* p, size_t n) {
        const char* c = static_cast<const char*>(p); bytes.insert(bytes.end(), c, c + n);
      };
      for (int r = 0; r < q.count; ++r) {
        const double* row = q.host.data() + r * q.width;
        if (profile) {
          const auto& m = q.metadata[r];
          const double record[] = {double(m.step), m.start_time_ps, m.time_ps, double(m.samples), row[2*k], row[2*k+1]};
          append(record, sizeof(record));
          for (int j = 0; j < lane.bin_count; ++j) {
            float t = float(row[bath_count + lane.bin_start + j]); append(&t, sizeof(t));
          }
        } else {
          char field[64];
          auto append_value = [&](double value) {
            const int length = std::snprintf(field, sizeof(field), "%15.6e", value);
            if (length < 0 || static_cast<size_t>(length) >= sizeof(field)) PRINT_INPUT_ERROR("Failed to format batch compute output.\n");
            append(field, length);
          };
          for (int j = 0; j < lane.group_count; ++j) append_value(row[bath_count + lane.group_start + j]);
          append_value(row[2*k]); append_value(row[2*k+1]);
          const char newline = '\n'; append(&newline, 1);
        }
      }
      writer->write(profile ? lane.profile : lane.compute, std::move(bytes));
    }
    q.count = 0;
    q.metadata.clear();
  }
  void flush_profile(Lane& lane) {
    if (!lane.p_samples) return;
    const auto& bins = lane.geometry->bins();
    for (int j = 0; j < lane.bin_count; ++j) {
      auto& a = bin_results[lane.bin_start+j]; const auto& b = bins[j]; double inv = 1.0/lane.p_samples;
      double t = a.temperature_samples ? a.temperature_sum/a.temperature_samples : NAN;
      fprintf(lane.profile, "%d %.10e %.10e %d %.10e %.10e %.10e %d %d %d %.10e %.10e %.10e %.10e %.10e %d %llu %.10e %.10e\n",
        lane.p_last_step, lane.p_time, lane.p_start, j, b.lower_A, b.upper_A, (b.lower_A+b.upper_A)*0.5,
        b.material_id, b.bath_mask, b.interface_crossing, a.atom_count_sum*inv, a.kinetic_sum*inv,
        a.potential_sum*inv, t, a.dof_sum*inv, lane.p_samples, a.temperature_samples, lane.q0, lane.q1);
    }
    lane.p_samples = 0;
    if (ferror(lane.profile) || fflush(lane.profile) != 0) PRINT_INPUT_ERROR("Failed to write batch interface profile.\n");
  }
};
BatchHeatOutput::BatchHeatOutput() = default;
BatchHeatOutput::~BatchHeatOutput() = default;
static bool safe_name(const std::string& s) { return !s.empty() && s != "." && s != ".." && s.find('/') == s.npos && s.find('\\') == s.npos; }
static std::vector<int> make_indices(const std::vector<int>& labels, std::vector<HeatSegment>& segments)
{
  std::vector<int> counts(segments.size(), 0);
  for (int label : labels) if (label >= 0) ++counts[label];
  int offset = 0;
  for (size_t i = 0; i < segments.size(); ++i) {
    segments[i].begin = offset;
    offset += counts[i];
    segments[i].end = offset;
    counts[i] = segments[i].begin;
  }
  std::vector<int> indices(offset ? offset : 1);
  for (size_t i = 0; i < labels.size(); ++i)
    if (labels[i] >= 0) indices[counts[labels[i]]++] = static_cast<int>(i);
  return indices;
}
static int positive(const std::string& s) { int n; if (!is_valid_int(s, &n) || n <= 0) PRINT_INPUT_ERROR("Batch heat interval must be positive.\n"); return n; }
void BatchHeatOutput::initialize(const std::vector<std::vector<std::string>>& commands,
  const std::vector<std::string>& directories, std::vector<Box>& boxes,
  std::vector<std::vector<Group>>& groups, const std::vector<int>& offsets,
  Atom& atom, Integrate& integrate, Force& force, const RunInput& input,
  const std::string& potential_file, int number_of_types, double time_step, int number_of_steps)
{
  if (commands.empty()) return;
  impl_.reset(new Impl);
  auto& state = *impl_;
  state.total = atom.number_of_atoms;
  state.number_of_steps = number_of_steps;
  int method = -1;
  std::string config, prefix, output;
  std::vector<std::vector<std::string>> spectra;
  for (const auto& c : commands) {
    if (c[0] == "nemd_output") {
      state.merge = positive(c[2]);
      state.writer.reset(new CompactWriter);
    } else if (c[0] == "nemd_checkpoint") {
      if (!state.writer || state.checkpoint_interval || c.size() != 2) PRINT_INPUT_ERROR("Invalid batch checkpoint configuration.\n");
      state.checkpoint_interval = positive(c[1]);
      state.checkpoint_directories = directories; state.checkpoint_offsets = offsets;
      state.checkpoint_boxes = &boxes; state.checkpoint_groups = &groups;
      state.checkpoint_meta = build_nemd_checkpoint_meta(offsets, groups, atom);
    } else if (c[0] == "compute") {
      if (state.compute_interval || c.size() != 5 || c[4] != "temperature" || !is_valid_int(c[1], &method) || method < 0)
        PRINT_INPUT_ERROR("Batch compute requires one temperature command.\n");
      state.compute_interval = positive(c[2]); state.compute_block_size = positive(c[3]);
    } else if (c[0] == "interface_geometry") {
      if (!config.empty() || c.size() != 3 || !safe_name(c[2])) PRINT_INPUT_ERROR("Invalid batch interface_geometry.\n");
      config = c[1]; prefix = c[2];
    } else if (c[0] == "compute_interface_profile") {
      if (state.profile_interval || config.empty() || (c.size() != 5 && c.size() != 7) || (c[3] != "yes" && c[3] != "no") || !safe_name(c[4]))
        PRINT_INPUT_ERROR("Invalid batch compute_interface_profile.\n");
      state.profile_interval = positive(c[1]); state.profile_block_size = positive(c[2]); state.drift = c[3] == "yes"; output = c[4];
      state.stress = c.size() == 7 && c[6] == "1";
    } else if (c[0] == "compute_local_flux_series") {
      state.flux_interval = positive(c[1]);
    } else if (c[0] == "compute_interface_dos" || c[0] == "compute_interface_shc") {
      if (config.empty() || !spectrum_prefix(c) || !safe_name(c[spectrum_prefix(c)]))
        PRINT_INPUT_ERROR("Invalid batch interface spectrum command.\n");
      spectra.push_back(c);
    }
  }
  std::vector<int> group_labels(state.total, -1), bin_labels(state.total, -1);
  std::vector<HeatSegment> group_segments, bin_segments;
  state.lanes.resize(directories.size());
  state.energy.resize(2 * directories.size());
  state.energy_device = integrate.batch_heat_energy();
  if (!state.energy_device) PRINT_INPUT_ERROR("Batch heat output requires heat_lan energy accounting.\n");
#ifndef USE_HIP
  if (state.writer && !state.stats_stream) {
    int least_prio = 0, greatest_prio = 0;
    CHECK(cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio));
    CHECK(cudaStreamCreateWithPriority(&state.stats_stream, cudaStreamNonBlocking, least_prio));
  }
#endif
  for (size_t k = 0; k < directories.size(); ++k) {
    auto& lane = state.lanes[k];
    lane.dir = directories[k];
    const int begin = offsets[k], end = offsets[k + 1], n = end - begin;
    for (const auto& c : commands) if (slab_command(c[0])) {
#ifndef USE_HIP
      auto a = slab_action(c, lane.dir + "/", begin, n, state.writer.get(), state.stats_stream);
#else
      auto a = slab_action(c, lane.dir + "/", begin, n, state.writer.get(), nullptr);
#endif
      a->pre_run(number_of_steps, time_step, integrate, groups[k], atom, boxes[k], force);
      lane.box = &boxes[k]; lane.groups = &groups[k];
      lane.slabs.push_back(std::move(a));
    }
    if (state.compute_interval) {
      if (method >= static_cast<int>(groups[k].size())) PRINT_INPUT_ERROR("Batch compute grouping method is invalid.\n");
      const auto& group = groups[k][method];
      lane.group_start = group_segments.size();
      lane.group_count = group.number;
      group_segments.resize(group_segments.size() + group.number);
      for (int i = 0; i < n; ++i) {
        bool fixed = integrate.get_fixed_group() >= 0 &&
          groups[k][integrate.get_fixed_grouping_method()].cpu_label[i] == integrate.get_fixed_group();
        bool moving = integrate.get_move_group() >= 0 &&
          groups[k][integrate.get_move_grouping_method()].cpu_label[i] == integrate.get_move_group();
        if (!fixed && !moving) group_labels[begin+i] = lane.group_start + group.cpu_label[i];
      }
      lane.compute = state.writer ? state.writer->open(lane.dir + "/compute.out", true) : my_fopen((lane.dir + "/compute.out").c_str(), "a");
    }
    if (!config.empty()) {
      std::string cfg = lane.dir + "/" + config;
      FILE* f = fopen(cfg.c_str(), "r");
      if (f) {
        if (fclose(f) != 0) PRINT_INPUT_ERROR("Failed to close interface geometry config.\n");
      } else if (errno == ENOENT) {
        cfg = config;
      } else {
        PRINT_INPUT_ERROR("Failed to read case interface geometry config.\n");
      }
      lane.geometry.reset(new InterfaceGeometry(cfg, lane.dir + "/" + prefix));
      lane.atom.reset(new Atom);
      Atom& local = *lane.atom;
      lane.box = &boxes[k]; lane.groups = &groups[k]; lane.offset = begin;
      local.number_of_atoms = n;
      local.cpu_type.assign(atom.cpu_type.begin()+begin, atom.cpu_type.begin()+end);
      local.cpu_atom_symbol.assign(atom.cpu_atom_symbol.begin()+begin,atom.cpu_atom_symbol.begin()+end);
      local.cpu_mass.assign(atom.cpu_mass.begin()+begin, atom.cpu_mass.begin()+end);
      local.position_per_atom.resize(3 * static_cast<size_t>(n));
      for (int d = 0; d < 3; ++d) {
        CHECK(gpuMemcpy(local.position_per_atom.data() + d * n,
          atom.position_per_atom.data() + d * state.total + begin,
          n * sizeof(double), gpuMemcpyDeviceToDevice));
      }
      lane.geometry->initialize(local, boxes[k], groups[k], integrate);
      lane.geometry->write_outputs();
      if (state.stress) for (const auto& c : commands) if (c[0] == "compute_interface_profile") {
#ifndef USE_HIP
        auto a = stress_action(c, lane.geometry, lane.dir + "/", begin, state.writer.get(), state.stats_stream);
#else
        auto a = stress_action(c, lane.geometry, lane.dir + "/", begin, state.writer.get(), nullptr);
#endif
        a->pre_run(number_of_steps, time_step, integrate, groups[k], atom, boxes[k], force);
        lane.slabs.push_back(std::move(a));
      }
      if (!spectra.empty()) {
        for (auto c : spectra) {
          const bool shc = c[0] == "compute_interface_shc";
          const size_t prefix_index = spectrum_prefix(c);
          c[prefix_index] = lane.dir + "/" + c[prefix_index];
          lane.intervals.push_back(positive(c[1]));
          lane.is_shc.push_back(shc);
          if (shc) {
            if (force.get_number_of_potentials() != 1)
              PRINT_INPUT_ERROR("Batch interface SHC requires exactly one potential.\n");
            std::unique_ptr<ComputeInterfaceSHC> action(new ComputeInterfaceSHC(c, lane.geometry));
            if (state.writer) action->set_compact(state.writer.get(), state.merge);
            action->set_batch_velocity(atom.velocity_per_atom.data() + begin, state.total, begin);
            action->set_batch_inputs(&atom.type, &atom.position_per_atom);
            action->set_batch_observer(potential_file, input, n, integrate.batch_heat_energy() + 2 * k);
            if (!action->uses_batch_cache_inputs() && local.type.size() == 0) {
              local.type.resize(n);
              CHECK(gpuMemcpy(local.type.data(), atom.type.data() + begin, n * sizeof(int), gpuMemcpyDeviceToDevice));
              local.potential_per_atom.resize(n);
              local.force_per_atom.resize(3 * static_cast<size_t>(n));
              local.virial_per_atom.resize(9 * static_cast<size_t>(n));
            }
            lane.actions.push_back(std::move(action));
          } else {
            std::unique_ptr<ComputeInterfaceDOS> action(new ComputeInterfaceDOS(c, lane.geometry, number_of_types));
            if (state.writer) action->set_compact(state.writer.get(), state.merge);
            action->set_batch_velocity(atom.velocity_per_atom.data() + begin, state.total);
            lane.actions.push_back(std::move(action));
          }
          lane.actions.back()->pre_run(number_of_steps, time_step, integrate, groups[k], local, boxes[k], force);
        }
      }
      lane.use_global_shc_inputs = true;
      for (auto& action : lane.actions) {
        auto* shc = dynamic_cast<ComputeInterfaceSHC*>(action.get());
        if (shc && !shc->uses_batch_cache_inputs()) lane.use_global_shc_inputs = false;
      }
      if (lane.use_global_shc_inputs) {
        GPU_Vector<double> empty_position;
        local.position_per_atom.swap(empty_position);
      }
      if (state.profile_interval) {
        lane.bin_start = bin_segments.size();
        lane.bin_count = lane.geometry->bin_count();
        bin_segments.resize(bin_segments.size() + lane.bin_count);
        for (int i = 0; i < n; ++i) {
          int bin = interface_profile_atom_bin(lane.geometry->atom_bin()[i],
            lane.geometry->atom_fixed()[i], lane.geometry->atom_moving()[i]);
          if (bin >= 0) bin_labels[begin+i] = lane.bin_start + bin;
        }
        if (state.writer) {
          lane.profile = state.writer->open(lane.dir + "/" + output);
          std::ostringstream header;
          header << "NEMD1 PROFILE " << lane.bin_count << " " << (state.drift ? 1 : 0)
            << " " << state.profile_interval << " " << std::setprecision(17)
            << time_step * TIME_UNIT_CONVERSION << " " << state.profile_block_size << " " << prefix << "\n";
          const std::string text = header.str();
          std::vector<char> bytes(text.begin(), text.end());
          std::vector<int32_t> counts(lane.bin_count, 0);
          for (int i = 0; i < n; ++i) {
            int bin = bin_labels[begin+i];
            if (bin >= 0) ++counts[bin - lane.bin_start];
          }
          const char* raw = reinterpret_cast<const char*>(counts.data());
          bytes.insert(bytes.end(), raw, raw + counts.size() * sizeof(int32_t));
          state.writer->write(lane.profile, std::move(bytes));
        } else {
        lane.profile = my_fopen((lane.dir + "/" + output).c_str(), "wx");
        fprintf(lane.profile,
          "# compute_interface_profile version 3\n# axis %c\n# timestep_fs %.10e\n"
          "# sample_interval %d\n# output_interval_samples %d\n# bin_width_A %.10e\n"
          "# box_thickness_A %.10e\n# cross_section_A2 %.10e\n# pbc %d %d %d\n"
          "# geometry_valid orthogonal_static_runtime_checked\n# bin_count %d\n"
          "# geometry_source %s_geometry.json\n# fixed_reference_mapping yes\n# interfaces_A",
          "xyz"[lane.geometry->axis()], time_step * TIME_UNIT_CONVERSION,
          state.profile_interval, state.profile_block_size, lane.geometry->bin_width_A(),
          lane.geometry->box_length_A(), lane.geometry->cross_section_A2(), boxes[k].pbc_x,
          boxes[k].pbc_y, boxes[k].pbc_z, lane.bin_count, prefix.c_str());
        for (double plane : lane.geometry->interfaces_A()) fprintf(lane.profile, " %.10e", plane);
        fprintf(lane.profile,
          "\n# material_id and bath_mask come from prefix_bins.dat\n# remove_bin_drift %d\n"
          "# temperature_dof 3*N-3*remove_bin_drift\n# bath_energy_sign system_to_bath\n"
          "# columns step time_ps block_start_ps bin_id coordinate_min_A coordinate_max_A "
          "coordinate_center_A material_id bath_mask interface_crossing atom_count "
          "kinetic_energy_eV potential_energy_eV temperature_K dof samples temperature_samples "
          "bath_source_eV bath_sink_eV\n", state.drift ? 1 : 0);
        }
      }
    }
  }
  if (state.writer) {
#ifndef USE_HIP
    if (!state.stats_stream) {
      int least_prio = 0, greatest_prio = 0;
      CHECK(cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio));
      CHECK(cudaStreamCreateWithPriority(&state.stats_stream, cudaStreamNonBlocking, least_prio));
    }
#endif
    std::vector<ComputeInterfaceDOS*> dos_actions;
    for (auto& lane : state.lanes) for (auto& action : lane.actions) {
      auto* dos = dynamic_cast<ComputeInterfaceDOS*>(action.get());
      if (dos) dos_actions.push_back(dos);
    }
#ifndef USE_HIP
    state.dos_batch.initialize(dos_actions, state.stats_stream);
#else
    state.dos_batch.initialize(dos_actions);
#endif
    std::vector<ComputeInterfaceSHC*> shc_actions;
    std::vector<Box*> shc_boxes;
    for (auto& lane : state.lanes) for (auto& action : lane.actions) {
      auto* shc = dynamic_cast<ComputeInterfaceSHC*>(action.get());
      if (shc) { shc_actions.push_back(shc); shc_boxes.push_back(lane.box); }
    }
#ifndef USE_HIP
    state.shc_batch.initialize(shc_actions, shc_boxes, state.stats_stream);
#else
    state.shc_batch.initialize(shc_actions, shc_boxes);
#endif
  }
  if (state.compute_interval) {
    std::vector<int> indices = make_indices(group_labels, group_segments);
    state.group_indices.resize(indices.size()); state.group_indices.copy_from_host(indices.data());
    state.group_segments.resize(group_segments.size()); state.group_segments.copy_from_host(group_segments.data());
    state.group_results.resize(group_segments.size()); state.group_accum.resize(group_segments.size()); state.group_accum.copy_from_host(state.group_results.data());
  }
  if (state.profile_interval) {
    std::vector<int> indices = make_indices(bin_labels, bin_segments);
    state.bin_indices.resize(indices.size()); state.bin_indices.copy_from_host(indices.data());
    state.bin_segments.resize(bin_segments.size()); state.bin_segments.copy_from_host(bin_segments.data());
    state.bin_results.resize(bin_segments.size()); state.bin_accum.resize(bin_segments.size()); state.bin_accum.copy_from_host(state.bin_results.data());
  }
  state.error.resize(1, 0);
  if (state.writer) {
    auto setup = [&](Impl::Queue& q, size_t segments, int interval, int block) {
      if (!interval) return;
      const long long output_steps = static_cast<long long>(interval) * block;
      q.capacity = output_steps > 32 ? 8 : 32;
      const size_t max_elements = 64 * 1024 * 1024 / sizeof(double);
      if (2 * state.lanes.size() + segments > max_elements) PRINT_INPUT_ERROR("Compact output row exceeds scratch limit.\n");
      q.width = int(2 * state.lanes.size() + segments);
      q.capacity = std::min(q.capacity, int(max_elements / q.width));
      q.host.resize(size_t(q.capacity) * q.width);
      q.device.resize(q.host.size());
    };
    setup(state.compute_queue, state.group_results.size(), state.compute_interval, state.compute_block_size);
    setup(state.profile_queue, state.bin_results.size(), state.profile_interval, state.profile_block_size);
  }
}
CompactWriter* BatchHeatOutput::compact_writer() const { return impl_ ? impl_->writer.get() : nullptr; }

bool BatchHeatOutput::needs_virial(int step) const
{
  return impl_ && ((impl_->stress && (step+1)%impl_->profile_interval == 0) ||
                   (impl_->flux_interval && (step+1)%impl_->flux_interval == 0));
}

bool BatchHeatOutput::needs_potential(int step) const
{
  return impl_ && !impl_->writer && impl_->profile_interval && (step + 1) % impl_->profile_interval == 0;
}

void BatchHeatOutput::prepare_force(int step, Force& force)
{
  if (!impl_) return;
  impl_->shc_batch.prepare_force(step, force);
}

void BatchHeatOutput::sample(int step, double global_time, Atom& atom, Integrate& integrate,
  Force& force, GPU_Vector<double>& thermo, double time_step)
{
  if (!impl_) return;
  auto& state = *impl_;
  for (auto& lane : state.lanes) for (auto& a : lane.slabs)
    a->end_of_step(state.number_of_steps, step, -1, -1, global_time, 0, integrate,
                   *lane.box, *lane.groups, thermo, atom, force);
  if (state.checkpoint_interval && (step + 1) % state.checkpoint_interval == 0)
    write_nemd_checkpoint(*state.writer, state.checkpoint_directories, state.checkpoint_offsets,
      *state.checkpoint_boxes, *state.checkpoint_groups, atom, state.energy_device, step + 1,
      ((step + 1) / state.checkpoint_interval - 1) % 2, &state.checkpoint_meta);
  state.dos_batch.sample(step, global_time, time_step);
  bool due = false, shc_due = false;
  if (!state.lanes.empty()) {
    const auto& first = state.lanes.front();
    for (size_t j = 0; j < first.actions.size(); ++j) {
      const bool sampled = (step + 1) % first.intervals[j] == 0;
      if (!state.writer || first.is_shc[j]) due = due || sampled;
      shc_due = shc_due || (sampled && first.is_shc[j]);
    }
  }
  if (shc_due) state.shc_batch.sample(step, force);
  if (due || step == 0) {
    for (auto& lane : state.lanes) {
      if (shc_due && !lane.use_global_shc_inputs) {
        const size_t width = lane.atom->number_of_atoms * sizeof(double);
        const size_t pitch = state.total * sizeof(double);
        CHECK(gpuMemcpy2DAsync(lane.atom->position_per_atom.data(), width,
          atom.position_per_atom.data() + lane.offset, pitch, width, 3, gpuMemcpyDeviceToDevice, 0));
      }
      for (size_t j = 0; j < lane.actions.size(); ++j) {
        if (state.writer && !lane.is_shc[j]) continue;
        if (step != 0 && (step + 1) % lane.intervals[j] != 0) continue;
        auto& action = *lane.actions[j];
        action.pre_force(step, time_step, integrate, *lane.groups, *lane.atom, *lane.box, force);
        action.post_force(step, time_step, integrate, *lane.groups, *lane.atom, *lane.box, force);
      }
    }
    if (shc_due) state.shc_batch.capture(step);
    for (auto& lane : state.lanes) {
      for (size_t j = 0; j < lane.actions.size(); ++j) {
        if (state.writer && !lane.is_shc[j]) continue;
        if (step != 0 && (step + 1) % lane.intervals[j] != 0) continue;
        lane.actions[j]->end_of_step(state.number_of_steps, step, integrate.get_fixed_group(), integrate.get_move_group(),
          global_time, integrate.get_temperature1(), integrate, *lane.box, *lane.groups, thermo, *lane.atom, force);
      }
    }
  }
  const bool compute_sample = state.compute_interval && (step + 1) % state.compute_interval == 0;
  const bool profile_sample = state.profile_interval && (step + 1) % state.profile_interval == 0;
  const bool compact_compute_output = state.writer && compute_sample && state.compute_samples + 1 == state.compute_block_size;
  const bool compact_profile_output = state.writer && profile_sample &&
    (state.lanes[0].p_samples + 1 == state.profile_block_size || step + 1 > state.number_of_steps - state.profile_interval);
  if (compute_sample) {
    heat_sample<<<state.group_results.size(), 128>>>(state.total, state.group_segments.data(),
      state.group_results.size(), state.group_indices.data(), atom.mass.data(),
      atom.velocity_per_atom.data(), atom.potential_per_atom.data(), false, false,
      state.group_accum.data(), state.error.data(), compact_compute_output ?
      state.compute_queue.device.data() + state.compute_queue.count * state.compute_queue.width : nullptr,
      state.energy_device, int(state.energy.size()));
    GPU_CHECK_KERNEL
    ++state.compute_samples;
  }
  if (profile_sample) {
    heat_sample<<<state.bin_results.size(), 128>>>(state.total, state.bin_segments.data(),
      state.bin_results.size(), state.bin_indices.data(), atom.mass.data(),
      atom.velocity_per_atom.data(), atom.potential_per_atom.data(), !state.writer, state.drift,
      state.bin_accum.data(), state.error.data(), compact_profile_output ?
      state.profile_queue.device.data() + state.profile_queue.count * state.profile_queue.width : nullptr,
      state.energy_device, int(state.energy.size()));
    GPU_CHECK_KERNEL
    for (auto& lane : state.lanes) {
      if (!lane.p_samples) lane.p_start = global_time * TIME_UNIT_CONVERSION / 1000;
      ++lane.p_samples;
      lane.p_last_step = step + 1;
      lane.p_time = global_time * TIME_UNIT_CONVERSION / 1000;
    }
  }
  if (state.writer) {
    if (compact_compute_output) {
      state.compute_samples = 0;
      if (++state.compute_queue.count == state.compute_queue.capacity) state.drain(state.compute_queue, false);
    }
    if (compact_profile_output) {
      auto& lane = state.lanes[0];
      InterfaceProfileBlockMetadata m;
      m.step = lane.p_last_step; m.start_time_ps = lane.p_start; m.time_ps = lane.p_time; m.samples = lane.p_samples;
      state.profile_queue.metadata.push_back(m);
      for (auto& l : state.lanes) l.p_samples = 0;
      if (++state.profile_queue.count == state.profile_queue.capacity) state.drain(state.profile_queue, true);
    }
    return;
  }
  const bool compute_output = compute_sample && state.compute_samples == state.compute_block_size;
  const bool profile_output = profile_sample &&
    (state.lanes[0].p_samples == state.profile_block_size ||
     step + 1 > state.number_of_steps - state.profile_interval);
  if (compute_output || profile_output) state.copy_energy();
  if (compute_output) {
    state.check_error();
    state.group_accum.copy_to_host(state.group_results.data());
    for (auto& lane : state.lanes) {
      for (int j = 0; j < lane.group_count; ++j) {
        const auto& value = state.group_results[lane.group_start + j];
        fprintf(lane.compute, "%15.6e", value.temperature_samples ?
          value.temperature_sum / value.temperature_samples : NAN);
      }
      fprintf(lane.compute, "%15.6e%15.6e\n", lane.q0, lane.q1);
      if (ferror(lane.compute) || fflush(lane.compute) != 0)
        PRINT_INPUT_ERROR("Failed to write batch compute output.\n");
    }
    CHECK(gpuMemset(state.group_accum.data(), 0,
      state.group_results.size() * sizeof(InterfaceProfileBlockAccum)));
    state.compute_samples = 0;
  }
  if (profile_output) {
    state.check_error();
    state.bin_accum.copy_to_host(state.bin_results.data());
    for (auto& lane : state.lanes) state.flush_profile(lane);
    CHECK(gpuMemset(state.bin_accum.data(), 0,
      state.bin_results.size() * sizeof(InterfaceProfileBlockAccum)));
  }
}

void BatchHeatOutput::finish(Integrate& integrate, double time_step)
{
  if (!impl_) return;
  impl_->dos_batch.finish();
  impl_->shc_batch.finish();
#ifndef USE_HIP
  if (impl_->stats_stream) CHECK(cudaStreamSynchronize(impl_->stats_stream));
#endif
  if (impl_->writer) { impl_->drain(impl_->compute_queue, false); impl_->drain(impl_->profile_queue, true); impl_->check_error(); }
  for (auto& lane : impl_->lanes) {
    for (auto& a : lane.slabs)
      a->post_run(*lane.atom, *lane.box, integrate, impl_->number_of_steps, time_step, integrate.get_temperature1());
    for (auto& action : lane.actions)
      action->post_run(*lane.atom, *lane.box, integrate, impl_->number_of_steps, time_step, integrate.get_temperature1());
    if (!impl_->writer && lane.compute && fclose(lane.compute) != 0) PRINT_INPUT_ERROR("Failed to close batch compute output.\n");
    if (!impl_->writer && lane.profile && fclose(lane.profile) != 0) PRINT_INPUT_ERROR("Failed to close batch profile output.\n");
  }
  if (impl_->writer) impl_->writer->finish();
  impl_->lanes.clear();
#ifndef USE_HIP
  if (impl_->stats_stream) { CHECK(cudaStreamDestroy(impl_->stats_stream)); impl_->stats_stream = nullptr; }
#endif
  impl_.reset();
}
