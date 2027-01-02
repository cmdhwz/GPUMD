#include "pimd_batch.cuh"
#include "utilities/error.cuh"
#include "utilities/run_input.cuh"

#include "pimd_batch_checkpoint.cuh"
#include "utilities/read_file.cuh"
#include <cctype>

namespace {
int positive(const std::string& s)
{
  int value;
  if (!is_valid_int(s, &value) || value <= 0) PRINT_INPUT_ERROR("Expected a positive pimd_batch integer.");
  return value;
}

std::string filename_key(const std::string& name)
{
  if (name.empty() || name == "." || name == ".." || name.find_first_of("/\\:*?\"<>|") != name.npos ||
      name.back() == '.' || name.back() == ' ')
    PRINT_INPUT_ERROR("pimd_batch needs a plain filename or directory name.");
  std::string key(name);
  for (char& c : key) {
    if (static_cast<unsigned char>(c) < 32) PRINT_INPUT_ERROR("Invalid pimd_batch filename.");
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return key;
}
} // namespace

PimdRestartDump parse_pimd_dump(const std::vector<std::string>& t)
{
  if (t.size() < 2 || t.size() > 4 || (t.size() == 4 && t[3] != "cdf" && t[3] != "xyz"))
    PRINT_INPUT_ERROR("Use dump_pimd_restart <interval> [directory|- [xyz|cdf]].");
  PimdRestartDump dump;
  dump.interval = positive(t[1]);
  dump.cdf = t.size() == 4 && t[3] == "cdf";
#ifndef USE_NETCDF
  if (dump.cdf) PRINT_INPUT_ERROR("CDF restart requires rebuilding with USE_NETCDF=1.");
#endif
  if (t.size() >= 3 && !(t.size() == 4 && t[2] == "-")) {
    filename_key(t[2]);
    dump.backups = t[2];
  }
  return dump;
}

#if !defined(USE_NEPCG)
#include "batch_pressure.cuh"
#include "integrate/ensemble_pimd.cuh"
#include "force/dp.cuh"
#include "force/force.cuh"
#include "integrate/integrate.cuh"
#include "measure/dump_beads.cuh"
#include "measure/dump_restart.cuh"
#include "measure/dump_thermo.cuh"
#include "measure/dump_xyz.cuh"
#include "measure/qhc.cuh"
#include "measure/proton_ring.cuh"

#include "velocity.cuh"
#include <algorithm>
#include <cerrno>
#include <climits>
#include <chrono>
#include <ctime>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <sys/stat.h>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dirent.h>
#endif

class DP;

namespace {
using Tokens = std::vector<std::string>;
bool qhc_output_name(const std::string& name)
{
  for (const auto& family : {std::make_pair(std::string("qhc"), std::string(".out")),
                             std::make_pair(std::string("qhc_blocks"), std::string(".out")),
                             std::make_pair(std::string("qhc_stream"), std::string(".bin"))}) {
    if (name == family.first + family.second) return true;
    const std::string prefix = family.first + "_";
    if (name.size() <= prefix.size() + family.second.size() || name.compare(0, prefix.size(), prefix) ||
        name.compare(name.size() - family.second.size(), family.second.size(), family.second)) continue;
    const auto end = name.end() - family.second.size();
    if (std::all_of(name.begin() + prefix.size(), end, [](unsigned char c) { return std::isdigit(c); })) return true;
  }
  return false;
}
struct Segment {
  Tokens ensemble;
  Tokens proton;
  std::map<std::string, Tokens> case_ensembles;

  const Tokens& ensemble_for(const std::string& name) const
  {
    const auto entry = case_ensembles.find(name);
    return entry == case_ensembles.end() ? ensemble : entry->second;
  }
  std::vector<Tokens> dumps;
  int steps = 0;
  double dt = 1.0 / TIME_UNIT_CONVERSION;
  PimdRestartDump restart;
};
struct Settings {
  Tokens potential, kspace;
  bool qnep = false, wpe = false;
  std::vector<Segment> segments;
  int maximum = 0, beads = 0, force_batch = 0;
  std::map<std::string, int> case_beads;
  int beads_for(const std::string& name) const {
    const auto it = case_beads.find(name);
    return it == case_beads.end() ? beads : it->second;
  }
  unsigned long long seed = 0;
  bool batch_force = true, resume = false;
  bool deepmd() const { return potential.size() == 3; }
  std::string source, restart;
  std::string model_hashes;
};

Settings parse(const RunInput& input, const RunInputLine* command)
{
  Settings s;
  if (command->tokens.size() != 3 && !(command->tokens.size() == 4 && command->tokens[3] == "wpe"))
    PRINT_INPUT_ERROR("Use pimd_batch <simultaneous trajectories> <directory or multiframe.xyz> [wpe].");
  s.wpe = command->tokens.size() == 4;
  s.maximum = positive(command->tokens[1]);
  s.source = command->tokens[2];
  Segment segment;
  bool seen = false, pending = false, dp_option = false;
  std::set<std::string> reserved{"model.xyz", "thermo.out", "restart_beads.xyz", "restart_beads.xyz.tmp"};
  std::set<std::string> xyz_names, backup_names;
  bool centroid_restart = false;
  for (const auto& line : input.lines()) {
    const Tokens& t = line.tokens;
    if (t.empty()) continue;
    if (!seen && &line != command) PRINT_INPUT_ERROR("pimd_batch must be the first command.");
    if (&line == command) { seen = true; continue; }
    if (t[0] == "potential" && (t.size() == 2 || t.size() == 3) && s.potential.empty() && s.segments.empty()) {
      s.potential = t;
    } else if (t[0] == "pimd_force_batch" && t.size() == 2 && s.segments.empty() && !s.force_batch) {
      s.force_batch = positive(t[1]);
    } else if (t[0] == "dp_batch" && t.size() == 2 && s.segments.empty() &&
               (t[1] == "on" || t[1] == "off")) {
      dp_option = true;
      s.batch_force = t[1] == "on";
    } else if (t[0] == "kspace" && s.kspace.empty() && s.segments.empty()) {
      double spacing;
      if (!((t.size() == 2 && (t[1] == "ewald" || t[1] == "pppm")) ||
            (t.size() == 3 && t[1] == "pppm" && is_valid_real(t[2], &spacing) &&
             std::isfinite(spacing) && spacing >= 0.2 && spacing <= 2.0)))
        PRINT_INPUT_ERROR("kspace requires ewald or pppm [spacing between 0.2 and 2.0].");
      s.kspace = t;
    } else if (t[0] == "seed" && t.size() == 2 && s.segments.empty()) {
      s.seed = positive(t[1]);
    } else if (t[0] == "read_pimd_restart" && (t.size() == 2 || (t.size() == 3 && t[2] == "continue")) &&
               s.restart.empty() && s.segments.empty()) {
      // A backup in a case subdirectory is also a valid restart source.
      const auto slash = t[1].find('/');
      if (slash != t[1].npos) filename_key(t[1].substr(0,slash));
      const auto key = filename_key(t[1].substr(slash == t[1].npos ? 0 : slash + 1));
      if (slash == t[1].npos) reserved.insert(key);
      s.restart = t[1];
      s.resume = t.size() == 3;
    } else if (t[0] == "pimd_beads" && t.size() == 3 && s.segments.empty()) {
      const int beads = positive(t[2]);
      if (beads < 2 || beads > 128 || beads % 2)
        PRINT_INPUT_ERROR("pimd_beads requires an even bead count from 2 to 128.");
      if (!s.case_beads.emplace(t[1], beads).second)
        PRINT_INPUT_ERROR(("Duplicate pimd_beads for case " + t[1]).c_str());
    } else if (t[0] == "time_step" && t.size() == 2) {
      if (!is_valid_real(t[1], &segment.dt) || !std::isfinite(segment.dt) || segment.dt <= 0)
        PRINT_INPUT_ERROR("Invalid pimd_batch time_step.");
      segment.dt /= TIME_UNIT_CONVERSION;
      pending = true;
    } else if (t[0] == "ensemble" && t.size() >= 3 && segment.ensemble.empty() &&
               (t[1] == "pimd" || t[1] == "pimd_scr" || t[1] == "rpmd" || t[1] == "trpmd")) {
      const bool dynamics = t[1] == "rpmd" || t[1] == "trpmd";
      if (dynamics && t.size() != 3 && t.size() != 4)
        PRINT_INPUT_ERROR("Use ensemble rpmd|trpmd <beads> [temperature_K].");
      if (!dynamics && t.size() < 6)
        PRINT_INPUT_ERROR("pimd_batch PIMD requires temperature and thermostat parameters.");
      const int beads = positive(t[2]);
      if (beads < 2 || beads > 128 || beads % 2 || (s.beads && s.beads != beads))
        PRINT_INPUT_ERROR("All pimd_batch segments require the same even bead count from 2 to 128.");
      s.beads = beads;
      segment.ensemble = t;
      pending = true;
    } else if (t[0] == "batch_temperature" && t.size() == 4 && !segment.ensemble.empty()) {
      const auto& ensemble = segment.ensemble;
      const int count = static_cast<int>(ensemble.size()) -
        (ensemble[ensemble.size() - 2] == "eco" ? 2 : 0);
      if (ensemble[1] != "pimd" || count != 6)
        PRINT_INPUT_ERROR("batch_temperature requires a fixed-cell pimd ensemble.");
      double value;
      for (int i = 2; i < 4; ++i)
        if (!is_valid_real(t[i], &value) || !std::isfinite(value) || value <= 0)
          PRINT_INPUT_ERROR("batch_temperature requires positive finite temperatures.");
      Tokens effective = ensemble;
      effective[3] = t[2];
      effective[4] = t[3];
      if (!segment.case_ensembles.emplace(t[1], std::move(effective)).second)
        PRINT_INPUT_ERROR(("Duplicate batch_temperature for case " + t[1] + " in one run.").c_str());
    } else if (t[0] == "npt_pressure" && t.size() >= 2 && !segment.ensemble.empty()) {
      const auto& ensemble = segment.ensemble;
      const int count = static_cast<int>(ensemble.size()) -
        (ensemble[ensemble.size() - 2] == "eco" ? 2 : 0);
      const int components = Ensemble_PIMD::pressure_components(count);
      if (!components) PRINT_INPUT_ERROR("npt_pressure requires a pressure-controlled pimd or pimd_scr ensemble.");
      const auto targets = batch_pressure_targets(t, components);
      Tokens effective(ensemble.begin(), ensemble.begin() + 6);
      effective.insert(effective.end(), targets.begin(), targets.end());
      effective.insert(effective.end(), ensemble.begin() + count - components - 1, ensemble.end());
      if (!segment.case_ensembles.emplace(t[1], std::move(effective)).second)
        PRINT_INPUT_ERROR(("Duplicate npt_pressure for case " + t[1] + " in one run.").c_str());
    } else if (t[0] == "compute_proton_ring" && t.size() >= 2 && !segment.ensemble.empty() && segment.proton.empty()) {
      segment.proton = t;
      pending = true;
    } else if (t[0] == "dump_pimd_restart" && !segment.restart.interval) {
      segment.restart = parse_pimd_dump(t);
      if (segment.restart.cdf) {
        reserved.insert("restart_beads.cdf");
        reserved.insert("restart_beads.cdf.tmp");
      }
      if (!segment.restart.backups.empty()) {
        const std::string key = filename_key(t[2]);
        if (reserved.count(key)) PRINT_INPUT_ERROR("PIMD backup directory overlaps an input or output.");
        backup_names.insert(key);
      }
      pending = true;
    } else if (((t[0] == "dump_thermo" || t[0] == "dump_restart") && t.size() == 2) ||
               (t[0] == "dump_xyz" && t.size() >= 3) ||
               (t[0] == "dump_beads" && t.size() == 4) ||
               (t[0] == "compute_qhc" && t.size() >= 4)) {
      positive(t[1]);
      if (t[0] == "compute_qhc") {
        positive(t[2]);
        positive(t[3]);
        reserved.insert("qhc.out");
        reserved.insert("qhc_blocks.out");
        for (size_t j = 4; j < t.size(); ++j)
          if (t[j] == "save_stream") reserved.insert("qhc_stream.bin");
      }
      if (t[0] == "dump_restart") centroid_restart = true;
      if (t[0] == "dump_xyz") {
        const std::string key = filename_key(t[2]);
        if (key.find("beads_dump_") == 0) PRINT_INPUT_ERROR("Reserved bead trajectory filename.");
        xyz_names.insert(key);
        for (size_t j = 3; j < t.size(); ++j)
          if (t[j] == "bec" || t[j] == "unwrapped_position")
            PRINT_INPUT_ERROR("BEC and unwrapped_position are unavailable in PIMD batch XYZ.");
      }
      bool duplicate_thermo = false;
      for (const auto& previous : segment.dumps)
        if (t[0] == previous[0] && (t[0] != "dump_xyz" || filename_key(t[2]) == filename_key(previous[2]))) {
          if (t[0] == "dump_thermo" && t == previous) duplicate_thermo = true;
          else PRINT_INPUT_ERROR("Duplicate pimd_batch output in a run segment.");
        }
      if (!duplicate_thermo) segment.dumps.push_back(t);
      pending = true;
    } else if (t[0] == "run" && t.size() == 2 && !s.potential.empty() && !segment.ensemble.empty()) {
      segment.steps = positive(t[1]);
      s.segments.push_back(segment);
      const double dt = segment.dt;
      segment = Segment{};
      segment.dt = dt;
      pending = false;
    } else PRINT_INPUT_ERROR(("Invalid or misplaced pimd_batch command: " + line.raw_line).c_str());
  }
  if (pending || s.segments.empty()) PRINT_INPUT_ERROR("Incomplete pimd_batch run segment.");
  if (centroid_restart && !reserved.insert("restart.xyz").second)
    PRINT_INPUT_ERROR("dump_restart would overwrite the read_pimd_restart input.");
  const auto& first = s.segments.front().ensemble;
  if ((first[1] == "rpmd" || first[1] == "trpmd") && s.restart.empty())
    PRINT_INPUT_ERROR("pimd_batch RPMD/TRPMD requires preceding PIMD or read_pimd_restart.");
  if (dp_option && !s.deepmd()) PRINT_INPUT_ERROR("dp_batch is only valid for a DeePMD potential.");
  for (size_t stage = 0; stage < s.segments.size(); ++stage) if (!s.segments[stage].proton.empty()) {
    const std::string key = filename_key(ProtonRing::filename(static_cast<int>(stage)));
    if (reserved.count(key) || xyz_names.count(key) || backup_names.count(key))
      PRINT_INPUT_ERROR("PIMD proton output overlaps an input or output.");
    reserved.insert(key);
  }
  for (const auto& n : xyz_names)
    if (reserved.count(n) || backup_names.count(n) || (reserved.count("qhc.out") && qhc_output_name(n)))
      PRINT_INPUT_ERROR("PIMD trajectory overlaps an input or output.");
  for (const auto& n : backup_names)
    if (reserved.count(n) || n.find("beads_dump_") == 0)
      PRINT_INPUT_ERROR("PIMD backup directory overlaps an input or output.");
  if (!s.seed) s.seed = (static_cast<unsigned long long>(std::random_device{}()) << 32) ^ std::random_device{}();
  return s;
}

struct Replica {
  Atom atom;
  Box box{};
  Integrate integrate;
  std::vector<Group> group;
  GPU_Vector<double> thermo;
  std::vector<std::unique_ptr<Action>> dumps;
  std::unique_ptr<ProtonRing> proton;
  PimdBatchCheckpoint state;
  std::string directory;
#ifdef GPUMD_WPE_ENABLED
  Force wpe_force;
  std::vector<GPU_Vector<double>> wpe_positions;
#endif
  bool lift_legacy_positions = false;
  double restart_temperature = 0;
};

struct Frame {
  int n, lane;
  double *position, *potential, *force, *virial;
};

__global__ void expand_ring_boxes(int count, const Frame* frames, const Box* rings, Box* boxes)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) boxes[i] = rings[frames[i].lane];
}

template<bool gather>
__global__ void transfer_frames(int n, const int* frame_id, const Frame* frames,
  const int* offsets, int skip, double* x, double* e, double* f, double* v, bool copy_wrapped = false)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  if (!gather && frame_id[i] < skip) return;
  const Frame frame = frames[frame_id[i]];
  const int j = i - offsets[frame_id[i]];
  if (gather) {
    for (int d = 0; d < 3; ++d) x[i + d*n] = frame.position[j + d*frame.n];
  } else {
    if (copy_wrapped)
      for (int d = 0; d < 3; ++d) frame.position[j + d*frame.n] = x[i + d*n];
    if (e) frame.potential[j] = e[i];
    for (int d = 0; d < 3; ++d) frame.force[j + d*frame.n] = f[i + d*n];
    if (v) for (int d = 0; d < 9; ++d) frame.virial[j + d*frame.n] = v[i + d*n];
  }
}

struct RingForces {
  std::vector<int> offsets{0};
  std::vector<Box> boxes;
  GPU_Vector<Frame> frames;
  GPU_Vector<int> frame_ids, types, device_offsets;
  GPU_Vector<Box> device_frame_boxes;
  Box packed;
  GPU_Vector<double> x, e, f, v;
  int width = 0, frame_count = 0;

  explicit RingForces(const std::vector<Atom*>& atoms, int requested_width = 0)
  {
    for (const auto* a : atoms) frame_count += a->number_of_beads;
    width = requested_width ? std::min(requested_width, frame_count) : frame_count;
    if (requested_width && frame_count % width) {
      const int launches = (frame_count + width - 1) / width;
      if (frame_count % launches == 0) width = frame_count / launches;
    }
    std::vector<int> host_types, host_ids;
    std::vector<Frame> desc;
    for (size_t lane_index = 0; lane_index < atoms.size(); ++lane_index) {
      Atom& a = *atoms[lane_index];
      for (int bead = 0; bead < a.number_of_beads; ++bead) {
        const int n = a.number_of_atoms;
        const bool first_batch = static_cast<int>(desc.size()) < width;
        if (first_batch) {
          const int base = offsets.back();
          if (n > INT_MAX / 9 - base) PRINT_INPUT_ERROR("Too many PIMD atoms times beads in this batch.");
          host_types.insert(host_types.end(), a.cpu_type.begin(), a.cpu_type.end());
          host_ids.insert(host_ids.end(), n, static_cast<int>(desc.size()));
          offsets.push_back(base+n);
        }
        desc.push_back({n,static_cast<int>(lane_index),a.position_beads[bead].data(),a.potential_beads[bead].data(),
                        a.force_beads[bead].data(),a.virial_beads[bead].data()});
      }
    }
    const int n = offsets.back();
    if (static_cast<int>(desc.size()) != frame_count) PRINT_INPUT_ERROR("Invalid PIMD frame count.");
    if (requested_width && width != std::min(requested_width, frame_count))
      printf("pimd_force_batch: using %d frames to avoid overlapping the final batch.\n", width);
    boxes.resize(width);
    frames.resize(desc.size()); frames.copy_from_host(desc.data());
    frame_ids.resize(n); frame_ids.copy_from_host(host_ids.data());
    types.resize(n); types.copy_from_host(host_types.data());
    device_offsets.resize(offsets.size()); device_offsets.copy_from_host(offsets.data());
    x.resize(3*n); e.resize(n); f.resize(3*n); v.resize(9*n);
  }

  void update_boxes(const std::vector<Replica*>& lanes, bool native, bool changing, const Box* device_rings = nullptr,
                    double homogeneous_cutoff = 0.0)
  {
    size_t frame = 0;
    for (auto* lane : lanes) {
      Box cell = lane->box;
      const double volume = cell.get_volume();
      if (!(volume > 0) || !std::isfinite(volume))
        PRINT_INPUT_ERROR(("Invalid PIMD pressure/cell update in " + lane->directory).c_str());
      if (native) {
        cell.set_is_orthogonal();
        cell.thickness_x = volume / cell.get_area(0);
        cell.thickness_y = volume / cell.get_area(1);
        cell.thickness_z = volume / cell.get_area(2);
      }
      for (int k = 0; k < lane->atom.number_of_beads && frame < boxes.size(); ++k) boxes[frame++] = cell;
    }
    if (!native) return;
    bind_boxes(changing, device_rings, homogeneous_cutoff > 0.0);
  }

  void bind_boxes(bool changing, const Box* device_rings, bool allow_shared)
  {
    if (device_frame_boxes.size() == 0) {
      device_frame_boxes.resize(boxes.size());
    }
    if (device_rings) {
      expand_ring_boxes<<<(width+127)/128,128>>>(width, frames.data(), device_rings, device_frame_boxes.data());
      GPU_CHECK_KERNEL
    } else device_frame_boxes.copy_from_host(boxes.data());
    packed = boxes.front();
    packed.batch_mode = packed.native_force_batch = true;
    packed.npt_batch = changing;
    packed.batch_count = static_cast<int>(boxes.size());
    bool homogeneous = !changing && allow_shared;
    for (size_t i = 0; homogeneous && i < boxes.size(); ++i) {
      const Box& b = boxes[i];
      homogeneous = offsets[i + 1] - offsets[i] == offsets[1] &&
        b.pbc_x == packed.pbc_x && b.pbc_y == packed.pbc_y && b.pbc_z == packed.pbc_z &&
        std::equal(b.cpu_h, b.cpu_h + 18, packed.cpu_h);
    }
    packed.batch_boxes_host = homogeneous ? nullptr : boxes.data();
    packed.batch_boxes_device = homogeneous ? nullptr : device_frame_boxes.data();
    packed.batch_atom_lane = homogeneous ? nullptr : frame_ids.data();
    packed.batch_lane_offsets_host = homogeneous ? nullptr : offsets.data();
    packed.batch_lane_offsets_device = homogeneous ? nullptr : device_offsets.data();
  }

  void compute(DP* dp, Force& force, bool batch, const std::vector<Replica*>& lanes, Box* device_boxes)
  {
    const int n = offsets.back(), grid = (n-1)/128+1;
    const int num_chunks = (frame_count + width - 1) / width;
    const bool use_slots = !dp && num_chunks > 1 &&
      (size_t(num_chunks) * n * 256 * sizeof(int) <= 256ULL * 1024 * 1024);
    int chunk_idx = 0;
    for (int first = 0; first < frame_count; first += width, ++chunk_idx) {
      const int start = std::min(first, frame_count - width);
      if (use_slots) packed.neighbor_slot = chunk_idx;
      transfer_frames<true><<<grid,128>>>(n,frame_ids.data(),frames.data()+start,device_offsets.data(),0,x.data(),e.data(),f.data(),v.data());
      GPU_CHECK_KERNEL
      if (!dp) {
        // Force::compute wraps its position argument. Keep the physical ring in continuous coordinates.
        force.compute(packed,x,types,{},e,f,v);
      }
#ifdef USE_DEEPMD
      else {
        const bool ok = batch ? dp->compute_frame_batch(boxes,offsets,types,x,e,f,v,device_boxes,lanes.front()->atom.number_of_beads)
                              : dp->compute_frame_reference(boxes,offsets,types,x,e,f,v);
        if (!ok) {
          if (batch && device_boxes) {
            std::vector<Box> failed_boxes(lanes.size());
            CHECK(gpuMemcpy(failed_boxes.data(), device_boxes, failed_boxes.size() * sizeof(Box), gpuMemcpyDeviceToHost));
            for (size_t i = 0; i < lanes.size(); ++i)
              if (!std::isfinite(failed_boxes[i].cpu_h[0]))
                PRINT_INPUT_ERROR(("Invalid PIMD pressure/cell update in " + lanes[i]->directory).c_str());
          }
          PRINT_INPUT_ERROR("DeePMD could not evaluate the requested pimd_batch backend.");
        }
      }
#endif
      const bool sample = dp || packed.batch_sample_virial;
      transfer_frames<false><<<grid,128>>>(n,frame_ids.data(),frames.data()+start,device_offsets.data(),first-start,x.data(),
        sample ? e.data() : nullptr,f.data(),sample ? v.data() : nullptr,lanes.empty());
      GPU_CHECK_KERNEL
    }
    if (use_slots) packed.neighbor_slot = 0;
  }
};

std::string protocol(const Settings& s, int index, const std::string& case_name)
{
  std::ostringstream out;
  out << std::setprecision(17) << s.potential[1];
  if (s.deepmd()) out << ' ' << s.potential[2];
  out << ' ' << s.model_hashes << ' ' << s.batch_force;
  if (s.force_batch) out << " pimd_force_batch " << s.force_batch;
  if (!s.kspace.empty()) for (const auto& token : s.kspace) out << ' ' << token;
  if (s.wpe) out << " wpe";
  for (int i = 0; i <= index; ++i) {
    const auto& seg = s.segments[i];
    out << '\n' << seg.steps << ' ' << seg.dt;
    for (const auto& token : seg.ensemble_for(case_name)) out << ' ' << token;
    for (const auto& dump : seg.dumps) {
      out << '\n';
      for (const auto& token : dump) out << token << ' ';
    }
    if (!seg.proton.empty()) {
      out << '\n';
      for (const auto& token : seg.proton) out << token << ' ';
    }
  }
  return out.str();
}

void check_continuation(const PimdBatchCheckpoint& saved, const Settings& settings,
                        const std::string& directory)
{
  if (saved.version < 2 || !saved.has_stream_id)
    PRINT_INPUT_ERROR("PIMD continuation requires a V2 or newer checkpoint with a random stream identity.");
  const auto name = batch_case_name(directory);
  if (saved.version >= 3 && saved.case_name != name)
    PRINT_INPUT_ERROR(("PIMD checkpoint for case " + saved.case_name + " cannot continue case " + name).c_str());
  if (saved.stage >= static_cast<int>(settings.segments.size()) ||
      saved.completed > settings.segments[saved.stage].steps || saved.rng.empty() ||
      saved.protocol != protocol(settings, saved.stage, name))
    PRINT_INPUT_ERROR(("PIMD continuation needs a matching run protocol and checkpoint for " + directory).c_str());
}

std::string hash_file(const std::string& path)
{
  std::ifstream input(path, std::ios::binary);
  if (!input) PRINT_INPUT_ERROR(("Cannot read PIMD model input: " + path).c_str());
  unsigned long long hash = 14695981039346656037ULL;
  char buffer[65536];
  while (input.read(buffer, sizeof(buffer)) || input.gcount())
    for (std::streamsize i = 0; i < input.gcount(); ++i) {
      hash ^= static_cast<unsigned char>(buffer[i]);
      hash *= 1099511628211ULL;
    }
  if (input.bad()) PRINT_INPUT_ERROR(("Cannot hash PIMD model input: " + path).c_str());
  return std::to_string(hash);
}

std::string output_state(const Settings& settings, const std::string& directory, bool* empty = nullptr)
{
  if (empty) *empty = true;
  std::set<std::string> names;
  for (const auto& segment : settings.segments) for (const auto& dump : segment.dumps) {
    if (dump[0] == "dump_thermo") names.insert("thermo.out");
    if (dump[0] == "compute_qhc") {
      names.insert("qhc.out");
      names.insert("qhc_blocks.out");
      for (size_t j = 4; j < dump.size(); ++j)
        if (dump[j] == "save_stream") names.insert("qhc_stream.bin");
    }
    if (dump[0] == "dump_xyz") names.insert(dump[2]);
    if (dump[0] == "dump_beads")
      for (int bead = 0; bead < settings.beads_for(batch_case_name(directory)); ++bead)
        names.insert("beads_dump_" + std::to_string(bead) + ".xyz");
  }
  for (size_t stage = 0; stage < settings.segments.size(); ++stage)
    if (!settings.segments[stage].proton.empty())
      names.insert(ProtonRing::filename(static_cast<int>(stage)));
  if (names.count("qhc.out")) {
#ifdef _WIN32
    WIN32_FIND_DATAA entry;
    HANDLE search = FindFirstFileA((directory + "/*").c_str(), &entry);
    if (search == INVALID_HANDLE_VALUE) PRINT_INPUT_ERROR(("Cannot inspect PIMD output directory: " + directory).c_str());
    do {
      if (!(entry.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) && qhc_output_name(entry.cFileName)) names.insert(entry.cFileName);
    } while (FindNextFileA(search, &entry));
    const DWORD error = GetLastError();
    FindClose(search);
    if (error != ERROR_NO_MORE_FILES) PRINT_INPUT_ERROR(("Cannot inspect PIMD output directory: " + directory).c_str());
#else
    DIR* dir = opendir(directory.c_str());
    if (!dir) PRINT_INPUT_ERROR(("Cannot inspect PIMD output directory: " + directory).c_str());
    for (;;) {
      errno = 0;
      const dirent* entry = readdir(dir);
      if (!entry) {
        const int error = errno;
        closedir(dir);
        if (error) PRINT_INPUT_ERROR(("Cannot inspect PIMD output directory: " + directory).c_str());
        break;
      }
      if (qhc_output_name(entry->d_name)) names.insert(entry->d_name);
    }
#endif
  }
  std::ostringstream out;
  out << "outputs-v1\n";
  for (const auto& name : names) {
    const auto path = directory + "/" + name;
    struct stat info;
    if (stat(path.c_str(), &info) != 0) {
      if (errno != ENOENT) PRINT_INPUT_ERROR(("Cannot inspect PIMD output: " + path).c_str());
      out << name << " -1\n";
    } else {
      if (empty) *empty = false;
      std::ifstream input(path, std::ios::binary | std::ios::ate);
      if (!input || input.tellg() < 0) PRINT_INPUT_ERROR(("Cannot inspect PIMD output: " + path).c_str());
      out << name << ' ' << input.tellg() << '\n';
    }
  }
  return out.str();
}

void open_dumps(Replica& r, const Segment& s, Force& force, const std::vector<std::string>& replay_lines, bool use_wpe, int simultaneous, int begin)
{
  const std::string prefix = r.directory + "/";
  for (auto tokens : s.dumps) {
    if (tokens[0] == "dump_xyz") {
      tokens[2] = prefix + tokens[2];
      r.dumps.emplace_back(new Dump_XYZ(tokens,r.group,r.atom,false));
    } else if (tokens[0] == "dump_beads") {
      auto* dump = new Dump_Beads(tokens);
      dump->set_output_directory(prefix);
      r.dumps.emplace_back(dump);
    } else if (tokens[0] == "dump_restart") {
      auto* dump = new Dump_Restart(tokens, false);
      dump->set_output_directory(prefix);
      r.dumps.emplace_back(dump);
    } else if (tokens[0] == "compute_qhc") {
      auto* dump = new QHC(tokens);
      dump->set_output_directory(prefix);
      dump->set_replay_lines(replay_lines);
      dump->set_replay_context(use_wpe, simultaneous);
      r.dumps.emplace_back(dump);
    } else {
      auto* dump = new Dump_Thermo(tokens);
      dump->set_output_directory(prefix);
      r.dumps.emplace_back(dump);
    }
    r.dumps.back()->pre_run(tokens[0] == "compute_qhc" ? s.steps - begin : s.steps,
      s.dt,r.integrate,r.group,r.atom,r.box,force);
  }
}

void run_group(const Settings& settings, std::vector<Replica*>& lanes, DP* dp, const RunInput& input)
{
  Force force;
#ifdef GPUMD_WPE_ENABLED
  bool use_wpe = !dp && (!settings.qnep || settings.wpe);
  if (settings.qnep && !settings.wpe) force.set_nve_batch_native(true);
#else
  const bool use_wpe = false;
#endif
  const int start_stage = lanes.front()->state.stage;
  const int start_step = lanes.front()->state.completed;
  bool temperature_ready = false;
  for (int stage = start_stage; stage < static_cast<int>(settings.segments.size()); ++stage) {
    const auto& seg = settings.segments[stage];
    const int begin = stage == start_stage ? start_step : 0;
    if (begin == seg.steps) continue;
    printf("pimd_batch: segment %d default", stage + 1);
    for (const auto& token : seg.ensemble) printf(" %s", token.c_str());
    printf("\n");
    for (const auto* r : lanes) {
      const auto& effective = seg.ensemble_for(r->state.case_name);
      if (effective.size() == seg.ensemble.size() &&
          std::equal(effective.begin() + 3, effective.end(), seg.ensemble.begin() + 3)) continue;
      printf("pimd_batch: case %s effective", r->state.case_name.c_str());
      for (const auto& token : effective) printf(" %s", token.c_str());
      printf("\n");
    }
    for (auto* r : lanes) {
      if (!temperature_ready && seg.ensemble.size() == 3) {
        // Reconstruct the last scheduled target when continue skips completed stages.
        double target = r->restart_temperature;
        for (int i = stage - 1; i >= 0; --i) {
          const auto& prev = settings.segments[i].ensemble_for(r->state.case_name);
          if (prev.size() == 3) continue;
          target = get_double_from_token(prev[prev.size() == 4 ? 3 : 4], __FILE__, __LINE__);
          break;
        }
        if (!(target > 0.0) || !std::isfinite(target))
          PRINT_INPUT_ERROR(("Missing temperature for " + r->directory +
            ". Specify ensemble rpmd|trpmd <beads> <temperature_K>.").c_str());
        r->integrate.set_batch_temperature(target);
      }
      r->integrate.parse_ensemble(seg.ensemble_for(r->state.case_name),r->atom,r->box,r->group);
      if (std::any_of(seg.dumps.begin(), seg.dumps.end(),
          [](const Tokens& t) { return t[0] == "compute_qhc"; })) {
        if (r->integrate.get_num_target_pressure_components() > 0)
          PRINT_INPUT_ERROR("compute_qhc requires a fixed cell.");
      }
      if (!r->state.rng.empty()) r->integrate.set_pimd_rng_state(r->state.rng);
      r->integrate.initialize(seg.dt,r->atom,r->box,r->group);
      r->state.rng.clear();
      if (r->lift_legacy_positions) {
        r->integrate.pimd_batch_lift_legacy(r->box, r->atom);
        r->lift_legacy_positions = false;
      }
      if (seg.restart.interval) r->state.protocol = protocol(settings, stage, r->state.case_name);
    }
    temperature_ready = true;
    std::vector<Integrate*> integrators;
    std::vector<Atom*> atoms;
    std::vector<Box*> boxes;
    std::vector<GPU_Vector<double>*> thermos;
    for (auto* r : lanes) {
      integrators.push_back(&r->integrate);
      atoms.push_back(&r->atom);
      boxes.push_back(&r->box);
      thermos.push_back(&r->thermo);
    }
    integrators.front()->pimd_batch_initialize_boxes(boxes);
    if (!seg.proton.empty()) for (auto* r : lanes) {
      r->proton.reset(new ProtonRing(seg.proton, r->directory, stage));
      if (begin && r->state.proton_state.empty())
        PRINT_INPUT_ERROR("PIMD continuation is missing proton observer checkpoint.");
      r->proton->begin(r->atom, r->box, r->integrate, seg.dt, begin ? r->state.proton_state : "");
      r->state.proton_state.clear();
    }
    std::unique_ptr<ProtonRingBatch> proton_batch;
    if (!seg.proton.empty()) {
      std::vector<ProtonRing*> rings;
      for (auto* r : lanes) rings.push_back(r->proton.get());
      proton_batch.reset(new ProtonRingBatch(rings, integrators.front()->pimd_batch_device_boxes()));
    }
    const std::vector<Group> no_constraints;
    std::vector<std::pair<int, bool>> dump_intervals;
    std::vector<int> atomic_pppm_intervals;
    for (const auto& dump : seg.dumps) {
      dump_intervals.emplace_back(positive(dump[1]), dump[0] != "dump_beads" && dump[0] != "compute_qhc");
      if (dump[0] == "dump_xyz" &&
          (std::find(dump.begin() + 3, dump.end(), "potential") != dump.end() ||
           std::find(dump.begin() + 3, dump.end(), "virial") != dump.end()))
        atomic_pppm_intervals.push_back(positive(dump[1]));
    }
    std::unique_ptr<RingForces> forces;
    const bool changing = integrators.front()->get_num_target_pressure_components() > 0;
    const bool mixed = std::any_of(lanes.begin(), lanes.end(), [&](const Replica* r) {
      return r->atom.number_of_beads != lanes.front()->atom.number_of_beads;
    });
    const bool host_cells = !dp || !settings.batch_force || mixed;
    int frame_count = 0;
    for (const auto* r : lanes) frame_count += r->atom.number_of_beads;
    if (settings.force_batch) {
      if (changing)
        PRINT_INPUT_ERROR("pimd_force_batch requires fixed cells.");
      const auto* first = lanes.front();
      for (const auto* r : lanes)
        if (r->atom.cpu_type != first->atom.cpu_type ||
            r->box.pbc_x != first->box.pbc_x || r->box.pbc_y != first->box.pbc_y ||
            r->box.pbc_z != first->box.pbc_z ||
            !std::equal(r->box.cpu_h, r->box.cpu_h + 9, first->box.cpu_h))
          PRINT_INPUT_ERROR("pimd_force_batch requires identical atom types and cells within each group.");
    }
    printf("pimd_batch: segment %d, %zu lanes, %d frames, starting at step %d of %d.\n",
           stage + 1, lanes.size(), frame_count, begin, seg.steps);
    std::fflush(stdout);
    std::vector<Force*> output_forces(lanes.size(), &force);
#ifdef GPUMD_WPE_ENABLED
    GPU_Vector<PimdWpeFrame> device_frames;
    int max_atoms = 0;
    auto initialize_wpe = [&](Replica* r) {
      if (!r->wpe_force.get_number_of_potentials()) {
        r->wpe_force.wpe_process_command(settings.potential, r->atom.number_of_atoms, r->box);
        if (settings.wpe && !settings.kspace.empty())
          r->wpe_force.wpe_process_command(settings.kspace, r->atom.number_of_atoms, r->box);
        r->wpe_force.parse_potential(settings.potential, r->box, r->atom.number_of_atoms, input);
      }
    };
    if (use_wpe) initialize_wpe(lanes.front());
    auto wpe_compatible = [&]() {
      for (auto* r : lanes) {
        const auto& ensemble = seg.ensemble_for(r->state.case_name);
        if (std::find(ensemble.begin(), ensemble.end(), "eco") != ensemble.end()) return false;
        const double volume = r->box.get_volume();
        if (!std::isfinite(volume) || volume <= 0)
          PRINT_INPUT_ERROR("Invalid PIMD batch cell volume.");
        if (!r->box.pbc_x || !r->box.pbc_y || !r->box.pbc_z) return false;
        const double cutoff = lanes.front()->wpe_force.get_potential(0).rc;
        for (int d = 0; d < 3; ++d) {
          const double area = r->box.get_area(d);
          if (!std::isfinite(area) || area <= 0)
            PRINT_INPUT_ERROR("Invalid PIMD batch cell area.");
          if (!settings.wpe && volume / area < 3 * cutoff) return false;
        }
      }
      return true;
    };
    auto fallback_native = [&]() {
      if (!use_wpe) return;
      use_wpe = false;
      force.set_nve_batch_native(true);
      std::fill(output_forces.begin(), output_forces.end(), &force);
      printf("pimd_batch: falling back to native NEP batch for the entire group (cell or eco compatibility).\n");
    };
    const bool join = use_wpe && settings.wpe;
    if (join) {
      if (changing || frame_count > WPE_MAX_QUEUE_LANES || !wpe_compatible())
        PRINT_INPUT_ERROR("pimd_batch wpe requires fixed fully periodic cells, no eco, and at most 128 frames per group.");
      for (auto* r : lanes) {
        const auto& h = r->box.cpu_h;
        if (h[1] != 0 || h[2] != 0 || h[3] != 0 || h[5] != 0 || h[6] != 0 || h[7] != 0 ||
            r->atom.cpu_type != lanes.front()->atom.cpu_type ||
            !std::equal(h, h + 9, lanes.front()->box.cpu_h))
          PRINT_INPUT_ERROR("pimd_batch wpe requires identical atom types and orthogonal cells in each group.");
      }
    }
    if (use_wpe && !join && !wpe_compatible()) fallback_native();
    if (use_wpe) {
      std::vector<PimdWpeFrame> frames;
      for (size_t lane = 0; lane < lanes.size(); ++lane) {
        auto* r = lanes[lane];
        if (!join) initialize_wpe(r);
        if (r->wpe_positions.empty()) {
          r->wpe_positions.resize(r->atom.number_of_beads);
          for (auto& position : r->wpe_positions) position.resize(3 * r->atom.number_of_atoms);
        }
        output_forces[lane] = &(join ? lanes.front() : r)->wpe_force;
        const int n = r->atom.number_of_atoms;
        max_atoms = std::max(max_atoms, n);
        for (int bead = 0; bead < r->atom.number_of_beads; ++bead)
          frames.push_back({n, static_cast<int>(lane), r->atom.position_beads[bead].data(), r->wpe_positions[bead].data(),
            r->atom.potential_beads[bead].data(), r->atom.force_beads[bead].data(),
            r->atom.virial_beads[bead].data()});
      }
      device_frames.resize(frames.size());
      device_frames.copy_from_host(frames.data(), frames.size());
    }
    if (use_wpe) for (auto* r : lanes) {
      // WPE supplies forces only; GPUMD retains the actual SCR integrator.
      Tokens wpe_ensemble = seg.ensemble_for(r->state.case_name);
      if (join && r != lanes.front()) continue;
      // The force queue only reads the bead count for real-time dynamics.
      if (wpe_ensemble[1] == "rpmd" || wpe_ensemble[1] == "trpmd") wpe_ensemble.resize(3);
      if (join) wpe_ensemble[2] = std::to_string(frame_count);
      wpe_ensemble[1] = "pimd";
      r->wpe_force.wpe_process_command(wpe_ensemble, r->atom.number_of_atoms, r->box);
      for (const auto& dump : seg.dumps) r->wpe_force.wpe_process_command(dump, r->atom.number_of_atoms, r->box);
      r->wpe_force.wpe_process_command({"run", std::to_string(seg.steps)}, r->atom.number_of_atoms, r->box);
    }
#endif
    auto initialize_native = [&]() {
      if (forces) return;
      forces.reset(new RingForces(atoms, settings.force_batch));
      if (!dp && !force.get_number_of_potentials()) {
        Box model_box = *boxes.front();
        model_box.batch_mode = true;
        force.parse_potential(settings.potential, model_box, forces->offsets.back(), input);
      }
      if (host_cells) forces->update_boxes(lanes, !dp, changing, nullptr,
        !dp && settings.qnep ? force.get_potential(0).rc : 0.0);
    };
    if (!use_wpe) initialize_native();
    auto compute_forces = [&]() {
#ifdef GPUMD_WPE_ENABLED
      if (use_wpe) {
        prepare_pimd_wpe_frames(device_frames.data(), integrators.front()->pimd_batch_device_boxes(),
                                frame_count, max_atoms);
        for (auto* r : lanes) {
          auto* owner = join ? lanes.front() : r;
          auto& potential = owner->wpe_force.get_potential(0);
          for (int bead = 0; bead < r->atom.number_of_beads; ++bead)
            potential.compute(owner->box, owner->atom.type, r->wpe_positions[bead],
              r->atom.potential_beads[bead], r->atom.force_beads[bead], r->atom.virial_beads[bead]);
        }
        return;
      }
#endif
      forces->compute(dp,force,settings.batch_force,lanes,
                      mixed ? nullptr : integrators.front()->pimd_batch_device_boxes());
    };
    std::vector<std::string> replay_lines;
    for (const auto& line : input.lines()) {
      if (!line.tokens.empty() &&
          (line.tokens[0] == "potential" || line.tokens[0] == "kspace" || line.tokens[0] == "dftd3")) {
        replay_lines.push_back(line.raw_line);
      }
    }
    for (size_t lane = 0; lane < lanes.size(); ++lane)
      open_dumps(*lanes[lane], seg, *output_forces[lane], replay_lines, use_wpe, static_cast<int>(lanes.size()), begin);
    if (begin > 0 && std::any_of(seg.dumps.begin(), seg.dumps.end(),
        [](const Tokens& t) { return t[0] == "compute_qhc"; }))
      printf("Warning: QHC samples before restart are unavailable; this stage starts a new independent QHC window at step %d.\n", begin);
    // The first pressure update needs the initial stress before the next force call.
    if (settings.qnep && !use_wpe) {
      forces->packed.batch_sample_virial = changing;
      forces->packed.batch_pppm_total_only = changing;
    }
    compute_forces();
    const auto segment_start = std::chrono::steady_clock::now();
    for (int step = begin; step < seg.steps; ++step) {
      Integrate::pimd_batch_compute1(seg.dt,step,seg.steps,no_constraints,integrators,atoms,boxes,thermos);
      if (host_cells && changing) {
        integrators.front()->pimd_batch_sync_boxes(boxes);
#ifdef GPUMD_WPE_ENABLED
        if (use_wpe && !wpe_compatible()) {
          fallback_native();
          initialize_native();
        } else
#endif
        if (!use_wpe) forces->update_boxes(lanes, !dp, true,
          settings.qnep ? integrators.front()->pimd_batch_device_boxes() : nullptr,
          !dp && settings.qnep ? force.get_potential(0).rc : 0.0);
      }
      const bool restart_due = seg.restart.interval && (step+1) % seg.restart.interval == 0;
      bool output_due = restart_due;
      bool sample_centroid = restart_due || step+1 == seg.steps;
      bool atomic_pppm_output = false;
      for (int interval : atomic_pppm_intervals)
        atomic_pppm_output = atomic_pppm_output || (step+1) % interval == 0;
      for (const auto& dump : dump_intervals) if ((step+1) % dump.first == 0) {
        output_due = true;
        sample_centroid = sample_centroid || dump.second;
      }
      if (!dp && !use_wpe) {
        forces->packed.batch_sample_virial = changing || sample_centroid;
        forces->packed.batch_pppm_total_only = settings.qnep && (changing || sample_centroid) && !atomic_pppm_output;
      }
      compute_forces();
      Integrate::pimd_batch_compute2(seg.dt,step,seg.steps,no_constraints,integrators,atoms,boxes,thermos,sample_centroid);
      if (output_due && changing && !host_cells) integrators.front()->pimd_batch_sync_boxes(boxes);
      if (proton_batch) proton_batch->sample(step + 1);
      for (size_t lane = 0; lane < lanes.size(); ++lane) {
        auto* r = lanes[lane];
        auto& state = r->state;
        ++state.total_steps;
        state.time += seg.dt;
        const double target = r->integrate.get_target_temperature_of_step();
        for (auto& dump : r->dumps)
          dump->end_of_step(dump->action_name == "compute_qhc" ? seg.steps - begin : seg.steps,
                            dump->action_name == "compute_qhc" ? step - begin : step,-1,-1,state.time,target,r->integrate,r->box,
                            r->group,r->thermo,r->atom,*output_forces[lane]);
      }
      if (restart_due) {
        if (std::fflush(nullptr) != 0) PRINT_INPUT_ERROR("Cannot flush PIMD batch outputs before checkpoint.");
        for (auto* r : lanes) {
          auto& state = r->state;
          if (step + 1 == seg.steps) {
            for (auto it = r->dumps.begin(); it != r->dumps.end();) {
              if ((*it)->action_name == "compute_qhc") {
                (*it)->post_run(r->atom,r->box,r->integrate,seg.steps - begin,seg.dt,r->integrate.get_temperature2());
                it = r->dumps.erase(it);
              } else ++it;
            }
          }
          state.stage = stage;
          state.completed = step+1;
          state.rng = r->integrate.get_pimd_rng_state();
          if (r->proton) {
            if (step + 1 == seg.steps) {
              r->proton->finish();
              r->proton.reset();
              state.proton_state = "finished";
            } else {
              state.proton_state = r->proton->checkpoint(step + 1);
              if (state.proton_state.empty())
                PRINT_INPUT_ERROR("Proton observer returned an empty checkpoint.");
            }
          }
          state.outputs = output_state(settings, r->directory);
          write_batch_checkpoint(r->directory, seg.restart.backups, r->atom, r->box,
                                 r->integrate.get_target_temperature_of_step(), state, seg.restart.cdf);
          state.rng.clear();
          state.proton_state.clear();
        }
      }
      if ((step+1) % std::max(1,seg.steps/10) == 0 || step+1 == seg.steps) {
        CHECK(gpuDeviceSynchronize());
        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - segment_start).count();
        const double remaining = elapsed * (seg.steps - step - 1) / (step + 1 - begin);
        const std::time_t eta = std::time(nullptr) + static_cast<std::time_t>(remaining);
        char local_eta[32];
        std::strftime(local_eta, sizeof(local_eta), "%Y-%m-%d %H:%M:%S", std::localtime(&eta));
        printf("    %d/%d steps completed; remaining %.1f s; local ETA %s.\n", step+1, seg.steps, remaining, local_eta);
        std::fflush(stdout);
      }
    }
    if (changing && !host_cells) integrators.front()->pimd_batch_sync_boxes(boxes);
    for (auto* r : lanes) {
      if (r->proton) { r->proton->finish(); r->proton.reset(); }
      for (auto& dump : r->dumps)
        dump->post_run(r->atom,r->box,r->integrate,
          dump->action_name == "compute_qhc" ? seg.steps - begin : seg.steps,
          seg.dt,r->integrate.get_temperature2());
      r->dumps.clear();
      r->integrate.finalize(r->atom,r->box);
    }
  }
}
} // namespace
#endif

std::function<void(int)> single_ring_force(
  const RunInput& input,
  const std::vector<std::vector<std::string>>& stage_commands,
  bool has_dftd3,
  Atom& atom,
  Box& box,
  bool changing,
  int steps)
{
#if !defined(USE_NEPCG) && !defined(GPUMD_WPE_ENABLED)
  if (atom.number_of_beads <= 1 || has_dftd3) return {};
  const char* enabled = std::getenv("GPUMD_PIMD_BEAD_BATCH");
  int width = 0;
  if (enabled != nullptr) {
    if (std::string(enabled) == "0") return {};
    if (!is_valid_int(enabled, &width) || width < 1)
      PRINT_INPUT_ERROR("GPUMD_PIMD_BEAD_BATCH expects 0 (off), 1 (all) or a positive batch width.");
    if (width == 1) width = 0;
  } else {
#ifndef USE_HIP
    size_t free_mem = 0, total_mem = 0;
    if (cudaMemGetInfo(&free_mem, &total_mem) == cudaSuccess) {
      const size_t headroom = 64ULL * 1024 * 1024;
      const size_t bytes_per_atom = 4096ULL;
      const size_t est_all = size_t(atom.number_of_beads) * atom.number_of_atoms * bytes_per_atom + headroom;
      if (est_all < static_cast<size_t>(free_mem * 0.55)) {
        width = 0;
      } else {
        const size_t max_atoms = static_cast<size_t>(free_mem * 0.45) > headroom
          ? (static_cast<size_t>(free_mem * 0.45) - headroom) / bytes_per_atom : 0;
        const int max_w = static_cast<int>(max_atoms / std::max(1, atom.number_of_atoms));
        if (max_w < 2) return {};
        width = 0;
        for (int w = std::min(max_w, atom.number_of_beads); w >= 2; --w) {
          if (atom.number_of_beads % w == 0) { width = w; break; }
        }
        if (width == 0) width = std::min(max_w, atom.number_of_beads);
      }
    } else {
      return {};
    }
#else
    return {};
#endif
  }
  const auto models = input.find_all("potential");
  if (models.size() != 1 || models.front()->tokens.size() != 2) return {};
  const auto& tokens = models.front()->tokens;
  std::ifstream model(tokens[1]);
  std::string kind;
  model >> kind;
  if (kind != "nep4" && kind != "nep4_zbl" && kind != "nep4_charge1" && kind != "nep4_charge2")
    return {};
  // Observers that read internal potential state must stay on the original Force.
  std::vector<int> samples, atomic_samples;
  for (const auto& t : stage_commands) {
    if (t.empty()) continue;
    const auto& k = t[0];
    if (k == "time_step" && t.size() != 2) return {};
    if (k == "dump_thermo" || k == "dump_restart" || k == "dump_xyz" || k == "dump_pimd_restart") {
      int interval;
      if (t.size() < 2 || !is_valid_int(t[1], &interval) || interval <= 0) return {};
      samples.push_back(interval);
      if (k == "dump_xyz" && std::find(t.begin(), t.end(), "unwrapped_position") != t.end())
        samples.push_back(1);
      if (k == "dump_xyz" && (std::find(t.begin(), t.end(), "potential") != t.end() ||
          std::find(t.begin(), t.end(), "virial") != t.end())) atomic_samples.push_back(interval);
    }
    if (k == "compute_proton_ring") samples.push_back(1);
    if (k == "dump_xyz" && (std::find(t.begin(), t.end(), "charge") != t.end() ||
        std::find(t.begin(), t.end(), "bec") != t.end())) return {};
    if (k != "potential" && k != "velocity" && k != "time_step" && k != "ensemble" &&
        k != "run" && k != "kspace" && k != "dump_xyz" && k != "dump_beads" &&
        k != "dump_thermo" && k != "dump_restart" && k != "compute_proton_ring" &&
        k != "compute_qhc" && k != "read_pimd_restart" && k != "dump_pimd_restart") return {};
  }
  auto ring = std::make_shared<RingForces>(std::vector<Atom*>{&atom}, width);
  auto force = std::make_shared<Force>();
  Box& packed = ring->packed;
  packed = box;
  packed.batch_count = ring->width;
  packed.batch_mode = packed.native_force_batch = true;
  force->parse_potential(tokens, packed, ring->offsets.back(), input);
  printf("Single PIMD: native force batch for %d of %d beads.\n", ring->width, atom.number_of_beads);
  return [ring, force, &box, changing, steps, samples, atomic_samples](int step) {
    auto due = [step](int period) { return step > 0 && step % period == 0; };
    if (changing) {
      Box cell = box;
      cell.set_is_orthogonal();
      const double volume = cell.get_volume();
      if (!(volume > 0.0) || !std::isfinite(volume)) PRINT_INPUT_ERROR("Invalid single PIMD cell.");
      cell.thickness_x = volume / cell.get_area(0);
      cell.thickness_y = volume / cell.get_area(1);
      cell.thickness_z = volume / cell.get_area(2);
      Box& packed = ring->packed;
      packed = cell;
      packed.batch_mode = packed.native_force_batch = true;
      packed.npt_batch = true;
      packed.batch_count = ring->width;
      packed.batch_boxes_host = nullptr;
      packed.batch_boxes_device = nullptr;
      packed.batch_atom_lane = nullptr;
      packed.batch_lane_offsets_host = nullptr;
      packed.batch_lane_offsets_device = nullptr;
    }
    // The next NPT half step consumes bead stress even when no centroid is requested.
    box.batch_sample_virial = step == steps || std::any_of(samples.begin(), samples.end(), due);
    ring->packed.batch_sample_virial = changing || box.batch_sample_virial;
    ring->packed.batch_pppm_total_only = ring->packed.batch_sample_virial &&
      !std::any_of(atomic_samples.begin(), atomic_samples.end(), due);
    ring->compute(nullptr, *force, true, {}, nullptr);
  };
#else
  return {};
#endif
}

bool execute_pimd_batch(const RunInput& input, BatchShard shard)
{
  const auto* command = input.find_first("pimd_batch");
  if (!command) return false;
#if !defined(USE_NEPCG)
  auto settings = parse(input,command);
  if (settings.resume && shard.count > 1)
    PRINT_INPUT_ERROR("Use an unsharded launch for resume to check all checkpoint streams together.");
  bool checkpoint_used = settings.resume;
  for (const auto& segment : settings.segments) checkpoint_used = checkpoint_used || segment.restart.interval;
  if (checkpoint_used)
    settings.model_hashes = hash_file(settings.potential[1]) +
      (settings.deepmd() ? " " + hash_file(settings.potential[2]) : "");
  const auto inputs = discover_batch_inputs(settings.source);
  std::set<std::string> case_names;
  for (const auto& item : inputs) case_names.insert(batch_case_name(item.output_dir));
  for (const auto& entry : settings.case_beads)
    if (!case_names.count(entry.first))
      PRINT_INPUT_ERROR(("Unknown pimd_beads case: " + entry.first).c_str());
  for (const auto& segment : settings.segments)
    for (const auto& entry : segment.case_ensembles)
      if (!case_names.count(entry.first))
        PRINT_INPUT_ERROR(("Unknown per-case ensemble override case: " + entry.first).c_str());
  for (auto& segment : settings.segments) for (const auto& entry : settings.case_beads) {
    auto found = segment.case_ensembles.find(entry.first);
    if (found == segment.case_ensembles.end())
      found = segment.case_ensembles.emplace(entry.first, segment.ensemble).first;
    found->second[2] = std::to_string(entry.second);
  }
  if (inputs.front().xyz_path == settings.source) {
    ensure_batch_directory(settings.source+".frames");
    for (const auto& i : inputs) ensure_batch_directory(i.output_dir);
  }
  check_batch_output_directories(inputs);
  std::string settings_file = settings.potential[1];
  std::ifstream header(settings_file);
  auto tokens = get_tokens(header);
  settings.qnep = !settings.deepmd() && !tokens.empty() &&
    (tokens[0] == "nep4_charge1" || tokens[0] == "nep4_charge2");
  if (settings.force_batch && (!settings.qnep || settings.wpe))
    PRINT_INPUT_ERROR("pimd_force_batch requires the native qNEP backend.");
  if (tokens.empty() || (settings.deepmd() ? tokens[0] != "dp" :
      (tokens[0] != "nep4" && tokens[0] != "nep4_zbl" && !settings.qnep)))
    PRINT_INPUT_ERROR("pimd_batch requires nep4, nep4_zbl, nep4_charge1/2, or DeePMD.");
  if (!settings.kspace.empty() && !settings.qnep)
    PRINT_INPUT_ERROR("kspace in pimd_batch requires nep4_charge1 or nep4_charge2.");
  if (settings.qnep) for (const auto& segment : settings.segments)
    for (const auto& dump : segment.dumps) if (dump[0] == "dump_xyz")
      for (size_t i = 3; i < dump.size(); ++i)
        if (dump[i] == "charge") PRINT_INPUT_ERROR("qNEP charge output is unavailable in pimd_batch XYZ.");
  if (settings.wpe && !settings.qnep)
    PRINT_INPUT_ERROR("pimd_batch wpe requires nep4_charge1 or nep4_charge2.");
#ifndef GPUMD_WPE_ENABLED
  if (settings.wpe) PRINT_INPUT_ERROR("pimd_batch wpe requires a WPE-enabled executable.");
#endif
  int largest = 0;
  for (const auto& item : inputs) {
    if (item.number_of_atoms < 2 || item.number_of_atoms > INT_MAX/9/settings.beads_for(batch_case_name(item.output_dir)))
      PRINT_INPUT_ERROR("Invalid atom count for pimd_batch.");
    largest = std::max(largest,item.number_of_atoms);
  }
  DP* dp = nullptr;
#ifdef USE_DEEPMD
  std::unique_ptr<DP> dp_model;
  if (settings.deepmd()) {
    dp_model.reset(new DP(settings.potential[2].c_str(),largest));
    if (!dp_model->matches_type_map(get_atom_symbols(settings_file)))
      PRINT_INPUT_ERROR("DeePMD settings and model type maps differ.");
    dp = dp_model.get();
  }
#else
  if (settings.deepmd()) PRINT_INPUT_ERROR("The DeePMD pimd_batch backend requires a GPUMD build with USE_DEEPMD.");
#endif
  // Grid y indexes potential frames, and grid z indexes integrator replicas.
  const size_t maximum = std::min<size_t>(settings.maximum, 65535);
  const char* backend = !dp ? "native NEP batch" :
    (settings.batch_force ? "DeePMD batch" : "DeePMD single-frame reference");
#ifdef GPUMD_WPE_ENABLED
  if (!dp && !settings.qnep) backend = "WPE PIMD queue (subject to compatibility fallback)";
  if (settings.wpe) backend = "WPE qNEP shared PIMD queue";
#endif
  if (settings.qnep && !settings.wpe) backend = "native qNEP batch";
  printf("pimd_batch: %zu trajectories, up to %zu at once, default %d beads, %s, seed %llu.\n",
         inputs.size(),std::min(maximum,inputs.size()),settings.beads,backend,settings.seed);
  std::set<unsigned long long> resumed_streams;
  if (settings.resume) for (const auto& item : inputs) {
    const auto file = item.output_dir + "/" + settings.restart;
    const auto saved = read_batch_checkpoint(file);
    if (saved.has_stream_id && !resumed_streams.insert(saved.stream_id).second)
      PRINT_INPUT_ERROR("Duplicate PIMD random stream identities in continued trajectories.");
    check_continuation(saved, settings, item.output_dir);
    bool outputs_empty;
    const auto outputs = output_state(settings, item.output_dir, &outputs_empty);
    if (!outputs_empty && saved.outputs != outputs)
      PRINT_INPUT_ERROR(("PIMD outputs differ from the checkpoint for " + item.output_dir +
                         "; archive or restore that case's outputs before continuing.").c_str());
  }
  for (size_t first = shard.rank; first < inputs.size();) {
    size_t last = first;
    long long batch_atoms = 0;
    int batch_frames = 0;
    while (last < inputs.size() && (last - first) / shard.count < maximum) {
      const int beads = settings.beads_for(batch_case_name(inputs[last].output_dir));
      if (batch_frames + beads > (settings.wpe ? WPE_MAX_QUEUE_LANES : 65535) ||
          batch_atoms + static_cast<long long>(inputs[last].number_of_atoms) * beads > INT_MAX / 9) break;
      batch_frames += beads;
      batch_atoms += static_cast<long long>(inputs[last].number_of_atoms) * beads;
      last += shard.count;
    }
    std::vector<std::unique_ptr<Replica>> storage;
    std::map<std::pair<int,int>,std::vector<Replica*>> groups;
    for (size_t i = first; i < last; i += shard.count) {
      storage.emplace_back(new Replica);
      Replica& r = *storage.back();
      r.directory = inputs[i].output_dir;
      int has_velocity = 0, ntypes = 0;
      initialize_batch_frame(input,inputs[i],has_velocity,ntypes,r.box,r.group,r.atom,false);
      printf("pimd_batch: case %s, %d atoms, %d beads.\n", batch_case_name(r.directory).c_str(),
             r.atom.number_of_atoms, settings.beads_for(batch_case_name(r.directory)));
      if (settings.restart.empty() && !has_velocity) {
        const double temperature = get_double_from_token(settings.segments.front().ensemble_for(batch_case_name(r.directory))[3],__FILE__,__LINE__);
        if (!std::isfinite(temperature) || temperature <= 0) PRINT_INPUT_ERROR("Invalid initial temperature.");
        Velocity{}.initialize_batch_cpu(temperature,r.atom,settings.seed,static_cast<int>(i));
      }
      allocate_memory_gpu(r.group,r.atom,r.thermo);
      r.state.stream_id = settings.seed + 0x9e3779b97f4a7c15ULL*(i+1);
      r.state.has_stream_id = true;
      r.integrate.set_pimd_replica_seed(r.state.stream_id);
      if (!settings.restart.empty()) {
        const auto file = r.directory+"/"+settings.restart;
        auto saved = read_batch_checkpoint(file, settings.beads_for(batch_case_name(r.directory)),
                                           &r.box, &r.atom, &r.restart_temperature);
        r.lift_legacy_positions = saved.version < 2;
        if (settings.resume) {
          check_continuation(saved, settings, r.directory);
          r.state = std::move(saved);
          r.integrate.set_pimd_replica_seed(r.state.stream_id);
        } else {
          r.state.time = saved.time;
          r.state.total_steps = saved.total_steps;
        }
      }
      r.state.case_name = batch_case_name(r.directory);
      r.box.set_is_orthogonal();
      groups[{r.state.stage,r.state.completed}].push_back(&r);
    }
    for (auto& g : groups) run_group(settings,g.second,dp,input);
    first = last;
  }
  return true;
#else
  PRINT_INPUT_ERROR("pimd_batch requires the ordinary atomistic GPUMD executable.");
  return false;
#endif
}
