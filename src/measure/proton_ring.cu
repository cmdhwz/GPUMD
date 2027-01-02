#include "proton_ring.cuh"
#include "proton_ring_kernels.cuh"
#include "model/atom.cuh"
#include "integrate/integrate.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_vector.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>
#include <vector>
#ifdef USE_NETCDF
#include <netcdf.h>
#endif

namespace {
constexpr int DRAIN_SAMPLES = 16;
void fail(const std::string& message) { PRINT_INPUT_ERROR(message.c_str()); }
int positive(const std::string& text)
{
  char* end = nullptr;
  const long value = std::strtol(text.c_str(), &end, 10);
  if (!end || *end || value <= 0 || value > 2147483647) fail("Invalid proton sampling interval.");
  return static_cast<int>(value);
}
#ifdef USE_NETCDF
void nc_check(int code)
{
  if (code != NC_NOERR) fail(std::string("Proton NetCDF: ") + nc_strerror(code));
}
void nc_shape(int id, int var, nc_type type, const std::vector<size_t>& expected)
{
  int rank, dims[NC_MAX_VAR_DIMS];
  nc_type actual;
  nc_check(nc_inq_var(id, var, nullptr, &actual, &rank, dims, nullptr));
  if (actual != type || rank != static_cast<int>(expected.size()))
    fail("Invalid proton NetCDF variable type or rank.");
  for (int i=0;i<rank;++i) {
    size_t size;
    nc_check(nc_inq_dimlen(id, dims[i], &size));
    if (size != expected[i]) fail("Invalid proton NetCDF variable dimensions.");
  }
}
#endif
}

struct ProtonRing::Impl {
  std::vector<std::string> tokens;
  std::string directory, path, pair_file, ensemble;
  int stage, interval = 1, natoms = 0, beads = 0, hold = 1, examples = 32;
  int sample_slot = 0, last_step = 0, hydrogen_count = 0, unresolved_count = 0, recheck_period = 1;
  int block_samples = 0, block_capacity = 0, block_start = 0, block_end = 0;
  double dt_fs = 0, hold_fs = 1;
  double block_ps = 5;
  float delta_cutoff = 0.1f;
  bool dynamics = false, started = false, finished = false;
  size_t rows = 0;
  size_t block_rows = 0;
  int ncid = -1, event_var = -1, event_geom_var = -1, hist_c_var = -1, hist_b_var = -1;
  int event_nearest_id_var = -1, event_nearest_distance_var = -1;
  int event_contact_min_var = -1, event_contact_min_step_var = -1;
  int stats_var = -1, moments_var = -1, ohcl_var = -1;
  int block_range_var = -1, block_steps_var = -1, block_centroid_var = -1, block_bead_var = -1;
  std::vector<int> ohcl_index, ohcl_pairs;
  std::vector<ProtonRingPair> pairs;
  ProtonRingFilter filters[2] = {{2.20f, 2.65f, 0.80f, -0.5f, 0.02f, 1}, {0, 0, 0, 0, 0, 0}};
  ProtonRingContact contact{};
  GPU_Vector<ProtonRingPair> gpu_pairs;
  GPU_Vector<ProtonRingFilter> gpu_filters;
  GPU_Vector<ProtonRingGeometry> geometry;
  GPU_Vector<float> delta_beads;
  GPU_Vector<float> distance_beads;
  GPU_Vector<unsigned long long> block_steps, block_centroid, block_bead;
  GPU_Vector<double*> positions;
  GPU_Vector<ProtonRingState> states;
  GPU_Vector<int> gpu_ohcl_index;
  GPU_Vector<int> atom_types;
  GPU_Vector<int> ion_ids;
  int ion_count = 0;
  GPU_Vector<double> centroids;
  GPU_Vector<unsigned long long> ohcl_hist;
  GPU_Vector<ProtonRingEvent> events;
  GPU_Vector<int> event_count;
  std::vector<ProtonRingState> host_states;
  std::vector<ProtonRingEvent> host_events;
  RingClips clips;
  Box last_box;
  const Box* last_device_box = nullptr;

  Impl(const std::vector<std::string>& t, const std::string& dir, int s)
    : tokens(t), directory(dir), stage(s) {}
  void read_pairs(Atom&, const Box&);
  void open_output(const std::string&);
  void drain();
  void write_hist();
  void write_block();
  ProtonRingDescriptor descriptor(const Box&, const Box*);
  void sampled(int step);
};

ProtonRingDescriptor ProtonRing::Impl::descriptor(const Box& box, const Box* device_box)
{
  return {static_cast<int>(pairs.size()),natoms,beads,interval,hold,recheck_period,ion_count,
    delta_cutoff,dynamics,gpu_pairs.data(),gpu_filters.data(),geometry.data(),delta_beads.data(),
    distance_beads.data(),states.data(),gpu_ohcl_index.data(),atom_types.data(),
    ion_count ? ion_ids.data() : nullptr,ohcl_hist.data(),events.data(),event_count.data(),contact,
    clips.view(),positions.data(),centroids.data(),box,device_box,
    {block_steps.data(),block_centroid.data(),block_bead.data()}};
}

void ProtonRing::Impl::sampled(int step)
{
  if (step % interval) return;
  if (!block_samples) block_start = step;
  block_end = step;
  if (++block_samples == block_capacity) write_block();
  if (dynamics && ++sample_slot == DRAIN_SAMPLES) drain();
}

ProtonRing::ProtonRing(const std::vector<std::string>& tokens,
                       const std::string& directory, int stage)
  : impl_(new Impl(tokens, directory, stage)) {}
ProtonRing::~ProtonRing() = default;
std::string ProtonRing::filename(int stage)
{
  std::ostringstream out;
  out << "proton_s" << std::setw(4) << std::setfill('0') << stage + 1 << ".nc";
  return out.str();
}

void ProtonRing::Impl::read_pairs(Atom& atom, const Box& box)
{
  if (pair_file.empty()) {
    for (const auto& symbol : atom.cpu_atom_symbol)
      if (symbol == "Cl") fail("Cl system requires a calibrated proton pairs file.");
    if (atom.position_beads.empty()) fail("Missing proton bead coordinates.");
    const size_t n3 = static_cast<size_t>(natoms)*3;
    std::vector<double> base(n3), bead(n3), centroid(n3, 0.0);
    atom.position_beads[0].copy_to_host(base.data());
    for (int j = 0; j < beads; ++j) {
      atom.position_beads[j].copy_to_host(bead.data());
      for (int i = 0; i < natoms; ++i) {
        double x = bead[i]-base[i], y = bead[i+natoms]-base[i+natoms], z = bead[i+2*natoms]-base[i+2*natoms];
        if (box.is_orthogonal) {
          if (box.pbc_x) x -= nearbyint(x/box.cpu_h[0])*box.cpu_h[0];
          if (box.pbc_y) y -= nearbyint(y/box.cpu_h[4])*box.cpu_h[4];
          if (box.pbc_z) z -= nearbyint(z/box.cpu_h[8])*box.cpu_h[8];
        } else apply_mic(box,x,y,z);
        centroid[i] += (base[i]+x)/beads;
        centroid[i+natoms] += (base[i+natoms]+y)/beads;
        centroid[i+2*natoms] += (base[i+2*natoms]+z)/beads;
      }
    }
    std::vector<int> oxygens;
    for (int i = 0; i < natoms; ++i) if (atom.cpu_atom_symbol[i] == "O") oxygens.push_back(i);
    std::map<std::pair<int,int>,size_t> assigned;
    std::vector<bool> duplicate;
    for (int h = 0; h < natoms; ++h) if (atom.cpu_atom_symbol[h] == "H") {
      ++hydrogen_count;
      double best = 1e100, second = 1e100, third = 1e100;
      int a = -1, b = -1;
      for (int o : oxygens) {
        double x=centroid[h]-centroid[o], y=centroid[h+natoms]-centroid[o+natoms], z=centroid[h+2*natoms]-centroid[o+2*natoms];
        if (box.is_orthogonal) {
          if (box.pbc_x) x -= nearbyint(x/box.cpu_h[0])*box.cpu_h[0];
          if (box.pbc_y) y -= nearbyint(y/box.cpu_h[4])*box.cpu_h[4];
          if (box.pbc_z) z -= nearbyint(z/box.cpu_h[8])*box.cpu_h[8];
        } else apply_mic(box,x,y,z);
        const double r = std::sqrt(x*x+y*y+z*z);
        if (r < best) { third=second; second=best; b=a; best=r; a=o; }
        else if (r < second) { third=second; second=r; b=o; }
        else if (r < third) third=r;
      }
      if (a < 0 || b < 0 || third-second < 0.02) { ++unresolved_count; continue; }
      if (a>b) std::swap(a,b);
      const size_t i=pairs.size();
      const auto inserted=assigned.emplace(std::make_pair(a,b),i);
      pairs.push_back({h,a,b,0});
      duplicate.push_back(false);
      if (!inserted.second) duplicate[i]=duplicate[inserted.first->second]=true;
    }
    std::vector<ProtonRingPair> unique;
    for (size_t i=0;i<pairs.size();++i) {
      if (duplicate[i]) ++unresolved_count; else unique.push_back(pairs[i]);
    }
    pairs.swap(unique);
    if (pairs.empty()) fail("No unambiguous proton pairs.");
    return;
  }
  std::ifstream input(directory + "/" + pair_file);
  if (!input) fail("Cannot read proton pairs file.");
  std::vector<int> seen(natoms, 0);
  std::map<std::pair<int,int>,int> assigned;
  std::string line;
  if (!std::getline(input, line)) fail("Empty proton pairs file.");
  if (!line.empty() && line.back() == '\r') line.pop_back();
  if (line != "proton_pairs_v1") fail("Proton pairs file must start with proton_pairs_v1.");
  while (std::getline(input, line)) {
    std::istringstream fields(line);
    std::string first;
    if (!(fields >> first) || first[0] == '#') continue;
    if (first == "geom") {
      std::string kind; double rmin, rmax, rho, angle, gap;
      if (!(fields >> kind >> rmin >> rmax >> rho >> angle >> gap) ||
          (kind != "OHO" && kind != "OHCl") || !std::isfinite(rmin) ||
          !std::isfinite(rmax) || !std::isfinite(rho) || !std::isfinite(angle) ||
          !std::isfinite(gap) || rmin < 0 || rmax <= rmin ||
          rho <= 0 || angle < 0 || angle > 180 || gap < 0)
        fail("Invalid proton geom record.");
      const int channel = kind == "OHO" ? 0 : 1;
      filters[channel] = {float(rmin), float(rmax), float(rho),
                          float(std::cos(angle*3.141592653589793/180)), float(gap), 1};
      continue;
    }
    if (first == "contact") {
      std::string kind, extra; double enter, exit, angle;
      if (contact.enabled || !(fields >> kind >> enter >> exit >> angle) || (fields >> extra) ||
          kind != "OHCl" || !std::isfinite(enter) || !std::isfinite(exit) ||
          !std::isfinite(angle) || enter <= 0 || exit <= enter || angle < 0 || angle > 180)
        fail("Invalid proton contact record.");
      contact = {float(enter), float(exit), float(std::cos(angle*3.141592653589793/180)), 1};
      continue;
    }
    char* end = nullptr;
    const long h = std::strtol(first.c_str(), &end, 10);
    int a, b;
    if (!end || *end || h < 0 || h >= natoms || !(fields >> a >> b) ||
        atom.cpu_atom_symbol[h] != "H" || seen[h]++)
      fail("Invalid or repeated hydrogen in proton pairs file.");
    ++hydrogen_count;
    if (a == -1 && b == -1) {
      std::string reason;
      if (!(fields >> reason) ||
          (reason != "ambiguous" && reason != "conflict" && reason != "missing"))
        fail("Unassigned proton pair requires a reason.");
      ++unresolved_count;
      continue;
    }
    if (a < 0 || b < 0 || a >= natoms || b >= natoms || a == b ||
        atom.cpu_atom_symbol[a] != "O" ||
        (atom.cpu_atom_symbol[b] != "O" && atom.cpu_atom_symbol[b] != "Cl"))
      fail("Proton pair must be H O O or H O Cl.");
    const int channel = atom.cpu_atom_symbol[b] == "Cl" ? 1 : 0;
    if (!channel && a > b) std::swap(a, b);
    if (!assigned.emplace(std::make_pair(a,b),static_cast<int>(h)).second)
      fail("Multiple hydrogen atoms assigned to one proton pair.");
    pairs.push_back({static_cast<int>(h), a, b, channel});
  }
  for (int h = 0; h < natoms; ++h)
    if (atom.cpu_atom_symbol[h] == "H" && !seen[h]) fail("Proton pair file omits hydrogen.");
  if (pairs.empty()) fail("No unambiguous proton pairs.");
  for (const auto& p : pairs) if (!filters[p.channel].enabled)
    fail("Proton O-H-Cl pairs require a geom OHCl record.");
  (void)box;
}

#ifdef USE_NETCDF
void ProtonRing::Impl::open_output(const std::string& resume)
{
  if (!resume.empty()) {
    std::istringstream parsed(resume);
    std::string marker;
    int saved_step;
    size_t saved_rows, saved_pairs;
    if (!(parsed >> marker >> saved_step >> saved_rows >> saved_pairs) || marker != "ring1" ||
        saved_step <= 0 || saved_pairs != pairs.size())
      fail("Invalid proton checkpoint state.");
    const std::string state_path = path + ".state." + std::to_string(saved_step);
    int checkpoint_id, pair_var, state_var, pair_dim, state_dim;
    size_t pair_bytes, state_bytes;
    nc_check(nc_open(state_path.c_str(), NC_NOWRITE, &checkpoint_id));
    nc_check(nc_inq_dimid(checkpoint_id, "pair_bytes", &pair_dim));
    nc_check(nc_inq_dimid(checkpoint_id, "state_bytes", &state_dim));
    nc_check(nc_inq_dimlen(checkpoint_id, pair_dim, &pair_bytes));
    nc_check(nc_inq_dimlen(checkpoint_id, state_dim, &state_bytes));
    if (pair_bytes != pairs.size()*sizeof(ProtonRingPair) ||
        state_bytes != host_states.size()*sizeof(ProtonRingState))
      fail("Invalid proton checkpoint size.");
    nc_check(nc_inq_varid(checkpoint_id, "pairs", &pair_var));
    nc_check(nc_inq_varid(checkpoint_id, "states", &state_var));
    nc_shape(checkpoint_id, pair_var, NC_UBYTE, {pair_bytes});
    nc_shape(checkpoint_id, state_var, NC_UBYTE, {state_bytes});
    std::vector<ProtonRingPair> saved(pairs.size());
    nc_check(nc_get_var_uchar(checkpoint_id, pair_var, reinterpret_cast<unsigned char*>(saved.data())));
    nc_check(nc_get_var_uchar(checkpoint_id, state_var, reinterpret_cast<unsigned char*>(host_states.data())));
    int filter_var;
    ProtonRingFilter saved_filters[2];
    nc_check(nc_inq_varid(checkpoint_id, "filters", &filter_var));
    nc_shape(checkpoint_id, filter_var, NC_UBYTE, {sizeof(saved_filters)});
    nc_check(nc_get_var_uchar(checkpoint_id, filter_var, reinterpret_cast<unsigned char*>(saved_filters)));
    float saved_contact[4]; size_t contact_size;
    nc_type contact_type;
    nc_check(nc_inq_att(checkpoint_id, NC_GLOBAL, "contact", &contact_type, &contact_size));
    if (contact_type != NC_FLOAT || contact_size != 4) fail("Invalid proton contact checkpoint.");
    nc_check(nc_get_att_float(checkpoint_id, NC_GLOBAL, "contact", saved_contact));
    if (saved_contact[0] != contact.enter || saved_contact[1] != contact.exit ||
        saved_contact[2] != contact.cos_angle || saved_contact[3] != float(contact.enabled))
      fail("Proton contact criteria changed since checkpoint.");
    for (int i=0;i<2;++i)
      if (filters[i].rmin != saved_filters[i].rmin || filters[i].rmax != saved_filters[i].rmax ||
          filters[i].rho != saved_filters[i].rho || filters[i].cos_angle != saved_filters[i].cos_angle ||
          filters[i].gap != saved_filters[i].gap || filters[i].enabled != saved_filters[i].enabled)
        fail("Proton geometry filters changed since checkpoint.");
    if (!ohcl_pairs.empty()) {
      int hist_var, hist_dim;
      size_t hist_bytes;
      nc_check(nc_inq_dimid(checkpoint_id, "ohcl_bytes", &hist_dim));
      nc_check(nc_inq_dimlen(checkpoint_id, hist_dim, &hist_bytes));
      if (hist_bytes != ohcl_pairs.size()*66*66*sizeof(unsigned long long))
        fail("Invalid proton O-H-Cl checkpoint size.");
      std::vector<unsigned long long> values(ohcl_pairs.size()*66*66);
      nc_check(nc_inq_varid(checkpoint_id, "ohcl", &hist_var));
      nc_shape(checkpoint_id, hist_var, NC_UBYTE, {hist_bytes});
      nc_check(nc_get_var_uchar(checkpoint_id, hist_var, reinterpret_cast<unsigned char*>(values.data())));
      ohcl_hist.copy_from_host(values.data());
    }
    clips.load(checkpoint_id);
    int block_meta[4];
    double saved_block_ps;
    nc_type block_type; size_t block_size;
    nc_check(nc_inq_att(checkpoint_id, NC_GLOBAL, "block_state", &block_type, &block_size));
    if (block_type != NC_INT || block_size != 4) fail("Invalid proton block checkpoint state.");
    nc_check(nc_inq_att(checkpoint_id, NC_GLOBAL, "block_ps", &block_type, &block_size));
    if (block_type != NC_DOUBLE || block_size != 1) fail("Invalid proton block checkpoint duration.");
    nc_check(nc_get_att_int(checkpoint_id, NC_GLOBAL, "block_state", block_meta));
    nc_check(nc_get_att_double(checkpoint_id, NC_GLOBAL, "block_ps", &saved_block_ps));
    if (saved_block_ps != block_ps || block_meta[0] < 0 || block_meta[0] >= block_capacity ||
        block_meta[3] < 0 || (block_meta[0] == 0 && (block_meta[1] != 0 || block_meta[2] != 0)) ||
        (block_meta[0] > 0 && (block_meta[1] <= 0 || block_meta[2] > saved_step ||
         static_cast<long long>(block_meta[2]) - block_meta[1] != (block_meta[0]-1)*static_cast<long long>(interval))))
      fail("Invalid proton block checkpoint metadata.");
    block_samples = block_meta[0]; block_start = block_meta[1]; block_end = block_meta[2];
    block_rows = static_cast<size_t>(block_meta[3]);
    int bv;
    std::vector<unsigned long long> block_values(2 + 2*PROTON_RING_JOINT_SIZE);
    nc_check(nc_inq_varid(checkpoint_id, "block_state_data", &bv));
    nc_shape(checkpoint_id, bv, NC_UINT64, {block_values.size()});
    nc_check(nc_get_var_ulonglong(checkpoint_id, bv, block_values.data()));
    block_steps.copy_from_host(block_values.data());
    block_centroid.copy_from_host(block_values.data()+2);
    block_bead.copy_from_host(block_values.data()+2+PROTON_RING_JOINT_SIZE);
    nc_check(nc_close(checkpoint_id));
    for (size_t i = 0; i < pairs.size(); ++i)
      if (saved[i].hydrogen != pairs[i].hydrogen || saved[i].first != pairs[i].first ||
          saved[i].second != pairs[i].second || saved[i].channel != pairs[i].channel)
        fail("Proton pairs changed since checkpoint.");
    states.copy_from_host(host_states.data());
    nc_check(nc_open(path.c_str(), NC_WRITE, &ncid));
    int saved_interval, saved_beads, saved_last, saved_complete, output_pair_var;
    double saved_dt, saved_hold;
    float saved_delta;
    nc_check(nc_get_att_int(ncid, NC_GLOBAL, "sample_interval", &saved_interval));
    nc_check(nc_get_att_int(ncid, NC_GLOBAL, "beads", &saved_beads));
    nc_check(nc_get_att_int(ncid, NC_GLOBAL, "last_step", &saved_last));
    nc_check(nc_get_att_int(ncid, NC_GLOBAL, "complete", &saved_complete));
    nc_check(nc_get_att_double(ncid, NC_GLOBAL, "time_step_fs", &saved_dt));
    nc_check(nc_get_att_double(ncid, NC_GLOBAL, "hold_fs", &saved_hold));
    nc_check(nc_get_att_float(ncid, NC_GLOBAL, "delta_A", &saved_delta));
    if (saved_interval != interval || saved_beads != beads || saved_last != saved_step ||
        saved_complete || saved_dt != dt_fs || saved_hold != hold_fs || saved_delta != delta_cutoff)
      fail("Proton output metadata differs from checkpoint.");
    nc_check(nc_inq_att(ncid, NC_GLOBAL, "contact", &contact_type, &contact_size));
    if (contact_type != NC_FLOAT || contact_size != 4) fail("Invalid proton output contact criteria.");
    float output_contact[4];
    nc_check(nc_get_att_float(ncid, NC_GLOBAL, "contact", output_contact));
    for (int i=0; i<4; ++i)
      if (output_contact[i] != saved_contact[i]) fail("Proton output contact criteria differ from checkpoint.");
    nc_check(nc_inq_att(ncid, NC_GLOBAL, "block_ps", &block_type, &block_size));
    if (block_type != NC_DOUBLE || block_size != 1) fail("Invalid proton output block duration.");
    double output_block_ps;
    nc_check(nc_get_att_double(ncid, NC_GLOBAL, "block_ps", &output_block_ps));
    if (output_block_ps != block_ps) fail("Proton output block duration differs from checkpoint.");
    nc_check(nc_inq_varid(ncid, "pairs", &output_pair_var));
    nc_shape(ncid, output_pair_var, NC_INT, {pairs.size(),4});
    std::vector<int> output_pairs(pairs.size()*4);
    nc_check(nc_get_var_int(ncid, output_pair_var, output_pairs.data()));
    for (size_t i=0;i<pairs.size();++i)
      if (output_pairs[4*i] != pairs[i].hydrogen || output_pairs[4*i+1] != pairs[i].first ||
          output_pairs[4*i+2] != pairs[i].second || output_pairs[4*i+3] != pairs[i].channel)
        fail("Proton output pair identities differ from checkpoint.");
    int event_dim;
    size_t actual_rows;
    nc_check(nc_inq_dimid(ncid, "event", &event_dim));
    nc_check(nc_inq_dimlen(ncid, event_dim, &actual_rows));
    if (actual_rows != saved_rows) fail("Proton event output differs from checkpoint.");
    int block_dim; size_t actual_blocks;
    nc_check(nc_inq_dimid(ncid, "block", &block_dim));
    nc_check(nc_inq_dimlen(ncid, block_dim, &actual_blocks));
    if (actual_blocks != block_rows) fail("Proton block output differs from checkpoint.");
    nc_check(nc_inq_varid(ncid, "block_range", &block_range_var));
    nc_check(nc_inq_varid(ncid, "block_valid_steps", &block_steps_var));
    nc_check(nc_inq_varid(ncid, "block_joint_centroid", &block_centroid_var));
    nc_check(nc_inq_varid(ncid, "block_joint_bead", &block_bead_var));
    nc_shape(ncid,block_range_var,NC_INT,{block_rows,2});
    nc_shape(ncid,block_steps_var,NC_UINT64,{block_rows,2});
    nc_shape(ncid,block_centroid_var,NC_UINT64,{block_rows,2,202,PROTON_RING_R_BINS});
    nc_shape(ncid,block_bead_var,NC_UINT64,{block_rows,2,202,PROTON_RING_R_BINS});
    nc_check(nc_inq_varid(ncid, "events", &event_var));
    nc_check(nc_inq_varid(ncid, "event_geometry", &event_geom_var));
    nc_check(nc_inq_varid(ncid, "event_nearest_id", &event_nearest_id_var));
    nc_check(nc_inq_varid(ncid, "event_nearest_distance", &event_nearest_distance_var));
    if (contact.enabled) {
      nc_check(nc_inq_varid(ncid, "event_contact_min_distance", &event_contact_min_var));
      nc_check(nc_inq_varid(ncid, "event_contact_min_step", &event_contact_min_step_var));
      nc_shape(ncid,event_contact_min_var,NC_FLOAT,{actual_rows});
      nc_shape(ncid,event_contact_min_step_var,NC_INT,{actual_rows});
    }
    nc_check(nc_inq_varid(ncid, "centroid_hist", &hist_c_var));
    nc_check(nc_inq_varid(ncid, "bead_hist", &hist_b_var));
    nc_check(nc_inq_varid(ncid, "stats", &stats_var));
    nc_check(nc_inq_varid(ncid, "moments", &moments_var));
    if (!ohcl_pairs.empty()) nc_check(nc_inq_varid(ncid, "ohcl_distance_hist", &ohcl_var));
    nc_shape(ncid,event_var,NC_INT,{actual_rows,10});
    nc_shape(ncid,event_geom_var,NC_FLOAT,{actual_rows,3});
    nc_shape(ncid,event_nearest_id_var,NC_INT,{actual_rows,2});
    nc_shape(ncid,event_nearest_distance_var,NC_FLOAT,{actual_rows,2});
    nc_shape(ncid,hist_c_var,NC_UINT64,{pairs.size(),PROTON_RING_BINS});
    nc_shape(ncid,hist_b_var,NC_UINT64,{pairs.size(),PROTON_RING_BINS});
    nc_shape(ncid,stats_var,NC_UINT64,{pairs.size(),8});
    nc_shape(ncid,moments_var,NC_DOUBLE,{pairs.size(),2});
    if (!ohcl_pairs.empty()) nc_shape(ncid,ohcl_var,NC_UINT64,{ohcl_pairs.size(),66,66});
    rows = saved_rows;
    last_step = saved_step;
    return;
  }
  nc_check(nc_create(path.c_str(), NC_NETCDF4 | NC_NOCLOBBER, &ncid));
  int pd, bd, ed, ef, pf, sf, mf, md, cd, fd, pair_var, filter_var;
  nc_check(nc_def_dim(ncid, "pair", pairs.size(), &pd));
  nc_check(nc_def_dim(ncid, "bin", PROTON_RING_BINS, &bd));
  nc_check(nc_def_dim(ncid, "event", NC_UNLIMITED, &ed));
  nc_check(nc_def_dim(ncid, "event_field", 10, &ef));
  nc_check(nc_def_dim(ncid, "pair_field", 4, &pf));
  nc_check(nc_def_dim(ncid, "stats_field", 8, &sf));
  nc_check(nc_def_dim(ncid, "geometry_field", 3, &mf));
  int ion_dim;
  nc_check(nc_def_dim(ncid, "ion_species", 2, &ion_dim));
  nc_check(nc_def_dim(ncid, "moment_field", 2, &md));
  nc_check(nc_def_dim(ncid, "channel", 2, &cd));
  nc_check(nc_def_dim(ncid, "filter_field", 6, &fd));
  int block_dim, block_range_dim, block_r_dim;
  nc_check(nc_def_dim(ncid, "block", NC_UNLIMITED, &block_dim));
  nc_check(nc_def_dim(ncid, "block_endpoint", 2, &block_range_dim));
  nc_check(nc_def_dim(ncid, "block_r_bin", PROTON_RING_R_BINS, &block_r_dim));
  int block_range_dims[] = {block_dim,block_range_dim}, block_step_dims[] = {block_dim,cd};
  int block_joint_dims[] = {block_dim,cd,bd,block_r_dim};
  nc_check(nc_def_var(ncid, "block_range", NC_INT, 2, block_range_dims, &block_range_var));
  nc_check(nc_def_var(ncid, "block_valid_steps", NC_UINT64, 2, block_step_dims, &block_steps_var));
  nc_check(nc_def_var(ncid, "block_joint_centroid", NC_UINT64, 4, block_joint_dims, &block_centroid_var));
  nc_check(nc_def_var(ncid, "block_joint_bead", NC_UINT64, 4, block_joint_dims, &block_bead_var));
  for (int id : {block_range_var, block_steps_var, block_centroid_var, block_bead_var})
    nc_check(nc_def_var_deflate(ncid, id, 1, 1, 2));
  const char* block_description = "channel=OHO,OHCl; delta bins: underflow, 200 bins [-2,2) A, overflow; R bins: underflow, 100 bins [0,5) A, overflow";
  for (int id : {block_centroid_var, block_bead_var})
    nc_check(nc_put_att_text(ncid, id, "bins", std::strlen(block_description), block_description));
  const char* block_step_description = "sum of contiguous valid intervals in simulation steps, assigned to the block of the later sample";
  nc_check(nc_put_att_text(ncid, block_steps_var, "description", std::strlen(block_step_description), block_step_description));
  int pair_dims[] = {pd,pf}, hist_dims[] = {pd,bd}, event_dims[] = {ed,ef}, stats_dims[] = {pd,sf};
  int event_geom_dims[] = {ed,mf}, moment_dims[] = {pd,md};
  int event_ion_dims[] = {ed,ion_dim};
  int filter_dims[] = {cd,fd};
  nc_check(nc_def_var(ncid, "pairs", NC_INT, 2, pair_dims, &pair_var));
  nc_check(nc_def_var(ncid, "centroid_hist", NC_UINT64, 2, hist_dims, &hist_c_var));
  nc_check(nc_def_var(ncid, "bead_hist", NC_UINT64, 2, hist_dims, &hist_b_var));
  nc_check(nc_def_var(ncid, "stats", NC_UINT64, 2, stats_dims, &stats_var));
  nc_check(nc_def_var(ncid, "events", NC_INT, 2, event_dims, &event_var));
  nc_check(nc_def_var(ncid, "event_geometry", NC_FLOAT, 2, event_geom_dims, &event_geom_var));
  nc_check(nc_def_var(ncid, "event_nearest_id", NC_INT, 2, event_ion_dims, &event_nearest_id_var));
  nc_check(nc_def_var(ncid, "event_nearest_distance", NC_FLOAT, 2, event_ion_dims, &event_nearest_distance_var));
  if (contact.enabled) {
    nc_check(nc_def_var(ncid, "event_contact_min_distance", NC_FLOAT, 1, &ed, &event_contact_min_var));
    nc_check(nc_def_var(ncid, "event_contact_min_step", NC_INT, 1, &ed, &event_contact_min_step_var));
    nc_check(nc_def_var_deflate(ncid, event_contact_min_var, 1, 1, 2));
    nc_check(nc_def_var_deflate(ncid, event_contact_min_step_var, 1, 1, 2));
    const char* minimum_note = "minimum centroid H-Cl distance while contact active, excluding exit or interruption frame; NaN and -1 for other events";
    nc_check(nc_put_att_text(ncid, event_contact_min_var, "description", std::strlen(minimum_note), minimum_note));
    const char* unit = "angstrom";
    nc_check(nc_put_att_text(ncid, event_contact_min_var, "units", std::strlen(unit), unit));
  }
  const char* ion_description = "Na,Cl; zero-based atom IDs; -1 and NaN indicate missing; channel Cl excluded";
  nc_check(nc_put_att_text(ncid, event_nearest_id_var, "description", std::strlen(ion_description), ion_description));
  const char* angstrom = "angstrom";
  nc_check(nc_put_att_text(ncid, event_nearest_distance_var, "units", std::strlen(angstrom), angstrom));
  nc_check(nc_def_var(ncid, "moments", NC_DOUBLE, 2, moment_dims, &moments_var));
  nc_check(nc_def_var(ncid, "geometry_filters", NC_FLOAT, 2, filter_dims, &filter_var));
  int ohcl_pairs_var = -1;
  if (!ohcl_pairs.empty()) {
    int od, side, dims[3];
    nc_check(nc_def_dim(ncid, "ohcl_pair", ohcl_pairs.size(), &od));
    nc_check(nc_def_dim(ncid, "distance_bin", 66, &side));
    dims[0]=od;dims[1]=side;dims[2]=side;
    nc_check(nc_def_var(ncid, "ohcl_pair_index", NC_INT, 1, &od, &ohcl_pairs_var));
    nc_check(nc_def_var(ncid, "ohcl_distance_hist", NC_UINT64, 3, dims, &ohcl_var));
    nc_check(nc_def_var_deflate(ncid, ohcl_var, 1, 1, 2));
  }
  for (int id : {hist_c_var, hist_b_var, stats_var, event_var, event_geom_var, event_nearest_id_var, event_nearest_distance_var, moments_var})
    nc_check(nc_def_var_deflate(ncid, id, 1, 1, 2));
  nc_check(nc_put_att_int(ncid, NC_GLOBAL, "sample_interval", NC_INT, 1, &interval));
  nc_check(nc_put_att_int(ncid, NC_GLOBAL, "beads", NC_INT, 1, &beads));
  nc_check(nc_put_att_int(ncid, NC_GLOBAL, "hydrogen_count", NC_INT, 1, &hydrogen_count));
  nc_check(nc_put_att_int(ncid, NC_GLOBAL, "unresolved_count", NC_INT, 1, &unresolved_count));
  nc_check(nc_put_att_text(ncid, NC_GLOBAL, "ensemble", ensemble.size(), ensemble.c_str()));
  const int zero = 0;
  nc_check(nc_put_att_int(ncid, NC_GLOBAL, "last_step", NC_INT, 1, &zero));
  nc_check(nc_put_att_int(ncid, NC_GLOBAL, "complete", NC_INT, 1, &zero));
  nc_check(nc_put_att_double(ncid, NC_GLOBAL, "time_step_fs", NC_DOUBLE, 1, &dt_fs));
  nc_check(nc_put_att_double(ncid, NC_GLOBAL, "hold_fs", NC_DOUBLE, 1, &hold_fs));
  nc_check(nc_put_att_float(ncid, NC_GLOBAL, "delta_A", NC_FLOAT, 1, &delta_cutoff));
  nc_check(nc_put_att_double(ncid, NC_GLOBAL, "block_ps", NC_DOUBLE, 1, &block_ps));
  const float contact_data[] = {contact.enter, contact.exit, contact.cos_angle, float(contact.enabled)};
  nc_check(nc_put_att_float(ncid, NC_GLOBAL, "contact", NC_FLOAT, 4, contact_data));
  nc_check(nc_enddef(ncid));
  std::vector<int> data;
  for (const auto& p : pairs) data.insert(data.end(), {p.hydrogen,p.first,p.second,p.channel});
  nc_check(nc_put_var_int(ncid, pair_var, data.data()));
  const float filter_data[] = {filters[0].rmin,filters[0].rmax,filters[0].rho,filters[0].cos_angle,filters[0].gap,float(filters[0].enabled),
                               filters[1].rmin,filters[1].rmax,filters[1].rho,filters[1].cos_angle,filters[1].gap,float(filters[1].enabled)};
  nc_check(nc_put_var_float(ncid, filter_var, filter_data));
  if (ohcl_pairs_var >= 0) nc_check(nc_put_var_int(ncid, ohcl_pairs_var, ohcl_pairs.data()));
}

void ProtonRing::Impl::drain()
{
  if (!sample_slot) return;
  int count = 0;
  event_count.copy_to_host(&count);
  if (count < 0 || count > static_cast<int>(host_events.size()))
    fail("Proton event queue overflow.");
  if (count) {
    events.copy_to_host(host_events.data(), count);
    std::vector<int> packed;
    std::vector<float> geom;
    std::vector<int> nearest_id;
    std::vector<float> nearest_distance;
    std::vector<float> contact_min;
    std::vector<int> contact_min_step;
    packed.reserve(static_cast<size_t>(count)*10);
    for (int i = 0; i < count; ++i) {
      const auto& e = host_events[i];
      clips.event(e.pair, e.start, e.end, e.outcome);
      packed.insert(packed.end(), {e.pair,e.start,e.first_opposite,e.confirmation,e.end,
        e.outcome,e.direction,e.probe_frames,e.deloc_frames,e.centered_frames});
      geom.insert(geom.end(), {e.delta,e.distance,e.variance});
      nearest_id.insert(nearest_id.end(), {e.nearest_na,e.nearest_cl});
      nearest_distance.insert(nearest_distance.end(), {e.distance_na,e.distance_cl});
      if (contact.enabled) {
        contact_min.push_back(e.contact_min_distance);
        contact_min_step.push_back(e.contact_min_step);
      }
    }
    const size_t start[] = {rows,0}, extent[] = {static_cast<size_t>(count),10};
    nc_check(nc_put_vara_int(ncid, event_var, start, extent, packed.data()));
    const size_t geom_extent[] = {static_cast<size_t>(count),3};
    nc_check(nc_put_vara_float(ncid, event_geom_var, start, geom_extent, geom.data()));
    const size_t ion_extent[] = {static_cast<size_t>(count),2};
    nc_check(nc_put_vara_int(ncid, event_nearest_id_var, start, ion_extent, nearest_id.data()));
    nc_check(nc_put_vara_float(ncid, event_nearest_distance_var, start, ion_extent, nearest_distance.data()));
    if (contact.enabled) {
      const size_t start1[] = {rows}, count1[] = {static_cast<size_t>(count)};
      nc_check(nc_put_vara_float(ncid, event_contact_min_var, start1, count1, contact_min.data()));
      nc_check(nc_put_vara_int(ncid, event_contact_min_step_var, start1, count1, contact_min_step.data()));
    }
    rows += count;
  }
  clips.flush(last_step);
  const int zero = 0;
  event_count.copy_from_host(&zero);
  sample_slot = 0;
}

void ProtonRing::Impl::write_hist()
{
  states.copy_to_host(host_states.data());
  std::vector<unsigned long long> centroid, bead, stats;
  std::vector<double> moments;
  for (const auto& s : host_states) {
    centroid.insert(centroid.end(), s.centroid_hist, s.centroid_hist + PROTON_RING_BINS);
    bead.insert(bead.end(), s.bead_hist, s.bead_hist + PROTON_RING_BINS);
    stats.insert(stats.end(), {s.valid_frames,s.invalid_frames,s.two_well,s.centered,
                               s.valid_steps,s.left_steps,s.right_steps,s.channel_good});
    moments.insert(moments.end(), {s.sum_distance,s.sum_variance});
  }
  nc_check(nc_put_var_ulonglong(ncid, hist_c_var, centroid.data()));
  nc_check(nc_put_var_ulonglong(ncid, hist_b_var, bead.data()));
  nc_check(nc_put_var_ulonglong(ncid, stats_var, stats.data()));
  nc_check(nc_put_var_double(ncid, moments_var, moments.data()));
  if (ohcl_var >= 0) {
    std::vector<unsigned long long> values(ohcl_pairs.size()*66*66);
    ohcl_hist.copy_to_host(values.data());
    nc_check(nc_put_var_ulonglong(ncid, ohcl_var, values.data()));
  }
  nc_check(nc_put_att_int(ncid, NC_GLOBAL, "last_step", NC_INT, 1, &last_step));
  nc_check(nc_sync(ncid));
}

void ProtonRing::Impl::write_block()
{
  if (!block_samples) return;
  unsigned long long steps[2];
  std::vector<unsigned long long> values(PROTON_RING_JOINT_SIZE);
  block_steps.copy_to_host(steps);
  const int range[] = {block_start,block_end};
  const size_t start2[] = {block_rows,0}, count2[] = {1,2};
  const size_t start4[] = {block_rows,0,0,0}, count4[] = {1,2,202,PROTON_RING_R_BINS};
  nc_check(nc_put_vara_int(ncid, block_range_var, start2, count2, range));
  nc_check(nc_put_vara_ulonglong(ncid, block_steps_var, start2, count2, steps));
  block_centroid.copy_to_host(values.data());
  nc_check(nc_put_vara_ulonglong(ncid, block_centroid_var, start4, count4, values.data()));
  block_bead.copy_to_host(values.data());
  nc_check(nc_put_vara_ulonglong(ncid, block_bead_var, start4, count4, values.data()));
  ++block_rows;
  block_samples = block_start = block_end = 0;
  block_steps.fill(0ULL); block_centroid.fill(0ULL); block_bead.fill(0ULL);
}
#else
void ProtonRing::Impl::open_output(const std::string&) { fail("compute_proton_ring requires NetCDF."); }
void ProtonRing::Impl::drain() {}
void ProtonRing::Impl::write_hist() {}
void ProtonRing::Impl::write_block() {}
#endif

void ProtonRing::begin(Atom& atom, Box& box, Integrate& integrate, double dt,
                       const std::string& resume)
{
  Impl& p = *impl_;
  if (p.tokens.size() < 2 || p.tokens[0] != "compute_proton_ring")
    fail("compute_proton_ring requires an interval.");
  p.interval = positive(p.tokens[1]);
  for (size_t i = 2; i < p.tokens.size(); i += 2) {
    if (i + 1 >= p.tokens.size()) fail("Incomplete proton option.");
    if (p.tokens[i] == "pairs") p.pair_file = p.tokens[i+1];
    else if (p.tokens[i] == "examples") {
      p.examples = p.tokens[i+1] == "0" ? 0 : positive(p.tokens[i+1]);
      if (p.examples > 32) fail("Proton examples must be between 0 and 32.");
    }
    else if (p.tokens[i] == "hold_fs" || p.tokens[i] == "delta_A" || p.tokens[i] == "block_ps") {
      char* end = nullptr;
      const double value = std::strtod(p.tokens[i+1].c_str(), &end);
      if (!end || *end || !std::isfinite(value) || value <= 0)
        fail("Proton hold_fs and delta_A must be positive.");
      if (p.tokens[i] == "hold_fs") p.hold_fs = value;
      else if (p.tokens[i] == "delta_A") p.delta_cutoff = static_cast<float>(value);
      else p.block_ps = value;
    } else fail("Unsupported proton option.");
  }
  p.natoms = atom.number_of_atoms; p.beads = atom.number_of_beads;
  p.last_box = box;
  if (p.beads < 2 || p.beads > 128 || p.natoms < 1)
    fail("compute_proton_ring requires 2 to 128 beads.");
  p.dt_fs = dt * TIME_UNIT_CONVERSION;
  if (!(p.dt_fs > 0)) fail("Invalid proton time step.");
  const double block_count = std::ceil(p.block_ps*1000 / (p.dt_fs*p.interval) - 1e-12);
  if (!std::isfinite(block_count) || block_count < 1 || block_count > 2147483647)
    fail("Invalid proton block duration.");
  p.block_capacity = static_cast<int>(block_count);
  const double hold_count = std::ceil(p.hold_fs / (p.dt_fs*p.interval) - 1e-12);
  if (!std::isfinite(hold_count) || hold_count > 2147483646)
    fail("Proton hold duration exceeds supported sampling count.");
  p.hold = 1 + static_cast<int>(hold_count);
  const auto type = integrate.get_type();
  p.dynamics = type == EnsembleType::RPMD || type == EnsembleType::TRPMD;
  if (!p.dynamics && type != EnsembleType::PIMD) fail("Proton observer requires PIMD or RPMD.");
  p.ensemble = type == EnsembleType::PIMD ? "pimd" : type == EnsembleType::RPMD ? "rpmd" : "trpmd";
  if (!resume.empty() && p.pair_file.empty()) {
#ifdef USE_NETCDF
    std::istringstream saved(resume);
    std::string marker;
    int saved_step;
    size_t saved_rows, saved_count;
    if (!(saved >> marker >> saved_step >> saved_rows >> saved_count) || marker != "ring1" ||
        saved_step <= 0 || saved_count == 0 || saved_count > static_cast<size_t>(p.natoms))
      fail("Invalid proton checkpoint pair count.");
    const std::string saved_path = p.directory + "/" + filename(p.stage) + ".state." + std::to_string(saved_step);
    int id, var;
    nc_check(nc_open(saved_path.c_str(), NC_NOWRITE, &id));
    nc_check(nc_inq_varid(id, "pairs", &var));
    nc_shape(id, var, NC_UBYTE, {saved_count*sizeof(ProtonRingPair)});
    p.pairs.resize(saved_count);
    nc_check(nc_get_var_uchar(id, var, reinterpret_cast<unsigned char*>(p.pairs.data())));
    nc_check(nc_close(id));
    std::vector<int> seen(p.natoms, 0);
    for (const auto& pair : p.pairs) {
      if (pair.hydrogen < 0 || pair.hydrogen >= p.natoms || pair.first < 0 || pair.first >= p.natoms ||
          pair.second < 0 || pair.second >= p.natoms || pair.first >= pair.second || pair.channel != 0 ||
          atom.cpu_atom_symbol[pair.hydrogen] != "H" || atom.cpu_atom_symbol[pair.first] != "O" ||
          atom.cpu_atom_symbol[pair.second] != "O" || seen[pair.hydrogen]++)
        fail("Invalid proton checkpoint pair.");
    }
    for (const auto& symbol : atom.cpu_atom_symbol) {
      if (symbol == "Cl") fail("Cl system requires a calibrated proton pairs file.");
      if (symbol == "H") ++p.hydrogen_count;
    }
    p.unresolved_count = p.hydrogen_count - static_cast<int>(p.pairs.size());
#else
    fail("Proton checkpoint requires NetCDF.");
#endif
  } else {
    p.read_pairs(atom, box);
  }
  p.ohcl_index.assign(p.pairs.size(), -1);
  for (size_t i=0;i<p.pairs.size();++i) if (p.pairs[i].channel == 1) {
    p.ohcl_index[i] = static_cast<int>(p.ohcl_pairs.size());
    p.ohcl_pairs.push_back(static_cast<int>(i));
  }
  p.path = p.directory + "/" + filename(p.stage);
  const size_t count = p.pairs.size();
  if (count > static_cast<size_t>(2147483647/DRAIN_SAMPLES))
    fail("Proton event queue exceeds supported size.");
  p.gpu_pairs.resize(count); p.gpu_pairs.copy_from_host(p.pairs.data());
  p.gpu_filters.resize(2); p.gpu_filters.copy_from_host(p.filters);
  p.gpu_ohcl_index.resize(count); p.gpu_ohcl_index.copy_from_host(p.ohcl_index.data());
  std::vector<int> types(p.natoms,0), ions;
  for(int i=0;i<p.natoms;++i) {
    if(atom.cpu_atom_symbol[i]=="O") types[i]=1;
    if(atom.cpu_atom_symbol[i]=="Cl") types[i]=2;
    if(atom.cpu_atom_symbol[i]=="Na") types[i]=3;
    if(types[i]==2 || types[i]==3) ions.push_back(i);
  }
  p.atom_types.resize(types.size());p.atom_types.copy_from_host(types.data());
  p.ion_count = static_cast<int>(ions.size());
  if (!ions.empty()) { p.ion_ids.resize(ions.size()); p.ion_ids.copy_from_host(ions.data()); }
  p.centroids.resize(static_cast<size_t>(p.natoms)*3);
  const double recheck=std::ceil(100.0/(p.dt_fs*p.interval));
  if(!std::isfinite(recheck)||recheck>2147483647) fail("Proton pair recheck interval is too large.");
  p.recheck_period=std::max(1,static_cast<int>(recheck));
  p.ohcl_hist.resize(std::max<size_t>(1,p.ohcl_pairs.size()*66*66), 0ULL);
  p.geometry.resize(count); p.delta_beads.resize(count*p.beads);
  p.distance_beads.resize(count*p.beads);
  p.block_steps.resize(2,0ULL); p.block_centroid.resize(PROTON_RING_JOINT_SIZE,0ULL);
  p.block_bead.resize(PROTON_RING_JOINT_SIZE,0ULL);
  p.states.resize(count, ProtonRingState{}); p.host_states.resize(count);
  p.events.resize(count*DRAIN_SAMPLES); p.host_events.resize(count*DRAIN_SAMPLES);
  p.event_count.resize(1, 0);
  std::vector<double*> pointers;
  for (auto& bead : atom.position_beads) pointers.push_back(bead.data());
  if (pointers.size() != static_cast<size_t>(p.beads))
    fail("Invalid proton bead coordinates.");
  p.positions.resize(pointers.size()); p.positions.copy_from_host(pointers.data());
  p.clips.init(static_cast<int>(count), p.beads, p.interval, p.dt_fs, p.dynamics ? p.examples : 0);
  p.open_output(resume);
  p.started = true;
}

void ProtonRing::sample(int step, const Atom& atom, const Box& box, const Box* device_box)
{
  Impl& p = *impl_;
  if (!p.started || p.finished || step <= p.last_step)
    fail("Invalid proton sampling state.");
  p.last_step = step;
  p.last_box = box;
  p.last_device_box = device_box;
  if (step % p.interval) return;
  const int count = static_cast<int>(p.pairs.size());
  ProtonRingDescriptor d = p.descriptor(box,device_box);
  if (((step/p.interval - 1) % p.recheck_period) == 0) {
    proton_ring_centroid_kernel<<<(p.natoms+127)/128,128>>>(d,step);
    GPU_CHECK_KERNEL
    proton_ring_recheck_kernel<<<(count+127)/128,128>>>(d,step);
    GPU_CHECK_KERNEL
  }
  proton_ring_geometry_kernel<<<(count+127)/128,128>>>(d,step);
  GPU_CHECK_KERNEL
  proton_ring_accumulate_kernel<<<(count+127)/128,128>>>(d,step);
  GPU_CHECK_KERNEL
  p.sampled(step);
  (void)atom;
}

struct ProtonRingBatch::Impl {
  std::vector<ProtonRing*> rings;
  GPU_Vector<ProtonRingDescriptor> descriptors;
  int max_atoms = 0, max_pairs = 0;
};

ProtonRingBatch::ProtonRingBatch(const std::vector<ProtonRing*>& rings, const Box* device_boxes)
  : impl_(new Impl)
{
  if (rings.empty() || !device_boxes || rings.size() > 65535) fail("Invalid proton batch.");
  impl_->rings = rings;
  std::vector<ProtonRingDescriptor> descriptors;
  for (size_t i = 0; i < rings.size(); ++i) {
    ProtonRing::Impl& p = *rings[i]->impl_;
    if (!p.started || p.finished) fail("Invalid proton batch observer.");
    p.last_device_box = device_boxes+i;
    descriptors.push_back(p.descriptor(p.last_box,p.last_device_box));
    impl_->max_atoms = std::max(impl_->max_atoms,p.natoms);
    impl_->max_pairs = std::max(impl_->max_pairs,static_cast<int>(p.pairs.size()));
  }
  impl_->descriptors.resize(descriptors.size());
  impl_->descriptors.copy_from_host(descriptors.data());
}
ProtonRingBatch::~ProtonRingBatch() = default;

void ProtonRingBatch::sample(int step)
{
  bool due = false, recheck = false;
  for (auto* ring : impl_->rings) {
    ProtonRing::Impl& p = *ring->impl_;
    if (!p.started || p.finished || step <= p.last_step) fail("Invalid proton batch sampling state.");
    p.last_step = step;
    if (step % p.interval == 0) {
      due = true;
      recheck = recheck || ((step/p.interval-1) % p.recheck_period == 0);
    }
  }
  if (!due) return;
  const dim3 atom_grid((impl_->max_atoms+127)/128,static_cast<unsigned>(impl_->rings.size()));
  const dim3 pair_grid((impl_->max_pairs+127)/128,static_cast<unsigned>(impl_->rings.size()));
  if (recheck) {
    proton_ring_centroid_batch_kernel<<<atom_grid,128>>>(impl_->descriptors.data(),step);
    GPU_CHECK_KERNEL
    proton_ring_recheck_batch_kernel<<<pair_grid,128>>>(impl_->descriptors.data(),step);
    GPU_CHECK_KERNEL
  }
  proton_ring_geometry_batch_kernel<<<pair_grid,128>>>(impl_->descriptors.data(),step);
  GPU_CHECK_KERNEL
  proton_ring_accumulate_batch_kernel<<<pair_grid,128>>>(impl_->descriptors.data(),step);
  GPU_CHECK_KERNEL
  for (auto* ring : impl_->rings) ring->impl_->sampled(step);
}

std::string ProtonRing::checkpoint(int)
{
  Impl& p = *impl_;
  if (!p.started || p.finished) fail("Invalid proton checkpoint state.");
  p.drain();
  p.write_hist();
  p.states.copy_to_host(p.host_states.data());
  const std::string name = p.path + ".state." + std::to_string(p.last_step);
  const std::string tmp = name + ".tmp";
#ifdef USE_NETCDF
  int checkpoint_id, pair_dim, state_dim, pair_var, state_var;
  nc_check(nc_create(tmp.c_str(), NC_NETCDF4 | NC_NOCLOBBER, &checkpoint_id));
  nc_check(nc_def_dim(checkpoint_id, "pair_bytes", p.pairs.size()*sizeof(p.pairs[0]), &pair_dim));
  nc_check(nc_def_dim(checkpoint_id, "state_bytes", p.host_states.size()*sizeof(p.host_states[0]), &state_dim));
  nc_check(nc_def_var(checkpoint_id, "pairs", NC_UBYTE, 1, &pair_dim, &pair_var));
  nc_check(nc_def_var(checkpoint_id, "states", NC_UBYTE, 1, &state_dim, &state_var));
  int filter_dim, filter_var;
  nc_check(nc_def_dim(checkpoint_id, "filter_bytes", sizeof(p.filters), &filter_dim));
  nc_check(nc_def_var(checkpoint_id, "filters", NC_UBYTE, 1, &filter_dim, &filter_var));
  if (p.block_rows > 2147483647) fail("Too many proton blocks.");
  const int block_meta[] = {p.block_samples,p.block_start,p.block_end,static_cast<int>(p.block_rows)};
  nc_check(nc_put_att_int(checkpoint_id, NC_GLOBAL, "block_state", NC_INT, 4, block_meta));
  nc_check(nc_put_att_double(checkpoint_id, NC_GLOBAL, "block_ps", NC_DOUBLE, 1, &p.block_ps));
  int block_dim, block_var;
  nc_check(nc_def_dim(checkpoint_id, "block_state_size", 2+2*PROTON_RING_JOINT_SIZE, &block_dim));
  nc_check(nc_def_var(checkpoint_id, "block_state_data", NC_UINT64, 1, &block_dim, &block_var));
  nc_check(nc_def_var_deflate(checkpoint_id, block_var, 1, 1, 2));
  const float contact_data[] = {p.contact.enter, p.contact.exit, p.contact.cos_angle, float(p.contact.enabled)};
  nc_check(nc_put_att_float(checkpoint_id, NC_GLOBAL, "contact", NC_FLOAT, 4, contact_data));
  int ohcl_var = -1;
  std::vector<unsigned long long> ohcl_values;
  if (!p.ohcl_pairs.empty()) {
    ohcl_values.resize(p.ohcl_pairs.size()*66*66);
    p.ohcl_hist.copy_to_host(ohcl_values.data());
    int ohcl_dim;
    nc_check(nc_def_dim(checkpoint_id, "ohcl_bytes", ohcl_values.size()*sizeof(ohcl_values[0]), &ohcl_dim));
    nc_check(nc_def_var(checkpoint_id, "ohcl", NC_UBYTE, 1, &ohcl_dim, &ohcl_var));
    nc_check(nc_def_var_deflate(checkpoint_id, ohcl_var, 1, 1, 2));
  }
  nc_check(nc_def_var_deflate(checkpoint_id, pair_var, 1, 1, 2));
  nc_check(nc_def_var_deflate(checkpoint_id, state_var, 1, 1, 2));
  nc_check(nc_enddef(checkpoint_id));
  nc_check(nc_put_var_uchar(checkpoint_id, pair_var, reinterpret_cast<const unsigned char*>(p.pairs.data())));
  nc_check(nc_put_var_uchar(checkpoint_id, state_var, reinterpret_cast<const unsigned char*>(p.host_states.data())));
  nc_check(nc_put_var_uchar(checkpoint_id, filter_var, reinterpret_cast<const unsigned char*>(p.filters)));
  std::vector<unsigned long long> block_values(2+2*PROTON_RING_JOINT_SIZE);
  p.block_steps.copy_to_host(block_values.data());
  p.block_centroid.copy_to_host(block_values.data()+2);
  p.block_bead.copy_to_host(block_values.data()+2+PROTON_RING_JOINT_SIZE);
  nc_check(nc_put_var_ulonglong(checkpoint_id, block_var, block_values.data()));
  if (ohcl_var >= 0) nc_check(nc_put_var_uchar(checkpoint_id, ohcl_var, reinterpret_cast<const unsigned char*>(ohcl_values.data())));
  p.clips.save(checkpoint_id);
  nc_check(nc_close(checkpoint_id));
  if (std::rename(tmp.c_str(), name.c_str()) != 0) fail("Cannot publish proton checkpoint.");
#else
  fail("Proton checkpoint requires NetCDF.");
#endif
  std::ostringstream result;
  result << "ring1 " << p.last_step << ' ' << p.rows << ' ' << p.pairs.size();
  return result.str();
}

void ProtonRing::finish()
{
  Impl& p = *impl_;
  if (!p.started || p.finished) return;
  p.drain();
  p.write_block();
  if (p.dynamics) {
    const int count = static_cast<int>(p.pairs.size());
    proton_ring_censor_kernel<<<(count+127)/128,128>>>(count, p.natoms, p.beads, p.last_step,
      p.gpu_pairs.data(), p.states.data(), p.atom_types.data(), p.ion_count ? p.ion_ids.data() : nullptr,
      p.ion_count, p.positions.data(), p.last_box,
      p.last_device_box, p.events.data(), p.event_count.data());
    GPU_CHECK_KERNEL
    p.sample_slot = 1;
    p.drain();
  }
  p.write_hist();
#ifdef USE_NETCDF
  p.clips.finish(p.last_step);
  p.clips.write(p.ncid);
  const int complete = 1;
  nc_check(nc_put_att_int(p.ncid, NC_GLOBAL, "complete", NC_INT, 1, &complete));
  nc_check(nc_close(p.ncid));
#endif
  p.finished = true;
}
