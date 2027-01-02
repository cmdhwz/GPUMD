#include "pimd_batch_checkpoint.cuh"
#include "pimd_batch.cuh"
#include "model/atom.cuh"
#include "model/box.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "model/read_pimd_restart.cuh"
#include <cstring>
#ifdef USE_NETCDF
#include <netcdf.h>
#endif
#include <algorithm>
#include <cmath>
#include <cctype>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <sstream>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace {
std::string encode(const std::string& value)
{
  constexpr char digits[] = "0123456789abcdef";
  std::string out;
  out.reserve(2 * value.size());
  for (unsigned char c : value) {
    out += digits[c >> 4];
    out += digits[c & 15];
  }
  return out;
}

std::string decode(const std::string& value)
{
  auto digit = [](char c) -> unsigned {
    if ('0' <= c && c <= '9') return c - '0';
    if ('a' <= c && c <= 'f') return c - 'a' + 10;
    PRINT_INPUT_ERROR("Invalid hexadecimal PIMD checkpoint.");
    return 0;
  };
  if (value.size() % 2) PRINT_INPUT_ERROR("Incomplete PIMD checkpoint.");
  std::string result(value.size() / 2, '\0');
  for (size_t i = 0; i < result.size(); ++i)
    result[i] = static_cast<char>((digit(value[2*i]) << 4) | digit(value[2*i+1]));
  return result;
}

void publish(const std::string& temporary, const std::string& destination)
{
#ifdef _WIN32
  if (!MoveFileExA(temporary.c_str(), destination.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
#else
  if (std::rename(temporary.c_str(), destination.c_str()) != 0)
#endif
    PRINT_INPUT_ERROR(("Cannot publish PIMD checkpoint: " + destination).c_str());
}
} // namespace

static PimdBatchCheckpoint parse_state(const std::string& line)
{
  std::istringstream header(line);
  std::string token;
  PimdBatchCheckpoint state;
  while (header >> token) {
    if (token.compare(0, 13, "single_state=") == 0) {
      token.erase(0, 13);
      std::replace(token.begin(), token.end(), ',', ' ');
      std::istringstream data(token);
      std::string rng;
      if (!(data >> state.version >> state.total_steps >> state.time >> rng) || state.version != 2 ||
          state.total_steps <= 0 || !std::isfinite(state.time) || state.time <= 0)
        PRINT_INPUT_ERROR("Invalid single PIMD checkpoint.");
      if (rng != "_") state.rng = decode(rng);
      break;
    }
    if (token.compare(0, 12, "batch_state=") != 0) continue;
    token.erase(0, 12);
    std::replace(token.begin(), token.end(), ',', ' ');
    std::istringstream data(token);
    int version;
    std::string protocol, rng, outputs;
    if (!(data >> version >> state.stage >> state.completed >> state.total_steps >> state.time
               >> protocol >> rng) || version < 1 || version > 4 || state.stage < 0 || state.completed <= 0 ||
        state.total_steps < state.completed || !std::isfinite(state.time) || state.time <= 0)
      PRINT_INPUT_ERROR("Invalid PIMD protocol or RNG checkpoint.");
    state.protocol = decode(protocol);
    if (rng != "_") state.rng = decode(rng);
    state.version = version;
    if (version >= 2) {
      if (!(data >> outputs)) PRINT_INPUT_ERROR("Missing PIMD checkpoint output state.");
      state.outputs = decode(outputs);
      std::string stream_id;
      if (data >> stream_id) {
        if (stream_id.empty() || !std::all_of(stream_id.begin(), stream_id.end(),
              [](unsigned char c) { return std::isdigit(c); }))
          PRINT_INPUT_ERROR("Invalid PIMD checkpoint stream identity.");
        std::istringstream id_input(stream_id);
        if (!(id_input >> state.stream_id) || !id_input.eof())
          PRINT_INPUT_ERROR("Invalid PIMD checkpoint stream identity.");
        state.has_stream_id = true;
      }
    }
    if (version >= 3) {
      std::string encoded_case;
      if (!state.has_stream_id || !(data >> encoded_case))
        PRINT_INPUT_ERROR("Missing trajectory identity in the PIMD checkpoint.");
      state.case_name = decode(encoded_case);
    }
    if (version >= 4) {
      std::string encoded_proton;
      if (!(data >> encoded_proton)) PRINT_INPUT_ERROR("Missing proton observer checkpoint.");
      state.proton_state = decode(encoded_proton);
    }
    break;
  }
  return state;
}

#ifdef USE_NETCDF
static void nc_check(int rc)
{
  if (rc != NC_NOERR) PRINT_INPUT_ERROR(("PIMD checkpoint: " + std::string(nc_strerror(rc))).c_str());
}

static std::string symbols(const Atom& atom)
{
  std::string result;
  for (int i = 0; i < atom.number_of_atoms; ++i) {
    result += atom.cpu_atom_symbol[i];
    result += '\0';
  }
  return result;
}

static void write_cdf(const std::string& path, Atom& atom, const Box& box,
                      double temperature, const std::string& header, const std::string& rng)
{
  int f;
  nc_check(nc_create(path.c_str(), NC_NETCDF4 | NC_CLOBBER, &f));
  const int version = 1, pbc[] = {box.pbc_x, box.pbc_y, box.pbc_z};
  nc_check(nc_put_att_int(f, NC_GLOBAL, "gpumd_pimd_restart", NC_INT, 1, &version));
  nc_check(nc_put_att_int(f, NC_GLOBAL, "pbc", NC_INT, 3, pbc));
  nc_check(nc_put_att_double(f, NC_GLOBAL, "cell", NC_DOUBLE, 9, box.cpu_h));
  nc_check(nc_put_att_double(f, NC_GLOBAL, "temperature", NC_DOUBLE, 1, &temperature));
  auto dimension = [&](const char* name, size_t n) {
    int id;
    nc_check(nc_def_dim(f, name, n, &id));
    return id;
  };
  const size_t n = atom.number_of_atoms;
  const int dims[] = {dimension("bead", atom.number_of_beads), dimension("xyz", 3), dimension("atom", n)};
  auto variable = [&](const char* name, nc_type type, int rank, const int* ids) {
    int id;
    nc_check(nc_def_var(f, name, type, rank, ids, &id));
    if (rank == 3) {
      // Keep a complete stripe of bead chunks in cache during bead-at-a-time I/O.
      const size_t stripe = std::min<size_t>(atom.number_of_beads, std::max<size_t>(1, (8u << 20)/(24*n)));
      const size_t chunks[] = {stripe, 3, std::min(n, 32768/stripe)};
      nc_check(nc_def_var_chunking(f, id, NC_CHUNKED, chunks));
      nc_check(nc_set_var_chunk_cache(f, id, 16u << 20, 1009, 1.0f));
    }
    nc_check(nc_def_var_deflate(f, id, type == NC_DOUBLE, 1, 9));
    nc_check(nc_def_var_fletcher32(f, id, 1));
    return id;
  };
  const auto species = symbols(atom);
  int species_dim = dimension("species_bytes", species.size());
  int state_dim = dimension("state_bytes", header.size() + 1 + rng.size());
  int h = variable("state", NC_UBYTE, 1, &state_dim), s = variable("species", NC_UBYTE, 1, &species_dim);
  int m = variable("mass", NC_DOUBLE, 1, dims+2);
  int x = variable("position", NC_DOUBLE, 3, dims), v = variable("velocity", NC_DOUBLE, 3, dims);
  nc_check(nc_enddef(f));
  size_t start_byte = 0, length = header.size()+1;
  nc_check(nc_put_vara(f, h, &start_byte, &length, header.c_str()));
  start_byte = length;
  length = rng.size();
  nc_check(nc_put_vara(f, h, &start_byte, &length, rng.data()));
  nc_check(nc_put_var(f, s, species.data()));
  nc_check(nc_put_var_double(f, m, atom.cpu_mass.data()));
  std::vector<double> data(3*n);
  const size_t count[] = {1, 3, n};
  for (int b = 0; b < atom.number_of_beads; ++b) {
    const size_t start[] = {size_t(b), 0, 0};
    atom.position_beads[b].copy_to_host(data.data());
    nc_check(nc_put_vara_double(f, x, start, count, data.data()));
    atom.velocity_beads[b].copy_to_host(data.data());
    nc_check(nc_put_vara_double(f, v, start, count, data.data()));
  }
  nc_check(nc_close(f));
}

static PimdBatchCheckpoint read_cdf(const std::string& path, int beads, Box* box, Atom* atom, double* temperature)
{
  int f;
  nc_check(nc_open(path.c_str(), NC_NOWRITE, &f));
  auto attribute = [&](const char* name, nc_type type, size_t count, void* dest) {
    nc_type actual;
    size_t length;
    nc_check(nc_inq_att(f, NC_GLOBAL, name, &actual, &length));
    if (actual != type || length != count) PRINT_INPUT_ERROR("Invalid PIMD checkpoint attribute.");
    nc_check(nc_get_att(f, NC_GLOBAL, name, dest));
  };
  int version;
  attribute("gpumd_pimd_restart", NC_INT, 1, &version);
  if (version != 1) PRINT_INPUT_ERROR("Unsupported PIMD CDF checkpoint version.");
  auto variable = [&](const char* name, nc_type type, std::vector<size_t> shape, size_t* bytes = nullptr) {
    int id, rank, dims[3];
    nc_type actual;
    nc_check(nc_inq_varid(f, name, &id));
    nc_check(nc_inq_var(f, id, nullptr, &actual, &rank, nullptr, nullptr));
    if (actual != type || rank != int(shape.size())) PRINT_INPUT_ERROR("Invalid PIMD CDF variable.");
    nc_check(nc_inq_vardimid(f, id, dims));
    for (int i = 0; i < rank; ++i) {
      size_t length;
      nc_check(nc_inq_dimlen(f, dims[i], &length));
      if (bytes) *bytes = length;
      if (!length || (bytes ? length > shape[i] : length != shape[i]))
        PRINT_INPUT_ERROR("Incompatible PIMD CDF dimensions. Check atom and bead counts.");
    }
    return id;
  };
  auto bytes = [&](const char* name, size_t limit) {
    size_t length = 0;
    int id = variable(name, NC_UBYTE, {limit}, &length);
    std::string data(length, '\0');
    nc_check(nc_get_var(f, id, &data[0]));
    return data;
  };
  auto packed = bytes("state", 1ULL << 32);
  const size_t split = packed.find('\0');
  if (split == packed.npos || split + 1 >= packed.size()) PRINT_INPUT_ERROR("Incomplete PIMD CDF state.");
  auto state = parse_state(packed.substr(0, split));
  if (!state.version || !state.rng.empty()) PRINT_INPUT_ERROR("Invalid PIMD CDF checkpoint state.");
  packed.erase(0, split + 1);
  state.rng.swap(packed);
  if (atom) {
    const size_t n = atom->number_of_atoms;
    const std::vector<size_t> shape{size_t(beads), 3, n};
    int x = variable("position", NC_DOUBLE, shape), v = variable("velocity", NC_DOUBLE, shape);
    int pbc[3];
    double t;
    attribute("pbc", NC_INT, 3, pbc);
    attribute("cell", NC_DOUBLE, 9, box->cpu_h);
    attribute("temperature", NC_DOUBLE, 1, &t);
    if (pbc[0] != box->pbc_x || pbc[1] != box->pbc_y || pbc[2] != box->pbc_z ||
        !(t > 0) || !std::isfinite(t) || !(box->get_volume() > 0) || !std::isfinite(box->get_volume()))
      PRINT_INPUT_ERROR("Invalid PIMD CDF box, periodicity or temperature.");
    box->get_inverse();
    box->set_is_orthogonal();
    if (temperature) *temperature = t;
    const auto species = symbols(*atom);
    if (bytes("species", species.size()) != species) PRINT_INPUT_ERROR("PIMD CDF atom order mismatch.");
    std::vector<double> data(3*n);
    nc_check(nc_get_var_double(f, variable("mass", NC_DOUBLE, {n}), data.data()));
    for (size_t i = 0; i < n; ++i)
      if (!std::isfinite(data[i]) || std::abs(data[i]-atom->cpu_mass[i]) > std::max(5e-4, 1e-6*atom->cpu_mass[i]))
        PRINT_INPUT_ERROR("PIMD CDF mass mismatch.");
    allocate_restart_beads(*atom, beads);
    const size_t count[] = {1, 3, n};
    for (int b = 0; b < beads; ++b) {
      const size_t start[] = {size_t(b), 0, 0};
      for (int id : {x, v}) {
        nc_check(nc_get_vara_double(f, id, start, count, data.data()));
        for (double a : data) if (!std::isfinite(a)) PRINT_INPUT_ERROR("Nonfinite PIMD CDF data.");
        (id == x ? atom->position_beads[b] : atom->velocity_beads[b]).copy_from_host(data.data());
      }
    }
    finish_restart_beads(*atom, beads);
  }
  nc_check(nc_close(f));
  return state;
}
#endif

PimdBatchCheckpoint read_batch_checkpoint(const std::string& filename, int beads, Box* box,
                                          Atom* atom, double* temperature)
{
  std::ifstream input(filename, std::ios::binary);
  char magic[8];
  if (!input.read(magic, sizeof(magic))) PRINT_INPUT_ERROR(("Cannot read PIMD checkpoint " + filename).c_str());
  if (!std::memcmp(magic, "\x89HDF\r\n\x1a\n", 8) || !std::memcmp(magic, "CDF", 3)) {
#ifdef USE_NETCDF
    return read_cdf(filename, beads, box, atom, temperature);
#else
    PRINT_INPUT_ERROR("CDF restart requires rebuilding with USE_NETCDF=1.");
#endif
  }
  input.seekg(0);
  std::string line;
  if (!std::getline(input, line) || !std::getline(input, line))
    PRINT_INPUT_ERROR(("Cannot read PIMD checkpoint " + filename).c_str());
  auto state = parse_state(line);
  if (state.version && state.rng.empty()) PRINT_INPUT_ERROR("Missing PIMD XYZ random state.");
  if (atom) {
    input.seekg(0);
    PIMD_Restart_Metadata metadata;
    read_pimd_restart(input, beads, *box, *atom, &metadata);
    if (temperature && metadata.has_temperature) *temperature = metadata.temperature;
  }
  return state;
}

static void write_xyz(const std::string& temporary, std::vector<char>& buffer, Atom& atom,
                      const Box& box, double temperature, const std::string& header)
{
  std::ofstream out;
  out.rdbuf()->pubsetbuf(buffer.data(), buffer.size());
  out.open(temporary, std::ios::binary | std::ios::trunc);
  if (!out) PRINT_INPUT_ERROR(("Cannot write " + temporary).c_str());
  out << std::setprecision(17);
  const int n = atom.number_of_atoms, p = atom.number_of_beads;
  std::vector<double> position(3*n), velocity(3*n);
  for (int b = -1; b < p; ++b) {
    (b < 0 ? atom.position_per_atom : atom.position_beads[b]).copy_to_host(position.data());
    (b < 0 ? atom.velocity_per_atom : atom.velocity_beads[b]).copy_to_host(velocity.data());
    out << n << "\npimd_restart=1 num_beads=" << p << " bead=" << b
        << " role=" << (b < 0 ? "centroid" : "bead") << " temperature=" << temperature;
    if (b < 0) out << ' ' << header;
    out << " pbc=\"" << (box.pbc_x ? 'T' : 'F') << ' ' << (box.pbc_y ? 'T' : 'F') << ' '
        << (box.pbc_z ? 'T' : 'F') << "\" Lattice=\"";
    for (int j = 0; j < 9; ++j) out << (j == 0 ? "" : " ") << box.cpu_h[(j % 3) * 3 + j / 3];
    out << "\" Properties=species:S:1:pos:R:3:mass:R:1:vel:R:3\n";
    for (int i = 0; i < n; ++i) {
      out << atom.cpu_atom_symbol[i];
      for (int d = 0; d < 3; ++d) out << ' ' << position[d*n+i];
      out << ' ' << atom.cpu_mass[i];
      for (int d = 0; d < 3; ++d) out << ' ' << velocity[d*n+i] / TIME_UNIT_CONVERSION;
      out << '\n';
    }
  }
  out.close();
  if (!out) PRINT_INPUT_ERROR(("Incomplete PIMD checkpoint " + temporary).c_str());
}

void write_batch_checkpoint(const std::string& directory, const std::string& backup_directory,
                            Atom& atom, const Box& box, double temperature,
                            const PimdBatchCheckpoint& state, bool cdf)
{
  const std::string ext = cdf ? ".cdf" : ".xyz";
  const auto latest = directory + "/restart_beads" + ext;
  const auto temporary = latest + ".tmp";
  std::vector<char> buffer(1024 * 1024);
  std::ostringstream header;
  header << std::setprecision(17);
  const auto rng = cdf ? "_" : encode(state.rng);
  if (state.has_stream_id) {
    header << "batch_state=" << (state.proton_state.empty() ? 3 : 4) << ',' << state.stage << ',' << state.completed
           << ',' << state.total_steps << ',' << state.time << ',' << encode(state.protocol) << ',' << rng
           << ',' << encode(state.outputs) << ',' << state.stream_id << ',' << encode(state.case_name);
    if (!state.proton_state.empty()) header << ',' << encode(state.proton_state);
  } else {
    header << "single_state=2," << state.total_steps << ',' << state.time << ',' << rng;
  }
  if (cdf) {
#ifdef USE_NETCDF
    write_cdf(temporary, atom, box, temperature, header.str(), state.rng);
#else
    PRINT_INPUT_ERROR("CDF restart requires rebuilding with USE_NETCDF=1.");
#endif
  } else {
    write_xyz(temporary, buffer, atom, box, temperature, header.str());
  }
  if (!backup_directory.empty()) {
    const std::string dir = directory + "/" + backup_directory;
    ensure_batch_directory(dir);
    std::ostringstream name;
    name << dir << "/restart_beads_step_" << std::setw(10) << std::setfill('0') << state.total_steps << ext;
    std::ifstream from;
    from.rdbuf()->pubsetbuf(buffer.data(), buffer.size());
    from.open(temporary, std::ios::binary);
    std::ofstream to(name.str() + ".tmp", std::ios::binary | std::ios::trunc);
    if (!from || !to) PRINT_INPUT_ERROR("Cannot open PIMD restart backup.");
    to << from.rdbuf();
    to.close();
    if (from.bad() || !to) PRINT_INPUT_ERROR("Cannot write PIMD restart backup.");
    publish(name.str()+".tmp", name.str());
  }
  publish(temporary, latest);
}
