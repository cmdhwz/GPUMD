#include "pimd_batch_checkpoint.cuh"
#include "pimd_batch.cuh"
#include "model/atom.cuh"
#include "model/box.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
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

PimdBatchCheckpoint read_batch_checkpoint(std::ifstream& input, const std::string& filename)
{
  std::string line;
  if (!std::getline(input, line) || !std::getline(input, line))
    PRINT_INPUT_ERROR(("Cannot read PIMD checkpoint " + filename).c_str());
  std::istringstream header(line);
  std::string token;
  PimdBatchCheckpoint state;
  while (header >> token) {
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
    state.rng = decode(rng);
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
    break;
  }
  return state;
}

void write_batch_checkpoint(const std::string& directory, const std::string& backup_directory,
                            Atom& atom, const Box& box, double temperature,
                            const PimdBatchCheckpoint& state)
{
  const auto latest = directory + "/restart_beads.xyz";
  const auto temporary = latest + ".tmp";
  std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
  if (!out) PRINT_INPUT_ERROR(("Cannot write " + temporary).c_str());
  out << std::setprecision(17);
  const int n = atom.number_of_atoms, p = atom.number_of_beads;
  std::vector<double> position(3*n), velocity(3*n), force(3*n);
  for (int b = -1; b < p; ++b) {
    (b < 0 ? atom.position_per_atom : atom.position_beads[b]).copy_to_host(position.data());
    (b < 0 ? atom.velocity_per_atom : atom.velocity_beads[b]).copy_to_host(velocity.data());
    if (b >= 0) atom.force_beads[b].copy_to_host(force.data());
    out << n << "\npimd_restart=1 num_beads=" << p << " bead=" << b
        << " role=" << (b < 0 ? "centroid" : "bead") << " temperature=" << temperature;
    if (b < 0) {
      out << " batch_state=4," << state.stage << ',' << state.completed << ','
          << state.total_steps << ',' << state.time << ',' << encode(state.protocol) << ',' << encode(state.rng)
          << ',' << encode(state.outputs) << ',' << state.stream_id << ',' << encode(state.case_name);
    }
    out << " pbc=\"" << (box.pbc_x ? 'T' : 'F') << ' ' << (box.pbc_y ? 'T' : 'F') << ' '
        << (box.pbc_z ? 'T' : 'F') << "\" Lattice=\"";
    for (int j = 0; j < 9; ++j) out << (j == 0 ? "" : " ") << box.cpu_h[(j % 3) * 3 + j / 3];
    out << "\" Properties=species:S:1:pos:R:3:mass:R:1:vel:R:3";
    if (b >= 0) out << ":force:R:3";
    out << '\n';
    for (int i = 0; i < n; ++i) {
      out << atom.cpu_atom_symbol[i];
      for (int d = 0; d < 3; ++d) out << ' ' << position[d*n+i];
      out << ' ' << atom.cpu_mass[i];
      for (int d = 0; d < 3; ++d) out << ' ' << velocity[d*n+i] / TIME_UNIT_CONVERSION;
      if (b >= 0) for (int d = 0; d < 3; ++d) out << ' ' << force[d*n+i];
      out << '\n';
    }
  }
  out.close();
  if (!out) PRINT_INPUT_ERROR(("Incomplete PIMD checkpoint " + temporary).c_str());
  if (!backup_directory.empty()) {
    const std::string dir = directory + "/" + backup_directory;
    ensure_batch_directory(dir);
    std::ostringstream name;
    name << dir << "/restart_beads_step_" << std::setw(10) << std::setfill('0') << state.total_steps << ".xyz";
    std::ifstream from(temporary, std::ios::binary);
    std::ofstream to(name.str() + ".tmp", std::ios::binary | std::ios::trunc);
    if (!from || !to) PRINT_INPUT_ERROR("Cannot open PIMD restart backup.");
    to << from.rdbuf();
    to.close();
    if (from.bad() || !to) PRINT_INPUT_ERROR("Cannot write PIMD restart backup.");
    publish(name.str()+".tmp", name.str());
  }
  publish(temporary, latest);
}
