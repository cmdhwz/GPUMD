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

/*-----------------------------------------------------------------------------------------------100
Dump a restart file
--------------------------------------------------------------------------------------------------*/

#include "dump_restart.cuh"
#include "compact_writer.cuh"
#include "model/box.cuh"
#include "model/group.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_vector.cuh"
#include "utilities/read_file.cuh"
#include <cerrno>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <sys/stat.h>
#ifdef _WIN32
#include <direct.h>
#endif
#include <vector>
#include <cstring>

namespace
{
bool is_valid_backup_directory_name(const char* directory)
{
  if (directory[0] == '\0' || strcmp(directory, ".") == 0 || strcmp(directory, "..") == 0) {
    return false;
  }
  for (const unsigned char* p = reinterpret_cast<const unsigned char*>(directory); *p != '\0'; ++p) {
    if (*p < 32 || *p == '/' || *p == '\\' || *p == ':') {
      return false;
    }
  }
  return true;
}

bool make_restart_backup_directory(const std::string& directory)
{
#ifdef _WIN32
  return _mkdir(directory.c_str()) == 0 || errno == EEXIST;
#else
  return mkdir(directory.c_str(), 0777) == 0 || errno == EEXIST;
#endif
}

void copy_restart_file(const std::string& source, const std::string& destination)
{
  std::ifstream input(source, std::ios::binary);
  std::ofstream output(destination, std::ios::binary | std::ios::trunc);
  if (!input || !output) {
    PRINT_INPUT_ERROR("Failed to copy the restart backup to restart.xyz.");
  }
  output << input.rdbuf();
  output.close();
  if (!output) {
    PRINT_INPUT_ERROR("Failed while copying the restart backup.");
  }
}
} // namespace

Dump_Restart::Dump_Restart(const std::vector<std::string>& tokens, bool verbose)
{
  parse(tokens, verbose);
  action_name = "dump_restart";
}

void Dump_Restart::set_output_directory(const std::string& directory)
{
  output_directory_ = directory;
  if (backup_) {
    if (backup_directory_.back() == '.' || backup_directory_.back() == ' ')
      PRINT_INPUT_ERROR("Invalid nvt_batch restart backup directory name.");
    backup_directory_ = directory + backup_directory_;
  }
}

void Dump_Restart::set_compact_writer(CompactWriter* writer)
{
  compact_writer_ = writer;
}

void Dump_Restart::parse(const std::vector<std::string>& tokens, bool verbose)
{
  const int num_param = tokens.size();
  if (num_param != 2 && num_param != 3) {
    PRINT_INPUT_ERROR("dump_restart should have 1 or 2 parameters.");
  }
  if (!is_valid_int(tokens[1], &dump_interval_)) {
    PRINT_INPUT_ERROR("restart dump interval should be an integer.");
  }
  if (dump_interval_ <= 0) {
    PRINT_INPUT_ERROR("restart dump interval should > 0.");
  }
  if (num_param == 3) {
    if (!is_valid_backup_directory_name(tokens[2].c_str())) {
      PRINT_INPUT_ERROR(
        "The optional backup directory name should be a single directory name without '/', '\\', or ':'.");
    }
    backup_ = true;
    backup_directory_ = tokens[2];
  }
  dump_ = true;
  if (verbose) printf("Dump restart every %d steps.\n", dump_interval_);
  if (verbose && backup_) {
    printf("    Save backup files in %s.\n", backup_directory_.c_str());
  }
}

void Dump_Restart::pre_run(
  const int number_of_steps,
  const double time_step,
  Integrate& integrate,
  std::vector<Group>& group,
  Atom& atom,
  Box& box,
  Force& force)
{
  if (dump_) {
    if (backup_) {
      if (!make_restart_backup_directory(backup_directory_)) {
        PRINT_INPUT_ERROR("Failed to create the restart backup directory.");
      }
      std::ofstream manifest(backup_directory_ + "/restart_manifest.txt", std::ios::trunc);
      manifest.close();
      if (!manifest) PRINT_INPUT_ERROR("Failed to initialize the restart backup manifest.");
    }
  }
}

void Dump_Restart::end_of_step(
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
  if (!dump_)
    return;
  if ((step + 1) % dump_interval_ != 0)
    return;

  std::string filename = output_directory_ + "restart.xyz";
  if (backup_) {
    std::ostringstream backup_filename;
    backup_filename << backup_directory_ << "/restart_step_" << std::setw(10) << std::setfill('0')
                    << (step + 1) << ".xyz";
    filename = backup_filename.str();
  }

  const int number_of_atoms = atom.number_of_atoms;

  atom.position_per_atom.copy_to_host(atom.cpu_position_per_atom.data());
  atom.velocity_per_atom.copy_to_host(atom.cpu_velocity_per_atom.data());

  if (compact_writer_ && !backup_) {
    std::string text;
    text.reserve(256 + static_cast<size_t>(number_of_atoms) * (192 + group.size() * 8));
    char line[512];
    const auto append_fmt = [&text, &line](const char* fmt, auto... args) {
      const int n = std::snprintf(line, sizeof(line), fmt, args...);
      if (n < 0 || static_cast<size_t>(n) >= sizeof(line))
        PRINT_INPUT_ERROR("Failed to format restart.xyz line.");
      text.append(line, static_cast<size_t>(n));
    };
    append_fmt("%d\n", number_of_atoms);
    append_fmt(
      "pbc=\"%c %c %c\" ",
      box.pbc_x ? 'T' : 'F',
      box.pbc_y ? 'T' : 'F',
      box.pbc_z ? 'T' : 'F');
    append_fmt(
      "Lattice=\"%.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g\" ",
      box.cpu_h[0],
      box.cpu_h[3],
      box.cpu_h[6],
      box.cpu_h[1],
      box.cpu_h[4],
      box.cpu_h[7],
      box.cpu_h[2],
      box.cpu_h[5],
      box.cpu_h[8]);
    if (group.size() == 0) {
      text += "Properties=species:S:1:pos:R:3:mass:R:1:vel:R:3\n";
    } else {
      append_fmt("Properties=species:S:1:pos:R:3:mass:R:1:vel:R:3:group:I:%d\n", int(group.size()));
    }
    const double natural_to_A_per_fs = 1.0 / TIME_UNIT_CONVERSION;
    for (int n = 0; n < number_of_atoms; n++) {
      append_fmt(
        "%s %.17g %.17g %.17g %.17g %.17g %.17g %.17g ",
        atom.cpu_atom_symbol[n].c_str(),
        atom.cpu_position_per_atom[n],
        atom.cpu_position_per_atom[n + number_of_atoms],
        atom.cpu_position_per_atom[n + 2 * number_of_atoms],
        atom.cpu_mass[n],
        atom.cpu_velocity_per_atom[n] * natural_to_A_per_fs,
        atom.cpu_velocity_per_atom[n + number_of_atoms] * natural_to_A_per_fs,
        atom.cpu_velocity_per_atom[n + 2 * number_of_atoms] * natural_to_A_per_fs);
      for (size_t m = 0; m < group.size(); ++m) {
        append_fmt("%d ", group[m].cpu_label[n]);
      }
      text.push_back('\n');
    }
    std::vector<char> bytes(text.begin(), text.end());
    compact_writer_->replace(filename, std::move(bytes), false);
    return;
  }

  FILE* fid = my_fopen(filename.c_str(), "w");

  fprintf(fid, "%d\n", number_of_atoms);

  fprintf(
    fid, "pbc=\"%c %c %c\" ", box.pbc_x ? 'T' : 'F', box.pbc_y ? 'T' : 'F', box.pbc_z ? 'T' : 'F');

  fprintf(
    fid,
    "Lattice=\"%.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g\" ",
    box.cpu_h[0],
    box.cpu_h[3],
    box.cpu_h[6],
    box.cpu_h[1],
    box.cpu_h[4],
    box.cpu_h[7],
    box.cpu_h[2],
    box.cpu_h[5],
    box.cpu_h[8]);

  if (group.size() == 0) {
    fprintf(fid, "Properties=species:S:1:pos:R:3:mass:R:1:vel:R:3\n");
  } else {
    fprintf(fid, "Properties=species:S:1:pos:R:3:mass:R:1:vel:R:3:group:I:%d\n", int(group.size()));
  }

  for (int n = 0; n < number_of_atoms; n++) {
    const double natural_to_A_per_fs = 1.0 / TIME_UNIT_CONVERSION;
    fprintf(
      fid,
      "%s %.17g %.17g %.17g %.17g %.17g %.17g %.17g ",
      atom.cpu_atom_symbol[n].c_str(),
      atom.cpu_position_per_atom[n],
      atom.cpu_position_per_atom[n + number_of_atoms],
      atom.cpu_position_per_atom[n + 2 * number_of_atoms],
      atom.cpu_mass[n],
      atom.cpu_velocity_per_atom[n] * natural_to_A_per_fs,
      atom.cpu_velocity_per_atom[n + number_of_atoms] * natural_to_A_per_fs,
      atom.cpu_velocity_per_atom[n + 2 * number_of_atoms] * natural_to_A_per_fs);

    for (int m = 0; m < group.size(); ++m) {
      fprintf(fid, "%d ", group[m].cpu_label[n]);
    }

    fprintf(fid, "\n");
  }

  const bool write_failed = ferror(fid) != 0;
  if (fclose(fid) != 0 || write_failed) {
    PRINT_INPUT_ERROR("Failed to write the restart file.");
  }

  if (backup_) {
    copy_restart_file(filename, output_directory_ + "restart.xyz");
    std::ofstream manifest(backup_directory_ + "/restart_manifest.txt", std::ios::app);
    manifest << filename.substr(backup_directory_.size() + 1) << '\n';
    manifest.close();
    if (!manifest) PRINT_INPUT_ERROR("Failed to update the restart backup manifest.");
  }
}

void Dump_Restart::post_run(
  Atom& atom,
  Box& box,
  Integrate& integrate,
  const int number_of_steps,
  const double time_step,
  const double temperature)
{
  if (dump_) {
    dump_ = false;
  }
}
