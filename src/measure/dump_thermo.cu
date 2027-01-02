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
Dump thermo data to a file at a given interval.
--------------------------------------------------------------------------------------------------*/

#include "dump_thermo.cuh"
#include "compact_writer.cuh"
#include "integrate/integrate.cuh"
#include "integrate/thermo.cuh"
#include "model/box.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/gpu_vector.cuh"
#include "utilities/read_file.cuh"
#include <cstring>

Dump_Thermo::Dump_Thermo(const std::vector<std::string>& tokens, bool verbose)
{
  parse(tokens, verbose);
  action_name = "dump_thermo";
}

void Dump_Thermo::parse(const std::vector<std::string>& tokens, bool verbose)
{
  const int num_param = tokens.size();
  if (num_param != 2) {
    PRINT_INPUT_ERROR("dump_thermo should have 1 parameter.");
  }
  if (!is_valid_int(tokens[1], &dump_interval_)) {
    PRINT_INPUT_ERROR("thermo dump interval should be an integer.");
  }
  if (dump_interval_ <= 0) {
    PRINT_INPUT_ERROR("thermo dump interval should > 0.");
  }
  if (verbose) printf("Dump thermo every %d steps.\n", dump_interval_);
}

static void write_thermo_values(
  FILE* fid,
  const double* thermo,
  const bool thermo_holds_kinetic_energy,
  const double temperature_target,
  const int number_of_atoms_for_temperature,
  const Box& box)
{
  double energy_kin, temperature;
  if (thermo_holds_kinetic_energy) {
    energy_kin = thermo[0];
    temperature = temperature_target;
  } else {
    energy_kin = 1.5 * number_of_atoms_for_temperature * K_B * thermo[0];
    temperature = thermo[0];
  }

  // stress components are in Voigt notation: xx, yy, zz, yz, xz, xy
  fprintf(
    fid,
    "%20.10e%20.10e%20.10e%20.10e%20.10e%20.10e%20.10e%20.10e%20.10e",
    temperature,
    energy_kin,
    thermo[1],
    thermo[2] * PRESSURE_UNIT_CONVERSION,
    thermo[3] * PRESSURE_UNIT_CONVERSION,
    thermo[4] * PRESSURE_UNIT_CONVERSION,
    thermo[7] * PRESSURE_UNIT_CONVERSION,
    thermo[6] * PRESSURE_UNIT_CONVERSION,
    thermo[5] * PRESSURE_UNIT_CONVERSION);

  fprintf(
    fid,
    "%20.10e%20.10e%20.10e%20.10e%20.10e%20.10e%20.10e%20.10e%20.10e\n",
    box.cpu_h[0],
    box.cpu_h[3],
    box.cpu_h[6],
    box.cpu_h[1],
    box.cpu_h[4],
    box.cpu_h[7],
    box.cpu_h[2],
    box.cpu_h[5],
    box.cpu_h[8]);
  fflush(fid);
}

void write_thermo_row(
  FILE* fid, GPU_Vector<double>& gpu_thermo, const bool thermo_holds_kinetic_energy,
  const double temperature_target, const int number_of_atoms_for_temperature, const Box& box)
{
  double thermo[8];
  gpu_thermo.copy_to_host(thermo, 8);
  write_thermo_values(fid, thermo, thermo_holds_kinetic_energy, temperature_target,
    number_of_atoms_for_temperature, box);
}

static std::vector<char> compact_thermo_values(const double* thermo, bool kinetic, double target, int n, const Box& box)
{
  const double temperature = kinetic ? target : thermo[0];
  const double energy = kinetic ? thermo[0] : 1.5 * n * K_B * thermo[0];
  char row[1024];
  const int length = std::snprintf(row, sizeof(row),
    "%20.10e%20.10e%20.10e%20.10e%20.10e%20.10e%20.10e%20.10e%20.10e"
    "%20.10e%20.10e%20.10e%20.10e%20.10e%20.10e%20.10e%20.10e%20.10e\n",
    temperature, energy, thermo[1], thermo[2] * PRESSURE_UNIT_CONVERSION,
    thermo[3] * PRESSURE_UNIT_CONVERSION, thermo[4] * PRESSURE_UNIT_CONVERSION,
    thermo[7] * PRESSURE_UNIT_CONVERSION, thermo[6] * PRESSURE_UNIT_CONVERSION,
    thermo[5] * PRESSURE_UNIT_CONVERSION, box.cpu_h[0], box.cpu_h[3], box.cpu_h[6],
    box.cpu_h[1], box.cpu_h[4], box.cpu_h[7], box.cpu_h[2], box.cpu_h[5], box.cpu_h[8]);
  if (length < 0 || static_cast<size_t>(length) >= sizeof(row)) PRINT_INPUT_ERROR("Failed to format thermo output.\n");
  return std::vector<char>(row, row + length);
}

void Dump_Thermo::write_batch_row(const double* thermo, int number_of_atoms, const Box& box)
{
  if (compact_writer_) compact_writer_->write(fid_, compact_thermo_values(thermo, false, 0.0, number_of_atoms, box));
  else write_thermo_values(fid_, thermo, false, 0.0, number_of_atoms, box);
}

void Dump_Thermo::pre_run(
  const int number_of_steps,
  const double time_step,
  Integrate& integrate,
  std::vector<Group>& group,
  Atom& atom,
  Box& box,
  Force& force)
{
  auto header = [&](FILE* file, int n) {
    fprintf(file, "# dump_thermo %d\n", dump_interval_);
    fprintf(file, "# format_version 1\n");
    fprintf(file, "# num_atoms %d\n", n);
    fprintf(file, "# dt_output %.10e fs\n", time_step * dump_interval_ * TIME_UNIT_CONVERSION);
    if (is_pimd(integrate.get_type())) {
      fprintf(
        file,
        "# columns T_target KE_quantum PE sxx syy szz syz sxz sxy ax ay az bx by bz cx cy cz\n");
    } else {
      fprintf(file, "# columns T KE PE sxx syy szz syz sxz sxy ax ay az bx by bz cx cy cz\n");
    }
  };
  if (box.batch_mode && !box.hnemd_batch && output_directory_.empty() && integrate.get_type() == EnsembleType::NVE) {
    lane_thermo_.resize(8 * box.batch_count);
    host_thermo_.resize(8 * box.batch_count);
    for (const auto& name : atom.batch_outputs) {
      FILE* file = my_fopen(("thermo" + name.substr(3)).c_str(), "w");
      header(file, atom.number_of_atoms / box.batch_count);
      lane_files_.push_back(file);
    }
  } else {
    if (compact_writer_) {
      fid_ = compact_writer_->open(output_directory_ + "thermo.out", true);
      char text[512];
      const int length = std::snprintf(text, sizeof(text),
        "# dump_thermo %d\n# format_version 1\n# num_atoms %d\n# dt_output %.10e fs\n%s",
        dump_interval_, atom.number_of_atoms, time_step * dump_interval_ * TIME_UNIT_CONVERSION,
        is_pimd(integrate.get_type()) ?
        "# columns T_target KE_quantum PE sxx syy szz syz sxz sxy ax ay az bx by bz cx cy cz\n" :
        "# columns T KE PE sxx syy szz syz sxz sxy ax ay az bx by bz cx cy cz\n");
      if (length < 0 || static_cast<size_t>(length) >= sizeof(text)) PRINT_INPUT_ERROR("Failed to format thermo header.\n");
      compact_writer_->write(fid_, std::vector<char>(text, text + length));
    } else {
      fid_ = my_fopen((output_directory_ + "thermo.out").c_str(), "a");
      header(fid_, atom.number_of_atoms);
    }
  }
}

void Dump_Thermo::end_of_step(
  const int number_of_steps,
  int step,
  const int fixed_group,
  const int move_group,
  const double global_time,
  const double temperature_target,
  Integrate& integrate,
  Box& box,
  std::vector<Group>& group,
  GPU_Vector<double>& gpu_thermo,
  Atom& atom,
  Force& force)
{
  if ((step + 1) % dump_interval_ != 0)
    return;

  if (!lane_files_.empty()) {
    const int n = atom.number_of_atoms / box.batch_count;
    Thermo calculator;
    calculator.compute(n, box.get_volume(), atom.mass, atom.potential_per_atom, atom.velocity_per_atom,
                       atom.virial_per_atom, lane_thermo_, &box);
    lane_thermo_.copy_to_host(host_thermo_.data(), 8 * box.batch_count);
    for (int b = 0; b < box.batch_count; ++b)
      write_thermo_values(lane_files_[b], host_thermo_.data() + 8 * b, false, 0.0, n, box);
    return;
  }
  if (compact_writer_) {
    double values[8];
    gpu_thermo.copy_to_host(values, 8);
    compact_writer_->write(fid_, compact_thermo_values(values, is_pimd(integrate.get_type()),
      integrate.get_target_temperature_of_step(), integrate.get_number_of_atoms_for_temperature(atom.number_of_atoms, group), box));
    return;
  }
  write_thermo_row(
    fid_,
    gpu_thermo,
    is_pimd(integrate.get_type()),
    integrate.get_target_temperature_of_step(),
    integrate.get_number_of_atoms_for_temperature(atom.number_of_atoms, group),
    box);
}

void Dump_Thermo::post_run(
  Atom& atom,
  Box& box,
  Integrate& integrate,
  const int number_of_steps,
  const double time_step,
  const double temperature)
{
  if (lane_files_.empty() && !compact_writer_) fclose(fid_);
  for (FILE* file : lane_files_) fclose(file);
}
