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
The class defining the simulation model.
------------------------------------------------------------------------------*/

#include "atom.cuh"
#include "box.cuh"
#include "group.cuh"
#include "read_xyz.cuh"
#include "utilities/common.cuh"
#include "utilities/compact_nep.cuh"
#include "utilities/error.cuh"
#include "utilities/run_input.cuh"
#include "utilities/gpu_macro.cuh"
#include <algorithm>
#include <climits>
#include <cctype>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <iomanip>
#include <cerrno>
#include <sys/stat.h>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dirent.h>
#endif

const std::map<std::string, double> MASS_TABLE{
  {"H", 1.0080000000},
  {"He", 4.0026020000},
  {"Li", 6.9400000000},
  {"Be", 9.0121831000},
  {"B", 10.8100000000},
  {"C", 12.0110000000},
  {"N", 14.0070000000},
  {"O", 15.9990000000},
  {"F", 18.9984031630},
  {"Ne", 20.1797000000},
  {"Na", 22.9897692800},
  {"Mg", 24.3050000000},
  {"Al", 26.9815385000},
  {"Si", 28.0850000000},
  {"P", 30.9737619980},
  {"S", 32.0600000000},
  {"Cl", 35.4500000000},
  {"Ar", 39.9480000000},
  {"K", 39.0983000000},
  {"Ca", 40.0780000000},
  {"Sc", 44.9559080000},
  {"Ti", 47.8670000000},
  {"V", 50.9415000000},
  {"Cr", 51.9961000000},
  {"Mn", 54.9380440000},
  {"Fe", 55.8450000000},
  {"Co", 58.9331940000},
  {"Ni", 58.6934000000},
  {"Cu", 63.5460000000},
  {"Zn", 65.3800000000},
  {"Ga", 69.7230000000},
  {"Ge", 72.6300000000},
  {"As", 74.9215950000},
  {"Se", 78.9710000000},
  {"Br", 79.9040000000},
  {"Kr", 83.7980000000},
  {"Rb", 85.4678000000},
  {"Sr", 87.6200000000},
  {"Y", 88.9058400000},
  {"Zr", 91.2240000000},
  {"Nb", 92.9063700000},
  {"Mo", 95.9500000000},
  {"Tc", 98},
  {"Ru", 101.0700000000},
  {"Rh", 102.9055000000},
  {"Pd", 106.4200000000},
  {"Ag", 107.8682000000},
  {"Cd", 112.4140000000},
  {"In", 114.8180000000},
  {"Sn", 118.7100000000},
  {"Sb", 121.7600000000},
  {"Te", 127.6000000000},
  {"I", 126.9044700000},
  {"Xe", 131.2930000000},
  {"Cs", 132.9054519600},
  {"Ba", 137.3270000000},
  {"La", 138.9054700000},
  {"Ce", 140.1160000000},
  {"Pr", 140.9076600000},
  {"Nd", 144.2420000000},
  {"Pm", 145},
  {"Sm", 150.3600000000},
  {"Eu", 151.9640000000},
  {"Gd", 157.2500000000},
  {"Tb", 158.9253500000},
  {"Dy", 162.5000000000},
  {"Ho", 164.9303300000},
  {"Er", 167.2590000000},
  {"Tm", 168.9342200000},
  {"Yb", 173.0450000000},
  {"Lu", 174.9668000000},
  {"Hf", 178.4900000000},
  {"Ta", 180.9478800000},
  {"W", 183.8400000000},
  {"Re", 186.2070000000},
  {"Os", 190.2300000000},
  {"Ir", 192.2170000000},
  {"Pt", 195.0840000000},
  {"Au", 196.9665690000},
  {"Hg", 200.5920000000},
  {"Tl", 204.3800000000},
  {"Pb", 207.2000000000},
  {"Bi", 208.9804000000},
  {"Po", 210},
  {"At", 210},
  {"Rn", 222},
  {"Fr", 223},
  {"Ra", 226},
  {"Ac", 227},
  {"Th", 232.0377000000},
  {"Pa", 231.0358800000},
  {"U", 238.0289100000},
  {"Np", 237},
  {"Pu", 244},
  {"Am", 243},
  {"Cm", 247},
  {"Bk", 247},
  {"Cf", 251},
  {"Es", 252},
  {"Fm", 257},
  {"Md", 258},
  {"No", 259},
  {"Lr", 262}};

static void read_xyz_line_1(std::ifstream& input, int& N, bool verbose)
{
  std::vector<std::string> tokens = get_tokens(input);
  if (tokens.size() != 1) {
    PRINT_INPUT_ERROR("The first line for the xyz file should have one value.");
  }
  N = get_int_from_token(tokens[0], __FILE__, __LINE__);
  if (N < 1) {
    PRINT_INPUT_ERROR("Number of atoms should >= 1.");
  } else if (verbose) {
    printf("Number of atoms is %d.\n", N);
  }
}

static void read_xyz_line_2(
  std::ifstream& input,
  Box& box,
  int& has_velocity_in_xyz,
  bool& has_mass,
  bool& has_charge,
  int& num_columns,
  int* property_offset,
  std::vector<Group>& group, bool verbose)
{
  std::vector<std::string> tokens = get_tokens_without_unwanted_spaces(input);
  for (auto& token : tokens) {
    std::transform(
      token.begin(), token.end(), token.begin(), [](unsigned char c) { return std::tolower(c); });
  }

  box.pbc_x = box.pbc_y = box.pbc_z = 1; // default is periodic
  for (int n = 0; n < tokens.size(); ++n) {
    const std::string tmp_string = "pbc=";
    if (tokens[n].substr(0, tmp_string.length()) == tmp_string) {
      if (tokens[n].back() == 't') {
        box.pbc_x = 1;
      } else if (tokens[n].back() == 'f') {
        box.pbc_x = 0;
      } else {
        PRINT_INPUT_ERROR("periodic boundary in x direction should be T or F.");
      }
      if (tokens[n + 1] == "t") {
        box.pbc_y = 1;
      } else if (tokens[n + 1] == "f") {
        box.pbc_y = 0;
      } else {
        PRINT_INPUT_ERROR("periodic boundary in y direction should be T or F.");
      }
      if (tokens[n + 2].front() == 't') {
        box.pbc_z = 1;
      } else if (tokens[n + 2].front() == 'f') {
        box.pbc_z = 0;
      } else {
        PRINT_INPUT_ERROR("periodic boundary in z direction should be T or F.");
      }
    }
  }
  if (verbose) {
    printf("Use %s boundary conditions along x.\n", (box.pbc_x == 1) ? "periodic" : "free");
    printf("Use %s boundary conditions along y.\n", (box.pbc_y == 1) ? "periodic" : "free");
    printf("Use %s boundary conditions along z.\n", (box.pbc_z == 1) ? "periodic" : "free");
  }

  // box matrix
  bool has_lattice_in_exyz = false;
  for (int n = 0; n < tokens.size(); ++n) {
    const std::string lattice_string = "lattice=";
    if (tokens[n].substr(0, lattice_string.length()) == lattice_string) {
      has_lattice_in_exyz = true;
      const int transpose_index[9] = {0, 3, 6, 1, 4, 7, 2, 5, 8};
      for (int m = 0; m < 9; ++m) {
        box.cpu_h[transpose_index[m]] = get_double_from_token(
          tokens[n + m].substr(
            (m == 0) ? (lattice_string.length() + 1) : 0,
            (m == 8) ? (tokens[n + m].length() - 1) : tokens[n + m].length()),
          __FILE__,
          __LINE__);
      }
    }
  }
  if (!has_lattice_in_exyz) {
    PRINT_INPUT_ERROR("'lattice' is missing in the second line of the model file.");
  }
  box.get_inverse();
  if (verbose) {
    printf("Box matrix h = [a, b, c] is\n");
    for (int d1 = 0; d1 < 3; ++d1) {
      for (int d2 = 0; d2 < 3; ++d2) {
        printf("%20.10e", box.cpu_h[d1 * 3 + d2]);
      }
      printf("\n");
    }

    printf("Inverse box matrix g = inv(h) is\n");
    for (int d1 = 0; d1 < 3; ++d1) {
      for (int d2 = 0; d2 < 3; ++d2) {
        printf("%20.10e", box.cpu_h[9 + d1 * 3 + d2]);
      }
      printf("\n");
    }
  }

  // properties
  const int num_properties = 6;
  std::string property_name[num_properties] = {"species", "pos", "mass", "charge", "vel", "group"};
  int property_position[num_properties] = {
    -1, -1, -1, -1, -1, -1}; // species,pos,mass,charge,vel,group
  for (int n = 0; n < tokens.size(); ++n) {
    const std::string properties_string = "properties=";
    if (tokens[n].substr(0, properties_string.length()) == properties_string) {
      std::string line = tokens[n].substr(properties_string.length(), tokens[n].length());
      for (auto& letter : line) {
        if (letter == ':') {
          letter = ' ';
        }
      }
      std::vector<std::string> sub_tokens = get_tokens(line);
      for (int k = 0; k < sub_tokens.size() / 3; ++k) {
        for (int prop = 0; prop < num_properties; ++prop) {
          if (sub_tokens[k * 3] == property_name[prop]) {
            property_position[prop] = k;
          }
        }
      }

      if (property_position[4] < 0) {
        has_velocity_in_xyz = 0;
        if (verbose) printf("Do not specify initial velocities here.\n");
      } else {
        has_velocity_in_xyz = 1;
        if (verbose) printf("Specify initial velocities here.\n");
      }

      if (property_position[5] < 0) {
        group.resize(0);
        if (verbose) printf("Have no grouping method.\n");
      } else {
        int num_of_grouping_methods =
          get_int_from_token(sub_tokens[property_position[5] * 3 + 2], __FILE__, __LINE__);
        group.resize(num_of_grouping_methods);
        if (verbose) printf("Have %d grouping method(s).\n", num_of_grouping_methods);
      }

      for (int k = 0; k < sub_tokens.size() / 3; ++k) {
        const int tmp_length = get_int_from_token(sub_tokens[k * 3 + 2], __FILE__, __LINE__);
        for (int prop = 0; prop < num_properties; ++prop) {
          if (k < property_position[prop]) {
            property_offset[prop] += tmp_length;
          }
        }
        num_columns += tmp_length;
      }
    }
  }

  if (property_position[0] < 0) {
    PRINT_INPUT_ERROR("'species' or 'properties' is missing in the model file.");
  }
  if (property_position[1] < 0) {
    PRINT_INPUT_ERROR("'pos' or 'properties' is missing in the model file.");
  }
  if (property_position[2] < 0) {
    has_mass = false;
  } else {
    has_mass = true;
  }
  if (property_position[3] < 0) {
    has_charge = false;
  } else {
    has_charge = true;
  }
}

void read_xyz_in_line_3(
  std::ifstream& input,
  const int N,
  const int has_velocity_in_xyz,
  const bool has_mass,
  const bool has_charge,
  const int num_columns,
  const int* property_offset,
  int& number_of_types,
  std::vector<std::string>& atom_symbols,
  std::vector<std::string>& cpu_atom_symbol,
  std::vector<int>& cpu_type,
  std::vector<double>& cpu_mass,
  std::vector<float>& cpu_charge,
  std::vector<double>& cpu_position_per_atom,
  std::vector<double>& cpu_velocity_per_atom,
  std::vector<Group>& group)
{
  cpu_atom_symbol.resize(N);
  cpu_type.resize(N);
  cpu_mass.resize(N);
  cpu_charge.resize(N, 0.0);
  cpu_position_per_atom.resize(N * 3);
  cpu_velocity_per_atom.resize(N * 3);
  number_of_types = atom_symbols.size();

  for (int m = 0; m < group.size(); ++m) {
    group[m].cpu_label.resize(N);
    group[m].number = 0;
  }

  for (int n = 0; n < N; n++) {
    std::vector<std::string> tokens = get_tokens(input);
    if (tokens.size() != num_columns) {
      PRINT_INPUT_ERROR("number of columns does not match properties.\n");
    }

    cpu_atom_symbol[n] = tokens[property_offset[0]];

    bool is_allowed_element = false;
    for (int t = 0; t < number_of_types; ++t) {
      if (cpu_atom_symbol[n] == atom_symbols[t]) {
        cpu_type[n] = t;
        is_allowed_element = true;
      }
    }
    if (!is_allowed_element) {
      PRINT_INPUT_ERROR("There is atom in model.xyz that is not allowed in the used potential.\n");
    }

    for (int d = 0; d < 3; ++d) {
      cpu_position_per_atom[n + N * d] =
        get_double_from_token(tokens[property_offset[1] + d], __FILE__, __LINE__);
    }

    if (has_mass) {
      cpu_mass[n] = get_double_from_token(tokens[property_offset[2]], __FILE__, __LINE__);
      if (cpu_mass[n] <= 0) {
        PRINT_INPUT_ERROR("Atom mass should > 0.");
      }
    } else {
      cpu_mass[n] = MASS_TABLE.at(cpu_atom_symbol[n]);
    }

    if (has_charge) {
      cpu_charge[n] = get_double_from_token(tokens[property_offset[3]], __FILE__, __LINE__);
    }

    if (has_velocity_in_xyz) {
      const double A_per_fs_to_natural = TIME_UNIT_CONVERSION;
      for (int d = 0; d < 3; ++d) {
        cpu_velocity_per_atom[n + N * d] =
          get_double_from_token(tokens[property_offset[4] + d], __FILE__, __LINE__) *
          A_per_fs_to_natural;
      }
    }

    for (int m = 0; m < group.size(); ++m) {
      group[m].cpu_label[n] =
        get_int_from_token(tokens[property_offset[5] + m], __FILE__, __LINE__);
      if (group[m].cpu_label[n] < 0 || group[m].cpu_label[n] >= N) {
        PRINT_INPUT_ERROR("Group label should >= 0 and < N.");
      }
      if ((group[m].cpu_label[n] + 1) > group[m].number) {
        group[m].number = group[m].cpu_label[n] + 1;
      }
    }
  }
}

void find_type_size(
  const int N,
  const int number_of_types,
  const std::vector<int>& cpu_type,
  std::vector<int>& cpu_type_size,
  bool verbose = true)
{
  cpu_type_size.resize(number_of_types);

  if (verbose) {
    if (number_of_types == 1) {
      printf("There is only one atom type.\n");
    } else {
      printf("There are %d atom types.\n", number_of_types);
    }
  }

  for (int m = 0; m < number_of_types; m++) {
    cpu_type_size[m] = 0;
  }
  for (int n = 0; n < N; n++) {
    cpu_type_size[cpu_type[n]]++;
  }
  for (int m = 0; m < number_of_types; m++) {
    if (verbose) printf("    %d atoms of type %d.\n", cpu_type_size[m], m);
  }
}

std::string get_filename_potential(const RunInput& run_input)
{
  std::string filename_potential;
  for (const auto& line : run_input.lines()) {
    if (line.tokens.size() >= 2 && line.tokens[0] == "potential") {
      filename_potential = line.tokens[1];
    }
  }
  if (filename_potential.size() == 0) {
    PRINT_INPUT_ERROR("There is no 'potential' keyword in run.in.");
  } else {
    return filename_potential;
  }
}

std::string get_filename_potential()
{
  RunInput run_input("run.in");
  return get_filename_potential(run_input);
}

std::vector<std::string> get_atom_symbols(std::string& filename_potential)
{
  std::ifstream input_potential(filename_potential);
  if (!input_potential.is_open()) {
    std::cout << "Error: cannot open " + filename_potential << std::endl;
    exit(1);
  }

  std::vector<std::string> tokens = get_tokens(input_potential);
  if (tokens.size() < 3) {
    std::cout << "The first line of the potential file should have at least 3 items." << std::endl;
    exit(1);
  }

  int number_of_types = get_int_from_token(tokens[1], __FILE__, __LINE__);
  if (tokens.size() != 2 + number_of_types) {
    std::cout << "The first line of the potential file should have " << number_of_types
              << " atom symbols." << std::endl;
    exit(1);
  }

  std::vector<std::string> atom_symbols(number_of_types);
  for (int n = 0; n < number_of_types; ++n) {
    atom_symbols[n] = tokens[2 + n];
  }

  input_potential.close();
  return atom_symbols;
}

static void read_one_xyz(const std::string& filename, std::vector<std::string>& atom_symbols,
  int& has_velocity, int& number_of_types, Box& box, std::vector<Group>& group, Atom& atom,
  std::streamoff offset = 0, bool verbose = true)
{
  std::ifstream input(filename, std::ios::binary);
  if (!input.is_open()) {
    fprintf(stderr, "Cannot open xyz file: %s\n", filename.c_str());
    PRINT_INPUT_ERROR("Failed to open xyz file.");
  }
  input.seekg(offset);
  if (!input) PRINT_INPUT_ERROR("Cannot seek to xyz frame.");
  read_xyz_line_1(input, atom.number_of_atoms, verbose);
  int offsets[6] = {0, 0, 0, 0, 0, 0};
  int columns = 0;
  bool has_mass = true, has_charge = true;
  read_xyz_line_2(input, box, has_velocity, has_mass, has_charge, columns, offsets, group, verbose);
  read_xyz_in_line_3(input, atom.number_of_atoms, has_velocity, has_mass, has_charge, columns,
    offsets, number_of_types, atom_symbols, atom.cpu_atom_symbol,
    atom.cpu_type, atom.cpu_mass, atom.cpu_charge, atom.cpu_position_per_atom,
    atom.cpu_velocity_per_atom, group);
  if (input.bad()) PRINT_INPUT_ERROR("Error reading xyz file.");
}

static bool batch_is_directory(const struct stat& info)
{
#ifdef _WIN32
  return (info.st_mode & _S_IFMT) == _S_IFDIR;
#else
  return S_ISDIR(info.st_mode);
#endif
}

static bool batch_is_regular_file(const struct stat& info)
{
#ifdef _WIN32
  return (info.st_mode & _S_IFMT) == _S_IFREG;
#else
  return S_ISREG(info.st_mode);
#endif
}

static int batch_atom_count(const std::string& line)
{
  std::istringstream count_line(line);
  int atoms = 0;
  std::string extra;
  if (!(count_line >> atoms) || atoms < 1 || (count_line >> extra))
    PRINT_INPUT_ERROR("Invalid atom count in batch xyz.");
  return atoms;
}

std::vector<BatchInput> discover_batch_inputs(const std::string& path, bool restart)
{
  struct stat info;
  if (stat(path.c_str(), &info) != 0)
    PRINT_INPUT_ERROR(("Cannot inspect batch input: " + path).c_str());
  std::vector<BatchInput> inputs;
  if (batch_is_directory(info)) {
    std::vector<std::string> names;
#ifdef _WIN32
    WIN32_FIND_DATAA entry;
    HANDLE search = FindFirstFileA((path + "/*").c_str(), &entry);
    if (search == INVALID_HANDLE_VALUE)
      PRINT_INPUT_ERROR(("Cannot read batch directory: " + path).c_str());
    do {
      std::string name = entry.cFileName;
      if (name != "." && name != ".." && (entry.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY))
        names.push_back(name);
    } while (FindNextFileA(search, &entry));
    DWORD error = GetLastError();
    FindClose(search);
    if (error != ERROR_NO_MORE_FILES) PRINT_INPUT_ERROR("Cannot enumerate batch directory.");
#else
    DIR* dir = opendir(path.c_str());
    if (!dir) PRINT_INPUT_ERROR(("Cannot read batch directory: " + path).c_str());
    for (;;) {
      errno = 0;
      dirent* entry = readdir(dir);
      if (!entry) {
        int error = errno;
        closedir(dir);
        if (error) PRINT_INPUT_ERROR("Cannot enumerate batch directory.");
        break;
      }
      std::string name = entry->d_name;
      if (name == "." || name == "..") continue;
      std::string child = path + "/" + name;
      if (stat(child.c_str(), &info) != 0)
        PRINT_INPUT_ERROR(("Cannot inspect batch entry: " + child).c_str());
      if (batch_is_directory(info)) names.push_back(name);
    }
#endif
    std::sort(names.begin(), names.end());
    for (const auto& name : names) {
      const std::string directory = path + "/" + name;
      const std::string xyz = directory + (restart ? "/restart.xyz" : "/model.xyz");
      if (stat(xyz.c_str(), &info) != 0) {
        if (errno != ENOENT && errno != ENOTDIR)
          PRINT_INPUT_ERROR(("Cannot inspect batch input: " + xyz).c_str());
        if (restart) {
          const std::string model = directory + "/model.xyz";
          if (stat(model.c_str(), &info) == 0)
            PRINT_INPUT_ERROR(("Missing batch restart: " + xyz).c_str());
          if (errno != ENOENT && errno != ENOTDIR)
            PRINT_INPUT_ERROR(("Cannot inspect batch input: " + model).c_str());
        }
        continue;
      }
      if (!batch_is_regular_file(info))
        PRINT_INPUT_ERROR(("Batch model is not a regular file: " + xyz).c_str());
      std::ifstream input(xyz, std::ios::binary);
      if (!input) PRINT_INPUT_ERROR(("Cannot open batch model: " + xyz).c_str());
      std::string line;
      if (!std::getline(input, line)) PRINT_INPUT_ERROR(("Cannot read batch model: " + xyz).c_str());
      inputs.push_back({xyz, directory, 0, batch_atom_count(line)});
    }
  } else {
    if (restart) PRINT_INPUT_ERROR("Batch restart source must be a directory.");
    if (!batch_is_regular_file(info))
      PRINT_INPUT_ERROR(("Batch input is not a regular file: " + path).c_str());
    std::ifstream input(path, std::ios::binary);
    if (!input) PRINT_INPUT_ERROR(("Cannot open batch xyz: " + path).c_str());
    std::string line;
    for (;;) {
      std::streamoff offset = input.tellg();
      if (!std::getline(input, line)) {
        if (input.bad()) PRINT_INPUT_ERROR("Error reading batch xyz.");
        break;
      }
      if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
      int atoms = batch_atom_count(line);
      if (!std::getline(input, line)) PRINT_INPUT_ERROR("Incomplete batch xyz header.");
      for (int i = 0; i < atoms; ++i)
        if (!std::getline(input, line)) PRINT_INPUT_ERROR("Incomplete batch xyz frame.");
      if (inputs.size() >= static_cast<size_t>(INT_MAX)) PRINT_INPUT_ERROR("Too many batch xyz frames.");
      std::ostringstream directory;
      directory << path << ".frames/frame_" << std::setfill('0') << std::setw(6) << inputs.size() + 1;
      inputs.push_back({path, directory.str(), offset, atoms});
    }
  }
  if (inputs.empty()) PRINT_INPUT_ERROR("No batch structures found.");
  return inputs;
}

bool batch_small_box(const BatchInput& frame, double cutoff)
{
  std::ifstream input(frame.xyz_path, std::ios::binary);
  if (!input || !input.seekg(frame.offset)) PRINT_INPUT_ERROR("Cannot read batch xyz header.");
  std::string line;
  if (!std::getline(input, line)) PRINT_INPUT_ERROR("Cannot read batch xyz header.");
  Box box;
  int velocity = 0, columns = 0, offsets[6] = {};
  bool mass = false, charge = false;
  std::vector<Group> groups;
  read_xyz_line_2(input, box, velocity, mass, charge, columns, offsets, groups, false);
  const double volume = box.get_volume();
  const double limit = 2.5 * (cutoff + 1.0);
  return (box.pbc_x && volume / box.get_area(0) <= limit) ||
         (box.pbc_y && volume / box.get_area(1) <= limit) ||
         (box.pbc_z && volume / box.get_area(2) <= limit);
}

// Only used to schedule multiple WPE waves. The live boxes and types are rechecked by Run.
std::string batch_binding_key(const BatchInput& frame, bool include_species)
{
  std::ifstream input(frame.xyz_path, std::ios::binary);
  input.seekg(frame.offset);
  if (!input) PRINT_INPUT_ERROR("Cannot read WPE batch frame.");
  int n, velocity = 0, columns = 0, offsets[6] = {};
  bool mass, charge;
  Box box{};
  std::vector<Group> groups;
  read_xyz_line_1(input, n, false);
  read_xyz_line_2(input, box, velocity, mass, charge, columns, offsets, groups, false);
  std::ostringstream key;
  key << n << " " << box.pbc_x << box.pbc_y << box.pbc_z << std::setprecision(17);
  for (int i = 0; i < 9; ++i) key << " " << box.cpu_h[i];
  if (include_species) for (int i = 0; i < n; ++i) {
    const auto tokens = get_tokens(input);
    if (tokens.size() != columns || offsets[0] < 0 || offsets[0] >= columns)
      PRINT_INPUT_ERROR("Invalid atom row in WPE batch input.");
    key << " " << tokens[offsets[0]];
  }
  return key.str();
}

std::string batch_restart_key(const RunInput& input, const std::string& path)
{
  std::string potential = get_filename_potential(input);
  auto symbols = get_atom_symbols(potential);
  Atom atom;
  Box box{};
  std::vector<Group> groups;
  int velocity = 0, types = 0;
  read_one_xyz(path, symbols, velocity, types, box, groups, atom, 0, false);
  if (!velocity) PRINT_INPUT_ERROR("Every batch restart must contain velocities.");
  std::ostringstream key;
  key << std::setprecision(17) << atom.number_of_atoms << " " << box.pbc_x << box.pbc_y << box.pbc_z;
  for (int i = 0; i < 9; ++i) key << " " << box.cpu_h[i];
  for (size_t i = 0; i < atom.cpu_atom_symbol.size(); ++i)
    key << " " << atom.cpu_atom_symbol[i] << " " << atom.cpu_mass[i] << " " << atom.cpu_charge[i];
  key << " " << groups.size();
  for (const auto& group : groups) for (int label : group.cpu_label) key << " " << label;
  return key.str();
}
void initialize_batch_frame(
  const RunInput& run_input, const BatchInput& input, int& has_velocity, int& number_of_types,
  Box& box, std::vector<Group>& group, Atom& atom, bool verbose)
{
  std::string potential = get_filename_potential(run_input);
  std::vector<std::string> symbols = get_atom_symbols(potential);
  read_one_xyz(input.xyz_path, symbols, has_velocity, number_of_types, box, group, atom, input.offset, verbose);
  for (int m = 0; m < group.size(); ++m) {
    group[m].find_size(atom.number_of_atoms, m);
    group[m].find_contents(atom.number_of_atoms);
  }
  find_type_size(atom.number_of_atoms, number_of_types, atom.cpu_type, atom.cpu_type_size, verbose);
}

void initialize_position(
  const RunInput& run_input,
  int& has_velocity_in_xyz, int& number_of_types, Box& box, std::vector<Group>& group, Atom& atom)
{
  auto filename_potential = get_filename_potential(run_input);
  std::vector<std::string> atom_symbols = get_atom_symbols(filename_potential);
  read_one_xyz("model.xyz", atom_symbols, has_velocity_in_xyz, number_of_types, box, group, atom);
  prepare_compact_nep_files(atom.cpu_atom_symbol, run_input);
  const std::vector<std::string>& compact_species = get_compact_nep_species();
  if (compact_species.size() > 0 && compact_species.size() < atom_symbols.size()) {
    atom_symbols = compact_species;
    number_of_types = atom_symbols.size();
    for (int n = 0; n < atom.number_of_atoms; ++n) {
      atom.cpu_type[n] = get_compact_nep_type(atom.cpu_atom_symbol[n]);
    }
  }

  for (int m = 0; m < group.size(); ++m) {
    group[m].find_size(atom.number_of_atoms, m);
    group[m].find_contents(atom.number_of_atoms);
  }

  find_type_size(atom.number_of_atoms, number_of_types, atom.cpu_type, atom.cpu_type_size);
}

void allocate_memory_gpu(std::vector<Group>& group, Atom& atom, GPU_Vector<double>& thermo, bool initialize_state)
{
  const int N = atom.number_of_atoms;
  atom.type.resize(N);
  atom.type.copy_from_host(atom.cpu_type.data());
  for (int m = 0; m < group.size(); ++m) {
    group[m].label.resize(N);
    group[m].size.resize(group[m].number);
    group[m].size_sum.resize(group[m].number);
    group[m].contents.resize(N);
    group[m].label.copy_from_host(group[m].cpu_label.data());
    group[m].size.copy_from_host(group[m].cpu_size.data());
    group[m].size_sum.copy_from_host(group[m].cpu_size_sum.data());
    group[m].contents.copy_from_host(group[m].cpu_contents.data());
  }
  atom.mass.resize(N);
  atom.mass.copy_from_host(atom.cpu_mass.data());
  atom.charge.resize(N);
  atom.charge.copy_from_host(atom.cpu_charge.data());
  atom.position_per_atom.resize(N * 3);
  if (initialize_state) atom.position_per_atom.copy_from_host(atom.cpu_position_per_atom.data());
  atom.velocity_per_atom.resize(N * 3);
  if (initialize_state) atom.velocity_per_atom.copy_from_host(atom.cpu_velocity_per_atom.data());
  atom.force_per_atom.resize(N * 3, 0);
  atom.virial_per_atom.resize(N * 9);
  atom.potential_per_atom.resize(N);
  thermo.resize(12);
}

void initialize_batch_position(
  const RunInput& run_input, const std::vector<std::string>& filenames, const std::string& reference_file,
  int& has_velocity, int& number_of_types, Box& box, std::vector<Group>& group, Atom& atom,
  const Atom* snapshot, const Box* snapshot_box)
{
  std::string potential = get_filename_potential(run_input);
  std::vector<std::string> symbols = get_atom_symbols(potential);
  Atom reference_storage;
  const Atom& reference = snapshot ? *snapshot : reference_storage;
  Box reference_box{};
  std::vector<Group> reference_group;
  int reference_velocity = 0, reference_types = 0;
  if (snapshot) {
    reference_box = *snapshot_box;
    reference_velocity = 1;
    reference_types = symbols.size();
  } else {
    const bool first_batch = filenames.front() == reference_file;
    if (first_batch) printf("Reading batch restart %s.\n", reference_file.c_str());
    read_one_xyz(reference_file, symbols, reference_velocity, reference_types, reference_box,
      reference_group, reference_storage, 0, first_batch);
  }
  if (!reference_velocity) PRINT_INPUT_ERROR("Every batch restart must contain velocities.");
  const int N = reference.number_of_atoms;
  if (N < 2 || filenames.size() > static_cast<size_t>(INT_MAX / 9 / N))
    PRINT_INPUT_ERROR("Invalid total number of batch atoms.");
  const int total = N * filenames.size();
  atom.number_of_atoms = total;
  atom.cpu_atom_symbol.resize(total); atom.cpu_type.resize(total); atom.cpu_mass.resize(total);
  atom.cpu_charge.resize(total); atom.cpu_position_per_atom.resize(3 * total);
  atom.cpu_velocity_per_atom.resize(3 * total);
  for (size_t b = 0; b < filenames.size(); ++b) {
    Atom frame_storage;
    Box frame_box{};
    std::vector<Group> frame_group;
    int frame_velocity = 0, frame_types = 0;
    const Atom* frame = &reference;
    if (filenames[b] != reference_file) {
      read_one_xyz(filenames[b], symbols, frame_velocity, frame_types, frame_box, frame_group, frame_storage, 0, false);
      frame = &frame_storage;
      bool same_groups = frame_group.size() == reference_group.size();
      for (size_t g = 0; same_groups && g < frame_group.size(); ++g)
        same_groups = frame_group[g].cpu_label == reference_group[g].cpu_label;
      if (!frame_velocity || frame->cpu_atom_symbol != reference.cpu_atom_symbol ||
          frame->cpu_mass != reference.cpu_mass || frame->cpu_charge != reference.cpu_charge ||
          frame_box.pbc_x != reference_box.pbc_x || frame_box.pbc_y != reference_box.pbc_y ||
          frame_box.pbc_z != reference_box.pbc_z ||
          !std::equal(frame_box.cpu_h, frame_box.cpu_h + 9, reference_box.cpu_h) || !same_groups) {
        fprintf(stderr, "Inconsistent batch restart: %s\n", filenames[b].c_str());
        PRINT_INPUT_ERROR("Batch restarts must have identical species, masses, charges, groups, cell and PBC, and contain velocities.");
      }
    }
    const size_t offset = b * N;
    std::copy(frame->cpu_atom_symbol.begin(), frame->cpu_atom_symbol.end(), atom.cpu_atom_symbol.begin() + offset);
    std::copy(frame->cpu_type.begin(), frame->cpu_type.end(), atom.cpu_type.begin() + offset);
    std::copy(frame->cpu_mass.begin(), frame->cpu_mass.end(), atom.cpu_mass.begin() + offset);
    std::copy(frame->cpu_charge.begin(), frame->cpu_charge.end(), atom.cpu_charge.begin() + offset);
    if (snapshot) continue; // hnemd_batch current clones the state directly on device.
    for (int d = 0; d < 3; ++d) {
      std::copy_n(frame->cpu_position_per_atom.begin() + d * N, N, atom.cpu_position_per_atom.begin() + d * total + offset);
      std::copy_n(frame->cpu_velocity_per_atom.begin() + d * N, N, atom.cpu_velocity_per_atom.begin() + d * total + offset);
    }
  }
  box = reference_box;
  has_velocity = 1;
  number_of_types = reference_types;
  group.clear();
  prepare_compact_nep_files(atom.cpu_atom_symbol, run_input);
  const auto& compact_species = get_compact_nep_species();
  if (!compact_species.empty() && compact_species.size() < symbols.size()) {
    number_of_types = compact_species.size();
    for (int i = 0; i < total; ++i) atom.cpu_type[i] = get_compact_nep_type(atom.cpu_atom_symbol[i]);
  }
  find_type_size(total, number_of_types, atom.cpu_type, atom.cpu_type_size);
}
