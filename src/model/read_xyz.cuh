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

#pragma once

class Box;
class Neighbor;
class Group;
class Atom;
class RunInput;
#include "utilities/gpu_vector.cuh"
#include <string>
#include <vector>
#include <ios>

struct BatchInput {
  std::string xyz_path;
  std::string output_dir;
  std::streamoff offset;
  int number_of_atoms;
};

std::vector<BatchInput> discover_batch_inputs(const std::string& path, bool restart = false);
std::string batch_binding_key(const BatchInput& frame, bool include_species = true);
std::string batch_restart_key(const RunInput&, const std::string&);
bool batch_small_box(const BatchInput& frame, double cutoff);
void initialize_batch_frame(const RunInput&, const BatchInput&, int&, int&, Box&, std::vector<Group>&, Atom&, bool verbose = true);

void initialize_position(
  const RunInput& run_input,
  int& has_velocity_in_xyz, int& number_of_types, Box& box, std::vector<Group>& group, Atom& atom);

void allocate_memory_gpu(std::vector<Group>& group, Atom& atom, GPU_Vector<double>& thermo, bool initialize_state = true);

std::string get_filename_potential(const RunInput& run_input);
std::string get_filename_potential();
std::vector<std::string> get_atom_symbols(std::string& filename_potential);

void initialize_batch_position(const RunInput&, const std::vector<std::string>&, const std::string&, int&, int&, Box&, std::vector<Group>&, Atom&, const Atom* = nullptr, const Box* = nullptr);
