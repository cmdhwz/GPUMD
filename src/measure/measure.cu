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
The driver class dealing with measurement.
------------------------------------------------------------------------------*/

#include "measure.cuh"
#include "active.cuh"
#include "add_efield.cuh"
#include "add_force.cuh"
#include "add_random_force.cuh"
#include "add_spring.cuh"
#include "adf.cuh"
#include "angular_rdf.cuh"
#include "compute.cuh"
#include "compute_chunk.cuh"
#include "compute_dpdt.cuh"
#include "compute_es.cuh"
#include "deform.cuh"
#include "dos.cuh"
#include "dump_beads.cuh"
#include "proton_ring_action.cuh"
#include "dump_cg.cuh"
#include "dump_dipole.cuh"
#include "dump_netcdf.cuh"
#include "dump_observer.cuh"
#include "dump_polarizability.cuh"
#include "dump_restart.cuh"
#include "dump_shock_nemd.cuh"
#include "dump_thermo.cuh"
#include "dump_xyz.cuh"
#include "electron_stop.cuh"
#include "enhanced_sampling.cuh"
#include "extrapolation.cuh"
#include "hac.cuh"
#include "qhc.cuh"
#include "hnemdec_kappa.cuh"
#include "hnemd_kappa.cuh"
#include "interface_dos.cuh"
#include "slab_dynamics.cuh"
#include "interface_geometry.cuh"
#include "interface_atoms.cuh"
#include "interface_shc.cuh"
#include "compact_writer.cuh"
#include "iron_conductivity.cuh"
#include "lsqt.cuh"
#include "modal_analysis.cuh"
#include "msd.cuh"
#include "orientorder.cuh"
#include "plumed.cuh"
#include "rdf.cuh"
#include "sdc.cuh"
#include "shc.cuh"
#include "viscosity.cuh"
#include "force/force.cuh"
#include "integrate/integrate.cuh"
#include "mc/mc.cuh"
#include "model/atom.cuh"
#include "model/box.cuh"
#include "model/group.cuh"
#include "utilities/error.cuh"
#include "utilities/read_file.cuh"
#include <iostream>
#include <cstdlib>
#include <set>
#include <sys/stat.h>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <algorithm>
#include <cctype>
#endif
#include <string>
#include <utility>
#include <vector>

Batch_Output::Batch_Output(
  const std::vector<std::vector<std::string>>& commands, const std::string& directory,
  const Atom& batch_atom, int atom_offset, int atoms_in_trajectory,
  std::vector<Group>& frame_group, CompactWriter* compact_writer)
  : group_(frame_group), atom_offset_(atom_offset), batch_size_(batch_atom.number_of_atoms)
{
  const int n = atoms_in_trajectory;
  const int offset = atom_offset_;
  if (n <= 0 || offset < 0 || offset + n > batch_size_)
    PRINT_INPUT_ERROR("Invalid nvt_batch output layout.");
  atom_.number_of_atoms = n;
  atom_.cpu_atom_symbol.assign(batch_atom.cpu_atom_symbol.begin() + offset, batch_atom.cpu_atom_symbol.begin() + offset + n);
  atom_.cpu_mass.assign(batch_atom.cpu_mass.begin() + offset, batch_atom.cpu_mass.begin() + offset + n);
  atom_.cpu_type.assign(batch_atom.cpu_type.begin() + offset, batch_atom.cpu_type.begin() + offset + n);
  int required_fields = 0;
  bool mass_requested = false;
  const std::string prefix = directory + "/";
  for (const auto& command : commands) {
    if (command.size() < 2) PRINT_INPUT_ERROR("Invalid nvt_batch output command.");
    int interval = 0;
    if (!is_valid_int(command[1], &interval) || interval <= 0)
      PRINT_INPUT_ERROR("Invalid nvt_batch output interval.");
    std::unique_ptr<Action> action;
    int fields = 0;
    if (command[0] == "dump_thermo") {
      auto* dump = new Dump_Thermo(command, atom_offset_ == 0);
      fields = thermodynamics;
      dump->set_output_directory(prefix);
      dump->set_compact_writer(compact_writer);
      action.reset(dump);
    } else if (command[0] == "dump_restart") {
      auto* dump = new Dump_Restart(command, atom_offset_ == 0);
      fields = positions;
      dump->set_output_directory(prefix);
      dump->set_compact_writer(compact_writer);
      action.reset(dump);
    } else if (command[0] == "dump_xyz") {
      for (size_t i = 3; i < command.size(); ++i)
        if (command[i] == "charge" || command[i] == "bec" || command[i] == "unwrapped_position")
          PRINT_INPUT_ERROR("nvt_batch dump_xyz does not support charge, bec, or unwrapped_position.");
      auto tokens = command;
      tokens[2] = prefix + tokens[2];
      auto* dump = new Dump_XYZ(tokens, group_, atom_, false);
      fields = positions | thermodynamics; // The extended XYZ header includes stress and energy.
      if (dump->writes_force()) fields |= forces;
      if (dump->writes_atomic_energy_or_virial()) fields |= atomic_energy_or_virial;
      action.reset(dump);
    } else if (command[0] == "dump_netcdf") {
#ifdef USE_NETCDF
      fields = positions;
      for (size_t i = 3; i < command.size(); ++i) {
        if (command[i] == "charge" || command[i] == "bec" || command[i] == "unwrapped_position")
          PRINT_INPUT_ERROR("nvt_batch dump_netcdf does not support charge, bec, or unwrapped_position.");
        if (command[i] == "force") fields |= forces;
        if (command[i] == "potential" || command[i] == "virial")
          fields |= thermodynamics | atomic_energy_or_virial;
        if (command[i] == "mass") mass_requested = true;
      }
      auto tokens = command;
      tokens[2] = prefix + tokens[2];
      action.reset(new DUMP_NETCDF(tokens, group_, atom_, false));
#else
      PRINT_INPUT_ERROR("dump_netcdf is available only when USE_NETCDF flag is set.");
#endif
    } else {
      PRINT_INPUT_ERROR("Unsupported nvt_batch output command.");
    }
    actions_.push_back({interval, fields, std::move(action)});
    required_fields |= fields;
  }
  if (required_fields) atom_.velocity_per_atom.resize(3 * n);
  if (required_fields & positions) {
    atom_.position_per_atom.resize(3 * n);
    atom_.cpu_position_per_atom.resize(3 * n);
    atom_.cpu_velocity_per_atom.resize(3 * n);
  }
  if (required_fields & forces) atom_.force_per_atom.resize(3 * n);
  if ((required_fields & thermodynamics) || mass_requested) {
    atom_.mass.resize(n);
    atom_.mass.copy_from_host(atom_.cpu_mass.data());
  }
  if (required_fields & thermodynamics) {
    atom_.potential_per_atom.resize(n);
    atom_.virial_per_atom.resize(9 * n);
    thermo_.resize(8);
  }
}

void Batch_Output::pre_run(int steps, double dt, Integrate& integrate, Box& box, Force& force)
{
  for (auto& entry : actions_) entry.action->pre_run(steps, dt, integrate, group_, atom_, box, force);
}

int Batch_Output::fields_at_step(int step) const
{
  int fields = 0;
  for (const auto& entry : actions_)
    if ((step + 1) % entry.interval == 0) fields |= entry.fields;
  return fields;
}

void Batch_Output::write_batch_thermo(std::vector<std::unique_ptr<Batch_Output>>& outputs,
  int step, Box& batch_box, const std::vector<Box>& boxes, const Atom& atom, Integrate& integrate)
{
  Batch_Output& workspace = *outputs.front();
  const int count = static_cast<int>(outputs.size());
  if (workspace.batch_thermo_.size() != 8 * count) {
    workspace.batch_thermo_.resize(8 * count);
    workspace.batch_thermo_host_.resize(8 * count);
    std::vector<int> offsets(count + 1);
    for (int b = 0; b < count; ++b) offsets[b] = outputs[b]->atom_offset_;
    offsets[count] = atom.number_of_atoms;
    workspace.batch_thermo_offsets_.resize(count + 1);
    workspace.batch_thermo_offsets_.copy_from_host(offsets.data());
    workspace.batch_thermo_boxes_.resize(count);
    workspace.batch_thermo_boxes_.copy_from_host(boxes.data());
  }
  Box thermo_box = batch_box;
  thermo_box.batch_lane_offsets_device = workspace.batch_thermo_offsets_.data();
  thermo_box.batch_boxes_device = workspace.batch_thermo_boxes_.data();
  workspace.batch_thermo_calculator_.compute(atom.number_of_atoms, 0.0, atom.mass,
    atom.potential_per_atom, atom.velocity_per_atom, atom.virial_per_atom,
    workspace.batch_thermo_, &thermo_box);
  workspace.batch_thermo_.copy_to_host(workspace.batch_thermo_host_.data(), 8 * count);
  for (int b = 0; b < count; ++b) {
    Batch_Output& output = *outputs[b];
    const int n = output.atom_.number_of_atoms;
    const int mobile = integrate.get_number_of_atoms_for_temperature(n, output.group_);
    if (mobile <= 0) PRINT_INPUT_ERROR("Batch thermo requires mobile atoms.\n");
    double* row = workspace.batch_thermo_host_.data() + 8 * b;
    if (mobile != n) row[0] *= static_cast<double>(n) / mobile;
    for (auto& entry : output.actions_)
      if ((step + 1) % entry.interval == 0 && entry.action->action_name == "dump_thermo")
        static_cast<Dump_Thermo*>(entry.action.get())->write_batch_row(
          row, mobile, boxes[b]);
  }
}

void Batch_Output::end_of_step(int steps, int step, double global_time, Integrate& integrate,
  Box& box, Atom& batch_atom, Force& force, int fields, const double* npt_thermo)
{
  const int n = atom_.number_of_atoms;
  const int offset = atom_offset_;
  const size_t row_bytes = sizeof(double) * n;
  auto copy_lane = [&](const GPU_Vector<double>& source, GPU_Vector<double>& target, int components) {
    CHECK(gpuMemcpy2D(target.data(), row_bytes, source.data() + offset,
      sizeof(double) * batch_size_, row_bytes, components, gpuMemcpyDeviceToDevice));
  };
  if (fields & positions) copy_lane(batch_atom.position_per_atom, atom_.position_per_atom, 3);
  if (!npt_thermo || (fields & positions))
    copy_lane(batch_atom.velocity_per_atom, atom_.velocity_per_atom, 3);
  if (fields & forces) copy_lane(batch_atom.force_per_atom, atom_.force_per_atom, 3);
  if (fields & thermodynamics) {
    if (!npt_thermo || (fields & positions))
      copy_lane(batch_atom.virial_per_atom, atom_.virial_per_atom, 9);
    if (!npt_thermo || (fields & atomic_energy_or_virial))
      copy_lane(batch_atom.potential_per_atom, atom_.potential_per_atom, 1);
    if (npt_thermo) thermo_.copy_from_device(npt_thermo, 8);
    else integrate.find_thermo(box.get_volume(), group_, atom_.mass, atom_.potential_per_atom,
      atom_.velocity_per_atom, atom_.virial_per_atom, thermo_);
  }
  for (auto& entry : actions_)
    if ((step + 1) % entry.interval == 0)
      entry.action->end_of_step(steps, step, -1, -1, global_time,
        integrate.get_target_temperature_of_step(), integrate, box, group_, thermo_, atom_, force);
}

void Batch_Output::post_run(int steps, double dt, Integrate& integrate, Box& box)
{
  for (auto& entry : actions_)
    entry.action->post_run(atom_, box, integrate, steps, dt, integrate.get_target_temperature_of_step());
}

int Measure::hac_sample_interval() const
{
  for (const auto& action : actions_) {
    if (action->action_name == "compute_hac") {
      return static_cast<const HAC*>(action.get())->sample_interval;
    }
  }
  return 0;
}

// Resolve the existing parent directory so relative paths and symlink aliases collide.
static std::string interface_output_key(const std::string& path)
{
#ifdef _WIN32
  const size_t slash = path.find_last_of("/\\");
#else
  const size_t slash = path.find_last_of('/');
#endif
  const std::string parent = slash == std::string::npos ? "." : path.substr(0, slash + 1);
  const std::string name = slash == std::string::npos ? path : path.substr(slash + 1);
  if (name.empty() || name == "." || name == "..") PRINT_INPUT_ERROR("Invalid interface output path.\n");
#ifdef _WIN32
  HANDLE directory = CreateFileA(parent.c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
    nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
  if (directory == INVALID_HANDLE_VALUE) PRINT_INPUT_ERROR("Interface output parent directory must exist.\n");
  BY_HANDLE_FILE_INFORMATION directory_info;
  if (!GetFileInformationByHandle(directory, &directory_info) || !(directory_info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) {
    CloseHandle(directory);
    PRINT_INPUT_ERROR("Interface output parent must be a directory.\n");
  }
  const DWORD size = GetFinalPathNameByHandleA(directory, nullptr, 0, FILE_NAME_NORMALIZED);
  std::vector<char> resolved(size + 1);
  const DWORD length = size ? GetFinalPathNameByHandleA(directory, resolved.data(), size + 1, FILE_NAME_NORMALIZED) : 0;
  CloseHandle(directory);
  if (!length || length > size) PRINT_INPUT_ERROR("Cannot resolve interface output parent directory.\n");
  std::string key = std::string(resolved.data()) + "\\" + name;
  std::transform(key.begin(), key.end(), key.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
#else
  char* resolved = realpath(parent.c_str(), nullptr);
  if (!resolved) PRINT_INPUT_ERROR("Interface output parent directory must exist.\n");
  struct stat parent_info;
  if (stat(resolved, &parent_info) != 0 || !S_ISDIR(parent_info.st_mode)) {
    std::free(resolved);
    PRINT_INPUT_ERROR("Interface output parent must be a directory.\n");
  }
  const std::string key = std::string(resolved) + "/" + name;
  std::free(resolved);
#endif
  return key;
}

bool Measure::parse_action(
  const std::vector<std::string>& tokens,
  const int number_of_types,
  Integrate& integrate,
  std::vector<Group>& group,
  Atom& atom,
  Box& box,
  Force& force,
  const std::string& first_potential_filename)
{
  if (tokens[0] == "compute_proton_ring") {
    actions_.emplace_back(new ProtonRingAction(tokens));
  } else if (tokens[0] == "dump_thermo") {
    std::unique_ptr<Action> action;
    action.reset(new Dump_Thermo(tokens));
    if (box.batch_mode && !box.hnemd_batch)
      nve_thermo_interval = get_int_from_token(tokens[1], __FILE__, __LINE__);
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "dump_position") {
    PRINT_INPUT_ERROR(
      "dump_position has been removed. "
      "Use dump_xyz <interval> <filename> instead.");
  } else if (tokens[0] == "dump_netcdf") {
#ifdef USE_NETCDF
    std::unique_ptr<Action> action;
    action.reset(new DUMP_NETCDF(
      tokens, group, atom, is_nep_charge_potential(first_potential_filename)));
    actions_.emplace_back(std::move(action));
#else
    PRINT_INPUT_ERROR("dump_netcdf is available only when USE_NETCDF flag is set.\n");
#endif
  } else if (tokens[0] == "plumed") {
#ifdef USE_PLUMED
    std::unique_ptr<Action> action;
    action.reset(new PLUMED(tokens));
    actions_.emplace_back(std::move(action));
#else
    PRINT_INPUT_ERROR("plumed is available only when USE_PLUMED flag is set.\n");
#endif
  } else if (tokens[0] == "enhanced_sampling") {
    std::unique_ptr<Action> action;
    action.reset(new EnhancedSamplingAction(tokens));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "dump_restart") {
    std::unique_ptr<Action> action;
    action.reset(new Dump_Restart(tokens));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "dump_velocity") {
    PRINT_INPUT_ERROR(
      "dump_velocity has been removed. "
      "Use dump_xyz <interval> <filename> velocity instead.");
  } else if (tokens[0] == "dump_force") {
    PRINT_INPUT_ERROR(
      "dump_force has been removed. "
      "Use dump_xyz <interval> <filename> force instead.");
  } else if (tokens[0] == "dump_exyz") {
    PRINT_INPUT_ERROR(
      "dump_exyz has been removed. "
      "Use dump_xyz <interval> <filename> velocity force potential instead.");
  } else if (tokens[0] == "dump_xyz") {
    std::unique_ptr<Action> action;
    action.reset(new Dump_XYZ(
      tokens, group, atom, is_nep_charge_potential(first_potential_filename)));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "dump_cg") {
    std::unique_ptr<Action> action;
    action.reset(new Dump_CG(tokens, group));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "dump_beads") {
    std::unique_ptr<Action> action;
    action.reset(new Dump_Beads(tokens));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "dump_observer") {
    std::unique_ptr<Action> action;
    action.reset(new Dump_Observer(tokens));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "dump_shock_nemd") {
    std::unique_ptr<Action> action;
    action.reset(new Dump_Shock_NEMD(tokens));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "dump_dipole") {
    std::unique_ptr<Action> action;
    action.reset(new Dump_Dipole(tokens));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "dump_polarizability") {
    std::unique_ptr<Action> action;
    action.reset(new Dump_Polarizability(tokens));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "active") {
    std::unique_ptr<Action> action;
    action.reset(new Active(tokens));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "compute_extrapolation") {
    std::unique_ptr<Action> action;
    action.reset(new Extrapolation(tokens));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "compute_dos") {
    std::unique_ptr<Action> action;
    action.reset(new DOS(tokens, group));
    actions_.emplace_back(std::move(action));
  } else if (slab_command(tokens[0])) {
    actions_.push_back(slab_action(tokens));
  } else if (tokens[0] == "interface_geometry") {
    if (interface_geometry_ || tokens.size() != 3) {
      PRINT_INPUT_ERROR("interface_geometry may be declared once as: interface_geometry <config_file> <output_prefix>.\n");
    }
    interface_geometry_ = std::make_shared<InterfaceGeometry>(tokens[1], tokens[2]);
  } else if (tokens[0] == "compute_interface_profile") {
    if (!interface_geometry_) {
      PRINT_INPUT_ERROR("compute_interface_profile requires an earlier interface_geometry command.\n");
    }
    std::unique_ptr<Action> action;
    auto profile = tokens;
    if (tokens.size() == 7 && tokens[5] == "stress" && (tokens[6] == "1" || tokens[6] == "0")) {
      profile.resize(5);
      if (tokens[6] == "1") actions_.push_back(stress_action(profile, interface_geometry_));
    }
    action.reset(new ComputeChunk(profile, interface_geometry_));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "compute_interface_dos") {
    if (!interface_geometry_) {
      PRINT_INPUT_ERROR("compute_interface_dos requires an earlier interface_geometry command.\n");
    }
    std::unique_ptr<Action> action;
    action.reset(new ComputeInterfaceDOS(tokens, interface_geometry_, number_of_types));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "compute_interface_shc") {
    if (!interface_geometry_) {
      PRINT_INPUT_ERROR("compute_interface_shc requires an earlier interface_geometry command.\n");
    }
    std::unique_ptr<Action> action;
    action.reset(new ComputeInterfaceSHC(tokens, interface_geometry_));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "dump_interface_atoms") {
    if (!interface_geometry_) {
      PRINT_INPUT_ERROR("dump_interface_atoms requires an earlier interface_geometry command.\n");
    }
    std::unique_ptr<Action> action;
    action.reset(new DumpInterfaceAtoms(tokens, interface_geometry_, atom));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "compute_sdc") {
    std::unique_ptr<Action> action;
    action.reset(new SDC(tokens, group));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "compute_msd") {
    std::unique_ptr<Action> action;
    action.reset(new MSD(tokens, group, atom));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "compute_ic") {
    std::unique_ptr<Action> action;
    action.reset(new IC(tokens, atom));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "compute_rdf") {
    std::unique_ptr<Action> action;
    action.reset(new RDF(tokens, box, atom.cpu_type_size));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "compute_adf") {
    std::unique_ptr<Action> action;
    action.reset(new ADF(tokens, box, number_of_types));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "compute_orientorder") {
    std::unique_ptr<Action> action;
    action.reset(new OrientOrder(tokens));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "compute_angular_rdf") {
    std::unique_ptr<Action> action;
    action.reset(new AngularRDF(tokens, box, number_of_types));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "compute_dpdt") {
    std::unique_ptr<Action> action;
    action.reset(new Compute_dpdt(
      tokens, is_nep_charge_potential(first_potential_filename)));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "compute_es") {
    std::unique_ptr<Action> action;
    action.reset(new Compute_es(tokens));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "compute_hac") {
    std::unique_ptr<Action> action;
    action.reset(new HAC(tokens));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "compute_qhc") {
    std::unique_ptr<Action> action;
    auto* qhc = new QHC(tokens);
#ifdef GPUMD_WPE_ENABLED
    qhc->set_replay_context(true, 1);
#else
    qhc->set_replay_context(false, 1);
#endif
    action.reset(qhc);
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "compute_viscosity") {
    std::unique_ptr<Action> action;
    action.reset(new Viscosity(tokens));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "compute_hnemd") {
    std::unique_ptr<Action> action;
    action.reset(new HNEMD(tokens));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "compute_hnemdec") {
    std::unique_ptr<Action> action;
    action.reset(new HNEMDEC(tokens));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "compute_shc") {
    std::unique_ptr<Action> action;
    action.reset(new SHC(tokens, group));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "compute_gkma") {
    std::unique_ptr<Action> action;
    action.reset(new MODAL_ANALYSIS(tokens, number_of_types, 0));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "compute_hnema") {
    std::unique_ptr<Action> action;
    action.reset(new MODAL_ANALYSIS(tokens, number_of_types, 1));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "deform") {
    Deform* deform = new Deform(tokens);
    integrate.set_deform(
      deform->get_deform_x(),
      deform->get_deform_y(),
      deform->get_deform_z(),
      deform->get_deform_xy(),
      deform->get_deform_xz(),
      deform->get_deform_yz());
    std::unique_ptr<Action> action;
    action.reset(deform);
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "compute_chunk") {
    std::unique_ptr<Action> action;
    action.reset(new ComputeChunk(tokens, box));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "compute") {
    std::unique_ptr<Action> action;
    action.reset(new Compute(tokens, group));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "electron_stop") {
    std::unique_ptr<Action> action;
    action.reset(new Electron_Stop(tokens, atom.number_of_atoms, number_of_types));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "add_random_force") {
    std::unique_ptr<Action> action;
    action.reset(new Add_Random_Force(tokens, atom.number_of_atoms));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "add_force") {
    std::unique_ptr<Action> action;
    action.reset(new Add_Force(tokens, group));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "add_spring") {
    std::unique_ptr<Action> action;
    action.reset(new Add_Spring(tokens, group, atom));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "add_efield") {
    std::unique_ptr<Action> action;
    action.reset(new Add_Efield(
      tokens, group, is_nep_charge_potential(first_potential_filename)));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "mc") {
    std::unique_ptr<Action> action;
    action.reset(new MC(tokens, group, atom, first_potential_filename));
    actions_.emplace_back(std::move(action));
  } else if (tokens[0] == "compute_lsqt") {
    std::unique_ptr<Action> action;
    action.reset(new LSQT(tokens));
    actions_.emplace_back(std::move(action));
  } else {
    return false;
  }
  return true;
}

void Measure::pre_run(
  const int number_of_steps,
  const double time_step,
  Integrate& integrate,
  std::vector<Group>& group,
  Atom& atom,
  Box& box,
  Force& force,
  const bool velocity_correction_enabled)
{
  std::vector<std::string> action_names;
  int number_of_hnemd_methods = 0;
  int number_of_modal_methods = 0;
  bool has_deform = false;
  bool has_enhanced_sampling = false;
  int interface_shc_count = 0;
  for (auto& action : actions_) {
    if (action->action_name == "") {
      printf("Dear developer:\n");
      printf("    Please set the action name you developed.\n");
      exit(1);
    }
    // Windowed interface consumers, dump_xyz, dump_netcdf, compute_chunk, and force additions
    // are allowed to be called multiple times; other actions are unique within a run.
    if (
      action->action_name != "dump_xyz" && action->action_name != "dump_netcdf" &&
      action->action_name != "compute_chunk" && action->action_name != "compute_interface_dos" &&
      action->action_name != "dump_interface_atoms" &&
      action->action_name != "add_force" && action->action_name != "add_spring" &&
      action->action_name != "add_efield") {
      for (auto& action_name : action_names) {
        if (action_name == action->action_name) {
          std::cout << "There are multiple " << action->action_name << " keywords within one run.\n";
          exit(1);
        }
      }
    }
    if (
      action->action_name == "compute_hnemd" ||
      action->action_name == "compute_hnemdec" ||
      action->action_name == "compute_hnema") {
      ++number_of_hnemd_methods;
    }
    if (
      action->action_name == "compute_gkma" ||
      action->action_name == "compute_hnema") {
      ++number_of_modal_methods;
    }
    if (action->action_name == "deform") {
      has_deform = true;
    }
    if (action->action_name == "enhanced_sampling") {
      has_enhanced_sampling = true;
    }
    if (action->action_name == "compute_interface_shc") ++interface_shc_count;
    action_names.emplace_back(action->action_name);
  }
  if (interface_shc_count > 1) {
    PRINT_INPUT_ERROR("compute_interface_shc may be used once per run.\n");
  }
  if (interface_shc_count && velocity_correction_enabled) {
    PRINT_INPUT_ERROR(
      "compute_interface_shc rejects correct_velocity because it changes velocity without a recorded energy counter.\n");
  }
  if (interface_shc_count) {
    const char* unsupported[] = {
      "add_force", "add_spring", "add_efield", "add_random_force", "compute_hnemd",
      "compute_hnemdec", "compute_hnema", "plumed", "electron_stop", "enhanced_sampling", "active"};
    for (const auto& action : actions_) {
      for (const char* name : unsupported) {
        if (action->action_name == name) {
          PRINT_INPUT_ERROR("compute_interface_shc rejects external-force or driven-work actions.\n");
        }
      }
    }
  }
  if (has_deform && has_enhanced_sampling) {
    PRINT_INPUT_ERROR("Enhanced sampling V1A does not support box deformation.");
  }

  if (number_of_modal_methods > 1) {
    PRINT_INPUT_ERROR("There are multiple modal_analysis keywords within one run.");
  }
  if (number_of_hnemd_methods > 1) {
    PRINT_INPUT_ERROR("Cannot have more than one HNEMD method within one run.");
  }

  if (box.hnemd_batch) {
    size_t hnemd = actions_.size(), shc = actions_.size();
    for (size_t i = 0; i < actions_.size(); ++i) {
      if (actions_[i]->action_name == "compute_hnemd") hnemd = i;
      if (actions_[i]->action_name == "compute_shc") shc = i;
    }
    if (hnemd < actions_.size() && shc < actions_.size()) {
      static_cast<HNEMD*>(actions_[hnemd].get())->shc = static_cast<SHC*>(actions_[shc].get());
      if (shc < hnemd) std::swap(actions_[hnemd], actions_[shc]);
    }
  }

  bool has_hnemd = false;
  if (interface_geometry_ && has_deform) {
    PRINT_INPUT_ERROR("interface_geometry rejects deform because its reference geometry is static.\n");
  }
  std::vector<std::string> interface_paths;
  if (interface_geometry_) {
    const std::string& prefix = interface_geometry_->output_prefix();
    interface_paths = {prefix + "_geometry.json", prefix + "_groups.dat", prefix + "_bins.dat"};
  }
  bool has_hac = false;
  bool has_dos = false;
  bool has_shc = false;
  bool has_ordinary_chunk = false;
  for (const auto& action : actions_) {
    if (interface_geometry_ && action->action_name == "mc") {
      PRINT_INPUT_ERROR("interface_geometry rejects mc because atom types, masses and velocities can change.\n");
    }
    has_hac |= action->action_name == "compute_hac";
    has_dos |= action->action_name == "compute_dos";
    has_shc |= action->action_name == "compute_shc";
    const auto paths = action->interface_output_paths();
    has_ordinary_chunk |= action->action_name == "compute_chunk" && paths.empty();
    interface_paths.insert(interface_paths.end(), paths.begin(), paths.end());
  }
  if (!interface_paths.empty()) {
    std::set<std::string> reserved;
    if (integrate.get_type() == EnsembleType::TTM || integrate.get_type() == EnsembleType::HEAT_TTM) {
      reserved.insert(interface_output_key("ttm_electron_temperature.out"));
      reserved.insert(interface_output_key("ttm_energy_exchange.out"));
    }
    if (has_hac) reserved.insert(interface_output_key("hac.out"));
    if (has_dos) { reserved.insert(interface_output_key("mvac.out")); reserved.insert(interface_output_key("dos.out")); }
    if (has_shc) reserved.insert(interface_output_key("shc.out"));
    if (has_ordinary_chunk) reserved.insert(interface_output_key("compute_chunk.out"));
    for (const auto& path : interface_paths) {
      const std::string key = interface_output_key(path);
      struct stat info;
      if (!reserved.insert(key).second || stat(path.c_str(), &info) == 0) {
        PRINT_INPUT_ERROR("Interface output path already exists or collides with another output.\n");
      }
    }
  }

  if (interface_geometry_) {
    for (const auto& action : actions_) {
      const ComputeChunk* chunk = dynamic_cast<const ComputeChunk*>(action.get());
      if (chunk && chunk->uses_legacy_interface_guard()) {
        PRINT_INPUT_ERROR(
          "Use compute_interface_profile with shared geometry; do not combine it with the legacy interface guard.\n");
      }
    }
    interface_geometry_->initialize(atom, box, group, integrate);
  }

  bool needs_shared_resources = false;
  for (const auto& action : actions_) {
    if (slab_command(action->action_name) || action->action_name == "interface_stress" ||
        action->action_name == "compute_interface_shc" || action->action_name == "compute_interface_dos") {
      needs_shared_resources = true;
      break;
    }
  }
  if (needs_shared_resources) {
    if (!compact_writer_) compact_writer_.reset(new CompactWriter);
#ifndef USE_HIP
    if (!stats_stream_) {
      int least_prio = 0, greatest_prio = 0;
      CHECK(cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio));
      cudaStream_t st = nullptr;
      CHECK(cudaStreamCreateWithPriority(&st, cudaStreamNonBlocking, least_prio));
      stats_stream_ = st;
    }
#endif
    for (auto& action : actions_) {
      if (slab_command(action->action_name) || action->action_name == "interface_stress") {
        set_slab_shared_resources(action.get(), compact_writer_.get(), stats_stream_);
      } else if (action->action_name == "compute_interface_shc") {
        static_cast<ComputeInterfaceSHC*>(action.get())->set_stats_stream(stats_stream_);
      }
    }
  }

  for (auto& action : actions_) {
    if (action->action_name == "compute_hnemd") {
      has_hnemd = true;
      static_cast<HNEMD*>(action.get())->full_current = hnemd_terms == 1;
    }
    if (action->action_name == "compute_hac")
      static_cast<HAC*>(action.get())->hac_terms = hac_terms;
    if (action->action_name == "compute_qhc")
      static_cast<QHC*>(action.get())->set_replay_lines(replay_lines_);
    action->pre_run(
      number_of_steps,
      time_step,
      integrate,
      group,
      atom,
      box,
      force);
  }
  const auto ensemble = integrate.get_type();
  const bool fixed_heat = ensemble == EnsembleType::HEAT_NHC || ensemble == EnsembleType::HEAT_LAN ||
    ensemble == EnsembleType::HEAT_PROFILE ||
    ensemble == EnsembleType::HEAT_BDP || ensemble == EnsembleType::HEAT_TTM ||
    ensemble == EnsembleType::TTM || ensemble == EnsembleType::HEAT_HYBRID ||
    ensemble == EnsembleType::HEAT_NHC_POWER;
  const bool fixed_ring = is_pimd(ensemble) && integrate.get_num_target_pressure_components() == 0;
  box.single_fixed_cell_md = !box.batch_mode && !has_deform &&
    (ensemble == EnsembleType::NVE || is_standard_nvt(ensemble) || fixed_heat || fixed_ring);
  if (hnemd_terms != -1 && !has_hnemd)
    PRINT_INPUT_ERROR("hnemd_terms requires compute_hnemd in the same run.");
}

void Measure::setup_force(
  const double time_step,
  Integrate& integrate,
  std::vector<Group>& group,
  Atom& atom,
  Box& box,
  Force& force)
{
  if (interface_geometry_) interface_geometry_->check_box(box);
  for (auto& action : actions_) {
    action->setup_force(time_step, integrate, group, atom, box, force);
  }
}

void Measure::post_run(
  Atom& atom,
  Box& box,
  Integrate& integrate,
  const int number_of_steps,
  const double time_step,
  const double temperature)
{
#ifndef USE_HIP
  if (stats_stream_) {
    CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stats_stream_)));
  }
#endif

  for (auto& action : actions_) {
    action->post_run(
      atom,
      box,
      integrate,
      number_of_steps,
      time_step,
      temperature);
  }

  if (interface_geometry_) interface_geometry_->write_outputs();
  actions_.clear();
  if (compact_writer_) {
    compact_writer_->finish();
    compact_writer_.reset();
  }
#ifndef USE_HIP
  if (stats_stream_) {
    CHECK(cudaStreamDestroy(static_cast<cudaStream_t>(stats_stream_)));
    stats_stream_ = nullptr;
  }
#endif
  box.single_fixed_cell_md = false;
  hnemd_terms = -1;
  interface_geometry_.reset();
}

void Measure::end_of_step(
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
  for (auto& action : actions_) {
    action->end_of_step(
      number_of_steps,
      step,
      fixed_group,
      move_group,
      global_time,
      temperature,
      integrate,
      box,
      group,
      thermo,
      atom,
      force);
  }
}

void Measure::post_integrate1(
  const int step,
  const double time_step,
  Integrate& integrate,
  std::vector<Group>& group,
  Atom& atom,
  Box& box,
  Force& force)
{
  for (auto& action : actions_) {
    action->post_integrate1(step, time_step, integrate, group, atom, box, force);
  }
}

void Measure::pre_force(
  const int step,
  const double time_step,
  Integrate& integrate,
  std::vector<Group>& group,
  Atom& atom,
  Box& box,
  Force& force)
{
  if (interface_geometry_) interface_geometry_->check_box(box);
  for (auto& action : actions_) {
    action->pre_force(step, time_step, integrate, group, atom, box, force);
  }
}

void Measure::post_force(
  const int step,
  const double time_step,
  Integrate& integrate,
  std::vector<Group>& group,
  Atom& atom,
  Box& box,
  Force& force)
{
  for (auto& action : actions_) {
    action->post_force(step, time_step, integrate, group, atom, box, force);
  }
}
