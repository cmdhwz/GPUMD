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
#include "hnemdec_kappa.cuh"
#include "hnemd_kappa.cuh"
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
#include <string>
#include <utility>
#include <vector>

Batch_Output::Batch_Output(
  const std::vector<std::vector<std::string>>& commands, const std::string& directory,
  const Atom& batch_atom, int atom_offset, int atoms_in_trajectory,
  std::vector<Group>& frame_group)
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
      action.reset(dump);
    } else if (command[0] == "dump_restart") {
      auto* dump = new Dump_Restart(command, atom_offset_ == 0);
      fields = positions;
      dump->set_output_directory(prefix);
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
  int step, Box& batch_box, const std::vector<Box>& boxes, const Atom& atom)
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
    for (auto& entry : output.actions_)
      if ((step + 1) % entry.interval == 0 && entry.action->action_name == "dump_thermo")
        static_cast<Dump_Thermo*>(entry.action.get())->write_batch_row(
          workspace.batch_thermo_host_.data() + 8 * b, output.atom_.number_of_atoms, boxes[b]);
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
  if (tokens[0] == "dump_thermo") {
    std::unique_ptr<Action> action;
    action.reset(new Dump_Thermo(tokens));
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
  Force& force)
{
  std::vector<std::string> action_names;
  int number_of_hnemd_methods = 0;
  int number_of_modal_methods = 0;
  bool has_deform = false;
  bool has_enhanced_sampling = false;
  for (auto& action : actions_) {
    if (action->action_name == "") {
      printf("Dear developer:\n");
      printf("    Please set the action name you developed.\n");
      exit(1);
    }
    // dump_xyz, dump_netcdf, compute_chunk, add_force, add_spring, and add_efield are allowed
    // to be called multiple times; others are not
    if (
      action->action_name != "dump_xyz" && action->action_name != "dump_netcdf" &&
      action->action_name != "compute_chunk" &&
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
    action_names.emplace_back(action->action_name);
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
  for (auto& action : actions_) {
    if (action->action_name == "compute_hnemd") {
      has_hnemd = true;
      static_cast<HNEMD*>(action.get())->full_current = hnemd_terms == 1;
    }
    if (action->action_name == "compute_hac")
      static_cast<HAC*>(action.get())->hac_terms = hac_terms;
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
  box.single_fixed_cell_md = !box.batch_mode && !has_deform &&
    (ensemble == EnsembleType::NVE || is_standard_nvt(ensemble));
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

  for (auto& action : actions_) {
    action->post_run(
      atom,
      box,
      integrate,
      number_of_steps,
      time_step,
      temperature);
  }

  actions_.clear();
  box.single_fixed_cell_md = false;
  hnemd_terms = -1;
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
