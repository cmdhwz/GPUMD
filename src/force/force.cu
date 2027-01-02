/*
    Copyright 2017 Zheyong Fan and GPUMD development team
    This file is part of GPUMD.
    GPUMD is free software: you can redistribute it and/or modify
    it under the terms of the GNU Lesser General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version. GPUMD is distributed in the hope that it will be useful, but
   WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
   PARTICULAR PURPOSE.  See the GNU Lesser General Public License for more details. You should have
   received a copy of the GNU Lesser General Public License along with GPUMD.  If not, see
   <https://www.gnu.org/licenses/>.
*/

/*----------------------------------------------------------------------------80
The driver class calculating force and related quantities.
------------------------------------------------------------------------------*/

#ifdef USE_DEEPMD
#include "dp.cuh"
#endif
#ifdef USE_NNAP
#include "nnap.cuh"
#endif
#include "adp.cuh"
#include "eam.cuh"
#include "eam_alloy.cuh"
#include "fcp.cuh"
#include "force.cuh"
#include "oh_wall.cuh"
#include <climits>
#ifdef GPUMD_WPE_ENABLED
#include "wpe_adapter.cuh"
#include "main_gpumd/pimd_batch.cuh"
#include "utilities/batch_diagnostics.cuh"
#include <cmath>
#include <algorithm>
#include <cstdlib>
#include <cerrno>
#endif
#include "ilp_nep.cuh"
#include "ilp_tmd_sw.cuh"
#include "ilp_tersoff.cuh"
#include "lj.cuh"
#include "nep.cuh"
#include "interface_nep.cuh"
#include "interface_nep_charge.cuh"
#include "nep_multigpu.cuh"
#include "nep_charge.cuh"
#include "potential.cuh"
#include "tersoff1988.cuh"
#include "tersoff1989.cuh"
#include "tersoff_mini.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/read_file.cuh"
#include "utilities/run_input.cuh"
#include <cstring>
#include <vector>

Force::Force(void) {}

void Force::set_deepmd_batch(bool enabled)
{
#ifdef USE_DEEPMD
  if (!potentials.empty() && !dynamic_cast<DP*>(potentials[0].get()))
    PRINT_INPUT_ERROR("dp_batch requires a DeepMD potential.");
  deepmd_batch_ = enabled;
  deepmd_batch_explicit_ = true;
#else
  (void)enabled;
  PRINT_INPUT_ERROR("dp_batch requires a DeepMD build.");
#endif
}

void Force::check_types(const std::string& file_potential)
{
  std::ifstream input(file_potential);
  std::vector<std::string> tokens = get_tokens(input);
  int num_types = get_int_from_token(tokens[1], __FILE__, __LINE__);
  for (int n = 0; n < num_types; ++n) {
    std::string token = tokens[2 + n];
    if (potentials.size() == 0) {
      atom_types[n] = token;
    } else {
      if (token != atom_types[n]) {
        PRINT_INPUT_ERROR(
          "The atomic species and/or the order of the species are not consistent "
          "between the multiple potentials.\n");
      }
    }
  }
}

std::unique_ptr<Potential> Force::create_potential(
  const std::vector<std::string>& tokens,
  FILE* fid_potential,
  char* potential_name,
  const int num_types,
  const Box& box,
  const int number_of_atoms,
  const RunInput& run_input,
  bool& is_nep)
{
  const int num_param = tokens.size();
  std::unique_ptr<Potential> potential;
  if (box.batch_mode && strncmp(potential_name, "nep4", 4) != 0
#ifdef USE_DEEPMD
      && strcmp(potential_name, "dp") != 0
#endif
      )
    PRINT_INPUT_ERROR("Batch mode supports only NEP, qNEP or DeepMD potentials.");
  if (box.batch_mode && strstr(potential_name, "_temperature"))
    PRINT_INPUT_ERROR("Batch mode requires a temperature-independent potential.");

  if (strcmp(potential_name, "tersoff_1989") == 0) {
    potential.reset(new Tersoff1989(fid_potential, num_types, number_of_atoms));
  } else if (strcmp(potential_name, "tersoff_1988") == 0) {
    potential.reset(new Tersoff1988(fid_potential, num_types, number_of_atoms));
  } else if (strcmp(potential_name, "tersoff_mini") == 0) {
    potential.reset(new Tersoff_mini(fid_potential, num_types, number_of_atoms));
  } else if (strcmp(potential_name, "eam_zhou_2004") == 0) {
    potential.reset(new EAM(fid_potential, potential_name, num_types, number_of_atoms));
  } else if (strcmp(potential_name, "eam_dai_2006") == 0) {
    potential.reset(new EAM(fid_potential, potential_name, num_types, number_of_atoms));
  } else if (strcmp(potential_name, "eam/alloy") == 0) {
    int max_neigh = 400;
    if (num_param == 3) {
      if (!is_valid_int(tokens[2], &max_neigh) || max_neigh <= 0 || max_neigh > 1024) {
        PRINT_INPUT_ERROR(
          "max_neighbor for eam/alloy must be a positive integer in (0, 1024].");
      }
    }
    potential.reset(new EAMAlloy(tokens[1].c_str(), number_of_atoms, max_neigh));
  } else if (strcmp(potential_name, "adp") == 0) {
    potential.reset(new ADP(tokens[1].c_str(), number_of_atoms));
  } else if (strcmp(potential_name, "fcp") == 0) {
    potential.reset(new FCP(fid_potential, num_types, number_of_atoms, box));
    is_fcp = true;
  } else if (
    strcmp(potential_name, "nep4_charge1") == 0 ||
    strcmp(potential_name, "nep4_charge2") == 0 ||
    strcmp(potential_name, "nep4_charge3") == 0 ||
    strcmp(potential_name, "nep4_zbl_charge1") == 0 ||
    strcmp(potential_name, "nep4_zbl_charge2") == 0 ||
    strcmp(potential_name, "nep4_zbl_charge3") == 0) {
    if (!box.batch_mode && run_input.contains("compute_interface_shc")) {
      potential.reset(new InterfaceNEP_Charge(tokens[1].c_str(), number_of_atoms, run_input));
    } else {
      potential.reset(new NEP_Charge(tokens[1].c_str(), number_of_atoms, run_input));
    }
    is_nep = true;
  } else if (
    strcmp(potential_name, "nep4") == 0 || strcmp(potential_name, "nep4_zbl") == 0 ||
    strcmp(potential_name, "nep4_temperature") == 0 ||
    strcmp(potential_name, "nep4_zbl_temperature") == 0) {
    int num_gpus;
    CHECK(gpuGetDeviceCount(&num_gpus));
#ifdef ZHEYONG
    num_gpus = 3;
#endif
    bool every_step_interface = false;
    for (const auto& line : run_input.lines()) {
      int interval = 0;
      if (line.tokens.size() > 1 && line.tokens[0] == "compute_interface_shc" &&
          is_valid_int(line.tokens[1], &interval) && interval == 1) {
        every_step_interface = true;
      }
    }
    const bool interface_requested = !box.batch_mode && run_input.contains("compute_interface_shc");
    if (num_gpus == 1 || box.batch_mode) {
      if (interface_requested && every_step_interface) {
        potential.reset(new InterfaceNEP(tokens[1].c_str(), number_of_atoms, run_input));
      } else {
        potential.reset(new NEP(tokens[1].c_str(), number_of_atoms, run_input));
      }
    } else {
      int partition_direction = -1;
      if (num_param == 3) {
        if (tokens[2] == "x") {
          partition_direction = 0;
        } else if (tokens[2] == "y") {
          partition_direction = 1;
        } else if (tokens[2] == "z") {
          partition_direction = 2;
        } else {
          PRINT_INPUT_ERROR("partition direction for multi-GPU NEP can only be x or y or z.\n");
        }
      }
      potential.reset(
        new NEP_MULTIGPU(
          num_gpus, tokens[1].c_str(), number_of_atoms, partition_direction, run_input));
    }
    if (interface_requested && !dynamic_cast<InterfaceNEP*>(potential.get())) {
      interface_nep_observer_.reset(new InterfaceNEP(tokens[1].c_str(), number_of_atoms, run_input, true));
      interface_nep_observer_->N1 = 0;
      interface_nep_observer_->N2 = number_of_atoms;
    }
    is_nep = true;
#ifdef USE_DEEPMD
  } else if (strcmp(potential_name, "dp") == 0) {
    if (num_param != 3) {
      PRINT_INPUT_ERROR(
        "The potential command should contain two parameters, the setting file and the DP potential file.\n");
    }
    int frame_atoms = number_of_atoms;
    if (box.batch_mode) {
      frame_atoms = number_of_atoms / box.batch_count;
      if (box.batch_lane_offsets_host) {
        frame_atoms = 0;
        for (int b = 0; b < box.batch_count; ++b) {
          const int n = box.batch_lane_offsets_host[b + 1] - box.batch_lane_offsets_host[b];
          if (n > frame_atoms) frame_atoms = n;
        }
      }
      if (run_input.contains("kspace"))
        PRINT_INPUT_ERROR("kspace is not supported with a DeepMD batch potential.");
    }
    std::unique_ptr<DP> dp(new DP(tokens[2].c_str(), frame_atoms));
    if (box.batch_mode) {
      std::ifstream settings(tokens[1]);
      const std::vector<std::string> header = get_tokens(settings);
      if (header.size() != static_cast<size_t>(num_types + 2) ||
          !dp->matches_type_map(std::vector<std::string>(header.begin() + 2, header.end())))
        PRINT_INPUT_ERROR("DeepMD setting species must match the model type map in order.");
    }
    potential = std::move(dp);
#endif
#ifdef USE_NNAP
  } else if (strcmp(potential_name, "nnap") == 0 || strcmp(potential_name, "nnap_zbl") == 0) {
    if (num_param != 3) {
      PRINT_INPUT_ERROR(
        "The potential command should contain two parameters, the setting file and the NNAP potential file.\n");
    }
    potential.reset(new NNAP(tokens[1].c_str(), tokens[2].c_str(), number_of_atoms));
#endif
  } else if (strcmp(potential_name, "lj") == 0) {
    potential.reset(new LJ(fid_potential, num_types, number_of_atoms));
  } else if (strcmp(potential_name, "nep_ilp") == 0) {
    if (num_param != 3) {
      PRINT_INPUT_ERROR("potential should contain an ILP potential file and a NEP map file.\n");
    }
    FILE* fid_nep_map = my_fopen(tokens[2].c_str(), "r");
    potential.reset(new ILP_NEP(fid_potential, fid_nep_map, num_types, number_of_atoms));
    fclose(fid_nep_map);
  } else if (strcmp(potential_name, "tersoff_ilp") == 0) {
    if (num_param != 3) {
      PRINT_INPUT_ERROR("potential should contain ILP potential file and Tersoff potential file.\n");
    }
    FILE* fid_tersoff = my_fopen(tokens[2].c_str(), "r");
    potential.reset(new ILP_TERSOFF(fid_potential, fid_tersoff, num_types, number_of_atoms));
    fclose(fid_tersoff);
  } else if (strcmp(potential_name, "sw_ilp") == 0) {
    if (num_param != 3) {
      PRINT_INPUT_ERROR("potential should contain ILP potential file and SW potential file.\n");
    }
    FILE* fid_sw = my_fopen(tokens[2].c_str(), "r");
    potential.reset(new ILP_TMD_SW(fid_potential, fid_sw, num_types, number_of_atoms));
    fclose(fid_sw);
  } else {
    PRINT_INPUT_ERROR("illegal potential model.\n");
  }

  return potential;
}

void Force::parse_potential(
  const std::vector<std::string>& tokens,
  const Box& box,
  const int number_of_atoms,
  const RunInput& run_input)
{
#ifdef GPUMD_WPE_ENABLED
  if (!use_native_batch_) {
    if (tokens.size() != 2u) {
      PRINT_INPUT_ERROR(
        "Wisevolve Potential Engine integration supports exactly one potential file and no additional potential parameters.\n");
    }
    if (!potentials.empty()) {
      PRINT_INPUT_ERROR(
        "Wisevolve Potential Engine integration supports exactly one potential. Use standard GPUMD for multiple potentials.\n");
    }
    if (!box.batch_mode && run_input.contains("compute_interface_shc")) {
      std::ifstream model(tokens[1]);
      std::string model_type;
      model >> model_type;
      if (run_input.contains("dftd3")) PRINT_INPUT_ERROR("WPE interface SHC rejects DFTD3.\n");
      if (model_type == "nep4" || model_type == "nep4_zbl") {
        interface_nep_observer_.reset(new InterfaceNEP(tokens[1].c_str(), number_of_atoms, run_input));
      } else if (model_type == "nep4_charge1" || model_type == "nep4_charge2" ||
                 model_type == "nep4_zbl_charge1" || model_type == "nep4_zbl_charge2") {
        const bool smooth = InterfaceNEP_Charge::requested_smoothing() &&
          (model_type == "nep4_charge1" || model_type == "nep4_zbl_charge1");
        std::vector<std::string> observer_lines;
        int kspace_count = 0;
        for (const auto& line : run_input.lines()) {
          if (!line.tokens.empty() && line.tokens[0] == "kspace") {
            ++kspace_count;
            observer_lines.push_back(!smooth && line.tokens.size() == 2 && line.tokens[1] == "pppm"
              ? "kspace pppm 1.0" : line.raw_line);
          } else {
            observer_lines.push_back(line.raw_line);
          }
        }
        if (kspace_count > 1) PRINT_INPUT_ERROR("WPE qNEP SHC requires one consistent kspace setting.\n");
        if (!kspace_count && !smooth) observer_lines.push_back("kspace pppm 1.0");
        RunInput observer_input(observer_lines);
        interface_nep_observer_.reset(new InterfaceNEP_Charge(tokens[1].c_str(), number_of_atoms, observer_input));
      } else {
        PRINT_INPUT_ERROR("WPE interface SHC supports regular NEP4 and qNEP charge1/charge2 only.\n");
      }
      interface_nep_observer_->N1 = 0;
      interface_nep_observer_->N2 = number_of_atoms;
      auto* local = dynamic_cast<InterfaceNEP_Charge*>(interface_nep_observer_.get());
      if (local && (local->distributed() || local->smoothing())) {
        printf("    GPUMD %s qNEP handles forces; the WPE library is not used for force calculation.\n",
          local->distributed() ? "distributed" : "smoothed");
        potentials.push_back(std::move(interface_nep_observer_));
        return;
      }
    }
    if (box.batch_mode) {
      std::ifstream model(tokens[1]);
      std::string kind;
      model >> kind;
      // WPE 1.0.0 cannot queue ZBL evaluations through its PIMD interface.
      wpe_qnep_batch_ = kind.find("charge") != std::string::npos ||
        (kind == "nep4_zbl" && !box.hnemd_batch && !box.npt_batch && nvt_batch_boxes_.empty());
      const char* queue_env = std::getenv("GPUMD_WPE_QNEP_QUEUE");
      if (queue_env && strcmp(queue_env, "1") == 0 &&
          (kind == "nep4_charge1" || kind == "nep4_charge2") &&
          (box.hnemd_batch || !box.npt_batch))
        wpe_qnep_batch_ = false;
      if (kind != "nep4" && kind != "nep4_zbl" && kind != "nep4_charge1" &&
          kind != "nep4_charge2" && kind != "nep4_charge3" &&
          kind != "nep4_zbl_charge1" && kind != "nep4_zbl_charge2" && kind != "nep4_zbl_charge3")
        PRINT_INPUT_ERROR("WPE batch mode requires a temperature-independent NEP4 or qNEP model.");
    }
    std::unique_ptr<Potential> wpe_potential(new WpePotential(
      tokens[1].c_str(), box.batch_mode ? number_of_atoms / box.batch_count : number_of_atoms));
    if (box.batch_mode) batch_model_file_ = tokens[1];
    potentials.push_back(std::move(wpe_potential));
    return;
  }
  if (!nvt_batch_boxes_.empty()) {
    printf(
      "%s: using native GPUMD batch force evaluation (%d trajectories).\n",
      box.npt_batch ? "npt_batch" : "nvt_batch", box.batch_count);
  }
#else
  if (box.batch_mode && box.batch_boxes_host != nullptr) {
    printf(
      "%s: heterogeneous batch (%d trajectories); using native GPUMD batch force evaluation.\n",
      box.npt_batch ? "npt_batch" : "nvt_batch", box.batch_count);
  }
#endif
  const int num_param = tokens.size();
  if (num_param != 2 && num_param != 3) {
    PRINT_INPUT_ERROR("potential should have 1 or 2 parameters.\n");
  }

  FILE* fid_potential = my_fopen(tokens[1].c_str(), "r");
  char potential_name[100];
  int count = fscanf(fid_potential, "%s", potential_name);
  if (count != 1) {
    PRINT_INPUT_ERROR("reading error for potential file.");
  }
  if (deepmd_batch_explicit_ && strcmp(potential_name, "dp") != 0)
    PRINT_INPUT_ERROR("dp_batch requires a DeepMD potential.");
  if (box.batch_mode && strcmp(potential_name, "nep4") != 0 &&
      strcmp(potential_name, "nep4_zbl") != 0 &&
      strcmp(potential_name, "nep4_charge1") != 0 &&
      strcmp(potential_name, "nep4_charge2") != 0 &&
      strcmp(potential_name, "nep4_zbl_charge1") != 0 &&
      strcmp(potential_name, "nep4_zbl_charge2") != 0
#ifdef USE_DEEPMD
      && strcmp(potential_name, "dp") != 0
#endif
      )
    PRINT_INPUT_ERROR("Native batch mode supports NEP4, qNEP charge1/charge2, or DeepMD models.");
  if (box.batch_mode && num_param == 3 && strcmp(potential_name, "dp") != 0)
    PRINT_INPUT_ERROR("Batch potential accepts a second file only for DeepMD.");
  int num_types = get_number_of_types(fid_potential);
  bool is_nep = false;
  std::unique_ptr<Potential> potential = create_potential(
    tokens,
    fid_potential,
    potential_name,
    num_types,
    box,
    number_of_atoms,
    run_input,
    is_nep);

  if (is_nep) {
    // Check if the types for this potential are compatible with the possibly other potentials
    check_types(tokens[1]);
  }
  fclose(fid_potential);

  potential->N1 = 0;
  potential->N2 = number_of_atoms;

  // Move the pointer into the list of potentials
  potentials.push_back(std::move(potential));
  // Check if a non-NEP potential has previously been defined
  has_non_nep = has_non_nep || !is_nep;
  if (potentials.size() > 1 && has_non_nep) {
    PRINT_INPUT_ERROR("Multiple potentials may only be used with NEP potentials.\n");
  }
}

#ifdef GPUMD_WPE_ENABLED
void Force::resolve_wpe_batch_check_interval(const bool hnemd_batch)
{
  if (wpe_batch_check_interval_resolved_) return;
  wpe_batch_check_interval_resolved_ = true;
  if (!wpe_batch_check_interval_explicit_) {
    if (hnemd_batch) wpe_batch_check_interval_ = 500000;
    const char* interval = std::getenv("GPUMD_WPE_BATCH_CHECK_INTERVAL");
    if (interval) {
      char* end = nullptr;
      errno = 0;
      const unsigned long long value = std::strtoull(interval, &end, 10);
      if (*interval < '0' || *interval > '9' || *end != '\0' || errno == ERANGE)
        PRINT_INPUT_ERROR("GPUMD_WPE_BATCH_CHECK_INTERVAL must be a nonnegative integer.");
      wpe_batch_check_interval_ = value;
    }
  }
}

void Force::wpe_process_command(
  const std::vector<std::string>& tokens,
  const int current_number_of_atoms, const Box& box, bool qnep_hopping, bool local_virial)
{
  if (use_native_batch_) return;
  WpeStageInfo stage{};
  const int n = box.batch_mode ? current_number_of_atoms / box.batch_count : current_number_of_atoms;
  if (wpe_stage_state_.process_command(tokens, n, stage)) {
    if (local_virial) stage.facts |= WPE_STAGE_HAS_ATOM_VIRIAL_CONSUMER;
    auto* observer = dynamic_cast<InterfaceNEP_Charge*>(interface_nep_observer_.get());
    if (observer && !tokens.empty() && tokens[0] == "run") {
      const bool stage_pppm = stage.qnep_kspace_method == WPE_QNEP_KSPACE_PPPM;
      if (stage_pppm != observer->interface_uses_pppm() ||
          (stage_pppm && std::abs(stage.qnep_pppm_spacing - observer->interface_pppm_spacing()) > 1e-12)) {
        PRINT_INPUT_ERROR("WPE qNEP SHC observer kspace settings differ from the active WPE stage.\n");
      }
      stage.facts |= WPE_STAGE_HAS_ATOM_VIRIAL_CONSUMER;
    }
    // WPE 1.0.0 qNEP force-only evaluation can fail with a CUDA error.
    if (qnep_hopping) stage.facts |= WPE_STAGE_HAS_SYSTEM_VIRIAL_CONSUMER;
    if (box.batch_mode) {
      resolve_wpe_batch_check_interval(box.hnemd_batch);
      // The heat diagnostics are consumed by BatchHeatOutput before WPE parses the run.
      const bool heat = stage.ensemble_name && strcmp(stage.ensemble_name, "heat_lan") == 0;
      if (heat) stage.facts |= WPE_STAGE_HAS_ATOM_VIRIAL_CONSUMER;
      batch_reference_stage_ = stage;
      if (box.hnemd_batch) {
        batch_reference_stage_.ensemble_name = "nvt_nhc";
        // The queue supplies conservative forces and atomic virials only.
        // GPUMD applies each lane's external field after the queue completes.
        stage.facts &= ~static_cast<uint64_t>(WPE_STAGE_HAS_HNEMD);
      } else if (!box.npt_batch && nvt_batch_boxes_.empty()) {
        batch_reference_stage_.ensemble_name = "nve";
      }
      batch_reference_stage_.pimd_beads = 0;
      const bool need_atom_virial =
        box.hnemd_batch || nvt_batch_boxes_.empty() || wpe_batch_check_interval_ != 0 ||
        (stage.facts & WPE_STAGE_HAS_ATOM_VIRIAL_CONSUMER) != 0;
      if (need_atom_virial)
        batch_reference_stage_.facts |= WPE_STAGE_HAS_ATOM_VIRIAL_CONSUMER;
      const bool queued = box.batch_count > 1;
      const bool separate = queued && wpe_qnep_batch_;
      if (queued && box.batch_count > WPE_MAX_QUEUE_LANES)
        PRINT_INPUT_ERROR("WPE PIMD force queue capacity exceeded.");
      wpe_batch_request_count_ = queued && !separate ? box.batch_count + box.batch_count % 2 : box.batch_count;
      const char* ensemble_label = heat ? "heat_lan" :
        (stage.ensemble_name && strcmp(stage.ensemble_name, "nve") == 0 ? "NVE" : "NVT");
      if (queued && !separate) stage.ensemble_name = "pimd";
      else if (separate) stage = batch_reference_stage_;
      else if (nvt_batch_boxes_.empty()) stage.ensemble_name = "nve";
      stage.pimd_beads = queued && !separate ? wpe_batch_request_count_ : 0;
      if (need_atom_virial)
        stage.facts |= WPE_STAGE_HAS_ATOM_VIRIAL_CONSUMER;
      if (separate) {
        while (wpe_lane_potentials_.size() + 1 < static_cast<size_t>(box.batch_count))
          wpe_lane_potentials_.emplace_back(new WpePotential(batch_model_file_.c_str(), n));
        for (auto& potential : wpe_lane_potentials_)
          static_cast<WpePotential*>(potential.get())->activate_wpe_stage(stage);
      }
      if (box.hnemd_batch) {
        printf("Experimental WPE hnemd_batch: using %d WPE force lanes (%d driven trajectories).\n",
               wpe_batch_request_count_, box.batch_count);
        if (separate)
          printf("Experimental WPE hnemd_batch: using separate WPE instances.\n");
        else if (queued)
          printf("Experimental WPE hnemd_batch: using a shared WPE PIMD force queue.\n");
      }
      else if (box.npt_batch)
        printf("npt_batch: single trajectory using the WPE dynamic library.\n");
      else if (separate)
        printf("Experimental WPE %s: %d independent trajectories using separate WPE instances.\n",
               nvt_batch_boxes_.empty() ? "nve_batch" : "nvt_batch", box.batch_count);
      else if (!nvt_batch_boxes_.empty() && queued)
        printf("Experimental WPE nvt_batch: %d independent %s trajectories requesting %d WPE PIMD force lanes.\n",
               box.batch_count, ensemble_label, wpe_batch_request_count_);
      else if (!nvt_batch_boxes_.empty())
        printf("Experimental WPE nvt_batch: one %s trajectory using ordinary WPE force evaluation.\n",
               ensemble_label);
      else if (box.batch_count > 1)
        printf("Experimental WPE nve_batch: %d independent NVE trajectories requesting %d WPE PIMD force lanes.\n",
               box.batch_count, wpe_batch_request_count_);
    }
    if (potentials.empty() || !dynamic_cast<InterfaceNEP_Charge*>(potentials.front().get()))
      gpumd_wpe_activate_stage(potentials, stage);
    if (box.batch_mode) {
      if (box.batch_count == 1 && !box.hnemd_batch && nvt_batch_boxes_.empty())
        printf("Experimental WPE nve_batch: one independent NVE trajectory using ordinary WPE force evaluation.\n");
    }
  }
}
#endif

int Force::get_number_of_types(FILE* fid_potential)
{
  int num_of_types;
  int count = fscanf(fid_potential, "%d", &num_of_types);
  PRINT_SCANF_ERROR(count, 1, "Reading error for number of types.");
  return num_of_types;
}

static __global__ void initialize_properties(
  int N, double* g_fx, double* g_fy, double* g_fz, double* g_pe, double* g_virial)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < N) {
    g_fx[n1] = 0.0;
    g_fy[n1] = 0.0;
    g_fz[n1] = 0.0;
    if (g_pe) g_pe[n1] = 0.0;
    if (g_virial) {
      g_virial[n1 + 0 * N] = 0.0;
      g_virial[n1 + 1 * N] = 0.0;
      g_virial[n1 + 2 * N] = 0.0;
      g_virial[n1 + 3 * N] = 0.0;
      g_virial[n1 + 4 * N] = 0.0;
      g_virial[n1 + 5 * N] = 0.0;
      g_virial[n1 + 6 * N] = 0.0;
      g_virial[n1 + 7 * N] = 0.0;
      g_virial[n1 + 8 * N] = 0.0;
    }
  }
}

void Force::finalize()
{
  multiple_potentials_mode_ = "observe";
}

static __device__ void invalid_position(const char* reason)
{
  printf("%s\n", reason);
#ifdef USE_HIP
  __builtin_trap();
#else
  asm volatile("trap;");
#endif
}

static __device__ double wrap_fractional(double s, int* image)
{
  if (s >= 0.0 && s < 1.0) return s;
  const double crossings = floor(s);
  if (image != nullptr) {
    const double updated = static_cast<double>(*image) + crossings;
    if (updated < INT_MIN || updated > INT_MAX) {
      invalid_position("Position image overflow.");
      return 0.0;
    }
    *image = static_cast<int>(updated);
  }
  const double wrapped = s - crossings;
  return wrapped < 1.0 ? wrapped : nextafter(1.0, 0.0);
}

static __device__ void apply_pbc_atom(
  int n, int N, const Box& box, double* g_x, double* g_y, double* g_z, int* g_position_image)
{
  if (n < N) {
    double x = g_x[n];
    double y = g_y[n];
    double z = g_z[n];
    double sx = box.cpu_h[9] * x + box.cpu_h[10] * y + box.cpu_h[11] * z;
    double sy = box.cpu_h[12] * x + box.cpu_h[13] * y + box.cpu_h[14] * z;
    double sz = box.cpu_h[15] * x + box.cpu_h[16] * y + box.cpu_h[17] * z;
    if (!isfinite(sx) || !isfinite(sy) || !isfinite(sz)) {
      invalid_position("Non-finite fractional position.");
      return;
    }
    if (box.pbc_x == 1) sx = wrap_fractional(sx, g_position_image ? g_position_image + n : nullptr);
    if (box.pbc_y == 1) sy = wrap_fractional(sy, g_position_image ? g_position_image + n + N : nullptr);
    if (box.pbc_z == 1) sz = wrap_fractional(sz, g_position_image ? g_position_image + n + N * 2 : nullptr);
    g_x[n] = box.cpu_h[0] * sx + box.cpu_h[1] * sy + box.cpu_h[2] * sz;
    g_y[n] = box.cpu_h[3] * sx + box.cpu_h[4] * sy + box.cpu_h[5] * sz;
    g_z[n] = box.cpu_h[6] * sx + box.cpu_h[7] * sy + box.cpu_h[8] * sz;
  }
}

#ifdef GPUMD_WPE_ENABLED
static __global__ void gpu_prepare_pimd_wpe_frames(
  const PimdWpeFrame* frames, const Box* boxes)
{
  const int frame_index = blockIdx.y;
  const PimdWpeFrame frame = frames[frame_index];
  const int atom = blockIdx.x * blockDim.x + threadIdx.x;
  if (atom >= frame.n) return;
  for (int d = 0; d < 3; ++d) {
    frame.wrapped[atom + d * frame.n] = frame.source[atom + d * frame.n];
    frame.force[atom + d * frame.n] = 0.0;
  }
  frame.energy[atom] = 0.0;
  for (int d = 0; d < 9; ++d) frame.virial[atom + d * frame.n] = 0.0;
  apply_pbc_atom(atom, frame.n, boxes[frame.lane], frame.wrapped,
                 frame.wrapped + frame.n, frame.wrapped + 2 * frame.n, nullptr);
}

void prepare_pimd_wpe_frames(const PimdWpeFrame* frames, const Box* boxes,
                             int frame_count, int max_atoms)
{
  gpu_prepare_pimd_wpe_frames<<<dim3((max_atoms + 127) / 128, frame_count), 128>>>(
    frames, boxes);
  GPU_CHECK_KERNEL
}
#endif

static __global__ void gpu_apply_pbc(
  int N, Box box, double* g_x, double* g_y, double* g_z, int* g_position_image)
{
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < N) {
    const Box& atom_box = get_atom_box(box, n, N);
    apply_pbc_atom(n, N, atom_box, g_x, g_y, g_z, g_position_image);
  }
}

static __global__ void gpu_average_properties(
  int N, double* g_potential, double* g_force, double* g_virial, double denominator)
{
  int n1 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n1 < N) {
    g_potential[n1] /= denominator;
    g_force[n1 + 0 * N] /= denominator;
    g_force[n1 + 1 * N] /= denominator;
    g_force[n1 + 2 * N] /= denominator;
    g_virial[n1 + 0 * N] /= denominator;
    g_virial[n1 + 1 * N] /= denominator;
    g_virial[n1 + 2 * N] /= denominator;
    g_virial[n1 + 3 * N] /= denominator;
    g_virial[n1 + 4 * N] /= denominator;
    g_virial[n1 + 5 * N] /= denominator;
    g_virial[n1 + 6 * N] /= denominator;
    g_virial[n1 + 7 * N] /= denominator;
    g_virial[n1 + 8 * N] /= denominator;
  }
}

void Force::set_multiple_potentials_mode(std::string mode) { multiple_potentials_mode_ = mode; }

void Force::set_temperature_range(
  const double temperature1, const double temperature2, const int number_of_steps)
{
  temperature = temperature1;
  delta_T = (temperature2 - temperature1) / number_of_steps;
}

void Force::advance_temperature() { temperature += delta_T; }

int Force::get_number_of_potentials() const { return potentials.size(); }

Potential& Force::get_potential(const int index) { return *potentials[index]; }

void Force::prepare_compute(
  const int number_of_atoms,
  Box& box,
  GPU_Vector<double>& position_per_atom,
  GPU_Vector<double>& potential_per_atom,
  GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& virial_per_atom,
  int* position_image)
{
  box.set_is_orthogonal();

#ifdef GPUMD_WPE_ENABLED
  const bool wpe_queue_active = box.batch_mode && !use_native_batch_ && box.batch_count > 1;
  wpe_fused_pbc_ = wpe_queue_active && !is_fcp && position_image == nullptr;
  if (!is_fcp && !wpe_fused_pbc_) {
    gpu_apply_pbc<<<(number_of_atoms - 1) / 128 + 1, 128>>>(
      number_of_atoms,
      box,
      position_per_atom.data(),
      position_per_atom.data() + number_of_atoms,
      position_per_atom.data() + number_of_atoms * 2,
      position_image);
  }
  if (!wpe_queue_active)
#else
  if (!is_fcp) {
    gpu_apply_pbc<<<(number_of_atoms - 1) / 128 + 1, 128>>>(
      number_of_atoms,
      box,
      position_per_atom.data(),
      position_per_atom.data() + number_of_atoms,
      position_per_atom.data() + number_of_atoms * 2,
      position_image);
  }
#endif
  initialize_properties<<<(number_of_atoms - 1) / 128 + 1, 128>>>(
    number_of_atoms,
    force_per_atom.data(),
    force_per_atom.data() + number_of_atoms,
    force_per_atom.data() + number_of_atoms * 2,
    box.needs_potential() ? potential_per_atom.data() : nullptr,
    box.needs_virial() ? virial_per_atom.data() : nullptr);
  GPU_CHECK_KERNEL
}

void Force::compute_single_potential(
  Potential& potential,
  Box& box,
  GPU_Vector<double>& position_per_atom,
  GPU_Vector<int>& type,
  const std::vector<Group>& group,
  GPU_Vector<double>& potential_per_atom,
  GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& virial_per_atom)
{
  if (3 == potential.nep_model_type) {
    potential.compute(
      temperature,
      box,
      type,
      position_per_atom,
      potential_per_atom,
      force_per_atom,
      virial_per_atom);
  } else if (1 == potential.ilp_flag) {
    potential.compute_ilp(
      box, type, position_per_atom, potential_per_atom, force_per_atom, virial_per_atom, group);
  } else {
    potential.compute(
      box, type, position_per_atom, potential_per_atom, force_per_atom, virial_per_atom);
  }
}

void Force::compute_one_potential(
  const int potential_index,
  Box& box,
  GPU_Vector<double>& position_per_atom,
  GPU_Vector<int>& type,
  const std::vector<Group>& group,
  GPU_Vector<double>& potential_per_atom,
  GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& virial_per_atom)
{
  const int number_of_atoms = type.size();
  initialize_properties<<<(number_of_atoms - 1) / 128 + 1, 128>>>(
    number_of_atoms,
    force_per_atom.data(),
    force_per_atom.data() + number_of_atoms,
    force_per_atom.data() + number_of_atoms * 2,
    potential_per_atom.data(),
    virial_per_atom.data());
  GPU_CHECK_KERNEL
  compute_single_potential(
    *potentials[potential_index],
    box,
    position_per_atom,
    type,
    group,
    potential_per_atom,
    force_per_atom,
    virial_per_atom);
}

#ifdef GPUMD_WPE_ENABLED
static __global__ void wpe_batch_pack(
  int n, int total, int real_lanes, bool has_pad_lane, bool apply_pbc, Box box,
  bool zero_potential, bool zero_virial, double* position, const WpeBatchPointers* lanes)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int lane_idx = blockIdx.y;
  const int j = lane_idx * n + i;
  double x = position[j];
  double y = position[total + j];
  double z = position[2 * total + j];
  if (apply_pbc) {
    double sx = box.cpu_h[9] * x + box.cpu_h[10] * y + box.cpu_h[11] * z;
    double sy = box.cpu_h[12] * x + box.cpu_h[13] * y + box.cpu_h[14] * z;
    double sz = box.cpu_h[15] * x + box.cpu_h[16] * y + box.cpu_h[17] * z;
    if (!isfinite(sx) || !isfinite(sy) || !isfinite(sz)) {
      invalid_position("Non-finite fractional position.");
      return;
    }
    if (box.pbc_x == 1) sx = wrap_fractional(sx, nullptr);
    if (box.pbc_y == 1) sy = wrap_fractional(sy, nullptr);
    if (box.pbc_z == 1) sz = wrap_fractional(sz, nullptr);
    x = box.cpu_h[0] * sx + box.cpu_h[1] * sy + box.cpu_h[2] * sz;
    y = box.cpu_h[3] * sx + box.cpu_h[4] * sy + box.cpu_h[5] * sz;
    z = box.cpu_h[6] * sx + box.cpu_h[7] * sy + box.cpu_h[8] * sz;
    position[j] = x;
    position[total + j] = y;
    position[2 * total + j] = z;
  }
  auto fill_lane = [&](const WpeBatchPointers& lane) {
    if (lane.position) {
      lane.position[i] = x;
      lane.position[n + i] = y;
      lane.position[2 * n + i] = z;
    }
    lane.force[i] = 0.0;
    lane.force[n + i] = 0.0;
    lane.force[2 * n + i] = 0.0;
    if (zero_potential) lane.potential[i] = 0.0;
    if (zero_virial) {
      for (int k = 0; k < 9; ++k) lane.virial[k * n + i] = 0.0;
    }
  };
  fill_lane(lanes[lane_idx]);
  if (has_pad_lane && lane_idx == real_lanes - 1) {
    fill_lane(lanes[real_lanes]);
  }
}

static __global__ void wpe_batch_unpack(
  int n, int total, const WpeBatchPointers* lanes, bool copy_potential, bool sample_virial,
  double* out_pe, double* out_force, double* out_virial)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    int j = blockIdx.y * n + i;
    WpeBatchPointers lane = lanes[blockIdx.y];
    if (copy_potential) out_pe[j] = lane.potential[i];
    for (int k = 0; k < 3; ++k) out_force[k * total + j] = lane.force[k * n + i];
    if (sample_virial)
      for (int k = 0; k < 9; ++k) out_virial[k * total + j] = lane.virial[k * n + i];
  }
}

struct WpeComparisonError {
  double absolute, relative, actual, expected;
  unsigned long long first;
};

static __device__ WpeComparisonError wpe_merge_error(WpeComparisonError a, WpeComparisonError b)
{
  a.absolute = fmax(a.absolute, b.absolute);
  a.relative = fmax(a.relative, b.relative);
  if (b.first < a.first) {
    a.first = b.first;
    a.actual = b.actual;
    a.expected = b.expected;
  }
  return a;
}

static __global__ void wpe_compare_blocks(
  int n, int blocks, const WpeBatchPointers* batch, const WpeBatchPointers* reference,
  WpeComparisonError* partial)
{
  __shared__ WpeComparisonError errors[128];
  const int property = blockIdx.y, lane = blockIdx.z;
  const unsigned long long length = (property == 0 ? 3ULL : property == 1 ? 1ULL : 9ULL) * n;
  WpeComparisonError error = {0.0, 0.0, 0.0, 0.0, ULLONG_MAX};
  for (unsigned long long i = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < length; i += static_cast<unsigned long long>(gridDim.x) * blockDim.x) {
    const WpeBatchPointers a = batch[lane], b = reference[lane];
    const double actual = property == 0 ? a.force[i] : property == 1 ? a.potential[i] : a.virial[i];
    const double expected = property == 0 ? b.force[i] : property == 1 ? b.potential[i] : b.virial[i];
    const bool finite = isfinite(actual) && isfinite(expected);
    const double difference = finite ? fabs(actual - expected) : INFINITY;
    error.absolute = fmax(error.absolute, difference);
    error.relative = fmax(error.relative, finite ? difference / fmax(fabs(expected), 1e-3) : INFINITY);
    const unsigned long long index = static_cast<unsigned long long>(lane) * length + i;
    if ((!finite || difference > __dadd_rn(1e-3, __dmul_rn(1e-4, fabs(expected)))) &&
        index < error.first) {
      error.first = index;
      error.actual = actual;
      error.expected = expected;
    }
  }
  errors[threadIdx.x] = error;
  __syncthreads();
  for (int stride = 64; stride; stride /= 2) {
    if (threadIdx.x < stride)
      errors[threadIdx.x] = wpe_merge_error(errors[threadIdx.x], errors[threadIdx.x + stride]);
    __syncthreads();
  }
  if (threadIdx.x == 0) partial[(property * gridDim.z + lane) * blocks + blockIdx.x] = errors[0];
}

static __global__ void wpe_compare_finish(int count, const WpeComparisonError* partial, WpeComparisonError* result)
{
  const int property = blockIdx.x;
  WpeComparisonError error = {0.0, 0.0, 0.0, 0.0, ULLONG_MAX};
  for (int i = threadIdx.x; i < count; i += blockDim.x)
    error = wpe_merge_error(error, partial[property * count + i]);
  __shared__ WpeComparisonError errors[128];
  errors[threadIdx.x] = error;
  __syncthreads();
  for (int stride = 64; stride; stride /= 2) {
    if (threadIdx.x < stride)
      errors[threadIdx.x] = wpe_merge_error(errors[threadIdx.x], errors[threadIdx.x + stride]);
    __syncthreads();
  }
  if (threadIdx.x == 0) result[property] = errors[0];
}

// Compare each real trajectory against a fresh ordinary WPE context.
void Force::check_wpe_batch(WpeBatchBuffers& buffers, const int real_lanes, const int n, const char* mode)
{
  struct Reference {
    GPU_Vector<double> pe, force, virial;
    Reference(int n) : pe(n, 0.0), force(3 * n, 0.0), virial(9 * n, 0.0) {}
  };
  std::vector<std::unique_ptr<Reference>> references;
  std::vector<WpeBatchPointers> pointers;
  for (int b = 0; b < real_lanes; ++b) {
    auto& lane = *buffers.lanes[b];
    std::unique_ptr<Reference> reference(new Reference(n));
    WpePotential single(batch_model_file_.c_str(), n);
    single.activate_wpe_stage(batch_reference_stage_);
    CHECK(gpuDeviceSynchronize());
    single.compute(lane.box, buffers.shared_type, lane.position,
      reference->pe, reference->force, reference->virial);
    CHECK(gpuDeviceSynchronize());
    pointers.push_back({nullptr, reference->pe.data(), reference->force.data(), reference->virial.data()});
    references.push_back(std::move(reference));
  }
  GPU_Vector<WpeBatchPointers> reference_pointers(real_lanes);
  reference_pointers.copy_from_host(pointers.data());
  const int blocks = static_cast<int>(std::min(64ULL, (9ULL * n + 127) / 128));
  GPU_Vector<WpeComparisonError> partial(3 * real_lanes * blocks), result(3);
  wpe_compare_blocks<<<dim3(blocks, 3, real_lanes), 128>>>(
    n, blocks, buffers.pointers.data(), reference_pointers.data(), partial.data());
  GPU_CHECK_KERNEL
  wpe_compare_finish<<<3, 128>>>(real_lanes * blocks, partial.data(), result.data());
  GPU_CHECK_KERNEL
  WpeComparisonError errors[3];
  result.copy_to_host(errors);
  FILE* diagnostics = batch_diagnostics_file();
  fprintf(diagnostics, "%s WPE comparison at force evaluation %llu (%d trajectories; relative denominator max(|single|, 1e-3)):\n",
    mode, wpe_batch_evaluations_, real_lanes);
  const char* names[] = {"force", "potential", "atomic virial"};
  for (int i = 0; i < 3; ++i)
    fprintf(diagnostics, "  %s: max absolute %.6g, max relative %.6g%s\n", names[i],
      errors[i].absolute, errors[i].relative, errors[i].first != ULLONG_MAX ? " (FAIL)" : "");
  if (errors[0].first != ULLONG_MAX || errors[1].first != ULLONG_MAX || errors[2].first != ULLONG_MAX) {
    fflush(diagnostics);
    for (int i = 0; i < 3; ++i)
      if (errors[i].first != ULLONG_MAX) {
        const size_t length = (i == 0 ? 3 : i == 1 ? 1 : 9) * static_cast<size_t>(n);
        const size_t index = errors[i].first % length;
        fprintf(stderr, "batch lane %d, atom %zu, %s component %zu: batched %.10g, single %.10g\n",
          static_cast<int>(errors[i].first / length) + 1, index % n + 1, names[i], index / n,
          errors[i].actual, errors[i].expected);
      }
    fflush(stderr);
    PRINT_INPUT_ERROR("WPE batch and single-cell evaluations disagree.");
  }
  if (wpe_batch_evaluations_ == 1)
    fprintf(diagnostics, "%s: initial WPE force, potential and atomic virial checked for %d trajectories.\n",
      mode, real_lanes);
  fflush(diagnostics);
}

void Force::compute_wpe_batch(
  Box& box, GPU_Vector<double>& position, GPU_Vector<int>& type,
  GPU_Vector<double>& pe, GPU_Vector<double>& force, GPU_Vector<double>& virial)
{
  const int total = type.size(), n = total / box.batch_count;
  if (box.batch_count == 1 && (box.hnemd_batch || !nvt_batch_boxes_.empty() || !wpe_queue_buffers_.lanes.empty())) {
    Box lane_box = box.batch_boxes_host ? box.batch_boxes_host[0] :
      (nvt_batch_boxes_.empty() ? box : nvt_batch_boxes_[0]);
    potentials[0]->compute(lane_box, type, position, pe, force, virial);
    return;
  }
  if (wpe_batch_evaluations_ == 0) {
    resolve_wpe_batch_check_interval(box.hnemd_batch);
    if (box.hnemd_batch) {
      if (wpe_batch_check_interval_ == 0) {
        printf("HNEMD WPE batch cross-checks disabled.\n");
      } else {
        printf("HNEMD WPE batch cross-checks: first evaluation and every %llu evaluations.\n",
          wpe_batch_check_interval_);
      }
    }
  }
  ++wpe_batch_evaluations_;
  const bool compare_batch = wpe_batch_check_interval_ != 0 &&
    (wpe_batch_evaluations_ == 1 ||
     (!box.hnemd_batch && (wpe_batch_evaluations_ == 2 ||
                         wpe_batch_evaluations_ == 11 || wpe_batch_evaluations_ == 101)) ||
     wpe_batch_evaluations_ % wpe_batch_check_interval_ == 0);
  auto& buffers = wpe_queue_buffers_;
  if (buffers.lanes.empty()) {
    std::vector<WpeBatchPointers> pointers;
    buffers.shared_type.resize(n);
    buffers.shared_type.copy_from_device(type.data(), n);
    for (int b = 0; b < wpe_batch_request_count_; ++b) {
      std::unique_ptr<WpeBatchLane> lane(new WpeBatchLane);
      if (!box.hnemd_batch || b < box.batch_count) lane->position.resize(3 * n);
      lane->potential.resize(n);
      lane->force.resize(3 * n);
      lane->virial.resize(9 * n);
      if (!nvt_batch_boxes_.empty()) {
        const int source = b < box.batch_count ? b : box.batch_count - 1;
        lane->box = nvt_batch_boxes_[source];
      } else {
        lane->box = box;
        lane->box.batch_mode = false;
        lane->box.batch_count = 1;
      }
      pointers.push_back({lane->position.data(), lane->potential.data(),
                          lane->force.data(), lane->virial.data()});
      buffers.lanes.push_back(std::move(lane));
    }
    buffers.pointers.resize(wpe_batch_request_count_);
    buffers.pointers.copy_from_host(pointers.data());
  }
  // NVE requests energies on selected steps. Full-current HNEMD needs them every step.
  const bool copy_potential = box.batch_report_energy ||
    (!nvt_batch_boxes_.empty() && box.batch_sample_virial);
  const bool zero_potential = copy_potential || compare_batch;
  const bool zero_virial = box.batch_sample_virial || compare_batch;
  const bool has_pad_lane = wpe_batch_request_count_ > box.batch_count;
  const Box pbc_box = nvt_batch_boxes_.empty() ? box : buffers.lanes[0]->box;
  wpe_batch_pack<<<dim3((n + 127) / 128, box.batch_count), 128>>>(
    n, total, box.batch_count, has_pad_lane, wpe_fused_pbc_, pbc_box,
    zero_potential, zero_virial, position.data(), buffers.pointers.data());
  GPU_CHECK_KERNEL
  const bool separate = !wpe_lane_potentials_.empty();
  for (int b = 0; b < wpe_batch_request_count_; ++b) {
    auto& lane = *buffers.lanes[b];
    auto& lane_position = box.hnemd_batch && b >= box.batch_count ? buffers.lanes[box.batch_count - 1]->position : lane.position;
    Potential& potential = separate && b > 0 ? *wpe_lane_potentials_[b - 1] : *potentials[0];
    if (!separate && nvt_batch_boxes_.empty())
      potential.compute(box, buffers.shared_type, lane_position, lane.potential, lane.force, lane.virial);
    else
      potential.compute(lane.box, buffers.shared_type, lane_position, lane.potential, lane.force, lane.virial);
  }
  if (compare_batch) {
    CHECK(gpuDeviceSynchronize());
    const char* mode = box.hnemd_batch ? "hnemd_batch" : (nvt_batch_boxes_.empty() ? "nve_batch" : "nvt_batch");
    check_wpe_batch(buffers, box.batch_count, n, mode);
  }
  // HNEMD reads the real queue slots directly in the drive, heat and SHC kernels.
  if (box.hnemd_batch) return;
  wpe_batch_unpack<<<dim3((n + 127) / 128, box.batch_count), 128>>>(
    n, total, buffers.pointers.data(), copy_potential, box.batch_sample_virial,
    pe.data(), force.data(), virial.data());
  GPU_CHECK_KERNEL
}
#endif

void Force::compute_potentials(
  const int number_of_atoms,
  Box& box,
  GPU_Vector<double>& position_per_atom,
  GPU_Vector<int>& type,
  const std::vector<Group>& group,
  GPU_Vector<double>& potential_per_atom,
  GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& virial_per_atom)
{
#ifdef GPUMD_WPE_ENABLED
  if (box.batch_mode && !use_native_batch_) {
    compute_wpe_batch(box, position_per_atom, type, potential_per_atom, force_per_atom, virial_per_atom);
    return;
  }
#endif
#ifdef USE_DEEPMD
  if (box.batch_mode) {
    DP* dp = dynamic_cast<DP*>(potentials[0].get());
    if (dp) {
      std::vector<Box> boxes;
      std::vector<int> offsets;
      for (int b = 0; b < box.batch_count; ++b) {
        boxes.push_back(box.batch_boxes_host ? box.batch_boxes_host[b] : box);
        boxes.back().batch_mode = false;
        boxes.back().batch_count = 1;
        offsets.push_back(box.batch_lane_offsets_host ? box.batch_lane_offsets_host[b]
                                                     : b * (number_of_atoms / box.batch_count));
      }
      offsets.push_back(number_of_atoms);
      const bool ok = deepmd_batch_
        ? dp->compute_frame_batch(boxes, offsets, type, position_per_atom,
                                  potential_per_atom, force_per_atom, virial_per_atom)
        : dp->compute_frame_reference(boxes, offsets, type, position_per_atom,
                                      potential_per_atom, force_per_atom, virial_per_atom);
      if (!ok)
        PRINT_INPUT_ERROR("DeepMD model does not support the selected frame evaluation for this input.");
      return;
    }
  }
#endif
  if (multiple_potentials_mode_.compare("observe") == 0) {
    // If observing, calculate using main potential only
    compute_single_potential(
      *potentials[0],
      box,
      position_per_atom,
      type,
      group,
      potential_per_atom,
      force_per_atom,
      virial_per_atom);
  } else if (multiple_potentials_mode_.compare("average") == 0) {
    // Calculate average potential, force and virial per atom.
    for (int i = 0; i < potentials.size(); i++) {
      // potential->compute automatically adds the properties
      compute_single_potential(
        *potentials[i],
        box,
        position_per_atom,
        type,
        group,
        potential_per_atom,
        force_per_atom,
        virial_per_atom);
    }
    // Compute average and copy properties back into original vectors.
    gpu_average_properties<<<(number_of_atoms - 1) / 128 + 1, 128>>>(
      number_of_atoms,
      potential_per_atom.data(),
      force_per_atom.data(),
      virial_per_atom.data(),
      (double)potentials.size());
    GPU_CHECK_KERNEL
  } else {
    PRINT_INPUT_ERROR("Invalid mode for multiple potentials.\n");
  }
}

void Force::compute(
  Box& box,
  GPU_Vector<double>& position_per_atom,
  GPU_Vector<int>& type,
  const std::vector<Group>& group,
  GPU_Vector<double>& potential_per_atom,
  GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& virial_per_atom)
{
  const int number_of_atoms = type.size();
  prepare_compute(
    number_of_atoms,
    box,
    position_per_atom,
    potential_per_atom,
    force_per_atom,
    virial_per_atom,
    nullptr);
  compute_potentials(
    number_of_atoms,
    box,
    position_per_atom,
    type,
    group,
    potential_per_atom,
    force_per_atom,
    virial_per_atom);

}

void Force::compute(
  Box& box,
  GPU_Vector<double>& position_per_atom,
  GPU_Vector<int>& type,
  const std::vector<Group>& group,
  GPU_Vector<double>& potential_per_atom,
  GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& virial_per_atom,
  GPU_Vector<double>& velocity_per_atom,
  GPU_Vector<double>& mass_per_atom,
  int* position_image,
  OhWall* oh_wall)
{
  const int number_of_atoms = type.size();
  prepare_compute(
    number_of_atoms,
    box,
    position_per_atom,
    potential_per_atom,
    force_per_atom,
    virial_per_atom,
    position_image);
  compute_potentials(
    number_of_atoms,
    box,
    position_per_atom,
    type,
    group,
    potential_per_atom,
    force_per_atom,
    virial_per_atom);

  if (oh_wall) {
    const int* nn = nullptr;
    const int* nl = nullptr;
    const auto* wpe = box.hnemd_batch ? hnemd_wpe_lanes() : nullptr;
    if (box.native_force_batch && !box.npt_batch && !wpe && get_number_of_potentials() == 1) {
      if (auto* nep = dynamic_cast<NEP_Charge*>(&get_potential(0))) {
        const double cutoff = nep->hopping_cutoff(0, 0);
        bool large = cutoff > 1.71;
        for (int b = 0; b < box.batch_count && large; ++b) {
          const Box& cell = get_lane_box_host(box, b);
          const double volume = cell.get_volume();
          large = cell.pbc_x && cell.pbc_y && cell.pbc_z;
          for (int d = 0; d < 3 && large; ++d)
            large = volume / cell.get_area(d) > 2.5 * (cutoff + 1.0);
        }
        if (large && nep->nep_data.NN_radial.size() == static_cast<size_t>(number_of_atoms)) {
          nn = nep->nep_data.NN_radial.data();
          nl = nep->nep_data.NL_radial.data();
        }
      }
    }
    oh_wall->apply(box, position_per_atom, potential_per_atom, force_per_atom, virial_per_atom,
      wpe, nn, nl);
  }

}
