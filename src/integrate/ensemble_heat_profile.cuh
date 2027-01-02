#pragma once
#include "ensemble.cuh"
#include "utilities/gpu_vector.cuh"
#include "utilities/gpu_macro.cuh"
#ifdef USE_HIP
#include <hiprand/hiprand_kernel.h>
#else
#include <curand_kernel.h>
#endif
#include <string>
#include <vector>

class Ensemble_HeatProfile : public Ensemble
{
public:
  Ensemble_HeatProfile(const std::vector<std::string>& tokens);
  ~Ensemble_HeatProfile() override = default;

  void initialize_run(
    const double time_step,
    Atom& atom,
    Box& box,
    const std::vector<Group>& group) override;

  void compute1(
    const double time_step,
    const int step,
    const int number_of_steps,
    const std::vector<Group>& group,
    Box& box,
    Atom& atom,
    GPU_Vector<double>& thermo) override;

  void compute2(
    const double time_step,
    const int step,
    const int number_of_steps,
    const std::vector<Group>& group,
    Box& box,
    Atom& atom,
    GPU_Vector<double>& thermo,
    Force& force) override;

private:
  enum class Mode { LAN, CSVR };
  struct BinSpec { double lo, hi, T; };
  struct Knot { double z, T; };

  Mode mode_ = Mode::LAN;
  int axis_ = 2;
  int seed_ = 12345;
  int bins_ = 32;
  bool use_file_ = false;
  bool has_jump_ = false;
  bool init_vel_ = false;
  bool remove_drift_ = false;
  bool initialized_ = false;
  double tau_steps_ = 100.0;
  double z_lo_ = 0.0, T_lo_ = 300.0, z_hi_ = 0.0, T_hi_ = 300.0;
  double z_if_ = 0.0, T_if_lo_ = 300.0, T_if_hi_ = 300.0;
  std::string profile_file_;

  std::vector<BinSpec> file_bins_;
  std::vector<Knot> file_knots_;

  // Per-atom Langevin state
  GPU_Vector<double> gpu_target_T_;
  GPU_Vector<gpurandState> gpu_atom_rng_;

  // Per-bin CSVR state
  int num_bins_ = 0;
  int active_atoms_ = 0;
  GPU_Vector<int> gpu_bin_offsets_;
  GPU_Vector<int> gpu_bin_atoms_;
  GPU_Vector<double> gpu_bin_T_;
  GPU_Vector<double> gpu_bin_alpha_;
  GPU_Vector<double> gpu_bin_vcom_;
  GPU_Vector<gpurandState> gpu_bin_rng_;

  double eval_target_T(double z) const;
  void load_profile_file();
};
