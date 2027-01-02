#include "ensemble_heat_profile.cuh"
#include <random>
#include "svr_utilities.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/read_file.cuh"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>

namespace {

static __global__ void hp_init_rng(gpurandState* states, int count, unsigned long long seed)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) gpurand_init(seed, i, 0, &states[i]);
}

static __global__ void hp_init_velocities(
  int N, bool initialize, double mvx, double mvy, double mvz,
  const double* mass, const double* target_T, gpurandState* rng,
  double* vx, double* vy, double* vz)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  const double T = target_T[i];
  if (T < 0.0) {
    vx[i] = T == -2.0 ? mvx : 0.0;
    vy[i] = T == -2.0 ? mvy : 0.0;
    vz[i] = T == -2.0 ? mvz : 0.0;
    return;
  }
  if (T == 0.0 || !initialize) return;
  const double sigma = sqrt(K_B * T / mass[i]);
  gpurandState state = rng[i];
  vx[i] = sigma * gpurand_normal_double(&state);
  vy[i] = sigma * gpurand_normal_double(&state);
  vz[i] = sigma * gpurand_normal_double(&state);
  rng[i] = state;
}

static __global__ void hp_sum_momentum(
  int N, const double* mass, const double* target_T,
  const double* vx, const double* vy, const double* vz,
  double* out)
{
  __shared__ double sh[4][128];
  double m = 0.0, px = 0.0, py = 0.0, pz = 0.0;
  for (int i = threadIdx.x; i < N; i += blockDim.x) {
    if (target_T[i] > 0.0) {
      const double mi = mass[i];
      m += mi;
      px += mi * vx[i];
      py += mi * vy[i];
      pz += mi * vz[i];
    }
  }
  sh[0][threadIdx.x] = m;
  sh[1][threadIdx.x] = px;
  sh[2][threadIdx.x] = py;
  sh[3][threadIdx.x] = pz;
  __syncthreads();
  for (int s = 64; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      for (int c = 0; c < 4; ++c) sh[c][threadIdx.x] += sh[c][threadIdx.x + s];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0 && sh[0][0] > 0.0) {
    out[0] = sh[1][0] / sh[0][0];
    out[1] = sh[2][0] / sh[0][0];
    out[2] = sh[3][0] / sh[0][0];
  }
}

static __global__ void hp_remove_momentum(
  int N, const double* target_T, const double* vcom,
  double* vx, double* vy, double* vz)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N || target_T[i] <= 0.0) return;
  vx[i] -= vcom[0];
  vy[i] -= vcom[1];
  vz[i] -= vcom[2];
}

static __global__ void hp_lan_step1(
  int N, double dt, double c1, double k_b_fac,
  const double* mass, const double* target_T, gpurandState* rng,
  const double* fx, const double* fy, const double* fz,
  double* x, double* y, double* z,
  double* vx, double* vy, double* vz)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  const double T = target_T[i];
  if (T < 0.0) {
    if (T == -2.0) { x[i] += vx[i] * dt; y[i] += vy[i] * dt; z[i] += vz[i] * dt; }
    return;
  }
  const double inv_m = 1.0 / mass[i];
  const double half_dt = 0.5 * dt;
  double vxi = vx[i] + fx[i] * inv_m * half_dt;
  double vyi = vy[i] + fy[i] * inv_m * half_dt;
  double vzi = vz[i] + fz[i] * inv_m * half_dt;
  if (T > 0.0) {
    const double c2 = sqrt(k_b_fac * T * inv_m);
    gpurandState state = rng[i];
    vxi = c1 * vxi + c2 * gpurand_normal_double(&state);
    vyi = c1 * vyi + c2 * gpurand_normal_double(&state);
    vzi = c1 * vzi + c2 * gpurand_normal_double(&state);
    rng[i] = state;
  }
  vx[i] = vxi;
  vy[i] = vyi;
  vz[i] = vzi;
  x[i] += vxi * dt;
  y[i] += vyi * dt;
  z[i] += vzi * dt;
}

static __global__ void hp_lan_step2(
  int N, double dt, double c1, double k_b_fac,
  const double* mass, const double* target_T, gpurandState* rng,
  const double* fx, const double* fy, const double* fz,
  double* vx, double* vy, double* vz)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  const double T = target_T[i];
  if (T < 0.0) return;
  const double inv_m = 1.0 / mass[i];
  const double half_dt = 0.5 * dt;
  double vxi = vx[i];
  double vyi = vy[i];
  double vzi = vz[i];
  if (T > 0.0) {
    const double c2 = sqrt(k_b_fac * T * inv_m);
    gpurandState state = rng[i];
    vxi = c1 * vxi + c2 * gpurand_normal_double(&state);
    vyi = c1 * vyi + c2 * gpurand_normal_double(&state);
    vzi = c1 * vzi + c2 * gpurand_normal_double(&state);
    rng[i] = state;
  }
  vx[i] = vxi + fx[i] * inv_m * half_dt;
  vy[i] = vyi + fy[i] * inv_m * half_dt;
  vz[i] = vzi + fz[i] * inv_m * half_dt;
}

static __global__ void hp_verlet_step1(
  int N, double dt, const double* mass, const double* target_T,
  const double* fx, const double* fy, const double* fz,
  double* x, double* y, double* z,
  double* vx, double* vy, double* vz)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  if (target_T[i] < 0.0) {
    if (target_T[i] == -2.0) { x[i] += vx[i] * dt; y[i] += vy[i] * dt; z[i] += vz[i] * dt; }
    return;
  }
  const double inv_m = 1.0 / mass[i];
  const double half_dt = 0.5 * dt;
  const double vxi = vx[i] + fx[i] * inv_m * half_dt;
  const double vyi = vy[i] + fy[i] * inv_m * half_dt;
  const double vzi = vz[i] + fz[i] * inv_m * half_dt;
  vx[i] = vxi; vy[i] = vyi; vz[i] = vzi;
  x[i] += vxi * dt; y[i] += vyi * dt; z[i] += vzi * dt;
}

static __global__ void hp_verlet_step2(
  int N, double dt, const double* mass, const double* target_T,
  const double* fx, const double* fy, const double* fz,
  double* vx, double* vy, double* vz)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N || target_T[i] < 0.0) return;
  const double inv_m = 1.0 / mass[i];
  const double half_dt = 0.5 * dt;
  vx[i] += fx[i] * inv_m * half_dt;
  vy[i] += fy[i] * inv_m * half_dt;
  vz[i] += fz[i] * inv_m * half_dt;
}

__device__ double hp_gamma_dev(double alpha, gpurandState* state)
{
  if (alpha <= 0.0) return 0.0;
  if (alpha < 1.0) {
    const double u = fmax(gpurand_uniform_double(state), 1e-30);
    return hp_gamma_dev(alpha + 1.0, state) * pow(u, 1.0 / alpha);
  }
  const double d = alpha - 1.0 / 3.0;
  const double c = 1.0 / sqrt(9.0 * d);
  for (;;) {
    double x, v;
    do {
      x = gpurand_normal_double(state);
      v = 1.0 + c * x;
    } while (v <= 0.0);
    v = v * v * v;
    const double u = gpurand_uniform_double(state);
    if (u < 1.0 - 0.0331 * (x * x) * (x * x)) return d * v;
    if (log(fmax(u, 1e-30)) < 0.5 * x * x + d * (1.0 - v + log(v))) return d * v;
  }
}

static __global__ void hp_csvr_factors(
  int num_bins, int stride, bool remove_drift, double tau_steps,
  const int* offsets, const int* atom_ids, const double* bin_T,
  const double* mass, const double* vx, const double* vy, const double* vz,
  gpurandState* rng, double* alphas, double* vcoms)
{
  const int b = blockIdx.x;
  if (b >= num_bins) return;
  const int begin = offsets[b];
  const int end = offsets[b + 1];
  const int count = end - begin;
  if (count <= 0) {
    if (threadIdx.x == 0) {
      alphas[b] = 1.0;
      if (remove_drift) { vcoms[3 * b] = vcoms[3 * b + 1] = vcoms[3 * b + 2] = 0.0; }
    }
    return;
  }
  double m_sum = 0.0, px = 0.0, py = 0.0, pz = 0.0, ke = 0.0;
  for (int k = begin + threadIdx.x; k < end; k += blockDim.x) {
    const int i = atom_ids[k];
    const double mi = mass[i];
    const double x = vx[i], y = vy[i], z = vz[i];
    ke += 0.5 * mi * (x * x + y * y + z * z);
    if (remove_drift) {
      m_sum += mi;
      px += mi * x; py += mi * y; pz += mi * z;
    }
  }
  (void)stride;
  __shared__ double sh[5][128];
  const int t = threadIdx.x;
  sh[0][t] = ke; sh[1][t] = m_sum; sh[2][t] = px; sh[3][t] = py; sh[4][t] = pz;
  __syncthreads();
  for (int s = 64; s > 0; s >>= 1) {
    if (t < s) {
      for (int c = 0; c < (remove_drift ? 5 : 1); ++c) sh[c][t] += sh[c][t + s];
    }
    __syncthreads();
  }
  if (t == 0) {
    double vcx = 0.0, vcy = 0.0, vcz = 0.0;
    double kk = sh[0][0];
    if (remove_drift && sh[1][0] > 0.0) {
      vcx = sh[2][0] / sh[1][0];
      vcy = sh[3][0] / sh[1][0];
      vcz = sh[4][0] / sh[1][0];
      const double ke_com = 0.5 * sh[1][0] * (vcx * vcx + vcy * vcy + vcz * vcz);
      kk = fmax(0.0, kk - ke_com);
      vcoms[3 * b] = vcx; vcoms[3 * b + 1] = vcy; vcoms[3 * b + 2] = vcz;
    }
    const int ndeg = remove_drift ? (3 * count - 3) : (3 * count);
    const double T = bin_T[b];
    if (ndeg <= 0 || T <= 0.0 || kk <= 0.0) {
      alphas[b] = 1.0;
      return;
    }
    gpurandState state = rng[b];
    const double rr = gpurand_normal_double(&state);
    double noise = 0.0;
    if (ndeg > 1) {
      const double half_nn = 0.5 * (ndeg - 1);
      noise = 2.0 * hp_gamma_dev(half_nn, &state);
    }
    rng[b] = state;
    const double sigma = 0.5 * ndeg * K_B * T;
    const double k_new = resampled_energy(kk, sigma, ndeg, tau_steps, rr, noise);
    alphas[b] = (k_new > 0.0 && kk > 0.0) ? sqrt(k_new / kk) : 1.0;
  }
}

static __global__ void hp_csvr_apply(
  int num_bins, bool remove_drift,
  const int* offsets, const int* atom_ids,
  const double* alphas, const double* vcoms,
  double* vx, double* vy, double* vz)
{
  const int b = blockIdx.x;
  if (b >= num_bins) return;
  const double alpha = alphas[b];
  const double vcx = remove_drift ? vcoms[3 * b] : 0.0;
  const double vcy = remove_drift ? vcoms[3 * b + 1] : 0.0;
  const double vcz = remove_drift ? vcoms[3 * b + 2] : 0.0;
  for (int k = offsets[b] + threadIdx.x; k < offsets[b + 1]; k += blockDim.x) {
    const int i = atom_ids[k];
    vx[i] = vcx + alpha * (vx[i] - vcx);
    vy[i] = vcy + alpha * (vy[i] - vcy);
    vz[i] = vcz + alpha * (vz[i] - vcz);
  }
}

} // namespace

Ensemble_HeatProfile::Ensemble_HeatProfile(const std::vector<std::string>& tokens)
{
  type = EnsembleType::HEAT_PROFILE;
  if (tokens.size() < 6) {
    PRINT_INPUT_ERROR("Use: ensemble heat_profile lan|csvr <tau_steps> file <path>|linear <z_lo> <T_lo> <z_hi> <T_hi> [jump <z_if> <T_lo> <T_hi>] [axis x|y|z] [bins N] [seed S] [init_vel 0|1] [remove_drift 0|1].");
  }
  if (tokens[2] == "lan") mode_ = Mode::LAN;
  else if (tokens[2] == "csvr") mode_ = Mode::CSVR;
  else { PRINT_INPUT_ERROR("heat_profile mode must be 'lan' or 'csvr'."); }

  tau_steps_ = get_double_from_token(tokens[3], __FILE__, __LINE__);
  if (!(tau_steps_ > 0.0) || !std::isfinite(tau_steps_)) {
    PRINT_INPUT_ERROR("heat_profile tau_steps must be positive.");
  }

  bool drift_specified = false;
  size_t idx = 4;
  if (tokens[idx] == "file") {
    if (idx + 1 >= tokens.size()) { PRINT_INPUT_ERROR("heat_profile file requires a path."); }
    use_file_ = true;
    profile_file_ = tokens[idx + 1];
    idx += 2;
    load_profile_file();
  } else if (tokens[idx] == "linear") {
    if (idx + 4 >= tokens.size()) { PRINT_INPUT_ERROR("heat_profile linear requires z_lo T_lo z_hi T_hi."); }
    z_lo_ = get_double_from_token(tokens[idx + 1], __FILE__, __LINE__);
    T_lo_ = get_double_from_token(tokens[idx + 2], __FILE__, __LINE__);
    z_hi_ = get_double_from_token(tokens[idx + 3], __FILE__, __LINE__);
    T_hi_ = get_double_from_token(tokens[idx + 4], __FILE__, __LINE__);
    if (!(z_hi_ > z_lo_) || !(T_lo_ > 0.0) || !(T_hi_ > 0.0)) {
      PRINT_INPUT_ERROR("Invalid heat_profile linear range or temperatures.");
    }
    idx += 5;
  } else {
    PRINT_INPUT_ERROR("heat_profile requires 'file' or 'linear' profile specification.");
  }

  while (idx < tokens.size()) {
    const std::string& key = tokens[idx];
    if (key == "jump") {
      if (idx + 3 >= tokens.size()) { PRINT_INPUT_ERROR("heat_profile jump requires z_if T_if_lo T_if_hi."); }
      has_jump_ = true;
      z_if_ = get_double_from_token(tokens[idx + 1], __FILE__, __LINE__);
      T_if_lo_ = get_double_from_token(tokens[idx + 2], __FILE__, __LINE__);
      T_if_hi_ = get_double_from_token(tokens[idx + 3], __FILE__, __LINE__);
      if (use_file_ || !(z_lo_ < z_if_ && z_if_ < z_hi_))
        PRINT_INPUT_ERROR("heat_profile jump requires a position inside the linear profile.");
      if (!(T_if_lo_ > 0.0) || !(T_if_hi_ > 0.0)) { PRINT_INPUT_ERROR("Invalid jump temperatures."); }
      idx += 4;
    } else if (key == "axis") {
      if (idx + 1 >= tokens.size()) { PRINT_INPUT_ERROR("heat_profile axis requires x|y|z."); }
      if (tokens[idx + 1] == "x") axis_ = 0;
      else if (tokens[idx + 1] == "y") axis_ = 1;
      else if (tokens[idx + 1] == "z") axis_ = 2;
      else { PRINT_INPUT_ERROR("heat_profile axis must be x, y, or z."); }
      idx += 2;
    } else if (key == "bins") {
      if (idx + 1 >= tokens.size()) { PRINT_INPUT_ERROR("heat_profile bins requires an integer."); }
      bins_ = get_int_from_token(tokens[idx + 1], __FILE__, __LINE__);
      if (bins_ <= 0) { PRINT_INPUT_ERROR("heat_profile bins must be positive."); }
      idx += 2;
    } else if (key == "seed") {
      if (idx + 1 >= tokens.size()) { PRINT_INPUT_ERROR("heat_profile seed requires an integer."); }
      seed_ = get_int_from_token(tokens[idx + 1], __FILE__, __LINE__);
      idx += 2;
    } else if (key == "init_vel") {
      if (idx + 1 >= tokens.size()) { PRINT_INPUT_ERROR("heat_profile init_vel requires 0|1."); }
      const int value = get_int_from_token(tokens[idx + 1], __FILE__, __LINE__);
      if (value != 0 && value != 1) PRINT_INPUT_ERROR("heat_profile init_vel requires 0|1.");
      init_vel_ = value != 0;
      idx += 2;
    } else if (key == "remove_drift") {
      if (idx + 1 >= tokens.size()) { PRINT_INPUT_ERROR("heat_profile remove_drift requires 0|1."); }
      const int value = get_int_from_token(tokens[idx + 1], __FILE__, __LINE__);
      if (value != 0 && value != 1) PRINT_INPUT_ERROR("heat_profile remove_drift requires 0|1.");
      remove_drift_ = value != 0;
      drift_specified = true;
      idx += 2;
    } else {
      PRINT_INPUT_ERROR("Unknown heat_profile option.");
    }
  }
  if (mode_ == Mode::LAN && !drift_specified) remove_drift_ = true;
  if (mode_ == Mode::LAN && drift_specified && !init_vel_)
    PRINT_INPUT_ERROR("heat_profile lan remove_drift requires init_vel 1.");
  printf("Use heat_profile (%s) thermostat: tau=%.2f steps, axis=%c.\n",
         mode_ == Mode::LAN ? "lan" : "csvr", tau_steps_, "xyz"[axis_]);
}

void Ensemble_HeatProfile::load_profile_file()
{
  std::ifstream in(profile_file_);
  if (!in.good()) PRINT_INPUT_ERROR("Cannot open heat_profile file.");
  std::string line;
  while (std::getline(in, line)) {
    std::istringstream ss(line.substr(0, line.find('#')));
    std::vector<double> vals;
    double v;
    while (ss >> v) vals.push_back(v);
    if (ss.fail() && !ss.eof()) PRINT_INPUT_ERROR("Invalid heat_profile file value.");
    if (vals.empty()) continue;
    for (double value : vals) if (!std::isfinite(value)) PRINT_INPUT_ERROR("Invalid heat_profile file value.");
    if (vals.size() == 3) {
      if (!(vals[1] > vals[0]) || !(vals[2] > 0.0)) PRINT_INPUT_ERROR("Invalid heat_profile bin row.");
      file_bins_.push_back({vals[0], vals[1], vals[2]});
    } else if (vals.size() == 2) {
      if (!(vals[1] > 0.0)) PRINT_INPUT_ERROR("Invalid heat_profile knot row.");
      file_knots_.push_back({vals[0], vals[1]});
    } else {
      PRINT_INPUT_ERROR("heat_profile file rows must have 2 (z T) or 3 (z_lo z_hi T) columns.");
    }
  }
  if (file_bins_.empty() && file_knots_.size() < 2) {
    PRINT_INPUT_ERROR("heat_profile file needs at least 1 bin or 2 knots.");
  }
  if (!file_bins_.empty() && !file_knots_.empty()) {
    PRINT_INPUT_ERROR("Do not mix 2-column and 3-column rows in heat_profile file.");
  }
  for (size_t i = 1; i < file_bins_.size(); ++i)
    if (file_bins_[i].lo != file_bins_[i - 1].hi)
      PRINT_INPUT_ERROR("heat_profile bins must be ordered and contiguous.");
  if (!file_knots_.empty() && !(file_knots_.front().z < file_knots_.back().z))
    PRINT_INPUT_ERROR("heat_profile knots require a nonzero range.");
  for (size_t i = 1; i < file_knots_.size(); ++i)
    if (file_knots_[i].z < file_knots_[i - 1].z ||
        (i >= 2 && file_knots_[i].z == file_knots_[i - 1].z && file_knots_[i].z == file_knots_[i - 2].z))
      PRINT_INPUT_ERROR("heat_profile knots must be ordered, with at most two at a jump.");
}

double Ensemble_HeatProfile::eval_target_T(double z) const
{
  if (use_file_) {
    if (!file_bins_.empty()) {
      for (const auto& b : file_bins_) {
        if (z >= b.lo && z < b.hi) return b.T;
      }
      if (z < file_bins_.front().lo) return file_bins_.front().T;
      return file_bins_.back().T;
    }
    if (z <= file_knots_.front().z) return file_knots_.front().T;
    if (z >= file_knots_.back().z) return file_knots_.back().T;
    for (size_t i = 0; i + 1 < file_knots_.size(); ++i) {
      const auto& a = file_knots_[i];
      const auto& b = file_knots_[i + 1];
      if (z >= a.z && z < b.z) {
        const double span = b.z - a.z;
        if (span <= 0.0) return b.T;
        return a.T + (b.T - a.T) * ((z - a.z) / span);
      }
    }
    return file_knots_.back().T;
  }
  if (has_jump_) {
    if (z < z_if_) {
      if (z <= z_lo_) return T_lo_;
      const double denom = std::max(1e-12, z_if_ - z_lo_);
      return T_lo_ + (T_if_lo_ - T_lo_) * ((z - z_lo_) / denom);
    } else {
      if (z >= z_hi_) return T_hi_;
      const double denom = std::max(1e-12, z_hi_ - z_if_);
      return T_if_hi_ + (T_hi_ - T_if_hi_) * ((z - z_if_) / denom);
    }
  }
  if (z <= z_lo_) return T_lo_;
  if (z >= z_hi_) return T_hi_;
  return T_lo_ + (T_hi_ - T_lo_) * ((z - z_lo_) / (z_hi_ - z_lo_));
}

void Ensemble_HeatProfile::initialize_run(
  const double /*time_step*/,
  Atom& atom,
  Box& box,
  const std::vector<Group>& group)
{
  const int N = atom.number_of_atoms;
  std::vector<double> coords(N);
  atom.position_per_atom.copy_to_host(coords.data(), N, static_cast<size_t>(axis_) * N);
  const double L = box.cpu_h[4 * axis_];
  const int pbc = axis_ == 0 ? box.pbc_x : (axis_ == 1 ? box.pbc_y : box.pbc_z);

  std::vector<double> h_T(N, 0.0);
  for (int i = 0; i < N; ++i) {
    bool is_fixed = (fixed_group >= 0 && group[fixed_grouping_method].cpu_label[i] == fixed_group);
    bool is_moving = (move_group >= 0 && group[move_grouping_method].cpu_label[i] == move_group);
    if (is_fixed || is_moving) {
      h_T[i] = is_moving ? -2.0 : -1.0;
      continue;
    }
    double z = coords[i];
    if (pbc && L > 0.0) z -= std::floor(z / L) * L;
    h_T[i] = eval_target_T(z);
  }
  gpu_target_T_.resize(N);
  gpu_target_T_.copy_from_host(h_T.data());

  if (mode_ == Mode::LAN || init_vel_) {
    gpu_atom_rng_.resize(N);
    hp_init_rng<<<(N + 127) / 128, 128>>>(gpu_atom_rng_.data(), N, static_cast<unsigned long long>(seed_));
    GPU_CHECK_KERNEL
  }
  if (init_vel_ || fixed_group >= 0) {
      hp_init_velocities<<<(N + 127) / 128, 128>>>(
        N, init_vel_, move_group >= 0 ? move_velocity[0] : 0.0,
        move_group >= 0 ? move_velocity[1] : 0.0, move_group >= 0 ? move_velocity[2] : 0.0, atom.mass.data(), gpu_target_T_.data(), gpu_atom_rng_.data(),
        atom.velocity_per_atom.data(),
        atom.velocity_per_atom.data() + N,
        atom.velocity_per_atom.data() + 2 * N);
      GPU_CHECK_KERNEL
      if (init_vel_ && remove_drift_) {
      GPU_Vector<double> vcom(3, 0.0);
      hp_sum_momentum<<<1, 128>>>(
        N, atom.mass.data(), gpu_target_T_.data(),
        atom.velocity_per_atom.data(),
        atom.velocity_per_atom.data() + N,
        atom.velocity_per_atom.data() + 2 * N,
        vcom.data());
      GPU_CHECK_KERNEL
      hp_remove_momentum<<<(N + 127) / 128, 128>>>(
        N, gpu_target_T_.data(), vcom.data(),
        atom.velocity_per_atom.data(),
        atom.velocity_per_atom.data() + N,
        atom.velocity_per_atom.data() + 2 * N);
      GPU_CHECK_KERNEL
      }
  }
  if (mode_ == Mode::CSVR) {
    // Build spatial bins for CSVR
    std::vector<BinSpec> specs;
    if (use_file_ && !file_bins_.empty()) {
      specs = file_bins_;
    } else {
      const double lo = use_file_ ? file_knots_.front().z : z_lo_;
      const double hi = use_file_ ? file_knots_.back().z : z_hi_;
      const double dz = (hi - lo) / bins_;
      for (int b = 0; b < bins_; ++b) {
        const double blo = lo + b * dz;
        const double bhi = (b + 1 == bins_) ? hi : (lo + (b + 1) * dz);
        const double mid = 0.5 * (blo + bhi);
        if (has_jump_ && z_if_ > blo && z_if_ < bhi) {
          specs.push_back({blo, z_if_, eval_target_T(0.5 * (blo + z_if_))});
          specs.push_back({z_if_, bhi, eval_target_T(0.5 * (z_if_ + bhi))});
        } else {
          specs.push_back({blo, bhi, eval_target_T(mid)});
        }
      }
    }
    num_bins_ = static_cast<int>(specs.size());
    std::vector<std::vector<int>> lists(num_bins_);
    for (int i = 0; i < N; ++i) {
      if (h_T[i] <= 0.0) continue;
      double z = coords[i];
      if (pbc && L > 0.0) z -= std::floor(z / L) * L;
      int chosen = -1;
      for (int b = 0; b < num_bins_; ++b) {
        if (z >= specs[b].lo && z < specs[b].hi) { chosen = b; break; }
      }
      if (chosen < 0) {
        if (z < specs.front().lo) chosen = 0;
        else chosen = num_bins_ - 1;
      }
      lists[chosen].push_back(i);
    }
    std::vector<int> h_offsets{0}, h_atoms;
    std::vector<double> h_bin_T(num_bins_);
    for (int b = 0; b < num_bins_; ++b) {
      h_atoms.insert(h_atoms.end(), lists[b].begin(), lists[b].end());
      h_offsets.push_back(static_cast<int>(h_atoms.size()));
      h_bin_T[b] = specs[b].T;
    }
    active_atoms_ = static_cast<int>(h_atoms.size());
    gpu_bin_offsets_.resize(h_offsets.size());
    gpu_bin_offsets_.copy_from_host(h_offsets.data());
    gpu_bin_atoms_.resize(std::max(1, active_atoms_));
    if (active_atoms_ > 0) gpu_bin_atoms_.copy_from_host(h_atoms.data());
    gpu_bin_T_.resize(num_bins_);
    gpu_bin_T_.copy_from_host(h_bin_T.data());
    gpu_bin_alpha_.resize(num_bins_, 1.0);
    gpu_bin_vcom_.resize(3 * num_bins_, 0.0);
    gpu_bin_rng_.resize(num_bins_);
    hp_init_rng<<<(num_bins_ + 127) / 128, 128>>>(gpu_bin_rng_.data(), num_bins_, static_cast<unsigned long long>(seed_));
    GPU_CHECK_KERNEL
  }
  initialized_ = true;
}

void Ensemble_HeatProfile::compute1(
  const double time_step,
  const int /*step*/,
  const int /*number_of_steps*/,
  const std::vector<Group>& /*group*/,
  Box& /*box*/,
  Atom& atom,
  GPU_Vector<double>& /*thermo*/)
{
  const int N = atom.number_of_atoms;
  const int blocks = (N + 127) / 128;
  if (mode_ == Mode::LAN) {
    const double c1 = std::exp(-0.5 / tau_steps_);
    const double k_b_fac = (1.0 - c1 * c1) * K_B;
    hp_lan_step1<<<blocks, 128>>>(
      N, time_step, c1, k_b_fac, atom.mass.data(), gpu_target_T_.data(), gpu_atom_rng_.data(),
      atom.force_per_atom.data(), atom.force_per_atom.data() + N, atom.force_per_atom.data() + 2 * N,
      atom.position_per_atom.data(), atom.position_per_atom.data() + N, atom.position_per_atom.data() + 2 * N,
      atom.velocity_per_atom.data(), atom.velocity_per_atom.data() + N, atom.velocity_per_atom.data() + 2 * N);
  } else {
    hp_verlet_step1<<<blocks, 128>>>(
      N, time_step, atom.mass.data(), gpu_target_T_.data(),
      atom.force_per_atom.data(), atom.force_per_atom.data() + N, atom.force_per_atom.data() + 2 * N,
      atom.position_per_atom.data(), atom.position_per_atom.data() + N, atom.position_per_atom.data() + 2 * N,
      atom.velocity_per_atom.data(), atom.velocity_per_atom.data() + N, atom.velocity_per_atom.data() + 2 * N);
  }
  GPU_CHECK_KERNEL
}

void Ensemble_HeatProfile::compute2(
  const double time_step,
  const int /*step*/,
  const int /*number_of_steps*/,
  const std::vector<Group>& /*group*/,
  Box& /*box*/,
  Atom& atom,
  GPU_Vector<double>& /*thermo*/,
  Force& /*force*/)
{
  const int N = atom.number_of_atoms;
  const int blocks = (N + 127) / 128;
  if (mode_ == Mode::LAN) {
    const double c1 = std::exp(-0.5 / tau_steps_);
    const double k_b_fac = (1.0 - c1 * c1) * K_B;
    hp_lan_step2<<<blocks, 128>>>(
      N, time_step, c1, k_b_fac, atom.mass.data(), gpu_target_T_.data(), gpu_atom_rng_.data(),
      atom.force_per_atom.data(), atom.force_per_atom.data() + N, atom.force_per_atom.data() + 2 * N,
      atom.velocity_per_atom.data(), atom.velocity_per_atom.data() + N, atom.velocity_per_atom.data() + 2 * N);
    GPU_CHECK_KERNEL
  } else {
    hp_verlet_step2<<<blocks, 128>>>(
      N, time_step, atom.mass.data(), gpu_target_T_.data(),
      atom.force_per_atom.data(), atom.force_per_atom.data() + N, atom.force_per_atom.data() + 2 * N,
      atom.velocity_per_atom.data(), atom.velocity_per_atom.data() + N, atom.velocity_per_atom.data() + 2 * N);
    GPU_CHECK_KERNEL
    if (num_bins_ > 0 && active_atoms_ > 0) {
      hp_csvr_factors<<<num_bins_, 128>>>(
        num_bins_, N, remove_drift_, tau_steps_,
        gpu_bin_offsets_.data(), gpu_bin_atoms_.data(), gpu_bin_T_.data(),
        atom.mass.data(),
        atom.velocity_per_atom.data(), atom.velocity_per_atom.data() + N, atom.velocity_per_atom.data() + 2 * N,
        gpu_bin_rng_.data(), gpu_bin_alpha_.data(), gpu_bin_vcom_.data());
      GPU_CHECK_KERNEL
      hp_csvr_apply<<<num_bins_, 128>>>(
        num_bins_, remove_drift_,
        gpu_bin_offsets_.data(), gpu_bin_atoms_.data(),
        gpu_bin_alpha_.data(), gpu_bin_vcom_.data(),
        atom.velocity_per_atom.data(), atom.velocity_per_atom.data() + N, atom.velocity_per_atom.data() + 2 * N);
      GPU_CHECK_KERNEL
    }
  }
}
