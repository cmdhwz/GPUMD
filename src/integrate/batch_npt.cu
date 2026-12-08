#include "batch_npt.cuh"
#include "batch_barostat.cuh"
#include "ensemble.cuh"
#include "utilities/error.cuh"
#include <algorithm>
#include <cmath>
#include <string>

namespace {
bool valid_cell(const Box& box)
{
  for (int j = 0; j < 18; ++j)
    if (!std::isfinite(box.float_h[j])) return false;
  return std::isfinite(box.thickness_x) && box.thickness_x > 0.0 &&
         std::isfinite(box.thickness_y) && box.thickness_y > 0.0 &&
         std::isfinite(box.thickness_z) && box.thickness_z > 0.0;
}

struct Controls {
  int components;
  bool stochastic;
  double temperature, tau_factor, target[6], coupling[6];
};

__global__ void seed_streams(int lanes, unsigned long long seed, const int* ids, gpurandState* rng)
{
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= lanes) return;
  const unsigned long long base = 2ULL * static_cast<unsigned int>(ids[b]);
  gpurand_init(seed, base, 0, rng + 2*b);
  gpurand_init(seed, base + 1, 0, rng + 2*b + 1);
}

// Marsaglia-Tsang gamma sampler for chi-square(df). Each lane has at least two atoms (df >= 5).
__device__ double chi_square(int df, gpurandState* rng)
{
  const double d = 0.5 * df - 1.0 / 3.0;
  const double c = 1.0 / sqrt(9.0 * d);
  for (;;) {
    const double x = gpurand_normal_double(rng);
    const double w = 1.0 + c * x;
    if (w <= 0.0) continue;
    const double v = w*w*w;
    const double u = gpurand_uniform_double(rng);
    if (log(u) < 0.5*x*x + d*(1.0 - v + log(v))) return 2.0*d*v;
  }
}

__global__ void update_cells(int lanes, const int* offsets, const double* rows, Controls c,
                             const NptPressureRange* pressures, const double* temperatures, double progress,
                             gpurandState* rng, Box* cells, double* scales)
{
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= lanes) return;
  const double* row = rows + 8*b;
  if (temperatures)
    c.temperature = temperatures[2*b] + progress * (temperatures[2*b+1] - temperatures[2*b]);
  double* scale = scales + 10*b;
  Box& cell = cells[b];
  double velocity_scale = 1.0;
  if (c.stochastic) {
    const int dof = 3 * (offsets[b+1] - offsets[b]);
    // Bussi resampling in squared form avoids cancellation at low kinetic energy.
    const double mix = -expm1(-1.0 / c.tau_factor);
    const double sigma = sqrt(mix * c.temperature / (dof * row[0]));
    const double u = sqrt(exp(-1.0 / c.tau_factor)) + sigma * gpurand_normal_double(rng + 2*b);
    velocity_scale = sqrt(u*u + sigma*sigma * chi_square(dof - 1, rng + 2*b));
  } else if (c.tau_factor > 1.0e-5) {
    velocity_scale = sqrt(1.0 + c.tau_factor * (c.temperature / row[0] - 1.0));
  }
  if (!isfinite(velocity_scale)) { cell.cpu_h[0] = nan(""); return; }
  scale[9] = velocity_scale;
  double ramped_target[6];
  const double* target = c.target;
  if (pressures) {
    for (int d = 0; d < c.components; ++d) {
      const double start = pressures[b].start[d];
      ramped_target[d] = start + progress * (pressures[b].stop[d] - start);
    }
    target = ramped_target;
  }
  update_batch_cell(cell, c.components, target, c.coupling, row, c.temperature,
                    c.stochastic ? rng + 2*b + 1 : nullptr, scale);
  const double* g = cell.cpu_h + 9;
  cell.thickness_x = 1.0 / sqrt(g[0]*g[0] + g[1]*g[1] + g[2]*g[2]);
  cell.thickness_y = 1.0 / sqrt(g[3]*g[3] + g[4]*g[4] + g[5]*g[5]);
  cell.thickness_z = 1.0 / sqrt(g[6]*g[6] + g[7]*g[7] + g[8]*g[8]);
}

__global__ void rescale_atoms(int n, const int* lane_id, const double* scales, double* x, double* v)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const double* s = scales + 10 * lane_id[i];
  const double rx = x[i], ry = x[i+n], rz = x[i+2*n];
  for (int d = 0; d < 3; ++d) {
    x[i+d*n] = s[3*d]*rx + s[3*d+1]*ry + s[3*d+2]*rz;
    v[i+d*n] *= s[9];
  }
}
} // namespace

Batch_NPT::Batch_NPT(std::vector<Box>& cells, GPU_Vector<Box>& device_cells,
                     const std::vector<int>& ids, unsigned long long seed, const NptPressureSchedule& pressures)
  : cells_(cells), device_cells_(device_cells), rng_(2*ids.size()),
    thermo_rows_(8*ids.size()), scales_(10*ids.size()), ids_(ids), pressures_(pressures)
{
  GPU_Vector<int> device_ids(ids.size());
  device_ids.copy_from_host(ids.data());
  seed_streams<<<(ids.size()+63)/64,64>>>(ids.size(), seed, device_ids.data(), rng_.data());
  GPU_CHECK_KERNEL
}

void Batch_NPT::begin_run(const Ensemble& ensemble)
{
  const int components = ensemble.num_target_pressure_components;
  for (const Box& cell : cells_) {
    if (!valid_cell(cell)) PRINT_INPUT_ERROR("Invalid starting lattice in npt_batch.");
    if (components != 6 && !cell.is_orthogonal)
      PRINT_INPUT_ERROR("npt_batch needs six pressure components for a triclinic cell.");
    if (components != 3 && !(cell.pbc_x && cell.pbc_y && cell.pbc_z))
      PRINT_INPUT_ERROR("Isotropic and six-component npt_batch pressure require full periodicity.");
  }

  const auto& stage = pressures_.at(next_run_++);
  active_pressures_ = nullptr;
  if (stage.empty()) return;
  std::vector<NptPressureRange> ranges(cells_.size());
  bool any_override = false;
  for (size_t b = 0; b < cells_.size(); ++b) {
    const auto entry = stage.find(ids_[b]);
    if (entry != stage.end()) {
      ranges[b] = entry->second;
      any_override = true;
    } else {
      std::copy_n(ensemble.target_pressure, components, ranges[b].start);
      std::copy_n(ensemble.target_pressure, components, ranges[b].stop);
    }
  }
  if (any_override) {
    if (device_pressures_.size() != ranges.size()) device_pressures_.resize(ranges.size());
    device_pressures_.copy_from_host(ranges.data());
    active_pressures_ = device_pressures_.data();
  }
}

void Batch_NPT::apply(const Ensemble& ensemble, Atom& atom, Box& outer, int step, int steps)
{
  reducer_.compute(atom.number_of_atoms, 0.0, atom.mass, atom.potential_per_atom,
                   atom.velocity_per_atom, atom.virial_per_atom, thermo_rows_, &outer);
  Controls c{};
  c.components = ensemble.num_target_pressure_components;
  c.stochastic = ensemble.type == EnsembleType::NPT_SCR;
  c.temperature = ensemble.temperature;
  c.tau_factor = ensemble.temperature_coupling;
  std::copy_n(ensemble.target_pressure, c.components, c.target);
  std::copy_n(ensemble.pressure_coupling, c.components, c.coupling);
  update_cells<<<(outer.batch_count+63)/64,64>>>(outer.batch_count, outer.batch_lane_offsets_device,
    thermo_rows_.data(), c, active_pressures_, temperature_pairs_, static_cast<double>(step) / steps,
    rng_.data(), device_cells_.data(), scales_.data());
  GPU_CHECK_KERNEL
  // WPE requests, native reciprocal-space setup and XYZ output all consume the live host cells.
  device_cells_.copy_to_host(cells_.data());
  for (size_t b = 0; b < cells_.size(); ++b) {
    if (!std::isfinite(cells_[b].cpu_h[0]) || !valid_cell(cells_[b]))
      PRINT_INPUT_ERROR(("Invalid temperature or cell rescaling in npt_batch trajectory " +
                         std::to_string(b+1)).c_str());
  }
  std::copy_n(cells_[0].cpu_h, 18, outer.cpu_h);
  outer.set_is_orthogonal();
  outer.thickness_x = cells_[0].thickness_x;
  outer.thickness_y = cells_[0].thickness_y;
  outer.thickness_z = cells_[0].thickness_z;
  rescale_atoms<<<(atom.number_of_atoms+127)/128,128>>>(atom.number_of_atoms, outer.batch_atom_lane,
    scales_.data(), atom.position_per_atom.data(), atom.velocity_per_atom.data());
  GPU_CHECK_KERNEL
}
