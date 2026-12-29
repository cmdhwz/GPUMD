#include "force/nep.cuh"
#include "force/nep_charge.cuh"
#include "measure/compute_heat.cuh"
#include "utilities/run_input.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {
const int atoms = 3;

Box make_box()
{
  Box box{};
  box.cpu_h[0] = box.cpu_h[4] = box.cpu_h[8] = 24.0;
  box.get_inverse();
  box.set_is_orthogonal();
  return box;
}

std::unique_ptr<Potential> make_potential(const char* model, bool charged, int n)
{
  // PPPM's ordinary single-frame path needs this to request atomic virials.
  RunInput input(std::vector<std::string>{"kspace pppm 1.0", "compute_hac 1 1 1"});
  std::unique_ptr<Potential> p(charged ? static_cast<Potential*>(new NEP_Charge(model, n, input))
                                       : static_cast<Potential*>(new NEP(model, n, input)));
  p->N1 = 0;
  p->N2 = n;
  return p;
}

struct Frame {
  GPU_Vector<int> type;
  GPU_Vector<double> pos, velocity, pe, force, virial, heat;
  explicit Frame(int n) : type(n), pos(3*n), velocity(3*n), pe(n), force(3*n), virial(9*n), heat(5*n) {}
};

void evaluate(Potential& p, Box& box, Frame& f, const std::vector<int>& types,
              const std::vector<double>& positions, const std::vector<double>& velocity)
{
  f.type.copy_from_host(types.data());
  f.pos.copy_from_host(positions.data());
  f.velocity.copy_from_host(velocity.data());
  f.pe.fill(box.native_force_batch && !box.batch_sample_virial && !box.batch_report_energy ? 123.0 : 0.0);
  f.force.fill(0.0);
  f.virial.fill(box.batch_sample_virial ? 0.0 : 123.0);
  p.compute(box, f.type, f.pos, f.pe, f.force, f.virial);
  if (box.batch_sample_virial) compute_heat(f.virial, f.velocity, f.heat);
}

void compare(const char* label, GPU_Vector<double>& batch, GPU_Vector<double>& single,
             int components, int lane, int lane_count, int stage)
{
  std::vector<double> b(components * atoms * lane_count), s(components * atoms);
  batch.copy_to_host(b.data());
  single.copy_to_host(s.data());
  for (int c = 0; c < components; ++c) for (int i = 0; i < atoms; ++i) {
    double x = b[c * atoms * lane_count + lane * atoms + i], y = s[c * atoms + i];
    if (!std::isfinite(x) || !std::isfinite(y) || std::abs(x-y) > 1e-4 + 1e-4 * std::abs(y)) {
      std::fprintf(stderr, "%s stage=%d lane=%d component=%d atom=%d batch=%.12g single=%.12g\n",
                   label, stage, lane, c, i, x, y);
      std::exit(1);
    }
  }
}

void run(const char* model, bool charged, double cutoff, int lane_count, unsigned moving_mask)
{
  Box batch_box = make_box();
  std::vector<Box> single_box(lane_count, make_box());
  batch_box.batch_mode = true;
  batch_box.native_force_batch = true;
  batch_box.batch_count = lane_count;
  auto batch_model = make_potential(model, charged, lane_count*atoms);
  std::vector<std::unique_ptr<Potential>> singles;
  std::vector<std::unique_ptr<Frame>> lanes;
  for (int lane = 0; lane < lane_count; ++lane) {
    singles.push_back(make_potential(model, charged, atoms));
    lanes.emplace_back(new Frame(atoms));
  }
  Frame batch(lane_count*atoms);
  Frame optimized(atoms);
  Box md_box = make_box();
  md_box.single_fixed_cell_md = true;
  auto md_model = make_potential(model, charged, atoms);
  const std::vector<int> t = charged ? std::vector<int>{0, 1, 0} : std::vector<int>{0, 0, 0};
  std::vector<int> bt(lane_count*atoms);
  for (int lane = 0; lane < lane_count; ++lane)
    std::copy(t.begin(), t.end(), bt.begin() + lane*atoms);

  // Atom 2 starts beyond cutoff + 1 A skin relative to atom 0, then crosses
  // into cutoff; selected lanes move more than skin/2 by different distances.
  for (int stage = 0; stage < 4; ++stage) {
    batch_box.batch_sample_virial = stage == 0 || stage == 2;
    batch_box.batch_report_energy = stage == 3;
    std::vector<double> bp(3*lane_count*atoms), bv(3*lane_count*atoms);
    std::vector<std::vector<double>> lp(lane_count), lv(lane_count);
    for (int lane = 0; lane < lane_count; ++lane) {
      double distance = ((moving_mask & (1u << lane)) && stage > 0)
        ? cutoff - 1.0 - 0.2*lane : cutoff + 1.2;
      const double diagonal = distance / std::sqrt(3.0);
      lp[lane] = {2.0, 2.0, 2.0 + diagonal, 2.0, 2.96, 2.0 + diagonal,
                  2.0, 2.0, 2.0 + diagonal};
      lv[lane] = {0.03, -0.02, 0.04, -0.01, 0.05, 0.02, 0.02, 0.01, -0.03};
      for (int c = 0; c < 3; ++c) for (int i = 0; i < atoms; ++i) {
        bp[c*lane_count*atoms + lane*atoms + i] = lp[lane][c*atoms+i];
        bv[c*lane_count*atoms + lane*atoms + i] = lv[lane][c*atoms+i];
      }
    }
    evaluate(*batch_model, batch_box, batch, bt, bp, bv);
    if (!batch_box.batch_sample_virial && !batch_box.batch_report_energy) {
      std::vector<double> untouched(lane_count * atoms);
      batch.pe.copy_to_host(untouched.data());
      if (!std::all_of(untouched.begin(), untouched.end(), [](double pe) { return pe == 123.0; })) {
        std::fprintf(stderr, "ordinary step wrote atomic potential energy\n");
        std::exit(1);
      }
    }
    if (!batch_box.batch_sample_virial) {
      std::vector<double> untouched(9*lane_count*atoms);
      batch.virial.copy_to_host(untouched.data());
      for (double value : untouched) if (value != 123.0) {
        std::fprintf(stderr, "non-sample virial was written\n");
        std::exit(1);
      }
    }
    for (int lane = 0; lane < lane_count; ++lane) {
      evaluate(*singles[lane], single_box[lane], *lanes[lane], t, lp[lane], lv[lane]);
      if (lane == 0) {
        evaluate(*md_model, md_box, optimized, t, lp[lane], lv[lane]);
        compare("single force", optimized.force, lanes[lane]->force, 3, 0, 1, stage);
        compare("single potential", optimized.pe, lanes[lane]->pe, 1, 0, 1, stage);
        compare("single virial", optimized.virial, lanes[lane]->virial, 9, 0, 1, stage);
        compare("single heat", optimized.heat, lanes[lane]->heat, 5, 0, 1, stage);
      }
      compare("force", batch.force, lanes[lane]->force, 3, lane, lane_count, stage);
      if (batch_box.batch_sample_virial || batch_box.batch_report_energy)
        compare("potential", batch.pe, lanes[lane]->pe, 1, lane, lane_count, stage);
      if (batch_box.batch_sample_virial) {
        compare("virial", batch.virial, lanes[lane]->virial, 9, lane, lane_count, stage);
        compare("heat", batch.heat, lanes[lane]->heat, 5, lane, lane_count, stage);
      }
    }
  }
  std::printf("PASS %s lanes=%d moving_mask=%u\n", model, lane_count, moving_mask);
}
} // namespace

int main(int argc, char** argv)
{
  if (argc != 2) {
    std::fprintf(stderr, "usage: nve_batch_snapshot REPOSITORY_ROOT\n");
    return 2;
  }
  const std::string root = argv[1];
  const std::string q1 = root + "/tests_pytest/fixtures/models/qnep_mode1_water.txt";
  const std::string q2 = root + "/tests_pytest/fixtures/models/qnep_mode2_water.txt";
  const std::string nep = root + "/potentials/nep/Si_2022_NEP4_3body.txt";
  run((root + "/potentials/nep/Si_2022_NEP4_4body.txt").c_str(), false, 5.0, 1, 1);
  for (const auto& scenario : std::vector<std::pair<int, unsigned>>{{2, 1}, {2, 2}, {3, 5}, {3, 7}}) {
    run(q1.c_str(), true, 4.0, scenario.first, scenario.second);
    run(q2.c_str(), true, 6.0, scenario.first, scenario.second);
    run(nep.c_str(), false, 5.0, scenario.first, scenario.second);
  }
  return 0;
}
