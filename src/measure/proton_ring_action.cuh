#pragma once
#include "action.cuh"
#include "proton_ring.cuh"
#include <fstream>
#include <memory>
#include <string>
#include <vector>

class ProtonRingAction : public Action {
public:
  explicit ProtonRingAction(const std::vector<std::string>& tokens) : tokens_(tokens)
  {
    action_name = "compute_proton_ring";
  }

  void pre_run(int, double dt, Integrate& integrate, std::vector<Group>&, Atom& atom,
               Box& box, Force&) override
  {
    int stage = 0;
    while (std::ifstream(ProtonRing::filename(stage)).good()) ++stage;
    observer_.reset(new ProtonRing(tokens_, ".", stage));
    observer_->begin(atom, box, integrate, dt, "");
  }

  void end_of_step(int, int step, int, int, double, double, Integrate&, Box& box,
                   std::vector<Group>&, GPU_Vector<double>&, Atom& atom, Force&) override
  {
    observer_->sample(step + 1, atom, box, nullptr);
  }

  void post_run(Atom&, Box&, Integrate&, int, double, double) override
  {
    observer_->finish();
    observer_.reset();
  }
private:
  std::vector<std::string> tokens_;
  std::unique_ptr<ProtonRing> observer_;
};
