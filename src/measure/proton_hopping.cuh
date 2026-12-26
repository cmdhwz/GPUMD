#pragma once
#include "model/atom.cuh"
#include "model/box.cuh"
#include "utilities/gpu_vector.cuh"
#include <cstdio>
#include <string>
#include <vector>

class Force;

struct ProtonState {
  int h, lane, candidate, confirmed, onset;
};

struct ProtonEvent {
  int state, onset, from, to;
};

class ProtonHopping {
public:
  ProtonHopping(const std::vector<std::string>& tokens, const Atom& atom,
    const std::vector<int>& offsets, const std::vector<std::string>& dirs, double dt_fs);
  void sample(int step, const Atom& atom, const Box& box, bool last, Force& force, bool use_neighbors);
  void finish();
  int interval() const { return interval_; }
private:
  int interval_, dwell_steps_;
  double max_oh_, gap_, dt_fs_, last_report_ps_ = 0;
  std::vector<int> offsets_, h_counts_, counts_, distinct_, h_types_, o_types_;
  std::vector<ProtonState> states_;
  std::vector<ProtonEvent> events_host_;
  std::vector<char> hopped_;
  std::vector<FILE*> summaries_, events_;
  GPU_Vector<ProtonState> gpu_states_;
  GPU_Vector<int> oxygen_, oxygen_offsets_, is_oxygen_, event_count_;
  GPU_Vector<ProtonEvent> events_gpu_;
};
