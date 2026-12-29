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

struct ProtonChange { int state, candidate; };
struct ProtonGeometry {
  double dx, dy, dz, oh_from, oh_to;
  int na_from, cl_from, na_to, cl_to;
  double rna_from, rcl_from, rna_to, rcl_to;
};
struct ProtonGeometryEvent { ProtonGeometry onset, confirm; };

class ProtonHopping {
public:
  ProtonHopping(const std::vector<std::string>& tokens, const Atom& atom,
    const std::vector<int>& offsets, const std::vector<std::string>& dirs, double dt_fs);
  void sample(int step, const Atom& atom, const Box& box, bool last, Force& force, bool use_neighbors);
  void finish();
  int interval() const { return interval_; }
private:
  void close_segment(int i, int last_step);
  int interval_, dwell_steps_, last_step_ = -1;
  bool detail_ = false, geometry_ = false;
  double dwell_fs_;
  double max_oh_, gap_, dt_fs_, last_report_ps_ = 0;
  std::vector<int> offsets_, h_counts_, counts_, distinct_, h_types_, o_types_;
  std::vector<ProtonState> states_;
  std::vector<ProtonEvent> events_host_;
  std::vector<char> hopped_;
  std::vector<FILE*> summaries_, events_, initials_, segments_, geometries_;
  std::vector<int> candidates_, starts_, first_o_, first_onset_, first_confirm_;
  std::vector<long long> segment_rows_, geometry_rows_;
  std::vector<ProtonChange> changes_host_;
  std::vector<ProtonGeometryEvent> geometry_host_;
  GPU_Vector<ProtonChange> changes_gpu_;
  GPU_Vector<ProtonGeometry> onset_geometry_;
  GPU_Vector<ProtonGeometryEvent> geometry_gpu_;
  GPU_Vector<int> ions_, ion_offsets_;
  GPU_Vector<ProtonState> gpu_states_;
  GPU_Vector<int> oxygen_, oxygen_offsets_, is_oxygen_, event_count_;
  GPU_Vector<ProtonEvent> events_gpu_;
};
