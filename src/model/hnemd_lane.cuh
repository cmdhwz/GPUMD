#pragma once

// A real single-direction trajectory. WPE padding never gets a lane record.
struct HnemdLane {
  int output_interval = 0;
  double fe_x = 0, fe_y = 0, fe_z = 0;
  int sample_interval = 0; // zero disables SHC for this trajectory
  int Nc = 0, shc_direction = 0, num_omega = 0;
  double max_omega = 0;
};
