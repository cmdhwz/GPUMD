#pragma once
#include <iosfwd>
#include <string>
#include <vector>
class Atom;
class Box;

struct PimdBatchCheckpoint {
  int version = 0;
  bool has_stream_id = false;
  unsigned long long stream_id = 0;
  int stage = 0;
  int completed = 0;
  long long total_steps = 0;
  double time = 0; // GPUMD natural units
  std::string case_name;
  std::string protocol;
  std::string rng;
  std::string outputs;
  std::string proton_state;
};

struct PimdRestartDump {
  int interval = 0;
  bool cdf = false;
  std::string backups;
};
PimdRestartDump parse_pimd_dump(const std::vector<std::string>& tokens);
PimdBatchCheckpoint read_batch_checkpoint(const std::string& filename, int beads = 0,
                                         Box* box = nullptr, Atom* atom = nullptr, double* temperature = nullptr);
void write_batch_checkpoint(const std::string& directory, const std::string& backup_directory,
                            Atom& atom, const Box& box, double temperature,
                            const PimdBatchCheckpoint& state, bool cdf);
