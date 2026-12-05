#pragma once
#include <iosfwd>
#include <vector>

class Atom;
class Box;

struct PIMD_Restart_Metadata
{
  bool has_temperature = false;
  double temperature = 0.0;
  bool has_bead_force = false;
  std::vector<std::vector<double>> bead_force;
};

void read_pimd_restart(
  std::ifstream& input,
  int expected_number_of_beads,
  Box& box,
  Atom& atom,
  PIMD_Restart_Metadata* metadata = nullptr);

void read_pimd_restart(
  const char* filename,
  int expected_number_of_beads,
  Box& box,
  Atom& atom,
  PIMD_Restart_Metadata* metadata = nullptr);
