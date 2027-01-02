#pragma once
#include <iosfwd>

class Atom;
class Box;
void allocate_restart_beads(Atom& atom, int beads);
void finish_restart_beads(Atom& atom, int beads);

struct PIMD_Restart_Metadata
{
  bool has_temperature = false;
  double temperature = 0.0;
};

void read_pimd_restart(
  std::ifstream& input,
  int expected_number_of_beads,
  Box& box,
  Atom& atom,
  PIMD_Restart_Metadata* metadata = nullptr);
