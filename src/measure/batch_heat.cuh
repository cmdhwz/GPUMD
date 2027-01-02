#pragma once
#include <memory>
#include <string>
#include <vector>
class CompactWriter;
class Atom;
class Box;
class Group;
class Integrate;
class Force;
class RunInput;
template<class T> class GPU_Vector;
class BatchHeatOutput {
public:
  BatchHeatOutput();
  ~BatchHeatOutput();
  void initialize(const std::vector<std::vector<std::string>>&, const std::vector<std::string>&,
    std::vector<Box>&, std::vector<std::vector<Group>>&, const std::vector<int>&,
    Atom&, Integrate&, Force&, const RunInput&, const std::string&, int, double, int);
  CompactWriter* compact_writer() const;
  bool needs_potential(int) const;
  bool needs_virial(int) const;
  void prepare_force(int, Force&);
  void sample(int, double, Atom&, Integrate&, Force&, GPU_Vector<double>&, double);
  void finish(Integrate&, double);
private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
