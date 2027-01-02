#pragma once

#include <memory>
#include <string>
#include <vector>

class Atom;
class Box;
class Integrate;
class ProtonRingBatch;

class ProtonRing {
public:
  ProtonRing(const std::vector<std::string>& tokens, const std::string& directory, int stage);
  ~ProtonRing();
  static std::string filename(int stage);
  void begin(Atom&, Box&, Integrate&, double dt_internal, const std::string& resume);
  void sample(int completed_step, const Atom&, const Box&, const Box* device_box);
  std::string checkpoint(int completed_step);
  void finish();
private:
  friend class ProtonRingBatch;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

class ProtonRingBatch {
public:
  ProtonRingBatch(const std::vector<ProtonRing*>& rings, const Box* device_boxes);
  ~ProtonRingBatch();
  void sample(int completed_step);
private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
