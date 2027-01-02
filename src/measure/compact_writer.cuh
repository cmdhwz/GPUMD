#pragma once
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

class CompactWriter {
public:
  CompactWriter();
  ~CompactWriter();
  FILE* open(const std::string& path, bool append = false);
  void replace(const std::string& path, std::vector<char> bytes, bool append_checksum = true);
  void write(FILE* file, std::vector<char> bytes);
  void finish();
private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
