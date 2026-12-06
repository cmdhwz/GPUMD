#pragma once
#include "utilities/gpu_macro.cuh"
#include "utilities/error.cuh"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#ifdef USE_HIP
#define qnepEvent_t hipEvent_t
#define qnepEventCreate hipEventCreate
#define qnepEventRecord hipEventRecord
#define qnepEventSynchronize hipEventSynchronize
#define qnepEventElapsedTime hipEventElapsedTime
#define qnepEventDestroy hipEventDestroy
#else
#define qnepEvent_t cudaEvent_t
#define qnepEventCreate cudaEventCreate
#define qnepEventRecord cudaEventRecord
#define qnepEventSynchronize cudaEventSynchronize
#define qnepEventElapsedTime cudaEventElapsedTime
#define qnepEventDestroy cudaEventDestroy
#endif

class QnepProfile {
  struct Pair { int device; const char* stage; qnepEvent_t start, end; };
  std::vector<Pair> pairs;
  bool active = false;
  const bool enabled = [] {
    const char* value = std::getenv("GPUMD_QNEP_PROFILE");
    return value && std::strcmp(value, "1") == 0;
  }();
  std::chrono::steady_clock::time_point wall_start;
public:
  static QnepProfile& instance() { static QnepProfile profile; return profile; }
  void begin_generation() {
    active = enabled;
    if (active) wall_start = std::chrono::steady_clock::now();
  }
  size_t begin(const char* stage) {
    if (!active) return size_t(-1);
    Pair p;
    p.stage = stage;
    CHECK(gpuGetDevice(&p.device));
    CHECK(qnepEventCreate(&p.start));
    CHECK(qnepEventCreate(&p.end));
    CHECK(qnepEventRecord(p.start, 0));
    pairs.push_back(p);
    return pairs.size() - 1;
  }
  void end(size_t index) {
    if (index != size_t(-1)) CHECK(qnepEventRecord(pairs[index].end, 0));
  }
  void pause() { active = false; }
  void resume() { active = enabled; }
  bool is_enabled() const { return enabled; }
  bool is_active() const { return active; }
  void finish(const char* sample, int generation, int batch) {
    if (!active) return;
    active = false;
    int previous = 0;
    CHECK(gpuGetDevice(&previous));
    std::map<std::string, double> totals;
    double sum = 0;
    for (const auto& p : pairs) {
      CHECK(gpuSetDevice(p.device));
      CHECK(qnepEventSynchronize(p.end));
      float ms = 0;
      CHECK(qnepEventElapsedTime(&ms, p.start, p.end));
      totals[p.stage] += ms;
      sum += ms;
      CHECK(qnepEventDestroy(p.start));
      CHECK(qnepEventDestroy(p.end));
    }
    pairs.clear();
    CHECK(gpuSetDevice(0));
    size_t free_bytes = 0, total_bytes = 0;
    CHECK(gpuMemGetInfo(&free_bytes, &total_bytes));
    const double wall = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - wall_start).count();
    printf("qNEP profile: %s sample, generation %d (one-based), batch %d (zero-based)\n",
      sample, generation, batch);
    printf("  wall %.3f ms: generation start through update and profile collection; "
      "includes sorting/report/predict, excludes restart I/O\n", wall);
    if (std::strcmp(sample, "warm") == 0)
      printf("  warm sample uses the same batch; evicted caches may be rebuilt\n");
    printf("  GPU 0 used %.1f MiB, free %.1f MiB\n",
      double(total_bytes - free_bytes) / 1048576.0, double(free_bytes) / 1048576.0);
    printf("  stage %% of summed event intervals (%.3f ms); excludes paused sorting/report/predict; "
      "intervals may include host gaps and sync, overlap or span devices\n", sum);
    for (const auto& entry : totals)
      printf("  %-16s %12.3f ms %6.2f%%\n", entry.first.c_str(), entry.second,
        sum ? 100.0 * entry.second / sum : 0.0);
    CHECK(gpuSetDevice(previous));
  }
};

class QnepProfileScope {
  size_t index;
public:
  explicit QnepProfileScope(const char* name) : index(QnepProfile::instance().begin(name)) {}
  ~QnepProfileScope() { QnepProfile::instance().end(index); }
};
