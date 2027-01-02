#include "compact_writer.cuh"
#include "utilities/error.cuh"
#include <condition_variable>
#include <chrono>
#include <cstdint>
#include <deque>
#include <mutex>
#include <set>
#include <thread>
#include <utility>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#else
#include <cstdlib>
#include <unistd.h>
#endif

struct CompactWriter::Impl {
  struct Item { FILE* file; std::string path; std::vector<char> bytes; bool append_checksum; };
  struct Stream { FILE* file; std::unique_ptr<char[]> buffer; };
  std::mutex mutex;
  std::condition_variable ready, space;
  std::deque<Item> queue;
  std::vector<Stream> files;
  size_t queued_bytes = 0;
  bool stopping = false, failed = false;
  std::thread worker;
  Impl() : worker([this] { run(); }) {}
  void run() {
    std::set<FILE*> dirty;
    auto last_flush = std::chrono::steady_clock::now();
    for (;;) {
      Item item{};
      {
        std::unique_lock<std::mutex> lock(mutex);
        ready.wait_until(lock, last_flush + std::chrono::seconds(15), [this] { return stopping || !queue.empty(); });
        if (!queue.empty()) {
          item = std::move(queue.front()); queue.pop_front();
          queued_bytes -= item.bytes.size(); space.notify_all();
        } else if (stopping) break;
      }
      bool error = false;
      if (item.file) {
        error = fwrite(item.bytes.data(), 1, item.bytes.size(), item.file) != item.bytes.size();
        dirty.insert(item.file);
      } else if (!item.path.empty()) {
        std::string temp = item.path + ".tmp";
        FILE* file = nullptr;
        bool created = false;
#ifdef _WIN32
        file = fopen(temp.c_str(), "wbx");
        created = file != nullptr;
#else
        temp += ".XXXXXX";
        std::vector<char> name(temp.begin(), temp.end());
        name.push_back('\0');
        const int fd = mkstemp(name.data());
        if (fd >= 0) {
          created = true;
          temp.assign(name.data());
          file = fdopen(fd, "wb");
          if (!file && close(fd) != 0) error = true;
        }
#endif
        if (!file) error = true;
        else {
          if (item.append_checksum) {
            std::uint64_t checksum = UINT64_C(14695981039346656037);
            for (unsigned char byte : item.bytes) { checksum ^= byte; checksum *= UINT64_C(1099511628211); }
            const char* raw = reinterpret_cast<const char*>(&checksum);
            item.bytes.insert(item.bytes.end(), raw, raw + sizeof(checksum));
          }
          if (fwrite(item.bytes.data(), 1, item.bytes.size(), file) != item.bytes.size()) error = true;
          if (fclose(file) != 0) error = true;
          if (!error) {
#ifdef _WIN32
            if (!MoveFileExA(temp.c_str(), item.path.c_str(), MOVEFILE_REPLACE_EXISTING)) error = true;
#else
            if (std::rename(temp.c_str(), item.path.c_str()) != 0) error = true;
#endif
          }
        }
        if (error && created && std::remove(temp.c_str()) != 0) error = true;
      }
      if (std::chrono::steady_clock::now() - last_flush >= std::chrono::seconds(15)) {
        for (FILE* file : dirty) if (fflush(file) != 0) error = true;
        dirty.clear(); last_flush = std::chrono::steady_clock::now();
      }
      if (error) { std::lock_guard<std::mutex> lock(mutex); failed = true; space.notify_all(); }
    }
  }
  void enqueue(Item item) {
    std::unique_lock<std::mutex> lock(mutex);
    const size_t limit = 256 * 1024 * 1024;
    space.wait(lock, [&] { return failed || queue.empty() || queued_bytes + item.bytes.size() <= limit; });
    if (failed) { lock.unlock(); PRINT_INPUT_ERROR("Failed to write compact output.\n"); }
    queued_bytes += item.bytes.size(); queue.emplace_back(std::move(item)); ready.notify_one();
  }
};
CompactWriter::CompactWriter() : impl_(new Impl) {}
CompactWriter::~CompactWriter() { if (impl_) finish(); }
FILE* CompactWriter::open(const std::string& path, bool append) {
  FILE* file = fopen(path.c_str(), append ? "ab" : "wbx");
  if (!file) PRINT_INPUT_ERROR(("Failed to open compact output file: " + path).c_str());
  std::unique_ptr<char[]> buffer(new char[128 * 1024]);
  if (setvbuf(file, buffer.get(), _IOFBF, 128 * 1024) != 0) {
    fclose(file); PRINT_INPUT_ERROR("Failed to configure compact output buffering.\n");
  }
  impl_->files.push_back({file, std::move(buffer)});
  return file;
}
void CompactWriter::write(FILE* file, std::vector<char> bytes) {
  impl_->enqueue({file, std::string(), std::move(bytes), false});
}
void CompactWriter::replace(const std::string& path, std::vector<char> bytes, bool append_checksum) {
  impl_->enqueue({nullptr, path, std::move(bytes), append_checksum});
}
void CompactWriter::finish() {
  if (!impl_) return;
  { std::lock_guard<std::mutex> lock(impl_->mutex); impl_->stopping = true; }
  impl_->ready.notify_one(); impl_->worker.join();
  bool failed = impl_->failed;
  for (auto& stream : impl_->files) {
    if (fflush(stream.file) != 0) failed = true;
    if (fclose(stream.file) != 0) failed = true;
  }
  impl_.reset();
  if (failed) PRINT_INPUT_ERROR("Failed to finish compact output.\n");
}
