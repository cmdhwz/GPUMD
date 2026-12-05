#include "pimd_batch.cuh"
#include "utilities/error.cuh"
#include <cerrno>
#include <set>
#include <sys/stat.h>
#ifdef _WIN32
#include <windows.h>
#endif

void ensure_batch_directory(const std::string& path)
{
#ifdef _WIN32
  if (!CreateDirectoryA(path.c_str(), nullptr) && GetLastError() != ERROR_ALREADY_EXISTS)
    PRINT_INPUT_ERROR(("Cannot create batch output directory: " + path).c_str());
  DWORD attributes = GetFileAttributesA(path.c_str());
  if (attributes == INVALID_FILE_ATTRIBUTES || !(attributes & FILE_ATTRIBUTE_DIRECTORY))
    PRINT_INPUT_ERROR(("Invalid batch output directory: " + path).c_str());
#else
  if (mkdir(path.c_str(), 0777) != 0 && errno != EEXIST)
    PRINT_INPUT_ERROR(("Cannot create batch output directory: " + path).c_str());
  struct stat info;
  if (stat(path.c_str(), &info) != 0 || !S_ISDIR(info.st_mode))
    PRINT_INPUT_ERROR(("Invalid batch output directory: " + path).c_str());
#endif
}

void check_batch_output_directories(const std::vector<BatchInput>& inputs)
{
#ifdef _WIN32
  std::set<std::pair<DWORD, unsigned long long>> seen;
  for (const auto& input : inputs) {
    HANDLE h = CreateFileA(input.output_dir.c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
      nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
    BY_HANDLE_FILE_INFORMATION info;
    if (h == INVALID_HANDLE_VALUE) PRINT_INPUT_ERROR("Cannot inspect batch output directory.");
    const bool ok = GetFileInformationByHandle(h, &info) != 0;
    CloseHandle(h);
    if (!ok) PRINT_INPUT_ERROR("Cannot inspect batch output directory identity.");
    const auto id = std::make_pair(info.dwVolumeSerialNumber,
      (static_cast<unsigned long long>(info.nFileIndexHigh) << 32) | info.nFileIndexLow);
    if (!seen.insert(id).second) PRINT_INPUT_ERROR("Batch output directories refer to the same directory.");
  }
#else
  std::set<std::pair<dev_t, ino_t>> seen;
  for (const auto& input : inputs) {
    struct stat info;
    if (stat(input.output_dir.c_str(), &info) != 0 || !S_ISDIR(info.st_mode))
      PRINT_INPUT_ERROR("Cannot inspect batch output directory.");
    if (!seen.insert(std::make_pair(info.st_dev, info.st_ino)).second)
      PRINT_INPUT_ERROR("Batch output directories refer to the same directory.");
  }
#endif
}
