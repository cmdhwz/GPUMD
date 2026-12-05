#include "dp_metadata.cuh"

#if defined(USE_DEEPMD) && defined(GPUMD_DP_CANONICAL_METADATA)
#include <archive.h>
#include <archive_entry.h>
#include <json-c/json.h>
#include <cstdint>
#include <string>

bool dp_read_metadata(const char* path, int ntypes, std::vector<int>& excluded)
{
  if (!path || ntypes <= 0 || ntypes > 1024) return false;
  struct archive* input = archive_read_new();
  if (!input) return false;
  archive_read_support_filter_all(input);
  archive_read_support_format_zip(input);
  bool found = false, ok = archive_read_open_filename(input, path, 10240) == ARCHIVE_OK;
  std::string data;
  struct archive_entry* entry = nullptr;
  int status = ARCHIVE_OK;
  while (ok && (status = archive_read_next_header(input, &entry)) == ARCHIVE_OK) {
    const char* name = archive_entry_pathname(entry);
    const std::string suffix = "extra/metadata.json";
    const std::string filename = name ? name : "";
    if (filename.size() < suffix.size() ||
        filename.compare(filename.size() - suffix.size(), suffix.size(), suffix) != 0 ||
        (filename.size() > suffix.size() && filename[filename.size() - suffix.size() - 1] != '/'))
      continue;
    if (found) { ok = false; break; }
    found = true;
    char buffer[8192];
    la_ssize_t count;
    while ((count = archive_read_data(input, buffer, sizeof(buffer))) > 0) {
      if (data.size() + static_cast<size_t>(count) > 16 * 1024 * 1024) { ok = false; break; }
      data.append(buffer, static_cast<size_t>(count));
    }
    if (count < 0) ok = false;
  }
  if (status != ARCHIVE_EOF) ok = false;
  archive_read_free(input);
  if (!ok || !found) return false;

  json_tokener* parser = json_tokener_new();
  if (!parser) return false;
  json_object* root = json_tokener_parse_ex(parser, data.c_str(), static_cast<int>(data.size()));
  ok = json_tokener_get_error(parser) == json_tokener_success && root &&
       json_object_is_type(root, json_type_object);
  json_tokener_free(parser);
  json_object* atomic_virial = nullptr;
  if (ok && json_object_object_get_ex(root, "do_atomic_virial", &atomic_virial))
    ok = atomic_virial && json_object_is_type(atomic_virial, json_type_boolean) &&
         json_object_get_boolean(atomic_virial);
  std::vector<int> result(static_cast<size_t>(ntypes) * ntypes, 0);
  json_object* pairs = nullptr;
  if (ok && json_object_object_get_ex(root, "pair_exclude_types", &pairs)) {
    ok = pairs && json_object_is_type(pairs, json_type_array);
    for (size_t i = 0; ok && i < json_object_array_length(pairs); ++i) {
      json_object* pair = json_object_array_get_idx(pairs, i);
      if (!pair || !json_object_is_type(pair, json_type_array) || json_object_array_length(pair) != 2) {
        ok = false;
        break;
      }
      json_object* first = json_object_array_get_idx(pair, 0);
      json_object* second = json_object_array_get_idx(pair, 1);
      if (!first || !second || !json_object_is_type(first, json_type_int) ||
          !json_object_is_type(second, json_type_int)) { ok = false; break; }
      const int64_t a = json_object_get_int64(first), b = json_object_get_int64(second);
      if (a < 0 || b < 0 || a >= ntypes || b >= ntypes) { ok = false; break; }
      result[static_cast<size_t>(a) * ntypes + b] = 1;
      result[static_cast<size_t>(b) * ntypes + a] = 1;
    }
  }
  if (root) json_object_put(root);
  if (!ok) return false;
  excluded.swap(result);
  return true;
}
#elif defined(USE_DEEPMD)
bool dp_read_metadata(const char*, int, std::vector<int>&) { return false; }
#endif
