#pragma once

#ifdef USE_DEEPMD
#include <vector>

// Returns false when the model metadata cannot be read or validated.
bool dp_read_metadata(const char* path, int ntypes, std::vector<int>& excluded);
#endif
