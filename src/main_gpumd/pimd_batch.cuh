#pragma once
#include "model/read_xyz.cuh"

class RunInput;
bool execute_pimd_batch(const RunInput& input);
void ensure_batch_directory(const std::string& path);
void check_batch_output_directories(const std::vector<BatchInput>& inputs);
