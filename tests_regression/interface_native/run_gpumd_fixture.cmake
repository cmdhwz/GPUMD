foreach(required IN ITEMS GPUMD_EXECUTABLE PREPARE VERIFY CARBON_MODEL BUILD_ROOT WORK_DIR MODE)
  if(NOT DEFINED ${required})
    message(FATAL_ERROR "Missing -D${required} for interface GPUMD runtime test")
  endif()
endforeach()
if(NOT MODE MATCHES "^(nve|empty_shc|heat_lan|geometry_split|geometry_legacy|correct_velocity_global|correct_velocity_group|correct_velocity_profile_only|native_smoke|wpe_smoke|wpe_m3|hac_collision)$")
  message(FATAL_ERROR "Unsupported interface fixture mode: ${MODE}")
endif()
foreach(file_var IN ITEMS GPUMD_EXECUTABLE PREPARE VERIFY CARBON_MODEL)
  if(NOT EXISTS "${${file_var}}" OR IS_DIRECTORY "${${file_var}}")
    message(FATAL_ERROR "${file_var} must be an existing file: ${${file_var}}")
  endif()
endforeach()

get_filename_component(build_root_real "${BUILD_ROOT}" REALPATH)
if(NOT EXISTS "${build_root_real}/CMakeCache.txt" OR IS_DIRECTORY "${build_root_real}/CMakeCache.txt")
  message(FATAL_ERROR "BUILD_ROOT must be the configured CMake binary directory")
endif()
set(allowed_runtime_root "${build_root_real}/runtime")
if(IS_SYMLINK "${allowed_runtime_root}")
  message(FATAL_ERROR "Build runtime root must not be a symlink")
endif()
file(MAKE_DIRECTORY "${allowed_runtime_root}")
get_filename_component(allowed_runtime_root_real "${allowed_runtime_root}" REALPATH)
if(NOT allowed_runtime_root_real STREQUAL allowed_runtime_root)
  message(FATAL_ERROR "Build runtime root resolves outside the configured build directory")
endif()
get_filename_component(work_dir_name "${WORK_DIR}" NAME)
get_filename_component(work_dir_parent_real "${WORK_DIR}/.." REALPATH)
if(NOT work_dir_name STREQUAL "interface_${MODE}" OR
   NOT work_dir_parent_real STREQUAL allowed_runtime_root_real)
  message(FATAL_ERROR "WORK_DIR must be the fixed mode directory under the build runtime root")
endif()
set(expected_work_dir "${allowed_runtime_root_real}/interface_${MODE}")
if(EXISTS "${expected_work_dir}")
  if(IS_SYMLINK "${expected_work_dir}")
    message(FATAL_ERROR "WORK_DIR must not be a symlink")
  endif()
  get_filename_component(work_dir_real "${expected_work_dir}" REALPATH)
  if(NOT work_dir_real STREQUAL expected_work_dir)
    message(FATAL_ERROR "WORK_DIR resolves outside its fixed build runtime directory")
  endif()
endif()

file(REMOVE_RECURSE "${expected_work_dir}")
file(MAKE_DIRECTORY "${expected_work_dir}")
set(prepare_mode "${MODE}")
if(MODE STREQUAL "native_smoke" OR MODE STREQUAL "wpe_smoke")
  set(prepare_mode smoke)
elseif(MODE STREQUAL "wpe_m3")
  set(prepare_mode nve)
endif()
execute_process(
  COMMAND "${PREPARE}" "${prepare_mode}" "${expected_work_dir}" "${CARBON_MODEL}"
  RESULT_VARIABLE prepare_result
  OUTPUT_VARIABLE prepare_stdout
  ERROR_VARIABLE prepare_stderr)
if(NOT prepare_result EQUAL 0)
  message(FATAL_ERROR "Could not prepare interface fixture: ${prepare_stdout}${prepare_stderr}")
endif()



execute_process(
  COMMAND "${GPUMD_EXECUTABLE}"
  WORKING_DIRECTORY "${expected_work_dir}"
  RESULT_VARIABLE gpumd_result
  OUTPUT_VARIABLE gpumd_stdout
  ERROR_VARIABLE gpumd_stderr)
set(gpumd_output "${gpumd_stdout}\n${gpumd_stderr}")


if(MODE STREQUAL "hac_collision")
  if(gpumd_result EQUAL 0 OR NOT gpumd_output MATCHES "Interface output path already exists or collides")
    message(FATAL_ERROR "HAC/profile path collision was not rejected: ${gpumd_output}")
  endif()
  foreach(output IN ITEMS hac.out native_shared_geometry.json native_shared_groups.dat native_shared_bins.dat)
    if(EXISTS "${expected_work_dir}/${output}")
      message(FATAL_ERROR "HAC/profile collision created output: ${output}")
    endif()
  endforeach()
  return()
endif()

if(MODE STREQUAL "wpe_smoke" OR MODE STREQUAL "wpe_m3")
  if(NOT gpumd_output MATCHES "Potential engine: ")
    message(FATAL_ERROR "WPE metadata missing: ${gpumd_output}")
  endif()
endif()
if(MODE STREQUAL "native_smoke" OR MODE STREQUAL "wpe_smoke")
  if(NOT gpumd_result EQUAL 0)
    message(FATAL_ERROR "Interface smoke test failed: ${gpumd_output}")
  endif()
  execute_process(COMMAND "${VERIFY}" smoke WORKING_DIRECTORY "${expected_work_dir}"
    RESULT_VARIABLE verify_result OUTPUT_VARIABLE verify_stdout ERROR_VARIABLE verify_stderr)
  if(NOT verify_result EQUAL 0)
    message(FATAL_ERROR "Interface smoke verification failed: ${verify_stdout}${verify_stderr}")
  endif()
  return()
endif()

if(MODE STREQUAL "correct_velocity_global" OR MODE STREQUAL "correct_velocity_group")
  if(gpumd_result EQUAL 0)
    message(FATAL_ERROR "compute_interface_shc accepted correct_velocity mode ${MODE}")
  endif()
  string(FIND "${gpumd_output}"
    "compute_interface_shc rejects correct_velocity because it changes velocity without a recorded energy counter."
    error_position)
  if(error_position EQUAL -1)
    message(FATAL_ERROR "correct_velocity mode ${MODE} failed for an unexpected reason: ${gpumd_output}")
  endif()
  foreach(output IN ITEMS native_shared_geometry.json native_shared_groups.dat native_shared_bins.dat
      native_profile.out native_shc_plane_flux.out
      native_shc_shc_correlation.out native_shc_shc.out native_shc_shc_blocks.out)
    if(EXISTS "${expected_work_dir}/${output}")
      message(FATAL_ERROR "correct_velocity rejection happened after output creation: ${output}")
    endif()
  endforeach()
  return()
endif()

if(MODE STREQUAL "empty_shc")
  if(gpumd_result EQUAL 0)
    message(FATAL_ERROR "SHC accepted an explicit empty sampling plane list")
  endif()
  string(FIND "${gpumd_output}" "requires shared geometry with at least one sampling plane" error_position)
  if(error_position EQUAL -1)
    message(FATAL_ERROR "SHC failed for an unexpected reason: ${gpumd_output}")
  endif()
  foreach(output IN ITEMS native_shared_geometry.json native_shared_groups.dat native_shared_bins.dat
      empty_shc_plane_flux.out empty_shc_shc_correlation.out empty_shc_shc.out empty_shc_shc_blocks.out)
    if(EXISTS "${expected_work_dir}/${output}")
      message(FATAL_ERROR "empty_shc rejection happened after output creation: ${output}")
    endif()
  endforeach()
  return()
endif()

if(NOT gpumd_result EQUAL 0)
  message(FATAL_ERROR "GPUMD fixture ${MODE} failed: ${gpumd_output}")
endif()
set(verify_mode "${MODE}")
if(MODE STREQUAL "wpe_m3")
  set(verify_mode nve)
endif()
execute_process(
  COMMAND "${VERIFY}" "${verify_mode}"
  WORKING_DIRECTORY "${expected_work_dir}"
  RESULT_VARIABLE verify_result
  OUTPUT_VARIABLE verify_stdout
  ERROR_VARIABLE verify_stderr)
if(NOT verify_result EQUAL 0)
  message(FATAL_ERROR "Interface fixture verifier ${MODE} failed: ${verify_stdout}${verify_stderr}")
endif()
message(STATUS "${verify_stdout}")
