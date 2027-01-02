cmake_minimum_required(VERSION 3.18)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 60 CACHE STRING "CUDA architecture for the NEP plane-flux test")
endif()
project(NEPPlaneFluxConsistency LANGUAGES CXX CUDA)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
find_package(CUDAToolkit REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
get_filename_component(GPUMD_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(FP64_DIR "${CMAKE_CURRENT_BINARY_DIR}/fp64")
set(FP64_INPUTS force/interface_nep.cu force/interface_nep.cuh force/interface_nep_small_box.cuh utilities/nep_utilities.cuh utilities/nep_parameters.cuh)
foreach(input IN LISTS FP64_INPUTS)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${GPUMD_ROOT}/src/${input}")
endforeach()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/make_fp64.py")
execute_process(COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/make_fp64.py" "${GPUMD_ROOT}" "${FP64_DIR}" RESULT_VARIABLE result)
if(NOT result EQUAL 0)
  message(FATAL_ERROR "Failed to generate isolated FP64 NEP test sources")
endif()
set(COMMON_SOURCES
  "${GPUMD_ROOT}/src/force/neighbor.cu" "${GPUMD_ROOT}/src/force/potential.cu"
  "${GPUMD_ROOT}/src/force/dftd3.cu" "${GPUMD_ROOT}/src/model/box.cu"
  "${GPUMD_ROOT}/src/utilities/compact_nep.cu" "${GPUMD_ROOT}/src/utilities/error.cu"
  "${GPUMD_ROOT}/src/utilities/read_file.cu" "${GPUMD_ROOT}/src/utilities/run_input.cu")
add_library(nep_test_common OBJECT ${COMMON_SOURCES})
target_include_directories(nep_test_common PRIVATE "${GPUMD_ROOT}/src")
add_executable(nep_plane_flux_consistency nep_plane_flux_consistency.cu "${FP64_DIR}/force/interface_nep.cu" $<TARGET_OBJECTS:nep_test_common>)
target_include_directories(nep_plane_flux_consistency PRIVATE "${FP64_DIR}" "${GPUMD_ROOT}/src" "${GPUMD_ROOT}/src/force")
add_executable(nep_plane_flux_production nep_plane_flux_consistency.cu "${GPUMD_ROOT}/src/force/interface_nep.cu" $<TARGET_OBJECTS:nep_test_common>)
target_compile_definitions(nep_plane_flux_production PRIVATE PRODUCTION_PARITY)
target_include_directories(nep_plane_flux_production PRIVATE "${GPUMD_ROOT}/src")
add_executable(qnep_plane_flux_consistency qnep_plane_flux_consistency.cu
  "${GPUMD_ROOT}/src/force/interface_nep_charge.cu" "${GPUMD_ROOT}/src/force/interface_ewald.cu"
  "${GPUMD_ROOT}/src/force/interface_pppm.cu" $<TARGET_OBJECTS:nep_test_common>)
target_include_directories(qnep_plane_flux_consistency PRIVATE "${GPUMD_ROOT}/src")
add_executable(qnep_plane_flux_domains qnep_plane_flux_consistency.cu
  "${GPUMD_ROOT}/src/force/interface_nep_charge.cu" "${GPUMD_ROOT}/src/force/interface_ewald.cu"
  "${GPUMD_ROOT}/src/force/interface_pppm.cu" $<TARGET_OBJECTS:nep_test_common>)
target_include_directories(qnep_plane_flux_domains PRIVATE "${GPUMD_ROOT}/src")
target_compile_definitions(qnep_plane_flux_domains PRIVATE GPUMD_TEST_DOMAINS)
add_executable(pppm_distributed_test pppm_distributed_test.cu
  "${GPUMD_ROOT}/src/force/interface_pppm.cu" "${GPUMD_ROOT}/src/model/box.cu"
  "${GPUMD_ROOT}/src/utilities/error.cu")
target_include_directories(pppm_distributed_test PRIVATE "${GPUMD_ROOT}/src")
target_link_libraries(pppm_distributed_test PRIVATE CUDA::cufft)
add_executable(pppm_fft_test pppm_fft_test.cu)
target_include_directories(pppm_fft_test PRIVATE "${GPUMD_ROOT}/src")
target_link_libraries(pppm_fft_test PRIVATE CUDA::cufft)
foreach(target nep_plane_flux_consistency nep_plane_flux_production qnep_plane_flux_consistency qnep_plane_flux_domains)
  target_link_libraries(${target} PRIVATE CUDA::cublas CUDA::cusolver CUDA::cufft)
endforeach()
enable_testing()
add_test(NAME pppm_distributed_test COMMAND pppm_distributed_test)
add_test(NAME pppm_fft_test COMMAND pppm_fft_test)
foreach(mode 1 2)
  foreach(solver "ewald" "pppm 0.5")
    string(REPLACE " " "_" solver_id "${solver}")
    add_test(NAME "qnep_mode${mode}_${solver_id}" COMMAND qnep_plane_flux_consistency
      "${GPUMD_ROOT}/tests_pytest/fixtures/models/qnep_mode${mode}_BaTiO3.txt"
      "${GPUMD_ROOT}/tests_pytest/fixtures/structures/BaTiO3-nat40-rattled.xyz" "${solver}")
    add_test(NAME "qnep_domains_mode${mode}_${solver_id}" COMMAND qnep_plane_flux_domains
      "${GPUMD_ROOT}/tests_pytest/fixtures/models/qnep_mode${mode}_BaTiO3.txt"
      "${GPUMD_ROOT}/tests_pytest/fixtures/structures/BaTiO3-nat40-rattled.xyz" "${solver}")
    set_tests_properties("qnep_domains_mode${mode}_${solver_id}" PROPERTIES ENVIRONMENT "GPUMD_QNEP_GPUS=3")
  endforeach()
endforeach()
foreach(solver "ewald" "pppm 0.5")
  string(REPLACE " " "_" solver_id "${solver}")
  foreach(domains 1 3)
    if(domains EQUAL 1)
      set(target qnep_plane_flux_consistency)
    else()
      set(target qnep_plane_flux_domains)
    endif()
    add_test(NAME "qnep_smooth_${domains}_${solver_id}" COMMAND ${target}
      "${GPUMD_ROOT}/tests_pytest/fixtures/models/qnep_mode1_BaTiO3.txt"
      "${GPUMD_ROOT}/tests_pytest/fixtures/structures/BaTiO3-nat40-rattled.xyz" "${solver}")
    set_tests_properties("qnep_smooth_${domains}_${solver_id}" PROPERTIES
      ENVIRONMENT "GPUMD_QNEP_SMOOTH=1;GPUMD_QNEP_GPUS=${domains}")
  endforeach()
endforeach()
add_test(NAME nep_plane_flux_consistency COMMAND nep_plane_flux_consistency "${GPUMD_ROOT}/tests_pytest/fixtures/models/nep_C.txt")
set_tests_properties(nep_plane_flux_consistency PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}" FIXTURES_SETUP fp64_coefficients)
add_test(NAME nep_plane_flux_production COMMAND nep_plane_flux_production "${GPUMD_ROOT}/tests_pytest/fixtures/models/nep_C.txt")
set_tests_properties(nep_plane_flux_production PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}" FIXTURES_REQUIRED fp64_coefficients)
