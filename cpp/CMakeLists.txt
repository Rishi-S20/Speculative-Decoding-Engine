cmake_minimum_required(VERSION 3.20)
project(specdec LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(SPECDEC_USE_BLAS "Use a BLAS library for matrix multiplies (Accelerate on macOS, OpenBLAS etc. on Linux) if one is found" ON)
option(SPECDEC_NATIVE "Optimise for this machine's CPU (-march=native / -mcpu=native)" ON)
option(SPECDEC_BUILD_TESTS "Build the GoogleTest suite" ON)
option(SPECDEC_CUDA "Build the CUDA backend (needs the CUDA toolkit; NVIDIA GPUs only)" OFF)
option(SPECDEC_WERROR "Treat compiler warnings as errors (CI turns this on)" OFF)

# -Wall -Wextra -Wpedantic on our own C++ code (library, tools and tests).
function(specdec_warnings target)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(${target} PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic $<$<BOOL:${SPECDEC_WERROR}>:-Werror>>)
  endif()
endfunction()

# ---------------------------------------------------------------- library
add_library(specdec
  src/json.cpp
  src/safetensors.cpp
  src/config.cpp
  src/thread_pool.cpp
  src/ops_cpu.cpp
  src/cpu_model.cpp
  src/generate.cpp
  src/sampling.cpp
  src/verify.cpp
  src/cached_sequence.cpp
  src/drafter.cpp
  src/speculative.cpp
  src/load.cpp
  src/kv_cache.cpp
  src/ngram_drafter.cpp
  src/gamma_policy.cpp
  src/tree_speculative.cpp
  src/token_tree.cpp
)
target_include_directories(specdec PUBLIC include)
specdec_warnings(specdec)

find_package(Threads REQUIRED)
target_link_libraries(specdec PUBLIC Threads::Threads)

if(SPECDEC_NATIVE)
  include(CheckCXXCompilerFlag)
  check_cxx_compiler_flag("-march=native" SPECDEC_HAS_MARCH_NATIVE)
  check_cxx_compiler_flag("-mcpu=native" SPECDEC_HAS_MCPU_NATIVE)
  if(SPECDEC_HAS_MARCH_NATIVE)
    target_compile_options(specdec PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-march=native>)
  elseif(SPECDEC_HAS_MCPU_NATIVE)
    target_compile_options(specdec PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-mcpu=native>)
  endif()
endif()

set(SPECDEC_BLAS_BACKEND "none")
if(SPECDEC_USE_BLAS)
  if(APPLE)
    find_library(ACCELERATE_FRAMEWORK Accelerate)
    if(ACCELERATE_FRAMEWORK)
      target_link_libraries(specdec PRIVATE ${ACCELERATE_FRAMEWORK})
      target_compile_definitions(specdec PRIVATE SPECDEC_HAVE_CBLAS SPECDEC_ACCELERATE ACCELERATE_NEW_LAPACK)
      set(SPECDEC_BLAS_BACKEND "Accelerate")
    endif()
  else()
    set(BLA_VENDOR OpenBLAS)  # FindBLAS reads this; prefer OpenBLAS over the reference BLAS
    find_package(BLAS QUIET)
    find_path(CBLAS_INCLUDE_DIR NAMES cblas.h PATH_SUFFIXES openblas)
    if(BLAS_FOUND AND CBLAS_INCLUDE_DIR)
      target_link_libraries(specdec PRIVATE ${BLAS_LIBRARIES})
      target_include_directories(specdec PRIVATE ${CBLAS_INCLUDE_DIR})
      target_compile_definitions(specdec PRIVATE SPECDEC_HAVE_CBLAS)
      set(SPECDEC_BLAS_BACKEND "OpenBLAS")
    endif()
  endif()
endif()
message(STATUS "specdec: BLAS backend = ${SPECDEC_BLAS_BACKEND}")

# ---------------------------------------------------------------- CUDA
if(SPECDEC_CUDA)
  # Default GPU targets: T4 (75), A100 (80), A10/RTX 30xx (86), L4/RTX 40xx (89),
  # H100 (90). Narrow with -DCMAKE_CUDA_ARCHITECTURES=89 for faster builds.
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 75 80 86 89 90)
  endif()
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  find_package(CUDAToolkit REQUIRED)
  target_sources(specdec PRIVATE src/cuda/cuda_model.cu)
  target_compile_definitions(specdec PUBLIC SPECDEC_HAVE_CUDA)
  target_link_libraries(specdec PUBLIC CUDA::cudart CUDA::cublas)
  message(STATUS "specdec: CUDA backend ON (architectures ${CMAKE_CUDA_ARCHITECTURES})")
endif()

# ---------------------------------------------------------------- tools
foreach(tool generate speculative bench profile)
  add_executable(specdec_${tool} tools/${tool}.cpp)
  target_link_libraries(specdec_${tool} PRIVATE specdec)
  specdec_warnings(specdec_${tool})
endforeach()

# ---------------------------------------------------------------- tests
if(SPECDEC_BUILD_TESTS)
  # Use an installed GoogleTest (brew install googletest / apt install
  # libgtest-dev) if there is one, else download it.
  find_package(GTest QUIET)
  if(NOT GTest_FOUND)
    include(FetchContent)
    FetchContent_Declare(googletest
      URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
      DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)
  endif()

  enable_testing()
  # Real-model tests (test_reference, the Qwen CUDA tests) skip themselves
  # when the checkpoints are missing; CUDA tests skip without a GPU.
  add_executable(specdec_tests
    tests/test_cuda.cpp
    tests/test_gamma.cpp
    tests/test_json.cpp
    tests/test_kv_cache.cpp
    tests/test_ngram.cpp
    tests/test_ops.cpp
    tests/test_reference.cpp
    tests/test_rollback.cpp
    tests/test_safetensors.cpp
    tests/test_speculative.cpp
    tests/test_tiny_model.cpp
    tests/test_token_tree.cpp
    tests/test_tree.cpp
    tests/test_tree_backends.cpp
  )
  target_link_libraries(specdec_tests PRIVATE specdec GTest::gtest_main)
  specdec_warnings(specdec_tests)
  target_compile_definitions(specdec_tests PRIVATE
    SPECDEC_REFERENCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../python/reference_data")
  include(GoogleTest)
  gtest_discover_tests(specdec_tests DISCOVERY_TIMEOUT 60)
endif()
