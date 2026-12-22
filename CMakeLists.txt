cmake_minimum_required(VERSION 3.24)
project(muse LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_ARCHITECTURES 120a)

find_package(CUDAToolkit REQUIRED)

# Basalt is the runtime dependency (kernels, MMQ/prefill, KV/attention, vision and tokenizer).
# It lives in the pinned git submodule and is built in-tree; only the libraries muse links
# are compiled (EXCLUDE_FROM_ALL), and the server Python environment is not needed here.
set(BASALT_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/basalt"
    CACHE PATH "basalt source dir (pinned submodule)")
if(NOT EXISTS "${BASALT_SOURCE_DIR}/CMakeLists.txt")
  message(FATAL_ERROR "basalt submodule missing at ${BASALT_SOURCE_DIR}: run "
                      "`git submodule update --init --recursive`")
endif()

# Local performance/numerics patches on the pinned basalt submodule.
# Applied idempotently at configure time: reverse-check detects an already-patched tree.
set(BASALT_PATCH "${CMAKE_CURRENT_SOURCE_DIR}/third_party/basalt-changes.patch")
if(NOT EXISTS "${BASALT_PATCH}")
  message(FATAL_ERROR "missing basalt patch: ${BASALT_PATCH}")
endif()
find_program(BASALT_GIT_EXECUTABLE git)
if(NOT BASALT_GIT_EXECUTABLE)
  message(FATAL_ERROR "git is required to apply ${BASALT_PATCH} to the basalt submodule")
endif()
execute_process(
  COMMAND "${BASALT_GIT_EXECUTABLE}" apply --reverse --check "${BASALT_PATCH}"
  WORKING_DIRECTORY "${BASALT_SOURCE_DIR}"
  RESULT_VARIABLE BASALT_PATCH_APPLIED
  OUTPUT_QUIET ERROR_QUIET)
if(NOT BASALT_PATCH_APPLIED EQUAL 0)
  execute_process(
    COMMAND "${BASALT_GIT_EXECUTABLE}" apply --check "${BASALT_PATCH}"
    WORKING_DIRECTORY "${BASALT_SOURCE_DIR}"
    RESULT_VARIABLE BASALT_PATCH_CHECK
    OUTPUT_QUIET ERROR_QUIET)
  if(NOT BASALT_PATCH_CHECK EQUAL 0)
    message(FATAL_ERROR "cannot apply ${BASALT_PATCH} to ${BASALT_SOURCE_DIR}; "
                        "the basalt submodule is dirty or not at the pinned commit")
  endif()
  execute_process(
    COMMAND "${BASALT_GIT_EXECUTABLE}" apply "${BASALT_PATCH}"
    WORKING_DIRECTORY "${BASALT_SOURCE_DIR}"
    RESULT_VARIABLE BASALT_PATCH_RESULT)
  if(NOT BASALT_PATCH_RESULT EQUAL 0)
    message(FATAL_ERROR "failed to apply ${BASALT_PATCH} to ${BASALT_SOURCE_DIR}")
  endif()
  message(STATUS "basalt: applied ${BASALT_PATCH}")
else()
  message(STATUS "basalt: patch already applied")
endif()

if(NOT DEFINED BASALT_MODELS)
  set(BASALT_MODELS "museglimmer" CACHE STRING "Basalt models to build (muse only needs museglimmer)")
endif()
set(BASALT_PYTHON_ENV OFF CACHE BOOL "Do not build Basalt's server Python environment" FORCE)

add_subdirectory("${BASALT_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/basalt" EXCLUDE_FROM_ALL)

# Glaze (JSON + HTTP server) and standalone Asio are pinned git submodules.
set(GLAZE_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/glaze"
    CACHE PATH "Glaze source dir (pinned submodule)")
set(ASIO_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/asio"
    CACHE PATH "Asio source dir (pinned submodule)")
if(NOT EXISTS "${GLAZE_SOURCE_DIR}/include/glaze/glaze.hpp")
  message(FATAL_ERROR "glaze submodule missing at ${GLAZE_SOURCE_DIR}: run `git submodule update --init --recursive`")
endif()
if(NOT EXISTS "${ASIO_SOURCE_DIR}/asio/include/asio.hpp")
  message(FATAL_ERROR "asio submodule missing at ${ASIO_SOURCE_DIR}: run `git submodule update --init --recursive`")
endif()
set(glaze_INSTALL OFF CACHE BOOL "Do not install bundled Glaze" FORCE)
add_subdirectory("${GLAZE_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/glaze" EXCLUDE_FROM_ALL)
add_library(muse_asio INTERFACE)
target_include_directories(muse_asio INTERFACE "${ASIO_SOURCE_DIR}/asio/include")
target_compile_definitions(muse_asio INTERFACE ASIO_STANDALONE)

set(BASALT_LIBS
  museglimmer_kernels
  kernels
  prefill_fp4
  prefill_mxfp8
  mmq
  ggml_quants
  tokenizer
  core
  model_file
  platform
  museglimmer_vision_prep
  vision_core
)

find_package(Threads REQUIRED)
add_library(muse_core STATIC src/manifest.cpp src/model.cpp src/engine.cpp src/vision.cpp
  src/mmvq_iq_mma.cu src/fused_ops.cu
  src/wgemm_cuda/window_gemm.cu src/wgemm_cuda/window_gemm_f8.cu src/wgemm_cuda/window_gemm_nvfp4.cu)
target_include_directories(muse_core PUBLIC
  ${BASALT_SOURCE_DIR}/include ${BASALT_SOURCE_DIR}/src src ${CUDAToolkit_INCLUDE_DIRS})
# Basalt targets x86-64 AVX2+FMA as its CPU floor (AVX-512 paths are compiled
# separately and runtime-probed). Muse's own host TUs only need that baseline.
target_compile_options(muse_core PUBLIC -O3 -g -mavx2 -mfma)
target_link_libraries(muse_core PUBLIC
  ${BASALT_LIBS}
  CUDA::cudart CUDA::cuda_driver Threads::Threads
)

add_executable(muse src/main.cpp src/chat.cpp src/server.cpp)
target_compile_features(muse PRIVATE cxx_std_23)
target_link_libraries(muse PRIVATE
  muse_core
  glaze::glaze muse_asio
)
set_property(TARGET muse PROPERTY BUILD_RPATH /opt/cuda/lib64)

add_executable(muse-bench src/bench.cpp)
target_link_libraries(muse-bench PRIVATE muse_core)
set_property(TARGET muse-bench PROPERTY BUILD_RPATH /opt/cuda/lib64)
