cmake_minimum_required(VERSION 3.24)
project(paranam_cpugrad LANGUAGES C CXX)

# Standalone PNAM-Engine can fetch the exact MIT compute backend. An embedding
# build (ParaNAM Trainer) may supply its already checked-out pinned tree.
set(PNAM_COMPUTE_PIN "ae502e6121d5dae6b184d8b00280482553b6537d")
set(CPUGRAD_DIR "" CACHE PATH "Recursive checkout of the ParaNAM cpugrad fork at the pinned revision")
if(NOT CPUGRAD_DIR)
  include(FetchContent)
  FetchContent_Declare(pnam_compute
    GIT_REPOSITORY https://github.com/DLC86/cpugrad-PNAM.git
    GIT_TAG ${PNAM_COMPUTE_PIN}
    GIT_SUBMODULES_RECURSE TRUE)
  FetchContent_GetProperties(pnam_compute)
  if(NOT pnam_compute_POPULATED)
    FetchContent_Populate(pnam_compute)
  endif()
  set(CPUGRAD_DIR "${pnam_compute_SOURCE_DIR}")
endif()
if(NOT EXISTS "${CPUGRAD_DIR}/cpugrad/PnamA2.h" OR NOT EXISTS "${CPUGRAD_DIR}/cpugrad/ConditionerActivation.h" OR NOT EXISTS "${CPUGRAD_DIR}/cpugrad/PnamAdam.h" OR NOT EXISTS "${CPUGRAD_DIR}/CMakeLists.txt")
  message(FATAL_ERROR "The pinned MIT cpugrad checkout is required")
endif()
if(PARANAM_CPUGRAD_PIN AND NOT PARANAM_CPUGRAD_PIN STREQUAL PNAM_COMPUTE_PIN)
  message(FATAL_ERROR "PNAM-Engine and Trainer require the same cpugrad revision")
endif()
set(PARANAM_CPUGRAD_PIN "${PNAM_COMPUTE_PIN}")
# Level loss is a built-in MIT shader in the new compute backend.
# Drop a stale external-shader entry left by the former engine build.
if(DEFINED CPUGRAD_EXTERNAL_SHADERS)
  list(REMOVE_ITEM CPUGRAD_EXTERNAL_SHADERS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/level_loss.comp")
  set(CPUGRAD_EXTERNAL_SHADERS "${CPUGRAD_EXTERNAL_SHADERS}" CACHE STRING "Additional compute shader source paths" FORCE)
endif()

# AUTO builds gpugrad when the Vulkan SDK (headers + glslc) is found, ON
# makes a missing SDK an error, OFF builds the CPU-only engine. This is
# upstream's own cache variable: setting it here, before add_subdirectory,
# is what configures the fetched tree. build_cpugrad.py resolves AUTO
# itself and passes ON or OFF, so the PARANAM_CPUGRAD_GPU define below
# always matches what was actually linked.
set(CPUGRAD_GPU AUTO CACHE STRING "Build gpugrad, the Vulkan GPU backend: AUTO, ON or OFF")
set_property(CACHE CPUGRAD_GPU PROPERTY STRINGS AUTO ON OFF)
set(_cpugrad_gpu_modes AUTO ON OFF)
if(NOT CPUGRAD_GPU IN_LIST _cpugrad_gpu_modes)
  message(FATAL_ERROR "CPUGRAD_GPU must be AUTO, ON or OFF, not '${CPUGRAD_GPU}'")
endif()
set(CPUGRAD_BUILD_TESTS OFF CACHE BOOL "" FORCE)

if(APPLE)
  # Link the SDK's dylib loader, not vulkan.framework, which is not bundled
  # (same as the retired Vulkan build). gpugrad dlopens the loader at run time on
  # macOS/Linux; this keeps FindVulkan and the install rpath pointed at
  # the loader the frozen app ships.
  set(CMAKE_FIND_FRAMEWORK NEVER)
endif()

add_subdirectory("${CPUGRAD_DIR}" cpugrad-pnam)

find_package(Threads REQUIRED)
add_library(paranam_cpugrad SHARED engine.cpp training_files.cpp training_model_layout.cpp)
target_compile_features(paranam_cpugrad PRIVATE cxx_std_20)
# Engine graph/loss headers do not require std::format. Avoid injecting a
# compatibility overload into namespace std (Apple libc++ can expose its own
# overloads indirectly even when the deployment target cannot use them).
include(CheckCXXSourceCompiles)
# engine.cpp includes cpugrad/gpugrad headers by bare name (GraphCpu.h,
# GpuGraph.h, LossSpec.h, ...) and NeuralAudio/Eigen headers below them.
# The upstream INTERFACE targets already export those include directories
# (cpugrad/, deps/NeuralAudio/NeuralAudio, gpugrad/, the generated
# SPIR-V .inc directory) and link NeuralAudio (and dl on Linux/macOS,
# delay-loaded Vulkan on Windows); state the include paths explicitly as
# well so the engine does not silently depend on upstream's layout.
target_include_directories(paranam_cpugrad PRIVATE
  "${CPUGRAD_DIR}/cpugrad"
  "${CPUGRAD_DIR}/deps/NeuralAudio/NeuralAudio"
  "${CPUGRAD_DIR}/deps/NeuralAudio/deps/json")
if(EXISTS "${CPUGRAD_DIR}/deps/NeuralAudio/deps/eigen/Eigen/Core")
  target_include_directories(paranam_cpugrad PRIVATE
    "${CPUGRAD_DIR}/deps/NeuralAudio/deps/eigen")
endif()
target_link_libraries(paranam_cpugrad PRIVATE cpugrad NeuralAudio Threads::Threads)
if(TARGET gpugrad)
  target_include_directories(paranam_cpugrad PRIVATE "${CPUGRAD_DIR}/gpugrad")
  target_link_libraries(paranam_cpugrad PRIVATE gpugrad)
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux" OR APPLE)
    # gpugrad dlopens the Vulkan loader; engine.cpp needs libdl too.
    target_link_libraries(paranam_cpugrad PRIVATE ${CMAKE_DL_LIBS})
  endif()
  target_compile_definitions(paranam_cpugrad PRIVATE PARANAM_CPUGRAD_GPU=1)
else()
  # CPU-only build (no Vulkan SDK): engine.cpp guards every gpugrad
  # reference with PNAM_CPUGRAD_NO_GPU and its GPU entry points report
  # that clearly; PARANAM_CPUGRAD_GPU=0 keeps build-side probes honest.
  target_compile_definitions(paranam_cpugrad PRIVATE
    PARANAM_CPUGRAD_GPU=0 PNAM_CPUGRAD_NO_GPU)
endif()
if(MSVC)
  # adam_update must stay bit-identical to the Python/Fast CPU math.
  target_compile_options(paranam_cpugrad PRIVATE /fp:precise)
else()
  target_compile_options(paranam_cpugrad PRIVATE -ffp-contract=off)
endif()
if(PARANAM_CPUGRAD_PIN)
  target_compile_definitions(paranam_cpugrad PRIVATE PARANAM_CPUGRAD_PIN="${PARANAM_CPUGRAD_PIN}")
endif()

if(MSVC)
  # Template-heavy headers (Eigen/cpugrad), same baseline as Fast CPU.
  target_compile_options(paranam_cpugrad PRIVATE /bigobj /arch:AVX2)
  if(TARGET gpugrad)
    # The Vulkan loader is delay-loaded so the DSO still loads (and the
    # CPU engine still runs) on machines without one. gpugrad's INTERFACE
    # already carries this; repeat it here so the shipped library keeps
    # the property even if upstream drops it. Applies to clang-cl too,
    # which CMake reports as MSVC.
    target_link_options(paranam_cpugrad PRIVATE /DELAYLOAD:vulkan-1.dll)
    target_link_libraries(paranam_cpugrad PRIVATE delayimp)
  endif()
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
  # Same baseline as /arch:AVX2 on Windows. Without it the compiler
  # targets plain x86-64 and Eigen falls back to SSE2.
  target_compile_options(paranam_cpugrad PRIVATE -mavx2 -mfma)
endif()

if(APPLE)
  # The source build can find the SDK; the frozen app can find its bundled loader.
  set_target_properties(paranam_cpugrad PROPERTIES
    INSTALL_RPATH "@loader_path;@loader_path/.."
    INSTALL_RPATH_USE_LINK_PATH TRUE)
endif()
install(TARGETS paranam_cpugrad RUNTIME DESTINATION . LIBRARY DESTINATION .)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
  check_cxx_source_compiles("#include <immintrin.h>
__attribute__((target(\"amx-tile,amx-bf16\"))) void f(){_tile_zero(0);}
int main(){return 0;}" PARANAM_CPUGRAD_HAS_AMX)
  if(PARANAM_CPUGRAD_HAS_AMX)
    target_sources(paranam_cpugrad PRIVATE "${CPUGRAD_DIR}/cpugrad/amx_outer.cpp")
    target_compile_definitions(paranam_cpugrad PRIVATE CPUGRAD_AMX_OUTER)
  endif()
endif()

option(PARANAM_CPUGRAD_CPU_ISA_VARIANTS "Build optional CPU SIMD libraries" ON)
function(add_cpugrad_cpu_variant isa)
  add_library(paranam_cpugrad_${isa} SHARED engine.cpp training_files.cpp training_model_layout.cpp)
  target_compile_features(paranam_cpugrad_${isa} PRIVATE cxx_std_20)
  get_target_property(includes paranam_cpugrad INCLUDE_DIRECTORIES)
  target_include_directories(paranam_cpugrad_${isa} PRIVATE ${includes})
  target_link_libraries(paranam_cpugrad_${isa} PRIVATE cpugrad NeuralAudio Threads::Threads)
  target_compile_definitions(paranam_cpugrad_${isa} PRIVATE PNAM_CPUGRAD_NO_GPU PARANAM_CPUGRAD_GPU=0 PARANAM_CPUGRAD_PIN="${PARANAM_CPUGRAD_PIN}")
  if(MSVC)
    target_compile_options(paranam_cpugrad_${isa} PRIVATE /bigobj /fp:precise ${ARGN})
  else()
    target_compile_options(paranam_cpugrad_${isa} PRIVATE -ffp-contract=off ${ARGN})
  endif()
  if(isa MATCHES "^sve")
    target_compile_definitions(paranam_cpugrad_${isa} PRIVATE EIGEN_ARM64_USE_SVE)
  endif()
  if(PARANAM_CPUGRAD_HAS_AMX)
    target_sources(paranam_cpugrad_${isa} PRIVATE "${CPUGRAD_DIR}/cpugrad/amx_outer.cpp")
    target_compile_definitions(paranam_cpugrad_${isa} PRIVATE CPUGRAD_AMX_OUTER)
  endif()
  install(TARGETS paranam_cpugrad_${isa} RUNTIME DESTINATION . LIBRARY DESTINATION .)
endfunction()

function(check_cpugrad_simd result)
  string(JOIN " " CMAKE_REQUIRED_FLAGS ${ARGN})
  set(CMAKE_REQUIRED_INCLUDES "${CPUGRAD_DIR}/deps/NeuralAudio/deps/eigen")
  check_cxx_source_compiles("#include <Eigen/Core>
int main(){float v=1; auto p=Eigen::internal::pset1<Eigen::internal::packet_traits<float>::type>(v); return Eigen::internal::pfirst(p)==1 ? 0 : 1;}" ${result})
  set(${result} ${${result}} PARENT_SCOPE)
endfunction()
if(PARANAM_CPUGRAD_CPU_ISA_VARIANTS)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x64)$")
    if(MSVC)
      set(isa_flags /arch:AVX512)
    else()
      set(isa_flags -mavx2 -mfma -mavx512f -mavx512dq -mavx512bw -mavx512vl -mavx512cd)
    endif()
    check_cpugrad_simd(PARANAM_CPUGRAD_HAS_AVX512 ${isa_flags})
    if(PARANAM_CPUGRAD_HAS_AVX512)
      add_cpugrad_cpu_variant(avx512 ${isa_flags})
    endif()
  elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
    foreach(isa IN ITEMS sve sve2)
      set(isa_flag "-march=armv8-a+${isa}")
      string(TOUPPER "${isa}" isa_upper)
      check_cpugrad_simd(PARANAM_CPUGRAD_HAS_${isa_upper} "${isa_flag}" -msve-vector-bits=128 -DEIGEN_ARM64_USE_SVE)
      if(PARANAM_CPUGRAD_HAS_${isa_upper})
        add_cpugrad_cpu_variant(${isa} "${isa_flag}" -msve-vector-bits=128)
      endif()
    endforeach()
  endif()
endif()

# Opt-in so legacy Trainer builds still produce exactly the same ABI library.
option(PNAM_ENGINE_BUILD_CLI "Build the headless pnam command-line tool" OFF)
if(PNAM_ENGINE_BUILD_CLI)
  add_executable(pnam_cli cli/main.cpp)
  set_target_properties(pnam_cli PROPERTIES OUTPUT_NAME pnam)
  target_compile_features(pnam_cli PRIVATE cxx_std_17)
  target_include_directories(pnam_cli PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(pnam_cli PRIVATE paranam_cpugrad)
  if(APPLE)
    set_target_properties(pnam_cli PROPERTIES INSTALL_RPATH "@loader_path")
  elseif(UNIX)
    set_target_properties(pnam_cli PROPERTIES INSTALL_RPATH "$ORIGIN")
  endif()
  install(TARGETS pnam_cli RUNTIME DESTINATION .)
endif()

option(PNAM_ENGINE_BUILD_TESTS "Build native ABI smoke tests" OFF)
if(PNAM_ENGINE_BUILD_TESTS)
  enable_testing()
  add_executable(pnam_engine_smoke tests/smoke.cpp)
  target_include_directories(pnam_engine_smoke PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(pnam_engine_smoke PRIVATE paranam_cpugrad)
  add_test(NAME pnam_engine_smoke COMMAND pnam_engine_smoke)
  add_executable(pnam_engine_conditioner tests/conditioner.cpp)
  target_include_directories(pnam_engine_conditioner PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${CPUGRAD_DIR}/cpugrad")
  target_link_libraries(pnam_engine_conditioner PRIVATE paranam_cpugrad)
  add_test(NAME pnam_engine_conditioner COMMAND pnam_engine_conditioner)
  add_executable(pnam_engine_metadata tests/metadata.cpp)
  target_include_directories(pnam_engine_metadata PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(pnam_engine_metadata PRIVATE paranam_cpugrad)
  add_test(NAME pnam_engine_metadata COMMAND pnam_engine_metadata)
  add_executable(pnam_engine_initialization tests/initialization.cpp)
  target_include_directories(pnam_engine_initialization PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(pnam_engine_initialization PRIVATE paranam_cpugrad)
  add_test(NAME pnam_engine_initialization COMMAND pnam_engine_initialization)
  add_executable(pnam_engine_training_state tests/training_state.cpp)
  target_include_directories(pnam_engine_training_state PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(pnam_engine_training_state PRIVATE paranam_cpugrad)
  add_test(NAME pnam_engine_training_state COMMAND pnam_engine_training_state)
  add_executable(pnam_engine_checkpoint tests/checkpoint.cpp)
  target_include_directories(pnam_engine_checkpoint PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(pnam_engine_checkpoint PRIVATE paranam_cpugrad)
  add_test(NAME pnam_engine_checkpoint COMMAND pnam_engine_checkpoint)
  add_executable(pnam_engine_training_checkpoint tests/training_checkpoint.cpp)
  target_include_directories(pnam_engine_training_checkpoint PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(pnam_engine_training_checkpoint PRIVATE paranam_cpugrad)
  add_test(NAME pnam_engine_training_checkpoint COMMAND pnam_engine_training_checkpoint)
  add_executable(pnam_engine_training_session tests/training_session.cpp)
  target_include_directories(pnam_engine_training_session PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(pnam_engine_training_session PRIVATE paranam_cpugrad)
  add_test(NAME pnam_engine_training_session COMMAND pnam_engine_training_session)
  add_executable(pnam_engine_training_telemetry tests/training_telemetry.cpp)
  target_include_directories(pnam_engine_training_telemetry PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(pnam_engine_training_telemetry PRIVATE paranam_cpugrad)
  add_test(NAME pnam_engine_training_telemetry COMMAND pnam_engine_training_telemetry)
  add_executable(pnam_engine_training_files tests/training_files.cpp)
  target_include_directories(pnam_engine_training_files PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(pnam_engine_training_files PRIVATE paranam_cpugrad)
  add_test(NAME pnam_engine_training_files COMMAND pnam_engine_training_files)
  add_executable(pnam_engine_training_control tests/training_control.cpp)
  target_include_directories(pnam_engine_training_control PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(pnam_engine_training_control PRIVATE paranam_cpugrad)
  add_test(NAME pnam_engine_training_control COMMAND pnam_engine_training_control)
  add_executable(pnam_engine_training_progress tests/training_progress.cpp)
  target_include_directories(pnam_engine_training_progress PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(pnam_engine_training_progress PRIVATE paranam_cpugrad Threads::Threads)
  add_test(NAME pnam_engine_training_progress COMMAND pnam_engine_training_progress)
  add_executable(pnam_engine_training_buffers tests/training_buffers.cpp)
  target_include_directories(pnam_engine_training_buffers PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(pnam_engine_training_buffers PRIVATE paranam_cpugrad)
  add_test(NAME pnam_engine_training_buffers COMMAND pnam_engine_training_buffers)
  add_executable(pnam_engine_training_dataset tests/training_dataset.cpp)
  target_compile_features(pnam_engine_training_dataset PRIVATE cxx_std_17)
  target_include_directories(pnam_engine_training_dataset PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(pnam_engine_training_dataset PRIVATE paranam_cpugrad)
  add_test(NAME pnam_engine_training_dataset COMMAND pnam_engine_training_dataset)
  add_executable(pnam_engine_export_weight_compaction tests/export_weight_compaction.cpp)
  target_include_directories(pnam_engine_export_weight_compaction PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${CPUGRAD_DIR}/deps/NeuralAudio/deps/json")
  target_link_libraries(pnam_engine_export_weight_compaction PRIVATE paranam_cpugrad)
  add_test(NAME pnam_engine_export_weight_compaction COMMAND pnam_engine_export_weight_compaction)
  add_executable(pnam_engine_export_finalization tests/export_finalization.cpp)
  target_include_directories(pnam_engine_export_finalization PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${CPUGRAD_DIR}/deps/NeuralAudio/deps/json")
  target_link_libraries(pnam_engine_export_finalization PRIVATE paranam_cpugrad)
  add_test(NAME pnam_engine_export_finalization COMMAND pnam_engine_export_finalization)
  add_executable(pnam_engine_training_batch_plan tests/training_batch_plan.cpp)
  target_include_directories(pnam_engine_training_batch_plan PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(pnam_engine_training_batch_plan PRIVATE paranam_cpugrad)
  add_test(NAME pnam_engine_training_batch_plan COMMAND pnam_engine_training_batch_plan)
  add_executable(pnam_engine_training_model_layout tests/training_model_layout.cpp)
  target_include_directories(pnam_engine_training_model_layout PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(pnam_engine_training_model_layout PRIVATE paranam_cpugrad)
  add_test(NAME pnam_engine_training_model_layout COMMAND pnam_engine_training_model_layout)
endif()

if(PNAM_ENGINE_BUILD_TESTS AND PNAM_ENGINE_BUILD_CLI)
  add_test(NAME pnam_cli_info COMMAND pnam_cli info)
  if(CPUGRAD_GPU STREQUAL "ON")
    set(pnam_cli_gpu true)
  else()
    # The standalone CI uses explicit ON/OFF. AUTO's resolved capability is
    # already reported by the ABI, so do not impose an expected value there.
    set(pnam_cli_gpu false)
  endif()
  if(NOT CPUGRAD_GPU STREQUAL "AUTO")
    set_tests_properties(pnam_cli_info PROPERTIES
      PASS_REGULAR_EXPRESSION "\"gpu_compiled\":${pnam_cli_gpu}")
  endif()
  add_test(NAME pnam_cli_probe_cpu COMMAND pnam_cli probe-cpu)
  add_test(NAME pnam_cli_help COMMAND pnam_cli --help)
  add_test(NAME pnam_cli_reject_unknown COMMAND pnam_cli unexpected-command)
  set_tests_properties(pnam_cli_reject_unknown PROPERTIES WILL_FAIL TRUE)
endif()
