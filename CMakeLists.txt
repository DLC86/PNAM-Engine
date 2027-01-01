cmake_minimum_required(VERSION 3.24)
project(paranam_cpugrad LANGUAGES C CXX)

# Standalone PNAM-Engine can fetch the exact MIT compute backend. An embedding
# build (ParaNAM Trainer) may supply its already checked-out pinned tree.
set(PNAM_COMPUTE_PIN "bfc9b22b827db8ad95ee4336bfe92e0369c225c5")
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
add_library(paranam_cpugrad SHARED engine.cpp)
target_compile_features(paranam_cpugrad PRIVATE cxx_std_20)
# cpugrad includes C++20 <format>; Ubuntu 22.04 toolchains (GCC 11/12,
# Clang 14) do not ship it. Probe the real header and fall back to the
# minimal compat shim only when it is missing.
include(CheckCXXSourceCompiles)
if(MSVC)
  # clang-cl uses the MSVC driver syntax as well. A GNU-style -std=c++20
  # probe can fail even with a working MSVC STL, selecting the format shim
  # that shadows the real header required by <chrono>.
  set(CMAKE_REQUIRED_FLAGS "/std:c++20")
else()
  set(CMAKE_REQUIRED_FLAGS "-std=c++20")
endif()
check_cxx_source_compiles("#include <format>
int main(){return (int)std::format(\"{}\",1).size()-1;}" PARANAM_HAS_NATIVE_STD_FORMAT)
unset(CMAKE_REQUIRED_FLAGS)
if(NOT PARANAM_HAS_NATIVE_STD_FORMAT)
  message(STATUS "std::format unavailable: using native/cpugrad/compat shim")
  target_include_directories(paranam_cpugrad BEFORE PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/compat")
endif()
# engine.cpp includes cpugrad/gpugrad headers by bare name (GraphCpu.h,
# GpuGraph.h, LossSpec.h, ...) and NeuralAudio/Eigen headers below them.
# The upstream INTERFACE targets already export those include directories
# (cpugrad/, deps/NeuralAudio/NeuralAudio, gpugrad/, the generated
# SPIR-V .inc directory) and link NeuralAudio (and dl on Linux/macOS,
# delay-loaded Vulkan on Windows); state the include paths explicitly as
# well so the engine does not silently depend on upstream's layout.
target_include_directories(paranam_cpugrad PRIVATE
  "${CPUGRAD_DIR}/cpugrad"
  "${CPUGRAD_DIR}/deps/NeuralAudio/NeuralAudio")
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
  add_library(paranam_cpugrad_${isa} SHARED engine.cpp)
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
endif()
