cmake_minimum_required(VERSION 3.24)

set(RWKV_GPU_BACKEND "HIP" CACHE STRING "GPU backend (HIP for MI250 or CUDA)")
set_property(CACHE RWKV_GPU_BACKEND PROPERTY STRINGS HIP CUDA)
string(TOUPPER "${RWKV_GPU_BACKEND}" RWKV_GPU_BACKEND)

get_property(_v4_is_multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(NOT _v4_is_multi_config AND (NOT DEFINED CMAKE_BUILD_TYPE OR "${CMAKE_BUILD_TYPE}" STREQUAL ""))
  set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Choose the type of build." FORCE)
endif()

if(RWKV_GPU_BACKEND STREQUAL "HIP")
  if(NOT DEFINED CMAKE_HIP_ARCHITECTURES OR "${CMAKE_HIP_ARCHITECTURES}" STREQUAL "")
    set(CMAKE_HIP_ARCHITECTURES "native")
  endif()
  project(rwkv_duplex_v4 LANGUAGES CXX HIP)
  set(V4_GPU_LANG HIP)
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_link_options(-no-pie)
  endif()
elseif(RWKV_GPU_BACKEND STREQUAL "CUDA")
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES "native")
  endif()
  set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
  project(rwkv_duplex_v4 LANGUAGES CXX CUDA)
  set(V4_GPU_LANG CUDA)
else()
  message(FATAL_ERROR "RWKV_GPU_BACKEND must be HIP or CUDA")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(RWKV_GPU_BACKEND STREQUAL "HIP")
  set(CMAKE_HIP_STANDARD 17)
  set(CMAKE_HIP_STANDARD_REQUIRED ON)
  set(CMAKE_HIP_EXTENSIONS OFF)
elseif(RWKV_GPU_BACKEND STREQUAL "CUDA")
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(CMAKE_CUDA_EXTENSIONS OFF)
  set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
endif()

# Configure rwkv-lightning-v1.8.20 submodule (provides rwkv::backend, rwkv::training, merge & quantize tools)
set(RWKV7_STATE_TUNING ON CACHE BOOL "Build rwkv::training BF16 engine" FORCE)
set(RWKV7_FAST_BUILD_TESTS OFF CACHE BOOL "Skip upstream tests" FORCE)
set(RWKV_BUILD_PEFT_MERGE ON CACHE BOOL "Build rwkv_peft_weight_merge for MiSS/NoRA merging" FORCE)

if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/rwkv-lightning-v1.8.20/CMakeLists.txt")
  message(FATAL_ERROR "rwkv-lightning-v1.8.20 submodule not initialized. Run: git submodule update --init")
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/build/_sysroot/usr")
  list(APPEND CMAKE_PREFIX_PATH "${CMAKE_CURRENT_SOURCE_DIR}/build/_sysroot/usr")
endif()

add_subdirectory(rwkv-lightning-v1.8.20 EXCLUDE_FROM_ALL)

# Helper: compile unified GPU .hip sources with either HIP or CUDA
function(v4_set_gpu_sources)
  foreach(src IN LISTS ARGN)
    set_source_files_properties("${src}" PROPERTIES LANGUAGE ${V4_GPU_LANG})
  endforeach()
endfunction()

function(v4_optimize_target target_name)
  if(COMMAND rwkv_optimize_target)
    rwkv_optimize_target(${target_name})
  else()
    target_compile_definitions(${target_name} PRIVATE
      $<$<NOT:$<CONFIG:Debug>>:NDEBUG>
    )
    if(NOT MSVC)
      target_compile_options(${target_name} PRIVATE
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CONFIG:Debug>>>:-O3>
        $<$<AND:$<COMPILE_LANGUAGE:HIP>,$<NOT:$<CONFIG:Debug>>>:-O3>
      )
    endif()
  endif()
  if(NOT MSVC)
    target_compile_options(${target_name} PRIVATE
      $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CONFIG:Debug>>>:-O3>
    )
  endif()
endfunction()

# 1. C++/HIP BF16 SenseVoice-Small & Pure RWKV-7 Causal Ear Encoder (zero PyTorch, zero ONNX/MIGraphX)
set(V4_SV_GPU_SRC
  cpp_v4/audio/rwkv_ear_ops.hip
  cpp_v4/audio/sensevoice_hip.hip
)
v4_set_gpu_sources(${V4_SV_GPU_SRC})
add_library(v4_sensevoice_hip STATIC ${V4_SV_GPU_SRC})
target_include_directories(v4_sensevoice_hip PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/cpp_v4)
target_link_libraries(v4_sensevoice_hip PUBLIC rwkv::training)
v4_optimize_target(v4_sensevoice_hip)

# 2. C++/HIP Control Branch Ops (AudioAdapter + EmoEvtProj + AgentStateEmb + TurnHead + LN0/ln_out)
set(V4_CTRL_GPU_SRC cpp_v4/thinker/ctrl_head_ops.hip)
v4_set_gpu_sources(${V4_CTRL_GPU_SRC})
add_library(v4_ctrl_ops STATIC ${V4_CTRL_GPU_SRC})
target_include_directories(v4_ctrl_ops PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/cpp_v4)
target_link_libraries(v4_ctrl_ops PUBLIC rwkv::training)
v4_optimize_target(v4_ctrl_ops)

# 2b. Stage B Zero-ASR Content Audio Projector Ops (2x stacked SenseVoice 1024 -> 4096 -> 2560 + AUD_BOS/EOS)
set(V4_CONTENT_GPU_SRC cpp_v4/thinker/content_audio_ops.hip)
v4_set_gpu_sources(${V4_CONTENT_GPU_SRC})
add_library(v4_content_ops STATIC ${V4_CONTENT_GPU_SRC})
target_include_directories(v4_content_ops PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/cpp_v4)
target_link_libraries(v4_content_ops PUBLIC rwkv::training)
v4_optimize_target(v4_content_ops)

# 3. Offline C++/HIP Control Feature Extractor (100% same SenseVoice path as online inference)
add_executable(duplex_extract_ctrl cpp_v4/train/duplex_extract_ctrl.cpp)
target_include_directories(duplex_extract_ctrl PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cpp_v4)
target_link_libraries(duplex_extract_ctrl PRIVATE v4_sensevoice_hip rwkv::training)
v4_optimize_target(duplex_extract_ctrl)

# 3b. Stage B Zero-ASR Content Feature Extractor (batched SenseVoice full features, NO CTC head!)
add_executable(duplex_extract_content cpp_v4/train/duplex_extract_content.cpp)
target_include_directories(duplex_extract_content PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cpp_v4)
target_link_libraries(duplex_extract_content PRIVATE v4_sensevoice_hip rwkv::backend rwkv::training)
v4_optimize_target(duplex_extract_content)

# 4. Native MI250 C++/HIP Control-State Trainer + G0 Parity & G1 Ablation Gate
add_executable(duplex_train_ctrl cpp_v4/train/duplex_train_ctrl.cpp)
target_include_directories(duplex_train_ctrl PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cpp_v4)
target_link_libraries(duplex_train_ctrl PRIVATE v4_ctrl_ops v4_sensevoice_hip rwkv::training rwkv::backend)
v4_optimize_target(duplex_train_ctrl)

# 4b. Stage B Zero-ASR Content-State Trainer + G0-B Self-Test Gate
add_executable(duplex_train_content cpp_v4/train/duplex_train_content.cpp)
target_include_directories(duplex_train_content PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cpp_v4)
target_link_libraries(duplex_train_content PRIVATE v4_content_ops v4_ctrl_ops v4_sensevoice_hip rwkv::training rwkv::backend)
v4_optimize_target(duplex_train_content)

# 5. Pure C++/HIP Dual-State Verification & Offline WAV/Dialog Engine CLI
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cpp_v4/thinker/dual_state_engine.cpp")
  add_executable(duplex_v4_cli
    cpp_v4/thinker/dual_state_engine.cpp
    cpp_v4/thinker/duplex_v4_cli.cpp
  )
  target_include_directories(duplex_v4_cli PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/cpp_v4
    ${CMAKE_CURRENT_SOURCE_DIR}/rwkv-lightning-v1.8.20/quant/modeling
  )
  target_link_libraries(duplex_v4_cli PRIVATE v4_sensevoice_hip v4_ctrl_ops v4_content_ops rwkv::backend rwkv::training)
  v4_optimize_target(duplex_v4_cli)
endif()

# 6. Optional Pure RWKV-7 Causal Ear vs FP32 CPU Parity & SenseVoice Regression Test
option(V4_BUILD_TESTS "Build v4 C++/GPU verification tests" ON)
if(V4_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_rwkv_ear_parity.cpp")
  add_executable(test_rwkv_ear_parity tests/test_rwkv_ear_parity.cpp)
  target_include_directories(test_rwkv_ear_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cpp_v4)
  target_link_libraries(test_rwkv_ear_parity PRIVATE v4_sensevoice_hip rwkv::backend rwkv::training)
  v4_optimize_target(test_rwkv_ear_parity)
endif()
