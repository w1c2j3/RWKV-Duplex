cmake_minimum_required(VERSION 3.24)

set(RWKV_GPU_BACKEND "HIP" CACHE STRING "GPU backend (HIP for MI250 or CUDA)")
set_property(CACHE RWKV_GPU_BACKEND PROPERTY STRINGS HIP CUDA)
string(TOUPPER "${RWKV_GPU_BACKEND}" RWKV_GPU_BACKEND)

if(RWKV_GPU_BACKEND STREQUAL "HIP")
  project(rwkv_duplex_v4 LANGUAGES CXX HIP)
  set(V4_GPU_LANG HIP)
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_link_options(-no-pie)
  endif()
elseif(RWKV_GPU_BACKEND STREQUAL "CUDA")
  project(rwkv_duplex_v4 LANGUAGES CXX CUDA)
  set(V4_GPU_LANG CUDA)
else()
  message(FATAL_ERROR "RWKV_GPU_BACKEND must be HIP or CUDA")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Configure rwkv-lightning-v1.8.20 submodule (provides rwkv::backend, rwkv::training, merge & quantize tools)
set(RWKV7_STATE_TUNING ON CACHE BOOL "Build rwkv::training BF16 engine" FORCE)
set(RWKV7_FAST_BUILD_TESTS OFF CACHE BOOL "Skip upstream tests" FORCE)
set(RWKV_BUILD_PEFT_MERGE ON CACHE BOOL "Build rwkv_peft_weight_merge for MiSS/NoRA merging" FORCE)

if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/rwkv-lightning-v1.8.20/CMakeLists.txt")
  message(FATAL_ERROR "rwkv-lightning-v1.8.20 submodule not initialized. Run: git submodule update --init")
endif()

add_subdirectory(rwkv-lightning-v1.8.20 EXCLUDE_FROM_ALL)

# Helper: compile unified GPU .hip sources with either HIP or CUDA
function(v4_set_gpu_sources)
  foreach(src IN LISTS ARGN)
    set_source_files_properties("${src}" PROPERTIES LANGUAGE ${V4_GPU_LANG})
  endforeach()
endfunction()

# 1. C++/HIP BF16 SenseVoice-Small Encoder (zero PyTorch, zero ONNX/MIGraphX)
set(V4_SV_GPU_SRC cpp_v4/audio/sensevoice_hip.hip)
v4_set_gpu_sources(${V4_SV_GPU_SRC})
add_library(v4_sensevoice_hip STATIC ${V4_SV_GPU_SRC})
target_include_directories(v4_sensevoice_hip PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/cpp_v4)
target_link_libraries(v4_sensevoice_hip PUBLIC rwkv::training)

# 2. C++/HIP Control Branch Ops (AudioAdapter + EmoEvtProj + AgentStateEmb + TurnHead + LN0/ln_out)
set(V4_CTRL_GPU_SRC cpp_v4/thinker/ctrl_head_ops.hip)
v4_set_gpu_sources(${V4_CTRL_GPU_SRC})
add_library(v4_ctrl_ops STATIC ${V4_CTRL_GPU_SRC})
target_include_directories(v4_ctrl_ops PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/cpp_v4)
target_link_libraries(v4_ctrl_ops PUBLIC rwkv::training)

# 2b. Stage B Zero-ASR Content Audio Projector Ops (2x stacked SenseVoice 1024 -> 4096 -> 2560 + AUD_BOS/EOS)
set(V4_CONTENT_GPU_SRC cpp_v4/thinker/content_audio_ops.hip)
v4_set_gpu_sources(${V4_CONTENT_GPU_SRC})
add_library(v4_content_ops STATIC ${V4_CONTENT_GPU_SRC})
target_include_directories(v4_content_ops PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/cpp_v4)
target_link_libraries(v4_content_ops PUBLIC rwkv::training)

# 3. Offline C++/HIP Control Feature Extractor (100% same SenseVoice path as online inference)
add_executable(duplex_extract_ctrl cpp_v4/train/duplex_extract_ctrl.cpp)
target_include_directories(duplex_extract_ctrl PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cpp_v4)
target_link_libraries(duplex_extract_ctrl PRIVATE v4_sensevoice_hip rwkv::training)

# 3b. Stage B Zero-ASR Content Feature Extractor (batched SenseVoice full features, NO CTC head!)
add_executable(duplex_extract_content cpp_v4/train/duplex_extract_content.cpp)
target_include_directories(duplex_extract_content PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cpp_v4)
target_link_libraries(duplex_extract_content PRIVATE v4_sensevoice_hip rwkv::backend rwkv::training)

# 4. Native MI250 C++/HIP Control-State Trainer + G0 Parity & G1 Ablation Gate
add_executable(duplex_train_ctrl cpp_v4/train/duplex_train_ctrl.cpp)
target_include_directories(duplex_train_ctrl PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cpp_v4)
target_link_libraries(duplex_train_ctrl PRIVATE v4_ctrl_ops v4_sensevoice_hip rwkv::training rwkv::backend)

# 4b. Stage B Zero-ASR Content-State Trainer + G0-B Self-Test Gate
add_executable(duplex_train_content cpp_v4/train/duplex_train_content.cpp)
target_include_directories(duplex_train_content PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cpp_v4)
target_link_libraries(duplex_train_content PRIVATE v4_content_ops v4_ctrl_ops v4_sensevoice_hip rwkv::training rwkv::backend)

# 5. Pure C++/HIP Dual-State Verification & Offline WAV/Dialog Engine CLI
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cpp_v4/thinker/dual_state_engine.cpp")
  add_executable(duplex_v4_cli
    cpp_v4/thinker/dual_state_engine.cpp
    cpp_v4/thinker/duplex_v4_cli.cpp
  )
  target_include_directories(duplex_v4_cli PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cpp_v4)
  target_link_libraries(duplex_v4_cli PRIVATE v4_sensevoice_hip v4_ctrl_ops v4_content_ops rwkv::backend rwkv::training)
endif()
