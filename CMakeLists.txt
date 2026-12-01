cmake_minimum_required(VERSION 3.24)
project(rwkv_speechchat_lightning LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()

option(WITH_RWKV_LIGHTNING_CUDA "Link third_party/rwkv_lightning_cuda when present" OFF)

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

add_library(duplex_core STATIC
    cpp/cuda/modality_fusion.cu
    cpp/src/audio_frontend.cpp
    cpp/src/mock_engines.cpp
    cpp/src/tool_runtime.cpp
    cpp/src/duplex_pipeline.cpp
)

target_include_directories(duplex_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/cpp/include
        ${CMAKE_CURRENT_SOURCE_DIR}/cpp/cuda
)

target_link_libraries(duplex_core
    PUBLIC
        CUDA::cudart
        Threads::Threads
)

target_compile_options(duplex_core
    PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>
)

if(WITH_RWKV_LIGHTNING_CUDA)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/rwkv_lightning_cuda/CMakeLists.txt")
        add_subdirectory(third_party/rwkv_lightning_cuda)
        target_compile_definitions(duplex_core PUBLIC HAVE_RWKV_LIGHTNING_CUDA=1)
        # Hook: target_link_libraries(duplex_core PUBLIC rwkv_lightning_cuda_engine)
    else()
        message(FATAL_ERROR "WITH_RWKV_LIGHTNING_CUDA=ON but third_party/rwkv_lightning_cuda is missing")
    endif()
endif()

enable_testing()

add_executable(test_modality_fusion
    cpp/tests/test_modality_fusion.cu
)
target_link_libraries(test_modality_fusion PRIVATE duplex_core)
target_compile_options(test_modality_fusion PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>)
add_test(NAME test_modality_fusion COMMAND test_modality_fusion)

add_executable(test_duplex_loop
    cpp/tests/test_duplex_loop.cpp
)
target_link_libraries(test_duplex_loop PRIVATE duplex_core)
target_compile_options(test_duplex_loop PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>)
add_test(NAME test_duplex_loop COMMAND test_duplex_loop)
