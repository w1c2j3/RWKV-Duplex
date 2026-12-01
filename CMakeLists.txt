cmake_minimum_required(VERSION 3.24)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native CACHE STRING "CUDA architectures")
endif()

project(rwkv_speechchat_lightning LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

option(WITH_RWKV_LIGHTNING_CUDA "Link rwkv_lightning_cuda in-process engine" OFF)
set(RWKV_LIGHTNING_CUDA_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/rwkv_lightning_cuda"
    CACHE PATH "Path to rwkv_lightning_cuda source tree"
)

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

set(DUPLEX_CORE_SOURCES
    cpp/cuda/modality_fusion.cu
    cpp/src/audio_frontend.cpp
    cpp/src/mock_engines.cpp
    cpp/src/tool_runtime.cpp
    cpp/src/duplex_pipeline.cpp
)

if(WITH_RWKV_LIGHTNING_CUDA)
    if(NOT EXISTS "${RWKV_LIGHTNING_CUDA_DIR}/src/backend/rwkv7_fast_v4.cu")
        message(FATAL_ERROR
            "WITH_RWKV_LIGHTNING_CUDA=ON but rwkv7_fast_v4.cu was not found under "
            "RWKV_LIGHTNING_CUDA_DIR='${RWKV_LIGHTNING_CUDA_DIR}'"
        )
    endif()

    find_package(OpenSSL REQUIRED)

    # Probe optional system jsoncpp; fall back to cpp/compat + rwkv_adapter_lite.cpp if absent
    set(RWKV_JSON_TARGET "")
    find_package(jsoncpp CONFIG QUIET)
    if(TARGET JsonCpp::JsonCpp)
        set(RWKV_JSON_TARGET JsonCpp::JsonCpp)
    elseif(TARGET jsoncpp_lib)
        set(RWKV_JSON_TARGET jsoncpp_lib)
    else()
        find_package(PkgConfig QUIET)
        if(PkgConfig_FOUND)
            pkg_check_modules(RWKV_JSON QUIET IMPORTED_TARGET jsoncpp)
            if(TARGET PkgConfig::RWKV_JSON)
                set(RWKV_JSON_TARGET PkgConfig::RWKV_JSON)
            endif()
        endif()
    endif()

    set(RWKV_LIGHTNING_CORE_SOURCES
        ${RWKV_LIGHTNING_CUDA_DIR}/src/io/pth_archive.cpp
        ${RWKV_LIGHTNING_CUDA_DIR}/src/io/pth_tensor.cpp
        ${RWKV_LIGHTNING_CUDA_DIR}/src/io/pth_writer.cpp
        ${RWKV_LIGHTNING_CUDA_DIR}/quant/modeling/rwkv_quantized.cpp
        ${RWKV_LIGHTNING_CUDA_DIR}/src/miss/kernels.cu
        ${RWKV_LIGHTNING_CUDA_DIR}/src/nora/kernels.cu
        ${RWKV_LIGHTNING_CUDA_DIR}/cuda/rwkv7_v3a_ops.cu
        ${RWKV_LIGHTNING_CUDA_DIR}/cuda/rwkv7_fast_ops_fp16.cu
        ${RWKV_LIGHTNING_CUDA_DIR}/cuda/rwkv7_wkv_fp16_v2.cu
        ${RWKV_LIGHTNING_CUDA_DIR}/cuda/rwkv7_wkv_fp32_v2.cu
        ${RWKV_LIGHTNING_CUDA_DIR}/quant/gemmv/rwkv_w8a16.cu
        ${RWKV_LIGHTNING_CUDA_DIR}/quant/gemmv/rwkv_asym_a16.cu
    )

    if(RWKV_JSON_TARGET)
        message(STATUS "rwkv_lightning_core: using system jsoncpp (${RWKV_JSON_TARGET})")
        list(APPEND RWKV_LIGHTNING_CORE_SOURCES
            ${RWKV_LIGHTNING_CUDA_DIR}/src/miss/adapter.cpp
            ${RWKV_LIGHTNING_CUDA_DIR}/src/io/fingerprint.cpp
        )
    else()
        message(STATUS "rwkv_lightning_core: system jsoncpp not found; using cpp/compat + rwkv_adapter_lite.cpp")
        list(APPEND RWKV_LIGHTNING_CORE_SOURCES
            cpp/src/rwkv_adapter_lite.cpp
        )
    endif()

    add_library(rwkv_lightning_core STATIC ${RWKV_LIGHTNING_CORE_SOURCES})

    # Upstream rwkv-lightning uses C++17 across host and CUDA sources.
    set_target_properties(rwkv_lightning_core PROPERTIES
        CXX_STANDARD 17
        CXX_STANDARD_REQUIRED ON
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
        CUDA_RUNTIME_LIBRARY Shared
    )

    target_include_directories(rwkv_lightning_core
        PUBLIC
            ${RWKV_LIGHTNING_CUDA_DIR}/include
        PRIVATE
            ${RWKV_LIGHTNING_CUDA_DIR}/src
            ${RWKV_LIGHTNING_CUDA_DIR}/src/utils
            ${RWKV_LIGHTNING_CUDA_DIR}/cuda
            ${RWKV_LIGHTNING_CUDA_DIR}/quant/modeling
            ${RWKV_LIGHTNING_CUDA_DIR}/quant/gemmv
    )
    if(NOT RWKV_JSON_TARGET)
        target_include_directories(rwkv_lightning_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/cpp/compat)
    endif()

    target_compile_definitions(rwkv_lightning_core
        PRIVATE
            _IO_FP16_
            RWKV_SAMPLING_NO_TORCH
    )

    target_link_libraries(rwkv_lightning_core
        PUBLIC
            CUDA::cudart
            CUDA::cublas
            CUDA::cublasLt
            OpenSSL::Crypto
            Threads::Threads
    )
    if(RWKV_JSON_TARGET)
        target_link_libraries(rwkv_lightning_core PUBLIC ${RWKV_JSON_TARGET})
    endif()

    list(APPEND DUPLEX_CORE_SOURCES cpp/src/lightning_thinker_engine.cu)
endif()

add_library(duplex_core STATIC ${DUPLEX_CORE_SOURCES})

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

if(WITH_RWKV_LIGHTNING_CUDA)
    target_include_directories(duplex_core
        PRIVATE
            ${RWKV_LIGHTNING_CUDA_DIR}/src
            ${RWKV_LIGHTNING_CUDA_DIR}/src/utils
            ${RWKV_LIGHTNING_CUDA_DIR}/cuda
            ${RWKV_LIGHTNING_CUDA_DIR}/quant/modeling
            ${RWKV_LIGHTNING_CUDA_DIR}/quant/gemmv
    )
    target_compile_definitions(duplex_core
        PUBLIC
            HAVE_RWKV_LIGHTNING_CUDA=1
        PRIVATE
            _IO_FP16_
            RWKV_SAMPLING_NO_TORCH
    )
    target_link_libraries(duplex_core PUBLIC rwkv_lightning_core)
    set_property(TARGET duplex_core PROPERTY CUDA_RUNTIME_LIBRARY Shared)
endif()

target_compile_options(duplex_core
    PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>
)

add_library(duplex_train STATIC
    cpp/src/dataset.cpp
    cpp/src/timeline_synthesizer.cpp
    cpp/cuda/duplex_train_ops.cu
    cpp/src/train_step.cpp
)

target_link_libraries(duplex_train
    PUBLIC
        duplex_core
        CUDA::cudart
        CUDA::cublas
        Threads::Threads
)

if(WITH_RWKV_LIGHTNING_CUDA)
    set_property(TARGET duplex_train PROPERTY CUDA_RUNTIME_LIBRARY Shared)
endif()

target_compile_options(duplex_train
    PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>
)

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

add_executable(test_duplex_dataset
    cpp/tests/test_duplex_dataset.cpp
)
target_link_libraries(test_duplex_dataset PRIVATE duplex_train)
target_compile_options(test_duplex_dataset PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>)
add_test(NAME test_duplex_dataset COMMAND test_duplex_dataset)

add_executable(test_duplex_train_ops
    cpp/tests/test_duplex_train_ops.cu
)
target_link_libraries(test_duplex_train_ops PRIVATE duplex_train)
target_compile_options(test_duplex_train_ops PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>)
add_test(NAME test_duplex_train_ops COMMAND test_duplex_train_ops)

if(WITH_RWKV_LIGHTNING_CUDA)
    add_executable(test_lightning_thinker
        cpp/tests/test_lightning_thinker.cpp
    )
    target_link_libraries(test_lightning_thinker PRIVATE duplex_core)
    target_compile_options(test_lightning_thinker PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>)
    add_test(NAME test_lightning_thinker COMMAND test_lightning_thinker)
endif()
