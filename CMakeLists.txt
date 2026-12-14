cmake_minimum_required(VERSION 3.24)

project(rwkv_duplex LANGUAGES CXX)

set(RWKV_GPU_BACKEND CUDA CACHE STRING "Lightning backend (CUDA or HIP)")
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
option(BUILD_RWKV_INFERENCE "Build _rwkv_inference Python module via rwkv-lightning-v1.8.20" ON)
option(BUILD_LEGACY_DUPLEX_CPP "Build legacy CUDA C++ duplex CLI and tests" ON)

if(RWKV_GPU_BACKEND STREQUAL "HIP")
    set(BUILD_LEGACY_DUPLEX_CPP OFF CACHE BOOL "Build legacy CUDA C++ duplex CLI and tests" FORCE)
endif()

if(BUILD_RWKV_INFERENCE AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/rwkv-lightning-v1.8.20/CMakeLists.txt")
    set(RWKV7_STATE_TUNING OFF CACHE BOOL "Build upstream training tools")
    set(RWKV7_FAST_BUILD_TESTS OFF CACHE BOOL "Build upstream tests")
    set(RWKV_BUILD_PEFT_MERGE OFF CACHE BOOL "Build upstream merge tool")
    add_subdirectory(rwkv-lightning-v1.8.20 EXCLUDE_FROM_ALL)

    find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
    execute_process(COMMAND "${Python_EXECUTABLE}" -c
        "import pathlib, torch; print(pathlib.Path(torch.__file__).parent / 'include')"
        OUTPUT_VARIABLE TORCH_HEADERS OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
    Python_add_library(_rwkv_inference MODULE WITH_SOABI cpp/inference.cpp)
    target_compile_features(_rwkv_inference PRIVATE cxx_std_17)
    target_include_directories(_rwkv_inference PRIVATE "${TORCH_HEADERS}")
    target_link_libraries(_rwkv_inference PRIVATE rwkv::backend)
    if(RWKV_GPU_BACKEND STREQUAL "CUDA")
        find_package(CUDAToolkit REQUIRED)
        target_link_libraries(_rwkv_inference PRIVATE CUDA::cudart)
    endif()
    set_target_properties(_rwkv_inference PROPERTIES CXX_VISIBILITY_PRESET hidden)
elseif(BUILD_RWKV_INFERENCE)
    message(STATUS "Skipping _rwkv_inference: rwkv-lightning-v1.8.20 submodule not initialized (run git submodule update --init)")
endif()

if(BUILD_LEGACY_DUPLEX_CPP)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native CACHE STRING "CUDA architectures")
endif()
enable_language(CUDA)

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
find_package(OpenSSL REQUIRED)
find_package(Threads REQUIRED)

set(DUPLEX_CORE_SOURCES
    cpp/cuda/modality_fusion.cu
    cpp/cuda/talker_depth_ops.cu
    cpp/src/audio_frontend.cpp
    cpp/src/wav_io.cpp
    cpp/src/mimi_codec.cu
    cpp/src/sensevoice_encoder.cu
    cpp/src/kokoro_talker.cpp
    cpp/src/conv_duplex_engine.cpp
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
        ${RWKV_LIGHTNING_CUDA_DIR}/src/utils/tokenizer.cpp
        ${RWKV_LIGHTNING_CUDA_DIR}/src/inference/rwkv_tokenizer.cpp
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

    list(APPEND DUPLEX_CORE_SOURCES
        cpp/src/lightning_thinker_engine.cu
        cpp/src/rwkv_mimi_talker.cu
    )

    if(NOT EXISTS "${RWKV_LIGHTNING_CUDA_DIR}/src/model/bf16/model_forward.cu")
        message(FATAL_ERROR
            "WITH_RWKV_LIGHTNING_CUDA=ON but src/model/bf16/model_forward.cu was not found under "
            "RWKV_LIGHTNING_CUDA_DIR='${RWKV_LIGHTNING_CUDA_DIR}'"
        )
    endif()

    set(RWKV_BF16_TRAINING_SOURCES
        ${RWKV_LIGHTNING_CUDA_DIR}/src/backend/bf16/ops.cu
        ${RWKV_LIGHTNING_CUDA_DIR}/src/backend/bf16/backward_kernels.cu
        ${RWKV_LIGHTNING_CUDA_DIR}/src/backend/bf16/training_kernels.cu
        ${RWKV_LIGHTNING_CUDA_DIR}/src/model/bf16/block_forward.cu
        ${RWKV_LIGHTNING_CUDA_DIR}/src/model/bf16/block_backward.cu
        ${RWKV_LIGHTNING_CUDA_DIR}/src/model/bf16/model_forward.cu
        ${RWKV_LIGHTNING_CUDA_DIR}/src/model/bf16/model_backward.cpp
        ${RWKV_LIGHTNING_CUDA_DIR}/src/miss/training_kernels.cu
        ${RWKV_LIGHTNING_CUDA_DIR}/src/nora/training_kernels.cu
        ${RWKV_LIGHTNING_CUDA_DIR}/src/io/bf16_model_loader.cpp
        ${RWKV_LIGHTNING_CUDA_DIR}/cuda/rwkv7_statepassing_clampw.cu
        ${RWKV_LIGHTNING_CUDA_DIR}/cuda/rwkv7_statepassing_clampw.cpp
    )

    add_library(rwkv_bf16_training_core STATIC ${RWKV_BF16_TRAINING_SOURCES})
    set_target_properties(rwkv_bf16_training_core PROPERTIES
        CXX_STANDARD 17
        CXX_STANDARD_REQUIRED ON
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
        CUDA_RUNTIME_LIBRARY Shared
    )
    target_include_directories(rwkv_bf16_training_core
        PUBLIC
            ${RWKV_LIGHTNING_CUDA_DIR}/include
        PRIVATE
            ${RWKV_LIGHTNING_CUDA_DIR}/src
            ${RWKV_LIGHTNING_CUDA_DIR}/src/utils
            ${RWKV_LIGHTNING_CUDA_DIR}/src/nora
    )
    target_link_libraries(rwkv_bf16_training_core
        PUBLIC
            rwkv_lightning_core
            CUDA::cublas
            CUDA::cublasLt
            CUDA::cudart
    )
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
        CUDA::cublas
        Threads::Threads
        ${CMAKE_DL_LIBS}
)

file(GLOB SHERPA_ONNX_INCLUDE_DIRS
    "${CMAKE_CURRENT_SOURCE_DIR}/.venv/lib/python*/site-packages/sherpa_onnx/include"
)
if(SHERPA_ONNX_INCLUDE_DIRS)
    list(GET SHERPA_ONNX_INCLUDE_DIRS 0 SHERPA_ONNX_INCLUDE_DIR)
    message(STATUS "duplex_core: enabling KokoroTalkerEngine (${SHERPA_ONNX_INCLUDE_DIR})")
    target_include_directories(duplex_core PRIVATE "${SHERPA_ONNX_INCLUDE_DIR}")
    target_compile_definitions(duplex_core PUBLIC HAVE_SHERPA_ONNX_HEADER=1)
endif()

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

set(DUPLEX_TRAIN_SOURCES
    cpp/src/crypto_vault.cpp
    cpp/src/dataset.cpp
    cpp/src/timeline_synthesizer.cpp
    cpp/cuda/duplex_train_ops.cu
    cpp/cuda/talker_depth_train_ops.cu
    cpp/src/train_step.cpp
)
if(WITH_RWKV_LIGHTNING_CUDA)
    list(APPEND DUPLEX_TRAIN_SOURCES
        cpp/src/rwkv7_duplex_trainer.cu
        cpp/src/talker_depth_trainer.cu
    )
endif()

add_library(duplex_train STATIC ${DUPLEX_TRAIN_SOURCES})

target_link_libraries(duplex_train
    PUBLIC
        duplex_core
        CUDA::cudart
        CUDA::cublas
        OpenSSL::Crypto
        Threads::Threads
)

if(WITH_RWKV_LIGHTNING_CUDA)
    target_link_libraries(duplex_train PUBLIC rwkv_bf16_training_core)
    target_include_directories(duplex_train
        PRIVATE
            ${RWKV_LIGHTNING_CUDA_DIR}/include
    )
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

add_executable(test_mimi_codec
    cpp/tests/test_mimi_codec.cpp
)
target_link_libraries(test_mimi_codec PRIVATE duplex_core)
target_compile_options(test_mimi_codec PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>)
add_test(NAME test_mimi_codec COMMAND test_mimi_codec)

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

add_executable(test_talker_depth_train_ops
    cpp/tests/test_talker_depth_train_ops.cu
)
target_link_libraries(test_talker_depth_train_ops PRIVATE duplex_train)
target_compile_options(test_talker_depth_train_ops PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>)
add_test(NAME test_talker_depth_train_ops COMMAND test_talker_depth_train_ops)

add_executable(duplex_pack
    cpp/tools/duplex_pack.cpp
)
target_link_libraries(duplex_pack PRIVATE duplex_train)
target_compile_options(duplex_pack PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>)

add_executable(duplex_wav_pack
    cpp/tools/duplex_wav_pack.cpp
)
target_link_libraries(duplex_wav_pack PRIVATE duplex_train)
target_compile_options(duplex_wav_pack PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>)

if(WITH_RWKV_LIGHTNING_CUDA)
    add_executable(duplex_s2s_cli
        cpp/tools/duplex_s2s_cli.cpp
    )
    target_link_libraries(duplex_s2s_cli PRIVATE duplex_core)
    target_compile_options(duplex_s2s_cli PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>)
    add_executable(duplex_train_cli
        cpp/tools/duplex_train_cli.cpp
    )
    target_link_libraries(duplex_train_cli PRIVATE duplex_train)
    target_compile_options(duplex_train_cli PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>)

    add_executable(duplex_talker_train_cli
        cpp/tools/duplex_talker_train_cli.cpp
    )
    target_link_libraries(duplex_talker_train_cli PRIVATE duplex_train)
    target_compile_options(duplex_talker_train_cli PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>)

    add_executable(duplex_bench_real
        cpp/tools/duplex_bench_real.cpp
    )
    target_link_libraries(duplex_bench_real PRIVATE duplex_train)
    target_compile_options(duplex_bench_real PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>)

    add_executable(test_lightning_thinker
        cpp/tests/test_lightning_thinker.cpp
    )
    target_link_libraries(test_lightning_thinker PRIVATE duplex_core)
    target_compile_options(test_lightning_thinker PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>)
    add_test(NAME test_lightning_thinker COMMAND test_lightning_thinker)

    add_executable(test_rwkv7_duplex_trainer
        cpp/tests/test_rwkv7_duplex_trainer.cpp
    )
    target_link_libraries(test_rwkv7_duplex_trainer PRIVATE duplex_train)
    target_compile_options(test_rwkv7_duplex_trainer PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>)
    add_test(NAME test_rwkv7_duplex_trainer COMMAND test_rwkv7_duplex_trainer)

    add_executable(test_talker_depth_trainer
        cpp/tests/test_talker_depth_trainer.cpp
    )
    target_link_libraries(test_talker_depth_trainer PRIVATE duplex_train)
    target_compile_options(test_talker_depth_trainer PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>)
    add_test(NAME test_talker_depth_trainer COMMAND test_talker_depth_trainer)

    add_executable(test_closed_loop_e2e
        cpp/tests/test_closed_loop_e2e.cpp
    )
    target_link_libraries(test_closed_loop_e2e PRIVATE duplex_train)
    target_compile_options(test_closed_loop_e2e PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>)
    add_test(NAME test_closed_loop_e2e COMMAND test_closed_loop_e2e)
endif()
endif() # BUILD_LEGACY_DUPLEX_CPP
