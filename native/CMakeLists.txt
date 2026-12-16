cmake_minimum_required(VERSION 3.24)
project(rwkv_duplex_bridge LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Resolve rwkv_lightning_cuda path from cache, env var `RWKV_LIGHTNING_ROOT`, or the pinned submodule
if(DEFINED ENV{RWKV_LIGHTNING_ROOT} AND NOT "$ENV{RWKV_LIGHTNING_ROOT}" STREQUAL "")
  set(_DEFAULT_RWKV_LIGHTNING_ROOT "$ENV{RWKV_LIGHTNING_ROOT}")
else()
  get_filename_component(_DEFAULT_RWKV_LIGHTNING_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../rwkv-lightning" ABSOLUTE)
endif()

set(RWKV_LIGHTNING_ROOT "${_DEFAULT_RWKV_LIGHTNING_ROOT}" CACHE PATH "Path to rwkv_lightning_cuda source repository")
set(RWKV_LIGHTNING_PREBUILT_LIB "" CACHE FILEPATH "Optional prebuilt rwkv7_fast_backend_core static library (.lib / .a)")
set(RWKV_LIGHTNING_RUNTIME_BIN_DIR "" CACHE PATH "Optional Windows directory containing runtime dependency DLLs")

find_package(CUDAToolkit REQUIRED)
if(RWKV_LIGHTNING_PREBUILT_LIB)
  if(NOT EXISTS "${RWKV_LIGHTNING_PREBUILT_LIB}")
    message(FATAL_ERROR "Missing prebuilt Lightning library: ${RWKV_LIGHTNING_PREBUILT_LIB}")
  endif()
  find_package(OpenSSL REQUIRED)
  find_package(ZLIB REQUIRED)

  # JsonCpp & SQLite3: support both vcpkg (Windows) and system packages (Linux)
  find_package(jsoncpp CONFIG QUIET)
  if(NOT jsoncpp_FOUND)
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(JSONCPP REQUIRED IMPORTED_TARGET jsoncpp)
    set(_JSONCPP_TARGET PkgConfig::JSONCPP)
  else()
    set(_JSONCPP_TARGET JsonCpp::JsonCpp)
  endif()

  find_package(unofficial-sqlite3 CONFIG QUIET)
  if(unofficial-sqlite3_FOUND)
    set(_SQLITE3_TARGET unofficial::sqlite3::sqlite3)
  else()
    find_package(SQLite3 REQUIRED)
    set(_SQLITE3_TARGET SQLite::SQLite3)
  endif()
endif()

add_library(rwkv_duplex_bridge SHARED
  rwkv_duplex_bridge.cpp
  rwkv_duplex_bridge.h
)

target_compile_definitions(rwkv_duplex_bridge PRIVATE
  RWKV_DUPLEX_BRIDGE_EXPORTS
)
if(WIN32)
  target_compile_definitions(rwkv_duplex_bridge PRIVATE
    NOMINMAX
    WIN32_LEAN_AND_MEAN
  )
endif()

if(RWKV_LIGHTNING_PREBUILT_LIB)
  message(STATUS "Linking against prebuilt rwkv7_fast_backend_core: ${RWKV_LIGHTNING_PREBUILT_LIB}")
  target_include_directories(rwkv_duplex_bridge PRIVATE
    "${RWKV_LIGHTNING_ROOT}/include"
  )
  target_link_libraries(rwkv_duplex_bridge PRIVATE
    "${RWKV_LIGHTNING_PREBUILT_LIB}"
    CUDA::cudart
    CUDA::cublas
    CUDA::cublasLt
    ${_JSONCPP_TARGET}
    ${_SQLITE3_TARGET}
    OpenSSL::Crypto
    ZLIB::ZLIB
  )
else()
  if(NOT EXISTS "${RWKV_LIGHTNING_ROOT}/include/rwkv/runtime/rwkv_server_backend.hpp")
    message(FATAL_ERROR
      "rwkv_lightning_cuda missing at '${RWKV_LIGHTNING_ROOT}'. "
      "Run git submodule update --init --recursive in the project root.")
  endif()
  message(STATUS "Building rwkv::backend from ${RWKV_LIGHTNING_ROOT}")
  enable_language(CUDA)
  # Only the inference core is needed. It is linked into a shared bridge.
  set(RWKV7_FAST_BUILD_TESTS OFF)
  set(RWKV7_STATE_TUNING OFF)
  set(RWKV_BUILD_PEFT_MERGE OFF)
  set(RWKV_GPU_BACKEND CUDA)
  add_subdirectory("${RWKV_LIGHTNING_ROOT}" "${CMAKE_CURRENT_BINARY_DIR}/lightning" EXCLUDE_FROM_ALL)
  set_target_properties(rwkv7_fast_backend_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_link_libraries(rwkv_duplex_bridge PRIVATE
    rwkv::backend
    CUDA::cudart
  )
endif()

if(WIN32 AND RWKV_LIGHTNING_RUNTIME_BIN_DIR AND EXISTS "${RWKV_LIGHTNING_RUNTIME_BIN_DIR}")
  foreach(_dll jsoncpp.dll sqlite3.dll libcrypto-3-x64.dll libz.dll)
    if(EXISTS "${RWKV_LIGHTNING_RUNTIME_BIN_DIR}/${_dll}")
      add_custom_command(TARGET rwkv_duplex_bridge POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
          "${RWKV_LIGHTNING_RUNTIME_BIN_DIR}/${_dll}"
          "$<TARGET_FILE_DIR:rwkv_duplex_bridge>/${_dll}"
      )
    endif()
  endforeach()
endif()
