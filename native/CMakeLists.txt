cmake_minimum_required(VERSION 3.24)
project(rwkv_duplex_bridge LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Resolve RWKV-Infer4CUDA path from cache, env var `RWKV_INFER_ROOT`, or sibling directory
if(DEFINED ENV{RWKV_INFER_ROOT} AND NOT "$ENV{RWKV_INFER_ROOT}" STREQUAL "")
  set(_DEFAULT_RWKV_INFER_ROOT "$ENV{RWKV_INFER_ROOT}")
else()
  get_filename_component(_DEFAULT_RWKV_INFER_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../RWKV-Infer4CUDA" ABSOLUTE)
endif()

set(RWKV_INFER_ROOT "${_DEFAULT_RWKV_INFER_ROOT}" CACHE PATH "Path to RWKV-Infer4CUDA source repository")
set(RWKV_INFER_PREBUILT_LIB "" CACHE FILEPATH "Optional prebuilt rwkv_infer_core static library (.lib / .a)")
set(RWKV_INFER_RUNTIME_BIN_DIR "" CACHE PATH "Optional Windows directory containing runtime dependency DLLs")

find_package(CUDAToolkit REQUIRED)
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

if(RWKV_INFER_PREBUILT_LIB AND EXISTS "${RWKV_INFER_PREBUILT_LIB}")
  message(STATUS "Linking against prebuilt rwkv_infer_core: ${RWKV_INFER_PREBUILT_LIB}")
  target_include_directories(rwkv_duplex_bridge PRIVATE
    "${RWKV_INFER_ROOT}/include"
  )
  target_link_libraries(rwkv_duplex_bridge PRIVATE
    "${RWKV_INFER_PREBUILT_LIB}"
    CUDA::cudart
    CUDA::cublas
    CUDA::cublasLt
    ${_JSONCPP_TARGET}
    ${_SQLITE3_TARGET}
    OpenSSL::Crypto
    ZLIB::ZLIB
  )
else()
  if(NOT EXISTS "${RWKV_INFER_ROOT}/CMakeLists.txt")
    message(FATAL_ERROR
      "RWKV-Infer4CUDA not found at '${RWKV_INFER_ROOT}'. "
      "Clone https://github.com/Nice0o0/RWKV-Infer4CUDA and pass -DRWKV_INFER_ROOT=/path/to/RWKV-Infer4CUDA "
      "(or set RWKV_INFER_ROOT env var), or supply -DRWKV_INFER_PREBUILT_LIB=/path/to/rwkv_infer_core.lib."
    )
  endif()
  message(STATUS "Building rwkv::backend from ${RWKV_INFER_ROOT}")
  enable_language(CUDA)
  set(RWKV_BUILD_SERVER OFF CACHE BOOL "" FORCE)
  set(RWKV_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
  set(RWKV_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  add_subdirectory("${RWKV_INFER_ROOT}" "${CMAKE_CURRENT_BINARY_DIR}/rwkv_infer_build")
  target_link_libraries(rwkv_duplex_bridge PRIVATE
    rwkv::backend
    CUDA::cudart
  )
endif()

if(WIN32 AND RWKV_INFER_RUNTIME_BIN_DIR AND EXISTS "${RWKV_INFER_RUNTIME_BIN_DIR}")
  foreach(_dll jsoncpp.dll sqlite3.dll libcrypto-3-x64.dll libz.dll)
    if(EXISTS "${RWKV_INFER_RUNTIME_BIN_DIR}/${_dll}")
      add_custom_command(TARGET rwkv_duplex_bridge POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
          "${RWKV_INFER_RUNTIME_BIN_DIR}/${_dll}"
          "$<TARGET_FILE_DIR:rwkv_duplex_bridge>/${_dll}"
      )
    endif()
  endforeach()
endif()
