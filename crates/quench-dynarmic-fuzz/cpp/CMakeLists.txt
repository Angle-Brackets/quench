cmake_minimum_required(VERSION 3.16)
project(quench_dynarmic_shim LANGUAGES C CXX ASM)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT DEFINED DYNARMIC_SOURCE_DIR OR NOT EXISTS "${DYNARMIC_SOURCE_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "DYNARMIC_SOURCE_DIR must point to a valid Dynarmic checkout")
endif()

set(DYNARMIC_FRONTENDS "A32" CACHE STRING "" FORCE)
set(DYNARMIC_USE_BUNDLED_EXTERNALS ON CACHE BOOL "" FORCE)
set(DYNARMIC_TESTS OFF CACHE BOOL "" FORCE)
set(DYNARMIC_TESTS_USE_UNICORN OFF CACHE BOOL "" FORCE)
set(DYNARMIC_USE_LLVM OFF CACHE BOOL "" FORCE)
set(DYNARMIC_WARNINGS_AS_ERRORS OFF CACHE BOOL "" FORCE)
set(DYNARMIC_ENABLE_NO_EXECUTE_SUPPORT OFF CACHE BOOL "" FORCE)

add_subdirectory("${DYNARMIC_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/dynarmic_build" EXCLUDE_FROM_ALL)

add_library(quench_dynarmic_shim STATIC dynarmic_shim.cpp)
target_include_directories(quench_dynarmic_shim PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(quench_dynarmic_shim PUBLIC dynarmic)
set_target_properties(quench_dynarmic_shim PROPERTIES POSITION_INDEPENDENT_CODE ON)
