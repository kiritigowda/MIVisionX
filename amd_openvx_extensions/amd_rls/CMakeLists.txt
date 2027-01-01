# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

cmake_minimum_required(VERSION 3.10)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED On)

# VX_RLS Version
# * must match with include/vx_ext_rls_version.h
set(VERSION "1.0.0")

project(vx_rls VERSION ${VERSION} LANGUAGES CXX)

option(RLS_BUILD_TESTS "Build the vx_rls tests and the rls_bench performance tool" OFF)

list(APPEND CMAKE_PREFIX_PATH ${ROCM_PATH}/lib/cmake)

include_directories(../../amd_openvx/openvx/include/ include)

find_package(Threads REQUIRED)

# Compute back ends: CPU always; HIP when MIVisionX is built with the HIP backend.
# The CPU kernels are built once per instruction set and selected at run time (rls_cpu.cpp).
add_library(rls_compute STATIC source/cpu/rls_cpu.cpp source/cpu/rls_cpu_baseline.cpp)
set_target_properties(rls_compute PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(rls_compute PUBLIC Threads::Threads)
target_include_directories(rls_compute PRIVATE source/cpu)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    # Keep a*b+c as separate multiply and add: results stay bit-identical across variants.
    target_compile_options(rls_compute PRIVATE -ffp-contract=off)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
        target_sources(rls_compute PRIVATE source/cpu/rls_cpu_avx2.cpp source/cpu/rls_cpu_avx512.cpp)
        set_source_files_properties(source/cpu/rls_cpu_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mf16c")
        set_source_files_properties(source/cpu/rls_cpu_avx512.cpp PROPERTIES COMPILE_OPTIONS
            "-mavx512f;-mavx512bw;-mavx512dq;-mavx512vl;-mf16c;-mprefer-vector-width=512")
        target_compile_definitions(rls_compute PRIVATE RLS_HAVE_AVX2=1 RLS_HAVE_AVX512=1)
    endif()
endif()

set(RLS_ENABLE_HIP 0)
if(GPU_SUPPORT AND "${BACKEND}" STREQUAL "HIP")
    list(APPEND CMAKE_PREFIX_PATH ${ROCM_PATH} ${ROCM_PATH}/hip)
    find_package(HIP QUIET)
    if(HIP_FOUND)
        set(RLS_ENABLE_HIP 1)
    endif()
endif()

if(RLS_ENABLE_HIP)
    message("-- ${Green}vx_rls -- Building with HIP${ColourReset}")
    set_source_files_properties(source/hip/rls_hip.cpp PROPERTIES HIP_SOURCE_PROPERTY_FORMAT 1)
    add_library(rls_hip STATIC source/hip/rls_hip.cpp)
    set_target_properties(rls_hip PROPERTIES POSITION_INDEPENDENT_CODE ON)
    # hip::device carries the --offload-arch flags (GPU_TARGETS); keep it private to the HIP source.
    target_link_libraries(rls_hip PUBLIC hip::host PRIVATE hip::device)
    # As on the CPU: no fused multiply-add, so the HIP results are bit-identical to the CPU ones.
    target_compile_options(rls_hip PRIVATE -ffp-contract=off)
    target_link_libraries(rls_compute PUBLIC rls_hip)
else()
    message("-- ${Green}vx_rls -- Building with CPU backend${ColourReset}")
    target_sources(rls_compute PRIVATE source/cpu/rls_hip_stub.cpp)
endif()

# OpenVX vendor extension module: org.rls.* kernels, vxExtRls* node helpers
add_library(${PROJECT_NAME} SHARED
    source/internal_publishKernels.cpp
    source/internal_rls.cpp
    source/kernel_rls.cpp
    source/kernels/DopplerFFT.cpp
    source/kernels/DDMAMap.cpp
    source/kernels/BeamformFFT.cpp
    source/kernels/DDMABeamform.cpp)
target_compile_definitions(${PROJECT_NAME} PRIVATE ENABLE_HIP=${RLS_ENABLE_HIP})
target_link_libraries(${PROJECT_NAME} PRIVATE rls_compute)
if("${CMAKE_CXX_COMPILER_ID}" STREQUAL "MSVC")
    target_link_libraries(${PROJECT_NAME} PRIVATE OpenVX)
else()
    target_link_libraries(${PROJECT_NAME} PRIVATE openvx)
endif()
set_target_properties(${PROJECT_NAME} PROPERTIES VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR})

# Code coverage instrumentation (LLVM source-based coverage), same as vx_rpp.
if(CODE_COVERAGE AND NOT WIN32)
    target_compile_options(${PROJECT_NAME} PRIVATE -fprofile-instr-generate -fcoverage-mapping)
    target_link_options(${PROJECT_NAME} PRIVATE -fprofile-instr-generate -fcoverage-mapping)
endif()

# Tests and performance tool (opt-in: -DRLS_BUILD_TESTS=ON)
if(RLS_BUILD_TESTS AND NOT WIN32)
    add_executable(rls_compute_test tests/test_rls_compute.cpp)
    target_link_libraries(rls_compute_test PRIVATE rls_compute)

    add_executable(rls_bench apps/rls_bench.cpp)
    target_compile_definitions(rls_bench PRIVATE ENABLE_HIP=${RLS_ENABLE_HIP})
    target_link_libraries(rls_bench PRIVATE rls_compute)

    # Accuracy against exact (double precision) results, and frame-level performance
    foreach(tool rls_accuracy rls_frame_bench)
        add_executable(${tool} apps/${tool}.cpp)
        target_compile_definitions(${tool} PRIVATE ENABLE_HIP=${RLS_ENABLE_HIP})
        target_link_libraries(${tool} PRIVATE rls_compute)
    endforeach()

    # OpenVX test: loads libvx_rls through vxLoadKernels (needs build/lib on LD_LIBRARY_PATH)
    add_executable(rls_test_vx tests/test_vx_rls.cpp)
    target_compile_definitions(rls_test_vx PRIVATE ENABLE_HIP=${RLS_ENABLE_HIP})
    target_link_libraries(rls_test_vx PRIVATE ${PROJECT_NAME} openvx rls_compute)

    if(RLS_ENABLE_HIP)
        # HIP-specific test: MIVISIONX_HIP_CU_COUNT must throttle direct-compute kernels.
        add_executable(test_rls_hip_cu_count tests/test_rls_hip_cu_count.cpp)
        target_link_libraries(test_rls_hip_cu_count PRIVATE rls_compute)

        # CTest registrations in the RLS module (parent tests/CMakeLists.txt covers GDF tests).
        add_test(NAME test_rls_hip_cu_count
                 COMMAND test_rls_hip_cu_count
                 WORKING_DIRECTORY ${CMAKE_BINARY_DIR})

        # Functional scaling test via rls_bench; the .sh.in template is configured at build time.
        configure_file(tests/rls_bench_cu_scaling.sh.in ${CMAKE_BINARY_DIR}/bin/rls_bench_cu_scaling.sh @ONLY)
        file(CHMOD ${CMAKE_BINARY_DIR}/bin/rls_bench_cu_scaling.sh
              FILE_PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
        add_test(NAME rls_bench_cu_scaling
                 COMMAND ${CMAKE_BINARY_DIR}/bin/rls_bench_cu_scaling.sh
                 WORKING_DIRECTORY ${CMAKE_BINARY_DIR})
        set_tests_properties(rls_bench_cu_scaling PROPERTIES DEPENDS rls_bench)
    endif()
endif()

# install vx_rls library -- {ROCM_PATH}/lib
install(TARGETS ${PROJECT_NAME} LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT runtime NAMELINK_SKIP)
install(TARGETS ${PROJECT_NAME} LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT dev NAMELINK_ONLY)
install(TARGETS ${PROJECT_NAME} LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT asan)
# install vx_rls public headers -- {ROCM_PATH}/include/mivisionx/
install(FILES include/vx_ext_rls.h include/vx_ext_rls_version.h
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/mivisionx COMPONENT dev)
# install vx_rls GDF tests -- {ROCM_PATH}/share/mivisionx/test/vx_rls_tests
install(DIRECTORY ${MIVISIONX_ROOT_DIR}/tests/vx_rls_tests DESTINATION ${CMAKE_INSTALL_DATADIR}/mivisionx/test COMPONENT test)
