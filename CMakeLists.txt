cmake_minimum_required(VERSION 3.18)
project(SmootherTest LANGUAGES CXX)

include(CTest)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(
    SMOOTHER_TEST_FETCH_DEPENDENCIES
    "Fetch GoogleTest/Google Benchmark when system packages are unavailable"
    OFF
)
option(
    SMOOTHER_TEST_REGISTER_EXTENDED_TIERS
    "Register opt-in experimental/legacy CTest entries"
    OFF
)
option(
    SMOOTHER_TEST_ENABLE_CUDA
    "Build the experimental CUDA IH1 benchmark when a CUDA compiler is available"
    ON
)

find_package(OpenMP REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_package(GTest QUIET)
find_package(benchmark QUIET)

if((NOT GTest_FOUND OR NOT benchmark_FOUND) AND SMOOTHER_TEST_FETCH_DEPENDENCIES)
    include(FetchContent)
    set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(
        googletest
        URL https://github.com/google/googletest/archive/refs/tags/release-1.12.1.tar.gz
    )
    FetchContent_Declare(
        googlebenchmark
        URL https://github.com/google/benchmark/archive/refs/tags/v1.7.1.tar.gz
    )
    FetchContent_MakeAvailable(googletest googlebenchmark)
endif()

if(NOT TARGET GTest::gtest)
    message(FATAL_ERROR "GoogleTest not found; install it or enable SMOOTHER_TEST_FETCH_DEPENDENCIES")
endif()
if(NOT TARGET benchmark::benchmark)
    message(FATAL_ERROR "Google Benchmark not found; install it or enable SMOOTHER_TEST_FETCH_DEPENDENCIES")
endif()

set(SMOOTHER_COMMON_OPTIONS -Wall -Wextra -Wpedantic)

add_library(
    smoother_kernels
    src/GaussSeidelSmoother.C
    src/symGaussSeidelSmoother.C
    src/PolyMeshReader.C
    src/WavefrontGaussSeidel.C
    src/WavefrontGaussSeidelAVX2.C
    src/WavefrontGaussSeidelAVX512.C
)
target_include_directories(smoother_kernels PUBLIC compat src)
target_compile_options(smoother_kernels PRIVATE ${SMOOTHER_COMMON_OPTIONS})
target_link_libraries(smoother_kernels PUBLIC OpenMP::OpenMP_CXX)

add_library(
    gamg_standalone
    src/GAMG/GAMGAgglomeration.C
    src/GAMG/GAMGMatrix.C
    src/GAMG/GAMGKernels.C
    src/GAMG/GAMGSolver.C
    src/GAMG/GAMGTiming.C
)
target_include_directories(gamg_standalone PUBLIC compat src src/GAMG)
target_compile_options(gamg_standalone PRIVATE ${SMOOTHER_COMMON_OPTIONS})

add_library(
    fw_gamg
    src/fwGAMG/fwGAMG.C
    src/fwGAMG/fwHierarchy.C
    src/fwGAMG/fwMatrix.C
    src/fwGAMG/fwTiming.C
)
target_include_directories(fw_gamg PUBLIC compat src src/GAMG src/fwGAMG)
target_compile_options(fw_gamg PRIVATE ${SMOOTHER_COMMON_OPTIONS})
target_link_libraries(fw_gamg PUBLIC gamg_standalone smoother_kernels)
set_source_files_properties(
    src/WavefrontGaussSeidelAVX2.C
    PROPERTIES COMPILE_OPTIONS "-mavx2"
)
set_source_files_properties(
    src/WavefrontGaussSeidelAVX512.C
    PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512vl"
)

find_path(ITTNOTIFY_INCLUDE_DIR ittnotify.h HINTS /opt/intel/oneapi/vtune/latest/include)
find_library(ITTNOTIFY_LIBRARY ittnotify HINTS /opt/intel/oneapi/vtune/latest/lib64)
if(ITTNOTIFY_INCLUDE_DIR AND ITTNOTIFY_LIBRARY)
    target_compile_definitions(smoother_kernels PUBLIC HAVE_ITTNOTIFY)
    target_include_directories(smoother_kernels PUBLIC ${ITTNOTIFY_INCLUDE_DIR})
    target_link_libraries(smoother_kernels PUBLIC ${ITTNOTIFY_LIBRARY} ${CMAKE_DL_LIBS})
endif()

add_library(
    smoother_harness
    tests/harness/VariantSelection.C
    tests/harness/ScheduleBuilder.C
    tests/harness/Workload.C
    tests/harness/SmootherRegistry.C
    tests/harness/CorrectnessRunner.C
)
target_include_directories(smoother_harness PUBLIC tests/harness)
target_compile_options(smoother_harness PRIVATE ${SMOOTHER_COMMON_OPTIONS})
target_link_libraries(smoother_harness PUBLIC smoother_kernels)

set(MOTORBIKE_ARCHIVE ${CMAKE_CURRENT_SOURCE_DIR}/meshes/MTB_example_polyMesh.tgz)
set(MOTORBIKE_ROOT ${CMAKE_CURRENT_BINARY_DIR}/mesh-data)
set(MOTORBIKE_MESH ${MOTORBIKE_ROOT}/MTB_example_polyMesh)
if(NOT EXISTS ${MOTORBIKE_MESH}/owner)
    execute_process(
        COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/meshes/fetch_mesh.py
            MTB_example
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        RESULT_VARIABLE MOTORBIKE_FETCH_RESULT
    )
    if(NOT MOTORBIKE_FETCH_RESULT EQUAL 0)
        message(FATAL_ERROR "Failed to fetch the MTB_example benchmark mesh")
    endif()
    file(MAKE_DIRECTORY ${MOTORBIKE_ROOT})
    execute_process(
        COMMAND ${CMAKE_COMMAND} -E tar xzf ${MOTORBIKE_ARCHIVE}
        WORKING_DIRECTORY ${MOTORBIKE_ROOT}
        COMMAND_ERROR_IS_FATAL ANY
    )
endif()

add_executable(smoother_tests tests/CorrectnessTests.C)
target_compile_options(smoother_tests PRIVATE ${SMOOTHER_COMMON_OPTIONS})
target_compile_definitions(
    smoother_tests PRIVATE SMOOTHER_TEST_DEFAULT_MESH="${MOTORBIKE_MESH}"
)
target_link_libraries(smoother_tests PRIVATE smoother_harness GTest::gtest)

add_executable(smoother_bench tests/Benchmarks.C)
target_compile_options(smoother_bench PRIVATE ${SMOOTHER_COMMON_OPTIONS})
target_compile_definitions(
    smoother_bench PRIVATE SMOOTHER_TEST_DEFAULT_MESH="${MOTORBIKE_MESH}"
)
target_link_libraries(smoother_bench PRIVATE smoother_harness benchmark::benchmark)

add_executable(Test-PolyMeshReader tests/Test-PolyMeshReader.C)
target_compile_options(Test-PolyMeshReader PRIVATE ${SMOOTHER_COMMON_OPTIONS})
target_link_libraries(Test-PolyMeshReader PRIVATE smoother_kernels)

add_executable(mesh_centres_export tools/ExportCellCentres.C)
target_compile_options(mesh_centres_export PRIVATE ${SMOOTHER_COMMON_OPTIONS})
target_link_libraries(mesh_centres_export PRIVATE smoother_kernels)

add_executable(psi_ready_boundary_analysis tools/PsiReadyBoundaryAnalysis.C)
target_compile_options(
    psi_ready_boundary_analysis PRIVATE ${SMOOTHER_COMMON_OPTIONS}
)
target_link_libraries(psi_ready_boundary_analysis PRIVATE smoother_kernels)

add_executable(Test-GaussSeidel tests/Test-GaussSeidel.C)
target_compile_options(Test-GaussSeidel PRIVATE ${SMOOTHER_COMMON_OPTIONS})
target_link_libraries(Test-GaussSeidel PRIVATE smoother_kernels)

add_executable(gamg_tests tests/GAMGTests.C)
target_compile_options(gamg_tests PRIVATE ${SMOOTHER_COMMON_OPTIONS})
target_compile_definitions(
    gamg_tests PRIVATE SMOOTHER_TEST_DEFAULT_MESH="${MOTORBIKE_MESH}"
)
target_link_libraries(
    gamg_tests PRIVATE fw_gamg gamg_standalone smoother_harness GTest::gtest
)

add_executable(gamg_bench tests/GAMGBenchmarks.C)
target_compile_options(gamg_bench PRIVATE ${SMOOTHER_COMMON_OPTIONS})
target_compile_definitions(
    gamg_bench PRIVATE SMOOTHER_TEST_DEFAULT_MESH="${MOTORBIKE_MESH}"
)
target_link_libraries(
    gamg_bench PRIVATE fw_gamg gamg_standalone smoother_harness benchmark::benchmark
)

add_executable(gamg_level_bench tests/GAMGLevelBenchmarks.C)
target_compile_options(gamg_level_bench PRIVATE ${SMOOTHER_COMMON_OPTIONS})
target_compile_definitions(
    gamg_level_bench PRIVATE SMOOTHER_TEST_DEFAULT_MESH="${MOTORBIKE_MESH}"
)
target_link_libraries(
    gamg_level_bench
    PRIVATE fw_gamg gamg_standalone smoother_harness benchmark::benchmark
)

# Experimental, standalone CUDA implementation of the existing IH1
# wavefront gather smoother. This target is optional and does not alter any
# CPU or GAMG execution path.
if(SMOOTHER_TEST_ENABLE_CUDA)
    include(CheckLanguage)
    if(NOT CMAKE_CUDA_COMPILER)
        find_program(
            SMOOTHER_TEST_NVCC
            NAMES nvcc
            HINTS
                /usr/local/cuda/bin
                /usr/local/cuda-13.3/bin
                /usr/local/cuda-13.1/bin
                /usr/local/cuda-13.0/bin
                /usr/local/cuda-12.3/bin
        )
        if(SMOOTHER_TEST_NVCC)
            set(CMAKE_CUDA_COMPILER "${SMOOTHER_TEST_NVCC}" CACHE FILEPATH "CUDA compiler")
        endif()
    endif()
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        find_package(CUDAToolkit REQUIRED)
        add_library(cuda_ih1_backend tests/cuda/CudaIH1.cu)
        set_target_properties(cuda_ih1_backend PROPERTIES
            CUDA_STANDARD 17
            CUDA_STANDARD_REQUIRED ON
            POSITION_INDEPENDENT_CODE ON
        )
        target_link_libraries(cuda_ih1_backend PUBLIC CUDA::cudart)
        add_executable(cuda_ih1_bench tests/cuda/CudaIH1Bench.C)
        target_compile_options(cuda_ih1_bench PRIVATE ${SMOOTHER_COMMON_OPTIONS})
        target_link_libraries(cuda_ih1_bench PRIVATE smoother_harness cuda_ih1_backend)
    else()
        message(STATUS "CUDA compiler not found; cuda_ih1_bench will not be built")
    endif()
endif()

# Optional AMDuProf profile-control integration for setup-free diagnostic ROIs.
# This is intentionally limited to the level benchmark executable.
find_path(
    AMDUPROF_CONTROLLER_INCLUDE_DIR
    AMDProfileController.h
    HINTS ENV AMDUPROF_ROOT /opt/AMDuProf_5.3-521/include
)
find_library(
    AMDUPROF_CONTROLLER_LIBRARY
    AMDProfileController
    HINTS
        ENV AMDUPROF_ROOT
        /opt/AMDuProf_5.3-521/lib/x64/shared
        /opt/AMDuProf_5.3-521/lib/x64
    PATH_SUFFIXES lib/x64/shared lib/x64
)
if(AMDUPROF_CONTROLLER_INCLUDE_DIR AND AMDUPROF_CONTROLLER_LIBRARY)
    target_compile_definitions(gamg_level_bench PRIVATE HAVE_AMDUPROF_CONTROLLER)
    target_include_directories(
        gamg_level_bench PRIVATE ${AMDUPROF_CONTROLLER_INCLUDE_DIR}
    )
    target_link_libraries(
        gamg_level_bench PRIVATE ${AMDUPROF_CONTROLLER_LIBRARY}
    )
endif()

if(BUILD_TESTING)
    add_test(
        NAME motorBike_reader_correctness
        COMMAND Test-PolyMeshReader ${MOTORBIKE_MESH}
    )
    set_tests_properties(
        motorBike_reader_correctness
        PROPERTIES LABELS "correctness;core;motorBike"
    )

    add_test(
        NAME python_mesh_reader_correctness
        COMMAND ${CMAKE_COMMAND} -E env
            OPENFOAM_TEST_POLYMESH=${MOTORBIKE_MESH}
            ${Python3_EXECUTABLE} -m unittest discover
            -s ${CMAKE_CURRENT_SOURCE_DIR}/tools/tests
            -p test_openfoam_mesh_reader.py
            -v
    )
    set_tests_properties(
        python_mesh_reader_correctness
        PROPERTIES LABELS "correctness;core;motorBike;python"
    )

    add_test(
        NAME python_ih_permutation_correctness
        COMMAND ${Python3_EXECUTABLE} -m unittest discover
            -s ${CMAKE_CURRENT_SOURCE_DIR}/tools/tests
            -p test_ih_permutation.py
            -v
    )
    set_tests_properties(
        python_ih_permutation_correctness
        PROPERTIES LABELS "correctness;core;python"
    )

    add_test(
        NAME python_ih_locality_visualization_correctness
        COMMAND ${Python3_EXECUTABLE} -m unittest discover
            -s ${CMAKE_CURRENT_SOURCE_DIR}/tools/tests
            -p test_visualize_ih1_locality.py
            -v
    )
    set_tests_properties(
        python_ih_locality_visualization_correctness
        PROPERTIES LABELS "correctness;core;python"
    )

    add_test(
        NAME motorBike_smoother_correctness
        COMMAND smoother_tests --mesh=${MOTORBIKE_MESH}
    )
    set_tests_properties(
        motorBike_smoother_correctness
        PROPERTIES LABELS "correctness;core;motorBike"
    )

    add_test(
        NAME motorBike_gamg_correctness
        COMMAND gamg_tests --mesh=${MOTORBIKE_MESH}
    )
    set_tests_properties(
        motorBike_gamg_correctness
        PROPERTIES LABELS "correctness;gamg;motorBike"
    )

    # A one-sweep smoke test verifies benchmark registration without placing
    # the long production benchmark in the default CTest suite.
    add_test(
        NAME motorBike_benchmark_smoke
        COMMAND smoother_bench
            --mesh=${MOTORBIKE_MESH}
            --smoother_sweeps=1
            --smoother_samples=1
            --smoother_warmup=1
            --benchmark_filter=^MotorBike/ReferenceGS/.*
            --benchmark_report_aggregates_only=true
    )
    set_tests_properties(
        motorBike_benchmark_smoke
        PROPERTIES LABELS "benchmark;core;motorBike"
    )

    if(SMOOTHER_TEST_REGISTER_EXTENDED_TIERS)
        foreach(tier experimental legacy)
            add_test(
                NAME motorBike_smoother_${tier}
                COMMAND smoother_tests
                    --mesh=${MOTORBIKE_MESH}
                    --tier=${tier}
            )
            set_tests_properties(
                motorBike_smoother_${tier}
                PROPERTIES LABELS "correctness;${tier};motorBike"
            )

            add_test(
                NAME motorBike_benchmark_${tier}_smoke
                COMMAND smoother_bench
                    --mesh=${MOTORBIKE_MESH}
                    --tier=${tier}
                    --smoother_sweeps=1
                    --smoother_samples=1
                    --smoother_warmup=1
                    --benchmark_report_aggregates_only=true
            )
            set_tests_properties(
                motorBike_benchmark_${tier}_smoke
                PROPERTIES LABELS "benchmark;${tier};motorBike"
            )
        endforeach()
    endif()
endif()
