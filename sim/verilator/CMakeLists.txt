cmake_minimum_required(VERSION 3.14)
project(tiny-npu)

# Find Verilator
find_package(verilator HINTS $ENV{VERILATOR_ROOT} ${VERILATOR_ROOT})
if(NOT verilator_FOUND)
    message(FATAL_ERROR "Verilator not found. Install with: sudo apt-get install verilator")
endif()

# C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Include directories
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/../rtl)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/testbenches)

# Testbenches
set(TESTBENCH_DIR ${CMAKE_CURRENT_SOURCE_DIR}/testbenches)
set(RTL_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../rtl)
set(GEMM_DIR ${RTL_DIR}/gemm)
set(ENGINES_DIR ${RTL_DIR}/engines)
set(MEM_DIR ${RTL_DIR}/memory)
set(CTRL_DIR ${RTL_DIR}/control)

# Common Verilator Args
set(VERILATOR_COMMON_ARGS 
    --trace 
    -Wno-fatal
)

# =============================================================================
# UNIT TESTS
# =============================================================================

# MAC Unit Test
add_executable(test_mac_unit
    ${TESTBENCH_DIR}/mac_unit_tb.cpp
)
verilate(test_mac_unit
    SOURCES ${GEMM_DIR}/mac_unit.sv
    TOP_MODULE mac_unit
    PREFIX Vmac_unit
    VERILATOR_ARGS ${VERILATOR_COMMON_ARGS}
)

# Systolic Array Test
add_executable(test_systolic_array
    ${TESTBENCH_DIR}/systolic_array_tb.cpp
)
verilate(test_systolic_array
    SOURCES ${GEMM_DIR}/systolic_array.sv ${GEMM_DIR}/mac_unit.sv
    TOP_MODULE systolic_array
    PREFIX Vsystolic_array
    VERILATOR_ARGS ${VERILATOR_COMMON_ARGS}
)

# Parameterization regression: exercise non-power-of-two row/column decode.
add_executable(test_systolic_small_param
    ${TESTBENCH_DIR}/systolic_small_param_tb.cpp
)
verilate(test_systolic_small_param
    SOURCES ${GEMM_DIR}/systolic_array.sv
    TOP_MODULE systolic_array
    PREFIX Vsystolic_small_param
    VERILATOR_ARGS ${VERILATOR_COMMON_ARGS} -GARRAY_SIZE=3
)

# Engine unit tests
# Exhaustive boundary and randomized bounded ties-to-even quotient checks.
add_executable(test_bounded_round_div ${TESTBENCH_DIR}/bounded_round_div_tb.cpp)
verilate(test_bounded_round_div
    SOURCES ${ENGINES_DIR}/bounded_round_div.sv
    TOP_MODULE bounded_round_div
    PREFIX Vbounded_round_div
    VERILATOR_ARGS ${VERILATOR_COMMON_ARGS}
)

add_executable(test_bounded_round_div_pipe ${TESTBENCH_DIR}/bounded_round_div_pipe_tb.cpp)
verilate(test_bounded_round_div_pipe
    SOURCES ${ENGINES_DIR}/bounded_round_div_pipe.sv
    TOP_MODULE bounded_round_div_pipe
    PREFIX Vbounded_round_div_pipe
    VERILATOR_ARGS ${VERILATOR_COMMON_ARGS}
)

add_executable(test_softmax_engine
    ${TESTBENCH_DIR}/softmax_engine_tb.cpp
)
verilate(test_softmax_engine
    SOURCES ${ENGINES_DIR}/softmax_engine.sv ${ENGINES_DIR}/bounded_round_div_pipe.sv
    TOP_MODULE softmax_engine
    PREFIX Vsoftmax_engine
    VERILATOR_ARGS ${VERILATOR_COMMON_ARGS}
)

add_executable(test_layernorm_engine
    ${TESTBENCH_DIR}/layernorm_engine_tb.cpp
)
verilate(test_layernorm_engine
    SOURCES ${ENGINES_DIR}/layernorm_engine.sv ${ENGINES_DIR}/bounded_round_div_pipe.sv
    TOP_MODULE layernorm_engine
    PREFIX Vlayernorm_engine
    VERILATOR_ARGS ${VERILATOR_COMMON_ARGS}
)

add_executable(test_gelu_engine
    ${TESTBENCH_DIR}/gelu_engine_tb.cpp
)
verilate(test_gelu_engine
    SOURCES ${ENGINES_DIR}/gelu_engine.sv
    TOP_MODULE gelu_engine
    PREFIX Vgelu_engine
    VERILATOR_ARGS ${VERILATOR_COMMON_ARGS}
)

add_executable(test_vec_engine
    ${TESTBENCH_DIR}/vec_engine_tb.cpp
)
verilate(test_vec_engine
    SOURCES ${ENGINES_DIR}/vec_engine.sv
    TOP_MODULE vec_engine
    PREFIX Vvec_engine
    VERILATOR_ARGS ${VERILATOR_COMMON_ARGS}
)

add_executable(test_microcode_controller
    ${TESTBENCH_DIR}/microcode_controller_tb.cpp
)
verilate(test_microcode_controller
    SOURCES ${CTRL_DIR}/microcode_controller.sv
    TOP_MODULE microcode_controller
    PREFIX Vmicrocode_controller
    VERILATOR_ARGS ${VERILATOR_COMMON_ARGS}
)

# =============================================================================
# TOP-LEVEL TESTS
# =============================================================================

set(RTL_SOURCES
    ${RTL_DIR}/npu_top.sv
    ${GEMM_DIR}/mac_unit.sv
    ${GEMM_DIR}/systolic_array.sv
    ${GEMM_DIR}/gemm_engine.sv
    ${ENGINES_DIR}/softmax_engine.sv
    ${ENGINES_DIR}/layernorm_engine.sv
    ${ENGINES_DIR}/bounded_round_div.sv
    ${ENGINES_DIR}/bounded_round_div_pipe.sv
    ${ENGINES_DIR}/gelu_engine.sv
    ${ENGINES_DIR}/vec_engine.sv
    ${ENGINES_DIR}/vec_mem_engine.sv
    ${ENGINES_DIR}/vec_precision_mem_engine.sv
    ${ENGINES_DIR}/gelu_mem_engine.sv
    ${ENGINES_DIR}/layernorm_mem_engine.sv
    ${ENGINES_DIR}/rmsnorm_wide_mem_engine.sv
    ${ENGINES_DIR}/rmsnorm_precision_mem_engine.sv
    ${ENGINES_DIR}/softmax_mem_engine.sv
    ${ENGINES_DIR}/softmax_precision_mem_engine.sv
    ${MEM_DIR}/sram_top.sv
    ${MEM_DIR}/dma_engine.sv
    ${CTRL_DIR}/microcode_controller.sv
)

# NPU smoke test
add_executable(test_npu_smoke
    ${TESTBENCH_DIR}/npu_tb.cpp
)
verilate(test_npu_smoke
    SOURCES ${RTL_SOURCES}
    TOP_MODULE npu_top
    PREFIX Vnpu_smoke
    VERILATOR_ARGS ${VERILATOR_COMMON_ARGS}
)

# Integration test
add_executable(test_integration
    ${TESTBENCH_DIR}/integration_tb.cpp
)
verilate(test_integration
    SOURCES ${RTL_SOURCES}
    TOP_MODULE npu_top
    PREFIX Vnpu_integration
    VERILATOR_ARGS ${VERILATOR_COMMON_ARGS}
)

# GPT-2 block test
add_executable(test_gpt2_block
    ${TESTBENCH_DIR}/gpt2_block_tb.cpp
)
verilate(test_gpt2_block
    SOURCES ${RTL_SOURCES}
    TOP_MODULE npu_top
    PREFIX Vnpu_block
    VERILATOR_ARGS ${VERILATOR_COMMON_ARGS}
)

# End-to-end vector microcode/SRAM regression
add_executable(test_npu_vector
    ${TESTBENCH_DIR}/npu_vector_tb.cpp
)
verilate(test_npu_vector
    SOURCES ${RTL_SOURCES}
    TOP_MODULE npu_top
    PREFIX Vnpu_vector
    VERILATOR_ARGS ${VERILATOR_COMMON_ARGS}
)

# End-to-end byte-addressed DMA and AXI backpressure regression
add_executable(test_npu_dma
    ${TESTBENCH_DIR}/npu_dma_tb.cpp
)
verilate(test_npu_dma
    SOURCES ${RTL_SOURCES}
    TOP_MODULE npu_top
    PREFIX Vnpu_dma
    VERILATOR_ARGS ${VERILATOR_COMMON_ARGS}
)

# End-to-end numerical GEMM regression
add_executable(test_npu_gemm
    ${TESTBENCH_DIR}/npu_gemm_tb.cpp
)
verilate(test_npu_gemm
    SOURCES ${RTL_SOURCES}
    TOP_MODULE npu_top
    PREFIX Vnpu_gemm
    VERILATOR_ARGS ${VERILATOR_COMMON_ARGS}
)

# End-to-end numerical GELU regression
add_executable(test_npu_gelu
    ${TESTBENCH_DIR}/npu_gelu_tb.cpp
)
verilate(test_npu_gelu
    SOURCES ${RTL_SOURCES}
    TOP_MODULE npu_top
    PREFIX Vnpu_gelu
    VERILATOR_ARGS ${VERILATOR_COMMON_ARGS}
)

# End-to-end numerical LayerNorm regression
add_executable(test_npu_layernorm
    ${TESTBENCH_DIR}/npu_layernorm_tb.cpp
)
verilate(test_npu_layernorm
    SOURCES ${RTL_SOURCES}
    TOP_MODULE npu_top
    PREFIX Vnpu_layernorm
    VERILATOR_ARGS ${VERILATOR_COMMON_ARGS}
)

# End-to-end numerical softmax regression
add_executable(test_npu_softmax
    ${TESTBENCH_DIR}/npu_softmax_tb.cpp
)
verilate(test_npu_softmax
    SOURCES ${RTL_SOURCES}
    TOP_MODULE npu_top
    PREFIX Vnpu_softmax
    VERILATOR_ARGS ${VERILATOR_COMMON_ARGS}
)

# End-to-end numerical transformer regression
add_executable(test_npu_transformer
    ${TESTBENCH_DIR}/npu_transformer_tb.cpp
)
verilate(test_npu_transformer
    SOURCES ${RTL_SOURCES}
    TOP_MODULE npu_top
    PREFIX Vnpu_transformer
    VERILATOR_ARGS ${VERILATOR_COMMON_ARGS}
)

# AXI-Lite control register protocol at the full NPU boundary
add_executable(test_npu_axil
    ${TESTBENCH_DIR}/npu_axil_tb.cpp
)
verilate(test_npu_axil
    SOURCES ${RTL_SOURCES}
    TOP_MODULE npu_top
    PREFIX Vnpu_axil
    VERILATOR_ARGS ${VERILATOR_COMMON_ARGS}
)

# End-to-end numerical packed regression
set(NPU_CHUNKED_GEMV_MAX_K "4864" CACHE STRING "Largest K for bounded GEMV streaming; <=64 disables chunked mode")
add_executable(test_npu_packed
    ${TESTBENCH_DIR}/npu_packed_tb.cpp
)
verilate(test_npu_packed
    SOURCES ${RTL_SOURCES}
    TOP_MODULE npu_top
    PREFIX Vnpu_packed
    VERILATOR_ARGS ${VERILATOR_COMMON_ARGS} -GCHUNKED_GEMV_MAX_K=${NPU_CHUNKED_GEMV_MAX_K}
)
target_compile_definitions(test_npu_packed PRIVATE NPU_CHUNKED_GEMV_MAX_K=${NPU_CHUNKED_GEMV_MAX_K})

# Optional wide-memory simulation uses the same independent packed checks.
set(NPU_WIDE_BYTES "32" CACHE STRING "Width in bytes for the wide packed regression")
add_executable(test_npu_packed_wide ${TESTBENCH_DIR}/npu_packed_tb.cpp)
verilate(test_npu_packed_wide
    SOURCES ${RTL_SOURCES}
    TOP_MODULE npu_top
    PREFIX Vnpu_packed
    VERILATOR_ARGS ${VERILATOR_COMMON_ARGS} -GWORD_BYTES=${NPU_WIDE_BYTES} -GCHUNKED_GEMV_MAX_K=${NPU_CHUNKED_GEMV_MAX_K}
)
target_compile_definitions(test_npu_packed_wide PRIVATE NPU_WORD_BYTES=${NPU_WIDE_BYTES} NPU_CHUNKED_GEMV_MAX_K=${NPU_CHUNKED_GEMV_MAX_K})

find_package(Python3 COMPONENTS Interpreter REQUIRED)
set(PACKED_FIXTURE_DIR ${CMAKE_CURRENT_BINARY_DIR}/packed_fixtures)
add_custom_command(
    OUTPUT ${PACKED_FIXTURE_DIR}/single/checks.txt ${PACKED_FIXTURE_DIR}/stack/checks.txt
           ${PACKED_FIXTURE_DIR}/multihead/checks.txt ${PACKED_FIXTURE_DIR}/tinyshape/checks.txt ${PACKED_FIXTURE_DIR}/scaled/checks.txt ${PACKED_FIXTURE_DIR}/mixed/checks.txt ${PACKED_FIXTURE_DIR}/mixed10/checks.txt ${PACKED_FIXTURE_DIR}/head/checks.txt ${PACKED_FIXTURE_DIR}/relocated/checks.txt ${PACKED_FIXTURE_DIR}/greedy/checks.txt ${PACKED_FIXTURE_DIR}/greedy_tie/checks.txt ${PACKED_FIXTURE_DIR}/greedy_last/checks.txt ${PACKED_FIXTURE_DIR}/greedy_single/checks.txt ${PACKED_FIXTURE_DIR}/reuse_deep/checks.txt ${PACKED_FIXTURE_DIR}/reuse_logits/checks.txt ${PACKED_FIXTURE_DIR}/reuse_greedy/checks.txt ${PACKED_FIXTURE_DIR}/compact_wide/checks.txt ${PACKED_FIXTURE_DIR}/compact_hidden/checks.txt ${PACKED_FIXTURE_DIR}/strided_wide/checks.txt ${PACKED_FIXTURE_DIR}/strided_small/checks.txt ${PACKED_FIXTURE_DIR}/prefetch_vocab/checks.txt ${PACKED_FIXTURE_DIR}/prefetch_tail/checks.txt ${PACKED_FIXTURE_DIR}/aligned_logits/checks.txt ${PACKED_FIXTURE_DIR}/aligned_odd/checks.txt ${PACKED_FIXTURE_DIR}/fast_select_tie/checks.txt ${PACKED_FIXTURE_DIR}/fast_projection/checks.txt
    BYPRODUCTS ${PACKED_FIXTURE_DIR}/single/program.bin ${PACKED_FIXTURE_DIR}/single/sram.bin
               ${PACKED_FIXTURE_DIR}/single/ddr.bin ${PACKED_FIXTURE_DIR}/single/layout.json
               ${PACKED_FIXTURE_DIR}/stack/program.bin ${PACKED_FIXTURE_DIR}/stack/sram.bin
               ${PACKED_FIXTURE_DIR}/stack/ddr.bin ${PACKED_FIXTURE_DIR}/stack/layout.json
               ${PACKED_FIXTURE_DIR}/multihead/program.bin ${PACKED_FIXTURE_DIR}/multihead/sram.bin
               ${PACKED_FIXTURE_DIR}/multihead/ddr.bin ${PACKED_FIXTURE_DIR}/multihead/layout.json
               ${PACKED_FIXTURE_DIR}/tinyshape/program.bin ${PACKED_FIXTURE_DIR}/tinyshape/sram.bin
               ${PACKED_FIXTURE_DIR}/tinyshape/ddr.bin ${PACKED_FIXTURE_DIR}/tinyshape/layout.json
               ${PACKED_FIXTURE_DIR}/scaled/program.bin ${PACKED_FIXTURE_DIR}/scaled/sram.bin
               ${PACKED_FIXTURE_DIR}/scaled/ddr.bin ${PACKED_FIXTURE_DIR}/scaled/layout.json
               ${PACKED_FIXTURE_DIR}/mixed/program.bin ${PACKED_FIXTURE_DIR}/mixed/sram.bin
               ${PACKED_FIXTURE_DIR}/mixed/ddr.bin ${PACKED_FIXTURE_DIR}/mixed/layout.json
               ${PACKED_FIXTURE_DIR}/mixed10/program.bin ${PACKED_FIXTURE_DIR}/mixed10/sram.bin
               ${PACKED_FIXTURE_DIR}/mixed10/ddr.bin ${PACKED_FIXTURE_DIR}/mixed10/layout.json
               ${PACKED_FIXTURE_DIR}/head/program.bin ${PACKED_FIXTURE_DIR}/head/sram.bin
               ${PACKED_FIXTURE_DIR}/head/ddr.bin ${PACKED_FIXTURE_DIR}/head/layout.json
               ${PACKED_FIXTURE_DIR}/relocated/program.bin ${PACKED_FIXTURE_DIR}/relocated/sram.bin
               ${PACKED_FIXTURE_DIR}/relocated/ddr.bin ${PACKED_FIXTURE_DIR}/relocated/layout.json
    COMMAND ${Python3_EXECUTABLE} -m python.tests.generate_packed_fixture ${PACKED_FIXTURE_DIR}
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../..
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/../../python/tools/compile_block.py
            ${CMAKE_CURRENT_SOURCE_DIR}/../../python/tools/quantize_matrix.py
            ${CMAKE_CURRENT_SOURCE_DIR}/../../python/tests/generate_packed_fixture.py
            ${CMAKE_CURRENT_SOURCE_DIR}/../../python/golden/reference.py
    VERBATIM)
add_custom_target(packed_fixtures DEPENDS ${PACKED_FIXTURE_DIR}/single/checks.txt ${PACKED_FIXTURE_DIR}/stack/checks.txt
           ${PACKED_FIXTURE_DIR}/multihead/checks.txt ${PACKED_FIXTURE_DIR}/tinyshape/checks.txt ${PACKED_FIXTURE_DIR}/scaled/checks.txt ${PACKED_FIXTURE_DIR}/mixed/checks.txt ${PACKED_FIXTURE_DIR}/mixed10/checks.txt ${PACKED_FIXTURE_DIR}/head/checks.txt ${PACKED_FIXTURE_DIR}/relocated/checks.txt ${PACKED_FIXTURE_DIR}/greedy/checks.txt ${PACKED_FIXTURE_DIR}/greedy_tie/checks.txt ${PACKED_FIXTURE_DIR}/greedy_last/checks.txt ${PACKED_FIXTURE_DIR}/greedy_single/checks.txt ${PACKED_FIXTURE_DIR}/reuse_deep/checks.txt ${PACKED_FIXTURE_DIR}/reuse_logits/checks.txt ${PACKED_FIXTURE_DIR}/reuse_greedy/checks.txt ${PACKED_FIXTURE_DIR}/compact_wide/checks.txt ${PACKED_FIXTURE_DIR}/compact_hidden/checks.txt ${PACKED_FIXTURE_DIR}/strided_wide/checks.txt ${PACKED_FIXTURE_DIR}/strided_small/checks.txt ${PACKED_FIXTURE_DIR}/prefetch_vocab/checks.txt ${PACKED_FIXTURE_DIR}/prefetch_tail/checks.txt ${PACKED_FIXTURE_DIR}/aligned_logits/checks.txt ${PACKED_FIXTURE_DIR}/aligned_odd/checks.txt ${PACKED_FIXTURE_DIR}/fast_select_tie/checks.txt ${PACKED_FIXTURE_DIR}/fast_projection/checks.txt)
add_dependencies(test_npu_packed packed_fixtures)
add_dependencies(test_npu_packed_wide packed_fixtures)
target_compile_definitions(test_npu_packed PRIVATE PACKED_FIXTURE_DIR="${PACKED_FIXTURE_DIR}")
target_compile_definitions(test_npu_packed_wide PRIVATE PACKED_FIXTURE_DIR="${PACKED_FIXTURE_DIR}")

# =============================================================================
# Generate SRAM init files
# =============================================================================

# Generate sram0_init.hex (8192 packed 64-bit zero words)
add_custom_command(
    OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/sram0_init.hex
    COMMAND ${CMAKE_COMMAND} -DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR} -DFILE_NAME=sram0_init.hex -DFILE_SIZE=8192 -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/generate_sram_init.cmake
    COMMENT "Generating SRAM0 initialization file"
)

# Generate sram1_init.hex (8KB of zeros)
add_custom_command(
    OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/sram1_init.hex
    COMMAND ${CMAKE_COMMAND} -DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR} -DFILE_NAME=sram1_init.hex -DFILE_SIZE=8192 -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/generate_sram_init.cmake
    COMMENT "Generating SRAM1 initialization file"
)

add_custom_target(sram_init ALL DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/sram0_init.hex ${CMAKE_CURRENT_BINARY_DIR}/sram1_init.hex)

# Make tests depend on the init files
add_dependencies(test_npu_smoke sram_init)
add_dependencies(test_integration sram_init)
add_dependencies(test_gpt2_block sram_init)

# =============================================================================
# Testing
# =============================================================================

enable_testing()
add_test(NAME MAC_Unit COMMAND test_mac_unit)
add_test(NAME Systolic_Array COMMAND test_systolic_array)
add_test(NAME Systolic_Small_Param COMMAND test_systolic_small_param)
add_test(NAME Softmax_Engine COMMAND test_softmax_engine)
add_test(NAME Bounded_Round_Div COMMAND test_bounded_round_div)
add_test(NAME Bounded_Round_Div_Pipe COMMAND test_bounded_round_div_pipe)
add_test(NAME LayerNorm_Engine COMMAND test_layernorm_engine)
add_test(NAME GELU_Engine COMMAND test_gelu_engine)
add_test(NAME Vec_Engine COMMAND test_vec_engine)
add_test(NAME NPU_Smoke COMMAND test_npu_smoke)
add_test(NAME Integration COMMAND test_integration)
add_test(NAME GPT2_Block COMMAND test_gpt2_block)

add_test(NAME Microcode_Controller COMMAND test_microcode_controller)

add_test(NAME NPU_Vector COMMAND test_npu_vector)

add_test(NAME NPU_DMA COMMAND test_npu_dma)

add_test(NAME NPU_GEMM COMMAND test_npu_gemm)

add_test(NAME NPU_GELU COMMAND test_npu_gelu)

add_test(NAME NPU_LayerNorm COMMAND test_npu_layernorm)

add_test(NAME NPU_Softmax COMMAND test_npu_softmax)

add_test(NAME NPU_Transformer COMMAND test_npu_transformer)

add_test(NAME NPU_Packed COMMAND test_npu_packed)
add_test(NAME NPU_Packed_Wide COMMAND test_npu_packed_wide)
set_tests_properties(NPU_Packed_Wide PROPERTIES RUN_SERIAL TRUE)
add_test(NAME NPU_KV_Cache COMMAND ${Python3_EXECUTABLE} -m python.tests.test_kv_cache_rtl $<TARGET_FILE:test_npu_packed>)
set_tests_properties(NPU_KV_Cache PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../..)
add_test(NAME NPU_Llama_Cache COMMAND ${Python3_EXECUTABLE} -m python.tests.test_llama_cache_rtl $<TARGET_FILE:test_npu_packed>)
set_tests_properties(NPU_Llama_Cache PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../..)
add_test(NAME NPU_Tiled_Projection COMMAND ${Python3_EXECUTABLE} -m python.tests.test_tiled_projection_rtl $<TARGET_FILE:test_npu_packed>)
set_tests_properties(NPU_Tiled_Projection PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../..)
add_test(NAME NPU_Tiled_Projection_Wide COMMAND ${Python3_EXECUTABLE} -m python.tests.test_tiled_projection_rtl $<TARGET_FILE:test_npu_packed_wide> --memory-word-bytes ${NPU_WIDE_BYTES})
set_tests_properties(NPU_Tiled_Projection_Wide PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../.. RUN_SERIAL TRUE)
add_test(NAME NPU_Qwen_Block COMMAND ${Python3_EXECUTABLE} -m python.tests.test_qwen_block_rtl $<TARGET_FILE:test_npu_packed_wide>)
set_tests_properties(NPU_Qwen_Block PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../.. RUN_SERIAL TRUE)
add_test(NAME NPU_Vocabulary_Chunks COMMAND ${Python3_EXECUTABLE} -m python.tests.test_vocabulary_chunk_rtl $<TARGET_FILE:test_npu_packed_wide>)
set_tests_properties(NPU_Vocabulary_Chunks PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../.. RUN_SERIAL TRUE)
add_test(NAME NPU_Chunked_GEMV COMMAND ${Python3_EXECUTABLE} -m python.tests.test_chunked_gemv_rtl $<TARGET_FILE:test_npu_packed> --memory-word-bytes 8)
set_tests_properties(NPU_Chunked_GEMV PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../..)
add_test(NAME NPU_Chunked_GEMV_Wide COMMAND ${Python3_EXECUTABLE} -m python.tests.test_chunked_gemv_rtl $<TARGET_FILE:test_npu_packed_wide> --memory-word-bytes ${NPU_WIDE_BYTES})
set_tests_properties(NPU_Chunked_GEMV_Wide PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../.. RUN_SERIAL TRUE)
add_test(NAME NPU_Precision_Projection COMMAND ${Python3_EXECUTABLE} -m python.tests.test_precision_projection_rtl $<TARGET_FILE:test_npu_packed> --memory-word-bytes 8)
set_tests_properties(NPU_Precision_Projection PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../..)
add_test(NAME NPU_Precision_Projection_Wide COMMAND ${Python3_EXECUTABLE} -m python.tests.test_precision_projection_rtl $<TARGET_FILE:test_npu_packed_wide> --memory-word-bytes ${NPU_WIDE_BYTES})
set_tests_properties(NPU_Precision_Projection_Wide PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../.. RUN_SERIAL TRUE)
add_test(NAME NPU_Precision_RMSNorm COMMAND ${Python3_EXECUTABLE} -m python.tests.test_precision_rmsnorm_rtl $<TARGET_FILE:test_npu_packed> --memory-word-bytes 8)
set_tests_properties(NPU_Precision_RMSNorm PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../..)
add_test(NAME NPU_Precision_RMSNorm_Wide COMMAND ${Python3_EXECUTABLE} -m python.tests.test_precision_rmsnorm_rtl $<TARGET_FILE:test_npu_packed_wide> --memory-word-bytes ${NPU_WIDE_BYTES})
set_tests_properties(NPU_Precision_RMSNorm_Wide PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../.. RUN_SERIAL TRUE)
add_test(NAME NPU_Precision_Vector COMMAND ${Python3_EXECUTABLE} -m python.tests.test_precision_vector_rtl $<TARGET_FILE:test_npu_packed> --memory-word-bytes 8)
set_tests_properties(NPU_Precision_Vector PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../..)
add_test(NAME NPU_Precision_Vector_Wide COMMAND ${Python3_EXECUTABLE} -m python.tests.test_precision_vector_rtl $<TARGET_FILE:test_npu_packed_wide> --memory-word-bytes ${NPU_WIDE_BYTES})
set_tests_properties(NPU_Precision_Vector_Wide PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../.. RUN_SERIAL TRUE)
add_test(NAME NPU_Raw_GEMV COMMAND ${Python3_EXECUTABLE} -m python.tests.test_raw_gemv_rtl $<TARGET_FILE:test_npu_packed> --memory-word-bytes 8)
set_tests_properties(NPU_Raw_GEMV PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../..)
add_test(NAME NPU_Raw_GEMV_Wide COMMAND ${Python3_EXECUTABLE} -m python.tests.test_raw_gemv_rtl $<TARGET_FILE:test_npu_packed_wide> --memory-word-bytes ${NPU_WIDE_BYTES})
set_tests_properties(NPU_Raw_GEMV_Wide PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../.. RUN_SERIAL TRUE)
add_test(NAME NPU_Precision_Vocabulary COMMAND ${Python3_EXECUTABLE} -m python.tests.test_precision_vocabulary_rtl $<TARGET_FILE:test_npu_packed> --memory-word-bytes 8)
set_tests_properties(NPU_Precision_Vocabulary PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../..)
add_test(NAME NPU_Precision_Vocabulary_Wide COMMAND ${Python3_EXECUTABLE} -m python.tests.test_precision_vocabulary_rtl $<TARGET_FILE:test_npu_packed_wide> --memory-word-bytes ${NPU_WIDE_BYTES})
set_tests_properties(NPU_Precision_Vocabulary_Wide PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../.. RUN_SERIAL TRUE)

add_test(NAME Host_Greedy COMMAND ${Python3_EXECUTABLE} -m unittest python.tests.test_rtl_greedy)
set_tests_properties(Host_Greedy PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../..")

add_test(NAME NPU_AXIL COMMAND test_npu_axil)

add_test(NAME NPU_Precision_Softmax COMMAND ${Python3_EXECUTABLE} -m python.tests.test_precision_softmax_rtl $<TARGET_FILE:test_npu_packed> --memory-word-bytes 8)
set_tests_properties(NPU_Precision_Softmax PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../..)
add_test(NAME NPU_Precision_Softmax_Wide COMMAND ${Python3_EXECUTABLE} -m python.tests.test_precision_softmax_rtl $<TARGET_FILE:test_npu_packed_wide> --memory-word-bytes ${NPU_WIDE_BYTES})
set_tests_properties(NPU_Precision_Softmax_Wide PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../.. RUN_SERIAL TRUE)

add_test(NAME Qwen_General_Host COMMAND ${Python3_EXECUTABLE} -m unittest python.tests.test_qwen_general)
set_tests_properties(Qwen_General_Host PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../..")

add_test(NAME Qwen_Quantization_Study COMMAND ${Python3_EXECUTABLE} -m unittest python.tests.test_qwen_quantization_study)
set_tests_properties(Qwen_Quantization_Study PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../..")

add_test(NAME NPU_Packed_W12 COMMAND ${Python3_EXECUTABLE} -m python.tests.test_packed_w12_rtl $<TARGET_FILE:test_npu_packed> --memory-word-bytes 8)
set_tests_properties(NPU_Packed_W12 PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../.. RUN_SERIAL TRUE)
add_test(NAME NPU_Packed_W12_Wide COMMAND ${Python3_EXECUTABLE} -m python.tests.test_packed_w12_rtl $<TARGET_FILE:test_npu_packed_wide> --memory-word-bytes ${NPU_WIDE_BYTES})
set_tests_properties(NPU_Packed_W12_Wide PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../.. RUN_SERIAL TRUE)
