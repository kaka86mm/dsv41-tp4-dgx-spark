add_library(dsmodel STATIC model.cu ops.cu fused.cu sample.cu prefill.cu state.cu spec.cu wave_probe.cu spill.cpp loop.cu glp.cu)
target_include_directories(dsmodel PUBLIC ${CMAKE_SOURCE_DIR})
target_link_libraries(dsmodel PUBLIC dsattn dsk_kernels dsgb10_comm engram dsw_loader dspark)

add_executable(coll_tests tests/coll_tests.cu)
target_include_directories(coll_tests PRIVATE ${CMAKE_SOURCE_DIR}/attn/tests)
target_link_libraries(coll_tests dsmodel)

# B3: the batch spec step's layout and verdicts (spec_batch.h) against a host reference; host only, no GPU
add_executable(spec_batch_test tests/spec_batch_test.cu)
target_include_directories(spec_batch_test PRIVATE ${CMAKE_SOURCE_DIR})

# SpillFile io_uring vs pwrite/pread byte-exact verification & NVMe throughput microbench
add_executable(spill_test tests/spill_test.cu)
target_link_libraries(spill_test dsmodel)

# Wave 12 formal property & invariant tests (Gumbel finiteness/parity, CERT=2 Cauchy-Schwarz soundness, wide bounds)
add_executable(wave12_invariants_test tests/wave12_invariants_test.cu)
target_include_directories(wave12_invariants_test PRIVATE ${CMAKE_SOURCE_DIR})

# Wave 1E formal GPU property & regression invariants (exhaustive 65536-BF16 e4m3x4_hw, M=1..640 LM-head
# bf16x regression, slot/unit 1M big-slot non-overlap, real-GPU causal sparse_attn + indexer masking)
add_executable(wave1e_invariants_test tests/wave1e_invariants_test.cu)
target_include_directories(wave1e_invariants_test PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(wave1e_invariants_test dsk_kernels dsattn)

# Wave 1F formal adversarial property & real-GPU invariants (100K sub-linear 1M indexer upper bounds +
# score_p_kernel parity, wide 2D-masked CERT=2 R=17..640, kUnitMul=32/224-slot + 32-sess poisoned GPU,
# Bug #8 ugly-jagged wide-bucket engram stride & real-GPU pack)
add_executable(wave1f_invariants_test tests/wave1f_invariants_test.cu)
target_include_directories(wave1f_invariants_test PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(wave1f_invariants_test dsk_kernels dsattn engram)

# Wave 2 adversarial formal invariant & real-GPU property suite (1M sub-linear indexer + top-2048,
# DSGB10_THINK_EXACT=7 / DSML routing across R=3..224, WIDE_FP4 / DEC_FP4_SKIP=2 odd-row & dequant
# bounds, 224-slot poisoned KV/indexer isolation, zero-WAR-race & PDL stress)
add_executable(wave2_invariants_test tests/wave2_invariants_test.cu)
target_include_directories(wave2_invariants_test PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(wave2_invariants_test dsk_kernels dsattn)

# Wave 3 formal invariants, ugly-jagged & wide-row gate (R=3..224 + 641,700,768), replay/prefill
# final-token KV + pure-FP8 hidden parity, and SpillFile checksum + fadvise zero-bloat property test
add_executable(wave3_invariants_test tests/wave3_invariants_test.cu)
target_include_directories(wave3_invariants_test PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(wave3_invariants_test dsmodel)
# Wave 3B formal adversarial invariant & real-GPU parity suite (zero-penalty WIDE=896, k_sample<0>,
# compact k_step_in, zero-stack fused AR, BG=12 masked2d, balanced split head, wide roofline 0-drift)
add_executable(wave3b_invariants_test tests/wave3b_invariants_test.cu)
target_include_directories(wave3b_invariants_test PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(wave3b_invariants_test dsmodel dsk_kernels dsattn)

# Wave 4 Branch D formal adversarial invariant & collectives parity suite (FastDiv, 13 ugly R
# collectives parity via kLoopProxy + 4 KiB wrap-around, 4-rank 2-hop bcast_host, Bug #14C + tail_snap + 224-slot)
add_executable(wave4_invariants_test tests/wave4_invariants_test.cu)
target_include_directories(wave4_invariants_test PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(wave4_invariants_test dsgb10_comm)

add_executable(loop_parity_test tests/loop_parity_test.cu)
target_include_directories(loop_parity_test PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(loop_parity_test dsmodel)

# Profiling builds (-DDSGB10_NVTX=ON): NVTX ranges per turn, chunk, layer and part for nsys (model/nvtx.h),
# and DSGB10_ROUTE_DUMP (model/prefill.cu). The ranges cost nothing without a profiler attached.
option(DSGB10_NVTX "NVTX ranges in the model and the server, for nsys" OFF)
if(DSGB10_NVTX)
  target_compile_definitions(dsmodel PUBLIC DSGB10_NVTX)
endif()

# GLP spec v3: fail-closed GGUF reader + hc_fold_pre_engram projection kernels
add_executable(test_glp tests/test_glp.cu)
target_include_directories(test_glp PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(test_glp dsmodel)
