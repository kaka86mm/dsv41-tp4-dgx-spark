add_library(dsk_kernels STATIC
  act_quant.cu
  gemv_fp8.cu
  moe.cu
  gemv16.cu
  gemv_fp4.cu
  l2pf.cu
  norm_router.cu
  prefill.cu
  prefill_attn.cu
  prefill_index.cu
  prefill_comp.cu
  prefill_mhc.cu
  cublaslt_fp8.cu
)
target_include_directories(dsk_kernels PUBLIC ${CMAKE_SOURCE_DIR})
target_link_libraries(dsk_kernels PUBLIC ${CMAKE_DL_LIBS})

add_executable(test_kernels tests/test_kernels.cu)
target_link_libraries(test_kernels dsk_kernels dsattn)

add_executable(bench_kernels tests/bench_kernels.cu)
target_link_libraries(bench_kernels dsk_kernels dsattn)

# the prefill attention side (M5, part 2), checked against engine/attn's kernels and reference cases
add_executable(test_pure_fp8_port tests/test_pure_fp8_port.cu)
target_link_libraries(test_pure_fp8_port dsk_kernels dsattn)

add_executable(test_decode_moe_port tests/test_decode_moe_port.cu)
target_link_libraries(test_decode_moe_port dsk_kernels dsattn)

add_executable(test_pattn tests/test_pattn.cu)
target_link_libraries(test_pattn dsk_kernels dsattn)
add_executable(bench_pattn tests/bench_pattn.cu)
target_link_libraries(bench_pattn dsk_kernels dsattn)
add_executable(bench_chain tests/bench_chain.cu)
target_link_libraries(bench_chain dsk_kernels dsattn)

# lossless weight compression benches (docs/engine.md; stack5.md): bench only
add_executable(bench_wcomp tests/bench_wcomp.cu)
target_link_libraries(bench_wcomp dsk_kernels dsattn)
