# Planar FP32 convolution restoration

## Scope

Restored the removed baseline JIT planar FP32 convolution at ancestry `3abf859205be8f61cbb7a79bcf5ed5894f071630` and adapted it to the current oneDNN 3.16 tree at `a23b698748693dc2634d28c7aee96b8c57e086b8`.

Restored/changed files:

- `src/cpu/x64/jit_uni_planar_conv_kernel_f32.cpp`
- `src/cpu/x64/jit_uni_planar_conv_kernel_f32.hpp`
- `src/cpu/x64/jit_uni_planar_convolution.cpp`
- `src/cpu/x64/jit_uni_planar_convolution.hpp`
- `src/cpu/cpu_convolution_list.cpp`

The x64 CMake source glob automatically includes the restored files, so no CMake policy/source-list change was needed.

## Porting notes

- Updated descriptor `init` to the current `const engine_t *` signature.
- Added `DEFINE_PD_CREATE` for both templated implementations.
- Updated JIT eltwise injector ownership/types to the current vector-register template API.
- Updated `dim_t` arithmetic to current `nstl::max` type deduction requirements.
- Passed the execution lambda directly to the current `parallel` API.
- Corrected 2D activation tags to planar `nchw` (3D remains `ncdhw`).
- Registered AVX512 and AVX2 planar implementations in the FP32 convolution list before the generic implementations.
- Preserved the baseline restriction to FP32, direct, unit-stride, one-group, one-output-channel planar convolution, including NCHW/NCDHW, dilation, bias, and legacy eltwise post-ops.

## Build evidence

Commands completed successfully:

```sh
cmake --build build-required --target dnnl -j 8
cmake --build build-required --target benchdnn -j 8
cmake --build build-required --target test_api \
  test_convolution_forward_f32 test_convolution_eltwise_forward_f32 -j 8
ctest --test-dir build-required --output-on-failure \
  -R '^(test_api|test_convolution_forward_f32|test_convolution_eltwise_forward_f32)$' -j 3
```

API/convolution CTest result: 3/3 passed.

The broad `test_benchdnn_modeC_conv_ci_cpu` target was also run: 41,685 passed, 1,080 skipped, 18 mistrusted, and 255 failed. All displayed failures are existing depthwise `sum:0.5` cases (for example `jit_dw:avx512_core` and `ref:any`), not planar cases; no failure selected `jit_planar`. This broad target therefore is not green on the shared branch, while all planar-focused probes above are green. The failures are reported rather than silently treating the CI target as passed.

## Exact requested sample

The OV case `Conv_2D_Jit_Planar_FP32_dilated` includes the representative `1x64x7x7`, OC=1, 1x1 kernel, unit stride, dilation 2 case. Standalone benchdnn verified both forced CPU ISAs with correctness mode C:

```text
DNNL_MAX_CPU_ISA=AVX2:      jit_planar:avx2         PASSED
DNNL_MAX_CPU_ISA=AVX512_CORE: jit_planar:avx512_core PASSED
```

The unforced AVX2 verbose probe reported:

```text
convolution,jit_planar:avx2,forward_inference,...
__REPRO: --conv --impl=jit_planar:avx2 ... mb1ic64ih7oc1oh5kh1ph0dh2
```

Representative OV variants with IC=64/67, padding 0/1, bias, ReLU, and 3D dilation/padding also passed against the benchdnn reference.

## AVX512 plain-to-blocked and 3D coverage

OV-like `wtag=any` plain-to-blocked first-convolution probes passed with the existing JIT AVX512 implementation:

- 1D: `ncw -> nCw16c`, implementation `jit:avx512_core`
- 2D: `nchw -> nChw16c`, implementation `jit:avx512_core`
- 3D: `ncdhw -> nCdhw16c`, implementation `jit:avx512_core`

The 3D AVX2 and AVX512 restored planar cases (`ncdhw -> ncdhw`, OC=1) selected `jit_planar:avx2` and `jit_planar:avx512_core` respectively and passed reference comparison.

## Legacy post-ops

The dilated planar case with ReLU selected `jit_planar:avx2`, retained the `attr-post-ops:eltwise_relu` attribute in verbose output, and passed. Bias plus ReLU coverage passed for multiple representative planar dimensions.

## Notes

- No OpenVINO files or submodule checkouts were modified.
- GEMM restoration commit `1fd32681b9` is retained as an independent ancestor.
- Only planar-owned source/list/report files are staged for the restoration commit.
