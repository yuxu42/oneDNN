# FP32 and I8 convolution legacy post-ops

## Scope

Restored legacy `depthwise` and `quantization` post-ops in the remaining x64 direct and 1x1 convolution kernels:

- AVX-512 common FP32 direct and 1x1
- AVX2 FP32 direct and 1x1
- AVX2/VNNI `jit_uni_x8s8s32x` I8 direct and 1x1

The change is convolution-only. Tests, skips, and tolerances were not modified. Pooling files modified concurrently by another agent were not staged or edited for this work.

## Implementation

The current generic `jit_uni_postops_injector_t` already contains the legacy depthwise/quantization injectors. The convolution callers now:

- admit `depthwise` and `quantization` in `post_ops_ok` and set `jcp.with_depthwise` / `jcp.with_quantization`;
- construct the injector with quantization register parameters;
- provide channel offsets (`oc_off`) from the direct and 1x1 execution drivers;
- copy runtime legacy post-op pointers to a stack area, preserving stack offsets across kernel-local pushes;
- pass depthwise/quantization dynamic parameters and per-accumulator channel offsets to `compute_vector_range`;
- release the post-op pointer stack before returning.

The old fork commits `703c82a288` and `a820a599b3` were used as semantic oracles. Their code was adapted to the current vector-typed injector and runtime-pointer APIs rather than cherry-picked.

## Validation

Standalone build:

```text
cmake --build build-rebase -j8 --target benchdnn
```

Result: success.

Forced regular post-op benchdnn smoke tests:

- `jit:avx512_core`, FP32 direct, blocked `nChw16c`, ReLU: PASS
- `jit_1x1:avx512_core`, FP32 1x1, blocked `nChw16c`, ReLU: PASS
- `jit_uni_int8:avx2_vnni`, U8/S8/F32 direct, NHWC / `any` weights, ReLU: PASS
- `jit_uni_int8_1x1:avx2_vnni`, U8/S8/F32 1x1, NHWC / `any` weights, ReLU: PASS

A small API probe created a convolution with a fused chain

```text
depthwise_scale_shift + quantization_quantize_dequantize
```

using dilation 1 and padding 2 for the direct case and runtime post-op buffers. `ONEDNN_VERBOSE=1` confirmed these implementations and executions:

```text
jit:avx512_core
jit_1x1:avx512_core
jit_uni_int8:avx2_vnni
jit_uni_int8_1x1:avx2_vnni
```

The probe was also rerun with `DNNL_MAX_CPU_ISA=AVX2`, selecting:

```text
jit:avx2
jit_1x1:avx2
jit_uni_int8:avx2
jit_uni_int8_1x1:avx2
```

All eight executions completed, with non-zero expected first outputs (`32` for the dilated 3x3 direct case and `8` for 1x1).

## Commit

The final commit is recorded in the commit created after this report.
