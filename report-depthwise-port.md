# 1D/3D GroupConv depthwise port

## Summary

Restored the OpenVINO fork's forward depthwise JIT implementation as a fallback behind the modern `jit_uni_dw` entry for FP32 AVX2/AVX-512 and BF16 AVX-512. The fallback restores blocked `aBc16b` / `aBc8b` 1D and `aBcde16b` / `acdeb` 3D execution, including 1D BF16 input/weights with FP32 destination, sum, modern binary/eltwise chains, and OV legacy depthwise/quantization post-ops.

The modern 2D depthwise implementation remains first in the list and continues to handle 2D. The fork implementation is reached when modern `jit_uni_dw` rejects rank 3 or 5. CMake's x64 source glob discovers all restored `.cpp` files automatically; no CMake edit was needed.

## Scope and source comparison

Compared revision `4389bf0b` fork files with the current `jit_uni_dw_*` sources.

Modern blockers were present in both initialization and execution:

- `jit_uni_dw_conv_kernel_utils.cpp`: hard-coded `ndims == 4`, `nChw16c`, `Goihw16g`, and 2D dimension/indexing assumptions.
- `jit_uni_dw_convolution.cpp`: forward execution computes 2D offsets and iterates only `(mb, channel-block, oh)`.
- `jit_uni_dw_conv_kernel_f32.cpp` / BF16 kernel: kernel arithmetic itself is width-oriented, but the modern configuration/driver only supplies 2D spatial state.

A minimal extension would therefore not be an isolated guard removal. Restored the old purpose-built fork files and adapted only current-API differences:

- removed upstream-removed SSE4.1 instantiations;
- changed injectors from ISA templates to current Vmm templates;
- added current `DEFINE_PD_CREATE` definitions and PD/primitive engine signatures;
- initialized post-op memory formats through `primitive_attr_t::set_default_formats`;
- retained 1D/3D format selection and 3D spatial driver from the fork;
- aligned mixed binary + legacy post-op runtime pointer indices;
- added BF16 quantization injector execution.

Restored files:

- `src/cpu/x64/jit_uni_fork_dw_conv_kernel_f32.{hpp,cpp}`
- `src/cpu/x64/jit_uni_fork_dw_conv_kernel_utils.hpp`
- `src/cpu/x64/jit_uni_fork_dw_convolution.{hpp,cpp}`
- `src/cpu/x64/jit_avx512_core_fork_bf16_dw_conv_kernel.{hpp,cpp}`

Registered from `src/cpu/cpu_convolution_list.cpp` after the modern entry for FP32 AVX-512, FP32 AVX2, BF16->FP32, and BF16->BF16.

## Validation

Standalone Release build (`build-required`):

```sh
cmake -S . -B build-required -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DDNNL_BUILD_TESTS=ON -DDNNL_TEST_SET=CI
cmake --build build-required --target dnnl benchdnn -j 16
```

Result: success; both `libdnnl` and benchdnn linked.

Representative benchdnn checks passed with correctness mode and no tolerance/test changes:

- 1D FP32 AVX-512 `nCw16c`, sum: `jit_dw:avx512_core`.
- 1D BF16->FP32 AVX-512, sum: `jit_dw:avx512_core_bf16`.
- 1D FP32 AVX-512 Relu + per-channel multiply + add.
- 1D BF16->FP32 AVX-512 Relu + per-channel multiply + add.
- 1D FP32 AVX2 `nCw8c`, Relu + per-channel multiply + add: `jit_dw:avx2`.
- 1D FP32/BF16 padded, strided, dilated kernels with sum + Relu.
- 3D FP32 blocked 1x1x1 and 3x3x3 kernels with sum/binary chains: `jit_dw:avx512_core`.
- 3D FP32 `ndhwc` with per-channel binary add: `jit_dw:avx512_core`.

Dispatch evidence from the representative BF16 probe:

```text
convolution,jit_dw:avx512_core_bf16,forward_training,
src:bf16::blocked:aBc16b::f0 wei:bf16::blocked:Abcd16a::f0
dst:f32::blocked:aBc16b::f0,attr-post-ops:eltwise_relu+binary_mul:f32:2:any+binary_add:f32:2:any
```

Direct API probes (outside the source tree) asserted exact legacy post-op values and dispatch:

- FP32 1D `depthwise_scale_shift`: result `2.000`, implementation `jit_dw:avx512_core`.
- FP32 1D quantize-dequantize after Relu: result `7.000`, implementation `jit_dw:avx512_core`.
- BF16 src/weights + FP32 destination `depthwise_scale_shift`: result `2.000`, implementation `jit_dw:avx512_core_bf16`.
- BF16 src/weights + FP32 destination quantize-dequantize: result `7.000`, implementation `jit_dw:avx512_core_bf16`.
- Binary add followed by legacy depthwise scale/shift: result `5.000`, verifying mixed runtime pointer alignment.

Existing depthwise regression suite:

```sh
build-required/tests/benchdnn/benchdnn --mode=C --conv \
  --batch=tests/benchdnn/inputs/conv/test_conv_depthwise
```

Result: `53016` tests, `39497` passed, `13471` skipped by existing suite options, `0` failed, `0` unimplemented, `48` existing mistrusted entries.

## Limits

- The historical fork deliberately rejects BF16 3D (`ndims == 5`); this port preserves that scope. FP32 3D is supported.
- Restored implementation is forward-only. It does not alter training/backward dispatch or the modern 2D path.
- The legacy benchdnn `DW:` fused-convolution syntax is a fused two-primitive scenario and is not the direct OV legacy attribute API; direct C++ API probes cover the legacy depthwise/quantization attributes used by OV.
- No OpenVINO files were edited. The parent integration must update the OV submodule checkout after this oneDNN build/commit is complete.

## Policy

No tests, skips, thresholds, tolerances, or ISA defaults were changed.

## Evidence locations

Local probe logs used during validation:

- `/tmp/dw-1d-f32-chain-fixed.log`
- `/tmp/dw-1d-bf16-chain-fixed.log`
- `/tmp/dw-1d-representatives.log`
- `/tmp/dw-3d-representatives.log`
- `/tmp/dw-legacy-api-validated.log`
- `/tmp/dw-bf16-depthwise-api.log`
- `/tmp/dw-bf16-quant-api.log`
- `/tmp/dw-mixed-api.log`
- `/tmp/test_conv_depthwise.log`
- `/tmp/depthwise-cmake.log`

These logs are execution evidence and are not repository deliverables.
