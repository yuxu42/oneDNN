# GEMM convolution legacy post-op restoration

Timeline: `tree-bf16c4b15aaf1a86`, task `full-func`.

## Summary

Restored the baseline oneDNN fork capability that let FP32 fused `x64:gemm:jit` convolution retain legacy depthwise scale/shift and quantization post-ops. The port is semantic rather than a wholesale historical checkout: current runtime attribute layouts, `DNNL_ARG_ATTR_MULTIPLE_POST_OP(...)` memory arguments, modern binary/eltwise/PReLU support, and the current scalar post-op engine remain in use.

The clean result preserves `x64:gemm:jit` for the reported `Conv_2D_GEMM_FP32_dilated_fusing` class, including ReLU + depthwise scale/shift, and for 1x1 quantize-dequantize cases.

## Source comparison

Evidence source:

- `report-gemm-selection.md` in the G1 report: baseline selected `x64:gemm:jit`, candidate rejected legacy depthwise/quantization and fell back to NCSP/JIT.
- Baseline fork commit `9b1cd7c467...`: `[FORK][FEATURE] Migrate legacy post ops and zero points on runtime data pointers`.
- Current HEAD at start: `a23b698748693dc2634d28c7aee96b8c57e086b8`.

The current tree already contained the baseline runtime pieces needed by a current-API port: legacy post-op append APIs use per-entry offsets, primitive descriptors count depthwise/quantization runtime inputs, and `ref_post_ops_t::execute()` reads those inputs by post-op index. The missing scope was GEMM admission/initialization/execution plus ref-post-op validation.

## Implementation

Changed only:

- `src/cpu/gemm_convolution_utils.hpp`: track `with_depthwise` and `with_quantization` in `conv_gemm_conf_t`.
- `src/cpu/gemm_convolution_utils.cpp`: accept PReLU, depthwise, and quantization in the x64 post-op validator while retaining sum/binary/eltwise checks; initialize the legacy flags.
- `src/cpu/gemm_convolution.hpp`: instantiate/initialize `ref_post_ops_t` for legacy-only as well as modern post-op chains.
- `src/cpu/gemm_convolution.cpp`: run scalar post-processing for legacy chains in both NCSP and NSPC; pass the global output-channel index for per-channel parameters. The NSPC logical offset includes batch, group/channel, and 3D spatial position so modern full-tensor binary RHS operands remain correct.
- `src/cpu/primitive_attr_postops.hpp`: allow depthwise/quantization primitive kinds in ref post-op validation.
- `src/cpu/primitive_attr_postops.cpp`: accept those kinds in the corresponding validator switch. Their execution code was already present and runtime-memory based.

No tests, thresholds, tolerances, ISA defaults, OpenVINO files, or submodules were changed. Existing modern post-op support is retained.

## Validation

Validation was performed from a detached clean worktree at `a23b698748` with exactly the six-file GEMM patch above, avoiding unrelated concurrently staged planar files in the shared worktree.

### Standalone build

```sh
cmake -S . -B build-gemm -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DDNNL_BUILD_TESTS=ON -DDNNL_TEST_SET=CI
cmake --build build-gemm --target dnnl benchdnn -j 16
```

Result: success; 683 compile/link steps, including `libdnnl` and benchdnn.

### Direct API probes

An existing external functional probe was restricted to execute only descriptors whose implementation was `x64:gemm:jit`. It compares each result against its own double-precision/reference calculation.

Passing results:

| chain | layout | implementations/runs |
|---|---|---|
| ReLU + depthwise scale/shift, with and without binary add | NCHW | 2/2, all `x64:gemm:jit` |
| ReLU + depthwise scale/shift, with and without binary add | NHWC | 2/2, all `x64:gemm:jit` |
| quantize-dequantize, with and without ReLU | NCHW | 2/2, all `x64:gemm:jit` |
| quantize-dequantize, with and without ReLU | NHWC | 2/2, all `x64:gemm:jit` |

A 2x2-dilated 1x1 FP32 variant matching the reported GEMM fused case also passed 2/2 and dispatched `x64:gemm:jit`.

Representative summary evidence:

```text
PASS fwd/conv1x1/f32/nchw/relu_dwss impl=x64:gemm:jit
PASS fwd/conv1x1/f32/nhwc/relu_dwss impl=x64:gemm:jit
PASS fwd/conv1x1/f32/nchw/qdq impl=x64:gemm:jit
PASS fwd/conv1x1/f32/nhwc/qdq impl=x64:gemm:jit
```

### benchdnn

Modern post-op control, forced to the GEMM implementation:

```sh
build-gemm/tests/benchdnn/benchdnn --mode=C --conv --reset \
  --dt=f32 --stag=nchw --wtag=oihw --dtag=nchw --dir=FWD_I \
  --impl=x64:gemm:jit \
  --attr-post-ops='relu+mul:f32:per_oc+add:f32:per_oc' \
  mb2ic12oc6ih7oh7kh1sh1dh2ph0iw7ow7kw1sw1dw2pw0
```

Result:

```text
0:PASSED
| x64:gemm:jit : 1 (100%) |
tests:1 passed:1 ... failed:0
```

The legacy post-op kinds are fork API extensions and are not representable by stock benchdnn attribute syntax, so their correctness and dispatch are covered by the direct API probes above.

## Local evidence

Execution logs were stored outside the repository:

- `/tmp/gemm-clean-nchw-dw.log`
- `/tmp/gemm-clean-nhwc-dw.log`
- `/tmp/gemm-clean-nchw-q.log`
- `/tmp/gemm-clean-nhwc-q.log`
- `/tmp/gemm-clean-dilated-dw.log`
- `/tmp/gemm-clean-bench-modern.log`

No OV checkout or OV submodule was checked out or edited.

## Scope and limits

This focused restoration covers forward FP32 GEMM convolution legacy depthwise and quantization post-ops. It deliberately does not reintroduce unrelated planar convolution implementation files, does not alter training paths, and does not replace the current modern JIT post-op implementations. The clean validation isolates this patch from concurrent planar work in the shared checkout.
