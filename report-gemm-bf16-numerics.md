# BF16 GEMM convolution legacy post-op numerics

Timeline: `tree-bf16c4b15aaf1a86`, task `full-func`.

## Summary

`1fd32681b9` restored admission and descriptor support for legacy depthwise and quantization post-ops in the generic FP32 GEMM convolution path. BF16 source/weights with an f32 destination, however, execute the distinct `src/cpu/x64/gemm_bf16_convolution.cpp` post-process JIT. That JIT still constructed the post-op injector only for modern eltwise/binary post-ops and invoked only its modern overload. Consequently `depthwise_scale_shift` was present in the accepted primitive attributes but was not evaluated. The result was an un-fused GEMM/bias/PReLU output, with every output wrong in the reported cases while verbose dispatch still showed `x64:gemm:jit`.

The fix enables the existing fork legacy post-op injector support in the BF16 GEMM post-process kernel. It preserves the current modern eltwise/binary execution path and adds the missing runtime argument, per-output-channel offset, broadcast, stack, and mask handling needed by depthwise/quantization chains.

No OpenVINO files, planar convolution files, tests, tolerances, thresholds, or ISA defaults were changed.

## Source analysis

Comparison inputs:

- old fork baseline: `4389bf0b96`
- restored current commit: `1fd32681b9`
- assigned worktree start: `fa46debe74`
- exact filters: `sample-fails-remaining3.json`

Legacy `4389bf0b` BF16 GEMM handled depthwise post-ops directly in its post-process kernel. It:

1. copied the runtime depthwise data pointer from the post-op argument array,
2. maintained a byte offset for the global output-channel index,
3. broadcast the selected channel's scale/shift across a vector of spatial values, and
4. applied the operation in the configured chain order.

The current post-op infrastructure already contains the corresponding fork additions (`jit_uni_postops_injector` depthwise/quantization constructors and dynamic parameters), so reintroducing a second private scalar implementation was unnecessary. The BF16 GEMM kernel simply did not connect to it.

## Failure mechanism and fix

Changed only:

- `src/cpu/x64/gemm_bf16_convolution.hpp`
- `src/cpu/x64/gemm_bf16_convolution.cpp`

The implementation now:

- allocates quantization/depthwise helper registers and constructs `jit_uni_postops_injector_t` with quantization static parameters when a legacy post-op is present;
- calls the injector overload taking `depthwise_injector::dynamic_params_t` and `quantization_injector::dynamic_params_t` so the whole configured chain is evaluated in order;
- broadcasts the current output channel's runtime scale/shift parameters across the spatial lane vector;
- copies legacy runtime pointers to a stable stack-relative array and restores the stack before return;
- initializes the per-channel offset from `g_oc_offset` and advances it for each output-channel iteration;
- uses `k3` for the vector-tail store mask. Depthwise PReLU internally uses `k1`; sharing `k1` corrupted tail storage and caused the focused PReLU probe to crash before this separation.

## Standalone validation

### Build

```sh
cmake --build build-required --target dnnl benchdnn -j 16
```

Result: success. The final `dnnl` and `benchdnn` targets compiled and linked.

### Direct exact API A/B probe

A standalone C++ API probe reproduced the exact 1D, 3D, dilated 3D, and grouped 1D dimensions from the assigned OpenVINO filters. It used BF16 source/weights, f32 bias/destination, PReLU on the channel axis, followed by legacy `depthwise_scale_shift` carrying per-channel multiply/add data, and compared every result with a double-precision convolution plus the same post-op formula.

Pre-fix `fa46debe74`:

```text
FAIL smoke_Conv_1D_GEMM_BF16          bad=72/72
FAIL smoke_Conv_3D_GEMM_BF16          bad=6144/6144
FAIL Conv_3D_GEMM_BF16_dilated         bad=12/12
FAIL smoke_GroupConv_1D_Gemm_BF16      bad=48/48
```

Every execution reported `x64:gemm:jit`, matching the all-output symptom.

Fixed worktree:

```text
PASS smoke_Conv_1D_GEMM_BF16          impl=x64:gemm:jit bad=0/72
PASS smoke_Conv_3D_GEMM_BF16          impl=x64:gemm:jit bad=0/6144
PASS Conv_3D_GEMM_BF16_dilated         impl=x64:gemm:jit bad=0/12
PASS smoke_GroupConv_1D_Gemm_BF16      impl=x64:gemm:jit bad=0/48
```

The same four passed with `OMP_NUM_THREADS=1`, `4`, and `16`.

Representative verbose evidence:

```text
x64:gemm:jit ... attr-post-ops:prelu:2+depthwise_scale_shift ...
```

The A/B probe source and logs were kept outside the repository under `/tmp/gemm_bf16_exact_probe.cpp`, `/tmp/gemm-bf16-exact-baseline.log`, and `/tmp/gemm-bf16-exact-legacy.log`.

### Broader direct API coverage

Focused double-reference probes covering NCSP and NSPC produced:

- BF16/f32 grouped, 3x3, 1x1, and first-convolution shapes: 205/205 selected `x64:gemm:jit` runs passed in five focused 41-run groups;
- BF16 destination NCSP: 56/56 passed across grouped, 3x3, 1x1, and depthwise shapes;
- BF16 destination NSPC: 39/39 passed across grouped, 3x3, and 1x1 shapes;
- legacy quantize-dequantize, including ReLU ordering and grouped cases: focused probes passed;
- grouped BF16/f32 at 16 threads: 41/41 selected GEMM runs passed;
- FP32 GEMM legacy post-op smoke probes remained passing.

Chains covered depthwise scale/shift, depthwise PReLU, quantize-dequantize, eltwise-before/after-legacy, and binary-before/after-legacy ordering, including per-channel and channel-tail cases.

### benchdnn

Forced BF16/f32 GEMM modern post-op control:

```sh
ONEDNN_VERBOSE=1 build-required/tests/benchdnn/benchdnn --mode=C \
  --conv --reset --dt=bf16:bf16:f32 --stag=nchw --wtag=oihw --dtag=nchw \
  --dir=FWD_I --impl=x64:gemm:jit \
  --attr-post-ops='relu+mul:f32:per_oc+add:f32:per_oc' \
  mb2ic12oc6ih7oh7kh3sh1dh2ph1iw7ow7kw3sw1dw2pw1
```

Result:

```text
0:PASSED
| x64:gemm:jit : 1 (100%) |
tests:1 passed:1 ... failed:0
```

Legacy post-op types are a fork API extension and are exercised by the direct API probes because stock benchdnn attribute syntax does not represent them.

## OV test handoff

The exact OpenVINO gtest rebuild was not performed in this oneDNN-only task. The lead can rebuild the existing OV tests and run the assigned 1D, grouped 1D, and dilated 3D filters (and the additional non-dilated 3D smoke filter present in the sample) against this fix. The local primitive-level evidence is aligned with their `x64:gemm:jit` dispatch and f32 destination behavior.

## Scope and limits

This is a targeted `[FORK]` fix to the BF16 GEMM forward post-process JIT. It restores the legacy post-op operations while retaining modern post-op infrastructure and existing FP32 GEMM behavior. It intentionally does not modify OV integration, test expectations, tolerances, planar convolution, training paths, or unrelated oneDNN code.
