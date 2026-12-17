# Experimental small-M weights-only matmul

This is an **opt-in implementation prototype, not a decode performance fix**.
Set `ONEDNN_EXPERIMENTAL_WOQ_DECODE=1` for per-weight BF16-rounded decompression,
`=2` for grouped-DPBF16 algebra, or `=3` for grouped-FP32-FMA algebra, before
creating a primitive descriptor for development/testing. Normal dispatch is
unchanged when the variable is absent or differs from `1`/`2`/`3`. This variable is experimental and not a stable API.

The `woq_decode:avx512_core_bf16` primitive retains compressed weights throughout
execution, decompresses only register-sized blocks, rounds weights to BF16, and
computes using AVX512 BF16 dot products. It does not allocate an expanded B
scratchpad or persist expanded weights. Per-worker temporary storage holds only
up to 64 FP32 output accumulators, independent of K and N. Two FP32 reduction
streams per row remove dot-product dependencies; results need not be bitwise
identical to the existing buffered implementation.

Selector2 is admitted only with `fpmath:any:true`. It accumulates the exact
BF16-representable integer q, then applies `(sum(A*q)-ZP*sum(A))*scale` once per
K group. Source sums are computed once per row/group and shared across all N
blocks; their FP32 scratch is only `M*K/group_k` elements (32 bytes for
M1/K1024/U4group128), independent of N. This is algebraically equivalent to
FP32 dequantization and does not reproduce per-weight BF16 rounding. The
existing matmul reference uses FP32 dequantization; fpmath ANY permits, but does
not require, reduced precision. Selectors2/3 reject stricter fpmath modes.

Selector3 uses FP32 FMA, expands BF16 activations with a bitshift, and converts
integer weights to FP32 in registers (U4 LUT/U8 conversion), avoiding BF16
weight-pair packing. It preserves existing U8 pair-packed blocked weights.
True N64 register tiles for M1 and N32 for M2 reuse each A broadcast across
several live N vectors inside K; M3/4 retain N16 register tiles paired in N32
worker chunks to bound register pressure. Worker chunks also avoid adjacent
BF16 destination halves sharing cachelines across workers.
It separately passed75 benchdnn cases,35 protected highprecision references,
24 protected tiny/odd-N references (N16/17/31/63/65/127), and8 nonfinite/extreme
protected-buffer references. Assembly confirms no accumulator spills to stack. Its first timing attempt was interrupted by contention before completing a
five-sample cell, so no accepted performance result exists yet.

All selectors now convert/store BF16 output in vectors with masked tails,
without calling the one-element `bfloat16_t::operator=(float)` JIT converter
inside the output loop. Empty bias/post-op configurations bypass the scalar
output loop entirely; bias/eltwise retain scalar FP32 processing followed by
vector conversion. This increment passed51 benchdnn cases,35 ordinary and8
exceptional protected-buffer references; the new binary has not yet been timed.

## Admission and fallback

- AVX512 BF16 support, and a compiler with the corresponding intrinsics (tested
  with GCC 11 on Sapphire Rapids; no Windows or other-ISA performance claims).
- BF16 source/destination, integer-to-BF16 conversion permitted by fpmath attrs.
- Static M=1..4, K>=128 divisible by 4, N>=16.
- Rank 2 or rank 3 with batch=1; canonical plain source/destination.
- Canonical compressed `BA16a64b4a` / `aCB16b64c4b` U4 weights; selectors1/2
  also use this packing for U8. Selector3 preserves existing U8
  `BA16a64b2a` / `aCB16b64c2b` packing. Any weights are assigned the respective
  layout. Exact descriptor equality rejects submemory, offsets,
  custom strides, padding of plain tensors, and additional metadata.
- U4 weights with K-group128 FP32 scales, per-N (group N=1); K must be divisible
  by128. U8 weights with per-N FP32 scales, or matching K-group128 scales.
- Optional S32 zero-points with the same mask/groups as scales, applied before
  scaling. Other zero-point modes/types fall through.
- Optional per-N FP32/BF16 bias and supported eltwise-only post-ops. Binary/sum,
  source/destination quantization, reductions, dynamic shapes, other data types,
  and unsupported descriptors fall through to existing matmul implementations.
- M>=5 and prefill remain on existing dispatch, including AMX where supported.

## Focused correctness tests

```sh
ONEDNN_EXPERIMENTAL_WOQ_DECODE=1 ONEDNN_VERBOSE=1 \
  build-decode/tests/benchdnn/benchdnn --matmul --mode=C \
  --batch=tests/benchdnn/inputs/matmul/harness_woq_decode
ONEDNN_EXPERIMENTAL_WOQ_DECODE=1 ONEDNN_VERBOSE=1 \
  build-decode/tests/benchdnn/benchdnn --matmul --mode=C \
  --batch=tests/benchdnn/inputs/matmul/harness_woq_decode_fallback
```

For selector2, run `harness_woq_decode_grouped` with
`ONEDNN_EXPERIMENTAL_WOQ_DECODE=2`; for selector3, run
`harness_woq_decode_fma` with `ONEDNN_EXPERIMENTAL_WOQ_DECODE=3`. The BF16-math-only cases in the original
batch deliberately fall through when selector2 is requested.

## Status and next work

Correctness is verified with benchdnn, independent double-accumulation references,
N-tail and K-tail cases, and a protected compressed-weight allocation. In the
controlled one-thread M=1 U4 1024x3584 microbenchmark, the prototype is **slower**:
599.28us versus468.04us existing matmul (median of five alternating invocations,
100 cold-weight executions per invocation). Hence it is not enabled by default.
Selector2 separately passed 47 benchdnn cases and 35 independent protected-buffer
highprecision references. Five-round M1/1024x3584 microperformance is also
negative: fused/existing1t U4=1.039,1t U8=1.706,48t U4=1.083,48t U8=1.416.
U8 prototypes use4a packing while existing AMX uses2a; do not call that an
identical-layout comparison. Neither selector meets the performance gate.

Grouped reassociation additionally checks activations during source-sum
computation and scales/ZP during existing vector loads. Nonfinite values or
absolute magnitudes above1e6 use direct rounded register decompression, not
expanded B. This conservative bound prevents unscaled intermediate overflow
and preserves exceptional-value behavior. The guard separately passed47
benchdnn cases,32 ordinary references and8 nonfinite/extreme protected-buffer
references; the post-guard binary has not been timed. No model
accuracy/TPOT gate is changed, and no end-to-end improvement is claimed.

Next: improve register-block scheduling/decompression throughput (consider the
existing old-fork register-decompression JIT body, within Matmul only), then
validate all representative shapes at1/16/48 threads and M1/2/4, bias/post-ops,
large-M dispatch/performance, and model-level accuracy/TPOT before selecting a
production default. Moving scale/ZP algebra after grouped accumulation requires
fresh independent numerical validation, because it changes weight rounding.
