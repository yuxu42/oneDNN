# OpenVINO LLM matmul: functional and performance requests

Date: 2026-12-17. This is an evidence/request document, **not an implementation or a claim of upstream acceptance**.

## Scope and provenance

OpenVINO CPU is migrating FullyConnected from oneDNN inner_product to matmul. This document consolidates the functional support gaps, model-level performance findings, and the human-maintained comparison table. Related integration: [OpenVINO fork PR #6](https://github.com/yuxu42/openvino/pull/6).

- Audited upstream oneDNN base: `6799a3798be95402db067060fa495744f4aadac8`.
- Audited fork code: `7afbeec201`; `6de141e80d` subsequently removes work reports only.
- G1 baseline: OpenVINO `ebcb37aa` / oneDNN `4389bf0b`.
- Historical model measurements: candidate OpenVINO `c8868b1e`; CPU plugin SHA256 `5be0784c97dedf478feed4b7040aa7da7bc0c616c078a016e75eb16601517834`; baseline plugin `135d7b944adfeca0f36d3f48703f09ce18b6b18da6cda19601a903a171410efe`.
- Host: Xeon Platinum 8468 / Sapphire Rapids, AMX BF16/INT8. **No AMX-FP16 or AVX10.2 validation.** AVX2 full OV functional coverage was not established because both baseline and candidate crash under the cap; no lower-ISA model-performance claims.
- All measurements are local. This is not a completed broad OnePunch gate.

## 1. Highest priority: compressed decode performance

### `woq-decode-copyb-perf` — small-M fused weight decompression (P0)

Request: provide an efficient M=1–4 matmul path for bf16 activations with u4/u8 compressed weights, asymmetric zero points and f32 per-N/K-group scales, preserving compressed blocked weights, bias and post-ops, **without per-execution expansion to a bf16 B buffer**. Consider an in-register/fused-decompression non-AMX path for small M when it wins; retain AMX for prefill/large M. Generalize to other formats only with correctness tests.

Confirmed Qwen3.5-0.8b, default PA backend, 379 input tokens and 128 generated tokens:

| Variant / series | Baseline TPOT ms | Matmul TPOT ms | Regression |
|---|---:|---:|---:|
| 4BIT_DEFAULT | 10.166554 | 12.490860 | **22.86%** |
| 4BIT_DEFAULT, confirmation | 10.140058 | 12.580936 | **24.07%** |
| INT8_ASYM | 11.028376 | 12.250476 | **11.08%** |
| INT8_ASYM, confirmation | 11.086666 | 12.299362 | **10.94%** |

Method: mean of all measured iterations 1–5, excluding warmup 0 and CSV aggregate rows, then median of five independent alternating baseline/candidate invocations. CPU cores 0–47 / NUMA node 0, serialized benchmarks; pre-run idle >=98.7% (confirmation >=99.9%). Baseline A/A differences <=0.7%. Pre-run idle is not continuous load monitoring, but confirmation supports the finding.

Mechanism strongly supported by source, dispatch and standalone microbenchmarks:

- Compressed weights are already packed (`aCB16b64c4b` / corresponding u8 layouts); missing compile-time packing is **not** the explanation.
- `brgemm_matmul_conf_utils_t::use_buffer_b()` returns true for bf16/f16/f32 activations with integer weights. Decode uses `jit_brgemm_matmul_copy_b_cvt_bf16_t` before AMX computation each call.
- Old IP chooses immediate in-register decompression for M<=4 without source dynamic quantization, and deliberately rejects AMX for that algorithm; prepack is used at larger M.
- The fork's restricted f32/f4/e8m0 small-M fused path is an implementation precedent, not coverage of this request.
- Representative u4 M=1 shapes at 48 threads show matmul about 1.15–1.67x old IP. Standalone timings are noisier than the accepted model gate and do not establish exact full-model attribution.

**No verified mitigation or fix:** globally disabling AMX is not recommended. Full-model no-AMX runs drifted badly and are inconclusive; non-AMX integer-weight matmul still buffers B. Source-int8 experiments omit activation-quantization cost/accuracy and do not prove a model-level benefit. Persistent full bf16 weights would cost roughly 4x u4 / 2x u8 storage and remain untested.

Acceptance: correctness versus high-precision reference for u4 K-group 128 and u8 per-N, s32/asymmetric zp, tails, bias/post-ops; M=1/2/4 and prefill M>=128; KxN 1024x3584, 3584x1024, 1024x6144 and u8 lm_head 1024x248320. Measure 1/16/48 threads, preserve large-M performance, and confirm model TPOT with >=5 quiet alternating runs. Do not require non-AMX unconditionally: select using a validated cost model.

### Additional performance requests

| ID | Priority | Current limitation | Requested behavior / evidence limits |
|---|---|---|---|
| `u3u2-unpack-perf` | P1 | u2/u3 and some xf16/f4 paths unpack the entire weights tensor to an 8-bit surrogate every execution. | Native compressed decode/copy-B support and efficient small-M fused path. Exploratory loaded-host microbench reported ~6–9x versus u4; ratios are not a controlled model gate. |
| `dq-src-quant` | P1 | IP-style source dynamic quantization attribute is rejected by matmul and not consumed by CPU kernels. | Fused f32/bf16→s8/u8 group quantization or a public efficient quantize operation returning grouped scales. OV could quantize externally, but this integration is not implemented. |
| `int8src-u3u2` | P1/P2 | s8/u8 activations with u2/u3 weights fall back to reference. | Optimized INT8/VNNI/AMX path with grouped scales/zp. This is distinct from accepting floating activations with compressed weights. |
| `grouped-matmul-cpu` | P1, MoE | Experimental grouped-memory CPU matmul is reference-only; grouped u2 cases unimplemented; build feature disabled by default. | JIT grouped matmul with variable M per expert, compressed weights and documented API availability. OV's per-expert loop currently works; this is not the same as OV GatherMatmul's row-sizing fix. |

## 2. G1 functional exceptions and requested support

The historical native full G1 comparison has **532 recorded candidate-only failures**. They are not 532 independent oneDNN defects. [Per-test evidence](matmul_llm_g1_exceptions.tsv) preserves every test, family, gap ID and reproducer. All entries passed on the matched baseline in the targeted comparison.

| ID | Test count | Request / current status |
|---|---:|---|
| `u3u2-n-align` | 314 | u3 requires N%8==0; u2 N%4==0 (special cases exist). Support arbitrary N including 2/4/90/123 through correct internal padding/tail handling. |
| `nf4` | 110 | NF4 matmul decompression unsupported. **Policy decision**, not an unconditional implementation demand: human roadmap proposes removing CPU NF4. Confirm removal and align OV tests, or explicitly support LUT decompression. NF4 is not NVFP4. |
| `group-lt16` | 86 | Scale/zp K groups must be multiples of 16 or cover full K. Support groups dividing K, including 2/4/8/100, or provide a clearly documented limitation/fallback contract. |
| `subbyte-odd-kn` | 12 | Grouped u4/i4 K=77,N=123 descriptors fail, or results differ with another layout. **Joint investigation needed:** oneDNN versus OV bit-level repacking cause is unresolved. |
| `impl-name` | 10 | Numerics correct; forced old-IP implementation expectations differ from matmul choices. **Not a functional gap.** Review small-shape heuristics only with performance evidence; otherwise OV should adapt expectations. |

Representative benchdnn reproductions (use the audited fork, CPU engine):

```bash
# u3 N-tail
ONEDNN_VERBOSE=all benchdnn --matmul --mode=C \
  --dt=bf16:u3:bf16 --attr-scales=wei:3:f32:128x1 \
  --attr-zero-points=wei:3:u8:128x1 --attr-fpmath=bf16:true \
  16x256:256x2

# Scale groups smaller than 16
ONEDNN_VERBOSE=all benchdnn --matmul --mode=C \
  --dt=bf16:u4:bf16 --attr-scales=wei:3:f32:4x1 \
  --attr-zero-points=wei:3:u8:4x1 --attr-fpmath=bf16:true \
  16x16:16x32

# Grouped source INT8 with u3 weights: reference fallback
ONEDNN_VERBOSE=all benchdnn --matmul --mode=C \
  --dt=s8:u3:bf16 --attr-scales=src:3:f32:1x64+wei:3:f32:128x1 \
  --attr-zero-points=wei:3:u8:128x1 16x512:512x256
```

Source diagnostics at audited revision: small-group API checks in `src/common/matmul.cpp` around 593/775; u3/u2 layout restrictions in `brgemm_matmul_utils.cpp` around 737/2770; datatype fallback in `brgemm_matmul.cpp` around 413. Line numbers are revision-specific.

## 3. Numerical/API questions and additional gaps

| ID | Status | Request |
|---|---|---|
| `fpmath-any-bf16-precision` | Needs OV/oneDNN mapping investigation | OV f32 hint still sends `fpmath any` for WOQ and permits bf16 compute. Clarify strict/fpmath/apply-to-int semantics and provide an efficient strict-f32 decompression path where required. **Do not claim that `any` promises f32 or that this alone proves a oneDNN defect.** |
| `thread-dependent-results` | Observed, mechanism not isolated | Candidate outputs differ between 24 and 48 threads while baseline outputs were identical. Check deterministic/reduction-order controls or document behavior; fixed-thread repeats are deterministic. Not evidence of a measured accuracy regression. |
| `fp8-zp` | Reference fallback in explored config | FP8 weight scales per-K/per-N work on bf16/AMX, but weight zero-points fall to reference. Clarify intended contract or add the optimized combination. |
| `zp-u2-numerics` | Unverified kernel-vs-benchdnn-reference cause | bf16:u2 with u2-type zero points created an AMX primitive but mismatched 3958/4096 elements; u8 zp passed. Reproduce with an independent reference before filing as a confirmed kernel bug. OV uses s32 zp and did not hit this. |
| `zp4-odd-n`, `zp4-scalar` | API restrictions | Odd-N/scalar sub-byte zero points rejected; consider padding/unpacking support. Current OV usually converts zp to s32. |
| `runtime-m-woq` | Reference fallback | Optimize runtime-M WOQ if required; current OV usually recompiles for concrete M. |
| `wei-scale-dt-f32src` | Optimized-path restriction | f32 activations with non-f32 weight scales fall to reference; xf16+f4 optimized paths require e8m0 scales. Clarify supported scale dtypes and conversion policy. |
| `scale-zp-group-mismatch`, `scale-group-n` | Reference/rejection | Different K groups for scales/zp or N-grouped scales lack the desired optimized path. |

No new oneDNN accuracy failure is inferred from baseline-reference WWB scores: with original HF/PyTorch fp32 as ground truth (26 prompts), baseline/candidate means are 0.8863/0.8976 at 24 threads and 0.8863/0.8990 at 48 threads. Small INT8 negative deltas are within sampling uncertainty. The user accepted G3a accuracy; **G4a remains failed** for compressed TPOT.

## 4. Human table: existing ticket cross-reference

These are references to existing team tickets, **not newly created or updated tickets**. Do not close them without reproducing the owner's exact workload.

| Existing ticket | Cross-check |
|---|---|
| MFDNN-15848 / MFDNN-15850 | u2/u3 floating-source functionality partially present; fast path and N-tail gaps remain. |
| MFDNN-15849 / MFDNN-15851 | INT8-source u2/u3 path remains reference/unimplemented. |
| MFDNN-15703 | FP8 grouped scales work for bf16/AMX; zp and other activation/ISA combinations are separate questions. SPR does not validate AVX10.2/AMX-FP16. |
| MFDNN-15642 | s8:u4 prefill performance is shape-dependent in exploratory microbenchmarks. Representative mid-M cases may be slower; no universal ratio or clean model mitigation established. |
| MFDNN-15643 | U8 per-channel asymmetric reference fallback not reproduced with tested `any` layouts; need exact ticket shape/layout before declaring fixed. |
| MFDNN-15736 | Compare exact M=1 quantized-source configuration to old IP. The confirmed model regression documented here is the bf16-source compressed path; these are not identical workloads. |
| MFDNN-15737 | Matmul already selects blocked INT4 formats. Exact old-IP layout compatibility/weight reuse requirement may still differ. |

## 5. Not part of this request

- The six omitted convolution/depthwise/deconvolution/hybrid-cache fork patch ports were stopped by user decision. They remain separate legacy integration gaps.
- OV fixed `[tokens,1,K]` FC prefill by folding rows into M; FP16 TTFT regression was resolved. That is an OV fix, not a new oneDNN feature.
- OV restored GatherMatmul per-expert row-sized GEMM scheduling; it uses existing matmul primitives, not native grouped-memory matmul.
- Documentation/source hygiene commits do not retest or certify historical model performance.

Acceptance for any implementation: independent correctness with tails/scales/zp/post-ops, no full-weight expansion hidden in decode, same resource/precision settings in baseline and new, and controlled end-to-end accuracy/TPOT runs. Keep confirmed regressions, unsupported configurations, unresolved ownership, and proposed optimizations separate.
