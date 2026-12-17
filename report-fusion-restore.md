# AVX2 1x1 + depthwise convolution fusion restoration

Timeline: `tree-ce6a3c4c4e896cb2`, task `fusion`. Base: `7afbeec201`. Branch: `harness/restore-20261217-fusion`.

## Disposition and implementation

Functionally combine old fork commits `bd67409e9b6ccaf71587913108a1619970777843` (#22) and `46997a9a5ed4644aae81018ed4e7c81d9c2c28d6` (#82) on the maintained migration implementation; do not restore obsolete duplicate kernel filenames.

- Preserve the current runtime-memory `append_dw_conv` API and add an explicit legacy/modern payload discriminator. Equality, both hash paths, serialization, and verbose output now interpret the correct payload. Modern `append_dw` and its getter remain usable.
- Translate the legacy final destination into a separate 1x1 intermediate descriptor, then use the maintained AVX2 1x1 and DW ring-row driver. Preserve the old 3x3 centered/pad-1 semantics; generalize rectangular geometry with centered left/top padding and final destination-derived right/bottom padding.
- Bypass cache-size and output-channel-multiple fusion rejection only for explicit legacy geometry. Retain the higher-ISA and driver load-group gates. Legacy fusion remains blocked f32 data, matching the old implementation.
- Keep pre-DW post-ops in the 1x1 stage and post-DW post-ops in the DW stage. The maintained 1x1 kernel already truncates its post-op list at DW; the DW row kernel now owns its own legacy depthwise/quantization pointer stack. This carries #82's PReLU pointer-boundary fix without recreating the old kernel.
- Handle padded DW bias and exact runtime load work for native PReLU channel tails. Supply channel offsets to the maintained unfused DW driver, needed by its newly supported legacy post-ops.
- Preserve the inherited **padded raw legacy depthwise RHS contract**: the execution descriptor must cover `(largest used field offset + round_up(C, 8))` f32 elements. Runtime checks reject undersized legacy RHS descriptors before entering either fused JIT stage. Native PReLU uses exact-C RHS and remains tail-masked. No unpadded legacy tail-safety claim is made.

Key sources: [1x1 descriptor/driver](<src/cpu/x64/jit_avx2_1x1_convolution.hpp>), [DW descriptor and buffer validation](<src/cpu/dw_convolution_utils.hpp>), [maintained row kernel](<src/cpu/x64/jit_uni_dw_conv_kernel_f32.cpp>), [regression](<tests/gtests/test_convolution_dw_fusion.cpp>).

## Verified results

| Check | Result |
|---|---|
| Standalone Release/TBB library and regression build, at most `-j16` | exit 0 |
| Intel SDE 10.17 Haswell, no oneDNN ISA cap | exit 0; no `SDE-ERROR` |
| Fused vs two independently executed unfused convolutions | 130/130 cases passed; all outputs finite; maximum absolute difference **0** |
| Exact optimized fused implementation assertion | `jit_1x1:avx2` in every case; verbose contains `src_fused` and DW attributes, not reference fallback |
| Native PReLU ordering/tails | 64 cases: none, pre-DW, post-DW, both; C = 3, 7, 8, 9, 15, 17, 31, 33 |
| Legacy `depthwise_prelu` ordering/tails | Same 64-case matrix, padded legacy RHS |
| Geometry | 3x3 stride 1 centered/pad 1; rectangular 2x3 with strides 2x1; minibatch 2, input-channel tail 7, spatial tails |
| Modern API compatibility | Two large `append_dw` cases, pre+post native PReLU, with and without DW bias |
| Unsafe legacy exact-C RHS | Two pre/post-DW negative tests rejected with `invalid_arguments` before JIT |
| Attribute identity/getter regression | 1/1 gtest passed: equal copies, legacy vs modern separation, all seven legacy fields distinguished, modern getter works, legacy getter rejected |
| CTest fusion + attribute + primitive-cache regression | 3/3 passed, exit 0 |
| Exact archived migration baseline `7afbeec201` | Built successfully; under identical Haswell emulation all 64 legacy/native-PReLU fusion cases rejected with `unimplemented`; negative control exit 0 |

The lead's independently inspected SDE probe reports AVX2=1, AVX512F/BW/VL=0, XCR0=7 and successful AVX2 execution. Its negative AVX512-instruction probe fails with `SDE-ERROR` on HASWELL. The installed QEMU was not used for validation. Capped SPR is only supplementary evidence.

## Reproduction

From the assigned worktree:

```bash
cmake -S . -B build-fusion -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DONEDNN_CPU_RUNTIME=TBB -DONEDNN_GPU_RUNTIME=NONE \
  -DONEDNN_BUILD_GRAPH=OFF -DONEDNN_BUILD_TESTS=ON \
  -DONEDNN_BUILD_EXAMPLES=OFF \
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_C_COMPILER_LAUNCHER=ccache
cmake --build build-fusion --target dnnl test_convolution_dw_fusion \
  test_iface_attr test_iface_primitive_cache -j16

env -u ONEDNN_MAX_CPU_ISA -u DNNL_MAX_CPU_ISA ONEDNN_VERBOSE=1 \
  /mnt/disk1/yxu28/harness/restore-20261217/sde-external-10.17.0-2026-12-02-lin/sde64 \
  -pin-memory-range 0x500000000000:0x510000000000 -hsw -- \
  build-fusion/tests/gtests/test_convolution_dw_fusion

ONEDNN_MAX_CPU_ISA=AVX2 ctest --test-dir build-fusion \
  -R '^(test_convolution_dw_fusion|test_iface_attr|test_iface_primitive_cache)$' \
  --output-on-failure -j1
```

For the negative control, archive `7afbeec201` into a private source directory, configure/build its TBB library with the same settings and tests disabled, compile the regression with `-DFUSION_STANDALONE -DFUSION_BASELINE_NEGATIVE` against that baseline library, and execute it with the identical SDE command. The temporary archived source was removed after validation; baseline build artifacts remain private to this worktree.

## Evidence and limitations

Evidence directory: `/home/yxu28/projects/test/oneDNN-migration/agent/skills/onednn-harness/runs/20261217-072514-integrate/agents/fusion`.

- [Final Haswell log](</home/yxu28/projects/test/oneDNN-migration/agent/skills/onednn-harness/runs/20261217-072514-integrate/agents/fusion/sde-padded-contract.log>)
- [Numerical/selection summary](</home/yxu28/projects/test/oneDNN-migration/agent/skills/onednn-harness/runs/20261217-072514-integrate/agents/fusion/verified-summary.json>)
- [Final CTest](</home/yxu28/projects/test/oneDNN-migration/agent/skills/onednn-harness/runs/20261217-072514-integrate/agents/fusion/ctest-padded-contract.log>)
- [Baseline negative control](</home/yxu28/projects/test/oneDNN-migration/agent/skills/onednn-harness/runs/20261217-072514-integrate/agents/fusion/baseline-negative.log>)
- [Final build](</home/yxu28/projects/test/oneDNN-migration/agent/skills/onednn-harness/runs/20261217-072514-integrate/agents/fusion/build-padded-contract.log>)

Initial SDE execution passed all then-current cases but hit a Pin teardown mmap conflict and exited 127. The final command isolates Pin's address range and exits cleanly; failed attempts are retained, not counted as passing evidence. The system clang-format 14 did not accept the current repository configuration; final scoped formatting used clang-format 18.

This task supplies oneDNN-level fusion correctness and dispatch evidence. It does not supply OV integration gates, hardware performance measurements, an exhaustive post-op/kernel-size sweep, or a standalone THREADPOOL run; combined-tree integration and those broader gates remain with the lead. No OV, tolerance, policy, shared ledger, other worktree, or push changes were made.
