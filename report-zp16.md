# #16: legacy asymmetric int8 convolution functional port

Assignment: Timeline `tree-ce6a3c4c4e896cb2`, task `zp16`, run `20261217-072514-integrate`.
Worktree: `/mnt/disk1/yxu28/harness/restore-20261217/zp16`.
Branch: `harness/restore-20261217-zp16`; original migration HEAD `7afbeec2019f27c7dd86ed8ec6e78dc1c52ab704`.
Provenance: manually ported the functional intent of `77e79ceec7f7d19d7f82b7d33bcd3edf438c3f3d` (`[FORK][FEATURE] Asymmetric quntization for activations`), inspected with `git show`; no blind cherry-pick. The migration already retained the legacy API/count descriptors, but no convolution implementation consumed them.

## Implementation and scope

The optimized GEMM int8 convolution now consumes runtime legacy source zero points (`u8`), weight zero points (`f32`), and caller-provided output compensation (`s32`). The source compensation contract is **`-sum(W * Zs)`**, supplied once per output channel. The implementation does not silently replace it with a computed value. The separate weight correction is **`-Zw * sum(S - Zs)`**, providing the cross term for jointly asymmetric inputs. Fractional weight zero points remain floating point.

* [GEMM driver](<src/cpu/gemm_x8s8s32x_convolution.cpp>) packs the logical reduction channels and uses channel-specific zero points for borders, including fully padded rows/planes, asymmetric padding, stride, dilation, groups and IC/OC tails. Legacy 1x1 also packs when the upstream path normally skips im2col.
* Integral supplied source compensation is added in `gemm_s8u8s32`'s per-output-channel **s32 offset**, combined with the existing signed-input offset. It is not separately converted to f32, preserving cancellation near `2^24`. Half-scale fractional remainders and weight compensation are consumed by the existing post-processing kernel before scales, bias, sum, eltwise and binary operations.
* Signed input uses the upstream unsigned encoding and compensation. For legacy u8 source zero points above 127, padding is represented physically by signed zero; an integral `W * Zs` border residual restores the logical padded value without wrapping. The centered-source reduction uses int64, not an independently overflowing int32 sum.
* [AVX512 JIT post-processing](<src/cpu/x64/jit_gemm_x8s8s32x_convolution_utils.cpp>) consumes the correction, including masked tails and pointer advancement. AVX2 uses optimized integer GEMM plus the existing portable post-processing implementation; its validation now checks that implementation instead of unconditionally demanding an unavailable AVX512 post-processing kernel. Nonunit sum scales are supported by that existing arithmetic.
* [Descriptor validation](<src/cpu/gemm_x8s8s32x_convolution.hpp>) rejects incompatible counts and mixed legacy/upstream zero-point APIs. Execution checks required runtime buffers, types, logical sizes and contiguous one-dimensional layout. [Argument usage](<src/common/primitive_desc.hpp>) now matches the exact legacy argument, rather than bit-overlap falsely marking unrelated arguments as legacy inputs.

**Explicit limitation:** this is a functional optimized-GEMM port, not a restoration of the original direct AVX512/AVX2/AMX convolution JIT legacy-attribute paths. Those direct implementations still reject these legacy attributes; automatic creation selects `x64:gemm_s8u8s32:jit` or `x64:gemm_s8s8s32:jit`, not reference convolution. No OpenVINO edits, full OV gate, model-level accuracy/performance claim, policy change, or tolerance relaxation is included. No overlap with #17's depthwise JIT files/common structures.

## Correctness and dispatch evidence

Evidence directory: `/home/yxu28/projects/test/oneDNN-migration/agent/skills/onednn-harness/runs/20261217-072514-integrate/agents/zp16`.

[Independent public-API regression](<scripts/test_legacy_conv_zp.cpp>) creates convolution models and checks every output against `sum((S-Zs)*(W-Zw))`, followed by scales, bias, sum, ReLU and binary addition. It explicitly rejects nonfinite outputs; comparison is **exact**, with no tolerance. A deliberate `+11` in supplied compensation proves the buffer is honored, not recomputed. Coverage: source/weight separately and jointly; u8/s8 sources; f32/s32/s8/u8 destinations including rounding and saturation; common/per-channel zero points; 1D/2D/3D; groups 1/2; IC5/OC7; 1x1 and dilated/bordered kernels; signed source ZP127/128/255.

| Runtime / ISA | Independent numerical cases | Extra checks | Result |
|---|---:|---:|---|
| OMP native | 1728 | 13 invalid attrs/buffers + 2 precision cases | exact pass, optimized GEMM |
| OMP AVX512_CORE | 1728 | same 15 | exact pass, optimized GEMM |
| OMP AVX2 | 1728 | same 15 | exact pass, optimized GEMM |
| TBB native | 1728 | same 15 | exact pass, optimized GEMM |
| THREADPOOL native | 1728 | same 15 | exact pass, optimized GEMM |

OMP uses 4 workers; TBB is bounded by `tbb::global_control(4)` and CPU affinity `0-3`. THREADPOOL sets assumed maximum concurrency to 4; the standalone default stream has no external threadpool and executes sequentially. Full OV threadpool integration remains a separate gate.

Logs: `legacy-final-DEFAULT.log`, `legacy-final-AVX512_CORE.log`, `legacy-final-AVX2.log`, `legacy-final-tbb.log`, `legacy-final-threadpool.log`; each contains verbose implementation records, `SUMMARY 1728 cases passed exactly`, negative-check and precision-check summaries.

The **exact unmodified** `7afbeec201` TBB library at `/mnt/disk1/yxu28/harness/restore-20261217/amx57-build/src/libdnnl.so` rejects the first valid legacy model with `dnnl_unimplemented` (3), program exit 1. Same runtime and same source test, no baseline edits: `legacy-tbb-baseline-negative.log`.

[Upstream zero-point regression batch](<tests/benchdnn/inputs/conv/harness_legacy_zp_standard_regression>) forces GEMM, covers standard s32 source/destination zero points, positive/negative source ZP, three dimensions, scales and sum/ReLU. Exact baseline TBB native and candidate OMP native/AVX2, TBB native, THREADPOOL native all report **27 passed, 0 skipped, 0 failed**. Logs: `standard-baseline-native.log`, `standard-omp-native.log`, `standard-omp-avx2.log`, `standard-tbb-native.log`, `standard-threadpool-native.log`.

## Reproduction commands and statuses

```sh
# Final standalone configurations (all exit 0); GPU/graph disabled, no selective primitive policy.
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DONEDNN_CPU_RUNTIME=OMP -DONEDNN_GPU_RUNTIME=NONE \
  -DONEDNN_BUILD_GRAPH=OFF -DONEDNN_BUILD_TESTS=ON -DONEDNN_BUILD_EXAMPLES=OFF \
  -DONEDNN_ENABLE_PRIMITIVE=ALL \
  -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache
# Repeat with build-tbb/TBB and build-threadpool/THREADPOOL.
cmake --build build --target dnnl benchdnn -j16
# Same build targets for each other runtime; initial build used at most20, final incremental at most16.

g++ -std=c++11 -O2 -Iinclude -Ibuild/include scripts/test_legacy_conv_zp.cpp \
  -Lbuild/src -Wl,-rpath,$PWD/build/src -ldnnl -o build/test_legacy_conv_zp
taskset -c 0-3 env OMP_NUM_THREADS=4 ONEDNN_VERBOSE=1 build/test_legacy_conv_zp
# Repeat OMP with ONEDNN_MAX_CPU_ISA=AVX2 and AVX512_CORE; all exit0.
# TBB: build-tbb includes/library, additionally -ltbb. THREADPOOL: build-threadpool.

taskset -c 0-3 env OMP_NUM_THREADS=4 ONEDNN_VERBOSE=1 \
  build/tests/benchdnn/benchdnn --conv --mode=C --ctx-init=4 --ctx-exe=4 \
  --batch=tests/benchdnn/inputs/conv/harness_legacy_zp_standard_regression
# Repeat exact baseline and each candidate runtime/cap as above; all exit0.
git diff --check # exit0
```

Build/canonical cache evidence: `configure-all-canonical.log`, `build-attempt3.log`, `build-final-omp.log`, `configure-tbb.log`, `build-tbb-final.log`, `configure-threadpool.log`, `build-threadpool-final.log`, `CMakeCache-omp.txt`, `CMakeCache-tbb.txt`, `CMakeCache-threadpool.txt`.

Initial attempts1/2 failed (exit1) in unchanged `cpu_concat.cpp`/`cpu_reduction_list.cpp` because selective-primitive configuration exposed a preexisting macro issue and the DNNL alias did not override the cached canonical ONEDNN option. Canonical `ONEDNN_ENABLE_PRIMITIVE=ALL` fixed configuration, not source/policy. Initial test-only grouped scale-mask and benchdnn per-OC scale syntax mistakes were corrected, not tolerated. Early AVX2 failures identified and fixed real portable post-processing validation gaps. The installed default clang-format14 rejected a newer configuration key; clang-format18 succeeded. Final green logs listed above supersede these diagnostic attempts, which remain in the evidence directory.

No pushes or shared git-config/ledger/state changes. Provenance commit is created with per-command identity `yuxu42 <yu.xu@intel.com>`.
