# Tiny-weight CPU matmul K-group 4 reference fallback

This is a bounded functional increment for RFC #2 (`group-lt16`), not a native/JIT decompression optimization or a performance claim. It does not restore inner product.

## Admission contract

The common matmul API keeps its existing grouped-quantization checks, except that CPU weight K-group 4 is admitted for this reference-supported configuration:

- rank 2, or rank 3 with unit source, weights and destination batch;
- fixed compressed weights K=16 and N=2 or 32; any positive **static** M;
- source f32/bf16/f16; weights u8/s8/u4/s4; destination source datatype or f32;
- `apply_to_int=true` and a compatible fpmath mode permitting integer-to-source conversion (for example strict for f32, bf16 for bf16, f16 for f16);
- non-default static_sazp weight scales, f32 or f16, both K/N mask bits, groups `4x1`; the full rank-3 mask is also allowed because the batch is one;
- default weight zero points, or matching static_sazp `4x1` K/N zero points of s32 or u8;
- default source/destination scales and zero points;
- any or zero-offset, dense, unblocked source/weight/destination layouts; no runtime dimensions/strides;
- otherwise the existing reference implementation's bias, post-op and attribute restrictions still apply.

Static M is deliberately not limited to decode-sized rows: OpenVINO shape-agnostic descriptors may use larger dummy M even when actual tokens are few. The **weight** dimensions bound this increment. Runtime M is not implemented by this exception.

All x64 brgemm ISA variants explicitly decline this configuration before native copy-B selection. Existing floating-weight GEMM variants cannot select these integer weights. The implementation is `ref:any`, and this fallback must not be presented as optimized LLM execution.

## Computation and storage

The existing reference kernel reads the compressed weight at each logical `(k,n)` using its memory descriptor. It loads the zero point and scale at `(k / 4, n)` and computes `(weight - zero_point) * scale` before multiplying by the activation. It does not allocate or expand the full weights into a floating-point B tensor. Bias and post-ops use the existing reference machinery.

This scalar/reference path can be slow, particularly at large M. No speed or end-to-end model improvement is established.

## Deliberately unchanged limitations

There is no blanket removal of the multiple-of-16 API guard. Other K groups (including 2, 8 and 100), larger weight matrices, non-unit batch, u2/u3, integer source, source dynamic quantization, grouped engine, scale/ZP group mismatches, N grouping, other quant-entry types, blocked/padded/non-dense/offset layouts and runtime dimensions are outside this exception. They retain the existing API/implementation admission behavior. Existing group16 and full-K groups are unaffected.

## Reproduction

```sh
cmake -S . -B build-smallgroups -DCMAKE_BUILD_TYPE=Release \
  -DDNNL_CPU_RUNTIME=THREADPOOL -DDNNL_BUILD_TESTS=ON \
  -DDNNL_BUILD_EXAMPLES=OFF -DDNNL_BUILD_GRAPH=OFF
numactl -C 48-95 -m 1 cmake --build build-smallgroups \
  --target benchdnn test_matmul_group4 -j24
numactl -C 48-95 -m 1 build-smallgroups/tests/gtests/test_matmul_group4
numactl -C 48-95 -m 1 build-smallgroups/tests/benchdnn/benchdnn \
  --matmul --mode=C --batch=tests/benchdnn/inputs/matmul/harness_matmul_group4_reference
```

The permanent gtest independently constructs raw compressed weights and quantization entries, accumulates in double precision, exercises bias/ReLU and repeated execution, and on Linux places every runtime allocation immediately before a protected page. It also checks negative descriptor boundaries and existing group16/full-K positive controls. Static quantization descriptors are constructed explicitly: the reference primitive does not expose them through the static `exec_arg_md` query.
