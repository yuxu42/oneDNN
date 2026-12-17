/*******************************************************************************
* Copyright 2026 Intel Corporation
*
* Licensed under the Apache License, Version 2.0 (the "License");
* you may not use this file except in compliance with the License.
* You may obtain a copy of the License at
*
*     http://www.apache.org/licenses/LICENSE-2.0
*
* Unless required by applicable law or agreed to in writing, software
* distributed under the License is distributed on an "AS IS" BASIS,
* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
* See the License for the specific language governing permissions and
* limitations under the License.
*******************************************************************************/
#include "cpu/x64/matmul/woq_decode_matmul.hpp"
#include "common/bfloat16.hpp"
#include "common/dnnl_thread.hpp"
#include "cpu/cpu_primitive.hpp"
#include "cpu/ref_io_helper.hpp"
#include "cpu/x64/cpu_isa_traits.hpp"
// Older compilers and MSVC retain the existing JIT matmul implementations.
#if defined(__GNUC__) && !defined(__INTEL_COMPILER) \
        && ((__GNUC__ >= 10) \
                || (defined(__clang_major__) && __clang_major__ >= 12))
#define DNNL_WOQ_DECODE_INTRINSICS 1
#include <immintrin.h>
#else
#define DNNL_WOQ_DECODE_INTRINSICS 0
#endif
namespace dnnl {
namespace impl {
namespace cpu {
namespace x64 {
namespace matmul {
DEFINE_PD_CREATE(woq_decode_matmul_t::pd_t)
status_t woq_decode_matmul_t::pd_t::init(const engine_t *engine) {
#if !DNNL_WOQ_DECODE_INTRINSICS
    return status::unimplemented;
#else
    using namespace data_type;
    using namespace format_tag;
    using smask = primitive_attr_t::skip_mask_t;
    // This prototype removes expanded B storage, but has not met the decode
    // performance gate. Keep normal dispatch unchanged until a cost model and
    // the complete small-M performance matrix have been validated.
    const int selector = getenv_int("ONEDNN_EXPERIMENTAL_WOQ_DECODE", 0);
    if (!utils::one_of(selector, 1, 2, 3)) return status::unimplemented;
    grouped_math = utils::one_of(selector, 2, 3);
    fma_math = selector == 3;
    // Groupwise algebra does not reproduce per-weight BF16 rounding. Initially
    // admit only the explicitly permissive fpmath-any contract.
    if (grouped_math && attr()->fpmath_.mode_ != fpmath_mode::any)
        return status::unimplemented;
    if (!mayiuse(avx512_core_bf16) || !is_dense_format_kind() || with_reduce()
            || src_md()->ndims != ndims() || weights_md()->ndims != ndims()
            || src_md()->offset0 || weights_md()->offset0 || dst_md()->offset0
            || !utils::one_of(ndims(), 2, 3)
            || memory_desc_wrapper(src_md()).has_runtime_dims_or_strides()
            || memory_desc_wrapper(weights_md()).has_runtime_dims_or_strides()
            || memory_desc_wrapper(dst_md()).has_runtime_dims_or_strides()
            || src_md()->data_type != bf16 || dst_md()->data_type != bf16
            || !utils::one_of(weights_md()->data_type, u4, u8)
            || !attr()->mayiconvert(weights_md()->data_type, bf16))
        return status::unimplemented;
    const int d = ndims();
    M = src_md()->dims[d - 2];
    K = src_md()->dims[d - 1];
    N = dst_md()->dims[d - 1];
    if (M < 1 || M > 4 || N < 16 || K < 128 || K % 4
            || (d == 3
                    && (src_md()->dims[0] != 1 || weights_md()->dims[0] != 1
                            || dst_md()->dims[0] != 1)))
        return status::unimplemented;
    if (!attr()->has_default_values(smask::scales_data_type
                        | smask::scales_groups | smask::zero_points_data_type
                        | smask::zero_points_groups | smask::fpmath_mode
                        | smask::post_ops,
                bf16)
            || !attr()->scales_.has_default_values(
                    std::vector<int> {DNNL_ARG_WEIGHTS})
            || !attr()->zero_points_.has_default_values(
                    std::vector<int> {DNNL_ARG_WEIGHTS}))
        return status::unimplemented;
    const auto &s = attr()->scales_.get(DNNL_ARG_WEIGHTS);
    const auto &z = attr()->zero_points_.get(DNNL_ARG_WEIGHTS);
    const int nmask = 1 << (d - 1), knmask = nmask | (1 << (d - 2));
    const bool grouped = s.get_mask() == knmask;
    group_k = grouped ? s.get_group(-2) : K;
    if (!utils::one_of(s.get_mask(), nmask, knmask) || s.get_data_type() != f32
            || s.get_quantization_mode() != quantization_mode::static_sazp
            || s.get_group(-1) != 1 || (grouped && group_k != 128)
            || K % group_k || (weights_md()->data_type == u4 && !grouped))
        return status::unimplemented;
    if (!z.has_default_values()
            && (z.get_data_type() != s32 || z.get_mask() != s.get_mask()
                    || z.get_quantization_mode()
                            != quantization_mode::static_sazp
                    || z.get_group(-1) != 1
                    || (grouped && z.get_group(-2) != group_k)))
        return status::unimplemented;
    for (int i = 0; i < attr()->post_ops_.len(); ++i)
        if (!attr()->post_ops_.entry_[i].is_eltwise())
            return status::unimplemented;
    if (!ref_post_ops_t::post_ops_ok(attr()->post_ops_))
        return status::unimplemented;
    if (with_bias()
            && (weights_md(1)->ndims != d || weights_md(1)->offset0
                    || weights_md(1)->dims[d - 1] != N
                    || !utils::one_of(weights_md(1)->data_type, f32, bf16)
                    || weights_md(1)->dims[d - 2] != 1
                    || (d == 3 && weights_md(1)->dims[0] != 1)))
        return status::unimplemented;
    const auto plain = d == 2 ? ab : abc;
    const bool pair_packed = fma_math && weights_md()->data_type == u8;
    const auto blocked = d == 2 ? (pair_packed ? BA16a64b2a : BA16a64b4a)
                                : (pair_packed ? aCB16b64c2b : aCB16b64c4b);
    if (src_md()->format_kind == format_kind::any)
        CHECK(memory_desc_init_by_tag(src_md_, plain));
    if (dst_md()->format_kind == format_kind::any)
        CHECK(memory_desc_init_by_tag(dst_md_, plain));
    if (weights_md()->format_kind == format_kind::any)
        CHECK(memory_desc_init_by_tag(weights_md_, blocked));
    if (!memory_desc_matches_tag(*src_md(), plain)
            || !memory_desc_matches_tag(*dst_md(), plain)
            || !memory_desc_matches_tag(*weights_md(), blocked))
        return status::unimplemented;
    if (with_bias()) {
        if (weights_md(1)->format_kind == format_kind::any)
            CHECK(memory_desc_init_by_tag(bias_md_, plain));
        if (!memory_desc_matches_tag(*weights_md(1), plain))
            return status::unimplemented;
    }
    // Execution uses flat A/C and canonical blocked B offsets. Do not admit
    // padded plain tensors, submemory, custom strides, or B metadata/layouts
    // that merely match the inner block pattern.
    for (const auto *md : {src_md(), dst_md(), weights_md(), weights_md(1)}) {
        if (!md->ndims) continue;
        memory_desc_t canonical = *md;
        CHECK(memory_desc_init_by_tag(
                canonical, md == weights_md() ? blocked : plain));
        if (memory_desc_wrapper(md) != canonical) return status::unimplemented;
    }
    if (grouped_math) {
        auto scratchpad = scratchpad_registry().registrar();
        scratchpad.book<float>(
                memory_tracking::names::key_src_grouped_sum, M * (K / group_k));
    }
    return status::success;
#endif
}
#if DNNL_WOQ_DECODE_INTRINSICS
// Four K values for sixteen N lanes are contiguous in the compressed block.
// Only these register-sized values are expanded. DPBF16 consumes the same
// rounded weights as the buffered BF16 brgemm implementation.
template <int M, bool u4>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16"))) static void
decode_block(const uint16_t *src, const uint8_t *wei, const float *scale,
        const int32_t *zp, float *out, dim_t N, dim_t K, dim_t n, dim_t group_k,
        dim_t padded_k) {
    __m512 acc0[M], acc1[M];
#pragma GCC unroll 4
    for (int m = 0; m < M; ++m) {
        acc0[m] = _mm512_setzero_ps();
        acc1[m] = _mm512_setzero_ps();
    }
    const __m512i interleave = _mm512_setr_epi32(0x00100000, 0x00110001,
            0x00120002, 0x00130003, 0x00140004, 0x00150005, 0x00160006,
            0x00170007, 0x00180008, 0x00190009, 0x001a000a, 0x001b000b,
            0x001c000c, 0x001d000d, 0x001e000e, 0x001f000f);
    const __mmask16 mask = (1u << std::min<dim_t>(16, N - n)) - 1;
    const dim_t block_off = (n / 64) * padded_k * 64 + (n % 64) * 4;
    for (dim_t g = 0; g < K; g += group_k) {
        const __m512 sc
                = _mm512_maskz_loadu_ps(mask, scale + (g / group_k) * N + n);
        const __m512 z = zp ? _mm512_cvtepi32_ps(_mm512_maskz_loadu_epi32(
                                      mask, zp + (g / group_k) * N + n))
                            : _mm512_setzero_ps();
        for (dim_t k = g; k < g + group_k; k += 4) {
            const dim_t off
                    = block_off + (k / 16) * 16 * 64 + (k % 16 / 4) * 64 * 4;
            const __m512i packed = u4
                    ? _mm512_cvtepu16_epi32(_mm256_loadu_si256(
                              reinterpret_cast<const __m256i *>(wei + off / 2)))
                    : _mm512_loadu_si512(wei + off);
            __m512 w[4];
#pragma GCC unroll 4
            for (int j = 0; j < 4; ++j) {
                const __m512i q = _mm512_and_si512(
                        _mm512_srlv_epi32(
                                packed, _mm512_set1_epi32(j * (u4 ? 4 : 8))),
                        _mm512_set1_epi32(u4 ? 15 : 255));
                const __m512 f = _mm512_mul_ps(
                        _mm512_sub_ps(_mm512_cvtepi32_ps(q), z), sc);
                w[j] = f;
            }
            const __m512bh b0 = (__m512bh)_mm512_permutexvar_epi16(
                    interleave, (__m512i)_mm512_cvtne2ps_pbh(w[1], w[0]));
            const __m512bh b1 = (__m512bh)_mm512_permutexvar_epi16(
                    interleave, (__m512i)_mm512_cvtne2ps_pbh(w[3], w[2]));
#pragma GCC unroll 4
            for (int m = 0; m < M; ++m) {
                uint32_t a0, a1;
                memcpy(&a0, src + m * K + k, sizeof(a0));
                memcpy(&a1, src + m * K + k + 2, sizeof(a1));
                acc0[m] = _mm512_dpbf16_ps(
                        acc0[m], (__m512bh)_mm512_set1_epi32(a0), b0);
                acc1[m] = _mm512_dpbf16_ps(
                        acc1[m], (__m512bh)_mm512_set1_epi32(a1), b1);
            }
        }
    }
#pragma GCC unroll 4
    for (int m = 0; m < M; ++m)
        _mm512_storeu_ps(out + m * 16, _mm512_add_ps(acc0[m], acc1[m]));
}
// With permissive fpmath, q is exactly BF16-representable for both U4/U8.
// Apply the floating scale and asymmetric correction once per K group, rather
// than converting every scaled weight to BF16. A sums are shared across N.
template <int M, bool u4>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16"))) static void
decode_grouped_block(const uint16_t *src, const uint8_t *wei,
        const float *scale, const int32_t *zp, const float *src_sums,
        float *out, dim_t N, dim_t K, dim_t n, dim_t group_k, dim_t padded_k) {
    __m512 total[M];
#pragma GCC unroll 4
    for (int m = 0; m < M; ++m)
        total[m] = _mm512_setzero_ps();
    const __mmask16 mask = (1u << std::min<dim_t>(16, N - n)) - 1;
    const dim_t block_off = (n / 64) * padded_k * 64 + (n % 64) * 4;
    const dim_t ng = K / group_k;
    const __m512i lut = _mm512_setr_epi32(0x0000, 0x3f80, 0x4000, 0x4040,
            0x4080, 0x40a0, 0x40c0, 0x40e0, 0x4100, 0x4110, 0x4120, 0x4130,
            0x4140, 0x4150, 0x4160, 0x4170);
    for (dim_t g = 0; g < ng; ++g) {
        __m512 acc0[M], acc1[M];
#pragma GCC unroll 4
        for (int m = 0; m < M; ++m) {
            acc0[m] = _mm512_setzero_ps();
            acc1[m] = _mm512_setzero_ps();
        }
        for (dim_t k = g * group_k; k < (g + 1) * group_k; k += 4) {
            const dim_t off
                    = block_off + (k / 16) * 16 * 64 + (k % 16 / 4) * 64 * 4;
            const __m512i packed = u4
                    ? _mm512_cvtepu16_epi32(_mm256_loadu_si256(
                              reinterpret_cast<const __m256i *>(wei + off / 2)))
                    : _mm512_loadu_si512(wei + off);
            __m512i w[4];
#pragma GCC unroll 4
            for (int j = 0; j < 4; ++j) {
                const __m512i q = _mm512_and_si512(
                        _mm512_srlv_epi32(
                                packed, _mm512_set1_epi32(j * (u4 ? 4 : 8))),
                        _mm512_set1_epi32(u4 ? 15 : 255));
                w[j] = u4 ? _mm512_permutexvar_epi32(q, lut)
                          : _mm512_srli_epi32(
                                    _mm512_castps_si512(_mm512_cvtepi32_ps(q)),
                                    16);
            }
            const __m512bh b0 = (__m512bh)_mm512_or_si512(
                    w[0], _mm512_slli_epi32(w[1], 16));
            const __m512bh b1 = (__m512bh)_mm512_or_si512(
                    w[2], _mm512_slli_epi32(w[3], 16));
#pragma GCC unroll 4
            for (int m = 0; m < M; ++m) {
                uint32_t a0, a1;
                memcpy(&a0, src + m * K + k, sizeof(a0));
                memcpy(&a1, src + m * K + k + 2, sizeof(a1));
                acc0[m] = _mm512_dpbf16_ps(
                        acc0[m], (__m512bh)_mm512_set1_epi32(a0), b0);
                acc1[m] = _mm512_dpbf16_ps(
                        acc1[m], (__m512bh)_mm512_set1_epi32(a1), b1);
            }
        }
        const __m512 sc = _mm512_maskz_loadu_ps(mask, scale + g * N + n);
        const __m512 z = zp ? _mm512_cvtepi32_ps(_mm512_maskz_loadu_epi32(
                                      mask, zp + g * N + n))
                            : _mm512_setzero_ps();
        // Algebraic reassociation is unsafe for exceptional/extreme inputs.
        // Fall back to direct register decompression for this complete block,
        // never to expanded B. The conservative bound also prevents the
        // unscaled q dot and asymmetric correction from overflowing FP32.
        const __m512 abs_sc = _mm512_castsi512_ps(_mm512_and_si512(
                _mm512_castps_si512(sc), _mm512_set1_epi32(0x7fffffff)));
        const __m512 abs_z = _mm512_castsi512_ps(_mm512_and_si512(
                _mm512_castps_si512(z), _mm512_set1_epi32(0x7fffffff)));
        if ((_mm512_cmp_ps_mask(abs_sc, _mm512_set1_ps(1e6f), _CMP_NLE_UQ)
                    | _mm512_cmp_ps_mask(
                            abs_z, _mm512_set1_ps(1e6f), _CMP_NLE_UQ))
                & mask) {
            decode_block<M, u4>(
                    src, wei, scale, zp, out, N, K, n, group_k, padded_k);
            return;
        }
#pragma GCC unroll 4
        for (int m = 0; m < M; ++m) {
            const __m512 sum = _mm512_add_ps(acc0[m], acc1[m]);
            const __m512 corrected = _mm512_sub_ps(sum,
                    _mm512_mul_ps(z, _mm512_set1_ps(src_sums[m * ng + g])));
            total[m] = _mm512_add_ps(total[m], _mm512_mul_ps(corrected, sc));
        }
    }
#pragma GCC unroll 4
    for (int m = 0; m < M; ++m)
        _mm512_storeu_ps(out + m * 16, total[m]);
}
// FP32-FMA precision with several N vectors live inside K. Reuse each A
// broadcast across true N64 at M1 and N32 at M2; M3/4 retain N16 registers.
template <int M, bool u4, int NV>
__attribute__((target("avx512f,avx512bw,avx512vl,fma"))) static void
decode_fma_block(const uint16_t *src, const uint8_t *wei, const float *scale,
        const int32_t *zp, const float *src_sums, float *out, dim_t N, dim_t K,
        dim_t n, dim_t group_k, dim_t padded_k, bool use_grouped) {
    __m512 total[M][NV];
    __mmask16 masks[NV];
#pragma GCC unroll 4
    for (int v = 0; v < NV; ++v)
        masks[v] = (1u << std::max<dim_t>(
                            0, std::min<dim_t>(16, N - n - v * 16)))
                - 1;
#pragma GCC unroll 4
    for (int m = 0; m < M; ++m) {
#pragma GCC unroll 4
        for (int v = 0; v < NV; ++v)
            total[m][v] = _mm512_setzero_ps();
    }
    constexpr int pack = u4 ? 4 : 2;
    const dim_t block_off = (n / 64) * padded_k * 64 + (n % 64) * pack;
    const dim_t ng = K / group_k;
    const __m512i lut = _mm512_setr_epi32(0x00000000, 0x3f800000, 0x40000000,
            0x40400000, 0x40800000, 0x40a00000, 0x40c00000, 0x40e00000,
            0x41000000, 0x41100000, 0x41200000, 0x41300000, 0x41400000,
            0x41500000, 0x41600000, 0x41700000);
    for (dim_t g = 0; g < ng; ++g) {
        if (use_grouped) {
#pragma GCC unroll 4
            for (int v = 0; v < NV; ++v) {
                const dim_t qoff = g * N + std::min(n + v * 16, N);
                const __m512 sc = _mm512_maskz_loadu_ps(masks[v], scale + qoff);
                const __m512 z = zp
                        ? _mm512_cvtepi32_ps(
                                  _mm512_maskz_loadu_epi32(masks[v], zp + qoff))
                        : _mm512_setzero_ps();
                const __m512 abs_sc = _mm512_castsi512_ps(
                        _mm512_and_si512(_mm512_castps_si512(sc),
                                _mm512_set1_epi32(0x7fffffff)));
                const __m512 abs_z = _mm512_castsi512_ps(_mm512_and_si512(
                        _mm512_castps_si512(z), _mm512_set1_epi32(0x7fffffff)));
                if ((_mm512_cmp_ps_mask(
                             abs_sc, _mm512_set1_ps(1e6f), _CMP_NLE_UQ)
                            | _mm512_cmp_ps_mask(
                                    abs_z, _mm512_set1_ps(1e6f), _CMP_NLE_UQ))
                        & masks[v]) {
                    decode_fma_block<M, u4, NV>(src, wei, scale, zp, src_sums,
                            out, N, K, n, group_k, padded_k, false);
                    return;
                }
            }
        }
        __m512 acc0[M][NV], acc1[M][NV];
#pragma GCC unroll 4
        for (int m = 0; m < M; ++m) {
#pragma GCC unroll 4
            for (int v = 0; v < NV; ++v) {
                acc0[m][v] = _mm512_setzero_ps();
                acc1[m][v] = _mm512_setzero_ps();
            }
        }
        for (dim_t k = g * group_k; k < (g + 1) * group_k; k += 4) {
            const dim_t off = block_off + (k / 16) * 16 * 64
                    + (k % 16 / pack) * 64 * pack;
            __m512i packed[NV];
            if (u4) {
#pragma GCC unroll 4
                for (int v = 0; v < NV; ++v)
                    packed[v] = _mm512_cvtepu16_epi32(_mm256_loadu_si256(
                            reinterpret_cast<const __m256i *>(
                                    wei + off / 2 + v * 32)));
            }
#pragma GCC unroll 2
            for (int pair = 0; pair < 2; ++pair) {
                if (!u4) {
#pragma GCC unroll 4
                    for (int v = 0; v < NV; ++v)
                        packed[v] = _mm512_cvtepu16_epi32(_mm256_loadu_si256(
                                reinterpret_cast<const __m256i *>(
                                        wei + off + pair * 128 + v * 32)));
                }
#pragma GCC unroll 2
                for (int j = 0; j < 2; ++j) {
                    __m512 a[M];
#pragma GCC unroll 4
                    for (int m = 0; m < M; ++m)
                        a[m] = _mm512_castsi512_ps(_mm512_slli_epi32(
                                _mm512_set1_epi16(
                                        src[m * K + k + pair * 2 + j]),
                                16));
#pragma GCC unroll 4
                    for (int v = 0; v < NV; ++v) {
                        const __m512i q = _mm512_and_si512(
                                _mm512_srlv_epi32(packed[v],
                                        _mm512_set1_epi32(u4
                                                        ? (pair * 2 + j) * 4
                                                        : j * 8)),
                                _mm512_set1_epi32(u4 ? 15 : 255));
                        __m512 w = u4
                                ? _mm512_castsi512_ps(
                                          _mm512_permutexvar_epi32(q, lut))
                                : _mm512_cvtepi32_ps(q);
                        if (!use_grouped) {
                            const dim_t qoff = g * N + std::min(n + v * 16, N);
                            const __m512 sc = _mm512_maskz_loadu_ps(
                                    masks[v], scale + qoff);
                            const __m512 z = zp
                                    ? _mm512_cvtepi32_ps(
                                              _mm512_maskz_loadu_epi32(
                                                      masks[v], zp + qoff))
                                    : _mm512_setzero_ps();
                            w = _mm512_mul_ps(_mm512_sub_ps(w, z), sc);
                        }
#pragma GCC unroll 4
                        for (int m = 0; m < M; ++m) {
                            if (j)
                                acc1[m][v]
                                        = _mm512_fmadd_ps(a[m], w, acc1[m][v]);
                            else
                                acc0[m][v]
                                        = _mm512_fmadd_ps(a[m], w, acc0[m][v]);
                        }
                    }
                }
            }
        }
#pragma GCC unroll 4
        for (int v = 0; v < NV; ++v) {
            const dim_t qoff = g * N + std::min(n + v * 16, N);
            const __m512 sc = _mm512_maskz_loadu_ps(masks[v], scale + qoff);
            const __m512 z = zp ? _mm512_cvtepi32_ps(_mm512_maskz_loadu_epi32(
                                          masks[v], zp + qoff))
                                : _mm512_setzero_ps();
#pragma GCC unroll 4
            for (int m = 0; m < M; ++m) {
                __m512 sum = _mm512_add_ps(acc0[m][v], acc1[m][v]);
                if (use_grouped)
                    sum = _mm512_mul_ps(
                            _mm512_sub_ps(sum,
                                    _mm512_mul_ps(z,
                                            _mm512_set1_ps(
                                                    src_sums[m * ng + g]))),
                            sc);
                total[m][v] = _mm512_add_ps(total[m][v], sum);
            }
        }
    }
#pragma GCC unroll 4
    for (int m = 0; m < M; ++m) {
#pragma GCC unroll 4
        for (int v = 0; v < NV; ++v)
            _mm512_storeu_ps(out + m * NV * 16 + v * 16, total[m][v]);
    }
}

// bfloat16_t scalar assignment invokes a one-element JIT converter. Keep the
// hot output path vectorized, including masked N tails after scalar post-ops.
__attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16"))) static void
store_bf16_output(const float *src, uint16_t *dst, dim_t M, dim_t N, dim_t n,
        dim_t tile_n) {
    for (dim_t m = 0; m < M; ++m)
        for (dim_t v = 0; v < tile_n; v += 16) {
            const dim_t valid = std::min<dim_t>(16, N - n - v);
            if (valid <= 0) break;
            const __mmask16 mask = (1u << valid) - 1;
            const __m256i b = (__m256i)_mm512_cvtneps_pbh(
                    _mm512_loadu_ps(src + m * tile_n + v));
            _mm256_mask_storeu_epi16(dst + m * N + n + v, mask, b);
        }
}
#endif
status_t woq_decode_matmul_t::execute(const exec_ctx_t &ctx) const {
#if DNNL_WOQ_DECODE_INTRINSICS
    const auto *src = CTX_IN_MEM(const uint16_t *, DNNL_ARG_SRC);
    const auto *wei = CTX_IN_MEM(const uint8_t *, DNNL_ARG_WEIGHTS);
    const auto *bias = CTX_IN_MEM(const void *, DNNL_ARG_BIAS);
    const auto *scale = CTX_IN_MEM(
            const float *, DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS);
    const auto *zp = CTX_IN_MEM(
            const int32_t *, DNNL_ARG_ATTR_ZERO_POINTS | DNNL_ARG_WEIGHTS);
    status_t st = status::success;
    auto *dst = CTX_OUT_CLEAN_MEM(bfloat16_t *, DNNL_ARG_DST, st);
    CHECK(st);
    const auto *p = pd();
    float *src_sums = nullptr;
    bool use_grouped = p->grouped_math;
    if (use_grouped) {
        src_sums = ctx.get_scratchpad_grantor().get<float>(
                memory_tracking::names::key_src_grouped_sum);
        const auto *bf_src = reinterpret_cast<const bfloat16_t *>(src);
        const dim_t ng = p->K / p->group_k;
        // M is at most four; compute once rather than launching another team
        // or redundantly summing A for every output block.
        for (dim_t m = 0; m < p->M; ++m)
            for (dim_t g = 0; g < ng; ++g) {
                float sum = 0;
                for (dim_t k = g * p->group_k; k < (g + 1) * p->group_k; ++k) {
                    const float v = static_cast<float>(bf_src[m * p->K + k]);
                    if (!(v >= -1e6f && v <= 1e6f)) use_grouped = false;
                    sum += v;
                }
                src_sums[m * ng + g] = sum;
            }
    }
    const dim_t n_kernel = p->fma_math ? (p->M == 1                  ? 64
                                                         : p->M == 2 ? 32
                                                                     : 16)
                                       : 16;
    const dim_t n_chunk = p->fma_math ? (p->M == 1 ? 64 : 32) : 16;
    parallel_nd(utils::div_up(p->N, n_chunk), [&](dim_t nc) {
        // Keep adjacent BF16 destination halves on the same worker. M1/M2
        // use true N64/N32 registers; M3/4 execute paired N16 kernels.
        for (dim_t nb = nc * n_chunk / 16;
                nb < std::min((nc + 1) * n_chunk / 16,
                        utils::div_up(p->N, dim_t(16)));
                nb += n_kernel / 16) {
            float out[4 * 16];
            const dim_t padded_k = p->weights_md()->padded_dims[p->ndims() - 2];
#define DECODE_TYPE(M, U4) \
    if (p->fma_math) \
        decode_fma_block<M, U4, \
                (M == 1                  ? 4 \
                                : M == 2 ? 2 \
                                         : 1)>(src, wei, scale, zp, src_sums, \
                out, p->N, p->K, nb * 16, p->group_k, padded_k, use_grouped); \
    else if (use_grouped) \
        decode_grouped_block<M, U4>(src, wei, scale, zp, src_sums, out, p->N, \
                p->K, nb * 16, p->group_k, padded_k); \
    else \
        decode_block<M, U4>(src, wei, scale, zp, out, p->N, p->K, nb * 16, \
                p->group_k, padded_k)
#define DECODE_CASE(M) \
    case M: \
        if (p->weights_md()->data_type == data_type::u4) { \
            DECODE_TYPE(M, true); \
        } else { \
            DECODE_TYPE(M, false); \
        } \
        break
            switch (p->M) {
                DECODE_CASE(1);
                DECODE_CASE(2);
                DECODE_CASE(3);
                DECODE_CASE(4);
            }
#undef DECODE_CASE
#undef DECODE_TYPE
            if (bias || p->attr()->post_ops_.len()) {
                for (dim_t m = 0; m < p->M; ++m) {
                    for (dim_t l = 0; l < n_kernel && nb * 16 + l < p->N; ++l) {
                        const dim_t n = nb * 16 + l, off = m * p->N + n;
                        float &v = out[m * n_kernel + l];
                        if (bias)
                            v += io::load_float_value(
                                    p->weights_md(1)->data_type, bias, n);
                        ref_post_ops_t::args_t args;
                        args.ctx = &ctx;
                        args.l_offset = off;
                        args.dst_md = p->dst_md();
                        post_ops_->execute(v, args);
                    }
                }
            }
            store_bf16_output(out, reinterpret_cast<uint16_t *>(dst), p->M,
                    p->N, nb * 16, n_kernel);
        }
    });
    return status::success;
#else
    return status::unimplemented;
#endif
}
} // namespace matmul
} // namespace x64
} // namespace cpu
} // namespace impl
} // namespace dnnl
