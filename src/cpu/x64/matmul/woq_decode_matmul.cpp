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
    if (getenv_int("ONEDNN_EXPERIMENTAL_WOQ_DECODE", 0) != 1)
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
    const auto blocked = d == 2 ? BA16a64b4a : aCB16b64c4b;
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
    parallel_nd(utils::div_up(p->N, dim_t(16)), [&](dim_t nb) {
        float out[4 * 16];
        const dim_t padded_k = p->weights_md()->padded_dims[p->ndims() - 2];
#define DECODE_CASE(M) \
    case M: \
        if (p->weights_md()->data_type == data_type::u4) \
            decode_block<M, true>(src, wei, scale, zp, out, p->N, p->K, \
                    nb * 16, p->group_k, padded_k); \
        else \
            decode_block<M, false>(src, wei, scale, zp, out, p->N, p->K, \
                    nb * 16, p->group_k, padded_k); \
        break
        switch (p->M) {
            DECODE_CASE(1);
            DECODE_CASE(2);
            DECODE_CASE(3);
            DECODE_CASE(4);
        }
#undef DECODE_CASE
        for (dim_t m = 0; m < p->M; ++m) {
            for (dim_t l = 0; l < 16 && nb * 16 + l < p->N; ++l) {
                const dim_t n = nb * 16 + l, off = m * p->N + n;
                float v = out[m * 16 + l];
                if (bias)
                    v += io::load_float_value(
                            p->weights_md(1)->data_type, bias, n);
                ref_post_ops_t::args_t args;
                args.ctx = &ctx;
                args.l_offset = off;
                args.dst_md = p->dst_md();
                post_ops_->execute(v, args);
                dst[off] = v;
            }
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
