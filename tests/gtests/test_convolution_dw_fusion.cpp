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

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>
#include "oneapi/dnnl/dnnl.hpp"
#include <unordered_map>
#ifndef FUSION_STANDALONE
#include "common/primitive_attr.hpp"
#include "gtest/gtest.h"
#endif
#if DNNL_CPU_THREADING_RUNTIME == DNNL_RUNTIME_TBB
#include <tbb/global_control.h>
#include <tbb/task_arena.h>
#endif

namespace {
using namespace dnnl;
using dt = memory::data_type;
using tag = memory::format_tag;

memory filled(
        const memory::desc &md, const engine &eng, stream &strm, int seed) {
    memory::desc plain(md.get_dims(), dt::f32,
            md.get_ndims() == 5           ? tag::abcde
                    : md.get_ndims() == 4 ? tag::abcd
                                          : tag::a);
    memory src(plain, eng), dst(md, eng);
    auto ptr = static_cast<float *>(src.map_data());
    for (size_t i = 0; i < plain.get_size() / sizeof(float); ++i)
        ptr[i] = (int((i * 13 + seed) % 29) - 14) / 16.f;
    src.unmap_data(ptr);
    reorder(src, dst).execute(strm, src, dst);
    strm.wait();
    return dst;
}

void run_case(int channels, int kh, int kw, int sh, int sw, bool pre, bool post,
        bool modern, bool legacy_prelu = false, bool with_dw_bias = true,
        bool legacy_exact_buffer = false) {
    engine eng(engine::kind::cpu, 0);
    stream strm(eng);
    const int ih = modern ? 256 : 9, iw = modern ? 256 : 11, ic = 7;
    const int ph = modern ? 1 : (kh - 1) / 2;
    const int pw = modern ? 1 : (kw - 1) / 2;
    const int oh = modern ? (ih + sh - 1) / sh : (ih + 2 * ph - kh) / sh + 1;
    const int ow = modern ? (iw + sw - 1) / sw : (iw + 2 * pw - kw) / sw + 1;
    memory::desc src_md({2, ic, ih, iw}, dt::f32, tag::nChw8c);
    memory::desc mid_md({2, channels, ih, iw}, dt::f32, tag::nChw8c);
    memory::desc dst_md({2, channels, oh, ow}, dt::f32, tag::nChw8c);
    memory::desc wei_md({channels, ic, 1, 1}, dt::f32, tag::any);
    memory::desc bias_md({channels}, dt::f32, tag::a);
    memory::desc dw_wei_md({channels, 1, 1, kh, kw}, dt::f32, tag::any);
    post_ops pre_ops, post_ops_dw, fused_ops;
    auto append_prelu = [&](post_ops &ops) {
        if (legacy_prelu)
            ops.append_depthwise(algorithm::depthwise_prelu, {0, 0});
        else
            ops.append_prelu(2);
    };
    if (pre) {
        append_prelu(pre_ops);
        append_prelu(fused_ops);
    }
    const int dw_index = pre ? 1 : 0;
    if (modern)
        fused_ops.append_dw(dt::f32, with_dw_bias ? dt::f32 : dt::undef,
                dt::f32, kh, sh, 1);
    else
        fused_ops.append_dw_conv(ih, iw, kh, kw, sh, sw, dnnl_f32);
    if (post) {
        append_prelu(post_ops_dw);
        append_prelu(fused_ops);
    }
    primitive_attr attr0, attr1, attr_fused;
    attr0.set_post_ops(pre_ops);
    attr1.set_post_ops(post_ops_dw);
    attr_fused.set_post_ops(fused_ops);
    convolution_forward::primitive_desc pd0(eng, prop_kind::forward_inference,
            algorithm::convolution_direct, src_md, wei_md, bias_md, mid_md,
            {1, 1}, {0, 0}, {0, 0}, attr0);
    convolution_forward::primitive_desc pd1(eng, prop_kind::forward_inference,
            algorithm::convolution_direct, mid_md, dw_wei_md,
            with_dw_bias ? bias_md : memory::desc {}, dst_md, {sh, sw},
            {ph, pw},
            {(oh - 1) * sh - ih + kh - ph, (ow - 1) * sw - iw + kw - pw},
            attr1);
    // Legacy API describes the final destination, not the 1x1 intermediate.
    convolution_forward::primitive_desc fused(eng, prop_kind::forward_inference,
            algorithm::convolution_direct, src_md, wei_md, bias_md,
            modern ? mid_md : dst_md, {1, 1}, {0, 0},
            modern ? memory::dims {0, 0} : memory::dims {oh - ih, ow - iw},
            attr_fused);
    const std::string impl = fused.impl_info_str();
    if (impl != "jit_1x1:avx2")
        throw std::runtime_error("fusion did not select jit_1x1:avx2: " + impl);
    if (fused.dst_desc() != dst_md)
        throw std::runtime_error("wrong fused final destination descriptor");
    auto src = filled(src_md, eng, strm, 3);
    auto weights = filled(pd0.weights_desc(), eng, strm, 7);
    auto bias = filled(bias_md, eng, strm, 11);
    auto weights_dw = filled(pd1.weights_desc(), eng, strm, 13);
    auto bias_dw = filled(bias_md, eng, strm, 17);
    auto fused_weights = memory(fused.weights_desc(), eng);
    reorder(weights, fused_weights).execute(strm, weights, fused_weights);
    auto fused_dw_weights
            = memory(fused.query_md(query::exec_arg_md,
                             DNNL_ARG_ATTR_POST_OP_DW | DNNL_ARG_WEIGHTS),
                    eng);
    reorder(weights_dw, fused_dw_weights)
            .execute(strm, weights_dw, fused_dw_weights);
    memory mid(mid_md, eng), expected(dst_md, eng), actual(dst_md, eng);
    std::unordered_map<int, memory> args0 {{DNNL_ARG_SRC, src},
            {DNNL_ARG_WEIGHTS, weights}, {DNNL_ARG_BIAS, bias},
            {DNNL_ARG_DST, mid}};
    std::unordered_map<int, memory> args1 {{DNNL_ARG_SRC, mid},
            {DNNL_ARG_WEIGHTS, weights_dw}, {DNNL_ARG_BIAS, bias_dw},
            {DNNL_ARG_DST, expected}};
    std::unordered_map<int, memory> args {{DNNL_ARG_SRC, src},
            {DNNL_ARG_WEIGHTS, fused_weights}, {DNNL_ARG_BIAS, bias},
            {DNNL_ARG_ATTR_POST_OP_DW | DNNL_ARG_WEIGHTS, fused_dw_weights},
            {DNNL_ARG_ATTR_POST_OP_DW | DNNL_ARG_BIAS, bias_dw},
            {DNNL_ARG_DST, actual}};
    if (!with_dw_bias) {
        args1.erase(DNNL_ARG_BIAS);
        args.erase(DNNL_ARG_ATTR_POST_OP_DW | DNNL_ARG_BIAS);
    }
    if (pre) {
        const int rhs = legacy_prelu ? DNNL_ARG_SRC_1 : DNNL_ARG_WEIGHTS;
        const int arg = DNNL_ARG_ATTR_MULTIPLE_POST_OP(0) | rhs;
        auto slope = filled(
                memory::desc({1,
                                     legacy_prelu && !legacy_exact_buffer
                                             ? ((channels + 7) / 8) * 8
                                             : channels,
                                     1, 1},
                        dt::f32, tag::nhwc),
                eng, strm, 19);
        args0.emplace(arg, slope);
        args.emplace(arg, slope);
    }
    if (post) {
        const int rhs = legacy_prelu ? DNNL_ARG_SRC_1 : DNNL_ARG_WEIGHTS;
        const int arg = DNNL_ARG_ATTR_MULTIPLE_POST_OP(0) | rhs;
        auto slope = filled(
                memory::desc({1,
                                     legacy_prelu && !legacy_exact_buffer
                                             ? ((channels + 7) / 8) * 8
                                             : channels,
                                     1, 1},
                        dt::f32, tag::nhwc),
                eng, strm, 23);
        args1.emplace(arg, slope);
        args.emplace(DNNL_ARG_ATTR_MULTIPLE_POST_OP(dw_index + 1) | rhs, slope);
    }
    if (legacy_exact_buffer) {
        try {
            convolution_forward(fused).execute(strm, args);
            strm.wait();
        } catch (const dnnl::error &e) {
            if (e.status != dnnl_invalid_arguments) throw;
            std::cout << "LEGACY_RHS_REJECT channels=" << channels
                      << " pre=" << pre << " post=" << post
                      << " status=invalid_arguments" << std::endl;
            return;
        }
        throw std::runtime_error("unpadded legacy slope was accepted");
    }
    convolution_forward(pd0).execute(strm, args0);
    convolution_forward(pd1).execute(strm, args1);
    convolution_forward(fused).execute(strm, args);
    strm.wait();
    memory::desc plain_md({2, channels, oh, ow}, dt::f32, tag::nchw);
    memory ref_plain(plain_md, eng), got_plain(plain_md, eng);
    reorder(expected, ref_plain).execute(strm, expected, ref_plain);
    reorder(actual, got_plain).execute(strm, actual, got_plain);
    strm.wait();
    auto ref = static_cast<float *>(ref_plain.map_data());
    auto got = static_cast<float *>(got_plain.map_data());
    float max_abs = 0;
    for (size_t i = 0; i < plain_md.get_size() / sizeof(float); ++i) {
        max_abs = std::max(max_abs, std::abs(ref[i] - got[i]));
        if (!std::isfinite(ref[i]) || !std::isfinite(got[i])
                || std::abs(ref[i] - got[i])
                        > 1.e-5f * std::max(1.f, std::abs(ref[i])))
            throw std::runtime_error("fused/unfused mismatch at "
                    + std::to_string(i) + " ref=" + std::to_string(ref[i])
                    + " got=" + std::to_string(got[i]));
    }
    ref_plain.unmap_data(ref);
    got_plain.unmap_data(got);
    std::cout << "FUSION_PASS channels=" << channels << " kh=" << kh
              << " kw=" << kw << " sh=" << sh << " sw=" << sw << " pre=" << pre
              << " post=" << post << " modern=" << modern
              << " legacy_prelu=" << legacy_prelu << " dw_bias=" << with_dw_bias
              << " impl=" << impl << " max_abs=" << max_abs << std::endl;
}

void run_fusion_cases() {
    for (int channels : {3, 7, 8, 9, 15, 17, 31, 33})
        for (int ordering = 0; ordering < 4; ++ordering) {
            run_case(channels, 3, 3, 1, 1, ordering & 1, ordering & 2, false);
            run_case(channels, 2, 3, 2, 1, ordering & 1, ordering & 2, false);
        }
    for (int channels : {3, 7, 8, 9, 15, 17, 31, 33})
        for (int ordering = 0; ordering < 4; ++ordering) {
            run_case(channels, 3, 3, 1, 1, ordering & 1, ordering & 2, false,
                    true);
            run_case(channels, 2, 3, 2, 1, ordering & 1, ordering & 2, false,
                    true);
        }
    // Exact-C legacy raw arrays are rejected before either JIT stage can read
    // them; exact-C native PReLU is exercised successfully above.
    run_case(3, 3, 3, 1, 1, true, false, false, true, true, true);
    run_case(3, 3, 3, 1, 1, false, true, false, true, true, true);
    // Preserve upstream append_dw as well, including its cache-size heuristic.
    run_case(32, 3, 3, 1, 1, true, true, true);
    run_case(32, 3, 3, 1, 1, true, true, true, false, false);
}
void run_fusion() {
#if DNNL_CPU_THREADING_RUNTIME == DNNL_RUNTIME_TBB
    tbb::global_control threads(
            tbb::global_control::max_allowed_parallelism, 1);
    tbb::task_arena arena(1);
    arena.execute([] { run_fusion_cases(); });
#else
    run_fusion_cases();
#endif
}
} // namespace

#ifdef FUSION_STANDALONE
int main() {
    try {
#ifdef FUSION_BASELINE_NEGATIVE
        auto negative = [] {
            int rejected = 0;
            for (int channels : {3, 7, 8, 9, 15, 17, 31, 33})
                for (int ordering = 0; ordering < 4; ++ordering)
                    for (int shape = 0; shape < 2; ++shape) {
                        try {
                            run_case(channels, shape ? 2 : 3, 3, shape ? 2 : 1,
                                    1, ordering & 1, ordering & 2, false);
                            throw std::runtime_error(
                                    "baseline unexpectedly supports fusion");
                        } catch (const dnnl::error &e) {
                            if (e.status != dnnl_unimplemented) throw;
                            ++rejected;
                            std::cout << "BASELINE_REJECT channels=" << channels
                                      << " ordering=" << ordering
                                      << " shape=" << shape
                                      << " status=unimplemented" << std::endl;
                        }
                    }
            if (rejected != 64)
                throw std::runtime_error(
                        "incomplete baseline negative control");
        };
#if DNNL_CPU_THREADING_RUNTIME == DNNL_RUNTIME_TBB
        tbb::global_control threads(
                tbb::global_control::max_allowed_parallelism, 1);
        tbb::task_arena arena(1);
        arena.execute(negative);
#else
        negative();
#endif
#else
        run_fusion();
#endif
    } catch (const std::exception &e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
    return 0;
}
#else
TEST(convolution_dw_fusion, legacy_modern_attribute_identity) {
    post_ops legacy, legacy_copy, modern, modern_copy;
    legacy.append_dw_conv(9, 11, 2, 3, 2, 1, dnnl_f32);
    legacy_copy.append_dw_conv(9, 11, 2, 3, 2, 1, dnnl_f32);
    modern.append_dw(dt::f32, dt::f32, dt::f32, 3, 1, 1);
    modern_copy.append_dw(dt::f32, dt::f32, dt::f32, 3, 1, 1);
    ASSERT_TRUE(*legacy.get() == *legacy_copy.get());
    ASSERT_TRUE(*modern.get() == *modern_copy.get());
    ASSERT_FALSE(*legacy.get() == *modern.get());
    for (int field = 0; field < 7; ++field) {
        post_ops different;
        different.append_dw_conv(9 + (field == 0), 11 + (field == 1),
                2 + (field == 2), 3 + (field == 3), 2 + (field == 4),
                1 + (field == 5), field == 6 ? dnnl_bf16 : dnnl_f32);
        ASSERT_FALSE(*legacy.get() == *different.get());
    }
    dnnl_dim_t kernel, stride, padding;
    ASSERT_EQ(dnnl_post_ops_get_params_dw(modern.get(), 0, nullptr, nullptr,
                      nullptr, &kernel, &stride, &padding),
            dnnl_success);
    ASSERT_EQ(kernel, 3);
    ASSERT_EQ(stride, 1);
    ASSERT_EQ(padding, 1);
    ASSERT_EQ(dnnl_post_ops_get_params_dw(legacy.get(), 0, nullptr, nullptr,
                      nullptr, &kernel, &stride, &padding),
            dnnl_invalid_arguments);
}
TEST(convolution_dw_fusion, avx2_legacy_prelu_channel_tails) {
    ASSERT_EQ(dnnl_get_effective_cpu_isa(), dnnl_cpu_isa_avx2)
            << "Run this ISA-specific binary under Haswell SDE or with the "
               "AVX2 cap used by its CTest registration.";
    ASSERT_NO_THROW(run_fusion());
}
#endif
