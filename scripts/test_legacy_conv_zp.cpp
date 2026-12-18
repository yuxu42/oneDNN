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

// Regression for the runtime legacy convolution attributes restored from
// 77e79ceec7f7. Compile against a standalone oneDNN build.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>
#include "oneapi/dnnl/dnnl.hpp"
#include <unordered_map>
#if DNNL_CPU_RUNTIME == DNNL_RUNTIME_TBB
#include <tbb/global_control.h>
#elif DNNL_CPU_RUNTIME == DNNL_RUNTIME_THREADPOOL
#include "oneapi/dnnl/dnnl_threadpool.h"
#endif

using namespace dnnl;
using dt = memory::data_type;
using tag = memory::format_tag;

// Keep the original even-weight matrix, and expose identical odd/full-range
// matrices without changing the exact mathematical reference or attributes.
static int weight_pattern = 0;

static void run_case(int spatial, bool signed_src, int mode, bool common,
        int groups, bool pointwise, bool postops, int comp_delta, dt dst_type,
        int zp_value = -1, bool neutral = false) {
    engine eng(engine::kind::cpu, 0);
    stream strm(eng);
    const int mb = 2, ic = 5, oc = 7;
    const int id = spatial == 3 ? 3 : 1, ih = spatial >= 2 ? 4 : 1, iw = 5;
    const int kd = spatial == 3 && !pointwise ? 2 : 1;
    const int kh = spatial >= 2 && !pointwise ? 3 : 1;
    const int kw = pointwise ? 1 : 3;
    const int pd = spatial == 3 && !pointwise ? 2 : 0;
    const int ph = spatial >= 2 && !pointwise ? 3 : 0;
    const int pw = pointwise ? 0 : 2;
    const int rd = spatial == 3 && !pointwise ? 1 : 0;
    const int rh = spatial >= 2 && !pointwise ? 1 : 0;
    const int rw = pointwise ? 0 : 1;
    const int dil = pointwise ? 0 : 1;
    const int sw = pointwise ? 1 : 2;
    const int od = (id + pd + rd - ((kd - 1) * (dil + 1) + 1)) + 1;
    const int oh = (ih + ph + rh - ((kh - 1) * (dil + 1) + 1)) + 1;
    const int ow = (iw + pw + rw - ((kw - 1) * (dil + 1) + 1)) / sw + 1;
    memory::dims sd {mb, groups * ic}, dd {mb, groups * oc};
    memory::dims wd;
    if (groups > 1) wd.push_back(groups);
    wd.insert(wd.end(), {oc, ic});
    memory::dims strides, dilates, pl, pr;
    if (spatial == 3) {
        sd.push_back(id);
        dd.push_back(od);
        wd.push_back(kd);
        strides.push_back(1);
        dilates.push_back(dil);
        pl.push_back(pd);
        pr.push_back(rd);
    }
    if (spatial >= 2) {
        sd.push_back(ih);
        dd.push_back(oh);
        wd.push_back(kh);
        strides.push_back(1);
        dilates.push_back(dil);
        pl.push_back(ph);
        pr.push_back(rh);
    }
    sd.push_back(iw);
    dd.push_back(ow);
    wd.push_back(kw);
    strides.push_back(sw);
    dilates.push_back(dil);
    pl.push_back(pw);
    pr.push_back(rw);
    primitive_attr attr;
    const bool src_zp = mode & 1, wei_zp = mode & 2;
    if (src_zp) {
        attr.set_input_zero_points(common ? 1 : groups * ic, common ? 0 : 2);
        attr.set_output_compensations(groups * oc, 2);
    }
    if (wei_zp)
        attr.set_weights_zero_points(common ? 1 : groups * oc, common ? 0 : 1);
    if (postops) {
        attr.set_scales_mask(DNNL_ARG_SRC, 0);
        attr.set_scales_mask(DNNL_ARG_WEIGHTS, groups > 1 ? 3 : 1);
        post_ops ops;
        ops.append_sum(0.5f);
        ops.append_eltwise(algorithm::eltwise_relu, 0.f, 0.f);
        ops.append_binary(algorithm::binary_add,
                memory::desc(memory::dims(spatial + 2, 1), dt::f32,
                        spatial == 3           ? tag::ncdhw
                                : spatial == 2 ? tag::nchw
                                               : tag::ncw));
        attr.set_post_ops(ops);
    }
    auto smd = memory::desc(sd, signed_src ? dt::s8 : dt::u8,
            spatial == 3           ? tag::ndhwc
                    : spatial == 2 ? tag::nhwc
                                   : tag::nwc);
    auto dmd = memory::desc(dd, dst_type,
            spatial == 3           ? tag::ndhwc
                    : spatial == 2 ? tag::nhwc
                                   : tag::nwc);
    auto wmd = memory::desc(wd, dt::s8, tag::any);
    auto bmd = memory::desc({groups * oc}, dt::f32, tag::x);
    convolution_forward::primitive_desc cpd(eng, prop_kind::forward_inference,
            algorithm::convolution_direct, smd, wmd, bmd, dmd, strides, dilates,
            pl, pr, attr);
    const std::string impl = cpd.impl_info_str();
    if (impl.find("gemm") == std::string::npos
            || impl.find("jit") == std::string::npos)
        throw std::runtime_error("not optimized GEMM: " + impl);
    std::vector<uint8_t> src(mb * id * ih * iw * groups * ic);
    for (size_t i = 0; i < src.size(); ++i)
        src[i] = signed_src
                ? static_cast<uint8_t>(static_cast<int>(i % 25) - 12)
                : static_cast<uint8_t>(i % 31 + 1);
    // Plain OI-spatial logical order, then reorder to the selected GEMM layout.
    std::vector<int8_t> weights(groups * oc * ic * kd * kh * kw);
    for (size_t i = 0; i < weights.size(); ++i)
        weights[i] = weight_pattern == 2 ? (i % 4 < 2 ? 127 : -128)
                : weight_pattern == 1    ? int(i % 9) - 4
                                         : (int(i % 9) - 4) * 2;
    if (weight_pattern == 2)
        for (size_t i = 0; i < src.size(); ++i)
            src[i] = signed_src ? static_cast<uint8_t>(i % 4 < 2 ? 127 : -128)
                                : (i % 4 < 2 ? 255 : 128);
    std::vector<uint8_t> izp(common ? 1 : groups * ic);
    for (size_t i = 0; i < izp.size(); ++i)
        izp[i] = zp_value < 0 ? 3 + i % 7 : zp_value;
    if (neutral)
        for (size_t i = 0; i < src.size(); ++i)
            src[i] = izp[common ? 0 : i % (groups * ic)];
    std::vector<float> wzp(common ? 1 : groups * oc);
    for (size_t i = 0; i < wzp.size(); ++i)
        wzp[i] = float(int(i % 5) - 2) + 0.5f;
    std::vector<int32_t> comp(groups * oc, comp_delta);
    auto wi = [&](int g, int o, int c, int z, int y, int x) {
        return (((((g * oc + o) * ic + c) * kd + z) * kh + y) * kw + x);
    };
    for (int g = 0; g < groups; ++g)
        for (int o = 0; o < oc; ++o)
            for (int c = 0; c < ic; ++c)
                for (int z = 0; z < kd; ++z)
                    for (int y = 0; y < kh; ++y)
                        for (int x = 0; x < kw; ++x)
                            comp[g * oc + o] -= weights[wi(g, o, c, z, y, x)]
                                    * izp[common ? 0 : g * ic + c];
    std::vector<float> dst(mb * od * oh * ow * groups * oc, 2.f);
    if (dst_type == dt::s32) {
        std::fill_n(reinterpret_cast<int32_t *>(dst.data()), dst.size(), 2);
    } else if (dst_type != dt::f32) {
        std::fill_n(reinterpret_cast<uint8_t *>(dst.data()), dst.size(), 2);
    }
    std::vector<float> bias(groups * oc), scales(groups * oc, 0.25f);
    for (size_t i = 0; i < bias.size(); ++i)
        bias[i] = float(int(i % 3) - 1);
    float src_scale = 0.5f, binary_add = 3.f;
    memory src_mem(smd, eng, src.data()), dst_mem(dmd, eng, dst.data());
    memory bias_mem(bmd, eng, bias.data()), weight_mem(cpd.weights_desc(), eng);
    tag plain_wei = spatial == 3 ? (groups > 1 ? tag::goidhw : tag::oidhw)
            : spatial == 2       ? (groups > 1 ? tag::goihw : tag::oihw)
                                 : (groups > 1 ? tag::goiw : tag::oiw);
    memory plain_mem(memory::desc(wd, dt::s8, plain_wei), eng, weights.data());
    reorder(plain_mem, weight_mem).execute(strm, plain_mem, weight_mem);
    strm.wait();
    std::unordered_map<int, memory> args {{DNNL_ARG_SRC, src_mem},
            {DNNL_ARG_WEIGHTS, weight_mem}, {DNNL_ARG_BIAS, bias_mem},
            {DNNL_ARG_DST, dst_mem}};
    if (src_zp) {
        args.emplace(DNNL_ARG_ATTR_ZERO_POINTS | DNNL_ARG_SRC,
                memory(memory::desc({int64_t(izp.size())}, dt::u8, tag::x), eng,
                        izp.data()));
        args.emplace(DNNL_ARG_ATTR_ZERO_POINTS | DNNL_ARG_DST,
                memory(memory::desc({groups * oc}, dt::s32, tag::x), eng,
                        comp.data()));
    }
    if (wei_zp)
        args.emplace(DNNL_ARG_ATTR_ZERO_POINTS | DNNL_ARG_WEIGHTS,
                memory(memory::desc({int64_t(wzp.size())}, dt::f32, tag::x),
                        eng, wzp.data()));
    if (postops) {
        args.emplace(DNNL_ARG_ATTR_MULTIPLE_POST_OP(2) | DNNL_ARG_SRC_1,
                memory(memory::desc(memory::dims(spatial + 2, 1), dt::f32,
                               spatial == 3           ? tag::ncdhw
                                       : spatial == 2 ? tag::nchw
                                                      : tag::ncw),
                        eng, &binary_add));
        args.emplace(DNNL_ARG_ATTR_SCALES | DNNL_ARG_SRC,
                memory(memory::desc({1}, dt::f32, tag::x), eng, &src_scale));
        args.emplace(DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS,
                memory(memory::desc({groups * oc}, dt::f32, tag::x), eng,
                        scales.data()));
    }
    convolution_forward(cpd).execute(strm, args);
    strm.wait();
    float max_error = 0;
    for (int n = 0; n < mb; ++n)
        for (int z = 0; z < od; ++z)
            for (int y = 0; y < oh; ++y)
                for (int x = 0; x < ow; ++x)
                    for (int g = 0; g < groups; ++g)
                        for (int o = 0; o < oc; ++o) {
                            float ref = src_zp ? comp_delta : 0;
                            for (int c = 0; c < ic; ++c)
                                for (int kz = 0; kz < kd; ++kz)
                                    for (int ky = 0; ky < kh; ++ky)
                                        for (int kx = 0; kx < kw; ++kx) {
                                            int zz = z - pd + kz * (dil + 1);
                                            int yy = y - ph + ky * (dil + 1);
                                            int xx = x * sw - pw
                                                    + kx * (dil + 1);
                                            if (zz < 0 || zz >= id || yy < 0
                                                    || yy >= ih || xx < 0
                                                    || xx >= iw)
                                                continue;
                                            auto off = (((n * id + zz) * ih
                                                                + yy) * iw
                                                               + xx)
                                                            * groups * ic
                                                    + g * ic + c;
                                            int sv = signed_src
                                                    ? static_cast<int8_t>(
                                                              src[off])
                                                    : src[off];
                                            int sz = src_zp
                                                    ? izp[common ? 0
                                                                 : g * ic + c]
                                                    : 0;
                                            float wz = wei_zp
                                                    ? wzp[common ? 0
                                                                 : g * oc + o]
                                                    : 0;
                                            ref += (sv - sz)
                                                    * (weights[wi(g, o, c, kz,
                                                               ky, kx)]
                                                            - wz);
                                        }
                            if (postops) ref *= src_scale * scales[g * oc + o];
                            ref += bias[g * oc + o];
                            if (postops)
                                ref = std::max(0.f, ref + 1.f) + binary_add;
                            auto off = (((n * od + z) * oh + y) * ow + x)
                                            * groups * oc
                                    + g * oc + o;
                            float got = dst_type == dt::f32 ? dst[off]
                                    : dst_type == dt::s32
                                    ? reinterpret_cast<int32_t *>(
                                              dst.data())[off]
                                    : dst_type == dt::s8
                                    ? reinterpret_cast<int8_t *>(
                                              dst.data())[off]
                                    : reinterpret_cast<uint8_t *>(
                                              dst.data())[off];
                            if (!std::isfinite(got))
                                throw std::runtime_error("non-finite output");
                            if (dst_type == dt::s8)
                                ref = std::max(-128.f, std::min(127.f, ref));
                            if (dst_type == dt::u8)
                                ref = std::max(0.f, std::min(255.f, ref));
                            if (dst_type != dt::f32) ref = std::nearbyint(ref);
                            max_error
                                    = std::max(max_error, std::abs(got - ref));
                        }
    if (max_error != 0.f)
        throw std::runtime_error(
                "numerical error=" + std::to_string(max_error));
    std::cout << "PASS spatial=" << spatial << " signed=" << signed_src
              << " mode=" << mode << " common=" << common
              << " groups=" << groups << " pointwise=" << pointwise
              << " postops=" << postops << " comp_delta=" << comp_delta
              << " zp_value=" << zp_value << " dst_type=" << int(dst_type)
              << " weights=" << weight_pattern << " neutral=" << neutral
              << " max_error=" << max_error << " impl=" << impl << '\n';
}

static void negative_cases() {
    engine eng(engine::kind::cpu, 0);
    stream strm(eng);
    auto smd = memory::desc({1, 5, 3}, dt::u8, tag::nwc);
    auto wmd = memory::desc({7, 5, 1}, dt::s8, tag::any);
    auto dmd = memory::desc({1, 7, 3}, dt::f32, tag::nwc);
    for (int bad = 0; bad < 4; ++bad) {
        primitive_attr attr;
        attr.set_input_zero_points(bad == 0 ? 4 : 5, 2);
        attr.set_output_compensations(bad == 1 ? 6 : 7, 2);
        attr.set_weights_zero_points(bad == 2 ? 6 : 7, 1);
        if (bad == 3) attr.set_zero_points_mask(DNNL_ARG_SRC, 0);
        convolution_forward::primitive_desc pd(eng,
                prop_kind::forward_inference, algorithm::convolution_direct,
                smd, wmd, dmd, {1}, {0}, {0}, {0}, attr, true);
        if (pd.get(true))
            throw std::runtime_error("invalid count/mixed API accepted");
    }
    primitive_attr attr;
    attr.set_input_zero_points(5, 2);
    attr.set_output_compensations(7, 2);
    attr.set_weights_zero_points(7, 1);
    convolution_forward::primitive_desc pd(eng, prop_kind::forward_inference,
            algorithm::convolution_direct, smd, wmd, dmd, {1}, {0}, {0}, {0},
            attr);
    memory src(smd, eng), weights(pd.weights_desc(), eng), dst(dmd, eng);
    memory izp(memory::desc({5}, dt::u8, tag::x), eng);
    memory comp(memory::desc({7}, dt::s32, tag::x), eng);
    memory wzp(memory::desc({7}, dt::f32, tag::x), eng);
    std::unordered_map<int, memory> args {{DNNL_ARG_SRC, src},
            {DNNL_ARG_WEIGHTS, weights}, {DNNL_ARG_DST, dst},
            {DNNL_ARG_ATTR_ZERO_POINTS | DNNL_ARG_SRC, izp},
            {DNNL_ARG_ATTR_ZERO_POINTS | DNNL_ARG_DST, comp},
            {DNNL_ARG_ATTR_ZERO_POINTS | DNNL_ARG_WEIGHTS, wzp}};
    for (int bad = 0; bad < 9; ++bad) {
        auto invalid = args;
        const int which = bad % 3;
        const int arg = DNNL_ARG_ATTR_ZERO_POINTS
                | (which == 0                ? DNNL_ARG_SRC
                                : which == 1 ? DNNL_ARG_DST
                                             : DNNL_ARG_WEIGHTS);
        if (bad < 3)
            invalid.erase(arg);
        else
            invalid[arg] = memory(
                    memory::desc({bad < 6 ? 1 : 7},
                            bad < 6 ? (which == 0                  ? dt::u8
                                                      : which == 1 ? dt::s32
                                                                   : dt::f32)
                                    : dt::s8,
                            tag::x),
                    eng);
        bool rejected = false;
        try {
            convolution_forward(pd).execute(strm, invalid);
            strm.wait();
        } catch (const dnnl::error &e) {
            rejected = e.status == dnnl_invalid_arguments;
        }
        if (!rejected)
            throw std::runtime_error(
                    "missing/short/wrong-type legacy buffer accepted");
    }
    std::cout << "NEGATIVE 4 invalid attributes and 9 invalid runtime buffers "
                 "rejected\n";
}

static void precision_cases() {
    engine eng(engine::kind::cpu, 0);
    stream strm(eng);
    auto smd = memory::desc({1, 1, 1}, dt::u8, tag::nwc);
    auto wmd = memory::desc({1, 1, 1}, dt::s8, tag::any);
    auto dmd = memory::desc({1, 1, 1}, dt::f32, tag::nwc);
    primitive_attr attr;
    attr.set_input_zero_points(1, 0);
    attr.set_output_compensations(1, 0);
    convolution_forward::primitive_desc pd(eng, prop_kind::forward_inference,
            algorithm::convolution_direct, smd, wmd, dmd, {1}, {0}, {0}, {0},
            attr);
    uint8_t source = 1, izp = 0;
    int8_t weight = 1;
    float dst = 0;
    memory src_mem(smd, eng, &source), dst_mem(dmd, eng, &dst);
    memory weights(pd.weights_desc(), eng);
    memory plain(memory::desc({1, 1, 1}, dt::s8, tag::oiw), eng, &weight);
    reorder(plain, weights).execute(strm, plain, weights);
    strm.wait();
    for (int32_t comp : {16777217, -16777217}) {
        convolution_forward(pd).execute(strm,
                {{DNNL_ARG_SRC, src_mem}, {DNNL_ARG_WEIGHTS, weights},
                        {DNNL_ARG_DST, dst_mem},
                        {DNNL_ARG_ATTR_ZERO_POINTS | DNNL_ARG_SRC,
                                memory(memory::desc({1}, dt::u8, tag::x), eng,
                                        &izp)},
                        {DNNL_ARG_ATTR_ZERO_POINTS | DNNL_ARG_DST,
                                memory(memory::desc({1}, dt::s32, tag::x), eng,
                                        &comp)}});
        strm.wait();
        if (!std::isfinite(dst) || dst != static_cast<float>(comp + 1))
            throw std::runtime_error("integral compensation precision lost");
    }
    std::cout << "PRECISION 2 supplied compensation cases across 2^24 passed "
                 "exactly\n";
}

static void cancellation_cases() {
    engine eng(engine::kind::cpu, 0);
    stream strm(eng);
    // Each partial GEMM is beyond f32's integer precision; cancellation
    // must happen before conversion. Odd K also exercises the reduction tail.
    const int k = 2049;
    for (bool signed_src : {false, true})
        for (dt dst_type : {dt::f32, dt::s32, dt::s8, dt::u8}) {
            auto smd = memory::desc(
                    {1, k, 1}, signed_src ? dt::s8 : dt::u8, tag::nwc);
            auto wmd = memory::desc({1, k, 1}, dt::s8, tag::any);
            auto dmd = memory::desc({1, 1, 1}, dst_type, tag::nwc);
            primitive_attr attr;
            attr.set_input_zero_points(1, 0);
            attr.set_output_compensations(1, 0);
            convolution_forward::primitive_desc pd(eng,
                    prop_kind::forward_inference, algorithm::convolution_direct,
                    smd, wmd, dmd, {1}, {0}, {0}, {0}, attr);
            const std::string impl = pd.impl_info_str();
            if (impl.find("gemm") == std::string::npos
                    || impl.find("jit") == std::string::npos)
                throw std::runtime_error("not optimized GEMM: " + impl);
            std::vector<uint8_t> source(k, signed_src ? 127 : 255);
            std::vector<int8_t> weight(k, 127);
            uint8_t izp = signed_src ? 127 : 255;
            int32_t comp = -k * int(izp) * 127 + 11;
            int32_t storage = 0;
            memory src_mem(smd, eng, source.data()),
                    dst_mem(dmd, eng, &storage);
            memory weights(pd.weights_desc(), eng);
            memory plain(memory::desc({1, k, 1}, dt::s8, tag::oiw), eng,
                    weight.data());
            reorder(plain, weights).execute(strm, plain, weights);
            strm.wait();
            convolution_forward(pd).execute(strm,
                    {{DNNL_ARG_SRC, src_mem}, {DNNL_ARG_WEIGHTS, weights},
                            {DNNL_ARG_DST, dst_mem},
                            {DNNL_ARG_ATTR_ZERO_POINTS | DNNL_ARG_SRC,
                                    memory(memory::desc({1}, dt::u8, tag::x),
                                            eng, &izp)},
                            {DNNL_ARG_ATTR_ZERO_POINTS | DNNL_ARG_DST,
                                    memory(memory::desc({1}, dt::s32, tag::x),
                                            eng, &comp)}});
            strm.wait();
            float got = dst_type == dt::f32
                    ? *reinterpret_cast<float *>(&storage)
                    : dst_type == dt::s32 ? storage
                    : dst_type == dt::s8
                    ? *reinterpret_cast<int8_t *>(&storage)
                    : *reinterpret_cast<uint8_t *>(&storage);
            if (!std::isfinite(got) || got != 11.f)
                throw std::runtime_error("2^24 cancellation error="
                        + std::to_string(got - 11.f));
            std::cout << "CANCELLATION signed=" << signed_src
                      << " dst_type=" << int(dst_type) << " got=" << got
                      << " impl=" << impl << '\n';
        }
}

static void packed_descriptor_case() {
    engine eng(engine::kind::cpu, 0);
    auto smd = memory::desc({1, 5, 3}, dt::s8, tag::nwc);
    auto wmd = memory::desc({7, 5, 1}, dt::s8, tag::any);
    auto dmd = memory::desc({1, 7, 3}, dt::f32, tag::nwc);
    convolution_forward::primitive_desc upstream(eng,
            prop_kind::forward_inference, algorithm::convolution_direct, smd,
            wmd, dmd, {1}, {0}, {0}, {0}, primitive_attr());
    while (std::string(upstream.impl_info_str()).find("gemm")
            == std::string::npos)
        if (!upstream.next_impl())
            throw std::runtime_error("missing upstream GEMM descriptor");
    primitive_attr attr;
    attr.set_input_zero_points(5, 2);
    attr.set_output_compensations(7, 2);
    convolution_forward::primitive_desc legacy(eng,
            prop_kind::forward_inference, algorithm::convolution_direct, smd,
            wmd, dmd, {1}, {0}, {0}, {0}, attr);
    if (upstream.weights_desc() != legacy.weights_desc()) {
        convolution_forward::primitive_desc incompatible(eng,
                prop_kind::forward_inference, algorithm::convolution_direct,
                smd, upstream.weights_desc(), dmd, {1}, {0}, {0}, {0}, attr,
                true);
        if (incompatible.get(true))
            throw std::runtime_error("already half-scaled weights accepted");
        std::cout << "PACKED half-scaled upstream weights rejected\n";
    } else {
        std::cout << "PACKED upstream weights already unscaled\n";
    }
}

int main(int argc, char **argv) {
#if DNNL_CPU_RUNTIME == DNNL_RUNTIME_TBB
    tbb::global_control limit(tbb::global_control::max_allowed_parallelism, 4);
#elif DNNL_CPU_RUNTIME == DNNL_RUNTIME_THREADPOOL
    if (dnnl_threadpool_interop_set_max_concurrency(4) != dnnl_success)
        return 1;
#endif
    try {
        if (argc == 2 && std::string(argv[1]) == "--odd")
            weight_pattern = 1;
        else if (argc == 2 && std::string(argv[1]) == "--fullrange")
            weight_pattern = 2;
        else if (argc != 1)
            throw std::runtime_error(
                    "usage: test_legacy_conv_zp [--odd|--fullrange]");
        int count = 0;
        for (int spatial : {1, 2, 3})
            for (bool signed_src : {false, true})
                for (int mode : {1, 2, 3})
                    for (bool common : {false, true})
                        for (int groups : {1, 2})
                            for (bool pointwise : {false, true})
                                for (bool postops : {false, true})
                                    for (dt dst_type : {dt::f32, dt::s32,
                                                 dt::s8, dt::u8}) {
                                        run_case(spatial, signed_src, mode,
                                                common, groups, pointwise,
                                                postops, mode & 1 ? 11 : 0,
                                                dst_type);
                                        ++count;
                                    }
        for (int zp_value : {127, 128, 255})
            for (int spatial : {1, 2, 3})
                for (int mode : {1, 3})
                    for (bool common : {false, true})
                        for (int groups : {1, 2})
                            for (bool postops : {false, true})
                                for (dt dst_type :
                                        {dt::f32, dt::s32, dt::s8, dt::u8}) {
                                    run_case(spatial, true, mode, common,
                                            groups, false, postops, 11,
                                            dst_type, zp_value);
                                    ++count;
                                }
        std::cout << "SUMMARY " << count
                  << " cases passed exactly weights=" << weight_pattern << '\n';
        // Neutral source, including fully padded output points, must honor
        // the caller's +11 for odd and full-range weights, in both API modes.
        int neutral_count = 0;
        for (int pattern : {1, 2}) {
            weight_pattern = pattern;
            for (bool signed_src : {false, true})
                for (int spatial : {1, 2, 3})
                    for (int mode : {1, 3})
                        for (dt dst_type : {dt::f32, dt::s32, dt::s8, dt::u8}) {
                            run_case(spatial, signed_src, mode, false, 2, false,
                                    false, 11, dst_type, signed_src ? 127 : 255,
                                    true);
                            ++neutral_count;
                        }
        }
        std::cout << "NEUTRAL " << neutral_count << " cases passed exactly\n";
        negative_cases();
        precision_cases();
        cancellation_cases();
        packed_descriptor_case();
        return 0;
    } catch (const dnnl::error &e) {
        std::cerr << "DNNL ERROR status=" << e.status << " " << e.what()
                  << '\n';
    } catch (const std::exception &e) {
        std::cerr << "ERROR " << e.what() << '\n';
    }
    return 1;
}
