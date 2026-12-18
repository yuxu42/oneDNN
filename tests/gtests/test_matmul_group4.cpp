// Copyright 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
// Independent double-precision oracle for the bounded reference-only K-group 4
// contract. Also buildable standalone with -DDNNL_GROUP4_STANDALONE.
#include "oneapi/dnnl/dnnl.hpp"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <unordered_map>
#include <vector>
#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif
#ifndef DNNL_GROUP4_STANDALONE
#include "gtest/gtest.h"
#endif
namespace {
using namespace dnnl;
using dt = memory::data_type;
struct guarded_buffer {
    void *base = nullptr;
    size_t total = 0;
    uint8_t *p = nullptr;
    std::vector<uint8_t> storage;
    explicit guarded_buffer(size_t n) {
        if (!n)
            throw std::runtime_error("zero-size guard buffer");
#if defined(__linux__)
        size_t page = sysconf(_SC_PAGESIZE);
        size_t data = (n + page - 1) / page * page;
        total = data + page;
        base = mmap(nullptr, total, PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (base == MAP_FAILED)
            throw std::runtime_error("mmap");
        if (mprotect(static_cast<char *>(base) + data, page, PROT_NONE))
            throw std::runtime_error("mprotect");
        p = static_cast<uint8_t *>(base) + data - n;
#else
        storage.resize(n);
        p = storage.data();
#endif
        std::memset(p, 0, n);
    }
    ~guarded_buffer() {
#if defined(__linux__)
        munmap(base, total);
#endif
    }
};
uint16_t half(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if (f == 0)
        return 0;
    return ((u >> 16) & 0x8000) | ((((u >> 23) & 255) - 112) << 10) |
           ((u >> 13) & 1023);
}
void store(uint8_t *p, size_t i, dt type, float f) {
    if (type == dt::f32)
        std::memcpy(p + i * 4, &f, 4);
    else {
        uint32_t u;
        std::memcpy(&u, &f, 4);
        uint16_t v = type == dt::bf16 ? u >> 16 : half(f);
        std::memcpy(p + i * 2, &v, 2);
    }
}
int run_numeric() {
    engine e(engine::kind::cpu, 0);
    stream s(e);
    int count = 0;
    size_t nonzero = 0, outputs = 0;
    double maxerr = 0;
    for (dt src : {dt::f32, dt::bf16, dt::f16})
        for (dt wei : {dt::u8, dt::s8, dt::u4, dt::s4})
            for (dt scale : {dt::f32, dt::f16})
                for (dt zpdt : {dt::s32, dt::u8})
                    for (int m : {1, 8, 16, 64, 128, 512})
                        for (int n : {2, 32})
                            for (int rank : {2, 3})
                                for (bool trans : {false, true}) {
                                    auto tag = rank == 2
                                                   ? memory::format_tag::ab
                                                   : memory::format_tag::abc;
                                    auto wtag =
                                        trans ? (rank == 2
                                                     ? memory::format_tag::ba
                                                     : memory::format_tag::acb)
                                              : tag;
                                    memory::dims ad =
                                        rank == 2 ? memory::dims{m, 16}
                                                  : memory::dims{1, m, 16};
                                    memory::dims wd =
                                        rank == 2 ? memory::dims{16, n}
                                                  : memory::dims{1, 16, n};
                                    memory::dims cd =
                                        rank == 2 ? memory::dims{m, n}
                                                  : memory::dims{1, m, n};
                                    memory::dims bd(rank, 1);
                                    bd.back() = n;
                                    memory::desc am(ad, src, tag),
                                        wm(wd, wei, wtag), cm(cd, dt::f32, tag),
                                        bm(bd, dt::f32, tag);
                                    primitive_attr attr;
                                    attr.set_fpmath_mode(src == dt::bf16 ? fpmath_mode::bf16
                                            : src == dt::f16 ? fpmath_mode::f16
                                                             : fpmath_mode::strict, true);
                                    int mask =
                                        (1 << (rank - 2)) | (1 << (rank - 1));
                                    // Exercise the full unit-batch mask as well
                                    // as the last-two-axis mask.
                                    if (rank == 3 && trans)
                                        mask |= 1;
                                    attr.set_scales(DNNL_ARG_WEIGHTS, mask,
                                                    {4, 1}, scale);
                                    attr.set_zero_points(DNNL_ARG_WEIGHTS, mask,
                                                         {4, 1}, zpdt);
                                    post_ops po;
                                    po.append_eltwise(algorithm::eltwise_relu,
                                                      0, 0);
                                    attr.set_post_ops(po);
                                    matmul::primitive_desc pd(e, am, wm, bm, cm,
                                                              attr);
                                    if (std::string(pd.impl_info_str()) !=
                                        "ref:any")
                                        throw std::runtime_error(
                                            "not reference fallback");
                                    // ref:any does not expose static
                                    // quantization exec_arg_md; construct the
                                    // public contiguous runtime entries
                                    // explicitly from K/group and N.
                                    memory::desc sm({4, n}, scale,
                                                    memory::format_tag::ab);
                                    memory::desc zm({4, n}, zpdt,
                                                    memory::format_tag::ab);
                                    guarded_buffer a(am.get_size()),
                                        w(wm.get_size()), c(cm.get_size()),
                                        b(bm.get_size()), sc(sm.get_size()),
                                        zp(zm.get_size());
                                    std::vector<float> af(m * 16), sf(4 * n);
                                    std::vector<int> q(16 * n), z(4 * n);
                                    bool nibble =
                                        wei == dt::u4 || wei == dt::s4;
                                    bool sign = wei == dt::s4 || wei == dt::s8;
                                    for (int i = 0; i < m * 16; i++) {
                                        af[i] = (i % 13 - 6) * .125f;
                                        store(a.p, i, src, af[i]);
                                    }
                                    for (int k = 0; k < 16; k++)
                                        for (int j = 0; j < n; j++) {
                                            size_t i =
                                                trans ? j * 16 + k : k * n + j;
                                            int v =
                                                (k * 7 + j * 3 + k / 4) % 16;
                                            q[k * n + j] = sign ? v - 8 : v;
                                            unsigned raw =
                                                unsigned(q[k * n + j]) &
                                                (nibble ? 15 : 255);
                                            if (nibble)
                                                w.p[i / 2] |= raw
                                                              << (4 * (i % 2));
                                            else
                                                w.p[i] = raw;
                                        }
                                    for (int i = 0; i < 4 * n; i++) {
                                        sf[i] = std::ldexp(1.f, -1 - i % 4);
                                        store(sc.p, i, scale, sf[i]);
                                        z[i] = (i * 5 + 3) % 7;
                                        if (zpdt == dt::s32) {
                                            int32_t v = z[i];
                                            std::memcpy(zp.p + i * 4, &v, 4);
                                        } else
                                            zp.p[i] = z[i];
                                    }
                                    for (int j = 0; j < n; j++)
                                        store(b.p, j, dt::f32, (j % 5) * .25f);
                                    memory aa(am, e, a.p), ww(wm, e, w.p),
                                        cc(cm, e, c.p), bb(bm, e, b.p),
                                        ss(sm, e, sc.p), zz(zm, e, zp.p);
                                    auto args = std::unordered_map<int, memory>{
                                        {DNNL_ARG_SRC, aa},
                                        {DNNL_ARG_WEIGHTS, ww},
                                        {DNNL_ARG_DST, cc},
                                        {DNNL_ARG_BIAS, bb},
                                        {DNNL_ARG_ATTR_SCALES |
                                             DNNL_ARG_WEIGHTS,
                                         ss},
                                        {DNNL_ARG_ATTR_ZERO_POINTS |
                                             DNNL_ARG_WEIGHTS,
                                         zz}};
                                    matmul prim(pd);
                                    for (int repeat = 0; repeat < 2; repeat++) {
                                        prim.execute(s, args);
                                        s.wait();
                                        for (int r = 0; r < m; r++)
                                            for (int j = 0; j < n; j++) {
                                                double ref = (j % 5) * .25;
                                                for (int k = 0; k < 16; k++)
                                                    ref +=
                                                        double(af[r * 16 + k]) *
                                                        (q[k * n + j] -
                                                         z[k / 4 * n + j]) *
                                                        sf[k / 4 * n + j];
                                                ref = std::max(0., ref);
                                                float got;
                                                std::memcpy(
                                                    &got, c.p + (r * n + j) * 4,
                                                    4);
                                                maxerr = std::max(
                                                    maxerr,
                                                    std::abs(got - ref));
                                                outputs++;
                                                nonzero += ref != 0;
                                                if (std::abs(got - ref) > 1.e-6)
                                                    throw std::runtime_error(
                                                        "independent double "
                                                        "mismatch");
                                            }
                                    }
                                    count++;
                                }
    if (!nonzero)
        throw std::runtime_error("trivial all-zero oracle");
    std::cout << "GROUP4 independent protected-memory cases=" << count
              << " repeats=2 nonzero=" << nonzero << "/" << outputs
              << " maxerr=" << maxerr << " PASS\n";
    return count;
}
int run_admission() {
    engine e(engine::kind::cpu, 0);
    int count = 0;
    auto check = [&](int m, int k, int n, int batch, dt src, dt wei, dt scale,
                     dt zpdt, int sg, int zg, int ng, bool expected) {
        int rank = batch == 0 ? 2 : 3;
        auto tag = rank == 2 ? memory::format_tag::ab : memory::format_tag::abc;
        memory::dims ad =
            rank == 2 ? memory::dims{m, k} : memory::dims{batch, m, k};
        memory::dims wd =
            rank == 2 ? memory::dims{k, n} : memory::dims{batch, k, n};
        memory::dims cd =
            rank == 2 ? memory::dims{m, n} : memory::dims{batch, m, n};
        primitive_attr attr;
        attr.set_fpmath_mode(fpmath_mode::bf16, true);
        int mask = (1 << (rank - 2)) | (1 << (rank - 1));
        attr.set_scales(DNNL_ARG_WEIGHTS, mask, {sg, ng}, scale);
        if (zg)
            attr.set_zero_points(DNNL_ARG_WEIGHTS, mask, {zg, 1}, zpdt);
        bool admitted = false;
        try {
            matmul::primitive_desc pd(e, memory::desc(ad, src, tag),
                                      memory::desc(wd, wei, tag),
                                      memory::desc(cd, dt::f32, tag), attr);
            admitted = true;
        } catch (const error &ex) {
            if (ex.status != dnnl_unimplemented &&
                ex.status != dnnl_invalid_arguments)
                throw;
        }
        if (admitted != expected)
            throw std::runtime_error("admission boundary changed");
        count++;
    };
    check(16, 16, 32, 0, dt::bf16, dt::u4, dt::f32, dt::u8, 4, 4, 1, true);
    check(1, 16, 2, 1, dt::f32, dt::s4, dt::f16, dt::s32, 4, 0, 1, true);
    // Shape limits, unsupported precision and mismatched quantization entries.
    check(2, 16, 32, 0, dt::bf16, dt::u4, dt::f32, dt::u8, 4, 4, 1, true);
    check(32, 16, 32, 0, dt::bf16, dt::u4, dt::f32, dt::u8, 4, 4, 1, true);
    check(16, 32, 32, 0, dt::bf16, dt::u4, dt::f32, dt::u8, 4, 4, 1, false);
    check(16, 16, 4, 0, dt::bf16, dt::u4, dt::f32, dt::u8, 4, 4, 1, false);
    check(16, 16, 32, 2, dt::bf16, dt::u4, dt::f32, dt::u8, 4, 4, 1, false);
    check(16, 16, 32, 0, dt::s8, dt::u4, dt::f32, dt::u8, 4, 4, 1, false);
    for (dt wei : {dt::u2, dt::u3})
        check(16, 16, 32, 0, dt::bf16, wei, dt::f32, dt::u8, 4, 4, 1, false);
    check(16, 16, 32, 0, dt::bf16, dt::u4, dt::bf16, dt::u8, 4, 4, 1, false);
    check(16, 16, 32, 0, dt::bf16, dt::u4, dt::f32, dt::u4, 4, 4, 1, false);
    check(16, 16, 32, 0, dt::bf16, dt::u4, dt::f32, dt::u8, 4, 8, 1, false);
    check(16, 16, 32, 0, dt::bf16, dt::u4, dt::f32, dt::u8, 4, 16, 1, false);
    check(16, 16, 32, 0, dt::bf16, dt::u4, dt::f32, dt::u8, 4, 4, 2, false);
    for (int group : {2, 8})
        check(16, 16, 32, 0, dt::bf16, dt::u4, dt::f32, dt::u8, group, group, 1,
              false);
    // Existing group16 and full-K admission remains unchanged for larger
    // shapes.
    check(32, 32, 64, 0, dt::bf16, dt::u4, dt::f32, dt::u8, 16, 16, 1, true);
    check(32, 512, 64, 0, dt::bf16, dt::u4, dt::f32, dt::u8, 512, 512, 1, true);
    primitive_attr attr;
    attr.set_fpmath_mode(fpmath_mode::bf16, true);
    attr.set_scales(DNNL_ARG_WEIGHTS, 3, {4, 1}, dt::f32);
    attr.set_zero_points(DNNL_ARG_WEIGHTS, 3, {4, 1}, dt::u8);
    auto am = memory::desc({16, 16}, dt::bf16, memory::format_tag::ab);
    auto cm = memory::desc({16, 32}, dt::f32, memory::format_tag::ab);
    for (auto wm :
         {memory::desc({16, 32}, dt::u4, memory::format_tag::AB16a16b),
          memory::desc({16, 32}, dt::u4, memory::dims{34, 1}),
          memory::desc({18, 32}, dt::u4, memory::format_tag::ab)
              .submemory_desc({16, 32}, {1, 0})}) {
        bool admitted = false;
        try {
            matmul::primitive_desc pd(e, am, wm, cm, attr);
            admitted = true;
        } catch (const error &ex) {
            if (ex.status != dnnl_unimplemented &&
                ex.status != dnnl_invalid_arguments)
                throw;
        }
        if (admitted)
            throw std::runtime_error("unsupported layout admitted");
        count++;
    }
    // Byte-rounded density is insufficient for sub-byte weights: these
    // overlapping strides occupy the same 16 bytes as a dense 16x2 tensor.
    bool admitted = false;
    try {
        matmul::primitive_desc pd(e, am,
                memory::desc({16, 2}, dt::u4, memory::dims {2, 0}),
                memory::desc({16, 2}, dt::f32, memory::format_tag::ab), attr);
        admitted = true;
    } catch (const error &ex) {
        if (ex.status != dnnl_unimplemented
                && ex.status != dnnl_invalid_arguments) throw;
    }
    if (admitted) throw std::runtime_error("byte-rounded overlap admitted");
    count++;
    std::cout << "GROUP4 admission cases=" << count << " PASS\n";
    return count;
}
} // namespace
#ifdef DNNL_GROUP4_STANDALONE
int main() {
    try {
        run_admission();
        run_numeric();
        return 0;
    } catch (const std::exception &ex) {
        std::cerr << ex.what() << '\n';
        return 1;
    }
}
#else
#if DNNL_CPU_RUNTIME != DNNL_RUNTIME_NONE
TEST(matmul_group4, IndependentProtectedMemory) {
    EXPECT_EQ(run_numeric(), 2304);
}
TEST(matmul_group4, AdmissionBoundaries) { EXPECT_EQ(run_admission(), 23); }
#endif
#endif
