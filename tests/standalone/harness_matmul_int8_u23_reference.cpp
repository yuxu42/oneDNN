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

// [FORK] Standalone independent INT8-source u2/u3 correctness control.
// Build against the private oneDNN library, not as a benchdnn input batch.
// Default covers a bounded smoke set. Pass "full" for the complete shape grid.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>
#include "oneapi/dnnl/dnnl.hpp"
#include <sys/mman.h>
using namespace dnnl;
using dt = memory::data_type;
struct Guard {
    void *base;
    size_t total;
    uint8_t *p;
    explicit Guard(size_t bytes) {
        const size_t page = sysconf(_SC_PAGESIZE);
        const size_t data = (bytes + page - 1) / page * page;
        total = data + page;
        base = mmap(nullptr, total, PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (base == MAP_FAILED) throw std::runtime_error("mmap");
        if (mprotect(static_cast<char *>(base) + data, page, PROT_NONE))
            throw std::runtime_error("mprotect");
        p = static_cast<uint8_t *>(base) + data - bytes;
        std::memset(p, 0, bytes);
    }
    ~Guard() { munmap(base, total); }
};
// Intentionally bit-at-a-time; independent of the kernel's byte decoder.
static void pack(uint8_t *p, size_t i, int bits, int value) {
    for (int bit = 0; bit < bits; ++bit)
        p[(i * bits + bit) / 8] |= ((value >> bit) & 1)
                << ((i * bits + bit) % 8);
}
static int unpack(const uint8_t *p, size_t i, int bits) {
    int value = 0;
    for (int bit = 0; bit < bits; ++bit)
        value |= ((p[(i * bits + bit) / 8] >> ((i * bits + bit) % 8)) & 1)
                << bit;
    return value;
}
int main(int argc, char **argv) {
    engine e(engine::kind::cpu, 0);
    stream s(e);
    const bool full = argc > 1 && std::string(argv[1]) == "full";
    int pass = 0, fallback = 0, fail = 0, unsupported = 0;
    // Full grid covers every requested M/K/N and both sources/group sizes.
    // ZP mode, transpose and batch mode rotate through the grid to bound work.
    for (int bits : {2, 3})
        for (dt srcdt : {dt::s8, dt::u8})
            for (int g : {32, 64, 128})
                for (int m : {1, 16, 128})
                    for (int k : {128, 256, 640})
                        for (int n : {2, 17, 90, 123, 256}) {
                            if (!full
                                    && !((m == 1 && k == 128 && n == 2)
                                            || (m == 16 && k == 256 && n == 17)
                                            || (m == 128 && k == 640
                                                    && n == 123)))
                                continue;
                            const int mode = (m + k / 128 + n + g / 32) % 3;
                            const int batches = ((n + g / 32) % 2) + 1;
                            const bool trans = (n + k / 128) % 2;
                            const bool batch_attr = batches == 2 && (g == 64);
                            const int rank = batches == 1 ? 2 : 3;
                            const auto tag = rank == 2
                                    ? memory::format_tag::ab
                                    : memory::format_tag::abc;
                            const auto wtag = !trans ? tag
                                    : rank == 2      ? memory::format_tag::ba
                                                     : memory::format_tag::acb;
                            memory::dims ad = rank == 2
                                    ? memory::dims {m, k}
                                    : memory::dims {batches, m, k};
                            memory::dims wd = rank == 2
                                    ? memory::dims {k, n}
                                    : memory::dims {batches, k, n};
                            memory::dims cd = rank == 2
                                    ? memory::dims {m, n}
                                    : memory::dims {batches, m, n};
                            const int mk
                                    = (1 << (rank - 2)) | (1 << (rank - 1));
                            const int bmask = batch_attr ? 1 : 0;
                            const int zmask = mode == 0 ? 0
                                    : mode == 1         ? 1 << (rank - 1)
                                                        : mk | bmask;
                            const int ng = k / 128;
                            const int zcount = mode == 0 ? 1
                                    : mode == 1
                                    ? n
                                    : ng * n * (batch_attr ? batches : 1);
                            const int scount
                                    = ng * n * (batch_attr ? batches : 1);
                            const int acount
                                    = m * (k / g) * (batch_attr ? batches : 1);
                            try {
                                primitive_attr attr;
                                attr.set_scales(DNNL_ARG_SRC, mk | bmask,
                                        {1, g}, dt::f32);
                                attr.set_scales(DNNL_ARG_WEIGHTS, mk | bmask,
                                        {128, 1}, dt::f32);
                                attr.set_zero_points(DNNL_ARG_WEIGHTS, zmask,
                                        mode == 2 ? memory::dims {128, 1}
                                                  : memory::dims {},
                                        dt::u8);
                                attr.set_zero_points(
                                        DNNL_ARG_SRC, 0, {}, srcdt);
                                memory::desc am(ad, srcdt, tag),
                                        wm(wd, bits == 2 ? dt::u2 : dt::u3,
                                                wtag),
                                        um(wd, dt::u8, wtag),
                                        cm(cd, dt::f32, tag);
                                matmul::primitive_desc pd(e, am, wm, cm, attr);
                                matmul::primitive_desc up(e, am, um, cm, attr);
                                const size_t elems
                                        = static_cast<size_t>(batches) * k * n;
                                const size_t bytes = bits == 3
                                        ? ((elems + 7) / 8) * 3
                                        : (elems * bits + 7) / 8;
                                if (wm.get_size() != bytes
                                        || pd.weights_desc().get_data_type()
                                                != (bits == 2 ? dt::u2
                                                              : dt::u3))
                                    throw std::runtime_error(
                                            "public packed descriptor changed");
                                Guard packed(bytes);
                                std::vector<uint8_t> weights(elems),
                                        source(batches * m * k), zp(zcount);
                                std::vector<float> as(acount), ws(scount),
                                        c(batches * m * n), u(c.size());
                                const uint8_t azp = 3;
                                uint32_t state
                                        = 0x92a1 + bits * 37 + n * 11 + g;
                                auto rng = [&]() {
                                    state = state * 1664525u + 1013904223u;
                                    return state >> 16;
                                };
                                for (size_t i = 0; i < elems; ++i) {
                                    weights[i] = rng() & ((1 << bits) - 1);
                                    pack(packed.p, i, bits, weights[i]);
                                }
                                for (auto &v : source) {
                                    const int q = srcdt == dt::s8
                                            ? int(rng() % 31) - 15
                                            : int(rng() % 31) + 1;
                                    v = static_cast<uint8_t>(q);
                                }
                                for (auto &v : zp)
                                    v = 1 + rng() % ((1 << bits) - 1);
                                for (size_t i = 0; i < as.size(); ++i)
                                    as[i] = std::ldexp(1.f, -3 - i % 3);
                                for (size_t i = 0; i < ws.size(); ++i)
                                    ws[i] = std::ldexp(1.f, -2 - i % 3);
                                auto run = [&](const matmul::primitive_desc &p,
                                                   const memory::desc &w,
                                                   void *wp,
                                                   std::vector<float> &out) {
                                    auto qmem = [&](int arg, void *data) {
                                        return memory(
                                                p.query_md(query::exec_arg_md,
                                                        arg),
                                                e, data);
                                    };
                                    matmul(p).execute(s,
                                            {{DNNL_ARG_SRC,
                                                     memory(am, e,
                                                             source.data())},
                                                    {DNNL_ARG_WEIGHTS,
                                                            memory(w, e, wp)},
                                                    {DNNL_ARG_DST,
                                                            memory(cm, e,
                                                                    out.data())},
                                                    {DNNL_ARG_ATTR_SCALES
                                                                    | DNNL_ARG_SRC,
                                                            qmem(DNNL_ARG_ATTR_SCALES
                                                                            | DNNL_ARG_SRC,
                                                                    as.data())},
                                                    {DNNL_ARG_ATTR_SCALES
                                                                    | DNNL_ARG_WEIGHTS,
                                                            qmem(DNNL_ARG_ATTR_SCALES
                                                                            | DNNL_ARG_WEIGHTS,
                                                                    ws.data())},
                                                    {DNNL_ARG_ATTR_ZERO_POINTS
                                                                    | DNNL_ARG_SRC,
                                                            qmem(DNNL_ARG_ATTR_ZERO_POINTS
                                                                            | DNNL_ARG_SRC,
                                                                    const_cast<
                                                                            uint8_t *>(
                                                                            &azp))},
                                                    {DNNL_ARG_ATTR_ZERO_POINTS
                                                                    | DNNL_ARG_WEIGHTS,
                                                            qmem(DNNL_ARG_ATTR_ZERO_POINTS
                                                                            | DNNL_ARG_WEIGHTS,
                                                                    zp.data())}});
                                    s.wait();
                                };
                                run(pd, wm, packed.p, c);
                                run(up, um, weights.data(), u);
                                double maxerr = 0, parity = 0;
                                int mismatch = 0, nonzero = 0;
                                for (int b = 0; b < batches; ++b)
                                    for (int row = 0; row < m; ++row)
                                        for (int col = 0; col < n; ++col) {
                                            double ref = 0;
                                            for (int j = 0; j < k; ++j) {
                                                const size_t wi
                                                        = static_cast<size_t>(b)
                                                                * k * n
                                                        + (trans ? col * k + j
                                                                 : j * n + col);
                                                const int ai
                                                        = (batch_attr ? b * m * (k / g)
                                                                      : 0)
                                                        + row * (k / g) + j / g;
                                                const int si
                                                        = (batch_attr ? b * ng * n
                                                                      : 0)
                                                        + (j / 128) * n + col;
                                                const int zi = mode == 0 ? 0
                                                        : mode == 1      ? col
                                                                         : si;
                                                const auto raw
                                                        = source[(b * m + row)
                                                                        * k
                                                                + j];
                                                const int a = srcdt == dt::s8
                                                        ? static_cast<int8_t>(
                                                                  raw)
                                                        : raw;
                                                ref += double(a - azp) * as[ai]
                                                        * (unpack(packed.p, wi,
                                                                   bits)
                                                                - zp[zi])
                                                        * ws[si];
                                            }
                                            const size_t ci
                                                    = (b * m + row) * n + col;
                                            const double err
                                                    = std::abs(c[ci] - ref);
                                            maxerr = std::max(maxerr, err);
                                            parity = std::max(parity,
                                                    double(std::abs(
                                                            c[ci] - u[ci])));
                                            mismatch += err > 1e-4
                                                    || std::abs(u[ci] - ref)
                                                            > 1e-4;
                                            nonzero += ref != 0;
                                        }
                                const bool optimized
                                        = std::string(pd.impl_info_str())
                                                  .find("brg")
                                        != std::string::npos;
                                // Preserve the existing AMX small-shape heuristic. Accept a
                                // fallback only when expanded u8 selects the same reference
                                // implementation and the exact existing small-shape gate applies.
                                const bool expected_fallback = !optimized
                                        && rank == 2
                                        && ((m == 1 && k == 256)
                                                || (m <= 32 && m * n <= 256))
                                        && std::string(pd.impl_info_str())
                                                == "ref_int8:any"
                                        && std::string(up.impl_info_str())
                                                == "ref_int8:any";
                                const bool ok = !mismatch && !parity && nonzero
                                        && (optimized || expected_fallback);
                                std::cout << (!ok           ? "FAIL"
                                                : optimized ? "PASS"
                                                            : "FALLBACK")
                                          << " bits=" << bits << " src="
                                          << (srcdt == dt::s8 ? "s8" : "u8")
                                          << " M=" << m << " K=" << k
                                          << " N=" << n << " B=" << batches
                                          << " g=" << g << " zp_mode=" << mode
                                          << " trans=" << trans
                                          << " batch_attr=" << batch_attr
                                          << " impl=" << pd.impl_info_str()
                                          << " expanded_impl="
                                          << up.impl_info_str()
                                          << " maxerr=" << maxerr
                                          << " parity=" << parity
                                          << " mismatch=" << mismatch
                                          << " nonzero=" << nonzero << '\n';
                                if (!ok)
                                    ++fail;
                                else if (optimized)
                                    ++pass;
                                else
                                    ++fallback;
                            } catch (const error &ex) {
                                ++unsupported;
                                std::cout << "UNSUPPORTED bits=" << bits
                                          << " M=" << m << " K=" << k
                                          << " N=" << n << " g=" << g
                                          << " status=" << ex.status << '\n';
                            }
                        }
    std::cout << "TOTAL pass=" << pass << " fallback=" << fallback
              << " fail=" << fail << " unsupported=" << unsupported << '\n';
    return fail || unsupported ? 1 : 0;
}
