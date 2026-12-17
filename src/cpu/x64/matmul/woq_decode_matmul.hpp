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
#ifndef CPU_X64_MATMUL_WOQ_DECODE_MATMUL_HPP
#define CPU_X64_MATMUL_WOQ_DECODE_MATMUL_HPP
#include "cpu/matmul/cpu_matmul_pd.hpp"
#include "cpu/primitive_attr_postops.hpp"
namespace dnnl {
namespace impl {
namespace cpu {
namespace x64 {
namespace matmul {
// Small-M weights-only matmul. B remains compressed throughout execution.
struct woq_decode_matmul_t : public primitive_t {
    struct pd_t : public cpu::matmul::cpu_matmul_pd_t {
        using cpu::matmul::cpu_matmul_pd_t::cpu_matmul_pd_t;
        DECLARE_COMMON_PD_T("woq_decode:avx512_core_bf16", woq_decode_matmul_t);
        status_t init(const engine_t *engine);
        dim_t M = 0, N = 0, K = 0, group_k = 0;
        bool grouped_math = false;
        bool fma_math = false;
    };
    woq_decode_matmul_t(const pd_t *p) : primitive_t(p) {}
    status_t init(engine_t *engine) override {
        post_ops_.reset(new ref_post_ops_t(pd()->attr()->post_ops_));
        return post_ops_->init(pd()->dst_md());
    }
    status_t execute(const exec_ctx_t &ctx) const override;

private:
    const pd_t *pd() const {
        return static_cast<const pd_t *>(primitive_t::pd().get());
    }
    std::unique_ptr<ref_post_ops_t> post_ops_;
};
} // namespace matmul
} // namespace x64
} // namespace cpu
} // namespace impl
} // namespace dnnl
#endif
