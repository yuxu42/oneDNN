/*******************************************************************************
* Copyright 2020 Intel Corporation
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
#include <cassert>
#include <iterator>
#include <map>
#include <set>
#include <type_traits>
#include <vector>
#include "common/verbose.hpp"
#include "cpu/x64/injectors/jit_uni_postops_injector.hpp"

namespace dnnl {
namespace impl {
namespace cpu {
namespace x64 {
namespace injector {

#define VCHECK_PO_INJ_BOOL(cond, msg) \
    VCONDCHECK(primitive, create, check, postops_injector, cond, false, msg);

int aux_vec_count(const post_ops_t &post_ops, cpu_isa_t isa, bool is_fwd,
        aux_vecs_t which) {
    int res = 0;
    for (int i = 0; i < post_ops.len(); i++) {
        const auto &post_op = post_ops.entry_[i];
        if (post_op.is_eltwise()) {
            // The count doesn't depend on the vector width, thus, the `Vmm`
            // argument is arbitrary.
            res = nstl::max(res,
                    jit_uni_eltwise_injector_t<Xbyak::Zmm>::aux_vecs_count(isa,
                            post_op.eltwise.alg, is_fwd,
                            post_op.eltwise.alpha));
        }
        else if (which == aux_vecs_t::all
                && (post_op.is_like_binary() || post_op.is_sum(false, false))) {
            res = nstl::max(res, 1);
        }
    }
    return res;
}

template <typename Vmm>
jit_uni_postops_injector_t<Vmm>::jit_uni_postops_injector_t(
        jit_generator_t *host, const post_ops_t &post_ops,
        const binary_injector::static_params_t &binary_static_params,
        const eltwise_injector::static_params_t &eltwise_static_params,
        const quantization_injector::static_params_t &quantization_static_params,
        bool inject_sum)
    : post_ops_(post_ops)
    , host_(host)
    , binary_injector_(nullptr)
    , inject_sum_(inject_sum)
    , dst_d_(binary_static_params.rhs_arg_static_params.dst_d)
    , is_fwd_(eltwise_static_params.is_fwd) {

    const auto &esp = eltwise_static_params;
    const auto &qsp = quantization_static_params;
    bool is_like_binary = false;
    bool is_eltwise = false;
    bool is_sum = false;

    for (int i = 0; i < post_ops.len(); i++) {
        const auto &post_op = post_ops.entry_[i];
        if (post_op.is_eltwise()) {
            is_eltwise = true;
            // Note: `dt` argument for eltwise injector is not propagated from
            // the top-level constructor due to lack of use cases till this
            // moment. Once the use case show up, add the argument to the
            // top-level ctor and propagate its value.
            alg_to_eltwise_injector_.emplace(i,
                    jit_uni_eltwise_injector_t<Vmm>(host_, post_op.eltwise,
                            data_type::f32, esp.save_state, esp.p_table_,
                            esp.k_mask_, esp.is_fwd, esp.use_dst,
                            esp.preserve_vmm, esp.preserve_p_table));
        } else if (post_op.is_like_binary()) {
            is_like_binary = true;
        } else if (post_op.is_sum(false, false)) {
            is_sum = true;
        } else if (post_op.is_depthwise()) {
            depthwise_injectors_.emplace_back(
                    new jit_uni_depthwise_injector_f32<Vmm>(host, post_op));
        } else if (post_op.is_quantization()) {
            quantization_injectors_.emplace_back(
                    new jit_uni_quantization_injector_f32<Vmm>(host, post_op,
                            Vmm(qsp.vmm_d_weights_idx),
                            Vmm(qsp.vmm_d_bias_idx), qsp.reg_d_weights,
                            qsp.reg_d_bias));
        }
    }

    if (is_superset(host->max_cpu_isa(), avx512_core) && is_eltwise
            && is_like_binary
            && binary_static_params.rhs_arg_static_params.tail_size)
        assert(eltwise_static_params.k_mask_
                != binary_static_params.rhs_arg_static_params.tail_opmask &&
                "Binary and prelu tail opmask should be different than eltwise \
                injector opmask. Otherwise eltwise injector will overwrite \
                binary tail opmask.");

    // The sum injector reads the previous value through the binary injector's
    // load path so the binary injector is created for a sum-only chain as well.
    if (is_like_binary || is_sum)
        binary_injector_ = utils::make_unique<
                binary_injector::jit_uni_binary_injector_t<Vmm>>(
                host, binary_static_params);

    // Build one sum injector per sum post-op when the caller asked for it.
    if (is_sum && inject_sum_) {
        const auto &rhs = binary_static_params.rhs_arg_static_params;
        const auto dst_dt = rhs.dst_d.data_type();
        for (int i = 0; i < post_ops.len(); i++) {
            const auto &post_op = post_ops.entry_[i];
            if (!post_op.is_sum(false, false)) continue;

            idx_to_sum_injector_.emplace(i,
                    jit_uni_sum_injector_t<Vmm>(host_, post_op.sum, dst_dt,
                            binary_injector_.get(), rhs.rhs_dt_helper_vmm_idx,
                            rhs.preserve_vmm_helper));
        }
    }
}

template <typename Vmm>
jit_uni_postops_injector_t<Vmm>::jit_uni_postops_injector_t(
        jit_generator_t *host, const post_ops_t &post_ops,
        const binary_injector::static_params_t &binary_static_params,
        const eltwise_injector::static_params_t &eltwise_static_params,
        bool inject_sum)
    : jit_uni_postops_injector_t(host, post_ops, binary_static_params,
              eltwise_static_params, quantization_injector::static_params_t(),
              inject_sum) {}

template <typename Vmm>
jit_uni_postops_injector_t<Vmm>::jit_uni_postops_injector_t(
        jit_generator_t *host, const post_ops_t &post_ops,
        const binary_injector::static_params_t &binary_static_params,
        bool inject_sum)
    : jit_uni_postops_injector_t(host, post_ops, binary_static_params,
              eltwise_injector::static_params_t(),
              quantization_injector::static_params_t(), inject_sum) {}

template <typename Vmm>
jit_uni_postops_injector_t<Vmm>::jit_uni_postops_injector_t(
        jit_generator_t *host, const post_ops_t &post_ops,
        const binary_injector::static_params_t &binary_static_params,
        const quantization_injector::static_params_t &quantization_static_params,
        bool inject_sum)
    : jit_uni_postops_injector_t(host, post_ops, binary_static_params,
              eltwise_injector::static_params_t(), quantization_static_params,
              inject_sum) {}

// Chain without binary injector: the legacy conv kernels that use it do not
// have rhs arguments of binary post-ops, a sum post-op (if any) is applied by
// the kernel itself.
template <typename Vmm>
jit_uni_postops_injector_t<Vmm>::jit_uni_postops_injector_t(
        jit_generator_t *host, const post_ops_t &post_ops,
        const eltwise_injector::static_params_t &eltwise_static_params,
        const quantization_injector::static_params_t &quantization_static_params,
        bool inject_sum)
    : post_ops_(post_ops)
    , host_(host)
    , binary_injector_(nullptr)
    , inject_sum_(inject_sum)
    , dst_d_(types::zero_md())
    , is_fwd_(eltwise_static_params.is_fwd) {
    assert(!inject_sum && "sum injection requires the binary injector");
    MAYBE_UNUSED(inject_sum_);

    const auto &esp = eltwise_static_params;
    const auto &qsp = quantization_static_params;

    for (int i = 0; i < post_ops_.len(); i++) {
        const auto &post_op = post_ops_.entry_[i];

        if (post_op.is_eltwise()) {
            alg_to_eltwise_injector_.emplace(i,
                    jit_uni_eltwise_injector_t<Vmm>(host_, post_op.eltwise,
                            data_type::f32, esp.save_state, esp.p_table_,
                            esp.k_mask_, esp.is_fwd, esp.use_dst,
                            esp.preserve_vmm, esp.preserve_p_table));
        } else if (post_op.is_depthwise()) {
            depthwise_injectors_.emplace_back(
                    new jit_uni_depthwise_injector_f32<Vmm>(host, post_op));
        } else if (post_op.is_quantization()) {
            quantization_injectors_.emplace_back(
                    new jit_uni_quantization_injector_f32<Vmm>(host, post_op,
                            Vmm(qsp.vmm_d_weights_idx),
                            Vmm(qsp.vmm_d_bias_idx), qsp.reg_d_weights,
                            qsp.reg_d_bias));
        }
    }
}

template <typename Vmm>
void jit_uni_postops_injector_t<Vmm>::compute_vector_range(int start_idx,
        int end_idx,
        const binary_injector::rhs_arg_dynamic_params_t &rhs_arg_params) {

    injector_utils::vmm_index_set_t vmm_idxs;
    for (int i = start_idx; i < end_idx; i++)
        vmm_idxs.emplace(i);
    compute_vector_range(vmm_idxs, rhs_arg_params);
}

template <typename Vmm>
void jit_uni_postops_injector_t<Vmm>::compute_vector_range(
        int start_idx, int end_idx) {
    compute_vector_range(
            start_idx, end_idx, binary_injector::rhs_arg_dynamic_params_t());
}

template <typename Vmm>
void jit_uni_postops_injector_t<Vmm>::compute_vector_range(
        const injector_utils::vmm_index_set_t &vmm_idxs,
        const binary_injector::rhs_arg_dynamic_params_t &rhs_arg_params,
        const injector_utils::vmm_index_set_t &vmm_aux_indices) {
    const cpu_isa_t isa = host_->max_cpu_isa();
    if (!vmm_aux_indices.empty()) {
        JIT_ASSERT(vmm_aux_indices.size()
                        == (size_t)aux_vec_count(post_ops_, isa, is_fwd_,
                                aux_vecs_t::all)
                && "postops injector: wrong number of auxiliary vmms");
        for (const auto idx : vmm_aux_indices)
            JIT_ASSERT(vmm_idxs.count(idx) == 0
                    && "postops injector: an auxiliary vmm is in the set");
        for (const auto &rhs : rhs_arg_params.preloaded_rhs)
            JIT_ASSERT(vmm_aux_indices.count(rhs.second) == 0
                    && "postops injector: an auxiliary vmm holds an argument");
    }
    const int helper_vmm_idx
            = vmm_aux_indices.empty() ? -1 : *vmm_aux_indices.begin();
    binary_injector_utils::for_each_post_op_with_rhs_arg_idx(post_ops_,
            [&](int i, const post_ops_t::entry_t &post_op, int rhs_arg_idx) {
        if (post_op.is_eltwise()) {
            const int n_aux = vmm_aux_indices.empty()
                    ? 0
                    : jit_uni_eltwise_injector_t<Vmm>::aux_vecs_count(isa,
                              post_op.eltwise.alg, is_fwd_,
                              post_op.eltwise.alpha);
            const injector_utils::vmm_index_set_t eltwise_aux_indices(
                    vmm_aux_indices.begin(),
                    std::next(vmm_aux_indices.begin(), n_aux));
            alg_to_eltwise_injector_.at(i).compute_vector_range(
                    vmm_idxs, eltwise_aux_indices);
        } else if (post_op.is_like_binary()) {
            binary_injector_->compute_vector_range(vmm_idxs, rhs_arg_idx,
                    post_op, rhs_arg_params, helper_vmm_idx);
        } else if (inject_sum_ && post_op.is_sum(false, false)) {
            idx_to_sum_injector_.at(i).compute_vector_range(
                    vmm_idxs, rhs_arg_params, helper_vmm_idx);
        }
    });
}
template <typename Vmm>
void jit_uni_postops_injector_t<Vmm>::compute_vector_range(
        const injector_utils::vmm_index_set_t &vmm_idxs) {
    compute_vector_range(vmm_idxs, binary_injector::rhs_arg_dynamic_params_t());
}

template <typename Vmm>
void jit_uni_postops_injector_t<Vmm>::compute_vector_range(int start_idx,
        int end_idx,
        const binary_injector::rhs_arg_dynamic_params_t &rhs_arg_params,
        const depthwise_injector::dynamic_params_t &ddp,
        const quantization_injector::dynamic_params_t &qdp) {

    injector_utils::vmm_index_set_t vmm_idxs;
    for (int i = start_idx; i < end_idx; i++)
        vmm_idxs.emplace(i);
    compute_vector_range(vmm_idxs, rhs_arg_params, ddp, qdp);
}

template <typename Vmm>
void jit_uni_postops_injector_t<Vmm>::compute_vector_range(
        const injector_utils::vmm_index_set_t &vmm_idxs,
        const binary_injector::rhs_arg_dynamic_params_t &rhs_arg_params,
        const depthwise_injector::dynamic_params_t &ddp,
        const quantization_injector::dynamic_params_t &qdp, bool is_broadcast) {
    // Offset (in bytes) of the next depthwise / quantization data pointer in
    // the post-ops data array: only these two kinds advance it.
    std::size_t post_ops_data_offset = 0;
    std::size_t depthwise_inj_idx = 0;
    std::size_t quantization_inj_idx = 0;

    binary_injector_utils::for_each_post_op_with_rhs_arg_idx(post_ops_,
            [&](int i, const post_ops_t::entry_t &post_op, int rhs_arg_idx) {
        if (post_op.is_eltwise()) {
            alg_to_eltwise_injector_.at(i).compute_vector_range(vmm_idxs);
        } else if (post_op.is_like_binary()) {
            binary_injector_->compute_vector_range(
                    vmm_idxs, rhs_arg_idx, post_op, rhs_arg_params);
        } else if (post_op.is_depthwise()) {
            auto &inj = depthwise_injectors_[depthwise_inj_idx];
            const Xbyak::RegExp depthwise_arg_base = ddp.reg_post_ops_data
                    + ddp.base_post_ops_data_offset + post_ops_data_offset;
            if (ddp.useAddr)
                inj->init_ptrs(depthwise_arg_base, ddp.reg_d_weights,
                        ddp.reg_d_bias, ddp.reg_init_off_addr, false);
            else
                inj->init_ptrs(depthwise_arg_base, ddp.reg_d_weights,
                        ddp.reg_d_bias, ddp.reg_init_off, false);

            // The sse41 prelu flavour uses implicit xmm0 and has to preserve
            // the registers it clobbers.
            const bool need_to_preserve
                    = post_op.depthwise.alg == alg_kind::depthwise_prelu
                    && std::is_same<Vmm, Xbyak::Xmm>::value;

            for (auto vmm_idx : vmm_idxs) {
                inj->compute(vmm_idx, vmm_idx + 1,
                        need_to_preserve ? 0 : ddp.vmm_d_weights_idx,
                        ddp.vmm_d_bias_idx, ddp.reg_d_weights, ddp.reg_d_bias,
                        is_broadcast, ddp.vmm_idx_off.at(vmm_idx),
                        need_to_preserve);
            }

            post_ops_data_offset += inj->memoryStep();
            depthwise_inj_idx++;
        } else if (post_op.is_quantization()) {
            auto &inj = quantization_injectors_[quantization_inj_idx];

            // Group vmm indices by the offset of their channels.
            std::vector<std::pair<int, std::set<size_t>>> vecOfVmmIdxsSets;
            std::multimap<int, size_t> offsetVmmIdxMap;
            for (auto vmm_idx : vmm_idxs)
                offsetVmmIdxMap.insert({qdp.vmm_idx_off.at(vmm_idx), vmm_idx});

            auto externalIt = offsetVmmIdxMap.begin();
            while (externalIt != offsetVmmIdxMap.end()) {
                auto internalIt = externalIt;
                auto endInternalIt
                        = offsetVmmIdxMap.upper_bound(externalIt->first);

                std::set<size_t> vmmIndexesToProcess;
                while (internalIt != endInternalIt) {
                    vmmIndexesToProcess.insert(internalIt->second);
                    internalIt++;
                }
                vecOfVmmIdxsSets.push_back(
                        {externalIt->first, vmmIndexesToProcess});

                externalIt = endInternalIt;
            }

            const bool do_dequantization = post_op.quantization.alg
                    == alg_kind::quantization_quantize_dequantize;
            const bool do_rounding = do_dequantization
                    || qdp.dst_dt == dnnl_f32 || i != post_ops_.len() - 1;

            const Xbyak::RegExp quant_arg_base = qdp.reg_post_ops_data
                    + qdp.base_post_ops_data_offset + post_ops_data_offset;
            if (qdp.useAddr)
                inj->init_crop_ptrs(quant_arg_base, qdp.reg_oc_off_addr);
            else
                inj->init_crop_ptrs(quant_arg_base, qdp.reg_oc_off);

            for (auto &IdxSetPair : vecOfVmmIdxsSets)
                inj->compute_crop(IdxSetPair.second, IdxSetPair.first, false,
                        is_broadcast);

            if (qdp.useAddr)
                inj->init_input_scale_shift_ptrs(
                        quant_arg_base, qdp.reg_oc_off_addr);
            else
                inj->init_input_scale_shift_ptrs(
                        quant_arg_base, qdp.reg_oc_off);

            for (auto &IdxSetPair : vecOfVmmIdxsSets)
                inj->compute_input_scale_shift(IdxSetPair.second,
                        IdxSetPair.first, do_rounding, false, is_broadcast);

            if (qdp.useAddr)
                inj->init_output_scale_shift_ptrs(
                        quant_arg_base, qdp.reg_oc_off_addr);
            else
                inj->init_output_scale_shift_ptrs(
                        quant_arg_base, qdp.reg_oc_off);

            for (auto &IdxSetPair : vecOfVmmIdxsSets)
                inj->compute_output_scale_shift(IdxSetPair.second,
                        IdxSetPair.first, false, is_broadcast);

            post_ops_data_offset += inj->memoryStep();
            quantization_inj_idx++;
        } else if (inject_sum_ && post_op.is_sum(false, false)) {
            idx_to_sum_injector_.at(i).compute_vector_range(
                    vmm_idxs, rhs_arg_params);
        }
    });
}

template <typename Vmm>
void jit_uni_postops_injector_t<Vmm>::prepare_table(bool gen_table) {
    for (auto &alg_elt_inject : alg_to_eltwise_injector_)
        alg_elt_inject.second.prepare_table(gen_table);

    // Sum injectors emit their scale/zero-point constants here, similar to the
    // eltwise loop above.
    if (inject_sum_)
        for (auto &kv : idx_to_sum_injector_)
            kv.second.prepare_table(gen_table);
}

template <typename Vmm>
void jit_uni_postops_injector_t<Vmm>::compute_vector(int idx,
        const binary_injector::rhs_arg_dynamic_params_t &rhs_arg_params) {
    compute_vector_range({idx}, rhs_arg_params);
}

template <typename Vmm>
void jit_uni_postops_injector_t<Vmm>::compute_vector(int idx) {
    compute_vector_range({idx});
}

template <typename Vmm>
void jit_uni_postops_injector_t<Vmm>::compute_vector(int idx,
        const binary_injector::rhs_arg_dynamic_params_t &rhs_arg_params,
        const depthwise_injector::dynamic_params_t &ddp,
        const quantization_injector::dynamic_params_t &qdp) {
    compute_vector_range({idx}, rhs_arg_params, ddp, qdp);
}

template <typename Vmm>
void jit_uni_postops_injector_t<Vmm>::compute_vector(int idx,
        const depthwise_injector::dynamic_params_t &ddp,
        const quantization_injector::dynamic_params_t &qdp, bool is_broadcast) {
    compute_vector_range({idx}, binary_injector::rhs_arg_dynamic_params_t(),
            ddp, qdp, is_broadcast);
}

template <typename Vmm>
void jit_uni_postops_injector_t<Vmm>::push_post_ops_data_on_stack(
        const Xbyak::Reg64 &post_ops_data_reg, std::size_t post_ops_data_offset,
        const Xbyak::Reg64 &aux_reg0, const Xbyak::Reg64 &aux_reg1) {
    for (int i = 0; i < post_ops_.len(); i++) {
        if (post_ops_.entry_[i].is_depthwise()
                || post_ops_.entry_[i].is_quantization()) {
            post_ops_pointers_count_++;
        }
    }

    if (post_ops_pointers_count_ != 0) {
        host_->sub(host_->rsp, post_ops_pointers_count_ * sizeof(float *));

        host_->mov(
                aux_reg0, host_->ptr[post_ops_data_reg + post_ops_data_offset]);
        size_t legacy_ptr_idx = 0;
        binary_injector_utils::for_each_post_op_with_rhs_arg_idx(post_ops_,
                [&](int, const post_ops_t::entry_t &post_op,
                        int rhs_arg_idx) {
            if (!post_op.is_depthwise() && !post_op.is_quantization()) return;
            host_->mov(aux_reg1,
                    host_->ptr[aux_reg0 + rhs_arg_idx * sizeof(float *)]);
            host_->mov(host_->ptr[host_->rsp
                              + legacy_ptr_idx++ * sizeof(float *)],
                    aux_reg1);
        });
    }
}

template <typename Vmm>
void jit_uni_postops_injector_t<Vmm>::reset_stack_pointer() {
    if (post_ops_pointers_count_ != 0) {
        host_->add(host_->rsp, post_ops_pointers_count_ * sizeof(float *));
        post_ops_pointers_count_ = 0;
    }
}

template <typename Vmm>
binary_injector::preloaded_rhs_t
jit_uni_postops_injector_t<Vmm>::preload_scalar_vector_range(
        const injector_utils::vmm_index_set_t &vmm_idxs) const {
    binary_injector::preloaded_rhs_t preloaded_rhs;
    if (!binary_injector_) return preloaded_rhs;

    auto vmm_it = vmm_idxs.cbegin();
    binary_injector_utils::for_each_post_op_with_rhs_arg_idx(post_ops_,
            [&](int, const post_ops_t::entry_t &post_op, int rhs_arg_idx) {
        if (vmm_it == vmm_idxs.cend()) return;
        if (post_op.is_like_binary()
                && binary_injector_->preload_scalar_rhs(
                        *vmm_it, rhs_arg_idx, post_op)) {
            preloaded_rhs.emplace(rhs_arg_idx, *vmm_it++);
        }
    });
    return preloaded_rhs;
}

template <typename Vmm>
int jit_uni_postops_injector_t<Vmm>::n_per_oc_preloadable(dim_t ldd) const {
    if (!binary_injector_) return 0;

    int n = 0;
    for (int i = 0; i < post_ops_.len(); i++)
        n += binary_injector_->is_per_oc_rhs_preloadable(post_ops_.entry_[i]);
    // A preloadable RHS implies the nspc layout, where the channel position
    // is the offset modulo the number of channels.
    if (n > 0 && ldd % dst_d_.dims()[1] != 0) return 0;
    return n;
}

template <typename Vmm>
binary_injector::preloaded_rhs_t
jit_uni_postops_injector_t<Vmm>::preload_per_oc_vector_range(
        const injector_utils::vmm_index_set_t &vmm_idxs,
        const Xbyak::Reg64 &out_reg, dim_t out_off, bool with_tail) const {
    binary_injector::preloaded_rhs_t preloaded_rhs;
    if (!binary_injector_) return preloaded_rhs;

    auto vmm_it = vmm_idxs.cbegin();
    binary_injector_utils::for_each_post_op_with_rhs_arg_idx(post_ops_,
            [&](int, const post_ops_t::entry_t &post_op, int rhs_arg_idx) {
        if (vmm_it == vmm_idxs.cend()) return;
        if (post_op.is_like_binary()
                && binary_injector_->preload_per_oc_rhs(*vmm_it, rhs_arg_idx,
                        post_op, out_reg, out_off, with_tail))
            preloaded_rhs.emplace(rhs_arg_idx, *vmm_it++);
    });
    return preloaded_rhs;
}

template <typename Vmm>
bool jit_uni_postops_injector_t<Vmm>::compute_vector_range_per_oc(
        const std::vector<per_oc_group_t> &groups, const Xbyak::Reg64 &out_reg,
        dim_t ldd, int rhs_vmm_start_idx, int rhs_vmm_end_idx) {
    const int n_per_oc = n_per_oc_preloadable(ldd);
    const int n_groups = static_cast<int>(groups.size());
    if (n_per_oc == 0
            || rhs_vmm_start_idx + n_per_oc * n_groups > rhs_vmm_end_idx)
        return false;

    const dim_t row_size = ldd * dst_d_.data_type_size();
    MAYBE_UNUSED(row_size);
    int rhs_vmm_idx = rhs_vmm_start_idx;
    for (const auto &group : groups) {
        assert(!group.acc_idx_to_out_off.empty());
        // Any vector of a group gives its channel position, the first row is
        // taken.
        dim_t first_row_off = group.acc_idx_to_out_off.begin()->second;
        for (const auto &acc : group.acc_idx_to_out_off)
            first_row_off = nstl::min(first_row_off, acc.second);

        binary_injector::rhs_arg_dynamic_params_t rhs_arg_params;
        injector_utils::vmm_index_set_t acc_idxs;
        for (const auto &acc : group.acc_idx_to_out_off) {
            // Whole rows apart, so the channel position is the same.
            assert((acc.second - first_row_off) % row_size == 0);
            acc_idxs.insert(acc.first);
            rhs_arg_params.vmm_idx_to_out_reg.emplace(acc.first, out_reg);
            rhs_arg_params.vmm_idx_to_out_elem_off_val.emplace(
                    acc.first, acc.second);
            if (group.with_tail)
                rhs_arg_params.vmm_tail_idx_.emplace(acc.first);
        }

        injector_utils::vmm_index_set_t rhs_vmm_idxs;
        for (int i = 0; i < n_per_oc; i++)
            rhs_vmm_idxs.insert(rhs_vmm_idx++);
        rhs_arg_params.preloaded_rhs = preload_per_oc_vector_range(
                rhs_vmm_idxs, out_reg, first_row_off, group.with_tail);
        compute_vector_range(acc_idxs, rhs_arg_params);
    }
    return true;
}

post_ops_ok_args_t::post_ops_ok_args_t(const cpu_isa_t isa,
        const std::vector<post_op_type> &accepted_post_op_types,
        const post_ops_t &post_ops, const memory_desc_wrapper *dst_d,
        const bool sum_at_pos_0_only, const bool sum_requires_scale_one,
        const bool sum_requires_zp_zero, const bool sum_requires_same_params,
        const bcast_set_t &enabled_bcast_strategy)
    : isa(isa)
    , accepted_post_op_types(accepted_post_op_types)
    , post_ops(post_ops)
    , dst_d(dst_d)
    , sum_at_pos_0_only(sum_at_pos_0_only)
    , sum_requires_scale_one(sum_requires_scale_one)
    , sum_requires_zp_zero(sum_requires_zp_zero)
    , sum_requires_same_params(sum_requires_same_params)
    , enabled_bcast_strategy(enabled_bcast_strategy) {};

bool post_ops_ok(const post_ops_ok_args_t &post_ops_ok_args) {
    const cpu_isa_t isa = post_ops_ok_args.isa;
    const std::vector<post_op_type> &accepted_post_op_types
            = post_ops_ok_args.accepted_post_op_types;
    const post_ops_t &post_ops = post_ops_ok_args.post_ops;
    const memory_desc_wrapper *dst_d = post_ops_ok_args.dst_d;
    const bool sum_at_pos_0_only = post_ops_ok_args.sum_at_pos_0_only;
    const bool sum_requires_scale_one = post_ops_ok_args.sum_requires_scale_one;
    const bool sum_requires_zp_zero = post_ops_ok_args.sum_requires_zp_zero;
    const bool sum_requires_same_params
            = post_ops_ok_args.sum_requires_same_params;
    const auto &enabled_bcast_strategy
            = post_ops_ok_args.enabled_bcast_strategy;

    // Save scale and zero point of first sum postop in order to check that any
    // subsequent sum postops have the same values. Callers that apply sum with
    // a single set of constants ask for this check through
    // `sum_requires_same_params`.
    const auto sum_idx = post_ops.find(primitive_kind::sum);
    const bool with_sum = sum_idx != -1;
    const auto &entry
            = with_sum ? post_ops.entry_[sum_idx] : dnnl_post_ops::entry_t();
    const auto sum_scale = with_sum ? entry.sum.scale : 0;
    const auto sum_zero_point = with_sum ? entry.sum.zero_point : 0;

    const auto is_accepted_postop = [&](const int idx) {
        for (const auto &post_op : accepted_post_op_types) {
            const auto &entry = post_ops.entry_[idx];
            // Note: check for post-op kinds is needed as `post_op` value
            // represents all supported but not only passed kinds.
            switch (post_op) {
                case sum:
                    if (!entry.is_sum(false, false)) continue;
                    if (sum_requires_same_params) {
                        VCHECK_PO_INJ_BOOL(entry.sum.scale == sum_scale,
                                "Unsupported sum scale value");
                        VCHECK_PO_INJ_BOOL(
                                entry.sum.zero_point == sum_zero_point,
                                "Unsupported sum zero-point value");
                    }
                    if (sum_requires_scale_one) {
                        VCHECK_PO_INJ_BOOL(entry.sum.scale == 1.f,
                                "Unsupported sum scale value");
                    }
                    if (sum_requires_zp_zero) {
                        VCHECK_PO_INJ_BOOL(entry.sum.zero_point == 0,
                                "Unsupported sum zero-point value");
                    }
                    VCHECK_PO_INJ_BOOL(IMPLICATION(sum_at_pos_0_only, idx == 0),
                            "Unsupported sum position in post-ops");
                    // The sum post-op reads the destination back.
                    VCHECK_PO_INJ_BOOL(dst_d, VERBOSE_UNSUPPORTED_FORMAT_KIND);
                    VCHECK_PO_INJ_BOOL(
                            binary_injector::is_data_supported(isa,
                                    post_ops.get_sum_dt(
                                            dst_d->data_type(), idx)),
                            VERBOSE_ISA_DT_MISMATCH);
                    return true;
                case eltwise:
                    if (!entry.is_eltwise()) continue;
                    return eltwise_injector::is_supported(
                            isa, entry.eltwise.alg, data_type::f32);
                case binary:
                case prelu:
                    if (entry.is_like_binary()) {
                        VCHECK_PO_INJ_BOOL(
                                dst_d, VERBOSE_UNSUPPORTED_FORMAT_KIND);
                        VCHECK_PO_INJ_BOOL(
                                dst_d->md_->format_kind != format_kind::any,
                                VERBOSE_UNSUPPORTED_FORMAT_KIND);

                        bool ok = binary_injector::is_supported(isa,
                                binary_injector::get_src1_desc(entry, *dst_d),
                                *dst_d, enabled_bcast_strategy);
                        if (entry.is_binary_with_ternary_op()) {
                            const auto src2_d = binary_injector::get_src2_desc(
                                    entry, *dst_d);
                            VCHECK_PO_INJ_BOOL(
                                    binary_injector::is_data_supported(
                                            isa, src2_d.data_type),
                                    VERBOSE_ISA_DT_MISMATCH);
                            VCHECK_PO_INJ_BOOL(dst_d->is_dense(),
                                    VERBOSE_UNSUPPORTED_FORMAT_KIND);
                            VCHECK_PO_INJ_BOOL(
                                    binary_injector::is_ternary_bcast_supported(
                                            src2_d, *dst_d),
                                    VERBOSE_UNSUPPORTED_POSTOP);
                        }
                        return ok;
                    }
                    break;
                case depthwise:
                    if (entry.is_depthwise()) return true;
                    break;
                case quantization:
                    if (entry.is_quantization()) return true;
                    break;
                default: assert(!"Unhandled post_op type");
            }
        }
        return false;
    };

    for (int i = 0; i < post_ops.len(); i++) {
        if (!is_accepted_postop(i)) return false;
    }

    return true;
}

template class jit_uni_postops_injector_t<Xbyak::Zmm>;
template class jit_uni_postops_injector_t<Xbyak::Ymm>;
template class jit_uni_postops_injector_t<Xbyak::Xmm>;

#undef VCHECK_PO_INJ_BOOL

} // namespace injector
} // namespace x64
} // namespace cpu
} // namespace impl
} // namespace dnnl
