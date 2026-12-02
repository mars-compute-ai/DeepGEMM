#pragma once

#include <algorithm>

#include <torch/python.h>

#include "../jit_kernels/heuristics/common.hpp"
#include "../jit_kernels/heuristics/sm100.hpp"
#include "../jit_kernels/impls/epilogue_class.hpp"
#include "../jit_kernels/impls/runtime_utils.hpp"
#include "../jit_kernels/impls/sm100_bf16_gemm.hpp"
#include "../runtime/runtime.hpp"
#include "../utils/exception.hpp"

namespace deep_gemm::experimental {

// Decode LM head: logits[M, vocab] (fp32) = hidden[M, K] (bf16) @ weight[vocab, K]^T (bf16).
// The weight is streamed once per M tile, so M stays in one swap-AB tile (UMMA N <= 256)
// and each launch knob can be overridden through `DG_LM_HEAD_<KNOB>` while tuning.
static constexpr int kLMHeadMaxM = 256;
// Token counts up to `kLMHeadSmallM` run `kLMHeadSmallMStages` pipeline stages, others at most `kLMHeadMaxStages`
static constexpr int kLMHeadSmallM = 112, kLMHeadSmallMStages = 7, kLMHeadMaxStages = 8;

class SM100BF16LMHeadGemmRuntime final {
public:
    using Args = SM100BF16GemmRuntime::Args;

    static void compile_and_launch(const std::string& tag, const Args& args, const bool& tiled_weight) {
        const auto kernel = jit->compile(tag, std::format(R"(
#include <deep_gemm/impls/sm100_bf16_lm_head_gemm.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&sm100_bf16_lm_head_gemm_impl<
        {}, {},
        {}, {}, {},
        {}, {}, {},
        {},
        {}, {}, {},
        {},
        {}, {},
        {}, {},
        {},
        {},
        {}, {},
        {}, {}, {},
        {},
        {}, {},
        {}
    >);
}};
)",
        to_string(args.gemm_desc.major_a), to_string(args.gemm_desc.major_b),
        get_compiled_dim(args.gemm_desc.m, 'm', args.gemm_desc.compiled_dims),
        get_compiled_dim(args.gemm_desc.n, 'n', args.gemm_desc.compiled_dims),
        get_compiled_dim(args.gemm_desc.k, 'k', args.gemm_desc.compiled_dims),
        args.gemm_config.layout.block_m, args.gemm_config.layout.block_n, args.gemm_config.layout.block_k,
        args.gemm_desc.num_groups,
        args.gemm_config.storage_config.swizzle_a_mode, args.gemm_config.storage_config.swizzle_b_mode, args.gemm_config.storage_config.swizzle_cd_mode,
        args.gemm_config.pipeline_config.num_stages,
        args.gemm_config.launch_config.num_non_epilogue_threads, args.gemm_config.launch_config.num_epilogue_threads,
        args.gemm_config.layout.get_cluster_size(), args.gemm_config.layout.cluster_n > 1,
        args.gemm_config.launch_config.num_sms,
        heuristics_runtime->get_mk_alignment_for_contiguous_layout(),
        args.gemm_config.layout.swap_ab, args.gemm_desc.ensure_zero_padding,
        to_string(args.gemm_desc.gemm_type), args.gemm_desc.with_accumulation,
        to_string(args.gemm_desc.cd_dtype),
        args.epilogue_class->get_epilogue_operator_type(),
        args.gemm_desc.tc_util, args.gemm_config.pipeline_config.num_tma_store_stages,
        tiled_weight), args.epilogue_class->compiler_options());

        jit->launch(
            kernel, args.options,
            args.grouped_layout, args.gemm_desc.m, args.gemm_desc.n, args.gemm_desc.k, args.epilogue_class->make_epilogue_operator_args(args.gemm_desc.m, args.gemm_desc.n),
            args.tensor_map_a, args.tensor_map_b,
            args.tensor_map_cd
        );
    }
};

static GemmConfig get_lm_head_config(const GemmDesc& desc) {
    // NOTES: the generic heuristic may pick a non-swap layout at other N; this kernel is always one swap-AB
    //        M tile (UMMA N = M rounded to 16) over 128-row weight tiles, two CTAs sharing the hidden states
    GemmConfig config;
    auto& layout = config.layout;
    layout = Layout{.swap_ab = 1, .block_m = align(desc.m, 16), .block_n = 128, .block_k = 64, .cluster_m = 1, .cluster_n = 2};
    if (const int block_m = deep_jit::get_env<int>("DG_LM_HEAD_BLOCK_M"); block_m > 0)
        layout.block_m = block_m;
    if (const int cluster = deep_jit::get_env<int>("DG_LM_HEAD_CLUSTER"); cluster > 0)
        layout.cluster_n = cluster;
    config.storage_config = SM100ArchSpec::get_storage_config(desc, layout);
    config.pipeline_config = SM100ArchSpec::get_pipeline_config(desc, layout, config.storage_config);
    // NOTES: more than 8 stages stream the tiled weight slower, and up to 112 tokens 7 do best (measured on B300)
    const int default_num_stages = desc.m <= kLMHeadSmallM ? kLMHeadSmallMStages :
                                   std::min(config.pipeline_config.num_stages, kLMHeadMaxStages);
    if (const int num_stages = deep_jit::get_env<int>("DG_LM_HEAD_STAGES", default_num_stages); num_stages > 0) {
        const int smem_per_stage = (config.storage_config.load_block_m + config.storage_config.load_block_n) *
                                   layout.block_k * static_cast<int>(sizeof(nv_bfloat16));
        auto& pipeline = config.pipeline_config;
        pipeline.smem_size += (num_stages - pipeline.num_stages) * smem_per_stage;
        pipeline.num_stages = num_stages;
    }
    config.launch_config = SM100ArchSpec::get_launch_config(desc, layout);
    return config;
}

// `tiled_b`: `b` holds the weight as contiguous 128 x 64 blocks, `[N / 128, K / 64, 128, 64]` flattened
// to `[N, K]`, i.e. `b.view(N / 128, 128, K / 64, 64).permute(0, 2, 1, 3).contiguous().view(N, K)`.
static void lm_head_gemm_nt(const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& d,
                            const bool& tiled_b) {
    DG_HOST_ASSERT(jit->device.get_arch_major() == 10);
    DG_HOST_ASSERT(a.dim() == 2 and b.dim() == 2 and d.dim() == 2);
    DG_HOST_ASSERT(a.scalar_type() == torch::kBFloat16 and b.scalar_type() == torch::kBFloat16);
    DG_HOST_ASSERT(d.scalar_type() == torch::kFloat);
    DG_HOST_ASSERT(a.stride(1) == 1 and b.stride(1) == 1 and d.stride(1) == 1);

    const int m = static_cast<int>(a.size(0)), k = static_cast<int>(a.size(1));
    const int n = static_cast<int>(b.size(0));
    DG_HOST_ASSERT(b.size(1) == k and d.size(0) == m and d.size(1) == n);
    DG_HOST_ASSERT(m <= kLMHeadMaxM and n % 256 == 0 and k % 64 == 0);
    if (m == 0)
        return;

    const auto desc = GemmDesc {
        .gemm_type = GemmType::Normal,
        .kernel_type = KernelType::KernelNoSF,
        .m = m, .n = n, .k = k, .num_groups = 1,
        .a_dtype = a.scalar_type(), .b_dtype = b.scalar_type(),
        .cd_dtype = d.scalar_type(),
        .major_a = cute::UMMA::Major::K, .major_b = cute::UMMA::Major::K,
        .with_accumulation = false,
        .num_sms = runtime->get_num_sms(),
        .tc_util = runtime->get_tc_util(),
        .compiled_dims = "nk"
    };
    const auto config = get_lm_head_config(desc);
    DG_HOST_ASSERT(config.layout.swap_ab and config.layout.block_m >= m);

    const auto tensor_map_a = make_tma_a_desc(cute::UMMA::Major::K, a, m, k,
                                              config.storage_config.load_block_m, config.layout.block_k,
                                              static_cast<int>(a.stride(0)), 1,
                                              config.storage_config.swizzle_a_mode);
    if (tiled_b) {
        DG_HOST_ASSERT(b.is_contiguous() and config.storage_config.load_block_n == 128 and
                       config.storage_config.swizzle_b_mode == 128);
    }
    const auto tensor_map_b = tiled_b ?
        make_tma_2d_desc(b, 64, n / 128 * (k / 64) * 128, 64, 128, 64, config.storage_config.swizzle_b_mode) :
        make_tma_b_desc(cute::UMMA::Major::K, b, n, k,
                        config.storage_config.load_block_n, config.layout.block_k,
                        static_cast<int>(b.stride(0)), 1,
                        config.storage_config.swizzle_b_mode);
    const auto tensor_map_cd = make_tma_cd_desc(d, m, n,
                                                config.storage_config.store_block_m,
                                                config.storage_config.store_block_n,
                                                static_cast<int>(d.stride(0)), 1,
                                                config.storage_config.swizzle_cd_mode);

    SM100BF16LMHeadGemmRuntime::compile_and_launch("sm100_bf16_lm_head_gemm", {
        .gemm_desc = desc,
        .gemm_config = config,
        .options = {
            .num_smem_bytes = config.pipeline_config.smem_size,
            .grid_dim = dim3(config.launch_config.num_sms, 1, 1),
            .block_dim = dim3(config.launch_config.num_threads, 1, 1),
            .cluster_dim = dim3(config.layout.get_cluster_size(), 1, 1),
        },
        .grouped_layout = nullptr,
        .tensor_map_a = tensor_map_a,
        .tensor_map_b = tensor_map_b,
        .tensor_map_cd = tensor_map_cd,
        .epilogue_class = resolve_epilogue_class(nullptr, std::nullopt, d)
    }, tiled_b);
}

} // namespace deep_gemm::experimental
