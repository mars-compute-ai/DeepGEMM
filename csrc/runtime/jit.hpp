#pragma once

#include <cstdio>
#include <filesystem>
#include <memory>
#include <string>

#include <cutlass/version.h>
#include <deep_jit/backend/cuda/backend.hpp>

#include "../utils/exception.hpp"

namespace deep_gemm {

// DeepJIT's runtime, plus a guard on compiles that miss the disk cache.
//
// A serving engine is expected to find every kernel in a precompiled cache: a compile while serving takes seconds and
// stalls every request on the rank. `DG_JIT_RUNTIME_COMPILE` says what a cache miss does:
//   - `allow` (default): compile it, as DeepJIT does;
//   - `log`: compile it, and first print one `RUNTIME_JIT deep_gemm <tag>.<key>` line to stderr;
//   - `error`: print the same line and throw instead of compiling.
// The dry-run precompiler (`DG_JIT_DRY_RUN=1`) is exactly the process meant to fill the cache, so the guard skips it.
class GuardedRuntime : public deep_jit::Runtime<deep_jit::CUDA> {
public:
    using Base = deep_jit::Runtime<deep_jit::CUDA>;
    using Base::Base;
    using Base::compile;

    enum class Mode { allow, log, error };

    std::shared_ptr<Kernel> compile(const std::string& name, const std::string& source, const CompilerOptions& override_options = {}) {
        if (mode == Mode::allow or is_dry_run)
            return Base::compile(name, source, override_options);

        // Hot path, as cheap as DeepJIT's own: one key and a lookup of the kernels this process already loaded
        const auto key = cache_key(source, default_compiler_options.override_with(override_options));
        if (const auto iterator = mem_cache.cache.find(key); iterator != mem_cache.cache.end())
            return iterator->second;

        // First use of this kernel in the process: it must come from the disk cache
        if (not is_cached(name, key)) {
            std::fprintf(stderr, "RUNTIME_JIT deep_gemm %s.%s\n", name.c_str(), key.c_str());
            std::fflush(stderr);
            DG_HOST_ASSERT(mode != Mode::error and "DeepGEMM kernel is not in the precompiled JIT cache (DG_JIT_RUNTIME_COMPILE=error)");
        }
        return Base::compile(name, source, override_options);
    }

private:
    const Mode mode = parse_mode(env.get<std::string>("JIT_RUNTIME_COMPILE", "allow"));
    const bool is_dry_run = env.get<bool>("JIT_DRY_RUN", false);

    static Mode parse_mode(const std::string& value) {
        if (value == "allow") return Mode::allow;
        if (value == "log") return Mode::log;
        if (value == "error") return Mode::error;
        DG_HOST_ASSERT(false and "DG_JIT_RUNTIME_COMPILE must be allow, log or error");
        return Mode::allow;
    }

    // The same test DeepJIT's disk cache makes: an entry counts once its commit marker exists, in any root.
    bool is_cached(const std::string& name, const std::string& key) const {
        const auto entry_name = name + "." + key;
        for (const auto& root: disk_cache.paths) {
            std::error_code error;
            if (std::filesystem::exists(root / "cache" / entry_name / deep_jit::kCommitFileName, error))
                return true;
        }
        return false;
    }
};

inline deep_jit::LazyInit<GuardedRuntime> jit(nullptr);

inline void init_jit(const std::string& library_root_path) {
    const auto library_root = std::filesystem::absolute(library_root_path);
    const auto include_dir = library_root / "include";
    const auto config = deep_jit::Config(
        library_root,
        "DG",
        "cutlass-" + std::to_string(CUTLASS_VERSION),
        {include_dir},
        {"deep_gemm/"});

    jit = deep_jit::LazyInit<GuardedRuntime>([config] {
        auto runtime = std::make_shared<GuardedRuntime>(config);
        runtime->default_compiler_options.nvcc_flags->
            emplace_back("--diag-suppress=39,161,174,177,186,940");
        runtime->default_compiler_options.nvcc_flags->
            emplace_back("--compiler-options=-Wno-deprecated-declarations,-Wno-abi");
        return runtime;
    });
}

}  // namespace deep_gemm
