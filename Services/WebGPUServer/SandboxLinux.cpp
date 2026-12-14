/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

#include <AK/String.h>
#include <LibSandbox/Sandbox.h>
#include <LibSandbox/Seccomp.h>
#include <WebGPUServer/Sandbox.h>
#include <WebGPUServer/SandboxPolicy.h>

namespace WebGPUServer {

ErrorOr<void> restrict_filesystem()
{
    TRY(Sandbox::install_no_new_privileges());
    TRY(Sandbox::configure_runtime());

    Vector<Sandbox::PathRule> paths;
    auto shared_policy = sandbox_policy();
    for (auto const& path : shared_policy.paths)
        TRY(Sandbox::add_path_if_exists(paths, path.path, path.access));
    TRY(Sandbox::add_gpu_driver_paths(paths));

    TRY(Sandbox::restrict_filesystem(paths.span()));
    return {};
}

ErrorOr<void> apply_sandbox(StringView)
{
    Sandbox::SeccompPolicy policy;
    policy.allow_readonly_file_opens();
    policy.allow_filesystem_metadata_queries();
    policy.allow_file_descriptor_operations();
    policy.allow_ipc();
    policy.allow_socket_pairs();
    policy.allow_gpu_device_operations();
    policy.allow_common_runtime();
    policy.allow_executable_memory_mappings();
    // Some Vulkan ICDs allocate writable executable shader JIT heaps lazily when compiling compute pipelines.
    policy.allow_writable_executable_memory_mappings();
    TRY(policy.install());

    return {};
}

}
