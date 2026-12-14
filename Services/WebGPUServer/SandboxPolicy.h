/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

#pragma once

#include <LibSandbox/Policy.h>

namespace WebGPUServer {

// The process that launches the WebGPUServer reads this as well as the WebGPUServer itself.
inline Sandbox::Policy sandbox_policy()
{
    return {
        .name = "webgpu"sv,
        .system_services = Sandbox::SystemService::GPU | Sandbox::SystemService::SharedSurfaces,
    };
}

}
