/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

#pragma once

#include <AK/Error.h>
#include <AK/Function.h>
#include <LibIPC/TransportHandle.h>
#include <LibWeb/Export.h>
#include <LibWeb/WebGPUClient/RustFFI.h>

namespace Web::WebGPUClient {

class WEB_API Client final {
public:
    using TransportFactory = Function<ErrorOr<IPC::TransportHandle>()>;
    using ReleaseNotify = Function<void()>;

    static void set_transport_factory(TransportFactory, ReleaseNotify = {});
};

}
