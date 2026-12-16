/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

#include <LibWebView/WebGPUServerControlClient.h>

namespace WebView {

WebGPUServerControlClient::WebGPUServerControlClient(NonnullOwnPtr<IPC::Transport> transport)
    : IPC::ConnectionToServer<WebGPUServerControlClientEndpoint, WebGPUServerControlEndpoint>(*this, move(transport))
{
}

WebGPUServerControlClient::~WebGPUServerControlClient() = default;

void WebGPUServerControlClient::die()
{
    // Renderer and worker clients notice helper loss over their own IPC sockets (resolving `device.lost`) and ask for
    // a new connection on their next `navigator.gpu.requestAdapter()` call.
}

}
