/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

#pragma once

#include <LibIPC/ConnectionToServer.h>
#include <LibWebView/ChildIdentity.h>
#include <LibWebView/Export.h>
#include <Services/WebGPUServer/WebGPUServerControlClientEndpoint.h>
#include <Services/WebGPUServer/WebGPUServerControlEndpoint.h>

namespace WebView {

// Control plane of a sandboxed WebGPUServer (`ladybird-webgpu`), spoken only by the Browser/Hub.
class WEBVIEW_API WebGPUServerControlClient final
    : public IPC::ConnectionToServer<WebGPUServerControlClientEndpoint, WebGPUServerControlEndpoint>
    , public WebGPUServerControlClientEndpoint {
    C_OBJECT_ABSTRACT(WebGPUServerControlClient);

public:
    explicit WebGPUServerControlClient(NonnullOwnPtr<IPC::Transport>);
    virtual ~WebGPUServerControlClient() override;

    u64 child_id() const { return m_child_identity.child_id; }
    void set_child_identity(ChildIdentity identity) { m_child_identity = identity; }

private:
    virtual void die() override;

    ChildIdentity m_child_identity;
};

}
