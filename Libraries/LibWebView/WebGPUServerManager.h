/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

#pragma once

#include <AK/HashMap.h>
#include <AK/NonnullRefPtr.h>
#include <AK/Optional.h>
#include <AK/Utf16String.h>
#include <AK/Vector.h>
#include <AK/WeakPtr.h>
#include <LibIPC/TransportHandle.h>
#include <LibWebView/BrowsingSession.h>
#include <LibWebView/Export.h>
#include <LibWebView/Forward.h>

namespace WebView {

// Lazily launches sandboxed `ladybird-webgpu` (`WebGPUServer`) helpers on first WebGPU use, isolates cross-site
// tabs, and tears down each helper once all of its clients disconnect.
class WEBVIEW_API WebGPUServerManager {
public:
    AK_ALLOC_WITH_KMALLOC;

    static WebGPUServerManager& the();

    WebGPUServerManager();
    ~WebGPUServerManager();

    ErrorOr<IPC::TransportHandle> connect_new_client(u64 client_child_id, RefPtr<BrowsingSession> const&, Optional<Utf16String> site);
    Optional<IPC::TransportHandle> connect_requesting_process(u64 client_child_id, RefPtr<BrowsingSession> const&, Optional<Utf16String> site, Optional<u64>& client_generation);

    bool remove_client_from_server_of_site(u64 client_child_id);

    u64 client_generation(u64 client_child_id) const { return m_client_generations.get(client_child_id).value_or(0); }
    void note_connected_client(u64 client_child_id, Optional<u64>& client_generation);
    void process_did_release_server(u64 client_child_id, u64 client_generation);
    void process_did_release_server(u64 client_child_id);

    void process_did_exit(u64 child_id);

private:
    struct Instance {
        NonnullRefPtr<WebGPUServerControlClient> control_client;
        WeakPtr<BrowsingSession> session;
        Optional<Utf16String> site;
        HashMap<u64, size_t> client_counts;
    };

    void did_lose_server(Instance const&);

    Vector<Instance> m_instances;
    HashMap<u64, u64> m_client_generations;
};

}
