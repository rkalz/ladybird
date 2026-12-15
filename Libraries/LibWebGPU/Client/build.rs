/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

use std::env;
use std::error::Error;
use std::path::{Path, PathBuf};

const ENDPOINTS: [(&str, &str); 2] = [
    ("Libraries/LibWebGPU", "WebGPUClient"),
    ("Libraries/LibWebGPU", "WebGPUServer"),
];

const FFI_SOURCES: [&str; 2] = ["src/ffi.rs", "src/connection.rs"];

pub fn generate_ffi_header(manifest_dir: &Path, out_dir: &Path) {
    let mut config = cbindgen::Config {
        language: cbindgen::Language::Cxx,
        header: Some(
            "/*\n * Copyright (c) 2026-present, the Ladybird developers.\n *\n * SPDX-License-Identifier: BSD-2-Clause\n */"
                .to_owned(),
        ),
        pragma_once: true,
        include_version: true,
        line_length: 120,
        tab_width: 4,
        no_includes: true,
        sys_includes: vec!["stdint.h".to_owned(), "stddef.h".to_owned()],
        includes: vec!["AK/Span.h".to_owned(), "LibIPC/TransportHandleFFI.h".to_owned()],
        usize_is_size_t: true,
        namespaces: Some(vec!["Web".to_owned(), "WebGPUClient".to_owned(), "RustFFI".to_owned()]),
        ..cbindgen::Config::default()
    };
    for (rust_name, cpp_name) in [
        ("Span", "AK::ReadonlySpan"),
        ("FfiTransportHandle", "LadybirdIPCTransportHandle"),
    ] {
        config.export.rename.insert(rust_name.to_owned(), cpp_name.to_owned());
    }
    let sources: Vec<PathBuf> = FFI_SOURCES.iter().map(|source| manifest_dir.join(source)).collect();
    for source in &sources {
        println!("cargo:rerun-if-changed={}", source.display());
    }
    ladybird_build_support::generate_ffi_header(config, &sources, out_dir, Path::new("WebGPUClient/RustFFI.h"));
}

fn main() -> Result<(), Box<dyn Error>> {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR")?);
    let out_dir = PathBuf::from(env::var("OUT_DIR")?);
    let source_root = manifest_dir.join("../../..");

    generate_ffi_header(&manifest_dir, &out_dir);

    ladybird_build_support::generate_ipc_rust_modules(ENDPOINTS.map(|(directory, endpoint)| {
        (
            source_root.join(directory).join(format!("{endpoint}.ipc")),
            out_dir.join(format!("{endpoint}Endpoint.rs")),
        )
    }))
}
