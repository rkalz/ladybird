/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! Untrusted WGSL shader parsing, validation, DoS guards, UTF-16 diagnostic mapping, and reflection.
//!
//! Every WGSL module is validated with `naga` inside the sandboxed helper process BEFORE handing
//! the shader to `wgpu` or any OS/driver shader compiler (`MTLCompilerService` / Vulkan SPIR-V).

use libwebgpu_wire::{CompilationMessageKind, CompilationMessageRecord, WebGpuLimits, features};
use naga::valid::{Capabilities, ValidationFlags, Validator};

/// Maximum WGSL source size accepted from content (4 MiB).
pub const MAX_WGSL_SOURCE_BYTES: usize = 4 * 1024 * 1024;
/// Maximum lexical bracket/brace/paren nesting depth to prevent recursive parser stack exhaustion.
pub const MAX_WGSL_NESTING_DEPTH: usize = 192;

#[derive(Clone, Debug)]
pub struct OverrideInfo {
    pub key: String,
    pub scalar_kind: naga::ScalarKind,
    pub scalar_width: u8,
    pub has_init: bool,
}

#[derive(Clone, Debug)]
pub struct ComputeEntryPointInfo {
    pub name: String,
    pub workgroup_size: [u32; 3],
    pub has_workgroup_size_overrides: [bool; 3],
    pub workgroup_storage_bytes: u64,
    pub max_bind_group_used: Option<u32>,
}

#[derive(Clone, Debug)]
pub struct ShaderEntryPointInfo {
    pub name: String,
    pub max_bind_group_used: Option<u32>,
}

#[derive(Clone, Debug)]
pub struct ValidatedWgslModule {
    pub compute_entry_points: Vec<ComputeEntryPointInfo>,
    pub vertex_entry_points: Vec<ShaderEntryPointInfo>,
    pub fragment_entry_points: Vec<ShaderEntryPointInfo>,
    pub overrides: Vec<OverrideInfo>,
    pub messages: Vec<CompilationMessageRecord>,
}

#[derive(Clone, Debug)]
pub struct WgslValidationFailure {
    pub summary: String,
    pub messages: Vec<CompilationMessageRecord>,
}

/// Convert a UTF-8 byte offset in `source` into `(line_num_1based, utf16_line_pos_1based, utf16_offset)`.
/// Per the W3C WebGPU specification (`GPUCompilationMessage`), `lineNum` and `linePos` are 1-based,
/// and `linePos`, `offset`, and `length` are measured in UTF-16 code units.
pub fn utf8_span_to_utf16_location(source: &str, byte_start: usize, byte_end: usize) -> (u64, u64, u64, u64) {
    let clamped_start = byte_start.min(source.len());
    let clamped_end = byte_end.max(clamped_start).min(source.len());

    let mut line_num: u64 = 1;
    let mut line_pos_utf16: u64 = 1;
    let mut utf16_offset: u64 = 0;
    let mut start_utf16: u64 = 0;
    let mut start_line: u64 = 1;
    let mut start_col: u64 = 1;
    let mut recorded_start = false;

    for (byte_idx, ch) in source.char_indices() {
        if !recorded_start && byte_idx >= clamped_start {
            start_utf16 = utf16_offset;
            start_line = line_num;
            start_col = line_pos_utf16;
            recorded_start = true;
        }
        if byte_idx >= clamped_end {
            let len_utf16 = utf16_offset.saturating_sub(start_utf16);
            return (start_line, start_col, start_utf16, len_utf16);
        }
        let units = ch.len_utf16() as u64;
        utf16_offset += units;
        if ch == '\n' {
            line_num += 1;
            line_pos_utf16 = 1;
        } else {
            line_pos_utf16 += units;
        }
    }

    if !recorded_start {
        start_utf16 = utf16_offset;
        start_line = line_num;
        start_col = line_pos_utf16;
    }
    let len_utf16 = utf16_offset.saturating_sub(start_utf16);
    (start_line, start_col, start_utf16, len_utf16)
}

/// Fast O(N) lexical pre-scan guarding against deeply nested expressions or unclosed comments
/// exhausting parser stack frames.
fn check_lexical_nesting(source: &str) -> Result<(), WgslValidationFailure> {
    if source.len() > MAX_WGSL_SOURCE_BYTES {
        let msg = format!(
            "WGSL shader source ({} bytes) exceeds maximum allowed size ({MAX_WGSL_SOURCE_BYTES} bytes)",
            source.len()
        );
        return Err(WgslValidationFailure {
            summary: msg.clone(),
            messages: vec![CompilationMessageRecord {
                message: msg,
                kind: CompilationMessageKind::Error,
                line_num: 1,
                line_pos: 1,
                offset: 0,
                length: 0,
            }],
        });
    }

    let bytes = source.as_bytes();
    let mut i = 0;
    let mut depth: usize = 0;
    let mut block_comment_depth: usize = 0;

    while i < bytes.len() {
        let b = bytes[i];
        let next = bytes.get(i + 1).copied();
        if block_comment_depth > 0 {
            if b == b'/' && next == Some(b'*') {
                block_comment_depth += 1;
                if block_comment_depth > MAX_WGSL_NESTING_DEPTH {
                    let (line_num, line_pos, offset, length) = utf8_span_to_utf16_location(source, i, i + 2);
                    let msg = format!("WGSL block comment nesting exceeds limit ({MAX_WGSL_NESTING_DEPTH})");
                    return Err(WgslValidationFailure {
                        summary: msg.clone(),
                        messages: vec![CompilationMessageRecord {
                            message: msg,
                            kind: CompilationMessageKind::Error,
                            line_num,
                            line_pos,
                            offset,
                            length,
                        }],
                    });
                }
                i += 2;
                continue;
            }
            if b == b'*' && next == Some(b'/') {
                block_comment_depth -= 1;
                i += 2;
                continue;
            }
            i += 1;
            continue;
        }

        if b == b'/' && next == Some(b'/') {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'/' && next == Some(b'*') {
            block_comment_depth = 1;
            i += 2;
            continue;
        }

        match b {
            b'(' | b'[' | b'{' => {
                depth += 1;
                if depth > MAX_WGSL_NESTING_DEPTH {
                    let (line_num, line_pos, offset, length) = utf8_span_to_utf16_location(source, i, i + 1);
                    let msg = format!("WGSL delimiter nesting depth exceeds limit ({MAX_WGSL_NESTING_DEPTH})");
                    return Err(WgslValidationFailure {
                        summary: msg.clone(),
                        messages: vec![CompilationMessageRecord {
                            message: msg,
                            kind: CompilationMessageKind::Error,
                            line_num,
                            line_pos,
                            offset,
                            length,
                        }],
                    });
                }
            }
            b')' | b']' | b'}' => {
                depth = depth.saturating_sub(1);
            }
            _ => {}
        }
        i += 1;
    }

    Ok(())
}

fn capabilities_for_features(enabled_features_mask: u32) -> Capabilities {
    let mut caps = Capabilities::TEXTURE_EXTERNAL
        | Capabilities::CUBE_ARRAY_TEXTURES
        | Capabilities::MULTISAMPLED_SHADING
        | Capabilities::LINEAR_INTERPOLATION;
    if (enabled_features_mask & features::SHADER_F16) != 0 {
        caps |= Capabilities::SHADER_FLOAT16;
    }
    if (enabled_features_mask & features::SUBGROUPS) != 0 {
        caps |= Capabilities::SUBGROUP | Capabilities::SUBGROUP_BARRIER | Capabilities::SUBGROUP_VERTEX_STAGE;
    }
    if (enabled_features_mask & features::CLIP_DISTANCES) != 0 {
        caps |= Capabilities::CLIP_DISTANCES;
    }
    if (enabled_features_mask & features::DUAL_SOURCE_BLENDING) != 0 {
        caps |= Capabilities::DUAL_SOURCE_BLENDING;
    }
    if (enabled_features_mask & features::PRIMITIVE_INDEX) != 0 {
        caps |= Capabilities::PRIMITIVE_INDEX;
    }
    caps
}

fn compute_type_byte_size(module: &naga::Module, ty_handle: naga::Handle<naga::Type>) -> u64 {
    let ty = &module.types[ty_handle];
    match &ty.inner {
        naga::TypeInner::Scalar(s) => u64::from(s.width),
        naga::TypeInner::Vector { size, scalar } => (*size as u64) * u64::from(scalar.width),
        naga::TypeInner::Matrix { columns, rows, scalar } => {
            (*columns as u64) * (*rows as u64) * u64::from(scalar.width)
        }
        naga::TypeInner::Atomic(s) => u64::from(s.width),
        naga::TypeInner::Array {
            base,
            size: naga::ArraySize::Constant(count),
            stride,
        } => {
            let elem = u64::from(*stride).max(compute_type_byte_size(module, *base));
            u64::from(count.get()).saturating_mul(elem)
        }
        naga::TypeInner::Struct { span, .. } => u64::from(*span),
        _ => 0,
    }
}

/// Parse, validate, and reflect an untrusted WGSL shader module against the device's negotiated features.
pub fn validate_wgsl_shader(
    source: &str,
    enabled_features_mask: u32,
) -> Result<ValidatedWgslModule, WgslValidationFailure> {
    check_lexical_nesting(source)?;

    let module = match naga::front::wgsl::parse_str(source) {
        Ok(m) => m,
        Err(parse_err) => {
            let summary = parse_err.emit_to_string(source);
            let mut records = Vec::new();
            let labels: Vec<_> = parse_err.labels().collect();
            if labels.is_empty() {
                let (line_num, line_pos, offset, length) = parse_err.location(source).map_or((1, 1, 0, 0), |loc| {
                    let start = loc.offset as usize;
                    let end = start.saturating_add(loc.length as usize);
                    utf8_span_to_utf16_location(source, start, end)
                });
                records.push(CompilationMessageRecord {
                    message: parse_err.message().to_owned(),
                    kind: CompilationMessageKind::Error,
                    line_num,
                    line_pos,
                    offset,
                    length,
                });
            } else {
                for (span, label) in labels {
                    let (line_num, line_pos, offset, length) = span.to_range().map_or((1, 1, 0, 0), |range| {
                        utf8_span_to_utf16_location(source, range.start, range.end)
                    });
                    let msg = if label.is_empty() {
                        parse_err.message().to_owned()
                    } else {
                        format!("{}: {label}", parse_err.message())
                    };
                    records.push(CompilationMessageRecord {
                        message: msg,
                        kind: CompilationMessageKind::Error,
                        line_num,
                        line_pos,
                        offset,
                        length,
                    });
                }
            }
            return Err(WgslValidationFailure {
                summary,
                messages: records,
            });
        }
    };

    let mut validator = Validator::new(ValidationFlags::all(), capabilities_for_features(enabled_features_mask));
    let module_info = match validator.validate(&module) {
        Ok(info) => info,
        Err(val_err) => {
            let summary = val_err.emit_to_string(source);
            let mut records = Vec::new();
            for (span, desc) in val_err.spans() {
                let (line_num, line_pos, offset, length) = span.to_range().map_or((1, 1, 0, 0), |range| {
                    utf8_span_to_utf16_location(source, range.start, range.end)
                });
                records.push(CompilationMessageRecord {
                    message: format!("{val_err}: {desc}"),
                    kind: CompilationMessageKind::Error,
                    line_num,
                    line_pos,
                    offset,
                    length,
                });
            }
            if records.is_empty() {
                records.push(CompilationMessageRecord {
                    message: val_err.to_string(),
                    kind: CompilationMessageKind::Error,
                    line_num: 1,
                    line_pos: 1,
                    offset: 0,
                    length: 0,
                });
            }
            return Err(WgslValidationFailure {
                summary,
                messages: records,
            });
        }
    };

    let mut compute_entry_points = Vec::new();
    let mut vertex_entry_points = Vec::new();
    let mut fragment_entry_points = Vec::new();
    for (ep_idx, ep) in module.entry_points.iter().enumerate() {
        let ep_info = module_info.get_entry_point(ep_idx);
        let mut workgroup_storage_bytes: u64 = 0;
        let mut max_bind_group_used: Option<u32> = None;

        for (gv_handle, gv) in module.global_variables.iter() {
            if ep_info[gv_handle].is_empty() {
                continue;
            }
            if ep.stage == naga::ShaderStage::Compute && gv.space == naga::AddressSpace::WorkGroup {
                workgroup_storage_bytes =
                    workgroup_storage_bytes.saturating_add(compute_type_byte_size(&module, gv.ty));
            }
            if let Some(binding) = &gv.binding {
                max_bind_group_used = Some(max_bind_group_used.map_or(binding.group, |cur| cur.max(binding.group)));
            }
        }

        match ep.stage {
            naga::ShaderStage::Compute => {
                let has_workgroup_size_overrides = ep
                    .workgroup_size_overrides
                    .map_or([false; 3], |arr| arr.map(|o| o.is_some()));

                compute_entry_points.push(ComputeEntryPointInfo {
                    name: ep.name.clone(),
                    workgroup_size: ep.workgroup_size,
                    has_workgroup_size_overrides,
                    workgroup_storage_bytes,
                    max_bind_group_used,
                });
            }
            naga::ShaderStage::Vertex => {
                vertex_entry_points.push(ShaderEntryPointInfo {
                    name: ep.name.clone(),
                    max_bind_group_used,
                });
            }
            naga::ShaderStage::Fragment => {
                fragment_entry_points.push(ShaderEntryPointInfo {
                    name: ep.name.clone(),
                    max_bind_group_used,
                });
            }
            _ => {}
        }
    }

    let mut overrides = Vec::new();
    for (_, ov) in module.overrides.iter() {
        let key = if let Some(id) = ov.id {
            id.to_string()
        } else if let Some(ref name) = ov.name {
            name.clone()
        } else {
            continue;
        };
        if let naga::TypeInner::Scalar(scalar) = module.types[ov.ty].inner {
            overrides.push(OverrideInfo {
                key,
                scalar_kind: scalar.kind,
                scalar_width: scalar.width,
                has_init: ov.init.is_some(),
            });
        }
    }

    Ok(ValidatedWgslModule {
        compute_entry_points,
        vertex_entry_points,
        fragment_entry_points,
        overrides,
        messages: Vec::new(),
    })
}

/// Validate pipeline override constant identifiers and representability against the WGSL module.
pub fn validate_pipeline_overrides(validated: &ValidatedWgslModule, constants: &[(String, f64)]) -> Result<(), String> {
    for (key, val) in constants {
        let Some(ov) = validated.overrides.iter().find(|o| o.key == *key) else {
            return Err(format!("Unknown pipeline override constant '{key}'"));
        };
        if !val.is_finite() {
            return Err(format!("Pipeline override constant '{key}' must be finite"));
        }
        let valid_value = match (ov.scalar_kind, ov.scalar_width) {
            (naga::ScalarKind::Bool, _) => true,
            (naga::ScalarKind::Sint, 4) => {
                let t = val.trunc();
                t >= f64::from(i32::MIN) && t <= f64::from(i32::MAX)
            }
            (naga::ScalarKind::Uint, 4) => {
                let t = val.trunc();
                t >= 0.0 && t <= f64::from(u32::MAX)
            }
            (naga::ScalarKind::Float, 4) => (*val as f32).is_finite(),
            (naga::ScalarKind::Float, 2) => val.abs() < 65520.0,
            _ => false,
        };
        if !valid_value {
            return Err(format!(
                "Pipeline override constant '{key}' value {val} is out of range for target type"
            ));
        }
    }
    Ok(())
}

/// Validate a compute pipeline's entry point and workgroup limits against negotiated `WebGpuLimits`.
pub fn validate_compute_entry_point<'a>(
    validated: &'a ValidatedWgslModule,
    requested_entry_point: Option<&str>,
    limits: &WebGpuLimits,
) -> Result<&'a ComputeEntryPointInfo, String> {
    let ep = match requested_entry_point {
        Some(name) => validated
            .compute_entry_points
            .iter()
            .find(|e| e.name == name)
            .ok_or_else(|| format!("Compute entry point '{name}' not found in WGSL shader module"))?,
        None => match validated.compute_entry_points.as_slice() {
            [only] => only,
            [] => return Err("Shader module contains no @compute entry points".to_owned()),
            _ => {
                return Err(
                    "entryPoint must be specified when shader module has multiple @compute entry points".to_owned(),
                );
            }
        },
    };

    let [wx, wy, wz] = ep.workgroup_size;
    let [ox, oy, oz] = ep.has_workgroup_size_overrides;
    if (!ox && wx == 0) || (!oy && wy == 0) || (!oz && wz == 0) {
        return Err(format!("Invalid zero workgroup_size({wx}, {wy}, {wz})"));
    }
    if (!ox && wx > limits.max_compute_workgroup_size_x)
        || (!oy && wy > limits.max_compute_workgroup_size_y)
        || (!oz && wz > limits.max_compute_workgroup_size_z)
    {
        return Err(format!(
            "Entry point '{}' workgroup_size({wx}, {wy}, {wz}) exceeds device limits ({}, {}, {})",
            ep.name,
            limits.max_compute_workgroup_size_x,
            limits.max_compute_workgroup_size_y,
            limits.max_compute_workgroup_size_z
        ));
    }
    if !ox && !oy && !oz {
        let total_invocations = u64::from(wx)
            .saturating_mul(u64::from(wy))
            .saturating_mul(u64::from(wz));
        if total_invocations > u64::from(limits.max_compute_invocations_per_workgroup) {
            return Err(format!(
                "Entry point '{}' workgroup invocations ({total_invocations}) exceed maxComputeInvocationsPerWorkgroup ({})",
                ep.name, limits.max_compute_invocations_per_workgroup
            ));
        }
    }
    if ep.workgroup_storage_bytes > u64::from(limits.max_compute_workgroup_storage_size) {
        return Err(format!(
            "Entry point '{}' workgroup storage ({} bytes) exceeds maxComputeWorkgroupStorageSize ({})",
            ep.name, ep.workgroup_storage_bytes, limits.max_compute_workgroup_storage_size
        ));
    }
    if let Some(max_group) = ep.max_bind_group_used
        && max_group >= limits.max_bind_groups
    {
        return Err(format!(
            "Entry point '{}' uses @group({max_group}), exceeding maxBindGroups ({})",
            ep.name, limits.max_bind_groups
        ));
    }

    Ok(ep)
}

pub fn validate_render_entry_point<'a>(
    entry_points: &'a [ShaderEntryPointInfo],
    stage_name: &str,
    requested_entry_point: Option<&str>,
    limits: &WebGpuLimits,
) -> Result<&'a ShaderEntryPointInfo, String> {
    let ep = match requested_entry_point {
        Some(name) => entry_points
            .iter()
            .find(|ep| ep.name == name)
            .ok_or_else(|| format!("{stage_name} entry point '{name}' not found in shader module"))?,
        None => {
            if entry_points.len() == 1 {
                &entry_points[0]
            } else if entry_points.is_empty() {
                return Err(format!("Shader module contains no {stage_name} entry point"));
            } else {
                return Err(format!(
                    "Shader module has multiple {stage_name} entry points; entryPoint must be specified"
                ));
            }
        }
    };
    if let Some(max_group) = ep.max_bind_group_used
        && max_group >= limits.max_bind_groups
    {
        return Err(format!(
            "{stage_name} shader uses bind group {max_group}, exceeding device maxBindGroups={}",
            limits.max_bind_groups
        ));
    }
    Ok(ep)
}
