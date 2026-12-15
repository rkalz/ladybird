/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! GPURenderPipeline, https://www.w3.org/TR/webgpu/#gpurenderpipeline

use libjs_rust::api::{Trace, Vm};
use libwebgpu_wire::{
    BindGroupLayoutId, BlendComponentDesc, BlendFactor, BlendOperation, BlendStateDesc, ColorTargetStateDesc, CullMode,
    DepthStencilStateDesc, FragmentStateDesc, FrontFace, IndexFormat, MultisampleStateDesc, PrimitiveStateDesc,
    PrimitiveTopology, RenderPipelineId, ResourceKind, StencilFaceStateDesc, StencilOperation, VertexAttributeDesc,
    VertexBufferLayoutDesc, VertexFormat, VertexStateDesc, VertexStepMode,
};

use crate::bindings::WebIdlResult;
use crate::bindings::conversions::UsvString;
use crate::bindings::interface::{Ref, Wrappable, allocate};
use crate::bindings::world::BrandedCallContext;
use crate::web_gpu::{LabelSlot, ResourceReleaseGuard};
use crate::web_gpu::gpu::GPUTextureFormat;
use crate::web_gpu::gpu_bind_group_layout::GPUBindGroupLayout;
use crate::web_gpu::gpu_compute_pipeline::{GPUPipelineDescriptorBase, GPUProgrammableStage};
use crate::web_gpu::gpu_device::GPUDevice;
use crate::web_gpu::gpu_sampler::GPUCompareFunction;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum GPUPrimitiveTopology {
    PointList,
    LineList,
    LineStrip,
    TriangleList,
    TriangleStrip,
}

impl From<GPUPrimitiveTopology> for PrimitiveTopology {
    fn from(t: GPUPrimitiveTopology) -> Self {
        match t {
            GPUPrimitiveTopology::PointList => Self::PointList,
            GPUPrimitiveTopology::LineList => Self::LineList,
            GPUPrimitiveTopology::LineStrip => Self::LineStrip,
            GPUPrimitiveTopology::TriangleList => Self::TriangleList,
            GPUPrimitiveTopology::TriangleStrip => Self::TriangleStrip,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum GPUFrontFace {
    Ccw,
    Cw,
}

impl From<GPUFrontFace> for FrontFace {
    fn from(f: GPUFrontFace) -> Self {
        match f {
            GPUFrontFace::Ccw => Self::Ccw,
            GPUFrontFace::Cw => Self::Cw,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum GPUCullMode {
    None,
    Front,
    Back,
}

impl From<GPUCullMode> for CullMode {
    fn from(c: GPUCullMode) -> Self {
        match c {
            GPUCullMode::None => Self::None,
            GPUCullMode::Front => Self::Front,
            GPUCullMode::Back => Self::Back,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum GPUIndexFormat {
    Uint16,
    Uint32,
}

impl From<GPUIndexFormat> for IndexFormat {
    fn from(f: GPUIndexFormat) -> Self {
        match f {
            GPUIndexFormat::Uint16 => Self::Uint16,
            GPUIndexFormat::Uint32 => Self::Uint32,
        }
    }
}

pub(crate) struct GPUPrimitiveState {
    pub(crate) topology: GPUPrimitiveTopology,
    pub(crate) strip_index_format: Option<GPUIndexFormat>,
    pub(crate) front_face: GPUFrontFace,
    pub(crate) cull_mode: GPUCullMode,
    pub(crate) unclipped_depth: bool,
}

impl From<&GPUPrimitiveState> for PrimitiveStateDesc {
    fn from(p: &GPUPrimitiveState) -> Self {
        Self {
            topology: p.topology.into(),
            strip_index_format: p.strip_index_format.map(Into::into),
            front_face: p.front_face.into(),
            cull_mode: p.cull_mode.into(),
            unclipped_depth: p.unclipped_depth,
        }
    }
}

pub(crate) struct GPUMultisampleState {
    pub(crate) count: u32,
    pub(crate) mask: u32,
    pub(crate) alpha_to_coverage_enabled: bool,
}

impl From<&GPUMultisampleState> for MultisampleStateDesc {
    fn from(m: &GPUMultisampleState) -> Self {
        Self {
            count: m.count,
            mask: m.mask,
            alpha_to_coverage_enabled: m.alpha_to_coverage_enabled,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum GPUBlendFactor {
    Zero,
    One,
    Src,
    OneMinusSrc,
    SrcAlpha,
    OneMinusSrcAlpha,
    Dst,
    OneMinusDst,
    DstAlpha,
    OneMinusDstAlpha,
    SrcAlphaSaturated,
    Constant,
    OneMinusConstant,
    Src1,
    OneMinusSrc1,
    Src1Alpha,
    OneMinusSrc1Alpha,
}

impl From<GPUBlendFactor> for BlendFactor {
    fn from(f: GPUBlendFactor) -> Self {
        match f {
            GPUBlendFactor::Zero => Self::Zero,
            GPUBlendFactor::One => Self::One,
            GPUBlendFactor::Src => Self::Src,
            GPUBlendFactor::OneMinusSrc => Self::OneMinusSrc,
            GPUBlendFactor::SrcAlpha => Self::SrcAlpha,
            GPUBlendFactor::OneMinusSrcAlpha => Self::OneMinusSrcAlpha,
            GPUBlendFactor::Dst => Self::Dst,
            GPUBlendFactor::OneMinusDst => Self::OneMinusDst,
            GPUBlendFactor::DstAlpha => Self::DstAlpha,
            GPUBlendFactor::OneMinusDstAlpha => Self::OneMinusDstAlpha,
            GPUBlendFactor::SrcAlphaSaturated => Self::SrcAlphaSaturated,
            GPUBlendFactor::Constant => Self::Constant,
            GPUBlendFactor::OneMinusConstant => Self::OneMinusConstant,
            GPUBlendFactor::Src1 => Self::Src1,
            GPUBlendFactor::OneMinusSrc1 => Self::OneMinusSrc1,
            GPUBlendFactor::Src1Alpha => Self::Src1Alpha,
            GPUBlendFactor::OneMinusSrc1Alpha => Self::OneMinusSrc1Alpha,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum GPUBlendOperation {
    Add,
    Subtract,
    ReverseSubtract,
    Min,
    Max,
}

impl From<GPUBlendOperation> for BlendOperation {
    fn from(o: GPUBlendOperation) -> Self {
        match o {
            GPUBlendOperation::Add => Self::Add,
            GPUBlendOperation::Subtract => Self::Subtract,
            GPUBlendOperation::ReverseSubtract => Self::ReverseSubtract,
            GPUBlendOperation::Min => Self::Min,
            GPUBlendOperation::Max => Self::Max,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct GPUBlendComponent {
    pub(crate) operation: GPUBlendOperation,
    pub(crate) src_factor: GPUBlendFactor,
    pub(crate) dst_factor: GPUBlendFactor,
}

#[derive(Clone, Copy)]
pub(crate) struct GPUBlendState {
    pub(crate) color: GPUBlendComponent,
    pub(crate) alpha: GPUBlendComponent,
}

#[derive(Clone, Copy)]
pub(crate) struct GPUColorTargetState {
    pub(crate) format: GPUTextureFormat,
    pub(crate) blend: Option<GPUBlendState>,
    pub(crate) write_mask: u32,
}

pub(crate) struct GPUFragmentState {
    pub(crate) parent: GPUProgrammableStage,
    pub(crate) targets: Vec<Option<GPUColorTargetState>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum GPUStencilOperation {
    Keep,
    Zero,
    Replace,
    Invert,
    IncrementClamp,
    DecrementClamp,
    IncrementWrap,
    DecrementWrap,
}

impl From<GPUStencilOperation> for StencilOperation {
    fn from(o: GPUStencilOperation) -> Self {
        match o {
            GPUStencilOperation::Keep => Self::Keep,
            GPUStencilOperation::Zero => Self::Zero,
            GPUStencilOperation::Replace => Self::Replace,
            GPUStencilOperation::Invert => Self::Invert,
            GPUStencilOperation::IncrementClamp => Self::IncrementClamp,
            GPUStencilOperation::DecrementClamp => Self::DecrementClamp,
            GPUStencilOperation::IncrementWrap => Self::IncrementWrap,
            GPUStencilOperation::DecrementWrap => Self::DecrementWrap,
        }
    }
}

pub(crate) struct GPUStencilFaceState {
    pub(crate) compare: GPUCompareFunction,
    pub(crate) fail_op: GPUStencilOperation,
    pub(crate) depth_fail_op: GPUStencilOperation,
    pub(crate) pass_op: GPUStencilOperation,
}

pub(crate) struct GPUDepthStencilState {
    pub(crate) format: GPUTextureFormat,
    pub(crate) depth_write_enabled: Option<bool>,
    pub(crate) depth_compare: Option<GPUCompareFunction>,
    pub(crate) stencil_front: GPUStencilFaceState,
    pub(crate) stencil_back: GPUStencilFaceState,
    pub(crate) stencil_read_mask: u32,
    pub(crate) stencil_write_mask: u32,
    pub(crate) depth_bias: i32,
    pub(crate) depth_bias_slope_scale: f32,
    pub(crate) depth_bias_clamp: f32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum GPUVertexFormat {
    Uint8,
    Uint8x2,
    Uint8x4,
    Sint8,
    Sint8x2,
    Sint8x4,
    Unorm8,
    Unorm8x2,
    Unorm8x4,
    Snorm8,
    Snorm8x2,
    Snorm8x4,
    Uint16,
    Uint16x2,
    Uint16x4,
    Sint16,
    Sint16x2,
    Sint16x4,
    Unorm16,
    Unorm16x2,
    Unorm16x4,
    Snorm16,
    Snorm16x2,
    Snorm16x4,
    Float16,
    Float16x2,
    Float16x4,
    Float32,
    Float32x2,
    Float32x3,
    Float32x4,
    Uint32,
    Uint32x2,
    Uint32x3,
    Uint32x4,
    Sint32,
    Sint32x2,
    Sint32x3,
    Sint32x4,
    Unorm1010102,
    Unorm8x4Bgra,
    Snorm1010102,
}

impl From<GPUVertexFormat> for VertexFormat {
    fn from(f: GPUVertexFormat) -> Self {
        match f {
            GPUVertexFormat::Uint8 => Self::Uint8,
            GPUVertexFormat::Uint8x2 => Self::Uint8x2,
            GPUVertexFormat::Uint8x4 => Self::Uint8x4,
            GPUVertexFormat::Sint8 => Self::Sint8,
            GPUVertexFormat::Sint8x2 => Self::Sint8x2,
            GPUVertexFormat::Sint8x4 => Self::Sint8x4,
            GPUVertexFormat::Unorm8 => Self::Unorm8,
            GPUVertexFormat::Unorm8x2 => Self::Unorm8x2,
            GPUVertexFormat::Unorm8x4 => Self::Unorm8x4,
            GPUVertexFormat::Snorm8 => Self::Snorm8,
            GPUVertexFormat::Snorm8x2 => Self::Snorm8x2,
            GPUVertexFormat::Snorm8x4 => Self::Snorm8x4,
            GPUVertexFormat::Uint16 => Self::Uint16,
            GPUVertexFormat::Uint16x2 => Self::Uint16x2,
            GPUVertexFormat::Uint16x4 => Self::Uint16x4,
            GPUVertexFormat::Sint16 => Self::Sint16,
            GPUVertexFormat::Sint16x2 => Self::Sint16x2,
            GPUVertexFormat::Sint16x4 => Self::Sint16x4,
            GPUVertexFormat::Unorm16 => Self::Unorm16,
            GPUVertexFormat::Unorm16x2 => Self::Unorm16x2,
            GPUVertexFormat::Unorm16x4 => Self::Unorm16x4,
            GPUVertexFormat::Snorm16 => Self::Snorm16,
            GPUVertexFormat::Snorm16x2 => Self::Snorm16x2,
            GPUVertexFormat::Snorm16x4 => Self::Snorm16x4,
            GPUVertexFormat::Float16 => Self::Float16,
            GPUVertexFormat::Float16x2 => Self::Float16x2,
            GPUVertexFormat::Float16x4 => Self::Float16x4,
            GPUVertexFormat::Float32 => Self::Float32,
            GPUVertexFormat::Float32x2 => Self::Float32x2,
            GPUVertexFormat::Float32x3 => Self::Float32x3,
            GPUVertexFormat::Float32x4 => Self::Float32x4,
            GPUVertexFormat::Uint32 => Self::Uint32,
            GPUVertexFormat::Uint32x2 => Self::Uint32x2,
            GPUVertexFormat::Uint32x3 => Self::Uint32x3,
            GPUVertexFormat::Uint32x4 => Self::Uint32x4,
            GPUVertexFormat::Sint32 => Self::Sint32,
            GPUVertexFormat::Sint32x2 => Self::Sint32x2,
            GPUVertexFormat::Sint32x3 => Self::Sint32x3,
            GPUVertexFormat::Sint32x4 => Self::Sint32x4,
            GPUVertexFormat::Unorm1010102 => Self::Unorm10_10_10_2,
            GPUVertexFormat::Unorm8x4Bgra => Self::Unorm8x4Bgra,
            GPUVertexFormat::Snorm1010102 => Self::Snorm10_10_10_2,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum GPUVertexStepMode {
    Vertex,
    Instance,
}

impl From<GPUVertexStepMode> for VertexStepMode {
    fn from(s: GPUVertexStepMode) -> Self {
        match s {
            GPUVertexStepMode::Vertex => Self::Vertex,
            GPUVertexStepMode::Instance => Self::Instance,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct GPUVertexAttribute {
    pub(crate) format: GPUVertexFormat,
    pub(crate) offset: u64,
    pub(crate) shader_location: u32,
}

#[derive(Clone)]
pub(crate) struct GPUVertexBufferLayout {
    pub(crate) array_stride: u64,
    pub(crate) step_mode: GPUVertexStepMode,
    pub(crate) attributes: Vec<GPUVertexAttribute>,
}

pub(crate) struct GPUVertexState {
    pub(crate) parent: GPUProgrammableStage,
    pub(crate) buffers: Vec<Option<GPUVertexBufferLayout>>,
}

pub(crate) struct GPURenderPipelineDescriptor {
    pub(crate) parent: GPUPipelineDescriptorBase,
    pub(crate) vertex: GPUVertexState,
    pub(crate) primitive: GPUPrimitiveState,
    pub(crate) depth_stencil: Option<GPUDepthStencilState>,
    pub(crate) multisample: GPUMultisampleState,
    pub(crate) fragment: Option<GPUFragmentState>,
}

pub(crate) fn convert_vertex_state(v: &GPUVertexState) -> VertexStateDesc {
    VertexStateDesc {
        module: v.parent.module.id(),
        entry_point: v.parent.entry_point.as_ref().map(|s| s.to_utf8()),
        constants: v.parent.constants.iter().map(|(k, val)| (k.to_utf8(), *val)).collect(),
        buffers: v
            .buffers
            .iter()
            .map(|opt| {
                opt.as_ref().map(|b| VertexBufferLayoutDesc {
                    array_stride: b.array_stride,
                    step_mode: b.step_mode.into(),
                    attributes: b
                        .attributes
                        .iter()
                        .map(|a| VertexAttributeDesc {
                            format: a.format.into(),
                            offset: a.offset,
                            shader_location: a.shader_location,
                        })
                        .collect(),
                })
            })
            .collect(),
    }
}

pub(crate) fn convert_depth_stencil_state(ds: &GPUDepthStencilState) -> DepthStencilStateDesc {
    let map_face = |f: &GPUStencilFaceState| StencilFaceStateDesc {
        compare: f.compare.into(),
        fail_op: f.fail_op.into(),
        depth_fail_op: f.depth_fail_op.into(),
        pass_op: f.pass_op.into(),
    };
    DepthStencilStateDesc {
        format: ds.format.into(),
        depth_write_enabled: ds.depth_write_enabled,
        depth_compare: ds.depth_compare.map(Into::into),
        stencil_front: map_face(&ds.stencil_front),
        stencil_back: map_face(&ds.stencil_back),
        stencil_read_mask: ds.stencil_read_mask,
        stencil_write_mask: ds.stencil_write_mask,
        depth_bias: ds.depth_bias,
        depth_bias_slope_scale: ds.depth_bias_slope_scale,
        depth_bias_clamp: ds.depth_bias_clamp,
    }
}

pub(crate) fn convert_fragment_state(f: &GPUFragmentState) -> FragmentStateDesc {
    let map_comp = |c: &GPUBlendComponent| BlendComponentDesc {
        operation: c.operation.into(),
        src_factor: c.src_factor.into(),
        dst_factor: c.dst_factor.into(),
    };
    FragmentStateDesc {
        module: f.parent.module.id(),
        entry_point: f.parent.entry_point.as_ref().map(|s| s.to_utf8()),
        constants: f.parent.constants.iter().map(|(k, val)| (k.to_utf8(), *val)).collect(),
        targets: f
            .targets
            .iter()
            .map(|opt| {
                opt.as_ref().map(|t| ColorTargetStateDesc {
                    format: t.format.into(),
                    blend: t.blend.as_ref().map(|b| BlendStateDesc {
                        color: map_comp(&b.color),
                        alpha: map_comp(&b.alpha),
                    }),
                    write_mask: t.write_mask,
                })
            })
            .collect(),
    }
}

#[derive(Trace)]
pub(crate) struct GPURenderPipeline {
    device: Ref<GPUDevice>,
    #[gc(untraced)]
    pipeline_id: RenderPipelineId,
    #[gc(untraced)]
    is_auto_layout: bool,
    #[gc(untraced)]
    auto_layout_ids: Vec<BindGroupLayoutId>,
    #[gc(untraced)]
    explicit_layouts: Vec<Ref<GPUBindGroupLayout>>,
    #[gc(untraced)]
    invalid: bool,
    #[gc(untraced)]
    label: LabelSlot,
    #[gc(untraced)]
    _release: ResourceReleaseGuard,
}

impl Wrappable for GPURenderPipeline {}

impl GPURenderPipeline {
    pub(crate) fn create(
        vm: &Vm,
        device: Ref<GPUDevice>,
        pipeline_id: RenderPipelineId,
        is_auto_layout: bool,
        auto_layout_ids: Vec<BindGroupLayoutId>,
        explicit_layouts: Vec<Ref<GPUBindGroupLayout>>,
        invalid: bool,
        label: &UsvString,
    ) -> Ref<Self> {
        let release_id = if pipeline_id.is_valid() { pipeline_id.0 } else { 0 };
        let client_generation = device.client_generation();
        allocate(vm, |_| Self {
            device,
            pipeline_id,
            is_auto_layout,
            auto_layout_ids,
            explicit_layouts,
            invalid,
            label: LabelSlot::new(label),
            _release: ResourceReleaseGuard::new(client_generation, ResourceKind::RenderPipeline, release_id),
        })
    }

    pub(crate) fn device(&self) -> Ref<GPUDevice> {
        self.device
    }

    pub(crate) fn id(&self) -> RenderPipelineId {
        self.pipeline_id
    }

    pub(crate) fn is_invalid(&self) -> bool {
        self.invalid
    }

    pub(crate) fn label(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<UsvString> {
        Ok(self.label.get())
    }

    pub(crate) fn set_label(&self, _: &BrandedCallContext<'_>, value: UsvString) -> WebIdlResult<()> {
        self.label.set(value);
        Ok(())
    }

    pub(crate) fn get_bind_group_layout(
        &self,
        cx: &BrandedCallContext<'_>,
        index: u32,
    ) -> WebIdlResult<Ref<GPUBindGroupLayout>> {
        let vm = cx.vm();
        let max_bgs = self.device.raw_limits().max_bind_groups;
        if index >= max_bgs {
            self.device.record_client_validation_error(
                vm,
                &format!("getBindGroupLayout({index}) exceeds maxBindGroups={max_bgs}"),
            );
            return Ok(GPUBindGroupLayout::create(
                vm,
                self.device,
                BindGroupLayoutId::INVALID,
                true,
                &UsvString::from_ascii(b""),
            ));
        }
        if !self.is_auto_layout {
            if let Some(bgl) = self.explicit_layouts.get(index as usize) {
                return Ok(*bgl);
            }
            self.device.record_client_validation_error(
                vm,
                &format!("getBindGroupLayout({index}) not present in explicit pipeline layout"),
            );
            return Ok(GPUBindGroupLayout::create(
                vm,
                self.device,
                BindGroupLayoutId::INVALID,
                true,
                &UsvString::from_ascii(b""),
            ));
        }

        let bgl_id = self
            .auto_layout_ids
            .get(index as usize)
            .copied()
            .unwrap_or(BindGroupLayoutId::INVALID);
        if bgl_id == BindGroupLayoutId::INVALID {
            let out_id = if let Some(client) = self.device.live_client()
                && self.pipeline_id.is_valid()
            {
                client.get_render_pipeline_bind_group_layout(self.pipeline_id, index)
            } else {
                BindGroupLayoutId::INVALID
            };
            return Ok(GPUBindGroupLayout::create(
                vm,
                self.device,
                out_id,
                self.invalid || !out_id.is_valid(),
                &UsvString::from_ascii(b""),
            ));
        }
        Ok(GPUBindGroupLayout::create(
            vm,
            self.device,
            bgl_id,
            self.invalid,
            &UsvString::from_ascii(b""),
        ))
    }
}
