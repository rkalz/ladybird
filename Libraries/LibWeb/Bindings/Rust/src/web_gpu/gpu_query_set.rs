/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

//! GPUQuerySet, https://www.w3.org/TR/webgpu/#gpuqueryset

use core::cell::Cell;

use libjs_rust::api::{Trace, Vm};
use libwebgpu_wire::{QuerySetId, QuerySetKind, ResourceKind};

use crate::bindings::WebIdlResult;
use crate::bindings::conversions::UsvString;
use crate::bindings::interface::{Ref, Wrappable, allocate};
use crate::bindings::world::BrandedCallContext;
use crate::web_gpu::{LabelSlot, ResourceReleaseGuard};
use crate::web_gpu::gpu_device::GPUDevice;
use crate::web_gpu::gpu_object_base::GPUObjectDescriptorBase;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum GPUQueryType {
    Occlusion,
    Timestamp,
}

impl From<GPUQueryType> for QuerySetKind {
    fn from(value: GPUQueryType) -> Self {
        match value {
            GPUQueryType::Occlusion => Self::Occlusion,
            GPUQueryType::Timestamp => Self::Timestamp,
        }
    }
}

pub(crate) struct GPUQuerySetDescriptor {
    pub(crate) parent: GPUObjectDescriptorBase,
    pub(crate) count: u32,
    pub(crate) r#type: GPUQueryType,
}

#[derive(Trace)]
pub(crate) struct GPUQuerySet {
    device: Ref<GPUDevice>,
    #[gc(untraced)]
    query_set_id: QuerySetId,
    #[gc(untraced)]
    r#type: GPUQueryType,
    count: u32,
    destroyed: Cell<bool>,
    #[gc(untraced)]
    invalid: bool,
    #[gc(untraced)]
    label: LabelSlot,
    #[gc(untraced)]
    _release: ResourceReleaseGuard,
}

impl Wrappable for GPUQuerySet {}

impl GPUQuerySet {
    pub(crate) fn create(
        vm: &Vm,
        device: Ref<GPUDevice>,
        query_set_id: QuerySetId,
        r#type: GPUQueryType,
        count: u32,
        invalid: bool,
        label: &UsvString,
    ) -> Ref<Self> {
        let release_id = if query_set_id.is_valid() { query_set_id.0 } else { 0 };
        let client_generation = device.client_generation();
        allocate(vm, |_| Self {
            device,
            query_set_id,
            r#type,
            count,
            destroyed: Cell::new(false),
            invalid,
            label: LabelSlot::new(label),
            _release: ResourceReleaseGuard::new(client_generation, ResourceKind::QuerySet, release_id),
        })
    }

    pub(crate) fn device(&self) -> Ref<GPUDevice> {
        self.device
    }

    pub(crate) fn id(&self) -> QuerySetId {
        self.query_set_id
    }

    pub(crate) fn is_invalid(&self) -> bool {
        self.invalid
    }

    pub(crate) fn r#type(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<GPUQueryType> {
        Ok(self.r#type)
    }

    pub(crate) fn count(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<u32> {
        Ok(self.count)
    }

    pub(crate) fn destroy(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<()> {
        if !self.destroyed.replace(true)
            && let Some(client) = self.device.live_client()
        {
            client.destroy_query_set(self.query_set_id);
        }
        Ok(())
    }

    pub(crate) fn label(&self, _: &BrandedCallContext<'_>) -> WebIdlResult<UsvString> {
        Ok(self.label.get())
    }

    pub(crate) fn set_label(&self, _: &BrandedCallContext<'_>, value: UsvString) -> WebIdlResult<()> {
        self.label.set(value);
        Ok(())
    }
}
