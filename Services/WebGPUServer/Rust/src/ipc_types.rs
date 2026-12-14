/*
 * Copyright (c) 2026-present, the Ladybird developers.
 *
 * SPDX-License-Identifier: BSD-2-Clause
 */

#![allow(non_camel_case_types)]

pub use libcore_rust::anonymous_buffer::AnonymousBuffer as Core_AnonymousBuffer;
pub use libipc_rust::TransportHandle as IPC_TransportHandle;
use libipc_rust::wire::{Decode, DecodeError, Decoder, Encode, EncodeError, Encoder};

#[derive(Debug)]
pub enum WebGPU_SurfaceHandle {
    #[cfg(target_os = "macos")]
    IOSurface(libipc_rust::mach::MachPort),
    SharedSlab {
        slab_id: u64,
        buffer: Core_AnonymousBuffer,
    },
}

impl Encode for WebGPU_SurfaceHandle {
    fn encode(&self, _encoder: &mut Encoder) -> Result<(), EncodeError> {
        Err(EncodeError::InvalidValue(
            "WebGPU_SurfaceHandle must be moved with encode_owned",
        ))
    }

    fn encode_owned(self, encoder: &mut Encoder) -> Result<(), EncodeError> {
        match self {
            #[cfg(target_os = "macos")]
            Self::IOSurface(port) => {
                encoder.encode(&0u8)?;
                encoder.append_attachment(libipc_rust::Attachment::from_mach_port(
                    port,
                    libipc_rust::mach::MACH_MSG_TYPE_MOVE_SEND,
                ));
                Ok(())
            }
            Self::SharedSlab { slab_id, buffer } => {
                encoder.encode(&1u8)?;
                encoder.encode(&slab_id)?;
                encoder.encode_owned(buffer)?;
                Ok(())
            }
        }
    }
}

impl Decode for WebGPU_SurfaceHandle {
    const MIN_ENCODED_SIZE: usize = 1;

    fn decode(decoder: &mut Decoder<'_>) -> Result<Self, DecodeError> {
        match decoder.decode::<u8>()? {
            #[cfg(target_os = "macos")]
            0 => {
                let attachment = decoder.take_attachment()?;
                let (port, _) = attachment.into_mach_port();
                Ok(Self::IOSurface(port))
            }
            1 => {
                let slab_id = decoder.decode()?;
                let buffer = decoder.decode()?;
                Ok(Self::SharedSlab { slab_id, buffer })
            }
            _ => Err(DecodeError::InvalidValue("WebGPU_SurfaceHandle")),
        }
    }
}

include!(concat!(env!("OUT_DIR"), "/WebGPUClientEndpoint.rs"));
include!(concat!(env!("OUT_DIR"), "/WebGPUServerEndpoint.rs"));
include!(concat!(env!("OUT_DIR"), "/WebGPUServerControlEndpoint.rs"));
include!(concat!(env!("OUT_DIR"), "/WebGPUServerControlClientEndpoint.rs"));
