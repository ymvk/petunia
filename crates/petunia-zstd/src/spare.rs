// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Decoding into a vector's spare capacity, the crate's one `unsafe` block.
//!
//! A frame of declared size decodes straight into the capacity past the
//! vector's length, as `MaybeUninit` bytes, which skips the zero fill a safe
//! resize would make first. The decode itself is safe code; only the final
//! `set_len` is not. The safe twin is [`Decoder::decode_frame`] into a zeroed
//! slice, which the tests hold to the same output.

#![allow(unsafe_code)]

use crate::{Decoded, Decoder, Error, FrameHeader};

/// Decode the frame `h` heads, of declared size `n`, appending it to `out`.
/// `out` is unchanged on error.
pub(crate) fn decode_declared(dec: &mut Decoder, h: &FrameHeader, input: &[u8], out: &mut Vec<u8>, n: usize) -> Result<usize, Error> {
    out.reserve(n);
    let len = out.len();
    let spare = &mut out.spare_capacity_mut()[..n];
    let Decoded { consumed, written } = dec.frame_into(h, input, spare)?;
    debug_assert_eq!(written, n);
    // SAFETY: `frame_into` returned `Ok`, so it wrote `spare[..written]` front
    // to back. Every store into the slice goes through `copy::Output` or
    // `copy_within` of bytes already written and stores an initialized byte,
    // so every byte before `written` is initialized. `written` equals the
    // declared size `n` (checked by `frame_into`), which `reserve` made spare
    // capacity past `len`.
    unsafe { out.set_len(len + written) };
    Ok(consumed)
}

/// Decode the frame `h` heads into `out` through the same instantiation of
/// the frame decoder as [`decode_declared`].
pub(crate) fn decode_slice(dec: &mut Decoder, h: &FrameHeader, input: &[u8], out: &mut [u8]) -> Result<Decoded, Error> {
    dec.frame_into(h, input, as_uninit(out))
}

/// Decode one block into `out`'s buffer starting at `start` (with `pos` bytes
/// already initialized past `start` and capacity reserved up to `start + want`),
/// updating `out.len()` on success without zero-filling spare capacity first.
#[allow(clippy::too_many_arguments)]
pub(crate) fn block_growing(
    dec: &mut Decoder,
    h: &FrameHeader,
    input: &[u8],
    ip: &mut usize,
    out: &mut Vec<u8>,
    start: usize,
    want: usize,
    pos: &mut usize,
) -> Result<bool, Error> {
    let need_extra = (start + want).saturating_sub(out.len());
    out.reserve(need_extra);
    // SAFETY: `reserve` guaranteed `out.capacity() >= start + want`, so
    // `out.as_mut_ptr().add(start)` has `want` valid bytes of allocation.
    // Bytes `0..*pos` are initialized; `Decoder::block` only reads `< *pos`
    // and writes initialized bytes front to back through `Output` or
    // `copy_within`.
    let view = unsafe {
        std::slice::from_raw_parts_mut(out.as_mut_ptr().add(start).cast::<std::mem::MaybeUninit<u8>>(), want)
    };
    let last = dec.block(h, input, ip, view, pos)?;
    // SAFETY: `dec.block` wrote initialized bytes through `*pos` past `start`,
    // and `*pos <= want <= out.capacity() - start`.
    unsafe { out.set_len(start + *pos) };
    Ok(last)
}

/// `out` viewed as `MaybeUninit` bytes. Private to this module, and handed
/// only to the frame decoder.
fn as_uninit(out: &mut [u8]) -> &mut [std::mem::MaybeUninit<u8>] {
    // SAFETY: `MaybeUninit<u8>` has the layout of `u8`. The view goes only to
    // the frame decoder, whose stores all go through `copy::Output` or
    // `copy_within` of bytes already written, and so store initialized bytes:
    // `out` is still fully initialized when the borrow ends.
    unsafe { &mut *(out as *mut [u8] as *mut [std::mem::MaybeUninit<u8>]) }
}
