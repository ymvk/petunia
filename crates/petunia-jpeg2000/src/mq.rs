// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! MQ arithmetic decoder (Annex C of ISO/IEC 15444-1).
//!
//! Implementation conventions, all of which the rest of the crate depends on.
//!
//! - `MQ_STATES`: the 94-entry state table (47 Qe values x 2 MPS) of
//!   Table C.2. Each entry's `nmps` / `nlps` are indices back into this
//!   same array, encoding both the next-probability transition and the
//!   MPS-switch behaviour.
//! - `bp` indexes the LAST EXAMINED byte, not the next one to read. The
//!   `bytein` and `init_decoder` sequences below are written against that
//!   convention; changing it silently desynchronises the decoder.
//! - `bytein` reads `bp[+1]` and inspects `bp[0]` for the 0xFF stuffing
//!   flag (C.3.4).
//! - `init_decoder` performs `c = bp[0] << 16`, one `bytein`, then
//!   `c <<= 7`, `ct -= 7`, `a = 0x8000` (INITDEC, Figure C.10).
//! - `renormalize` loops while `a < 0x8000` (RENORMD, Figure C.9), and so
//!   always runs its body at least once.
//! - A codestream may legally end mid-interval, so reads past the end of
//!   the segment synthesise 0xFF rather than failing (C.3.4 marker
//!   handling). The reader substitutes on read instead of appending sentinel
//!   bytes, which keeps the input slice borrowed and copy-free.

x86_v3_items! {
pub const NUM_CONTEXTS: usize = 19;

/// Slots in a context array: [`NUM_CONTEXTS`] rounded up to a power of two, so
/// that `cx & (CONTEXT_SLOTS - 1)` is in bounds whatever `cx` is and indexing
/// needs no check. The slots past [`NUM_CONTEXTS`] are never coded with.
pub const CONTEXT_SLOTS: usize = 32;

/// One context's probability state.
///
/// Packs the state's `Qe` (bits 16..32), its MPS (bit 8) and its index into
/// `MQ_STATES` (bits 0..8), so a decode reads `Qe` and the MPS from the context
/// word alone. The index is needed only on a state transition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContextState {
    packed: u32,
}

impl Default for ContextState {
    fn default() -> Self {
        Self::from_state(0)
    }
}

impl ContextState {
    /// The context in state `state`, an index into Table C.2.
    pub const fn from_state(state: u16) -> Self {
        Self { packed: PACKED[state as usize] }
    }

    /// The context's index into Table C.2.
    pub const fn state(self) -> u16 {
        (self.packed & 0xFF) as u16
    }

    #[inline(always)]
    const fn qeval(self) -> u32 {
        self.packed >> 16
    }

    #[inline(always)]
    const fn mps(self) -> u8 {
        ((self.packed >> 8) & 1) as u8
    }

    /// The state after an MPS renormalisation.
    #[inline(always)]
    const fn next_mps(self) -> Self {
        Self { packed: NEXT_MPS[(self.packed & 0xFF) as usize] }
    }

    /// The state after an LPS renormalisation.
    #[inline(always)]
    const fn next_lps(self) -> Self {
        Self { packed: NEXT_LPS[(self.packed & 0xFF) as usize] }
    }
}

pub struct MqDecoder<'a> {
    pub(crate) bytes: &'a [u8],
    /// Index of the LAST EXAMINED byte, not the next one to read.
    ///
    /// Valid range [0, bytes.len()]; values past bytes.len()-1 conceptually
    /// point at the synthetic 0xFF bytes past the segment end.
    pub(crate) bp: isize,
    pub(crate) c: u32,
    pub(crate) a: u32,
    pub(crate) ct: u32,
    /// Indices into `MQ_STATES`, one per context.
    pub(crate) contexts: [ContextState; CONTEXT_SLOTS],
}

impl<'a> MqDecoder<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        let mut d = MqDecoder {
            bytes,
            bp: 0,
            c: 0,
            a: 0,
            ct: 0,
            contexts: [ContextState::default(); CONTEXT_SLOTS],
        };
        d.init_contexts_default();
        d.init_decoder();
        d
    }

    pub fn set_context(&mut self, cx: usize, state: ContextState) {
        self.contexts[cx] = state;
    }

    /// Re-initialize all contexts to their JPEG 2000 defaults (used for the
    /// RESET code-block style bit).
    ///
    /// Does not touch `bp`, `a`, `c` or `ct`, and changes only the probability
/// state per
    /// context.
    pub fn reset_contexts(&mut self) {
        self.init_contexts_default();
    }

    /// DECODE (ISO/IEC 15444-1 Figure C.6).
    pub fn decode(&mut self, cx: usize) -> u8 {
        let qeval = self.contexts[cx].qeval();
        let mps = self.contexts[cx].mps();

        self.a = self.a.wrapping_sub(qeval);
        let d: u8;
        if (self.c >> 16) < qeval {
            // LPS path - always renorm.
            d = self.lps_exchange(cx, qeval, mps);
            self.renormalize();
        } else {
            self.c = self.c.wrapping_sub(qeval << 16);
            if (self.a & 0x8000) == 0 {
                d = self.mps_exchange(cx, qeval, mps);
                self.renormalize();
            } else {
                d = mps;
            }
        }
        d
    }

    /// LPSEXCHANGE (Figure C.8).
    fn lps_exchange(&mut self, cx: usize, qeval: u32, mps: u8) -> u8 {
        let s = self.contexts[cx];
        if self.a < qeval {
            self.a = qeval;
            self.contexts[cx] = s.next_mps();
            mps
        } else {
            self.a = qeval;
            self.contexts[cx] = s.next_lps();
            1 - mps
        }
    }

    /// MPSEXCHANGE (Figure C.7).
    fn mps_exchange(&mut self, cx: usize, qeval: u32, mps: u8) -> u8 {
        let s = self.contexts[cx];
        if self.a < qeval {
            self.contexts[cx] = s.next_lps();
            1 - mps
        } else {
            self.contexts[cx] = s.next_mps();
            mps
        }
    }

    /// Raw, bypass bit read, used by the lazy code-block-style passes.
    pub fn raw_read_bit(&mut self) -> u8 {
        if self.ct == 0 {
            self.byte_in_raw();
        }
        self.ct -= 1;
        ((self.c >> self.ct) & 1) as u8
    }

    fn byte_in_raw(&mut self) {
        // Bypass-mode byte fill. A 0xFF is followed by a stuffed bit, so
        // the next byte yields 7 bits, not 8.
        if self.c == 0xff {
            let next = self.read_byte(self.bp + 1);
            if next > 0x8f {
                self.c = 0xff;
                self.ct = 8;
            } else {
                self.bp += 1;
                self.c = next as u32;
                self.ct = 7;
            }
        } else {
            let next = self.read_byte(self.bp + 1);
            self.bp += 1;
            self.c = next as u32;
            self.ct = 8;
        }
    }

    fn init_contexts_default(&mut self) {
        // Initial index per context, from ISO/IEC 15444-1 Table D.7:
        //   All contexts -> state 0.
        //   cx 0 (CTXNO_ZC) -> qe_idx=4, mps=0 -> state 8.
        //   cx 17 (CTXNO_AGG) -> qe_idx=3, mps=0 -> state 6.
        //   cx 18 (CTXNO_UNI) -> qe_idx=46, mps=0 -> state 92.
        for cx in &mut self.contexts {
            *cx = ContextState::from_state(0);
        }
        self.contexts[0] = ContextState::from_state(8);
        self.contexts[17] = ContextState::from_state(6);
        self.contexts[18] = ContextState::from_state(92);
    }

    /// Re-bind this decoder to a new byte slice and re-initialise either the MQ
    /// or the RAW (LAZY bypass) state machine.
    ///
    /// Contexts are NOT reset, so a caller that needs a context reset must
    /// also call `reset_contexts()`.
    pub fn reinit(&mut self, bytes: &'a [u8], raw: bool) {
        self.bytes = bytes;
        if raw {
            // RAW (bypass). bp = -1 so the first `raw_read_bit` triggers a
            // `byte_in_raw` that loads bytes[0]; c = 0 (not 0xff) so the
            // first byte is not treated as stuffed.
            self.bp = -1;
            self.c = 0;
            self.ct = 0;
        } else {
            // MQ: INITDEC (Figure C.10).
            self.bp = 0;
            if bytes.is_empty() {
                self.c = 0xff << 16;
            } else {
                self.c = (bytes[0] as u32) << 16;
            }
            self.byte_in();
            self.c <<= 7;
            self.ct = self.ct.saturating_sub(7);
            self.a = 0x8000;
        }
    }

    /// INITDEC (ISO/IEC 15444-1 Figure C.10).
    fn init_decoder(&mut self) {
        self.bp = 0;
        if self.bytes.is_empty() {
            self.c = 0xff << 16;
        } else {
            self.c = (self.bytes[0] as u32) << 16;
        }
        self.byte_in();
        self.c <<= 7;
        self.ct = self.ct.saturating_sub(7);
        self.a = 0x8000;
    }

    /// BYTEIN (Figure C.11).
    ///
    /// Reads `bp[+1]` and advances.
    fn byte_in(&mut self) {
        let current = self.read_byte(self.bp);
        let next = self.read_byte(self.bp + 1);
        if current == 0xff {
            if next > 0x8f {
                // Synthetic end-of-stream marker - fill register and
                // pin bp (don't advance).
                self.c = self.c.wrapping_add(0xff00);
                self.ct = 8;
            } else {
                self.bp += 1;
                self.c = self.c.wrapping_add((next as u32) << 9);
                self.ct = 7;
            }
        } else {
            self.bp += 1;
            self.c = self.c.wrapping_add((next as u32) << 8);
            self.ct = 8;
        }
    }

    /// Byte at position `i`.
    ///
    /// Reads past the end return 0xFF, standing in for the marker bytes that
    /// terminate a truncated interval.
    fn read_byte(&self, i: isize) -> u8 {
        if i < 0 {
            return 0;
        }
        let i = i as usize;
        if i < self.bytes.len() {
            self.bytes[i]
        } else {
            0xff
        }
    }

    /// RENORMD (Figure C.9).
    fn renormalize(&mut self) {
        loop {
            if self.ct == 0 {
                self.byte_in();
            }
            self.a <<= 1;
            self.c <<= 1;
            self.ct -= 1;
            if self.a >= 0x8000 {
                break;
            }
        }
    }
}

// ---- Local-state MQ decode path ----------------------------------
// The functions below are semantically equivalent to the methods on
// `MqDecoder` but take the register state (`a`, `c`, `ct`, `bp`) by
// `&mut` reference to function locals. Hot-loop callers in
// `ebcot.rs` hoist `self.mq.a/c/ct/bp` into stack locals at pass
// entry, call these helpers thousands of times without touching the
// struct fields, and write back at pass exit. This keeps the locals in
// registers across the loop instead of reloading them through `&mut self`
// on every symbol.

/// Read one byte for the MQ stream, updating the caller's local state.
#[inline(always)]
#[allow(unsafe_code)]
fn byte_in_local(bytes: &[u8], bp: &mut isize, c: &mut u32, ct: &mut u32) {
    let p = *bp as usize;
    let (current, next) = if p.checked_add(1).is_some_and(|n| n < bytes.len()) {
        // SAFETY: `p < p + 1 < bytes.len()`.
        unsafe { (*bytes.get_unchecked(p), *bytes.get_unchecked(p + 1)) }
    } else {
        (read_byte_raw(bytes, *bp), read_byte_raw(bytes, *bp + 1))
    };
    if current == 0xff {
        if next > 0x8f {
            *c = c.wrapping_add(0xff00);
            *ct = 8;
        } else {
            *bp += 1;
            *c = c.wrapping_add((next as u32) << 9);
            *ct = 7;
        }
    } else {
        *bp += 1;
        *c = c.wrapping_add((next as u32) << 8);
        *ct = 8;
    }
}

#[inline(always)]
fn read_byte_raw(bytes: &[u8], i: isize) -> u8 {
    if i < 0 {
        return 0;
    }
    let i = i as usize;
    if i < bytes.len() {
        bytes[i]
    } else {
        0xff
    }
}

/// Shift `a` and `c` left until `a` reaches 0x8000, reading a byte into `c`
/// whenever its `ct` bits run out (T.800 C.3.3, RENORMD).
///
/// The fast path handles the common case where `c` already holds enough bits
/// in one shift without entering the byte-refill loop.
#[inline(always)]
fn renormalize_local(bytes: &[u8], bp: &mut isize, a: &mut u32, c: &mut u32, ct: &mut u32) {
    debug_assert!(*a > 0 && *a < 0x8000);
    let mut need = a.leading_zeros() - 16;
    if *ct >= need {
        *a <<= need;
        *c <<= need;
        *ct -= need;
        return;
    }
    loop {
        if *ct != 0 {
            let step = *ct;
            *a <<= step;
            *c <<= step;
            need -= step;
        }
        byte_in_local(bytes, bp, c, ct);
        if *ct >= need {
            *a <<= need;
            *c <<= need;
            *ct -= need;
            return;
        }
    }
}

/// Decode one MQ symbol with state held in caller-local registers.
///
/// Mirrors `MqDecoder::decode` but without the function-call frame into/out of
/// `&mut self`.
#[inline(always)]
pub fn decode_local(
    bytes: &[u8],
    bp: &mut isize,
    a: &mut u32,
    c: &mut u32,
    ct: &mut u32,
    contexts: &mut [ContextState; CONTEXT_SLOTS],
    cx: usize,
) -> u8 {
    decode_in(bytes, bp, a, c, ct, &mut contexts[cx & (CONTEXT_SLOTS - 1)])
}

/// [`decode_local`] in a context the caller holds, which lets a pass that
/// codes one context over and over keep it in a register.
#[inline(always)]
pub fn decode_in(
    bytes: &[u8],
    bp: &mut isize,
    a: &mut u32,
    c: &mut u32,
    ct: &mut u32,
    cx: &mut ContextState,
) -> u8 {
    let packed = cx.packed;
    let qeval = packed >> 16;
    let qe_hi = packed & 0xFFFF_0000;
    let mps = ((packed >> 8) & 1) as u8;

    *a = a.wrapping_sub(qeval);
    if *c < qe_hi {
        // LPS path - always renorm.
        let d = lps_exchange_local(cx, qeval, a, mps);
        renormalize_local(bytes, bp, a, c, ct);
        d
    } else {
        *c = c.wrapping_sub(qe_hi);
        if (*a & 0x8000) == 0 {
            let d = mps_exchange_local(cx, qeval, a, mps);
            renormalize_local(bytes, bp, a, c, ct);
            d
        } else {
            mps
        }
    }
}

/// [`decode_local`] without a branch on the symbol, as [`decode_flat`].
#[inline(always)]
pub fn decode_flat_local(
    bytes: &[u8],
    bp: &mut isize,
    a: &mut u32,
    c: &mut u32,
    ct: &mut u32,
    contexts: &mut [ContextState; CONTEXT_SLOTS],
    cx: usize,
) -> u8 {
    decode_flat(bytes, bp, a, c, ct, &mut contexts[cx & (CONTEXT_SLOTS - 1)])
}

/// [`decode_in`] without a branch on the symbol: the sub-interval, the
/// exchange and the state move are selected rather than branched to. Most of
/// the coding passes' contexts take their less probable symbol a third of the
/// time or more, where a branch on it mispredicts that often; a context that
/// almost always takes the more probable one keeps [`decode_in`].
#[inline(always)]
pub fn decode_flat(
    bytes: &[u8],
    bp: &mut isize,
    a: &mut u32,
    c: &mut u32,
    ct: &mut u32,
    cx: &mut ContextState,
) -> u8 {
    let packed = cx.packed;
    let qe = packed >> 16;
    let qe_hi = packed & 0xFFFF_0000;
    let a1 = a.wrapping_sub(qe);
    let lower = *c < qe_hi;
    let a2 = if lower { qe } else { a1 };
    let c2 = if lower { *c } else { c.wrapping_sub(qe_hi) };
    let renorm = a2 < 0x8000;
    let swap = lower ^ (a1 < qe);
    // An index, not a select: a compiler may turn a select of the moved state
    // back into a branch (it did on x86-64), and an index it cannot.
    cx.packed = MOVES[(((packed & 0xFF) << 2) | (renorm as u32) << 1 | swap as u32) as usize & 1023];
    let need = a2.leading_zeros() - 16;
    *a = a2;
    *c = c2;
    if *ct >= need {
        *a <<= need;
        *c <<= need;
        *ct -= need;
    } else {
        renormalize_local(bytes, bp, a, c, ct);
    }
    (((packed >> 8) & 1) ^ swap as u32) as u8
}

#[inline(always)]
fn lps_exchange_local(cx: &mut ContextState, qeval: u32, a: &mut u32, mps: u8) -> u8 {
    let s = *cx;
    if *a < qeval {
        *a = qeval;
        *cx = s.next_mps();
        mps
    } else {
        *a = qeval;
        *cx = s.next_lps();
        1 - mps
    }
}

#[inline(always)]
fn mps_exchange_local(cx: &mut ContextState, qeval: u32, a: &mut u32, mps: u8) -> u8 {
    let s = *cx;
    if *a < qeval {
        *cx = s.next_lps();
        1 - mps
    } else {
        *cx = s.next_mps();
        mps
    }
}

/// RAW (LAZY bypass) bit read with caller-local state.
///
/// `a` is unused in RAW mode but kept in the signature for symmetry with
/// `decode_local`.
#[inline(always)]
pub fn raw_read_bit_local(
    bytes: &[u8],
    bp: &mut isize,
    c: &mut u32,
    ct: &mut u32,
) -> u8 {
    if *ct == 0 {
        // RAW bytein: 0xff triggers the stuffing check.
        if *c == 0xff {
            let next = read_byte_raw(bytes, *bp + 1);
            if next > 0x8f {
                *c = 0xff;
                *ct = 8;
            } else {
                *bp += 1;
                *c = next as u32;
                *ct = 7;
            }
        } else {
            let next = read_byte_raw(bytes, *bp + 1);
            *bp += 1;
            *c = next as u32;
            *ct = 8;
        }
    }
    *ct -= 1;
    ((*c >> *ct) & 1) as u8
}

/// One entry in the 94-state MQ table (ISO/IEC 15444-1 Table C.2).
///
/// `nmps` and `nlps` are indices back into this same array.
#[derive(Clone, Copy)]
struct StateEntry {
    qeval: u32,
    mps: u8,
    nmps: u16,
    nlps: u16,
}

#[rustfmt::skip]
const MQ_STATES: [StateEntry; 94] = [
    StateEntry { qeval: 0x5601, mps: 0, nmps:  2, nlps:  3 },
    StateEntry { qeval: 0x5601, mps: 1, nmps:  3, nlps:  2 },
    StateEntry { qeval: 0x3401, mps: 0, nmps:  4, nlps: 12 },
    StateEntry { qeval: 0x3401, mps: 1, nmps:  5, nlps: 13 },
    StateEntry { qeval: 0x1801, mps: 0, nmps:  6, nlps: 18 },
    StateEntry { qeval: 0x1801, mps: 1, nmps:  7, nlps: 19 },
    StateEntry { qeval: 0x0ac1, mps: 0, nmps:  8, nlps: 24 },
    StateEntry { qeval: 0x0ac1, mps: 1, nmps:  9, nlps: 25 },
    StateEntry { qeval: 0x0521, mps: 0, nmps: 10, nlps: 58 },
    StateEntry { qeval: 0x0521, mps: 1, nmps: 11, nlps: 59 },
    StateEntry { qeval: 0x0221, mps: 0, nmps: 76, nlps: 66 },
    StateEntry { qeval: 0x0221, mps: 1, nmps: 77, nlps: 67 },
    StateEntry { qeval: 0x5601, mps: 0, nmps: 14, nlps: 13 },
    StateEntry { qeval: 0x5601, mps: 1, nmps: 15, nlps: 12 },
    StateEntry { qeval: 0x5401, mps: 0, nmps: 16, nlps: 28 },
    StateEntry { qeval: 0x5401, mps: 1, nmps: 17, nlps: 29 },
    StateEntry { qeval: 0x4801, mps: 0, nmps: 18, nlps: 28 },
    StateEntry { qeval: 0x4801, mps: 1, nmps: 19, nlps: 29 },
    StateEntry { qeval: 0x3801, mps: 0, nmps: 20, nlps: 28 },
    StateEntry { qeval: 0x3801, mps: 1, nmps: 21, nlps: 29 },
    StateEntry { qeval: 0x3001, mps: 0, nmps: 22, nlps: 34 },
    StateEntry { qeval: 0x3001, mps: 1, nmps: 23, nlps: 35 },
    StateEntry { qeval: 0x2401, mps: 0, nmps: 24, nlps: 36 },
    StateEntry { qeval: 0x2401, mps: 1, nmps: 25, nlps: 37 },
    StateEntry { qeval: 0x1c01, mps: 0, nmps: 26, nlps: 40 },
    StateEntry { qeval: 0x1c01, mps: 1, nmps: 27, nlps: 41 },
    StateEntry { qeval: 0x1601, mps: 0, nmps: 58, nlps: 42 },
    StateEntry { qeval: 0x1601, mps: 1, nmps: 59, nlps: 43 },
    StateEntry { qeval: 0x5601, mps: 0, nmps: 30, nlps: 29 },
    StateEntry { qeval: 0x5601, mps: 1, nmps: 31, nlps: 28 },
    StateEntry { qeval: 0x5401, mps: 0, nmps: 32, nlps: 28 },
    StateEntry { qeval: 0x5401, mps: 1, nmps: 33, nlps: 29 },
    StateEntry { qeval: 0x5101, mps: 0, nmps: 34, nlps: 30 },
    StateEntry { qeval: 0x5101, mps: 1, nmps: 35, nlps: 31 },
    StateEntry { qeval: 0x4801, mps: 0, nmps: 36, nlps: 32 },
    StateEntry { qeval: 0x4801, mps: 1, nmps: 37, nlps: 33 },
    StateEntry { qeval: 0x3801, mps: 0, nmps: 38, nlps: 34 },
    StateEntry { qeval: 0x3801, mps: 1, nmps: 39, nlps: 35 },
    StateEntry { qeval: 0x3401, mps: 0, nmps: 40, nlps: 36 },
    StateEntry { qeval: 0x3401, mps: 1, nmps: 41, nlps: 37 },
    StateEntry { qeval: 0x3001, mps: 0, nmps: 42, nlps: 38 },
    StateEntry { qeval: 0x3001, mps: 1, nmps: 43, nlps: 39 },
    StateEntry { qeval: 0x2801, mps: 0, nmps: 44, nlps: 38 },
    StateEntry { qeval: 0x2801, mps: 1, nmps: 45, nlps: 39 },
    StateEntry { qeval: 0x2401, mps: 0, nmps: 46, nlps: 40 },
    StateEntry { qeval: 0x2401, mps: 1, nmps: 47, nlps: 41 },
    StateEntry { qeval: 0x2201, mps: 0, nmps: 48, nlps: 42 },
    StateEntry { qeval: 0x2201, mps: 1, nmps: 49, nlps: 43 },
    StateEntry { qeval: 0x1c01, mps: 0, nmps: 50, nlps: 44 },
    StateEntry { qeval: 0x1c01, mps: 1, nmps: 51, nlps: 45 },
    StateEntry { qeval: 0x1801, mps: 0, nmps: 52, nlps: 46 },
    StateEntry { qeval: 0x1801, mps: 1, nmps: 53, nlps: 47 },
    StateEntry { qeval: 0x1601, mps: 0, nmps: 54, nlps: 48 },
    StateEntry { qeval: 0x1601, mps: 1, nmps: 55, nlps: 49 },
    StateEntry { qeval: 0x1401, mps: 0, nmps: 56, nlps: 50 },
    StateEntry { qeval: 0x1401, mps: 1, nmps: 57, nlps: 51 },
    StateEntry { qeval: 0x1201, mps: 0, nmps: 58, nlps: 52 },
    StateEntry { qeval: 0x1201, mps: 1, nmps: 59, nlps: 53 },
    StateEntry { qeval: 0x1101, mps: 0, nmps: 60, nlps: 54 },
    StateEntry { qeval: 0x1101, mps: 1, nmps: 61, nlps: 55 },
    StateEntry { qeval: 0x0ac1, mps: 0, nmps: 62, nlps: 56 },
    StateEntry { qeval: 0x0ac1, mps: 1, nmps: 63, nlps: 57 },
    StateEntry { qeval: 0x09c1, mps: 0, nmps: 64, nlps: 58 },
    StateEntry { qeval: 0x09c1, mps: 1, nmps: 65, nlps: 59 },
    StateEntry { qeval: 0x08a1, mps: 0, nmps: 66, nlps: 60 },
    StateEntry { qeval: 0x08a1, mps: 1, nmps: 67, nlps: 61 },
    StateEntry { qeval: 0x0521, mps: 0, nmps: 68, nlps: 62 },
    StateEntry { qeval: 0x0521, mps: 1, nmps: 69, nlps: 63 },
    StateEntry { qeval: 0x0441, mps: 0, nmps: 70, nlps: 64 },
    StateEntry { qeval: 0x0441, mps: 1, nmps: 71, nlps: 65 },
    StateEntry { qeval: 0x02a1, mps: 0, nmps: 72, nlps: 66 },
    StateEntry { qeval: 0x02a1, mps: 1, nmps: 73, nlps: 67 },
    StateEntry { qeval: 0x0221, mps: 0, nmps: 74, nlps: 68 },
    StateEntry { qeval: 0x0221, mps: 1, nmps: 75, nlps: 69 },
    StateEntry { qeval: 0x0141, mps: 0, nmps: 76, nlps: 70 },
    StateEntry { qeval: 0x0141, mps: 1, nmps: 77, nlps: 71 },
    StateEntry { qeval: 0x0111, mps: 0, nmps: 78, nlps: 72 },
    StateEntry { qeval: 0x0111, mps: 1, nmps: 79, nlps: 73 },
    StateEntry { qeval: 0x0085, mps: 0, nmps: 80, nlps: 74 },
    StateEntry { qeval: 0x0085, mps: 1, nmps: 81, nlps: 75 },
    StateEntry { qeval: 0x0049, mps: 0, nmps: 82, nlps: 76 },
    StateEntry { qeval: 0x0049, mps: 1, nmps: 83, nlps: 77 },
    StateEntry { qeval: 0x0025, mps: 0, nmps: 84, nlps: 78 },
    StateEntry { qeval: 0x0025, mps: 1, nmps: 85, nlps: 79 },
    StateEntry { qeval: 0x0015, mps: 0, nmps: 86, nlps: 80 },
    StateEntry { qeval: 0x0015, mps: 1, nmps: 87, nlps: 81 },
    StateEntry { qeval: 0x0009, mps: 0, nmps: 88, nlps: 82 },
    StateEntry { qeval: 0x0009, mps: 1, nmps: 89, nlps: 83 },
    StateEntry { qeval: 0x0005, mps: 0, nmps: 90, nlps: 84 },
    StateEntry { qeval: 0x0005, mps: 1, nmps: 91, nlps: 85 },
    StateEntry { qeval: 0x0001, mps: 0, nmps: 90, nlps: 86 },
    StateEntry { qeval: 0x0001, mps: 1, nmps: 91, nlps: 87 },
    StateEntry { qeval: 0x5601, mps: 0, nmps: 92, nlps: 92 },
    StateEntry { qeval: 0x5601, mps: 1, nmps: 93, nlps: 93 },
];

/// [`MQ_STATES`] in the packed [`ContextState`] form.
const PACKED: [u32; 94] = {
    let mut t = [0u32; 94];
    let mut i = 0;
    while i < 94 {
        let e = MQ_STATES[i];
        t[i] = (e.qeval << 16) | ((e.mps as u32) << 8) | i as u32;
        i += 1;
    }
    t
};

/// The packed state each state moves to after an MPS renormalisation, padded
/// to 256 entries so that a context's low byte indexes it without a check.
const NEXT_MPS: [u32; 256] = {
    let mut t = [0u32; 256];
    let mut i = 0;
    while i < 94 {
        t[i] = PACKED[MQ_STATES[i].nmps as usize];
        i += 1;
    }
    t
};

/// The packed state each state moves to after an LPS renormalisation, padded
/// like [`NEXT_MPS`].
const NEXT_LPS: [u32; 256] = {
    let mut t = [0u32; 256];
    let mut i = 0;
    while i < 94 {
        t[i] = PACKED[MQ_STATES[i].nlps as usize];
        i += 1;
    }
    t
};

/// A state's moves after a decode, four entries a state: entries `4 * state`
/// and `4 * state + 1` are the state itself (no renormalisation), `+ 2` the
/// move after an MPS renormalisation and `+ 3` after an LPS one. Like
/// [`NEXT_MPS`], padded so that a context's low byte indexes it.
const MOVES: [u32; 1024] = {
    let mut t = [0u32; 1024];
    let mut i = 0;
    while i < 256 {
        let own = if i < 94 { PACKED[i] } else { 0 };
        t[4 * i] = own;
        t[4 * i + 1] = own;
        t[4 * i + 2] = NEXT_MPS[i];
        t[4 * i + 3] = NEXT_LPS[i];
        i += 1;
    }
    t
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decoder_initialises() {
        let bytes = [0x84, 0xC7, 0x3B, 0x4C, 0x00];
        let mut d = MqDecoder::new(&bytes);
        for _ in 0..16 {
            let _ = d.decode(0);
        }
    }

    #[test]
    fn annex_c2_sequence_is_deterministic() {
        let bytes = [
            0x84, 0xC7, 0x3B, 0x4C, 0xAF, 0x26, 0xFF, 0x00, 0x1C, 0x23,
        ];
        let mut d1 = MqDecoder::new(&bytes);
        let mut d2 = MqDecoder::new(&bytes);
        for _ in 0..40 {
            assert_eq!(d1.decode(3), d2.decode(3));
        }
    }

    /// The branch-free decode makes every symbol, interval, register and
    /// context state the decode of Figure C.6 makes, symbol by symbol, over
    /// streams thick with 0xFF bytes, bytes 0x80 to 0x8F after them (the byte
    /// that carries) and reads past the end.
    #[test]
    fn a_flat_decode_is_the_annex_decode() {
        let mut seed = 0x1234_5678_9ABC_DEF1u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for case in 0..20_000 {
            let n = (next() % 48) as usize;
            let ff = 1 + next() % 6;
            let bytes: Vec<u8> = (0..n)
                .map(|_| match next() % ff {
                    0 => 0xFF,
                    1 => 0x80 + (next() % 16) as u8,
                    _ => next() as u8,
                })
                .collect();
            let mut annex = MqDecoder::new(&bytes);
            let mut flat = MqDecoder::new(&bytes);
            for k in 0..300 {
                let cx = (next() % NUM_CONTEXTS as u64) as usize;
                let want = annex.decode(cx);
                let MqDecoder { bp, a, c, ct, contexts, .. } = &mut flat;
                let got = decode_flat(&bytes, bp, a, c, ct, &mut contexts[cx]);
                assert_eq!(got, want, "case {case} symbol {k}");
                assert_eq!((flat.a, flat.c, flat.ct, flat.bp), (annex.a, annex.c, annex.ct, annex.bp), "case {case} symbol {k}");
                assert_eq!(flat.contexts, annex.contexts, "case {case} symbol {k}");
            }
        }
    }

    #[test]
    fn the_move_table_follows_the_state_table() {
        for (i, e) in MQ_STATES.iter().enumerate() {
            let own = ContextState::from_state(i as u16).packed;
            assert_eq!(&MOVES[4 * i..4 * i + 4], &[own, own, PACKED[e.nmps as usize], PACKED[e.nlps as usize]]);
        }
    }

    #[test]
    fn packed_contexts_follow_the_state_table() {
        for (i, e) in MQ_STATES.iter().enumerate() {
            let c = ContextState::from_state(i as u16);
            assert_eq!(c.state(), i as u16);
            assert_eq!(c.qeval(), e.qeval);
            assert_eq!(c.mps(), e.mps);
            assert_eq!(c.next_mps().state(), e.nmps);
            assert_eq!(c.next_lps().state(), e.nlps);
        }
    }

    #[test]
    fn state_table_ports_first_rows() {
        // Sanity-check the first 4 rows against Table C.2.
        assert_eq!(MQ_STATES[0].qeval, 0x5601);
        assert_eq!(MQ_STATES[0].mps, 0);
        assert_eq!(MQ_STATES[0].nmps, 2);
        assert_eq!(MQ_STATES[0].nlps, 3);
        assert_eq!(MQ_STATES[1].mps, 1);
        assert_eq!(MQ_STATES[1].nlps, 2); // swap MPS on LPS
        assert_eq!(MQ_STATES[92].qeval, 0x5601); // UNI state
        assert_eq!(MQ_STATES[92].nmps, 92);
        assert_eq!(MQ_STATES[92].nlps, 92);
    }
}
}
