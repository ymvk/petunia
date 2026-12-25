// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The sequence loops in AArch64 assembly.
//!
//! There are two: one for plain tables of lengths and one for the others
//! (see [`crate::tables`]). Both do what `rows` in [`crate::sequences`]
//! does, in rounds of four sequences. The stream and the output are checked
//! once a round, for the most that four sequences can take.
//!
//! # A sequence
//!
//! A sequence's bits are, from the first one read: the extra bits of its
//! offset, its match length and its literal length, and then the state bits of
//! the next literal length, match length and offset. The comments below call
//! their counts `eo`, `em`, `el`, `bl`, `bm` and `bo`.
//!
//! The window is a register that holds the next 64 bits of the stream, the
//! first of them at the top. A shift to the left by the bits before a field
//! puts the field at the top. A shift to the right by 63 less the field's
//! length then leaves the field with one more bit of the stream below it. A
//! state is used in that form: a table has each row twice in 8 bytes, so a
//! state with any bit below it is an index in units of 4 bytes. Shifts use
//! the low 6 bits of their count only, so a row whose low bits are a length
//! needs no mask, and the complement of the row counts 63 less the length.
//!
//! The window is refilled after every sequence from the 8 bytes below it.
//!
//! # Long sequences
//!
//! A row with a length that a round does not allow for is cold: it adds 64 to
//! the bits its sequence takes, which are then more than the window has. Such
//! a sequence goes to a path of its own, which refills the window between the
//! extra bits and the state bits, and checks the stream, the literals and the
//! output for this sequence. If one of them is too short, the loop ends before
//! the sequence and the caller executes it.
//!
//! # Bounds
//!
//! What a round reads and writes, and what allows it:
//!
//! - The stream. A refill moves the 8 bytes that are loaded back by at most 7
//!   bytes, and never forward. A sequence has one refill, so a round starts
//!   only with those 8 bytes at least [`BACK`] = 28 bytes into the stream. A
//!   long sequence has two refills. It is executed only at 35 bytes or more,
//!   and so leaves 21 for the at most three sequences after it in the round.
//! - The literals. At most 64 bytes past their end are read, which is
//!   [`crate::copy::LITERAL_ROOM`]. With plain tables a sequence loads 16
//!   bytes and takes at most 15, and the place in the literals is checked
//!   against their end once a round, so the fourth sequence reads at most
//!   3 * 15 + 16 = 61 bytes past it. With others a sequence loads 64 bytes,
//!   and the place is checked before the next load. A long sequence checks the
//!   place after its literals first, and reads at most 32 bytes past the end.
//! - The output. A sequence that is not long gives at most [`most`] bytes: 15
//!   literals and a match of 34 with plain tables, 255 and 258 with others. A
//!   round starts only with four times that and [`END`] bytes left. A long
//!   sequence is executed only if it ends with four times the larger of the
//!   two and [`END`] bytes left. A sequence writes at most 61 bytes past its
//!   end: 64 bytes for its literals, if it has none and a match of 3. For a
//!   match it writes 16 bytes; 48 if the match is longer than 16; and if it is
//!   longer than 48, up to 15 bytes past its end.
//! - The matches. A source before the start of the output is refused. Offsets
//!   are held 3 too high in 32 bits, and [`fours`] refuses an output at an
//!   address from which such a number could be taken and wrap. A match copies
//!   bytes that are written. The 16 bytes loaded for a distance under 16 may
//!   reach 15 bytes past those, and the shuffle after the load drops them.
//! - The window. Bit 7 of the difference between the bits that it has above
//!   the 8 bytes to refill from, 56 to 63, and those that the sequence takes is
//!   the difference's sign as long as that is -128 or more. A sequence takes at
//!   most 184: 64 for each of two cold rows, 9 for each length's state, 8 for
//!   the offset's, and 30 extra bits of the offset. With 31 the difference
//!   could be -129, so [`run`] does not take a table with that offset code.
#![allow(unsafe_code)]

use core::mem::offset_of;

use crate::Error;
use crate::bits::Backward;
use crate::copy::Output;
use crate::sequences::Loop;
use crate::tables::{LENGTHS, Row, START, Tables};

/// The bytes at the end of the output that no sequence of a round reaches.
/// Its copies write to at most 61 of them.
const END: usize = 640;

/// The most bytes that a round moves back in the stream.
const BACK: usize = 4 * 7;

/// A bound on the bytes that a sequence gives if it is not long.
const fn most(plain: bool) -> usize {
    if plain { 64 } else { 513 }
}

#[repr(align(16))]
struct Repeat([[u8; 16]; 16]);

/// By a match's distance, which of the 16 bytes that far back each of its
/// first 16 repeats.
static REPEAT: Repeat = {
    let mut t = [[0u8; 16]; 16];
    let mut d = 1;
    while d < 16 {
        let mut i = 0;
        while i < 16 {
            t[d][i] = (i % d) as u8;
            i += 1;
        }
        d += 1;
    }
    Repeat(t)
};

/// What a loop starts from and what it leaves.
#[repr(C)]
struct Context {
    /// The addresses of the literal length's, the match length's and the
    /// offset's rows. After status 3, the rows themselves.
    rows: [u64; 3],
    /// The 8 bytes of the stream that the next bit is in, and how many of
    /// their bits are unread, 56 to 63.
    stream: *const u8,
    unread: u64,
    /// The next literal, and the next byte of the output.
    lits: *const u8,
    at: *mut u8,
    /// The recent offsets, each 3 too high. Sequence `k` of a round writes its
    /// own at `k`, and those of the three before it are at `k - 1`, `k - 2`
    /// and `k - 3`, modulo 4.
    recent: [u32; 4],
    /// The end of the literals.
    lits_end: *const u8,
    /// The start of the output.
    start: *const u8,
    /// [`REPEAT`].
    repeat: *const [u8; 16],
    /// The rounds left.
    rounds: u64,
    /// The last place in the output where a long sequence may end.
    long_end: *const u8,
    /// The lowest x2 and the highest x5 that a round may start with.
    least: *const u8,
    room: *const u8,
    /// [`LENGTHS`].
    lengths: *const u32,
}

// The loops load and store these pairs with one instruction.
const _: () = {
    assert!(offset_of!(Context, unread) == offset_of!(Context, stream) + 8);
    assert!(offset_of!(Context, at) == offset_of!(Context, lits) + 8);
    assert!(offset_of!(Context, room) == offset_of!(Context, least) + 8);
};

// The registers between two sequences:
//
//   x0            the context
//   x1            the tables
//   x2            the address of the 8 bytes that the window is refilled from
//   x3            the window: the next 64 bits of the stream, the first at the top
//   x4            in its low 8 bits, how many of the window's bits are from above those 8 bytes, 56 to 63.
//                 Its other bits are unspecified
//   x5            the next byte of the output
//   x6            the next literal
//   x7            the start of the output less 3
//   x8, x10, x12  where the states of the literal length, the match length and the offset count from
//   x9, x11, x13  those states, each with a bit of the stream below it
//   x14           the address of the match lengths' table less 7. A match length's row has three ones below its next
//                 state, which add the 7 again. The address is odd, and its low bit is the one that `extr` puts
//                 above the window
//   x16           `LENGTHS` from entry 128 on, for tables that are not plain
//   x17           the 8 bytes at x2, whose top bits are the window's lowest
//   x20 to x23    the recent offsets, as in `Context::recent`
//
// Within a sequence x8, x10 and x12 are its rows, x28 is its match length and x30 its literal length. x15, x24 to
// x27 and the vector registers hold nothing from one sequence to the next.
//
// A label of two digits has the sequence's number in the round, 0 to 3, as its second. The first says what is there:
//
//   2   the literals are copied, and the offset's register is set
//   3   the offset is at least 16 and not a recent one still to be looked up
//   4   the match is copied
//   5   the offset is under 16 or a recent one
//   6   the rest of a match of more than 16 bytes
//   7   a sequence with a cold row or more bits than the window has
//   8   the literals past the first 64
//
// 90 to 93 are the ways out, and 99 is the start of a round. A label of one digit is used within one macro.

/// Call macro `$one` for each sequence of a round, with its number, the
/// register that takes its offset, and those of the three offsets before it,
/// the most recent first.
macro_rules! four {
    ($one:ident) => {
        concat!(
            $one!(0, "x20", "x23", "x22", "x21"),
            $one!(1, "x21", "x20", "x23", "x22"),
            $one!(2, "x22", "x21", "x20", "x23"),
            $one!(3, "x23", "x22", "x21", "x20"),
        )
    };
}

/// Load the registers from the context, and fill the window.
macro_rules! enter {
    ($more:literal) => {
        concat!(
            "ldp x8, x10, [x0, #{rows}]\n",
            "ldr x12, [x0, #{rows} + 16]\n",
            "ldp x2, x4, [x0, #{stream}]\n",
            "ldp x6, x5, [x0, #{lits}]\n",
            "ldr x7, [x0, #{start}]\n",
            "sub x7, x7, #3\n",
            "ldp w20, w21, [x0, #{recent}]\n",
            "ldp w22, w23, [x0, #{recent} + 8]\n",
            $more,
            "add x14, x1, #{matches}\n",
            // The unread bits of the reader's word, at the top, and below them the 8 bytes before that word.
            "ldr x3, [x2]\n",
            "neg x24, x4\n",
            "lsl x3, x3, x24\n",
            "ldr x17, [x2, #-8]!\n",
            "lsr x24, x17, x4\n",
            "orr x3, x3, x24\n",
            // The context has the rows themselves, so the states count 0 from them.
            "mov x9, xzr\n",
            "mov x11, xzr\n",
            "mov x13, xzr\n",
        )
    };
}

/// The start of a round.
macro_rules! round {
    () => {
        concat!(
            ".p2align 6\n",
            "99:\n",
            "prfum pldl1keep, [x2, #-256]\n",
        )
    };
}

/// Refill the window, whose top has lost the bits taken so far, when `$left`
/// of its bits are from above the 8 bytes at x2. That is less than 64, in the
/// low bits of `$left`. x2 moves back by 7 bytes less the whole bytes left,
/// so 56 to 63 bits are then from above it.
macro_rules! refill {
    ($left:tt) => {
        concat!(
            "lsr x24, x17, ", $left, "\n",
            "orr x3, x3, x24\n",
            "ubfx x24, ", $left, ", #3, #3\n",
            "orr x4, ", $left, ", #56\n",
            "add x2, x2, x24\n",
            "ldr x17, [x2, #-7]!\n",
        )
    };
}

/// Execute a sequence through plain tables. It has at most 15 literals.
macro_rules! plain {
    ($k:tt, $new:tt, $($recent:tt),*) => {
        concat!(
            // The rows.
            "ldr w12, [x12, x13, lsl #2]\n",
            "ldr w8, [x8, x9, lsl #2]\n",
            "ldr w10, [x10, x11, lsl #2]\n",
            // The next states. The lengths have no extra bits, so the states' bits follow the offset's extra bits.
            "mvn x9, x8\n",                 // 63 - bl
            "add x15, x8, x10\n",           // in the low 8 bits bl + bm, and 64 for each cold row
            "ldr q0, [x6]\n",               // the literals
            "mvn x11, x10\n",               // 63 - bm
            "lsl x30, x3, x12\n",           // the window from the literal length's state on
            "lsr x13, x12, #6\n",           // 63 - bo
            "lsr x9, x30, x9\n",            // the literal length's next state
            "lsl x27, x30, x8\n",           // from the match length's on
            "lsl x26, x30, x15\n",          // from the offset's on
            "lsr x11, x27, x11\n",          // the match length's
            "extr x27, x14, x3, #1\n",      // a one, from x14, and the window below it
            "lsr x13, x26, x13\n",          // the offset's
            "ubfx x30, x8, #8, #6\n",       // the literal length
            "mvn x26, x12\n",               // 63 - eo
            // The bits taken, in the low 8 bits, and what they leave of those above the word at x2.
            "add x25, x15, x12, lsr #12\n",
            "sub x24, x4, x25\n",
            "tbnz x24, #7, 7", $k, "f\n",
            "add x12, x1, x12, lsr #18\n",  // where the offset's next state counts from
            "orr x4, x24, #56\n",           // what x2 will have above it, once moved
            "lsr ", $new, ", x27, x26\n",   // 1 << eo, plus the offset's extra bits
            // Shift the bits taken out of the window and refill it, as `refill!` does.
            "lsr x26, x17, x24\n",
            "str q0, [x5]\n",
            "add x5, x5, x30\n",
            "ubfx x28, x10, #8, #6\n",      // the match length
            "lsl x3, x3, x25\n",
            "ubfx x25, x24, #3, #3\n",
            "add x2, x2, x25\n",
            "orr x3, x3, x26\n",
            "add x6, x6, x30\n",
            "ldr x17, [x2, #-7]!\n",
            "add x8, x1, x8, lsr #20\n",
            "add x10, x14, x10, lsr #20\n",
            matched!($k, $new),
        )
    };
}

/// Execute a sequence through tables that are not plain.
macro_rules! general {
    ($k:tt, $new:tt, $($recent:tt),*) => {
        concat!(
            // The rows.
            "ldr w12, [x12, x13, lsl #2]\n",
            "ldr w10, [x10, x11, lsl #2]\n",
            "ldr w8, [x8, x9, lsl #2]\n",
            // The next states.
            "lsl x24, x3, x12\n",           // the window from the match length's extra bits on
            "add x15, x8, x10\n",           // in the low 8 bits el + em, and 64 for each cold row; bl + bm above them
            "lsr x9, x8, #8\n",             // bl
            "lsr x11, x10, #8\n",           // bm
            "lsr x13, x12, #6\n",           // 63 - bo
            "ubfx x25, x15, #8, #5\n",      // bl + bm
            "lsl x26, x24, x15\n",          // the window from the literal length's state on
            "lsl x27, x26, x9\n",           // from the match length's on
            "mvn x9, x9\n",
            "lsr x9, x26, x9\n",            // the literal length's next state
            "mvn x11, x11\n",
            "lsr x11, x27, x11\n",          // the match length's
            "lsl x26, x26, x25\n",          // the window from the offset's state on
            "lsr x13, x26, x13\n",          // the offset's
            // The bits taken, in the low 8 bits, and what they leave of those above the word at x2.
            "add x25, x25, x15\n",
            "add x25, x25, x12, lsr #12\n",
            "sub x26, x4, x25\n",
            "tbnz x26, #7, 7", $k, "f\n",
            // The match length: 1 << em plus its extra bits, and its baseline less 1 << em. The code has a one above
            // its 6 bits, which selects the match lengths' part of the table. The one above the window is from x14.
            "extr x27, x14, x24, #1\n",
            "mvn x28, x10\n",
            "lsr x27, x27, x28\n",
            "ubfx x28, x10, #14, #7\n",
            "ldrsw x28, [x16, x28, lsl #2]\n",
            "add x28, x28, x27\n",
            // The literal length, in the same way.
            "lsl x24, x24, x10\n",
            "extr x24, x14, x24, #1\n",
            "mvn x27, x8\n",
            "lsr x24, x24, x27\n",
            "ubfx x30, x8, #14, #7\n",
            "ldrsw x30, [x16, x30, lsl #2]\n",
            "add x30, x30, x24\n",
            // 1 << eo, plus the offset's extra bits.
            "extr x24, x14, x3, #1\n",
            "mvn x27, x12\n",
            "lsr ", $new, ", x24, x27\n",
            // Shift the bits taken out of the window and refill it. Then where the next states count from.
            "lsl x3, x3, x25\n",
            refill!("x26"),
            "add x8, x1, x8, lsr #20\n",
            "add x10, x14, x10, lsr #20\n",
            "add x12, x1, x12, lsr #18\n",
            // The literals, 64 bytes of them. Their end is checked before any is written.
            "ldr x25, [x0, #{lits_end}]\n",
            "ldp q0, q1, [x6]\n",
            "ldp q2, q3, [x6, #32]\n",
            "add x6, x6, x30\n",
            "cmp x6, x25\n", "b.hi 91f\n",
            "stp q0, q1, [x5]\n",
            "stp q2, q3, [x5, #32]\n",
            "add x5, x5, x30\n",
            "cmp x30, #64\n", "b.hi 8", $k, "f\n",
            matched!($k, $new),
        )
    };
}

/// Copy a sequence's match. Here for one of at most 16 bytes, at least 16
/// back.
macro_rules! matched {
    ($k:tt, $new:tt) => {
        concat!(
            // The register is 1 to 3 for a recent offset, and otherwise the offset plus 3.
            "2", $k, ":\n",
            "cmp ", $new, ", #19\n", "b.lo 5", $k, "f\n",
            "3", $k, ":\n",
            // x26 is 3 bytes below the source, as x7 is 3 bytes below the start of the output.
            "sub x26, x5, ", $new, "\n",
            "cmp x26, x7\n", "b.lo 92f\n",
            "ldur q1, [x26, #3]\n",
            "str q1, [x5]\n",
            "cmp x28, #16\n", "b.hi 6", $k, "f\n",
            "4", $k, ":\n",
            "add x5, x5, x28\n",
        )
    };
}

/// End a round, and start the next one if there is one and it has the room.
macro_rules! again {
    () => {
        concat!(
            "ldr x25, [x0, #{rounds}]\n",
            "ldr x26, [x0, #{lits_end}]\n",
            "sub x25, x25, #1\n",
            "str x25, [x0, #{rounds}]\n",
            "cmp x6, x26\n", "b.hi 91f\n",
            "cbz x25, 90f\n",
            "ldp x25, x26, [x0, #{least}]\n", // and `room`
            "cmp x2, x25\n", "b.lo 90f\n",
            "cmp x5, x26\n", "b.hi 90f\n",
            "b 99b\n",
        )
    };
}

/// A sequence whose offset is a recent one or under 16. `$r0` to `$r2` have
/// the recent offsets, the most recent first.
macro_rules! near {
    ($k:tt, $new:tt, $r0:tt, $r1:tt, $r2:tt) => {
        concat!(
            "5", $k, ":\n",
            "cmp ", $new, ", #3\n", "b.hi 5f\n",
            // Codes 1 to 3 choose a recent offset, and each one the next if there are no literals. The three
            // registers then get the recent offsets that are left, in order, for the sequences after this one.
            "cmp x30, #0\n",
            "cinc ", $new, ", ", $new, ", eq\n",
            "cmp ", $new, ", #2\n", "b.lo 2f\n", "b.eq 3f\n",
            "cmp ", $new, ", #3\n", "b.eq 4f\n",
            // The fourth is the most recent one less 1, which is a new offset. It must not be 0.
            "sub ", $new, ", ", $r0, ", #1\n",
            "cmp ", $new, ", #3\n", "b.eq 92f\n",
            "b 5f\n",
            "2:\n",
            "mov ", $new, ", ", $r0, "\n", "mov ", $r0, ", ", $r1, "\n", "mov ", $r1, ", ", $r2, "\n", "b 5f\n",
            "3:\n",
            "mov ", $new, ", ", $r1, "\n", "mov ", $r1, ", ", $r2, "\n", "b 5f\n",
            "4:\n",
            "mov ", $new, ", ", $r2, "\n",
            "5:\n",
            "cmp ", $new, ", #19\n", "b.hs 3", $k, "b\n",
            // A distance of 1 to 15, in x25. The first 16 bytes repeat that many before them.
            "sub x25, ", $new, ", #3\n",
            "sub x26, x5, x25\n",
            "add x27, x7, #3\n",
            "cmp x26, x27\n", "b.lo 92f\n",
            "ldr x27, [x0, #{repeat}]\n",
            "ldr q1, [x26]\n",
            "add x27, x27, x25, lsl #4\n",
            "ldr q2, [x27]\n",
            "tbl v1.16b, {{v1.16b}}, v2.16b\n",
            "str q1, [x5]\n",
            // For the rest, the least multiple of the distance that is at least 16, 30 at most. x26 may then be below
            // the start of the output, but x26 + 16, the first place read from there, is not: it is under a distance
            // back.
            "6:\n",
            "sub x26, x26, x25\n",
            "add x27, x26, #16\n",
            "cmp x27, x5\n", "b.hi 6b\n",
            "sub x26, x26, #3\n",
            "cmp x28, #16\n", "b.ls 4", $k, "b\n",
        )
    };
}

/// The rest of a match of more than 16 bytes, whose source, at least 16
/// back, is 3 bytes above x26.
macro_rules! long_match {
    ($k:tt) => {
        concat!(
            "6", $k, ":\n",
            "add x26, x26, #3\n",
            "ldr q1, [x26, #16]\n", "str q1, [x5, #16]\n",
            "ldr q1, [x26, #32]\n", "str q1, [x5, #32]\n",
            "cmp x28, #48\n", "b.ls 4", $k, "b\n",
            "mov x25, #48\n",
            "7:\n",
            "ldr q1, [x26, x25]\n", "str q1, [x5, x25]\n",
            "add x25, x25, #16\n",
            "cmp x25, x28\n", "b.lo 7b\n",
            "b 4", $k, "b\n",
        )
    };
}

/// The literals past the first 64, once x5 and x6 are past them all.
macro_rules! long_literals {
    ($k:tt) => {
        concat!(
            "8", $k, ":\n",
            "sub x25, x6, x30\n",
            "sub x26, x5, x30\n",
            "mov x27, #64\n",
            "7:\n",
            "ldr q0, [x25, x27]\n",
            "str q0, [x26, x27]\n",
            "add x27, x27, #16\n",
            "cmp x27, x30\n", "b.lo 7b\n",
            "b 2", $k, "b\n",
        )
    };
}

/// A sequence with a cold row, or with more bits than the window has above
/// the word at x2. Until its checks are done it leaves the window, the places
/// and the rows as they are, and it writes to no recent offset that is still
/// in use. So if a check fails, the loop ends before the sequence.
///
/// A length's row has its code at bit `$code`, with a one above it for match
/// lengths if `$width` is 7. `$matches` moves x9 to the match lengths' codes
/// if it is 6. `$align` moves the lengths' state bits to bit 0 of their rows,
/// where `$bits` masks the sum of two, and the next states are then at bit
/// `$next`, times 8.
macro_rules! long_sequence {
    ($k:tt, $new:tt, code: $code:tt, width: $width:tt, matches: $matches:tt, align: $align:tt, bits: $bits:tt,
     next: $next:tt) => {
        concat!(
            "7", $k, ":\n",
            // The lengths' entries.
            "ldr x9, [x0, #{lengths}]\n",
            "ubfx x30, x8, #", $code, ", #", $width, "\n",
            "ldr w30, [x9, x30, lsl #2]\n",
            $matches,
            "ubfx x28, x10, #", $code, ", #", $width, "\n",
            "ldr w28, [x9, x28, lsl #2]\n",
            // An entry has the count of extra bits from bit 24 on, above the baseline.
            "lsr x24, x28, #24\n",          // em
            "and x28, x28, #0xffffff\n",
            // 1 << eo, plus the offset's extra bits.
            "extr x27, x14, x3, #1\n",
            "mvn x26, x12\n",
            "lsr ", $new, ", x27, x26\n",
            "lsl x11, x3, x12\n",           // the window from the match length's extra bits on
            // Add the match length's extra bits. The shift is in two parts, so that a count of 0 gives 0.
            "lsr x26, x11, #1\n",
            "mvn x27, x24\n",
            "lsr x26, x26, x27\n",
            "add x28, x28, x26\n",
            "lsl x11, x11, x24\n",          // from the literal length's on
            // The same for the literal length.
            "lsr x25, x30, #24\n",          // el
            "and x30, x30, #0xffffff\n",
            "lsr x26, x11, #1\n",
            "mvn x27, x25\n",
            "lsr x26, x26, x27\n",
            "add x30, x30, x26\n",
            "lsl x11, x11, x25\n",          // from the next states on
            // Bits left above the word at x2 once the extra bits, at most 30 + 16 + 16, are taken.
            "and x26, x12, #63\n",
            "add x24, x24, x25\n",
            "add x24, x24, x26\n",
            "and x25, x4, #63\n",
            "subs x25, x25, x24\n", "b.lt 8f\n",
            // Both refills move x2 back by at most 14, and three more sequences by at most 21.
            "ldr x26, [x0, #{least}]\n", "add x26, x26, #7\n",
            "cmp x2, x26\n", "b.lo 8f\n",
            "add x26, x5, x30\n", "add x26, x26, x28\n",
            "ldr x27, [x0, #{long_end}]\n",
            "cmp x26, x27\n", "b.hi 8f\n",
            "add x26, x6, x30\n",
            "ldr x27, [x0, #{lits_end}]\n",
            "cmp x26, x27\n", "b.hi 8f\n",
            // The first refill.
            "lsr x24, x17, x25\n",
            "orr x3, x11, x24\n",
            "lsr x24, x25, #3\n",
            "orr x4, x25, #56\n",
            "add x2, x2, x24\n",
            "ldr x17, [x2, #-7]!\n",
            // The next states, from the top of the window.
            $align,
            "mvn x24, x8\n",
            "lsr x9, x3, x24\n",            // the literal length's
            "lsl x26, x3, x8\n",
            "mvn x24, x10\n",
            "lsr x11, x26, x24\n",          // the match length's
            "lsl x26, x26, x10\n",
            "lsr x24, x12, #6\n",
            "lsr x13, x26, x24\n",          // the offset's
            // Their bits, at most 26. The offset's row has eo and eo + bo.
            "and x25, x12, #63\n",
            "add x24, x8, x10\n",
            "and x24, x24, #", $bits, "\n",
            "sub x24, x24, x25\n",
            "ubfx x25, x12, #12, #6\n",
            "add x24, x24, x25\n",
            // The second refill.
            "lsl x3, x3, x24\n",
            "sub x25, x4, x24\n",
            refill!("x25"),
            // Where the next states count from.
            "add x8, x1, x8, lsr #", $next, "\n",
            "add x10, x14, x10, lsr #", $next, "\n",
            "add x12, x1, x12, lsr #18\n",
            // The literals, 32 bytes at a time and at least once.
            "mov x25, x6\n", "mov x26, x5\n",
            "add x6, x6, x30\n", "add x5, x5, x30\n",
            "7:\n",
            "ldp q0, q1, [x25], #32\n",
            "stp q0, q1, [x26], #32\n",
            "cmp x26, x5\n", "b.lo 7b\n",
            "b 2", $k, "b\n",
            "8:\n",
            "mov x24, #3 + 256 * ", $k, "\n", "b 93f\n",
        )
    };
}

/// The less usual parts of a sequence through plain tables.
macro_rules! plain_rest {
    ($k:tt, $new:tt, $($recent:tt),*) => {
        concat!(
            near!($k, $new, $($recent),*),
            long_match!($k),
            long_sequence!($k, $new, code: 8, width: 6, matches: "add x9, x9, #256\n", align: "", bits: 63, next: 20),
        )
    };
}

/// The less usual parts of a sequence through tables that are not plain.
macro_rules! general_rest {
    ($k:tt, $new:tt, $($recent:tt),*) => {
        concat!(
            near!($k, $new, $($recent),*),
            long_match!($k),
            long_literals!($k),
            long_sequence!($k, $new, code: 14, width: 7, matches: "", align: "lsr x8, x8, #8\nlsr x10, x10, #8\n",
                bits: 31, next: 12),
        )
    };
}

/// The ways out, each with its status in x24.
macro_rules! leave {
    () => {
        concat!(
            // Between two rounds: the addresses of the states' rows, of 8 bytes, without the bit below a state.
            "90:\n",
            "lsr x9, x9, #1\n", "add x8, x8, x9, lsl #3\n",
            "lsr x11, x11, #1\n", "add x10, x10, x11, lsl #3\n",
            "lsr x13, x13, #1\n", "add x12, x12, x13, lsl #3\n",
            "mov x24, #0\n", "b 93f\n",
            // A sequence takes more literals than there are.
            "91:\n",
            "mov x24, #1\n", "b 93f\n",
            // An offset is 0 or goes back past the start of the output.
            "92:\n",
            "mov x24, #2\n",
            // The reader's word is the one above x2.
            "93:\n",
            "and x4, x4, #63\n",
            "add x2, x2, #8\n",
            "stp x8, x10, [x0, #{rows}]\n",
            "str x12, [x0, #{rows} + 16]\n",
            "stp x2, x4, [x0, #{stream}]\n",
            "stp x6, x5, [x0, #{lits}]\n",
            "stp w20, w21, [x0, #{recent}]\n",
            "stp w22, w23, [x0, #{recent} + 8]\n",
            "mov x0, x24\n",
        )
    };
}

/// Run a loop on a context and the tables, and return its status.
macro_rules! run_loop {
    ($c:ident, $t:ident, $($code:expr),+ $(,)?) => {{
        let status: u64;
        core::arch::asm!(
            $($code,)+
            rows = const offset_of!(Context, rows),
            stream = const offset_of!(Context, stream),
            lits = const offset_of!(Context, lits),
            recent = const offset_of!(Context, recent),
            lits_end = const offset_of!(Context, lits_end),
            start = const offset_of!(Context, start),
            repeat = const offset_of!(Context, repeat),
            rounds = const offset_of!(Context, rounds),
            long_end = const offset_of!(Context, long_end),
            least = const offset_of!(Context, least),
            lengths = const offset_of!(Context, lengths),
            matches = const size_of::<Row>() * START[2] - 7,
            inout("x0") &raw mut $c => status,
            in("x1") $t.as_ptr(),
            out("x20") _, out("x21") _, out("x22") _, out("x23") _, out("x24") _,
            out("x25") _, out("x26") _, out("x27") _, out("x28") _,
            clobber_abi("C"),
        );
        status
    }};
}

/// The rounds of four sequences to run from here, or 0 if there is no room
/// for one. A round needs [`BACK`] bytes of the stream below the 8 that are
/// under the reader's word, and its bytes of the output. The block's last
/// sequence is not counted, since it has no next states.
///
/// It is also 0 if no bit of the reader's word is used, as the loops hold at
/// most 63 bits from above the 8 bytes that they refill from, and if the
/// output is at so low an address that taking a number of 32 bits from it, or
/// 3, could wrap.
#[inline(always)]
pub(crate) fn fours(br: &Backward<'_>, l: &Loop, out: *const u8, len: usize, plain: bool) -> usize {
    let room = END + 4 * most(plain);
    if br.consumed == 0 || br.pos < BACK + 8 || len < room || l.at > len - room || out as usize <= u32::MAX as usize + 3
    {
        return 0;
    }
    (l.left - 1) / 4
}

/// Decode and execute sequences in rounds of four until [`fours`] would give
/// 0, or up to a sequence that no round can execute, whose three rows it
/// returns: the literal length's, the offset's and the match length's. `br`
/// and `l` are then before that sequence, but for `l.i`, which is not set.
///
/// # Safety
///
/// - `fours(br, l, out.as_ptr().cast(), out.len(), plain)` is not 0.
/// - `T` is one byte, and `out[..l.at]` has been written.
/// - `br.pos + 8` is within the stream, and `br.consumed` is at most 8. It is
///   at most 7 after a reload, as `br.pos` is not 0, and at most 8 after this
///   function.
/// - `l.i` are rows of their tables in `t`. The tables are as
///   [`crate::tables::build`] or [`crate::tables::single`] makes them, both
///   tables of lengths with this `plain`, so that every next state is a row of
///   its table. No row of the offset table has 31 extra bits.
/// - `l.lit_pos` is at most `lit_len`, and `lits` has at least
///   [`crate::copy::LITERAL_ROOM`] bytes after the first `lit_len`.
/// - Each of `l.rep` is from 1 to `u32::MAX - 3`.
pub(crate) unsafe fn run<T: Copy>(
    t: &Tables,
    br: &mut Backward<'_>,
    l: &mut Loop,
    lits: &[u8],
    lit_len: usize,
    out: &mut [T],
    plain: bool,
) -> Result<Option<[Row; 3]>, Error>
where
    [T]: Output,
{
    const { assert!(size_of::<T>() == 1) };
    let src = br.src().as_ptr();
    let n = fours(br, l, out.as_ptr().cast(), out.len(), plain);
    let o = out.as_mut_ptr().cast::<u8>();
    // SAFETY: every address is in its slice or at its end. The caller has the
    // rows, the reader's word and the literals there. `n` is not 0, so that
    // word is more than `BACK` bytes into the stream, and `out` is at least
    // `END` and a round long and longer than `l.at`.
    let mut c = unsafe {
        Context {
            rows: [l.i[0], l.i[2], l.i[1]].map(|i| t.as_ptr().add(i) as u64),
            stream: src.add(br.pos),
            unread: 64 - u64::from(br.consumed),
            lits: lits.as_ptr().add(l.lit_pos),
            at: o.add(l.at),
            recent: [0, l.rep[2] as u32 + 3, l.rep[1] as u32 + 3, l.rep[0] as u32 + 3],
            lits_end: lits.as_ptr().add(lit_len),
            start: o,
            repeat: REPEAT.0.as_ptr(),
            rounds: n as u64,
            long_end: o.add((out.len() - END).saturating_sub(4 * most(false))),
            least: src.add(BACK),
            room: o.add(out.len() - END - 4 * most(plain)),
            lengths: LENGTHS.0.as_ptr(),
        }
    };
    // SAFETY: the operands name every register that the loops change, and they
    // use no stack. They write to `c` and to `out`, and read those, the stream,
    // `lits`, `t`, `REPEAT` and `LENGTHS`.
    //
    // A round starts with x2 at least `BACK` bytes into the stream, x6 at most
    // `lits_end` and x5 at most `room`. For the first round, `fours` checked
    // the stream, where x2 is 8 below the reader's word, and the output, and
    // the caller has the literals. For the others `again!` checks all three.
    // The module's section on bounds says why four sequences then load
    // nothing before the stream or past `LITERAL_ROOM`, write nothing past
    // `out`, and use no byte of `out` that is not written.
    //
    // A state is a row of its table in `t`, by the caller. `LENGTHS` has 256
    // entries: a code of 6 bits, 64 higher for a match length, is one of the
    // first 128, and `general!` reads as far into the last 128. `REPEAT` is
    // read by a distance of 1 to 15: a new offset is at least 1, the caller's
    // are too, and a recent one less 1 is refused if it is 0.
    let status = unsafe {
        if plain {
            run_loop!(c, t, enter!(""), round!(), four!(plain), again!(), four!(plain_rest), leave!(),)
        } else {
            run_loop!(
                c,
                t,
                enter!("ldr x16, [x0, #{lengths}]\nadd x16, x16, #512\n"),
                round!(),
                four!(general),
                again!(),
                four!(general_rest),
                leave!(),
            )
        }
    };
    // Status 1 is too many literals, 2 a wrong offset, and 3 a sequence left
    // to the caller, whose place in its round is in the bits from 8 on. Plain
    // rounds check the literals at their end, so 3 may come with too many.
    if status & 3 == 1 || c.lits > c.lits_end {
        return Err(Error::Corrupt("sequence takes more literals than the block holds"));
    }
    if status & 3 == 2 {
        return Err(Error::Corrupt("match offset before the start of the frame"));
    }
    let k = (status >> 8) as usize;
    l.left -= 4 * (n - c.rounds as usize) + k;
    l.rep = [3, 2, 1].map(|j| c.recent[(k + j) % 4] as usize - 3);
    l.lit_pos = c.lits as usize - lits.as_ptr() as usize;
    l.at = c.at as usize - o as usize;
    let pos = c.stream as usize - src as usize;
    br.restore(pos, crate::bits::le64(br.src(), pos), 64 - c.unread as u32);
    let [ll, ml, of] = c.rows;
    if status != 0 {
        return Ok(Some([ll, of, ml]));
    }
    l.i = [ll, of, ml].map(|i| (i as usize - t.as_ptr() as usize) / 8);
    Ok(None)
}
