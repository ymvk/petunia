// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The eight-lane literal legs in AArch64 assembly.
//!
//! [`one`] runs the lanes through the one-symbol table and [`two`] through
//! the two-symbol table. Eight lanes have a word, a pointer to it and a place
//! to write each, which with the table, the count of rounds and a temporary
//! take 27 registers, and a compiler spills some of them.
//!
//! A lane's word holds its unused bits at the top, above a mark bit whose
//! trailing zeros count the bits used. Both loops run rounds of five lookups
//! a lane and one reload, and the same count bounds what a round reads:
//!
//! - A round starts with at most 8 bits used: the reload before it leaves at
//!   most 7, and the last word of a stream, which is the first one read, has
//!   up to 8 taken by its padding and end mark.
//! - A lookup uses at most 11 bits, so after five the mark is at bit 63 or
//!   lower, still in the word, and each lookup's 11 bits are above it.
//! - The reload moves the word back over the whole bytes used, at most 7. In
//!   `rounds` rounds a lane reads no lower than `7 * rounds` bytes before its
//!   first word, and no higher than that word's end.
#![allow(unsafe_code)]

use crate::huffman::{PEEK, TABLE};
use core::mem::offset_of;

/// Eight lanes: the unused bits of each word at the top, above a mark bit
/// whose trailing zeros count the bits used; where each word is; and where
/// each lane writes.
#[repr(C)]
pub(crate) struct Eight {
    pub bits: [u64; 8],
    pub at: [*const u8; 8],
    pub to: [*mut u8; 8],
    /// The table and the rounds, which [`one`] and [`two`] set.
    table: *const u8,
    rounds: u64,
}

const _: () = assert!(offset_of!(Eight, rounds) == offset_of!(Eight, table) + 8);

impl Eight {
    pub(crate) fn new(bits: [u64; 8], at: [*const u8; 8], to: [*mut u8; 8]) -> Eight {
        Eight { bits, at, to, table: core::ptr::null(), rounds: 0 }
    }
}

// The macros below expand to lines of assembly. A lane is `$bits`, the
// register of its word, `$at`, that of the pointer to the word, and `$to`,
// that of the place it writes.

/// `$do!` for each of the eight lanes, with `$more` after the lane.
macro_rules! each {
    ($do:ident $(, $more:literal)*) => {
        concat!(
            $do!("x1", "x9", "x20" $(, $more)*),
            $do!("x2", "x10", "x21" $(, $more)*),
            $do!("x3", "x11", "x22" $(, $more)*),
            $do!("x4", "x12", "x23" $(, $more)*),
            $do!("x5", "x13", "x24" $(, $more)*),
            $do!("x6", "x14", "x25" $(, $more)*),
            $do!("x7", "x15", "x26" $(, $more)*),
            $do!("x8", "x16", "x27" $(, $more)*),
        )
    };
}

/// Load (`ldp`) or store (`stp`) the registers of two lanes, `$n` and the one
/// after, from or to the struct at x0.
macro_rules! two_lanes {
    ($op:literal, $n:literal, $bits:literal, $at:literal, $to:literal) => {
        concat!(
            $op, " ", $bits, ", [x0, #{bits} + 8*", $n, "]\n",
            $op, " ", $at, ", [x0, #{at} + 8*", $n, "]\n",
            $op, " ", $to, ", [x0, #{to} + 8*", $n, "]\n",
        )
    };
}

/// [`two_lanes`] for all eight.
macro_rules! lanes {
    ($op:literal) => {
        concat!(
            two_lanes!($op, 0, "x1, x2", "x9, x10", "x20, x21"),
            two_lanes!($op, 2, "x3, x4", "x11, x12", "x22, x23"),
            two_lanes!($op, 4, "x5, x6", "x13, x14", "x24, x25"),
            two_lanes!($op, 6, "x7, x8", "x15, x16", "x26, x27"),
        )
    };
}

/// Everything before the loop. x0 and x19 go to d0 and d1, since the loop of
/// [`two`] uses both and x19 cannot be an operand.
macro_rules! enter {
    () => {
        concat!("fmov d0, x0\n", "fmov d1, x19\n", lanes!("ldp"), "ldp x28, x30, [x0, #{table}]\n")
    };
}

/// Everything after the loop.
macro_rules! leave {
    () => {
        concat!("fmov x0, d0\n", "fmov x19, d1\n", lanes!("stp"))
    };
}

/// One lookup of a lane in the one-symbol table: its symbol goes to byte `$i`
/// of the round.
macro_rules! symbol {
    ($bits:literal, $at:literal, $to:literal, $i:literal) => {
        concat!(
            // The word's top 11 bits are the index of the entry.
            "lsr x17, ", $bits, ", #{top}\n",
            "ldrh w17, [x28, x17, lsl #1]\n",
            // The CPU takes the count from the low 6 bits of the entry, whose
            // low byte is the code's length.
            "lsl ", $bits, ", ", $bits, ", x17\n",
            // The symbol is the entry's high byte.
            "lsr w17, w17, #8\n",
            "strb w17, [", $to, ", #", $i, "]\n",
        )
    };
}

/// Move the lane's place on by a round's five symbols.
macro_rules! advance {
    ($bits:literal, $at:literal, $to:literal) => {
        concat!("add ", $to, ", ", $to, ", #5\n")
    };
}

/// One lookup of a lane in the two-symbol table: its symbols go to the lane's
/// place, which moves on by their count.
macro_rules! pair {
    ($bits:literal, $at:literal, $to:literal) => {
        concat!(
            "lsr x17, ", $bits, ", #{top}\n",
            "ldr w17, [x28, x17, lsl #2]\n",
            "lsl ", $bits, ", ", $bits, ", x17\n",
            // The symbols are the entry's second and third bytes. Both are
            // stored, whether the entry holds one or two.
            "lsr w0, w17, #8\n",
            "strh w0, [", $to, "]\n",
            // The count is the entry's top two bits.
            "add ", $to, ", ", $to, ", x17, lsr #30\n",
        )
    };
}

/// Move the lane's word back over the whole bytes it used, at most 7, through
/// the temporary `$t`.
macro_rules! reload {
    ($bits:literal, $at:literal, $to:literal, $t:literal) => {
        concat!(
            // The bits used, at most 63, are the trailing zeros.
            "rbit ", $t, ", ", $bits, "\n",
            "clz ", $t, ", ", $t, "\n",
            "sub ", $at, ", ", $at, ", ", $t, ", lsr #3\n",
            "ldr ", $bits, ", [", $at, "]\n",
            // The bits of the new word's top byte that are used.
            "and ", $t, ", ", $t, ", #7\n",
            // The mark takes the place of the lowest bit, which no round
            // reaches.
            "orr ", $bits, ", ", $bits, ", #1\n",
            "lsl ", $bits, ", ", $bits, ", ", $t, "\n",
        )
    };
}

/// `rounds` rounds of five lookups a lane through the one-symbol table.
/// Leaves each lane's word, its pointer, and the place after its last symbol
/// in `c`.
///
/// # Safety
///
/// - `rounds` is not 0.
/// - Each of `c.to` may write `5 * rounds` bytes. Nothing is written past a
///   lane's last symbol.
/// - The low byte of every entry of `table` is at most 11.
/// - Each of `c.bits` has its lowest set bit at bit 8 or lower.
/// - Each of `c.at` may read the 8 bytes it points to and the `7 * rounds`
///   bytes before them.
#[inline(always)]
pub(crate) unsafe fn one(c: &mut Eight, table: &[u16; TABLE], rounds: usize) {
    (c.table, c.rounds) = (table.as_ptr().cast(), rounds as u64);
    // x1 to x8     the words of lanes 0 to 7
    // x9 to x16    the pointers to them
    // x17          a table entry, or the bits a word has used
    // x20 to x27   where the lanes write the round
    // x28          the table
    // x30          the rounds left
    // d0, d1       `c`, and the caller's x19
    //
    // SAFETY: an index is 11 bits, so each lookup reads an entry of the
    // table. The caller's words start with at most 8 bits used and its
    // entries use at most 11, so by the count at the top of this file the
    // words read are the caller's first ones and up to `7 * rounds` bytes
    // before them, all readable. A round writes 5 bytes a lane and moves its
    // place on by 5, so each lane writes the `5 * rounds` bytes the caller
    // gives it. The block uses no stack and restores x19.
    unsafe {
        core::arch::asm!(
            enter!(),
            ".p2align 6",
            "2:",
            each!(symbol, 0),
            each!(symbol, 1),
            each!(symbol, 2),
            each!(symbol, 3),
            each!(symbol, 4),
            each!(advance),
            "sub x30, x30, #1",
            each!(reload, "x17"),
            "cbnz x30, 2b",
            leave!(),
            top = const 64 - PEEK,
            bits = const offset_of!(Eight, bits),
            at = const offset_of!(Eight, at),
            to = const offset_of!(Eight, to),
            table = const offset_of!(Eight, table),
            inout("x0") c as *mut Eight => _,
            out("x20") _, out("x21") _, out("x22") _, out("x23") _, out("x24") _,
            out("x25") _, out("x26") _, out("x27") _, out("x28") _,
            clobber_abi("C"),
        );
    }
}

/// [`one`] through the two-symbol table, each lane moving on by the symbols
/// its lookups give.
///
/// # Safety
///
/// - `rounds` is not 0.
/// - Each of `c.to` may write `10 * rounds` bytes. A lookup writes two bytes
///   whatever its count, so a lane whose last one gave one symbol has written
///   one byte past it, which is among these.
/// - Every entry of `table` has a length of at most 11 in its low byte and a
///   count of at most 2 in its top two bits.
/// - Each of `c.bits` has its lowest set bit at bit 8 or lower.
/// - Each of `c.at` may read the 8 bytes it points to and the `7 * rounds`
///   bytes before them.
#[inline(always)]
pub(crate) unsafe fn two(c: &mut Eight, table: &[[u8; 4]; TABLE], rounds: usize) {
    (c.table, c.rounds) = (table.as_ptr().cast(), rounds as u64);
    // The registers are those of `one`, but the lanes' places move on with
    // each lookup, and
    //
    // x0           the symbols of an entry
    // x17, x0, x19 the bits a word has used, in turn
    //
    // SAFETY: the reads are bounded as in `one`. A lookup writes two bytes
    // and moves its lane on by at most 2, so before the last of `5 * rounds`
    // a lane has moved on by at most `10 * rounds - 2`, and the two bytes end
    // within the `10 * rounds` the caller gives it. The block uses no stack
    // and restores x19.
    unsafe {
        core::arch::asm!(
            enter!(),
            ".p2align 6",
            "2:",
            each!(pair),
            each!(pair),
            each!(pair),
            each!(pair),
            each!(pair),
            "sub x30, x30, #1",
            reload!("x1", "x9", "x20", "x17"),
            reload!("x2", "x10", "x21", "x0"),
            reload!("x3", "x11", "x22", "x19"),
            reload!("x4", "x12", "x23", "x17"),
            reload!("x5", "x13", "x24", "x0"),
            reload!("x6", "x14", "x25", "x19"),
            reload!("x7", "x15", "x26", "x17"),
            reload!("x8", "x16", "x27", "x0"),
            "cbnz x30, 2b",
            leave!(),
            top = const 64 - PEEK,
            bits = const offset_of!(Eight, bits),
            at = const offset_of!(Eight, at),
            to = const offset_of!(Eight, to),
            table = const offset_of!(Eight, table),
            inout("x0") c as *mut Eight => _,
            out("x20") _, out("x21") _, out("x22") _, out("x23") _, out("x24") _,
            out("x25") _, out("x26") _, out("x27") _, out("x28") _,
            clobber_abi("C"),
        );
    }
}

/// Ask for the cache lines of `src`.
pub(crate) fn soon(src: &[u8]) {
    for line in src.chunks(64) {
        // SAFETY: a prefetch changes nothing the program can see and faults
        // on no address, and `line` is in `src`.
        unsafe {
            core::arch::asm!("prfm pldl1keep, [{}]", in(reg) line.as_ptr(), options(nostack, preserves_flags, readonly))
        };
    }
}
