// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The literal lanes in x86-64 assembly, for CPUs with BMI1 and BMI2.
//!
//! [`one`] runs the eight lanes of a leg through the one-symbol table and
//! [`two`] four lanes through the two-symbol table. The state of the lanes
//! takes more registers than the CPU has, so the pointers to the words, which
//! only the reloads use, are kept on the stack.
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

// The macros below expand to lines of assembly. A lane is `$n`, its number,
// `$bits`, the register of its word, and `$e`, the letter of the register
// (`rax`, `rbx`, `rcx` or `rdx`) that takes its table entries.

/// `$do!` for each of four lanes, with `$more` after the lane.
macro_rules! four {
    ($do:ident $(, $more:literal)*) => {
        concat!(
            $do!(0, "r8", "a" $(, $more)*),
            $do!(1, "r9", "b" $(, $more)*),
            $do!(2, "r10", "c" $(, $more)*),
            $do!(3, "r11", "d" $(, $more)*),
        )
    };
}

/// `$do!` for each of eight lanes, with `$more` after the lane.
macro_rules! eight {
    ($do:ident $(, $more:literal)*) => {
        concat!(
            four!($do $(, $more)*),
            $do!(4, "r12", "a" $(, $more)*),
            $do!(5, "r13", "b" $(, $more)*),
            $do!(6, "r14", "c" $(, $more)*),
            $do!(7, "r15", "d" $(, $more)*),
        )
    };
}

/// Load the register from the quadword `$n` of the struct at `rdi`.
macro_rules! load {
    ($n:literal, $r:literal, $e:literal) => {
        concat!("mov ", $r, ", [rdi + 8*", $n, "]\n")
    };
}

/// Store the register to the quadword `$n` of the struct at `rdi`.
macro_rules! store {
    ($n:literal, $r:literal, $e:literal) => {
        concat!("mov [rdi + 8*", $n, "], ", $r, "\n")
    };
}

/// Copy a quadword through `rax`.
macro_rules! copy {
    ($to:expr, $from:expr) => {
        concat!("mov rax, [", $from, "]\n", "mov [", $to, "], rax\n")
    };
}

/// Copy the lane's word pointer from the struct at `rdi` to the stack.
macro_rules! load_at {
    ($n:literal, $bits:literal, $e:literal) => {
        copy!(concat!("rsp + 8*", $n), concat!("rdi + {at} + 8*", $n))
    };
}

/// Copy the lane's word pointer from the stack to the struct at `rdi`.
macro_rules! store_at {
    ($n:literal, $bits:literal, $e:literal) => {
        copy!(concat!("rdi + {at} + 8*", $n), concat!("rsp + 8*", $n))
    };
}

/// The top 11 bits of the word, the index of its table entry.
macro_rules! index {
    ($n:literal, $bits:literal, $e:literal) => {
        concat!("shrx r", $e, "x, ", $bits, ", rsi\n")
    };
}

/// Shift the code out of the word. The CPU takes the count from the low 6
/// bits of the entry, whose low byte is the code's length.
macro_rules! shift {
    ($n:literal, $bits:literal, $e:literal) => {
        concat!("shlx ", $bits, ", ", $bits, ", r", $e, "x\n")
    };
}

/// Move the lane's word back over the whole bytes it used, at most 7.
macro_rules! reload {
    ($n:literal, $bits:literal, $e:literal) => {
        concat!(
            // rax: the bits used, at most 63. rcx: the pointer, back by an
            // eighth of them.
            "tzcnt rax, ", $bits, "\n",
            "mov rcx, [rsp + 8*", $n, "]\n",
            "mov edx, eax\n",
            "shr edx, 3\n",
            "sub rcx, rdx\n",
            "mov [rsp + 8*", $n, "], rcx\n",
            // The bits of the new word's top byte that are used.
            "and eax, 7\n",
            "mov ", $bits, ", [rcx]\n",
            // The stream is read downwards. A prefetch may take any address.
            "prefetcht0 [rcx - 320]\n",
            // The mark takes the place of the lowest bit, which no round
            // reaches.
            "or ", $bits, ", 1\n",
            "shlx ", $bits, ", ", $bits, ", rax\n",
        )
    };
}

/// One lookup of a lane in the one-symbol table: its symbol goes to byte `$i`
/// of the round in the lane's tray.
macro_rules! symbol {
    ($n:literal, $bits:literal, $e:literal, $i:literal) => {
        concat!(
            index!($n, $bits, $e),
            "movzx e", $e, "x, word ptr [rbp + r", $e, "x*2]\n",
            shift!($n, $bits, $e),
            // The symbol is the entry's high byte.
            "mov byte ptr [rdi + {tray}*", $n, " + ", $i, "], ", $e, "h\n",
        )
    };
}

/// The lane's entry in the two-symbol table.
macro_rules! entry {
    ($n:literal, $bits:literal, $e:literal) => {
        concat!("mov e", $e, "x, [rbp + r", $e, "x*4]\n")
    };
}

/// Write the two symbols of the entry at `$to` and move `$to` on by their
/// count.
macro_rules! put {
    ($to:literal, $e:literal) => {
        concat!(
            // The count is the entry's second byte.
            "movzx edi, ", $e, "h\n",
            // The symbols are its top two bytes, the first on top. The swap
            // leaves them in the low half in the order they are stored.
            "bswap e", $e, "x\n",
            "mov [", $to, "], ", $e, "x\n",
            "add ", $to, ", rdi\n",
        )
    };
}

/// One lookup of each of the four lanes in the two-symbol table.
macro_rules! pairs {
    () => {
        concat!(
            four!(index),
            four!(entry),
            four!(shift),
            put!("r12", "a"),
            put!("r13", "b"),
            put!("r14", "c"),
            put!("r15", "d"),
        )
    };
}

/// Eight one-symbol lanes.
#[repr(C)]
pub(crate) struct One {
    /// The lanes' words. They come first, where `load!` and `store!` have
    /// them.
    pub bits: [u64; 8],
    /// Where each word is in its stream.
    pub at: [*const u8; 8],
    pub table: *const [u16; TABLE],
    /// Where lane 0 writes. Lane `l` writes `l` trays on.
    pub to: *mut u8,
    /// Where lane 0 stops.
    pub end: *mut u8,
}

/// Rounds of five lookups a lane until lane 0 has written up to `end`. Leaves
/// each lane's word and pointer in `c`.
///
/// # Safety
///
/// With `rounds` the rounds that `c` asks for:
///
/// - The CPU has BMI1 and BMI2.
/// - `c.end` is `5 * rounds` bytes past `c.to`, and `rounds` is not 0.
/// - `c.to` may write the `5 * rounds` bytes at `l * TRAY` for each lane `l`
///   of the eight. Nothing is written past a lane's last symbol.
/// - `c.table` may be read, and the low byte of every entry is at most 11.
/// - Each of `c.bits` has its lowest set bit at bit 8 or lower.
/// - Each of `c.at` may read the 8 bytes it points to and the `7 * rounds`
///   bytes before them.
pub(crate) unsafe fn one<const TRAY: usize>(c: &mut One) {
    // rax, rbx, rcx, rdx   table entries, four lanes' at a time; the reloads
    //                      use rax, rcx and rdx
    // rsi                  53, the shift that leaves a word's top 11 bits
    // rdi                  where lane 0 writes the round
    // rbp                  the table
    // r8 to r15            the words of lanes 0 to 7
    //
    // rsp + 0              the word pointers of lanes 0 to 7
    // rsp + 64             where lane 0 stops
    // rsp + 72             unused
    // rsp + 80             `c`
    // rsp + 88, rsp + 96   the caller's rbp and rbx, which an operand cannot
    //                      name
    //
    // SAFETY: an index is 11 bits, so each lookup reads an entry of the
    // table. The caller's words start with at most 8 bits used and its
    // entries use at most 11, so by the count at the top of this file the
    // words read are the caller's first ones and up to `7 * rounds` bytes
    // before them, all readable. A round writes 5 bytes a lane from rdi on
    // and moves rdi on by 5, and the last one ends at `c.end`, so each lane
    // writes the `5 * rounds` bytes the caller gives it. The pushes are
    // popped, and rbx and rbp restored.
    unsafe {
        core::arch::asm!(
            "push rbx",
            "push rbp",
            "push rdi",
            "sub rsp, 80",
            eight!(load_at),
            copy!("rsp + 64", "rdi + {end}"),
            eight!(load),
            "mov rbp, [rdi + {table}]",
            "mov rdi, [rdi + {to}]",
            "mov esi, {top}",
            ".p2align 6",
            "2:",
            eight!(symbol, 0),
            eight!(symbol, 1),
            eight!(symbol, 2),
            eight!(symbol, 3),
            eight!(symbol, 4),
            eight!(reload),
            "add rdi, 5",
            "cmp rdi, [rsp + 64]",
            "jb 2b",
            "mov rdi, [rsp + 80]",
            eight!(store),
            eight!(store_at),
            "add rsp, 88",
            "pop rbp",
            "pop rbx",
            tray = const TRAY,
            top = const 64 - PEEK,
            at = const offset_of!(One, at),
            table = const offset_of!(One, table),
            to = const offset_of!(One, to),
            end = const offset_of!(One, end),
            inout("rdi") c => _, out("rax") _, out("rcx") _, out("rdx") _, out("rsi") _, out("r8") _, out("r9") _,
            out("r10") _, out("r11") _, out("r12") _, out("r13") _, out("r14") _, out("r15") _,
        );
    }
}

/// Four two-symbol lanes.
#[repr(C)]
pub(crate) struct Two {
    /// The lanes' words. They come first, and `to` after them, where `load!`
    /// and `store!` have the eight.
    pub bits: [u64; 4],
    /// Where each lane writes.
    pub to: [*mut u8; 4],
    /// Where each word is in its stream.
    pub at: [*const u8; 4],
    pub table: *const [[u8; 4]; TABLE],
    pub rounds: usize,
}

const _: () = assert!(offset_of!(One, bits) == 0 && offset_of!(Two, bits) == 0 && offset_of!(Two, to) == 32);

/// `c.rounds` rounds of five lookups a lane. Leaves each lane's word, its
/// pointer, and the place after its last symbol in `c`.
///
/// # Safety
///
/// With `rounds` for `c.rounds`:
///
/// - The CPU has BMI1 and BMI2.
/// - `rounds` is not 0.
/// - Each of `c.to` may write `10 * rounds` bytes. A lookup writes two bytes
///   whatever its count, so a lane whose last one gave one symbol has written
///   one byte past it, which is among these.
/// - `c.table` may be read, and every entry has a length of at most 11 in its
///   first byte and a count of at most 2 in its second. The count is not
///   masked.
/// - Each of `c.bits` has its lowest set bit at bit 8 or lower.
/// - Each of `c.at` may read the 8 bytes it points to and the `7 * rounds`
///   bytes before them.
pub(crate) unsafe fn two(c: &mut Two) {
    // rax, rbx, rcx, rdx   the lanes' table entries; the reloads use rax, rcx
    //                      and rdx
    // rsi                  53, the shift that leaves a word's top 11 bits
    // rdi                  an entry's count of symbols
    // rbp                  the table
    // r8 to r11            the words of lanes 0 to 3
    // r12 to r15           where lanes 0 to 3 write
    //
    // rsp + 0              the word pointers of lanes 0 to 3
    // rsp + 32             the rounds left
    // rsp + 40             unused
    // rsp + 48             `c`
    // rsp + 56, rsp + 64   the caller's rbp and rbx, which an operand cannot
    //                      name
    //
    // SAFETY: the reads are bounded as in `one`. A lookup writes two bytes
    // and moves its lane on by at most 2, so before the last of `5 * rounds`
    // a lane has moved on by at most `10 * rounds - 2`, and the two bytes end
    // within the `10 * rounds` the caller gives it. The pushes are popped,
    // and rbx and rbp restored.
    unsafe {
        core::arch::asm!(
            "push rbx",
            "push rbp",
            "push rdi",
            "sub rsp, 48",
            four!(load_at),
            eight!(load),
            "mov rbp, [rdi + {table}]",
            copy!("rsp + 32", "rdi + {rounds}"),
            "mov esi, {top}",
            ".p2align 6",
            "2:",
            pairs!(),
            pairs!(),
            pairs!(),
            pairs!(),
            pairs!(),
            four!(reload),
            "dec qword ptr [rsp + 32]",
            "jnz 2b",
            "mov rdi, [rsp + 48]",
            eight!(store),
            four!(store_at),
            "add rsp, 56",
            "pop rbp",
            "pop rbx",
            top = const 64 - PEEK,
            at = const offset_of!(Two, at),
            table = const offset_of!(Two, table),
            rounds = const offset_of!(Two, rounds),
            inout("rdi") c => _, out("rax") _, out("rcx") _, out("rdx") _, out("rsi") _, out("r8") _, out("r9") _,
            out("r10") _, out("r11") _, out("r12") _, out("r13") _, out("r14") _, out("r15") _,
        );
    }
}
