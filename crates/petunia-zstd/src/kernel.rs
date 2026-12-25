// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The sequence loops in x86-64 assembly, for CPUs with BMI1, BMI2 and AVX2.
//!
//! A loop decodes and executes sequences in rounds of four. Each sequence
//! gives what `rows` in [`crate::sequences`] gives. The stream, the output and
//! the count of sequences are checked once a round, against the most that four
//! sequences can use. A sequence checks only what the data decides: its bits,
//! how far back its match is, and a long literal run.
//!
//! # Steps and loops
//!
//! A sequence takes one of two steps:
//!
//! - The quick step is for two lengths without extra bits: at most 15
//!   literals and a match of at most 34 bytes. It copies 16 literals, and two
//!   quick steps share one refill of the bits.
//! - The full step reads the extra bits of both lengths, copies 64 literals
//!   or more, and refills the bits every time.
//!
//! There are three loops:
//!
//! - The plain loop is for two plain tables of lengths, where every row with
//!   extra bits is cold. It takes quick steps, and a full step for a cold row.
//! - The far loop is the plain loop for blocks whose matches reach far back.
//!   Their sources are seldom in a near cache, and a load that waits for memory
//!   delays the decoding after it. So a quick step only prefetches the source of
//!   its match. It defers its two copies to the same step of the next round.
//! - The general loop is for all other tables. It takes full steps.
//!
//! A sequence that fits neither step ends the loop before any of it is
//! decoded, and the caller decodes it a field at a time.
//!
//! # Rows and bits
//!
//! [`crate::tables`] documents a row. Its bytes are the state bits (0), the
//! extra bits (1), the low byte of the baseline (2), a zero (3), the bits that a
//! sequence takes for the row (4), the high byte of the baseline (5), which is 0
//! only for a baseline under 256, and the row that the next state counts from (6
//! and 7). A cold row has 64 more in bytes 0 and 4. A literal length's baseline
//! of 256 or more is one shifted by its extra bits, and has 255 for its low byte.
//!
//! The loops hold a state as two registers: the address that it counts from,
//! and the state bits, which count rows from there. The address is 48 too
//! high, because `r15` holds the address of the tables plus 48. The tables start
//! on a 64-byte boundary, so the low 6 bits of `r15` are 48, and `shrx` by
//! `r15` shifts the row that the next state counts from down from bit 48.
//!
//! `r14` points at a word of 8 bytes of the stream, and `r12` counts its unread
//! bits, which are the low ones. Once a sequence's bits are taken off `r12`, the
//! word shifted down by `r12` starts with them. From the lowest on they are the
//! state bits of the offset, the match length and the literal length, and then
//! the extra bits of the literal length, the match length and the offset.
//!
//! # Bounds
//!
//! These hold for any input, corrupt or not.
//!
//! - Stream: a round starts with the word at least 28 bytes into the stream. A
//!   refill moves the word back by at most 7 bytes, and nothing moves it up. A
//!   round has at most four refills. In the general loop each step has one. In
//!   the others each pair of steps has at most two: a full step has one, and so
//!   has a quick step that is the second of its pair. The second step has one
//!   more before it only if the first step had none. So every load is of 8 bytes
//!   inside the stream.
//! - Output of a sequence: a quick step makes at most 15 + 34 = 49 bytes. A full
//!   step makes at most 255 + 258 = 513, or a longer literal run and 258. The
//!   copies write at most 61 bytes past the end of their sequence: a full step
//!   stores 64 bytes of literals, and its sequence has at least 3 bytes. A long
//!   run and a match write at most 31 bytes past their own end.
//! - Output of a round: a round of the general loop starts at least 4 * 513 + 640
//!   bytes before the end of the output, and a round of the others at least
//!   4 * 64 + 640. The full step takes a cold row, whose literal length has `x`
//!   extra bits, only if it starts at least `2 << x` bytes before the place that
//!   is 4 * 513 + 640 before the end. A run of 256 literals or more is shorter
//!   than `2 << x`, so it ends before that place. All else that the step and the
//!   steps after it make fits in the 4 * 513 bytes. So the copies stay at least
//!   640 - 61 bytes before the end.
//! - Literals: a quick step loads 16 bytes and does not check that there are as
//!   many. The three before it in a round take at most 45, so it loads at most
//!   61 bytes past the last literal. A full step loads 64 bytes, and starts no
//!   later than at the end of the literals: a full step before it has checked
//!   them, and after quick steps the cold path does. The rest of a long run is
//!   loaded once the run is checked, up to 31 bytes past its end.
//! - Matches: a source is checked against the start of the output. A copy moves
//!   16 bytes from at least 16 back, so it reads only what is already written.
//!   A match from `d < 16` back starts with a load of 16 bytes, of which `16 - d`
//!   are past the place it writes to. They are in the output, and the shuffle
//!   drops them.
//! - Tables: the next states of a row are rows of its table.
#![allow(unsafe_code)]

use crate::Error;
use crate::bits::Backward;
use crate::copy::Output;
use crate::sequences::Loop;
use crate::tables::Tables;

/// The bytes at the end of the output that no sequence of a round reaches. The
/// copies need 61 of them.
const END: usize = 640;

/// The most that a round of full steps makes, besides runs of 256 literals or more.
const ROUND: usize = 4 * 513;

/// At least the most that a round of quick steps makes.
const QUICK_ROUND: usize = 4 * 64;

/// The most that a round moves back in the stream.
const BACK: usize = 4 * 7;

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

/// What a loop is given and gives back. The assembly has the offsets of the fields
/// as numbers, which the assertions below check.
#[repr(C)]
struct Ctx {
    /// The rows of the literal length, the offset and the match length.
    i: [u64; 3],
    /// The word of the stream, and its unread bits.
    stream: *const u8,
    unread: u64,
    /// The next literal, and the next place in the output.
    lits: *const u8,
    at: *mut u8,
    /// The recent offsets, each 3 too high, in a ring: sequence `k` of a round
    /// writes slot `k`, so the last offset before it is in slot `k - 1`.
    rep: [u32; 4],
    lits_end: *const u8,
    /// The start of the output.
    start: *const u8,
    /// [`REPEAT`].
    repeat: *const [u8; 16],
    /// The rounds left.
    fours: u64,
    /// The last place in the output that a cold row's literals may reach.
    limit: *const u8,
    /// The first place in the stream that a round may start from.
    stream_least: *const u8,
    /// The last place in the output that a round may start from.
    room: *const u8,
}

const _: () = {
    use core::mem::offset_of;
    assert!(offset_of!(Ctx, i) == 0 && offset_of!(Ctx, stream) == 24 && offset_of!(Ctx, unread) == 32);
    assert!(offset_of!(Ctx, lits) == 40 && offset_of!(Ctx, at) == 48 && offset_of!(Ctx, rep) == 56);
    assert!(offset_of!(Ctx, lits_end) == 72 && offset_of!(Ctx, start) == 80 && offset_of!(Ctx, repeat) == 88);
    assert!(offset_of!(Ctx, fours) == 96 && offset_of!(Ctx, limit) == 104);
    assert!(offset_of!(Ctx, stream_least) == 112 && offset_of!(Ctx, room) == 120);
};

// The registers in every loop:
//
//   r8, r9     the literal length's state: its row is at r8 + 8 * r9 - 48
//   rsi, rbp   the offset's state, the same way
//   r11, r13   the match length's state, the same way
//   r15        the address of the tables plus 48, never written
//   r14        the address of the word of the stream
//   r12        the unread bits of the word, 0 to 63, and at least 56 after a refill
//   r10        the next literal
//   rdi        the next place in the output
//   rax        the literal length's row, then the literal length, then the
//              address of the match's source less 3
//   rdx        the match length's row, then the match length
//   rcx        the offset's row, then its extra bits
//   rbx        the bits that two rows take, then the word's bits after the state
//              bits, then the offset plus 3
//   xmm0, ymm1 the bytes of a copy
//
// Between the load of a row and that of the next, rsi and r11 are temporaries.
//
// The stack in every loop:
//
//   rsp + 0    the end of the literals
//   rsp + 8    the start of the output less 3
//   rsp + 16   the start of the output
//   rsp + 24   the address of REPEAT
//   rsp + 32   the ring of recent offsets, each 3 too high, four slots of 4 bytes
//   rsp + 48   the rounds left
//   rsp + 56   the last place in the output that a cold row's literals may reach
//   rsp + 64   the first place in the stream that a round may start from
//   rsp + 72   the last place in the output that a round may start from
//
// The far loop only:
//
//   rsp + 80   the deferred copies, a slot of 32 bytes for each sequence of a
//              round, with the fields that `deferred` names
//   rsp + 208  the scratch, 32 bytes that a slot with nothing to copy points at
//
// This frame is 80 bytes, and 240 in the far loop. Above it are the address of
// the Ctx, rbp and rbx.
//
// Labels between macros have three digits: the step (2 quick, 3 full), the
// sequence of the round (0 to 3), and the place:
//
//   0   the sequence starts; sequence 4 is the end of the round
//   1   the full step has its bits
//   3   the match is copied, and edx is its length
//   4   rbx is the offset plus 3, for an offset of at least 16
//   5   the offset has fewer than 5 extra bits: a recent or a short one
//   6   the match is longer than 16
//   7   the sequence does not fit the step
//   8   the literal run is longer than 64
//   9   the literals are copied
//
// 40 to 49 are the calls of the far loop and the place after them, and 90 to 95
// are the exits. The others are for one macro, but for 71, which `stop_before`
// has for all macros of a sequence that does not fit its step.

/// Copy 16 bytes from the address `$from` to the address `$to`.
macro_rules! copy16 {
    ($from:literal, $to:literal) => { concat!("vmovdqu xmm0, [", $from, "]\n", "vmovdqu [", $to, "], xmm0\n") };
}

/// The row of the literal length's state, from byte `$byte` on.
macro_rules! ll {
    ($byte:literal) => { concat!("[r8 + r9*8 - 48 + ", $byte, "]") };
}

/// The row of the offset's state, from byte `$byte` on.
macro_rules! of {
    ($byte:literal) => { concat!("[rsi + rbp*8 - 48 + ", $byte, "]") };
}

/// The row of the match length's state, from byte `$byte` on.
macro_rules! ml {
    ($byte:literal) => { concat!("[r11 + r13*8 - 48 + ", $byte, "]") };
}

/// The ring slot of the offset `$back` sequences before sequence `$k`.
macro_rules! ring {
    ($k:tt, $back:tt) => { concat!("[rsp + 32 + 4*((", $k, " - ", $back, ") and 3)]") };
}

/// A field of the deferred copies' slot of sequence `$k`. The address that a
/// match is copied from is kept 3 too low.
macro_rules! deferred {
    ($k:tt, literals to) => { concat!("[rsp + 80 + 32*", $k, "]") };
    ($k:tt, literals from) => { concat!("[rsp + 80 + 32*", $k, " + 8]") };
    ($k:tt, match to) => { concat!("[rsp + 80 + 32*", $k, " + 16]") };
    ($k:tt, match from) => { concat!("[rsp + 80 + 32*", $k, " + 24]") };
}

/// The number after `$k`.
macro_rules! after {
    (0) => { 1 };
    (1) => { 2 };
    (2) => { 3 };
    (3) => { 4 };
}

/// Set up the stack and the registers from the [`Ctx`] at `rdi`, below a frame
/// of `$frame` bytes.
macro_rules! enter {
    ($frame:literal) => {
        concat!(
            "push rbx\n", "push rbp\n", "push rdi\n",
            "sub rsp, ", $frame, "\n",
            // The end of the literals, the start of the output, REPEAT, the ring.
            "mov rax, [rdi + 72]\n", "mov [rsp], rax\n",
            "mov rax, [rdi + 80]\n", "mov [rsp + 16], rax\n",
            "sub rax, 3\n", "mov [rsp + 8], rax\n",
            "mov rax, [rdi + 88]\n", "mov [rsp + 24], rax\n",
            copy16!("rdi + 56", "rsp + 32"),
            // The rounds, and the places that a cold row's literals and a round are
            // checked against.
            "mov rax, [rdi + 96]\n", "mov [rsp + 48], rax\n",
            "mov rax, [rdi + 104]\n", "mov [rsp + 56], rax\n",
            "mov rax, [rdi + 112]\n", "mov [rsp + 64], rax\n",
            "mov rax, [rdi + 120]\n", "mov [rsp + 72], rax\n",
            // The states, with no state bits to add yet.
            "mov r8, [rdi + 0]\n", "lea r8, [r15 + r8*8]\n",
            "mov rsi, [rdi + 8]\n", "lea rsi, [r15 + rsi*8]\n",
            "mov r11, [rdi + 16]\n", "lea r11, [r15 + r11*8]\n",
            "xor r13d, r13d\n", "xor r9d, r9d\n", "xor ebp, ebp\n",
            // The stream, the literals and the output.
            "mov r14, [rdi + 24]\n",
            "mov r12, [rdi + 32]\n",
            "mov r10, [rdi + 40]\n",
            "mov rdi, [rdi + 48]\n",
        )
    };
}

/// Write a state, in the registers `$from` and `$bits`, to the [`Ctx`] at `rdi`
/// as the number of its row.
macro_rules! leave_row {
    ($from:literal, $bits:literal, $field:literal) => {
        concat!(
            "lea ", $from, ", [", $from, " + ", $bits, "*8]\n",
            "sub ", $from, ", r15\n",
            "shr ", $from, ", 3\n",
            "mov [rdi + ", $field, "], ", $from, "\n",
        )
    };
}

/// The exits. Each puts a status in `eax` and goes on to 95, which writes the
/// state back to the [`Ctx`]. The frame is `$frame` bytes. The status is
///
/// - 0 from 90: a round ended, and no other can start;
/// - 1 from 91: a sequence takes more literals than there are;
/// - 2 from 92: a match starts before the output, or its offset is 0;
/// - 3 and 256 times the sequence's number in its round, from `stop_before`:
///   the sequence is one for the caller.
///
/// After 1 and 2 the states are not valid, and deferred copies may be missing.
macro_rules! leave {
    ($frame:literal) => {
        concat!(
            "90:\n", "xor eax, eax\n", "jmp 95f\n",
            "91:\n", "mov eax, 1\n", "jmp 95f\n",
            "92:\n", "mov eax, 2\n",
            "95:\n",
            "mov rdx, rdi\n",
            "mov rdi, [rsp + ", $frame, "]\n",
            leave_row!("r8", "r9", 0),
            leave_row!("rsi", "rbp", 8),
            leave_row!("r11", "r13", 16),
            // The stream, the literals, the output, the ring and the rounds.
            "mov [rdi + 24], r14\n",
            "mov [rdi + 32], r12\n",
            "mov [rdi + 40], r10\n",
            "mov [rdi + 48], rdx\n",
            copy16!("rsp + 32", "rdi + 56"),
            "mov rcx, [rsp + 48]\n", "mov [rdi + 96], rcx\n",
        )
    };
}

/// Take the frame of `$frame` bytes and the address of the [`Ctx`] off the
/// stack, and restore the registers.
macro_rules! restore {
    ($frame:literal) => {
        concat!("add rsp, ", $frame, " + 8\n", "pop rbp\n", "pop rbx\n", "vzeroupper\n")
    };
}

/// Load the rows of the three states.
macro_rules! load_rows {
    () => {
        concat!("mov rdx, ", ml!(0), "\n", "mov rax, ", ll!(0), "\n", "mov rcx, ", of!(0), "\n")
    };
}

/// Read the state bits of the rows in `rax`, `rcx` and `rdx`, and leave the bits
/// above them in `rbx`. The sequence's bits are off `r12` already.
///
/// `shrx` takes its count from the low 6 bits of a register and `bzhi` from the
/// low 8, and a row has its state bits there. A cold row's mark has to be off.
macro_rules! read_states {
    () => {
        concat!(
            "shrx rbp, [r14], r12\n",
            "lea ebx, [rcx + rdx]\n",
            "shrx r13, rbp, rcx\n",
            "shrx r9, rbp, rbx\n",
            "shrx rbx, r9, rax\n",
            "bzhi r13, r13, rdx\n",
            "bzhi r9, r9, rax\n",
            "bzhi rbp, rbp, rcx\n",
        )
    };
}

/// Move the word back over its read bytes. The register `$t` is a temporary.
///
/// `r12 >> 3` bytes of the word are unread, 0 to 7, and 7 are to be, so the word
/// moves by 7 less those. `r12` becomes 56 to 63.
macro_rules! refill {
    ($t:literal) => {
        concat!("mov ", $t, ", r12\n", "shr ", $t, ", 3\n", "or r12d, 56\n", "lea r14, [r14 + ", $t, " - 7]\n")
    };
}

/// Decode an offset and find its match's source. In: the offset's row in `rcx`,
/// its extra bits at the bottom of `rbx`, the literal length in `eax`, and `rdi`
/// past the literals. Out: the offset plus 3 in `rbx` and in the ring, and the
/// address of the source less 3 in `rax`.
///
/// The value is one shifted by the count of extra bits, plus those bits. Above 3
/// it is an offset plus 3, which is what the ring holds. With 5 extra bits it is
/// at least 32, so the offset is at least 29. Smaller values go to `repeat`.
///
/// `rbx` is under `1 << 32` and the output is above that address, so the
/// subtraction does not wrap, and one comparison finds a source before the start.
macro_rules! offset {
    ($step:tt, $k:tt) => {
        concat!(
            "movzx ecx, ch\n",
            "bzhi rbx, rbx, rcx\n", "bts rbx, rcx\n",
            "cmp ecx, 5\n", "jb ", $step, $k, "5f\n",
            "mov ", ring!($k, 0), ", ebx\n",
            $step, $k, "4:\n",
            "mov rax, rdi\n", "sub rax, rbx\n",
            "cmp rax, [rsp + 8]\n", "jb 92f\n",
        )
    };
}

/// The offsets that `offset` leaves: a value of 1 to 31 in `rbx`, and the literal
/// length in `eax`.
///
/// A match from at least 16 back returns to the step. The first 16 bytes of a
/// closer one are copied here. `$deferred` is assembly for before that, and
/// `$length` for the match length in `edx`, where the step has not made it yet.
macro_rules! repeat {
    ($step:tt, $k:tt, $deferred:expr, $length:expr) => {
        concat!(
            $step, $k, "5:\n",
            "cmp ebx, 3\n", "ja 54f\n",
            // 1 to 3 choose a recent offset, or after no literals the next older
            // one: ebx = value - 1 + (literals == 0).
            "cmp eax, 1\n",
            "adc ebx, -1\n",
            "jz 51f\n",
            "cmp ebx, 2\n", "jb 52f\n",
            "je 53f\n",
            // 3: the last offset less one, which counts as a new offset.
            "mov ebx, ", ring!($k, 1), "\n",
            "dec ebx\n",
            "jmp 54f\n",
            // 0: the last offset. The two before it move up a slot.
            "51:\n",
            "mov ebx, ", ring!($k, 1), "\n",
            "mov ecx, ", ring!($k, 2), "\n",
            "mov eax, ", ring!($k, 3), "\n",
            "mov ", ring!($k, 0), ", ebx\n",
            "mov ", ring!($k, 1), ", ecx\n",
            "mov ", ring!($k, 2), ", eax\n",
            "jmp 55f\n",
            // 1: the one before the last. The oldest moves up a slot.
            "52:\n",
            "mov ebx, ", ring!($k, 2), "\n",
            "mov eax, ", ring!($k, 3), "\n",
            "mov ", ring!($k, 0), ", ebx\n",
            "mov ", ring!($k, 2), ", eax\n",
            "jmp 55f\n",
            // 2: the oldest.
            "53:\n",
            "mov ebx, ", ring!($k, 3), "\n",
            "mov ", ring!($k, 0), ", ebx\n",
            "jmp 55f\n",
            // A new offset. 3 stands for an offset of 0, which is corrupt.
            "54:\n",
            "cmp ebx, 3\n", "je 92f\n",
            "mov ", ring!($k, 0), ", ebx\n",
            "55:\n",
            "cmp ebx, 19\n", "jae ", $step, $k, "4b\n",
            // From 1 to 15 back. Check the source, load it, and repeat its bytes up
            // to the match over 16, by the shuffle of its distance.
            "sub ebx, 3\n",
            $deferred,
            "mov rax, rdi\n", "sub rax, rbx\n",
            "cmp rax, [rsp + 16]\n", "jb 92f\n",
            "mov ecx, ebx\n", "shl ecx, 4\n",
            "vmovdqu xmm0, [rax]\n",
            "add rcx, [rsp + 24]\n",
            "vpshufb xmm0, xmm0, [rcx]\n",
            "vmovdqu [rdi], xmm0\n",
            // The rest comes from as few whole distances back as make 16 or more.
            // It starts at byte 16, whose source is then less than one distance
            // before the match, so no read is before the source.
            "mov rax, rdi\n",
            "56:\n",
            "sub rax, rbx\n",
            "lea rcx, [rax + 16]\n",
            "cmp rcx, rdi\n", "ja 56b\n",
            "sub rax, 3\n",
            $length,
            "cmp edx, 16\n", "ja ", $step, $k, "6b\n",
            "jmp ", $step, $k, "3b\n",
        )
    };
}

/// Copy the rest of a match of `edx` bytes, more than 16, and return to the
/// step. `$deferred` is assembly for before that. Bytes 16 to 47 are copied
/// whatever the length, so a match of up to 48 bytes takes one branch here.
macro_rules! longer {
    ($step:tt, $k:tt, $deferred:expr) => {
        concat!(
            $step, $k, "6:\n",
            $deferred,
            copy16!("rax + 16 + 3", "rdi + 16"),
            copy16!("rax + 32 + 3", "rdi + 32"),
            "cmp edx, 48\n", "jbe ", $step, $k, "3b\n",
            "mov ecx, 48\n",
            "61:\n",
            copy16!("rax + rcx + 3", "rdi + rcx"),
            "add rcx, 16\n",
            "cmp rcx, rdx\n", "jb 61b\n",
            "jmp ", $step, $k, "3b\n",
        )
    };
}

/// The full step of sequence `$k`, once its bits are off `r12`. The rows are in
/// `rax`, `rcx` and `rdx`, and the marks of cold ones are off.
macro_rules! full {
    ($k:tt) => {
        concat!(
            "3", $k, "1:\n",
            read_states!(),
            refill!("r11"),
            // The literal length: its baseline and its extra bits.
            "movzx esi, ah\n",
            "shrx r8, rax, r15\n", "lea r8, [r15 + r8*8]\n",
            "shr eax, 16\n",
            "bzhi r11, rbx, rsi\n", "shrx rbx, rbx, rsi\n",
            "add rax, r11\n",
            // Copy 64 literals, and then check that the run ends in time.
            "vmovdqu ymm0, [r10]\n", "vmovdqu ymm1, [r10 + 32]\n",
            "vmovdqu [rdi], ymm0\n", "vmovdqu [rdi + 32], ymm1\n",
            "add r10, rax\n", "add rdi, rax\n",
            "cmp r10, [rsp]\n", "ja 91f\n",
            "cmp eax, 64\n", "ja 3", $k, "8f\n",
            "3", $k, "9:\n",
            // The match length: its baseline and its extra bits.
            "movzx esi, dh\n",
            "bzhi r11, rbx, rsi\n", "shrx rbx, rbx, rsi\n",
            "shrx rsi, rdx, r15\n",
            "shr edx, 16\n",
            "add rdx, r11\n",
            "lea r11, [r15 + rsi*8]\n",
            // The offset and the match.
            "shrx rsi, rcx, r15\n", "lea rsi, [r15 + rsi*8]\n",
            offset!(3, $k),
            copy16!("rax + 3", "rdi"),
            "cmp edx, 16\n", "ja 3", $k, "6f\n",
            "3", $k, "3:\n",
            "add rdi, rdx\n",
        )
    };
}

/// The rest of a literal run of more than 64. `rax` is its length, `r10` and
/// `rdi` are past it, and `esi` is the count of its extra bits.
macro_rules! long_run {
    ($k:tt) => {
        concat!(
            "3", $k, "8:\n",
            // With 8 extra bits or more the baseline is one shifted by them, and
            // 255 was taken for it. Add the rest, and check the literals again.
            "cmp esi, 8\n", "jb 81f\n",
            "xor r11d, r11d\n", "bts r11, rsi\n", "sub r11, 255\n",
            "add rax, r11\n",
            "add r10, r11\n", "add rdi, r11\n",
            "cmp r10, [rsp]\n", "ja 91f\n",
            // Copy 32 bytes at a time, from the 64 that are copied on. rsi is the
            // place less the end of the run, and is negative while bytes are left.
            "81:\n",
            "mov rsi, rax\n", "neg rsi\n", "add rsi, 64\n",
            "82:\n",
            "vmovdqu ymm0, [r10 + rsi]\n", "vmovdqu [rdi + rsi], ymm0\n",
            "add rsi, 32\n", "js 82b\n",
            "jmp 3", $k, "9b\n",
        )
    };
}

/// What `full` leaves out of line. No copy is deferred when a full step runs.
macro_rules! full_rest {
    ($k:tt) => {
        concat!(longer!(3, $k, ""), repeat!(3, $k, "", ""), long_run!($k))
    };
}

/// Go to 71 if a cold row's literals may end too late for a full step. The
/// literal length's row is in `rax`, without its mark. With `x` extra bits, a run
/// of 256 or more is shorter than `2 << x`.
macro_rules! check_run {
    () => {
        concat!(
            "movzx ecx, ah\n",
            "mov ebx, 2\n", "shlx rbx, rbx, rcx\n",
            "add rbx, rdi\n",
            "cmp rbx, [rsp + 56]\n", "ja 71f\n",
        )
    };
}

/// Start the full step for a cold row, or go to 71 if the word has fewer bits
/// than the two lengths take. `bl` is what they take, and the offset's bits are
/// off `r12` already. `ecx` was a temporary, so the offset's row is loaded again.
macro_rules! start_full {
    ($k:tt, $direction:literal) => {
        concat!(
            "cmp r12b, bl\n", "jb 71f\n",
            "sub r12b, bl\n",
            "mov rcx, ", of!(0), "\n",
            "jmp 3", $k, "1", $direction, "\n",
        )
    };
}

/// 71: leave the loop before sequence `$k`, which is one for the caller. The
/// offset's bits are off `r12`, and go back.
macro_rules! stop_before {
    ($k:tt) => {
        concat!(
            "71:\n",
            "add r12b, byte ptr ", of!(4), "\n",
            "mov eax, 3 + 256*", $k, "\n",
            "jmp 95f\n",
        )
    };
}

/// Sequence `$k` of a round of the general loop.
///
/// `r12` is at least 56. The offset takes at most 39 bits. The lengths take at
/// most 32, or at least 64 with a cold row. So the first subtraction does not
/// borrow, and the second does if the bits run out, and always with a cold row.
macro_rules! general {
    ($k:tt) => {
        concat!(
            "3", $k, "0:\n",
            "movzx ebx, byte ptr ", ml!(4), "\n",
            "add bl, byte ptr ", ll!(4), "\n",
            "sub r12b, byte ptr ", of!(4), "\n",
            load_rows!(),
            "sub r12b, bl\n",
            "jb 3", $k, "7f\n",
            full!($k),
        )
    };
}

/// What `general` leaves out of line. At 7, a sequence still takes the full step
/// if its literal length's row is cold and its match length's is not.
macro_rules! general_rest {
    ($k:tt) => {
        concat!(
            full_rest!($k),
            "3", $k, "7:\n",
            "add r12b, bl\n",
            "test dl, 64\n", "jnz 71f\n",
            "btr rax, 6\n", "jnc 71f\n",
            check_run!(),
            // The bits that the lengths take: the match length's from its row, and
            // the literal length's state bits and extra bits.
            "movzx ebx, byte ptr ", ml!(4), "\n",
            "add bl, al\n", "add bl, ah\n",
            start_full!($k, "b"),
            stop_before!($k),
        )
    };
}

/// Do the deferred copies, before a copy that is not deferred or an exit. The
/// plain loop, `near`, has none.
///
/// `before $k` is for the start of sequence `$k`. `with $k` is for after it has put
/// its own copies in its slot. `literals $k` is for a match that is not deferred:
/// it puts nothing to copy for the match in the slot, and then does the rest.
macro_rules! do_deferred {
    (near, $when:tt $k:tt) => { "" };
    (far, before $k:tt) => { concat!("call 4", $k, "f\n") };
    (far, with $k:tt) => { concat!("call 4", after!($k), "f\n") };
    (far, literals $k:tt) => {
        concat!(
            "lea rcx, [rsp + 208]\n",
            "mov ", deferred!($k, match to), ", rcx\n",
            "mov ", deferred!($k, match from), ", rcx\n",
            do_deferred!(far, with $k),
        )
    };
}

/// Copy 16 literals in a quick step, or defer it. The far loop first does the two
/// copies in the slot of this sequence, which are from the last round and are the
/// oldest deferred ones, and then puts this copy in the slot.
macro_rules! quick_literals {
    (near, $k:tt) => {
        copy16!("r10", "rdi")
    };
    (far, $k:tt) => {
        concat!(
            "mov rsi, ", deferred!($k, literals from), "\n", "vmovdqu xmm0, [rsi]\n",
            "mov rsi, ", deferred!($k, literals to), "\n", "vmovdqu [rsi], xmm0\n",
            "mov rsi, ", deferred!($k, match from), "\n", "vmovdqu xmm0, [rsi + 3]\n",
            "mov rsi, ", deferred!($k, match to), "\n", "vmovdqu [rsi], xmm0\n",
            "mov ", deferred!($k, literals to), ", rdi\n",
            "mov ", deferred!($k, literals from), ", r10\n",
        )
    };
}

/// Copy the first 16 bytes of the match in a quick step, or prefetch them and
/// defer it.
macro_rules! quick_match {
    (near, $k:tt) => { copy16!("rax + 3", "rdi") };
    (far, $k:tt) => {
        concat!(
            "prefetcht0 [rax + 3]\n",
            "mov ", deferred!($k, match to), ", rdi\n",
            "mov ", deferred!($k, match from), ", rax\n",
        )
    };
}

/// Go to 7 if the word had fewer bits than were taken off `r12b`: at most 39 for
/// the offset, and then for the lengths at most 18, or 64 to 146 with a cold row.
///
/// The first step of a pair had at least 56 bits, so only the second subtraction
/// can borrow, and it always does with a cold row. The second step of a pair had
/// at least 0. So from -185 to 63 are left, and as a byte that is above 63
/// exactly if it is negative.
macro_rules! check_bits {
    (first, $k:tt) => { concat!("jb 2", $k, "7f\n") };
    (second, $k:tt) => { concat!("cmp r12b, 63\n", "ja 2", $k, "7f\n") };
}

/// The second quick step of a pair refills the bits.
macro_rules! refill_pair {
    (first) => { "" };
    (second) => { refill!("rsi") };
}

/// Sequence `$k` of a round of the plain loops, the `$turn` of its pair, in a
/// quick step. `$mode` is `near`, or `far` with deferred copies.
macro_rules! quick {
    ($mode:tt, $turn:tt, $k:tt) => {
        concat!(
            "2", $k, "0:\n",
            // A row of a length without extra bits takes its state bits, so the
            // low bytes of the two rows add up to what the lengths take.
            "sub r12b, byte ptr ", of!(4), "\n",
            load_rows!(),
            "lea ebx, [rax + rdx]\n",
            "sub r12b, bl\n",
            check_bits!($turn, $k),
            read_states!(),
            refill_pair!($turn),
            quick_literals!($mode, $k),
            // The rows that the next states count from.
            "shrx r11, rdx, r15\n", "lea r11, [r15 + r11*8]\n",
            "shrx r8, rax, r15\n", "lea r8, [r15 + r8*8]\n",
            "shrx rsi, rcx, r15\n", "lea rsi, [r15 + rsi*8]\n",
            // The literal length, the offset and the match.
            "shr eax, 16\n",
            "add r10, rax\n", "add rdi, rax\n",
            offset!(2, $k),
            quick_match!($mode, $k),
            "shr edx, 16\n",
            "cmp edx, 16\n", "ja 2", $k, "6f\n",
            "2", $k, "3:\n",
            "add rdi, rdx\n",
        )
    };
}

/// Put the lengths' bits back in `r12`, and if there was no refill since the last
/// step, make one and start the step again. Only a second step can have had none.
/// It starts again once, since `r12` is then at least 56.
macro_rules! retry {
    (first, $k:tt) => { "add r12b, bl\n" };
    (second, $k:tt) => {
        concat!(
            "add r12b, bl\n",
            "add r12b, byte ptr ", of!(4), "\n",
            "cmp r12b, 56\n", "jae 72f\n",
            refill!("rbx"),
            "jmp 2", $k, "0b\n",
            "72:\n",
            "sub r12b, byte ptr ", of!(4), "\n",
        )
    };
}

/// What `quick` leaves out of line. At 7, a sequence with a cold row takes the
/// full step, and goes on to the next sequence.
macro_rules! quick_rest {
    ($mode:tt, $turn:tt, $k:tt) => {
        concat!(
            longer!(2, $k, do_deferred!($mode, with $k)),
            repeat!(2, $k, do_deferred!($mode, literals $k), "shr edx, 16\n"),
            "2", $k, "7:\n",
            retry!($turn, $k),
            do_deferred!($mode, before $k),
            // Stop if neither row is cold and the bits ran out, or if the match has
            // 259 bytes or more.
            "mov ebx, eax\n", "or ebx, edx\n",
            "test bl, 64\n", "jz 71f\n",
            "cmp byte ptr ", ml!(5), ", 0\n", "jne 71f\n",
            // The quick steps before this one did not check the literals, and the full
            // step loads 64 of them.
            "cmp r10, [rsp]\n", "ja 91f\n",
            // Take the marks off.
            "btr rax, 6\n", "btr rdx, 6\n",
            check_run!(),
            // The bits that the lengths take: their state bits and their extra bits.
            "lea ebx, [rax + rdx]\n",
            "add bl, ah\n", "add bl, dh\n",
            start_full!($k, "f"),
            stop_before!($k),
            full!($k),
            "jmp 2", after!($k), "0b\n",
            full_rest!($k),
        )
    };
}

/// The end of a round of the plain loops. Check the literals, which quick steps do
/// not. Start another round if one is left and has the stream and the output.
macro_rules! quick_end {
    ($mode:tt) => {
        concat!(
            "240:\n",
            "dec dword ptr [rsp + 48]\n",
            "cmp r10, [rsp]\n", "ja 91f\n",
            "cmp r14, [rsp + 64]\n", "jb 73f\n",
            "cmp rdi, [rsp + 72]\n", "ja 73f\n",
            "cmp dword ptr [rsp + 48], 0\n", "jne 200b\n",
            "73:\n",
            do_deferred!($mode, before 0),
            "jmp 90f\n",
        )
    };
}

/// The end of a round of the general loop, whose steps check the literals.
macro_rules! general_end {
    () => {
        concat!(
            "dec dword ptr [rsp + 48]\n",
            "cmp r14, [rsp + 64]\n", "jb 90f\n",
            "cmp rdi, [rsp + 72]\n", "ja 90f\n",
            "cmp dword ptr [rsp + 48], 0\n", "jne 300b\n",
            "jmp 90f\n",
        )
    };
}

/// The calls of the far loop. They write no register but `xmm0`.
///
/// 40 to 43 do all the deferred copies, those of sequence 0 to 3 first, and leave
/// nothing to copy in the slots. The oldest copies come first, since a later match
/// may read what they write, and a later copy writes over what they write past
/// their end. 44 is 40, for after sequence 3.
///
/// 48 leaves nothing to copy in the slots. All four addresses in a slot are then
/// that of the scratch, whose 32 bytes hold what the copies load and store: 16
/// bytes from its start, or from 3 bytes in.
macro_rules! deferred_calls {
    () => {
        concat!(
            // rax is the first slot, times 32.
            "40:\n", "44:\n", "push rax\n", "mov eax, 0\n", "jmp 45f\n",
            "41:\n", "push rax\n", "mov eax, 32\n", "jmp 45f\n",
            "42:\n", "push rax\n", "mov eax, 64\n", "jmp 45f\n",
            "43:\n", "push rax\n", "mov eax, 96\n", "jmp 45f\n",
            // The return address and three registers are on the stack, so what
            // the loop has at rsp + n is at rsp + 32 + n.
            "45:\n",
            "push rcx\n", "push rdx\n",
            "mov edx, 4\n",
            "46:\n",
            "mov rcx, [rsp + rax + 32 + 80 + 8]\n", "vmovdqu xmm0, [rcx]\n",
            "mov rcx, [rsp + rax + 32 + 80]\n", "vmovdqu [rcx], xmm0\n",
            "mov rcx, [rsp + rax + 32 + 80 + 24]\n", "vmovdqu xmm0, [rcx + 3]\n",
            "mov rcx, [rsp + rax + 32 + 80 + 16]\n", "vmovdqu [rcx], xmm0\n",
            "lea rcx, [rsp + 32 + 208]\n",
            "mov [rsp + rax + 32 + 80], rcx\n", "mov [rsp + rax + 32 + 80 + 8], rcx\n",
            "mov [rsp + rax + 32 + 80 + 16], rcx\n", "mov [rsp + rax + 32 + 80 + 24], rcx\n",
            "add eax, 32\n", "and eax, 127\n",
            "dec edx\n", "jnz 46b\n",
            "pop rdx\n", "pop rcx\n", "pop rax\n", "ret\n",
            // The return address and one register are on the stack.
            "48:\n",
            "push rax\n",
            "lea rax, [rsp + 16 + 208]\n",
            empty_slot!(0), empty_slot!(1), empty_slot!(2), empty_slot!(3),
            "pop rax\n", "ret\n",
        )
    };
}

/// Fill the slot of sequence `$k` with `rax`, under 16 more bytes of stack.
macro_rules! empty_slot {
    ($k:tt) => {
        concat!(
            "mov [rsp + 16 + 80 + 32*", $k, "], rax\n", "mov [rsp + 16 + 80 + 32*", $k, " + 8], rax\n",
            "mov [rsp + 16 + 80 + 32*", $k, " + 16], rax\n", "mov [rsp + 16 + 80 + 32*", $k, " + 24], rax\n",
        )
    };
}

/// The assembly of a loop, with its operands: the address of the [`Ctx`], that of
/// the tables plus 48, and the status. `rbx` and `rbp` cannot be operands, so
/// `enter` saves them and `restore` restores them.
macro_rules! assembly {
    ($c:ident, $t:ident, $status:ident, $($template:expr),+ $(,)?) => {
        core::arch::asm!(
            $($template,)+
            inout("rdi") &raw mut $c => _, in("r15") $t.as_ptr().byte_add(48), out("rax") $status,
            out("r12") _, out("r13") _, out("r14") _,
            // `vzeroupper` reaches every vector register.
            clobber_abi("sysv64"),
        )
    };
}

/// The rounds of four sequences before the last sequence, or 0 where a round
/// has not the stream or the output to run in.
///
/// It is also 0 for a word with no bit read, since the loops count at most 63
/// unread bits, and for an output in the first 4 GiB of the address space, where
/// a place in it less an offset could wrap.
#[inline(always)]
pub(crate) fn fours(br: &Backward<'_>, l: &Loop, out: *const u8, len: usize, plain: bool) -> usize {
    let room = END + if plain { QUICK_ROUND } else { ROUND };
    if br.consumed == 0 || br.pos < BACK || len < room || l.at > len - room || out as usize <= u32::MAX as usize + 3 {
        return 0;
    }
    (l.left - 1) / 4
}

/// Decode and execute sequences in rounds of four, at most as many as [`fours`]
/// gives. Returns whether to go on; otherwise the next sequence is one for the
/// caller to decode by itself.
///
/// `plain` says that both tables of lengths are plain. With `far`, the plain loop
/// asks for each match's source as it decodes the sequence and copies it four
/// sequences later.
///
/// # Safety
///
/// The CPU must support BMI1, BMI2 and AVX2, and all of these must hold:
///
/// - [`fours`] of the same arguments is not 0.
/// - `br` is reloaded: `br.consumed` is at most 8, and the 8 bytes at `br.pos` are
///   in the stream.
/// - `t` starts on a 64-byte boundary and holds three tables that
///   [`crate::tables`] built, both of lengths plain if `plain`. `l.i` are rows of
///   the literal length's, the offset's and the match length's.
/// - `l.lit_pos` is at most `lit_len`, and `lits` has at least
///   [`crate::copy::LITERAL_ROOM`] bytes past its first `lit_len`.
/// - `T` is one byte, and `out[..l.at]` is written.
/// - Each of `l.rep` is at least 1, and with 3 more fits 32 bits.
///
/// It writes only to `out[l.at..]`, `l` and `br`. After `Ok` all but the first of
/// these hold again, for the new `l` and `br`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn run<T: Copy>(
    t: &Tables,
    br: &mut Backward<'_>,
    l: &mut Loop,
    lits: &[u8],
    lit_len: usize,
    out: &mut [T],
    plain: bool,
    far: bool,
) -> Result<bool, Error>
where
    [T]: Output,
{
    let src = br.src().as_ptr();
    let n = fours(br, l, out.as_ptr().cast(), out.len(), plain);
    debug_assert!(n != 0 && br.consumed <= 8 && t.as_ptr().addr() & 63 == 0 && size_of::<T>() == 1);
    let o = out.as_mut_ptr().cast::<u8>();
    // SAFETY: `fours` is not 0, so `br.pos` is at least `BACK`, and `out` holds `END`
    // and a round. `br.pos` is in the stream, `l.lit_pos` and `lit_len` in `lits`,
    // and `l.at` in `out`. Where `limit` saturates it is the start of `out`, and no
    // cold row takes the full step.
    let mut c = unsafe {
        Ctx {
            i: l.i.map(|i| i as u64),
            stream: src.add(br.pos),
            unread: 64 - u64::from(br.consumed),
            lits: lits.as_ptr().add(l.lit_pos),
            at: o.add(l.at),
            rep: [0, l.rep[2] as u32 + 3, l.rep[1] as u32 + 3, l.rep[0] as u32 + 3],
            lits_end: lits.as_ptr().add(lit_len),
            start: o,
            repeat: REPEAT.0.as_ptr(),
            fours: n as u64,
            limit: o.add((out.len() - END).saturating_sub(ROUND)),
            stream_least: src.add(BACK),
            room: o.add(out.len() - END - if plain { QUICK_ROUND } else { ROUND }),
        }
    };
    let status: u64;
    // SAFETY: the CPU has the instructions, and the arguments are as the caller
    // says. `fours` checked for the first round what the end of each round checks
    // for the next: the word is at least `BACK` bytes into the stream, the output
    // has `END` and a round left, and there are four sequences before the last. So
    // the bounds in this module's documentation hold for every load and store:
    // 8 bytes in the stream, up to 64 bytes past the last literal, inside `out` for
    // matches and all stores, and rows of `t`. The other loads and stores are of
    // `c`, `REPEAT` and the frame. `rbx`, `rbp` and `rsp` are restored and `r15` is
    // not written. The other registers are operands or clobbers.
    unsafe {
        if plain && far {
            assembly!(
                c,
                t,
                status,
                enter!(240),
                "call 48f",
                ".p2align 6",
                quick!(far, first, 0),
                quick!(far, second, 1),
                quick!(far, first, 2),
                quick!(far, second, 3),
                quick_end!(far),
                quick_rest!(far, first, 0),
                quick_rest!(far, second, 1),
                quick_rest!(far, first, 2),
                quick_rest!(far, second, 3),
                leave!(240),
                "jmp 49f",
                deferred_calls!(),
                "49:",
                restore!(240),
            );
        } else if plain {
            assembly!(
                c,
                t,
                status,
                enter!(80),
                ".p2align 6",
                quick!(near, first, 0),
                quick!(near, second, 1),
                quick!(near, first, 2),
                quick!(near, second, 3),
                quick_end!(near),
                quick_rest!(near, first, 0),
                quick_rest!(near, second, 1),
                quick_rest!(near, first, 2),
                quick_rest!(near, second, 3),
                leave!(80),
                restore!(80),
            );
        } else {
            assembly!(
                c,
                t,
                status,
                enter!(80),
                ".p2align 6",
                general!(0),
                general!(1),
                general!(2),
                general!(3),
                general_end!(),
                general_rest!(0),
                general_rest!(1),
                general_rest!(2),
                general_rest!(3),
                leave!(80),
                restore!(80),
            );
        }
    }
    // The plain loops check the literals at the end of a round, which a sequence
    // for the caller comes before.
    if status & 3 == 1 || c.lits > c.lits_end {
        return Err(Error::Corrupt("sequence takes more literals than the block holds"));
    }
    if status & 3 == 2 {
        return Err(Error::Corrupt("match offset before the start of the frame"));
    }
    // The sequences done in a round that did not end.
    let k = (status >> 8) as usize;
    l.i = c.i.map(|i| i as usize);
    l.left -= 4 * (n - c.fours as usize) + k;
    l.rep = [3, 2, 1].map(|j| c.rep[(k + j) % 4] as usize - 3);
    l.lit_pos = c.lits as usize - lits.as_ptr() as usize;
    l.at = c.at as usize - o as usize;
    let pos = c.stream as usize - src as usize;
    br.restore(pos, crate::bits::le64(br.src(), pos), 64 - c.unread as u32);
    Ok(status == 0)
}
