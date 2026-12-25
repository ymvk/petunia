// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The leg of five lanes in x86-64 assembly.
//!
//! It is [`super::lanes::leg_plain`] with every lane's state in registers: its
//! bits, its last entry, and one register for them all to work in. That leaves
//! none for the lanes' places in the input, which stay in memory and are
//! needed only when a lane reloads, once in four tokens.

use std::mem::offset_of;

use super::lanes::{LANES, Memory, ROOM};
use super::tables::{PAD, START};

/// What the assembly keeps in memory.
#[repr(C)]
pub(super) struct Registers {
    /// Each lane's next bit, as an address in bits.
    place: [u64; 8],
    /// The one above a lane's bits.
    mark: u64,
    /// The tokens a lane decodes.
    count: u64,
    /// Each lane's last entry.
    entry: [u32; 8],
}

// The registers:
//
//   rsi                       the tables, from `PAD` on. The other buffers are at fixed distances from it
//   r13                       the tokens done
//   r8, r9, r10, r11, r12     each lane's bits, with a one above them
//   eax, ecx, edx, edi, r15d  each lane's last entry
//   r14                       scratch

/// Call macro `$one` for each lane, with its number, its bits in 64 and 32
/// bits, and its entry in 64, 32 and 16.
macro_rules! five {
    ($one:ident $(, $more:tt)*) => {
        concat!(
            $one!(0, "r8", "r8d", "rax", "eax", "ax" $(, $more)*),
            $one!(1, "r9", "r9d", "rcx", "ecx", "cx" $(, $more)*),
            $one!(2, "r10", "r10d", "rdx", "edx", "dx" $(, $more)*),
            $one!(3, "r11", "r11d", "rdi", "edi", "di" $(, $more)*),
            $one!(4, "r12", "r12d", "r15", "r15d", "r15w" $(, $more)*),
        )
    };
}

/// Load a lane's bits from the place in `$b`.
macro_rules! load {
    ($b:tt, $b32:tt) => {
        concat!(
            "mov r14, ", $b, "\n",
            "shr r14, 3\n",
            "mov r14, [r14]\n",
            "and ", $b32, ", 7\n",
            "or r14, [rsi + {mark}]\n",
            "shrx ", $b, ", r14, ", $b, "\n",
        )
    };
}

/// Load a lane's bits and its last entry from the place and the entry in
/// memory.
macro_rules! enter {
    ($l:tt, $b:tt, $b32:tt, $e:tt, $e32:tt, $e16:tt) => {
        concat!(
            "mov ", $b, ", [rsi + {place} + 8*", $l, "]\n",
            load!($b, $b32),
            "mov ", $e32, ", [rsi + {entry} + 4*", $l, "]\n",
        )
    };
}

/// Decode a lane's token `$h` of the four from r13 on. The top half of the last
/// entry is the table's place, whose low byte is the count of index bits.
/// Shifts use the low 6 bits of an entry, which are the bits the token takes.
macro_rules! token {
    ($l:tt, $b:tt, $b32:tt, $e:tt, $e32:tt, $e16:tt, $h:tt) => {
        concat!(
            "shr ", $e32, ", 16\n",
            "bzhi r14, ", $b, ", ", $e, "\n",
            "add ", $e, ", rsi\n",
            "mov ", $e32, ", [", $e, " + r14*4]\n",
            "mov [rsi + r13*2 + {toks} + {toks_of_a_lane}*", $l, " + 2*", $h, "], ", $e16, "\n",
            "mov [rsi + r13*4 + {raws} + {raws_of_a_lane}*", $l, " + 4*", $h, "], ", $b32, "\n",
            "shrx ", $b, ", ", $b, ", ", $e, "\n",
        )
    };
}

/// Move a lane's place on by the bits that are gone, of which r14 has the
/// count, from the start of the byte it was in, and load its bits from there.
macro_rules! reload {
    ($l:tt, $b:tt, $b32:tt) => {
        concat!(
            "mov ", $b, ", [rsi + {place} + 8*", $l, "]\n",
            "and ", $b, ", -8\n",
            "add ", $b, ", r14\n",
            "mov [rsi + {place} + 8*", $l, "], ", $b, "\n",
            load!($b, $b32),
        )
    };
}

/// After four tokens. Without a bit left, `lzcnt` sets the carry flag.
macro_rules! after_four {
    ($l:tt, $b:tt, $b32:tt, $e:tt, $e32:tt, $e16:tt) => {
        concat!(
            "lzcnt r14, ", $b, "\n",
            "jc 5", $l, "f\n",
            reload!($l, $b, $b32),
            "6", $l, ":\n",
            "mov [rsi + {entry} + 4*", $l, "], ", $e32, "\n",
        )
    };
}

/// Four tokens that took more bits than a load has: decode them again, two to
/// a load. Two take at most 15 + 5 and 15 + 13 bits, and a load has 56.
macro_rules! again {
    ($l:tt, $b:tt, $b32:tt, $e:tt, $e32:tt, $e16:tt) => {
        concat!(
            "5", $l, ":\n",
            enter!($l, $b, $b32, $e, $e32, $e16),
            token!($l, $b, $b32, $e, $e32, $e16, 0),
            token!($l, $b, $b32, $e, $e32, $e16, 1),
            "lzcnt r14, ", $b, "\n",
            reload!($l, $b, $b32),
            token!($l, $b, $b32, $e, $e32, $e16, 2),
            token!($l, $b, $b32, $e, $e32, $e16, 3),
            "lzcnt r14, ", $b, "\n",
            reload!($l, $b, $b32),
            "jmp 6", $l, "b\n",
        )
    };
}

/// Decode `n` tokens, at least 4, from each of the bits `start` of `src`, as
/// [`super::lanes::leg_plain`] does.
///
/// # Safety
///
/// As [`super::lanes::leg_plain`], and the CPU must support BMI1, BMI2 and
/// LZCNT.
#[target_feature(enable = "bmi1,bmi2,lzcnt")]
#[inline(never)]
pub(super) unsafe fn leg(
    m: &mut Memory,
    src: &[u8],
    start: &[usize; LANES],
    n: usize,
) -> ([usize; LANES], [usize; LANES]) {
    let base = 8 * src.as_ptr().expose_provenance();
    for (place, at) in m.x86.place.iter_mut().zip(start) {
        *place = (base + at) as u64;
    }
    m.x86.entry = [(START as u32) << 16; 8];
    m.x86.mark = 1 << 63;
    m.x86.count = n as u64;
    // SAFETY: a state names a table that lies inside `m.tab` from `PAD` on,
    // with an entry for every value of as many bits as its low byte says. A
    // lane writes its tokens under `n`, which is less than `ROOM`, and the
    // caller has the input. The operands name every register that changes, and
    // the stack is not used.
    unsafe {
        std::arch::asm!(
            "xor r13d, r13d\n",
            five!(enter),
            ".p2align 6\n",
            "2:\n",
            five!(token, 0),
            five!(token, 1),
            five!(token, 2),
            five!(token, 3),
            five!(after_four),
            "add r13, 4\n",
            "cmp r13, [rsi + {count}]\n",
            "jb 2b\n",
            "jmp 3f\n",
            five!(again),
            "3:\n",
            in("rsi") (&raw mut *m).cast::<u8>().add(PAD),
            toks = const offset_of!(Memory, toks) - PAD,
            toks_of_a_lane = const 2 * ROOM,
            raws = const offset_of!(Memory, raws) - PAD,
            raws_of_a_lane = const 4 * ROOM,
            place = const offset_of!(Memory, x86) + offset_of!(Registers, place) - PAD,
            entry = const offset_of!(Memory, x86) + offset_of!(Registers, entry) - PAD,
            mark = const offset_of!(Memory, x86) + offset_of!(Registers, mark) - PAD,
            count = const offset_of!(Memory, x86) + offset_of!(Registers, count) - PAD,
            out("rax") _, out("rcx") _, out("rdx") _, out("rdi") _, out("r8") _, out("r9") _, out("r10") _,
            out("r11") _, out("r12") _, out("r13") _, out("r14") _, out("r15") _,
            options(nostack),
        );
    }
    let ends = std::array::from_fn(|l| m.x86.place[l] as usize - base);
    (ends, std::array::from_fn(|l| (m.x86.entry[l] >> 16) as usize))
}
