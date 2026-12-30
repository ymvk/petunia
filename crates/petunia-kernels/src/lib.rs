// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Platform kernels for petunia, each behind a safe function.
//!
//! Every function here gives the same result on every target. Where the CPU
//! or the operating system offers something faster, a kernel uses it. That is
//! NEON on aarch64, SSE2 on x86_64, AVX2 or SSSE3 there when the CPU reports
//! it at run time, and positioned reads into uninitialised memory on 64-bit Unix. Anywhere else
//! the function falls back to plain Rust, and the tests check each kernel
//! against that fallback. The LZ4, BloscLZ and Snappy block decoders in
//! [`lz4`], [`blosclz`] and [`snappy`] and the DEFLATE block decoder in
//! [`inflate`] run through raw pointers on every target, checking each
//! sequence or each round of symbols once rather than each access, and are
//! tested against plain decoders. [`pool`] keeps threads from
//! one call to the next for work split across a call's threads, and [`wait`]
//! has the locks whose waits a forked process survives. This crate is the one place
//! outside the JPEG and zstd decoders where petunia uses `unsafe`; the crates
//! that call it stay free of it.
//!
//! Building with `--cfg petunia_force_scalar` keeps every vector kernel off.

#![deny(unsafe_op_in_unsafe_fn)]

pub mod adler32;
pub mod blosclz;
pub mod crc;
pub mod filter;
pub mod htj2k;
pub mod inflate;
pub mod io;
pub mod lz4;
mod lzcopy;
pub mod mem;
pub mod planar;
pub mod pool;
pub mod shuffle;
pub mod snappy;
pub mod swap;
pub mod vp8;
pub mod vp8l;
pub mod wait;
pub mod ycc;
