// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The iSyntax codeblock codec ("Hulsken", versions 1 and 2).
//!
//! # Provenance
//!
//! The algorithm is published by its own author, Bas Hulsken, in "Fast
//! Compression Method for Medical Images on the Web", arXiv:2005.08713, which
//! states that this is the method iSyntax uses. Figure 1 is the pipeline,
//! Figure 2 the serialisation, Figure 3 the codeblock header, and Equations 1
//! to 3 the ordering. That paper is the specification this module implements.
//!
//! Three things the paper does not pin down were established against real
//! files, and each is a trap.
//!
//! 1. The bitstream is least-significant-bit first. The paper says only that
//!    the zero-run counters are in big-endian bit order, which is the clue
//!    rather than a statement that everything else runs the other way.
//! 2. The coded message is one continuous stream of `planes * w * h / 8` symbol
//!    bytes. The seektable is a seek aid for progressive decoding and plays no
//!    part in a full decode, and reading it as a partition of the message is
//!    the most expensive wrong turn available here.
//! 3. A zero-run symbol immediately following a zero run extends that run's
//!    counter by another `counter_depth` bits rather than starting a new run.
//!
//! This module is written from the paper and from real files, and is not a
//! derivative of any other implementation.
//!
//! # The pipeline
//!
//! Compression runs as the paper's Figure 1 has it, and decoding runs it
//! backwards.
//!
//! ```text
//! image -> YCoCg -> 5/3 wavelet -> serialise channels & bitplanes
//!       -> 4x2 constant-area coding -> zero-run coding -> Huffman
//! ```
//!
//! Wavelet data is partitioned into 128 x 128 blocks. Coefficients are
//! signed-magnitude in a 16-bit container; the first serialised bitplane is the
//! sign, then the magnitude bits from most to least significant.
//!
//! # What a block holds
//!
//! Either one plane of `LL` coefficients or three of multiplexed `HL`, `LH` and
//! `HH`. Those are the only two shapes the paper allows, and what the
//! container's block templates declare.

use std::cell::RefCell;

use petunia_core::{Error, Result};

/// Wavelet blocks are 128 x 128 coefficients (paper, section 4).
pub const BLOCK_DIM: usize = 128;

/// Coefficients live in a 16-bit signed-magnitude container regardless of how
/// many bits the scanner stored, so a bitmask is always 16 bits wide.
///
/// `DICOM_BITS_STORED` describes the *pixels*, not this.
pub const COEFF_BITS: u32 = 16;

/// The compressor a file declares.
///
/// `UFS_IMAGE_BLOCK_COMPRESSION_METHOD` 16 is v1 and 19 is v2; the two headers
/// and bitplane orders are incompatible.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Compressor {
    V1,
    V2,
}

impl Compressor {
    pub fn from_method(method: u32) -> Option<Compressor> {
        match method {
            16 => Some(Compressor::V1),
            19 => Some(Compressor::V2),
            _ => None,
        }
    }
}

/// A least-significant-bit-first bit reader.
///
/// The whole codeblock is one little-endian bit stream. The first bit of the
/// block is bit 0 of byte 0, and a multi-bit field is assembled with the first
/// bit read as its least significant. Reading it the other way round produces
/// bitmasks that look plausible, since the byte pattern `01 fa` reads as a tidy
/// `0x01fa`, and a Huffman tree that never decodes.
pub struct BitReader<'a> {
    bytes: &'a [u8],
    pos: usize,
    buf: u64,
    avail: u32,
}

impl<'a> BitReader<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        Self::at(bytes, 0)
    }

    /// Start reading at a given bit position.
    pub fn at(bytes: &'a [u8], pos: usize) -> Self {
        let mut r = BitReader { bytes, pos, buf: 0, avail: 0 };
        r.refill();
        r
    }

    /// Bits consumed so far.
    #[inline]
    pub fn position(&self) -> usize {
        self.pos
    }

    /// Total bits in the block.
    #[inline]
    pub fn len(&self) -> usize {
        self.bytes.len() * 8
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    #[inline]
    pub fn exhausted(&self) -> bool {
        self.pos >= self.len()
    }

    /// Refill the 64-bit register buffer from `self.pos` onward, leaving at
    /// least 57 valid bits (zeros past the end of the slice).
    #[inline]
    fn refill(&mut self) {
        let at = self.pos >> 3;
        let word = match self.bytes.get(at..at + 8) {
            Some(b) => u64::from_le_bytes(b.try_into().expect("eight bytes")),
            None => self.tail(at),
        };
        let shift = (self.pos & 7) as u32;
        self.buf = word >> shift;
        self.avail = 64 - shift;
    }

    /// Ensure at least `n` bits (`n <= 57`) are ready in `self.buf`.
    #[inline(always)]
    fn ensure(&mut self, n: u32) {
        if self.avail < n {
            self.refill();
        }
    }

    /// The eight bytes from `at`, those past the end zero.
    #[cold]
    fn tail(&self, at: usize) -> u64 {
        let mut word = [0u8; 8];
        if let Some(rest) = self.bytes.get(at..) {
            word[..rest.len()].copy_from_slice(rest);
        }
        u64::from_le_bytes(word)
    }

    /// One bit. Past the end reads as zero.
    #[inline(always)]
    pub fn bit(&mut self) -> u32 {
        self.ensure(1);
        let v = (self.buf & 1) as u32;
        self.buf >>= 1;
        self.avail -= 1;
        self.pos += 1;
        v
    }

    /// `n` bits, first read is least significant.
    ///
    /// `n` is at most 32; of more, the first 32 are returned and all are
    /// passed.
    #[inline(always)]
    pub fn bits(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        let k = n.min(32);
        self.ensure(k);
        let v = (self.buf & (u64::MAX >> (64 - k))) as u32;
        self.buf >>= k;
        self.avail -= k;
        self.pos += k as usize;
        if n > 32 {
            self.skip((n - 32) as usize);
        }
        v
    }

    /// `n` bits, at most 32, without consuming them.
    #[inline(always)]
    fn peek(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        let k = n.min(32);
        self.ensure(k);
        (self.buf & (u64::MAX >> (64 - k))) as u32
    }

    #[inline(always)]
    fn skip(&mut self, n: usize) {
        self.pos += n;
        if n < self.avail as usize {
            self.buf >>= n;
            self.avail -= n as u32;
        } else {
            self.buf = 0;
            self.avail = 0;
        }
    }
}

/// A Huffman decoding tree.
///
/// Stored in the bitstream as a recursive pre-order walk, per the paper's
/// Figure 3. A `0` is an internal node whose two children follow, and a `1` is
/// a leaf followed by its 8-bit symbol. Left is the `0` branch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HuffmanTree {
    nodes: Vec<Node>,
    /// `(code, length)` per symbol, needed to recognise a zero-run symbol by
    /// lookahead without disturbing the reader.
    codes: [(u32, u8); 256],
    /// The symbol and length of the code that starts each run of
    /// [`LUT_BITS`] bits, as `length << 8 | symbol`, or 0 where the code is
    /// longer than that and the tree is walked.
    lut: Vec<u16>,
}

/// The bits [`HuffmanTree::decode`] looks up at once. A block's symbols are
/// a few dozen byte values at most, whose codes are nearly all this short.
const LUT_BITS: u32 = 10;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Node {
    Internal { left: u32, right: u32 },
    Leaf(u8),
}

impl HuffmanTree {
    /// Read a tree from the bitstream at the reader's current position.
    pub fn parse(r: &mut BitReader<'_>) -> Result<HuffmanTree> {
        let mut nodes = Vec::new();
        let mut codes = [(0u32, 0u8); 256];
        Self::node(r, &mut nodes, &mut codes, 0, 0, 0)?;
        // Every run of bits that starts with a short code names that code. A
        // code of no bits, the one-leaf tree's, is left to the walk.
        let mut lut = vec![0u16; 1 << LUT_BITS];
        for (sym, &(code, len)) in codes.iter().enumerate() {
            if len == 0 || u32::from(len) > LUT_BITS {
                continue;
            }
            let entry = u16::from(len) << 8 | sym as u16;
            for slot in lut.iter_mut().skip(code as usize).step_by(1 << len) {
                *slot = entry;
            }
        }
        Ok(HuffmanTree { nodes, codes, lut })
    }

    fn node(
        r: &mut BitReader<'_>,
        nodes: &mut Vec<Node>,
        codes: &mut [(u32, u8); 256],
        code: u32,
        len: u8,
        depth: u32,
    ) -> Result<u32> {
        // Bounded by the 8-bit alphabet: at most 256 leaves and 255 internal
        // nodes. The bound is what stops a corrupt block recursing forever.
        if depth > 32 || nodes.len() > 511 {
            return Err(Error::InvalidFormat(
                "iSyntax: Huffman tree is deeper or larger than an 8-bit alphabet allows".into(),
            ));
        }
        if r.exhausted() {
            return Err(Error::InvalidFormat(
                "iSyntax: codeblock ended inside its Huffman tree".into(),
            ));
        }
        if r.bit() == 1 {
            let sym = r.bits(8) as u8;
            codes[sym as usize] = (code, len);
            nodes.push(Node::Leaf(sym));
            return Ok((nodes.len() - 1) as u32);
        }
        let me = nodes.len();
        nodes.push(Node::Internal { left: 0, right: 0 });
        let left = Self::node(r, nodes, codes, code, len + 1, depth + 1)?;
        let right = Self::node(r, nodes, codes, code | (1 << len), len + 1, depth + 1)?;
        nodes[me] = Node::Internal { left, right };
        Ok(me as u32)
    }

    /// Decode one symbol.
    #[inline(always)]
    pub fn decode(&self, r: &mut BitReader<'_>) -> u8 {
        decode_huffman_symbol(&self.nodes, &self.lut, r)
    }

    /// `(code, length)` for a symbol.
    ///
    /// A single-leaf tree codes its one symbol in zero bits, which every caller
    /// has to treat as one.
    pub fn code(&self, sym: u8) -> (u32, u8) {
        let (c, n) = self.codes[sym as usize];
        (c, n.max(1))
    }

    /// A tree with one leaf and no internal nodes, so every symbol is that one.
    pub fn is_degenerate(&self) -> bool {
        self.nodes.len() == 1
    }

    pub fn leaves(&self) -> usize {
        self.nodes.iter().filter(|n| matches!(n, Node::Leaf(_))).count()
    }

    pub fn internal(&self) -> usize {
        self.nodes.len() - self.leaves()
    }

    /// A full binary tree has exactly one more leaf than it has internal nodes.
    ///
    /// A single-leaf tree is the degenerate case and is also valid.
    pub fn is_well_formed(&self) -> bool {
        !self.nodes.is_empty() && self.leaves() == self.internal() + 1
    }

    /// No symbol may appear at two leaves.
    ///
    /// Together with [`Self::is_well_formed`] this is what makes a successful
    /// parse strong evidence rather than luck, because a misaligned start
    /// almost never satisfies both.
    pub fn symbols_are_distinct(&self) -> bool {
        let mut seen = [false; 256];
        for n in &self.nodes {
            if let Node::Leaf(s) = n {
                if seen[*s as usize] {
                    return false;
                }
                seen[*s as usize] = true;
            }
        }
        true
    }
}

/// A parsed codeblock header (paper, Figure 3).
#[derive(Debug, Clone)]
pub struct BlockHeader {
    /// One 16-bit mask per coefficient type, saying which bitplanes are
    /// present.
    ///
    /// Bit 0 is the sign plane and bit `i` the magnitude bit `15 - i`, so a
    /// mask runs `{sign, msb, .., lsb}` from its least significant bit up. A
    /// block whose coefficients are all positive has no sign plane at all,
    /// which is why `Y` masks start `0x..01` and `Co` / `Cg` masks do not
    /// always.
    pub bitmasks: Vec<u16>,
    /// The symbol standing in for a run of zeros, which is the block's least
    /// frequent symbol so that it doubles as a literal when its counter is
    /// zero.
    pub zero_run_symbol: u8,
    /// Bit width of a zero-run counter, solved per block by the paper's
    /// Equation 3. The corpus shows 2 to 12.
    pub counter_depth: u32,
    pub huffman: HuffmanTree,
    /// Length of the decoded symbol message, in bytes.
    pub serialized_len: usize,
    /// Bits consumed by the header, i.e. where the message starts.
    pub header_bits: usize,
}

/// Width of a seektable pointer, which is `t = floor(log2(p * w * h / 8)) + 5`
/// bits with `p` the total number of coded bitplanes, per the paper's Figure 3.
pub fn seektable_pointer_bits(serialized_len: usize) -> u32 {
    if serialized_len == 0 {
        return 0;
    }
    (usize::BITS - 1 - serialized_len.leading_zeros()) + 5
}

/// How many bytes one bitplane of a `w` x `h` block takes, at one bit per
/// coefficient and so one byte per 4x2 area.
#[inline]
fn plane_len(w: usize, h: usize) -> usize {
    w * h / 8
}

impl BlockHeader {
    /// Parse a codeblock header.
    ///
    /// `types` is 1 for an LL block and 3 for one carrying multiplexed
    /// HL / LH / HH.
    pub fn parse(
        data: &[u8],
        types: usize,
        version: Compressor,
        w: usize,
        h: usize,
    ) -> Result<BlockHeader> {
        if types != 1 && types != 3 {
            return Err(Error::InvalidFormat(format!(
                "iSyntax: {types} coefficient types; a block holds 1 (LL) or 3 (HL/LH/HH)"
            )));
        }
        check_block_bound(w, h)?;
        let mut r = BitReader::new(data);
        let (bitmasks, serialized_len) = match version {
            // v1 states the message length outright and defaults every plane
            // to present; if planes were dropped the real masks are the last
            // bytes of the decoded message, so they cannot be known yet.
            Compressor::V1 => {
                let len = r.bits(32) as usize;
                (vec![u16::MAX; types], len)
            }
            Compressor::V2 => {
                let masks: Vec<u16> = (0..types).map(|_| r.bits(16) as u16).collect();
                let planes: usize = masks.iter().map(|m| m.count_ones() as usize).sum();
                (masks, planes * plane_len(w, h))
            }
        };
        let zero_run_symbol = r.bits(8) as u8;
        let counter_depth = r.bits(8);
        if counter_depth == 0 || counter_depth > 24 {
            return Err(Error::InvalidFormat(format!(
                "iSyntax: zero-run counter depth {counter_depth}"
            )));
        }
        if serialized_len > (COEFF_BITS as usize + 1) * types * plane_len(w, h) {
            return Err(Error::InvalidFormat(format!(
                "iSyntax: codeblock declares a {serialized_len}-byte message, too long for a \
                 {w}x{h} block of {types} coefficient types"
            )));
        }
        if version == Compressor::V2 {
            // The seektable points at each coded bitplane so a viewer can stop
            // early. A full decode reads the message straight through, so this
            // is skipped rather than parsed - but its width still has to be
            // right, because the Huffman tree starts immediately after it.
            let union = bitmasks.iter().fold(0u16, |a, m| a | m);
            let pointers = (union.count_ones() as usize).saturating_sub(1);
            r.skip(pointers * seektable_pointer_bits(serialized_len) as usize);
        }
        let huffman = HuffmanTree::parse(&mut r)?;
        Ok(BlockHeader {
            bitmasks,
            zero_run_symbol,
            counter_depth,
            huffman,
            serialized_len,
            header_bits: r.position(),
        })
    }

    /// Number of coded bitplanes.
    pub fn planes(&self) -> usize {
        self.bitmasks.iter().map(|m| m.count_ones() as usize).sum()
    }
}

/// A block that is entirely zero.
///
/// The two versions write a different number of bytes for one. v2's empty
/// block is its three all-zero bitmasks and nothing else, six bytes, while
/// v1's is eight. Using v1's threshold on a v2 file would throw away a real
/// seven- or eight-byte block.
pub fn is_empty_block(data: &[u8], version: Compressor) -> bool {
    match version {
        Compressor::V1 => data.len() <= 8,
        Compressor::V2 => data.len() <= 6,
    }
}

/// Decode one Huffman symbol using `lut` with tree-walk fallback.
#[inline(always)]
fn decode_huffman_symbol(nodes: &[Node], lut: &[u16], r: &mut BitReader<'_>) -> u8 {
    r.ensure(LUT_BITS);
    let entry = lut[(r.buf & ((1 << LUT_BITS) - 1)) as usize];
    if entry != 0 {
        let len = u32::from(entry >> 8);
        r.buf >>= len;
        r.avail -= len;
        r.pos += len as usize;
        return entry as u8;
    }
    decode_huffman_slow(nodes, r)
}

#[cold]
fn decode_huffman_slow(nodes: &[Node], r: &mut BitReader<'_>) -> u8 {
    let mut idx = 0usize;
    loop {
        match nodes[idx] {
            Node::Leaf(s) => return s,
            Node::Internal { left, right } => {
                idx = if r.bit() == 0 { left as usize } else { right as usize };
            }
        }
    }
}

/// Populate `lut` from `codes` in place.
fn build_huffman_lut(codes: &[(u32, u8); 256], lut: &mut [u16]) {
    lut.fill(0);
    for (sym, &(code, len)) in codes.iter().enumerate() {
        if len == 0 || u32::from(len) > LUT_BITS {
            continue;
        }
        let entry = u16::from(len) << 8 | sym as u16;
        let step = 1usize << len;
        let mut slot = code as usize;
        while slot < lut.len() {
            lut[slot] = entry;
            slot += step;
        }
    }
}

/// Thread-local scratch buffers reused across codeblock decodes, eliminating
/// per-block heap allocations for the Huffman tree, LUT, decoded message, and
/// intermediate bitplane arrays.
struct CodecScratch {
    nodes: Vec<Node>,
    codes: [(u32, u8); 256],
    lut: Vec<u16>,
    message: Vec<u8>,
    raw: [Vec<u16>; 3],
}

impl CodecScratch {
    fn new() -> Self {
        CodecScratch {
            nodes: Vec::with_capacity(512),
            codes: [(0, 0); 256],
            lut: vec![0u16; 1 << LUT_BITS],
            message: Vec::new(),
            raw: [Vec::new(), Vec::new(), Vec::new()],
        }
    }
}

thread_local! {
    static SCRATCH: RefCell<CodecScratch> = RefCell::new(CodecScratch::new());
}

/// Decoded codeblock stored as one contiguous allocation (`types * w * h`).
pub(crate) struct FlatCoefficients {
    pub(crate) data: Box<[i16]>,
    pub(crate) plane_len: usize,
    pub(crate) types: usize,
}

impl FlatCoefficients {
    #[inline]
    pub(crate) fn plane(&self, idx: usize) -> Option<&[i16]> {
        if idx < self.types {
            let start = idx * self.plane_len;
            Some(&self.data[start..start + self.plane_len])
        } else {
            None
        }
    }

    #[inline]
    pub(crate) fn byte_len(&self) -> usize {
        self.data.len() * 2
    }
}

/// Decode the Huffman + zero-run message into `out` (which must already have
/// length `serialized_len`), writing every byte once.
#[allow(clippy::too_many_arguments)]
fn decode_message_into(
    data: &[u8],
    header_bits: usize,
    nodes: &[Node],
    codes: &[(u32, u8); 256],
    lut: &[u16],
    zero_run_symbol: u8,
    counter_depth: u32,
    version: Compressor,
    out: &mut [u8],
) -> Result<()> {
    if counter_depth > 32 {
        return Err(Error::InvalidFormat(format!("iSyntax: a zero-run counter of {counter_depth} bits")));
    }
    let mut r = BitReader::at(data, header_bits);
    let (zr_code, raw_zr_bits) = codes[zero_run_symbol as usize];
    let zr_bits = u32::from(raw_zr_bits.max(1));
    let degenerate = nodes.len() == 1;
    let out_len = out.len();
    let mut n = 0usize;
    while n < out_len && !r.exhausted() {
        let sym = decode_huffman_symbol(nodes, lut, &mut r);
        if degenerate {
            // A one-leaf tree consumes no bits per symbol; without this the
            // loop would never advance.
            r.skip(1);
        }
        if sym != zero_run_symbol {
            out[n] = sym;
            n += 1;
            continue;
        }
        let mut count = u64::from(r.bits(counter_depth));
        if count == 0 {
            out[n] = sym;
            n += 1;
            continue;
        }
        while r.peek(zr_bits) == zr_code && !r.exhausted() {
            r.skip(zr_bits as usize);
            let extra = u64::from(r.bits(counter_depth));
            count = (count << counter_depth) | extra;
            if count as usize > out_len {
                break;
            }
        }
        let run = match version {
            Compressor::V2 => count + 1,
            Compressor::V1 => count,
        };
        let end = n.saturating_add(run as usize).min(out_len);
        out[n..end].fill(0);
        n = end;
    }
    if n < out_len {
        out[n..].fill(0);
    }
    Ok(())
}

/// Decode the Huffman + zero-run message into its symbol bytes.
///
/// The message is one continuous stream, not one stream per bitplane. A
/// zero-run symbol is followed by a `counter_depth`-bit counter. Zero means
/// the symbol is a literal, and otherwise the run is `counter + 1` long on v2
/// and `counter` on v1. A zero-run symbol immediately after a run extends that
/// run's counter by another `counter_depth` bits rather than starting a fresh
/// run, which is how a 128 x 128 plane of nothing fits in a handful of bits.
pub fn decode_message(
    data: &[u8],
    header: &BlockHeader,
    version: Compressor,
) -> Result<Vec<u8>> {
    let mut out = vec![0u8; header.serialized_len];
    decode_message_into(
        data,
        header.header_bits,
        &header.huffman.nodes,
        &header.huffman.codes,
        &header.huffman.lut,
        header.zero_run_symbol,
        header.counter_depth,
        version,
        &mut out,
    )?;
    Ok(out)
}

/// One decoded codeblock, holding `types` planes of signed coefficients,
/// row-major.
#[derive(Debug, Clone)]
pub struct Coefficients {
    pub planes: Vec<Vec<i16>>,
    pub width: usize,
    pub height: usize,
}

/// Decode a whole codeblock into signed coefficients.
pub fn decode_block(
    data: &[u8],
    types: usize,
    version: Compressor,
    w: usize,
    h: usize,
) -> Result<Coefficients> {
    let flat = decode_block_flat(data, types, version, w, h)?;
    let planes = (0..flat.types)
        .map(|i| flat.plane(i).unwrap_or(&[]).to_vec())
        .collect();
    Ok(Coefficients { planes, width: w, height: h })
}

/// Decode a whole codeblock into a single flat coefficient buffer (`types * w * h`),
/// reusing thread-local scratch buffers for all intermediate decode state.
pub(crate) fn decode_block_flat(
    data: &[u8],
    types: usize,
    version: Compressor,
    w: usize,
    h: usize,
) -> Result<FlatCoefficients> {
    check_block_bound(w, h)?;
    let plane_sz = w * h;
    if is_empty_block(data, version) {
        return Ok(FlatCoefficients {
            data: vec![0i16; types * plane_sz].into_boxed_slice(),
            plane_len: plane_sz,
            types,
        });
    }
    check_block_size(w, h)?;
    if version == Compressor::V1 {
        v1_check_types(data, types, w, h)?;
    }
    if types != 1 && types != 3 {
        return Err(Error::InvalidFormat(format!(
            "iSyntax: {types} coefficient types; a block holds 1 (LL) or 3 (HL/LH/HH)"
        )));
    }
    SCRATCH.with(|cell| {
        let mut s = cell.borrow_mut();
        let mut r = BitReader::new(data);
        let mut bitmasks = [0u16; 3];
        let serialized_len = match version {
            Compressor::V1 => {
                let len = r.bits(32) as usize;
                for m in &mut bitmasks[..types] {
                    *m = u16::MAX;
                }
                len
            }
            Compressor::V2 => {
                let mut planes = 0usize;
                for m in &mut bitmasks[..types] {
                    let v = r.bits(16) as u16;
                    *m = v;
                    planes += v.count_ones() as usize;
                }
                planes * plane_len(w, h)
            }
        };
        let zero_run_symbol = r.bits(8) as u8;
        let counter_depth = r.bits(8);
        if counter_depth == 0 || counter_depth > 24 {
            return Err(Error::InvalidFormat(format!(
                "iSyntax: zero-run counter depth {counter_depth}"
            )));
        }
        if serialized_len > (COEFF_BITS as usize + 1) * types * plane_len(w, h) {
            return Err(Error::InvalidFormat(format!(
                "iSyntax: codeblock declares a {serialized_len}-byte message, too long for a \
                 {w}x{h} block of {types} coefficient types"
            )));
        }
        if version == Compressor::V2 {
            let union = bitmasks[..types].iter().fold(0u16, |a, &m| a | m);
            let pointers = (union.count_ones() as usize).saturating_sub(1);
            r.skip(pointers * seektable_pointer_bits(serialized_len) as usize);
        }
        s.nodes.clear();
        s.codes.fill((0, 0));
        let scratch = &mut *s;
        HuffmanTree::node(&mut r, &mut scratch.nodes, &mut scratch.codes, 0, 0, 0)?;
        let header_bits = r.position();
        let coded_planes: usize = bitmasks[..types].iter().map(|m| m.count_ones() as usize).sum();
        if coded_planes == 0 {
            return Ok(FlatCoefficients {
                data: vec![0i16; types * plane_sz].into_boxed_slice(),
                plane_len: plane_sz,
                types,
            });
        }
        build_huffman_lut(&scratch.codes, &mut scratch.lut);
        if scratch.message.len() < serialized_len {
            scratch.message.resize(serialized_len, 0);
        }
        let msg = &mut scratch.message[..serialized_len];
        decode_message_into(
            data,
            header_bits,
            &scratch.nodes,
            &scratch.codes,
            &scratch.lut,
            zero_run_symbol,
            counter_depth,
            version,
            msg,
        )?;
        if version == Compressor::V1 {
            let full = types * COEFF_BITS as usize * plane_len(w, h);
            if msg.len() < full && msg.len() >= 2 * types {
                let tail = msg.len() - 2 * types;
                for (i, m) in bitmasks[..types].iter_mut().enumerate() {
                    let at = tail + i * 2;
                    *m = u16::from_le_bytes([msg[at], msg[at + 1]]);
                }
            }
        }

        // Scatter bitplanes into scratch.raw[..types]
        for raw_plane in &mut scratch.raw[..types] {
            if raw_plane.len() < plane_sz {
                raw_plane.resize(plane_sz, 0);
            }
            raw_plane[..plane_sz].fill(0);
        }
        let per_plane = plane_len(w, h);
        let mut plane = 0usize;
        let place = |raw: &mut [Vec<u16>; 3], ty: usize, bit: u32, plane: usize| {
            let start = plane * per_plane;
            let Some(src) = msg.get(start..start + per_plane) else { return };
            let shift = match version {
                Compressor::V2 => 15 - bit,
                Compressor::V1 => {
                    if bit == 0 {
                        15
                    } else {
                        bit - 1
                    }
                }
            };
            let bit_mask = 1u16 << shift;
            for (lanes, &byte) in raw[ty][..plane_sz].as_chunks_mut::<8>().0.iter_mut().zip(src) {
                if byte == 0 {
                    continue;
                }
                let spread = SPREAD_MASK[usize::from(byte)];
                for k in 0..8 {
                    lanes[k] |= spread[k] & bit_mask;
                }
            }
        };
        match version {
            Compressor::V1 => {
                for (ty, &mask) in bitmasks.iter().enumerate().take(types) {
                    for bit in 0..COEFF_BITS {
                        if mask >> bit & 1 == 1 {
                            place(&mut scratch.raw, ty, bit, plane);
                            plane += 1;
                        }
                    }
                }
            }
            Compressor::V2 => {
                for bit in 0..COEFF_BITS {
                    for (ty, &mask) in bitmasks.iter().enumerate().take(types) {
                        if mask >> bit & 1 == 1 {
                            place(&mut scratch.raw, ty, bit, plane);
                            plane += 1;
                        }
                    }
                }
            }
        }

        let mut out = vec![0i16; types * plane_sz];
        for ty in 0..types {
            unshuffle_into(
                &scratch.raw[ty][..plane_sz],
                w,
                h,
                &mut out[ty * plane_sz..(ty + 1) * plane_sz],
            );
        }
        Ok(FlatCoefficients {
            data: out.into_boxed_slice(),
            plane_len: plane_sz,
            types,
        })
    })
}

/// A codeblock is no larger than the format's, [`BLOCK_DIM`] a side.
///
/// A block's planes are set aside by the size its template states, and the
/// bytes of the block say nothing of that size: an empty block is six or eight
/// bytes, and one zero run covers a bitplane of any length. The size is also
/// what bounds the buffers a thread keeps between blocks, which only grow.
pub(crate) fn check_block_bound(w: usize, h: usize) -> Result<()> {
    if w > BLOCK_DIM || h > BLOCK_DIM {
        return Err(Error::InvalidFormat(format!(
            "iSyntax: a codeblock of {w} x {h} coefficients, where the format's are {BLOCK_DIM} x {BLOCK_DIM}"
        )));
    }
    Ok(())
}

/// A codeblock is whole 4 x 4 tiles, and at least one: its bitplanes are cut
/// in 4 x 2 areas, and the serialisation order steps tile by tile.
fn check_block_size(w: usize, h: usize) -> Result<()> {
    if w == 0 || h == 0 || !w.is_multiple_of(4) || !h.is_multiple_of(4) {
        return Err(Error::InvalidFormat(format!("iSyntax: a codeblock of {w} x {h} is not whole 4 x 4 tiles")));
    }
    Ok(())
}

/// Whether a v1 message covers as many coefficient types as the index claims.
///
/// `serialized_len = planes * (w * h / 8) + 2 * types`, so the length modulo one
/// bitplane is `2 * types` and names the count outright.
fn v1_check_types(data: &[u8], types: usize, w: usize, h: usize) -> Result<()> {
    if data.len() < 4 {
        return Err(Error::InvalidFormat("iSyntax: a v1 codeblock shorter than its length".into()));
    }
    let len = u32::from_le_bytes([data[0], data[1], data[2], data[3]]) as usize;
    check_block_size(w, h)?;
    let said = len % plane_len(w, h);
    if said == 2 * types {
        return Ok(());
    }
    Err(Error::InvalidFormat(format!(
        "iSyntax: a v1 codeblock declares a {len}-byte message, which is {said} bytes of bitmask \
         over whole bitplanes, but the block index says it holds {types} coefficient \
         type{} and so {} bytes. The block has been given the wrong bytes",
        if types == 1 { "" } else { "s" },
        2 * types
    )))
}

/// Each byte's bits as eight masks of `0x0000` or `0xFFFF`, the lowest bit
/// first, which is the order a bitplane's byte covers its eight coefficients.
const SPREAD_MASK: [[u16; 8]; 256] = {
    let mut table = [[0u16; 8]; 256];
    let mut byte = 0;
    while byte < 256 {
        let mut k = 0;
        while k < 8 {
            table[byte][k] = if (byte >> k) & 1 != 0 { u16::MAX } else { 0 };
            k += 1;
        }
        byte += 1;
    }
    table
};

/// Undo the serialisation order and the signed-magnitude representation into
/// `out` (`w * h` elements).
///
/// The linear buffer is a raster of 4 x 4 tiles, each stored as its four
/// rows in turn. Equation 1's 4x2 areas are the two halves of such a tile,
/// which is what makes the paper's "snake" a snake, since consecutive areas
/// step down inside a tile before the tile index advances.
fn unshuffle_into(raw: &[u16], w: usize, h: usize, out: &mut [i16]) {
    let tiles_x = w / 4;
    let tiles_y = h / 4;
    let mut tile = 0usize;
    for ty in 0..tiles_y {
        let base_y = ty * 4 * w;
        for tx in 0..tiles_x {
            let base_dst = base_y + tx * 4;
            let base_src = tile * 16;
            for r in 0..4 {
                let dst = base_dst + r * w;
                let src = base_src + r * 4;
                for k in 0..4 {
                    out[dst + k] = from_signed_magnitude(raw[src + k]);
                }
            }
            tile += 1;
        }
    }
}

#[cfg(test)]
fn unshuffle(raw: &[u16], w: usize, h: usize) -> Vec<i16> {
    let mut out = vec![0i16; w * h];
    unshuffle_into(raw, w, h, &mut out);
    out
}

/// Bit 15 is the sign, bits 0..15 the magnitude. Branchless two's-complement
/// conversion (`-0` maps to `0`).
#[inline(always)]
fn from_signed_magnitude(v: u16) -> i16 {
    let mag = (v & 0x7FFF) as i16;
    let sign = (v as i16) >> 15;
    (mag ^ sign).wrapping_sub(sign)
}

/// Equation 1, giving where the `k`th serialised 4x2 area sits.
///
/// The paper prints this as
///
/// ```text
/// i = k%2 + 2*floor((k % (w*h/8)) / (2*w))
/// j = 4*(floor(k/2) % (w/4))
/// ```
///
/// which does not tile a 128 x 128 block, because the `2*w` denominator is in
/// areas per row rather than coefficients, and `i` is a *row-pair* index that
/// has to be doubled. Read that way it agrees exactly with the 4x4 tile layout
/// the decoded buffer has, and this function is kept so that agreement can be
/// tested.
pub fn area_position(k: usize, w: usize) -> (usize, usize) {
    let per_band = (w / 4) * 2;
    let row_pair = (k % 2) + 2 * (k / per_band);
    (2 * row_pair, 4 * ((k / 2) % (w / 4)))
}

/// Equation 2, inverted, spreading an 8-bit symbol over its 4x2 area.
///
/// `S_k = sum over m in [i, i+1], n in [j, j+3] of bit(m, n) << (n - j + 4*(m - i))`.
pub fn symbol_area(symbol: u8, i: usize, j: usize) -> [(usize, usize, u32); 8] {
    let mut out = [(0, 0, 0); 8];
    for (idx, slot) in out.iter_mut().enumerate() {
        let (m, n) = (idx / 4, idx % 4);
        *slot = (i + m, j + n, (u32::from(symbol) >> (n + 4 * m)) & 1);
    }
    out
}

/// Equation 2 forwards, for the round-trip test.
pub fn area_symbol(i: usize, j: usize, mut bit: impl FnMut(usize, usize) -> u32) -> u8 {
    let mut s = 0u32;
    for m in 0..2 {
        for n in 0..4 {
            s |= bit(i + m, j + n) << (n + 4 * m);
        }
    }
    s as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A codeblock that is not whole 4 x 4 tiles is an error, where its
    /// bitplane length and tile row would be divided by nothing.
    #[test]
    fn a_codeblock_that_is_not_whole_tiles_is_an_error() {
        let data = [0xA5u8; 64];
        for (w, h) in [(0, 0), (0, 128), (2, 2), (3, 8), (128, 0), (6, 128)] {
            for version in [Compressor::V1, Compressor::V2] {
                assert!(matches!(decode_block(&data, 1, version, w, h), Err(Error::InvalidFormat(_))), "{w} x {h}");
            }
        }
    }

    /// An empty block is a few bytes whatever size its template states, so a
    /// size past the format's is refused before the planes are set aside by it.
    #[test]
    fn a_block_past_the_formats_size_is_refused_before_its_planes_are_set_aside() {
        // A side whose square no count holds.
        let wide = 1 << (usize::BITS / 2 + 8);
        let sizes = [(132, 128), (128, 256), (1024, 1024), (65536, 65536), (wide, wide), (usize::MAX, 4)];
        for (w, h) in sizes {
            for (version, empty) in [(Compressor::V1, &[0u8; 8][..]), (Compressor::V2, &[0u8; 6][..])] {
                for types in [1, 3] {
                    let got = decode_block_flat(empty, types, version, w, h).map(|c| c.data.len());
                    assert!(matches!(got, Err(Error::InvalidFormat(_))), "{w} x {h}: {got:?}");
                }
            }
            assert!(BlockHeader::parse(&[0xA5; 64], 3, Compressor::V2, w, h).is_err(), "{w} x {h}");
        }
        // A smaller block than the format's is still a block.
        assert_eq!(decode_block_flat(&[0; 6], 3, Compressor::V2, 64, 128).unwrap().data.len(), 3 * 64 * 128);
    }

    /// The bytes of buffers the thread keeps between blocks.
    fn kept_bytes() -> usize {
        SCRATCH.with(|s| {
            let s = s.borrow();
            s.message.capacity() + s.raw.iter().map(|r| 2 * r.capacity()).sum::<usize>()
        })
    }

    /// A block whose every bitplane is one zero run is a few bytes as well,
    /// and the thread keeps the buffers it decodes through. One of a size
    /// past the format's leaves them as they were.
    #[test]
    fn a_refused_block_does_not_grow_the_buffers_a_thread_keeps() {
        let block = |w: usize, h: usize| {
            let mut bits = Vec::new();
            for _ in 0..3 {
                push(&mut bits, 0xFFFF, 16);
            }
            push(&mut bits, 0xFF, 8); // zero-run symbol
            push(&mut bits, 24, 8); // counter depth
            // Three types share sixteen planes, so fifteen seektable pointers.
            let message = 48 * (w * h / 8);
            for _ in 0..15 {
                push(&mut bits, 0, seektable_pointer_bits(message));
            }
            // Tree: 0 (1 0x0F) (1 0xFF).
            push(&mut bits, 0, 1);
            push(&mut bits, 1, 1);
            push(&mut bits, 0x0F, 8);
            push(&mut bits, 1, 1);
            push(&mut bits, 0xFF, 8);
            // One run over the whole message.
            push(&mut bits, 1, 1);
            push(&mut bits, (message - 1) as u32, 24);
            pack(&bits)
        };
        let whole = decode_block_flat(&block(128, 128), 3, Compressor::V2, 128, 128).unwrap();
        assert!(whole.data.iter().all(|&v| v == 0));
        let kept = kept_bytes();
        // What a block of the format's size decodes through.
        assert!(kept <= 2 * 3 * (COEFF_BITS as usize + 1) * BLOCK_DIM * BLOCK_DIM / 8 + 2 * 3 * 2 * BLOCK_DIM * BLOCK_DIM, "{kept} bytes");
        let data = block(1024, 1024);
        assert!(data.len() < 128, "{} bytes", data.len());
        assert!(decode_block_flat(&data, 3, Compressor::V2, 1024, 1024).is_err());
        assert_eq!(kept_bytes(), kept);
    }

    /// Pack bits least-significant-first, the way the format does.
    fn pack(bits: &[u8]) -> Vec<u8> {
        let mut out = vec![0u8; bits.len().div_ceil(8)];
        for (n, b) in bits.iter().enumerate() {
            out[n / 8] |= b << (n % 8);
        }
        out
    }

    fn push(bits: &mut Vec<u8>, v: u32, n: u32) {
        for k in 0..n {
            bits.push(((v >> k) & 1) as u8);
        }
    }

    #[test]
    fn bits_are_read_least_significant_first() {
        // 0x01 0xfa read as one 16-bit field is 0xfa01, not 0x01fa.
        let mut r = BitReader::new(&[0x01, 0xfa]);
        assert_eq!(r.bits(16), 0xfa01);
        let mut r = BitReader::new(&[0b1011_0010]);
        assert_eq!(r.bit(), 0);
        assert_eq!(r.bits(3), 0b001);
        assert_eq!(r.position(), 4);
    }

    /// Past the end reads zero rather than failing, because the encoder pads
    /// the last byte and a decode is allowed to walk into that padding.
    #[test]
    fn reading_past_the_end_yields_zero() {
        let mut r = BitReader::new(&[0xFF]);
        assert_eq!(r.bits(8), 0xFF);
        assert!(r.exhausted());
        assert_eq!(r.bits(8), 0);
    }

    #[test]
    fn huffman_tree_round_trips_a_hand_built_shape() {
        // 0 (1 'A') 0 (1 'B') (1 'C')  ->  root{A, {B, C}}
        let mut bits = Vec::new();
        push(&mut bits, 0, 1);
        push(&mut bits, 1, 1);
        push(&mut bits, u32::from(b'A'), 8);
        push(&mut bits, 0, 1);
        push(&mut bits, 1, 1);
        push(&mut bits, u32::from(b'B'), 8);
        push(&mut bits, 1, 1);
        push(&mut bits, u32::from(b'C'), 8);
        let packed = pack(&bits);
        let tree = HuffmanTree::parse(&mut BitReader::new(&packed)).unwrap();
        assert!(tree.is_well_formed() && tree.symbols_are_distinct());
        assert_eq!((tree.leaves(), tree.internal()), (3, 2));

        let decode = |code: &[u8]| {
            let packed = pack(code);
            tree.decode(&mut BitReader::new(&packed))
        };
        assert_eq!(decode(&[0]), b'A');
        assert_eq!(decode(&[1, 0]), b'B');
        assert_eq!(decode(&[1, 1]), b'C');
        // Codes are recorded least-significant-bit first, which is what the
        // zero-run lookahead compares against.
        assert_eq!(tree.code(b'A'), (0b0, 1));
        assert_eq!(tree.code(b'B'), (0b01, 2));
        assert_eq!(tree.code(b'C'), (0b11, 2));
    }

    #[test]
    fn a_single_leaf_tree_is_well_formed_and_degenerate() {
        let mut bits = Vec::new();
        push(&mut bits, 1, 1);
        push(&mut bits, 7, 8);
        let packed = pack(&bits);
        let tree = HuffmanTree::parse(&mut BitReader::new(&packed)).unwrap();
        assert!(tree.is_well_formed());
        assert!(tree.is_degenerate());
        assert_eq!(tree.leaves(), 1);
        // Zero-length codes have to be treated as one bit or nothing advances.
        assert_eq!(tree.code(7), (0, 1));
    }

    /// A stream of zero bits describes an infinitely deep tree, and reading
    /// past the end yields zeros, so this must terminate by the depth bound.
    #[test]
    fn an_unterminated_tree_is_refused() {
        let zeros = [0u8; 64];
        assert!(HuffmanTree::parse(&mut BitReader::new(&zeros)).is_err());
    }

    #[test]
    fn a_repeated_symbol_is_not_a_huffman_tree() {
        let mut bits = Vec::new();
        push(&mut bits, 0, 1);
        push(&mut bits, 1, 1);
        push(&mut bits, 9, 8);
        push(&mut bits, 1, 1);
        push(&mut bits, 9, 8);
        let packed = pack(&bits);
        let tree = HuffmanTree::parse(&mut BitReader::new(&packed)).unwrap();
        assert!(tree.is_well_formed(), "the shape is fine");
        assert!(!tree.symbols_are_distinct(), "but the same symbol twice is not");
    }

    #[test]
    fn the_area_symbol_mapping_inverts() {
        for s in 0u16..=255 {
            let s = s as u8;
            let cells = symbol_area(s, 4, 8);
            let back = area_symbol(4, 8, |m, n| {
                cells.iter().find(|c| c.0 == m && c.1 == n).map(|c| c.2).unwrap_or(0)
            });
            assert_eq!(back, s, "symbol {s} did not survive the round trip");
        }
    }

    #[test]
    fn equation_two_places_bits_where_the_paper_says() {
        assert_eq!(symbol_area(0b0000_0001, 0, 0)[0], (0, 0, 1));
        assert_eq!(symbol_area(0b0001_0000, 0, 0)[4], (1, 0, 1));
        assert_eq!(symbol_area(0b1000_0000, 0, 0)[7], (1, 3, 1));
    }

    /// Equation 1 read as a row-pair index must cover every 4x2 area of a 128 x
    /// 128 block exactly once.
    ///
    /// Read literally it covers 16 rows and writes each area four times, which
    /// is the tell that `w` in its denominator is in areas rather than
    /// coefficients.
    #[test]
    fn equation_one_tiles_the_block_exactly_once() {
        let w = BLOCK_DIM;
        let mut seen = vec![0u8; w * w];
        for k in 0..(w * w / 8) {
            let (i, j) = area_position(k, w);
            for cell in symbol_area(0xFF, i, j) {
                seen[cell.0 * w + cell.1] += 1;
            }
        }
        assert!(seen.iter().all(|&c| c == 1), "every coefficient covered exactly once");
    }

    #[test]
    fn equation_one_is_snake_ordered() {
        assert_eq!(area_position(0, BLOCK_DIM), (0, 0));
        assert_eq!(area_position(1, BLOCK_DIM), (2, 0));
        assert_eq!(area_position(2, BLOCK_DIM), (0, 4));
        assert_eq!(area_position(3, BLOCK_DIM), (2, 4));
    }

    /// `area_position` and the 4x4-tile unshuffle are two descriptions of one
    /// layout, so they have to agree cell for cell.
    #[test]
    fn the_area_order_and_the_tile_unshuffle_agree() {
        let w = BLOCK_DIM;
        // Give every linear slot a unique value, unshuffle it, then check each
        // 4x2 area landed where Equation 1 says.
        let raw: Vec<u16> = (0..(w * w)).map(|i| (i % 0x7FFF) as u16).collect();
        let img = unshuffle(&raw, w, w);
        for k in 0..(w * w / 8) {
            let (i, j) = area_position(k, w);
            for (idx, cell) in symbol_area(0, i, j).iter().enumerate() {
                let want = raw[k * 8 + idx];
                assert_eq!(
                    img[cell.0 * w + cell.1],
                    want as i16,
                    "area {k} cell {idx} at ({}, {})",
                    cell.0,
                    cell.1
                );
            }
        }
    }

    #[test]
    fn signed_magnitude_reads_bit_fifteen_as_the_sign() {
        assert_eq!(from_signed_magnitude(0x0002), 2);
        assert_eq!(from_signed_magnitude(0x8002), -2);
        assert_eq!(from_signed_magnitude(0x0000), 0);
        assert_eq!(from_signed_magnitude(0x8000), 0, "negative zero is zero");
        for v in 0u16..=u16::MAX {
            let mag = (v & 0x7FFF) as i16;
            let want = if v & 0x8000 != 0 { -mag } else { mag };
            assert_eq!(from_signed_magnitude(v), want, "v={v:#06x}");
        }
    }

    #[test]
    fn the_pointer_width_follows_the_paper() {
        // p * w * h / 8 = 19 * 128 * 128 / 8 = 38912; floor(log2) = 15; + 5.
        assert_eq!(seektable_pointer_bits(19 * 2048), 20);
        assert_eq!(seektable_pointer_bits(9 * 2048), 19);
        assert_eq!(seektable_pointer_bits(0), 0);
    }

    #[test]
    fn an_impossible_block_shape_is_refused() {
        let data = [0u8; 64];
        assert!(BlockHeader::parse(&data, 0, Compressor::V2, 128, 128).is_err());
        assert!(BlockHeader::parse(&data, 2, Compressor::V2, 128, 128).is_err());
        assert!(BlockHeader::parse(&data, 4, Compressor::V2, 128, 128).is_err());
    }

    #[test]
    fn an_empty_block_decodes_to_zeros() {
        let c = decode_block(&[0, 0, 0, 0, 0, 0], 3, Compressor::V2, 128, 128).unwrap();
        assert_eq!(c.planes.len(), 3);
        assert!(c.planes.iter().all(|p| p.iter().all(|&v| v == 0)));
    }

    /// A hand-built v2 block with one coefficient type, one coded plane, a
    /// two-leaf tree, and a zero run that covers the rest of the plane.
    ///
    /// It exercises the whole pipeline end to end on known bytes.
    #[test]
    fn a_hand_built_block_decodes() {
        let (w, h) = (8usize, 8usize); // 8 areas in one plane
        let mut bits = Vec::new();
        // One mask: only bit 1 set, i.e. one magnitude plane at shift 14.
        push(&mut bits, 0b10, 16);
        push(&mut bits, 0xFF, 8); // zero-run symbol
        push(&mut bits, 3, 8); // counter depth
        // Seektable: one coded plane means zero pointers.
        // Tree: 0 (1 0x0F) (1 0xFF) -> 0x0F is code 0, 0xFF is code 1.
        push(&mut bits, 0, 1);
        push(&mut bits, 1, 1);
        push(&mut bits, 0x0F, 8);
        push(&mut bits, 1, 1);
        push(&mut bits, 0xFF, 8);
        // Message: 0x0F, then a run of 7 zeros (counter 6 -> 6 + 1).
        push(&mut bits, 0, 1); // 0x0F
        push(&mut bits, 1, 1); // 0xFF, the zero-run symbol
        push(&mut bits, 6, 3); // counter
        let data = pack(&bits);

        let header = BlockHeader::parse(&data, 1, Compressor::V2, w, h).unwrap();
        assert_eq!(header.zero_run_symbol, 0xFF);
        assert_eq!(header.counter_depth, 3);
        assert_eq!(header.serialized_len, 8, "one plane of 8x8 is 8 areas");

        let msg = decode_message(&data, &header, Compressor::V2).unwrap();
        assert_eq!(msg, vec![0x0F, 0, 0, 0, 0, 0, 0, 0]);

        let c = decode_block(&data, 1, Compressor::V2, w, h).unwrap();
        // 0x0F sets the low four bits of the area, i.e. its first row.
        let plane = &c.planes[0];
        assert_eq!(&plane[0..4], &[1 << 14; 4], "first row of the first 4x4 tile");
        assert!(plane[4..].iter().all(|&v| v == 0), "everything else is zero");
    }

    /// Chained zero-run symbols extend one counter rather than starting new
    /// runs, which is the difference between a plane of 2048 zeros and one of
    /// 8.
    #[test]
    fn chained_zero_run_symbols_extend_the_counter() {
        let (w, h) = (128usize, 128usize);
        let mut bits = Vec::new();
        push(&mut bits, 0b10, 16);
        push(&mut bits, 0xFF, 8);
        push(&mut bits, 4, 8); // 4-bit counters, max 15 on their own
        push(&mut bits, 0, 1);
        push(&mut bits, 1, 1);
        push(&mut bits, 0x0F, 8);
        push(&mut bits, 1, 1);
        push(&mut bits, 0xFF, 8);
        // Three zero-run symbols in a row: counter becomes 12 bits.
        // 0x7 0xF 0xF -> 0b0111_1111_1111 = 2047, run = 2048.
        push(&mut bits, 1, 1);
        push(&mut bits, 7, 4);
        push(&mut bits, 1, 1);
        push(&mut bits, 0xF, 4);
        push(&mut bits, 1, 1);
        push(&mut bits, 0xF, 4);
        let data = pack(&bits);

        let header = BlockHeader::parse(&data, 1, Compressor::V2, w, h).unwrap();
        assert_eq!(header.serialized_len, 2048);
        let msg = decode_message(&data, &header, Compressor::V2).unwrap();
        assert_eq!(msg.len(), 2048);
        assert!(msg.iter().all(|&b| b == 0), "one run covered the whole plane");
    }
}
