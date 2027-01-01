// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The lossless (VP8L) decoder.
//!
//! The stream codes its pixels after up to four transforms, as ARGB words
//! entropy-coded with prefix codes, back-references and a colour cache. A
//! back-reference may reach any earlier coded pixel, so the coded image is
//! kept whole until the last pixel is read.
//!
//! Where it fits, the coded image is kept in the output itself: four bytes a
//! pixel in an RGBA output, and three in an RGB one when every group codes a
//! single alpha, so that alpha need not be stored. The transforms are then
//! undone in place, row by row, once the stream is read, and the decode holds
//! no copy of the image. Otherwise (a palette, which codes fewer pixels than
//! the output holds, or alpha that varies under RGB output) the coded image
//! is kept in words of its own and each row is undone as soon as it is
//! complete.
x86_v3_items! {
use crate::Out;
use crate::error::{Error, Result};
use crate::vp8l_bits::Bits;
use crate::vp8l_huffman::{self as huffman, Builder};
use crate::vp8l_transform::{self as transform, Transform};

/// Whether `stream` opens as a lossless bitstream: the signature byte, then
/// a header whose version bits are zero.
pub(crate) fn opens_lossless(stream: &[u8]) -> bool {
    stream.first() == Some(&0x2f) && stream.get(4).is_some_and(|b| b >> 5 == 0)
}

/// The size and alpha hint a `VP8L` chunk's header gives.
pub(crate) fn header(body: &[u8]) -> Result<(u32, u32, bool)> {
    if body.len() < 5 {
        return Err(Error::Truncated("VP8L header"));
    }
    if body[0] != 0x2f {
        return Err(Error::Invalid("VP8L signature"));
    }
    // RFC 9649, section 3.2: the size less one in 14 bits each, the alpha
    // hint, then three version bits that must be zero.
    let mut fields = Bits::new(&body[1..5]);
    let width = fields.read(14) + 1;
    let height = fields.read(14) + 1;
    let alpha = fields.read(1) == 1;
    if fields.read(3) != 0 {
        return Err(Error::Invalid("VP8L version"));
    }
    Ok((width, height, alpha))
}

/// Decode a `VP8L` chunk.
pub(crate) fn decode(body: &[u8], out: Out<'_>) -> Result<()> {
    let (w, h, _) = header(body)?;
    Stream::new(&body[5..], false).image(w as usize, h as usize, out)
}

/// Decode a headerless stream of a known size, as an alpha chunk holds one.
pub(crate) fn decode_headerless(data: &[u8], w: usize, h: usize, out: Out<'_>) -> Result<()> {
    Stream::new(data, true).image(w, h, out)
}

/// `ceil(size / 2^bits)`.
fn shrink(size: usize, bits: u32) -> usize {
    (size + (1 << bits) - 1) >> bits
}

const LITERALS: u32 = 256;
const LENGTH_CODES: u32 = 24;
const DISTANCE_CODES: usize = 40;
/// The order the code-length code's lengths come in.
const LENGTH_ORDER: [usize; 19] = [17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

/// The `(x, y)` offsets distance codes 1 to 120 name, nearest first.
const NEIGHBOURS: [(i8, i8); 120] = [
    (0, 1), (1, 0), (1, 1), (-1, 1), (0, 2), (2, 0), (1, 2), (-1, 2), (2, 1), (-2, 1), (2, 2),
    (-2, 2), (0, 3), (3, 0), (1, 3), (-1, 3), (3, 1), (-3, 1), (2, 3), (-2, 3), (3, 2), (-3, 2),
    (0, 4), (4, 0), (1, 4), (-1, 4), (4, 1), (-4, 1), (3, 3), (-3, 3), (2, 4), (-2, 4), (4, 2),
    (-4, 2), (0, 5), (3, 4), (-3, 4), (4, 3), (-4, 3), (5, 0), (1, 5), (-1, 5), (5, 1), (-5, 1),
    (2, 5), (-2, 5), (5, 2), (-5, 2), (4, 4), (-4, 4), (3, 5), (-3, 5), (5, 3), (-5, 3), (0, 6),
    (6, 0), (1, 6), (-1, 6), (6, 1), (-6, 1), (2, 6), (-2, 6), (6, 2), (-6, 2), (4, 5), (-4, 5),
    (5, 4), (-5, 4), (3, 6), (-3, 6), (6, 3), (-6, 3), (0, 7), (7, 0), (1, 7), (-1, 7), (5, 5),
    (-5, 5), (7, 1), (-7, 1), (4, 6), (-4, 6), (6, 4), (-6, 4), (2, 7), (-2, 7), (7, 2), (-7, 2),
    (3, 7), (-3, 7), (7, 3), (-7, 3), (5, 6), (-5, 6), (6, 5), (-6, 5), (8, 0), (4, 7), (-4, 7),
    (7, 4), (-7, 4), (8, 1), (8, 2), (6, 6), (-6, 6), (8, 3), (5, 7), (-5, 7), (7, 5), (-7, 5),
    (8, 4), (6, 7), (-6, 7), (7, 6), (-7, 6), (8, 5), (7, 7), (-7, 7), (8, 6), (8, 7),
];

/// The five codes that decode one block of pixels.
#[derive(Clone, Copy)]
struct Group {
    /// Where green (with lengths and cache indices), red, blue, alpha and
    /// distance tables start in the arena.
    at: [usize; 5],
    /// Alpha alone when its code has a single symbol, in place.
    alpha: Option<u32>,
    /// When alpha is fixed and the pair table says red and blue take no
    /// bits, the three of them in place: a literal then reads green alone.
    settled: Option<u32>,
    /// Where the group's red-and-blue pair table starts in the pair arena.
    pairs: usize,
}

/// Bits a red-and-blue pair table is indexed by.
const PAIR_BITS: u32 = 10;
const PAIR_SIZE: usize = 1 << PAIR_BITS;
/// Set in every pair entry that holds a pair: red at bits 16-23, blue at
/// 8-15, and the bits both codes take at 0-5, where a shift by the entry
/// takes its count.
const PAIR_FOUND: u32 = 0x80;

/// Red and blue when the codes whose first 256 entries are `red` and `blue`
/// both end within the [`PAIR_BITS`] bits `i`, as
/// `red << 16 | blue << 8 | PAIR_FOUND | bits`, and zero when they do not.
fn pair_entry(red: &[u32], blue: &[u32], i: u32) -> u32 {
    let r = red[(i & 0xff) as usize];
    let r_bits = r & 0xff;
    if r_bits > huffman::ROOT_BITS {
        return 0;
    }
    let b = blue[((i >> r_bits) & 0xff) as usize];
    let b_bits = b & 0xff;
    if b_bits > huffman::ROOT_BITS || r_bits + b_bits > PAIR_BITS {
        return 0;
    }
    (r >> 16) << 16 | (b >> 16) << 8 | PAIR_FOUND | (r_bits + b_bits)
}

struct Stream<'a> {
    bits: Bits<'a>,
    /// Whether this is an alpha chunk's stream, whose end the format's
    /// reference decoder may test after each code; see [`Stream::image`].
    alpha: bool,
    tables: Vec<u32>,
    /// Red-and-blue pair tables, one per group of the main image.
    pairs: Vec<u32>,
    builder: Builder,
    lengths: Vec<u8>,
    small: Vec<u32>,
}

/// How a level's pixels map to groups.
struct Meta<'m> {
    bits: u32,
    per_row: usize,
    /// A block's group, row by row.
    index: &'m [u16],
}

impl<'a> Stream<'a> {
    fn new(data: &'a [u8], alpha: bool) -> Self {
        Stream {
            bits: Bits::new(data),
            alpha,
            tables: Vec::new(),
            pairs: Vec::new(),
            builder: Builder::default(),
            lengths: Vec::new(),
            small: Vec::new(),
        }
    }

    fn check(&self) -> Result<()> {
        if self.bits.overran() { Err(Error::Truncated("VP8L stream")) } else { Ok(()) }
    }

    /// The main image: transforms, then the coded pixels, untransformed into
    /// `out`.
    fn image(&mut self, w: usize, h: usize, mut out: Out<'_>) -> Result<()> {
        let mut transforms = Vec::new();
        let mut seen = [false; 4];
        let mut row_width = w;
        while self.bits.read(1) == 1 {
            let kind = self.bits.read(2);
            if std::mem::replace(&mut seen[kind as usize], true) {
                return Err(Error::Invalid("VP8L transform repeated"));
            }
            transforms.push(match kind {
                0 | 1 => {
                    let bits = self.bits.read(3) + 2;
                    let data = self.sub_image(shrink(row_width, bits), shrink(h, bits))?;
                    if kind == 0 {
                        let modes = data.iter().map(|&p| ((p >> 8) & 0xf) as u8).collect();
                        Transform::Predictor { bits, row_width, modes }
                    } else {
                        Transform::Color { bits, factors: data }
                    }
                }
                2 => Transform::SubtractGreen,
                _ => {
                    let count = self.bits.read(8) as usize + 1;
                    let bits = match count {
                        17.. => 0,
                        5..=16 => 1,
                        3..=4 => 2,
                        _ => 3,
                    };
                    let deltas = self.sub_image(count, 1)?;
                    // Indices past the palette read black.
                    let mut colors = vec![0u32; 256];
                    let mut prev = 0u32;
                    for (c, &d) in colors.iter_mut().zip(&deltas) {
                        prev = transform::add(prev, d);
                        *c = prev;
                    }
                    let t = Transform::Indexing { bits, row_width, colors };
                    row_width = shrink(row_width, bits);
                    t
                }
            });
        }
        let cache = self.cache_bits()?;
        let (meta_bits, meta) = if self.bits.read(1) == 1 {
            let bits = self.bits.read(3) + 2;
            let image = self.sub_image(shrink(row_width, bits), shrink(h, bits))?;
            (bits, image)
        } else {
            (0, Vec::new())
        };
        // A malformed group fails the image even if no block uses it, so all
        // are read; the tables of unused ones are then dropped.
        let mut groups = Vec::new();
        let mut index: Vec<u16> = Vec::new();
        // Whether red, blue and alpha each have a code of one symbol in every
        // group the reference decoder holds on to: all of them up to the
        // largest index, unless there are more than 1000 or more than pixels,
        // when it keeps only the groups in use.
        let mut fixed_rba = true;
        if meta.is_empty() {
            let group = self.group(cache)?;
            fixed_rba = self.fixed_rba(&group);
            groups.push(group);
        } else {
            let count = meta.iter().map(|&p| (p >> 8) & 0xffff).max().unwrap() as usize + 1;
            let mut used = vec![false; count];
            for &p in &meta {
                used[((p >> 8) & 0xffff) as usize] = true;
            }
            let held_all = count <= 1000 && count <= row_width * h;
            let mut renumber = vec![0u16; count];
            for (g, &u) in used.iter().enumerate() {
                let mark = self.tables.len();
                let group = self.group(cache)?;
                if u || held_all {
                    fixed_rba &= self.fixed_rba(&group);
                }
                if u {
                    renumber[g] = groups.len() as u16;
                    groups.push(group);
                } else {
                    self.tables.truncate(mark);
                }
            }
            index = meta.iter().map(|&p| renumber[((p >> 8) & 0xffff) as usize]).collect();
        }
        // A pair table has an entry for each value of [`PAIR_BITS`] bits, and
        // saves a lookup a pixel. Groups that code fewer pixels than their
        // tables have entries get none: filling them would take longer than
        // the lookups, and a stream of a few bytes a group, of which an image
        // may have 65,536, would hold four kilobytes for each.
        let paired = groups.len().saturating_mul(PAIR_SIZE) <= row_width * h;
        for group in &mut groups {
            if paired {
                self.pair_table(group);
            }
            // A first entry that takes no bits means red and blue take none:
            // every entry is the same.
            let first = pair_entry(self.root(group.at[1]), self.root(group.at[2]), 0);
            if first & (PAIR_FOUND | 63) == PAIR_FOUND {
                group.settled = group.alpha.map(|a| a | (first & 0x00ff_0000) | (first >> 8) & 0xff);
            }
        }
        let meta = (!index.is_empty()).then(|| Meta {
            bits: meta_bits,
            per_row: shrink(row_width, meta_bits),
            index: &index,
        });

        // The end rule the reference decoder applies differs for one kind of
        // alpha stream: indices into a palette, no cache, and only green
        // taking bits. There it tests the end between codes, so a stream may
        // run out inside its last code. Any other stream that reads past its
        // end fails.
        let ends_per_code = self.alpha
            && cache == 0
            && fixed_rba
            && matches!(transforms[..], [Transform::Indexing { .. }]);
        let packed = row_width == w;
        let alpha = groups[0].alpha.filter(|&a| groups.iter().all(|g| g.alpha == Some(a)));
        let mut undo = Untransform::new(w, transforms);
        if let (Out::Rgb(bytes), true, Some(alpha)) = (&mut out, packed, alpha) {
            let start = self.bits;
            let mut coded = Packed::<3> { px: bytes.as_chunks_mut::<3>().0, alpha, strayed: false };
            let read = self.pixels::<_, false>(&mut coded, w * h, w, &groups, meta.as_ref(), cache, &mut |_, _| {});
            if !coded.strayed {
                read?;
                self.check()?;
                undo.in_place::<3>(coded.px.as_flattened_mut(), alpha);
                return Ok(());
            }
            // A pixel had another alpha, which three bytes cannot hold: decode
            // again below, from the same place, with all of each pixel kept.
            self.bits = start;
        }
        match out {
            Out::Rgba(bytes) if packed => {
                let mut coded = Packed::<4> { px: bytes.as_chunks_mut::<4>().0, alpha: 0, strayed: false };
                self.pixels::<_, false>(&mut coded, w * h, w, &groups, meta.as_ref(), cache, &mut |_, _| {})?;
                self.check()?;
                undo.in_place::<4>(coded.px.as_flattened_mut(), 0);
            }
            mut out => {
                let mut coded = vec![0u32; row_width * h];
                let mut done = 0usize;
                let start = self.bits;
                let read = self.pixels::<_, false>(&mut coded[..], row_width * h, row_width, &groups, meta.as_ref(), cache, &mut |px, rows_done| {
                    for y in done..rows_done {
                        let row = &px[y * row_width..][..row_width];
                        emit(&mut out, y, undo.row(y, |r| r.copy_from_slice(row)));
                    }
                    done = rows_done;
                });
                if ends_per_code && self.bits.overran() {
                    // Decode again from the same place, this time testing the
                    // end before each code; the pixels come out the same.
                    self.bits = start;
                    self.pixels::<_, true>(&mut coded[..], row_width * h, row_width, &groups, meta.as_ref(), cache, &mut |_, _| {})?;
                } else {
                    read?;
                    self.check()?;
                }
            }
        }
        Ok(())
    }

    /// An image without transforms or groups: a transform's data, a palette,
    /// or the group index.
    fn sub_image(&mut self, w: usize, h: usize) -> Result<Vec<u32>> {
        let cache = self.cache_bits()?;
        let mark = self.tables.len();
        let group = self.group(cache)?;
        let mut px = vec![0u32; w * h];
        self.pixels::<_, false>(&mut px[..], w * h, w, &[group], None, cache, &mut |_, _| {})?;
        self.tables.truncate(mark);
        self.check()?;
        Ok(px)
    }

    fn cache_bits(&mut self) -> Result<u32> {
        if self.bits.read(1) == 0 {
            return Ok(0);
        }
        let bits = self.bits.read(4);
        if !(1..=11).contains(&bits) {
            return Err(Error::Invalid("VP8L colour cache size"));
        }
        Ok(bits)
    }

    /// Read a group's five codes.
    fn group(&mut self, cache: u32) -> Result<Group> {
        let cache_size = if cache > 0 { 1 << cache } else { 0 };
        let green = (LITERALS + LENGTH_CODES) as usize + cache_size;
        let sizes = [green, 256, 256, 256, DISTANCE_CODES];
        let mut at = [0usize; 5];
        for (slot, &size) in at.iter_mut().zip(&sizes) {
            *slot = self.code(size)?;
        }
        // A code of one symbol takes no bits; its entries all hold the symbol.
        let single = |t: usize| {
            let e = self.tables[t];
            (e & 0xff == 0).then_some(e >> 16)
        };
        let alpha = single(at[3]).map(|a| a << 24);
        Ok(Group { at, alpha, settled: None, pairs: usize::MAX })
    }

    /// Whether `group` codes red, blue and alpha with one symbol each.
    fn fixed_rba(&self, group: &Group) -> bool {
        group.at[1..4].iter().all(|&t| self.tables[t] & 0xff == 0)
    }

    /// The first 256 entries of the table at `at` in the arena, which every
    /// table has.
    fn root(&self, at: usize) -> &[u32] {
        &self.tables[at..at + 256]
    }

    /// Build a group's pair table: [`pair_entry`] for each value of the next
    /// [`PAIR_BITS`] bits.
    fn pair_table(&mut self, group: &mut Group) {
        let at = self.pairs.len();
        let red = &self.tables[group.at[1]..group.at[1] + 256];
        let blue = &self.tables[group.at[2]..group.at[2] + 256];
        self.pairs.extend((0..PAIR_SIZE as u32).map(|i| pair_entry(red, blue, i)));
        group.pairs = at;
    }

    /// Read one prefix code over `size` symbols into the arena.
    fn code(&mut self, size: usize) -> Result<usize> {
        self.lengths.clear();
        self.lengths.resize(size, 0);
        if self.bits.read(1) == 1 {
            // One or two symbols, each of one bit.
            let two = self.bits.read(1) == 1;
            let first_bits = if self.bits.read(1) == 1 { 8 } else { 1 };
            let first = self.bits.read(first_bits) as usize;
            if first < size {
                self.lengths[first] = 1;
            }
            if two {
                let second = self.bits.read(8) as usize;
                if second < size {
                    self.lengths[second] = 1;
                }
            }
        } else {
            self.code_lengths(size)?;
        }
        self.check()?;
        self.builder
            .build(&self.lengths, &mut self.tables)
            .ok_or(Error::Invalid("VP8L prefix code"))
    }

    /// Read code lengths coded by the code-length code.
    fn code_lengths(&mut self, size: usize) -> Result<()> {
        let count = self.bits.read(4) as usize + 4;
        let mut lengths = [0u8; 19];
        for &symbol in &LENGTH_ORDER[..count] {
            lengths[symbol] = self.bits.read(3) as u8;
        }
        self.small.clear();
        let mut small = std::mem::take(&mut self.small);
        let built = self.builder.build(&lengths, &mut small);
        let result = match built {
            None => Err(Error::Invalid("VP8L code-length code")),
            Some(at) => self.read_lengths(&small, at, size),
        };
        self.small = small;
        result
    }

    /// How many code-length codes to read: enough for every length, unless
    /// the stream gives a count, which may stop the lengths short.
    fn length_codes(&mut self, size: usize) -> Result<usize> {
        if self.bits.read(1) == 0 {
            return Ok(size);
        }
        let width = 2 + 2 * self.bits.read(3);
        let given = 2 + self.bits.read(width) as usize;
        if given > size {
            return Err(Error::Invalid("VP8L code length count"));
        }
        Ok(given)
    }

    /// Read `size` code lengths through the code-length code at
    /// `table[at..]`; lengths the stream stops short of stay zero.
    fn read_lengths(&mut self, table: &[u32], at: usize, size: usize) -> Result<()> {
        let codes = self.length_codes(size)?;
        // What code 16 repeats: the last non-zero length, 8 before any.
        let mut last_nonzero = 8u8;
        let mut written = 0usize;
        for _ in 0..codes {
            if written == size {
                break;
            }
            self.bits.refill();
            let (value, run) = match huffman::read(table, at, &mut self.bits) {
                literal @ 0..=15 => {
                    if literal != 0 {
                        last_nonzero = literal as u8;
                    }
                    (literal as u8, 1)
                }
                16 => (last_nonzero, 3 + self.bits.read(2) as usize),
                17 => (0, 3 + self.bits.read(3) as usize),
                _ => (0, 11 + self.bits.read(7) as usize),
            };
            if written + run > size {
                return Err(Error::Invalid("VP8L code length repeat"));
            }
            self.lengths[written..written + run].fill(value);
            written += run;
        }
        Ok(())
    }

    /// Decode `total` coded pixels into `out`, `width` a row. `flush` hears
    /// how many rows are complete each time a row completes. With
    /// `END_EACH`, a code that starts past the end of the input fails, and
    /// without it a row that ends there does, once `flush` has heard of it.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn pixels<C: Coded + ?Sized, const END_EACH: bool>(
        &mut self,
        out: &mut C,
        total: usize,
        width: usize,
        groups: &[Group],
        meta: Option<&Meta<'_>>,
        cache_bits: u32,
        flush: &mut impl FnMut(&C, usize),
    ) -> Result<()> {
        // The reader works from a copy in locals, written back once.
        let mut bits = self.bits;
        let result = match meta {
            Some(_) => self.pixels_in::<C, true, END_EACH>(&mut bits, out, total, width, groups, meta, cache_bits, flush),
            None => self.pixels_in::<C, false, END_EACH>(&mut bits, out, total, width, groups, meta, cache_bits, flush),
        };
        self.bits = bits;
        result
    }

    /// [`Stream::pixels`], with `META` saying whether a meta image picks the
    /// groups; without one the single group never changes.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn pixels_in<C: Coded + ?Sized, const META: bool, const END_EACH: bool>(
        &self,
        bits: &mut Bits<'a>,
        out: &mut C,
        total: usize,
        width: usize,
        groups: &[Group],
        meta: Option<&Meta<'_>>,
        cache_bits: u32,
        flush: &mut impl FnMut(&C, usize),
    ) -> Result<()> {
        let mut cache = vec![0u32; if cache_bits > 0 { 1 << cache_bits } else { 0 }];
        let cache_shift = 32 - cache_bits;
        let group_at = |col: usize, row: usize| match meta {
            Some(m) => groups[usize::from(m.index[(row >> m.bits) * m.per_row + (col >> m.bits)])],
            None => groups[0],
        };
        let block_bits = meta.map_or(0, |m| m.bits);
        let tables = &self.tables[..];
        let root = |at: usize| -> &[u32; 256] { tables[at..at + 256].try_into().unwrap() };
        let pair_arena = &self.pairs[..];
        let no_pairs = [0u32; PAIR_SIZE];
        let pair = |g: &Group| -> &[u32; PAIR_SIZE] {
            match pair_arena.get(g.pairs..g.pairs.wrapping_add(PAIR_SIZE)) {
                Some(t) => t.try_into().unwrap(),
                None => &no_pairs,
            }
        };
        let load = |col: usize, row: usize| {
            let g = group_at(col, row);
            (g, root(g.at[0]), root(g.at[1]), root(g.at[2]), pair(&g))
        };
        let whole_image = load(0, 0);
        let (mut pos, mut col, mut row) = (0usize, 0usize, 0usize);
        // The bits every pixel taken from the colour cache has.
        let mut hits = u32::MAX;
        while pos < total {
            // A stretch of one row inside one block: every pixel in it has
            // the same group. Literals and cache hits run to its end; a
            // back-reference stops it early.
            let stop_col = if META { (((col >> block_bits) + 1) << block_bits).min(width) } else { width };
            let stop = pos + (stop_col - col);
            let (group, green, red, blue, pairs) = if META { load(col, row) } else { whole_image };
            let mut at = pos;
            let reference = loop {
                if END_EACH && bits.overran() {
                    return Err(Error::Truncated("VP8L stream"));
                }
                bits.refill();
                let code = huffman::read_root(green, tables, group.at[0], bits);
                let argb = if code < LITERALS {
                    match group.settled {
                        Some(settled) => settled | code << 8,
                        None => {
                            let e = pairs[bits.word() as usize & (PAIR_SIZE - 1)];
                            let red_blue = if e != 0 {
                                bits.consume_entry(e, e & 63);
                                (e & 0x00ff_0000) | (e >> 8) & 0xff
                            } else {
                                let red = huffman::read_root(red, tables, group.at[1], bits);
                                let blue = huffman::read_root(blue, tables, group.at[2], bits);
                                red << 16 | blue
                            };
                            let alpha = match group.alpha {
                                Some(alpha) => alpha,
                                None => {
                                    // Green, red and blue may have left too
                                    // few bits for alpha's code.
                                    bits.refill();
                                    huffman::read(tables, group.at[3], bits) << 24
                                }
                            };
                            alpha | red_blue | code << 8
                        }
                    }
                } else if code < LITERALS + LENGTH_CODES {
                    break Some(code);
                } else {
                    // The green alphabet only holds keys the cache has. The
                    // pixel goes back in like any other, which matters only
                    // for a key whose slot was never filled: its zero lands
                    // in slot 0. Encoders use that for transparent black.
                    let argb = cache[(code - LITERALS - LENGTH_CODES) as usize];
                    hits &= argb;
                    argb
                };
                out.put(at, argb);
                if cache_bits > 0 {
                    cache[(argb.wrapping_mul(0x1e35_a7bd) >> cache_shift) as usize] = argb;
                }
                at += 1;
                if at == stop {
                    break None;
                }
            };
            col += at - pos;
            pos = at;
            if col == width {
                if out.strays(hits) {
                    break;
                }
                col = 0;
                row += 1;
                flush(out, row);
                if !END_EACH && bits.overran() {
                    return Err(Error::Truncated("VP8L stream"));
                }
            }
            let Some(code) = reference else {
                continue;
            };
            let length = copy_value(code - LITERALS, bits);
            let symbol = huffman::read(tables, group.at[4], bits);
            let distance = copy_value(symbol, bits);
            let distance = if distance <= NEIGHBOURS.len() {
                let (dx, dy) = NEIGHBOURS[distance - 1];
                (isize::from(dy) * width as isize + isize::from(dx)).max(1) as usize
            } else {
                distance - NEIGHBOURS.len()
            };
            if distance > pos || length > total - pos {
                if bits.overran() {
                    return Err(Error::Truncated("VP8L stream"));
                }
                return Err(Error::Invalid("VP8L back-reference"));
            }
            out.copy(pos, distance, length);
            if cache_bits > 0 {
                for i in pos..pos + length {
                    let argb = out.get(i);
                    cache[(argb.wrapping_mul(0x1e35_a7bd) >> cache_shift) as usize] = argb;
                }
            }
            pos += length;
            col += length;
            if col >= width {
                // Most copies end in the next row; longer ones divide.
                (row, col) = (row + 1, col - width);
                if col >= width {
                    (row, col) = (row + col / width, col % width);
                }
                flush(out, row);
                if !END_EACH && bits.overran() {
                    return Err(Error::Truncated("VP8L stream"));
                }
            }
        }
        // Once more, for a last row that a copy ended.
        out.strays(hits);
        Ok(())
    }
}

/// A length or distance from its prefix symbol and extra bits.
#[inline(always)]
fn copy_value(symbol: u32, bits: &mut Bits<'_>) -> usize {
    if symbol < 4 {
        return symbol as usize + 1;
    }
    let extra = (symbol - 2) >> 1;
    let offset = (2 + (symbol & 1)) << extra;
    (offset + bits.read(extra) + 1) as usize
}

/// Holds coded pixels while the stream is read.
trait Coded {
    /// Whether a pixel from the colour cache could not be stored whole, given
    /// the bits all of them have. The rest always can.
    #[inline(always)]
    fn strays(&mut self, _hits: u32) -> bool {
        false
    }
    /// Store pixel `pos`.
    fn put(&mut self, pos: usize, argb: u32);
    /// Pixel `pos`, once stored.
    fn get(&self, pos: usize) -> u32;
    /// Copy `len` pixels from `dist` back to `pos`, front to back, so a copy
    /// that overlaps itself repeats its start.
    fn copy(&mut self, pos: usize, dist: usize, len: usize);
}

impl Coded for [u32] {
    #[inline(always)]
    fn put(&mut self, pos: usize, argb: u32) {
        self[pos] = argb;
    }

    #[inline(always)]
    fn get(&self, pos: usize) -> u32 {
        self[pos]
    }

    #[inline(always)]
    fn copy(&mut self, pos: usize, dist: usize, len: usize) {
        if dist >= len {
            self.copy_within(pos - dist..pos - dist + len, pos);
        } else {
            for i in pos..pos + len {
                self[i] = self[i - dist];
            }
        }
    }
}

/// Coded pixels kept in the output, `N` bytes each in the output's order:
/// red, green, blue and, for `N = 4`, alpha. With `N = 3` every pixel codes
/// the same `alpha`, but a slot of the colour cache that was never filled gives
/// one with none: when that is not `alpha`, the pixels have `strayed`.
struct Packed<'o, const N: usize> {
    px: &'o mut [[u8; N]],
    alpha: u32,
    strayed: bool,
}

/// An ARGB word as red, green, blue, alpha bytes: the bytes reversed puts
/// red, green and blue in order, one place too high.
#[inline(always)]
fn to_rgba(argb: u32) -> [u8; 4] {
    argb.swap_bytes().rotate_right(8).to_le_bytes()
}

impl<const N: usize> Coded for Packed<'_, N> {
    #[inline(always)]
    fn strays(&mut self, hits: u32) -> bool {
        self.strayed = N == 3 && hits & self.alpha != self.alpha;
        self.strayed
    }

    #[inline(always)]
    fn put(&mut self, pos: usize, argb: u32) {
        self.px[pos] = to_rgba(argb)[..N].try_into().unwrap();
    }

    #[inline(always)]
    fn get(&self, pos: usize) -> u32 {
        let mut bytes = [0u8; 4];
        bytes[..N].copy_from_slice(&self.px[pos]);
        let argb = u32::from_le_bytes(bytes).swap_bytes().rotate_right(8);
        if N == 4 { argb } else { argb | self.alpha }
    }

    #[inline(always)]
    fn copy(&mut self, pos: usize, dist: usize, len: usize) {
        if dist >= len {
            self.px.copy_within(pos - dist..pos - dist + len, pos);
        } else {
            for i in pos..pos + len {
                self.px[i] = self.px[i - dist];
            }
        }
    }
}

/// Write a finished row of ARGB words to `out`.
fn emit(out: &mut Out<'_>, y: usize, argb: &[u32]) {
    match out {
        Out::Rgb(bytes) => write_row::<3>(bytes, y, argb),
        Out::Rgba(bytes) => write_row::<4>(bytes, y, argb),
        Out::Green(bytes) => {
            let w = argb.len();
            for (o, &p) in bytes[y * w..][..w].iter_mut().zip(argb) {
                *o = (p >> 8) as u8;
            }
        }
    }
}

/// Row `y` of ARGB words as `N` interleaved bytes a pixel.
#[inline(never)]
fn write_row<const N: usize>(bytes: &mut [u8], y: usize, argb: &[u32]) {
    let stride = argb.len() * N;
    let (row, _) = bytes[y * stride..][..stride].as_chunks_mut::<N>();
    for (px, &p) in row.iter_mut().zip(argb) {
        *px = to_rgba(p)[..N].try_into().unwrap();
    }
}

/// Undoes the transforms row by row, last applied first.
struct Untransform {
    width: usize,
    transforms: Vec<Transform>,
    row: Vec<u32>,
    spare: Vec<u32>,
    /// The previous row as the predictor produced it.
    top: Vec<u32>,
}

impl Untransform {
    fn new(width: usize, transforms: Vec<Transform>) -> Self {
        let predicted = transforms.iter().find_map(|t| match t {
            Transform::Predictor { row_width, .. } => Some(*row_width),
            _ => None,
        });
        Untransform {
            width,
            transforms,
            row: vec![0; width],
            spare: vec![0; width],
            top: vec![0; predicted.unwrap_or(0)],
        }
    }

    /// Undo row `y`, whose coded pixels `fill` writes at the coded width, and
    /// return the finished row.
    #[inline(never)]
    fn row(&mut self, y: usize, fill: impl FnOnce(&mut [u32])) -> &[u32] {
        let mut w = match self.transforms.iter().find_map(|t| match t {
            Transform::Indexing { bits, row_width, .. } => Some(shrink(*row_width, *bits)),
            _ => None,
        }) {
            Some(packed) => packed,
            None => self.width,
        };
        fill(&mut self.row[..w]);
        for t in self.transforms.iter().rev() {
            match t {
                Transform::Predictor { bits, modes, .. } => {
                    transform::unpredict(*bits, modes, y, &self.top, &mut self.row[..w]);
                    self.top[..w].copy_from_slice(&self.row[..w]);
                }
                Transform::Color { bits, factors, .. } => {
                    transform::uncolor(*bits, factors, y, &mut self.row[..w]);
                }
                Transform::SubtractGreen => transform::add_green(&mut self.row[..w]),
                Transform::Indexing { bits, row_width, colors } => {
                    transform::unindex(*bits, colors, &self.row[..w], &mut self.spare[..*row_width]);
                    std::mem::swap(&mut self.row, &mut self.spare);
                    w = *row_width;
                }
            }
        }
        &self.row[..self.width]
    }

    /// Undo every row of an image whose coded pixels fill `bytes`, `N` bytes
    /// a pixel, writing each finished row over its coded one. With `N = 3`
    /// every coded pixel has the alpha `alpha`.
    fn in_place<const N: usize>(&mut self, bytes: &mut [u8], alpha: u32) {
        let stride = self.width * N;
        if stride == 0 {
            return;
        }
        for (y, line) in bytes.chunks_exact_mut(stride).enumerate() {
            let (line, _) = line.as_chunks_mut::<N>();
            let fill = |r: &mut [u32]| {
                for (w, p) in r.iter_mut().zip(line.iter()) {
                    let a = if N == 4 { u32::from(p[3]) << 24 } else { alpha };
                    *w = a | u32::from(p[0]) << 16 | u32::from(p[1]) << 8 | u32::from(p[2]);
                }
            };
            let finished = self.row(y, fill);
            for (px, &p) in line.iter_mut().zip(finished) {
                *px = to_rgba(p)[..N].try_into().unwrap();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{Channels, decode};

    /// A 4x1 file with a 2-bit colour cache, opaque but for what the cache
    /// gives: a literal, which lands in slot 1, then slot 0, never filled and
    /// so transparent black, then a copy of that pixel, then slot 1. Were the
    /// copied pixel taken for opaque, it would go into slot 1.
    fn a_file_that_reads_an_empty_slot() -> Vec<u8> {
        let mut bits = Vec::new();
        let mut put = |n: u32, value: u32| bits.extend((0..n).map(|i| value >> i & 1));
        put(8, 0x2f);
        put(14, 4 - 1); // width less one
        put(14, 0); // height less one
        put(1, 1); // alpha is used
        put(3, 0);
        put(1, 0); // no transform
        put(1, 1); // a colour cache...
        put(4, 2); // ...of two bits
        put(1, 0); // no meta prefix codes
        // Green, 256 + 24 + 4 symbols: 1, 256 (a copy of one pixel), 280 and
        // 281 (slots 0 and 1) have length 2. The code-length code: 18 is `0`,
        // 0 is `10` and 2 is `11`, first bit first.
        put(1, 0);
        put(4, 5 - 4); // lengths for 17, 18, 0, 1, 2
        for len in [0, 1, 2, 0, 2] {
            put(3, len);
        }
        put(1, 0); // every symbol
        put(2, 0b01); // 0
        put(2, 0b11); // 1
        for zeros in [138, 116] {
            put(1, 0);
            put(7, zeros - 11);
        }
        put(2, 0b11); // 256
        put(1, 0);
        put(7, 23 - 11);
        put(4, 0b1111); // 280, 281
        put(4, 0b0101); // 282, 283
        // Red, blue: one symbol, 0. Alpha: 255. Distance: 1, the pixel before.
        for (n, symbol) in [(1, 0), (1, 0), (8, 255), (1, 1)] {
            put(1, 1);
            put(1, 0);
            put(1, u32::from(n == 8));
            put(n, symbol);
        }
        // The literal, slot 0, the copy and slot 1: `00`, `10`, `01`, `11`.
        put(8, 0b11_10_01_00);
        let body: Vec<u8> = bits.chunks(8).map(|b| b.iter().rev().fold(0, |v, &bit| v << 1 | bit as u8)).collect();
        let padded = body.len().next_multiple_of(2);
        let mut file = b"RIFF".to_vec();
        file.extend((12 + padded as u32).to_le_bytes());
        file.extend(b"WEBPVP8L");
        file.extend((body.len() as u32).to_le_bytes());
        file.extend(&body);
        file.resize(20 + padded, 0);
        file
    }

    /// The body of a `VP8L` chunk of `side` pixels a side in 256 groups, one
    /// to each of 16 by 16 blocks of `2^block_bits` pixels a side. A group's
    /// green is its number and takes no bits, like its blue of 0 and alpha
    /// of 255. Red is 0 or 1 in a bit a pixel: `(x ^ y) & 1`.
    fn a_body_of_256_groups(side: u32, block_bits: u32) -> Vec<u8> {
        assert_eq!(side >> block_bits, 16);
        let mut bits: Vec<u8> = Vec::new();
        let mut put = |n: u32, value: u32| bits.extend((0..n).map(|i| (value >> i & 1) as u8));
        // A code of one symbol, in one bit or eight.
        let one = |put: &mut dyn FnMut(u32, u32), symbol: u32| {
            put(2, 0b01);
            put(1, u32::from(symbol > 1));
            put(if symbol > 1 { 8 } else { 1 }, symbol);
        };
        put(8, 0x2f);
        put(14, side - 1);
        put(14, side - 1);
        put(4, 0); // no alpha hint, version 0
        put(1, 0); // no transform
        put(1, 0); // no colour cache
        put(1, 1); // meta prefix codes...
        put(3, block_bits - 2); // ...for blocks of this size
        // The image of group numbers, 16 by 16: no colour cache, and a green
        // code of eight bits for each of 256 values. Its code-length code
        // has one bit for a length of 8 and one for a run of zeros.
        put(1, 0);
        put(1, 0);
        put(4, 12 - 4);
        for len in [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1] {
            put(3, len);
        }
        put(1, 0); // every symbol
        // 256 lengths of 8, and the 24 length symbols unused.
        for _ in 0..256 {
            put(1, 0);
        }
        put(1, 1);
        put(7, 24 - 11);
        for _ in 0..4 {
            one(&mut put, 0);
        }
        for group in 0..256u32 {
            // A code goes in from its highest bit.
            put(8, group.reverse_bits() >> 24);
        }
        // The groups: green, red, blue, alpha and distance.
        for group in 0..256 {
            one(&mut put, group);
            put(2, 0b11); // two symbols, of one bit each...
            put(1, 0);
            put(1, 0); // ...0...
            put(8, 1); // ...and 1
            one(&mut put, 0);
            one(&mut put, 255);
            one(&mut put, 0);
        }
        for y in 0..side {
            for x in 0..side {
                put(1, (x ^ y) & 1);
            }
        }
        bits.chunks(8).map(|b| b.iter().rev().fold(0, |v, &bit| v << 1 | bit)).collect()
    }

    /// An image of many groups and few pixels is decoded without a pair table
    /// for each group, and one with pixels enough with them, to the same
    /// pixels.
    #[test]
    fn groups_of_few_pixels_get_no_pair_tables() {
        for (side, block_bits, tables) in [(64u32, 2, 0), (512, 5, 256)] {
            let body = a_body_of_256_groups(side, block_bits);
            let (w, h, _) = super::header(&body).unwrap();
            assert_eq!((w, h), (side, side));
            let n = (side * side) as usize;
            let mut rgba = vec![0u8; 4 * n];
            let mut stream = super::Stream::new(&body[5..], false);
            stream.image(side as usize, side as usize, crate::Out::Rgba(&mut rgba)).unwrap();
            assert_eq!(stream.pairs.len(), tables * super::PAIR_SIZE, "{side} pixels a side");
            let mut rgb = vec![0u8; 3 * n];
            super::decode(&body, crate::Out::Rgb(&mut rgb)).unwrap();
            for (i, (px, opaque)) in rgba.as_chunks::<4>().0.iter().zip(rgb.as_chunks::<3>().0).enumerate() {
                let (x, y) = (i as u32 % side, i as u32 / side);
                let group = (y >> block_bits) * 16 + (x >> block_bits);
                assert_eq!(*px, [((x ^ y) & 1) as u8, group as u8, 0, 255], "{side} pixels a side, at ({x}, {y})");
                assert_eq!(px[..3], opaque[..]);
            }
        }
    }

    /// The bits of an alpha chunk's stream of `h` rows of three palette
    /// indices, 0 to 3, and the plane it holds. The palette has a colour more
    /// than an index of four bits counts, and index `i` in it has `i + 1` for
    /// its green, the alpha.
    fn an_alpha_stream(h: usize) -> (Vec<u8>, Vec<u8>) {
        let mut bits: Vec<u8> = Vec::new();
        let mut put = |n: u32, value: u32| bits.extend((0..n).map(|i| (value >> i & 1) as u8));
        // A code of one symbol, in eight bits or, for 0 and 1, one.
        let one = |put: &mut dyn FnMut(u32, u32), wide: bool, symbol: u32| {
            put(2, 0b01);
            put(1, u32::from(wide));
            put(if wide { 8 } else { 1 }, symbol);
        };
        put(1, 1); // a transform...
        put(2, 3); // ...the palette...
        put(8, 17 - 1); // ...of 17 colours, each a step of green on
        put(1, 0);
        for step in [1, 0, 0, 0, 0] {
            one(&mut put, false, step);
        }
        put(1, 0); // no more transforms
        put(1, 0); // no colour cache
        put(1, 0); // no meta prefix codes
        // Green: 0 to 3 of two bits each, by a code-length code of one bit
        // for a length of 2, `0`, and one for a run of zeros, `1`.
        put(1, 0);
        put(4, 5 - 4); // lengths for 17, 18, 0, 1, 2
        for len in [0, 1, 0, 0, 1] {
            put(3, len);
        }
        put(1, 0); // every symbol
        put(4, 0);
        for _ in 0..2 {
            put(1, 1);
            put(7, 138 - 11);
        }
        // Red, blue, alpha and distance. The wide ones make the bits before
        // the indices odd in number, so that a byte can end inside an index.
        for wide in [false, false, false, true] {
            one(&mut put, wide, 0);
        }
        let mut want = Vec::new();
        for i in 0..3 * h {
            // The last index has a zero for its last bit, which is what the
            // bits past the end read as.
            let index = if i == 3 * h - 1 { 2 } else { (i * i / 5) as u32 % 4 };
            put(1, index >> 1);
            put(1, index & 1);
            want.push(index as u8 + 1);
        }
        (bits, want)
    }

    /// A stream of palette indices for an alpha plane may end inside its last
    /// index, and its last row is written all the same. One that ends before
    /// it, or any other stream that is read past its end, fails.
    #[test]
    fn an_alpha_stream_may_end_inside_its_last_index() {
        let packed = |bits: &[u8]| -> Vec<u8> { bits.chunks(8).map(|b| b.iter().rev().fold(0, |v, &bit| v << 1 | bit)).collect() };
        // As many rows as make a byte end before the last bit.
        let (h, bits, want) =
            (40..44).map(|h| (h, an_alpha_stream(h))).find(|(_, (bits, _))| bits.len() % 8 == 1).map(|(h, (b, w))| (h, b, w)).unwrap();
        let decoded = |stream: &[u8]| {
            let mut plane = vec![0; 3 * h];
            super::decode_headerless(stream, 3, h, crate::Out::Green(&mut plane)).map(|()| plane)
        };
        assert_eq!(decoded(&packed(&bits)).unwrap(), want);
        let cut = packed(&bits[..bits.len() - 1]);
        assert_eq!(cut.len(), bits.len() / 8);
        assert_eq!(decoded(&cut).unwrap(), want);
        assert!(decoded(&cut[..cut.len() - 1]).is_err());
    }

    /// Where the codes end, so does the decode, and the rows after it are
    /// left as they were.
    #[test]
    fn no_row_is_decoded_past_the_end_of_the_codes() {
        let whole = a_body_of_256_groups(512, 5);
        let (n, row) = (3 * 512 * 512, 3 * 512);
        let mut want = vec![0; n];
        super::decode(&whole, crate::Out::Rgb(&mut want)).unwrap();
        // A bit a pixel, and the last 256 rows cut off.
        let cut = &whole[..whole.len() - 256 * 512 / 8];
        let mut out = vec![7; n];
        assert!(super::decode(cut, crate::Out::Rgb(&mut out)).is_err());
        let rows = out.chunks_exact(row).take_while(|r| r.iter().any(|&b| b != 7)).count();
        assert!((256..260).contains(&rows), "{rows} rows of 512 were written");
        assert_eq!(out[..256 * row], want[..256 * row]);
    }

    /// RGB output keeps no alpha while it decodes, and is the RGBA output
    /// without it all the same.
    #[test]
    fn rgb_of_a_file_that_reads_an_empty_cache_slot() {
        let file = a_file_that_reads_an_empty_slot();
        let (_, rgba) = decode(&file, Channels::Rgba).unwrap();
        assert_eq!(rgba, [0, 1, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 255]);
        let (_, rgb) = decode(&file, Channels::Rgb).unwrap();
        assert_eq!(rgb, [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0]);
    }
}
}
