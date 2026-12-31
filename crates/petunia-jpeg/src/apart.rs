// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! A sequential scan without restart markers, decoded on several threads.
//!
//! A block can only be decoded from its first bit, and nothing in such a scan
//! says where that is. So its coded data is cut into parts, and each part is
//! decoded from its first bit as if an MCU started there. A decode from a wrong
//! bit falls into step with the true codes within some tens or hundreds of
//! bytes. The decode of the part before then runs on until one of its blocks
//! ends where one of the next part's does, at the same block of the MCU. From
//! there on both would read the same codes, so the blocks are the scan's own
//! however it was cut.
//!
//! The parts keep their blocks' coefficients. Once the parts are joined, bands
//! of MCU rows are transformed and converted on the threads, as the rows of a
//! progressive frame are.
//!
//! Whatever this cannot take, damaged data above all, is left to the plain
//! decode, so both make the same pixels of any stream.

use petunia_kernels::pool::{Grain, for_range_into};

use crate::decode::{BlockPlace, Convert, Geometry, Planes, Room, Sink, component, places};
use crate::huffman::HuffTable;
use crate::markers::{Frame, Scan, State};
use crate::simd::{LOWER_ROWS, Quantiser, RIGHT_COLUMNS};
use crate::unstuffed::{BLOCK_BYTES, End, ReadHead, Tables, coded_block, unstuff};
use crate::Error;

/// How the coded data is cut.
#[derive(Clone, Copy)]
pub(crate) struct Cut {
    /// The fewest coded bytes of a part.
    bytes: usize,
    /// The blocks a part aims at, at the most. A larger frame is decoded in
    /// rounds.
    blocks: usize,
    /// The MCU rows a round holds at the least.
    rows: usize,
}

impl Cut {
    /// Parts of several times what a decode from a wrong bit reads before it
    /// falls into step, so that little is decoded twice, whose coefficients
    /// take about a megabyte. A round of a frame whose chroma is smoothed down
    /// the rows decodes the last two rows of the one before again. A fuzzer's
    /// frames are small, and cut into parts as small.
    pub(crate) const USUAL: Cut =
        if cfg!(fuzzing) { Cut { bytes: 48, blocks: 64, rows: 3 } } else { Cut { bytes: 4 << 10, blocks: 8 << 10, rows: 16 } };
}

/// The most blocks an MCU holds (T.81 B.2.3).
const PLACES: usize = 10;

/// The most parts a thread keeps for its next decode, as their buffers would
/// cost more to map again, and the most blocks those have room for, 4 MB.
const KEPT_PARTS: usize = 64;
const KEPT_BLOCKS: usize = 1 << 15;

thread_local! {
    static KEPT: std::cell::RefCell<Vec<Part>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Decode the frame into `sink` on up to `threads` threads. `false` when the
/// scan is not one to cut, or not to its end. Rows of `sink` may be written
/// then, and the plain decode has to make them all.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run(
    data: &[u8],
    entropy: usize,
    st: &State,
    frame: &Frame,
    scan: &Scan,
    convert: Convert,
    sink: &mut Sink<'_>,
    threads: usize,
    by: Cut,
) -> Result<bool, Error> {
    let g = Geometry::new(frame)?;
    let coded = data.len().saturating_sub(entropy);
    if threads < 2 || coded < 2 * by.bytes || !crate::decode::sequential_scan(scan) {
        return Ok(false);
    }
    let Some(layout) = Layout::new(st, frame, scan, &g)? else { return Ok(false) };
    let quant = scan_quantisers(st, frame)?;
    let output = Output { frame, g: &g, places: places(scan, &g), convert, quant };
    let planes = Planes::new(frame, &g, convert, sink.x0, sink.x1, sink.shift);
    let (first, last) = (planes.first_mcu_row(sink.y0), planes.mcu_rows_for(sink.y1));
    let (step, smoothed) = (planes.mcu_h(), planes.smoothed());
    drop(planes);
    // A band whose chroma is smoothed transforms a row of it on either side,
    // which fewer rows than two of its own are not worth.
    let least = if smoothed { 2 } else { 1 };

    // Where the next round starts, the MCU row there, and the first row of
    // `sink` not made.
    let mut start = Start { at: entropy, bit: 0, pred: [0; 4] };
    let (mut row, mut y) = (0, sink.y0);
    while y < sink.y1 {
        let Some(blocks) = layout.decode(data, &start, last - row, g.mcuy - row, threads, by) else { return Ok(false) };
        let end = row + blocks.rows();
        // The last row held is smoothed with the one after it.
        let made = if end == last { sink.y1 } else { (end - usize::from(smoothed)) * step }.min(sink.y1);
        if made > y {
            if !output.bands(&blocks, row, &mut sink.between(y, made), (step, least), threads)? {
                return Ok(false);
            }
            y = made;
        }
        let next = if end == last { end } else { end.saturating_sub(2 * usize::from(smoothed)).max(row) };
        if y < sink.y1 && next == row {
            return Ok(false);
        }
        start = blocks.start(next - row);
        row = next;
        // The rows before the window only had to be read.
        debug_assert!(row <= first || y > sink.y0 || made <= sink.y0);
    }
    Ok(true)
}

/// Each component's quantiser, for blocks whose DC coefficient is as coded.
fn scan_quantisers(st: &State, frame: &Frame) -> Result<Vec<Quantiser>, Error> {
    frame
        .comps
        .iter()
        .map(|c| {
            let q = st.qt[usize::from(c.tq)].ok_or(Error::Corrupt("missing quantisation table"))?;
            Ok(Quantiser::coded(&q.map(i32::from)))
        })
        .collect()
}

/// A place in the scan, `bit` bits into the coded data from byte `at` on, its
/// stuffed bytes left out, where a row of MCUs starts.
#[derive(Clone, Copy)]
struct Start {
    at: usize,
    bit: usize,
    /// Per component, the DC value the row's first difference adds to.
    pred: [i32; 4],
}

/// What a scan's blocks decode with.
struct Layout<'a> {
    /// Per block of an MCU, its component's tables and the component.
    places: Vec<(Tables<'a>, u8)>,
    /// Whether every block reads the same tables. A decode cannot tell which
    /// block of the MCU it is at then, and need not.
    alike: bool,
    mcux: usize,
}

/// A decoded block.
#[derive(Clone, Copy)]
struct Mark {
    /// The bit of the part it starts at.
    bit: u32,
    /// The sum of its DC difference and those of the blocks whole MCUs before
    /// it in the part.
    sum: i32,
    /// 64 times the index of its coefficients, plus the bitwise OR of the
    /// natural indices of its AC ones. 0 for a block with none, which keeps no
    /// coefficients.
    at: u32,
}

/// The blocks met from the start of a part of the coded data.
#[derive(Default)]
struct Part {
    marks: Vec<Mark>,
    /// The coefficients of the blocks with AC ones, in natural order as coded,
    /// but for the DC ones, which are 0.
    coefs: Vec<[i16; 64]>,
    /// The bit after the last block.
    end: usize,
    /// The part's data without its stuffed bytes, `len` of them, then what an
    /// MCU that starts in them may read of the next part's, or zeros past the
    /// end of the scan.
    bytes: Vec<u8>,
    len: usize,
    /// How many of `bytes` are the scan's, and not zeros past its end.
    held: usize,
    /// Whether the scan's data ends in the part.
    last: bool,
}

impl Part {
    /// Take the coded data `data[from..to]`, and `pad` bytes past it.
    fn copy(&mut self, data: &[u8], from: usize, to: usize, pad: usize) {
        self.marks.clear();
        self.coefs.clear();
        self.end = 0;
        self.bytes.clear();
        self.bytes.resize(to - from + pad, 0);
        let (mut next, mut filled) = (from, 0);
        let end = unstuff(&data[..to], &mut next, &mut self.bytes, &mut filled, to - from);
        self.len = filled;
        self.last = to == data.len() || matches!(end, Some(End::Marker(..)));
        // The copies write past what they fill.
        let want = filled + pad;
        if !self.last {
            let mut next = to;
            unstuff(data, &mut next, &mut self.bytes, &mut filled, want);
        }
        self.held = filled;
        self.bytes[filled..].fill(0);
    }

    /// Decode the block at `cur`, whose tables are `t`, adding its DC difference
    /// to `sum`. `c` is all zero, the spare slot 64 aside, and left so. `false`
    /// for a block the plain decode has to judge, which adds nothing.
    #[inline(always)]
    fn block(&mut self, cur: &mut ReadHead, bytes: &[u8], t: &Tables<'_>, c: &mut [i16; 65], sum: &mut i32) -> bool {
        let bit = cur.pos() as u32;
        let Some((diff, used)) = coded_block(cur, bytes, t, c) else {
            *c = [0; 65];
            return false;
        };
        *sum = sum.wrapping_add(diff);
        let mut at = 0;
        if used != 0 {
            at = (self.coefs.len() as u32) << 6 | used as u32;
            self.coefs.push(*c.first_chunk().expect("65 entries"));
            *c = [0; 65];
        }
        self.marks.push(Mark { bit, sum: *sum, at });
        true
    }

    /// The sum of the DC differences of the part's blocks before block `at` at
    /// a place in the MCU `ahead` blocks after that of `at`, of `blocks` places.
    fn sum(&self, at: usize, ahead: usize, blocks: usize) -> i32 {
        (at + ahead).checked_sub(blocks).map_or(0, |before| self.marks[before].sum)
    }
}

/// Consecutive blocks of the scan that one part holds.
struct Run {
    /// The first one's number, from the round's first block, and its index in
    /// the part.
    first: usize,
    from: usize,
    len: usize,
    part: usize,
}

/// The blocks of consecutive MCU rows.
struct Blocks {
    parts: Vec<Part>,
    runs: Vec<Run>,
    /// Where each row starts, and the one after them.
    starts: Vec<Start>,
    /// Blocks an MCU and a row hold.
    blocks: usize,
    per_row: usize,
}

impl Drop for Blocks {
    fn drop(&mut self) {
        KEPT.with(|kept| {
            let mut kept = kept.borrow_mut();
            let mut held: usize = kept.iter().map(|p| p.coefs.capacity()).sum();
            // Those that hold no data only join two others, and are small.
            for part in self.parts.drain(..).filter(|p| !p.bytes.is_empty()) {
                held += part.coefs.capacity();
                if held > KEPT_BLOCKS || kept.len() == KEPT_PARTS {
                    break;
                }
                kept.push(part);
            }
        });
    }
}

impl Blocks {
    fn rows(&self) -> usize {
        self.starts.len() - 1
    }

    fn start(&self, row: usize) -> Start {
        self.starts[row]
    }

    /// Give `f` the blocks of row `row` in scan order, each with its DC
    /// difference, the bitwise OR of its AC coefficients' natural indices, and
    /// its coefficients when that is not 0.
    #[inline(always)]
    fn row(&self, row: usize, mut f: impl FnMut(i32, usize, Option<&[i16; 64]>)) {
        let (mut at, end) = (row * self.per_row, (row + 1) * self.per_row);
        let mut r = self.runs.partition_point(|r| r.first + r.len <= at);
        while at < end {
            let run = &self.runs[r];
            let part = &self.parts[run.part];
            let from = run.from + at - run.first;
            let n = (run.len - (at - run.first)).min(end - at);
            for (i, m) in (from..).zip(&part.marks[from..from + n]) {
                let before = i.checked_sub(self.blocks).map_or(0, |b| part.marks[b].sum);
                let used = m.at as usize & 63;
                f(m.sum.wrapping_sub(before), used, (used != 0).then(|| &part.coefs[(m.at >> 6) as usize]));
            }
            at += n;
            r += 1;
        }
    }
}

impl<'a> Layout<'a> {
    /// `None` for a scan whose MCUs hold more blocks than the standard allows.
    fn new(st: &'a State, frame: &Frame, scan: &Scan, g: &Geometry) -> Result<Option<Self>, Error> {
        let mut places = Vec::with_capacity(PLACES);
        for s in &scan.comps {
            let (h, v) = g.factors[s.comp];
            let c = component(st, frame, scan, s.comp)?;
            places.extend(std::iter::repeat_n((c.tables, s.comp as u8), h * v));
        }
        let same = |a: &HuffTable, b: &HuffTable| std::ptr::eq(a, b);
        let alike = places.iter().all(|(t, _)| same(t.dc, places[0].0.dc) && same(t.ac, places[0].0.ac));
        Ok((places.len() <= PLACES).then_some(Layout { places, alike, mcux: g.mcux }))
    }

    /// Decode MCU rows from the one at `start` on, on up to `threads` threads:
    /// `rows` of them, or fewer to keep to the blocks of `by`. `left` is how many the frame
    /// has from there. `None` when the parts do not join, as in damaged data.
    fn decode(&self, data: &[u8], start: &Start, rows: usize, left: usize, threads: usize, by: Cut) -> Option<Blocks> {
        let blocks = self.places.len();
        let per_row = self.mcux * blocks;
        // The coded data to read, going by what a row takes on the whole, and
        // an eighth more than that so that the rows are there.
        let from = (start.at + start.bit / 8).min(data.len());
        let coded = data.len() - from;
        let share = |n: usize| (coded as u64 * n as u64 / (left as u64 * per_row as u64).max(1)) as usize;
        let most = (threads * by.blocks).max(by.rows * per_row);
        let want = if rows == left { coded } else { (share(rows * per_row) / 8 * 9 + by.bytes).min(coded) };
        let want = want.min(share(most).max(threads * by.bytes));
        let n = (want / by.bytes).clamp(1, threads);
        // A part starts at a byte of its own, not with the second one of a
        // stuffed pair or among fill bytes.
        let cut = |i: usize| {
            let mut at = if i == 0 { start.at } else { from + want * i / n };
            while i > 0 && at < data.len() && data[at - 1] == 0xFF {
                at += 1;
            }
            at
        };
        let cuts: Vec<usize> = (0..=n).map(cut).collect();
        let pad = blocks * BLOCK_BYTES + 24;
        // A block is marked by its bit in a part's data, which no frame's own
        // blocks carry past what a mark counts.
        if !marks_count(&cuts, pad) {
            return None;
        }
        let mut parts: Vec<Part> = KEPT.with(|k| std::iter::repeat_with(|| k.borrow_mut().pop().unwrap_or_default()).take(n).collect());
        // A part of far more blocks than its share of the data suggests ends
        // early, and the round with it.
        let full = 4 * most.div_ceil(n).max(by.blocks);
        for_range_into(&mut parts, 0, 1, Grain::ONE, threads, |units, parts| {
            for (i, part) in units.zip(parts) {
                part.copy(data, cuts[i], cuts[i + 1], pad);
                let bytes = std::mem::take(&mut part.bytes);
                let bit = if i == 0 { Some(start.bit) } else { None };
                self.part(part, &bytes, bit, full);
                part.bytes = bytes;
            }
        });
        self.join(parts, &cuts, start.pred, rows)
    }

    /// The blocks of whole MCUs of `part`, whose data is `bytes`, until one
    /// starts past its data, or there are `full`. The first starts at `bit`,
    /// or is guessed to start at bit 0.
    fn part(&self, part: &mut Part, bytes: &[u8], bit: Option<usize>, full: usize) {
        #[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
        if crate::simd::bits_available() {
            // SAFETY: the CPU has the features, checked just above.
            #[allow(unsafe_code)]
            return unsafe { self.part_bits(part, bytes, bit, full) };
        }
        self.part_inner(part, bytes, bit, full)
    }

    /// [`Layout::part_inner`] compiled with AVX2, BMI1, BMI2, LZCNT and POPCNT.
    #[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
    fn part_bits(&self, part: &mut Part, bytes: &[u8], bit: Option<usize>, full: usize) {
        self.part_inner(part, bytes, bit, full)
    }

    /// The body of [`Layout::part`]. A guessed decode that meets what no block
    /// starts with begins again a bit further on.
    #[inline(always)]
    fn part_inner(&self, part: &mut Part, bytes: &[u8], bit: Option<usize>, full: usize) {
        let to = 8 * part.len;
        let mut cur = ReadHead::at(bytes, bit.unwrap_or(0));
        let mut sums = [0i32; PLACES];
        let mut c = [0i16; 65];
        // An MCU that starts in the part's data reads at most the bytes past it
        // that the copy has.
        'part: while cur.pos() < to && part.marks.len() < full {
            for (sum, (t, _)) in sums.iter_mut().zip(&self.places) {
                let at = cur.pos();
                if part.block(&mut cur, bytes, t, &mut c, sum) {
                    continue;
                }
                // The bits that fill up the scan's last byte are no block.
                if bit.is_some() || at + 8 > to {
                    part.end = at;
                    return;
                }
                part.marks.clear();
                part.coefs.clear();
                sums = [0; PLACES];
                cur = ReadHead::at(bytes, at + 1);
                continue 'part;
            }
        }
        part.end = cur.pos();
    }

    /// Join the parts, cut at `cuts`, into at most `rows` MCU rows, the DC
    /// values before the first being `pred`.
    fn join(&self, mut parts: Vec<Part>, cuts: &[usize], pred: [i32; 4], rows: usize) -> Option<Blocks> {
        let blocks = self.places.len();
        let per_row = self.mcux * blocks;
        let n = parts.len();
        let mut joined = Joined {
            layout: self,
            pred,
            sums: [0; PLACES],
            met: 0,
            most: rows * per_row,
            over: false,
            runs: Vec::with_capacity(2 * n),
            starts: Vec::with_capacity(rows + 1),
        };
        let mut c = [0i16; 65];
        // The block of part `i` that comes next.
        let mut from = 0;
        for i in 0..n {
            joined.add(&parts[i], i, from, cuts[i]);
            let part = &parts[i];
            let (reached, ended) = (part.end >= 8 * part.len, joined.met == joined.most);
            if joined.over || (part.last && !ended) {
                return None;
            }
            if ended || !reached || i + 1 == n {
                break;
            }
            // Run on, in the next part's data, until a block starts where one of
            // that part's does.
            let next = &parts[i + 1];
            // A round starts in a part of the one before, and its first part is
            // cut by the bytes as coded. Where most of them are stuffed, it can
            // hold fewer bits than the round starts at, and even the next part
            // can end before that.
            let past = part.end - 8 * part.len;
            if past >= 8 * next.len {
                return None;
            }
            let mut cur = ReadHead::at(&next.bytes, past);
            let mut between = Part::default();
            let mut sums = [0i32; PLACES];
            from = 0;
            loop {
                let bit = cur.pos();
                let place = (joined.met + between.marks.len()) % blocks;
                from += next.marks.get(from..)?.iter().position(|m| m.bit as usize >= bit)?;
                if next.marks[from].bit as usize == bit && (self.alike || from % blocks == place) {
                    break;
                }
                if bit >= 8 * next.len || !between.block(&mut cur, &next.bytes, &self.places[place].0, &mut c, &mut sums[place]) {
                    return None;
                }
            }
            if !between.marks.is_empty() {
                between.end = cur.pos();
                between.held = next.held;
                joined.add(&between, parts.len(), 0, cuts[i + 1]);
                parts.push(between);
            }
        }
        let Joined { runs, mut starts, met, .. } = joined;
        starts.truncate(met / per_row + 1);
        (met >= per_row).then_some(Blocks { parts, runs, starts, blocks, per_row })
    }
}

/// Whether a [`Mark`] can count every bit of each part cut at `cuts`, with
/// the `pad` bytes it reads past its own. A round of a frame's blocks takes
/// far fewer bytes; data cut longer is not those blocks, and is left to the
/// plain decode.
fn marks_count(cuts: &[usize], pad: usize) -> bool {
    let most = u32::MAX as usize / 8;
    cuts.windows(2).all(|cut| cut[1].saturating_sub(cut[0]).saturating_add(pad) <= most)
}

/// The parts joined so far.
struct Joined<'l, 'a> {
    layout: &'l Layout<'a>,
    pred: [i32; 4],
    /// Per place in the MCU, the sum of the DC differences so far.
    sums: [i32; PLACES],
    /// Blocks so far, and the most to take.
    met: usize,
    most: usize,
    /// Whether the last of those ends past the scan's data.
    over: bool,
    runs: Vec<Run>,
    starts: Vec<Start>,
}

impl Joined<'_, '_> {
    /// Add the blocks of `part` from `from` on, which is number `index` and
    /// whose bits count from byte `at` of the data.
    fn add(&mut self, part: &Part, index: usize, from: usize, at: usize) {
        let places = &self.layout.places;
        let blocks = places.len();
        let per_row = self.layout.mcux * blocks;
        let first = self.met;
        let len = (part.marks.len() - from).min(self.most - first);
        // The sums before block `to` of the part.
        let (base, place) = (self.sums, first % blocks);
        let sums = |to: usize| {
            let (mut s, p) = (base, (first + to - from) % blocks);
            for (q, s) in s[..blocks].iter_mut().enumerate() {
                let own = part.sum(to, (q + blocks - p) % blocks, blocks);
                *s = s.wrapping_add(own.wrapping_sub(part.sum(from, (q + blocks - place) % blocks, blocks)));
            }
            s
        };
        // Rows that start in the part, or right after it.
        let mut row = first.next_multiple_of(per_row);
        while row <= first + len {
            let to = from + row - first;
            if row / per_row == self.starts.len() {
                let mut pred = self.pred;
                for ((_, c), s) in places.iter().zip(sums(to)) {
                    let p = &mut pred[usize::from(*c)];
                    *p = p.wrapping_add(s);
                }
                let bit = part.marks.get(to).map_or(part.end, |m| m.bit as usize);
                self.starts.push(Start { at, bit, pred });
            }
            row += per_row;
        }
        if len > 0 {
            self.runs.push(Run { first, from, len, part: index });
            let end = part.marks.get(from + len).map_or(part.end, |m| m.bit as usize);
            self.over = first + len == self.most && end > 8 * part.held;
        }
        self.sums = sums(from + len);
        self.met += len;
    }
}

/// The output stage of a frame, from blocks decoded before.
struct Output<'a> {
    frame: &'a Frame,
    g: &'a Geometry,
    places: Vec<BlockPlace>,
    convert: Convert,
    quant: Vec<Quantiser>,
}

impl Output<'_> {
    /// Make the rows of `sink` from `blocks`, whose first row is MCU row `row`,
    /// in bands of at least `least` MCU rows of `step` output rows on up to
    /// `threads` threads. `false` when a DC value passes 16 bits.
    fn bands(&self, blocks: &Blocks, row: usize, sink: &mut Sink<'_>, (step, least): (usize, usize), threads: usize) -> Result<bool, Error> {
        let (first, last) = (sink.y0 / step, sink.y1.div_ceil(step));
        let n = ((last - first) / least).clamp(1, threads);
        let cuts: Vec<usize> = (1..n).map(|i| (first + (last - first) * i / n) * step).collect();
        let mut bands: Vec<(Sink<'_>, Result<bool, Error>)> = sink.split(&cuts).into_iter().map(|s| (s, Ok(true))).collect();
        for_range_into(&mut bands, 0, 1, Grain::ONE, threads, |_, bands| {
            for (sink, made) in bands {
                *made = self.band(blocks, row, sink);
            }
        });
        bands.into_iter().try_fold(true, |all, (_, made)| Ok(all & made?))
    }

    /// Make the rows of `sink`.
    fn band(&self, held: &Blocks, base: usize, sink: &mut Sink<'_>) -> Result<bool, Error> {
        let g = self.g;
        let mut planes = Planes::new(self.frame, g, self.convert, sink.x0, sink.x1, sink.shift);
        let (first, last, step) = (planes.first_mcu_row(sink.y0), planes.mcu_rows_for(sink.y1), planes.mcu_h());
        planes.start_at(first);
        // Per component, the blocks of an MCU row, one row of blocks after
        // another, and their fills.
        let mut rows: Vec<(Vec<[i16; 64]>, Vec<u64>)> =
            g.factors.iter().map(|&(h, v)| (vec![[0; 64]; h * v * g.mcux], vec![0; h * v * g.mcux])).collect();
        let mut coef_room = Room::new();
        let coef = coef_room.block::<64>();
        let mut fits = true;
        for my in first..last {
            // An MCU row outside the band gives it only what is smoothed down
            // the rows.
            let outside = (my + 1) * step <= sink.y0 || my * step >= sink.y1;
            let mut wanted = [(0, 0); 4];
            for (c, w) in wanted.iter_mut().enumerate().take(g.factors.len()) {
                *w = planes.wanted(c, outside);
            }
            let mut pred = held.start(my - base).pred;
            let (mut mcu, mut place) = (0, 0);
            held.row(my - base, |diff, used, c| {
                let BlockPlace { comp, h, bx, by } = self.places[place];
                let (comp, h, bx, by) = (usize::from(comp), usize::from(h), usize::from(bx), usize::from(by));
                let bx = mcu * h + bx;
                place += 1;
                if place == self.places.len() {
                    (mcu, place) = (mcu + 1, 0);
                }
                pred[comp] = pred[comp].wrapping_add(diff);
                if bx < wanted[comp].0 || bx >= wanted[comp].1 {
                    return;
                }
                let at = by * h * g.mcux + bx;
                let (blocks, fills) = &mut rows[comp];
                let to = &mut blocks[at];
                // A block with no AC coefficient is known by its fill, and what
                // the others held stays.
                if let Some(c) = c {
                    *to = *c;
                }
                to[0] = pred[comp] as i16;
                fits &= i32::from(to[0]) == pred[comp];
                // The transforms ask a fill whether it is empty, and whether it
                // reaches into the lower rows and the right columns.
                let lower = if used & 32 != 0 { LOWER_ROWS } else { 0 };
                let right = if used & 4 != 0 { RIGHT_COLUMNS } else { 0 };
                fills[at] = u64::from(used != 0) << 1 | lower | right;
            });
            for (c, &(h, v)) in g.factors.iter().enumerate() {
                if wanted[c].0 >= wanted[c].1 {
                    continue;
                }
                for by in 0..v {
                    let row = by * h * g.mcux..(by + 1) * h * g.mcux;
                    let (blocks, fills) = &rows[c];
                    planes.transform_row_coded(c, my, by, &blocks[row.clone()], &fills[row], &self.quant[c], coef);
                }
            }
            planes.finish_mcu_row(my, sink);
        }
        Ok(fits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::drawn::{self, Rng, seeds};
    use crate::{Color, Decoder, Options, Window, decode};

    /// The window `win` of `data`, reduced `2^shift` times, as the parts make
    /// it, or `None` when they leave it to the plain decode.
    fn apart(data: &[u8], win: Window, shift: u32, convert: Convert, threads: usize, by: Cut) -> Option<Vec<u8>> {
        let (st, frame, scan, at) = drawn::open(data);
        let row = (win.x1 - win.x0) as usize * convert.channels();
        let mut out = vec![0x55; row * (win.y1 - win.y0) as usize];
        // SAFETY: the decode writes values into the rows and nothing else.
        #[allow(unsafe_code)]
        let bytes = unsafe { decode::as_uninit(&mut out) };
        let mut sink = Sink {
            rows: decode::Rows::Strided { out: bytes, stride: row },
            x0: win.x0 as usize,
            x1: win.x1 as usize,
            y0: win.y0 as usize,
            y1: win.y1 as usize,
            shift,
        };
        run(data, at, &st, &frame, &scan, convert, &mut sink, threads, by).unwrap().then_some(out)
    }

    fn below(r: &mut Rng, n: u32) -> u32 {
        r.below(n as usize) as u32
    }

    /// Coded bits, a 0 byte stuffed after each of 0xFF.
    #[derive(Default)]
    struct Bits {
        bytes: Vec<u8>,
        held: u8,
        n: u32,
    }

    impl Bits {
        fn put(&mut self, bits: u32, n: u32) {
            for i in (0..n).rev() {
                self.held = self.held << 1 | (bits >> i & 1) as u8;
                self.n += 1;
                if self.n.is_multiple_of(8) {
                    self.bytes.push(self.held);
                    if self.held == 0xFF {
                        self.bytes.push(0);
                    }
                }
            }
        }
    }

    /// Rows whose coded bytes are mostly 0xFF, each with a stuffed one after
    /// it, and then blank rows. The second round starts so far into its first
    /// part, as decoded, that neither that part nor the next reaches the place.
    #[test]
    fn a_round_that_starts_past_its_first_two_parts_is_left_to_the_plain_decode() {
        const ROW: usize = 2;
        let (threads, by) = (8, Cut { bytes: 1 << 10, blocks: 1 << 10, rows: 3 });
        let mut coded = Bits::default();
        let mut blocks = 0;
        while coded.bytes.len() < 160_000 || blocks % ROW != 0 {
            // A DC difference of 0, and 63 coefficients of 1023, whose codes and
            // magnitudes hold one 0 bit in 26.
            coded.put(0, 1);
            for _ in 0..63 {
                coded.put(0xFFFE, 16);
                coded.put(0x3FF, 10);
            }
            blocks += 1;
        }
        let all = (threads * by.blocks * 31 / 30).next_multiple_of(ROW);
        for _ in blocks..all {
            coded.put(0, 2);
        }
        while !coded.n.is_multiple_of(8) {
            coded.put(1, 1);
        }
        let (width, height) = ((ROW * 8) as u16, (all / ROW * 8) as u16);
        let mut data = vec![0xFF, 0xD8, 0xFF, 0xDB, 0, 67, 0];
        data.extend([1; 64]);
        data.extend([0xFF, 0xC0, 0, 11, 8]);
        data.extend(height.to_be_bytes());
        data.extend(width.to_be_bytes());
        data.extend([1, 1, 0x11, 0]);
        // One DC code, of one bit. An AC code of each length, one bit for the
        // end of a block and sixteen for the coefficients above. Those between
        // are not used, and take a guessed decode that meets one out of step.
        data.extend([0xFF, 0xC4, 0, 20, 0, 1]);
        data.extend([0; 16]);
        data.extend([0xFF, 0xC4, 0, 35, 0x10]);
        data.extend([1; 16]);
        data.push(0);
        data.extend((1..15).map(|run| run << 4 | 1));
        data.push(0x0A);
        data.extend([0xFF, 0xDA, 0, 8, 1, 1, 0, 0, 63, 0]);
        data.extend(coded.bytes);
        data.extend([0xFF, 0xD9]);

        let win = Window { x0: 0, y0: 0, x1: width.into(), y1: height.into() };
        assert_eq!(apart(&data, win, 0, Convert::Gray, threads, by), None, "the rounds have to meet the case");
        let opts = Options { color: Color::Luma, ..Options::default() };
        let one = decode(&data, &opts).unwrap();
        let many = Decoder::new(&data).with_threads(threads).decode(&opts).unwrap();
        assert!(one == many);
    }

    /// A part of half a gibibyte has more bits than a mark counts in 32, and
    /// is not decoded as one.
    #[test]
    fn a_part_of_more_bits_than_a_mark_counts_is_refused() {
        let pad = PLACES * BLOCK_BYTES + 24;
        let most = (1usize << 29) - 1;
        assert!(marks_count(&[7, 7 + most - pad], pad));
        assert!(!marks_count(&[7, 8 + most - pad], pad));
        assert!(!marks_count(&[0, 4 << 10, (4 << 10) + (1 << 29), (8 << 10) + (1 << 29)], pad));
        assert!(marks_count(&[0, 4 << 10, 8 << 10], pad));
        assert!(!marks_count(&[0, usize::MAX], pad));
    }

    /// Frames cut short or damaged, decoded in parts and then, where the
    /// parts give up, by the plain decode into the same rows, as a decode on
    /// several threads does. The rows are the plain decode's alone, whatever
    /// the parts wrote before they gave up, and so is the error.
    #[test]
    fn rows_the_parts_gave_up_on_are_the_plain_decodes() {
        let (mut gave_up, mut wrote) = (0, 0);
        for seed in seeds(300, 2) {
            let mut r = Rng::new(seed ^ 0x9E37_79B9);
            let blocks = r.of(&[300, 1500, 4000]);
            let mut d = drawn::sequential(&mut r, blocks, 0, true);
            if r.one_in(4) {
                d.damage(&mut r);
            } else {
                // Anywhere in the coded data, and often in its last blocks.
                let n = d.data.len() - 2;
                let cut = r.of(&[4, 300, n - d.coded]);
                d.data.truncate(n - r.below(cut.min(n - d.coded)));
                if r.one_in(2) {
                    d.data.extend([0xFF, 0xD9]);
                }
            }
            let (st, frame, scan, at) = drawn::open(&d.data);
            let convert = if frame.comps.len() == 1 { Convert::Gray } else { Convert::Interleave };
            let (w, h) = (frame.width as usize, frame.height as usize);
            let row = w * convert.channels();
            let by = Cut { bytes: r.of(&[64, 300, 1000]), blocks: r.of(&[20, 200, 8000]), rows: r.of(&[3, 5, 16]) };
            let threads = r.of(&[2, 3, 8]);
            let decode = |parts: bool, fill: u8| {
                let mut out = vec![fill; row * h];
                // SAFETY: the decode writes values into the rows and nothing else.
                #[allow(unsafe_code)]
                let bytes = unsafe { decode::as_uninit(&mut out) };
                let mut sink = Sink { rows: decode::Rows::Strided { out: bytes, stride: row }, x0: 0, x1: w, y0: 0, y1: h, shift: 0 };
                let mut in_parts = false;
                if parts {
                    in_parts = run(&d.data, at, &st, &frame, &scan, convert, &mut sink, threads, by).unwrap();
                }
                let plain = if in_parts {
                    Ok(())
                } else {
                    decode::Sequential::new(&d.data, at, &st, &frame, &scan, convert, false, &sink).and_then(|mut s| s.run(&mut sink))
                };
                (plain, out, in_parts)
            };
            let (want, plain, _) = decode(false, 0xAA);
            let (got, both, in_parts) = decode(true, 0x55);
            assert_eq!(got.is_ok(), want.is_ok(), "seed {seed}");
            if want.is_ok() {
                assert!(both == plain, "seed {seed}: {w}x{h} on {threads} threads");
            }
            if !in_parts {
                gave_up += 1;
                // Whether the parts had written a row by then.
                let mut tried = vec![0x55; row * h];
                // SAFETY: as above.
                #[allow(unsafe_code)]
                let bytes = unsafe { decode::as_uninit(&mut tried) };
                let mut sink = Sink { rows: decode::Rows::Strided { out: bytes, stride: row }, x0: 0, x1: w, y0: 0, y1: h, shift: 0 };
                let _ = run(&d.data, at, &st, &frame, &scan, convert, &mut sink, threads, by);
                wrote += u32::from(tried.iter().any(|&b| b != 0x55));
            }
        }
        // Miri runs two of the frames, too few to say how many gave up.
        assert!(cfg!(miri) || (gave_up >= 50 && wrote >= 10), "the parts gave up on {gave_up} frames, after rows of {wrote}");
    }

    /// Whether frames of drawn blocks decode to the plain decode's pixels in
    /// parts however they are cut, whole and in windows, at each scale. Most
    /// have to decode in parts for that to say anything.
    #[test]
    fn a_frame_in_parts_is_the_plain_decode() {
        let (mut done, mut all) = (0, 0);
        for seed in seeds(400, 2) {
            let mut r = Rng::new(seed);
            let blocks = r.of(&[40, 300, 1500, 4000]);
            // Now and then a frame with blocks no encoder makes.
            let sound = !r.one_in(6);
            let mut d = drawn::sequential(&mut r, blocks, 0, sound);
            let whole = match r.below(8) {
                0 => {
                    // Often in the last block, which is all there but for bits.
                    let n = d.data.len() - 2;
                    let cut = r.of(&[4, n - d.coded]);
                    d.data.truncate(n - r.below(cut.min(n - d.coded)));
                    false
                }
                1 => {
                    d.damage(&mut r);
                    false
                }
                _ => sound,
            };
            let opts = Options { color: Color::Components, ..Options::default() };
            let frame = drawn::open(&d.data).1;
            let (opts, convert) = match frame.comps.len() {
                1 => (Options { color: Color::Luma, ..opts }, Convert::Gray),
                _ => (opts, Convert::Interleave),
            };
            for _ in 0..4 {
                let shift = r.of(&[0, 0, 0, 1, 2, 3]);
                let (w, h) = (frame.width.div_ceil(1 << shift), frame.height.div_ceil(1 << shift));
                let win = if r.one_in(3) {
                    Window { x0: 0, y0: 0, x1: w, y1: h }
                } else {
                    let (x0, y0) = (below(&mut r, w), below(&mut r, h));
                    Window { x0, y0, x1: x0 + 1 + below(&mut r, w - x0), y1: y0 + 1 + below(&mut r, h - y0) }
                };
                let by = Cut { bytes: r.of(&[64, 300, 1000]), blocks: r.of(&[20, 200, 8000]), rows: r.of(&[3, 5, 16]) };
                let threads = r.of(&[2, 3, 8]);
                let row = (win.x1 - win.x0) as usize * convert.channels();
                let mut want = vec![0xAA; row * (win.y1 - win.y0) as usize];
                let plain = Decoder::new(&d.data).with_scale(shift).decode_window(&opts, win, &mut want, row);
                let got = apart(&d.data, win, shift, convert, threads, by);
                all += u32::from(whole);
                if let Some(got) = got {
                    done += u32::from(whole);
                    plain.unwrap();
                    assert!(got == want, "seed {seed}: 1/{} of {}x{}, {win:?}, on {threads} threads", 1 << shift, frame.width, frame.height);
                }
            }
        }
        assert!(3 * done >= all, "{done} of {all} sound frames decoded in parts");
    }
}
