// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The inverse 5-3 transform a row at a time (Annex F).
//!
//! [`LevelRows53`] stands for one level's samples without holding them. Its
//! cursors hand them out from any row on, reading the level's bands row by row
//! as they go, so that a stack of levels holds a few rows of each. A cursor
//! lifts in 32 bits, or in 16 where every sum fits, and the 16-bit one stops
//! with [`Halt::TooWide`] at the first row where it might not.

x86_v3_items! {
use crate::dwt::{high_step_32, low_count, low_step_32};
#[cfg(test)]
use crate::dwt::row_53;

/// A subband as a level reads it, a row at a time and in order: every
/// coefficient at hand, or decoded a row of code-blocks at a time when a
/// reader first reaches the row.
pub(crate) enum Band<'b> {
    Whole(Vec<i32>),
    // Held in place: a tile of small bands has dozens, each an allocation
    // when boxed. The levels holding them are boxed themselves.
    #[allow(clippy::large_enum_variant)]
    Lazy(crate::decode::LazyBand<'b>),
}

impl Band<'_> {
    /// Whether a whole band holds `n` coefficients; a lazy one is sized by
    /// whoever decodes it.
    fn holds(&self, n: usize) -> bool {
        match self {
            Band::Whole(v) => v.len() == n,
            Band::Lazy(_) => true,
        }
    }

    fn reader(&self) -> BandReader<'_> {
        match self {
            Band::Whole(v) => BandReader::Whole(v),
            Band::Lazy(b) => BandReader::Lazy { band: b, stripe: b.stripe(), first: 0, count: 0 },
        }
    }

    fn recycle(self) {
        if let Band::Whole(v) = self {
            crate::recycle::give(v);
        }
    }
}

/// A cursor's view of one band: rows asked for in order.
enum BandReader<'a> {
    Whole(&'a [i32]),
    Lazy { band: &'a crate::decode::LazyBand<'a>, stripe: crate::decode::Stripe, first: usize, count: usize },
}

/// LH's and HH's next rows of code-blocks decoded together when both readers
/// have run out at row `i`, their blocks paired across the two bands.
fn refill_two(lh: &mut BandReader, hh: &mut BandReader, i: usize) -> crate::Result<()> {
    if let (
        BandReader::Lazy { band: ba, stripe: sa, first: fa, count: ca },
        BandReader::Lazy { band: bb, stripe: sb, first: fb, count: cb },
    ) = (lh, hh)
        && !(*fa..*fa + *ca).contains(&i)
        && !(*fb..*fb + *cb).contains(&i)
    {
        [(*fa, *ca), (*fb, *cb)] = crate::decode::LazyBand::rows_at_two(ba, sa, bb, sb, i)?;
    }
    Ok(())
}

impl BandReader<'_> {
    /// Row `i` of the band, `w` samples: where the band or its stripe holds
    /// it, or widened into `spare` from a 16-bit stripe.
    fn row<'s>(&'s mut self, i: usize, w: usize, spare: &'s mut Vec<i32>) -> crate::Result<&'s [i32]> {
        match self {
            BandReader::Whole(v) => Ok(&v[i * w..(i + 1) * w]),
            BandReader::Lazy { band, stripe, first, count } => {
                if !(*first..*first + *count).contains(&i) {
                    (*first, *count) = band.rows_at(i, stripe)?;
                }
                Ok(match stripe {
                    crate::decode::Stripe::Wide(rows) => &rows[(i - *first) * w..(i - *first + 1) * w],
                    crate::decode::Stripe::Narrow(_) => {
                        spare.resize(w, 0);
                        stripe.read(i - *first, spare);
                        spare
                    }
                })
            }
        }
    }
}

/// Where a level's low-pass quarter (its LL) comes from: the coefficients of
/// the lowest resolution, or the level below, run a row at a time.
enum Low53<'b> {
    Plane(Band<'b>),
    Level(Box<LevelRows53<'b>>),
}

/// One level of the inverse 5-3 transform, kept as its three high-pass
/// subbands and the source of its LL, for [`LevelRows53::rows`] to hand out a
/// row at a time. Built on the levels below it, a component's transform runs
/// with no level's samples held whole, and with lazy bands no subband's
/// either.
pub(crate) struct LevelRows53<'b> {
    low: Low53<'b>,
    /// The subbands `[hl, lh, hh]`, as [`Subbands`] sizes them.
    bands: [Band<'b>; 3],
    pub(crate) w: usize,
    pub(crate) h: usize,
    px: usize,
    py: usize,
}

/// Rows of a [`LevelRows53`], in order from the one it started at. Each row is
/// lifted from its halves as [`inverse_level_53`] lifts it, and the column
/// steps run over a ring of the four rows they reach, so a cursor holds four
/// rows of its level (and one cursor of each level below) rather than all of
/// them, and every row comes out as [`inverse_level_53`] would have it.
pub(crate) struct LevelCursor<'a> {
    level: &'a LevelRows53<'a>,
    low: LowCursor<'a>,
    bands: [BandReader<'a>; 3],
    /// Rows of 16-bit stripes widened, for the halves to be read from.
    lo: Vec<i32>,
    hi: Vec<i32>,
    /// A row's low half after its lifting step.
    lifted: Vec<i32>,
    /// Four rows of the level, `stride` samples apart.
    ring: Vec<i32>,
    stride: usize,
    /// The next row step to run.
    t: usize,
    /// The next row to hand out.
    next: usize,
}

/// Where a cursor reads its level's LL rows.
enum LowCursor<'a> {
    Plane(BandReader<'a>),
    Level(Box<LevelCursor<'a>>),
}

impl<'b> LevelRows53<'b> {
    /// The level built from `[ll, hl, lh, hh]`, or the bands back when their
    /// sizes are not the ones [`Subbands`] gives a `w x h` level with origin
    /// parities `px` and `py`, or the level is empty.
    #[allow(clippy::result_large_err)]
    pub(crate) fn new(
        bands: [Band<'b>; 4],
        w: usize,
        h: usize,
        px: usize,
        py: usize,
    ) -> Result<Self, [Band<'b>; 4]> {
        let (lw, lh) = (low_count(w, px), low_count(h, py));
        let sizes = [lw * lh, (w - lw) * lh, lw * (h - lh), (w - lw) * (h - lh)];
        if w == 0 || h == 0 || !bands.iter().zip(sizes).all(|(b, n)| b.holds(n)) {
            return Err(bands);
        }
        let [ll, hl, lh, hh] = bands;
        Ok(LevelRows53 { low: Low53::Plane(ll), bands: [hl, lh, hh], w, h, px, py })
    }

    /// The level whose LL is the level `low`, or both back when the sizes do
    /// not fit, as for [`Self::new`].
    #[allow(clippy::result_large_err)]
    pub(crate) fn above(
        low: LevelRows53<'b>,
        bands: [Band<'b>; 3],
        w: usize,
        h: usize,
        px: usize,
        py: usize,
    ) -> Result<Self, (LevelRows53<'b>, [Band<'b>; 3])> {
        let (lw, lh) = (low_count(w, px), low_count(h, py));
        let (hw, hh) = (w - lw, h - lh);
        let sizes = bands.iter().zip([hw * lh, lw * hh, hw * hh]).all(|(b, n)| b.holds(n));
        if w == 0 || h == 0 || low.w != lw || low.h != lh || !sizes {
            return Err((low, bands));
        }
        Ok(LevelRows53 { low: Low53::Level(Box::new(low)), bands, w, h, px, py })
    }

    /// The level's rows from row `from`. A final row needs the row steps of
    /// the two rows above it and no more, so the cursor starts its steps two
    /// rows up and hands out nothing before `from`; a cursor over the level
    /// below starts at the first LL row those steps read.
    pub(crate) fn rows(&self, from: usize) -> LevelCursor<'_> {
        let t = from.saturating_sub(2);
        // The first low-pass row from `t` on: its parity is the origin's.
        let first_low = t + usize::from(t & 1 != self.py);
        let low = match &self.low {
            Low53::Plane(p) => LowCursor::Plane(p.reader()),
            Low53::Level(l) => LowCursor::Level(Box::new(l.rows(first_low / 2))),
        };
        let bands = [0, 1, 2].map(|k| self.bands[k].reader());
        // Ring rows padded to whole vectors, which the column steps run over;
        // the lanes past the level's width are never handed out.
        let stride = self.w.next_multiple_of(16);
        let (lo, hi, ring) = (Vec::new(), Vec::new(), vec![0; 4 * stride]);
        let lifted = Vec::with_capacity(low_count(self.w, self.px));
        LevelCursor { level: self, low, bands, lo, hi, lifted, ring, stride, t, next: from }
    }

    /// The whole level, as [`inverse_level_53`] gives it, and the subbands
    /// back to [`crate::recycle`].
    pub(crate) fn into_level(self) -> crate::Result<Vec<i32>> {
        let mut out = crate::recycle::overwritten(self.w * self.h);
        let made = {
            let mut rows = self.rows(0);
            out.chunks_exact_mut(self.w).try_for_each(|row| {
                row.copy_from_slice(rows.next_row()?);
                Ok(())
            })
        };
        self.recycle();
        made.map(|()| out)
    }

    /// Whether any band of the level, or of those below, is decoded as its
    /// rows are read.
    pub(crate) fn is_lazy(&self) -> bool {
        let lazy = |b: &Band| matches!(b, Band::Lazy(_));
        self.bands.iter().any(lazy)
            || match &self.low {
                Low53::Plane(p) => lazy(p),
                Low53::Level(l) => l.is_lazy(),
            }
    }

    /// Give the subbands, this level's and those below, back to
    /// [`crate::recycle`].
    pub(crate) fn recycle(self) {
        for band in self.bands {
            band.recycle();
        }
        match self.low {
            Low53::Plane(p) => p.recycle(),
            Low53::Level(l) => l.recycle(),
        }
    }
}

impl LevelCursor<'_> {
    /// The next row of the level; every row past the last is the last.
    pub(crate) fn next_row(&mut self) -> crate::Result<&[i32]> {
        let (w, h) = (self.level.w, self.level.h);
        let y = self.next.min(h - 1);
        self.next += 1;
        // Row `y` is final once the column steps of row `y + 2` have run.
        while self.t <= y + 2 && self.t < h + 2 {
            self.step()?;
        }
        let slot = (y & 3) * self.stride;
        Ok(&self.ring[slot..slot + w])
    }

    /// The row step of row `t`, then the column steps it makes ready. Rows a
    /// cursor started past see the ring's leftovers where they reach above
    /// its first row step, and are never handed out.
    fn step(&mut self) -> crate::Result<()> {
        let level = self.level;
        let (t, w, h, stride) = (self.t, level.w, level.h, self.stride);
        let LevelCursor { low, bands: [hl, lh, hh], lo, hi, lifted, ring, .. } = self;
        if t < h {
            // Row `t` is a low-pass row when its parity matches the origin's:
            // LL and HL, else LH and HH. The halves are read where they lie.
            let i = t / 2;
            let lw = low_count(w, level.px);
            let slot = (t & 3) * stride;
            let out = &mut ring[slot..slot + w];
            if t & 1 == level.py {
                let low = match low {
                    LowCursor::Plane(p) => p.row(i, lw, lo)?,
                    LowCursor::Level(l) => l.next_row()?,
                };
                lift_row_32(low, hl.row(i, w - lw, hi)?, level.px, out, lifted);
            } else {
                refill_two(lh, hh, i)?;
                lift_row_32(lh.row(i, lw, lo)?, hh.row(i, w - lw, hi)?, level.px, out, lifted);
            }
        }
        if h >= 2 {
            ring_steps_53(ring, stride, h, t, level.py);
        } else if t == 0 && level.py != 0 {
            // A single row with an odd origin is high-pass and halves, as a
            // one-sample column does in the 1-D transform.
            ring[..w].iter_mut().for_each(|v| *v /= 2);
        }
        self.t += 1;
        Ok(())
    }
}

/// One row of the inverse 5-3 transform from its halves `lo` and `hi`, written
/// interleaved into `out` as [`row_53`] writes it, the halves left as they
/// are: the low half's lifting step into `lifted`, then the high half's step
/// and the interleave in one pass. Each half's neighbours past its ends are
/// its end samples, as in [`pair_halves`].
fn lift_row_32(lo: &[i32], hi: &[i32], cas: usize, out: &mut [i32], lifted: &mut Vec<i32>) {
    let (nl, nh) = (lo.len(), hi.len());
    if nl + nh < 2 {
        if let Some(&v) = lo.first() {
            out[0] = v;
        } else if let Some(&v) = hi.first() {
            out[0] = v / 2;
        }
        return;
    }
    let (low, high) = (low_step_32, high_step_32);
    let h = |k: usize| hi[k.min(nh - 1)];
    if lifted.len() < nl {
        lifted.resize(nl, 0);
    }
    let lifted = &mut lifted[..nl];
    if cas == 0 {
        // Low `k` reads high `k - 1` and `k`.
        lifted[0] = low(lo[0], hi[0], hi[0]);
        let inner = nh.min(nl);
        lift_low(&lo[1..inner], &hi[..inner], &mut lifted[1..inner]);
        for k in inner.max(1)..nl {
            lifted[k] = low(lo[k], h(k - 1), h(k));
        }
        // High `m` reads low `m` and `m + 1`; past the low half, its last.
        let l = &lifted[..];
        let pairs = &mut out[..2 * nh].as_chunks_mut::<2>().0[..nh];
        let inner = nh.min(nl - 1);
        lift_high::<true>(&hi[..inner], &l[..inner + 1], &mut pairs[..inner]);
        for m in inner..nh {
            let a = l[m];
            pairs[m] = [a, high(hi[m], a, l[(m + 1).min(nl - 1)])];
        }
        if nl > nh {
            out[2 * nh] = l[nh];
        }
    } else {
        // Low `k` reads high `k` and `k + 1`.
        let inner = (nh - 1).min(nl);
        lift_low(&lo[..inner], &hi[..inner + 1], &mut lifted[..inner]);
        for k in inner..nl {
            lifted[k] = low(lo[k], h(k), h(k + 1));
        }
        // High `m` reads low `m - 1` and `m`; past the low half, its last.
        let l = &lifted[..];
        let pairs = &mut out[..2 * nl].as_chunks_mut::<2>().0[..nl];
        pairs[0] = [high(hi[0], l[0], l[0]), l[0]];
        lift_high::<false>(&hi[1..nl], l, &mut pairs[1..]);
        if nh > nl {
            out[2 * nl] = high(hi[nl], l[nl - 1], l[nl - 1]);
        }
    }
}

/// Lanes a chunk of [`lift_low`] and [`lift_high`].
const LIFT: usize = 8;

/// The low-pass step over samples whose neighbours are `hi[k]` and `hi[k + 1]`. The last chunk ends with the row and may
/// overlap the one before it, so only a row under a chunk goes a sample at a time.
#[inline(always)]
fn lift_low(lo: &[i32], hi: &[i32], out: &mut [i32]) {
    let n = lo.len();
    assert!(hi.len() == n + 1 && out.len() == n);
    let step = low_step_32;
    if n < LIFT {
        for k in 0..n {
            out[k] = step(lo[k], hi[k], hi[k + 1]);
        }
        return;
    }
    let mut at = 0;
    loop {
        let (v, p) = (lo[at..].first_chunk::<LIFT>().unwrap(), hi[at..].first_chunk::<{ LIFT + 1 }>().unwrap());
        let o = out[at..].first_chunk_mut::<LIFT>().unwrap();
        for i in 0..LIFT {
            o[i] = step(v[i], p[i], p[i + 1]);
        }
        if at + LIFT == n {
            return;
        }
        at = (at + LIFT).min(n - LIFT);
    }
}

/// The high-pass step over samples whose neighbours are `low[k]` and `low[k + 1]`, each written beside one of them: after
/// the first with `AFTER`, else before the second. Chunks as [`lift_low`]'s.
#[inline(always)]
fn lift_high<const AFTER: bool>(hi: &[i32], low: &[i32], out: &mut [[i32; 2]]) {
    let n = hi.len();
    assert!(low.len() == n + 1 && out.len() == n);
    let pair = |v: i32, a: i32, b: i32| {
        let h = high_step_32(v, a, b);
        if AFTER { [a, h] } else { [h, b] }
    };
    if n < LIFT {
        for k in 0..n {
            out[k] = pair(hi[k], low[k], low[k + 1]);
        }
        return;
    }
    let mut at = 0;
    loop {
        let (v, l) = (hi[at..].first_chunk::<LIFT>().unwrap(), low[at..].first_chunk::<{ LIFT + 1 }>().unwrap());
        let o = out[at..].first_chunk_mut::<LIFT>().unwrap();
        for i in 0..LIFT {
            o[i] = pair(v[i], l[i], l[i + 1]);
        }
        if at + LIFT == n {
            return;
        }
        at = (at + LIFT).min(n - LIFT);
    }
}

/// The largest magnitude a 16-bit cursor lets a sample reach: below it, the
/// sum of two samples and 2 still fits 16 bits, so every lifting step is the
/// 32-bit one.
const NARROW_LIMIT: u32 = 1 << 14;

/// Why a 16-bit cursor stopped: a bound reached [`NARROW_LIMIT`], and the
/// rows are to be made in 32 bits instead, or a band failed to decode.
pub(crate) enum Halt {
    TooWide,
    Broken(crate::error::DecodeError),
}

impl From<crate::error::DecodeError> for Halt {
    fn from(e: crate::error::DecodeError) -> Self {
        Halt::Broken(e)
    }
}

/// The largest magnitude in `row`.
#[cfg(test)]
fn max_abs(row: &[i16]) -> u32 {
    row.iter().fold(0u16, |m, &v| m.max(v.unsigned_abs())).into()
}

impl<'b> LevelRows53<'b> {
    /// Whether every band of the level and of those below is a 16-bit
    /// stripe, so that [`Self::rows16`] can run it.
    pub(crate) fn is_narrow(&self) -> bool {
        let narrow = |b: &Band| matches!(b, Band::Lazy(l) if l.is_narrow());
        self.bands.iter().all(narrow)
            && match &self.low {
                Low53::Plane(p) => narrow(p),
                Low53::Level(l) => l.is_narrow(),
            }
    }

    /// [`Self::rows`] in 16-bit lanes, for a level [`Self::is_narrow`]
    /// finds 16-bit.
    pub(crate) fn rows16(&self, from: usize) -> LevelCursor16<'_> {
        let t = from.saturating_sub(2);
        let first_low = t + usize::from(t & 1 != self.py);
        let low = match &self.low {
            Low53::Plane(p) => LowCursor16::Plane(reader16(p)),
            Low53::Level(l) => LowCursor16::Level(Box::new(l.rows16(first_low / 2))),
        };
        let bands = [0, 1, 2].map(|k| reader16(&self.bands[k]));
        // Ring rows padded to whole 16-lane vectors, which the column steps
        // run over; the lanes past the level's width are never handed out.
        let stride = self.w.next_multiple_of(16);
        LevelCursor16 { level: self, low, bands, ring: vec![0; 4 * stride], stride, bound: [0; 4], t, next: from }
    }
}

/// The reader of a 16-bit stripe band.
fn reader16<'a>(b: &'a Band<'a>) -> BandReader16<'a> {
    match b {
        Band::Lazy(l) => BandReader16 { band: l, stripe: l.stripe(), first: 0, count: 0 },
        Band::Whole(_) => unreachable!("a 16-bit cursor runs 16-bit stripes"),
    }
}

/// A 16-bit stripe band's rows, as [`BandReader`] reads them.
struct BandReader16<'a> {
    band: &'a crate::decode::LazyBand<'a>,
    stripe: crate::decode::Stripe,
    first: usize,
    count: usize,
}

/// [`refill_two`] for 16-bit stripes.
fn refill_two16(lh: &mut BandReader16, hh: &mut BandReader16, i: usize) -> crate::Result<()> {
    let missing = |r: &BandReader16| !(r.first..r.first + r.count).contains(&i);
    if missing(lh) && missing(hh) {
        [(lh.first, lh.count), (hh.first, hh.count)] =
            crate::decode::LazyBand::rows_at_two(lh.band, &mut lh.stripe, hh.band, &mut hh.stripe, i)?;
    }
    Ok(())
}

impl BandReader16<'_> {
    /// Row `i` of the band, `w` samples, where its stripe holds it.
    fn row(&mut self, i: usize, w: usize) -> crate::Result<&[i16]> {
        if !(self.first..self.first + self.count).contains(&i) {
            (self.first, self.count) = self.band.rows_at(i, &mut self.stripe)?;
        }
        Ok(self.stripe.row16(i - self.first, w))
    }
}

/// Where a 16-bit cursor reads its level's LL rows.
enum LowCursor16<'a> {
    Plane(BandReader16<'a>),
    Level(Box<LevelCursor16<'a>>),
}

/// [`LevelCursor`] in 16-bit lanes. Each ring row keeps a bound on its
/// magnitudes, from the largest magnitude of each row read and what each
/// lifting step can add; a bound that reaches [`NARROW_LIMIT`] stops the
/// cursor with [`Halt::TooWide`], so every row it hands out is the 32-bit
/// cursor's.
pub(crate) struct LevelCursor16<'a> {
    level: &'a LevelRows53<'a>,
    low: LowCursor16<'a>,
    bands: [BandReader16<'a>; 3],
    /// Four rows of the level, `stride` samples apart.
    ring: Vec<i16>,
    stride: usize,
    /// A bound on the magnitudes of each ring slot's row.
    bound: [u32; 4],
    t: usize,
    next: usize,
}

impl LevelCursor16<'_> {
    /// The next row of the level, and a bound on its magnitudes; every row
    /// past the last is the last.
    pub(crate) fn next_row(&mut self) -> Result<(&[i16], u32), Halt> {
        let (w, h) = (self.level.w, self.level.h);
        let y = self.next.min(h - 1);
        self.next += 1;
        while self.t <= y + 2 && self.t < h + 2 {
            self.step()?;
        }
        let slot = (y & 3) * self.stride;
        Ok((&self.ring[slot..slot + w], self.bound[y & 3]))
    }

    fn step(&mut self) -> Result<(), Halt> {
        let level = self.level;
        let (t, w, h, stride) = (self.t, level.w, level.h, self.stride);
        let LevelCursor16 { low, bands: [hl, lh, hh], ring, bound, .. } = self;
        if t < h {
            let i = t / 2;
            let lw = low_count(w, level.px);
            let slot = (t & 3) * stride;
            let out = &mut ring[slot..slot + w];
            // The halves are read where they lie and lifted into the ring in
            // one pass, which measures them on the way: a level below's LL row
            // is measured again rather than its bound carried up, so the
            // bounds grow by one level's steps, not by every level's.
            let (b_lo, b_hi) = if t & 1 == level.py {
                let lo = match low {
                    LowCursor16::Plane(p) => p.row(i, lw)?,
                    LowCursor16::Level(l) => l.next_row()?.0,
                };
                lift_row_16(lo, hl.row(i, w - lw)?, level.px, out)
            } else {
                refill_two16(lh, hh, i)?;
                lift_row_16(lh.row(i, lw)?, hh.row(i, w - lw)?, level.px, out)
            };
            // The row's lifting: the low half gains at most a quarter of two
            // high samples and 2, the high half then half of two low ones. A
            // row past these bounds is never handed out.
            let lo_after = b_lo + (2 * b_hi + 2) / 4 + 1;
            let hi_after = b_hi + lo_after;
            if b_lo.max(b_hi).max(lo_after).max(hi_after) >= NARROW_LIMIT {
                return Err(Halt::TooWide);
            }
            bound[t & 3] = lo_after.max(hi_after);
        }
        if h >= 2 {
            ring_steps_53_16(ring, bound, stride, h, t, level.py)?;
        } else if t == 0 && level.py != 0 {
            ring[..w].iter_mut().for_each(|v| *v /= 2);
        }
        self.t += 1;
        Ok(())
    }
}

/// The low-pass step of the 5-3 row lifting in 16-bit lanes, wrapping.
#[inline(always)]
fn low_step(v: i16, p: i16, q: i16) -> i16 {
    v.wrapping_sub(p.wrapping_add(q).wrapping_add(2) >> 2)
}

/// The high-pass step of the 5-3 row lifting in 16-bit lanes, wrapping.
#[inline(always)]
fn high_step(v: i16, p: i16, q: i16) -> i16 {
    v.wrapping_add(p.wrapping_add(q) >> 1)
}

/// One row of the inverse 5-3 transform in 16-bit lanes from its halves `lo`
/// and `hi`, written interleaved into `out` as the test twin `row_53_16` writes it, the
/// halves left as they are: returns the largest magnitude in each half.
///
/// Each half's neighbours past its ends are its end samples, as in
/// the test twin `pair_halves_16`. The samples whose neighbours all lie within the halves
/// go in chunks of `N` output pairs, each from the halves alone, so a chunk
/// may overlap the one before it and no row ends in a remainder; the pairs at
/// the ends go one at a time.
fn lift_row_16(lo: &[i16], hi: &[i16], cas: usize, out: &mut [i16]) -> (u32, u32) {
    let (nl, nh) = (lo.len(), hi.len());
    let most = |s: &[i16]| u32::from(s.iter().fold(0u16, |m, &v| m.max(v.unsigned_abs())));
    if nl + nh < 2 {
        if let Some(&v) = lo.first() {
            out[0] = v;
        } else if let Some(&v) = hi.first() {
            out[0] = v / 2;
        }
        return (most(lo), most(hi));
    }
    let mut peak = (0u16, 0u16);
    // The pairs `1..nh - 1` lie within the halves; chunks take them when
    // there are enough.
    let inner = nh.saturating_sub(2);
    if inner >= 16 {
        lift_chunks::<16>(lo, hi, cas, out, inner, &mut peak);
    } else if inner >= 8 {
        lift_chunks::<8>(lo, hi, cas, out, inner, &mut peak);
    }
    if inner >= 8 {
        lift_ends_16(lo, hi, cas, out, &mut peak);
        return (u32::from(peak.0), u32::from(peak.1));
    }
    let (cl, ch) = (|k: isize| k.clamp(0, nl as isize - 1) as usize, |k: isize| k.clamp(0, nh as isize - 1) as usize);
    for m in 0..nl.max(nh) {
        let k = m as isize;
        if cas == 0 {
            let low = |k: usize| low_step(lo[k], hi[ch(k as isize - 1)], hi[ch(k as isize)]);
            if m < nl {
                out[2 * m] = low(m);
                peak.0 = peak.0.max(lo[m].unsigned_abs());
            }
            if m < nh {
                out[2 * m + 1] = high_step(hi[m], low(cl(k)), low(cl(k + 1)));
                peak.1 = peak.1.max(hi[m].unsigned_abs());
            }
        } else {
            let low = |k: usize| low_step(lo[k], hi[ch(k as isize)], hi[ch(k as isize + 1)]);
            if m < nh {
                out[2 * m] = high_step(hi[m], low(cl(k - 1)), low(cl(k)));
                peak.1 = peak.1.max(hi[m].unsigned_abs());
            }
            if m < nl {
                out[2 * m + 1] = low(m);
                peak.0 = peak.0.max(lo[m].unsigned_abs());
            }
        }
    }
    (u32::from(peak.0), u32::from(peak.1))
}

/// [`lift_row_16`]'s first output pair and its last, the one or two whose
/// neighbours reach past the halves' ends, for halves of at least ten samples:
/// each end's neighbour is the end sample itself.
fn lift_ends_16(lo: &[i16], hi: &[i16], cas: usize, out: &mut [i16], peak: &mut (u16, u16)) {
    let (nl, nh) = (lo.len(), hi.len());
    let m = nh - 1;
    if cas == 0 {
        // Low `k` reads high `k - 1` and `k`; high `k` reads low `k` and `k + 1`.
        let (a, b) = (low_step(lo[0], hi[0], hi[0]), low_step(lo[1], hi[0], hi[1]));
        out[0] = a;
        out[1] = high_step(hi[0], a, b);
        let a = low_step(lo[m], hi[m - 1], hi[m]);
        // With a low sample more, the last high one reads it; else its own
        // low sample twice.
        let b = if nl > nh { low_step(lo[nh], hi[m], hi[m]) } else { a };
        out[2 * m] = a;
        out[2 * m + 1] = high_step(hi[m], a, b);
        if nl > nh {
            out[2 * nh] = b;
            peak.0 = peak.0.max(lo[nh].unsigned_abs());
        }
        peak.0 = peak.0.max(lo[0].unsigned_abs()).max(lo[m].unsigned_abs());
    } else {
        // Low `k` reads high `k` and `k + 1`; high `k` reads low `k - 1` and `k`.
        let a = low_step(lo[0], hi[0], hi[1]);
        out[0] = high_step(hi[0], a, a);
        out[1] = a;
        if nh > nl {
            // The last high sample has no low one after it: it reads the
            // last low sample twice.
            let a = low_step(lo[nl - 1], hi[nl - 1], hi[nl]);
            out[2 * m] = high_step(hi[m], a, a);
        } else {
            let (a, b) = (low_step(lo[m - 1], hi[m - 1], hi[m]), low_step(lo[m], hi[m], hi[m]));
            out[2 * m] = high_step(hi[m], a, b);
            out[2 * m + 1] = b;
            peak.0 = peak.0.max(lo[m].unsigned_abs());
        }
        peak.0 = peak.0.max(lo[0].unsigned_abs());
    }
    peak.1 = peak.1.max(hi[0].unsigned_abs()).max(hi[m].unsigned_abs());
}

/// [`lift_row_16`]'s output pairs `1..inner + 1`, in chunks of `N`, the last
/// chunk overlapping the one before it when `N` does not divide `inner`.
fn lift_chunks<const N: usize>(lo: &[i16], hi: &[i16], cas: usize, out: &mut [i16], inner: usize, peak: &mut (u16, u16)) {
    let mut m0 = 1;
    loop {
        // Every read lies within `m0 - 1..m0 + N + 1` of each half, and
        // `m0 + N + 1 <= nh`, which is at most `nl + 1`.
        let pairs = &mut out[2 * m0..2 * m0 + 2 * N].as_chunks_mut::<2>().0[..N];
        let (h_back, h_here, h_next) = (&hi[m0 - 1..m0 - 1 + N], &hi[m0..m0 + N], &hi[m0 + 1..m0 + 1 + N]);
        let (mut most_lo, mut most_hi) = (0u16, 0u16);
        if cas == 0 {
            // Low `m` reads high `m - 1` and `m`; high `m` reads low `m` and `m + 1`.
            let (l_here, l_next) = (&lo[m0..m0 + N], &lo[m0 + 1..m0 + 1 + N]);
            let reads = l_here.iter().zip(l_next).zip(h_back.iter().zip(h_here).zip(h_next));
            for (pair, ((&l, &ln), ((&hb, &h), &hn))) in pairs.iter_mut().zip(reads) {
                let (a, b) = (low_step(l, hb, h), low_step(ln, h, hn));
                *pair = [a, high_step(h, a, b)];
                most_lo = most_lo.max(l.unsigned_abs());
                most_hi = most_hi.max(h.unsigned_abs());
            }
        } else {
            // Low `m` reads high `m` and `m + 1`; high `m` reads low `m - 1` and `m`.
            let (l_back, l_here) = (&lo[m0 - 1..m0 - 1 + N], &lo[m0..m0 + N]);
            let reads = l_back.iter().zip(l_here).zip(h_back.iter().zip(h_here).zip(h_next));
            for (pair, ((&lb, &l), ((&hb, &h), &hn))) in pairs.iter_mut().zip(reads) {
                let (a, b) = (low_step(lb, hb, h), low_step(l, h, hn));
                *pair = [high_step(h, a, b), b];
                most_lo = most_lo.max(l.unsigned_abs());
                most_hi = most_hi.max(h.unsigned_abs());
            }
        }
        *peak = (peak.0.max(most_lo), peak.1.max(most_hi));
        if m0 + N > inner {
            break;
        }
        m0 = (m0 + N).min(inner + 1 - N);
    }
}

/// [`row_53`] in 16-bit lanes, wrapping, which [`lift_row_16`] is checked
/// against.
#[cfg(test)]
fn row_53_16(lo: &mut [i16], hi: &mut [i16], cas: usize, out: &mut [i16]) {
    if lo.len() + hi.len() < 2 {
        if let Some(&v) = lo.first() {
            out[0] = v;
        } else if let Some(&v) = hi.first() {
            out[0] = v / 2;
        }
        return;
    }
    let low_back = cas == 0;
    pair_halves_16(lo, hi, low_back, |v, p, q| *v = v.wrapping_sub(p.wrapping_add(q).wrapping_add(2) >> 2));
    pair_halves_16(hi, lo, !low_back, |v, p, q| *v = v.wrapping_add(p.wrapping_add(q) >> 1));
    let (even, odd) = if cas == 0 { (&*lo, &*hi) } else { (&*hi, &*lo) };
    let (pairs, rest) = out.as_chunks_mut::<2>();
    for (pair, (&e, &o)) in pairs.iter_mut().zip(even.iter().zip(odd)) {
        *pair = [e, o];
    }
    if let [last] = rest {
        *last = even[even.len() - 1];
    }
}

/// [`pair_halves`] in 16-bit lanes.
#[cfg(test)]
fn pair_halves_16(x: &mut [i16], y: &[i16], back: bool, step: impl Fn(&mut i16, i16, i16)) {
    let (nx, ny) = (x.len(), y.len());
    if nx == 0 || ny == 0 {
        return;
    }
    let shift = back as usize;
    let inner = (ny - 1 + shift).min(nx);
    if back {
        step(&mut x[0], y[0], y[0]);
    }
    let span = inner.saturating_sub(shift);
    for ((v, &p), &q) in x[shift..shift + span].iter_mut().zip(&y[..span]).zip(&y[1..span + 1]) {
        step(v, p, q);
    }
    for i in inner.max(shift)..nx {
        let j = (i - shift).min(ny - 1);
        let k = (i - shift + 1).min(ny - 1);
        step(&mut x[i], y[j], y[k]);
    }
}

/// [`ring_steps_53`] in 16-bit lanes, with each slot's bound carried and
/// checked as [`LevelCursor16`] does.
fn ring_steps_53_16(
    ring: &mut [i16],
    bound: &mut [u32; 4],
    w: usize,
    n: usize,
    t: usize,
    py: usize,
) -> Result<(), Halt> {
    let low = |k: usize| k & 1 == py;
    for s in [1, 2] {
        let Some(k) = t.checked_sub(s).filter(|&k| k < n) else { continue };
        if low(k) != (s == 1) {
            continue;
        }
        let up = if k == 0 { 1 } else { k - 1 };
        let down = if k + 1 == n { k - 1 } else { k + 1 };
        let (bp, bq) = (bound[up & 3], bound[down & 3]);
        let after = if s == 1 { bound[k & 3] + (bp + bq + 2) / 4 + 1 } else { bound[k & 3] + (bp + bq) / 2 + 1 };
        if after >= NARROW_LIMIT {
            return Err(Halt::TooWide);
        }
        bound[k & 3] = after;
        let (row, ra, rb) = ring_rows_16(ring, w, k & 3, up & 3, down & 3);
        if s == 1 {
            for ((v, &p), &q) in row.iter_mut().zip(ra).zip(rb) {
                *v = v.wrapping_sub(p.wrapping_add(q).wrapping_add(2) >> 2);
            }
        } else {
            for ((v, &p), &q) in row.iter_mut().zip(ra).zip(rb) {
                *v = v.wrapping_add(p.wrapping_add(q) >> 1);
            }
        }
    }
    Ok(())
}

/// [`ring_rows`] for 16-bit rows.
fn ring_rows_16(ring: &mut [i16], w: usize, i: usize, a: usize, b: usize) -> (&mut [i16], &[i16], &[i16]) {
    let (before, rest) = ring.split_at_mut(i * w);
    let (row, after) = rest.split_at_mut(w);
    let (before, after) = (&*before, &*after);
    let pick = |s: usize| if s < i { &before[s * w..(s + 1) * w] } else { &after[(s - i - 1) * w..(s - i) * w] };
    (row, pick(a), pick(b))
}

/// [`vertical_steps_53`] over a ring of four rows, row `k` in slot `k % 4`.
fn ring_steps_53(ring: &mut [i32], w: usize, n: usize, t: usize, py: usize) {
    let low = |k: usize| k & 1 == py;
    if t >= 3 && t < n && low(t - 1) {
        // Low row `t - 1` from high rows `t - 2` and `t`, then high row `t - 2` from low rows `t - 3` and `t - 1`, each
        // column of both at once.
        let (a, b) = ring[..4 * w].split_at_mut(2 * w);
        let ((r0, r1), (r2, r3)) = (a.split_at_mut(w), b.split_at_mut(w));
        let (above, high, now, below) = match t & 3 {
            0 => (r1, r2, r3, r0),
            1 => (r2, r3, r0, r1),
            2 => (r3, r0, r1, r2),
            _ => (r0, r1, r2, r3),
        };
        for (((v, h), &p), &q) in now.iter_mut().zip(high).zip(&*above).zip(&*below) {
            let l = v.wrapping_sub(h.wrapping_add(q).wrapping_add(2) >> 2);
            *v = l;
            *h = h.wrapping_add(p.wrapping_add(l) >> 1);
        }
        return;
    }
    for s in [1, 2] {
        let Some(k) = t.checked_sub(s).filter(|&k| k < n) else { continue };
        if low(k) != (s == 1) {
            continue;
        }
        // Rows `k - 1` and `k + 1`, mirrored into `0..n`: never `k`'s slot.
        let up = if k == 0 { 1 } else { k - 1 };
        let down = if k + 1 == n { k - 1 } else { k + 1 };
        let (row, ra, rb) = ring_rows(ring, w, k & 3, up & 3, down & 3);
        // Wrapping, as the column pass over 8-lane vectors always was.
        if s == 1 {
            for ((v, &p), &q) in row.iter_mut().zip(ra).zip(rb) {
                *v = v.wrapping_sub(p.wrapping_add(q).wrapping_add(2) >> 2);
            }
        } else {
            for ((v, &p), &q) in row.iter_mut().zip(ra).zip(rb) {
                *v = v.wrapping_add(p.wrapping_add(q) >> 1);
            }
        }
    }
}

/// Slot `i` of a ring of `w`-sample rows mutably, with slots `a` and `b`
/// (neither of them `i`).
fn ring_rows(ring: &mut [i32], w: usize, i: usize, a: usize, b: usize) -> (&mut [i32], &[i32], &[i32]) {
    let (before, rest) = ring.split_at_mut(i * w);
    let (row, after) = rest.split_at_mut(w);
    let (before, after) = (&*before, &*after);
    let pick = |s: usize| if s < i { &before[s * w..(s + 1) * w] } else { &after[(s - i - 1) * w..(s - i) * w] };
    (row, pick(a), pick(b))
}

#[cfg(test)]
mod tests;
}
