// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The scans of a progressive frame decoded side by side.
//!
//! A scan reads its own part of the data, and a block only after the scans
//! before it are done with it. So the scans can take turns, a few MCU rows of
//! each before the next rows of any, with the coefficients a scan after a scan
//! gives, and those rows' coefficients are all the decode holds.
//!
//! Within a turn two AC scans run at once. A scan is one chain through its
//! bits: a symbol's length is known only once it is looked up, and the next
//! lookup waits for it. Two scans that touch no coefficient in common are two
//! chains, which a core runs together when their steps alternate. A lane here
//! is one scan over a turn's rows, and a step of it is one symbol, or two.
//!
//! What a well-formed scan never does (a code no table holds, a run past the
//! end of its band, which may write what another scan reads) ends all of it.
//! The image is then what the scans up to there read, which takes the whole of
//! each, so the caller decodes a scan after a scan.

use std::cell::Cell;
use std::ops::Range;
use std::sync::Arc;

use super::{NTH_IN_BYTE, STEP_MAX, Store, check_scan, gather_far, mcu_blocks, natural, own_blocks, scan_rows, settle, top_bits, zigzag_span};
use crate::Error;
use crate::decode::{Convert, Geometry, Planes, Sink, give_buf, take_buf};
use crate::huffman::{HuffTable, LOOKAHEAD, extend};
use crate::markers::{Frame, Scan, State, Stop, walk};
use crate::simd::Quantiser;
use crate::unstuffed::{Interval, ReadHead, coded_end};

/// About how many coefficients a decode holds, unless an MCU row has more. A
/// turn takes the rows they are. Shorter turns cost more, as each change of
/// scan costs the branch predictor what it had learned. The tests draw small
/// frames.
const HELD: usize = if cfg!(test) { 1 << 12 } else { 1 << 18 };

/// The most scans to decode so. Encoders write about ten.
const MOST_SCANS: usize = 24;

/// The DC and the AC table of a scan's component, where they are defined.
type TablePair = (Option<Arc<HuffTable>>, Option<Arc<HuffTable>>);

/// A scan and how far it has got.
struct Going<'a> {
    scan: Scan,
    /// Per component of the scan, the Huffman tables in force at its start.
    tables: Vec<TablePair>,
    restart: usize,
    /// MCUs left of the restart interval, without one more than a scan has.
    left: usize,
    preds: Vec<i32>,
    eobrun: u32,
    iv: Interval<'a>,
    head: ReadHead,
    /// The bytes it is coded in.
    size: usize,
}

/// Decode the scans of a progressive frame, the first of which is `first` with
/// its data at `entropy`, and make the output rows into `sink`. Returns whether
/// every scan decoded.
#[allow(clippy::too_many_arguments)]
pub(super) fn decode(
    data: &[u8],
    st: State,
    frame: &Frame,
    g: &Geometry,
    first: &Scan,
    entropy: usize,
    qts: &[Quantiser],
    convert: Convert,
    sink: &mut Sink<'_>,
) -> bool {
    let Some(mut going) = begin(data, st, frame, g, first, entropy) else { return false };
    let plan = Plan::new(&going);
    let row: usize = g.factors.iter().map(|&(h, v)| 64 * h * v * g.mcux).sum();
    // Turns of rows as even as can be.
    let turns = (g.mcuy / (HELD / row.max(1)).max(1)).max(1);
    let most = g.mcuy.div_ceil(turns);
    let Ok(mut store) = Store::new(frame, g, most) else { return false };
    let mut planes = Planes::new(frame, g, convert, sink.x0, sink.x1, sink.shift);
    let mut coef = [0i32; 64];
    let shown = planes.first_mcu_row(sink.y0)..planes.mcu_rows_for(sink.y1);
    planes.start_at(shown.start);
    // Rows past the window decode too, as an error there changes the image.
    for my in (0..g.mcuy).step_by(most) {
        let turn = Turn { plan: &plan, frame, g, rows: my..(my + most).min(g.mcuy) };
        if my > 0 {
            store.clear(g, turn.rows.len());
        }
        if turn.run(&mut going, &mut store).is_err() {
            return false;
        }
        for y in turn.rows.start.max(shown.start)..turn.rows.end.min(shown.end) {
            planes.transform_store_row(&store, y, y - my, g, qts, &mut coef);
            planes.finish_mcu_row(y, sink);
        }
    }
    let all = going.iter().all(|s| !s.iv.ran_out(&s.head));
    for s in going {
        give_buf(s.iv.into_bytes());
    }
    all
}

/// Every scan of the frame at its start, or `None` when there are too many or
/// one that cannot decode.
fn begin<'d>(data: &'d [u8], mut st: State, frame: &Frame, g: &Geometry, first: &Scan, entropy: usize) -> Option<Vec<Going<'d>>> {
    let mut going = Vec::with_capacity(12);
    let (mut scan, mut at) = (first.clone(), entropy);
    loop {
        if going.len() == MOST_SCANS || check_scan(&scan, &st).is_err() {
            return None;
        }
        let (iv, head) = Interval::new(data, at, mcu_blocks(&scan, g), take_buf(0));
        let restart = usize::from(st.restart);
        let tables = scan.comps.iter().map(|s| (st.dc[s.td].clone(), st.ac[s.ta].clone())).collect();
        let end = coded_end(data, at);
        going.push(Going {
            scan,
            tables,
            restart,
            left: if restart > 0 { restart } else { usize::MAX },
            preds: vec![0; frame.comps.len()],
            eobrun: 0,
            iv,
            head,
            size: end - at,
        });
        match walk(data, end, &mut st) {
            Ok(Stop::Scan(next, from)) => (scan, at) = (next, from),
            // As after an error between two scans, the image is what the scans
            // before it read.
            Ok(Stop::End) | Err(_) => return Some(going),
        }
    }
}

/// The kinds of scan a turn tells apart.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// A scan of DC coefficients, or one the lanes do not take.
    Alone,
    First,
    Refine,
}

/// Per scan of a frame, what its turns need to know.
struct Plan {
    /// The scans before it that it waits for, a bit each.
    needs: Vec<u32>,
    kinds: Vec<Kind>,
    sizes: Vec<usize>,
    /// The lookups of a refinement.
    steps: Vec<Option<Box<Steps>>>,
    /// The lookups of a first scan.
    pairs: Vec<Option<Box<Pairs>>>,
}

impl Plan {
    fn new(going: &[Going<'_>]) -> Plan {
        let kind = |s: &Scan| match (s.ss, s.ah) {
            (0, _) => Kind::Alone,
            // Only a shift past 6 can make a value of the lookup 0, which the
            // lanes leave out.
            (_, 0) if s.al > 6 => Kind::Alone,
            (_, 0) => Kind::First,
            _ => Kind::Refine,
        };
        let kinds: Vec<Kind> = going.iter().map(|s| kind(&s.scan)).collect();
        // A first scan notes what it wrote when it is done with a block, so two
        // of other bands may share one. A refinement reads and writes the notes
        // of the whole block, and an AC scan the lanes do not take writes a run
        // past its band anywhere in it, the DC coefficient too.
        let anywhere = |i: usize| kinds[i] == Kind::Alone && going[i].scan.ss > 0;
        let waits = |i: usize, j: usize| {
            let (a, b) = (&going[i].scan, &going[j].scan);
            let shared = a.comps.iter().any(|x| b.comps.iter().any(|y| x.comp == y.comp));
            let bands = a.ss <= b.se && b.ss <= a.se;
            let notes = a.ss > 0 && b.ss > 0 && (kinds[i], kinds[j]) != (Kind::First, Kind::First);
            shared && (bands || notes || anywhere(i) || anywhere(j))
        };
        let needs = (0..going.len()).map(|i| (0..i).filter(|&j| waits(i, j)).fold(0, |m, j| m | 1 << j)).collect();
        let lookups = |k: Kind| going.iter().zip(&kinds).map(move |(s, &kind)| if kind == k { s.tables[0].1.as_deref() } else { None });
        Plan {
            needs,
            steps: lookups(Kind::Refine).map(|ac| ac.map(steps)).collect(),
            pairs: lookups(Kind::First).map(|ac| ac.and_then(pairs)).collect(),
            sizes: going.iter().map(|s| s.size).collect(),
            kinds,
        }
    }

    /// The longest scan not begun, of kind `kind` if any is asked for, that
    /// waits for none.
    fn next(&self, p: &Progress, kind: Option<Kind>) -> Option<usize> {
        (0..self.needs.len())
            .filter(|&i| p.begun >> i & 1 == 0 && self.needs[i] & !p.done == 0 && kind.is_none_or(|k| k == self.kinds[i]))
            .max_by_key(|&i| self.sizes[i])
    }
}

/// The scans of a turn begun and done, a bit each.
#[derive(Default)]
struct Progress {
    begun: u32,
    done: u32,
}

/// Some MCU rows of every scan, decoded into a store whose first MCU row is the
/// first of them.
struct Turn<'t> {
    plan: &'t Plan,
    frame: &'t Frame,
    g: &'t Geometry,
    rows: Range<usize>,
}

impl Turn<'_> {
    fn run(&self, going: &mut [Going<'_>], store: &mut Store) -> Result<(), Error> {
        let mut p = Progress::default();
        while let Some(i) = self.plan.next(&p, None) {
            match self.plan.kinds[i] {
                Kind::Alone => {
                    self.alone(&mut going[i], store)?;
                    p.begun |= 1 << i;
                    p.done |= 1 << i;
                }
                Kind::First => self.firsts(going, store, &mut p)?,
                Kind::Refine => self.refines(going, store, &mut p)?,
            }
        }
        Ok(())
    }

    fn alone(&self, s: &mut Going<'_>, store: &mut Store) -> Result<(), Error> {
        std::mem::swap(&mut store.preds, &mut s.preds);
        std::mem::swap(&mut store.eobrun, &mut s.eobrun);
        let tables: Vec<_> = s.tables.iter().map(|(dc, ac)| (dc.as_deref(), ac.as_deref())).collect();
        let done = scan_rows(&mut s.iv, &mut s.head, &s.scan, &tables, self.frame, self.g, store, s.restart, &mut s.left, self.rows.clone());
        std::mem::swap(&mut store.preds, &mut s.preds);
        std::mem::swap(&mut store.eobrun, &mut s.eobrun);
        done
    }

    /// The course of scan `s` over the turn's rows.
    fn course<'l, 'd>(&self, s: &'l mut Going<'d>) -> Result<Course<'l, 'd>, Error> {
        let c = s.scan.comps[0].comp;
        let (bw, bh) = own_blocks(c, self.frame, self.g, &self.rows);
        Ok(Course {
            iv: &mut s.iv,
            head: &mut s.head,
            run: &mut s.eobrun,
            left: &mut s.left,
            restart: s.restart,
            ac: s.tables[0].1.as_deref().ok_or(Error::Corrupt("missing Huffman table"))?,
            ss: u32::from(s.scan.ss),
            se: u32::from(s.scan.se),
            bit: 1 << s.scan.al,
            bw,
            bh,
            stride: self.g.mcux * self.g.factors[c].0,
            bx: 0,
            by: 0,
        })
    }

    /// The first scans that are ready, out of line, in a body compiled with
    /// BMI1, BMI2, LZCNT and POPCNT where the CPU has them.
    #[inline(never)]
    fn firsts(&self, going: &mut [Going<'_>], store: &mut Store, p: &mut Progress) -> Result<(), Error> {
        #[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
        if crate::simd::bits_available() {
            // SAFETY: the CPU has the features, checked just above.
            #[allow(unsafe_code)]
            return unsafe { self.firsts_bits(going, store, p) };
        }
        self.firsts_inline(going, store, p)
    }

    #[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
    #[target_feature(enable = "bmi1,bmi2,lzcnt,popcnt")]
    fn firsts_bits(&self, going: &mut [Going<'_>], store: &mut Store, p: &mut Progress) -> Result<(), Error> {
        self.firsts_inline(going, store, p)
    }

    #[inline(always)]
    fn firsts_inline(&self, going: &mut [Going<'_>], store: &mut Store, p: &mut Progress) -> Result<(), Error> {
        let blocks: Vec<_> = store.blocks.iter_mut().map(|b| cells(b).as_chunks::<64>().0).collect();
        let fills: Vec<_> = store.fill.iter_mut().map(|f| cells(f)).collect();
        let mut scans: Vec<Option<&mut Going<'_>>> = going.iter_mut().map(Some).collect();
        phase(
            self.plan,
            p,
            Kind::First,
            true,
            &mut scans,
            |scans, i| {
                let s = scans[i].take().expect("a scan begins once");
                let c = s.scan.comps[0].comp;
                let hot = FirstHot { head: s.head, at: 0, k: 0, mask: 0 };
                let course = self.course(s)?;
                let fast = course.ac.fast_ac.as_deref().ok_or(Error::Corrupt("AC table without its fast lookup"))?;
                let pairs = self.plan.pairs[i].as_deref().ok_or(Error::Corrupt("AC table without its fast lookup"))?;
                Ok(First { course, fast, pairs, blocks: blocks[c], fills: fills[c], hot })
            },
            |_, _, _| {},
        )
    }

    /// The refinements that are ready, as [`Turn::firsts`].
    #[inline(never)]
    fn refines(&self, going: &mut [Going<'_>], store: &mut Store, p: &mut Progress) -> Result<(), Error> {
        #[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
        if crate::simd::bits_available() {
            // SAFETY: the CPU has the features, checked just above.
            #[allow(unsafe_code)]
            return unsafe { self.refines_bits(going, store, p) };
        }
        self.refines_inline(going, store, p)
    }

    #[cfg(all(target_arch = "x86_64", not(petunia_force_scalar)))]
    #[target_feature(enable = "bmi1,bmi2,lzcnt,popcnt")]
    fn refines_bits(&self, going: &mut [Going<'_>], store: &mut Store, p: &mut Progress) -> Result<(), Error> {
        self.refines_inline(going, store, p)
    }

    #[inline(always)]
    fn refines_inline(&self, going: &mut [Going<'_>], store: &mut Store, p: &mut Progress) -> Result<(), Error> {
        let comps: Vec<usize> = going.iter().map(|s| s.scan.comps[0].comp).collect();
        let scans: Vec<Option<&mut Going<'_>>> = going.iter_mut().map(Some).collect();
        phase(
            self.plan,
            p,
            Kind::Refine,
            // The state of two refinements is more than 16 registers hold, and
            // two gain nothing there.
            cfg!(target_arch = "aarch64"),
            &mut (scans, store),
            |(scans, store), i| {
                let s = scans[i].take().expect("a scan begins once");
                let hot = RefineHot { head: s.head, at: 0, passed: 0, prior: 0, mask: 0, gathered: 0, taken: 0 };
                let span = zigzag_span(usize::from(s.scan.ss), usize::from(s.scan.se));
                let course = self.course(s)?;
                let steps = self.plan.steps[i].as_deref().ok_or(Error::Corrupt("missing Huffman table"))?;
                // Two refinements at once never share a component, so a lane
                // has the buffers of its own to itself.
                let (blocks, fills) = (std::mem::take(&mut store.blocks[comps[i]]), std::mem::take(&mut store.fill[comps[i]]));
                Ok(Refine { course, steps, blocks, fills, span, list: [64; 128], hot })
            },
            |(_, store), i, lane| (store.blocks[comps[i]], store.fill[comps[i]]) = (lane.blocks, lane.fills),
        )
    }
}

fn cells<T>(b: &mut [T]) -> &[Cell<T>] {
    Cell::from_mut(b).as_slice_of_cells()
}

/// Run the ready scans of kind `kind`, with `pair` two at a time while there
/// are two. `start` makes a scan's lane, and `stop` takes back one that ended.
#[inline(always)]
fn phase<L: Lane, S>(
    plan: &Plan,
    p: &mut Progress,
    kind: Kind,
    pair: bool,
    state: &mut S,
    start: impl Fn(&mut S, usize) -> Result<L, Error>,
    stop: impl Fn(&mut S, usize, L),
) -> Result<(), Error> {
    // The next ready scan's lane, at its first block with symbols of its own.
    let next = |state: &mut S, p: &mut Progress| -> Result<Option<(usize, L)>, Error> {
        while let Some(i) = plan.next(p, Some(kind)) {
            p.begun |= 1 << i;
            let mut lane = start(state, i)?;
            let mut hot = lane.hot();
            let some = lane.begin(&mut hot)?;
            lane.keep(hot);
            if some {
                return Ok(Some((i, lane)));
            }
            stop(state, i, lane);
            p.done |= 1 << i;
        }
        Ok(None)
    };
    let Some(mut a) = next(state, p)? else { return Ok(()) };
    loop {
        let other = if pair { next(state, p)? } else { None };
        let ended = match other {
            Some(mut b) => {
                if two(&mut a.1, &mut b.1)? {
                    std::mem::swap(&mut a, &mut b);
                }
                b
            }
            None => {
                one(&mut a.1)?;
                p.done |= 1 << a.0;
                stop(state, a.0, a.1);
                // Scans that waited for this one.
                let Some(l) = next(state, p)? else { return Ok(()) };
                a = l;
                continue;
            }
        };
        p.done |= 1 << ended.0;
        stop(state, ended.0, ended.1);
    }
}

/// The scan of a lane and where it is in it, whatever its kind.
struct Course<'l, 'd> {
    iv: &'l mut Interval<'d>,
    head: &'l mut ReadHead,
    run: &'l mut u32,
    /// Blocks before the next restart marker, more than there are without one.
    left: &'l mut usize,
    restart: usize,
    ac: &'l HuffTable,
    ss: u32,
    se: u32,
    bit: i16,
    /// Blocks across, rows of them, and from a row to the next.
    bw: usize,
    bh: usize,
    stride: usize,
    /// The next block.
    bx: usize,
    by: usize,
}

impl Course<'_, '_> {
    /// The index of the next block, its bits copied and past any restart marker
    /// before it, or `None` after the last.
    #[inline(always)]
    fn next(&mut self, h: &mut ReadHead) -> Result<Option<usize>, Error> {
        if self.bx == self.bw {
            self.bx = 0;
            self.by += 1;
        }
        if self.by >= self.bh || self.bw == 0 {
            return Ok(None);
        }
        if *self.left == 0 {
            *h = self.iv.restart().ok_or(Error::Corrupt("missing restart marker"))?;
            *self.run = 0;
            *self.left = self.restart;
        }
        *self.left -= 1;
        *h = self.iv.ready(*h);
        let at = self.by * self.stride + self.bx;
        self.bx += 1;
        Ok(Some(at))
    }
}

/// A lane: `begin` moves to the next block with symbols of its own, and is
/// `false` after the last, and `symbol` takes one, and is `true` at the end of
/// the block. What a step changes is in `Hot`, which the loops keep in
/// registers.
trait Lane {
    type Hot: Copy;
    fn hot(&self) -> Self::Hot;
    fn keep(&mut self, hot: Self::Hot);
    fn begin(&mut self, hot: &mut Self::Hot) -> Result<bool, Error>;
    fn symbol(&mut self, hot: &mut Self::Hot) -> Result<bool, Error>;
}

/// Run a lane to its end.
#[inline(always)]
fn one<L: Lane>(a: &mut L) -> Result<(), Error> {
    let mut x = a.hot();
    loop {
        if a.symbol(&mut x)? && !a.begin(&mut x)? {
            a.keep(x);
            return Ok(());
        }
    }
}

/// Run two lanes until one ends, and say whether it was the first.
#[inline(always)]
fn two<L: Lane>(a: &mut L, b: &mut L) -> Result<bool, Error> {
    let (mut x, mut y) = (a.hot(), b.hot());
    let first = loop {
        if a.symbol(&mut x)? && !a.begin(&mut x)? {
            break true;
        }
        if b.symbol(&mut y)? && !b.begin(&mut y)? {
            break false;
        }
    };
    a.keep(x);
    b.keep(y);
    Ok(first)
}

/// What the next bits of a first scan say, by the first [`LOOKAHEAD`] of them,
/// when they start with a coefficient of a byte's size whose code the lookup
/// holds, else 0. From the lowest: 4 bits of how many bits it takes, 4 of the
/// positions before the first coefficient, 5 of those before the second,
/// [`ENDS`], then a byte each for the two. Without a second they are the same.
type Pairs = [u32; 1 << LOOKAHEAD];

/// The block ends after the pair, by an end-of-band run of its own.
const ENDS: u32 = 1 << 13;

/// The pairs of a table's codes.
fn pairs(ac: &HuffTable) -> Option<Box<Pairs>> {
    let fast = ac.fast_ac.as_deref()?;
    // What a second symbol adds to an entry, with the bits it takes lowest, more
    // than there are when it cannot be one.
    let small = |f: i32| (-128..128).contains(&(f >> 16));
    let mut second = [15u32; 1 << LOOKAHEAD];
    for (add, &f) in second.iter_mut().zip(fast) {
        let (len, run) = ((f & 63) as u32, (f >> 8 & 15) as u32);
        if f >> 16 != 0 && small(f) {
            *add = len | (run + 1) << 8 | ((f >> 16) as u32) << 24;
        } else if f >> 16 == 0 && f != 0 && run == 0 {
            *add = len | ENDS;
        }
    }
    let mut pairs = Box::new([0u32; 1 << LOOKAHEAD]);
    let mut i = 0;
    while i < pairs.len() {
        let f = fast[i];
        if f >> 16 == 0 || !small(f) {
            i += 1;
            continue;
        }
        // Every entry that starts with this symbol, the bits after it counting
        // up from 0.
        let (len, run, v) = ((f & 63) as u32, (f >> 8 & 15) as u32, (f >> 16) as u32 & 255);
        let left = LOOKAHEAD - len;
        let one = len | run << 4 | run << 8 | v << 16;
        for (j, pair) in pairs[i..i + (1 << left)].iter_mut().enumerate() {
            let add = second[j << len];
            let add = if add & 15 > left { 0 } else { add };
            // Alone, or before the end, the first stands in for the second.
            *pair = one + add + if add >> 24 == 0 { v << 24 } else { 0 };
        }
        i += 1 << left;
    }
    Some(pairs)
}

/// A first scan of a band.
struct First<'l, 'd> {
    course: Course<'l, 'd>,
    fast: &'l [i32; 1 << LOOKAHEAD],
    pairs: &'l Pairs,
    /// Other lanes may write other coefficients of the same blocks.
    blocks: &'l [[Cell<i16>; 64]],
    fills: &'l [Cell<u64>],
    hot: FirstHot,
}

#[derive(Clone, Copy)]
struct FirstHot {
    head: ReadHead,
    at: usize,
    k: u32,
    mask: u64,
}

impl Lane for First<'_, '_> {
    type Hot = FirstHot;

    fn hot(&self) -> FirstHot {
        self.hot
    }

    fn keep(&mut self, hot: FirstHot) {
        *self.course.head = hot.head;
        self.hot = hot;
    }

    #[inline(always)]
    fn begin(&mut self, hot: &mut FirstHot) -> Result<bool, Error> {
        loop {
            let Some(at) = self.course.next(&mut hot.head)? else { return Ok(false) };
            if *self.course.run > 0 {
                *self.course.run -= 1;
                continue;
            }
            (hot.at, hot.k, hot.mask) = (at, self.course.ss, 0);
            return Ok(true);
        }
    }

    #[inline(always)]
    fn symbol(&mut self, hot: &mut FirstHot) -> Result<bool, Error> {
        let bytes = self.course.iv.bytes();
        let w = hot.head.ahead(bytes);
        let e = self.pairs[(hot.head.top() >> (64 - LOOKAHEAD)) as usize];
        let first = hot.k + (e >> 4 & 15);
        // A coefficient on the band's last position ends the block, and the
        // bits after it are the next one's.
        if e != 0 && first < self.course.se {
            let second = hot.k + (e >> 8 & 31);
            let (v, v2) = (i16::from((e >> 16) as i8), i16::from((e >> 24) as i8));
            let blk = &self.blocks[hot.at];
            blk[natural(first as usize)].set(v.wrapping_mul(self.course.bit));
            blk[natural(second as usize)].set(v2.wrapping_mul(self.course.bit));
            hot.mask |= 1u64.wrapping_shl(first) | 1u64.wrapping_shl(second);
            hot.k = second + 1 + (e & ENDS) / (ENDS / 64);
            hot.head.step(w, e & 15);
            if hot.k <= self.course.se {
                return Ok(false);
            }
            if second > self.course.se {
                return Err(Error::Corrupt("a run past the end of its band"));
            }
            let fill = &self.fills[hot.at];
            fill.set(fill.get() | hot.mask);
            return Ok(true);
        }
        let f = self.fast[(hot.head.top() >> (64 - LOOKAHEAD)) as usize];
        let done = if f >> 16 != 0 {
            let k = hot.k + ((f >> 8) & 15) as u32;
            let v = ((f >> 16) as i16).wrapping_mul(self.course.bit);
            self.put(hot, k, v);
            hot.head.step(w, (f & 63) as u32);
            hot.k > self.course.se
        } else if f != 0 {
            let (r, len) = (((f >> 8) & 15) as u32, (f & 63) as u32);
            *self.course.run = (1u32 << r) + top_bits(w << (len - r), r) as u32 - 1;
            hot.head.step(w, len);
            true
        } else {
            self.long(hot, w)?
        };
        if done {
            // Any run past the band ends its block, so this sees it.
            if hot.k > self.course.se + 1 {
                return Err(Error::Corrupt("a run past the end of its band"));
            }
            let fill = &self.fills[hot.at];
            fill.set(fill.get() | hot.mask);
        }
        Ok(done)
    }
}

impl First<'_, '_> {
    /// Write a coefficient. One past the band goes anywhere in the block, as the
    /// lane ends there with an error.
    #[inline(always)]
    fn put(&mut self, hot: &mut FirstHot, k: u32, v: i16) {
        self.blocks[hot.at][natural(k as usize)].set(v);
        hot.mask |= 1u64.wrapping_shl(k);
        hot.k = k + 1;
    }

    /// A symbol the fast table lacks.
    #[inline(always)]
    fn long(&mut self, hot: &mut FirstHot, w: u64) -> Result<bool, Error> {
        let (len, sym) = self.course.ac.code((hot.head.top() >> 48) as u32)?;
        let (r, s) = (u32::from(sym >> 4), u32::from(sym & 15));
        if s != 0 {
            let k = hot.k + r;
            let v = (extend(top_bits(w << len, s) as u32, s) as i16).wrapping_mul(self.course.bit);
            if v == 0 {
                return Err(Error::Corrupt("a coefficient of no value"));
            }
            self.put(hot, k, v);
            hot.head.step(w, len + s);
        } else if r != 15 {
            *self.course.run = (1u32 << r) + top_bits(w << len, r) as u32 - 1;
            hot.head.step(w, len + r);
            return Ok(true);
        } else {
            hot.k += 16;
            hot.head.step(w, len);
        }
        Ok(hot.k > self.course.se)
    }
}

/// What the next bits of a refinement say, by the first [`LOOKAHEAD`] of them,
/// as `bits | run << 8 | coded << 16`: how many bits the code and a new
/// coefficient's sign take, the zeros before it, and whether there is one. An
/// end-of-band run has [`BAND`] with its code's length and its size, and a code
/// longer than the lookup has [`BAND`] alone.
type Steps = [u32; 1 << LOOKAHEAD];

const BAND: u32 = 1 << 31;

/// The steps of a table's codes.
fn steps(ac: &HuffTable) -> Box<Steps> {
    let mut steps = Box::new([BAND; 1 << LOOKAHEAD]);
    for (step, &e) in steps.iter_mut().zip(ac.lut.iter()) {
        let (len, run, coded) = (u32::from(e & 63), u32::from(e >> 12), u32::from(e >> 8 & 15 != 0));
        if len > 0 {
            let band = if coded == 0 && run != 15 { BAND } else { 0 };
            *step = (len + coded) | run << 8 | coded << 16 | band;
        }
    }
    steps
}

/// The positions of the set bits in the low `BYTES` bytes of `gaps`, in order,
/// then 64 for at least 16 more. `list` may hold those of another block.
#[inline(always)]
fn positions<const BYTES: usize>(gaps: u64, list: &mut [u8; 128]) {
    const ONES: u64 = 0x0101_0101_0101_0101;
    // Set bits per byte, then how many the bytes below each hold.
    let pairs = gaps - ((gaps >> 1) & 0x5555_5555_5555_5555);
    let quads = (pairs & 0x3333_3333_3333_3333) + ((pairs >> 2) & 0x3333_3333_3333_3333);
    let counts = (quads + (quads >> 4)) & 0x0F0F_0F0F_0F0F_0F0F;
    let below = counts.wrapping_mul(ONES) << 8;
    let mut at = 0;
    for j in 0..BYTES {
        // Eight at a time, those past the byte's own set bits for the next to
        // write over.
        at = (below >> (8 * j)) as usize & 127;
        let here = u64::from_le_bytes(NTH_IN_BYTE[(gaps >> (8 * j)) as usize & 255]) + ONES * (8 * j as u64);
        if let Some(to) = list.get_mut(at..at + 8) {
            to.copy_from_slice(&here.to_le_bytes());
        }
    }
    at += (counts >> (8 * (BYTES - 1))) as usize & 127;
    if let Some(to) = list.get_mut(at..at + 16) {
        to.copy_from_slice(&[64; 16]);
    }
}

/// A scan that refines a band.
struct Refine<'l, 'd> {
    course: Course<'l, 'd>,
    blocks: Vec<i16>,
    fills: Vec<u64>,
    steps: &'l Steps,
    /// The zigzag positions of the band.
    span: u64,
    /// The block's positions without a coefficient so far.
    list: [u8; 128],
    hot: RefineHot,
}

#[derive(Clone, Copy)]
struct RefineHot {
    head: ReadHead,
    at: usize,
    /// How many of `list` the scan has passed.
    passed: u32,
    /// The positions with a coefficient, before this scan and now.
    prior: u64,
    mask: u64,
    /// The correction bits so far, the last lowest, and how many.
    gathered: u64,
    taken: u32,
}

impl Refine<'_, '_> {
    /// The corrections of the block's prior coefficients from the scan's
    /// position on, then the block is done.
    #[inline(always)]
    fn finish(&mut self, hot: &mut RefineHot, rest: bool) {
        if rest {
            let bytes = self.course.iv.bytes();
            let count = (hot.prior & self.span).count_ones() - hot.taken;
            if count <= STEP_MAX {
                let w = hot.head.ahead(bytes);
                hot.gathered = (hot.gathered << count) | top_bits(w, count);
                hot.head.step(w, count);
            } else {
                gather_far(&mut hot.head, bytes, 0, count, &mut hot.gathered);
            }
            hot.taken += count;
            *self.course.run -= 1;
        }
        self.fills[hot.at] = hot.mask;
        let blk: &mut [i16; 64] = (&mut self.blocks[hot.at * 64..hot.at * 64 + 64]).try_into().unwrap();
        settle(blk, hot.prior & self.span, hot.gathered, hot.taken, self.course.bit);
    }
}

impl Lane for Refine<'_, '_> {
    type Hot = RefineHot;

    fn hot(&self) -> RefineHot {
        self.hot
    }

    fn keep(&mut self, hot: RefineHot) {
        *self.course.head = hot.head;
        self.hot = hot;
    }

    #[inline(always)]
    fn begin(&mut self, hot: &mut RefineHot) -> Result<bool, Error> {
        loop {
            let Some(at) = self.course.next(&mut hot.head)? else { return Ok(false) };
            let fill = self.fills[at];
            (hot.at, hot.prior, hot.mask, hot.gathered, hot.taken) = (at, fill, fill, 0, 0);
            if *self.course.run > 0 {
                self.finish(hot, true);
                continue;
            }
            hot.passed = 0;
            // The first half does for most blocks.
            positions::<4>(self.span & !fill, &mut self.list);
            return Ok(true);
        }
    }

    #[inline(always)]
    fn symbol(&mut self, hot: &mut RefineHot) -> Result<bool, Error> {
        let bytes = self.course.iv.bytes();
        let w = hot.head.ahead(bytes);
        let mut step = self.steps[(hot.head.top() >> (64 - LOOKAHEAD)) as usize];
        if step & BAND != 0 {
            let (mut len, mut r) = (step & 63, step >> 8 & 15);
            if len == 0 {
                let sym;
                (len, sym) = self.course.ac.code((hot.head.top() >> 48) as u32)?;
                let coded = u32::from(sym & 15 != 0);
                r = u32::from(sym >> 4);
                step = (len + coded) | r << 8 | coded << 16;
            }
            if step >> 16 & 1 == 0 && r != 15 {
                *self.course.run = (1u32 << r) + top_bits(w << len, r) as u32;
                hot.head.step(w, len + r);
                self.finish(hot, true);
                return Ok(true);
            }
        }
        let zero = hot.passed + (step >> 8 & 15);
        let mut k = u32::from(self.list[zero as usize & 127]);
        if k > 63 {
            // Past the first half, or the band.
            positions::<8>(self.span & !hot.prior, &mut self.list);
            k = u32::from(self.list[zero as usize & 127]);
        }
        // Before the count of corrections, which is right only inside the band
        // and which the reader follows.
        if k > 63 {
            return Err(Error::Corrupt("a run past the end of its band"));
        }
        // The code, the new coefficient's sign bit, then the corrections of the
        // prior coefficients passed, those before `k` that no list entry is.
        let after = step & 63;
        let turned = w.rotate_left(after);
        let count = k - self.course.ss - zero - hot.taken;
        if after + count <= STEP_MAX {
            hot.gathered = (hot.gathered << count) | top_bits(turned, count);
            hot.head.step(w, after + count);
        } else {
            gather_far(&mut hot.head, bytes, after, count, &mut hot.gathered);
        }
        hot.taken += count;
        hot.passed = zero + 1;
        if step >> 16 & 1 == 1 {
            let bit = self.course.bit;
            let positive = turned & 1 == 1;
            self.blocks[hot.at * 64 + natural(k as usize)] = if positive { bit } else { bit.wrapping_neg() };
            hot.mask |= 1 << k;
        }
        if k >= self.course.se {
            self.finish(hot, false);
            return Ok(true);
        }
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::drawn::{self, Rng, Table, runs_and_sizes, seeds};

    #[test]
    fn positions_are_the_set_bits_in_order() {
        let mut r = Rng::new(7);
        let mut list = [9; 128];
        for _ in 0..if cfg!(miri) { 200 } else { 300_000 } {
            let gaps = match r.below(4) {
                0 => r.next(),
                1 => r.next() & r.next() & r.next(),
                2 => !(r.next() & r.next()),
                _ => u64::MAX << r.below(64),
            };
            let want = |low: u64| (0..64u8).filter(|&k| low >> k & 1 == 1).chain([64; 16]).collect::<Vec<_>>();
            for (low, eight) in [(gaps & 0xFFFF_FFFF, false), (gaps, true)] {
                if eight { positions::<8>(gaps, &mut list) } else { positions::<4>(gaps, &mut list) }
                let want = want(low);
                assert_eq!(list[..want.len()], want, "{gaps:#x}");
            }
        }
    }

    #[test]
    fn a_lookup_is_its_codes_taken_one_by_one() {
        let (mut two, mut ends) = (0, 0);
        for seed in seeds(400, 3) {
            let mut r = Rng::new(seed);
            let long = r.of(&[0, 1, 8]);
            let sizes = r.of(&[1, 4, 9, 15]);
            let ac = Table::draw(&mut r, &runs_and_sizes(sizes), long).huff(true);
            let (pairs, steps) = (pairs(&ac).unwrap(), steps(&ac));
            for pattern in 0..1u32 << LOOKAHEAD {
                // The code at a bit of the pattern, if it and its magnitude end
                // inside, as run, size, value and where it ends.
                let code = |at: u32| {
                    let (len, symbol) = ac.code(pattern << (16 - LOOKAHEAD) << at & 0xFFFF).ok()?;
                    let (run, size) = (u32::from(symbol >> 4), u32::from(symbol & 15));
                    let end = at + len + size;
                    (end <= LOOKAHEAD).then(|| (run, size, extend(pattern >> (LOOKAHEAD - end) & ((1 << size) - 1), size), end))
                };
                let small = |v: i32| (-128..128).contains(&v);
                let e = pairs[pattern as usize];
                let read = (e & 15, e >> 4 & 15, e >> 8 & 31, e & ENDS != 0, (e >> 16) as i8, (e >> 24) as i8);
                let want = match code(0) {
                    Some((run, size, v, end)) if size > 0 && small(v) => match code(end) {
                        Some((run2, size2, v2, end2)) if size2 > 0 && small(v2) => {
                            two += 1;
                            (end2, run, run + 1 + run2, false, v as i8, v2 as i8)
                        }
                        Some((0, 0, _, end2)) => {
                            ends += 1;
                            (end2, run, run, true, v as i8, v as i8)
                        }
                        _ => (end, run, run, false, v as i8, v as i8),
                    },
                    _ => (0, 0, 0, false, 0, 0),
                };
                assert_eq!(read, want, "seed {seed} pattern {pattern:011b}");
                let step = steps[pattern as usize];
                let want = match ac.code(pattern << (16 - LOOKAHEAD)) {
                    Ok((len, symbol)) if len <= LOOKAHEAD => {
                        let (run, coded) = (u32::from(symbol >> 4), u32::from(symbol & 15 != 0));
                        (len + coded, run, coded, coded == 0 && run < 15)
                    }
                    _ => (0, 0, 0, true),
                };
                assert_eq!((step & 255, step >> 8 & 255, step >> 16 & 1, step & BAND != 0), want, "seed {seed} pattern {pattern:011b}");
            }
        }
        assert!(cfg!(miri) || two > 1000 && ends > 100, "{two} {ends}");
    }

    #[test]
    fn turns_give_the_coefficients_a_scan_after_a_scan_gives() {
        let (mut all, mut whole) = (0, 0);
        for seed in seeds(500, 4) {
            let mut r = Rng::new(seed);
            let blocks = 1 + r.below(if cfg!(miri) { 30 } else { 600 });
            let sound = r.one_in(2);
            let mut d = drawn::progressive(&mut r, blocks, sound);
            let hurt = !sound && r.one_in(4);
            if hurt {
                d.damage(&mut r);
            }
            let (st, frame, scan, at) = drawn::open(&d.data);
            let g = Geometry::new(&frame).unwrap();
            let want = super::super::scan_after_scan(&d.data, &mut st.clone(), &frame, &g, scan.clone(), at, false).unwrap();
            let Some(mut going) = begin(&d.data, st, &frame, &g, &scan, at) else {
                assert!(hurt || d.data.windows(2).filter(|w| *w == [0xFF, 0xDA]).count() > MOST_SCANS, "seed {seed}");
                continue;
            };
            all += 1;
            let plan = Plan::new(&going);
            let most = 1 + r.below(g.mcuy);
            let mut store = Store::new(&frame, &g, most).unwrap();
            let mut same = Vec::new();
            let mut done = Ok(());
            for my in (0..g.mcuy).step_by(most) {
                let turn = Turn { plan: &plan, frame: &frame, g: &g, rows: my..(my + most).min(g.mcuy) };
                store.clear(&g, turn.rows.len());
                done = turn.run(&mut going, &mut store);
                if done.is_err() {
                    break;
                }
                for (c, &(_, v)) in g.factors.iter().enumerate() {
                    let (from, n) = (my * v * store.stride[c], turn.rows.len() * v * store.stride[c]);
                    same.push(store.blocks[c][..64 * n] == want.blocks[c][64 * from..][..64 * n] && store.fill[c][..n] == want.fill[c][from..][..n]);
                }
            }
            let done = done.is_ok() && going.iter().all(|s| !s.iv.ran_out(&s.head));
            assert!(done || !sound, "seed {seed}");
            assert!(!done || hurt || !d.strayed, "seed {seed}: a run past its band passed");
            assert!(!done || same.iter().all(|&x| x), "seed {seed}");
            whole += usize::from(done);
        }
        assert!(5 * whole > 3 * all, "{whole} of {all} frames");
    }

    #[test]
    #[cfg_attr(all(miri, target_arch = "aarch64", not(petunia_force_scalar)), ignore = "Miri lacks an instruction of the transforms")]
    fn a_window_of_a_frame_in_turns_is_that_of_the_whole_frame() {
        for seed in seeds(250, 4) {
            let mut r = Rng::new(seed);
            let blocks = 1 + r.below(if cfg!(miri) { 100 } else { 800 });
            let d = drawn::progressive(&mut r, blocks, true);
            let (mut st, frame, scan, at) = drawn::open(&d.data);
            let g = Geometry::new(&frame).unwrap();
            let shift = r.below(4) as u32;
            let (w, h) = ((frame.width as usize).div_ceil(1 << shift), (frame.height as usize).div_ceil(1 << shift));
            let (x0, y0) = (r.below(w), r.below(h));
            let (x1, y1) = (x0 + 1 + r.below(w - x0), y0 + 1 + r.below(h - y0));
            let convert = if frame.comps.len() == 1 { Convert::Gray } else { Convert::Interleave };
            let row = (x1 - x0) * convert.channels();
            let qts: Vec<_> = frame.comps.iter().map(|c| Quantiser::coded(&st.qt[usize::from(c.tq)].unwrap().map(i32::from))).collect();
            let decoded = |f: &mut dyn FnMut(&mut Sink<'_>)| {
                let mut out = vec![std::mem::MaybeUninit::new(0x5Au8); row * (y1 - y0)];
                f(&mut Sink { rows: crate::decode::Rows::Strided { out: &mut out, stride: row }, x0, x1, y0, y1, shift });
                // SAFETY: a decode writes only bytes with a value.
                #[allow(unsafe_code)]
                out.into_iter().map(|b| unsafe { b.assume_init() }).collect::<Vec<u8>>()
            };
            let mut done = false;
            let got = decoded(&mut |sink| done = decode(&d.data, st.clone(), &frame, &g, &scan, at, &qts, convert, sink));
            if !done {
                continue;
            }
            let store = super::super::scan_after_scan(&d.data, &mut st, &frame, &g, scan.clone(), at, false).unwrap();
            let want = decoded(&mut |sink| {
                let mut planes = Planes::new(&frame, &g, convert, x0, x1, shift);
                let first = planes.first_mcu_row(y0);
                planes.start_at(first);
                for my in first..planes.mcu_rows_for(y1) {
                    planes.transform_store_row(&store, my, my, &g, &qts, &mut [0; 64]);
                    planes.finish_mcu_row(my, sink);
                }
            });
            assert!(got == want, "seed {seed}");
        }
    }
}
