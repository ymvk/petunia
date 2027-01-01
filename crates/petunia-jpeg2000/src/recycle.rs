// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Per-thread reuse of the large sample buffers a tile decode makes and drops.
//!
//! A tile's decode goes through several planes the size of a component: its
//! subbands' coefficients, their dequantised values, each wavelet level's
//! output and the rounded samples. Freed at the end of every tile, megabytes of
//! them reach the top of the heap at once, and an allocator that gives the top
//! back to the system then faults the same pages in, zeroed, for the next tile:
//! on Linux that cost a JPEG 2000 tile one tenth of its decode. Buffers that go
//! back here are kept for the next tile of the same thread instead.
//!
//! A buffer comes out of [`zeroed`] like `vec![0; n]`, or of [`overwritten`]
//! holding whatever it last held, for a caller that writes every element, and
//! goes back with [`give`]; one never given back is freed as usual. A thread
//! keeps at most [`KEEP_COUNT`] buffers and [`KEEP_BYTES`] of either kind, and
//! none shorter than [`MIN_LEN`].

use std::cell::RefCell;

/// Fewer elements than this are left to the allocator. Small buffers are kept
/// too, since a kept one skips the zeroing a fresh one pays.
const MIN_LEN: usize = 1 << 10;

/// The most buffers of one element type a thread keeps.
const KEEP_COUNT: usize = 64;

/// The most bytes of one element type a thread keeps.
const KEEP_BYTES: usize = 4 << 20;

/// An element type the pool keeps buffers of.
pub(crate) trait Pooled: Copy + Default + 'static {
    fn pool<R>(f: impl FnOnce(&mut Vec<Vec<Self>>) -> R) -> Option<R>;
    /// A value no decode writes, different for each `seed`.
    #[cfg(any(debug_assertions, petunia_poison_reuse))]
    fn poison(seed: u32) -> Self;
}

/// Scratch buffers for HT refinement passes (`z_blk >= 2`), kept per thread so
/// multi-pass HT code-blocks avoid five heap allocations per block.
#[derive(Default)]
pub(crate) struct HtRefineScratch {
    pub mu: Vec<u64>,
    pub sgn: Vec<u8>,
    pub sig: Vec<u8>,
    pub r: Vec<u8>,
    pub z: Vec<u8>,
}

/// Buffers of the two-scan HT cleanup decoder (`ht_cleanup`), kept per thread.
#[derive(Default)]
pub(crate) struct HtCleanupScratch {
    pub vlc: Vec<u8>,
    pub mag: Vec<u8>,
    pub quads: Vec<u32>,
    pub north: Vec<u16>,
    pub exps: Vec<u32>,
    pub rows: Vec<i32>,
    /// A 16-bit block's rows, for a block of an odd width or height.
    pub rows16: Vec<i16>,
}

thread_local! {
    static HT_CLEAN: RefCell<Option<HtCleanupScratch>> = const { RefCell::new(None) };
    /// The second block's buffers, when two blocks are decoded side by side.
    static HT_CLEAN_2: RefCell<Option<HtCleanupScratch>> = const { RefCell::new(None) };
}

/// Tests turn the two-scan cleanup decoder off, on every thread, to compare it
/// with the one-scan decoder over the same streams.
#[cfg(test)]
pub(crate) static ONE_SCAN_ONLY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Tests turn off bands decoded as the output reaches them, to compare that
/// decode with the one that decodes every block first.
#[cfg(test)]
pub(crate) static EAGER_ONLY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Tile decodes that built lazy bands, decodes run again eagerly after one
/// failed, and those that the eager run then decoded, with the lazy error.
#[cfg(test)]
pub(crate) static LAZY_BUILT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(test)]
pub(crate) static EAGER_RETRIES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(test)]
pub(crate) static RECOVERED: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// The largest bound a 16-bit output row reached, and the tiles whose rows
/// were too wide for 16 bits and were made in 32.
#[cfg(test)]
pub(crate) static NARROW_PEAK: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
#[cfg(test)]
pub(crate) static NARROW_FALLBACKS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Whether a single-tile decode may leave its bands to be decoded as the
/// output reaches them (always, outside tests).
pub(crate) fn lazy_bands() -> bool {
    #[cfg(test)]
    {
        !EAGER_ONLY.load(std::sync::atomic::Ordering::Relaxed)
    }
    #[cfg(not(test))]
    {
        true
    }
}

/// Blocks the two-scan cleanup decoder has started on, so a test can tell
/// that its reference arm never ran it.
#[cfg(test)]
pub(crate) static TWO_SCAN_BLOCKS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
thread_local! {
    /// How often this thread asked a tag tree whether a packet includes a
    /// code-block.
    pub(crate) static ASKED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Whether HT cleanup blocks go to the two-scan decoder (always, outside
/// tests).
pub(crate) fn two_scan_cleanup() -> bool {
    #[cfg(test)]
    {
        !ONE_SCAN_ONLY.load(std::sync::atomic::Ordering::Relaxed)
    }
    #[cfg(not(test))]
    {
        true
    }
}

type CleanupSlot = std::thread::LocalKey<RefCell<Option<HtCleanupScratch>>>;

fn take_from(slot: &'static CleanupSlot) -> HtCleanupScratch {
    slot.try_with(|c| c.try_borrow_mut().ok().and_then(|mut s| s.take())).ok().flatten().unwrap_or_default()
}

/// The bytes `v` holds on to.
fn held<T>(v: &Vec<T>) -> usize {
    v.capacity() * size_of::<T>()
}

impl HtCleanupScratch {
    fn held(&self) -> usize {
        let Self { vlc, mag, quads, north, exps, rows, rows16 } = self;
        held(vlc) + held(mag) + held(quads) + held(north) + held(exps) + held(rows) + held(rows16)
    }
}

/// Keeps `scratch` for the thread's next block, unless a segment far longer
/// than any an encoder writes grew it past [`KEEP_BYTES`].
fn give_to(slot: &'static CleanupSlot, scratch: HtCleanupScratch) {
    if scratch.held() > KEEP_BYTES {
        return;
    }
    let _ = slot.try_with(|c| {
        if let Ok(mut s) = c.try_borrow_mut() {
            *s = Some(scratch);
        }
    });
}

pub(crate) fn take_ht_cleanup() -> HtCleanupScratch {
    take_from(&HT_CLEAN)
}

pub(crate) fn give_ht_cleanup(scratch: HtCleanupScratch) {
    give_to(&HT_CLEAN, scratch);
}

/// Buffers for two blocks decoded side by side.
pub(crate) fn take_ht_cleanup_pair() -> (HtCleanupScratch, HtCleanupScratch) {
    (take_from(&HT_CLEAN), take_from(&HT_CLEAN_2))
}

pub(crate) fn give_ht_cleanup_pair(a: HtCleanupScratch, b: HtCleanupScratch) {
    give_to(&HT_CLEAN, a);
    give_to(&HT_CLEAN_2, b);
}

thread_local! {
    static F32: RefCell<Vec<Vec<f32>>> = const { RefCell::new(Vec::new()) };
    static I32: RefCell<Vec<Vec<i32>>> = const { RefCell::new(Vec::new()) };
    static T1: RefCell<Option<(Vec<u64>, Vec<u32>)>> = const { RefCell::new(None) };
    static HT_REF: RefCell<Option<HtRefineScratch>> = const { RefCell::new(None) };
}

pub(crate) fn take_ht_refine() -> HtRefineScratch {
    HT_REF
        .try_with(|c| c.try_borrow_mut().ok().and_then(|mut s| s.take()))
        .ok()
        .flatten()
        .unwrap_or_default()
}

pub(crate) fn give_ht_refine(scratch: HtRefineScratch) {
    let _ = HT_REF.try_with(|c| {
        if let Ok(mut s) = c.try_borrow_mut() {
            *s = Some(scratch);
        }
    });
}

/// Take a thread-local Tier-1 scratch pair `(cols, mag)`, if one is cached.
pub(crate) fn take_t1() -> (Vec<u64>, Vec<u32>) {
    T1.try_with(|c| c.try_borrow_mut().ok().and_then(|mut s| s.take()))
        .ok()
        .flatten()
        .unwrap_or_default()
}

/// Return a Tier-1 scratch pair `(cols, mag)` to this thread's cache.
pub(crate) fn give_t1(cols: Vec<u64>, mag: Vec<u32>) {
    if cols.capacity() == 0 && mag.capacity() == 0 {
        return;
    }
    let _ = T1.try_with(|c| {
        if let Ok(mut s) = c.try_borrow_mut() {
            *s = Some((cols, mag));
        }
    });
}

impl Pooled for f32 {
    fn pool<R>(f: impl FnOnce(&mut Vec<Vec<Self>>) -> R) -> Option<R> {
        F32.try_with(|p| p.try_borrow_mut().ok().map(|mut p| f(&mut p))).ok().flatten()
    }
    #[cfg(any(debug_assertions, petunia_poison_reuse))]
    fn poison(seed: u32) -> Self {
        // Large and finite, so it survives the transforms visibly.
        1.0e7 + seed as f32
    }
}

impl Pooled for i32 {
    fn pool<R>(f: impl FnOnce(&mut Vec<Vec<Self>>) -> R) -> Option<R> {
        I32.try_with(|p| p.try_borrow_mut().ok().map(|mut p| f(&mut p))).ok().flatten()
    }
    #[cfg(any(debug_assertions, petunia_poison_reuse))]
    fn poison(seed: u32) -> Self {
        0x2000_0000 + seed as i32
    }
}

/// `n` zeros, in a kept buffer when one is large enough: the smallest such.
pub(crate) fn zeroed<T: Pooled>(n: usize) -> Vec<T> {
    match kept(n) {
        Some(mut v) => {
            v.clear();
            v.resize(n, T::default());
            v
        }
        None => vec![T::default(); n],
    }
}

/// `n` elements for a caller that writes every one of them before reading
/// any: a kept buffer as it was left, cut or extended to `n`, which skips the
/// pass that zeroes it, or zeros when none is kept.
pub(crate) fn overwritten<T: Pooled>(n: usize) -> Vec<T> {
    match kept(n) {
        Some(mut v) => {
            v.resize(n, T::default());
            // With debug assertions or `--cfg petunia_poison_reuse` the buffer
            // holds a value that changes per call instead, so a caller that
            // reads an element before writing it decodes differently each time.
            #[cfg(any(debug_assertions, petunia_poison_reuse))]
            {
                use std::sync::atomic::{AtomicU32, Ordering};
                static CALLS: AtomicU32 = AtomicU32::new(0);
                let seed = CALLS.fetch_add(1, Ordering::Relaxed) % 1024;
                v.fill(T::poison(seed));
            }
            v
        }
        None => vec![T::default(); n],
    }
}

/// The smallest kept buffer that holds `n` elements, taken out of the pool.
fn kept<T: Pooled>(n: usize) -> Option<Vec<T>> {
    if n < MIN_LEN {
        return None;
    }
    T::pool(|p| {
        let best = (0..p.len()).filter(|&i| p[i].capacity() >= n).min_by_key(|&i| p[i].capacity())?;
        Some(p.swap_remove(best))
    })
    .flatten()
}

/// Keep `v` for a later [`zeroed`] on this thread, or free it when it is small
/// or the thread already keeps enough. A kept buffer makes way for a larger one.
pub(crate) fn give<T: Pooled>(v: Vec<T>) {
    let bytes = |v: &Vec<T>| v.capacity() * std::mem::size_of::<T>();
    if v.capacity() < MIN_LEN || bytes(&v) > KEEP_BYTES {
        return;
    }
    T::pool(move |p| {
        let mut held: usize = p.iter().map(bytes).sum();
        // Make room by dropping the smallest kept buffers, while they are
        // smaller than this one.
        while held + bytes(&v) > KEEP_BYTES || p.len() >= KEEP_COUNT {
            let Some(small) = (0..p.len()).min_by_key(|&i| p[i].capacity()) else { break };
            if p[small].capacity() >= v.capacity() {
                return;
            }
            held -= bytes(&p[small]);
            p.swap_remove(small);
        }
        p.push(v);
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_given_buffer_comes_back_zeroed() {
        let mut v = zeroed::<i32>(MIN_LEN * 2);
        v.iter_mut().for_each(|x| *x = 7);
        let at = v.as_ptr();
        give(v);
        let w = zeroed::<i32>(MIN_LEN);
        assert_eq!(w.as_ptr(), at, "the kept buffer is reused");
        assert_eq!(w.len(), MIN_LEN);
        assert!(w.iter().all(|&x| x == 0));
    }

    #[test]
    fn block_scratch_grown_past_the_limit_is_not_kept() {
        for (len, kept) in [(KEEP_BYTES / 2, true), (KEEP_BYTES + 1, false)] {
            give_ht_cleanup(HtCleanupScratch { mag: Vec::with_capacity(len), ..Default::default() });
            assert_eq!(take_ht_cleanup().mag.capacity() >= len, kept, "{len} bytes");
        }
    }

    #[test]
    fn an_overwritten_buffer_has_the_length_asked_for() {
        give(vec![3.0f32; MIN_LEN * 2]);
        let v = overwritten::<f32>(MIN_LEN);
        assert_eq!(v.len(), MIN_LEN);
        give(v);
        assert_eq!(overwritten::<f32>(MIN_LEN + 5).len(), MIN_LEN + 5);
    }

    #[cfg(any(debug_assertions, petunia_poison_reuse))]
    #[test]
    fn a_reused_buffer_is_poisoned_differently_each_time() {
        give(vec![0i32; MIN_LEN]);
        let a = overwritten::<i32>(MIN_LEN);
        let first = a[0];
        give(a);
        let b = overwritten::<i32>(MIN_LEN);
        assert!(first != 0 && b[0] != 0 && b[0] != first);
    }

    #[test]
    fn small_and_oversized_buffers_are_not_kept_and_the_budget_holds() {
        give(vec![1.0f32; MIN_LEN - 1]);
        give(vec![1.0f32; KEEP_BYTES / 4 + 1]);
        assert_eq!(f32::pool(|p| p.len()), Some(0));
        for _ in 0..64 {
            give(vec![0.0f32; MIN_LEN * 4]);
        }
        let held = f32::pool(|p| p.iter().map(|v| v.capacity() * 4).sum::<usize>()).unwrap();
        assert!(held <= KEEP_BYTES, "{held} bytes kept");
    }
}

#[cfg(test)]
mod two_scan_against_one_scan {
    use std::sync::atomic::Ordering::Relaxed;
    use std::sync::Mutex;

    /// Where the panics since the last look happened, as `file:line`.
    static PANICS: Mutex<Vec<String>> = Mutex::new(Vec::new());

    /// Whether a panic site lies in the two-scan decoder or its kernel.
    fn in_new_code(site: &str) -> bool {
        site.contains("ht_cleanup.rs") || site.contains("htj2k.rs")
    }

    /// Decode HTJ2K tiles with bits flipped at random, once with the two-scan
    /// cleanup decoder and once with the one-scan decoder alone: neither may
    /// panic, both must agree on success, and on the bytes when they succeed.
    ///
    /// The tiles come from the folder `PETUNIA_HT_MUTATE_TILES` names (raw
    /// codestreams); without it the test does nothing.
    /// `PETUNIA_HT_MUTATE_ROUNDS` (default 200) and `PETUNIA_HT_MUTATE_FLIPS`
    /// (bits flipped a round, at most; default 8) size it, `PETUNIA_HT_MUTATE_HEADER=1`
    /// lets flips land in the main header too, and
    /// `PETUNIA_HT_MUTATE_THREADS` (default 1) is the Tier-1 thread budget, so
    /// the many-thread block path is tested too. Run it alone (the
    /// switch between the decoders is global) and in release. A debug build
    /// stops at integer overflows that malformed streams reach in the one-scan
    /// decoder and the transform: there the test fails only on a panic inside
    /// the two-scan decoder or its kernel, and counts the others by site.
    #[test]
    fn mutated_streams_decode_the_same() {
        let Ok(dir) = std::env::var("PETUNIA_HT_MUTATE_TILES") else { return };
        let var = |k: &str, d: u64| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let mut files: Vec<_> = std::fs::read_dir(dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "bin" || x == "j2k" || x == "jhc" || x == "j2c"))
            .collect();
        files.sort();
        let rounds = var("PETUNIA_HT_MUTATE_ROUNDS", 200) as usize;
        // With no flips at all, the streams themselves.
        let most = var("PETUNIA_HT_MUTATE_FLIPS", 8);
        let threads = var("PETUNIA_HT_MUTATE_THREADS", 1) as usize;
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let (mut same_ok, mut same_err) = (0, 0);
        let mut old_sites = std::collections::BTreeMap::<String, usize>::new();
        let (mut two_blocks, mut one_blocks) = (0, 0);
        for round in 0..rounds {
            let path = &files[round % files.len()];
            let mut bytes = std::fs::read(path).unwrap();
            // Leave the main header alone, so most flips land in the blocks,
            // unless `PETUNIA_HT_MUTATE_HEADER` asks for flips anywhere.
            let body = if var("PETUNIA_HT_MUTATE_HEADER", 0) == 1 { 0 } else { bytes.len().min(300) };
            let flips = if most == 0 { 0 } else { 1 + (next() % most) as usize };
            for _ in 0..flips {
                let at = body + (next() as usize) % (bytes.len() - body);
                bytes[at] ^= 1 << (next() % 8);
            }
            let wide = next() & 1 == 1;
            let run = |one_scan: bool, eager: bool| {
                super::ONE_SCAN_ONLY.store(one_scan, Relaxed);
                super::EAGER_ONLY.store(eager, Relaxed);
                let before = super::TWO_SCAN_BLOCKS.load(Relaxed);
                let r = std::panic::catch_unwind(|| {
                    crate::image::with_threads(threads, || {
                        if wide {
                            crate::decode::decode_tile_u16(&bytes).map(|t| t.data)
                        } else {
                            crate::decode::decode_tile_u8(&bytes).map(|t| t.data)
                        }
                    })
                });
                super::ONE_SCAN_ONLY.store(false, Relaxed);
                super::EAGER_ONLY.store(false, Relaxed);
                (r, super::TWO_SCAN_BLOCKS.load(Relaxed) - before)
            };
            // The decodes' panics are counted by site, the test's own reported.
            let plain = std::panic::take_hook();
            std::panic::set_hook(Box::new(|info| {
                let site = info.location().map_or_else(|| "?".into(), |l| format!("{}:{}", l.file(), l.line()));
                PANICS.lock().unwrap().push(site);
            }));
            let (two, ran_two) = run(false, false);
            let (one, ran_one) = run(true, false);
            // The same decode with every block decoded before the output.
            let (eager, _) = run(false, true);
            std::panic::set_hook(plain);
            two_blocks += ran_two;
            one_blocks += ran_one;
            let sites = std::mem::take(&mut *PANICS.lock().unwrap());
            if let Some(site) = sites.iter().find(|s| in_new_code(s)) {
                panic!("the two-scan decoder panicked at {site} on {} in round {round}", path.display());
            }
            if let (Ok(lazy), Ok(eager)) = (&two, &eager) {
                let same = match (lazy, eager) {
                    (Ok(a), Ok(b)) => a == b,
                    (Err(a), Err(b)) => a.to_string() == b.to_string(),
                    _ => false,
                };
                let show = |r: &crate::Result<Vec<u8>>| r.as_ref().map(|v| v.len()).map_err(|e| e.to_string());
                assert!(same, "{} in round {round}: lazy {:?}, eager {:?}", path.display(), show(lazy), show(eager));
            }
            let (Ok(two), Ok(one)) = (two, one) else {
                for site in sites {
                    *old_sites.entry(site).or_default() += 1;
                }
                continue;
            };
            match (two, one) {
                (Ok(a), Ok(b)) => {
                    assert!(a == b, "the bytes differ on {} in round {round}", path.display());
                    same_ok += 1;
                }
                (Err(a), Err(b)) => {
                    assert_eq!(a.to_string(), b.to_string(), "{} in round {round}", path.display());
                    same_err += 1;
                }
                (a, b) => {
                    if let Ok(dump) = std::env::var("PETUNIA_HT_MUTATE_DUMP") {
                        std::fs::write(dump, &bytes).unwrap();
                    }
                    panic!(
                        "{} in round {round}: two-scan {:?}, one-scan {:?}",
                        path.display(),
                        a.as_ref().map(|_| "ok").map_err(|e| e.to_string()),
                        b.as_ref().map(|_| "ok").map_err(|e| e.to_string())
                    )
                }
            }
        }
        let (built, retries) = (super::LAZY_BUILT.load(Relaxed), super::EAGER_RETRIES.load(Relaxed));
        let recovered = std::mem::take(&mut *super::RECOVERED.lock().unwrap());
        let kinds: std::collections::BTreeSet<&String> = recovered.iter().collect();
        eprintln!("retried for: {kinds:?}");
        eprintln!(
            "mutated streams: {same_ok} decoded alike, {same_err} failed alike; blocks through the two-scan \
             decoder: {two_blocks} in its arm, {one_blocks} in the reference arm; panics elsewhere: {old_sites:?}; \
             lazy tiles {built}, eager retries {retries}, retries that decoded {}; 16-bit rows' largest bound {}, \
             tiles made in 32 bits instead {}",
            recovered.len(),
            super::NARROW_PEAK.load(Relaxed),
            super::NARROW_FALLBACKS.load(Relaxed)
        );
        // A stream that decodes lazily never needs the eager run; and a lazy
        // decode that fails where the eager one succeeds can only have met a
        // coefficient wider than 16 bits.
        if most == 0 {
            assert_eq!(retries, 0, "valid streams ran again eagerly");
            assert!(threads > 1 || built > 0, "no tile was decoded lazily");
        }
        let range = "a coefficient wider than its band's magnitude bit-planes";
        let only_range = recovered.iter().all(|e| e.contains(range));
        assert!(only_range, "a lazy decode failed where the eager one decoded: {recovered:?}");
        assert_eq!(one_blocks, 0, "the reference arm ran the two-scan decoder");
        assert!(two_blocks > 0, "the two-scan decoder never ran");
        assert!(cfg!(debug_assertions) || old_sites.is_empty(), "a release decode panicked: {old_sites:?}");
    }
}
