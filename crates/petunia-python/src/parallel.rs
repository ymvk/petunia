// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Rust-side parallel tile iteration, exposed to Python as pull iterators.
//!
//! The core parallel tile walks are push-based, driving a sink from an internal
//! thread pool. This module bridges push to pull with a bounded queue. A
//! background thread runs the parallel walk with a sink that queues each decoded
//! tile, and the Python iterator takes one per step. The parallelism is in
//! the decode, with the interpreter lock released throughout, and the iterator
//! reacquires it only to move a finished buffer into an array.
//!
//! Two knobs are distinct from each other. `threads` is the degree of
//! parallelism, meaning how many tiles decode at once, and `queue` is the
//! queue's capacity, meaning how far ahead decoding runs before it blocks.
//! Keep `queue` at least `threads`, or a full queue starves the workers.
//! Tiles arrive in completion order rather than grid order, so every yielded
//! item carries its own coordinates.

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, TryLockError};
use std::thread::JoinHandle;

use petunia_core::{ChannelStorage, Error, Image, Plane, Result, TileOut as Tile, Tiles};
use pyo3::prelude::*;

use crate::convert::bytes_to_pyarray_dyn;
use crate::convert::array_to_numpy_as_held;
use crate::tile::TileItem;
use crate::to_pyerr;

/// Per-tile coordinate tuple `(col, row, x, y, width, height)`.
type Coords = (u32, u32, u32, u32, u32, u32);
type Msg = std::result::Result<Tile, Error>;

/// The tiles decoded and not yet asked for, at most `capacity` of them.
///
/// Threads wait here on a [`Condvar`] and not in a channel of the standard
/// library, whose waits on macOS use a semaphore that belongs to the thread
/// and that a forked child does not inherit. Once a thread had waited for a
/// tile that way, a walk in a child forked by it would end the child.
struct Queue {
    capacity: usize,
    state: Mutex<Queued>,
    /// A tile was queued, or the last one has been.
    filled: Condvar,
    /// A place came free, or nothing is wanted any more.
    freed: Condvar,
}

#[derive(Default)]
struct Queued {
    tiles: VecDeque<Msg>,
    /// No more tiles will come.
    ended: bool,
    /// No more tiles are wanted.
    closed: bool,
    /// The threads that wait for a place, and for a tile. Waking costs a
    /// system call even when no thread waits, so it is left out then.
    pushing: usize,
    taking: usize,
}

impl Queue {
    fn new(capacity: usize) -> Self {
        Queue { capacity: capacity.max(1), state: Mutex::default(), filled: Condvar::new(), freed: Condvar::new() }
    }

    /// The lock is held for a few instructions, so a thread that finds it
    /// taken tries again a few times before it sleeps.
    fn lock(&self) -> MutexGuard<'_, Queued> {
        for _ in 0..100 {
            match self.state.try_lock() {
                Ok(state) => return state,
                Err(TryLockError::Poisoned(state)) => return state.into_inner(),
                Err(TryLockError::WouldBlock) => std::hint::spin_loop(),
            }
        }
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The state, after a short wait for `ready` that does not sleep. Small
    /// tiles come every few microseconds, and to sleep and be woken for each
    /// takes longer than that.
    fn lock_once(&self, ready: impl Fn(&Queued) -> bool) -> MutexGuard<'_, Queued> {
        for step in 0..10u32 {
            let state = self.lock();
            if ready(&state) {
                return state;
            }
            drop(state);
            if step < 7 {
                (0..step * step).for_each(|_| std::hint::spin_loop());
            } else {
                std::thread::yield_now();
            }
        }
        self.lock()
    }

    /// Whether a tile may be queued now, or none is wanted any more.
    fn has_place(&self, state: &Queued) -> bool {
        state.tiles.len() < self.capacity || state.closed
    }

    /// Queue `tile` once there is a place for it, or give it back when no more
    /// are wanted.
    fn push(&self, tile: Msg) -> std::result::Result<(), Msg> {
        let state = self.lock_once(|state| self.has_place(state));
        if self.has_place(&state) {
            return self.put(state, tile);
        }
        drop(state);
        // The thread now sleeps until the loop has taken a tile, which is as
        // long as the caller's code between two tiles takes. It is a thread
        // of the pool, or the one that started the walk, and it says that it
        // only waits. A read made meanwhile would otherwise find every thread
        // of the pool taken by this walk and run on its caller alone. The
        // pool is told while this queue is unlocked, and at once. Waiting a
        // millisecond for a place first, so as to tell it of long waits only,
        // took longer: a wait with a time limit costs more than telling does.
        petunia_core::concurrency::blocked(|| {
            let mut state = self.lock();
            while !self.has_place(&state) {
                state.pushing += 1;
                state = self.freed.wait(state).unwrap_or_else(PoisonError::into_inner);
                state.pushing -= 1;
            }
            self.put(state, tile)
        })
    }

    /// Queue `tile` in the place `state` has for it, or give it back when no
    /// more are wanted.
    fn put(&self, mut state: MutexGuard<'_, Queued>, tile: Msg) -> std::result::Result<(), Msg> {
        if state.closed {
            return Err(tile);
        }
        state.tiles.push_back(tile);
        let wake = state.taking > 0;
        drop(state);
        if wake {
            self.filled.notify_one();
        }
        Ok(())
    }

    /// The next tile once there is one, or `None` when no more will come.
    fn take(&self) -> Option<Msg> {
        let mut state = self.lock_once(|state| !state.tiles.is_empty() || state.ended);
        while state.tiles.is_empty() && !state.ended {
            state.taking += 1;
            state = self.filled.wait(state).unwrap_or_else(PoisonError::into_inner);
            state.taking -= 1;
        }
        let tile = state.tiles.pop_front();
        let wake = state.pushing > 0;
        drop(state);
        if wake {
            self.freed.notify_one();
        }
        tile
    }

    /// Say that no more tiles will come.
    fn end(&self) {
        self.lock().ended = true;
        self.filled.notify_all();
    }

    /// Say that no more tiles are wanted, and let go of those queued.
    fn close(&self) {
        let mut state = self.lock();
        state.closed = true;
        let unwanted = std::mem::take(&mut state.tiles);
        drop(state);
        self.freed.notify_all();
        drop(unwanted);
    }
}

/// Where a walk puts its tiles. It ends the queue when it is dropped, which
/// is when the walk returns and when it panics.
struct Sink(Arc<Queue>);

impl Sink {
    /// Queue a decoded tile. A push that fails means the iterator has gone
    /// (early `break` / GC), and the error it becomes stops the walk's
    /// workers.
    fn put(&self, tile: Tile) -> Result<()> {
        self.0.push(Ok(tile)).map_err(|_| Error::Parse("petunia: tile receiver dropped".into()))
    }
}

impl Drop for Sink {
    fn drop(&mut self) {
        self.0.end();
    }
}

/// Spawn the background decoder.
///
/// Returns the queue it fills plus the join handle. The sink stays pure Rust,
/// so no Python object ever crosses into a worker.
fn spawn_par(image: Image, spec: Tiles, queue: usize) -> Running {
    spawn_walk(queue, move |sink| image.par_tiles(spec, |tile| sink.put(tile)))
}

/// Run `walk` on a thread of its own, with a queue of `queue` places for the
/// tiles it puts in its sink.
fn spawn_walk(queue: usize, walk: impl FnOnce(&Sink) -> Result<()> + Send + 'static) -> Running {
    let tiles = Arc::new(Queue::new(queue));
    let sink = Sink(Arc::clone(&tiles));
    let handle = std::thread::spawn(move || {
        // A real decode error is delivered to the consumer. The one the sink
        // makes goes to a closed queue, which discards it: there is no one to
        // tell, and it isn't the user's error.
        if let Err(e) = walk(&sink) {
            let _ = sink.0.push(Err(e));
        }
    });
    Running { tiles, handle }
}

/// Zero-pad tiles into one `(N, tile_h, tile_w[, C])` numpy stack, or
/// `(N, C, tile_h, tile_w)` for planar tiles.
///
/// Edge tiles (smaller than the nominal tile size) are padded with zeros; the
/// caller's coordinates carry each tile's valid `width` / `height` for masking.
fn stack_tiles<'py>(
    py: Python<'py>,
    tiles: &[Tile],
    tile_h: u32,
    tile_w: u32,
) -> PyResult<Bound<'py, PyAny>> {
    if tiles.is_empty() {
        return Err(crate::PetuniaError::new_err("stack: no tiles to stack"));
    }
    let first = &tiles[0].pixels;
    let st = first.sample_type();
    let ch = first.channels() as usize;
    let planar = first.layout() == ChannelStorage::Planar && ch > 1;
    let bps = st.bytes();
    let n = tiles.len();
    let (th, tw) = (tile_h as usize, tile_w as usize);
    let slot = th * tw * ch * bps;
    // A planar tile is `ch` one-channel planes, each stacked as its own slot.
    let (planes, px) = if planar { (ch, bps) } else { (1, ch * bps) };
    let dst_row = tw * px;
    // The copy is of pixels Rust owns into a buffer Rust owns, so it runs
    // with the GIL released: a batch is megabytes, and the thread feeding a
    // model should not hold the others for it.
    let stacked = py.detach(|| -> std::result::Result<Vec<u8>, String> {
        let mut buf = vec![0u8; n * slot];
        for (i, t) in tiles.iter().enumerate() {
            let img = &t.pixels;
            if img.channels() as usize != ch || img.sample_type() != st || img.layout() != first.layout() {
                return Err("stack: tiles have mismatched dtype/channels".into());
            }
            let iw = img.width() as usize;
            let ih = img.height() as usize;
            if iw > tw || ih > th {
                return Err(format!("stack: tile {iw}x{ih} exceeds tile size {tw}x{th}"));
            }
            let src_row = iw * px;
            for p in 0..planes {
                let (src, base) = (p * ih * src_row, i * slot + p * th * dst_row);
                for r in 0..ih {
                    let s = src + r * src_row;
                    let d = base + r * dst_row;
                    buf[d..d + src_row].copy_from_slice(&img.as_slice()[s..s + src_row]);
                }
            }
        }
        Ok(buf)
    });
    let buf = stacked.map_err(crate::PetuniaError::new_err)?;
    let shape: Vec<usize> = match (ch, planar) {
        (1, _) => vec![n, th, tw],
        (_, false) => vec![n, th, tw, ch],
        (_, true) => vec![n, ch, th, tw],
    };
    bytes_to_pyarray_dyn(py, buf, st, shape)
}

fn coords_of(t: &Tile) -> Coords {
    (t.col, t.row, t.x, t.y, t.width, t.height)
}

/// A walk in progress, which is the queue its tiles arrive in and the thread
/// that feeds it.
struct Running {
    tiles: Arc<Queue>,
    handle: JoinHandle<()>,
}

impl Running {
    /// Stop the walk. Closing the queue makes the workers' pushes fail, so
    /// they stop, and the feeding thread is joined, which leaves no thread
    /// behind an early `break` or a collected iterator.
    ///
    /// The join waits for the tiles in hand, so the caller has the interpreter
    /// lock released.
    ///
    /// # Errors
    ///
    /// What the walk panicked with, when it did. A decoder that panics does
    /// so on one of the walk's threads, and the feeding thread ends with it.
    fn stop(self) -> std::thread::Result<()> {
        self.tiles.close();
        self.handle.join()
    }
}

/// Where a walk's tiles are.
enum Walk {
    /// Still arriving.
    Running(Running),
    /// All given, or the walk failed and said so.
    Finished,
    /// Handed to what the named method returned, which is now the only way to
    /// reach them.
    Taken(&'static str),
}

impl Walk {
    /// The next tile, or `None` once the walk has no more. A walk that fails
    /// or ends is stopped here, so what follows finds it finished.
    ///
    /// # Panics
    ///
    /// With what the walk panicked with, once the tiles decoded before it are
    /// given. The queue of a walk that panicked ends as that of one that is
    /// done, and the loop over it would end short and say nothing.
    fn next(&mut self) -> Result<Option<Tile>> {
        let Walk::Running(running) = self else { return Ok(None) };
        match running.tiles.take() {
            Some(Ok(tile)) => Ok(Some(tile)),
            ended => {
                let stopped = match std::mem::replace(self, Walk::Finished) {
                    Walk::Running(running) => running.stop(),
                    _ => Ok(()),
                };
                match (ended, stopped) {
                    (Some(Err(e)), _) => Err(e),
                    (_, Err(panic)) => std::panic::resume_unwind(panic),
                    _ => Ok(None),
                }
            }
        }
    }

    /// Up to `n` tiles, fewer only when the walk ends first.
    fn take(&mut self, n: usize) -> Result<Vec<Tile>> {
        let mut tiles = Vec::new();
        while tiles.len() < n {
            match self.next()? {
                Some(tile) => tiles.push(tile),
                None => break,
            }
        }
        Ok(tiles)
    }

    /// The walk, for a method that consumes the iterator, leaving it
    /// [`Walk::Taken`] by `by`.
    fn hand_over(&mut self, by: &'static str) -> PyResult<Running> {
        match std::mem::replace(self, Walk::Taken(by)) {
            Walk::Running(running) => Ok(running),
            was => {
                *self = was;
                Err(crate::PetuniaError::new_err("iterator already consumed"))
            }
        }
    }
}

/// A walk's tiles behind a lock, so the iterator can be passed between
/// threads and whichever asks next gets the next tile.
struct Shared {
    walk: Mutex<Walk>,
    /// The process the walk's threads run in. A forked child has a copy of the
    /// walk, whose locks may be held for ever, and none of the threads.
    process: u32,
}

impl Shared {
    fn new(running: Running) -> Self {
        Shared { walk: Mutex::new(Walk::Running(running)), process: std::process::id() }
    }

    /// Run `f` on the walk with the interpreter lock released, since `f`
    /// waits on the decoding threads.
    fn with<T: Send>(&self, py: Python<'_>, f: impl FnOnce(&mut Walk) -> T + Send) -> PyResult<T> {
        if self.process != std::process::id() {
            return Err(crate::InvalidOperationError::new_err(
                "this iterator was started in another process, which decodes its tiles; start one in this process",
            ));
        }
        Ok(py.detach(|| f(&mut self.walk.lock().unwrap_or_else(PoisonError::into_inner))))
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        let walk = self.walk.get_mut().unwrap_or_else(PoisonError::into_inner);
        if let Walk::Running(running) = std::mem::replace(walk, Walk::Finished) {
            if self.process != std::process::id() {
                std::mem::forget(running);
                return;
            }
            // Python drops an iterator with the interpreter lock held, and the
            // threads that wait for it have nothing to do with this walk.
            // There is no lock to release once the interpreter is shutting
            // down.
            let mut running = Some(running);
            // A walk that is dropped has no one to tell of a panic.
            let _ = Python::try_attach(|py| py.detach(|| running.take().map(Running::stop)));
            if let Some(running) = running {
                let _ = running.stop();
            }
        }
    }
}

/// A walk over a level's tiles that decodes on several threads.
///
/// `Level.par_tiles`, `Level.par_native_tiles`, `Level.par_tiles_scaled` and
/// `Level.par_tiles_at` return it. Iterating yields one `TileItem` per step in
/// completion order while a background pool decodes ahead, with the
/// interpreter lock released. At most `queue` decoded tiles wait at once,
/// which bounds memory, and releasing the iterator, as leaving a loop over it
/// does, stops the pool. Any thread may take the next tile, so several
/// consumers can share one walk.
#[pyclass(module = "petunia")]
pub struct ParTileIterator {
    walk: Shared,
    tile_h: u32,
    tile_w: u32,
    /// Echoed onto every yielded `TileItem`.
    ///
    /// The core tile does not carry these, because they are the same for the
    /// whole walk and belong to the request rather than to each tile.
    plane: Plane,
    c: (u32, u32),
}

impl ParTileIterator {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn start(
        image: Image,
        spec: Tiles,
        queue: usize,
        tile_size: (u32, u32),
        c: (u32, u32),
    ) -> Self {
        let plane = spec.plane_of();
        ParTileIterator {
            walk: Shared::new(spawn_par(image, spec, queue)),
            tile_h: tile_size.1,
            tile_w: tile_size.0,
            plane,
            c,
        }
    }
}

#[pymethods]
impl ParTileIterator {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&self, py: Python<'_>) -> PyResult<Option<TileItem>> {
        let next = self.walk.with(py, |walk| match walk {
            Walk::Taken(by) => Err(*by),
            walk => Ok(walk.next()),
        })?;
        let tile = match next {
            Err(by) => {
                return Err(crate::InvalidOperationError::new_err(format!(
                    "this iterator's tiles were handed to {by}(); iterate what that returned"
                )));
            }
            Ok(tile) => tile.map_err(to_pyerr)?,
        };
        let Some(tile) = tile else { return Ok(None) };
        let (plane, c) = (self.plane, self.c);
        let (col, row, x, y, width, height) =
            (tile.col, tile.row, tile.x, tile.y, tile.width, tile.height);
        let slide = (tile.slide_x, tile.slide_y);
        let image = array_to_numpy_as_held(py, tile.pixels)?.unbind();
        Ok(Some(TileItem::construct(col, row, x, y, width, height, slide, plane, c, image)))
    }

    /// Group the remaining tiles into stacked batches.
    ///
    /// Edge tiles are zero-padded to the full tile size, and each position
    /// carries the tile's valid `width` and `height`. This iterator is
    /// consumed, and taking a tile from it afterwards is an error.
    ///
    /// Parameters
    /// ----------
    /// n : int
    ///     The most tiles per batch. `0` is treated as 1.
    ///
    /// Returns
    /// -------
    /// BatchedParIterator
    ///     An iterator of `(array, coords)` pairs. `array` is shaped
    ///     `(N, tile_height, tile_width)` for one channel,
    ///     `(N, C, tile_height, tile_width)` for planar tiles and
    ///     `(N, tile_height, tile_width, C)` otherwise, and `coords` is a list
    ///     of `(col, row, x, y, width, height)` tuples in the same order.
    ///
    /// Raises
    /// ------
    /// PetuniaError
    ///     When the iterator is already consumed.
    fn batched(&self, py: Python<'_>, n: usize) -> PyResult<BatchedParIterator> {
        let running = self.walk.with(py, |walk| walk.hand_over("batched"))??;
        Ok(BatchedParIterator {
            walk: Shared::new(running),
            batch: n.max(1),
            tile_h: self.tile_h,
            tile_w: self.tile_w,
        })
    }

    /// Decode every remaining tile into one stacked array.
    ///
    /// It suits a bounded set of tiles, such as a coarse level or a small
    /// region, because a whole slide's tiles held at once take a great deal of
    /// memory. `batched` streams them instead. This iterator is consumed, and
    /// taking a tile from it afterwards is an error.
    ///
    /// Returns
    /// -------
    /// array : numpy.ndarray
    ///     The tiles in completion order, zero-padded to the full tile size and
    ///     shaped `(N, tile_height, tile_width)` for one channel,
    ///     `(N, C, tile_height, tile_width)` for planar tiles and
    ///     `(N, tile_height, tile_width, C)` otherwise.
    /// coords : list[tuple[int, int, int, int, int, int]]
    ///     Each tile's `(col, row, x, y, width, height)`, in the same order.
    ///
    /// Raises
    /// ------
    /// PetuniaError
    ///     When the iterator is already consumed.
    // `to_*` is the intended numpy-conversion API name.
    #[allow(clippy::wrong_self_convention)]
    fn to_numpy_stack<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyAny>, Vec<Coords>)> {
        let running = self.walk.with(py, |walk| walk.hand_over("to_numpy_stack"))??;
        let rest = Shared::new(running);
        let tiles = rest.with(py, |walk| walk.take(usize::MAX))?.map_err(to_pyerr)?;
        let coords: Vec<Coords> = tiles.iter().map(coords_of).collect();
        let stack = stack_tiles(py, &tiles, self.tile_h, self.tile_w)?;
        Ok((stack, coords))
    }
}

/// Stacked batches of tiles decoded on several threads.
///
/// `ParTileIterator.batched` returns it. Each step yields `(array, coords)`,
/// with `array` the stacked, zero-padded tiles and `coords` a list of their
/// `(col, row, x, y, width, height)` tuples.
#[pyclass(module = "petunia")]
pub struct BatchedParIterator {
    walk: Shared,
    batch: usize,
    tile_h: u32,
    tile_w: u32,
}

#[pymethods]
impl BatchedParIterator {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__<'py>(&self, py: Python<'py>) -> PyResult<Option<(Bound<'py, PyAny>, Vec<Coords>)>> {
        // One batch is filled with the interpreter lock released, then
        // marshalled under it. The last batch may be short.
        let batch = self.batch;
        let tiles = self.walk.with(py, |walk| walk.take(batch))?.map_err(to_pyerr)?;
        if tiles.is_empty() {
            return Ok(None);
        }
        let coords: Vec<Coords> = tiles.iter().map(coords_of).collect();
        let stack = stack_tiles(py, &tiles, self.tile_h, self.tile_w)?;
        Ok(Some((stack, coords)))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::time::{Duration, Instant};

    use petunia_core::{Array, Metadata, SampleType};

    use super::*;

    fn tile(col: u32) -> Tile {
        let pixels = Array::new([1, 1, 1, 1, 1], ChannelStorage::Interleaved, SampleType::U8);
        Tile { col, row: 0, x: col, y: 0, slide_x: col, slide_y: 0, width: 1, height: 1, pixels }
    }

    /// One row of `tiles` tiles of 8 pixels a side, held in memory.
    fn row_of(tiles: u32) -> Image {
        let pixels = Array::new([1, 1, 8, 8 * tiles, 1], ChannelStorage::Interleaved, SampleType::U8);
        petunia_core::Scan::from_array(pixels, Metadata::new()).image(0).expect("the image").clone()
    }

    #[test]
    fn a_walk_that_ends_gives_its_tiles_and_then_none() {
        let mut walk = Walk::Running(spawn_walk(2, |sink| (0..5).try_for_each(|col| sink.put(tile(col)))));
        let cols: Vec<u32> = std::iter::from_fn(|| walk.next().expect("no error")).map(|t| t.col).collect();
        assert_eq!(cols, [0, 1, 2, 3, 4]);
        assert!(matches!(walk.next(), Ok(None)), "a walk at its end stays there");
    }

    #[test]
    fn a_walk_that_fails_gives_its_error_after_its_tiles() {
        let mut walk = Walk::Running(spawn_walk(2, |sink| {
            sink.put(tile(0))?;
            Err(Error::Parse("a tile is damaged".into()))
        }));
        assert!(matches!(walk.next(), Ok(Some(_))));
        assert!(matches!(walk.next(), Err(Error::Parse(why)) if why == "a tile is damaged"));
        assert!(matches!(walk.next(), Ok(None)));
    }

    /// The queue of a walk that panics ends as that of a walk that is done,
    /// so the panic has to reach the thread that asks for the next tile.
    #[test]
    fn a_walk_that_panics_raises_the_panic_after_its_tiles() {
        let mut walk = Walk::Running(spawn_walk(2, |sink| {
            sink.put(tile(0))?;
            panic!("a decoder gave up")
        }));
        assert!(matches!(walk.next(), Ok(Some(_))));
        let raised = catch_unwind(AssertUnwindSafe(|| walk.next().map(|tile| tile.map(|t| t.col))));
        let panic = raised.expect_err("the end of a walk that panicked is not the end of its tiles");
        assert_eq!(panic.downcast_ref::<&str>(), Some(&"a decoder gave up"));
        assert!(matches!(walk.next(), Ok(None)), "the panic is raised once");
    }

    /// A walk whose tiles nobody takes has all its threads waiting for a
    /// place in the queue. They are the pool's, and a second walk beside the
    /// first gets threads of its own only when they have said that they wait.
    #[test]
    fn threads_waiting_for_a_place_leave_the_pool_to_other_walks() {
        let threads = petunia_core::concurrency::cores().max(2);
        let image = row_of(64 * threads as u32);
        let stalled = spawn_par(image.clone(), Tiles::size(8, 8).threads(threads), 1);
        // Every thread of the first walk holds a tile and waits to queue it.
        let until = Instant::now() + Duration::from_secs(20);
        while stalled.tiles.lock().pushing < threads && Instant::now() < until {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(stalled.tiles.lock().pushing, threads, "the first walk's threads all wait for a place");

        let seen = Mutex::new(HashSet::new());
        let beside = image.par_tiles(Tiles::size(8, 8).threads(threads), |_| {
            seen.lock().unwrap().insert(std::thread::current().id());
            std::thread::sleep(Duration::from_millis(2));
            Ok(())
        });
        let seen = seen.into_inner().unwrap().len();
        let _ = stalled.stop();
        beside.expect("the second walk");
        assert!(seen > 1, "the second walk ran on {seen} thread of the {threads} it asked for");
    }
}
