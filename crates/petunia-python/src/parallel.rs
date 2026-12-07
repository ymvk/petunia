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
//! thread pool. This module bridges push to pull with a bounded channel. A
//! background thread runs the parallel walk with a sink that sends each decoded
//! tile, and the Python iterator receives one per step. The parallelism is in
//! the decode, with the interpreter lock released throughout, and the iterator
//! reacquires it only to move a finished buffer into an array.
//!
//! Two knobs are distinct from each other. `threads` is the degree of
//! parallelism, meaning how many tiles decode at once, and `queue` is the
//! channel capacity, meaning how far ahead decoding runs before it blocks.
//! Keep `queue` at least `threads`, or a full queue starves the workers.
//! Tiles arrive in completion order rather than grid order, so every yielded
//! item carries its own coordinates.

use std::sync::mpsc::{self, Receiver, SyncSender};
use std::sync::{Mutex, PoisonError};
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

/// Spawn the background decoder.
///
/// Returns the receiving end of the bounded channel plus the join handle. The
/// sink stays pure Rust, so no Python object ever crosses into a worker.
#[allow(clippy::too_many_arguments)]
fn spawn_par(
    image: Image,
    spec: Tiles,
    queue: usize,
) -> (Receiver<Msg>, JoinHandle<()>) {
    let (tx, rx): (SyncSender<Msg>, Receiver<Msg>) = mpsc::sync_channel(queue.max(1));
    let handle = std::thread::spawn(move || {
        // Pure-Rust sink: push each decoded tile into the bounded channel. A
        // failed send means the consumer dropped the receiver (early `break` /
        // GC); return an Err so the core parallel-for stops its workers.
        let sink = |tile: Tile| -> Result<()> {
            tx.send(Ok(tile))
                .map_err(|_| Error::Parse("petunia: tile receiver dropped".into()))
        };
        let result = image.par_tiles(spec, sink);
        // A real decode error is delivered to the consumer. The "receiver
        // dropped" sentinel is sent into a now-dead channel and quietly
        // discarded - there is no one to tell, and it isn't the user's error.
        if let Err(e) = result {
            let _ = tx.send(Err(e));
        }
        // `tx` drops here -> the receiver observes Disconnected -> StopIteration.
    });
    (rx, handle)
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

/// A walk in progress, which is the channel its tiles arrive on and the
/// thread that feeds it.
struct Running {
    rx: Receiver<Msg>,
    handle: JoinHandle<()>,
}

impl Running {
    /// Stop the walk. Dropping the receiver makes the workers' sends fail, so
    /// they stop, and the feeding thread is joined, which leaves no thread
    /// behind an early `break` or a collected iterator.
    fn stop(self) {
        drop(self.rx);
        let _ = self.handle.join();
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
    fn next(&mut self) -> Result<Option<Tile>> {
        let Walk::Running(running) = self else { return Ok(None) };
        match running.rx.recv() {
            Ok(Ok(tile)) => Ok(Some(tile)),
            ended => {
                if let Walk::Running(running) = std::mem::replace(self, Walk::Finished) {
                    running.stop();
                }
                match ended {
                    Ok(Err(e)) => Err(e),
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
struct Shared(Mutex<Walk>);

impl Shared {
    fn new(running: Running) -> Self {
        Shared(Mutex::new(Walk::Running(running)))
    }

    /// Run `f` on the walk with the interpreter lock released, since `f`
    /// waits on the decoding threads.
    fn with<T: Send>(&self, py: Python<'_>, f: impl FnOnce(&mut Walk) -> T + Send) -> T {
        py.detach(|| f(&mut self.0.lock().unwrap_or_else(PoisonError::into_inner)))
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        let walk = self.0.get_mut().unwrap_or_else(PoisonError::into_inner);
        if let Walk::Running(running) = std::mem::replace(walk, Walk::Finished) {
            running.stop();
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
        let (rx, handle) = spawn_par(image, spec, queue);
        ParTileIterator {
            walk: Shared::new(Running { rx, handle }),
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
        });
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
        let running = self.walk.with(py, |walk| walk.hand_over("batched"))?;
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
        let running = self.walk.with(py, |walk| walk.hand_over("to_numpy_stack"))?;
        let rest = Shared::new(running);
        let tiles = rest.with(py, |walk| walk.take(usize::MAX)).map_err(to_pyerr)?;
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
        let tiles = self.walk.with(py, |walk| walk.take(batch)).map_err(to_pyerr)?;
        if tiles.is_empty() {
            return Ok(None);
        }
        let coords: Vec<Coords> = tiles.iter().map(coords_of).collect();
        let stack = stack_tiles(py, &tiles, self.tile_h, self.tile_w)?;
        Ok(Some((stack, coords)))
    }
}
