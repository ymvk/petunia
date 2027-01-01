// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Python bindings for the petunia histology image readers.
//!
//! `Scan(path, image=None)` opens any supported format through the facade
//! dispatcher, so callers never see format-specific classes. Alongside `Scan`
//! the module exposes `Level`, `TileItem`, `Metadata`, `Resolution`,
//! `Filter`, `SrgbTransform`, `PetuniaError`, the `detect_backend`,
//! `convert` and `resize` functions, the intensity functions
//! (`apply_window`, `normalize`, `convert_sample_type`, `to_u8`), and the tile
//! iterators `Level` returns.
//!
//! Pixel data comes back as arrays in the sample's native dtype, shaped
//! `(H, W)` for grayscale and `(H, W, C)` for multi-channel; an N-D read
//! returns a planar `(T, C, Z, Y, X)` array. Every decode releases the
//! interpreter lock, so thread-pool parallelism on the Python side scales, and
//! the parallel tile iterators run the whole fan-out on native threads.

use pyo3::prelude::*;

mod annotation;
mod convert;
mod filter;
mod icc;
mod level;
mod parallel;
mod metadata;
mod notes;
mod resolution;
mod scan;
mod tile;
mod writer;

// Error hierarchy. `PetuniaError` is the base every failure still satisfies, so
// `except petunia.PetuniaError` keeps catching everything; the subclasses carry
// the Rust `Error` variant across the boundary, because "which kind of failure"
// is the thing callers branch on and a `Display` string is not something a
// program should parse. `MissingFieldError` is the one users reach for first: it
// is what an absent mpp raises out of `resolve()`.
pyo3::create_exception!(
    petunia,
    PetuniaError,
    pyo3::exceptions::PyRuntimeError,
    "The base class of every error petunia raises.\n\n\
     Each subclass names one kind of failure, so `except petunia.PetuniaError` \
     catches all of them and a narrower clause catches one. Argument checks in \
     the bindings, such as an unknown filter name or a level index past the \
     pyramid, raise this class itself."
);
pyo3::create_exception!(
    petunia,
    IoError,
    PetuniaError,
    "A read from the file system or from a remote object that failed."
);
pyo3::create_exception!(
    petunia,
    OutOfBoundsError,
    PetuniaError,
    "A level, tile or region index that lies outside the image."
);
pyo3::create_exception!(
    petunia,
    InvalidFormatError,
    PetuniaError,
    "A file in a recognised format whose contents are malformed or inconsistent."
);
pyo3::create_exception!(
    petunia,
    UnsupportedFormatError,
    PetuniaError,
    "A file or a feature of one that petunia does not read.\n\n\
     Raised for a path that matches no format, and for a compression or layout \
     variant of a known format that no reader implements."
);
pyo3::create_exception!(
    petunia,
    MissingFieldError,
    PetuniaError,
    "A value the request needs and the slide does not carry.\n\n\
     `Scan.resolve` raises it for a physical target on a slide without a pixel \
     size or objective power, and `Scan.with_mpp` or \
     `Scan.with_objective_power` supplies the missing value. \
     `Scan.decode_associated` raises it for an associated image the slide lacks."
);
pyo3::create_exception!(
    petunia,
    DecodeError,
    PetuniaError,
    "Compressed pixel data that a codec could not decode."
);
pyo3::create_exception!(
    petunia,
    ParseError,
    PetuniaError,
    "Metadata text, such as XML or a key-value header, that could not be parsed."
);
pyo3::create_exception!(
    petunia,
    AxisOutOfRangeError,
    PetuniaError,
    "A `t`, `c` or `z` range outside the extent the level declares in `Level.axes`."
);
pyo3::create_exception!(
    petunia,
    AxisUnreadableError,
    PetuniaError,
    "A `t`, `c` or `z` index the source holds but this reader cannot address.\n\n\
     The axis reports `readable` as `\"pinned\"` in `Level.axes`, and only its \
     `pinned_at` index reads."
);
pyo3::create_exception!(
    petunia,
    InvalidOperationError,
    PetuniaError,
    "An operation that the data's shape rules out, whatever the reader supports."
);

// What an open or a conversion did instead of failing, such as dropping
// images a `.zarr` cannot hold. A `UserWarning`, so it shows by default and the
// standard `warnings` filters silence it. See `notes`.
pyo3::create_exception!(
    petunia,
    PetuniaWarning,
    pyo3::exceptions::PyUserWarning,
    "A warning for what an open or a conversion did in place of failing.\n\n\
     Examples are an associated image left out because it would not decode, \
     and images a bare `.zarr` cannot hold. It is a `UserWarning`, so it shows \
     by default and the standard `warnings` filters silence it. Notes that \
     change nothing about the result are raised only when `PETUNIA_VERBOSE` is \
     set."
);

/// Detect the backend a path resolves to, without opening the file.
///
/// The extension and a sniff of the leading bytes decide the format, and the
/// metadata of a `.tif` or `.tiff` decides which kind of TIFF it is. Every
/// format petunia reads is covered. A TIFF whose OME metadata turns out to be
/// damaged is `"ome-tiff"` here, and `Scan` reads it as a plain TIFF with a
/// note.
///
/// Parameters
/// ----------
/// path : os.PathLike or str
///     The slide file, or the directory of a DICOM series or an OME-Zarr store.
///
/// Returns
/// -------
/// str
///     The backend name, such as `"svs"`, `"ndpi"`, `"ome-tiff"` or
///     `"ome-zarr"`.
///
/// Raises
/// ------
/// UnsupportedFormatError
///     When no backend recognises the path.
#[pyfunction]
fn detect_backend(path: std::path::PathBuf) -> PyResult<String> {
    // Leading `::` forces the extern facade crate: this crate's own lib is also
    // named `petunia`, and from the crate root that name shadows the dependency.
    ::petunia::Backend::detect(&path)
        .map(|b| b.feature_name().to_string())
        .map_err(to_pyerr)
}

/// Set how many threads a call uses when it is given no number of its own.
///
/// It holds for the whole process, from the next call on. It suits a process
/// that is one of several on the machine, such as a data loader's worker,
/// where each would otherwise use every core.
///
/// Parameters
/// ----------
/// n : int
///     The number of threads. Zero goes back to the default, which is
///     `PETUNIA_NUM_THREADS` when it is set and every core otherwise.
///
/// See Also
/// --------
/// get_num_threads : The number in use.
///
/// Examples
/// --------
/// Give each of a data loader's worker processes four threads::
///
///     def init(worker_id):
///         petunia.set_num_threads(4)
///
///     DataLoader(dataset, num_workers=8, worker_init_fn=init)
#[pyfunction]
fn set_num_threads(n: usize) {
    ::petunia::concurrency::set_num_threads(n);
}

/// How many threads a call uses when it is given no number of its own.
///
/// Returns
/// -------
/// int
///     What `set_num_threads` last set, or else `PETUNIA_NUM_THREADS` when it
///     is set, or else every core.
#[pyfunction]
fn get_num_threads() -> usize {
    ::petunia::concurrency::num_threads()
}

/// Readers for whole-slide and microscopy images that return numpy arrays.
///
/// `Scan` opens a slide in any supported format, `Scan.level` picks a pyramid
/// level, and indexing or a tile walk on that `Level` decodes pixels. `convert`
/// writes a slide to OME-Zarr. Every decode releases the interpreter lock.
#[pymodule]
fn petunia(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<scan::Scan>()?;
    m.add_class::<level::Level>()?;
    m.add_class::<tile::TileItem>()?;
    // The iterators are only made by `Level`'s tile methods, but naming them
    // lets a caller annotate and `isinstance`-check what those methods return.
    m.add_class::<level::TileIterator>()?;
    m.add_class::<parallel::ParTileIterator>()?;
    m.add_class::<parallel::BatchedParIterator>()?;
    m.add_class::<metadata::Metadata>()?;
    m.add_class::<annotation::AnnotationGroup>()?;
    m.add_class::<annotation::Annotation>()?;
    m.add_class::<resolution::Resolution>()?;
    m.add_class::<filter::Filter>()?;
    m.add_class::<icc::SrgbTransform>()?;
    m.add_function(wrap_pyfunction!(detect_backend, m)?)?;
    m.add_function(wrap_pyfunction!(set_num_threads, m)?)?;
    m.add_function(wrap_pyfunction!(get_num_threads, m)?)?;
    m.add_function(wrap_pyfunction!(writer::convert, m)?)?;
    m.add_function(wrap_pyfunction!(writer::write, m)?)?;
    m.add_function(wrap_pyfunction!(resize, m)?)?;
    m.add_function(wrap_pyfunction!(apply_window, m)?)?;
    m.add_function(wrap_pyfunction!(normalize, m)?)?;
    m.add_function(wrap_pyfunction!(convert_sample_type, m)?)?;
    m.add_function(wrap_pyfunction!(to_u8, m)?)?;
    m.add("PetuniaError", m.py().get_type::<PetuniaError>())?;
    m.add("PetuniaWarning", m.py().get_type::<PetuniaWarning>())?;
    m.add("IoError", m.py().get_type::<IoError>())?;
    m.add("OutOfBoundsError", m.py().get_type::<OutOfBoundsError>())?;
    m.add(
        "InvalidFormatError",
        m.py().get_type::<InvalidFormatError>(),
    )?;
    m.add(
        "UnsupportedFormatError",
        m.py().get_type::<UnsupportedFormatError>(),
    )?;
    m.add("MissingFieldError", m.py().get_type::<MissingFieldError>())?;
    m.add("DecodeError", m.py().get_type::<DecodeError>())?;
    m.add("ParseError", m.py().get_type::<ParseError>())?;
    m.add(
        "AxisOutOfRangeError",
        m.py().get_type::<AxisOutOfRangeError>(),
    )?;
    m.add(
        "AxisUnreadableError",
        m.py().get_type::<AxisUnreadableError>(),
    )?;
    m.add(
        "InvalidOperationError",
        m.py().get_type::<InvalidOperationError>(),
    )?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}

/// Resample an image array to a new width and height.
///
/// The free-function form of `Level.resize`, for an array already in memory
/// such as a tile, a stitched mosaic or a crop. The output keeps the input's
/// dtype and channel count.
///
/// Parameters
/// ----------
/// array : numpy.ndarray
///     A C-contiguous `(H, W)` or `(H, W, C)` array of dtype `uint8`, `int8`,
///     `uint16`, `int16`, `uint32`, `int32`, `float32` or `float64`.
/// size : tuple[int, int]
///     The output `(width, height)`, both non-zero.
/// filter : Filter or str
///     The resampling kernel. It has no default, because area averaging a
///     label mask would invent label values.
///
/// Returns
/// -------
/// numpy.ndarray
///     The resampled `(height, width)` or `(height, width, C)` array.
///
/// Raises
/// ------
/// PetuniaError
///     When `size` has a zero dimension, `filter` is not a known kernel, or the
///     array's dtype, rank or layout is unsupported.
///
/// See Also
/// --------
/// Level.resize : The same resample applied to a whole pyramid level.
///
/// Examples
/// --------
/// >>> tile = slide.level(0)[0:1024, 0:1024]
/// >>> small = petunia.resize(tile, (256, 256), "box")
/// >>> small.shape
/// (256, 256, 3)
#[pyfunction]
#[pyo3(signature = (array, size, filter))]
fn resize<'py>(
    py: Python<'py>,
    array: Bound<'py, PyAny>,
    size: (u32, u32),
    filter: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let f = filter::parse_filter(&filter)?;
    let (w, h) = size;
    if w == 0 || h == 0 {
        return Err(PetuniaError::new_err(format!(
            "resize: target size must be non-zero, got {w}x{h}"
        )));
    }
    let img = convert::numpy_to_image(&array)?;
    let out = py
        .detach(move || petunia_core::resize(&img, (w, h), f))
        .map_err(to_pyerr)?;
    convert::array_to_numpy(py, out)
}

/// Map a channel's display window onto the full range of a dtype.
///
/// The window is the pair of values a renderer shows as black and white,
/// such as a fluorescence channel's recorded contrast setting, which
/// `Scan.channel_info` gives as each channel's `window`. Values outside it clip.
///
/// Parameters
/// ----------
/// array : numpy.ndarray
///     A C-contiguous `(H, W)` or `(H, W, C)` array, of any dtype `resize`
///     takes.
/// window : dict or tuple[float, float]
///     A `Scan.channel_info` window, whose `start` and `end` are used rather than
///     its `min` and `max`, or `(start, end)`.
/// dtype : str, default "uint8"
///     The output dtype, such as `"uint8"` or `"float32"`.
///
/// Returns
/// -------
/// numpy.ndarray
///     The rescaled array, shaped as `array`.
///
/// Raises
/// ------
/// InvalidOperationError
///     When the window is empty or not finite, which would make a black image.
/// PetuniaError
///     When `dtype` is not a dtype petunia reads.
///
/// See Also
/// --------
/// normalize : The same rescale from the array's own range, without a window.
///
/// Examples
/// --------
/// >>> tile = slide.level(0).read_cyx(1, slice(0, 512), slice(0, 512))
/// >>> shown = petunia.apply_window(tile, slide.channel_info[1]["window"])
#[pyfunction]
#[pyo3(signature = (array, window, dtype = "uint8"))]
fn apply_window<'py>(
    py: Python<'py>,
    array: Bound<'py, PyAny>,
    window: Bound<'py, PyAny>,
    dtype: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let (start, end): (f64, f64) = match window.cast::<pyo3::types::PyDict>() {
        Ok(d) => {
            let get = |k: &str| -> PyResult<f64> {
                d.get_item(k)?
                    .ok_or_else(|| PetuniaError::new_err(format!("apply_window: the window has no {k:?}")))?
                    .extract()
            };
            (get("start")?, get("end")?)
        }
        Err(_) => window.extract()?,
    };
    let to = parse_sample_type(dtype)?;
    let img = convert::numpy_to_image(&array)?;
    let w = petunia_core::ChannelWindow { start, end, min: start, max: end };
    let out = py.detach(move || petunia_core::apply_window(&img, w, to)).map_err(to_pyerr)?;
    convert::array_to_numpy(py, out)
}

/// Map an array's own minimum and maximum onto the full range of a dtype.
///
/// The fallback for a channel with no recorded window. The range is the
/// array's own, so tiles normalized one by one do not match each other; take
/// the range once from a coarse level and use `apply_window` when they must.
///
/// Parameters
/// ----------
/// array : numpy.ndarray
///     A C-contiguous `(H, W)` or `(H, W, C)` array, of any dtype `resize`
///     takes.
/// dtype : str, default "uint8"
///     The output dtype.
///
/// Returns
/// -------
/// numpy.ndarray
///     The rescaled array, shaped as `array`.
///
/// Raises
/// ------
/// PetuniaError
///     When `dtype` is not a dtype petunia reads.
#[pyfunction]
#[pyo3(signature = (array, dtype = "uint8"))]
fn normalize<'py>(py: Python<'py>, array: Bound<'py, PyAny>, dtype: &str) -> PyResult<Bound<'py, PyAny>> {
    let to = parse_sample_type(dtype)?;
    let img = convert::numpy_to_image(&array)?;
    let out = py.detach(move || petunia_core::normalize(&img, to));
    convert::array_to_numpy(py, out)
}

/// Change an array's dtype, mapping the full range of one onto the other.
///
/// `uint16` to `uint8` divides by 257 and back multiplies by it, so the round
/// trip is lossless. Nothing is windowed, so a faint 16-bit channel stays as
/// dark as it was; `normalize` and `apply_window` make one visible.
///
/// Parameters
/// ----------
/// array : numpy.ndarray
///     A C-contiguous `(H, W)` or `(H, W, C)` array, of any dtype `resize`
///     takes.
/// dtype : str
///     The output dtype.
///
/// Returns
/// -------
/// numpy.ndarray
///     The converted array, shaped as `array`.
///
/// Raises
/// ------
/// PetuniaError
///     When `dtype` is not a dtype petunia reads.
#[pyfunction]
fn convert_sample_type<'py>(py: Python<'py>, array: Bound<'py, PyAny>, dtype: &str) -> PyResult<Bound<'py, PyAny>> {
    let to = parse_sample_type(dtype)?;
    let img = convert::numpy_to_image(&array)?;
    let out = py.detach(move || petunia_core::convert_sample_type(&img, to));
    convert::array_to_numpy(py, out)
}

/// `convert_sample_type` to `uint8`, the display case.
///
/// Parameters
/// ----------
/// array : numpy.ndarray
///     A C-contiguous `(H, W)` or `(H, W, C)` array, of any dtype `resize`
///     takes.
///
/// Returns
/// -------
/// numpy.ndarray
///     The `uint8` array, shaped as `array`.
#[pyfunction]
fn to_u8<'py>(py: Python<'py>, array: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let img = convert::numpy_to_image(&array)?;
    let out = py.detach(move || petunia_core::to_u8(&img));
    convert::array_to_numpy(py, out)
}

/// The sample type a dtype name such as `"uint16"` names.
fn parse_sample_type(name: &str) -> PyResult<petunia_core::SampleType> {
    use petunia_core::SampleType as S;
    [S::U8, S::I8, S::U16, S::I16, S::U32, S::I32, S::F32, S::F64]
        .into_iter()
        .find(|s| s.name() == name)
        .ok_or_else(|| {
            PetuniaError::new_err(format!(
                "unknown dtype {name:?}; expected uint8, int8, uint16, int16, uint32, int32, float32 or float64"
            ))
        })
}

/// Convert `petunia_core::Error` into the matching Python exception.
///
/// Each Rust variant maps to its own `PetuniaError` subclass so a caller can
/// `except petunia.MissingFieldError` instead of matching on message text.
pub(crate) fn to_pyerr(e: petunia_core::Error) -> PyErr {
    use petunia_core::Error as E;
    let msg = e.to_string();
    match e {
        E::Io(_) => IoError::new_err(msg),
        E::OutOfBounds { .. } => OutOfBoundsError::new_err(msg),
        E::InvalidFormat(_) => InvalidFormatError::new_err(msg),
        E::UnsupportedFormat(_) => UnsupportedFormatError::new_err(msg),
        E::MissingField(_) => MissingFieldError::new_err(msg),
        E::Decode(_) => DecodeError::new_err(msg),
        E::Parse(_) => ParseError::new_err(msg),
        E::AxisOutOfRange { .. } => AxisOutOfRangeError::new_err(msg),
        E::AxisUnreadable { .. } => AxisUnreadableError::new_err(msg),
        E::InvalidOperation { .. } => InvalidOperationError::new_err(msg),
        _ => PetuniaError::new_err(msg),
    }
}
