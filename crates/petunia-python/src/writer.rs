// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! `petunia.convert(...)`, which writes any opened slide to OME-Zarr, `.zarr`,
//! `.ozx` or a pyramidal OME-TIFF. It is a thin wrapper over the facade's
//! `petunia::convert` and the OME-TIFF writer, with string-typed options so
//! Python callers never touch the Rust enums.
//!
//! It honours a caller metadata overlay such as `slide.with_mpp(...)`, so the
//! asserted mpp and magnification thread into the output and a converted store
//! carries the repaired metadata rather than pixels alone.

use std::path::PathBuf;

use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::scan::Scan;
use crate::to_pyerr;

fn parse_format(s: Option<&str>) -> PyResult<Option<::petunia::convert::OutputFormat>> {
    use ::petunia::convert::OutputFormat;
    match s {
        None => Ok(None),
        Some(v) => match v.to_ascii_lowercase().replace(['_', '-'], "").as_str() {
            "zarr" => Ok(Some(OutputFormat::Zarr)),
            "omezarr" => Ok(Some(OutputFormat::OmeZarr)),
            "ozx" => Ok(Some(OutputFormat::Ozx)),
            "ometiff" | "ometif" | "tiff" | "tif" => Ok(Some(OutputFormat::OmeTiff)),
            other => Err(crate::PetuniaError::new_err(format!(
                "convert: unknown format {other:?}; expected zarr / ome-zarr / ozx / ome-tiff"
            ))),
        },
    }
}

fn parse_metadata(s: &str) -> PyResult<::petunia::convert::MetadataLevel> {
    use ::petunia::convert::MetadataLevel;
    match s.to_ascii_lowercase().as_str() {
        "minimal" => Ok(MetadataLevel::Minimal),
        "standard" => Ok(MetadataLevel::Standard),
        "full" => Ok(MetadataLevel::Full),
        other => Err(crate::PetuniaError::new_err(format!(
            "convert: unknown metadata {other:?}; expected minimal / standard / full"
        ))),
    }
}

/// Build the codec from `codec` plus the level / inner-compressor / shuffle
/// knobs, so a Python caller can reach the same output the CLI can.
///
/// `clevel` defaults per codec rather than globally, because gzip's useful
/// range is 0-9 and zstd's is 1-22, so one shared default would be wrong for
/// one of them.
fn parse_codec(
    s: &str,
    clevel: Option<u8>,
    blosc_compressor: &str,
    blosc_shuffle: &str,
) -> PyResult<::petunia::ome_zarr::write::Codec> {
    use ::petunia::ome_zarr::write::{
        BloscCompressionLevel, BloscCompressor, BloscShuffleMode, Codec,
    };
    match s.to_ascii_lowercase().as_str() {
        "none" | "raw" => Ok(Codec::None),
        "gzip" => Ok(Codec::Gzip { level: clevel.unwrap_or(Codec::GZIP_LEVEL) }),
        "zstd" => Ok(Codec::Zstd { level: i32::from(clevel.unwrap_or(Codec::ZSTD_LEVEL)) }),
        "blosc" => {
            let cname = match blosc_compressor.to_ascii_lowercase().as_str() {
                "blosclz" => BloscCompressor::BloscLZ,
                "lz4" => BloscCompressor::LZ4,
                "lz4hc" => BloscCompressor::LZ4HC,
                "snappy" => BloscCompressor::Snappy,
                "zlib" => BloscCompressor::Zlib,
                "zstd" => BloscCompressor::Zstd,
                other => {
                    return Err(crate::PetuniaError::new_err(format!(
                        "convert: unknown blosc_compressor {other:?}; expected \
                         blosclz / lz4 / lz4hc / snappy / zlib / zstd"
                    )));
                }
            };
            let shuffle = match blosc_shuffle.to_ascii_lowercase().as_str() {
                "none" => BloscShuffleMode::NoShuffle,
                "byte" => BloscShuffleMode::Shuffle,
                "bit" => BloscShuffleMode::BitShuffle,
                other => {
                    return Err(crate::PetuniaError::new_err(format!(
                        "convert: unknown blosc_shuffle {other:?}; expected none / byte / bit"
                    )));
                }
            };
            let level = clevel.unwrap_or(Codec::BLOSC_LEVEL).min(9);
            let clevel = BloscCompressionLevel::try_from(level).map_err(|e| {
                crate::PetuniaError::new_err(format!("convert: invalid clevel {level}: {e}"))
            })?;
            Ok(Codec::Blosc { cname, clevel, shuffle })
        }
        other => Err(crate::PetuniaError::new_err(format!(
            "convert: unknown codec {other:?}; expected none / gzip / zstd / blosc"
        ))),
    }
}

/// Parse the `codec=` argument for an OME-TIFF target.
///
/// `"gzip"` is the Deflate stream, and the default `"blosc"` has no TIFF form,
/// so both write Deflate rather than fail on a value the caller never chose.
fn parse_tiff_codec(s: &str) -> PyResult<::petunia::ome_tiff::write::TiffCompression> {
    use ::petunia::ome_tiff::write::TiffCompression;
    match s.to_ascii_lowercase().as_str() {
        "none" | "raw" => Ok(TiffCompression::None),
        "lzw" => Ok(TiffCompression::Lzw),
        "deflate" | "gzip" | "blosc" => Ok(TiffCompression::Deflate),
        other => Err(crate::PetuniaError::new_err(format!(
            "convert: codec {other:?} cannot be written to an OME-TIFF; expected none / deflate / lzw"
        ))),
    }
}

/// Parse a chunk shape into the `[height, width]` plane the writer takes, or
/// `None`. The shape is a `(width, height)` tuple, as every other size in the
/// module is, or a `"WxH"` string.
///
/// The string matches the CLI's `--chunk` and `--shard`, so a user who learned
/// one does not have to learn the other. The writer places the plane on the
/// last two axes of every array it writes. A third entry is refused, as the
/// CLI refuses it, because a chunk holds one channel.
fn parse_chunk_shape(name: &str, shape: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Vec<u64>>> {
    let Some(shape) = shape else { return Ok(None) };
    if let Ok((width, height)) = shape.extract::<(u64, u64)>() {
        if width == 0 || height == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "convert: invalid {name} shape ({width}, {height}): dimensions must be > 0"
            )));
        }
        return Ok(Some(vec![height, width]));
    }
    let s: String = shape.extract().map_err(|_| {
        pyo3::exceptions::PyTypeError::new_err(format!("convert: {name} is a (width, height) tuple or a \"WxH\" string"))
    })?;
    let s = s.as_str();
    let mut dims = Vec::new();
    for tok in s.split(['x', 'X', ',']) {
        let n: u64 = tok.trim().parse().map_err(|_| {
            crate::PetuniaError::new_err(format!(
                "convert: invalid {name} shape {s:?}: {tok:?} is not a number"
            ))
        })?;
        if n == 0 {
            return Err(crate::PetuniaError::new_err(format!(
                "convert: invalid {name} shape {s:?}: dimensions must be > 0"
            )));
        }
        dims.push(n);
    }
    match dims[..] {
        [width, height] => Ok(Some(vec![height, width])),
        _ => Err(crate::PetuniaError::new_err(format!(
            "convert: invalid {name} shape {s:?}: expected \"WxH\", since a chunk holds one \
             channel, focal plane and timepoint"
        ))),
    }
}

/// Parse the `levels=` argument, which is `"source"` to keep the source
/// pyramid and is the default, `"single"` for level 0 only, or an int `n` to
/// rebuild an `n`-level pyramid.
fn parse_levels(obj: Option<&Bound<'_, PyAny>>) -> PyResult<::petunia::convert::ConvertLevels> {
    use ::petunia::convert::ConvertLevels;
    let Some(obj) = obj else {
        return Ok(ConvertLevels::SourcePyramid);
    };
    if obj.is_none() {
        return Ok(ConvertLevels::SourcePyramid);
    }
    if let Ok(n) = obj.extract::<u32>() {
        return Ok(ConvertLevels::Rebuild(n.max(1)));
    }
    if let Ok(s) = obj.extract::<String>() {
        return match s.to_ascii_lowercase().as_str() {
            "source" | "source_pyramid" | "pyramid" => Ok(ConvertLevels::SourcePyramid),
            "single" | "single_scale" | "one" => Ok(ConvertLevels::SingleScale),
            other => Err(crate::PetuniaError::new_err(format!(
                "convert: unknown levels {other:?}; expected 'source' / 'single' / an int"
            ))),
        };
    }
    Err(crate::PetuniaError::new_err(
        "convert: levels must be 'source', 'single', or an int",
    ))
}

/// Parse the `ngff_version=` argument, `"0.5"` (the default) or `"0.6"`.
///
/// 0.6 is released and stamps `0.6`. It is opt-in rather than newest-wins
/// because 0.5 is what the readers around this one accept today. The draft
/// spellings are accepted as input and never written.
fn parse_ngff_version(s: &str) -> PyResult<::petunia::convert::NgffWriteVersion> {
    use ::petunia::convert::NgffWriteVersion as N;
    match s.trim() {
        "0.5" => Ok(N::V05),
        "0.6" | "0.6rc0" | "0.6.dev4" => Ok(N::V06),
        other => Err(crate::PetuniaError::new_err(format!(
            "convert: unknown ngff_version {other:?}; expected '0.5' or '0.6'"
        ))),
    }
}

/// Turn the `labels=` mapping into the writer's specs.
///
/// `image-label.source.image` is `"../.."`, which is where the labelled image
/// sits relative to `labels/<name>/`. Nothing else is filled in, because
/// petunia was handed a mask rather than a colour table, and inventing one
/// would put display metadata in the store that no source stated.
fn parse_labels(
    labels: Option<&Bound<'_, PyAny>>,
) -> PyResult<Vec<::petunia::convert::LabelSpec>> {
    use ::petunia::ome_zarr::model::label::{ImageLabel, LabelSource};

    let Some(obj) = labels.filter(|o| !o.is_none()) else {
        return Ok(Vec::new());
    };
    let dict = obj.cast::<PyDict>().map_err(|_| {
        crate::PetuniaError::new_err(
            "convert: labels must be a dict of name -> Scan, e.g. \
             {'nuclei': petunia.Scan('mask.tif')}",
        )
    })?;
    let mut out = Vec::with_capacity(dict.len());
    for (key, value) in dict.iter() {
        let name: String = key.extract()?;
        let mask: PyRef<'_, Scan> = value.extract().map_err(|_| {
            crate::PetuniaError::new_err(format!(
                "convert: labels[{name:?}] must be a petunia.Scan"
            ))
        })?;
        out.push(::petunia::convert::LabelSpec {
            name,
            source: mask.inner.clone(),
            label: ImageLabel {
                source: Some(LabelSource {
                    image: Some("../..".to_string()),
                    ..Default::default()
                }),
                ..Default::default()
            },
        });
    }
    Ok(out)
}

/// Parse the `images=` argument, which is `"all"` for every image the slide
/// carries, the default, or `"main"` for the main pyramid only.
fn parse_images(s: &str) -> PyResult<::petunia::ImageSelection> {
    match s.to_ascii_lowercase().as_str() {
        "all" => Ok(::petunia::ImageSelection::All),
        "main" | "default" => Ok(::petunia::ImageSelection::Default),
        other => Err(crate::PetuniaError::new_err(format!(
            "convert: unknown images {other:?}; expected 'all' / 'main'"
        ))),
    }
}

/// Write one array to an image file, in the format the path's extension names.
///
/// A `.png`, `.jpg` or plain `.tif` makes a picture; an `.ome.tif`,
/// `.ome.zarr`, `.ozx` or bare `.zarr` keeps every channel, focal plane,
/// timepoint and sample type with the pixel size and channel names. A PNG
/// holds one plane of 1 to 4 channels at 8 or 16 bits and a JPEG one plane of
/// grey or RGB at 8 bits; other samples are rescaled to 8 bits with a warning.
/// A plain TIFF of several channels or planes is one page each, with an
/// ImageJ hyperstack description that says which page is which.
///
/// Parameters
/// ----------
/// array : numpy.ndarray
///     A C-contiguous `(H, W)`, `(H, W, C)` or `(T, C, Z, Y, X)` array, the
///     shapes `Level` reads return.
/// path : os.PathLike or str
///     The output path.
/// mpp : float or tuple[float, float], optional
///     The pixel size in micrometres, one for both axes or `(x, y)`.
/// mpp_z : float, optional
///     The distance between focal planes in micrometres.
/// channel_names : list[str], optional
///     One name per channel. Naming them marks the channels as independent,
///     so three named channels are not written as RGB.
/// quality : int, default 90
///     The JPEG quality, 1 to 100.
///
/// Raises
/// ------
/// PetuniaError
///     When the array's shape or dtype is not one petunia writes, or the
///     channel names do not match its channels.
/// InvalidOperationError
///     When the format cannot hold the array, such as a PNG of 5 channels or
///     a JPEG of several focal planes.
/// IoError
///     When the output cannot be written.
///
/// Warns
/// -----
/// PetuniaWarning
///     For each thing the output could not keep.
///
/// Examples
/// --------
/// >>> tile = slide.level(0)[0:1024, 0:1024]
/// >>> petunia.write(tile, "tile.png", mpp=slide.metadata.mpp)
/// >>> petunia.write(tile, "tile.jpg", quality=85)
/// >>> petunia.write(stack, "roi.ome.zarr", mpp=0.5, channel_names=["DAPI", "CD3"])
#[pyfunction]
#[pyo3(signature = (array, path, mpp = None, mpp_z = None, channel_names = None, quality = 90))]
pub fn write(
    py: Python<'_>,
    array: Bound<'_, PyAny>,
    path: PathBuf,
    mpp: Option<Bound<'_, PyAny>>,
    mpp_z: Option<f64>,
    channel_names: Option<Vec<String>>,
    quality: u8,
) -> PyResult<()> {
    use ::petunia::{metadata, ChannelDesc, InMemoryImage, Metadata, Photometric, Writer};
    let pixels = crate::convert::numpy_to_stack(&array)?;
    let mut meta = Metadata::new();
    if let Some(mpp) = mpp {
        let (x, y) = match mpp.extract::<f64>() {
            Ok(v) => (v, v),
            Err(_) => mpp.extract::<(f64, f64)>().map_err(|_| {
                crate::PetuniaError::new_err("write: mpp is a float or an (x, y) pair")
            })?,
        };
        meta.insert(metadata::MPP_X, x.to_string());
        meta.insert(metadata::MPP_Y, y.to_string());
    }
    if let Some(z) = mpp_z {
        meta.insert(metadata::MPP_Z, z.to_string());
    }
    let mut image = InMemoryImage { metadata: meta, ..InMemoryImage::new(pixels) };
    if let Some(names) = channel_names {
        if u32::try_from(names.len()).ok() != Some(image.array.channels()) {
            return Err(crate::PetuniaError::new_err(format!(
                "write: {} channel names for {} channels",
                names.len(),
                image.array.channels()
            )));
        }
        image.channels = names
            .into_iter()
            .map(|n| ChannelDesc { label: Some(n), color: None, window: None, active: true })
            .collect();
        image.photometric = Some(Photometric::Multichannel);
    }
    if !(1..=100).contains(&quality) {
        return Err(crate::PetuniaError::new_err("write: quality is 1 to 100"));
    }
    let jpeg = ::petunia::image_out::ImageFormat::Jpeg { quality };
    let writer: Box<dyn Writer> = match ::petunia::image_out::ImageFormat::for_path(&path) {
        Some(::petunia::image_out::ImageFormat::Jpeg { .. }) => Box::new(::petunia::image_out::ImageWriter::new(jpeg)),
        _ => ::petunia::convert::writer_for(&path).ok_or_else(|| {
            crate::PetuniaError::new_err(format!(
                "write: cannot tell the format of {} from its name; use .png, .jpg, .tif, \
                 .ome.tif, .ome.zarr, .ozx or .zarr",
                path.display()
            ))
        })?,
    };
    let scan = ::petunia::Scan::from_memory(image);
    let report = py
        .detach(move || writer.write(&scan, &path, &::petunia::WriteOptions::default()))
        .map_err(to_pyerr)?;
    crate::notes::warn_all(py, &report.notes)
}

/// Write a slide to OME-Zarr, a single-file `.ozx`, a bare `.zarr` array, or a
/// pyramidal OME-TIFF.
///
/// The conversion streams chunk by chunk in bounded memory. Metadata supplied
/// with `Scan.with_mpp` and the other `with_` methods is written with the
/// pixels. An OME-Zarr source's own `labels/` are carried into the output
/// beside any named in `labels`. What the target cannot hold, such as the extra
/// images and label groups a bare `.zarr` drops and the label groups of the
/// source that an OME-TIFF drops, is reported as a `PetuniaWarning`.
///
/// Parameters
/// ----------
/// slide : Scan
///     The slide to write.
/// path : os.PathLike or str
///     The output path.
/// format : str, optional
///     `"ome-zarr"`, `"ozx"`, `"zarr"` or `"ome-tiff"`. The default follows
///     the extension of `path`, where `.ome.tif` and `.ome.tiff` write an
///     OME-TIFF.
/// metadata : str, default "standard"
///     How much metadata to write. `"minimal"` writes geometry, axes and level
///     scales, `"standard"` adds the pixel size, image name, channel display
///     settings and magnification, and `"full"` adds every source property.
/// codec : str, default "blosc"
///     The chunk compression, `"none"`, `"gzip"`, `"zstd"` or `"blosc"`. An
///     OME-TIFF takes `"none"`, `"deflate"` or `"lzw"`, and writes `"gzip"`
///     and the default as Deflate.
/// levels : int or str, optional
///     `"source"` keeps the source pyramid, which is the default, `"single"`
///     writes level 0 only, and an int `n` rebuilds an `n`-level pyramid.
/// images : str, default "all"
///     `"all"` writes the main pyramid with the label, macro, thumbnail and any
///     other pyramids, and `"main"` writes the main pyramid only.
/// chunk : tuple[int, int] or str, optional
///     The chunk shape as `(width, height)` or `"WxH"`, such as `(1024, 512)`
///     for chunks 1024 pixels wide. Each chunk holds one channel, focal plane and timepoint. With
///     `shard` set, it is the shape of a shard. For an OME-TIFF it is the tile
///     size, 512x512 by default. A chunk larger than the image is cut to it,
///     as is an OME-TIFF tile over 256 MiB.
/// shard : tuple[int, int] or str, optional
///     The shape of the chunks inside each shard, in the form of `chunk`. It
///     must divide `chunk` evenly, and setting it writes a sharded store.
/// checksum : bool, default False
///     Whether to append a checksum to every chunk.
/// clevel : int, optional
///     The compression level. The default is 6 for `"gzip"` and `"deflate"`
///     and 5 for `"zstd"` and `"blosc"`.
/// blosc_compressor : str, default "zstd"
///     The compressor inside blosc, `"blosclz"`, `"lz4"`, `"lz4hc"`,
///     `"snappy"`, `"zlib"` or `"zstd"`.
/// blosc_shuffle : str, default "bit"
///     The blosc shuffle, `"none"`, `"byte"` or `"bit"`.
/// labels : dict[str, Scan], optional
///     Segmentation masks to write under `labels/<name>`. Every pyramid level
///     petunia computes for a mask is point-sampled, because averaging object
///     labels invents objects.
/// ngff_version : str, default "0.5"
///     The OME-Zarr version to write, `"0.5"` or `"0.6"`. A bare `.zarr` has no
///     OME metadata and ignores it.
///
/// Raises
/// ------
/// PetuniaError
///     When an option has an unknown value, or a Zarr-only option (`shard`,
///     `checksum`, `labels`, or a Zarr codec) is given for an OME-TIFF.
/// IoError
///     When the output cannot be written.
///
/// Warns
/// -----
/// PetuniaWarning
///     For each thing the output could not keep.
///
/// Examples
/// --------
/// >>> slide = petunia.Scan("slide.svs")
/// >>> petunia.convert(slide, "slide.ome.zarr")
/// >>> petunia.convert(slide, "slide.ozx", levels=6, codec="zstd")
/// >>> mask = petunia.Scan("mask.tif")
/// >>> petunia.convert(slide, "slide.ozx", labels={"nuclei": mask})
/// >>> petunia.convert(slide, "slide.ome.tiff", codec="lzw")
#[pyfunction]
#[pyo3(signature = (
    slide,
    path,
    format = None,
    metadata = "standard",
    codec = "blosc",
    levels = None,
    images = "all",
    chunk = None,
    shard = None,
    checksum = false,
    clevel = None,
    blosc_compressor = "zstd",
    blosc_shuffle = "bit",
    labels = None,
    ngff_version = "0.5",
))]
#[allow(clippy::too_many_arguments)]
pub fn convert(
    py: Python<'_>,
    slide: &Scan,
    path: PathBuf,
    format: Option<String>,
    metadata: &str,
    codec: &str,
    levels: Option<Bound<'_, PyAny>>,
    images: &str,
    chunk: Option<Bound<'_, PyAny>>,
    shard: Option<Bound<'_, PyAny>>,
    checksum: bool,
    clevel: Option<u8>,
    blosc_compressor: &str,
    blosc_shuffle: &str,
    labels: Option<Bound<'_, PyAny>>,
    ngff_version: &str,
) -> PyResult<()> {
    // The format wins over the extension. An output neither names is left for
    // the library to refuse, which says what it expects.
    let format = parse_format(format.as_deref())?.or_else(|| ::petunia::convert::OutputFormat::infer_from_path(&path));
    let to_ome_tiff = format == Some(::petunia::convert::OutputFormat::OmeTiff);

    // The source store's own masks first, then the caller's, so a conversion
    // that names none still keeps what the input carried. An OME-TIFF has no
    // place for masks. The library refuses the ones the caller names, and
    // those the source carries, which the caller did not ask for, are left
    // out with a warning.
    let asked = parse_labels(labels.as_ref())?;
    let left_out = if to_ome_tiff && asked.is_empty() { slide.labels.len() } else { 0 };
    let mut label_specs = if left_out > 0 { Vec::new() } else { slide.labels.clone() };
    label_specs.extend(asked);
    let mut opts = ::petunia::convert::ConvertOptions {
        format,
        levels: parse_levels(levels.as_ref())?,
        images: parse_images(images)?,
        detail: parse_metadata(metadata)?,
        ngff_version: parse_ngff_version(ngff_version)?,
        labels: label_specs,
        ..Default::default()
    };
    // The two targets take the same arguments under the meaning each has for
    // them. The library refuses a shard, a checksum or labels for an OME-TIFF.
    opts.write.inner_chunk_shape = parse_chunk_shape("shard", shard.as_ref())?;
    opts.write.checksum = checksum;
    let chunk = parse_chunk_shape("chunk", chunk.as_ref())?;
    if to_ome_tiff {
        opts.tiff.compression = parse_tiff_codec(codec)?;
        if let Some(&[height, width]) = chunk.as_deref() {
            // A TIFF tile's sides are 32-bit numbers.
            let side = |n: u64| {
                u32::try_from(n).map_err(|_| {
                    pyo3::exceptions::PyValueError::new_err(format!(
                        "convert: chunk ({width}, {height}) is larger than an OME-TIFF tile can be"
                    ))
                })
            };
            opts.tiff.tile = (side(width)?, side(height)?);
        }
        if let Some(level) = clevel {
            opts.tiff.level = level.min(9);
        }
    } else {
        opts.write.codec = parse_codec(codec, clevel, blosc_compressor, blosc_shuffle)?;
        opts.write.chunk_shape = chunk;
    }

    // The scan already carries any `with_mpp` / `with_property` overlay - it is
    // the metadata bag on the handle, not a wrapper around a container.
    let scan = slide.inner.clone();
    let mut report = py
        .detach(move || ::petunia::convert::convert(&scan, &path, &opts))
        .map_err(to_pyerr)?;
    if left_out > 0 {
        let groups = if left_out == 1 { "label group" } else { "label groups" };
        report.notes.insert(
            0,
            petunia_core::Note::material(format!(
                "Dropping {left_out} {groups} of the source: an OME-TIFF has no `labels/` group; write \
                 `.ome.zarr` or `.ozx` to keep them"
            )),
        );
    }
    crate::notes::warn_all(py, &report.notes)
}
