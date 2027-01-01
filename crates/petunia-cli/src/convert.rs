// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! `petunia convert <in> <out>`, which calls [`petunia::convert`] with a few
//! common knobs surfaced as flags. Every interesting code path lives in the
//! library, and this module is the argument surface plus a thin runner.

use std::path::PathBuf;

use clap::ValueEnum;
use petunia::convert::{
    convert as run_convert, ConvertLevels, ConvertOptions, LabelSpec, OutputFormat,
};
use petunia::ome_tiff::write::{TiffCompression, TiffEncodeOptions};
use petunia::ome_zarr::model::label::{ImageLabel, LabelSource};
use petunia::ome_zarr::write::{
    BloscCompressionLevel, BloscCompressor, BloscShuffleMode, Codec, EncodeOptions,
};
use petunia::Note;


#[derive(clap::Args, Debug)]
pub struct ConvertArgs {
    /// Input slide, either a local path or a URL with `--features remote`.
    ///
    /// Format inferred from extension.
    input: String,
    /// Output path. Format inferred from extension (`.zarr`,
    /// `.ome.zarr`, `.ozx`, `.ome.tiff`) unless `--format` overrides.
    output: PathBuf,
    /// Force the output format independent of the destination path's extension.
    ///
    /// Helpful when the filesystem strips extensions, or to write a `.ozx`
    /// payload at a non-standard path.
    #[arg(long, value_enum)]
    format: Option<CliOutputFormat>,
    /// Pyramid handling. `source` (default) copies each pyramid
    /// level from the input; `single` writes only level 0;
    /// `rebuild=N` discards the input pyramid and rebuilds N
    /// 2x downsampled levels.
    #[arg(long, default_value = "source", value_parser = parse_cli_levels)]
    levels: CliLevels,
    /// The source images to write.
    ///
    /// `all` (default) keeps the main pyramid plus the label / macro /
    /// thumbnail and any extra ROI pyramids, and `main` writes only the main
    /// pyramid. A bare `.zarr` holds one array and so always reduces to `main`,
    /// reporting what it dropped.
    #[arg(long, value_enum, default_value = "all")]
    images: CliImages,
    /// The amount of source metadata to carry into the OME-Zarr or .ozx
    /// output.
    ///
    /// `minimal` writes only the structural multiscales; `standard` (default)
    /// adds the physical pixel size (real micrometer scale), the image name,
    /// and an `omero` channel block; `full` additionally embeds the complete
    /// source property bag under `attributes.petunia`. (Ignored for `.zarr`,
    /// which is a bare array with no OME group.)
    #[arg(long, value_enum, default_value = "standard")]
    metadata: CliMetadata,
    /// Compression codec applied per chunk (Zarr) or per tile (OME-TIFF).
    ///
    /// `blosc` is the Zarr ecosystem default; `none` is fastest with the
    /// largest output; `zstd` / `gzip` use the matching Zarr v3 codec directly.
    /// OME-TIFF accepts `none` / `deflate` / `lzw` only, and names the valid
    /// set if given one of the others.
    #[arg(long, default_value = "blosc")]
    codec: CliCodec,
    /// Compression level (codec-specific).
    ///
    /// For `blosc` and `zstd` the practical range is 1..=9; ignored for `none`
    /// and `lzw`. The default is 6 for `gzip` and `deflate` and 5 for `zstd`
    /// and `blosc`.
    #[arg(long)]
    clevel: Option<u8>,
    /// Inner compressor used by `--codec blosc`, and refused with any other
    /// codec.
    ///
    /// `zstd` (default) gives the best ratio; `lz4` and `blosclz` favour decode
    /// speed.
    #[arg(long, value_enum)]
    blosc_compressor: Option<CliBloscCompressor>,
    /// Byte/bit pre-shuffle for `--codec blosc`, and refused with any other
    /// codec.
    ///
    /// `bit` (default) usually compresses multi-channel / numeric pixel data
    /// best; `byte` shuffles whole bytes; `none` disables shuffling.
    #[arg(long, value_enum)]
    blosc_shuffle: Option<CliBloscShuffle>,
    /// Outer chunk shape `WxH`, or the tile size of an OME-TIFF.
    ///
    /// Each chunk holds one channel, focal plane and timepoint. Default lets
    /// the writer pick `512x512`. A chunk larger than the image is cut to it,
    /// as is an OME-TIFF tile over 256 MiB.
    #[arg(long, value_parser = parse_chunk_shape)]
    chunk: Option<ChunkShape>,
    /// Sharding inner-chunk shape `WxH`.
    ///
    /// When set, the array uses the NGFF v0.5 sharding-codec layout, so
    /// `--chunk` becomes the outer shard shape and inner chunks of this size
    /// are packed inside.
    ///
    /// Worth setting for a `.ozx` that will be served over the network. With
    /// `--chunk 1024x1024 --shard 512x512` it keeps today's read granularity,
    /// cuts the archive's central directory 3.9x and drops a remote open from
    /// 12 range requests to 9. It costs about 1.6x on a local region read, so
    /// an archive read from a local disk is better left unsharded.
    ///
    /// Inner shape must divide outer shape evenly.
    #[arg(long, value_parser = parse_chunk_shape)]
    shard: Option<ChunkShape>,
    /// Append a `crc32c` checksum to each chunk.
    ///
    /// Recommended for archival storage. Off by default to match what most
    /// existing NGFF writers produce.
    #[arg(long)]
    checksum: bool,
    /// OME-NGFF revision to stamp on `.ome.zarr` and `.ozx` output.
    ///
    /// `0.5` is the default because it is what the readers around petunia
    /// accept today. `0.6` is released and stamps `0.6`; stores written during
    /// its draft (`0.6rc0`, `0.6.dev4`) still read. Ignored for `.zarr`, which
    /// has no OME group, and for `.ome.tiff`.
    #[arg(long, value_enum, default_value = "0.5")]
    ngff_version: CliNgffVersion,
    /// A segmentation mask to write into the output's `labels/` group, as
    /// `PATH` or `PATH:NAME`. Repeatable.
    ///
    /// `NAME` becomes the group name under `labels/` and defaults to the
    /// file's stem, so `--labels nuclei.tif` writes `labels/nuclei`. The mask
    /// is opened like any other slide, so anything petunia reads can be one.
    ///
    /// Every pyramid level petunia computes for a mask is point-sampled,
    /// because averaging object identifiers invents objects that are not
    /// there.
    ///
    /// An OME-Zarr source's own `labels/` are carried through without this
    /// flag; these are written beside them.
    ///
    /// A `.zarr` target is one array with no group to hold an index, so it
    /// drops them and says so. An `.ome.tiff` target has no `labels/` concept
    /// either. It refuses this flag, and it leaves out the labels of an
    /// OME-Zarr source and says so.
    #[arg(long = "labels", value_name = "PATH[:NAME]")]
    labels: Vec<String>,
}

/// OME-NGFF output revision.
///
/// Mirrors [`petunia::convert::NgffWriteVersion`].
#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
enum CliNgffVersion {
    #[value(name = "0.5")]
    V05,
    #[value(name = "0.6")]
    V06,
}

impl From<CliNgffVersion> for petunia::convert::NgffWriteVersion {
    fn from(v: CliNgffVersion) -> Self {
        use petunia::convert::NgffWriteVersion as N;
        match v {
            CliNgffVersion::V05 => N::V05,
            CliNgffVersion::V06 => N::V06,
        }
    }
}

#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
enum CliOutputFormat {
    Zarr,
    OmeZarr,
    Ozx,
    OmeTiff,
}

impl From<CliOutputFormat> for OutputFormat {
    fn from(v: CliOutputFormat) -> Self {
        match v {
            CliOutputFormat::Zarr => OutputFormat::Zarr,
            CliOutputFormat::OmeZarr => OutputFormat::OmeZarr,
            CliOutputFormat::Ozx => OutputFormat::Ozx,
            CliOutputFormat::OmeTiff => OutputFormat::OmeTiff,
        }
    }
}

#[derive(Clone, Debug)]
enum CliLevels {
    Source,
    Single,
    Rebuild(u32),
}

/// Custom parser for `--levels`, accepting the open-ended `rebuild=N` syntax
/// alongside the fixed `source` and `single` values.
///
/// Clap's `ValueEnum` derive only handles fixed variants; `value_parser = ...`
/// accepts any `Fn(&str) -> Result<T, _>`.
fn parse_cli_levels(input: &str) -> Result<CliLevels, String> {
    match input {
        "source" => Ok(CliLevels::Source),
        "single" => Ok(CliLevels::Single),
        other if other.starts_with("rebuild=") => {
            let n_str = &other["rebuild=".len()..];
            let n: u32 = n_str
                .parse()
                .map_err(|_| format!("invalid rebuild count: {n_str:?}"))?;
            if n == 0 {
                return Err("rebuild=0 is invalid; use `single`".into());
            }
            Ok(CliLevels::Rebuild(n))
        }
        other => Err(format!(
            "unknown levels variant {other:?}; expected `source`, \
             `single`, or `rebuild=N`"
        )),
    }
}

#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
enum CliCodec {
    None,
    Gzip,
    Zstd,
    Blosc,
    Deflate,
    Lzw,
}

/// Metadata detail tier.
///
/// Mirrors [`petunia::convert::MetadataLevel`].
#[derive(ValueEnum, Clone, Copy, Debug)]
enum CliMetadata {
    Minimal,
    Standard,
    Full,
}

impl From<CliMetadata> for petunia::convert::MetadataLevel {
    fn from(v: CliMetadata) -> Self {
        use petunia::convert::MetadataLevel as M;
        match v {
            CliMetadata::Minimal => M::Minimal,
            CliMetadata::Standard => M::Standard,
            CliMetadata::Full => M::Full,
        }
    }
}

/// Image selection. The two the CLI exposes; the richer forms (by role, by
/// index) are library-only, because a flag for them would need a vocabulary
/// for roles that the `info` output does not yet share.
#[derive(ValueEnum, Clone, Copy, Debug)]
enum CliImages {
    All,
    Main,
}

impl From<CliImages> for petunia::ImageSelection {
    fn from(v: CliImages) -> Self {
        match v {
            CliImages::All => petunia::ImageSelection::All,
            CliImages::Main => petunia::ImageSelection::Default,
        }
    }
}

/// Inner compressor for the blosc meta-codec.
///
/// Mirrors [`BloscCompressor`]; surfaced so `--codec blosc` is fully
/// configurable from the CLI.
#[derive(ValueEnum, Clone, Copy, Debug)]
enum CliBloscCompressor {
    Blosclz,
    Lz4,
    Lz4hc,
    Snappy,
    Zlib,
    Zstd,
}

impl From<CliBloscCompressor> for BloscCompressor {
    fn from(v: CliBloscCompressor) -> Self {
        match v {
            CliBloscCompressor::Blosclz => BloscCompressor::BloscLZ,
            CliBloscCompressor::Lz4 => BloscCompressor::LZ4,
            CliBloscCompressor::Lz4hc => BloscCompressor::LZ4HC,
            CliBloscCompressor::Snappy => BloscCompressor::Snappy,
            CliBloscCompressor::Zlib => BloscCompressor::Zlib,
            CliBloscCompressor::Zstd => BloscCompressor::Zstd,
        }
    }
}

/// Blosc shuffle preprocessor.
///
/// Mirrors [`BloscShuffleMode`].
#[derive(ValueEnum, Clone, Copy, Debug)]
enum CliBloscShuffle {
    None,
    Byte,
    Bit,
}

impl From<CliBloscShuffle> for BloscShuffleMode {
    fn from(v: CliBloscShuffle) -> Self {
        match v {
            CliBloscShuffle::None => BloscShuffleMode::NoShuffle,
            CliBloscShuffle::Byte => BloscShuffleMode::Shuffle,
            CliBloscShuffle::Bit => BloscShuffleMode::BitShuffle,
        }
    }
}

/// The plane of a `--chunk` or `--shard` flag, as its width and height.
///
/// Each format places the plane on its own axes. Zarr writes it as the last
/// two array axes, `(y, x)`, with one index per chunk on every axis before
/// them, and OME-TIFF uses it as the tile size.
#[derive(Debug, Clone, Copy)]
struct ChunkShape {
    width: u64,
    height: u64,
}

impl ChunkShape {
    /// The plane in Zarr array order, `[height, width]`.
    fn plane(self) -> Vec<u64> {
        vec![self.height, self.width]
    }

    /// The plane as the tile of an OME-TIFF, `(width, height)`.
    ///
    /// A TIFF states a tile side in 32 bits, so a larger one is refused.
    /// Cutting it to its low 32 bits would write tiles of a size nobody asked
    /// for.
    fn tile(self) -> Result<(u32, u32), String> {
        let side = |n: u64| {
            u32::try_from(n).map_err(|_| {
                format!(
                    "--chunk {}x{} is too large for an OME-TIFF, whose tile sides are 32-bit numbers",
                    self.width, self.height
                )
            })
        };
        Ok((side(self.width)?, side(self.height)?))
    }
}

/// Parse `WxH`.
///
/// A third entry is refused rather than read. A chunk holds one channel, so a
/// channel entry would mean nothing, and a three-entry shape is as likely to be
/// written in array order (`1x1024x1024`) as in `WxHxC`.
fn parse_chunk_shape(s: &str) -> Result<ChunkShape, String> {
    let mut parts = Vec::new();
    for token in s.split('x') {
        let n: u64 = token
            .parse()
            .map_err(|e| format!("invalid chunk dim {token:?}: {e}"))?;
        if n == 0 {
            return Err(format!("chunk dim must be > 0, got {token:?}"));
        }
        parts.push(n);
    }
    match parts[..] {
        [width, height] => Ok(ChunkShape { width, height }),
        _ => Err(format!(
            "chunk shape {s:?} is not WxH; a chunk holds one channel, focal plane and \
             timepoint, so the shape names its width and height only"
        )),
    }
}

/// Split a `--labels` argument into its path and its group name.
///
/// `PATH:NAME` names the group; a bare `PATH` takes the file's stem, so
/// `--labels nuclei.tif` writes `labels/nuclei`. A colon that a path follows
/// splits nothing, as in `C:\masks\nuclei.tif`. Where the system has `drives`,
/// as Windows does, neither does the colon after one letter at the start, so
/// `C:nuclei.tif` is a path there.
fn split_label_arg(arg: &str, drives: bool) -> (&str, String) {
    if let Some((path, name)) = arg.rsplit_once(':')
        && !name.is_empty()
        && !name.contains(['/', '\\'])
        && !path.is_empty()
        && !(drives && matches!(path.as_bytes(), [letter] if letter.is_ascii_alphabetic()))
    {
        return (path, name.to_string());
    }
    let file = arg.trim_end_matches(|c| c == '/' || (drives && c == '\\'));
    let file = file.rsplit(|c| c == '/' || (drives && matches!(c, '\\' | ':'))).next().unwrap_or(file);
    let stem = file.split('.').next().filter(|_| !matches!(file, "" | "." | "..")).unwrap_or("label");
    (arg, stem.to_string())
}

/// Open each `--labels` argument as a mask, ready for the writer.
///
/// `image-label.source.image` is `"../.."`, which is where the labelled image
/// sits relative to `labels/<name>/`. Nothing else is filled in, because
/// petunia was handed a mask rather than a colour table, and inventing one
/// would put display metadata in the store that no source stated.
fn open_label_masks(args: &[String]) -> Result<Vec<LabelSpec>, Box<dyn std::error::Error>> {
    args.iter()
        .map(|arg| {
            let (path, name) = split_label_arg(arg, cfg!(windows));
            let source = crate::input::open_input_scan(path)
                .map_err(|e| format!("--labels {arg}: {e}"))?;
            Ok(LabelSpec {
                name,
                source,
                label: ImageLabel {
                    source: Some(LabelSource {
                        image: Some("../..".to_string()),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
            })
        })
        .collect()
}

/// Open the input, keeping the segmentation masks an OME-Zarr source carries.
///
/// A [`petunia::Scan`] has no label concept, so an OME-Zarr source is opened
/// through its own reader here and reduced to a `Scan` afterwards. That is one
/// open either way. Every other format has no `labels/` to lose.
fn open_source(
    input: &str,
) -> Result<(petunia::Scan, Vec<LabelSpec>), Box<dyn std::error::Error>> {
    let is_url = crate::input::looks_like_url(input);
    #[cfg(feature = "remote")]
    if is_url {
        let (scan, labels) = petunia::open_remote_labelled(input, &petunia::OpenOptions::resilient())?;
        return Ok((crate::input::reported(scan), labels));
    }
    let is_local_ome_zarr = !is_url && matches!(petunia::Backend::detect(input), Ok(petunia::Backend::OmeZarr));
    if is_local_ome_zarr {
        let src = petunia::ome_zarr::Scan::open(input)?;
        let labels = src.label_specs();
        return Ok((crate::input::reported(src.to_scan()), labels));
    }
    Ok((crate::input::open_input_scan(input)?, Vec::new()))
}

/// What a conversion to OME-TIFF says about the `labels/` groups of its source,
/// which the target has no place for. The wording follows the note a bare
/// `.zarr` target gives for the same loss.
fn dropped_source_labels(groups: usize) -> Note {
    let what = if groups == 1 { "label group" } else { "label groups" };
    Note::material(format!(
        "Dropping {groups} {what} of the source: an OME-TIFF has no `labels/` group; write `.ome.zarr` \
         or `.ozx` to keep them"
    ))
}

pub fn run(args: ConvertArgs) -> Result<(), Box<dyn std::error::Error>> {
    let (scan, mut labels) = open_source(&args.input)?;
    let from_source = labels.len();
    labels.extend(open_label_masks(&args.labels)?);
    // Notes on what this command leaves out before the writer runs.
    let mut left_out: Vec<Note> = Vec::new();

    // The format flag wins over the extension. An output neither names is left
    // for the library to refuse, which says what it expects.
    let format = args.format.map(OutputFormat::from).or_else(|| OutputFormat::infer_from_path(&args.output));
    let to_ome_tiff = format == Some(OutputFormat::OmeTiff);

    // The two targets take the same flags under the meaning each has for them.
    // A flag with no meaning for the target or the codec is refused by name,
    // not ignored.
    let blosc_target = !to_ome_tiff && matches!(args.codec, CliCodec::Blosc);
    if !blosc_target && (args.blosc_compressor.is_some() || args.blosc_shuffle.is_some()) {
        return Err("--blosc-compressor and --blosc-shuffle set up `--codec blosc` on a Zarr target, and \
                    this conversion does not use it"
            .into());
    }
    let mut write = EncodeOptions::default();
    let mut tiff = TiffEncodeOptions::default();
    if to_ome_tiff {
        // A mask named on the command line is a request this target cannot
        // meet, so it is refused. The masks an OME-Zarr source carries were
        // not asked for by anyone, and no flag turns them off, so those are
        // left out with a note, as a `.zarr` target leaves them out.
        if !args.labels.is_empty() {
            return Err("--labels writes an OME-Zarr `labels/` group; an OME-TIFF target has no equivalent".into());
        }
        if from_source > 0 {
            left_out.push(dropped_source_labels(from_source));
            labels.clear();
        }
        if args.shard.is_some() {
            return Err("--shard is a Zarr sharding-codec option; OME-TIFF has no equivalent".into());
        }
        if args.checksum {
            return Err("--checksum is a Zarr per-chunk crc32c option; OME-TIFF has no equivalent".into());
        }
        tiff.compression = match args.codec {
            CliCodec::None => TiffCompression::None,
            CliCodec::Lzw => TiffCompression::Lzw,
            // `gzip` and `deflate` are the same stream, and blosc's default
            // inner compressor is not expressible in TIFF at all, so the
            // default codec maps to the closest lossless TIFF codec rather
            // than failing on a flag the user never set.
            CliCodec::Deflate | CliCodec::Gzip | CliCodec::Blosc => TiffCompression::Deflate,
            CliCodec::Zstd => {
                return Err("--codec zstd is a Zarr codec; OME-TIFF accepts none / deflate / lzw".into());
            }
        };
        // `--chunk` is the TIFF tile size, the same idea under the name each
        // format uses for it. A tile spans every sample of a pixel.
        if let Some(c) = args.chunk {
            tiff.tile = c.tile()?;
        }
        if let Some(level) = args.clevel {
            tiff.level = level.min(9);
        }
    } else {
        write = EncodeOptions {
            chunk_shape: args.chunk.map(ChunkShape::plane),
            inner_chunk_shape: args.shard.map(ChunkShape::plane),
            codec: match args.codec {
                CliCodec::None => Codec::None,
                CliCodec::Gzip => Codec::Gzip { level: args.clevel.unwrap_or(Codec::GZIP_LEVEL) },
                CliCodec::Zstd => Codec::Zstd { level: i32::from(args.clevel.unwrap_or(Codec::ZSTD_LEVEL)) },
                CliCodec::Blosc => {
                    let level = args.clevel.unwrap_or(Codec::BLOSC_LEVEL).min(9);
                    Codec::Blosc {
                        cname: args.blosc_compressor.unwrap_or(CliBloscCompressor::Zstd).into(),
                        clevel: BloscCompressionLevel::try_from(level)
                            .map_err(|e| format!("invalid blosc clevel {level}: {e}"))?,
                        shuffle: args.blosc_shuffle.unwrap_or(CliBloscShuffle::Bit).into(),
                    }
                }
                other => {
                    return Err(format!(
                        "--codec {other:?} is an OME-TIFF codec; a Zarr target accepts \
                         none / gzip / zstd / blosc"
                    )
                    .into());
                }
            },
            checksum: args.checksum,
        };
    }

    let opts = ConvertOptions {
        format,
        images: args.images.into(),
        levels: match args.levels {
            CliLevels::Source => ConvertLevels::SourcePyramid,
            CliLevels::Single => ConvertLevels::SingleScale,
            CliLevels::Rebuild(n) => ConvertLevels::Rebuild(n),
        },
        write,
        tiff,
        detail: args.metadata.into(),
        ngff_version: args.ngff_version.into(),
        labels,
        threads: None,
    };

    crate::report::status(&format!(
        "Converting {} to {}",
        args.input,
        args.output.display()
    ));
    let started = std::time::Instant::now();
    let report = run_convert(&scan, &args.output, &opts)?;
    crate::report::notes(&left_out);
    crate::report::notes(&report.notes);
    crate::report::status(&format!("Done in {:.2}s", started.elapsed().as_secs_f64()));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The colon of a drive is no separator on a system that has drives, with
    /// or without a folder after it.
    #[test]
    fn a_label_argument_splits_at_a_name_and_not_at_a_drive() {
        let split = |arg: &'static str, drives| {
            let (path, name) = split_label_arg(arg, drives);
            (path, name)
        };
        for drives in [false, true] {
            assert_eq!(split("masks/nuclei.tif", drives), ("masks/nuclei.tif", "nuclei".into()));
            assert_eq!(split("nuclei.ome.zarr/", drives), ("nuclei.ome.zarr/", "nuclei".into()));
            assert_eq!(split("masks/n.tif:cells", drives), ("masks/n.tif", "cells".into()));
            assert_eq!(split("https://example.org/n.tif", drives), ("https://example.org/n.tif", "n".into()));
            assert_eq!(split(r"C:\masks\n.tif:cells", drives), (r"C:\masks\n.tif", "cells".into()));
            assert_eq!(split("ab:cells", drives), ("ab", "cells".into()));
            assert_eq!(split("..", drives).1, "label");
        }
        assert_eq!(split(r"C:\masks\nuclei.tif", true), (r"C:\masks\nuclei.tif", "nuclei".into()));
        assert_eq!(split("C:nuclei.tif", true), ("C:nuclei.tif", "nuclei".into()));
        assert_eq!(split("C:nuclei.tif:cells", true), ("C:nuclei.tif", "cells".into()));
        // A name of one letter is a file's where there are no drives.
        assert_eq!(split("m:cells", false), ("m", "cells".into()));
    }

    /// A chunk is a tile of the same sides while they fit in 32 bits, and an
    /// error naming the flag above that. Cutting a side to its low 32 bits
    /// would turn 4294967552 into 256.
    #[test]
    fn a_chunk_is_an_ome_tiff_tile_only_while_its_sides_fit() {
        let chunk = |s: &str| parse_chunk_shape(s).expect("a chunk shape");
        assert_eq!(chunk("1024x512").tile(), Ok((1024, 512)));
        assert_eq!(chunk("4294967295x16").tile(), Ok((u32::MAX, 16)));
        for too_large in ["4294967296x512", "512x4294967552", "18446744073709551615x18446744073709551615"] {
            let refused = chunk(too_large).tile().expect_err(too_large);
            assert!(refused.contains("--chunk") && refused.contains(too_large), "{refused}");
        }
        // A Zarr chunk has 64-bit sides, and keeps them.
        assert_eq!(chunk("4294967296x512").plane(), vec![512, 4294967296]);
    }

    /// The note agrees in number with what it counts, and has the shape every
    /// line on stderr has.
    #[test]
    fn the_note_on_dropped_labels_counts_them() {
        let one = dropped_source_labels(1);
        let three = dropped_source_labels(3);
        assert!(one.is_material() && three.is_material());
        assert!(one.message.starts_with("Dropping 1 label group of the source: an OME-TIFF"), "{}", one.message);
        assert!(three.message.starts_with("Dropping 3 label groups of the source: an OME-TIFF"), "{}", three.message);
    }
}
