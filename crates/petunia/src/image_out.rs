// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Writing one image as a single picture file, a PNG, a JPEG or a plain TIFF.
//!
//! Each holds one image at one level. A PNG holds one plane of 1 to 4
//! channels at 8 or 16 bits, and a JPEG one plane of grey or RGB at 8 bits; a
//! TIFF holds any channel count, focal planes, timepoints and sample type, as
//! [`crate::tiff::write`] lays them out. All three record the pixel size where
//! the format has a place for it.
//!
//! [`ImageWriter`] is the [`Writer`] for them, which
//! [`crate::convert::writer_for`] picks for a `.png`, `.jpg` or `.jpeg`, or a
//! `.tif` or `.tiff` that is not `.ome.tif`.

use std::path::Path;

use petunia_core::writer::{plan, write_staged};
use petunia_core::{Error, MetadataDetail, Note, Region, Result, SampleType, Scan, WriteOptions, WriteReport, Writer};

/// A single-picture file format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ImageFormat {
    Png,
    /// `quality` 1 to 100.
    Jpeg { quality: u8 },
    /// A classic TIFF; an OME-TIFF is [`crate::ome_tiff::write`]'s.
    Tiff,
}

impl ImageFormat {
    /// The format `dst`'s extension names, with JPEG at quality 90.
    pub fn for_path(dst: &Path) -> Option<ImageFormat> {
        let name = dst.file_name()?.to_string_lossy().to_ascii_lowercase();
        if name.ends_with(".ome.tif") || name.ends_with(".ome.tiff") {
            return None;
        }
        match name.rsplit('.').next()? {
            "png" => Some(ImageFormat::Png),
            "jpg" | "jpeg" => Some(ImageFormat::Jpeg { quality: 90 }),
            "tif" | "tiff" => Some(ImageFormat::Tiff),
            _ => None,
        }
    }

    fn name(self) -> &'static str {
        match self {
            ImageFormat::Png => "PNG",
            ImageFormat::Jpeg { .. } => "JPEG",
            ImageFormat::Tiff => "TIFF",
        }
    }
}

/// The [`Writer`] for a PNG, a JPEG or a plain TIFF.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageWriter {
    pub format: ImageFormat,
}

impl ImageWriter {
    pub fn new(format: ImageFormat) -> ImageWriter {
        ImageWriter { format }
    }

    /// The writer for `dst`'s extension, as [`ImageFormat::for_path`] reads it.
    pub fn for_path(dst: &Path) -> Option<ImageWriter> {
        ImageFormat::for_path(dst).map(ImageWriter::new)
    }
}

impl Writer for ImageWriter {
    fn name(&self) -> &'static str {
        match self.format {
            ImageFormat::Png => "png",
            ImageFormat::Jpeg { .. } => "jpeg",
            ImageFormat::Tiff => "tiff",
        }
    }

    fn write(&self, src: &Scan, dst: &Path, opts: &WriteOptions) -> Result<WriteReport> {
        let fmt = self.format.name();
        let plans = plan(src, opts)?;
        let mut report = WriteReport::default();
        if plans.len() > 1 {
            report.notes.push(Note::material(format!(
                "Writing image {} only and dropping {} other image(s): a {fmt} holds one image",
                plans[0].index,
                plans.len() - 1
            )));
        }
        if plans[0].levels.len() > 1 {
            report.notes.push(Note::material(format!(
                "Writing level 0 only and dropping {} pyramid level(s): a {fmt} holds one level",
                plans[0].levels.len() - 1
            )));
        }
        let image = src
            .image(plans[0].index)
            .ok_or_else(|| Error::InvalidFormat("write: the planned image is gone".into()))?;
        let axes = image.desc().axes;
        let (t, z, c) = (axes.t.size.max(1), axes.z.size.max(1), axes.c.size.max(1));
        let refuse = |reason: String| Error::InvalidOperation { operation: "write", reason };
        if self.format != ImageFormat::Tiff && (t > 1 || z > 1) {
            return Err(refuse(format!(
                "a {fmt} holds one plane, and this image has {t} timepoint(s) and {z} focal plane(s); \
                 write a TIFF, OME-TIFF or Zarr, or read one plane first"
            )));
        }
        match self.format {
            ImageFormat::Png if c > 4 => {
                return Err(refuse(format!("a PNG holds 1 to 4 channels, not {c}; read a channel range first")));
            }
            ImageFormat::Jpeg { .. } if c != 1 && c != 3 => {
                return Err(refuse(format!("a JPEG holds 1 or 3 channels, not {c}; read a channel range first")));
            }
            _ => {}
        }
        let mut pixels = image.read(Region::all().level(0).t(0..t).z(0..z).c(0..c).interleaved())?;
        let st = pixels.sample_type();
        let rescale = match self.format {
            ImageFormat::Png => !matches!(st, SampleType::U8 | SampleType::U16),
            ImageFormat::Jpeg { .. } => st != SampleType::U8,
            ImageFormat::Tiff => false,
        };
        if rescale {
            report.notes.push(Note::material(format!(
                "Rescaling {} samples to 8 bits from the image's own range: a {fmt} cannot hold them",
                st.name()
            )));
            pixels = petunia_core::normalize(&pixels, SampleType::U8);
        }
        let meta = src.metadata();
        let physical = opts.detail != MetadataDetail::Minimal;
        let mpp = meta.mpp_x().zip(meta.mpp_y()).filter(|_| physical);
        let mpp_z = meta.get(petunia_core::metadata::MPP_Z).and_then(|v| v.parse().ok()).filter(|_| physical);
        write_staged(dst, |path| {
            match self.format {
                ImageFormat::Png => std::fs::write(path, petunia_codec::png::encode(&pixels, mpp)?)?,
                ImageFormat::Jpeg { quality } => {
                    std::fs::write(path, petunia_codec::jpeg::encode(&pixels, quality, mpp)?)?;
                }
                ImageFormat::Tiff => {
                    let info = crate::tiff::write::TiffInfo {
                        mpp,
                        mpp_z,
                        photometric: image.desc().photometric,
                        deflate: true,
                    };
                    let mut file = std::io::BufWriter::new(std::fs::File::create(path)?);
                    crate::tiff::write::write(&pixels, &info, &mut file)?;
                    std::io::Write::flush(&mut file)?;
                }
            }
            Ok(())
        })?;
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 65536 timepoints of 65536 planes, whose product is zero in 32 bits,
    /// are refused as any two planes are. The store holds no chunk, so it
    /// takes no room.
    #[cfg(feature = "ome-zarr")]
    #[test]
    fn a_picture_refuses_a_stack_of_any_size() {
        let dir = std::env::temp_dir().join(format!("petunia-many-planes-{}.ome.zarr", std::process::id()));
        std::fs::create_dir_all(dir.join("0")).unwrap();
        for (planes, png) in [([65536, 65536], false), ([1, 2], false), ([1, 1], true)] {
            let [t, z] = planes;
            std::fs::write(dir.join("zarr.json"), r#"{"zarr_format": 3, "node_type": "group", "attributes": {"ome": {
                "version": "0.5", "multiscales": [{"axes": [{"name": "t", "type": "time"}, {"name": "z", "type": "space"},
                {"name": "y", "type": "space"}, {"name": "x", "type": "space"}], "datasets": [{"path": "0",
                "coordinateTransformations": [{"type": "scale", "scale": [1, 1, 1, 1]}]}]}]}}}"#).unwrap();
            std::fs::write(dir.join("0/zarr.json"), format!(r#"{{"zarr_format": 3, "node_type": "array",
                "shape": [{t}, {z}, 8, 8], "data_type": "uint8", "fill_value": 0,
                "chunk_grid": {{"name": "regular", "configuration": {{"chunk_shape": [1, 1, 8, 8]}}}},
                "chunk_key_encoding": {{"name": "default"}}, "codecs": [{{"name": "bytes"}}]}}"#)).unwrap();
            let src = crate::open(&dir).unwrap();
            let done = ImageWriter::new(ImageFormat::Png).write(&src, &dir.join("a.png"), &WriteOptions::default());
            match done {
                Ok(_) => assert!(png, "{planes:?}"),
                Err(e) => assert!(!png && e.to_string().contains("holds one plane"), "{planes:?}: {e}"),
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_extension_picks_the_format() {
        let of = |p: &str| ImageFormat::for_path(Path::new(p));
        assert_eq!(of("a.png"), Some(ImageFormat::Png));
        assert_eq!(of("A.JPG"), Some(ImageFormat::Jpeg { quality: 90 }));
        assert_eq!(of("a.jpeg"), Some(ImageFormat::Jpeg { quality: 90 }));
        assert_eq!(of("a.tif"), Some(ImageFormat::Tiff));
        assert_eq!(of("a.tiff"), Some(ImageFormat::Tiff));
        assert_eq!(of("a.ome.tif"), None, "an OME-TIFF is its own writer's");
        assert_eq!(of("a.ome.zarr"), None);
        assert_eq!(of("a"), None);
    }
}
