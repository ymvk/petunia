// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! An image held in memory, as a [`Scan`].
//!
//! A region read, a thumbnail or an array the caller built becomes a scan of
//! one image at one level, so every [`crate::Writer`] takes it as it takes an
//! opened file and the format follows the destination. The pixel size, channel
//! names and colours, and ICC profile it carries are what a writer records.

use crate::array::Array;
use crate::axes::{AxisExtent, Axes};
use crate::backend::{LevelBackend, LevelInfo};
use crate::container::{ChannelDesc, ImageDesc, ImageRole};
use crate::handle::{ImageParts, Scan};
use crate::metadata::Metadata;
use crate::pixel::{ChannelStorage, Photometric};
use crate::region::{LevelRect, Selection};
use crate::Result;

/// An array and what a writer should record about it.
///
/// Built with [`InMemoryImage::new`] and its fields set as needed; only the
/// array is required.
#[derive(Debug, Clone)]
pub struct InMemoryImage {
    /// The pixels, `[T, Z, Y, X, C]` in either layout.
    pub array: Array,
    /// The pixel size and anything else to carry, under the keys of
    /// [`crate::metadata`].
    pub metadata: Metadata,
    /// One description per channel, or empty for none.
    pub channels: Vec<ChannelDesc>,
    /// How the channels display; implied by the channel count when `None`,
    /// as [`Photometric::from_samples`] reads it.
    pub photometric: Option<Photometric>,
    pub icc_profile: Option<Vec<u8>>,
    pub name: Option<String>,
}

impl InMemoryImage {
    /// `array` with nothing recorded about it.
    pub fn new(array: Array) -> Self {
        InMemoryImage {
            array,
            metadata: Metadata::new(),
            channels: Vec::new(),
            photometric: None,
            icc_profile: None,
            name: None,
        }
    }
}

impl Scan {
    /// `array` as a scan of one image at one level, carrying `metadata`.
    pub fn from_array(array: Array, metadata: Metadata) -> Scan {
        Scan::from_memory(InMemoryImage { metadata, ..InMemoryImage::new(array) })
    }

    /// `image` as a scan of one image at one level.
    pub fn from_memory(image: InMemoryImage) -> Scan {
        let InMemoryImage { array, metadata, channels, photometric, icc_profile, name } = image;
        let [t, z, h, w, c] = array.shape();
        let present = |n: u32| if n > 1 { AxisExtent::full(n) } else { AxisExtent::ABSENT };
        let axes = Axes { t: present(t), z: present(z), c: present(c), ..Axes::default() };
        let photometric = photometric.unwrap_or_else(|| Photometric::from_samples(c));
        let info = LevelInfo {
            width: w,
            height: h,
            tile_width: w,
            tile_height: h,
            downsample: 1.0,
            sample_type: array.sample_type(),
            channel_storage: ChannelStorage::Interleaved,
            photometric,
            axes,
        };
        let desc = ImageDesc {
            role: ImageRole::Pyramid,
            name,
            base_dimensions: (w, h),
            level_count: 1,
            sample_type: info.sample_type,
            channel_storage: ChannelStorage::Interleaved,
            photometric,
            axes,
        };
        let level = MemoryLevel { info, array: array.to_layout(ChannelStorage::Interleaved) };
        let parts = ImageParts {
            default_plane: desc.middle_plane(),
            desc,
            levels: vec![std::sync::Arc::new(level)],
            channels,
            icc_profile: icc_profile.map(Into::into),
        };
        Scan::from_parts(vec![parts], metadata, 0)
    }
}

/// The one level of an [`InMemoryImage`], held interleaved so each `(t, z)`
/// plane is one contiguous run.
struct MemoryLevel {
    info: LevelInfo,
    array: Array,
}

/// Native [`LevelBackend`]. Core validates the rectangle, plane and channels
/// above the trait.
impl LevelBackend for MemoryLevel {
    fn info(&self) -> &LevelInfo {
        &self.info
    }

    fn decode(&self, rect: LevelRect, sel: Selection, layout: ChannelStorage) -> Result<Array> {
        let [_, zs, h, w, c] = self.array.shape();
        let bps = self.array.sample_type().bytes();
        let c_out = sel.c.1 - sel.c.0;
        let shape = [1, 1, rect.height(), rect.width(), c_out];
        let mut out = crate::array::zeroed(
            rect.height() as usize * rect.width() as usize * c_out as usize * bps,
        );
        self.copy_interleaved_into(rect, sel, zs, h, w, c, bps, &mut out);
        let pixels = Array::from_raw(out, shape, ChannelStorage::Interleaved, self.array.sample_type())?;
        Ok(pixels.to_layout(layout))
    }

    fn decode_into(&self, rect: LevelRect, sel: Selection, layout: ChannelStorage, out: &mut [u8]) -> Result<()> {
        if layout != ChannelStorage::Interleaved {
            let decoded = self.decode(rect, sel, layout)?;
            return crate::backend::fill_from(out, decoded.as_slice());
        }
        let [_, zs, h, w, c] = self.array.shape();
        let bps = self.array.sample_type().bytes();
        let c_out = sel.c.1 - sel.c.0;
        let expected = rect.height() as usize * rect.width() as usize * c_out as usize * bps;
        if out.len() != expected {
            return Err(crate::Error::InvalidOperation {
                operation: "LevelBackend::decode_into",
                reason: format!("output buffer is {} bytes, expected {expected}", out.len()),
            });
        }
        self.copy_interleaved_into(rect, sel, zs, h, w, c, bps, out);
        Ok(())
    }

    /// A part is a copy of only its own rows.
    fn decodes_parts(&self) -> bool {
        true
    }
}

impl MemoryLevel {
    #[allow(clippy::too_many_arguments)]
    fn copy_interleaved_into(
        &self,
        rect: LevelRect,
        sel: Selection,
        zs: u32,
        h: u32,
        w: u32,
        c: u32,
        bps: usize,
        out: &mut [u8],
    ) {
        let bpp = c as usize * bps;
        let stride = w as usize * bpp;
        let plane = (sel.plane.t as usize * zs as usize + sel.plane.z as usize) * h as usize * stride;
        let src = self.array.as_slice();
        let (rw, rh) = (rect.width() as usize, rect.height() as usize);
        if sel.c == (0, c) {
            let row = rw * bpp;
            if rect.x0 == 0 && rect.width() == w {
                let at = plane + rect.y0 as usize * stride;
                out.copy_from_slice(&src[at..at + rh * stride]);
            } else {
                for (i, dst_row) in out.chunks_exact_mut(row).enumerate() {
                    let at = plane + (rect.y0 as usize + i) * stride + rect.x0 as usize * bpp;
                    dst_row.copy_from_slice(&src[at..at + row]);
                }
            }
            return;
        }
        let c0_bytes = sel.c.0 as usize * bps;
        let out_bpp = (sel.c.1 - sel.c.0) as usize * bps;
        let out_row_bytes = rw * out_bpp;
        for (i, dst_row) in out.chunks_exact_mut(out_row_bytes).enumerate() {
            let row_base = plane + (rect.y0 as usize + i) * stride + rect.x0 as usize * bpp + c0_bytes;
            for (x, dst_px) in dst_row.chunks_exact_mut(out_bpp).enumerate() {
                let s = row_base + x * bpp;
                dst_px.copy_from_slice(&src[s..s + out_bpp]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::axes::Plane;
    use crate::pixel::SampleType;
    use crate::region::Region;

    /// A 2 x 3 x 5 x 4 x 2 array whose every sample names its own position.
    fn numbered(layout: ChannelStorage) -> Array {
        let shape = [2, 3, 5, 4, 2];
        let mut a = Array::new(shape, ChannelStorage::Interleaved, SampleType::U16);
        let mut data = Vec::new();
        for t in 0..2u16 {
            for z in 0..3u16 {
                for y in 0..5u16 {
                    for x in 0..4u16 {
                        for c in 0..2u16 {
                            data.extend_from_slice(&(t * 10000 + z * 1000 + y * 100 + x * 10 + c).to_ne_bytes());
                        }
                    }
                }
            }
        }
        a.as_mut_slice().copy_from_slice(&data);
        a.to_layout(layout)
    }

    fn sample(a: &Array, t: u32, z: u32, y: u32, x: u32, c: u32) -> u16 {
        let at = a.offset(t, z, y, x, c);
        u16::from_ne_bytes([a.as_slice()[at], a.as_slice()[at + 1]])
    }

    #[test]
    fn a_region_of_one_plane_reads_back_the_samples_it_covers() {
        for layout in [ChannelStorage::Interleaved, ChannelStorage::Planar] {
            let scan = Scan::from_array(numbered(layout), Metadata::new());
            let image = scan.default_image().unwrap();
            assert_eq!(image.dimensions(), (4, 5));
            assert_eq!(image.desc().axes.c.size, 2);
            let got = image
                .read(Region::bbox(1, 2, 3, 2).level(0).plane(Plane::at(1, 2)).c(1..2).interleaved())
                .unwrap();
            assert_eq!((got.width(), got.height(), got.channels()), (3, 2, 1));
            assert_eq!(sample(&got, 0, 0, 0, 0, 0), 12000 + 200 + 10 + 1);
            assert_eq!(sample(&got, 0, 0, 1, 2, 0), 12000 + 300 + 30 + 1);
        }
    }

    /// One plane named as a range, as a converter reading one chunk deep
    /// asks for it, is that plane and not the default one.
    #[test]
    fn a_one_plane_range_reads_that_plane() {
        let scan = Scan::from_array(numbered(ChannelStorage::Interleaved), Metadata::new());
        let image = scan.default_image().unwrap();
        for (t, z) in [(0, 0), (0, 2), (1, 1)] {
            let by_range = image.read(Region::bbox(0, 0, 4, 5).level(0).t(t..t + 1).z(z..z + 1).interleaved()).unwrap();
            let by_plane = image.read(Region::bbox(0, 0, 4, 5).level(0).plane(Plane::at(t, z)).interleaved()).unwrap();
            assert_eq!(by_range.as_slice(), by_plane.as_slice(), "t {t} z {z}");
            assert_eq!(sample(&by_range, 0, 0, 0, 0, 0), (t * 10000 + z * 1000) as u16);
        }
    }

    #[test]
    fn a_block_of_planes_reads_back_whole() {
        let src = numbered(ChannelStorage::Interleaved);
        let scan = Scan::from_array(src.clone(), Metadata::new());
        let all = scan
            .default_image()
            .unwrap()
            .read(Region::bbox(0, 0, 4, 5).level(0).t(0..2).z(0..3).c(0..2).interleaved())
            .unwrap();
        assert_eq!(all.shape(), src.shape());
        assert_eq!(all.as_slice(), src.as_slice());
    }

    #[test]
    fn what_the_caller_records_reaches_the_scan() {
        let mut metadata = Metadata::new();
        metadata.insert(crate::metadata::MPP_X, "0.5");
        let image = InMemoryImage {
            metadata,
            channels: vec![ChannelDesc { label: Some("DAPI".into()), color: None, window: None, active: true }; 2],
            photometric: Some(Photometric::Multichannel),
            name: Some("roi".into()),
            ..InMemoryImage::new(numbered(ChannelStorage::Interleaved))
        };
        let scan = Scan::from_memory(image);
        let image = scan.default_image().unwrap();
        assert_eq!(scan.metadata().mpp_x(), Some(0.5));
        assert_eq!(image.channel_info()[0].label.as_deref(), Some("DAPI"));
        assert_eq!(image.desc().name.as_deref(), Some("roi"));
        assert_eq!(image.desc().photometric, Photometric::Multichannel);
        assert_eq!((image.desc().axes.t.size, image.desc().axes.z.size), (2, 3));
    }
}
