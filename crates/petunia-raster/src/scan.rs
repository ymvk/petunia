// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Opening a JPEG or PNG as a one-image, one-level scan.

use std::borrow::Cow;
use std::ops::Deref;
use std::path::Path;
use std::sync::Arc;

use petunia_core::cache::Releasable;
use petunia_core::{Array, Axes, AxisExtent, Error, ImageDesc, ImageParts, ImageRole, LevelBackend, LevelRect, Metadata, MmapSource, Result, Source};

/// Which format a file is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Jpeg,
    Png,
}

impl Kind {
    /// The format whose signature `head` begins with.
    pub fn sniff(head: &[u8]) -> Option<Kind> {
        if head.starts_with(&[0xFF, 0xD8, 0xFF]) {
            Some(Kind::Jpeg)
        } else if head.starts_with(b"\x89PNG\r\n\x1a\n") {
            Some(Kind::Png)
        } else {
            None
        }
    }
}

/// An opened JPEG or PNG.
pub struct Scan {
    kind: Kind,
    desc: ImageDesc,
    level: Arc<dyn LevelBackend>,
    metadata: Metadata,
    icc_profile: Option<Vec<u8>>,
}

/// What a format's open makes of a file.
pub(crate) struct Opened {
    pub level: Arc<dyn LevelBackend>,
    pub metadata: Metadata,
    pub icc_profile: Option<Vec<u8>>,
}

impl Scan {
    /// Open a JPEG or PNG, telling which from its signature.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let source: Arc<dyn Source> = Arc::new(MmapSource::open(path.as_ref())?);
        Self::from_source(source)
    }

    /// Open a JPEG or PNG over an already-open [`Source`].
    ///
    /// Opening reads the headers only, so over a remote source it fetches the
    /// start of the file. The first pixel read fetches the rest, and the
    /// level holds that copy until it is released.
    ///
    /// # Errors
    ///
    /// [`Error::UnsupportedFormat`] for a file that is neither, or one whose
    /// format's feature is off, plus the format's own header errors.
    pub fn from_source(source: Arc<dyn Source>) -> Result<Self> {
        let head = source.range(0, source.len().min(8) as usize)?;
        let kind = Kind::sniff(&head)
            .ok_or_else(|| Error::UnsupportedFormat("neither a JPEG nor a PNG signature".into()))?;
        drop(head);
        let opened = match kind {
            #[cfg(feature = "jpeg")]
            Kind::Jpeg => crate::jpeg::open(source)?,
            #[cfg(feature = "png")]
            Kind::Png => crate::png::open(source)?,
            #[allow(unreachable_patterns)]
            other => {
                return Err(Error::UnsupportedFormat(format!(
                    "{other:?} files need petunia-raster's `{}` feature",
                    format!("{other:?}").to_ascii_lowercase()
                )));
            }
        };
        let info = opened.level.info();
        let desc = ImageDesc {
            role: ImageRole::Pyramid,
            name: None,
            base_dimensions: (info.width, info.height),
            level_count: 1,
            sample_type: info.sample_type,
            channel_storage: info.channel_storage,
            photometric: info.photometric,
            axes: info.axes,
        };
        Ok(Scan { kind, desc, level: opened.level, metadata: opened.metadata, icc_profile: opened.icc_profile })
    }

    /// Which format the file is.
    pub fn kind(&self) -> Kind {
        self.kind
    }

    /// This parse, as the user-facing [`petunia_core::Scan`].
    ///
    /// This borrows rather than consumes, and costs a refcount bump.
    pub fn to_scan(&self) -> petunia_core::Scan {
        let parts = ImageParts {
            desc: self.desc.clone(),
            levels: vec![Arc::clone(&self.level)],
            channels: Vec::new(),
            icc_profile: self.icc_profile.clone().map(Into::into),
            default_plane: self.desc.middle_plane(),
        };
        petunia_core::Scan::from_parts(vec![parts], self.metadata.clone(), 0)
    }
}

/// The axes of `n` interleaved samples, with a channel axis for more than one.
pub(crate) fn axes_for(n: u32) -> Axes {
    Axes { c: if n > 1 { AxisExtent::full(n) } else { AxisExtent::ABSENT }, ..Axes::default() }
}

/// Copy `rect` of a decoded frame into `out`, row by row.
pub(crate) fn copy_rect(img: &Array, rect: LevelRect, n: usize, out: &mut [u8]) -> Result<()> {
    let bpp = n * img.sample_type().bytes();
    let (stride, row) = (img.width() as usize * bpp, rect.width() as usize * bpp);
    if out.len() != row * rect.height() as usize || rect.x1 > img.width() || rect.y1 > img.height() {
        return Err(Error::InvalidOperation {
            operation: "read",
            reason: format!("a {}x{} region does not fit the buffer or the frame", rect.width(), rect.height()),
        });
    }
    let src = img.as_slice();
    for (r, dst) in out.chunks_exact_mut(row).enumerate() {
        let at = (rect.y0 as usize + r) * stride + rect.x0 as usize * bpp;
        dst.copy_from_slice(&src[at..at + row]);
    }
    Ok(())
}

/// The start of the file through whatever `parse` needs, with what `parse`
/// made of it.
///
/// A mapped file is lent whole, at no cost. Any other source is read in
/// windows growing fourfold from 64 KiB until `parse` succeeds or the file
/// ends, so an open fetches about its headers.
pub(crate) fn header_prefix<'a, T>(source: &'a dyn Source, parse: impl Fn(&[u8]) -> Result<T>) -> Result<(T, Cow<'a, [u8]>)> {
    let len = usize::try_from(source.len()).map_err(|_| Error::InvalidFormat("file too large to address".into()))?;
    let mut n = if source.as_contiguous().is_some() { len } else { len.min(64 << 10) };
    loop {
        let head = source.range(0, n)?;
        match parse(&head) {
            Ok(parsed) => return Ok((parsed, head)),
            Err(e) if n == len => return Err(e),
            Err(_) => n = n.saturating_mul(4).min(len),
        }
    }
}

/// A whole file's bytes, either the mapping itself or a copy fetched once and
/// held in `held` until the level is released.
pub(crate) enum Stream<'a> {
    Mapped(&'a [u8]),
    Held(Arc<Vec<u8>>),
}

impl<'a> Stream<'a> {
    pub(crate) fn of(source: &'a dyn Source, held: &Releasable<Vec<u8>>) -> Result<Self> {
        if let Some(b) = source.as_contiguous() {
            return Ok(Stream::Mapped(b));
        }
        let len = usize::try_from(source.len()).map_err(|_| Error::InvalidFormat("file too large to address".into()))?;
        Ok(Stream::Held(held.get_or_try_init(|| Ok(source.range(0, len)?.into_owned()))?))
    }
}

impl Deref for Stream<'_> {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Stream::Mapped(b) => b,
            Stream::Held(v) => v,
        }
    }
}
