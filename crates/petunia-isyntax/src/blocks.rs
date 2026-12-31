// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The placement of a codeblock's coefficients.
//!
//! A codeblock on its own says nothing about where it belongs, since it is
//! 128 x 128 coefficients and no coordinates. Everything that places it comes
//! from the header, through two indirections that differ between the versions.
//!
//! # v2: cluster table -> cluster template -> block template
//!
//! Blocks are grouped into clusters, and the file stores one entry per
//! cluster rather than per block. A cluster entry gives its own coordinate, the
//! id of a cluster template, a file offset, and parallel arrays of each
//! block's offset and size within it. The cluster template lists, for every
//! block position, a coordinate *relative to the cluster* and a block
//! template id. The block template gives the block's size, which colour
//! component and scale it belongs to, and whether it carries `LL` or the three
//! multiplexed high-pass bands.
//!
//! So a block's absolute coordinate is `cluster + relative`, and a cluster is a
//! quadtree over three colour components, holding sixteen blocks at one scale,
//! four at the next and one at the next.
//!
//! The tables are sparse. `UFS_IMAGE_NUMBER_OF_BLOCKS` counts the blocks a full
//! slide would have, which is typically an order of magnitude more than are
//! stored; everything absent is background.
//!
//! # v1: a positional table, and offsets hidden in the pixel data
//!
//! v1 has no clusters. One base64 `UFS_IMAGE_BLOCK_HEADER_TABLE` lists every
//! block's five coordinates and its template id, with no offset or size. Those
//! are not missing. They are the first thing in the pixel-data area, a
//! `(301D,2015)` sequence of `u64` offset and size pairs. The sequence is a
//! dense enumeration with empty slots for blocks that were never stored, and
//! its populated count equals the XML table's length.
//!
//! The two are not in the same order, and that is the whole of v1. Equal
//! lengths make pairing them positionally look right, and it is wrong. The XML
//! table is written in cluster order, a coarse block then its children then
//! theirs, repeated per colour component, while the slot sequence is a flat
//! raster, component by component and scale by scale. Zipping them hands every
//! block another block's bytes. Everything still decodes, because each of those
//! ranges is a valid codeblock; the slide just comes out black. See
//! [`SlotLayout`] for the enumeration.
//!
//! # Coordinates are nominal image positions
//!
//! A block coordinate is not an index into its subband; it is where the block's
//! first coefficient *would* sit in the full-resolution grid. At scale `s` the
//! coefficients of a high-pass band sit `2^(s+1)` apart starting at
//! `3 * 2^s - 2`, so the subband index is
//! `(coord - (3 * 2^s - 2)) / 2^(s+1)`. That offset is the wavelet's per-level
//! padding accumulating. See [`crate::wsi`] for the crop it implies.

use std::collections::BTreeMap;

use petunia_core::{Error, Result};

use crate::Version;
use crate::codec::{BLOCK_DIM, Compressor, check_block_bound};
use crate::header::ImageKind;
use crate::xml::{self, Node};

/// DICOM item tag `(FFFE,E000)`, which frames every entry of every table here.
const ITEM: (u16, u16) = (0xFFFE, 0xE000);

/// The five axes, in the order every header in the corpus lists them.
/// The index finds them by name (`AxisMap`) in a header that lists them
/// otherwise.
pub const AXIS_X: usize = 0;
pub const AXIS_Y: usize = 1;
pub const AXIS_COMPONENT: usize = 2;
pub const AXIS_SCALE: usize = 3;
pub const AXIS_WAVELET: usize = 4;

/// The names of the five axes, indexed by `AXIS_*`.
const AXIS_NAMES: [&str; 5] = ["x", "y", "component", "scale", "waveletcoef"];

/// Where each of the five axes sits in the general header's
/// `UFS_IMAGE_DIMENSIONS`, which every range list, block coordinate and axis
/// list in the index is parallel to.
///
/// Read by name, so a header that orders its dimensions differently still
/// places every block. A header that does not name all five keeps the order
/// the corpus uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct AxisMap {
    /// Per `AXIS_*`, its position in the header's list.
    at: [usize; 5],
}

impl AxisMap {
    const CANONICAL: AxisMap = AxisMap { at: [AXIS_X, AXIS_Y, AXIS_COMPONENT, AXIS_SCALE, AXIS_WAVELET] };

    fn read(general: &Node, doc: &[u8]) -> AxisMap {
        let names: Vec<String> = general
            .children("UFS_IMAGE_DIMENSIONS")
            .iter()
            .map(|d| xml::text(d, doc, "UFS_IMAGE_DIMENSION_NAME").unwrap_or_default())
            .collect();
        let mut at = [0usize; 5];
        for (axis, name) in AXIS_NAMES.iter().enumerate() {
            match names.iter().position(|n| n.eq_ignore_ascii_case(name)) {
                Some(p) => at[axis] = p,
                None => return AxisMap::CANONICAL,
            }
        }
        AxisMap { at }
    }

    /// The position of axis `axis` in the header's list.
    fn pos(self, axis: usize) -> usize {
        self.at[axis]
    }

    /// The axis at position `p` of the header's list, if it is one of the
    /// five.
    fn axis_of(self, p: usize) -> Option<usize> {
        self.at.iter().position(|&q| q == p)
    }

    /// Values listed in the header's order, as `AXIS_*`-indexed values.
    fn canonical(self, listed: &[i64]) -> [i64; 5] {
        self.at.map(|p| listed.get(p).copied().unwrap_or(0))
    }
}

/// One `UFSImageBlockHeaderTemplate`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockTemplate {
    pub width: usize,
    pub height: usize,
    pub component: u32,
    pub scale: u32,
    /// `true` for a block of `LL` coefficients, `false` for one carrying the
    /// three multiplexed high-pass bands.
    pub is_ll: bool,
}

impl BlockTemplate {
    /// The number of coefficient types the block multiplexes, 1 or 3.
    pub fn types(&self) -> usize {
        if self.is_ll { 1 } else { 3 }
    }
}

/// One `UFSImageClusterHeaderTemplate`, the shape every cluster of its kind
/// has.
#[derive(Debug, Clone)]
struct ClusterTemplate {
    /// The axes the per-block coordinates are given along, in order.
    axes: Vec<usize>,
    /// Per block position, its coordinate along `axes` and its template id.
    blocks: Vec<(Vec<i64>, usize)>,
}

/// One stored codeblock, placed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Codeblock {
    pub offset: u64,
    pub length: u64,
    /// Nominal full-resolution coordinate of the block's first coefficient.
    pub x: i64,
    pub y: i64,
    pub component: u32,
    pub scale: u32,
    pub is_ll: bool,
    pub template: usize,
}

impl Codeblock {
    /// How many coefficient types the block multiplexes, 1 for `LL` and 3 for
    /// the high-pass bands together.
    ///
    /// Taken from the block rather than its template, because v1 flags `LL` in
    /// the coordinate and its templates all claim 3.
    pub fn types(&self) -> usize {
        if self.is_ll { 1 } else { 3 }
    }
}

/// Every codeblock a slide stores, with the templates that describe them.
///
/// Each block is kept once, in its band, as 24 bytes. Its component, scale and
/// kind are the band's, so [`BlockIndex::blocks`] puts them back together into
/// a [`Codeblock`] when asked. A slide stores six figures of blocks, so this is
/// most of what an index holds.
#[derive(Debug, Clone)]
pub struct BlockIndex {
    pub templates: Vec<BlockTemplate>,
    pub version: Compressor,
    /// What `UFS_IMAGE_NUMBER_OF_BLOCKS` claims, which is the count for a full
    /// slide rather than the count stored.
    pub declared: u64,
    bands: BTreeMap<(u32, u32, bool), Band>,
    count: usize,
    top_scale: u32,
}

/// One band's blocks, placed in that band's own coefficient grid.
///
/// Built once with the index rather than per read, and this is the difference
/// between a region read that costs what it reads and one that costs what the
/// slide holds. The reconstruction asks for a window of one band at a time,
/// which is `3 * (scales + 1) * 3` such asks per region, and answering each by
/// walking the whole band costs the same whether the window is 1024 x 1024 or
/// 16 x 16, because the table runs to six figures of blocks. Sorted by row, the
/// same question is a binary search and a few dozen comparisons.
#[derive(Debug, Clone, Default)]
struct Band {
    /// The band's blocks, sorted by row and then column in subband
    /// coefficients, blocks at one place keeping the order the file lists them.
    placed: Vec<Stored>,
    /// The tallest block in the band, which is how far above the window a
    /// block can start and still reach into it.
    max_h: i64,
}

/// One stored block, whose component, scale and kind are its band's.
#[derive(Debug, Clone, Copy)]
struct Stored {
    offset: u64,
    x: i32,
    y: i32,
    length: u32,
    template: u16,
}

impl Stored {
    /// The block as a [`Codeblock`] of the band `(component, scale, is_ll)`.
    fn codeblock(&self, (component, scale, is_ll): (u32, u32, bool)) -> Codeblock {
        Codeblock {
            offset: self.offset,
            length: u64::from(self.length),
            x: i64::from(self.x),
            y: i64::from(self.y),
            component,
            scale,
            is_ll,
            template: usize::from(self.template),
        }
    }
}

impl BlockIndex {
    pub(crate) fn new(
        blocks: Vec<Codeblock>,
        templates: Vec<BlockTemplate>,
        version: Compressor,
        declared: u64,
    ) -> Result<BlockIndex> {
        let count = blocks.len();
        let top_scale = blocks.iter().map(|b| b.scale).max().unwrap_or(0);
        check_scale(top_scale)?;
        // Before any block is read: a block is decoded into planes of its
        // template's size, however few bytes it is.
        for t in &templates {
            check_block_bound(t.width, t.height)?;
        }
        let mut bands: BTreeMap<(u32, u32, bool), Band> = BTreeMap::new();
        for b in blocks {
            let too_large = |what: &str| {
                Error::InvalidFormat(format!(
                    "iSyntax: a codeblock's {what} is past what the index holds \
                     (x {}, y {}, {} bytes, template {})",
                    b.x, b.y, b.length, b.template
                ))
            };
            let stored = Stored {
                offset: b.offset,
                x: i32::try_from(b.x).map_err(|_| too_large("x"))?,
                y: i32::try_from(b.y).map_err(|_| too_large("y"))?,
                length: u32::try_from(b.length).map_err(|_| too_large("length"))?,
                template: u16::try_from(b.template).map_err(|_| too_large("template"))?,
            };
            let band = bands.entry((b.component, b.scale, b.is_ll)).or_default();
            let h = templates.get(b.template).map(|t| t.height as i64).unwrap_or(0);
            band.max_h = band.max_h.max(h);
            band.placed.push(stored);
        }
        for (&(_, scale, _), band) in bands.iter_mut() {
            band.placed.sort_by_key(|s| (subband_index(i64::from(s.y), scale), subband_index(i64::from(s.x), scale)));
            band.placed.shrink_to_fit();
        }
        Ok(BlockIndex { templates, version, declared, bands, count, top_scale })
    }

    /// The number of stored blocks.
    pub fn block_count(&self) -> usize {
        self.count
    }

    /// Every stored block, band by band, and within a band by row and then
    /// column.
    pub fn blocks(&self) -> impl Iterator<Item = Codeblock> + '_ {
        self.bands
            .iter()
            .flat_map(|(&key, band)| band.placed.iter().map(move |s| s.codeblock(key)))
    }

    /// Every block of one band that can reach into rows `y0 .. y1`, with its
    /// placement, as `(row, column, block)`.
    ///
    /// The run starts at the first block that could overlap and runs past the
    /// end of the window, so the caller still checks each one. This narrows
    /// what has to be looked at rather than replacing that check.
    pub fn band_rows(
        &self,
        component: u32,
        scale: u32,
        is_ll: bool,
        y0: i64,
    ) -> impl Iterator<Item = (i64, i64, Codeblock)> + '_ {
        let key = (component, scale, is_ll);
        let band = self.bands.get(&key);
        let row = move |s: &Stored| subband_index(i64::from(s.y), scale);
        let from = band.map_or(0, |b| b.placed.partition_point(|s| row(s) <= y0 - b.max_h));
        band.into_iter().flat_map(move |b| {
            b.placed[from..]
                .iter()
                .map(move |s| (row(s), subband_index(i64::from(s.x), scale), s.codeblock(key)))
        })
    }

    /// The largest scale any stored block belongs to, which is the top of the
    /// pyramid, where the `LL` band lives.
    pub fn top_scale(&self) -> u32 {
        self.top_scale
    }
}

/// One item of a DICOM implicit-VR sequence, a body of
/// `(group, element, u32 length, value)` fields read when asked for.
///
/// A table holds one item per block, hundreds of thousands of them, and each
/// lists a handful of fields, so finding one by walking them beats building a
/// map per item.
#[derive(Clone, Copy)]
struct Item<'a>(&'a [u8]);

impl<'a> Item<'a> {
    /// The value of field `tag`, the last one where the item lists it twice.
    fn get(self, tag: &(u16, u16)) -> Option<&'a [u8]> {
        let b = self.0;
        let (mut p, mut found) = (0, None);
        while p + 8 <= b.len() {
            let field = (u16_at(b, p), u16_at(b, p + 2));
            let vend = value_end(p, u32_at(b, p + 4), b.len());
            if field == *tag {
                found = Some(&b[p + 8..vend]);
            }
            p = vend;
        }
        found
    }
}

/// Walk a DICOM implicit-VR item sequence of `(FFFE,E000)` items.
fn items(raw: &[u8], start: usize, end: usize) -> impl Iterator<Item = Item<'_>> {
    let mut at = start;
    std::iter::from_fn(move || {
        if at + 8 > end || (u16_at(raw, at), u16_at(raw, at + 2)) != ITEM {
            return None;
        }
        let body_end = value_end(at, u32_at(raw, at + 4), end);
        let item = Item(&raw[at + 8..body_end]);
        at = body_end;
        Some(item)
    })
}

/// Where the value of a field or item ends, whose tag is at `at` and whose
/// length word says `len`, and `end` at most.
///
/// Summed as `u64`: where a `usize` is 32 bits, a length near `u32::MAX`
/// would wrap the sum to a place before the value.
pub(crate) fn value_end(at: usize, len: u32, end: usize) -> usize {
    (at as u64 + 8 + u64::from(len)).min(end as u64) as usize
}

/// Where a table's items end, whose first four bytes are their length.
pub(crate) fn table_end(raw: &[u8]) -> usize {
    (4 + u64::from(u32_at(raw, 0))).min(raw.len() as u64) as usize
}

fn u16_at(b: &[u8], o: usize) -> u16 {
    b.get(o..o + 2).map(|v| u16::from_le_bytes([v[0], v[1]])).unwrap_or(0)
}

fn u32_at(b: &[u8], o: usize) -> u32 {
    b.get(o..o + 4).map(|v| u32::from_le_bytes([v[0], v[1], v[2], v[3]])).unwrap_or(0)
}

fn u64_at(b: &[u8], o: usize) -> u64 {
    b.get(o..o + 8)
        .map(|v| u64::from_le_bytes([v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]]))
        .unwrap_or(0)
}

fn u32s(b: &[u8]) -> impl Iterator<Item = u32> + '_ {
    b.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c))
}

/// `start step end` inclusive, as a count, and the largest count there is
/// for a range that spans more.
fn range_count(r: &[i64]) -> usize {
    if r.len() != 3 || r[1] <= 0 || r[2] < r[0] {
        return 1;
    }
    let steps = r[2].abs_diff(r[0]) / r[1].unsigned_abs();
    usize::try_from(steps).map_or(usize::MAX, |n| n.saturating_add(1))
}

/// Read the block templates.
///
/// A template's five dimension ranges give, in order, the block's extent on x
/// and y and its fixed component, scale and wavelet band;
/// `UFS_IMAGE_DIMENSIONS_IN_BLOCK` says which axes vary within the block, and
/// an `LL` block is exactly the one whose wavelet axis does not.
fn block_templates(wsi: &Node, doc: &[u8], axes: AxisMap) -> Vec<BlockTemplate> {
    wsi.children("UFS_IMAGE_BLOCK_HEADER_TEMPLATES")
        .iter()
        .map(|t| {
            let ranges: Vec<Vec<i64>> = t
                .children("UFS_IMAGE_DIMENSION_RANGES")
                .iter()
                .map(|r| xml::ints(r, doc, "UFS_IMAGE_DIMENSION_RANGE"))
                .collect();
            let get = |axis: usize| ranges.get(axes.pos(axis)).map(|v| v.as_slice()).unwrap_or(&[]);
            // `LL` is the template whose wavelet axis holds a single band; a
            // high-pass template always spans three. That is the one rule that
            // holds on both versions. `UFS_IMAGE_DIMENSIONS_IN_BLOCK` looks
            // like it should say the same thing and does not - every one of
            // v1's 27 templates spans the wavelet axis, including the three
            // that are `LL` - and the band *number* differs too, since v1 puts
            // `LL` first and v2 last. Only the count is stable.
            BlockTemplate {
                width: range_count(get(AXIS_X)),
                height: range_count(get(AXIS_Y)),
                component: get(AXIS_COMPONENT).first().copied().unwrap_or(0) as u32,
                scale: get(AXIS_SCALE).first().copied().unwrap_or(0) as u32,
                is_ll: range_count(get(AXIS_WAVELET)) == 1,
            }
        })
        .collect()
}

fn cluster_templates(wsi: &Node, doc: &[u8]) -> Vec<ClusterTemplate> {
    wsi.children("UFS_IMAGE_CLUSTER_HEADER_TEMPLATES")
        .iter()
        .map(|c| ClusterTemplate {
            axes: xml::ints(c, doc, "UFS_IMAGE_DIMENSIONS_IN_CLUSTER")
                .into_iter()
                .map(|v| v as usize)
                .collect(),
            blocks: c
                .children("UFS_IMAGE_BLOCK_HEADERS")
                .iter()
                .map(|b| {
                    (
                        xml::ints(b, doc, "UFS_IMAGE_BLOCK_COORDINATE"),
                        xml::number(b, doc, "UFS_IMAGE_BLOCK_HEADER_TEMPLATE_ID").unwrap_or(0.0)
                            as usize,
                    )
                })
                .collect(),
        })
        .collect()
}

/// The general header's five dimension ranges, each `start step end`.
fn axis_ranges(general: &Node, doc: &[u8]) -> Vec<Vec<i64>> {
    general
        .children("UFS_IMAGE_DIMENSION_RANGES")
        .iter()
        .map(|r| xml::ints(r, doc, "UFS_IMAGE_DIMENSION_RANGE"))
        .collect()
}

/// The `start` of the general header's x and y ranges, where the image's own
/// coordinate system begins.
fn axis_origins(ranges: &[Vec<i64>], axes: AxisMap) -> (i64, i64) {
    let start = |axis: usize| ranges.get(axes.pos(axis)).and_then(|r| r.first()).copied().unwrap_or(0);
    (start(AXIS_X), start(AXIS_Y))
}

/// The slot v1's `(301D,2015)` sequence keeps for a given block.
///
/// The sequence enumerates every block a full slide *could* hold, in a fixed
/// order that owes nothing to the XML table's.
///
/// ```text
/// for each colour component:
///     for scale 0, 1, .. top:  the scale's whole block grid, row by row
///     the top scale's LL grid, row by row
/// ```
///
/// Two things about the grids are not what a first guess would be.
///
/// They are quadtree grids rather than per-scale block counts. The top scale's
/// grid is what the image needs, and every scale below it is that doubled, so
/// `test_001`'s scale 0 is enumerated 256 columns wide where its subband is
/// only 152 blocks across. The remaining columns are slots that are always
/// empty.
///
/// The `LL` grid comes last, after the top scale's own high-pass grid rather
/// than before it. The two are the same size, so no count can tell them apart,
/// and the block contents can. Read the other way round, the `LL` slots yield a
/// three-coefficient-type message where an `LL` block holds one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotLayout {
    /// Coarsest scale, whose grid seeds every finer one.
    pub top: u32,
    /// The top scale's grid, in blocks.
    pub grid_w: usize,
    pub grid_h: usize,
    pub components: usize,
}

impl SlotLayout {
    /// The layout a slide of this shape implies.
    ///
    /// `padded_w` and `padded_h` are the extents the axis ranges declare, so
    /// with the wavelet padding still on. The enumeration covers the padded
    /// image, since that is what the encoder transformed.
    pub fn new(padded_w: u64, padded_h: u64, top: u32, components: usize) -> SlotLayout {
        // One scale halves the grid, and the wavelet splits each axis in two, so
        // the top scale's subband is the image over 2^(top + 1).
        let subband = |v: u64| {
            let coefficients = 1u64.checked_shl(top.saturating_add(1)).map_or(1, |step| v.div_ceil(step));
            usize::try_from(coefficients.div_ceil(BLOCK_DIM as u64)).unwrap_or(usize::MAX)
        };
        SlotLayout {
            top,
            grid_w: subband(padded_w).max(1),
            grid_h: subband(padded_h).max(1),
            components,
        }
    }

    /// The block grid at `scale`, in blocks.
    ///
    /// A header may state a slide larger than any, whose grids are more than a
    /// count holds. Each count here is then the largest there is, and so is
    /// [`total`](Self::total), which no sequence is as long as.
    pub fn grid(&self, scale: u32) -> (usize, usize) {
        let shift = self.top.saturating_sub(scale);
        let doubled = |n: usize| 1usize.checked_shl(shift).map_or(usize::MAX, |by| n.saturating_mul(by));
        (doubled(self.grid_w), doubled(self.grid_h))
    }

    /// Slots one component occupies, being every scale's grid then the `LL`
    /// grid.
    pub fn per_component(&self) -> usize {
        let grids = (0..=self.top).fold(0usize, |sum, s| sum.saturating_add(self.cells(s)));
        grids.saturating_add(self.grid_w.saturating_mul(self.grid_h))
    }

    fn cells(&self, scale: u32) -> usize {
        let (w, h) = self.grid(scale);
        w.saturating_mul(h)
    }

    /// The number of slots the sequence should hold.
    ///
    /// Checking this against the sequence's real length is what stops a slide
    /// whose shape this model does not describe from being read as if it did.
    pub fn total(&self) -> usize {
        self.components.saturating_mul(self.per_component())
    }

    /// The slot holding a block, from its place in its own band, or `None`
    /// for a block outside the layout or a slot past what a count holds.
    ///
    /// `gx` and `gy` are block indices within the band's grid, not coefficients
    /// and not pixels.
    pub fn slot(&self, component: u32, scale: u32, is_ll: bool, gx: usize, gy: usize) -> Option<usize> {
        if component as usize >= self.components || scale > self.top {
            return None;
        }
        let (w, h) = if is_ll { (self.grid_w, self.grid_h) } else { self.grid(scale) };
        if gx >= w || gy >= h {
            return None;
        }
        let mut at = (component as usize).checked_mul(self.per_component())?;
        // An LL block sits past every scale's grid; a high-pass block past the
        // grids of the scales finer than its own.
        let below = if is_ll { self.top + 1 } else { scale };
        for s in 0..below {
            at = at.checked_add(self.cells(s))?;
        }
        at.checked_add(gy.checked_mul(w)?.checked_add(gx)?)
    }
}

/// Find the WSI's `DPScannedImage` node, naming its type as the slide model
/// in [`crate::header`] reads it.
fn wsi_node<'a>(root: &'a Node, doc: &[u8]) -> Result<&'a Node> {
    root.children("PIM_DP_SCANNED_IMAGES")
        .iter()
        .find(|n| xml::text(n, doc, "PIM_DP_IMAGE_TYPE").and_then(|t| ImageKind::parse(&t)) == Some(ImageKind::Wsi))
        .ok_or_else(|| Error::InvalidFormat("iSyntax: the header names no WSI".into()))
}

/// Build the block index for a slide.
///
/// `bytes` must cover the XML header; for v1 it must also cover the offset
/// sequence that begins the pixel data, which sits directly after it.
/// `file_len` is the whole file's length, which is what block offsets are
/// checked against - `bytes` itself is usually only a prefix.
pub fn index(bytes: &[u8], version: Version, file_len: u64) -> Result<BlockIndex> {
    let len = xml::header_len(bytes)
        .ok_or_else(|| Error::InvalidFormat("iSyntax: no 0x04 terminator ends the header".into()))?;
    let doc = &bytes[..len];
    let root = xml::parse(doc)?;
    index_from_root(&root, len, bytes, version, file_len)
}

/// Build the block index reusing an already-parsed XML header tree.
pub(crate) fn index_from_root(
    root: &Node,
    len: usize,
    bytes: &[u8],
    version: Version,
    file_len: u64,
) -> Result<BlockIndex> {
    let doc = &bytes[..len];
    let wsi = wsi_node(root, doc)?;
    let general = wsi.children("UFS_IMAGE_GENERAL_HEADERS").first();
    let axes = general.map_or(AxisMap::CANONICAL, |g| AxisMap::read(g, doc));
    let templates = block_templates(wsi, doc, axes);
    if templates.is_empty() {
        return Err(Error::InvalidFormat(
            "iSyntax: the WSI declares no block header templates".into(),
        ));
    }
    let general =
        general.ok_or_else(|| Error::InvalidFormat("iSyntax: the WSI has no general header".into()))?;
    let declared = xml::number(general, doc, "UFS_IMAGE_NUMBER_OF_BLOCKS").unwrap_or(0.0) as u64;

    // Block coordinates are absolute on the image's own axes, and those axes do
    // not have to start at zero - `test_001`'s x range begins at 13531. Shift
    // everything to an origin of zero so that the scale arithmetic below is the
    // same on both layouts. It is a no-op on a file whose axes do start at
    // zero, which is every v2 file in the corpus.
    let ranges = axis_ranges(general, doc);
    let origins = axis_origins(&ranges, axes);
    let mut blocks = match version {
        Version::V2 => v2_blocks(wsi, general, doc, &templates, axes, file_len)?,
        Version::V1 => v1_blocks(wsi, doc, &templates, (&ranges, axes), bytes, len as u64 + 1)?,
    };
    let (ox, oy) = origins;
    for b in &mut blocks {
        b.x -= ox;
        b.y -= oy;
    }
    if blocks.is_empty() {
        return Err(Error::InvalidFormat("iSyntax: the block index names no blocks".into()));
    }
    let version = match version {
        Version::V1 => Compressor::V1,
        Version::V2 => Compressor::V2,
    };
    // The interface version picks the compressor. A file stating a method
    // that is not the one its version uses would decode as noise, so its
    // pixels are refused instead.
    let method = wsi
        .children("UFS_IMAGE_BLOCK_HEADER_TEMPLATES")
        .first()
        .and_then(|t| xml::text(t, doc, "UFS_IMAGE_BLOCK_COMPRESSION_METHOD"));
    if let Some(method) = method {
        let stated = method.trim().parse().ok().and_then(Compressor::from_method);
        if stated != Some(version) {
            return Err(Error::UnsupportedFormat(format!(
                "iSyntax: UFS_IMAGE_BLOCK_COMPRESSION_METHOD {} is not the {version:?} compressor its interface version implies",
                method.trim()
            )));
        }
    }
    BlockIndex::new(blocks, templates, version, declared)
}

/// Read a v2 cluster table, whose fields are `(301D,2019)` cluster coordinate,
/// `(301D,201A)` cluster template id, `(301D,201B)` file offset, `(301D,201C)`
/// size, then `(301D,201D)` and `(301D,201E)` for the parallel per-block
/// offsets and sizes.
fn v2_blocks(
    wsi: &Node,
    general: &Node,
    doc: &[u8],
    templates: &[BlockTemplate],
    axes: AxisMap,
    file_len: u64,
) -> Result<Vec<Codeblock>> {
    const COORD: (u16, u16) = (0x301D, 0x2019);
    const TEMPLATE: (u16, u16) = (0x301D, 0x201A);
    const BASE: (u16, u16) = (0x301D, 0x201B);
    const OFFSETS: (u16, u16) = (0x301D, 0x201D);
    const SIZES: (u16, u16) = (0x301D, 0x201E);

    let clusters = cluster_templates(wsi, doc);
    let over: Vec<usize> = xml::ints(general, doc, "UFS_IMAGE_DIMENSIONS_OVER_CLUSTER")
        .into_iter()
        .map(|v| v as usize)
        .collect();
    let raw = xml::raw(wsi, doc, "UFS_IMAGE_CLUSTER_HEADER_TABLE")
        .and_then(xml::base64)
        .ok_or_else(|| {
            Error::InvalidFormat("iSyntax: a v2 slide with no UFS_IMAGE_CLUSTER_HEADER_TABLE".into())
        })?;
    let end = table_end(&raw);

    let mut out = Vec::new();
    for (ci, f) in items(&raw, 4, end).enumerate() {
        let (Some(coord), Some(tid), Some(base), Some(offs), Some(sizes)) = (
            f.get(&COORD),
            f.get(&TEMPLATE),
            f.get(&BASE),
            f.get(&OFFSETS),
            f.get(&SIZES),
        ) else {
            continue;
        };
        let ct = clusters.get(u32_at(tid, 0) as usize).ok_or_else(|| {
            Error::InvalidFormat(format!("iSyntax: cluster {ci} names an unknown template"))
        })?;
        // The cluster's coordinate is given along the axes the general header
        // lists as varying over clusters, so it is read by name and not by
        // position.
        let mut cluster_at = [0i64; 5];
        for (i, &p) in over.iter().enumerate() {
            if let Some(axis) = axes.axis_of(p) {
                cluster_at[axis] = i64::from(u32_at(coord, i * 4));
            }
        }
        let base = u64_at(base, 0);
        for (i, ((rel, tmpl), (off, size))) in
            ct.blocks.iter().zip(u32s(offs).zip(u32s(sizes))).enumerate()
        {
            let t = templates.get(*tmpl).ok_or_else(|| {
                Error::InvalidFormat(format!("iSyntax: cluster {ci} block {i} names template {tmpl}"))
            })?;
            let mut at = cluster_at;
            for (k, &p) in ct.axes.iter().enumerate() {
                if let Some(axis) = axes.axis_of(p) {
                    at[axis] += rel.get(k).copied().unwrap_or(0);
                }
            }
            // Checked sums: a wrapped one would pass for a place in the file.
            let past = || Error::InvalidFormat(format!("iSyntax: cluster {ci} block {i} runs past the file"));
            let offset = base.checked_add(u64::from(off)).ok_or_else(past)?;
            if offset.checked_add(u64::from(size)).is_none_or(|end| end > file_len) {
                return Err(past());
            }
            out.push(Codeblock {
                offset,
                length: u64::from(size),
                x: at[AXIS_X],
                y: at[AXIS_Y],
                component: t.component,
                scale: t.scale,
                is_ll: t.is_ll,
                template: *tmpl,
            });
        }
    }
    Ok(out)
}

/// Refuse a scale that a size cannot be halved by, which is a power of two one
/// past it.
fn check_scale(top: u32) -> Result<()> {
    if top > 30 {
        return Err(Error::InvalidFormat(format!("iSyntax: a codeblock of scale {top}")));
    }
    Ok(())
}

/// Read a v1 block table, where `(301D,200E)` gives five coordinates and
/// `(301D,2012)` a template id, each looked up in the `(301D,2015)` slot
/// sequence that begins the pixel data.
///
/// The lookup is by [`SlotLayout`] and not by position. Both sequences hold one
/// entry per stored block, so pairing them off in order type-checks, runs, and
/// gives every block the wrong bytes. See the module docs.
fn v1_blocks(
    wsi: &Node,
    doc: &[u8],
    templates: &[BlockTemplate],
    (ranges, axes): (&[Vec<i64>], AxisMap),
    bytes: &[u8],
    data_start: u64,
) -> Result<Vec<Codeblock>> {
    const COORDS: (u16, u16) = (0x301D, 0x200E);
    const TEMPLATE: (u16, u16) = (0x301D, 0x2012);

    let raw = xml::raw(wsi, doc, "UFS_IMAGE_BLOCK_HEADER_TABLE")
        .and_then(xml::base64)
        .ok_or_else(|| {
            Error::InvalidFormat("iSyntax: a v1 slide with no UFS_IMAGE_BLOCK_HEADER_TABLE".into())
        })?;
    let end = table_end(&raw);
    // A coordinate lists one value per dimension, in the header's order.
    let entries: Vec<([i64; 5], usize)> = items(&raw, 4, end)
        .filter_map(|f| {
            let c = f.get(&COORDS)?;
            let listed: [i64; 5] = std::array::from_fn(|i| i64::from(u32_at(c, i * 4)));
            Some((axes.canonical(&listed), u32_at(f.get(&TEMPLATE)?, 0) as usize))
        })
        .collect();

    let slots = v1_slots(bytes, data_start)?;
    let stored = slots.iter().filter(|s| s.0 != 0).count();
    if stored != entries.len() {
        return Err(Error::InvalidFormat(format!(
            "iSyntax: the v1 block table has {} entries but {stored} slots are populated",
            entries.len(),
        )));
    }

    let extent = |axis: usize| ranges.get(axes.pos(axis)).map(|r| range_count(r) as u64).unwrap_or(1);
    let top = entries.iter().map(|(c, _)| c[AXIS_SCALE] as u32).max().unwrap_or(0);
    // The layout shifts by the scale, so it is checked before that and not only
    // once the blocks are placed.
    check_scale(top)?;
    let components = ranges.get(axes.pos(AXIS_COMPONENT)).map(|r| range_count(r)).unwrap_or(1);
    let layout = SlotLayout::new(extent(AXIS_X), extent(AXIS_Y), top, components);
    if layout.total() != slots.len() {
        return Err(Error::UnsupportedFormat(format!(
            "iSyntax: this v1 slide enumerates {} block slots where a {} x {} image over {} \
             scales and {components} components needs {}. Its offsets cannot be matched to its \
             block table, and pairing the two off in order would place every block wrongly",
            slots.len(),
            extent(AXIS_X),
            extent(AXIS_Y),
            top + 1,
            layout.total(),
        )));
    }

    let (ox, oy) = axis_origins(ranges, axes);
    let mut used = vec![false; slots.len()];
    let mut out = Vec::with_capacity(entries.len());
    for (coords, tmpl) in entries {
        let t = templates.get(tmpl).ok_or_else(|| {
            Error::InvalidFormat(format!("iSyntax: a v1 block names template {tmpl}"))
        })?;
        // `LL` is the low-pass half of an interleaved transform, so its
        // coefficients sit half a step off the high-pass grid, at
        // `origin + 2^scale`. v1 states that in the coordinate itself; v2
        // derives x and y from the cluster and so states the same coordinate
        // for both bands. Fold the shift out here so that one convention - the
        // high-pass grid - reaches everything downstream.
        let is_ll = t.is_ll;
        let scale = coords[AXIS_SCALE] as u32;
        let component = coords[AXIS_COMPONENT] as u32;
        let ll_shift = if is_ll { 1i64 << scale } else { 0 };
        let (x, y) = (coords[AXIS_X] - ll_shift, coords[AXIS_Y] - ll_shift);
        // The slot is addressed by the block's position in its own band's grid.
        // The origin shift belongs here too: the grid starts at the image's own
        // first coefficient, and `test_001`'s axes start at 13531.
        let gx = subband_index(x - ox, scale).div_euclid(BLOCK_DIM as i64);
        let gy = subband_index(y - oy, scale).div_euclid(BLOCK_DIM as i64);
        let slot = usize::try_from(gx)
            .ok()
            .zip(usize::try_from(gy).ok())
            .and_then(|(gx, gy)| layout.slot(component, scale, is_ll, gx, gy))
            .ok_or_else(|| {
                Error::InvalidFormat(format!(
                    "iSyntax: a v1 block at ({x}, {y}) of component {component} scale {scale} \
                     falls outside the slide's own block grid"
                ))
            })?;
        let (offset, length) = slots[slot];
        if offset == 0 || std::mem::replace(&mut used[slot], true) {
            return Err(Error::InvalidFormat(format!(
                "iSyntax: two v1 blocks claim slot {slot}, or the block table names one the \
                 offset sequence left empty"
            )));
        }
        out.push(Codeblock {
            offset,
            length,
            x,
            y,
            // v1's table carries the real coordinates, so the component and
            // scale come from the block rather than from its template.
            component,
            scale,
            is_ll,
            template: tmpl,
        });
    }
    Ok(out)
}

/// The `(301D,2015)` sequence at the head of a v1 file's pixel data, holding a
/// `u64` offset and `u64` size per slot, for every slot including the empty
/// ones.
///
/// An empty slot has a zero offset and is a block that was never stored. They
/// are kept because they are what makes the sequence positional.
fn v1_slots(bytes: &[u8], data_start: u64) -> Result<Vec<(u64, u64)>> {
    const SEQ: (u16, u16) = (0x301D, 0x2015);
    const OFFSET: (u16, u16) = (0x301D, 0x2010);
    const SIZE: (u16, u16) = (0x301D, 0x2011);

    let at = usize::try_from(data_start)
        .map_err(|_| Error::InvalidFormat("iSyntax: header longer than this machine".into()))?;
    if (u16_at(bytes, at), u16_at(bytes, at + 2)) != SEQ {
        return Err(Error::UnsupportedFormat(
            "iSyntax: a v1 slide whose pixel data does not begin with a (301D,2015) offset \
             sequence. Its block table carries no offsets, so there is nowhere else for them"
                .into(),
        ));
    }
    let end = value_end(at, u32_at(bytes, at + 4), bytes.len());
    Ok(items(bytes, at + 8, end)
        .map(|f| {
            let offset = f.get(&OFFSET).map(|v| u64_at(v, 0)).unwrap_or(0);
            let size = f.get(&SIZE).map(|v| u64_at(v, 0)).unwrap_or(0);
            (offset, size)
        })
        .collect())
}

/// The offset of a scale's coefficients in the full-resolution grid.
///
/// At scale `s` they are `2^(s+1)` apart, starting at `3 * 2^s - 2`. The
/// constant is the wavelet's 3-pixel-per-level margin accumulating, and it is
/// what turns a block coordinate into an index into its own subband.
pub fn subband_origin(scale: u32) -> i64 {
    3 * (1i64 << scale) - 2
}

/// Spacing between neighbouring coefficients of one subband, in full-resolution
/// pixels.
pub fn subband_step(scale: u32) -> i64 {
    1i64 << (scale + 1)
}

/// Index of a coefficient within its subband, from its nominal coordinate.
///
/// The step is `2^(scale+1)`, so the floor division is an arithmetic shift,
/// which a sort taking this as its key evaluates at every comparison.
pub fn subband_index(coord: i64, scale: u32) -> i64 {
    (coord - subband_origin(scale)) >> (scale + 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A level the header states and no codeblock is of has no pixels, and a
    /// scale past what a size can be halved by is no scale.
    #[test]
    fn levels_and_scales_the_index_cannot_have_are_errors() {
        use crate::wsi::{BandOrder, BlockCache, Blocks, Geometry, read_region_into};

        struct Nothing;
        impl Blocks for Nothing {
            fn bytes(&self, _: u64, _: u64) -> Result<Vec<u8>> {
                panic!("nothing to read")
            }
        }
        let block = |scale| Codeblock { offset: 0, length: 1, x: 0, y: 0, component: 0, scale, is_ll: false, template: 0 };
        let template = || BlockTemplate { width: 128, height: 128, component: 0, scale: 0, is_ll: false };
        let index = |scale| BlockIndex::new(vec![block(scale)], vec![template()], Compressor::V1, 0);
        assert!(index(30).is_ok());
        for scale in [31, 32, u32::MAX] {
            assert!(matches!(index(scale), Err(Error::InvalidFormat(_))), "scale {scale}");
        }
        let index = index(2).unwrap();
        let geom = Geometry { padded_width: 4096, padded_height: 4096, scales: 9 };
        for level in 3..9 {
            let mut out = [0u8; 48];
            let layout = petunia_core::ChannelStorage::Interleaved;
            let got = read_region_into(
                &Nothing, &index, geom, BandOrder::default(), 255, &BlockCache::default(), level, 0, 0, 4, 4, (0, 3), layout, &mut out,
            );
            assert!(matches!(got, Err(Error::InvalidFormat(_))), "level {level}: {got:?}");
        }
    }

    /// A v1 table states each block's scale as a `u32`, and one no slide has is
    /// refused before the slide's grids are laid out by it.
    #[test]
    fn a_v1_block_past_the_largest_scale_is_refused() {
        use base64::Engine as _;

        let field = |tag: (u16, u16), value: &[u8]| {
            let mut out = [tag.0.to_le_bytes(), tag.1.to_le_bytes()].concat();
            out.extend((value.len() as u32).to_le_bytes());
            out.extend(value);
            out
        };
        let slot = field(ITEM, &[field((0x301D, 0x2010), &9u64.to_le_bytes()), field((0x301D, 0x2011), &1u64.to_le_bytes())].concat());
        let bytes = field((0x301D, 0x2015), &slot);
        let ranges = [vec![0, 1, 255], vec![0, 1, 255], vec![0, 1, 2], vec![0, 1, 6], vec![0, 1, 3]];
        for scale in [31u32, 62, 63, 64, u32::MAX] {
            let coords: Vec<u8> = [0, 0, 0, scale, 0].iter().flat_map(|v: &u32| v.to_le_bytes()).collect();
            let entry = field(ITEM, &[field((0x301D, 0x200E), &coords), field((0x301D, 0x2012), &[0; 4])].concat());
            let table = [&(entry.len() as u32).to_le_bytes()[..], &entry].concat();
            let doc = format!(
                r#"<DataObject ObjectType="DPScannedImage"><Attribute Name="UFS_IMAGE_BLOCK_HEADER_TABLE" PMSVR="IString">{}</Attribute></DataObject>"#,
                base64::engine::general_purpose::STANDARD.encode(table)
            );
            let wsi = xml::parse(doc.as_bytes()).unwrap();
            let got = v1_blocks(&wsi, doc.as_bytes(), &[], (&ranges, AxisMap::CANONICAL), &bytes, 0);
            let why = got.expect_err("no such scale").to_string();
            assert!(why.contains(&format!("scale {scale}")), "{why}");
        }
    }

    #[test]
    fn a_subband_index_is_the_floor_division_by_its_step() {
        for scale in 0..10 {
            for coord in -3000..3000 {
                let want = (coord - subband_origin(scale)).div_euclid(subband_step(scale));
                assert_eq!(subband_index(coord, scale), want, "coord {coord} scale {scale}");
            }
        }
    }

    #[test]
    fn a_range_counts_inclusively() {
        assert_eq!(range_count(&[0, 2, 254]), 128);
        assert_eq!(range_count(&[0, 128, 16256]), 128);
        assert_eq!(range_count(&[6, 1, 6]), 1);
        assert_eq!(range_count(&[0, 0, 0]), 1, "a degenerate axis is one value");
    }

    /// The coordinate a block states is a nominal full-resolution position, and
    /// turning it into a subband index has to land on whole numbers for every
    /// coordinate the corpus uses.
    #[test]
    fn block_coordinates_land_on_subband_indices() {
        // test_002's cluster template 0: scale 0 blocks 256 px apart from an
        // origin of 1, scale 1 blocks 512 apart from 4, scale 2 from 10.
        for (scale, first, stride) in [(0u32, 1i64, 256i64), (1, 4, 512), (2, 10, 1024)] {
            assert_eq!(subband_origin(scale), first, "scale {scale} origin");
            for n in 0..4 {
                let coord = first + n * stride;
                let idx = subband_index(coord, scale);
                assert_eq!(idx, n * 128, "scale {scale} block {n} starts at coefficient {idx}");
                assert_eq!(
                    coord,
                    subband_origin(scale) + idx * subband_step(scale),
                    "the mapping must invert"
                );
            }
        }
    }

    /// Scale 6's origin is 190, which is also where `test_002`'s first
    /// valid-data envelope vertex sits, so the file states the padding twice.
    #[test]
    fn the_top_scale_origin_matches_the_envelope() {
        assert_eq!(subband_origin(6), 190);
        assert_eq!(subband_step(6), 128);
        assert_eq!(subband_index(32958, 6), 256, "the third cluster across");
    }

    #[test]
    fn a_template_is_ll_exactly_when_the_wavelet_axis_is_fixed() {
        let ll = BlockTemplate {
            width: 128,
            height: 128,
            component: 0,
            scale: 6,
            is_ll: true,
        };
        assert_eq!(ll.types(), 1);
        let hp = BlockTemplate { is_ll: false, ..ll.clone() };
        assert_eq!(hp.types(), 3, "HL, LH and HH are multiplexed into one block");
    }

    /// The slide model reads an image type whatever its case or padding, so
    /// the index must find the same WSI or it would refuse a slide the header
    /// accepts.
    #[test]
    fn the_wsi_is_found_whatever_the_case_of_its_type() {
        let doc = br#"<DataObject ObjectType="DPUfsImport">
<Attribute Name="PIM_DP_SCANNED_IMAGES" PMSVR="IDataObjectArray">
<Array>
<DataObject ObjectType="DPScannedImage">
<Attribute Name="PIM_DP_IMAGE_TYPE" PMSVR="IString">LABELIMAGE</Attribute>
</DataObject>
<DataObject ObjectType="DPScannedImage">
<Attribute Name="PIM_DP_IMAGE_TYPE" PMSVR="IString"> wsi </Attribute>
</DataObject>
</Array>
</Attribute>
</DataObject>"#;
        let root = xml::parse(doc).unwrap();
        let wsi = wsi_node(&root, doc).unwrap();
        assert_eq!(xml::text(wsi, doc, "PIM_DP_IMAGE_TYPE").as_deref(), Some("wsi"));
    }

    #[test]
    fn axes_are_found_by_name() {
        let doc = br#"<DataObject ObjectType="UFSImageGeneralHeader">
<Attribute Name="UFS_IMAGE_DIMENSIONS" PMSVR="IDataObjectArray"><Array>
<DataObject ObjectType="UFSImageDimension"><Attribute Name="UFS_IMAGE_DIMENSION_NAME" PMSVR="IString">Scale</Attribute></DataObject>
<DataObject ObjectType="UFSImageDimension"><Attribute Name="UFS_IMAGE_DIMENSION_NAME" PMSVR="IString">y</Attribute></DataObject>
<DataObject ObjectType="UFSImageDimension"><Attribute Name="UFS_IMAGE_DIMENSION_NAME" PMSVR="IString">waveletcoef</Attribute></DataObject>
<DataObject ObjectType="UFSImageDimension"><Attribute Name="UFS_IMAGE_DIMENSION_NAME" PMSVR="IString">x</Attribute></DataObject>
<DataObject ObjectType="UFSImageDimension"><Attribute Name="UFS_IMAGE_DIMENSION_NAME" PMSVR="IString">component</Attribute></DataObject>
</Array></Attribute>
</DataObject>"#;
        let general = xml::parse(doc).unwrap();
        let axes = AxisMap::read(&general, doc);
        assert_eq!(axes.at, [3, 1, 4, 0, 2]);
        assert_eq!(axes.axis_of(0), Some(AXIS_SCALE));
        assert_eq!(axes.axis_of(5), None);
        assert_eq!(axes.canonical(&[30, 20, 50, 10, 40]), [10, 20, 40, 30, 50]);
        // A header that does not name all five keeps the corpus order.
        let unnamed = xml::parse(br#"<DataObject ObjectType="UFSImageGeneralHeader"></DataObject>"#).unwrap();
        assert_eq!(AxisMap::read(&unnamed, b""), AxisMap::CANONICAL);
    }

    /// A tiny v2 slide whose general header lists its dimensions in `order`
    /// (`order[p]` being the axis at position `p`), with every range list and
    /// axis list written to match.
    fn v2_slide(order: [usize; 5]) -> Vec<u8> {
        v2_slide_of(order, 4096, "0 2 254", ["0 1 1023", "0 1 767", "0 1 2", "0 1 1", "0 1 3"])
    }

    /// [`v2_slide`] with its cluster at file offset `base`, its high-pass
    /// template's x range `template_x` and its general ranges `general`.
    fn v2_slide_of(order: [usize; 5], base: u64, template_x: &str, general: [&str; 5]) -> Vec<u8> {
        use base64::Engine as _;
        let pos = |axis: usize| order.iter().position(|&a| a == axis).unwrap();
        let listed = |ranges: [&str; 5]| -> String {
            order
                .iter()
                .map(|&a| {
                    format!(
                        r#"<DataObject ObjectType="UFSImageDimensionRange"><Attribute Name="UFS_IMAGE_DIMENSION_RANGE" PMSVR="IUInt32Array">{}</Attribute></DataObject>"#,
                        ranges[a]
                    )
                })
                .collect()
        };
        let indices = |axes: &[usize]| axes.iter().map(|&a| pos(a).to_string()).collect::<Vec<_>>().join(" ");
        let names: String = order
            .iter()
            .map(|&a| {
                format!(
                    r#"<DataObject ObjectType="UFSImageDimension"><Attribute Name="UFS_IMAGE_DIMENSION_NAME" PMSVR="IString">{}</Attribute></DataObject>"#,
                    AXIS_NAMES[a]
                )
            })
            .collect();
        // One cluster at (1, 1) on scale 0, holding a high-pass block and the
        // block 256 to its right, both of template 0, then an `LL` block of
        // template 1.
        let field = |out: &mut Vec<u8>, e: u16, value: &[u8]| {
            out.extend_from_slice(&0x301Du16.to_le_bytes());
            out.extend_from_slice(&e.to_le_bytes());
            out.extend_from_slice(&(value.len() as u32).to_le_bytes());
            out.extend_from_slice(value);
        };
        let words = |v: &[u32]| v.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
        let mut body = Vec::new();
        field(&mut body, 0x2019, &words(&[1, 1, 0]));
        field(&mut body, 0x201A, &words(&[0]));
        field(&mut body, 0x201B, &base.to_le_bytes());
        field(&mut body, 0x201D, &words(&[0, 100, 150]));
        field(&mut body, 0x201E, &words(&[100, 50, 25]));
        let mut table = Vec::new();
        table.extend_from_slice(&((8 + body.len()) as u32).to_le_bytes());
        table.extend_from_slice(&0xFFFEu16.to_le_bytes());
        table.extend_from_slice(&0xE000u16.to_le_bytes());
        table.extend_from_slice(&(body.len() as u32).to_le_bytes());
        table.extend_from_slice(&body);
        let table = base64::engine::general_purpose::STANDARD.encode(table);
        let template = |ranges: [&str; 5]| {
            format!(
                r#"<DataObject ObjectType="UFSImageBlockHeaderTemplate"><Attribute Name="UFS_IMAGE_DIMENSION_RANGES" PMSVR="IDataObjectArray"><Array>{}</Array></Attribute></DataObject>"#,
                listed(ranges)
            )
        };
        let block = |rel: [i64; 4], t: usize| {
            format!(
                r#"<DataObject ObjectType="UFSImageBlockHeader"><Attribute Name="UFS_IMAGE_BLOCK_COORDINATE" PMSVR="IUInt32Array">{} {} {} {}</Attribute><Attribute Name="UFS_IMAGE_BLOCK_HEADER_TEMPLATE_ID" PMSVR="IUInt32">{t}</Attribute></DataObject>"#,
                rel[0], rel[1], rel[2], rel[3]
            )
        };
        let s = format!(
            r#"<DataObject ObjectType="DPUfsImport">
<Attribute Name="PIM_DP_UFS_INTERFACE_VERSION" PMSVR="IString">100.4</Attribute>
<Attribute Name="PIM_DP_SCANNED_IMAGES" PMSVR="IDataObjectArray"><Array>
<DataObject ObjectType="DPScannedImage">
<Attribute Name="PIM_DP_IMAGE_TYPE" PMSVR="IString">WSI</Attribute>
<Attribute Name="UFS_IMAGE_BLOCK_HEADER_TEMPLATES" PMSVR="IDataObjectArray"><Array>{t0}{t1}</Array></Attribute>
<Attribute Name="UFS_IMAGE_GENERAL_HEADERS" PMSVR="IDataObjectArray"><Array>
<DataObject ObjectType="UFSImageGeneralHeader">
<Attribute Name="UFS_IMAGE_NUMBER_OF_BLOCKS" PMSVR="IUInt32">3</Attribute>
<Attribute Name="UFS_IMAGE_DIMENSIONS_OVER_CLUSTER" PMSVR="IUInt16Array">{over}</Attribute>
<Attribute Name="UFS_IMAGE_DIMENSIONS" PMSVR="IDataObjectArray"><Array>{names}</Array></Attribute>
<Attribute Name="UFS_IMAGE_DIMENSION_RANGES" PMSVR="IDataObjectArray"><Array>{general}</Array></Attribute>
</DataObject></Array></Attribute>
<Attribute Name="UFS_IMAGE_CLUSTER_HEADER_TEMPLATES" PMSVR="IDataObjectArray"><Array>
<DataObject ObjectType="UFSImageClusterHeaderTemplate">
<Attribute Name="UFS_IMAGE_DIMENSIONS_IN_CLUSTER" PMSVR="IUInt16Array">{inside}</Attribute>
<Attribute Name="UFS_IMAGE_BLOCK_HEADERS" PMSVR="IDataObjectArray"><Array>{b0}{b1}{b2}</Array></Attribute>
</DataObject></Array></Attribute>
<Attribute Name="UFS_IMAGE_CLUSTER_HEADER_TABLE" PMSVR="IString">{table}</Attribute>
</DataObject>
</Array></Attribute></DataObject>"#,
            t0 = template([template_x, "0 2 254", "1 1 1", "0 1 0", "1 1 3"]),
            t1 = template(["0 2 254", "0 2 254", "0 1 0", "1 1 1", "0 1 0"]),
            over = indices(&[AXIS_X, AXIS_Y, AXIS_SCALE]),
            general = listed(general),
            inside = indices(&[AXIS_X, AXIS_Y, AXIS_SCALE, AXIS_COMPONENT]),
            b0 = block([0, 0, 0, 0], 0),
            b1 = block([256, 0, 0, 0], 0),
            b2 = block([0, 0, 1, 0], 1),
        );
        let mut b = s.into_bytes();
        b.push(xml::HEADER_TERMINATOR);
        b
    }

    /// The same slide with its dimensions listed in another order places every
    /// block where the corpus order does.
    #[test]
    fn a_reordered_dimension_list_places_blocks_the_same() {
        let canonical = index(&v2_slide([0, 1, 2, 3, 4]), Version::V2, 1 << 20).unwrap();
        let blocks: Vec<_> = canonical.blocks().map(|b| (b.x, b.y, b.component, b.scale, b.is_ll)).collect();
        // Band by band, as `blocks` lists them: component 0's LL, then component
        // 1's high-pass blocks by column.
        assert_eq!(blocks, [(1, 1, 0, 1, true), (1, 1, 1, 0, false), (257, 1, 1, 0, false)]);
        for order in [[3, 1, 4, 0, 2], [1, 0, 2, 3, 4], [4, 3, 2, 1, 0]] {
            let other = index(&v2_slide(order), Version::V2, 1 << 20).unwrap();
            assert_eq!(other.blocks().collect::<Vec<_>>(), canonical.blocks().collect::<Vec<_>>(), "order {order:?}");
            assert_eq!(other.templates, canonical.templates, "order {order:?}");
        }
    }

    const GENERAL: [&str; 5] = ["0 1 1023", "0 1 767", "0 1 2", "0 1 1", "0 1 3"];

    /// A template sizes the planes of every block of its kind, and an empty
    /// block is six bytes, so one past the format's block size is refused with
    /// the index and no block of it is decoded.
    #[test]
    fn a_template_past_the_formats_block_size_is_refused() {
        for (x, said) in [("0 2 256", "129 x 128"), ("0 2 131070", "65536 x 128"), ("0 1 9223372036854775807", "x 128")] {
            let slide = v2_slide_of([0, 1, 2, 3, 4], 4096, x, GENERAL);
            let why = index(&slide, Version::V2, 1 << 20).expect_err("too large a block").to_string();
            assert!(why.contains(said) && why.contains("128 x 128"), "{x}: {why}");
        }
        let small = v2_slide_of([0, 1, 2, 3, 4], 4096, "0 2 126", GENERAL);
        assert_eq!(index(&small, Version::V2, 1 << 20).unwrap().templates[0].width, 64);
    }

    /// A cluster's offset is a `u64` of the file's and its blocks' offsets are
    /// added to it. A sum past what a `u64` holds is past the file too.
    #[test]
    fn a_block_whose_offset_wraps_is_past_the_file() {
        // The blocks lie 0, 100 and 150 bytes into the cluster, 100, 50 and 25 long.
        for base in [u64::MAX, u64::MAX - 99, u64::MAX - 120, u64::MAX - 174, (1 << 20) - 174] {
            let slide = v2_slide_of([0, 1, 2, 3, 4], base, "0 2 254", GENERAL);
            let why = index(&slide, Version::V2, 1 << 20).expect_err("past the file").to_string();
            assert!(why.contains("runs past the file"), "{base}: {why}");
        }
        let fits = v2_slide_of([0, 1, 2, 3, 4], (1 << 20) - 175, "0 2 254", GENERAL);
        assert!(index(&fits, Version::V2, 1 << 20).is_ok());
    }

    #[test]
    fn a_range_wider_than_any_axis_is_counted_without_wrapping() {
        assert_eq!(range_count(&[i64::MIN, 1, i64::MAX]), usize::MAX);
        assert_eq!(range_count(&[-2, 1, i64::MAX]), usize::try_from(i64::MAX as u64 + 3).unwrap_or(usize::MAX));
        assert_eq!(range_count(&[i64::MIN, i64::MAX, i64::MAX]), 3);
        assert_eq!(range_count(&[5, 1, 4]), 1);
    }

    /// The slots of a slide larger than any are more than a count holds. They
    /// then come to the largest count there is, which no sequence is as long
    /// as, where a wrapped count could match a short one.
    #[test]
    fn a_slot_layout_past_what_a_count_holds_matches_no_sequence() {
        for (w, h, top, components) in [
            (u64::MAX, u64::MAX, 0, 3),
            (1 << 40, 1 << 40, 30, 3),
            (1 << 20, 1 << 20, 30, usize::MAX),
            (u64::MAX, 1, 30, 1),
        ] {
            let layout = SlotLayout::new(w, h, top, components);
            assert_eq!(layout.total(), usize::MAX, "{w} x {h}, {top}, {components}");
            assert_eq!(layout.per_component().min(layout.total()), layout.per_component());
            assert_eq!(layout.slot(0, 0, false, 0, 0), Some(0));
            // The last slot of all is past what a count holds, or at it.
            let last = layout.slot(components as u32 - 1, top, true, layout.grid_w - 1, layout.grid_h - 1);
            assert!(last.is_none() || last == Some(usize::MAX), "{last:?}");
        }
        // Of a real slide, they are counted as before: test_001's.
        let real = SlotLayout::new(38912, 74752, 7, 3);
        assert_eq!((real.grid_w, real.grid_h), (2, 3));
        assert_eq!(real.per_component(), 6 * (4f64.powi(8) as usize - 1) / 3 + 6);
        assert_eq!(real.slot(2, 7, true, 1, 2), Some(real.total() - 1));
    }

    /// A v1 slide whose axes state such a size is refused by its slot count.
    #[test]
    fn a_v1_slide_larger_than_any_is_refused_by_its_slot_count() {
        use base64::Engine as _;

        let field = |tag: (u16, u16), value: &[u8]| {
            let mut out = [tag.0.to_le_bytes(), tag.1.to_le_bytes()].concat();
            out.extend((value.len() as u32).to_le_bytes());
            out.extend(value);
            out
        };
        let slot = field(ITEM, &[field((0x301D, 0x2010), &9u64.to_le_bytes()), field((0x301D, 0x2011), &1u64.to_le_bytes())].concat());
        let bytes = field((0x301D, 0x2015), &slot);
        let coords: Vec<u8> = [0u32, 0, 0, 30, 0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let entry = field(ITEM, &[field((0x301D, 0x200E), &coords), field((0x301D, 0x2012), &[0; 4])].concat());
        let table = [&(entry.len() as u32).to_le_bytes()[..], &entry].concat();
        let doc = format!(
            r#"<DataObject ObjectType="DPScannedImage"><Attribute Name="UFS_IMAGE_BLOCK_HEADER_TABLE" PMSVR="IString">{}</Attribute></DataObject>"#,
            base64::engine::general_purpose::STANDARD.encode(table)
        );
        let wsi = xml::parse(doc.as_bytes()).unwrap();
        for wide in [vec![i64::MIN, 1, i64::MAX], vec![0, 1, i64::MAX], vec![0, 1, 1 << 50]] {
            let ranges = [wide.clone(), wide.clone(), vec![0, 1, i64::MAX], vec![0, 1, 30], vec![0, 1, 3]];
            let got = v1_blocks(&wsi, doc.as_bytes(), &[], (&ranges, AxisMap::CANONICAL), &bytes, 0);
            let why = got.expect_err("no such slide").to_string();
            assert!(why.contains("block slots"), "{why}");
        }
    }

    #[test]
    fn item_walking_stops_at_a_foreign_tag() {
        // One well-formed item, then something that is not an item at all.
        let mut raw = Vec::new();
        raw.extend_from_slice(&0xFFFEu16.to_le_bytes());
        raw.extend_from_slice(&0xE000u16.to_le_bytes());
        raw.extend_from_slice(&12u32.to_le_bytes());
        raw.extend_from_slice(&0x301Du16.to_le_bytes());
        raw.extend_from_slice(&0x2010u16.to_le_bytes());
        raw.extend_from_slice(&4u32.to_le_bytes());
        raw.extend_from_slice(&7u32.to_le_bytes());
        raw.extend_from_slice(&[0xAA; 8]);
        let got: Vec<_> = items(&raw, 0, raw.len()).collect();
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].get(&(0x301D, 0x2010)).map(|v| u32_at(v, 0)), Some(7));
    }
}
