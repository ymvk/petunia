// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Tile / resolution / subband / code-block geometry (Annex B.5).
//!
//! Every dimension in a JPEG 2000 codestream is derived from the
//! reference-grid coordinates in `SIZ` plus the tile origin, the
//! component subsampling, and the decomposition depth. The formulas
//! are a nested cascade of ceil-divisions; collecting them in one
//! place prevents the same off-by-one bug from scattering across
//! `decode.rs`.
//!
//! Three terms recur throughout.
//!
//! - `NL` - `num_decomposition_levels` from `COD`. Resolution level
//!   `r` ranges over `0..=NL` where `r=0` is the coarsest LL and
//!   `r=NL` is the full component.
//! - `D = NL - r` is the "decomposition depth" used by the Annex B.5
//!   subband formula; 0 at the finest resolution, `NL - 1` at the
//!   coarsest non-LL level.

x86_v3_items! {
use crate::codestream::SizSegment;

/// Subband orientation. Matches `ebcot::Subband` but lives here
/// because geometry can be reasoned about without the entropy
/// decoder in scope.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Orientation {
    Ll,
    Hl,
    Lh,
    Hh,
}

impl Orientation {
    /// Subband origin offset `(xob, yob)` per Annex B.5.
    pub fn origin(self) -> (u32, u32) {
        match self {
            Orientation::Ll => (0, 0),
            Orientation::Hl => (1, 0),
            Orientation::Lh => (0, 1),
            Orientation::Hh => (1, 1),
        }
    }
}

/// Tile coords in the *component* grid.
///
/// `tcx0..tcx1 x tcy0..tcy1` is the half-open rectangle of component samples
/// this tile carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ComponentTileBox {
    pub tcx0: u32,
    pub tcy0: u32,
    pub tcx1: u32,
    pub tcy1: u32,
}

impl ComponentTileBox {
    pub fn width(&self) -> u32 {
        self.tcx1 - self.tcx0
    }
    pub fn height(&self) -> u32 {
        self.tcy1 - self.tcy0
    }
}

/// Ceiling division for `u32` (saturation-free for inputs that fit
/// the spec's theoretical range).
fn ceil_div(a: u32, b: u32) -> u32 {
    if b == 0 {
        0
    } else {
        a.div_ceil(b)
    }
}

/// Compute `ComponentTileBox` for a single tile + component.
///
/// `tile_x`, `tile_y` are the tile indices into the tile grid
/// (`0..num_tiles_x x 0..num_tiles_y`). Most histology codestreams
/// use a single tile (`0, 0`).
pub fn tile_component_box(
    siz: &SizSegment,
    component_idx: usize,
    tile_x: u32,
    tile_y: u32,
) -> ComponentTileBox {
    // Reference-grid tile rectangle (Annex B.3).
    // The last tile's far edge may lie past what 32 bits hold.
    let edge = |origin: u32, size: u32, tile: u64, end: u32| {
        (u64::from(origin) + tile * u64::from(size)).min(u64::from(end)) as u32
    };
    let tx0 = edge(siz.xtosiz, siz.xtsiz, u64::from(tile_x), siz.xsiz).max(siz.xosiz);
    let ty0 = edge(siz.ytosiz, siz.ytsiz, u64::from(tile_y), siz.ysiz).max(siz.yosiz);
    let tx1 = edge(siz.xtosiz, siz.xtsiz, u64::from(tile_x) + 1, siz.xsiz);
    let ty1 = edge(siz.ytosiz, siz.ytsiz, u64::from(tile_y) + 1, siz.ysiz);
    let comp = &siz.components[component_idx];
    let xrsiz = comp.xrsiz as u32;
    let yrsiz = comp.yrsiz as u32;
    ComponentTileBox {
        tcx0: ceil_div(tx0, xrsiz),
        tcy0: ceil_div(ty0, yrsiz),
        tcx1: ceil_div(tx1, xrsiz),
        tcy1: ceil_div(ty1, yrsiz),
    }
}

/// Component size at resolution `r`.
///
/// The LL subband at `r=0` has these exact dimensions; the non-LL subbands at
/// `r >= 1` are computed separately in `subband_box`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolutionBox {
    pub trx0: u32,
    pub try0: u32,
    pub trx1: u32,
    pub try1: u32,
}

impl ResolutionBox {
    pub fn width(&self) -> u32 {
        self.trx1 - self.trx0
    }
    pub fn height(&self) -> u32 {
        self.try1 - self.try0
    }
}

/// Box of the component at resolution `r` (Annex B.5, equation 1).
pub fn resolution_box(ctb: ComponentTileBox, nl: u32, r: u32) -> ResolutionBox {
    let scale = 1u32 << (nl - r);
    ResolutionBox {
        trx0: ceil_div(ctb.tcx0, scale),
        try0: ceil_div(ctb.tcy0, scale),
        trx1: ceil_div(ctb.tcx1, scale),
        try1: ceil_div(ctb.tcy1, scale),
    }
}

/// Subband box for orientation `o` at resolution `r`.
///
/// `r = 0` is only valid for `Orientation::Ll` (the LL subband). For
/// `r >= 1` the non-LL subbands are sized by Annex B.5 equation 2.
pub fn subband_box(ctb: ComponentTileBox, nl: u32, r: u32, o: Orientation) -> ResolutionBox {
    if r == 0 {
        // LL_0 coincides with the resolution-0 component box.
        debug_assert_eq!(o, Orientation::Ll);
        return resolution_box(ctb, nl, 0);
    }
    let (xob, yob) = o.origin();
    let d = nl - r; // decomposition depth
    let inner = 1u32 << d; // 2^D
    let outer = 1u32 << (d + 1); // 2^(D+1)
    let shift_x = xob * inner;
    let shift_y = yob * inner;
    ResolutionBox {
        trx0: ceil_div(ctb.tcx0.saturating_sub(shift_x), outer),
        try0: ceil_div(ctb.tcy0.saturating_sub(shift_y), outer),
        trx1: ceil_div(ctb.tcx1.saturating_sub(shift_x), outer),
        try1: ceil_div(ctb.tcy1.saturating_sub(shift_y), outer),
    }
}

/// Number of code-blocks tiling the subband, given nominal code-block size
/// `(cbw, cbh)`.
///
/// Edge blocks may be smaller; their actual size is derived on the fly during
/// scatter-back.
pub fn codeblock_grid(sb: ResolutionBox, cbw: u32, cbh: u32) -> (u32, u32) {
    let w = sb.width();
    let h = sb.height();
    if w == 0 || h == 0 {
        return (0, 0);
    }
    (ceil_div(w, cbw), ceil_div(h, cbh))
}

/// Dimensions of code-block `(bx, by)` within a subband, honouring
/// the subband box origin (the first row/column may be shorter than
/// `cbw x cbh` when the subband origin is not aligned to the code-
/// block grid, which is uncommon but spec-legal).
pub fn codeblock_size(
    sb: ResolutionBox,
    cbw: u32,
    cbh: u32,
    bx: u32,
    by: u32,
) -> (u32, u32) {
    // Code-block grid is aligned to the origin of the subband
    // (tbx0 / cbw floored down). Compute the partition boundaries.
    let x0 = sb.trx0;
    let y0 = sb.try0;
    let x1 = sb.trx1;
    let y1 = sb.try1;
    let partition_x0 = (x0 / cbw) * cbw + bx * cbw;
    let partition_y0 = (y0 / cbh) * cbh + by * cbh;
    let partition_x1 = partition_x0.saturating_add(cbw);
    let partition_y1 = partition_y0.saturating_add(cbh);
    let real_x0 = partition_x0.max(x0);
    let real_y0 = partition_y0.max(y0);
    let real_x1 = partition_x1.min(x1);
    let real_y1 = partition_y1.min(y1);
    (
        real_x1.saturating_sub(real_x0),
        real_y1.saturating_sub(real_y0),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codestream::{SizComponent, SizSegment};

    fn mock_siz(xsiz: u32, ysiz: u32, xtsiz: u32, ytsiz: u32) -> SizSegment {
        SizSegment {
            rsiz: 0,
            xsiz,
            ysiz,
            xosiz: 0,
            yosiz: 0,
            xtsiz,
            ytsiz,
            xtosiz: 0,
            ytosiz: 0,
            components: vec![SizComponent {
                ssiz: 7,
                xrsiz: 1,
                yrsiz: 1,
            }],
        }
    }

    #[test]
    fn tile_box_no_subsampling_single_tile() {
        let siz = mock_siz(16, 16, 16, 16);
        let ctb = tile_component_box(&siz, 0, 0, 0);
        assert_eq!(
            ctb,
            ComponentTileBox {
                tcx0: 0,
                tcy0: 0,
                tcx1: 16,
                tcy1: 16,
            }
        );
    }

    #[test]
    fn tile_box_with_2x_chroma_subsampling() {
        let mut siz = mock_siz(32, 32, 32, 32);
        siz.components[0].xrsiz = 2;
        siz.components[0].yrsiz = 2;
        let ctb = tile_component_box(&siz, 0, 0, 0);
        assert_eq!(ctb.width(), 16);
        assert_eq!(ctb.height(), 16);
    }

    #[test]
    fn resolution_box_halves_per_level() {
        let siz = mock_siz(32, 32, 32, 32);
        let ctb = tile_component_box(&siz, 0, 0, 0);
        // NL = 3 -> r=0 box is 32/8 = 4, r=1 is 8, r=2 is 16, r=3 is 32.
        assert_eq!(resolution_box(ctb, 3, 0).width(), 4);
        assert_eq!(resolution_box(ctb, 3, 1).width(), 8);
        assert_eq!(resolution_box(ctb, 3, 2).width(), 16);
        assert_eq!(resolution_box(ctb, 3, 3).width(), 32);
    }

    #[test]
    fn subband_ll_at_r_zero_matches_resolution_box() {
        let siz = mock_siz(32, 32, 32, 32);
        let ctb = tile_component_box(&siz, 0, 0, 0);
        let r0 = resolution_box(ctb, 3, 0);
        let ll = subband_box(ctb, 3, 0, Orientation::Ll);
        assert_eq!(r0, ll);
    }

    #[test]
    fn subband_hl_lh_hh_sizes_for_single_level() {
        // 16x16 image, 1 level -> LL_0 is 8x8, HL_1/LH_1/HH_1 are 8x8.
        let siz = mock_siz(16, 16, 16, 16);
        let ctb = tile_component_box(&siz, 0, 0, 0);
        assert_eq!(subband_box(ctb, 1, 0, Orientation::Ll).width(), 8);
        assert_eq!(subband_box(ctb, 1, 1, Orientation::Hl).width(), 8);
        assert_eq!(subband_box(ctb, 1, 1, Orientation::Lh).width(), 8);
        assert_eq!(subband_box(ctb, 1, 1, Orientation::Hh).width(), 8);
    }

    #[test]
    fn codeblock_grid_covers_subband() {
        let sb = ResolutionBox {
            trx0: 0,
            try0: 0,
            trx1: 132,
            try1: 100,
        };
        // 64x64 code-blocks -> 3x2 grid (132/64 = 2.06, 100/64 = 1.56).
        assert_eq!(codeblock_grid(sb, 64, 64), (3, 2));
    }

    #[test]
    fn codeblock_size_edges() {
        let sb = ResolutionBox {
            trx0: 0,
            try0: 0,
            trx1: 132,
            try1: 100,
        };
        // Inner block: full size.
        assert_eq!(codeblock_size(sb, 64, 64, 0, 0), (64, 64));
        assert_eq!(codeblock_size(sb, 64, 64, 1, 0), (64, 64));
        // Right edge: 132 - 128 = 4 wide.
        assert_eq!(codeblock_size(sb, 64, 64, 2, 0), (4, 64));
        // Bottom edge: 100 - 64 = 36 high.
        assert_eq!(codeblock_size(sb, 64, 64, 0, 1), (64, 36));
        assert_eq!(codeblock_size(sb, 64, 64, 2, 1), (4, 36));
    }
}
}
