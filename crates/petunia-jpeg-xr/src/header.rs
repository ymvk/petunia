// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Image-layer codestream parsing, covering `CODED_IMAGE()` (8.2),
//! `IMAGE_HEADER()` (8.3), `IMAGE_PLANE_HEADER()` (8.4),
//! `INDEX_TABLE_TILES()` (8.5) and `PROFILE_LEVEL_INFO()` (8.6), plus the
//! derived geometry of 6.2 and 6.4.

x86_v3_items! {
use crate::bits::BitReader;
use crate::error::{DecodeError, Result};

/// `GDI_SIGNATURE` from 8.3.2, which is `"WMPHOTO\0"`.
const GDI_SIGNATURE: u64 = 0x574D50484F544F00;

/// `OUTPUT_CLR_FMT` (Table 22).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputClrFmt {
    YOnly,
    Yuv420,
    Yuv422,
    Yuv444,
    Cmyk,
    CmykDirect,
    NComponent,
    Rgb,
    Rgbe,
}

impl OutputClrFmt {
    fn from_u32(v: u32) -> Result<Self> {
        Ok(match v {
            0 => Self::YOnly,
            1 => Self::Yuv420,
            2 => Self::Yuv422,
            3 => Self::Yuv444,
            4 => Self::Cmyk,
            5 => Self::CmykDirect,
            6 => Self::NComponent,
            7 => Self::Rgb,
            8 => Self::Rgbe,
            _ => return Err(DecodeError::OutOfRange(format!("OUTPUT_CLR_FMT {v}"))),
        })
    }
}

/// `OUTPUT_BITDEPTH` (Table 23).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputBitDepth {
    Bd1White1,
    Bd8,
    Bd16,
    Bd16S,
    Bd16F,
    Bd32S,
    Bd32F,
    Bd5,
    Bd10,
    Bd565,
    Bd1Black1,
}

impl OutputBitDepth {
    fn from_u32(v: u32) -> Result<Self> {
        Ok(match v {
            0 => Self::Bd1White1,
            1 => Self::Bd8,
            2 => Self::Bd16,
            3 => Self::Bd16S,
            4 => Self::Bd16F,
            6 => Self::Bd32S,
            7 => Self::Bd32F,
            8 => Self::Bd5,
            9 => Self::Bd10,
            10 => Self::Bd565,
            15 => Self::Bd1Black1,
            _ => return Err(DecodeError::OutOfRange(format!("OUTPUT_BITDEPTH {v}"))),
        })
    }
}

/// `INTERNAL_CLR_FMT` (Table 28).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InternalClrFmt {
    YOnly,
    Yuv420,
    Yuv422,
    Yuv444,
    Yuvk,
    NComponent,
}

impl InternalClrFmt {
    fn from_u32(v: u32) -> Result<Self> {
        Ok(match v {
            0 => Self::YOnly,
            1 => Self::Yuv420,
            2 => Self::Yuv422,
            3 => Self::Yuv444,
            4 => Self::Yuvk,
            6 => Self::NComponent,
            _ => return Err(DecodeError::OutOfRange(format!("INTERNAL_CLR_FMT {v}"))),
        })
    }
}

/// `BANDS_PRESENT` (Table 29).
///
/// The discriminant is `NumBands` as derived by `DetermineNumBands()` (Table
/// 30).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BandsPresent {
    All,
    NoFlexbits,
    NoHighpass,
    DcOnly,
}

impl BandsPresent {
    fn from_u32(v: u32) -> Result<Self> {
        Ok(match v {
            0 => Self::All,
            1 => Self::NoFlexbits,
            2 => Self::NoHighpass,
            3 => Self::DcOnly,
            _ => return Err(DecodeError::OutOfRange(format!("BANDS_PRESENT {v}"))),
        })
    }

    /// `NumBands` (Table 30).
    pub fn num_bands(self) -> usize {
        match self {
            Self::All => 4,
            Self::NoFlexbits => 3,
            Self::NoHighpass => 2,
            Self::DcOnly => 1,
        }
    }

    pub fn has_lowpass(self) -> bool {
        self != Self::DcOnly
    }

    pub fn has_highpass(self) -> bool {
        matches!(self, Self::All | Self::NoFlexbits)
    }

    pub fn has_flexbits(self) -> bool {
        self == Self::All
    }
}

/// `OVERLAP_MODE` (8.3.10).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverlapMode {
    /// No overlap filtering.
    None,
    /// Second-level overlap filtering only.
    SecondLevel,
    /// Both first- and second-level overlap filtering.
    Both,
}

impl OverlapMode {
    fn from_u32(v: u32) -> Result<Self> {
        Ok(match v {
            0 => Self::None,
            1 => Self::SecondLevel,
            2 => Self::Both,
            _ => return Err(DecodeError::OutOfRange(format!("OVERLAP_MODE {v}"))),
        })
    }
}

/// One quantization-parameter set, expanded to one value per component
/// regardless of the `COMPONENT_MODE` used to code it (8.4.22).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QpSet {
    pub per_component: Vec<u8>,
}

impl QpSet {
    /// `DC_QP()` (Table 32), and the body of one iteration of `LP_QP()` /
    /// `HP_QP()` (Tables 34, 35).
    ///
    /// The three share a shape, differing only in how many sets are coded.
    pub(crate) fn parse(r: &mut BitReader, num_components: usize) -> Result<Self> {
        // 8.4.22.2: COMPONENT_MODE is inferred to be UNIFORM for a single
        // component rather than being coded.
        let mode = if num_components != 1 {
            r.u32(2, "COMPONENT_MODE")?
        } else {
            0
        };
        let per_component = match mode {
            0 => {
                let q = r.u32(8, "QUANT")? as u8;
                vec![q; num_components]
            }
            1 => {
                let luma = r.u32(8, "QUANT_LUMA")? as u8;
                let chroma = r.u32(8, "QUANT_CHROMA")? as u8;
                let mut v = vec![chroma; num_components];
                v[0] = luma;
                v
            }
            2 => {
                let mut v = Vec::with_capacity(num_components);
                for _ in 0..num_components {
                    v.push(r.u32(8, "QUANT_CH")? as u8);
                }
                v
            }
            _ => {
                return Err(DecodeError::OutOfRange(
                    "COMPONENT_MODE 3 (reserved)".into(),
                ));
            }
        };
        Ok(Self { per_component })
    }

    pub(crate) fn parse_many(
        r: &mut BitReader,
        num_components: usize,
        n: usize,
    ) -> Result<Vec<Self>> {
        (0..n).map(|_| Self::parse(r, num_components)).collect()
    }
}

/// `IMAGE_HEADER()` (Table 20) plus the geometry derived from it.
#[derive(Debug, Clone)]
pub struct ImageHeader {
    pub hard_tiling: bool,
    pub tiling: bool,
    pub frequency_mode: bool,
    pub spatial_xfrm_subordinate: u32,
    pub index_table_present: bool,
    pub overlap_mode: OverlapMode,
    pub short_header: bool,
    pub long_word: bool,
    pub windowing: bool,
    pub trim_flexbits: bool,
    pub red_blue_not_swapped: bool,
    pub premultiplied_alpha: bool,
    pub alpha_image_plane: bool,
    pub output_clr_fmt: OutputClrFmt,
    pub output_bitdepth: OutputBitDepth,
    /// Output image dimensions (`WIDTH_MINUS1 + 1`, `HEIGHT_MINUS1 + 1`).
    pub width: u32,
    pub height: u32,
    pub top_margin: u32,
    pub left_margin: u32,
    pub bottom_margin: u32,
    pub right_margin: u32,
    /// `ExtendedWidth[0] / 16` and `ExtendedHeight[0] / 16` (6.4).
    pub mb_width: u32,
    pub mb_height: u32,
    /// `LeftMBIndexOfTile[]` (Table 24), length `num_tile_cols + 1`.
    pub left_mb_index_of_tile: Vec<u32>,
    /// `TopMBIndexOfTile[]` (Table 25), length `num_tile_rows + 1`.
    pub top_mb_index_of_tile: Vec<u32>,
}

impl ImageHeader {
    pub fn num_tile_cols(&self) -> usize {
        self.left_mb_index_of_tile.len() - 1
    }

    pub fn num_tile_rows(&self) -> usize {
        self.top_mb_index_of_tile.len() - 1
    }

    pub fn num_tiles(&self) -> usize {
        self.num_tile_cols() * self.num_tile_rows()
    }

    /// `ExtendedWidth[0]` (6.2).
    pub fn extended_width(&self) -> u32 {
        self.width + self.left_margin + self.right_margin
    }

    /// `ExtendedHeight[0]` (6.2).
    pub fn extended_height(&self) -> u32 {
        self.height + self.top_margin + self.bottom_margin
    }

    fn parse(r: &mut BitReader) -> Result<Self> {
        r.expect(64, GDI_SIGNATURE, "GDI_SIGNATURE")?;

        // RESERVED_B shall be 1 (8.3.3); other values flag a codestream that
        // is not backward compatible with this version, so reject rather than
        // ignore.
        let reserved_b = r.u32(4, "RESERVED_B")?;
        if reserved_b != 1 {
            return Err(DecodeError::BadValue {
                element: "RESERVED_B",
                expected: 1,
                got: reserved_b as u64,
            });
        }
        let hard_tiling = r.flag("HARD_TILING_FLAG")?;
        let _reserved_c = r.u32(3, "RESERVED_C")?; // 8.3.5: decoders ignore
        let tiling = r.flag("TILING_FLAG")?;
        let frequency_mode = r.flag("FREQUENCY_MODE_CODESTREAM_FLAG")?;
        let spatial_xfrm_subordinate = r.u32(3, "SPATIAL_XFRM_SUBORDINATE")?;
        let index_table_present = r.flag("INDEX_TABLE_PRESENT_FLAG")?;
        let overlap_mode = OverlapMode::from_u32(r.u32(2, "OVERLAP_MODE")?)?;
        let short_header = r.flag("SHORT_HEADER_FLAG")?;
        let long_word = r.flag("LONG_WORD_FLAG")?;
        let windowing = r.flag("WINDOWING_FLAG")?;
        let trim_flexbits = r.flag("TRIM_FLEXBITS_FLAG")?;
        let _reserved_d = r.flag("RESERVED_D")?; // 8.3.15: decoders ignore
        let red_blue_not_swapped = r.flag("RED_BLUE_NOT_SWAPPED_FLAG")?;
        let premultiplied_alpha = r.flag("PREMULTIPLIED_ALPHA_FLAG")?;
        let alpha_image_plane = r.flag("ALPHA_IMAGE_PLANE_FLAG")?;
        let output_clr_fmt = OutputClrFmt::from_u32(r.u32(4, "OUTPUT_CLR_FMT")?)?;
        let output_bitdepth = OutputBitDepth::from_u32(r.u32(4, "OUTPUT_BITDEPTH")?)?;

        let dim_bits = if short_header { 16 } else { 32 };
        // A 32-bit `*_MINUS1` field can signal 2^32 samples, which no u32 holds.
        let dim = |minus1: u32, what: &str| {
            minus1
                .checked_add(1)
                .ok_or_else(|| DecodeError::Unsupported(format!("an image {what} of 2^32 samples")))
        };
        let width = dim(r.u32(dim_bits, "WIDTH_MINUS1")?, "width")?;
        let height = dim(r.u32(dim_bits, "HEIGHT_MINUS1")?, "height")?;

        // 8.3.23 / 8.3.24: absent tile counts are inferred as 0.
        let (num_ver_tiles_minus1, num_hor_tiles_minus1) = if tiling {
            (
                r.u32(12, "NUM_VER_TILES_MINUS1")?,
                r.u32(12, "NUM_HOR_TILES_MINUS1")?,
            )
        } else {
            (0, 0)
        };

        let tile_dim_bits = if short_header { 8 } else { 16 };
        let mut tile_width_in_mb = Vec::with_capacity(num_ver_tiles_minus1 as usize);
        for _ in 0..num_ver_tiles_minus1 {
            tile_width_in_mb.push(r.u32(tile_dim_bits, "TILE_WIDTH_IN_MB")?);
        }
        let mut tile_height_in_mb = Vec::with_capacity(num_hor_tiles_minus1 as usize);
        for _ in 0..num_hor_tiles_minus1 {
            tile_height_in_mb.push(r.u32(tile_dim_bits, "TILE_HEIGHT_IN_MB")?);
        }

        // 8.3.27-8.3.30: when WINDOWING_FLAG is false the margins are
        // inferred, with bottom/right rounding the image out to a whole
        // number of macroblocks.
        let (top_margin, left_margin, bottom_margin, right_margin) = if windowing {
            (
                r.u32(6, "TOP_MARGIN")?,
                r.u32(6, "LEFT_MARGIN")?,
                r.u32(6, "BOTTOM_MARGIN")?,
                r.u32(6, "RIGHT_MARGIN")?,
            )
        } else {
            let round_up = |n: u32| {
                if n.is_multiple_of(16) {
                    0
                } else {
                    16 - (n % 16)
                }
            };
            (0, 0, round_up(height), round_up(width))
        };

        // The margins may take a size at the end of 32 bits past it.
        let extended = |size: u32, before: u32, after: u32| {
            size.checked_add(before + after)
                .ok_or_else(|| DecodeError::OutOfRange(format!("extended size {size} + {before} + {after}")))
        };
        let extended_width = extended(width, left_margin, right_margin)?;
        let extended_height = extended(height, top_margin, bottom_margin)?;
        if extended_width % 16 != 0 || extended_height % 16 != 0 {
            return Err(DecodeError::OutOfRange(format!(
                "extended image {extended_width}x{extended_height} is not a whole \
                 number of macroblocks"
            )));
        }
        let mb_width = extended_width / 16;
        let mb_height = extended_height / 16;

        // Tables 24 / 25. The final tile's extent is not transmitted; it is
        // whatever is left over, so the cumulative sequence is closed with
        // MBWidth / MBHeight.
        let cumulative = |sizes: &[u32], total: u32, what: &str| -> Result<Vec<u32>> {
            let mut idx = Vec::with_capacity(sizes.len() + 2);
            idx.push(0);
            let mut acc = 0u32;
            for &s in sizes {
                // A tile of no macroblocks has nothing to decode, and a size
                // that wraps the sum is no size.
                if s == 0 {
                    return Err(DecodeError::OutOfRange(format!("a {what} tile boundary of no macroblocks")));
                }
                acc = acc.saturating_add(s);
                if acc >= total {
                    return Err(DecodeError::OutOfRange(format!(
                        "{what} tile boundaries overrun the image ({acc} >= {total})"
                    )));
                }
                idx.push(acc);
            }
            idx.push(total);
            Ok(idx)
        };
        let left_mb_index_of_tile = cumulative(&tile_width_in_mb, mb_width, "vertical")?;
        let top_mb_index_of_tile = cumulative(&tile_height_in_mb, mb_height, "horizontal")?;

        Ok(Self {
            hard_tiling,
            tiling,
            frequency_mode,
            spatial_xfrm_subordinate,
            index_table_present,
            overlap_mode,
            short_header,
            long_word,
            windowing,
            trim_flexbits,
            red_blue_not_swapped,
            premultiplied_alpha,
            alpha_image_plane,
            output_clr_fmt,
            output_bitdepth,
            width,
            height,
            top_margin,
            left_margin,
            bottom_margin,
            right_margin,
            mb_width,
            mb_height,
            left_mb_index_of_tile,
            top_mb_index_of_tile,
        })
    }
}

/// `IMAGE_PLANE_HEADER()` (Table 27).
#[derive(Debug, Clone)]
pub struct ImagePlaneHeader {
    pub internal_clr_fmt: InternalClrFmt,
    pub scaled: bool,
    pub bands_present: BandsPresent,
    pub chroma_centering_x: u32,
    pub chroma_centering_y: u32,
    pub num_components: usize,
    pub shift_bits: u32,
    pub len_mantissa: u32,
    pub exp_bias: i32,
    /// Image-plane-wide QP sets, present only when the corresponding
    /// `*_IMAGE_PLANE_UNIFORM_FLAG` is set; otherwise the tile headers carry
    /// them.
    pub dc_qp: Option<QpSet>,
    pub lp_qp: Option<Vec<QpSet>>,
    pub hp_qp: Option<Vec<QpSet>>,
}

impl ImagePlaneHeader {
    fn parse(r: &mut BitReader, ih: &ImageHeader) -> Result<Self> {
        let internal_clr_fmt = InternalClrFmt::from_u32(r.u32(3, "INTERNAL_CLR_FMT")?)?;
        let scaled = r.flag("SCALED_FLAG")?;
        let bands_present = BandsPresent::from_u32(r.u32(4, "BANDS_PRESENT")?)?;

        let mut chroma_centering_x = 0;
        let mut chroma_centering_y = 0;
        let mut num_components_minus1 = 0u32;
        let mut num_components_extended_minus16 = 0u32;

        match internal_clr_fmt {
            InternalClrFmt::Yuv444 | InternalClrFmt::Yuv420 | InternalClrFmt::Yuv422 => {
                if matches!(
                    internal_clr_fmt,
                    InternalClrFmt::Yuv420 | InternalClrFmt::Yuv422
                ) {
                    let _reserved_e = r.flag("RESERVED_E_BIT")?;
                    chroma_centering_x = r.u32(3, "CHROMA_CENTERING_X")?;
                } else {
                    let _reserved_f = r.u32(4, "RESERVED_F")?;
                }
                if internal_clr_fmt == InternalClrFmt::Yuv420 {
                    let _reserved_g = r.flag("RESERVED_G_BIT")?;
                    chroma_centering_y = r.u32(3, "CHROMA_CENTERING_Y")?;
                } else {
                    let _reserved_h = r.u32(4, "RESERVED_H")?;
                }
            }
            InternalClrFmt::NComponent => {
                num_components_minus1 = r.u32(4, "NUM_COMPONENTS_MINUS1")?;
                if num_components_minus1 == 0xF {
                    num_components_extended_minus16 =
                        r.u32(12, "NUM_COMPONENTS_EXTENDED_MINUS16")?;
                } else {
                    let _reserved_h = r.u32(4, "RESERVED_H")?;
                }
            }
            InternalClrFmt::YOnly | InternalClrFmt::Yuvk => {}
        }

        // Table 31: DetermineNumComponents().
        let num_components = match internal_clr_fmt {
            InternalClrFmt::NComponent => {
                if num_components_minus1 == 0xF {
                    num_components_extended_minus16 as usize + 16
                } else {
                    num_components_minus1 as usize + 1
                }
            }
            InternalClrFmt::YOnly => 1,
            InternalClrFmt::Yuv420 | InternalClrFmt::Yuv422 | InternalClrFmt::Yuv444 => 3,
            InternalClrFmt::Yuvk => 4,
        };
        // The lowpass band's coded block pattern holds a bit a component.
        if num_components > 32 {
            return Err(DecodeError::Unsupported(format!("{num_components} components")));
        }

        let mut shift_bits = 0;
        if matches!(
            ih.output_bitdepth,
            OutputBitDepth::Bd16 | OutputBitDepth::Bd16S | OutputBitDepth::Bd32S
        ) {
            shift_bits = r.u32(8, "SHIFT_BITS")?;
            if shift_bits > 31 {
                return Err(DecodeError::OutOfRange(format!("SHIFT_BITS {shift_bits}")));
            }
        }
        let mut len_mantissa = 0;
        let mut exp_bias = 0;
        if ih.output_bitdepth == OutputBitDepth::Bd32F {
            len_mantissa = r.u32(8, "LEN_MANTISSA")?;
            exp_bias = r.i(8, "EXP_BIAS")? as i32;
        }

        let dc_qp = if r.flag("DC_IMAGE_PLANE_UNIFORM_FLAG")? {
            Some(QpSet::parse(r, num_components)?)
        } else {
            None
        };

        let mut lp_qp = None;
        let mut hp_qp = None;
        if bands_present != BandsPresent::DcOnly {
            let _reserved_i = r.flag("RESERVED_I_BIT")?;
            if r.flag("LP_IMAGE_PLANE_UNIFORM_FLAG")? {
                // NumLPQPs = 1 in the image plane header.
                lp_qp = Some(QpSet::parse_many(r, num_components, 1)?);
            }
            if bands_present != BandsPresent::NoHighpass {
                let _reserved_j = r.flag("RESERVED_J_BIT")?;
                if r.flag("HP_IMAGE_PLANE_UNIFORM_FLAG")? {
                    // NumHPQPs = 1 in the image plane header.
                    hp_qp = Some(QpSet::parse_many(r, num_components, 1)?);
                }
            }
        }

        r.align_to_byte(); // while (!IS_BYTE_ALIGNED()) BYTE_ALIGNMENT_BIT

        Ok(Self {
            internal_clr_fmt,
            scaled,
            bands_present,
            chroma_centering_x,
            chroma_centering_y,
            num_components,
            shift_bits,
            len_mantissa,
            exp_bias,
            dc_qp,
            lp_qp,
            hp_qp,
        })
    }
}

/// A parsed `CODED_IMAGE()` (Table 18) up to (but not including) the tile
/// payloads.
#[derive(Debug, Clone)]
pub struct CodedImage {
    pub image: ImageHeader,
    pub primary: ImagePlaneHeader,
    pub alpha: Option<ImagePlaneHeader>,
    /// `IndexOffsetTile[]` (8.5.3), when the index table is present.
    ///
    /// Offsets are relative to [`CodedImage::coded_tiles_start`]; `None` marks
    /// a packet the decoder cannot locate, which is absent from the codestream.
    pub index_offset_tile: Vec<Option<u64>>,
    /// `(PROFILE_IDC, LEVEL_IDC)` pairs from `PROFILE_LEVEL_INFO()` (8.6).
    pub profile_level: Vec<(u8, u8)>,
    /// Byte offset of `CODED_TILES()` within the codestream, the origin the
    /// index-table offsets are measured from.
    pub coded_tiles_start: usize,
}

impl CodedImage {
    /// `NumBandsOfPrimary` (Table 30).
    pub fn num_bands_of_primary(&self) -> usize {
        self.primary.bands_present.num_bands()
    }

    /// Parse `CODED_IMAGE()` from the start of a codestream.
    pub fn parse(codestream: &[u8]) -> Result<Self> {
        let mut r = BitReader::new(codestream);

        let image = ImageHeader::parse(&mut r)?;
        let primary = ImagePlaneHeader::parse(&mut r, &image)?;
        let alpha = if image.alpha_image_plane {
            Some(ImagePlaneHeader::parse(&mut r, &image)?)
        } else {
            None
        };

        let num_bands_of_primary = primary.bands_present.num_bands();

        let index_offset_tile = if image.index_table_present {
            // Table 36. In spatial mode there is one entry per tile; in
            // frequency mode there is one per (tile, band) pair.
            let per_tile = if image.frequency_mode {
                num_bands_of_primary
            } else {
                1
            };
            let n = image.num_tiles() * per_tile;
            r.expect(16, 0x0001, "INDEX_TABLE_STARTCODE")?;
            // Each entry is a byte or more, so a table longer than the data
            // left is refused before room is made for it.
            let left = codestream.len().saturating_sub(r.byte_pos());
            if n > left {
                return Err(DecodeError::Truncated { at: "index table", pos: r.byte_pos() });
            }
            let mut v = Vec::with_capacity(n);
            for i in 0..n {
                // `VLW_ESC()` escape mode codes the value 0. It is how an
                // encoder writes a zero offset, not a marker for an absent
                // packet. But an offset of 0 can only locate the packet at the
                // very start of CODED_TILES(), so an escaped entry anywhere
                // else names a packet the decoder cannot find, which 8.7.10.1
                // says to treat as carrying nothing.
                v.push(match r.vlw_esc_escapable()? {
                    Some(off) => Some(off),
                    None if i == 0 => Some(0),
                    None => None,
                });
            }
            v
        } else {
            Vec::new()
        };

        // Table 18: SubsequentBytes counts the bytes between here and
        // CODED_TILES(); when non-zero it opens with PROFILE_LEVEL_INFO().
        let subsequent_bytes = r.vlw_esc()?;
        let mut profile_level = Vec::new();
        if subsequent_bytes > 0 {
            let before = r.byte_pos();
            loop {
                let profile_idc = r.u32(8, "PROFILE_IDC")? as u8;
                let level_idc = r.u32(8, "LEVEL_IDC")? as u8;
                let _reserved_l = r.u32(15, "RESERVED_L")?;
                let last = r.flag("LAST_FLAG")?;
                profile_level.push((profile_idc, level_idc));
                if last {
                    break;
                }
            }
            let i_bytes = r.byte_pos() - before;
            // valueAdditionalBytes is 0 in codestreams conforming to this
            // version, but decoders must honour whatever is signalled.
            let additional = usize::try_from(subsequent_bytes).unwrap_or(usize::MAX).saturating_sub(i_bytes);
            r.seek_byte(r.byte_pos().saturating_add(additional)); // RESERVED_A_BYTE run
        }

        let coded_tiles_start = r.byte_pos();

        Ok(Self {
            image,
            primary,
            alpha,
            index_offset_tile,
            profile_level,
            coded_tiles_start,
        })
    }
}
}
