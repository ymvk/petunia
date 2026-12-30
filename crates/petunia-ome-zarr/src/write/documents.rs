// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The OME-NGFF documents beside the arrays, from what the source says of its
//! image.

use petunia_core::{ImageRole, MetadataDetail, Note, Photometric, SampleType};
use serde_json::{Value, json};

// The multiscales document is built as the same typed model the reader parses
// back, so the two cannot drift into disagreeing about a key name or a nesting.
// Aliased on the way in because `Axis` and `Dataset` mean something else in the
// rest of the crate.
use crate::model::Validate;
use crate::model::axes::Axis as ModelAxis;
use crate::model::image::{Dataset as ModelDataset, Multiscales};
use crate::model::omero::{Channel, Omero, RenderDefs, Window};
use crate::model::transform::{
    CoordinateSystem as ModelCoordinateSystem, Endpoint, EndpointObject,
    Transform as ModelTransform, TransformKind,
};
use super::{NgffWriteVersion, OmeMeta};
use super::array::VolAxes;

/// Default display window `(min, max)` for a sample dtype.
pub(super) fn dtype_display_range(t: SampleType) -> (f64, f64) {
    match t {
        SampleType::U8 => (0.0, 255.0),
        SampleType::U16 => (0.0, 65535.0),
        SampleType::U32 => (0.0, u32::MAX as f64),
        SampleType::I8 => (i8::MIN as f64, i8::MAX as f64),
        SampleType::I16 => (i16::MIN as f64, i16::MAX as f64),
        SampleType::I32 => (i32::MIN as f64, i32::MAX as f64),
        SampleType::F32 | SampleType::F64 => (0.0, 1.0),
    }
}

/// The `omero` display block for one image, or `None` when the source states
/// nothing a block could be built from.
///
/// This is the one place a channel is named on the way out, which is what keeps
/// the readers out of it. `Photometric` already carries "sample 0 is red"
/// losslessly, so encoding it a second time in every reader's channel list
/// would tell a consumer nothing it could not derive, and it would erase the
/// difference between a file that said `<Channel Name="Red">` and one petunia
/// inferred it for. Naming a triple Red / Green / Blue is a document concern,
/// and a document is what this builds.
///
/// See [`derived_channels`] for what an unstated source gets, and for the one
/// case that gets no block at all.
///
/// A source's display window is copied only when the validator finds it
/// usable. One that is not, such as a start above its end or a bound with no
/// JSON number for it, is replaced by the full range of the data type, which is
/// what a source stating no window gets, and a material note in `notes` says
/// so. The pixels are right either way, so a bad display hint is no reason to
/// refuse the conversion, and no reason to write the hint either.
pub(super) fn build_omero(
    meta: &OmeMeta,
    n_channels: u32,
    sample_type: SampleType,
    version: &crate::metadata::NgffVersion,
    notes: &mut Vec<Note>,
) -> Option<Omero> {
    let (lo, hi) = dtype_display_range(sample_type);
    let full_range = Window {
        min: Some(json!(lo)),
        max: Some(json!(hi)),
        start: Some(json!(lo)),
        end: Some(json!(hi)),
        extra: Default::default(),
    };

    let channels = if meta.channels.is_empty() {
        derived_channels(meta.photometric, n_channels, &full_range)?
    } else {
        meta.channels
            .iter()
            .enumerate()
            .map(|(i, c)| Channel {
                label: c.label.clone().map(|l| json!(l)),
                color: Some(json!(c
                    .color
                    .map(|[r, g, b]| format!("{r:02X}{g:02X}{b:02X}"))
                    .unwrap_or_else(|| "FFFFFF".to_string()))),
                active: Some(json!(c.active)),
                window: Some(match c.window {
                    Some(w) => {
                        let stated = Window {
                            min: Some(json!(w.min)),
                            max: Some(json!(w.max)),
                            start: Some(json!(w.start)),
                            end: Some(json!(w.end)),
                            extra: Default::default(),
                        };
                        if stated.report(version).is_sound() {
                            stated
                        } else {
                            notes.push(Note::material(format!(
                                "The source's display window for channel {i} (start {}, end \
                                 {}, min {}, max {}) cannot be used, so the full range of the \
                                 data type is written instead",
                                w.start, w.end, w.min, w.max
                            )));
                            full_range.clone()
                        }
                    }
                    None => full_range.clone(),
                }),
                family: None,
                extra: Default::default(),
            })
            .collect()
    };

    let model = match meta.photometric {
        Some(Photometric::Grayscale) => "greyscale",
        _ => "color",
    };
    Some(Omero {
        channels: Some(channels),
        rdefs: Some(RenderDefs {
            model: Some(model.to_string()),
            default_t: None,
            default_z: None,
            extra: Default::default(),
        }),
        extra: Default::default(),
    })
}

/// The channels a photometric interpretation implies, for a source that states
/// none of its own.
///
/// `None` for [`Photometric::Multichannel`], which is why this function exists
/// separately. A multiplex source whose channels nobody named used to get
/// `channel-0` … `channel-n` in white, which is display metadata the source
/// never had, and it launders. Read such a store back and petunia reports named
/// white channels as fact, and a second conversion carries them on. Viewers do
/// better without it, since an absent `omero` lets them assign their own
/// per-channel colormaps rather than honour white for every channel.
///
/// RGB and RGBA keep a derived block, because the pixel layout says which
/// sample is red. Grayscale keeps one too, since a single white channel over
/// the dtype range is what any viewer does unasked and `greyscale` is derived
/// from the layout rather than guessed. That is the line, and it is drawn here.
fn derived_channels(
    photometric: Option<Photometric>,
    n_channels: u32,
    window: &Window,
) -> Option<Vec<Channel>> {
    const RGBA: [(&str, &str); 4] = [
        ("Red", "FF0000"),
        ("Green", "00FF00"),
        ("Blue", "0000FF"),
        ("Alpha", "FFFFFF"),
    ];
    let named: &[(&str, &str)] = match photometric {
        Some(Photometric::Rgb) | Some(Photometric::Rgba) => &RGBA,
        // One channel, white, over the dtype range.
        Some(Photometric::Grayscale) => &[("Channel 0", "FFFFFF")],
        _ => return None,
    };
    Some(
        (0..n_channels)
            .map(|i| {
                let (label, color) = named
                    .get(i as usize)
                    .copied()
                    .unwrap_or(("Channel 0", "FFFFFF"));
                Channel {
                    label: Some(json!(label)),
                    color: Some(json!(color)),
                    active: Some(json!(true)),
                    window: Some(window.clone()),
                    family: None,
                    extra: Default::default(),
                }
            })
            .collect(),
    )
}

/// Stable lower-case spelling of an [`ImageRole`] for the petunia block.
pub(super) fn role_key(role: ImageRole) -> &'static str {
    match role {
        ImageRole::Pyramid => "pyramid",
        ImageRole::Label => "label",
        ImageRole::Macro => "macro",
        ImageRole::Thumbnail => "thumbnail",
    }
}

/// Build the `petunia` attributes block, petunia's own namespace, which other
/// Zarr readers ignore (the spec requires unknown keys be passed over).
///
/// Both writers share it and need different things from it, and
/// `ngff_carries_mpp` is the switch.
///
/// * For OME-Zarr and OZX (`true`), the physical pixel size already rides the
///   canonical `coordinateTransformations` scale plus the axis `unit`, which is
///   where every NGFF reader looks and the only place a tool that crops or
///   resamples the store would think to update. The block therefore carries
///   only what NGFF *cannot* express, above all `objective_power`, for which
///   NGFF has no instrument or objective field of any kind. At Standard the
///   reader ignores any `mpp_*` that Full also leaves here.
///
/// * For a plain `.zarr` (`false`), a bare Zarr array has no OME group, no
///   `multiscales`, and so no canonical home for a physical scale at all. The
///   block is then the *only* home, and mpp belongs in it. That is the
///   "canonical home wins" rule applied to a format with no canonical home,
///   rather than an exception to it.
///
/// `Minimal` writes nothing but the ICC profile. `Standard` writes a curated
/// set. `objective_power` is on it because gating a field with nowhere else to
/// go behind an opt-in tier means the default conversion silently drops a
/// slide's "20x". `Full` dumps the entire source bag.
pub(super) fn build_petunia_block(
    meta: &OmeMeta,
    ngff_carries_mpp: bool,
) -> serde_json::Map<String, Value> {
    use petunia_core::metadata;

    let mut block = serde_json::Map::new();
    let curated: &[&str] = if ngff_carries_mpp {
        &[metadata::OBJECTIVE_POWER, metadata::VENDOR, metadata::ASSERTED]
    } else {
        &[
            metadata::OBJECTIVE_POWER,
            metadata::VENDOR,
            metadata::ASSERTED,
            metadata::MPP_X,
            metadata::MPP_Y,
            metadata::MPP_Z,
        ]
    };

    match meta.detail {
        MetadataDetail::Minimal => {}
        MetadataDetail::Standard => {
            for (k, v) in &meta.source_properties {
                if curated.contains(&k.as_str()) {
                    block.insert(k.clone(), json!(v));
                }
            }
        }
        MetadataDetail::Full => {
            for (k, v) in &meta.source_properties {
                block.insert(k.clone(), json!(v));
            }
        }
    }

    // The ICC profile is preserved at every detail level, including Minimal:
    // it is not provenance, it is the only thing that makes the store's pixels
    // colour-interpretable, and NGFF has no slot for it either.
    if let Some(icc) = &meta.icc_profile {
        use base64::Engine;
        let b64 = base64::engine::general_purpose::STANDARD.encode(icc);
        block.insert("icc_profile".to_string(), json!(b64));
    }
    block
}

/// Build one OME `multiscales` entry from a list of pre-built pyramid levels.
///
/// Per-level `scale` comes from the ratio of each level's dimensions to level
/// 0's, so source-pyramid copies preserve whatever the source's actual
/// downsample was (often 4x or vendor-specific, not just 2x).
///
/// `paths` are the dataset paths relative to the store root, one per level.
/// They are passed in rather than derived from the level index because an
/// image that is not the output's default lives under a slot sub-path.
///
/// The return is the model rather than JSON, which is what makes the reader and
/// the writer agree by construction. This is the same type `crate::metadata`
/// parses back, and it is what [`write_group_metadata`] validates before
/// serialising.
pub(super) fn build_multiscales_entry(
    axes: &[VolAxes],
    paths: &[String],
    meta: &OmeMeta,
) -> Multiscales {
    let ax = axes[0];

    // Physical pixel size is honoured only at Standard+ and only when known;
    // otherwise the scale is the relative downsample ratio and the space axes
    // carry no unit (claiming "micrometer" without a physical scale is wrong).
    let physical = if meta.detail != MetadataDetail::Minimal {
        meta.physical_size_um
    } else {
        None
    };
    // Z gets a unit only when it has a real spacing to declare. An axis can be
    // physical in-plane and unitless in Z (a stack whose focal step the source
    // never recorded), so the two are decided independently.
    let physical_z = if meta.detail != MetadataDetail::Minimal {
        meta.physical_size_z_um.filter(|v| v.is_finite() && *v > 0.0)
    } else {
        None
    };

    let space_axis = |name: &str, has_unit: bool| -> ModelAxis {
        let a = ModelAxis::new(name, "space");
        if has_unit { a.with_unit("micrometer") } else { a }
    };
    let model_axes: Vec<ModelAxis> = ax
        .names()
        .iter()
        .map(|n| match *n {
            // No unit: petunia has no source of frame interval today, and NGFF
            // treats a unit-less time axis as index-valued, which is honest.
            "t" => ModelAxis::new("t", "time"),
            "c" => ModelAxis::new("c", "channel"),
            "z" => space_axis("z", physical_z.is_some()),
            other => space_axis(other, physical.is_some()),
        })
        .collect();

    let l0_w = ax.w as f64;
    let l0_h = ax.h as f64;
    let mut datasets: Vec<ModelDataset> = Vec::with_capacity(axes.len());
    for (i, lax) in axes.iter().enumerate() {
        let lax = *lax;
        let ratio_y = l0_h / lax.h as f64;
        let ratio_x = l0_w / lax.w as f64;
        let (sy, sx) = match physical {
            Some([py, px]) => (py * ratio_y, px * ratio_x),
            None => (ratio_y, ratio_x),
        };
        // The Z scale does *not* change down the pyramid. Levels downsample
        // in-plane only, so every level has the same focal planes at the same
        // spacing - scaling z by the level ratio would claim the stack got
        // physically thinner as the images got smaller.
        let sz = physical_z.unwrap_or(1.0);

        let scale: Vec<f64> = ax
            .names()
            .iter()
            .map(|n| match *n {
                // Neither t nor c is downsampled, so their scale is 1 at every
                // level - exactly like z, which stays at its physical spacing.
                "t" | "c" => 1.0,
                "z" => sz,
                "y" => sy,
                _ => sx,
            })
            .collect();

        let path = paths.get(i).cloned().unwrap_or_else(|| i.to_string());
        // 0.6 requires every dataset transformation to name what it maps from
        // and into; 0.4 / 0.5 have exactly one implicit target and no syntax
        // for saying so. Same numbers either way - only the framing differs.
        let kind = TransformKind::Scale { scale: Some(scale) };
        let transform = match meta.ngff_version {
            NgffWriteVersion::V05 => ModelTransform {
                kind,
                path: None,
                interpolation: None,
                name: None,
                input: None,
                output: None,
            },
            NgffWriteVersion::V06 => ModelTransform {
                kind,
                path: None,
                interpolation: None,
                name: None,
                input: Some(Endpoint::Object(EndpointObject {
                    name: None,
                    path: Some(path.clone()),
                })),
                output: Some(Endpoint::Object(EndpointObject {
                    name: Some(INTRINSIC_SYSTEM.to_string()),
                    path: None,
                })),
            },
        };
        datasets.push(ModelDataset {
            path,
            coordinate_transformations: vec![transform],
            extra: Default::default(),
        });
    }
    // Strict profile: `name`, `type` and `metadata` are what `strict_image.
    // schema` adds over `image.schema`, and all three are things petunia
    // actually knows. Held back at Minimal, which exists to emit structure and
    // nothing else.
    let strict = meta.detail != MetadataDetail::Minimal;
    let (axes, coordinate_systems) = match meta.ngff_version {
        NgffWriteVersion::V05 => (Some(model_axes), None),
        // 0.6 has no `axes` key: the axes are the intrinsic coordinate
        // system's, and the datasets above point at it by name.
        NgffWriteVersion::V06 => (
            None,
            Some(vec![ModelCoordinateSystem {
                name: INTRINSIC_SYSTEM.to_string(),
                axes: model_axes,
                extra: Default::default(),
            }]),
        ),
    };
    // No `version` here. It is a v0.4-ism: 0.4 repeated the string inside every
    // multiscales item because there was nowhere else to put it, and 0.5 moved
    // it to the one required `ome.version` above. Neither the 0.5 nor the 0.6
    // schema has a slot for it, and petunia was emitting it into both. The
    // model has no field for it, so it cannot come back by accident.
    Multiscales {
        name: strict.then(|| multiscale_name(meta, paths)),
        axes,
        coordinate_systems,
        datasets,
        coordinate_transformations: None,
        method: strict.then(|| meta.downsample.as_ref().map(|d| d.method.clone())).flatten(),
        metadata: strict
            .then(|| meta.downsample.as_ref().map(|d| d.params.clone()))
            .flatten(),
        // Empty, always: petunia authors this document rather than passing one
        // through, so there is nothing unmodelled to carry. This is also what
        // guarantees the v0.4-era `version` key cannot reappear in output.
        extra: Default::default(),
    }
}

/// Name of the coordinate system every dataset maps into, under 0.6.
///
/// "intrinsic" is the spec's own word for it and what its examples use. The
/// string is arbitrary as far as the schema is concerned, needing only to match
/// between the `coordinateSystems` entry and every dataset's `output.name`.
/// Matching the spec's vocabulary means a reader eyeballing the JSON sees the
/// term the prose uses.
const INTRINSIC_SYSTEM: &str = "intrinsic";

/// The multiscales `name`, falling back to the output path when the source
/// supplied none.
///
/// A fallback is legitimate here in a way a fabricated pixel size never is. A
/// name is a label for humans rather than a measurement, and
/// `strict_image.schema` requires one. The fallback is the image's own slot
/// inside the store, so it is derived from the output rather than invented
/// about the input.
fn multiscale_name(meta: &OmeMeta, paths: &[String]) -> String {
    if let Some(name) = &meta.name {
        return name.clone();
    }
    match paths.first().map(String::as_str) {
        // The default image's level 0 is `"0"`, which names nothing useful.
        Some("0") | None => "image".to_string(),
        // Everything else lives under a slot: `label/0` -> `label`.
        Some(p) => p.rsplit_once('/').map_or(p, |(head, _)| head).to_string(),
    }
}
