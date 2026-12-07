// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Viewer theming, covering a petunia-flavoured dark palette, an optional
//! custom UI font, and the brand mark. It is all egui-side, with no GPU state.

use std::path::Path;

use egui::{Color32, FontFamily, FontId, RichText, Stroke, TextStyle};

/// Petunia accent, a magenta-violet after the flower.
///
/// Used for selection, active widgets, hyperlinks, and the painted mark's
/// petals.
pub const ACCENT: Color32 = Color32::from_rgb(0xC2, 0x55, 0xC6);
const FLOWER: Color32 = Color32::from_rgb(0xD8, 0x6E, 0xD8);
const CENTER: Color32 = Color32::from_rgb(0xF5, 0xD0, 0x66);
const PANEL: Color32 = Color32::from_rgb(0x1b, 0x1a, 0x20);
const DEEP: Color32 = Color32::from_rgb(0x12, 0x11, 0x16);
const TEXT: Color32 = Color32::from_rgb(0xE4, 0xE2, 0xEC);

/// Install fonts + style on the egui context.
///
/// Call once at startup.
pub fn install(ctx: &egui::Context, font_path: Option<&Path>) {
    install_fonts(ctx, font_path);
    install_style(ctx);
}

/// The UI font (IBM Plex Sans Regular), embedded at compile time.
///
/// Ships in every build, with no feature flag and no selection. It is
/// cross-platform by construction, because egui rasterizes these bytes itself
/// and never calls an OS font API, so Linux, macOS and Windows render
/// identically.
const UI_FONT: &[u8] = include_bytes!("assets/ui_font.ttf");

/// The heavier UI face (IBM Plex Sans SemiBold), for headings and emphasis.
///
/// A real second face rather than a synthesised one, because egui cannot
/// embolden. `RichText::strong()` only brightens the colour, so without this
/// every "heading" would be the body face in a lighter grey, leaving the
/// interface a tonal hierarchy and no typographic one, and a tonal hierarchy
/// vanishes on a dark background.
const UI_FONT_STRONG: &[u8] = include_bytes!("assets/ui_font_strong.ttf");

/// Family name for [`UI_FONT_STRONG`]. egui addresses non-standard faces by
/// name, so this is the handle both the heading text style and [`strong`] use.
const STRONG_FAMILY: &str = "petunia-strong";

/// The heavier UI family, for a [`RichText`] that should carry weight.
pub fn strong_family() -> FontFamily {
    FontFamily::Name(STRONG_FAMILY.into())
}

/// Text in the heavier face.
///
/// Prefer this to `RichText::strong()`, which only changes colour.
pub fn strong(text: impl Into<String>) -> RichText {
    RichText::new(text).family(strong_family())
}

/// The monospace font (JetBrains Mono), used only where a fixed advance
/// carries meaning, meaning numbers that must line up between frames and
/// anything the status bar prints in columns.
///
/// It stays a separate font because Roboto is proportional, and pointing the
/// `Monospace` family at it would make digits jitter as values change, which is
/// the one thing that style exists to prevent.
const MONO_FONT: &[u8] = include_bytes!("assets/mono_font.ttf");

fn install_fonts(ctx: &egui::Context, font_path: Option<&Path>) {
    let mut fonts = egui::FontDefinitions::default();
    // Default: the embedded UI font. An optional runtime `--font <path>`
    // overrides it without recompiling. The override is deliberately scoped to
    // the proportional family: someone swapping the UI font is choosing how the
    // interface reads, not asking for the numeric columns to stop aligning.
    let override_bytes = font_path.and_then(|path| match std::fs::read(path) {
        Ok(b) => Some(b),
        Err(e) => {
            crate::report::material(&format!(
                "Could not read the font {}: {e}; using the built-in one",
                path.display()
            ));
            None
        }
    });
    // An overridden font supplies *both* UI faces. One file cannot be two
    // weights, so the alternative would be the user's font for body text and
    // Plex SemiBold for headings - two unrelated typefaces in one interface,
    // which looks like a bug rather than a choice.
    let ui_bytes = override_bytes
        .clone()
        .unwrap_or_else(|| UI_FONT.to_vec());
    let strong_bytes = override_bytes.unwrap_or_else(|| UI_FONT_STRONG.to_vec());

    for (name, bytes, family) in [
        ("petunia-ui", ui_bytes, FontFamily::Proportional),
        ("petunia-mono", MONO_FONT.to_vec(), FontFamily::Monospace),
        ("petunia-strong", strong_bytes, strong_family()),
    ] {
        fonts
            .font_data
            .insert(name.to_owned(), std::sync::Arc::new(egui::FontData::from_owned(bytes)));
        fonts
            .families
            .entry(family)
            .or_default()
            .insert(0, name.to_owned());
    }
    ctx.set_fonts(fonts);
}

fn install_style(ctx: &egui::Context) {
    let mut style = (*ctx.global_style()).clone();
    style.text_styles = [
        // Headings carry the weight, so every `ui.heading(..)` in the viewer
        // gets the hierarchy without each call site asking for it.
        (TextStyle::Heading, FontId::new(17.0, strong_family())),
        (TextStyle::Body, FontId::new(13.0, FontFamily::Proportional)),
        (TextStyle::Button, FontId::new(13.0, FontFamily::Proportional)),
        (TextStyle::Small, FontId::new(11.0, FontFamily::Proportional)),
        (TextStyle::Monospace, FontId::new(12.0, FontFamily::Monospace)),
    ]
    .into();

    let mut v = egui::Visuals::dark();
    v.panel_fill = PANEL;
    v.window_fill = PANEL;
    v.extreme_bg_color = DEEP;
    v.override_text_color = Some(TEXT);
    v.hyperlink_color = ACCENT;
    v.selection.bg_fill = ACCENT.gamma_multiply(0.45);
    v.selection.stroke = Stroke::new(1.0_f32, ACCENT);
    v.widgets.hovered.bg_fill = ACCENT.gamma_multiply(0.30);
    v.widgets.hovered.weak_bg_fill = ACCENT.gamma_multiply(0.30);
    v.widgets.active.bg_fill = ACCENT.gamma_multiply(0.55);
    v.widgets.active.weak_bg_fill = ACCENT.gamma_multiply(0.55);
    style.visuals = v;
    style.spacing.slider_width = 170.0;
    ctx.set_global_style(style);
}

/// Draw the brand mark and wordmark into the current row, using the loaded
/// logo image when present and otherwise a small painted flower and "petunia".
pub fn draw_brand(ui: &mut egui::Ui, logo: &Option<egui::TextureHandle>) {
    if let Some(tex) = logo {
        ui.add(
            egui::Image::from_texture(egui::load::SizedTexture::from_handle(tex)).max_height(18.0),
        );
    } else {
        paint_flower(ui);
        ui.label(strong("petunia").color(TEXT));
    }
}

fn paint_flower(ui: &mut egui::Ui) {
    let size = 18.0;
    let (rect, _) = ui.allocate_exact_size(egui::vec2(size, size), egui::Sense::hover());
    let painter = ui.painter();
    let c = rect.center();
    let petal_r = size * 0.22;
    let orbit = size * 0.28;
    for i in 0..5 {
        let a = i as f32 / 5.0 * std::f32::consts::TAU - std::f32::consts::FRAC_PI_2;
        let p = c + egui::vec2(a.cos(), a.sin()) * orbit;
        painter.circle_filled(p, petal_r, FLOWER);
    }
    painter.circle_filled(c, size * 0.16, CENTER);
}

/// Decode a PNG logo into an egui texture.
///
/// Handles 8-bit RGB/RGBA/gray; anything else returns `None` (the painted mark
/// is used instead).
pub fn load_logo(ctx: &egui::Context, path: &Path) -> Option<egui::TextureHandle> {
    let file = match std::fs::File::open(path) {
        Ok(f) => f,
        Err(e) => {
            crate::report::material(&format!(
                "Could not open the logo {}: {e}; using the built-in mark",
                path.display()
            ));
            return None;
        }
    };
    let decoder = png::Decoder::new(file);
    let mut reader = decoder.read_info().ok()?;
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf).ok()?;
    if info.bit_depth != png::BitDepth::Eight {
        crate::report::material("Using the built-in mark: the logo must be an 8-bit PNG");
        return None;
    }
    let (w, h) = (info.width as usize, info.height as usize);
    let src = &buf[..info.buffer_size()];
    let rgba: Vec<u8> = match info.color_type {
        png::ColorType::Rgba => src.to_vec(),
        png::ColorType::Rgb => {
            src.as_chunks::<3>().0.iter().flat_map(|p| [p[0], p[1], p[2], 255]).collect()
        }
        png::ColorType::Grayscale => src.iter().flat_map(|&g| [g, g, g, 255]).collect(),
        png::ColorType::GrayscaleAlpha => {
            src.as_chunks::<2>().0.iter().flat_map(|p| [p[0], p[0], p[0], p[1]]).collect()
        }
        _ => {
            crate::report::material(
                "Using the built-in mark: the logo's PNG colour type is not supported",
            );
            return None;
        }
    };
    let image = egui::ColorImage::from_rgba_unmultiplied([w, h], &rgba);
    Some(ctx.load_texture("petunia-logo", image, egui::TextureOptions::LINEAR))
}
