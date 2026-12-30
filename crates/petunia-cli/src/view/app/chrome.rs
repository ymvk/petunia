// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The menu bar, the tabs and the panel of controls around the slide.

use super::*;

/// The output of one egui pass over a frame.
pub(super) struct ChromeOutput {
    pub(super) clipped: Vec<egui::epaint::ClippedPrimitive>,
    pub(super) textures_set: Vec<(egui::TextureId, egui::epaint::ImageDelta)>,
    pub(super) textures_free: Vec<egui::TextureId>,
    pub(super) pixels_per_point: f32,
    pub(super) settings_changed: bool,
    pub(super) switch_to: Option<usize>,
    pub(super) open_requested: bool,
    /// A URL typed into the menu bar's field and submitted.
    ///
    /// The native file dialog can only pick local files, so without this the
    /// viewer's own remote support would be reachable from the command line and
    /// nowhere else.
    pub(super) open_url: Option<String>,
    /// New tile-cache byte budget requested via the side-panel slider.
    pub(super) set_budget: Option<usize>,
    /// egui requested an immediate follow-up frame (layout/animation).
    pub(super) wants_repaint: bool,
}

impl Running {
    pub(super) fn run_chrome(&mut self) -> ChromeOutput {
        let raw_input = self.egui_state.take_egui_input(&self.window);
        let ctx = self.egui_ctx.clone();

        let mut settings_changed = false;
        let mut switch_to = None;
        let mut open_requested = false;
        let mut open_url = None;
        // Taken out of `self` for the closure, which also borrows `slides`.
        let mut url_input = std::mem::take(&mut self.url_input);
        let mut show_open = self.show_open;
        let mut show_controls = self.show_controls;
        let mut focus_url = self.focus_url;
        let mut set_budget = None;
        let mut viewport_logical: Option<egui::Rect> = None;

        let active = self.active;
        let cache_stats = self
            .cache
            .as_ref()
            .map(|c| (c.tile_count(), c.used_bytes(), c.pending_count()));
        let budget_mib_now = (self.cache_budget / (1024 * 1024)).max(1);
        let logo = self.logo.clone();
        let loading = self.loading.clone();
        let failed = self.failed.clone();
        let slides = &mut self.slides;

        let mut full = ctx.run_ui(raw_input, |ui| {
            // Ctrl/Cmd+B, the shortcut every editor uses for its sidebar.
            // Consumed so it cannot also reach a focused text field.
            if ui.input_mut(|i| {
                i.consume_key(egui::Modifiers::COMMAND, egui::Key::B)
            }) {
                show_controls = !show_controls;
            }

            egui::Panel::top("menu").show_inside(ui, |ui| {
                ui.horizontal(|ui| {
                    // Leftmost, above the panel it controls, and always
                    // present - so the way back is where the way out was.
                    let (label, hint) = if show_controls {
                        (PANEL_HIDE_LABEL, "Hide the controls panel  (Ctrl/Cmd+B)")
                    } else {
                        (PANEL_SHOW_LABEL, "Show the controls panel  (Ctrl/Cmd+B)")
                    };
                    if ui.button(label).on_hover_text(hint).clicked() {
                        show_controls = !show_controls;
                    }
                    super::super::theme::draw_brand(ui, &logo);
                    ui.separator();
                    // One button, one job. The bar used to carry the whole
                    // opening apparatus - a button, a URL field, and a second
                    // button - which put a text box in the chrome permanently
                    // for something done once per slide, and left two "open"
                    // affordances competing for the same intent.
                    if ui.button("Open").clicked() {
                        show_open = true;
                        focus_url = true;
                    }
                    ui.separator();
                    for (i, s) in slides.iter().enumerate() {
                        let label = s.slide.label();
                        if ui.selectable_label(i == active, label).clicked() {
                            switch_to = Some(i);
                        }
                    }
                    // A tab that does not exist yet, so the slide you asked
                    // for is visibly *somewhere* while its metadata loads.
                    for pending in &loading {
                        ui.add_enabled(
                            false,
                            egui::Button::new(format!("{pending} ...")).frame(false),
                        );
                        ui.add(egui::Spinner::new().size(12.0));
                    }
                });
            });

            egui::Panel::bottom("status").show_inside(ui, |ui| {
                ui.horizontal(|ui| {
                    let small = |ui: &mut egui::Ui, s: String| {
                        ui.label(egui::RichText::new(s).small());
                    };
                    if let Some(state) = slides.get(active) {
                        let slide = &state.slide;
                        let (w, h) = slide.base_dimensions();
                        small(ui, slide.label());
                        ui.separator();
                        small(ui, format!("{w} × {h}"));
                        ui.separator();
                        small(ui, format!("{:.0}%", state.camera.scale * 100.0));
                        ui.separator();
                        small(
                            ui,
                            format!("{} · {} ch", slide.sample_type().name(), slide.channel_count()),
                        );
                        let axes = slide.axes();
                        if axes.z.size > 1 {
                            ui.separator();
                            small(ui, format!("Z {}/{}", state.z, axes.z.size - 1));
                        }
                        if axes.t.size > 1 {
                            ui.separator();
                            small(ui, format!("T {}/{}", state.t, axes.t.size - 1));
                        }
                        if let Some(mpp) = slide.mpp() {
                            ui.separator();
                            small(ui, format!("{mpp:.3} µm/px"));
                        }
                        if let Some(obj) = slide.objective_power() {
                            ui.separator();
                            small(ui, format!("{obj:.0}×"));
                        }
                    } else {
                        small(ui, "no slide".to_owned());
                    }
                });
            });

            egui::Panel::left("controls")
                .resizable(true)
                .default_size(232.0)
                .min_size(168.0)
                .show_animated_inside(ui, show_controls, |ui| {
                    // Sliders follow the panel rather than the theme's fixed
                    // 170 px. Without this the panel cannot actually be made
                    // narrow: every slider keeps its width and the value box
                    // is pushed off the edge, so dragging the splitter in just
                    // clips the controls instead of tightening them.
                    ui.spacing_mut().slider_width = (ui.available_width() - 52.0).clamp(56.0, 240.0);
                    if let Some(state) = slides.get_mut(active) {
                        if draw_controls(ui, state) {
                            settings_changed = true;
                        }
                    } else {
                        ui.heading("No slide open");
                        ui.add_space(6.0);
                        if ui
                            .add_sized([ui.available_width(), 28.0], egui::Button::new("Open slide"))
                            .clicked()
                        {
                            show_open = true;
                            focus_url = true;
                        }
                        ui.add_space(4.0);
                        ui.label(
                            egui::RichText::new("A file on this machine, or a URL.")
                                .small()
                                .weak(),
                        );
                    }
                    ui.separator();
                    ui.label(super::super::theme::strong("Tile cache"));
                    if let Some((n, bytes, pending)) = cache_stats {
                        ui.label(
                            egui::RichText::new(format!(
                                "{n} tiles · {:.0} MiB · {pending} pending",
                                bytes as f64 / (1024.0 * 1024.0)
                            ))
                            .small()
                            .weak(),
                        );
                    }
                    // Slider first at full width, then the number under it.
                    // A slider with its value box beside it needs the width of
                    // both before either is usable, which set the floor on how
                    // narrow this panel could be - and the panel's width is
                    // slide real estate.
                    let mut budget_mib = budget_mib_now;
                    let dragged = ui
                        .add(
                            egui::Slider::new(&mut budget_mib, 32..=8192)
                                .logarithmic(true)
                                .show_value(false),
                        )
                        .changed();
                    let typed = ui
                        .add(
                            egui::DragValue::new(&mut budget_mib)
                                .range(32..=8192)
                                .suffix(" MiB"),
                        )
                        .changed();
                    if dragged || typed {
                        set_budget = Some((budget_mib * 1024 * 1024).max(MIN_CACHE_BYTES));
                    }
                });

            egui::CentralPanel::default()
                .frame(egui::Frame::NONE)
                .show_inside(ui, |ui| {
                    let rect = ui.max_rect();
                    viewport_logical = Some(rect);
                    // Drive pan/zoom through egui's interaction so it
                    // works correctly behind the (transparent) panel.
                    let resp =
                        ui.interact(rect, ui.id().with("viewport"), egui::Sense::click_and_drag());
                    if let Some(state) = slides.get_mut(active) {
                        let ppp = ui.ctx().pixels_per_point() as f64;
                        let vp = (
                            ((rect.width() as f64) * ppp).max(1.0) as u32,
                            ((rect.height() as f64) * ppp).max(1.0) as u32,
                        );
                        // Pan: drag delta (points) -> physical pixels.
                        if resp.dragged() {
                            let d = resp.drag_delta();
                            state
                                .camera
                                .pan_by_screen(d.x as f64 * ppp, d.y as f64 * ppp);
                        }
                        // Zoom: cursor-anchored wheel/trackpad scroll.
                        let scroll_y = ui.input(|i| i.smooth_scroll_delta.y) as f64;
                        if scroll_y != 0.0
                            && let Some(hp) = resp.hover_pos()
                        {
                            let anchor = (
                                (hp.x - rect.left()) as f64 * ppp,
                                (hp.y - rect.top()) as f64 * ppp,
                            );
                            let factor = (scroll_y * 0.0025).exp2();
                            state.camera.zoom_around(factor, anchor, vp);
                        }
                    }
                    // The slide canvas is drawn by the GPU behind this
                    // transparent panel, so until the first tiles decode the
                    // user sees only the clear colour. Show a spinner while
                    // decodes are in flight and nothing has landed yet, so a
                    // slow first decode - notably a VMS/MIRAX overview, a
                    // single multi-hundred-megapixel JPEG that must fully
                    // decode before any tile can be sliced from it - reads as
                    // "working", not "frozen".
                    // Before that there is an earlier blank: a slide whose
                    // *metadata* is still being fetched has no tiles to be
                    // pending, so the decode spinner below cannot cover it.
                    // Over a link to a public archive this is the several
                    // seconds that used to pass with nothing on screen at all.
                    // An open that failed says so here, in the window. The
                    // reader's message is shown as written rather than
                    // summarised: it is the only thing that distinguishes "not
                    // a slide" from "wrong address" from "no network".
                    if slides.is_empty() && loading.is_empty() && !failed.is_empty() {
                        let c = rect.center();
                        let width = (rect.width() * 0.8).min(640.0);
                        ui.put(
                            egui::Rect::from_center_size(
                                c - egui::vec2(0.0, 18.0),
                                egui::vec2(width, 20.0),
                            ),
                            egui::Label::new(
                                super::super::theme::strong("Could not open")
                                    .size(15.0)
                                    .color(ui.visuals().error_fg_color),
                            ),
                        );
                        let body = failed
                            .iter()
                            .map(|(what, why)| format!("{what}\n{why}"))
                            .collect::<Vec<_>>()
                            .join("\n\n");
                        ui.put(
                            egui::Rect::from_center_size(
                                c + egui::vec2(0.0, 24.0),
                                egui::vec2(width, 80.0),
                            ),
                            egui::Label::new(
                                egui::RichText::new(body)
                                    .size(12.5)
                                    .color(ui.visuals().weak_text_color()),
                            )
                            .wrap(),
                        );
                    }
                    if slides.is_empty()
                        && let Some(first) = loading.first()
                    {
                        let c = rect.center();
                        ui.put(
                            egui::Rect::from_center_size(
                                c - egui::vec2(0.0, 14.0),
                                egui::vec2(28.0, 28.0),
                            ),
                            egui::Spinner::new(),
                        );
                        ui.painter().text(
                            c + egui::vec2(0.0, 14.0),
                            egui::Align2::CENTER_CENTER,
                            format!("Opening {first}..."),
                            egui::FontId::proportional(14.0),
                            ui.visuals().weak_text_color(),
                        );
                    }
                    if let Some((n, _b, pending)) = cache_stats
                        && n == 0
                        && pending > 0
                    {
                        let c = rect.center();
                        ui.put(
                            egui::Rect::from_center_size(
                                c - egui::vec2(0.0, 14.0),
                                egui::vec2(28.0, 28.0),
                            ),
                            egui::Spinner::new(),
                        );
                        ui.painter().text(
                            c + egui::vec2(0.0, 14.0),
                            egui::Align2::CENTER_CENTER,
                            "Decoding overview...",
                            egui::FontId::proportional(14.0),
                            ui.visuals().weak_text_color(),
                        );
                    }
                });

            // The open dialog. A modal rather than a popup because opening a
            // slide is a decision, not a setting: it wants the whole window's
            // attention for the second it takes, and dismissing it should be
            // possible by clicking away or pressing Escape - both of which
            // `Modal` gives for free.
            if show_open {
                let modal = egui::Modal::new(egui::Id::new("petunia-open")).show(ui.ctx(), |ui| {
                    ui.set_width(360.0);
                    ui.heading("Open slide");
                    ui.add_space(10.0);

                    // Local first: it is the common case, and a native picker
                    // is the only thing here that can browse.
                    if ui
                        .add_sized(
                            [ui.available_width(), 30.0],
                            egui::Button::new("Browse this computer..."),
                        )
                        .clicked()
                    {
                        open_requested = true;
                        show_open = false;
                    }

                    ui.add_space(12.0);
                    ui.horizontal(|ui| {
                        let line = |ui: &mut egui::Ui| {
                            let w = (ui.available_width() - 24.0) / 2.0;
                            let (rect, _) =
                                ui.allocate_exact_size(egui::vec2(w, 1.0), egui::Sense::hover());
                            ui.painter().hline(
                                rect.x_range(),
                                rect.center().y,
                                ui.visuals().widgets.noninteractive.bg_stroke,
                            );
                        };
                        line(ui);
                        ui.label(egui::RichText::new("or").small().weak());
                        line(ui);
                    });
                    ui.add_space(12.0);

                    // Remote. The scheme list is the hint text because it is
                    // the one thing a user cannot guess, and `rfd` cannot
                    // browse an object store to show them.
                    let field = ui.add_sized(
                        [ui.available_width(), 24.0],
                        egui::TextEdit::singleline(&mut url_input)
                            .hint_text("https://  s3://  gs://  azure://  webdav://"),
                    );
                    if focus_url {
                        field.request_focus();
                        focus_url = false;
                    }
                    let submitted =
                        field.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));

                    ui.add_space(12.0);
                    ui.horizontal(|ui| {
                        let ready = !url_input.trim().is_empty();
                        let open = ui
                            .add_enabled(ready, egui::Button::new("Open URL"))
                            .clicked();
                        if (open || (submitted && ready)) && ready {
                            open_url = Some(url_input.trim().to_string());
                            url_input.clear();
                            show_open = false;
                        }
                        if ui.button("Cancel").clicked() {
                            show_open = false;
                        }
                    });
                });
                // Click outside or press Escape.
                if modal.should_close() {
                    show_open = false;
                }
            }
        });

        // Honor egui's own repaint request. egui may need a follow-up
        // layout pass to settle (e.g. the first frame a new widget like
        // the Z slider appears); it signals this with repaint_delay == 0.
        // Without re-arming, the chrome stays at its incomplete first-frame
        // state until an unrelated event forces a redraw.
        let wants_repaint = full
            .viewport_output
            .values()
            .any(|v| v.repaint_delay.is_zero());

        let ppp = full.pixels_per_point;
        // macOS Sequoia (15.x) faults with Bus error 10 on rapid NSCursor
        // changes: the cursor set path runs through ImageIO
        // (setCursorFromBundle -> CGImageSourceCreateImageAtIndex ->
        // IIOReadPlugin::callInitialize) and hits an alignment fault. egui
        // changes the cursor per-widget (I-beam over text, resize over
        // slider edges, ...), which churns fast enough under a slider drag
        // to trigger it. Pin the cursor to one value so egui-winit sets it
        // once and never churns.
        full.platform_output.cursor_icon = egui::CursorIcon::Default;
        self.egui_state
            .handle_platform_output(&self.window, full.platform_output);

        if let Some(rect) = viewport_logical {
            let cw = self.config.width;
            let ch = self.config.height;
            let x = ((rect.left() * ppp) as u32).min(cw);
            let y = ((rect.top() * ppp) as u32).min(ch);
            let w = ((rect.width() * ppp).max(1.0) as u32).min(cw.saturating_sub(x));
            let h = ((rect.height() * ppp).max(1.0) as u32).min(ch.saturating_sub(y));
            self.viewport = ViewportRect { x, y, w: w.max(1), h: h.max(1) };
        }

        let textures_set = full.textures_delta.set;
        let textures_free = full.textures_delta.free;
        let clipped = ctx.tessellate(full.shapes, ppp);
        self.url_input = url_input;
        self.show_open = show_open;
        self.show_controls = show_controls;
        self.focus_url = focus_url;
        ChromeOutput {
            clipped,
            textures_set,
            textures_free,
            pixels_per_point: ppp,
            settings_changed,
            switch_to,
            open_requested,
            open_url,
            set_budget,
            wants_repaint,
        }
    }
}

/// Draw the left-panel controls for one slide.
///
/// Returns `true` if any display setting changed (=> re-decode visible tiles).
pub(super) fn draw_controls(ui: &mut egui::Ui, state: &mut SlideState) -> bool {
    let slide = &state.slide;
    let axes = slide.axes();
    let (w, h) = slide.base_dimensions();
    let mut changed = false;

    ui.heading(slide.label());
    ui.label(format!("{w} × {h} px"));
    ui.label(format!(
        "{} · {} channel(s) · {:?}",
        slide.sample_type().name(),
        slide.channel_count(),
        slide.photometric(),
    ));
    ui.label(format!("{} pyramid level(s)", slide.level_count()));
    ui.separator();

    // Z navigation.
    if axes.z.size > 1 {
        let max = axes.z.size - 1;
        let mut z = state.z.min(max);
        ui.label("Z plane");
        if ui
            .add(egui::Slider::new(&mut z, 0..=max).text(format!("/ {max}")))
            .changed()
        {
            state.z = z;
            changed = true;
        }
        ui.separator();
    }

    // T navigation.
    if axes.t.size > 1 {
        let max = axes.t.size - 1;
        let mut t = state.t.min(max);
        ui.label("Timepoint");
        if ui
            .add(egui::Slider::new(&mut t, 0..=max).text(format!("/ {max}")))
            .changed()
        {
            state.t = t;
            changed = true;
        }
        ui.separator();
    }

    // Channel controls - only meaningful for the compositor path
    // (non-8-bit or multichannel). 8-bit RGB brightfield needs none.
    let is_color_u8 = slide.photometric().is_color()
        && slide.sample_type() == petunia::SampleType::U8;
    if !is_color_u8 {
        ui.heading("Channels");
        let labels: Vec<String> = (0..state.settings.channels.len())
            .map(|i| {
                slide
                    .channels()
                    .get(i)
                    .and_then(|c| c.label.clone())
                    .unwrap_or_else(|| format!("Channel {i}"))
            })
            .collect();
        for (i, ch) in state.settings.channels.iter_mut().enumerate() {
            ui.horizontal(|ui| {
                if ui.checkbox(&mut ch.active, "").changed() {
                    changed = true;
                }
                let mut rgb = ch.color;
                if ui.color_edit_button_rgb(&mut rgb).changed() {
                    ch.color = rgb;
                    changed = true;
                }
                ui.label(&labels[i]);
            });
            ui.add_enabled_ui(ch.active, |ui| {
                let mut lo = ch.window.0;
                let mut hi = ch.window.1;
                // Bound the sliders to the channel's data range (fixed,
                // not derived from the current value - otherwise the range
                // grows as you drag).
                let bound = ch.slider_max.max(1.0);
                let r1 = ui.add(
                    egui::Slider::new(&mut lo, 0.0..=bound)
                        .text("min")
                        .clamping(egui::SliderClamping::Always),
                );
                let r2 = ui.add(
                    egui::Slider::new(&mut hi, 0.0..=bound)
                        .text("max")
                        .clamping(egui::SliderClamping::Always),
                );
                if r1.changed() || r2.changed() {
                    ch.window = (lo.min(bound), hi.clamp(lo + 1.0, bound.max(lo + 1.0)));
                    changed = true;
                }
                if ui
                    .add(egui::Slider::new(&mut ch.opacity, 0.0..=1.0).text("opacity"))
                    .changed()
                {
                    changed = true;
                }
            });
            ui.separator();
        }

        ui.label("Gamma");
        if ui
            .add(egui::Slider::new(&mut state.settings.gamma, 0.2..=3.0))
            .changed()
        {
            changed = true;
        }
    }

    changed
}

/// The name an in-flight open carries before there is a `ViewSlide` to ask.
///
/// The same rule as [`ViewSlide::label`], taking the last path segment with the
/// scheme stripped for a URL, so a tab does not rename itself the moment it
/// finishes loading.
pub(super) fn loading_label(input: &str) -> String {
    let trimmed = input.trim_end_matches('/').trim_end_matches('\\');
    let after_scheme = trimmed
        .split_once("://")
        .map(|(_, rest)| rest)
        .unwrap_or(trimmed);
    let last = after_scheme
        .rsplit(['/', std::path::MAIN_SEPARATOR])
        .next()
        .unwrap_or(after_scheme);
    if last.is_empty() {
        input.to_string()
    } else {
        last.to_string()
    }
}
