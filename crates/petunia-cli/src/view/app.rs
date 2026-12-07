// Whole slide digital image readers, writers, and tools with petunia
//
// Copyright (C) 2026 ymvk
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! The viewer application, covering the winit `ApplicationHandler`, the
//! wgpu and egui setup, per-frame orchestration, input, and the egui chrome.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, Sender};
use std::sync::Arc;

use petunia::Plane;

use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Window, WindowAttributes, WindowId};

use super::camera::Camera;
use super::decode::{
    channel_norm, ChannelSetting, DecodePriority, DecodeRequest, DecodeResult, DecoderPool,
    DisplaySettings, WantedTiles,
};
use super::render::{self, CompositeInstance, CompositeRenderer, TileInstance, TileRenderer};
use super::slide::ViewSlide;
use super::tiles::{DecodedTile, TileCache, TileKey, TilePayload, TILE_SIZE};

/// Floor for the tile-cache budget.
///
/// The live working set (visible + coarse fallback + prefetch ring) is ~50-80
/// 512-px tiles ~ 100-160 MiB; the default is 256 MiB (the `--cache-mb` flag /
/// UI slider can change it). Below ~32 MiB the cache can't hold a single
/// viewport, so clamp there. Eviction (`enforce_budget`) never drops tiles in
/// use this frame, so the budget is a soft target that can briefly overshoot.
const MIN_CACHE_BYTES: usize = 32 * 1024 * 1024;

/// Decode workers. Sized for a many-core machine to keep codec-heavy
/// formats (JP2K/JPEG) flowing under fast pan; stays a couple below the
/// performance-core count so the UI/submit thread isn't starved.
const DECODER_WORKER_COUNT: usize = 10;

/// Decode workers for a slide opened from a URL.
///
/// The local number is a core count because decode is CPU-bound. Remotely each
/// worker spends most of its life blocked on a ranged GET, so the useful number
/// is set by the bandwidth-delay product instead, meaning more sockets in
/// flight rather than more CPUs. `MAX_INFLIGHT` in `HttpRangeSource` does not
/// cap this, since it bounds how many *hinted* ranges one `prefetch` call
/// starts, while these workers issue their reads directly.
const REMOTE_DECODER_WORKER_COUNT: usize = 24;

/// How many slides keep what their reads built while another is viewed, being
/// the active one and the one before it, so going back and forth between two
/// tabs rebuilds nothing.
const WARM_SLIDES: usize = 2;

/// Below this many physical pixels per axis the viewport is degenerate;
/// skip tile dispatch + input (0/1-px central panels mid-resize have
/// crashed wgpu's Metal backend).
const MIN_VIEWPORT: u32 = 16;

/// Forced redraws after startup.
///
/// With `ControlFlow::Wait` the loop parks after the first frame, but egui
/// needs a few frames plus the initial winit size/scale events (delivered after
/// `resumed`) to build its font atlas and settle its layout. Without this
/// warm-up the chrome can stay blank until a user event (zoom/resize) wakes the
/// loop. ~30 frames (~0.5 s) spans the startup events, then on-demand redraw
/// resumes.
const STARTUP_REDRAWS: u32 = 30;

/// Labels on the button that shows and hides the controls panel. The arrow
/// points the way the panel will go, and flips once it has gone.
///
/// Directional rather than a hamburger, which is the symbol for *a menu* and
/// says "there is more here" rather than "this panel closes to the left". A
/// control whose icon describes its own motion needs no tooltip.
///
/// They are named constants so the glyph-coverage test checks the same
/// characters the chrome paints. A symbol missing from every loaded font
/// renders as tofu, and nothing about the layout would look wrong.
const PANEL_HIDE_LABEL: &str = "\u{25C0}";
const PANEL_SHOW_LABEL: &str = "\u{25B6}";

pub fn run(
    inputs: Vec<String>,
    cache_mb: usize,
    font: Option<PathBuf>,
    logo: Option<PathBuf>,
) -> Result<(), Box<dyn std::error::Error>> {
    let event_loop = EventLoop::new().map_err(|e| format!("create event loop: {e}"))?;
    // On-demand redraw: the loop parks until an event. We re-arm a
    // redraw ourselves while tiles are still decoding (see `redraw`).
    event_loop.set_control_flow(ControlFlow::Wait);
    let mut app = App {
        inputs,
        cache_mb,
        font,
        logo,
        running: None,
    };
    event_loop
        .run_app(&mut app)
        .map_err(|e| format!("event loop: {e}"))?;
    Ok(())
}

struct App {
    inputs: Vec<String>,
    cache_mb: usize,
    font: Option<PathBuf>,
    logo: Option<PathBuf>,
    running: Option<Running>,
}

/// One opened slide plus its independent view state.
struct SlideState {
    slide: Arc<ViewSlide>,
    camera: Camera,
    t: u32,
    z: u32,
    settings: DisplaySettings,
    fitted: bool,
}

struct Running {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,
    tile_renderer: TileRenderer,
    composite_renderer: CompositeRenderer,
    /// Shared bind-group layout + sampler used by both pipelines and the
    /// tile cache (kept so the cache can be rebuilt on slide switch).
    tile_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    /// Whether channel tiles use R16Unorm (vs R8Unorm fallback).
    channel_16bit: bool,
    /// Current tile-cache byte budget (CLI default, live-adjustable).
    ///
    /// Kept here so it survives slide switches (which rebuild the cache).
    cache_budget: usize,
    /// Optional brand logo texture for the top bar (else a painted mark).
    logo: Option<egui::TextureHandle>,
    /// Remaining forced startup redraws (see `STARTUP_REDRAWS`).
    warmup: u32,

    slides: Vec<SlideState>,
    active: usize,
    /// The slides viewed most recently, the active one first, at most
    /// [`WARM_SLIDES`] of them. Any other slide has given back what its reads
    /// built.
    recent: Vec<usize>,
    /// Active slide's GPU tile cache + decode pool.
    ///
    /// Rebuilt on switch.
    cache: Option<TileCache>,
    decoder: Option<DecoderPool>,

    /// Central viewport rect in physical pixels (egui central panel).
    viewport: ViewportRect,
    /// Deferred file-open request from the menu (run after the egui pass
    /// so the blocking dialog doesn't nest inside the borrow).
    pending_open: bool,
    /// Text in the open dialog's URL field, kept across frames.
    url_input: String,
    /// Whether the open dialog is up.
    show_open: bool,
    /// Whether the left control panel is shown.
    ///
    /// Hiding it gives the slide the whole window.
    show_controls: bool,
    /// Focus the dialog's URL field on the frame after it opens, so a paste
    /// works without a click.
    focus_url: bool,

    /// Inputs whose open is still running on a background thread, by label,
    /// which the chrome shows as "Opening ...".
    loading: Vec<String>,
    /// Opens that failed, as `(label, message)`.
    ///
    /// Shown *in the window*, because a viewer that fails to a blank canvas
    /// while the reason goes to a terminal the user may not be looking at is
    /// indistinguishable from a viewer that hung.
    failed: Vec<(String, String)>,
    /// Tile keys the current frame wants, shared with the decode workers so a
    /// request the view has moved past is skipped instead of decoded.
    wanted: WantedTiles,
    /// Decoded tiles waiting for a GPU upload slot, held across frames because
    /// uploads are capped per frame.
    ///
    /// Emptied on slide switch, because `TileKey` does not name a slide, so a
    /// tile decoded for the previous one would be inserted as though it
    /// belonged to the new one.
    deferred_uploads: Vec<DecodedTile>,
    /// Finished background opens, drained each frame.
    rx_opened: Receiver<OpenedSlide>,
    /// Handed to each open thread.
    ///
    /// Kept so opens started later (File menu, URL field) reuse the one
    /// channel.
    tx_opened: Sender<OpenedSlide>,
}

/// One finished background open.
///
/// The error is a `String` rather than the reader's own error because
/// `Box<dyn Error>` is not `Send`, and the open ran on a thread other than the
/// one that draws.
struct OpenedSlide {
    input: String,
    result: std::result::Result<Arc<ViewSlide>, String>,
}

#[derive(Clone, Copy)]
struct ViewportRect {
    x: u32,
    y: u32,
    w: u32,
    h: u32,
}

impl ViewportRect {
    fn size(&self) -> (u32, u32) {
        (self.w.max(1), self.h.max(1))
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.running.is_some() {
            return;
        }
        match Running::new(
            event_loop,
            &self.inputs,
            self.cache_mb,
            self.font.as_deref(),
            self.logo.as_deref(),
        ) {
            Ok(r) => self.running = Some(r),
            Err(e) => {
                crate::report::error(&format!("View failed: {e}"));
                event_loop.exit();
            }
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _id: WindowId,
        event: WindowEvent,
    ) {
        let Some(running) = self.running.as_mut() else {
            return;
        };

        // Feed egui every event. Pan/zoom are handled inside the egui
        // pass via the central panel's own interaction (see `run_chrome`)
        // rather than here - gating raw winit events on egui's `consumed`
        // flag fails because egui marks pointer events consumed whenever
        // the pointer is over any egui area, including the transparent
        // central panel.
        let egui_resp = running.egui_state.on_window_event(&running.window, &event);
        if egui_resp.repaint {
            running.window.request_redraw();
        }

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                running.config.width = size.width.max(1);
                running.config.height = size.height.max(1);
                running.surface.configure(&running.device, &running.config);
                running.window.request_redraw();
            }
            WindowEvent::RedrawRequested => {
                running.redraw();
                if running.pending_open {
                    running.pending_open = false;
                    running.open_dialog();
                    running.window.request_redraw();
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        // During the startup warm-up keep redrawing so egui can settle as
        // the initial winit size/scale events arrive (see STARTUP_REDRAWS).
        // After that, the loop parks until the next event (on-demand).
        // A background open delivers by channel, which is not a winit event -
        // so while one is in flight the loop must keep waking, or the slide
        // would sit in the channel until the user happened to move the mouse.
        if let Some(running) = self.running.as_ref()
            && (running.warmup > 0 || !running.loading.is_empty())
        {
            running.window.request_redraw();
        }
    }
}

impl Running {
    fn new(
        event_loop: &ActiveEventLoop,
        inputs: &[String],
        cache_mb: usize,
        font: Option<&Path>,
        logo: Option<&Path>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let window = Arc::new(
            event_loop
                .create_window(
                    WindowAttributes::default()
                        .with_title("petunia view")
                        .with_inner_size(PhysicalSize::new(1280, 800)),
                )
                .map_err(|e| format!("create window: {e}"))?,
        );

        let size = window.inner_size();
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY,
            flags: wgpu::InstanceFlags::default(),
            memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
            backend_options: wgpu::BackendOptions::default(),
            display: None,
        });
        let surface = instance
            .create_surface(window.clone())
            .map_err(|e| format!("create surface: {e}"))?;

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))
        .map_err(|e| format!("no suitable GPU adapter: {e}"))?;

        // Prefer 16-bit-norm channel textures (full precision for 16-bit
        // fluorescence) when the adapter supports the feature; otherwise
        // fall back to 8-bit R8Unorm (always available, lossless for
        // 8-bit sources, some banding for 16-bit).
        let channel_16bit = adapter
            .features()
            .contains(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM);
        let required_features = if channel_16bit {
            wgpu::Features::TEXTURE_FORMAT_16BIT_NORM
        } else {
            wgpu::Features::empty()
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("petunia view device"),
            required_features,
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::Performance,
            experimental_features: wgpu::ExperimentalFeatures::default(),
            trace: wgpu::Trace::default(),
        }))
        .map_err(|e| format!("request device: {e}"))?;

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(caps.formats[0]);
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::Fifo,
            desired_maximum_frame_latency: 2,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
        };
        surface.configure(&device, &config);

        let egui_ctx = egui::Context::default();
        super::theme::install(&egui_ctx, font);
        let logo = logo.and_then(|p| super::theme::load_logo(&egui_ctx, p));
        let egui_state = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &*window,
            Some(window.scale_factor() as f32),
            None,
            None,
        );
        let egui_renderer =
            egui_wgpu::Renderer::new(&device, config.format, egui_wgpu::RendererOptions::default());

        let tile_layout = render::make_tile_layout(&device);
        let sampler = render::make_sampler(&device);
        let tile_renderer = TileRenderer::new(&device, config.format, &tile_layout);
        tile_renderer.upload_quad(&queue);
        let composite_renderer = CompositeRenderer::new(&device, config.format, &tile_layout);
        composite_renderer.upload_quad(&queue);

        let (tx_opened, rx_opened) = std::sync::mpsc::channel();
        let mut running = Self {
            window,
            surface,
            device,
            queue,
            config,
            egui_ctx,
            egui_state,
            egui_renderer,
            tile_renderer,
            composite_renderer,
            tile_layout,
            sampler,
            channel_16bit,
            cache_budget: (cache_mb * 1024 * 1024).max(MIN_CACHE_BYTES),
            logo,
            warmup: STARTUP_REDRAWS,
            slides: Vec::new(),
            active: 0,
            recent: Vec::new(),
            cache: None,
            decoder: None,
            viewport: ViewportRect {
                x: 0,
                y: 0,
                w: size.width.max(1),
                h: size.height.max(1),
            },
            pending_open: false,
            url_input: String::new(),
            show_open: false,
            show_controls: true,
            focus_url: false,
            loading: Vec::new(),
            failed: Vec::new(),
            wanted: WantedTiles::default(),
            deferred_uploads: Vec::new(),
            rx_opened,
            tx_opened,
        };

        for input in inputs {
            running.begin_open(input);
        }
        running.window.request_redraw();
        Ok(running)
    }

    /// Start opening one slide, a local path or a URL, on its own thread.
    ///
    /// Never open on the event-loop thread. Opening a remote slide is a
    /// sequence of network round trips, seconds of them for a large pyramid.
    /// Running that inside `resumed()`, before the first frame, leaves a window
    /// the compositor shows and nothing has ever painted into, so a slow open
    /// looks like a hung, transparent window rather than an application that is
    /// busy. The work is the same, and the difference is that the loop keeps
    /// drawing while it happens.
    ///
    /// Errors are reported to stderr and the input skipped, as before.
    fn begin_open(&mut self, input: &str) {
        // A new attempt clears the last one's complaint, so the panel shows
        // what just happened rather than accumulating history.
        self.failed.clear();
        self.loading.push(loading_label(input));
        let tx = self.tx_opened.clone();
        let input = input.to_string();
        // Detached on purpose: the result arrives by channel, and a viewer
        // being closed mid-open should not wait for a network read to finish.
        std::thread::spawn(move || {
            let result = ViewSlide::open(&input).map_err(|e| e.to_string());
            let _ = tx.send(OpenedSlide { input, result });
        });
    }

    /// Take delivery of any finished opens.
    ///
    /// Called once per frame.
    fn drain_opened(&mut self) {
        while let Ok(opened) = self.rx_opened.try_recv() {
            let label = loading_label(&opened.input);
            if let Some(at) = self.loading.iter().position(|l| *l == label) {
                self.loading.remove(at);
            }
            match opened.result {
                Ok(slide) => {
                    let settings = default_settings(&slide);
                    let plane = slide.default_plane();
                    let idx = self.slides.len();
                    self.slides.push(SlideState {
                        slide,
                        camera: Camera { centre_slide: (0.0, 0.0), scale: 1.0 },
                        t: plane.t,
                        z: plane.z,
                        settings,
                        fitted: false,
                    });
                    // First slide to *arrive* becomes active - not first to be
                    // asked for, since several opens race and a local file
                    // will beat a URL.
                    if self.cache.is_none() {
                        self.activate(idx);
                    }
                }
                Err(e) => {
                    crate::report::error(&format!("Could not open {}: {e}", opened.input));
                    self.failed.push((label, e));
                }
            }
        }
    }

    /// Make slide `idx` active, rebuilding its tile cache and decode pool.
    fn activate(&mut self, idx: usize) {
        if idx >= self.slides.len() {
            return;
        }
        self.active = idx;
        // A slide that drops out of the last few viewed gives back what its
        // reads built, such as decoded frames or a tile index, so many open
        // tabs hold little. Switching back to it builds that again; switching
        // between the last few costs nothing.
        self.recent.retain(|&i| i != idx);
        self.recent.insert(0, idx);
        for &i in self.recent.iter().skip(WARM_SLIDES) {
            self.slides[i].slide.release();
        }
        self.recent.truncate(WARM_SLIDES);
        self.cache = Some(TileCache::new(
            self.tile_layout.clone(),
            self.sampler.clone(),
            self.cache_budget,
            self.channel_16bit,
        ));
        let settings_handle = self.slides[idx].settings.clone().handle();
        let workers = if self.slides[idx].slide.is_remote() {
            REMOTE_DECODER_WORKER_COUNT
        } else {
            DECODER_WORKER_COUNT
        };
        // A fresh slide wants a fresh plan: a stale set names tiles of the
        // slide being switched away from, and every pop would compare against
        // it until the next frame publishes one.
        if let Ok(mut w) = self.wanted.write() {
            w.clear();
        }
        // These belong to the slide being switched away from, and `TileKey`
        // carries no slide identity - uploading them now would paint the old
        // slide's pixels into the new slide's grid.
        self.deferred_uploads.clear();
        self.decoder = Some(DecoderPool::spawn(
            Arc::clone(&self.slides[idx].slide),
            workers,
            settings_handle,
            self.channel_16bit,
            Arc::clone(&self.wanted),
        ));
    }

    /// Native multi-file picker (File -> Open...).
    ///
    /// Appends as tabs and switches to the first newly opened slide.
    fn open_dialog(&mut self) {
        let picked = rfd::FileDialog::new()
            .set_title("Open slides")
            .pick_files();
        let Some(paths) = picked else { return };
        for p in &paths {
            self.begin_open(&p.to_string_lossy());
        }
    }

    /// True when the active slide uses the color (8-bit RGB) fast path
    /// rather than the per-channel compositor path.
    fn active_is_color(&self) -> bool {
        self.slides
            .get(self.active)
            .map(|s| {
                s.slide.photometric().is_color() && s.slide.sample_type() == petunia::SampleType::U8
            })
            .unwrap_or(true)
    }

    fn active_channel_count(&self) -> usize {
        self.slides
            .get(self.active)
            .map(|s| s.slide.channel_count() as usize)
            .unwrap_or(1)
    }

    fn redraw(&mut self) {
        if self.config.width == 0 || self.config.height == 0 {
            return;
        }
        self.warmup = self.warmup.saturating_sub(1);
        // Slides opened on background threads land here, between frames.
        self.drain_opened();

        // Take everything the workers have finished, then upload the tiles the
        // current view wants *first*.
        //
        // Uploads are capped per frame because each insert is a texture create
        // plus mip writes, and an unbounded burst stalls the render thread. The
        // cap is also why order matters: a decode that went stale mid-flight
        // still arrives (its read cannot be cancelled), and taking results in
        // arrival order let a burst of those spend the whole frame's budget
        // while the tiles under the cursor waited another frame or two. Sorting
        // costs nothing next to a texture upload.
        //
        // Stale tiles are *kept*, not discarded: a tile is correct for its key
        // whether or not it is on screen right now, so it still serves a pan
        // back to where it came from. It just never goes first.
        const MAX_UPLOADS_PER_FRAME: usize = 24;
        // Ceiling on decoded-but-not-yet-uploaded tiles held between frames.
        // The backlog drains at 24 a frame, so this is only ever reached if
        // decoding is outrunning the GPU; past it the stale tail is dropped
        // rather than allowed to grow into real memory.
        const MAX_DEFERRED_UPLOADS: usize = 48;
        let is_color = self.active_is_color();
        let nc = self.active_channel_count();
        let channel_bpp = if self.channel_16bit { 2 } else { 1 };
        if let (Some(cache), Some(decoder)) = (self.cache.as_mut(), self.decoder.as_ref()) {
            cache.begin_frame();
            loop {
                match decoder.rx_result.try_recv() {
                    Ok(DecodeResult::Ok(tile)) => self.deferred_uploads.push(tile),
                    // A failed tile waits out a backoff and is asked for
                    // again while in view, since over a network a failure is
                    // usually a server shedding a burst. After several in a
                    // row it is shown black, which also keeps it from being
                    // asked for forever.
                    Ok(DecodeResult::Err { key, message }) => {
                        if cache.record_failure(key) {
                            crate::report::note(&petunia::Note::minor(format!(
                                "Could not decode tile {key:?}: {message}; asking again shortly"
                            )));
                            continue;
                        }
                        crate::report::material(&format!(
                            "Could not decode tile {key:?} after {} attempts: {message}; showing it black",
                            crate::view::tiles::FailedTiles::ATTEMPTS
                        ));
                        let black = if is_color {
                            DecodedTile::Color {
                                key,
                                mips: vec![vec![0u8; (TILE_SIZE * TILE_SIZE * 4) as usize]],
                            }
                        } else {
                            DecodedTile::Channels {
                                key,
                                channels: vec![
                                    vec![vec![
                                        0u8;
                                        (TILE_SIZE * TILE_SIZE) as usize * channel_bpp
                                    ]];
                                    nc.max(1)
                                ],
                            }
                        };
                        self.deferred_uploads.push(black);
                    }
                    // Skipped, not decoded: clear the pending mark so the
                    // tile can be asked for again if it returns to view.
                    Ok(DecodeResult::Dropped(key)) => cache.unmark_pending(key),
                    Err(_) => break,
                }
            }

            // Wanted first. `sort_by_key` is stable, so within each group the
            // arrival order is preserved.
            if let Ok(wanted) = self.wanted.read() {
                self.deferred_uploads
                    .sort_by_key(|tile| !wanted.contains(&tile.key()));
            }
            let n = self.deferred_uploads.len().min(MAX_UPLOADS_PER_FRAME);
            for tile in self.deferred_uploads.drain(..n) {
                cache.insert(&self.device, &self.queue, tile);
            }
            // Anything past the ceiling is the stale tail (the sort put it
            // there). Dropping it must clear `pending`, or the tile becomes a
            // hole nothing re-requests.
            if self.deferred_uploads.len() > MAX_DEFERRED_UPLOADS {
                for tile in self.deferred_uploads.drain(MAX_DEFERRED_UPLOADS..) {
                    cache.unmark_pending(tile.key());
                }
            }
        }

        // egui chrome -> captures the viewport rect + any UI actions.
        let mut chrome = self.run_chrome();
        // Calibration (window/colour/opacity/gamma) is applied in the
        // shader from per-frame instance data, so a settings change is just
        // a redraw - no re-decode, no cache churn, live while dragging.
        if chrome.settings_changed || chrome.wants_repaint {
            self.window.request_redraw();
        }
        if let Some(budget) = chrome.set_budget {
            self.cache_budget = budget;
            if let Some(cache) = self.cache.as_mut() {
                cache.set_budget(budget);
            }
            self.window.request_redraw();
        }
        if let Some(idx) = chrome.switch_to
            && idx != self.active
        {
            self.activate(idx);
        }
        if chrome.open_requested {
            self.pending_open = true;
        }
        if let Some(url) = chrome.open_url.take() {
            self.begin_open(&url);
        }

        // Fit camera on first sight of a real viewport.
        let vp = self.viewport;
        if vp.w >= MIN_VIEWPORT
            && vp.h >= MIN_VIEWPORT
            && let Some(state) = self.slides.get_mut(self.active)
            && !state.fitted
        {
            state.camera = Camera::fit(state.slide.base_dimensions(), vp.size());
            state.fitted = true;
        }

        // Build the tile draw list (coarse -> fine) and request misses.
        let draw_keys = self.plan_tiles();

        // Evict now - after plan_tiles has touched everything in use, so
        // in-use tiles are the newest and can't be evicted out from under
        // this frame's draw.
        if let Some(cache) = self.cache.as_mut() {
            cache.enforce_budget();
        }

        self.paint(&chrome, &draw_keys);

        // Re-arm a redraw while decodes are still in flight (Fifo present
        // gates this to the refresh rate). Idle => no re-arm => ~0 GPU.
        let pending = self.cache.as_ref().map(|c| c.pending_count()).unwrap_or(0);
        if pending > 0 {
            self.window.request_redraw();
        }
    }

    /// Compute the visible tile set. For each level from coarsest down to the
    /// target it collects cached tiles overlapping the viewport, so the
    /// background is never blank, and requests the missing target-level and
    /// coarsest-level tiles.
    ///
    /// Returns `(key, instance)` in draw order.
    fn plan_tiles(&mut self) -> Vec<(TileKey, TileInstance)> {
        let mut out = Vec::new();
        // Channel tiles are drawn additively, so two levels drawn over one
        // place sum; they are held here and cut to one level a pixel below.
        let additive = !self.active_is_color();
        let mut layered: Vec<(TileKey, TileInstance, SlideBox)> = Vec::new();
        let vp = self.viewport;
        if vp.w < MIN_VIEWPORT || vp.h < MIN_VIEWPORT {
            return out;
        }
        let Some(state) = self.slides.get(self.active) else {
            return out;
        };
        let Some(cache) = self.cache.as_mut() else {
            return out;
        };
        let slide = &state.slide;
        let cam = state.camera;
        let (t, z) = (state.t, state.z);
        let n_levels = slide.level_count();
        if n_levels == 0 {
            return out;
        }
        let target = slide.best_level_for_downsample(cam.downsample());
        let coarsest = n_levels - 1;
        let (sw, sh) = (self.config.width, self.config.height);

        // Every key this frame wants, published to the decode workers so they
        // can skip anything the view has moved past (see `WantedTiles`).
        let mut wanted: HashSet<TileKey> = HashSet::new();
        // Requests are collected and issued *after* the wanted set is
        // published. Issuing them inline would race a worker: it pops
        // instantly, compares against the previous frame's set, and drops the
        // tile that was just asked for - costing a frame on exactly the jump
        // this ordering exists to make fast.
        let mut to_request: Vec<DecodeRequest> = Vec::new();

        // One level coarser than the target, when there is one. It draws under
        // the target level and arrives roughly four times sooner - a quarter
        // the tiles, a quarter the bytes each - so detail sharpens in two
        // stages instead of appearing all at once after a long wait.
        let refine = (target + 1).min(coarsest);

        // Draw coarsest -> target so finer tiles overdraw the fallback.
        for level in (target..=coarsest).rev() {
            if slide.level_info(level).is_none() {
                continue;
            }
            let range = visible_tile_range(&cam, vp, slide, level);
            let want_request = level == target || level == coarsest || level == refine;
            // Viewport centre in this level's tile units, for the ordering
            // that puts the middle of the screen first.
            let (cx, cy) = tile_space_centre(&cam, slide, level);
            for ty in range.ty0..=range.ty1 {
                for tx in range.tx0..=range.tx1 {
                    let key = TileKey { level: level as u8, tile_x: tx, tile_y: ty, t, z };
                    if want_request {
                        wanted.insert(key);
                    }
                    if let Some(_bg) = cache.get(key) {
                        cache.touch(key);
                        if let Some(inst) = tile_instance(&cam, vp, (sw, sh), slide, level, tx, ty)
                        {
                            match tile_box(slide, level, tx, ty) {
                                Some(tile) if additive => layered.push((key, inst, tile)),
                                _ => out.push((key, inst)),
                            }
                        }
                    } else if want_request && !cache.is_pending(key) {
                        cache.mark_pending(key);
                        let priority = if level == target || level == refine {
                            DecodePriority::Visible
                        } else {
                            DecodePriority::Prefetch
                        };
                        to_request.push(DecodeRequest {
                            key,
                            priority,
                            dist: tile_distance((tx, ty), (cx, cy)),
                        });
                    }
                }
            }
        }

        // Prefetch (low priority - never delays visible tiles): a one-tile
        // ring around the viewport at the target level, so panning finds
        // neighbors already decoded. Visible requests always overtake these
        // in the priority queue. (Kept modest to avoid cache pressure.)
        const RING: u32 = 1;
        for (lvl_idx, ring) in [(target, RING)] {
            if lvl_idx > coarsest {
                continue;
            }
            let Some(info) = slide.level_info(lvl_idx) else { continue };
            let (lw, lh) = (info.width, info.height);
            let r = visible_tile_range(&cam, vp, slide, lvl_idx);
            let max_tx = lw.div_ceil(TILE_SIZE).saturating_sub(1);
            let max_ty = lh.div_ceil(TILE_SIZE).saturating_sub(1);
            let tx0 = r.tx0.saturating_sub(ring);
            let tx1 = (r.tx1 + ring).min(max_tx);
            let ty0 = r.ty0.saturating_sub(ring);
            let ty1 = (r.ty1 + ring).min(max_ty);
            for ty in ty0..=ty1 {
                for tx in tx0..=tx1 {
                    let key = TileKey { level: lvl_idx as u8, tile_x: tx, tile_y: ty, t, z };
                    wanted.insert(key);
                    if cache.get(key).is_none() && !cache.is_pending(key) {
                        cache.mark_pending(key);
                        to_request.push(DecodeRequest {
                            key,
                            priority: DecodePriority::Prefetch,
                            dist: 0,
                        });
                    }
                }
            }

            // Tell the reader which bytes that ring is about to want. On a
            // remote source this puts the ranged GETs in flight while the
            // visible tiles are still decoding, which is the whole difference
            // between "six tiles per round trip" and a pipeline; on a local
            // mmap it is a default no-op the backend correctly ignores.
            //
            // The ring is in *viewer* tiles (`TILE_SIZE`) and `prefetch_tiles`
            // speaks the codec's own grid, so convert through level pixels
            // rather than assuming the two grids line up - they usually don't.
            hint_native_tiles(
                slide,
                lvl_idx,
                Plane { t, z },
                (0, slide.channel_count()),
                (tx0 * TILE_SIZE, ty0 * TILE_SIZE),
                (
                    ((tx1 + 1) * TILE_SIZE).min(lw),
                    ((ty1 + 1) * TILE_SIZE).min(lh),
                ),
            );
        }

        // Each place is drawn from the finest level cached there: a coarser
        // tile keeps only the parts no finer one covers.
        let boxes: Vec<(u8, SlideBox)> = layered.iter().map(|(key, _, tile)| (key.level, *tile)).collect();
        for (i, piece) in finest_cover(&boxes) {
            let (key, inst, tile) = &layered[i];
            if let Some(part) = piece_instance(&cam, vp, (sw, sh), *tile, inst, piece) {
                out.push((*key, part));
            }
        }

        // Publish what this frame wants. Anything a worker pops that is not in
        // here has been overtaken by the view and is skipped rather than
        // decoded - the difference between a zoom that sharpens and one that
        // spends its workers finishing the previous view.
        if let Ok(mut w) = self.wanted.write() {
            *w = wanted;
        }
        if let Some(decoder) = self.decoder.as_ref() {
            for req in to_request {
                decoder.request(req);
            }
        }
        out
    }

    fn paint(&mut self, chrome: &ChromeOutput, draw_keys: &[(TileKey, TileInstance)]) {
        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(f)
            | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.surface.configure(&self.device, &self.config);
                return;
            }
            wgpu::CurrentSurfaceTexture::Timeout
            | wgpu::CurrentSurfaceTexture::Occluded
            | wgpu::CurrentSurfaceTexture::Validation => return,
        };
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [self.config.width, self.config.height],
            pixels_per_point: chrome.pixels_per_point,
        };

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("view encoder"),
            });

        // Upload egui's font atlas eagerly, every frame, straight from the
        // context. egui does not reliably emit a full-allocate delta for the
        // font atlas (`TextureId::default()`): on some slides the only deltas
        // that arrive are partial glyph updates, with no prior full upload, so
        // the renderer has no atlas texture and *all* chrome - text and solid
        // fills alike, since fills sample the atlas's white pixel - renders
        // black. Re-uploading the current atlas each frame is cheap (a few
        // hundred KiB) and bulletproof against both the missing full delta and
        // later atlas growth. egui's own partial deltas for the atlas are then
        // redundant, so we skip them below; non-atlas textures (e.g. the logo)
        // still go through egui's delta path.
        let atlas = self.egui_ctx.fonts(|f| f.image());
        let atlas_delta = egui::epaint::ImageDelta {
            image: egui::epaint::ImageData::Color(std::sync::Arc::new(atlas)),
            pos: None,
            options: egui::TextureOptions::LINEAR,
        };
        self.egui_renderer.update_texture(
            &self.device,
            &self.queue,
            egui::TextureId::default(),
            &atlas_delta,
        );
        for (id, delta) in &chrome.textures_set {
            if *id == egui::TextureId::default() {
                continue; // atlas handled eagerly above
            }
            self.egui_renderer
                .update_texture(&self.device, &self.queue, *id, delta);
        }
        self.egui_renderer.update_buffers(
            &self.device,
            &self.queue,
            &mut encoder,
            &chrome.clipped,
            &screen,
        );

        // Per-channel calibration for the compositor path, rebuilt every
        // frame from the live settings. This is what makes slider changes
        // instant: they're instance data, not a re-decode. Windows are
        // normalized by the same factor the decoder used for the texture.
        let is_color = self.active_is_color();
        let calib: Vec<ChannelCalib> = if is_color {
            Vec::new()
        } else if let Some(state) = self.slides.get(self.active) {
            let st = state.slide.sample_type();
            let gamma = state.settings.gamma;
            state
                .settings
                .channels
                .iter()
                .map(|ch| {
                    let norm = channel_norm(st, ch.slider_max).max(1e-6);
                    ChannelCalib {
                        active: ch.active,
                        color: [ch.color[0], ch.color[1], ch.color[2], ch.opacity],
                        params: [ch.window.0 / norm, ch.window.1 / norm, gamma, 0.0],
                    }
                })
                .collect()
        } else {
            Vec::new()
        };

        {
            // Disjoint field borrows so the renderers (mut) and the tile
            // cache (shared) can be used in the same render pass.
            let Running {
                cache,
                tile_renderer,
                composite_renderer,
                egui_renderer,
                device,
                queue,
                viewport,
                config,
                ..
            } = self;

            let mut color_draws: Vec<(&wgpu::BindGroup, TileInstance)> = Vec::new();
            let mut comp_draws: Vec<(&wgpu::BindGroup, CompositeInstance)> = Vec::new();
            if let Some(cache) = cache.as_ref() {
                for (key, inst) in draw_keys {
                    match cache.get(*key) {
                        Some(TilePayload::Color(bg)) => color_draws.push((bg, *inst)),
                        Some(TilePayload::Channels(bgs)) => {
                            for (c, bg) in bgs.iter().enumerate() {
                                match calib.get(c) {
                                    Some(cal) if cal.active => comp_draws.push((
                                        bg,
                                        CompositeInstance {
                                            origin: inst.origin,
                                            size: inst.size,
                                            uv_origin: inst.uv_origin,
                                            uv_size: inst.uv_size,
                                            color: cal.color,
                                            params: cal.params,
                                        },
                                    )),
                                    _ => {}
                                }
                            }
                        }
                        None => {}
                    }
                }
            }

            // Compositor path is additive over black; color path blends
            // over a neutral dark background.
            let clear = if is_color {
                wgpu::Color { r: 0.06, g: 0.06, b: 0.07, a: 1.0 }
            } else {
                wgpu::Color::BLACK
            };
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("view pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                multiview_mask: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            let max_w = config.width.saturating_sub(viewport.x);
            let max_h = config.height.saturating_sub(viewport.y);
            let sw = viewport.w.min(max_w);
            let sh = viewport.h.min(max_h);
            if sw > 0 && sh > 0 {
                rpass.set_scissor_rect(viewport.x, viewport.y, sw, sh);
                tile_renderer.render(device, queue, &mut rpass, &color_draws);
                composite_renderer.render(device, queue, &mut rpass, &comp_draws);
                rpass.set_scissor_rect(0, 0, config.width, config.height);
            }

            egui_renderer.render(&mut rpass.forget_lifetime(), &chrome.clipped, &screen);
        }

        for id in &chrome.textures_free {
            self.egui_renderer.free_texture(id);
        }

        self.queue.submit(std::iter::once(encoder.finish()));
        // Tell the OS compositor a present is imminent. On macOS with
        // on-demand redraw (ControlFlow::Wait), without this the last
        // rendered frame can fail to reach the screen when the loop parks -
        // so a slide that finishes decoding quickly shows its tiles but
        // not the (same-frame) chrome until a user event forces a present.
        self.window.pre_present_notify();
        frame.present();
    }

}

/// The output of one egui pass over a frame.
struct ChromeOutput {
    clipped: Vec<egui::epaint::ClippedPrimitive>,
    textures_set: Vec<(egui::TextureId, egui::epaint::ImageDelta)>,
    textures_free: Vec<egui::TextureId>,
    pixels_per_point: f32,
    settings_changed: bool,
    switch_to: Option<usize>,
    open_requested: bool,
    /// A URL typed into the menu bar's field and submitted.
    ///
    /// The native file dialog can only pick local files, so without this the
    /// viewer's own remote support would be reachable from the command line and
    /// nowhere else.
    open_url: Option<String>,
    /// New tile-cache byte budget requested via the side-panel slider.
    set_budget: Option<usize>,
    /// egui requested an immediate follow-up frame (layout/animation).
    wants_repaint: bool,
}

/// One channel's draw-time calibration for the composite pipeline.
#[derive(Clone, Copy)]
struct ChannelCalib {
    active: bool,
    /// `[r, g, b, opacity]`.
    color: [f32; 4],
    /// `[window_start_norm, window_end_norm, gamma, _pad]`.
    params: [f32; 4],
}

impl Running {
    fn run_chrome(&mut self) -> ChromeOutput {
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
                    super::theme::draw_brand(ui, &logo);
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
                    ui.label(super::theme::strong("Tile cache"));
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
                                super::theme::strong("Could not open")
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
fn draw_controls(ui: &mut egui::Ui, state: &mut SlideState) -> bool {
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
fn loading_label(input: &str) -> String {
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

fn default_settings(slide: &ViewSlide) -> DisplaySettings {
    let stats = super::decode::compute_channel_stats(slide);
    let descs = slide.channels();
    let channels = (0..slide.channel_count() as usize)
        .map(|i| {
            let color = descs
                .get(i)
                .and_then(|d| d.color)
                .map(|c| [c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0])
                .unwrap_or([1.0, 1.0, 1.0]);
            let stat = stats.get(i).copied();
            let window = descs
                .get(i)
                .and_then(|d| d.window)
                .map(|w| (w.start as f32, w.end as f32))
                .or_else(|| stat.map(|s| s.window))
                .unwrap_or((0.0, 255.0));
            // Slider bound: the channel's data max, but never below the
            // chosen window's top.
            let slider_max = stat.map(|s| s.max).unwrap_or(255.0).max(window.1).max(1.0);
            let active = descs.get(i).map(|d| d.active).unwrap_or(true);
            ChannelSetting { active, color, window, slider_max, opacity: 1.0 }
        })
        .collect();
    DisplaySettings { channels, gamma: 1.0 }
}

struct TileRange {
    tx0: u32,
    tx1: u32,
    ty0: u32,
    ty1: u32,
}

/// The camera's centre in one level's tile-grid coordinates (fractional).
///
/// Used only for ordering, so it stays in tile units rather than pixels. The
/// comparison is between tiles of the same level, and integer tile distance is
/// what "how far from the middle of the screen" means here.
fn tile_space_centre(cam: &Camera, slide: &ViewSlide, level: usize) -> (f64, f64) {
    let (lw, lh) = slide.level_dimensions(level).unwrap_or((0, 0));
    let (cx, cy) = slide.to_level(level, cam.centre_slide);
    (
        cx.clamp(0.0, lw as f64) / TILE_SIZE as f64,
        cy.clamp(0.0, lh as f64) / TILE_SIZE as f64,
    )
}

/// Chebyshev distance from a tile to the viewport centre, in whole tiles.
///
/// Chebyshev rather than Euclidean, because tiles form rings around the centre
/// under it, so a whole ring is decoded before the next one starts, which is
/// what "fill outwards from where I am looking" should mean. Squaring and
/// taking a root would only re-order tiles within a ring, at a cost.
fn tile_distance(tile: (u32, u32), centre: (f64, f64)) -> u32 {
    let dx = (tile.0 as f64 + 0.5 - centre.0).abs();
    let dy = (tile.1 as f64 + 0.5 - centre.1).abs();
    dx.max(dy) as u32
}

/// Tile-index range (inclusive) covering the viewport at one level.
fn visible_tile_range(cam: &Camera, vp: ViewportRect, slide: &ViewSlide, level: usize) -> TileRange {
    let (lw, lh) = slide.level_dimensions(level).unwrap_or((0, 0));
    let vps = vp.size();
    // Viewport corners, slide-0 -> level-L pixels.
    let tl = slide.to_level(level, cam.screen_to_slide((0.0, 0.0), vps));
    let br = slide.to_level(level, cam.screen_to_slide((vp.w as f64, vp.h as f64), vps));
    let x0 = tl.0.min(br.0).max(0.0);
    let x1 = tl.0.max(br.0).max(0.0);
    let y0 = tl.1.min(br.1).max(0.0);
    let y1 = tl.1.max(br.1).max(0.0);
    let max_tx = lw.div_ceil(TILE_SIZE).saturating_sub(1);
    let max_ty = lh.div_ceil(TILE_SIZE).saturating_sub(1);
    TileRange {
        tx0: ((x0 as u32) / TILE_SIZE).min(max_tx),
        tx1: ((x1 as u32) / TILE_SIZE).min(max_tx),
        ty0: ((y0 as u32) / TILE_SIZE).min(max_ty),
        ty1: ((y1 as u32) / TILE_SIZE).min(max_ty),
    }
}

/// Hint the codec-native tiles covering the level-pixel rect
/// `[from, to)` to the reader, so a remote source can start fetching them.
///
/// The conversion is what this function is for. The viewer walks a fixed
/// `TILE_SIZE` grid while `prefetch_tiles` addresses the codec's own chunks,
/// and the two grids only coincide by accident. Going through level pixels
/// keeps this correct for a 256-px SVS tile, a 1024-px chunk, and a one-row
/// TIFF strip alike.
fn hint_native_tiles(
    slide: &ViewSlide,
    level: usize,
    plane: Plane,
    c: (u32, u32),
    from: (u32, u32),
    to: (u32, u32),
) {
    let Some(info) = slide.level_info(level) else { return };
    let (tw, th) = (info.tile_width, info.tile_height);
    if tw == 0 || th == 0 || to.0 <= from.0 || to.1 <= from.1 {
        return;
    }
    let (cols, rows) = info.tile_grid();
    let col0 = from.0 / tw;
    let col1 = ((to.0 - 1) / tw).min(cols.saturating_sub(1));
    let row0 = from.1 / th;
    let row1 = ((to.1 - 1) / th).min(rows.saturating_sub(1));
    if col0 > col1 || row0 > row1 {
        return;
    }
    let tiles: Vec<(u32, u32)> = (row0..=row1)
        .flat_map(|row| (col0..=col1).map(move |col| (col, row)))
        .collect();
    slide.image().prefetch(level, &tiles, petunia::Selection::new(plane, c));
}

/// Build the NDC instance for one tile, or `None` if degenerate.
fn tile_instance(
    cam: &Camera,
    vp: ViewportRect,
    surface: (u32, u32),
    slide: &ViewSlide,
    level: usize,
    tx: u32,
    ty: u32,
) -> Option<TileInstance> {
    let (lw, lh) = slide.level_dimensions(level)?;
    let x0 = tx * TILE_SIZE;
    let y0 = ty * TILE_SIZE;
    if x0 >= lw || y0 >= lh {
        return None;
    }
    let x1 = (x0 + TILE_SIZE).min(lw);
    let y1 = (y0 + TILE_SIZE).min(lh);
    let rw = x1 - x0;
    let rh = y1 - y0;

    // The tile's slide-0 rect: the exact slide pixels its decode read, so the
    // texture lands where its content came from.
    let (sx0, sy0, sx1, sy1) = slide.slide_bounds(level, (x0, x1), (y0, y1));

    let (sw, sh) = surface;
    let tl = slide_to_ndc((sx0 as f64, sy0 as f64), cam, vp, (sw, sh));
    let br = slide_to_ndc((sx1 as f64, sy1 as f64), cam, vp, (sw, sh));
    let origin = [tl.0 as f32, tl.1 as f32];
    let size = [(br.0 - tl.0) as f32, (br.1 - tl.1) as f32];
    if size[0] == 0.0 || size[1] == 0.0 {
        return None;
    }
    Some(TileInstance {
        origin,
        size,
        uv_origin: [0.0, 0.0],
        uv_size: [rw as f32 / TILE_SIZE as f32, rh as f32 / TILE_SIZE as f32],
    })
}

/// A half-open rectangle in level-0 pixels, `(x0, y0, x1, y1)`.
type SlideBox = (u32, u32, u32, u32);

/// The level-0 pixels the viewer tile `(tx, ty)` of `level` shows, as
/// [`tile_instance`] places it.
fn tile_box(slide: &ViewSlide, level: usize, tx: u32, ty: u32) -> Option<SlideBox> {
    let (lw, lh) = slide.level_dimensions(level)?;
    let (x0, y0) = (tx * TILE_SIZE, ty * TILE_SIZE);
    if x0 >= lw || y0 >= lh {
        return None;
    }
    Some(slide.slide_bounds(level, (x0, (x0 + TILE_SIZE).min(lw)), (y0, (y0 + TILE_SIZE).min(lh))))
}

/// What is left of `rect` outside `cut`, as up to four disjoint boxes
/// appended to `out`: the bands above and below, then the sides between.
fn subtract(rect: SlideBox, cut: SlideBox, out: &mut Vec<SlideBox>) {
    let (x0, y0, x1, y1) = (rect.0.max(cut.0), rect.1.max(cut.1), rect.2.min(cut.2), rect.3.min(cut.3));
    if x0 >= x1 || y0 >= y1 {
        out.push(rect);
        return;
    }
    if rect.1 < y0 {
        out.push((rect.0, rect.1, rect.2, y0));
    }
    if y1 < rect.3 {
        out.push((rect.0, y1, rect.2, rect.3));
    }
    if rect.0 < x0 {
        out.push((rect.0, y0, x0, y1));
    }
    if x1 < rect.2 {
        out.push((x1, y0, rect.2, y1));
    }
}

/// Cut tiles of several pyramid levels down so that no place is drawn twice,
/// each place going to the finest level that has a tile there.
///
/// `tiles` holds each tile's level (0 the finest) and its box, the tiles of
/// one level not overlapping. Returns `(index into tiles, piece)`, the pieces
/// disjoint and together covering exactly what the tiles cover. A tile no
/// finer one touches comes back whole, as one piece.
fn finest_cover(tiles: &[(u8, SlideBox)]) -> Vec<(usize, SlideBox)> {
    let mut order: Vec<usize> = (0..tiles.len()).collect();
    order.sort_by_key(|&i| tiles[i].0);
    let mut out = Vec::with_capacity(tiles.len());
    // The boxes of every level finer than the one being cut.
    let mut finer: Vec<SlideBox> = Vec::new();
    let (mut left, mut next) = (Vec::new(), Vec::new());
    let mut at = 0;
    while at < order.len() {
        let level = tiles[order[at]].0;
        let first = at;
        while at < order.len() && tiles[order[at]].0 == level {
            let i = order[at];
            left.clear();
            left.push(tiles[i].1);
            for &cut in &finer {
                next.clear();
                for &rect in &left {
                    subtract(rect, cut, &mut next);
                }
                std::mem::swap(&mut left, &mut next);
                if left.is_empty() {
                    break;
                }
            }
            out.extend(left.iter().map(|&piece| (i, piece)));
            at += 1;
        }
        finer.extend(order[first..at].iter().map(|&i| tiles[i].1));
    }
    out
}

/// The draw of `piece`, a part of the tile whose box is `tile` and whose
/// whole draw is `whole`: the piece's own corners on screen, and the share of
/// the tile's texture that lies over it.
fn piece_instance(
    cam: &Camera,
    vp: ViewportRect,
    surface: (u32, u32),
    tile: SlideBox,
    whole: &TileInstance,
    piece: SlideBox,
) -> Option<TileInstance> {
    if piece == tile {
        return Some(*whole);
    }
    let tl = slide_to_ndc((piece.0 as f64, piece.1 as f64), cam, vp, surface);
    let br = slide_to_ndc((piece.2 as f64, piece.3 as f64), cam, vp, surface);
    let size = [(br.0 - tl.0) as f32, (br.1 - tl.1) as f32];
    if size[0] == 0.0 || size[1] == 0.0 {
        return None;
    }
    // Where along the tile a slide coordinate falls, 0 to 1.
    let along = |at: u32, from: u32, to: u32| (at - from) as f32 / (to - from).max(1) as f32;
    let (u0, u1) = (along(piece.0, tile.0, tile.2), along(piece.2, tile.0, tile.2));
    let (v0, v1) = (along(piece.1, tile.1, tile.3), along(piece.3, tile.1, tile.3));
    Some(TileInstance {
        origin: [tl.0 as f32, tl.1 as f32],
        size,
        uv_origin: [whole.uv_origin[0] + whole.uv_size[0] * u0, whole.uv_origin[1] + whole.uv_size[1] * v0],
        uv_size: [whole.uv_size[0] * (u1 - u0), whole.uv_size[1] * (v1 - v0)],
    })
}

/// slide-0 point -> normalized device coords over the whole surface.
fn slide_to_ndc(
    s: (f64, f64),
    cam: &Camera,
    vp: ViewportRect,
    surface: (u32, u32),
) -> (f64, f64) {
    // slide -> viewport-relative screen px.
    let scr_x = vp.w as f64 / 2.0 + (s.0 - cam.centre_slide.0) * cam.scale;
    let scr_y = vp.h as f64 / 2.0 + (s.1 - cam.centre_slide.1) * cam.scale;
    // -> window px.
    let win_x = vp.x as f64 + scr_x;
    let win_y = vp.y as f64 + scr_y;
    // -> NDC (y flipped).
    let (sw, sh) = surface;
    let ndc_x = win_x / sw as f64 * 2.0 - 1.0;
    let ndc_y = 1.0 - win_y / sh as f64 * 2.0;
    (ndc_x, ndc_y)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tiles of three pyramid levels, some missing at each, are cut so that
    /// every place a tile covers is drawn once, from the finest level with a
    /// tile there. Checked pixel by pixel on a small slide, over many
    /// choices of which tiles are cached, with a level whose tiles do not
    /// line up with the next one's.
    #[test]
    fn additive_tiles_are_cut_to_one_level_a_place() {
        const SIDE: u32 = 96;
        // Tile edge per level: 16, then 32, then 40, which cuts across both.
        let edges = [16u32, 32, 40];
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut chance = |percent: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % 100 < percent
        };
        for round in 0..200 {
            let keep = [20 + (round % 5) * 20, 50, 70];
            let mut tiles: Vec<(u8, SlideBox)> = Vec::new();
            // Coarsest first, as the draw list is built.
            for level in (0..edges.len()).rev() {
                let edge = edges[level];
                for y in (0..SIDE).step_by(edge as usize) {
                    for x in (0..SIDE).step_by(edge as usize) {
                        if chance(keep[level]) {
                            tiles.push((level as u8, (x, y, (x + edge).min(SIDE), (y + edge).min(SIDE))));
                        }
                    }
                }
            }
            let inside = |b: SlideBox, x: u32, y: u32| b.0 <= x && x < b.2 && b.1 <= y && y < b.3;
            let pieces = finest_cover(&tiles);
            for &(i, piece) in &pieces {
                let tile = tiles[i].1;
                assert!(piece.0 < piece.2 && piece.1 < piece.3, "an empty piece {piece:?}");
                assert!(tile.0 <= piece.0 && piece.2 <= tile.2 && tile.1 <= piece.1 && piece.3 <= tile.3, "{piece:?} leaves {tile:?}");
            }
            for y in 0..SIDE {
                for x in 0..SIDE {
                    let finest = tiles.iter().filter(|t| inside(t.1, x, y)).map(|t| t.0).min();
                    let drawn: Vec<u8> = pieces.iter().filter(|p| inside(p.1, x, y)).map(|p| tiles[p.0].0).collect();
                    match finest {
                        None => assert!(drawn.is_empty(), "round {round}: ({x}, {y}) drawn with no tile"),
                        Some(level) => assert_eq!(drawn, [level], "round {round}: ({x}, {y})"),
                    }
                }
            }
        }
        // A tile nothing finer touches is one piece, itself.
        let alone = [(2u8, (0, 0, 40, 40)), (0, (64, 64, 80, 80))];
        let mut whole = finest_cover(&alone);
        whole.sort();
        assert_eq!(whole, [(0, (0, 0, 40, 40)), (1, (64, 64, 80, 80))]);
    }

    /// A piece of a tile is drawn at the piece's own corners with the share
    /// of the texture over it, and the whole tile as it was.
    #[test]
    fn a_piece_takes_its_share_of_the_tile() {
        let whole = TileInstance { origin: [-1.0, 1.0], size: [1.0, -1.0], uv_origin: [0.0, 0.0], uv_size: [0.5, 1.0] };
        let cam = Camera { centre_slide: (100.0, 100.0), scale: 1.0 };
        let vp = ViewportRect { x: 0, y: 0, w: 200, h: 200 };
        let tile = (0, 0, 100, 100);
        let same = piece_instance(&cam, vp, (200, 200), tile, &whole, tile).unwrap();
        assert_eq!((same.origin, same.size, same.uv_origin, same.uv_size), (whole.origin, whole.size, whole.uv_origin, whole.uv_size));
        // The right half, lower quarter.
        let part = piece_instance(&cam, vp, (200, 200), tile, &whole, (50, 75, 100, 100)).unwrap();
        assert_eq!(part.origin, [-0.5, 0.25]);
        assert_eq!(part.size, [0.5, -0.25]);
        assert_eq!(part.uv_origin, [0.25, 0.75]);
        assert_eq!(part.uv_size, [0.25, 0.25]);
    }

    /// A file under the directory `PETUNIA_TEST_DATA` names, or `None` when the
    /// variable is unset or the file is missing, so the test skips.
    fn fixture(rel: &str) -> Option<std::path::PathBuf> {
        let path = std::path::PathBuf::from(std::env::var_os("PETUNIA_TEST_DATA")?).join(rel);
        path.exists().then_some(path)
    }

    /// Headless egui, building a `SlideState` for `rel` and running the
    /// side-panel controls, including the Z and T sliders for a multi-plane
    /// slide, through a windowless egui context.
    ///
    /// Returns the number of paint shapes, where 0 or a panic means the chrome
    /// failed to produce geometry, or `None` when the fixture is unavailable.
    fn controls_shapes(rel: &str) -> Option<usize> {
        let slide = ViewSlide::open(&fixture(rel)?.to_string_lossy()).expect("open");
        let settings = default_settings(&slide);
        let plane = slide.default_plane();
        let mut state = SlideState {
            slide,
            camera: Camera { centre_slide: (0.0, 0.0), scale: 1.0 },
            t: plane.t,
            z: plane.z,
            settings,
            fitted: false,
        };
        let ctx = egui::Context::default();
        super::super::theme::install(&ctx, None);
        let raw = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1280.0, 800.0),
            )),
            ..Default::default()
        };
        let full = ctx.run_ui(raw, |ui| {
            egui::Panel::left("controls").show_inside(ui, |ui| {
                draw_controls(ui, &mut state);
            });
        });
        Some(full.shapes.len())
    }

    #[test]
    fn chrome_renders_single_plane() {
        assert!(controls_shapes("ome-tiff/dtype_uint16.ome.tiff").is_none_or(|n| n > 0));
    }

    #[test]
    fn chrome_renders_multi_z() {
        // Z-stack (z=12): exercises the Z-slider control path.
        assert!(controls_shapes("ome-tiff/test_006.ome.tiff").is_none_or(|n| n > 0));
    }

    #[test]
    fn chrome_renders_multi_t() {
        assert!(controls_shapes("ome-tiff/test_010.ome.tiff").is_none_or(|n| n > 0));
    }

    /// The open dialog lays out and paints.
    ///
    /// Thin, but it is the only automated check available for a modal. egui
    /// panics on a malformed layout, such as a negative-width allocation in the
    /// "or" divider, and this runs the real widget tree under a real context,
    /// so such a panic fails here instead of the first time someone clicks
    /// Open.
    #[test]
    fn open_dialog_lays_out() {
        let ctx = egui::Context::default();
        super::super::theme::install(&ctx, None);
        let raw = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1280.0, 800.0),
            )),
            ..Default::default()
        };
        let mut url = String::new();
        let full = ctx.run_ui(raw, |ui| {
            egui::Modal::new(egui::Id::new("petunia-open")).show(ui.ctx(), |ui| {
                ui.set_width(360.0);
                ui.heading("Open slide");
                let _ = ui.add_sized(
                    [ui.available_width(), 30.0],
                    egui::Button::new("Browse this computer..."),
                );
                ui.horizontal(|ui| {
                    let w = (ui.available_width() - 24.0) / 2.0;
                    let (rect, _) = ui.allocate_exact_size(egui::vec2(w, 1.0), egui::Sense::hover());
                    ui.painter().hline(
                        rect.x_range(),
                        rect.center().y,
                        ui.visuals().widgets.noninteractive.bg_stroke,
                    );
                });
                let _ = ui.add_sized(
                    [ui.available_width(), 24.0],
                    egui::TextEdit::singleline(&mut url),
                );
            });
        });
        assert!(!full.shapes.is_empty(), "the dialog must paint something");
    }

    /// Every non-ASCII glyph the chrome paints is present in some loaded font.
    ///
    /// A missing one renders as tofu, which no layout or paint assertion
    /// notices, since the box has a width like any other glyph.
    #[test]
    fn chrome_glyphs_are_all_available() {
        let ctx = egui::Context::default();
        super::super::theme::install(&ctx, None);
        // Force the font set to be built before asking about coverage.
        let raw = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(400.0, 200.0),
            )),
            ..Default::default()
        };
        let _ = ctx.run_ui(raw, |_ui| {});

        let body = egui::FontId::proportional(13.0);
        let painted = format!("{PANEL_HIDE_LABEL}{PANEL_SHOW_LABEL}·×");
        for glyph in painted.chars() {
            assert!(
                ctx.fonts_mut(|f| f.has_glyph(&body, glyph)),
                "no loaded font has U+{:04X} ({glyph:?}) - it would paint as tofu",
                glyph as u32
            );
        }
    }

    /// All three embedded faces parse and resolve to real glyphs.
    ///
    /// Swapping a font file is a one-line change that cannot fail to compile
    /// and would show up only as a window full of tofu.
    #[test]
    fn all_embedded_faces_load() {
        let ctx = egui::Context::default();
        super::super::theme::install(&ctx, None);
        let raw = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(400.0, 200.0),
            )),
            ..Default::default()
        };
        let mut measured = (0.0f32, 0.0f32, 0.0f32);
        let _ = ctx.run_ui(raw, |ui| {
            let prop = ui
                .painter()
                .layout_no_wrap(
                    "petunia 0123".to_owned(),
                    egui::FontId::proportional(13.0),
                    egui::Color32::WHITE,
                )
                .size()
                .x;
            let mono = ui
                .painter()
                .layout_no_wrap(
                    "petunia 0123".to_owned(),
                    egui::FontId::monospace(13.0),
                    egui::Color32::WHITE,
                )
                .size()
                .x;
            let strong = ui
                .painter()
                .layout_no_wrap(
                    "petunia 0123".to_owned(),
                    egui::FontId::new(13.0, super::super::theme::strong_family()),
                    egui::Color32::WHITE,
                )
                .size()
                .x;
            measured = (prop, mono, strong);
        });
        let (prop, mono, strong) = measured;
        assert!(
            prop > 0.0 && mono > 0.0 && strong > 0.0,
            "all three families must lay out text"
        );
        // SemiBold is a *different face*, not the regular one re-registered:
        // egui cannot embolden, so if this ever collapses to one file the
        // headings would silently lose their weight.
        assert!(
            (strong - prop).abs() > 0.5,
            "the strong family measured the same as the body face ({strong} vs {prop}) - \
             it is probably the same file registered twice"
        );
        // Roboto is proportional and JetBrains Mono is not, so the same string
        // cannot measure the same in both - which is what proves the two
        // families are really two fonts rather than one installed twice.
        assert!(
            (prop - mono).abs() > 1.0,
            "proportional and monospace measured identically ({prop} vs {mono}) -              the families are probably the same font"
        );
    }
}
