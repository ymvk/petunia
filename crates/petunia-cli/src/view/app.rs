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
use winit::event_loop::{ActiveEventLoop, ControlFlow};
use winit::window::{Window, WindowAttributes, WindowId};

use super::camera::Camera;
use super::decode::{
    channel_norm, ChannelSetting, DecodePriority, DecodeRequest, DecodeResult, DecoderPool,
    DisplaySettings, WantedTiles,
};
use super::render::{self, CompositeInstance, CompositeRenderer, TileInstance, TileRenderer};
use super::slide::ViewSlide;
use super::startup;
use super::tiles::{DecodedTile, TileCache, TileKey, TilePayload, TILE_SIZE};

mod chrome;
mod visible;

use chrome::{loading_label, ChromeOutput};
use visible::{
    finest_cover, hint_native_tiles, piece_instance, tile_box, tile_distance, tile_instance, tile_space_centre,
    visible_tile_range, SlideBox,
};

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
    let event_loop = startup::event_loop()?;
    // On-demand redraw: the loop parks until an event. We re-arm a
    // redraw ourselves while tiles are still decoding (see `redraw`).
    event_loop.set_control_flow(ControlFlow::Wait);
    let mut app = App {
        inputs,
        cache_mb,
        font,
        logo,
        running: None,
        startup_error: None,
    };
    event_loop
        .run_app(&mut app)
        .map_err(|e| format!("event loop: {}", startup::reason(&e)))?;
    app.outcome()
}

/// A cache budget in bytes from one in MiB, never under [`MIN_CACHE_BYTES`].
///
/// A count of MiB too large to state in bytes, which on a 32-bit target is
/// 4096 or more, means the largest budget there is.
fn cache_budget_bytes(mib: usize) -> usize {
    mib.saturating_mul(1024 * 1024).max(MIN_CACHE_BYTES)
}

struct App {
    inputs: Vec<String>,
    cache_mb: usize,
    font: Option<PathBuf>,
    logo: Option<PathBuf>,
    running: Option<Running>,
    /// Why the window, the GPU device or anything else the viewer needs could
    /// not be set up.
    ///
    /// The event loop can only be asked to stop, and then returns as it does
    /// when the window is closed, so the reason waits here for
    /// [`App::outcome`] to turn it into the run's error.
    startup_error: Option<String>,
}

impl App {
    /// Take the result of setting the viewer up. `false` means there is
    /// nothing to run, and the event loop should stop.
    fn started(&mut self, result: Result<Running, String>) -> bool {
        match result {
            Ok(running) => {
                self.running = Some(running);
                true
            }
            Err(reason) => {
                self.startup_error = Some(format!("could not open the window: {reason}"));
                false
            }
        }
    }

    /// The result of the run once the event loop has returned, which is the
    /// error that kept the viewer from starting, or success.
    fn outcome(self) -> Result<(), Box<dyn std::error::Error>> {
        match self.startup_error {
            Some(reason) => Err(reason.into()),
            None => Ok(()),
        }
    }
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
        let result = startup::attempt(|| {
            Running::new(event_loop, &self.inputs, self.cache_mb, self.font.as_deref(), self.logo.as_deref())
        });
        if !self.started(result) {
            event_loop.exit();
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
                .map_err(|e| format!("create window: {}", startup::reason(&e)))?,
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
            .map_err(|e| format!("no graphics driver can draw on it: {e}"))?;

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

        // Both lists are empty when the adapter cannot draw on the surface.
        let caps = surface.get_capabilities(&adapter);
        let formats = &caps.formats;
        let (Some(&format), Some(&alpha_mode)) =
            (formats.iter().find(|f| f.is_srgb()).or(formats.first()), caps.alpha_modes.first())
        else {
            return Err("the GPU adapter cannot draw on the window".into());
        };
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::Fifo,
            desired_maximum_frame_latency: 2,
            alpha_mode,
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
            cache_budget: cache_budget_bytes(cache_mb),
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

/// One channel's draw-time calibration for the composite pipeline.
#[derive(Clone, Copy)]
struct ChannelCalib {
    active: bool,
    /// `[r, g, b, opacity]`.
    color: [f32; 4],
    /// `[window_start_norm, window_end_norm, gamma, _pad]`.
    params: [f32; 4],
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

#[cfg(test)]
mod tests;
