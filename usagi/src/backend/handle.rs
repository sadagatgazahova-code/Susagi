//! Main engine window, Vulkan draw handles, RAII render-target/shader/scissor
//! scopes, desktop (`winit` + `gilrs`) event pumping, Android (`android-activity`)
//! lifecycle + input integration, and immediate-mode tools GUI widgets.

use crate::backend::font::Font;
use crate::backend::input_state::InputBackendState;
#[cfg(target_os = "android")]
use crate::backend::input_state::TouchGamepadLayout;
use crate::backend::types::{
    BlendMode, Color, GamepadAxis, GamepadButton, GuiControl, GuiProperty, Image, KeyboardKey,
    MouseButton, Rectangle, TraceLogLevel, Vector2,
};
use crate::backend::vulkan::{
    CustomShaderBind, DrawBatchList, RenderTexture2D, ScissorRect, Shader, Texture2D, VkCore,
    VkSwapchain,
};
use std::cell::Cell;
use std::ops::{Deref, DerefMut};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

// Thread-local active blend override used by `session::begin_rt_blend` / `end_rt_blend`
// so semi-transparent draws into the offscreen Vulkan RenderTexture preserve opaque alpha
// (replaces OpenGL `rlSetBlendFactorsSeparate` + `BeginBlendMode(BLEND_CUSTOM_SEPARATE)`).
thread_local! {
    static ACTIVE_BLEND_OVERRIDE: Cell<BlendMode> = const { Cell::new(BlendMode::Alpha) };
}

pub fn begin_rt_opaque_alpha_blend() {
    ACTIVE_BLEND_OVERRIDE.with(|c| c.set(BlendMode::RtOpaqueAlpha));
}

pub fn end_rt_opaque_alpha_blend() {
    ACTIVE_BLEND_OVERRIDE.with(|c| c.set(BlendMode::Alpha));
}

#[inline]
fn current_blend_mode() -> BlendMode {
    ACTIVE_BLEND_OVERRIDE.with(|c| c.get())
}

/// Global monitor metrics updated by the active platform window (desktop or Android).
struct MonitorInfo {
    width: i32,
    height: i32,
    pos_x: i32,
    pos_y: i32,
}

static MONITOR_INFO: OnceLock<Mutex<MonitorInfo>> = OnceLock::new();

fn monitor_store() -> &'static Mutex<MonitorInfo> {
    MONITOR_INFO.get_or_init(|| {
        Mutex::new(MonitorInfo {
            width: 1920,
            height: 1080,
            pos_x: 0,
            pos_y: 0,
        })
    })
}

pub fn update_monitor_info(width: i32, height: i32, pos_x: i32, pos_y: i32) {
    if let Ok(mut m) = monitor_store().lock() {
        m.width = width.max(1);
        m.height = height.max(1);
        m.pos_x = pos_x;
        m.pos_y = pos_y;
    }
}

pub mod window_metrics {
    use super::{Vector2, monitor_store};

    pub fn get_current_monitor() -> i32 {
        0
    }

    pub fn get_monitor_width(_monitor: i32) -> i32 {
        monitor_store().lock().map(|m| m.width).unwrap_or(1920)
    }

    pub fn get_monitor_height(_monitor: i32) -> i32 {
        monitor_store().lock().map(|m| m.height).unwrap_or(1080)
    }

    pub fn get_monitor_position(_monitor: i32) -> Vector2 {
        monitor_store()
            .lock()
            .map(|m| Vector2::new(m.pos_x as f32, m.pos_y as f32))
            .unwrap_or_else(|_| Vector2::zero())
    }
}

/// Android `AndroidApp` handoff from `android_main` into `RaylibBuilder::build`.
#[cfg(target_os = "android")]
static ANDROID_APP_HANDOFF: OnceLock<Mutex<Option<android_activity::AndroidApp>>> = OnceLock::new();

#[cfg(target_os = "android")]
pub fn set_android_app(app: android_activity::AndroidApp) {
    let cell = ANDROID_APP_HANDOFF.get_or_init(|| Mutex::new(None));
    *cell.lock().unwrap() = Some(app);
}

#[cfg(target_os = "android")]
fn take_android_app() -> Option<android_activity::AndroidApp> {
    ANDROID_APP_HANDOFF
        .get()
        .and_then(|m| m.lock().ok().and_then(|mut g| g.take()))
}

/// Zero-sized render-thread token (kept for API ergonomics).
pub struct RaylibThread;

/// Dropped file list wrapper matching `launcher.rs`.
pub struct DroppedFiles {
    paths: Vec<String>,
}

impl DroppedFiles {
    pub fn paths(&self) -> &[String] {
        &self.paths
    }
}

/// Window + Vulkan engine builder.
pub struct RaylibBuilder {
    width: i32,
    height: i32,
    title: String,
    vsync: bool,
    resizable: bool,
    highdpi: bool,
    log_level: TraceLogLevel,
    headless: bool,
}

impl RaylibBuilder {
    pub fn new() -> Self {
        Self {
            width: 640,
            height: 360,
            title: "Usagi".to_string(),
            vsync: true,
            resizable: false,
            highdpi: false,
            log_level: TraceLogLevel::LOG_WARNING,
            headless: false,
        }
    }

    pub fn size(&mut self, w: i32, h: i32) -> &mut Self {
        self.width = w.max(1);
        self.height = h.max(1);
        self
    }

    pub fn title(&mut self, t: &str) -> &mut Self {
        self.title = t.to_string();
        self
    }

    pub fn vsync(&mut self) -> &mut Self {
        self.vsync = true;
        self
    }

    pub fn resizable(&mut self) -> &mut Self {
        self.resizable = true;
        self
    }

    pub fn highdpi(&mut self) -> &mut Self {
        self.highdpi = true;
        self
    }

    pub fn log_level(&mut self, level: TraceLogLevel) -> &mut Self {
        self.log_level = level;
        self
    }

    pub fn headless(&mut self) -> &mut Self {
        self.headless = true;
        self
    }

    pub fn build(&mut self) -> (RaylibHandle, RaylibThread) {
        if self.headless {
            let core = VkCore::new(None).expect("failed to initialize headless Vulkan device");
            return (
                RaylibHandle::new_headless(core, self.width as u32, self.height as u32),
                RaylibThread,
            );
        }

        #[cfg(not(any(target_os = "android", target_os = "emscripten")))]
        {
            desktop::build_desktop_handle(self)
        }

        #[cfg(target_os = "android")]
        {
            android_platform::build_android_handle(self)
        }

        #[cfg(target_os = "emscripten")]
        {
            let core = VkCore::new(None).expect("Vulkan init");
            (
                RaylibHandle::new_headless(core, self.width as u32, self.height as u32),
                RaylibThread,
            )
        }
    }
}

impl Default for RaylibBuilder {
    fn default() -> Self {
        Self::new()
    }
}

pub fn init() -> RaylibBuilder {
    RaylibBuilder::new()
}

/// Primary Vulkan Engine & Platform Window Handle.
pub struct RaylibHandle {
    pub(crate) vk_core: Arc<VkCore>,
    pub(crate) swapchain: Option<VkSwapchain>,
    pub(crate) input: InputBackendState,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) scale_dpi: f32,
    pub(crate) vsync: bool,
    pub(crate) is_fullscreen: bool,
    pub(crate) target_fps: u32,
    pub(crate) last_frame_time: Instant,
    pub(crate) frame_dt: f32,
    pub(crate) fps_accum: f32,
    pub(crate) fps_frames: i32,
    pub(crate) current_fps: i32,
    pub(crate) gui_font: Option<*const Font>,

    #[cfg(not(any(target_os = "android", target_os = "emscripten")))]
    pub(crate) desktop: Option<desktop::DesktopPlatform>,

    #[cfg(target_os = "android")]
    pub(crate) android: Option<android_platform::AndroidPlatform>,
}

impl RaylibHandle {
    fn new_headless(core: Arc<VkCore>, width: u32, height: u32) -> Self {
        Self {
            vk_core: core,
            swapchain: None,
            input: InputBackendState::default(),
            width: width.max(1),
            height: height.max(1),
            scale_dpi: 1.0,
            vsync: false,
            is_fullscreen: false,
            target_fps: 60,
            last_frame_time: Instant::now(),
            frame_dt: 1.0 / 60.0,
            fps_accum: 0.0,
            fps_frames: 0,
            current_fps: 60,
            gui_font: None,
            #[cfg(not(any(target_os = "android", target_os = "emscripten")))]
            desktop: None,
            #[cfg(target_os = "android")]
            android: None,
        }
    }

    /// Returns the name of the active Vulkan GPU device.
    pub fn vulkan_device_name(&self) -> &str {
        &self.vk_core.device_name
    }

    /// Queries the real hardware `VkPhysicalDeviceLimits::maxImageDimension2D`.
    pub fn max_texture_dimension(&self) -> i32 {
        self.vk_core.max_image_dimension_2d as i32
    }

    /// Polls platform events, updates timing/FPS, and returns true if the app
    /// should exit.
    pub fn window_should_close(&mut self) -> bool {
        // Frame pacing (when target_fps > 0 and no vsync or headless)
        if self.target_fps > 0 {
            let target = Duration::from_secs_f64(1.0 / self.target_fps as f64);
            let elapsed = self.last_frame_time.elapsed();
            if elapsed < target && !self.vsync {
                std::thread::sleep(target - elapsed);
            }
        }

        let now = Instant::now();
        let dt = (now - self.last_frame_time).as_secs_f32().clamp(0.0001, 0.25);
        self.last_frame_time = now;
        self.frame_dt = dt;
        self.fps_accum += dt;
        self.fps_frames += 1;
        if self.fps_accum >= 0.5 {
            self.current_fps = (self.fps_frames as f32 / self.fps_accum).round() as i32;
            self.fps_accum = 0.0;
            self.fps_frames = 0;
        }

        self.input.begin_frame_poll();

        #[cfg(not(any(target_os = "android", target_os = "emscripten")))]
        desktop::poll_desktop_events(self);

        #[cfg(target_os = "android")]
        android_platform::poll_android_events(self);

        self.input.should_close
    }

    #[inline]
    pub fn get_frame_time(&self) -> f32 {
        self.frame_dt
    }

    #[inline]
    pub fn get_fps(&self) -> u32 {
        self.current_fps.max(0) as u32
    }

    pub fn set_target_fps(&mut self, fps: u32) {
        self.target_fps = fps;
    }

    pub fn set_exit_key(&mut self, key: Option<KeyboardKey>) {
        self.input.exit_key = key;
    }

    #[inline]
    pub fn get_screen_width(&self) -> i32 {
        self.width as i32
    }

    #[inline]
    pub fn get_screen_height(&self) -> i32 {
        self.height as i32
    }

    #[inline]
    pub fn get_render_width(&self) -> i32 {
        self.swapchain
            .as_ref()
            .map(|sc| sc.extent.width as i32)
            .unwrap_or(self.width as i32)
    }

    #[inline]
    pub fn get_render_height(&self) -> i32 {
        self.swapchain
            .as_ref()
            .map(|sc| sc.extent.height as i32)
            .unwrap_or(self.height as i32)
    }

    #[inline]
    pub fn get_window_scale_dpi(&self) -> Vector2 {
        Vector2::new(self.scale_dpi, self.scale_dpi)
    }

    #[inline]
    pub fn is_window_focused(&self) -> bool {
        self.input.focused
    }

    pub fn set_window_size(&mut self, w: i32, h: i32) {
        self.width = w.max(1) as u32;
        self.height = h.max(1) as u32;
        #[cfg(not(any(target_os = "android", target_os = "emscripten")))]
        if let Some(d) = &self.desktop {
            let _ = d
                .window
                .request_inner_size(winit::dpi::LogicalSize::new(self.width, self.height));
        }
    }

    pub fn set_window_position(&mut self, x: i32, y: i32) {
        #[cfg(not(any(target_os = "android", target_os = "emscripten")))]
        if let Some(d) = &self.desktop {
            d.window
                .set_outer_position(winit::dpi::PhysicalPosition::new(x, y));
        }
        #[cfg(any(target_os = "android", target_os = "emscripten"))]
        let _ = (x, y);
    }

    pub fn set_window_min_size(&mut self, w: i32, h: i32) {
        #[cfg(not(any(target_os = "android", target_os = "emscripten")))]
        if let Some(d) = &self.desktop {
            d.window
                .set_min_inner_size(Some(winit::dpi::LogicalSize::new(
                    w.max(1) as u32,
                    h.max(1) as u32,
                )));
        }
        #[cfg(any(target_os = "android", target_os = "emscripten"))]
        let _ = (w, h);
    }

    pub fn maximize_window(&mut self) {
        #[cfg(not(any(target_os = "android", target_os = "emscripten")))]
        if let Some(d) = &self.desktop {
            d.window.set_maximized(true);
        }
    }

    pub fn toggle_borderless_windowed(&mut self) {
        self.is_fullscreen = !self.is_fullscreen;
        #[cfg(not(any(target_os = "android", target_os = "emscripten")))]
        if let Some(d) = &self.desktop {
            if self.is_fullscreen {
                d.window
                    .set_fullscreen(Some(winit::window::Fullscreen::Borderless(None)));
            } else {
                d.window.set_fullscreen(None);
            }
        }
    }

    pub fn toggle_fullscreen(&mut self) {
        self.toggle_borderless_windowed();
    }

    pub fn set_window_icon_rgba(&mut self, rgba: Vec<u8>, width: u32, height: u32) {
        #[cfg(not(any(target_os = "android", target_os = "emscripten")))]
        if let Some(d) = &self.desktop
            && let Ok(icon) = winit::window::Icon::from_rgba(rgba, width, height)
        {
            d.window.set_window_icon(Some(icon));
        }
        #[cfg(any(target_os = "android", target_os = "emscripten"))]
        let _ = (rgba, width, height);
    }

    pub fn set_clipboard_text(&mut self, text: &str) -> Result<(), String> {
        #[cfg(not(any(target_os = "android", target_os = "emscripten")))]
        {
            if let Ok(mut cb) = arboard::Clipboard::new() {
                cb.set_text(text.to_string())
                    .map_err(|e| format!("clipboard: {e}"))?;
            }
            Ok(())
        }
        #[cfg(any(target_os = "android", target_os = "emscripten"))]
        {
            let _ = text;
            Ok(())
        }
    }

    // ---- File drop ----
    pub fn is_file_dropped(&self) -> bool {
        !self.input.dropped_files.is_empty()
    }

    pub fn load_dropped_files(&mut self) -> DroppedFiles {
        let paths = std::mem::take(&mut self.input.dropped_files);
        DroppedFiles { paths }
    }

    // ---- Keyboard ----
    pub fn is_key_down(&self, key: KeyboardKey) -> bool {
        self.input.keys_down.contains(&key)
    }

    pub fn is_key_pressed(&self, key: KeyboardKey) -> bool {
        self.input.keys_pressed.contains(&key)
    }

    pub fn is_key_released(&self, key: KeyboardKey) -> bool {
        self.input.keys_released.contains(&key)
    }

    pub fn get_key_pressed(&mut self) -> Option<KeyboardKey> {
        self.input.key_press_queue.pop_front()
    }

    // ---- Mouse ----
    pub fn is_mouse_button_down(&self, btn: MouseButton) -> bool {
        self.input.mouse_down.contains(&btn)
    }

    pub fn is_mouse_button_pressed(&self, btn: MouseButton) -> bool {
        self.input.mouse_pressed.contains(&btn)
    }

    pub fn is_mouse_button_released(&self, btn: MouseButton) -> bool {
        self.input.mouse_released.contains(&btn)
    }

    pub fn get_mouse_position(&self) -> Vector2 {
        self.input.mouse_position()
    }

    pub fn get_mouse_delta(&self) -> Vector2 {
        self.input.mouse_delta()
    }

    pub fn get_mouse_wheel_move(&self) -> f32 {
        self.input.mouse_wheel
    }

    pub fn set_mouse_offset(&mut self, offset: Vector2) {
        self.input.mouse_offset = offset;
    }

    pub fn set_mouse_scale(&mut self, sx: f32, sy: f32) {
        self.input.mouse_scale = Vector2::new(sx, sy);
    }

    pub fn is_cursor_on_screen(&self) -> bool {
        self.input.cursor_on_screen
    }

    pub fn hide_cursor(&mut self) {
        self.input.cursor_visible = false;
        #[cfg(not(any(target_os = "android", target_os = "emscripten")))]
        if let Some(d) = &self.desktop {
            d.window.set_cursor_visible(false);
        }
    }

    pub fn show_cursor(&mut self) {
        self.input.cursor_visible = true;
        #[cfg(not(any(target_os = "android", target_os = "emscripten")))]
        if let Some(d) = &self.desktop {
            d.window.set_cursor_visible(true);
        }
    }

    // ---- Gamepad ----
    pub fn is_gamepad_available(&self, pad: i32) -> bool {
        self.input
            .gamepads
            .get(pad as usize)
            .is_some_and(|g| g.connected)
    }

    pub fn get_gamepad_name(&self, pad: i32) -> Option<String> {
        self.input
            .gamepads
            .get(pad as usize)
            .filter(|g| g.connected)
            .map(|g| g.name.clone())
    }

    pub fn is_gamepad_button_down(&self, pad: i32, btn: GamepadButton) -> bool {
        self.input
            .gamepads
            .get(pad as usize)
            .is_some_and(|g| g.connected && g.down.contains(&btn))
    }

    pub fn is_gamepad_button_pressed(&self, pad: i32, btn: GamepadButton) -> bool {
        self.input
            .gamepads
            .get(pad as usize)
            .is_some_and(|g| g.connected && g.pressed.contains(&btn))
    }

    pub fn is_gamepad_button_released(&self, pad: i32, btn: GamepadButton) -> bool {
        self.input
            .gamepads
            .get(pad as usize)
            .is_some_and(|g| g.connected && g.released.contains(&btn))
    }

    pub fn get_gamepad_axis_movement(&self, pad: i32, axis: GamepadAxis) -> f32 {
        self.input
            .gamepads
            .get(pad as usize)
            .filter(|g| g.connected)
            .and_then(|g| g.axes.get(axis as usize).copied())
            .unwrap_or(0.0)
    }

    // ---- Vulkan GPU Resources ----
    pub fn load_texture_from_image(
        &mut self,
        _thread: &RaylibThread,
        image: &Image,
    ) -> Result<Texture2D, String> {
        self.vk_core.upload_texture(image)
    }

    pub fn load_render_texture(
        &mut self,
        _thread: &RaylibThread,
        width: u32,
        height: u32,
    ) -> Result<RenderTexture2D, String> {
        self.vk_core.create_render_texture(width, height)
    }

    pub fn load_shader_from_memory(
        &mut self,
        _thread: &RaylibThread,
        vs: Option<&str>,
        fs: Option<&str>,
    ) -> Result<Shader, String> {
        let sc_rp = self.swapchain.as_ref().map(|sc| sc.render_pass);
        self.vk_core.create_shader(vs, fs, sc_rp)
    }

    // ---- Tools GUI Style ----
    pub fn gui_set_font(&mut self, font: &Font) {
        self.gui_font = Some(font as *const Font);
    }

    pub fn gui_set_style(
        &mut self,
        control: GuiControl,
        prop: impl Into<GuiProperty>,
        value: i32,
    ) {
        self.input.gui_style.set(control, prop, value);
    }

    pub fn gui_get_style(&self, control: GuiControl, prop: impl Into<GuiProperty>) -> i32 {
        self.input.gui_style.get(control, prop)
    }

    // ---- Vulkan Frame & Offscreen Drawing Scopes ----
    pub fn begin_drawing<'a>(&'a mut self, _thread: &'a RaylibThread) -> RaylibDrawHandle<'a> {
        let white_ds = self.vk_core.white_descriptor_set;
        RaylibDrawHandle {
            rl: self,
            list: DrawBatchList::new(white_ds),
            target_rt: None,
        }
    }

    pub fn begin_texture_mode<'a>(
        &'a mut self,
        _thread: &'a RaylibThread,
        rt: &'a mut RenderTexture2D,
    ) -> RaylibTextureMode<'a> {
        let white_ds = self.vk_core.white_descriptor_set;
        let rt_ptr: *mut RenderTexture2D = rt;
        RaylibTextureMode {
            inner: RaylibDrawHandle {
                rl: self,
                list: DrawBatchList::new(white_ds),
                target_rt: Some(rt_ptr),
            },
            _rt_marker: std::marker::PhantomData,
        }
    }
}

/// Active Vulkan draw pass handle (either swapchain or offscreen RT).
/// On `Drop`, submits the batched Vulkan commands to the GPU and presents (if swapchain).
pub struct RaylibDrawHandle<'a> {
    pub(crate) rl: &'a mut RaylibHandle,
    pub(crate) list: DrawBatchList,
    pub(crate) target_rt: Option<*mut RenderTexture2D>,
}

impl<'a> RaylibDrawHandle<'a> {
    /// Opens a nested offscreen Vulkan RenderTexture pass (used by `tools/mod.rs`).
    pub fn begin_texture_mode<'b>(
        &'b mut self,
        _thread: &'b RaylibThread,
        rt: &'b mut RenderTexture2D,
    ) -> RaylibTextureMode<'b> {
        let white_ds = self.rl.vk_core.white_descriptor_set;
        let rt_ptr: *mut RenderTexture2D = rt;
        RaylibTextureMode {
            inner: RaylibDrawHandle {
                rl: self.rl,
                list: DrawBatchList::new(white_ds),
                target_rt: Some(rt_ptr),
            },
            _rt_marker: std::marker::PhantomData,
        }
    }

    /// Activates a custom Vulkan SPIR-V post-process shader for subsequent draws
    /// until the returned guard drops.
    pub fn begin_shader_mode<'b>(
        &'b mut self,
        shader: &'b mut Shader,
    ) -> RaylibShaderMode<'a, 'b> {
        let swapchain_rp = if self.target_rt.is_none() {
            self.rl.swapchain.as_ref().map(|sc| sc.render_pass)
        } else {
            None
        };
        let pipeline = shader.pipeline_for_pass(swapchain_rp);
        let prev = self.list.active_custom_shader;
        self.list.active_custom_shader = Some(CustomShaderBind {
            pipeline,
            descriptor_set: shader.descriptor_set,
        });
        RaylibShaderMode {
            handle: self,
            shader,
            prev,
        }
    }

    /// Clips subsequent Vulkan draws to the given scissor rectangle.
    pub fn begin_scissor_mode<'b>(
        &'b mut self,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
    ) -> RaylibScissorMode<'a, 'b> {
        let prev = self.list.active_scissor;
        self.list.active_scissor = Some(ScissorRect {
            x,
            y,
            w: w.max(0) as u32,
            h: h.max(0) as u32,
        });
        RaylibScissorMode { handle: self, prev }
    }

    // ---- Immediate-mode UI widgets (for `usagi tools`) ----
    pub fn gui_get_style(&self, control: GuiControl, prop: impl Into<GuiProperty>) -> i32 {
        self.rl.input.gui_style.get(control, prop)
    }

    pub fn gui_set_style(
        &mut self,
        control: GuiControl,
        prop: impl Into<GuiProperty>,
        value: i32,
    ) {
        self.rl.input.gui_style.set(control, prop, value);
    }

    pub fn gui_panel(&mut self, rect: Rectangle, title: &str) {
        use crate::backend::types::{GuiControlProperty as P, GuiDefaultProperty as D};
        let bg = self
            .rl
            .input
            .gui_style
            .color(GuiControl::DEFAULT, D::BACKGROUND_COLOR);
        let border = self
            .rl
            .input
            .gui_style
            .color(GuiControl::DEFAULT, D::LINE_COLOR);
        self.draw_rectangle_rec(rect, bg);
        self.draw_rectangle_lines_ex(rect, 1.0, border);

        if !title.is_empty() {
            let hdr_h = 28.0;
            let hdr_bg = self
                .rl
                .input
                .gui_style
                .color(GuiControl::STATUSBAR, P::BASE_COLOR_NORMAL);
            let hdr_text = self
                .rl
                .input
                .gui_style
                .color(GuiControl::STATUSBAR, P::TEXT_COLOR_NORMAL);
            let hdr_rect = Rectangle::new(rect.x, rect.y, rect.width, hdr_h);
            self.draw_rectangle_rec(hdr_rect, hdr_bg);
            self.draw_rectangle_lines_ex(hdr_rect, 1.0, border);
            self.draw_gui_text(title, Vector2::new(rect.x + 8.0, rect.y + 3.0), hdr_text);
        }
    }

    pub fn gui_button(&mut self, rect: Rectangle, label: &str) -> bool {
        use crate::backend::types::GuiControlProperty as P;
        let mouse = self.rl.get_mouse_position();
        let hovered = rect.contains(mouse);
        let pressed = hovered && self.rl.is_mouse_button_down(MouseButton::MOUSE_BUTTON_LEFT);
        let clicked =
            hovered && self.rl.is_mouse_button_released(MouseButton::MOUSE_BUTTON_LEFT);

        let (bg_p, bd_p, tx_p) = if pressed {
            (
                P::BASE_COLOR_PRESSED,
                P::BORDER_COLOR_PRESSED,
                P::TEXT_COLOR_PRESSED,
            )
        } else if hovered {
            (
                P::BASE_COLOR_FOCUSED,
                P::BORDER_COLOR_FOCUSED,
                P::TEXT_COLOR_FOCUSED,
            )
        } else {
            (
                P::BASE_COLOR_NORMAL,
                P::BORDER_COLOR_NORMAL,
                P::TEXT_COLOR_NORMAL,
            )
        };
        let bg = self.rl.input.gui_style.color(GuiControl::BUTTON, bg_p);
        let bd = self.rl.input.gui_style.color(GuiControl::BUTTON, bd_p);
        let tx = self.rl.input.gui_style.color(GuiControl::BUTTON, tx_p);

        self.draw_rectangle_rec(rect, bg);
        self.draw_rectangle_lines_ex(rect, 1.0, bd);

        if let Some(font_ptr) = self.rl.gui_font {
            let font = unsafe { &*font_ptr };
            let sz = self.rl.input.gui_style.font_size;
            let sp = self.rl.input.gui_style.text_spacing;
            let m = font.measure_text(label, sz, sp);
            let x = rect.x + (rect.width - m.x) * 0.5;
            let y = rect.y + (rect.height - m.y) * 0.5;
            self.draw_text_ex(font, label, Vector2::new(x, y), sz, sp, tx);
        }
        clicked
    }

    pub fn gui_list_view_ex<'s, I, S>(
        &mut self,
        rect: Rectangle,
        items: I,
        scroll_index: &mut i32,
        active: &mut i32,
        focus: &mut i32,
    ) where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        use crate::backend::types::GuiControlProperty as P;
        let list: Vec<String> = items.into_iter().map(|s| s.as_ref().to_string()).collect();
        let bg = self
            .rl
            .input
            .gui_style
            .color(GuiControl::DEFAULT, P::BASE_COLOR_NORMAL);
        let border = self
            .rl
            .input
            .gui_style
            .color(GuiControl::DEFAULT, P::BORDER_COLOR_NORMAL);
        let accent = self
            .rl
            .input
            .gui_style
            .color(GuiControl::DEFAULT, P::BASE_COLOR_PRESSED);
        let text_col = self
            .rl
            .input
            .gui_style
            .color(GuiControl::DEFAULT, P::TEXT_COLOR_NORMAL);
        let on_accent = self
            .rl
            .input
            .gui_style
            .color(GuiControl::DEFAULT, P::TEXT_COLOR_PRESSED);

        self.draw_rectangle_rec(rect, bg);
        self.draw_rectangle_lines_ex(rect, 1.0, border);

        let item_h = 30.0f32;
        let visible = ((rect.height - 8.0) / item_h).floor().max(1.0) as i32;
        let mouse = self.rl.get_mouse_position();
        if rect.contains(mouse) {
            let wheel = self.rl.get_mouse_wheel_move();
            if wheel != 0.0 {
                *scroll_index -= wheel.signum() as i32;
            }
        }
        let max_scroll = (list.len() as i32 - visible).max(0);
        *scroll_index = (*scroll_index).clamp(0, max_scroll);
        *focus = -1;

        let start = *scroll_index as usize;
        let end = (start + visible as usize).min(list.len());
        for (row, idx) in (start..end).enumerate() {
            let row_rect = Rectangle::new(
                rect.x + 4.0,
                rect.y + 4.0 + row as f32 * item_h,
                rect.width - 8.0,
                item_h - 2.0,
            );
            let hovered = row_rect.contains(mouse);
            if hovered {
                *focus = idx as i32;
                if self.rl.is_mouse_button_pressed(MouseButton::MOUSE_BUTTON_LEFT) {
                    *active = idx as i32;
                }
            }
            let is_active = *active == idx as i32;
            if is_active {
                self.draw_rectangle_rec(row_rect, accent);
            } else if hovered {
                self.draw_rectangle_lines_ex(row_rect, 1.0, accent);
            }
            let col = if is_active { on_accent } else { text_col };
            self.draw_gui_text(&list[idx], Vector2::new(row_rect.x + 6.0, row_rect.y + 3.0), col);
        }
    }

    fn draw_gui_text(&mut self, text: &str, pos: Vector2, color: Color) {
        if let Some(font_ptr) = self.rl.gui_font {
            let font = unsafe { &*font_ptr };
            let sz = self.rl.input.gui_style.font_size;
            let sp = self.rl.input.gui_style.text_spacing;
            self.draw_text_ex(font, text, pos, sz, sp, color);
        }
    }

    /// Renders the translucent pixel-art Virtual Touch Gamepad Overlay on Android.
    #[cfg(target_os = "android")]
    fn draw_android_touch_overlay(&mut self) {
        if !self.rl.input.touch_overlay_enabled {
            return;
        }
        let sw = self.rl.width as f32;
        let sh = self.rl.height as f32;
        let layout = TouchGamepadLayout::compute(sw, sh);
        let active_btns = self.rl.input.virtual_buttons_down.clone();
        let pause_down = self.rl.input.virtual_pause_down;

        let base_fill = Color::new(255, 255, 255, 42);
        let active_fill = Color::new(255, 119, 168, 125);
        let ring_col = Color::new(255, 255, 255, 95);

        // D-pad base circle + cross arms
        let dc = layout.dpad_center;
        let dr = layout.dpad_radius;
        let arm_w = dr * 0.62;
        self.draw_circle(dc.x as i32, dc.y as i32, dr, Color::new(15, 18, 28, 70));
        self.draw_ring(dc, dr - 2.5, dr, 0.0, 360.0, 32, ring_col);

        let left_c = if active_btns.contains(&GamepadButton::GAMEPAD_BUTTON_LEFT_FACE_LEFT) {
            active_fill
        } else {
            base_fill
        };
        let right_c = if active_btns.contains(&GamepadButton::GAMEPAD_BUTTON_LEFT_FACE_RIGHT) {
            active_fill
        } else {
            base_fill
        };
        let up_c = if active_btns.contains(&GamepadButton::GAMEPAD_BUTTON_LEFT_FACE_UP) {
            active_fill
        } else {
            base_fill
        };
        let down_c = if active_btns.contains(&GamepadButton::GAMEPAD_BUTTON_LEFT_FACE_DOWN) {
            active_fill
        } else {
            base_fill
        };

        self.draw_rectangle_rec(
            Rectangle::new(dc.x - dr * 0.92, dc.y - arm_w * 0.5, dr * 0.65, arm_w),
            left_c,
        );
        self.draw_rectangle_rec(
            Rectangle::new(dc.x + dr * 0.27, dc.y - arm_w * 0.5, dr * 0.65, arm_w),
            right_c,
        );
        self.draw_rectangle_rec(
            Rectangle::new(dc.x - arm_w * 0.5, dc.y - dr * 0.92, arm_w, dr * 0.65),
            up_c,
        );
        self.draw_rectangle_rec(
            Rectangle::new(dc.x - arm_w * 0.5, dc.y + dr * 0.27, arm_w, dr * 0.65),
            down_c,
        );

        // Action buttons (BTN1, BTN2, BTN3)
        let draw_btn = |this: &mut Self, center: Vector2, btn: GamepadButton| {
            let down = active_btns.contains(&btn);
            let fill = if down { active_fill } else { base_fill };
            this.draw_circle(center.x as i32, center.y as i32, layout.btn_radius, fill);
            this.draw_ring(
                center,
                layout.btn_radius - 2.5,
                layout.btn_radius,
                0.0,
                360.0,
                24,
                ring_col,
            );
        };
        draw_btn(self, layout.btn1_center, GamepadButton::GAMEPAD_BUTTON_RIGHT_FACE_DOWN);
        draw_btn(self, layout.btn2_center, GamepadButton::GAMEPAD_BUTTON_RIGHT_FACE_RIGHT);
        draw_btn(self, layout.btn3_center, GamepadButton::GAMEPAD_BUTTON_RIGHT_FACE_LEFT);

        // Pause button (top-right, two vertical bars)
        let pr = layout.pause_rect;
        self.draw_rectangle_rec(pr, if pause_down { active_fill } else { base_fill });
        self.draw_rectangle_lines_ex(pr, 2.0, ring_col);
        let bw = pr.width * 0.14;
        let bh = pr.height * 0.52;
        let by = pr.y + (pr.height - bh) * 0.5;
        self.draw_rectangle_rec(
            Rectangle::new(pr.x + pr.width * 0.32, by, bw, bh),
            Color::new(255, 255, 255, 190),
        );
        self.draw_rectangle_rec(
            Rectangle::new(pr.x + pr.width * 0.56, by, bw, bh),
            Color::new(255, 255, 255, 190),
        );
    }
}

impl Drop for RaylibDrawHandle<'_> {
    fn drop(&mut self) {
        if let Some(rt_ptr) = self.target_rt {
            let rt = unsafe { &*rt_ptr };
            if let Err(e) = self.rl.vk_core.submit_offscreen(rt, &self.list) {
                crate::msg::err!("vulkan offscreen submit error: {e}");
            }
        } else {
            #[cfg(target_os = "android")]
            self.draw_android_touch_overlay();

            let w = self.rl.width;
            let h = self.rl.height;
            if let Some(sc) = self.rl.swapchain.as_mut()
                && let Err(e) = sc.submit_and_present(&self.list, w, h)
            {
                crate::msg::err!("vulkan present error: {e}");
            }
        }
    }
}

impl Deref for RaylibDrawHandle<'_> {
    type Target = RaylibHandle;
    fn deref(&self) -> &Self::Target {
        self.rl
    }
}

/// Scoped offscreen RenderTexture2D draw handle.
pub struct RaylibTextureMode<'a> {
    inner: RaylibDrawHandle<'a>,
    _rt_marker: std::marker::PhantomData<&'a mut RenderTexture2D>,
}

impl<'a> Deref for RaylibTextureMode<'a> {
    type Target = RaylibDrawHandle<'a>;
    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl DerefMut for RaylibTextureMode<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.inner
    }
}

/// Scoped custom Vulkan shader mode guard.
pub struct RaylibShaderMode<'a, 'b> {
    handle: &'b mut RaylibDrawHandle<'a>,
    shader: &'b mut Shader,
    prev: Option<CustomShaderBind>,
}

impl Drop for RaylibShaderMode<'_, '_> {
    fn drop(&mut self) {
        self.handle.list.active_custom_shader = self.prev;
    }
}

/// Scoped Vulkan scissor-clipping mode guard.
pub struct RaylibScissorMode<'a, 'b> {
    handle: &'b mut RaylibDrawHandle<'a>,
    prev: Option<ScissorRect>,
}

impl<'a> Deref for RaylibScissorMode<'a, '_> {
    type Target = RaylibDrawHandle<'a>;
    fn deref(&self) -> &Self::Target {
        self.handle
    }
}

impl DerefMut for RaylibScissorMode<'_, '_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.handle
    }
}

impl Drop for RaylibScissorMode<'_, '_> {
    fn drop(&mut self) {
        self.handle.list.active_scissor = self.prev;
    }
}

/// Core 2D drawing trait implemented across draw handles, texture modes, shader
/// modes, and scissor modes.
pub trait RaylibDraw {
    fn clear_background(&mut self, color: Color);
    fn draw_pixel(&mut self, x: i32, y: i32, color: Color);
    fn draw_line(&mut self, x1: i32, y1: i32, x2: i32, y2: i32, color: Color);
    fn draw_line_ex(&mut self, start: Vector2, end: Vector2, thick: f32, color: Color);
    fn draw_rectangle(&mut self, x: i32, y: i32, w: i32, h: i32, color: Color);
    fn draw_rectangle_rec(&mut self, rec: Rectangle, color: Color);
    fn draw_rectangle_lines_ex(&mut self, rec: Rectangle, thick: f32, color: Color);
    fn draw_circle(&mut self, cx: i32, cy: i32, radius: f32, color: Color);
    fn draw_circle_lines(&mut self, cx: i32, cy: i32, radius: f32, color: Color);
    #[allow(clippy::too_many_arguments)]
    fn draw_ring(
        &mut self,
        center: Vector2,
        inner_r: f32,
        outer_r: f32,
        start_angle: f32,
        end_angle: f32,
        segments: i32,
        color: Color,
    );
    fn draw_triangle(&mut self, v1: Vector2, v2: Vector2, v3: Vector2, color: Color);
    fn draw_triangle_lines(&mut self, v1: Vector2, v2: Vector2, v3: Vector2, color: Color);
    fn draw_texture_rec(
        &mut self,
        tex: &Texture2D,
        source: Rectangle,
        position: Vector2,
        tint: Color,
    );
    fn draw_texture_ex(
        &mut self,
        tex: &Texture2D,
        position: Vector2,
        rotation: f32,
        scale: f32,
        tint: Color,
    );
    fn draw_texture_pro(
        &mut self,
        tex: &Texture2D,
        source: Rectangle,
        dest: Rectangle,
        origin: Vector2,
        rotation: f32,
        tint: Color,
    );
    fn draw_text_ex(
        &mut self,
        font: &Font,
        text: &str,
        position: Vector2,
        font_size: f32,
        spacing: f32,
        tint: Color,
    );
    #[allow(clippy::too_many_arguments)]
    fn draw_text_pro(
        &mut self,
        font: &Font,
        text: &str,
        position: Vector2,
        origin: Vector2,
        rotation: f32,
        font_size: f32,
        spacing: f32,
        tint: Color,
    );
}

impl RaylibDraw for RaylibDrawHandle<'_> {
    fn clear_background(&mut self, color: Color) {
        self.list.clear(color);
    }

    fn draw_pixel(&mut self, x: i32, y: i32, color: Color) {
        self.list.active_blend = current_blend_mode();
        self.list.push_rect(x as f32, y as f32, 1.0, 1.0, color);
    }

    fn draw_line(&mut self, x1: i32, y1: i32, x2: i32, y2: i32, color: Color) {
        self.draw_line_ex(
            Vector2::new(x1 as f32 + 0.5, y1 as f32 + 0.5),
            Vector2::new(x2 as f32 + 0.5, y2 as f32 + 0.5),
            1.0,
            color,
        );
    }

    fn draw_line_ex(&mut self, start: Vector2, end: Vector2, thick: f32, color: Color) {
        self.list.active_blend = current_blend_mode();
        self.list.push_line_ex(start, end, thick, color);
    }

    fn draw_rectangle(&mut self, x: i32, y: i32, w: i32, h: i32, color: Color) {
        self.list.active_blend = current_blend_mode();
        self.list
            .push_rect(x as f32, y as f32, w as f32, h as f32, color);
    }

    fn draw_rectangle_rec(&mut self, rec: Rectangle, color: Color) {
        self.list.active_blend = current_blend_mode();
        self.list
            .push_rect(rec.x, rec.y, rec.width, rec.height, color);
    }

    fn draw_rectangle_lines_ex(&mut self, rec: Rectangle, thick: f32, color: Color) {
        self.list.active_blend = current_blend_mode();
        let t = thick.max(0.0).min(rec.width * 0.5).min(rec.height * 0.5);
        if t <= 0.0 || rec.width <= 0.0 || rec.height <= 0.0 {
            return;
        }
        // Top, bottom, left, right strips
        self.list.push_rect(rec.x, rec.y, rec.width, t, color);
        self.list
            .push_rect(rec.x, rec.y + rec.height - t, rec.width, t, color);
        self.list
            .push_rect(rec.x, rec.y + t, t, (rec.height - 2.0 * t).max(0.0), color);
        self.list.push_rect(
            rec.x + rec.width - t,
            rec.y + t,
            t,
            (rec.height - 2.0 * t).max(0.0),
            color,
        );
    }

    fn draw_circle(&mut self, cx: i32, cy: i32, radius: f32, color: Color) {
        self.list.active_blend = current_blend_mode();
        self.list
            .push_circle(cx as f32, cy as f32, radius, color);
    }

    fn draw_circle_lines(&mut self, cx: i32, cy: i32, radius: f32, color: Color) {
        self.list.active_blend = current_blend_mode();
        self.list.push_ring(
            Vector2::new(cx as f32, cy as f32),
            (radius - 1.0).max(0.0),
            radius,
            0.0,
            360.0,
            ((radius * 2.0).clamp(16.0, 72.0)) as i32,
            color,
        );
    }

    fn draw_ring(
        &mut self,
        center: Vector2,
        inner_r: f32,
        outer_r: f32,
        start_angle: f32,
        end_angle: f32,
        segments: i32,
        color: Color,
    ) {
        self.list.active_blend = current_blend_mode();
        self.list
            .push_ring(center, inner_r, outer_r, start_angle, end_angle, segments, color);
    }

    fn draw_triangle(&mut self, v1: Vector2, v2: Vector2, v3: Vector2, color: Color) {
        self.list.active_blend = current_blend_mode();
        self.list.push_triangle(v1, v2, v3, color);
    }

    fn draw_triangle_lines(&mut self, v1: Vector2, v2: Vector2, v3: Vector2, color: Color) {
        self.list.active_blend = current_blend_mode();
        self.list.push_line_ex(v1, v2, 1.0, color);
        self.list.push_line_ex(v2, v3, 1.0, color);
        self.list.push_line_ex(v3, v1, 1.0, color);
    }

    fn draw_texture_rec(
        &mut self,
        tex: &Texture2D,
        source: Rectangle,
        position: Vector2,
        tint: Color,
    ) {
        let dest = Rectangle::new(
            position.x,
            position.y,
            source.width.abs(),
            source.height.abs(),
        );
        self.draw_texture_pro(tex, source, dest, Vector2::zero(), 0.0, tint);
    }

    fn draw_texture_ex(
        &mut self,
        tex: &Texture2D,
        position: Vector2,
        rotation: f32,
        scale: f32,
        tint: Color,
    ) {
        let w = tex.width as f32;
        let h = tex.height as f32;
        self.draw_texture_pro(
            tex,
            Rectangle::new(0.0, 0.0, w, h),
            Rectangle::new(position.x, position.y, w * scale, h * scale),
            Vector2::zero(),
            rotation,
            tint,
        );
    }

    fn draw_texture_pro(
        &mut self,
        tex: &Texture2D,
        source: Rectangle,
        dest: Rectangle,
        origin: Vector2,
        rotation: f32,
        tint: Color,
    ) {
        self.list.active_blend = current_blend_mode();
        self.list
            .push_texture_pro(tex, source, dest, origin, rotation, tint);
    }

    fn draw_text_ex(
        &mut self,
        font: &Font,
        text: &str,
        position: Vector2,
        font_size: f32,
        spacing: f32,
        tint: Color,
    ) {
        self.list.active_blend = current_blend_mode();
        font.draw_into_batch(
            &mut self.list,
            text,
            position,
            Vector2::zero(),
            0.0,
            font_size,
            spacing,
            tint,
        );
    }

    fn draw_text_pro(
        &mut self,
        font: &Font,
        text: &str,
        position: Vector2,
        origin: Vector2,
        rotation: f32,
        font_size: f32,
        spacing: f32,
        tint: Color,
    ) {
        self.list.active_blend = current_blend_mode();
        font.draw_into_batch(
            &mut self.list,
            text,
            position,
            origin,
            rotation,
            font_size,
            spacing,
            tint,
        );
    }
}

impl RaylibDraw for RaylibTextureMode<'_> {
    fn clear_background(&mut self, color: Color) {
        self.inner.clear_background(color);
    }
    fn draw_pixel(&mut self, x: i32, y: i32, color: Color) {
        self.inner.draw_pixel(x, y, color);
    }
    fn draw_line(&mut self, x1: i32, y1: i32, x2: i32, y2: i32, color: Color) {
        self.inner.draw_line(x1, y1, x2, y2, color);
    }
    fn draw_line_ex(&mut self, start: Vector2, end: Vector2, thick: f32, color: Color) {
        self.inner.draw_line_ex(start, end, thick, color);
    }
    fn draw_rectangle(&mut self, x: i32, y: i32, w: i32, h: i32, color: Color) {
        self.inner.draw_rectangle(x, y, w, h, color);
    }
    fn draw_rectangle_rec(&mut self, rec: Rectangle, color: Color) {
        self.inner.draw_rectangle_rec(rec, color);
    }
    fn draw_rectangle_lines_ex(&mut self, rec: Rectangle, thick: f32, color: Color) {
        self.inner.draw_rectangle_lines_ex(rec, thick, color);
    }
    fn draw_circle(&mut self, cx: i32, cy: i32, radius: f32, color: Color) {
        self.inner.draw_circle(cx, cy, radius, color);
    }
    fn draw_circle_lines(&mut self, cx: i32, cy: i32, radius: f32, color: Color) {
        self.inner.draw_circle_lines(cx, cy, radius, color);
    }
    fn draw_ring(
        &mut self,
        center: Vector2,
        inner_r: f32,
        outer_r: f32,
        start_angle: f32,
        end_angle: f32,
        segments: i32,
        color: Color,
    ) {
        self.inner
            .draw_ring(center, inner_r, outer_r, start_angle, end_angle, segments, color);
    }
    fn draw_triangle(&mut self, v1: Vector2, v2: Vector2, v3: Vector2, color: Color) {
        self.inner.draw_triangle(v1, v2, v3, color);
    }
    fn draw_triangle_lines(&mut self, v1: Vector2, v2: Vector2, v3: Vector2, color: Color) {
        self.inner.draw_triangle_lines(v1, v2, v3, color);
    }
    fn draw_texture_rec(
        &mut self,
        tex: &Texture2D,
        source: Rectangle,
        position: Vector2,
        tint: Color,
    ) {
        self.inner.draw_texture_rec(tex, source, position, tint);
    }
    fn draw_texture_ex(
        &mut self,
        tex: &Texture2D,
        position: Vector2,
        rotation: f32,
        scale: f32,
        tint: Color,
    ) {
        self.inner
            .draw_texture_ex(tex, position, rotation, scale, tint);
    }
    fn draw_texture_pro(
        &mut self,
        tex: &Texture2D,
        source: Rectangle,
        dest: Rectangle,
        origin: Vector2,
        rotation: f32,
        tint: Color,
    ) {
        self.inner
            .draw_texture_pro(tex, source, dest, origin, rotation, tint);
    }
    fn draw_text_ex(
        &mut self,
        font: &Font,
        text: &str,
        position: Vector2,
        font_size: f32,
        spacing: f32,
        tint: Color,
    ) {
        self.inner
            .draw_text_ex(font, text, position, font_size, spacing, tint);
    }
    fn draw_text_pro(
        &mut self,
        font: &Font,
        text: &str,
        position: Vector2,
        origin: Vector2,
        rotation: f32,
        font_size: f32,
        spacing: f32,
        tint: Color,
    ) {
        self.inner.draw_text_pro(
            font,
            text,
            position,
            origin,
            rotation,
            font_size,
            spacing,
            tint,
        );
    }
}

impl RaylibDraw for RaylibShaderMode<'_, '_> {
    fn clear_background(&mut self, color: Color) {
        self.handle.clear_background(color);
    }
    fn draw_pixel(&mut self, x: i32, y: i32, color: Color) {
        self.handle.draw_pixel(x, y, color);
    }
    fn draw_line(&mut self, x1: i32, y1: i32, x2: i32, y2: i32, color: Color) {
        self.handle.draw_line(x1, y1, x2, y2, color);
    }
    fn draw_line_ex(&mut self, start: Vector2, end: Vector2, thick: f32, color: Color) {
        self.handle.draw_line_ex(start, end, thick, color);
    }
    fn draw_rectangle(&mut self, x: i32, y: i32, w: i32, h: i32, color: Color) {
        self.handle.draw_rectangle(x, y, w, h, color);
    }
    fn draw_rectangle_rec(&mut self, rec: Rectangle, color: Color) {
        self.handle.draw_rectangle_rec(rec, color);
    }
    fn draw_rectangle_lines_ex(&mut self, rec: Rectangle, thick: f32, color: Color) {
        self.handle.draw_rectangle_lines_ex(rec, thick, color);
    }
    fn draw_circle(&mut self, cx: i32, cy: i32, radius: f32, color: Color) {
        self.handle.draw_circle(cx, cy, radius, color);
    }
    fn draw_circle_lines(&mut self, cx: i32, cy: i32, radius: f32, color: Color) {
        self.handle.draw_circle_lines(cx, cy, radius, color);
    }
    fn draw_ring(
        &mut self,
        center: Vector2,
        inner_r: f32,
        outer_r: f32,
        start_angle: f32,
        end_angle: f32,
        segments: i32,
        color: Color,
    ) {
        self.handle
            .draw_ring(center, inner_r, outer_r, start_angle, end_angle, segments, color);
    }
    fn draw_triangle(&mut self, v1: Vector2, v2: Vector2, v3: Vector2, color: Color) {
        self.handle.draw_triangle(v1, v2, v3, color);
    }
    fn draw_triangle_lines(&mut self, v1: Vector2, v2: Vector2, v3: Vector2, color: Color) {
        self.handle.draw_triangle_lines(v1, v2, v3, color);
    }
    fn draw_texture_rec(
        &mut self,
        tex: &Texture2D,
        source: Rectangle,
        position: Vector2,
        tint: Color,
    ) {
        self.shader
            .bind_sampled_view(tex.view, self.handle.rl.vk_core.sampler_nearest);
        self.handle.draw_texture_rec(tex, source, position, tint);
    }
    fn draw_texture_ex(
        &mut self,
        tex: &Texture2D,
        position: Vector2,
        rotation: f32,
        scale: f32,
        tint: Color,
    ) {
        self.shader
            .bind_sampled_view(tex.view, self.handle.rl.vk_core.sampler_nearest);
        self.handle
            .draw_texture_ex(tex, position, rotation, scale, tint);
    }
    fn draw_texture_pro(
        &mut self,
        tex: &Texture2D,
        source: Rectangle,
        dest: Rectangle,
        origin: Vector2,
        rotation: f32,
        tint: Color,
    ) {
        // Bind the sampled RenderTexture2D image view into the custom shader's binding 0!
        self.shader
            .bind_sampled_view(tex.view, self.handle.rl.vk_core.sampler_nearest);
        self.handle
            .draw_texture_pro(tex, source, dest, origin, rotation, tint);
    }
    fn draw_text_ex(
        &mut self,
        font: &Font,
        text: &str,
        position: Vector2,
        font_size: f32,
        spacing: f32,
        tint: Color,
    ) {
        self.handle
            .draw_text_ex(font, text, position, font_size, spacing, tint);
    }
    fn draw_text_pro(
        &mut self,
        font: &Font,
        text: &str,
        position: Vector2,
        origin: Vector2,
        rotation: f32,
        font_size: f32,
        spacing: f32,
        tint: Color,
    ) {
        self.handle.draw_text_pro(
            font,
            text,
            position,
            origin,
            rotation,
            font_size,
            spacing,
            tint,
        );
    }
}

impl RaylibDraw for RaylibScissorMode<'_, '_> {
    fn clear_background(&mut self, color: Color) {
        self.handle.clear_background(color);
    }
    fn draw_pixel(&mut self, x: i32, y: i32, color: Color) {
        self.handle.draw_pixel(x, y, color);
    }
    fn draw_line(&mut self, x1: i32, y1: i32, x2: i32, y2: i32, color: Color) {
        self.handle.draw_line(x1, y1, x2, y2, color);
    }
    fn draw_line_ex(&mut self, start: Vector2, end: Vector2, thick: f32, color: Color) {
        self.handle.draw_line_ex(start, end, thick, color);
    }
    fn draw_rectangle(&mut self, x: i32, y: i32, w: i32, h: i32, color: Color) {
        self.handle.draw_rectangle(x, y, w, h, color);
    }
    fn draw_rectangle_rec(&mut self, rec: Rectangle, color: Color) {
        self.handle.draw_rectangle_rec(rec, color);
    }
    fn draw_rectangle_lines_ex(&mut self, rec: Rectangle, thick: f32, color: Color) {
        self.handle.draw_rectangle_lines_ex(rec, thick, color);
    }
    fn draw_circle(&mut self, cx: i32, cy: i32, radius: f32, color: Color) {
        self.handle.draw_circle(cx, cy, radius, color);
    }
    fn draw_circle_lines(&mut self, cx: i32, cy: i32, radius: f32, color: Color) {
        self.handle.draw_circle_lines(cx, cy, radius, color);
    }
    fn draw_ring(
        &mut self,
        center: Vector2,
        inner_r: f32,
        outer_r: f32,
        start_angle: f32,
        end_angle: f32,
        segments: i32,
        color: Color,
    ) {
        self.handle
            .draw_ring(center, inner_r, outer_r, start_angle, end_angle, segments, color);
    }
    fn draw_triangle(&mut self, v1: Vector2, v2: Vector2, v3: Vector2, color: Color) {
        self.handle.draw_triangle(v1, v2, v3, color);
    }
    fn draw_triangle_lines(&mut self, v1: Vector2, v2: Vector2, v3: Vector2, color: Color) {
        self.handle.draw_triangle_lines(v1, v2, v3, color);
    }
    fn draw_texture_rec(
        &mut self,
        tex: &Texture2D,
        source: Rectangle,
        position: Vector2,
        tint: Color,
    ) {
        self.handle.draw_texture_rec(tex, source, position, tint);
    }
    fn draw_texture_ex(
        &mut self,
        tex: &Texture2D,
        position: Vector2,
        rotation: f32,
        scale: f32,
        tint: Color,
    ) {
        self.handle
            .draw_texture_ex(tex, position, rotation, scale, tint);
    }
    fn draw_texture_pro(
        &mut self,
        tex: &Texture2D,
        source: Rectangle,
        dest: Rectangle,
        origin: Vector2,
        rotation: f32,
        tint: Color,
    ) {
        self.handle
            .draw_texture_pro(tex, source, dest, origin, rotation, tint);
    }
    fn draw_text_ex(
        &mut self,
        font: &Font,
        text: &str,
        position: Vector2,
        font_size: f32,
        spacing: f32,
        tint: Color,
    ) {
        self.handle
            .draw_text_ex(font, text, position, font_size, spacing, tint);
    }
    fn draw_text_pro(
        &mut self,
        font: &Font,
        text: &str,
        position: Vector2,
        origin: Vector2,
        rotation: f32,
        font_size: f32,
        spacing: f32,
        tint: Color,
    ) {
        self.handle.draw_text_pro(
            font,
            text,
            position,
            origin,
            rotation,
            font_size,
            spacing,
            tint,
        );
    }
}

// ============================================================================
// Desktop Platform Backend: winit 0.30 + gilrs + Vulkan Swapchain
// ============================================================================
#[cfg(not(any(target_os = "android", target_os = "emscripten")))]
mod desktop {
    use super::*;
    use crate::backend::input_state::{
        MAX_GAMEPADS, map_gilrs_axis, map_gilrs_button, map_winit_keycode,
    };
    use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
    use std::collections::HashMap;
    use winit::application::ApplicationHandler;
    use winit::event::{ElementState, MouseButton as WMouse, MouseScrollDelta, WindowEvent};
    use winit::event_loop::{ActiveEventLoop, EventLoop};
    use winit::keyboard::PhysicalKey;
    use winit::platform::pump_events::EventLoopExtPumpEvents;
    use winit::window::{Window, WindowAttributes, WindowId};

    pub struct DesktopPlatform {
        pub event_loop: EventLoop<()>,
        pub window: Arc<Window>,
        pub gilrs: Option<gilrs::Gilrs>,
        pub pad_slots: HashMap<gilrs::GamepadId, usize>,
    }

    struct InitApp {
        attrs: WindowAttributes,
        window: Option<Arc<Window>>,
    }

    impl ApplicationHandler for InitApp {
        fn resumed(&mut self, event_loop: &ActiveEventLoop) {
            if self.window.is_none()
                && let Ok(w) = event_loop.create_window(self.attrs.clone())
            {
                self.window = Some(Arc::new(w));
            }
        }
        fn window_event(&mut self, _: &ActiveEventLoop, _: WindowId, _: WindowEvent) {}
    }

    struct PumpApp<'a> {
        input: &'a mut InputBackendState,
        resized: Option<(u32, u32)>,
        scale_dpi: &'a mut f32,
    }

    impl ApplicationHandler for PumpApp<'_> {
        fn resumed(&mut self, _event_loop: &ActiveEventLoop) {}

        fn window_event(
            &mut self,
            _event_loop: &ActiveEventLoop,
            _window_id: WindowId,
            event: WindowEvent,
        ) {
            match event {
                WindowEvent::CloseRequested => {
                    self.input.should_close = true;
                }
                WindowEvent::Resized(size) => {
                    if size.width > 0 && size.height > 0 {
                        self.resized = Some((size.width, size.height));
                    }
                }
                WindowEvent::ScaleFactorChanged { scale_factor, .. } => {
                    *self.scale_dpi = scale_factor as f32;
                }
                WindowEvent::Focused(f) => {
                    self.input.focused = f;
                }
                WindowEvent::CursorEntered { .. } => {
                    self.input.cursor_on_screen = true;
                }
                WindowEvent::CursorLeft { .. } => {
                    self.input.cursor_on_screen = false;
                }
                WindowEvent::CursorMoved { position, .. } => {
                    self.input.raw_mouse_pos =
                        Vector2::new(position.x as f32, position.y as f32);
                }
                WindowEvent::MouseWheel { delta, .. } => {
                    let y = match delta {
                        MouseScrollDelta::LineDelta(_, y) => y,
                        MouseScrollDelta::PixelDelta(pos) => pos.y as f32 / 32.0,
                    };
                    self.input.mouse_wheel += y;
                }
                WindowEvent::MouseInput { state, button, .. } => {
                    let mb = match button {
                        WMouse::Left => Some(MouseButton::MOUSE_BUTTON_LEFT),
                        WMouse::Right => Some(MouseButton::MOUSE_BUTTON_RIGHT),
                        WMouse::Middle => Some(MouseButton::MOUSE_BUTTON_MIDDLE),
                        _ => None,
                    };
                    if let Some(b) = mb {
                        match state {
                            ElementState::Pressed => self.input.on_mouse_button_down(b),
                            ElementState::Released => self.input.on_mouse_button_up(b),
                        }
                    }
                }
                WindowEvent::KeyboardInput { event, .. } => {
                    if let PhysicalKey::Code(code) = event.physical_key
                        && let Some(k) = map_winit_keycode(code)
                    {
                        match event.state {
                            ElementState::Pressed => {
                                if !event.repeat {
                                    self.input.on_key_down(k);
                                }
                            }
                            ElementState::Released => self.input.on_key_up(k),
                        }
                    }
                }
                WindowEvent::DroppedFile(path) => {
                    if let Some(s) = path.to_str() {
                        self.input.dropped_files.push(s.to_string());
                    }
                }
                _ => {}
            }
        }
    }

    pub fn build_desktop_handle(builder: &RaylibBuilder) -> (RaylibHandle, RaylibThread) {
        let mut event_loop = EventLoop::new().expect("failed to create winit EventLoop");
        let attrs = Window::default_attributes()
            .with_title(builder.title.clone())
            .with_inner_size(winit::dpi::LogicalSize::new(
                builder.width as u32,
                builder.height as u32,
            ))
            .with_resizable(builder.resizable);

        let mut init_app = InitApp {
            attrs,
            window: None,
        };
        let _ = event_loop.pump_app_events(Some(Duration::ZERO), &mut init_app);
        let window = init_app
            .window
            .expect("winit failed to create desktop window");

        if let Some(mon) = window
            .current_monitor()
            .or_else(|| window.primary_monitor())
        {
            let size = mon.size();
            let pos = mon.position();
            update_monitor_info(size.width as i32, size.height as i32, pos.x, pos.y);
        }

        let inner = window.inner_size();
        let scale_dpi = window.scale_factor() as f32;
        let dh = window
            .display_handle()
            .expect("window display handle")
            .as_raw();
        let wh = window
            .window_handle()
            .expect("window raw handle")
            .as_raw();

        let core = VkCore::new(Some(dh)).expect("failed to initialize Vulkan device");
        let swapchain = VkSwapchain::new(
            Arc::clone(&core),
            dh,
            wh,
            inner.width.max(1),
            inner.height.max(1),
            builder.vsync,
        )
        .expect("failed to create Vulkan swapchain");

        let gilrs = gilrs::Gilrs::new().ok();
        let mut pad_slots = HashMap::new();
        let mut input = InputBackendState::default();
        if let Some(g) = &gilrs {
            for (id, pad) in g.gamepads() {
                if pad.is_connected() && pad_slots.len() < MAX_GAMEPADS {
                    let slot = pad_slots.len();
                    pad_slots.insert(id, slot);
                    input.gamepads[slot].connected = true;
                    input.gamepads[slot].name = pad.name().to_string();
                }
            }
        }

        let handle = RaylibHandle {
            vk_core: core,
            swapchain: Some(swapchain),
            input,
            width: inner.width.max(1),
            height: inner.height.max(1),
            scale_dpi,
            vsync: builder.vsync,
            is_fullscreen: false,
            target_fps: 60,
            last_frame_time: Instant::now(),
            frame_dt: 1.0 / 60.0,
            fps_accum: 0.0,
            fps_frames: 0,
            current_fps: 60,
            gui_font: None,
            desktop: Some(DesktopPlatform {
                event_loop,
                window,
                gilrs,
                pad_slots,
            }),
        };
        (handle, RaylibThread)
    }

    pub fn poll_desktop_events(handle: &mut RaylibHandle) {
        let Some(mut desk) = handle.desktop.take() else {
            return;
        };

        let mut pump = PumpApp {
            input: &mut handle.input,
            resized: None,
            scale_dpi: &mut handle.scale_dpi,
        };
        let _ = desk
            .event_loop
            .pump_app_events(Some(Duration::ZERO), &mut pump);

        if let Some((w, h)) = pump.resized {
            handle.width = w;
            handle.height = h;
            if let Some(sc) = handle.swapchain.as_mut() {
                let _ = sc.recreate(w, h);
            }
        }

        // Poll connected gamepads via gilrs
        if let Some(gilrs) = desk.gilrs.as_mut() {
            while let Some(ev) = gilrs.next_event() {
                let slot = if let Some(&s) = desk.pad_slots.get(&ev.id) {
                    s
                } else if desk.pad_slots.len() < MAX_GAMEPADS {
                    let s = desk.pad_slots.len();
                    desk.pad_slots.insert(ev.id, s);
                    handle.input.gamepads[s].connected = true;
                    handle.input.gamepads[s].name = gilrs.gamepad(ev.id).name().to_string();
                    s
                } else {
                    continue;
                };
                match ev.event {
                    gilrs::EventType::Connected => {
                        handle.input.gamepads[slot].connected = true;
                        handle.input.gamepads[slot].name = gilrs.gamepad(ev.id).name().to_string();
                    }
                    gilrs::EventType::Disconnected => {
                        handle.input.gamepads[slot].connected = false;
                        handle.input.gamepads[slot].down.clear();
                    }
                    gilrs::EventType::ButtonPressed(b, _) => {
                        if let Some(gb) = map_gilrs_button(b) {
                            handle.input.on_gamepad_button_down(slot, gb);
                        }
                    }
                    gilrs::EventType::ButtonReleased(b, _) => {
                        if let Some(gb) = map_gilrs_button(b) {
                            handle.input.on_gamepad_button_up(slot, gb);
                        }
                    }
                    gilrs::EventType::AxisChanged(a, val, _) => {
                        if let Some((ga, sign)) = map_gilrs_axis(a) {
                            handle.input.gamepads[slot].axes[ga as usize] = val * sign;
                        }
                    }
                    _ => {}
                }
            }
        }

        handle.desktop = Some(desk);
    }
}

// ============================================================================
// Android Platform Backend: android-activity + VK_KHR_android_surface + Touch
// ============================================================================
#[cfg(target_os = "android")]
mod android_platform {
    use super::*;
    use crate::backend::input_state::TouchPoint;
    use android_activity::input::{
        InputEvent, KeyAction, Keycode, MotionAction, Source,
    };
    use android_activity::{AndroidApp, MainEvent, PollEvent};
    use raw_window_handle::{
        AndroidDisplayHandle, AndroidNdkWindowHandle, RawDisplayHandle, RawWindowHandle,
    };
    use std::ptr::NonNull;

    pub struct AndroidPlatform {
        pub app: AndroidApp,
        pub paused: bool,
    }

    pub fn build_android_handle(builder: &RaylibBuilder) -> (RaylibHandle, RaylibThread) {
        let app = take_android_app()
            .expect("AndroidApp must be registered via set_android_app in android_main");

        let dh = RawDisplayHandle::Android(AndroidDisplayHandle::new());
        let core = VkCore::new(Some(dh)).expect("failed to initialize Android Vulkan device");

        let mut handle = RaylibHandle {
            vk_core: core,
            swapchain: None,
            input: InputBackendState::default(),
            width: builder.width.max(1) as u32,
            height: builder.height.max(1) as u32,
            scale_dpi: 1.0,
            vsync: true,
            is_fullscreen: true,
            target_fps: 60,
            last_frame_time: Instant::now(),
            frame_dt: 1.0 / 60.0,
            fps_accum: 0.0,
            fps_frames: 0,
            current_fps: 60,
            gui_font: None,
            android: Some(AndroidPlatform { app, paused: false }),
        };

        // Wait until Android grants the initial ANativeWindow (or destroys the activity).
        while handle.swapchain.is_none() && !handle.input.should_close {
            poll_android_events_with_timeout(&mut handle, Some(Duration::from_millis(16)));
        }

        (handle, RaylibThread)
    }

    pub fn poll_android_events(handle: &mut RaylibHandle) {
        let timeout = if handle.android.as_ref().is_some_and(|a| a.paused) {
            Some(Duration::from_millis(32))
        } else {
            Some(Duration::ZERO)
        };
        poll_android_events_with_timeout(handle, timeout);
    }

    fn poll_android_events_with_timeout(handle: &mut RaylibHandle, timeout: Option<Duration>) {
        let Some(mut android) = handle.android.take() else {
            return;
        };

        let mut need_init_window = false;
        let mut need_term_window = false;
        let mut need_resize = false;
        let mut read_inputs = false;

        android.app.poll_events(timeout, |event| match event {
            PollEvent::Main(main_ev) => match main_ev {
                MainEvent::InitWindow { .. } => {
                    need_init_window = true;
                }
                MainEvent::TerminateWindow { .. } => {
                    need_term_window = true;
                }
                MainEvent::WindowResized { .. } | MainEvent::ConfigChanged { .. } => {
                    need_resize = true;
                }
                MainEvent::Pause | MainEvent::Stop => {
                    android.paused = true;
                    handle.input.focused = false;
                }
                MainEvent::Resume { .. } | MainEvent::Start => {
                    android.paused = false;
                    handle.input.focused = true;
                }
                MainEvent::GainedFocus => {
                    handle.input.focused = true;
                }
                MainEvent::LostFocus => {
                    handle.input.focused = false;
                }
                MainEvent::Destroy => {
                    handle.input.should_close = true;
                }
                MainEvent::InputAvailable => {
                    read_inputs = true;
                }
                _ => {}
            },
            _ => {}
        });

        if need_term_window {
            handle.swapchain = None;
        }

        if need_init_window
            && let Some(native_win) = android.app.native_window()
        {
            let w = native_win.width().max(1) as u32;
            let h = native_win.height().max(1) as u32;
            handle.width = w;
            handle.height = h;
            update_monitor_info(w as i32, h as i32, 0, 0);

            let dh = RawDisplayHandle::Android(AndroidDisplayHandle::new());
            if let Some(ptr) = NonNull::new(native_win.ptr().as_ptr().cast()) {
                let wh = RawWindowHandle::AndroidNdk(AndroidNdkWindowHandle::new(ptr));
                handle.swapchain = None;
                match VkSwapchain::new(Arc::clone(&handle.vk_core), dh, wh, w, h, true) {
                    Ok(sc) => handle.swapchain = Some(sc),
                    Err(e) => log::error!("Android Vulkan swapchain creation failed: {e}"),
                }
            }
        } else if need_resize
            && let Some(native_win) = android.app.native_window()
        {
            let w = native_win.width().max(1) as u32;
            let h = native_win.height().max(1) as u32;
            if w != handle.width || h != handle.height {
                handle.width = w;
                handle.height = h;
                update_monitor_info(w as i32, h as i32, 0, 0);
                if let Some(sc) = handle.swapchain.as_mut() {
                    let _ = sc.recreate(w, h);
                }
            }
        }

        // Always drain pending Android input events (touch, gamepad, keyboard)
        let _ = read_inputs;
        if let Ok(mut iter) = android.app.input_events_iter() {
            loop {
                if !iter.next(|event| handle_android_input_event(handle, event)) {
                    break;
                }
            }
        }

        handle
            .input
            .update_virtual_touch_gamepad(handle.width as f32, handle.height as f32);

        handle.android = Some(android);
    }

    fn handle_android_input_event(
        handle: &mut RaylibHandle,
        event: &InputEvent<'_>,
    ) -> android_activity::InputStatus {
        match event {
            InputEvent::MotionEvent(me) => {
                let source = me.source();
                if matches!(source, Source::Joystick | Source::Gamepad) {
                    // Hardware Android gamepad analog sticks / hat dpad
                    if let Some(p) = me.pointers().next() {
                        let lx = p.axis_value(android_activity::input::Axis::X);
                        let ly = p.axis_value(android_activity::input::Axis::Y);
                        let hat_x = p.axis_value(android_activity::input::Axis::HatX);
                        let hat_y = p.axis_value(android_activity::input::Axis::HatY);

                        handle.input.touch_overlay_enabled = false;
                        let pad = &mut handle.input.gamepads[0];
                        pad.connected = true;
                        if pad.name.is_empty() {
                            pad.name = "Android Gamepad".to_string();
                        }
                        pad.axes[GamepadAxis::GAMEPAD_AXIS_LEFT_X as usize] = lx;
                        pad.axes[GamepadAxis::GAMEPAD_AXIS_LEFT_Y as usize] = ly;

                        let set_dir = |inp: &mut InputBackendState, btn: GamepadButton, on: bool| {
                            if on {
                                inp.on_gamepad_button_down(0, btn);
                            } else {
                                inp.on_gamepad_button_up(0, btn);
                            }
                        };
                        set_dir(&mut handle.input, GamepadButton::GAMEPAD_BUTTON_LEFT_FACE_LEFT, hat_x < -0.5);
                        set_dir(&mut handle.input, GamepadButton::GAMEPAD_BUTTON_LEFT_FACE_RIGHT, hat_x > 0.5);
                        set_dir(&mut handle.input, GamepadButton::GAMEPAD_BUTTON_LEFT_FACE_UP, hat_y < -0.5);
                        set_dir(&mut handle.input, GamepadButton::GAMEPAD_BUTTON_LEFT_FACE_DOWN, hat_y > 0.5);
                    }
                    return android_activity::InputStatus::Handled;
                }

                // Multi-touch screen input
                let action = me.action();
                let up_idx = me.pointer_index();
                handle.input.touches.clear();
                for (i, ptr) in me.pointers().enumerate() {
                    let is_leaving = matches!(
                        action,
                        MotionAction::Up | MotionAction::Cancel | MotionAction::PointerUp
                    ) && (action != MotionAction::PointerUp || i == up_idx);
                    if !is_leaving {
                        handle.input.touches.push(TouchPoint {
                            id: ptr.pointer_id(),
                            x: ptr.x(),
                            y: ptr.y(),
                        });
                    }
                }

                // Map primary touch to mouse position & left click for games using mouse API
                if let Some(first) = handle.input.touches.first() {
                    handle.input.raw_mouse_pos = Vector2::new(first.x, first.y);
                    handle.input.cursor_on_screen = true;
                    handle
                        .input
                        .on_mouse_button_down(MouseButton::MOUSE_BUTTON_LEFT);
                } else {
                    handle
                        .input
                        .on_mouse_button_up(MouseButton::MOUSE_BUTTON_LEFT);
                }
                android_activity::InputStatus::Handled
            }
            InputEvent::KeyEvent(ke) => {
                let code = ke.key_code();
                let down = matches!(ke.action(), KeyAction::Down);

                if let Some(gb) = map_android_gamepad_key(code) {
                    handle.input.touch_overlay_enabled = false;
                    if down {
                        handle.input.on_gamepad_button_down(0, gb);
                    } else {
                        handle.input.on_gamepad_button_up(0, gb);
                    }
                    return android_activity::InputStatus::Handled;
                }

                if let Some(kb) = map_android_keyboard_key(code) {
                    if down {
                        if ke.repeat_count() == 0 {
                            handle.input.on_key_down(kb);
                        }
                    } else {
                        handle.input.on_key_up(kb);
                    }
                    return android_activity::InputStatus::Handled;
                }
                android_activity::InputStatus::Unhandled
            }
            _ => android_activity::InputStatus::Unhandled,
        }
    }

    fn map_android_gamepad_key(code: Keycode) -> Option<GamepadButton> {
        use GamepadButton as G;
        Some(match code {
            Keycode::ButtonA => G::GAMEPAD_BUTTON_RIGHT_FACE_DOWN,
            Keycode::ButtonB => G::GAMEPAD_BUTTON_RIGHT_FACE_RIGHT,
            Keycode::ButtonX => G::GAMEPAD_BUTTON_RIGHT_FACE_LEFT,
            Keycode::ButtonY => G::GAMEPAD_BUTTON_RIGHT_FACE_UP,
            Keycode::ButtonL1 => G::GAMEPAD_BUTTON_LEFT_TRIGGER_1,
            Keycode::ButtonR1 => G::GAMEPAD_BUTTON_RIGHT_TRIGGER_1,
            Keycode::ButtonL2 => G::GAMEPAD_BUTTON_LEFT_TRIGGER_2,
            Keycode::ButtonR2 => G::GAMEPAD_BUTTON_RIGHT_TRIGGER_2,
            Keycode::ButtonSelect => G::GAMEPAD_BUTTON_MIDDLE_LEFT,
            Keycode::ButtonStart => G::GAMEPAD_BUTTON_MIDDLE_RIGHT,
            Keycode::ButtonMode => G::GAMEPAD_BUTTON_MIDDLE,
            Keycode::ButtonThumbl => G::GAMEPAD_BUTTON_LEFT_THUMB,
            Keycode::ButtonThumbr => G::GAMEPAD_BUTTON_RIGHT_THUMB,
            Keycode::DpadUp => G::GAMEPAD_BUTTON_LEFT_FACE_UP,
            Keycode::DpadDown => G::GAMEPAD_BUTTON_LEFT_FACE_DOWN,
            Keycode::DpadLeft => G::GAMEPAD_BUTTON_LEFT_FACE_LEFT,
            Keycode::DpadRight => G::GAMEPAD_BUTTON_LEFT_FACE_RIGHT,
            _ => return None,
        })
    }

    fn map_android_keyboard_key(code: Keycode) -> Option<KeyboardKey> {
        use KeyboardKey as K;
        Some(match code {
            Keycode::Back | Keycode::Escape => K::KEY_ESCAPE,
            Keycode::Enter | Keycode::NumpadEnter => K::KEY_ENTER,
            Keycode::Space => K::KEY_SPACE,
            Keycode::Tab => K::KEY_TAB,
            Keycode::Del => K::KEY_BACKSPACE,
            Keycode::A => K::KEY_A,
            Keycode::B => K::KEY_B,
            Keycode::C => K::KEY_C,
            Keycode::D => K::KEY_D,
            Keycode::E => K::KEY_E,
            Keycode::F => K::KEY_F,
            Keycode::G => K::KEY_G,
            Keycode::H => K::KEY_H,
            Keycode::I => K::KEY_I,
            Keycode::J => K::KEY_J,
            Keycode::K => K::KEY_K,
            Keycode::L => K::KEY_L,
            Keycode::M => K::KEY_M,
            Keycode::N => K::KEY_N,
            Keycode::O => K::KEY_O,
            Keycode::P => K::KEY_P,
            Keycode::Q => K::KEY_Q,
            Keycode::R => K::KEY_R,
            Keycode::S => K::KEY_S,
            Keycode::T => K::KEY_T,
            Keycode::U => K::KEY_U,
            Keycode::V => K::KEY_V,
            Keycode::W => K::KEY_W,
            Keycode::X => K::KEY_X,
            Keycode::Y => K::KEY_Y,
            Keycode::Z => K::KEY_Z,
            Keycode::Keycode0 => K::KEY_ZERO,
            Keycode::Keycode1 => K::KEY_ONE,
            Keycode::Keycode2 => K::KEY_TWO,
            Keycode::Keycode3 => K::KEY_THREE,
            Keycode::Keycode4 => K::KEY_FOUR,
            Keycode::Keycode5 => K::KEY_FIVE,
            Keycode::Keycode6 => K::KEY_SIX,
            Keycode::Keycode7 => K::KEY_SEVEN,
            Keycode::Keycode8 => K::KEY_EIGHT,
            Keycode::Keycode9 => K::KEY_NINE,
            _ => return None,
        })
    }
}
