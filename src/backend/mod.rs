//! Native Vulkan 1.1+ rendering, pure-Rust audio (cpal / Android AAudio),
//! windowing (winit / Android NativeActivity), and input backend for Usagi.
//!
//! Replaces `sola-raylib` (OpenGL/GLFW/miniaudio) completely with:
//! - Vulkan 1.1+ (`ash` + `ash-window`), SPIR-V built-in shaders, and runtime
//!   GLSL->SPIR-V compilation (`naga`) for user post-process shaders.
//! - Native Android support (`android-activity`, `VK_KHR_android_surface`,
//!   NDK `AAudio`, `AAssetManager`, multi-touch + virtual touch gamepad).

pub mod audio;
pub mod font;
pub mod handle;
pub mod input_state;
pub mod types;
pub mod vulkan;

pub mod consts {
    pub use super::types::{
        BlendMode, GamepadAxis, GamepadButton, GuiControl, GuiControlProperty, GuiDefaultProperty,
        KeyboardKey, MouseButton, TextureFilter, TraceLogLevel,
    };
}

pub mod prelude {
    pub use super::audio::{Music, RaylibAudio, Sound, SoundAlias, Wave};
    pub use super::font::{Font, GlyphMetric};
    pub use super::handle::{
        DroppedFiles, RaylibBuilder, RaylibDraw, RaylibDrawHandle, RaylibHandle, RaylibScissorMode,
        RaylibShaderMode, RaylibTextureMode, RaylibThread,
    };
    pub use super::types::{
        BlendMode, Color, GamepadAxis, GamepadButton, GuiControl, GuiControlProperty,
        GuiDefaultProperty, Image, KeyboardKey, MouseButton, Rectangle, TextureFilter,
        TraceLogLevel, Vector2,
    };
    pub use super::vulkan::{RenderTexture2D, Shader, ShaderUniformData, Texture2D};
}

pub mod window {
    pub use super::handle::window_metrics::{
        get_current_monitor, get_monitor_height, get_monitor_position, get_monitor_width,
    };
}

pub fn init() -> handle::RaylibBuilder {
    handle::RaylibBuilder::new()
}
