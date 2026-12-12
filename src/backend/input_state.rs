//! Cross-platform input state for Keyboard, Mouse, Touch, Gamepad, and Dropped Files.
//!
//! - Desktop: fed by `winit` window events and `gilrs` gamepad events.
//! - Android: fed by `android-activity` MotionEvents (multi-touch + virtual
//!   on-screen gamepad + hardware joysticks) and KeyEvents (hardware gamepads,
//!   Bluetooth keyboards, Android Back button -> Escape/Pause).

use crate::backend::types::{
    Color, GamepadAxis, GamepadButton, GuiControl, GuiDefaultProperty, GuiProperty, KeyboardKey,
    MouseButton, Rectangle, Vector2,
};
use std::collections::{HashMap, HashSet, VecDeque};

pub const MAX_GAMEPADS: usize = 4;

#[derive(Clone, Debug, Default)]
pub struct GamepadSnapshot {
    pub connected: bool,
    pub name: String,
    pub down: HashSet<GamepadButton>,
    pub pressed: HashSet<GamepadButton>,
    pub released: HashSet<GamepadButton>,
    pub axes: [f32; 6],
}

/// Active touch point in screen pixels (Android multi-touch).
#[derive(Clone, Copy, Debug)]
pub struct TouchPoint {
    pub id: i32,
    pub x: f32,
    pub y: f32,
}

/// Virtual on-screen gamepad layout for Android touchscreens.
#[derive(Clone, Copy, Debug)]
pub struct TouchGamepadLayout {
    pub dpad_center: Vector2,
    pub dpad_radius: f32,
    pub btn1_center: Vector2,
    pub btn2_center: Vector2,
    pub btn3_center: Vector2,
    pub btn_radius: f32,
    pub pause_rect: Rectangle,
}

impl TouchGamepadLayout {
    pub fn compute(screen_w: f32, screen_h: f32) -> Self {
        let min_dim = screen_w.min(screen_h).max(200.0);
        let dpad_radius = (min_dim * 0.16).clamp(52.0, 120.0);
        let btn_radius = (min_dim * 0.085).clamp(28.0, 64.0);
        let margin = (min_dim * 0.06).clamp(18.0, 48.0);

        let dpad_center = Vector2::new(margin + dpad_radius, screen_h - margin - dpad_radius);
        let right_base_x = screen_w - margin - btn_radius;
        let right_base_y = screen_h - margin - btn_radius;

        // Diamond-ish ergonomic layout: BTN1 (A / jump) bottom-right, BTN2 (B / action) left-above,
        // BTN3 (X / aux) top-right
        let btn1_center = Vector2::new(right_base_x, right_base_y - btn_radius * 0.3);
        let btn2_center = Vector2::new(right_base_x - btn_radius * 2.15, right_base_y + btn_radius * 0.15);
        let btn3_center = Vector2::new(right_base_x - btn_radius * 0.9, right_base_y - btn_radius * 2.1);

        let pause_w = (min_dim * 0.12).clamp(44.0, 96.0);
        let pause_h = (min_dim * 0.075).clamp(28.0, 56.0);
        let pause_rect = Rectangle::new(
            screen_w - margin - pause_w,
            margin * 0.65,
            pause_w,
            pause_h,
        );

        Self {
            dpad_center,
            dpad_radius,
            btn1_center,
            btn2_center,
            btn3_center,
            btn_radius,
            pause_rect,
        }
    }
}

/// Immediate-mode GUI theme table matching Usagi tools styling.
pub struct GuiStyleState {
    pub font_size: f32,
    pub text_spacing: f32,
    pub styles: HashMap<(GuiControl, GuiProperty), i32>,
}

impl Default for GuiStyleState {
    fn default() -> Self {
        let mut s = Self {
            font_size: 24.0,
            text_spacing: 0.0,
            styles: HashMap::new(),
        };
        s.set(GuiControl::DEFAULT, GuiDefaultProperty::TEXT_SIZE, 24);
        s.set(GuiControl::DEFAULT, GuiDefaultProperty::TEXT_SPACING, 0);
        s.set(
            GuiControl::DEFAULT,
            GuiDefaultProperty::BACKGROUND_COLOR,
            Color::new(30, 30, 38, 255).color_to_int(),
        );
        s.set(
            GuiControl::DEFAULT,
            GuiDefaultProperty::LINE_COLOR,
            Color::new(90, 90, 110, 255).color_to_int(),
        );
        s
    }
}

impl GuiStyleState {
    pub fn set(&mut self, control: GuiControl, prop: impl Into<GuiProperty>, value: i32) {
        let prop = prop.into();
        if let GuiProperty::Default(GuiDefaultProperty::TEXT_SIZE) = prop {
            self.font_size = value.max(6) as f32;
        }
        if let GuiProperty::Default(GuiDefaultProperty::TEXT_SPACING) = prop {
            self.text_spacing = value as f32;
        }
        self.styles.insert((control, prop), value);
    }

    pub fn get(&self, control: GuiControl, prop: impl Into<GuiProperty>) -> i32 {
        let prop = prop.into();
        self.styles
            .get(&(control, prop))
            .or_else(|| self.styles.get(&(GuiControl::DEFAULT, prop)))
            .copied()
            .unwrap_or(0)
    }

    pub fn color(&self, control: GuiControl, prop: impl Into<GuiProperty>) -> Color {
        Color::from_int(self.get(control, prop))
    }
}

pub struct InputBackendState {
    pub keys_down: HashSet<KeyboardKey>,
    pub keys_pressed: HashSet<KeyboardKey>,
    pub keys_released: HashSet<KeyboardKey>,
    pub key_press_queue: VecDeque<KeyboardKey>,

    pub mouse_down: HashSet<MouseButton>,
    pub mouse_pressed: HashSet<MouseButton>,
    pub mouse_released: HashSet<MouseButton>,
    pub raw_mouse_pos: Vector2,
    pub prev_raw_mouse_pos: Vector2,
    pub mouse_wheel: f32,
    pub mouse_offset: Vector2,
    pub mouse_scale: Vector2,
    pub cursor_on_screen: bool,
    pub cursor_visible: bool,

    pub focused: bool,
    pub should_close: bool,
    pub exit_key: Option<KeyboardKey>,

    pub dropped_files: Vec<String>,
    pub gamepads: [GamepadSnapshot; MAX_GAMEPADS],

    // Android multi-touch + virtual overlay
    pub touches: Vec<TouchPoint>,
    pub touch_overlay_enabled: bool,
    pub virtual_buttons_down: HashSet<GamepadButton>,
    pub prev_virtual_buttons_down: HashSet<GamepadButton>,
    pub virtual_pause_down: bool,
    pub prev_virtual_pause_down: bool,

    pub gui_style: GuiStyleState,
}

impl Default for InputBackendState {
    fn default() -> Self {
        Self {
            keys_down: HashSet::new(),
            keys_pressed: HashSet::new(),
            keys_released: HashSet::new(),
            key_press_queue: VecDeque::new(),
            mouse_down: HashSet::new(),
            mouse_pressed: HashSet::new(),
            mouse_released: HashSet::new(),
            raw_mouse_pos: Vector2::zero(),
            prev_raw_mouse_pos: Vector2::zero(),
            mouse_wheel: 0.0,
            mouse_offset: Vector2::zero(),
            mouse_scale: Vector2::new(1.0, 1.0),
            cursor_on_screen: true,
            cursor_visible: true,
            focused: true,
            should_close: false,
            exit_key: Some(KeyboardKey::KEY_ESCAPE),
            dropped_files: Vec::new(),
            gamepads: std::array::from_fn(|_| GamepadSnapshot::default()),
            touches: Vec::new(),
            touch_overlay_enabled: cfg!(target_os = "android"),
            virtual_buttons_down: HashSet::new(),
            prev_virtual_buttons_down: HashSet::new(),
            virtual_pause_down: false,
            prev_virtual_pause_down: false,
            gui_style: GuiStyleState::default(),
        }
    }
}

impl InputBackendState {
    /// Clears per-frame edge states before polling fresh platform events.
    pub fn begin_frame_poll(&mut self) {
        self.keys_pressed.clear();
        self.keys_released.clear();
        self.key_press_queue.clear();
        self.mouse_pressed.clear();
        self.mouse_released.clear();
        self.mouse_wheel = 0.0;
        self.prev_raw_mouse_pos = self.raw_mouse_pos;
        for pad in &mut self.gamepads {
            pad.pressed.clear();
            pad.released.clear();
        }
    }

    pub fn on_key_down(&mut self, key: KeyboardKey) {
        if self.keys_down.insert(key) {
            self.keys_pressed.insert(key);
            self.key_press_queue.push_back(key);
        }
        if self.exit_key == Some(key) {
            self.should_close = true;
        }
    }

    pub fn on_key_up(&mut self, key: KeyboardKey) {
        if self.keys_down.remove(&key) {
            self.keys_released.insert(key);
        }
    }

    pub fn on_mouse_button_down(&mut self, btn: MouseButton) {
        if self.mouse_down.insert(btn) {
            self.mouse_pressed.insert(btn);
        }
    }

    pub fn on_mouse_button_up(&mut self, btn: MouseButton) {
        if self.mouse_down.remove(&btn) {
            self.mouse_released.insert(btn);
        }
    }

    pub fn on_gamepad_button_down(&mut self, pad_idx: usize, btn: GamepadButton) {
        if let Some(pad) = self.gamepads.get_mut(pad_idx) {
            pad.connected = true;
            if pad.down.insert(btn) {
                pad.pressed.insert(btn);
            }
        }
    }

    pub fn on_gamepad_button_up(&mut self, pad_idx: usize, btn: GamepadButton) {
        if let Some(pad) = self.gamepads.get_mut(pad_idx)
            && pad.down.remove(&btn)
        {
            pad.released.insert(btn);
        }
    }

    pub fn mouse_position(&self) -> Vector2 {
        Vector2::new(
            (self.raw_mouse_pos.x + self.mouse_offset.x) * self.mouse_scale.x,
            (self.raw_mouse_pos.y + self.mouse_offset.y) * self.mouse_scale.y,
        )
    }

    pub fn mouse_delta(&self) -> Vector2 {
        Vector2::new(
            (self.raw_mouse_pos.x - self.prev_raw_mouse_pos.x) * self.mouse_scale.x,
            (self.raw_mouse_pos.y - self.prev_raw_mouse_pos.y) * self.mouse_scale.y,
        )
    }

    /// Evaluates active Android touch points against the virtual touch gamepad
    /// overlay and synthesizes gamepad slot 0 button/axis events + Pause key.
    pub fn update_virtual_touch_gamepad(&mut self, screen_w: f32, screen_h: f32) {
        if !self.touch_overlay_enabled {
            return;
        }
        let layout = TouchGamepadLayout::compute(screen_w, screen_h);
        let mut next_btns: HashSet<GamepadButton> = HashSet::new();
        let mut pause_now = false;

        let hit_circle = |p: TouchPoint, c: Vector2, r: f32| -> bool {
            let dx = p.x - c.x;
            let dy = p.y - c.y;
            dx * dx + dy * dy <= r * r
        };

        for &tp in &self.touches {
            let v = Vector2::new(tp.x, tp.y);
            if layout.pause_rect.contains(v) {
                pause_now = true;
                continue;
            }
            if hit_circle(tp, layout.btn1_center, layout.btn_radius * 1.25) {
                next_btns.insert(GamepadButton::GAMEPAD_BUTTON_RIGHT_FACE_DOWN);
            }
            if hit_circle(tp, layout.btn2_center, layout.btn_radius * 1.25) {
                next_btns.insert(GamepadButton::GAMEPAD_BUTTON_RIGHT_FACE_RIGHT);
            }
            if hit_circle(tp, layout.btn3_center, layout.btn_radius * 1.25) {
                next_btns.insert(GamepadButton::GAMEPAD_BUTTON_RIGHT_FACE_LEFT);
            }
            // D-pad zone (generous 1.35x hit radius for comfortable thumb sliding)
            let dx = tp.x - layout.dpad_center.x;
            let dy = tp.y - layout.dpad_center.y;
            let dist = (dx * dx + dy * dy).sqrt();
            if dist <= layout.dpad_radius * 1.35 && dist >= layout.dpad_radius * 0.18 {
                let dead = layout.dpad_radius * 0.28;
                if dx < -dead {
                    next_btns.insert(GamepadButton::GAMEPAD_BUTTON_LEFT_FACE_LEFT);
                } else if dx > dead {
                    next_btns.insert(GamepadButton::GAMEPAD_BUTTON_LEFT_FACE_RIGHT);
                }
                if dy < -dead {
                    next_btns.insert(GamepadButton::GAMEPAD_BUTTON_LEFT_FACE_UP);
                } else if dy > dead {
                    next_btns.insert(GamepadButton::GAMEPAD_BUTTON_LEFT_FACE_DOWN);
                }
            }
        }

        // Synthesize virtual gamepad slot 0 when touched
        if !next_btns.is_empty() || !self.prev_virtual_buttons_down.is_empty() {
            let pad = &mut self.gamepads[0];
            if !pad.connected {
                pad.connected = true;
                pad.name = "Android Touch Controller".to_string();
            }
            for &b in &next_btns {
                if !self.prev_virtual_buttons_down.contains(&b) {
                    pad.pressed.insert(b);
                }
                pad.down.insert(b);
            }
            for &b in &self.prev_virtual_buttons_down {
                if !next_btns.contains(&b) {
                    pad.down.remove(&b);
                    pad.released.insert(b);
                }
            }
        }

        if pause_now && !self.prev_virtual_pause_down {
            self.on_key_down(KeyboardKey::KEY_ESCAPE);
        } else if !pause_now && self.prev_virtual_pause_down {
            self.on_key_up(KeyboardKey::KEY_ESCAPE);
        }

        self.prev_virtual_buttons_down = next_btns.clone();
        self.virtual_buttons_down = next_btns;
        self.prev_virtual_pause_down = pause_now;
        self.virtual_pause_down = pause_now;
    }
}

/// Maps `winit::keyboard::KeyCode` to Usagi's `KeyboardKey`.
#[cfg(not(any(target_os = "android", target_os = "emscripten")))]
pub fn map_winit_keycode(code: winit::keyboard::KeyCode) -> Option<KeyboardKey> {
    use winit::keyboard::KeyCode as K;
    use KeyboardKey as R;
    Some(match code {
        K::KeyA => R::KEY_A,
        K::KeyB => R::KEY_B,
        K::KeyC => R::KEY_C,
        K::KeyD => R::KEY_D,
        K::KeyE => R::KEY_E,
        K::KeyF => R::KEY_F,
        K::KeyG => R::KEY_G,
        K::KeyH => R::KEY_H,
        K::KeyI => R::KEY_I,
        K::KeyJ => R::KEY_J,
        K::KeyK => R::KEY_K,
        K::KeyL => R::KEY_L,
        K::KeyM => R::KEY_M,
        K::KeyN => R::KEY_N,
        K::KeyO => R::KEY_O,
        K::KeyP => R::KEY_P,
        K::KeyQ => R::KEY_Q,
        K::KeyR => R::KEY_R,
        K::KeyS => R::KEY_S,
        K::KeyT => R::KEY_T,
        K::KeyU => R::KEY_U,
        K::KeyV => R::KEY_V,
        K::KeyW => R::KEY_W,
        K::KeyX => R::KEY_X,
        K::KeyY => R::KEY_Y,
        K::KeyZ => R::KEY_Z,
        K::Digit0 => R::KEY_ZERO,
        K::Digit1 => R::KEY_ONE,
        K::Digit2 => R::KEY_TWO,
        K::Digit3 => R::KEY_THREE,
        K::Digit4 => R::KEY_FOUR,
        K::Digit5 => R::KEY_FIVE,
        K::Digit6 => R::KEY_SIX,
        K::Digit7 => R::KEY_SEVEN,
        K::Digit8 => R::KEY_EIGHT,
        K::Digit9 => R::KEY_NINE,
        K::Space => R::KEY_SPACE,
        K::Quote => R::KEY_APOSTROPHE,
        K::Comma => R::KEY_COMMA,
        K::Minus => R::KEY_MINUS,
        K::Period => R::KEY_PERIOD,
        K::Slash => R::KEY_SLASH,
        K::Semicolon => R::KEY_SEMICOLON,
        K::Equal => R::KEY_EQUAL,
        K::BracketLeft => R::KEY_LEFT_BRACKET,
        K::Backslash => R::KEY_BACKSLASH,
        K::BracketRight => R::KEY_RIGHT_BRACKET,
        K::Backquote => R::KEY_GRAVE,
        K::Escape => R::KEY_ESCAPE,
        K::Enter | K::NumpadEnter => R::KEY_ENTER,
        K::Tab => R::KEY_TAB,
        K::Backspace => R::KEY_BACKSPACE,
        K::Insert => R::KEY_INSERT,
        K::Delete => R::KEY_DELETE,
        K::ArrowRight => R::KEY_RIGHT,
        K::ArrowLeft => R::KEY_LEFT,
        K::ArrowDown => R::KEY_DOWN,
        K::ArrowUp => R::KEY_UP,
        K::PageUp => R::KEY_PAGE_UP,
        K::PageDown => R::KEY_PAGE_DOWN,
        K::Home => R::KEY_HOME,
        K::End => R::KEY_END,
        K::CapsLock => R::KEY_CAPS_LOCK,
        K::F1 => R::KEY_F1,
        K::F2 => R::KEY_F2,
        K::F3 => R::KEY_F3,
        K::F4 => R::KEY_F4,
        K::F5 => R::KEY_F5,
        K::F6 => R::KEY_F6,
        K::F7 => R::KEY_F7,
        K::F8 => R::KEY_F8,
        K::F9 => R::KEY_F9,
        K::F10 => R::KEY_F10,
        K::F11 => R::KEY_F11,
        K::F12 => R::KEY_F12,
        K::ShiftLeft => R::KEY_LEFT_SHIFT,
        K::ControlLeft => R::KEY_LEFT_CONTROL,
        K::AltLeft => R::KEY_LEFT_ALT,
        K::SuperLeft => R::KEY_LEFT_SUPER,
        K::ShiftRight => R::KEY_RIGHT_SHIFT,
        K::ControlRight => R::KEY_RIGHT_CONTROL,
        K::AltRight => R::KEY_RIGHT_ALT,
        K::SuperRight => R::KEY_RIGHT_SUPER,
        _ => return None,
    })
}

/// Maps `gilrs::Button` to Usagi's `GamepadButton`.
#[cfg(not(any(target_os = "android", target_os = "emscripten")))]
pub fn map_gilrs_button(btn: gilrs::Button) -> Option<GamepadButton> {
    use gilrs::Button as G;
    use GamepadButton as R;
    Some(match btn {
        G::DPadUp => R::GAMEPAD_BUTTON_LEFT_FACE_UP,
        G::DPadRight => R::GAMEPAD_BUTTON_LEFT_FACE_RIGHT,
        G::DPadDown => R::GAMEPAD_BUTTON_LEFT_FACE_DOWN,
        G::DPadLeft => R::GAMEPAD_BUTTON_LEFT_FACE_LEFT,
        G::North => R::GAMEPAD_BUTTON_RIGHT_FACE_UP,
        G::East => R::GAMEPAD_BUTTON_RIGHT_FACE_RIGHT,
        G::South => R::GAMEPAD_BUTTON_RIGHT_FACE_DOWN,
        G::West => R::GAMEPAD_BUTTON_RIGHT_FACE_LEFT,
        G::LeftTrigger => R::GAMEPAD_BUTTON_LEFT_TRIGGER_1,
        G::LeftTrigger2 => R::GAMEPAD_BUTTON_LEFT_TRIGGER_2,
        G::RightTrigger => R::GAMEPAD_BUTTON_RIGHT_TRIGGER_1,
        G::RightTrigger2 => R::GAMEPAD_BUTTON_RIGHT_TRIGGER_2,
        G::Select => R::GAMEPAD_BUTTON_MIDDLE_LEFT,
        G::Mode => R::GAMEPAD_BUTTON_MIDDLE,
        G::Start => R::GAMEPAD_BUTTON_MIDDLE_RIGHT,
        G::LeftThumb => R::GAMEPAD_BUTTON_LEFT_THUMB,
        G::RightThumb => R::GAMEPAD_BUTTON_RIGHT_THUMB,
        _ => return None,
    })
}

/// Maps `gilrs::Axis` to Usagi's `GamepadAxis` index.
#[cfg(not(any(target_os = "android", target_os = "emscripten")))]
pub fn map_gilrs_axis(axis: gilrs::Axis) -> Option<(GamepadAxis, f32)> {
    use gilrs::Axis as A;
    Some(match axis {
        A::LeftStickX => (GamepadAxis::GAMEPAD_AXIS_LEFT_X, 1.0),
        // gilrs Y is up-positive; Usagi expects down-positive (like SDL/Raylib)
        A::LeftStickY => (GamepadAxis::GAMEPAD_AXIS_LEFT_Y, -1.0),
        A::RightStickX => (GamepadAxis::GAMEPAD_AXIS_RIGHT_X, 1.0),
        A::RightStickY => (GamepadAxis::GAMEPAD_AXIS_RIGHT_Y, -1.0),
        _ => return None,
    })
}
