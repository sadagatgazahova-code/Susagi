//! Native Vulkan bitmap font renderer (zero OpenGL / raylib FFI).

use crate::backend::types::{Color, Rectangle, Vector2};
use crate::backend::vulkan::{DrawBatchList, Texture2D};
use std::collections::HashMap;

/// Per-glyph atlas placement and horizontal advance metric.
#[derive(Clone, Copy, Debug)]
pub struct GlyphMetric {
    pub src: Rectangle,
    pub offset_x: f32,
    pub offset_y: f32,
    pub advance_x: f32,
}

/// GPU-backed bitmap font atlas with O(1) Unicode codepoint lookup.
pub struct Font {
    pub base_size: i32,
    pub texture: Texture2D,
    glyphs: HashMap<char, GlyphMetric>,
    fallback: Option<GlyphMetric>,
}

impl Font {
    pub fn new(base_size: i32, texture: Texture2D, entries: Vec<(char, GlyphMetric)>) -> Self {
        let mut glyphs = HashMap::with_capacity(entries.len());
        let mut fallback = None;
        for (ch, m) in entries {
            if ch == '?' || ch == '\u{FFFD}' {
                fallback = Some(m);
            }
            glyphs.insert(ch, m);
        }
        if fallback.is_none() {
            fallback = glyphs.values().next().copied();
        }
        Self {
            base_size: base_size.max(1),
            texture,
            glyphs,
            fallback,
        }
    }

    #[inline]
    pub fn base_size(&self) -> i32 {
        self.base_size
    }

    #[inline]
    pub fn glyph(&self, ch: char) -> Option<GlyphMetric> {
        self.glyphs.get(&ch).copied().or(self.fallback)
    }

    /// Measures multi-line text bounding dimensions at `(font_size, spacing)`.
    pub fn measure_text(&self, text: &str, font_size: f32, spacing: f32) -> Vector2 {
        if text.is_empty() {
            return Vector2::new(0.0, font_size);
        }
        let scale = font_size / (self.base_size as f32);
        let mut max_w: f32 = 0.0;
        let mut line_w: f32 = 0.0;
        let mut lines: usize = 1;
        let mut chars_in_line: usize = 0;

        for ch in text.chars() {
            if ch == '\n' {
                max_w = max_w.max(line_w);
                line_w = 0.0;
                chars_in_line = 0;
                lines += 1;
                continue;
            }
            if chars_in_line > 0 {
                line_w += spacing;
            }
            let adv = self
                .glyph(ch)
                .map(|g| {
                    if g.advance_x > 0.0 {
                        g.advance_x
                    } else {
                        g.src.width
                    }
                })
                .unwrap_or(self.base_size as f32 * 0.5);
            line_w += adv * scale;
            chars_in_line += 1;
        }
        max_w = max_w.max(line_w);
        let line_step = font_size * 1.5;
        let h = if lines == 1 {
            font_size
        } else {
            font_size + ((lines - 1) as f32) * line_step
        };
        Vector2::new(max_w, h)
    }

    /// Emits textured quads for `text` into the Vulkan `DrawBatchList`.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_into_batch(
        &self,
        list: &mut DrawBatchList,
        text: &str,
        position: Vector2,
        origin: Vector2,
        rotation_deg: f32,
        font_size: f32,
        spacing: f32,
        tint: Color,
    ) {
        let scale = font_size / (self.base_size as f32);
        let line_step = font_size * 1.5;
        let rad = rotation_deg.to_radians();
        let (sin_r, cos_r) = rad.sin_cos();

        let mut cursor_x: f32 = 0.0;
        let mut cursor_y: f32 = 0.0;
        let mut chars_in_line: usize = 0;

        let tex_w = self.texture.width.max(1) as f32;
        let tex_h = self.texture.height.max(1) as f32;

        for ch in text.chars() {
            if ch == '\n' {
                cursor_x = 0.0;
                cursor_y += line_step;
                chars_in_line = 0;
                continue;
            }
            if chars_in_line > 0 {
                cursor_x += spacing;
            }
            let Some(g) = self.glyph(ch) else {
                cursor_x += font_size * 0.5;
                chars_in_line += 1;
                continue;
            };
            if g.src.width > 0.0 && g.src.height > 0.0 {
                let lx = cursor_x + g.offset_x * scale - origin.x;
                let ly = cursor_y + g.offset_y * scale - origin.y;
                let gw = g.src.width * scale;
                let gh = g.src.height * scale;

                let u0 = g.src.x / tex_w;
                let v0 = g.src.y / tex_h;
                let u1 = (g.src.x + g.src.width) / tex_w;
                let v1 = (g.src.y + g.src.height) / tex_h;

                let xform = |x: f32, y: f32| -> [f32; 2] {
                    if rotation_deg.abs() < 1e-5 {
                        [position.x + x, position.y + y]
                    } else {
                        [
                            position.x + x * cos_r - y * sin_r,
                            position.y + x * sin_r + y * cos_r,
                        ]
                    }
                };

                let p0 = xform(lx, ly);
                let p1 = xform(lx + gw, ly);
                let p2 = xform(lx + gw, ly + gh);
                let p3 = xform(lx, ly + gh);

                list.push_quad(
                    self.texture.descriptor_set,
                    p0,
                    p1,
                    p2,
                    p3,
                    [u0, v0],
                    [u1, v0],
                    [u1, v1],
                    [u0, v1],
                    tint,
                );
            }
            let adv = if g.advance_x > 0.0 {
                g.advance_x
            } else {
                g.src.width
            };
            cursor_x += adv * scale;
            chars_in_line += 1;
        }
    }
}
