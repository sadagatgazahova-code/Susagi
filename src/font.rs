//! Engine font loader.
//!
//! Two fonts coexist at runtime:
//!
//! - The **bundled** monogram-extended atlas (CC0 by datagoblin,
//!   <https://datagoblin.itch.io/monogram>) powers engine UI overlays
//!   (FPS, pause menu, error overlay, tools window).
//!   It's always loaded and its metrics are stable, so engine layout
//!   doesn't depend on what the user dropped in their project.
//!
//! - The **user** font (`font.png` at project root, baked via
//!   `usagi font bake` so glyph metadata lives in a zTXt chunk) is
//!   loaded when present, and is used only for the Lua-facing API
//!   (`gfx.text`, `gfx.text_ex`, `usagi.measure_text`). If absent,
//!   those APIs fall back to the bundled font.
//!
//! Atlas + per-codepoint metadata are baked offline by `usagi font
//! bake`, which rasterizes TTF/OTF outlines via FreeType in mono mode
//! and emits a single PNG with the metadata in a zTXt chunk.

use crate::backend::consts::TextureFilter;
use crate::backend::font::GlyphMetric;
use crate::backend::prelude::*;
use crate::vfs::VirtualFs;

const BUNDLED_PNG: &[u8] = include_bytes!("../assets/monogram.png");

const USER_FONT_PNG: &str = "font.png";
const FONT_METADATA_KEYWORD: &str = "usagi-font";

pub const MONOGRAM_SIZE: i32 = 12;

pub fn load_bundled(rl: &mut RaylibHandle, thread: &RaylibThread) -> Font {
    let json = extract_embedded_metadata(BUNDLED_PNG)
        .expect("bundled monogram.png should carry the zTXt metadata chunk");
    build_font(rl, thread, BUNDLED_PNG, json.as_bytes())
        .expect("bundled monogram font should always build")
}

pub fn load_user(
    rl: &mut RaylibHandle,
    thread: &RaylibThread,
    vfs: &dyn VirtualFs,
) -> Option<Font> {
    let png = vfs.read_file(USER_FONT_PNG)?;
    let json = match extract_embedded_metadata(&png) {
        Ok(s) => s,
        Err(e) => {
            eprintln!(
                "font: {} missing the zTXt metadata chunk ({}), falling back to bundled. Re-bake with `usagi font bake`.",
                USER_FONT_PNG, e
            );
            return None;
        }
    };
    match build_font(rl, thread, &png, json.as_bytes()) {
        Ok(font) => {
            eprintln!(
                "font: loaded user {} (baseSize {})",
                USER_FONT_PNG,
                font.base_size()
            );
            Some(font)
        }
        Err(e) => {
            eprintln!(
                "font: failed to load user {}: {}, falling back to bundled",
                USER_FONT_PNG, e
            );
            None
        }
    }
}

fn extract_embedded_metadata(png_bytes: &[u8]) -> Result<String, String> {
    let decoder = png::Decoder::new(png_bytes);
    let reader = decoder
        .read_info()
        .map_err(|e| format!("png decode: {e}"))?;
    let info = reader.info();
    for chunk in &info.compressed_latin1_text {
        if chunk.keyword == FONT_METADATA_KEYWORD {
            let mut owned = chunk.clone();
            owned
                .decompress_text()
                .map_err(|e| format!("decompress zTXt: {e}"))?;
            return owned.get_text().map_err(|e| format!("read zTXt text: {e}"));
        }
    }
    Err(format!("no {} zTXt chunk", FONT_METADATA_KEYWORD))
}

fn build_font(
    rl: &mut RaylibHandle,
    thread: &RaylibThread,
    png: &[u8],
    json: &[u8],
) -> Result<Font, String> {
    let meta: serde_json::Value =
        serde_json::from_slice(json).map_err(|e| format!("parse json: {e}"))?;
    let line_height = meta["line_height"]
        .as_i64()
        .ok_or("json missing line_height")? as i32;
    let glyphs_map = meta["glyphs"]
        .as_object()
        .ok_or("json missing glyphs object")?;
    let glyph_count = glyphs_map.len();
    if glyph_count == 0 {
        return Err("json has zero glyphs".to_owned());
    }

    let img = Image::load_image_from_mem(".png", png).map_err(|e| format!("decode png: {e}"))?;
    let texture = rl
        .load_texture_from_image(thread, &img)
        .map_err(|e| format!("upload texture: {e}"))?;
    texture.set_texture_filter(thread, TextureFilter::TEXTURE_FILTER_POINT);

    let mut entries = Vec::with_capacity(glyph_count);
    for (cp_str, g) in glyphs_map.iter() {
        let cp_u32: u32 = cp_str
            .parse()
            .map_err(|_| format!("glyph key {cp_str:?} not an integer codepoint"))?;
        let Some(ch) = char::from_u32(cp_u32) else {
            continue;
        };
        let x = g["x"].as_i64().ok_or("glyph.x")? as f32;
        let y = g["y"].as_i64().ok_or("glyph.y")? as f32;
        let w = g["w"].as_i64().ok_or("glyph.w")? as f32;
        let h = g["h"].as_i64().ok_or("glyph.h")? as f32;
        let adv = g["advance"].as_i64().ok_or("glyph.advance")? as f32;
        let ox = g["ox"].as_i64().ok_or("glyph.ox")? as f32;
        let oy = g["oy"].as_i64().ok_or("glyph.oy")? as f32;

        entries.push((
            ch,
            GlyphMetric {
                src: Rectangle {
                    x,
                    y,
                    width: w,
                    height: h,
                },
                offset_x: ox,
                offset_y: oy,
                advance_x: adv,
            },
        ));
    }

    Ok(Font::new(line_height, texture, entries))
}
