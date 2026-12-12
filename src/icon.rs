//! Embedded window icon. Applied to the game window and the
//! `usagi tools` window so the OS task switcher / dock / taskbar
//! shows Usagi's logo by default. Games can override at runtime via
//! `_config().icon = N` (1-based tile index into `sprites.png`,
//! same convention as `gfx.spr`); the same value is consumed at
//! `usagi export --target macos` time to generate the `.app`'s
//! `AppIcon.icns`.

use crate::backend::prelude::*;

/// Default 16x16 PNG used when the game doesn't set `_config().icon`.
/// Public so the export path can hand the same bytes to
/// `png_to_icns` for the macOS bundle.
pub const ICON_PNG: &[u8] = include_bytes!("../assets/icon.png");

/// Decodes the embedded default PNG and hands it to raylib as the
/// current window icon. No-op on emscripten because the browser tab
/// uses an HTML favicon, not an OS window icon.
pub fn apply(rl: &mut RaylibHandle) {
    #[cfg(any(target_os = "emscripten", target_os = "android"))]
    let _ = rl;
    #[cfg(not(any(target_os = "emscripten", target_os = "android")))]
    match Image::load_image_from_mem(".png", ICON_PNG) {
        Ok(image) => apply_multires(rl, &image),
        Err(e) => crate::msg::err!("failed to decode icon.png: {e}"),
    }
}

pub fn apply_from_sprites(
    rl: &mut RaylibHandle,
    sprites_bytes: &[u8],
    index: u32,
    sprite_size: i32,
) {
    #[cfg(any(target_os = "emscripten", target_os = "android"))]
    {
        let _ = (rl, sprites_bytes, index, sprite_size);
        return;
    }
    #[cfg(not(any(target_os = "emscripten", target_os = "android")))]
    {
        let Some(tile) = slice_sprite_tile(sprites_bytes, index, sprite_size) else {
            apply(rl);
            return;
        };
        apply_multires(rl, &tile);
    }
}

#[cfg(not(any(target_os = "emscripten", target_os = "android")))]
fn apply_multires(rl: &mut RaylibHandle, src: &Image) {
    #[cfg(target_os = "macos")]
    {
        let _ = (rl, src);
    }
    #[cfg(not(target_os = "macos"))]
    {
        let src_w = src.width() as u32;
        let src_h = src.height() as u32;
        if src_w == 0 || src_h == 0 {
            return;
        }
        let src_rgba = image_to_rgba(src);
        let scaled = scale_nearest(&src_rgba, src_w, src_h, 64, 64);
        rl.set_window_icon_rgba(scaled, 64, 64);
    }
}

#[cfg(not(any(target_os = "emscripten", target_os = "android")))]
fn slice_sprite_tile(sprites_bytes: &[u8], index: u32, sprite_size: i32) -> Option<Image> {
    if index < 1 || sprite_size < 1 {
        return None;
    }
    let full = Image::load_image_from_mem(".png", sprites_bytes).ok()?;
    let cols = full.width() / sprite_size;
    let rows = full.height() / sprite_size;
    if cols <= 0 || rows <= 0 {
        return None;
    }
    let total = (cols * rows) as u32;
    if index > total {
        return None;
    }
    let zero = (index - 1) as i32;
    let x = (zero % cols) * sprite_size;
    let y = (zero / cols) * sprite_size;
    Some(Image::from_image(
        &full,
        Rectangle {
            x: x as f32,
            y: y as f32,
            width: sprite_size as f32,
            height: sprite_size as f32,
        },
    ))
}

#[cfg(not(any(target_os = "emscripten", target_os = "android")))]
pub fn resolve_icns_for_export(
    config: &crate::config::Config,
    script_path: &std::path::Path,
) -> std::io::Result<Vec<u8>> {
    let source = sprite_icon_source(config, script_path)
        .or_else(|| Image::load_image_from_mem(".png", ICON_PNG).ok())
        .ok_or_else(|| std::io::Error::other("no usable icon source"))?;
    image_to_icns(&source)
}

#[cfg(not(any(target_os = "emscripten", target_os = "android")))]
fn sprite_icon_source(
    config: &crate::config::Config,
    script_path: &std::path::Path,
) -> Option<Image> {
    let index = config.icon.filter(|&i| i >= 1)?;
    let vfs = crate::vfs::FsBacked::from_script_path(script_path);
    let sprites_bytes = crate::vfs::VirtualFs::read_sprites(&vfs)?;
    slice_sprite_tile(&sprites_bytes, index, config.sprite_size)
}

#[cfg(not(any(target_os = "emscripten", target_os = "android")))]
fn image_to_icns(src: &Image) -> std::io::Result<Vec<u8>> {
    let src_w = src.width() as u32;
    let src_h = src.height() as u32;
    if src_w == 0 || src_h == 0 {
        return Err(std::io::Error::other("icon image has zero dimension"));
    }
    let src_rgba = image_to_rgba(src);

    let mut family = icns::IconFamily::new();
    for size in [256u32, 512, 1024] {
        let scaled = scale_nearest(&src_rgba, src_w, src_h, size, size);
        let img = icns::Image::from_data(icns::PixelFormat::RGBA, size, size, scaled)
            .map_err(|e| std::io::Error::other(format!("icns image: {e}")))?;
        family
            .add_icon(&img)
            .map_err(|e| std::io::Error::other(format!("icns add_icon: {e}")))?;
    }
    let mut out = Vec::new();
    family.write(&mut out)?;
    Ok(out)
}

#[cfg(not(any(target_os = "emscripten", target_os = "android")))]
fn image_to_rgba(img: &Image) -> Vec<u8> {
    let pixels = img.get_image_data();
    let mut out = Vec::with_capacity(pixels.len() * 4);
    for c in pixels.iter() {
        out.push(c.r);
        out.push(c.g);
        out.push(c.b);
        out.push(c.a);
    }
    out
}

#[cfg(not(any(target_os = "emscripten", target_os = "android")))]
fn scale_nearest(src: &[u8], src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> Vec<u8> {
    let mut dst = vec![0u8; (dst_w * dst_h * 4) as usize];
    for y in 0..dst_h {
        let sy = (y * src_h) / dst_h;
        for x in 0..dst_w {
            let sx = (x * src_w) / dst_w;
            let s = ((sy * src_w + sx) * 4) as usize;
            let d = ((y * dst_w + x) * 4) as usize;
            dst[d..d + 4].copy_from_slice(&src[s..s + 4]);
        }
    }
    dst
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scale_nearest_doubles_a_2x2_to_4x4() {
        // r g
        // b w
        #[rustfmt::skip]
        let src: Vec<u8> = vec![
            255, 0, 0, 255,   0, 255, 0, 255,
            0, 0, 255, 255,   255, 255, 255, 255,
        ];
        let dst = scale_nearest(&src, 2, 2, 4, 4);
        assert_eq!(dst.len(), 4 * 4 * 4);
        // Top-left quadrant should be all red.
        for y in 0..2 {
            for x in 0..2 {
                let i = (y * 4 + x) * 4;
                assert_eq!(&dst[i..i + 4], &[255, 0, 0, 255]);
            }
        }
        // Bottom-right should be white.
        for y in 2..4 {
            for x in 2..4 {
                let i = (y * 4 + x) * 4;
                assert_eq!(&dst[i..i + 4], &[255, 255, 255, 255]);
            }
        }
    }

    #[test]
    fn image_to_icns_returns_a_well_formed_container() {
        let src = Image::load_image_from_mem(".png", ICON_PNG).expect("decode embedded icon");
        let icns_bytes = image_to_icns(&src).expect("encode icns");
        // ICNS magic: "icns" header bytes.
        assert!(icns_bytes.len() > 8, "icns output too small");
        assert_eq!(&icns_bytes[..4], b"icns", "missing icns magic header");
        // Round-trip through the icns crate to confirm the entries are valid.
        let family =
            icns::IconFamily::read(std::io::Cursor::new(&icns_bytes)).expect("re-read icns");
        let icons = family.available_icons();
        assert!(
            icons.len() >= 3,
            "expected at least 3 icon entries, got {}",
            icons.len()
        );
    }
}
