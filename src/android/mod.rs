//! Android NativeActivity entry point and `AAssetManager`-backed `VirtualFs`.
//!
//! Boot order on Android:
//! 1. `android_main(app: AndroidApp)` initializes `android_logger` so all
//!    `crate::msg::*` logs appear in `adb logcat` under tag `Usagi`.
//! 2. Registers `app.internal_data_path()` with `crate::save::set_android_data_dir`
//!    so saves, settings, keymaps, and pad maps persist inside the app's
//!    private sandbox (`/data/data/<package>/files/`).
//! 3. Registers `app` with `crate::backend::handle::set_android_app` so the
//!    Vulkan swapchain (`VK_KHR_android_surface`), lifecycle events
//!    (`InitWindow`, `TerminateWindow`, `Pause`, `Resume`, `WindowResized`),
//!    touch input, and virtual touch gamepad overlay operate seamlessly.
//! 4. Loads the game from APK `assets/`:
//!    - If `assets/game.usagi` exists, decodes it into `BundleBacked` VFS.
//!    - Otherwise serves loose files (`main.lua`, `sprites.png`, `sfx/*.wav`,
//!      `music/*`, `shaders/*`, `data/*`, etc.) directly from `AAssetManager`
//!      via `AndroidAssetFs`.
//! 5. Launches `crate::session::run(vfs, false)`.

use crate::bundle::Bundle;
use crate::vfs::{BundleBacked, MUSIC_EXTS, VirtualFs, is_meta_chunk};
use android_activity::AndroidApp;
use ndk::asset::AssetManager;
use std::collections::HashMap;
use std::ffi::CString;
use std::io::Read;
use std::rc::Rc;
use std::time::SystemTime;

/// Android NativeActivity entry point exported by `libusagi.so`.
#[unsafe(no_mangle)]
pub fn android_main(app: AndroidApp) {
    android_logger::init_once(
        android_logger::Config::default()
            .with_max_level(log::LevelFilter::Info)
            .with_tag("Usagi"),
    );

    log::info!(
        "Usagi v{} starting on Android (Vulkan 1.1+ / AAudio)",
        env!("CARGO_PKG_VERSION")
    );

    if let Some(data_dir) = app.internal_data_path() {
        let _ = std::fs::create_dir_all(&data_dir);
        crate::save::set_android_data_dir(data_dir);
    }

    let asset_manager = app.asset_manager();
    crate::backend::handle::set_android_app(app);

    let vfs: Rc<dyn VirtualFs> = if let Some(bundle_bytes) = read_asset_bytes(&asset_manager, "game.usagi") {
        match Bundle::deserialize(&mut std::io::Cursor::new(&bundle_bytes)) {
            Ok(bundle) => {
                log::info!("Loaded APK bundle assets/game.usagi ({} bytes)", bundle_bytes.len());
                Rc::new(BundleBacked::new(bundle))
            }
            Err(e) => {
                log::error!("Failed to parse assets/game.usagi: {e}; falling back to loose assets/");
                Rc::new(AndroidAssetFs::new(asset_manager))
            }
        }
    } else {
        log::info!("Loading loose game project from APK assets/");
        Rc::new(AndroidAssetFs::new(asset_manager))
    };

    if let Err(e) = crate::session::run(vfs, false) {
        log::error!("Usagi session exited with error: {e}");
    }
}

/// VirtualFs backed directly by Android's `AAssetManager` (APK `assets/`).
pub struct AndroidAssetFs {
    assets: AssetManager,
}

impl AndroidAssetFs {
    pub fn new(assets: AssetManager) -> Self {
        Self { assets }
    }

    fn read_asset(&self, path: &str) -> Option<Vec<u8>> {
        read_asset_bytes(&self.assets, path)
    }

    fn list_dir(&self, dir: &str) -> Vec<String> {
        let Ok(cdir) = CString::new(dir) else {
            return Vec::new();
        };
        let Some(mut adir) = self.assets.open_dir(&cdir) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        while let Some(name) = adir.next() {
            if let Ok(s) = name.to_str() {
                out.push(s.to_string());
            }
        }
        out
    }
}

fn read_asset_bytes(assets: &AssetManager, path: &str) -> Option<Vec<u8>> {
    let cpath = CString::new(path).ok()?;
    let mut asset = assets.open(&cpath)?;
    let mut buf = Vec::new();
    asset.read_to_end(&mut buf).ok()?;
    Some(buf)
}

fn safe_rel_path(rel: &str) -> bool {
    if rel.is_empty() || rel.contains('\\') || rel.starts_with('/') {
        return false;
    }
    rel.split('/')
        .all(|seg| !seg.is_empty() && seg != "." && seg != "..")
}

fn module_candidates(name: &str) -> Option<Vec<String>> {
    if name.is_empty() || name.contains(['/', '\\']) {
        return None;
    }
    let rel = name.replace('.', "/");
    if rel
        .split('/')
        .any(|seg| seg.is_empty() || seg == "." || seg == "..")
    {
        return None;
    }
    Some(vec![format!("{rel}.lua"), format!("{rel}/init.lua")])
}

impl VirtualFs for AndroidAssetFs {
    fn script_name(&self) -> String {
        "assets/main.lua".to_string()
    }

    fn read_script(&self) -> Option<Vec<u8>> {
        self.read_asset("main.lua")
    }

    fn read_sprites(&self) -> Option<Vec<u8>> {
        self.read_asset("sprites.png")
    }

    fn sprites_mtime(&self) -> Option<SystemTime> {
        None
    }

    fn read_palette(&self) -> Option<Vec<u8>> {
        self.read_asset("palette.png")
    }

    fn palette_mtime(&self) -> Option<SystemTime> {
        None
    }

    fn sfx_stems(&self) -> Vec<String> {
        self.list_dir("sfx")
            .into_iter()
            .filter_map(|name| name.strip_suffix(".wav").map(String::from))
            .collect()
    }

    fn read_sfx(&self, stem: &str) -> Option<Vec<u8>> {
        self.read_asset(&format!("sfx/{stem}.wav"))
    }

    fn sfx_manifest(&self) -> HashMap<String, SystemTime> {
        HashMap::new()
    }

    fn music_entries(&self) -> Vec<(String, String)> {
        self.list_dir("music")
            .into_iter()
            .filter_map(|name| {
                let dot = name.rfind('.')?;
                let stem = &name[..dot];
                let ext = name[dot + 1..].to_ascii_lowercase();
                if !MUSIC_EXTS.contains(&ext.as_str()) {
                    return None;
                }
                Some((stem.to_string(), ext))
            })
            .collect()
    }

    fn read_music(&self, stem: &str, ext: &str) -> Option<Vec<u8>> {
        self.read_asset(&format!("music/{stem}.{ext}"))
    }

    fn music_manifest(&self) -> HashMap<String, SystemTime> {
        HashMap::new()
    }

    fn read_module(&self, mod_name: &str) -> Option<(Vec<u8>, String)> {
        let candidates = module_candidates(mod_name)?;
        for rel in candidates {
            if let Some(bytes) = self.read_asset(&rel) {
                if is_meta_chunk(&bytes) {
                    return None;
                }
                return Some((bytes, format!("assets/{rel}")));
            }
        }
        None
    }

    fn read_file(&self, rel: &str) -> Option<Vec<u8>> {
        if !safe_rel_path(rel) {
            return None;
        }
        self.read_asset(rel)
    }

    fn supports_reload(&self) -> bool {
        false
    }

    fn project_name_hint(&self) -> Option<String> {
        Some("usagi-android".to_string())
    }
}
