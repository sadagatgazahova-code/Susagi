//! Usagi: rapid 2D game prototyping with Lua, powered by Vulkan 1.1+
//! on Desktop (Linux, macOS, Windows) and Android (NativeActivity + AAudio).

#[cfg(target_os = "android")]
pub mod android;
pub mod backend;

mod api;
mod assets;
mod bundle;
mod cli;
mod config;
mod diag;
mod effect;
mod error;
mod font;
#[cfg(not(any(target_os = "emscripten", target_os = "android")))]
mod font_bake;
mod game_id;
mod icon;
mod input;
mod keymap;
#[cfg(not(any(target_os = "emscripten", target_os = "android")))]
mod loveify;
mod menu_items;
mod msg;
mod pad_map;
mod palette;
mod pause;
mod pixels;
mod preprocess;
mod project_name;
mod render;
mod save;
mod session;
mod settings;
mod shader;
mod vfs;

// Desktop-only developer tools, capture, CLI subcommands, and exporters.
#[cfg(not(any(target_os = "emscripten", target_os = "android")))]
mod capture;
#[cfg(not(any(target_os = "emscripten", target_os = "android")))]
mod export;
#[cfg(not(any(target_os = "emscripten", target_os = "android")))]
mod init;
#[cfg(not(any(target_os = "emscripten", target_os = "android")))]
mod launcher;
#[cfg(not(any(target_os = "emscripten", target_os = "android")))]
mod macos_app;
#[cfg(not(any(target_os = "emscripten", target_os = "android")))]
mod refresh;
#[cfg(not(any(target_os = "emscripten", target_os = "android")))]
mod templates;
#[cfg(not(any(target_os = "emscripten", target_os = "android")))]
mod tools;
#[cfg(not(any(target_os = "emscripten", target_os = "android")))]
mod update;

pub use error::{Error, Result};

#[cfg(not(target_os = "android"))]
use bundle::Bundle;
#[cfg(not(target_os = "android"))]
use std::path::Path;
#[cfg(not(target_os = "android"))]
use std::process::ExitCode;
#[cfg(not(target_os = "android"))]
use vfs::{BundleBacked, FsBacked};

#[cfg(not(any(target_os = "emscripten", target_os = "android")))]
use clap::{Parser, Subcommand};
#[cfg(not(any(target_os = "emscripten", target_os = "android")))]
use export::ExportTarget;

#[cfg(not(any(target_os = "emscripten", target_os = "android")))]
const AFTER_HELP: &str = "\
Manual: https://usagiengine.com
Book:   https://book.usagiengine.com

Run with no command to open a launcher window: drop a .lua file or a project folder onto it to start dev mode.";

#[cfg(not(any(target_os = "emscripten", target_os = "android")))]
#[derive(Parser)]
#[command(
    name = "usagi",
    version,
    about = "Rapid 2D game prototyping with Lua (Vulkan backend)",
    after_help = AFTER_HELP
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,
}

#[cfg(not(any(target_os = "emscripten", target_os = "android")))]
#[derive(Subcommand)]
enum Command {
    /// Run a game (no live-reload). Defaults to the current directory.
    Run {
        /// Path to a .lua file or a directory with main.lua. Defaults to ".".
        path: Option<String>,
    },
    /// Run a game with live-reload on save. F5 resets state. Defaults to
    /// the current directory.
    Dev {
        /// Path to a .lua file or a directory with main.lua. Defaults to ".".
        path: Option<String>,
    },
    /// Bootstrap a new project (main.lua, .luarc.json, .gitignore, LSP
    /// stubs, embedded docs). Defaults to the current directory.
    Init {
        /// Directory to initialize. Defaults to ".". Created if missing.
        path: Option<String>,
    },
    /// Open the Usagi tools window (jukebox, tile picker). Defaults to
    /// the current directory.
    Tools {
        /// Path to the game project (dir or .lua file). Defaults to ".".
        path: Option<String>,
    },
    /// Inspect or wipe the local template cache.
    Templates {
        #[command(subcommand)]
        cmd: TemplatesCmd,
    },
    /// Export a game as shippable artifacts (zips per platform + `.usagi`
    /// bundle + Android project). Defaults to the current directory.
    Export {
        /// Path to a .lua file or a directory with main.lua. Defaults to ".".
        path: Option<String>,
        /// Output path. Defaults to `export/` for `all`,
        /// `<name>.usagi` for `bundle`, `<name>-<target>.zip` otherwise.
        #[arg(short, long)]
        output: Option<String>,
        /// Target platform (`all`, `bundle`, `linux`, `linux-aarch64`,
        /// `macos`, `windows`, `web`, `android`, `host`).
        #[arg(long, value_enum, default_value_t = ExportTarget::All)]
        target: ExportTarget,
        #[arg(long, conflicts_with = "template_url")]
        template_path: Option<String>,
        #[arg(long)]
        template_url: Option<String>,
        #[arg(long)]
        no_cache: bool,
        #[arg(long)]
        web_shell: Option<String>,
    },
    /// Update the usagi binary in place to the latest GitHub release.
    Update,
    /// Re-sync engine-managed files (USAGI.md, meta/usagi.lua,
    /// .luarc.json) from the running engine version.
    Refresh {
        path: Option<String>,
        #[arg(short, long, conflicts_with = "dry_run")]
        yes: bool,
        #[arg(long, conflicts_with = "yes")]
        dry_run: bool,
    },
    /// Font asset commands.
    Font {
        #[command(subcommand)]
        cmd: FontCmd,
    },
    /// One-time port of an Usagi project to a Love2D 11.5 project.
    Loveify { src: String, dst: String },
}

#[cfg(not(any(target_os = "emscripten", target_os = "android")))]
#[derive(Subcommand)]
enum FontCmd {
    Bake {
        ttf: String,
        size: u32,
        #[arg(short, long, default_value = "font.png")]
        out: String,
        #[arg(long, default_value = "all", conflicts_with = "no_cjk")]
        scripts: String,
        #[arg(long, hide_short_help = true)]
        no_cjk: bool,
    },
}

#[cfg(not(any(target_os = "emscripten", target_os = "android")))]
#[derive(Subcommand)]
enum TemplatesCmd {
    List,
    Clear,
}

#[cfg(not(target_os = "android"))]
pub fn run_cli() -> ExitCode {
    #[cfg(target_os = "emscripten")]
    {
        return finish(start_session("/game.usagi", false));
    }

    #[cfg(not(target_os = "emscripten"))]
    {
        if let Some(bundle) = Bundle::load_from_current_exe() {
            return finish(run_bundled(bundle));
        }
        let cli = Cli::parse();
        let result = match cli.command {
            None => launcher::run(),
            Some(Command::Run { path }) => start_session(path.as_deref().unwrap_or("."), false),
            Some(Command::Dev { path }) => start_session(path.as_deref().unwrap_or("."), true),
            Some(Command::Init { path }) => init::run(path.as_deref().unwrap_or(".")),
            Some(Command::Tools { path }) => tools::run(Some(path.as_deref().unwrap_or("."))),
            Some(Command::Templates { cmd }) => run_templates_cmd(cmd),
            Some(Command::Export {
                path,
                output,
                target,
                template_path,
                template_url,
                no_cache,
                web_shell,
            }) => export::run(
                path.as_deref().unwrap_or("."),
                output.as_deref(),
                target,
                template_path.as_deref(),
                template_url.as_deref(),
                no_cache,
                web_shell.as_deref(),
            ),
            Some(Command::Update) => update::run(),
            Some(Command::Refresh { path, yes, dry_run }) => {
                refresh::run(path.as_deref().unwrap_or("."), yes, dry_run)
            }
            Some(Command::Font { cmd }) => run_font_cmd(cmd),
            Some(Command::Loveify { src, dst }) => {
                loveify::run(&src, &dst).map_err(crate::Error::Cli)
            }
        };
        finish(result)
    }
}

#[cfg(not(target_os = "android"))]
fn finish(result: Result<()>) -> ExitCode {
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            crate::msg::err!("{e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(not(target_os = "android"))]
fn start_session(path_arg: &str, dev: bool) -> Result<()> {
    if Path::new(path_arg)
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("usagi"))
    {
        if dev {
            return Err(Error::Cli(
                "live-reload (`usagi dev`) only works on source projects, not .usagi bundles"
                    .into(),
            ));
        }
        let bundle = Bundle::load_from_path(Path::new(path_arg))
            .map_err(|e| Error::Cli(format!("loading bundle from {path_arg}: {e}")))?;
        return run_bundled(bundle);
    }

    let script_path = cli::resolve_script_path(path_arg)?;
    let vfs = std::rc::Rc::new(FsBacked::from_script_path(Path::new(&script_path)));
    session::run(vfs, dev)
}

#[cfg(not(target_os = "android"))]
fn run_bundled(bundle: Bundle) -> Result<()> {
    let vfs = std::rc::Rc::new(BundleBacked::new(bundle));
    session::run(vfs, false)
}

#[cfg(not(any(target_os = "emscripten", target_os = "android")))]
fn run_font_cmd(cmd: FontCmd) -> Result<()> {
    match cmd {
        FontCmd::Bake {
            ttf,
            size,
            out,
            scripts,
            no_cjk,
        } => {
            let spec = if no_cjk {
                eprintln!("warning: --no-cjk is deprecated; use --scripts all,-cjk instead");
                "all,-cjk".to_string()
            } else {
                scripts
            };
            let selected = font_bake::parse_scripts(&spec).map_err(crate::Error::Cli)?;
            font_bake::run(
                std::path::Path::new(&ttf),
                size,
                std::path::Path::new(&out),
                &selected,
            )
            .map_err(crate::Error::Cli)
        }
    }
}

#[cfg(not(any(target_os = "emscripten", target_os = "android")))]
fn run_templates_cmd(cmd: TemplatesCmd) -> Result<()> {
    let root = templates::cache_templates_root()?;
    match cmd {
        TemplatesCmd::List => templates::list_cache(&root),
        TemplatesCmd::Clear => templates::clear_cache(&root),
    }
}
