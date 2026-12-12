//! Desktop/CLI binary entry point for Usagi (delegates to the shared `usagi` library crate).

use std::process::ExitCode;

fn main() -> ExitCode {
    #[cfg(not(target_os = "android"))]
    {
        usagi::run_cli()
    }
    #[cfg(target_os = "android")]
    {
        ExitCode::SUCCESS
    }
}
