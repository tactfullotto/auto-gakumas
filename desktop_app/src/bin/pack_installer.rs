#[path = "../installer_archive.rs"]
mod installer_archive;

use std::path::PathBuf;
use std::process::ExitCode;

use serde_json::json;

use installer_archive::pack_directory_to_installer;

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let mut stub: Option<PathBuf> = None;
    let mut source: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--stub" => stub = args.next().map(PathBuf::from),
            "--source" => source = args.next().map(PathBuf::from),
            "--output" => output = args.next().map(PathBuf::from),
            "--help" | "-h" => {
                println!(
                    "Usage: pack_installer --stub <AutoGakumasSetup.exe> --source <dist/AutoGakumas-win64> --output <dist/AutoGakumas-Setup-0.1.0-x64.exe>"
                );
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("Unknown argument: {}", other);
                return ExitCode::FAILURE;
            }
        }
    }

    let (Some(stub_path), Some(source_path), Some(output_path)) = (stub, source, output) else {
        eprintln!("Missing required arguments: --stub, --source, --output");
        return ExitCode::FAILURE;
    };

    match pack_directory_to_installer(&stub_path, &source_path, &output_path) {
        Ok(summary) => {
            println!(
                "{}",
                json!({
                    "ok": true,
                    "output": output_path.display().to_string(),
                    "file_count": summary.file_count,
                    "stub_bytes": summary.stub_bytes,
                    "uncompressed_bytes": summary.uncompressed_bytes,
                    "payload_bytes": summary.payload_bytes,
                    "total_exe_bytes": summary.total_exe_bytes,
                    "payload_crc32": format!("{:#010x}", summary.payload_crc32),
                })
            );
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("pack_installer failed: {}", err);
            ExitCode::FAILURE
        }
    }
}
