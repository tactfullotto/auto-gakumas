use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=AutoGakumas.manifest");

    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_env = std::env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    if target_os == "windows" && target_env == "msvc" {
        let manifest_dir = PathBuf::from(
            std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR not set"),
        );
        let manifest = manifest_dir.join("AutoGakumas.manifest");
        if manifest.exists() {
            println!("cargo:rustc-link-arg-bin=AutoGakumas=/MANIFEST:EMBED");
            println!(
                "cargo:rustc-link-arg-bin=AutoGakumas=/MANIFESTINPUT:{}",
                manifest.display()
            );
        }
    }
}
