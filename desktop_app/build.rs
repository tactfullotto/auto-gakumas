use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn render_brand_rgba(size: u32) -> Vec<u8> {
    let mut rgba = vec![0u8; (size * size * 4) as usize];
    let center = (size as f32 - 1.0) * 0.5;
    let scale = size as f32 / 32.0;
    let radius = 14.2_f32 * scale;

    for y in 0..size {
        for x in 0..size {
            let dx = x as f32 - center;
            let dy = y as f32 - center;
            let nx = (dx.abs() / radius).powf(4.0);
            let ny = (dy.abs() / radius).powf(4.0);
            let dist = (nx + ny).powf(0.25);

            let idx = ((y * size + x) * 4) as usize;
            if dist <= 1.06 {
                let alpha = if dist <= 0.96 {
                    255u8
                } else {
                    (((1.06 - dist) / 0.10).clamp(0.0, 1.0) * 255.0) as u8
                };

                let t = ((x + y) as f32 / (2.0 * (size - 1) as f32)).clamp(0.0, 1.0);
                let mut r = 255.0 * (1.0 - t) + 92.0 * t;
                let mut g = 94.0 * (1.0 - t) + 108.0 * t;
                let mut b = 126.0 * (1.0 - t) + 255.0 * t;

                let adx = dx.abs() / scale;
                let ady = dy.abs() / scale;
                let star = (adx * 0.36 + ady).min(ady * 0.36 + adx);
                if star < 3.6 && (adx + ady) < 10.5 {
                    let blend = (1.0 - (star / 3.6)).clamp(0.0, 1.0);
                    r = r * (1.0 - blend) + 255.0 * blend;
                    g = g * (1.0 - blend) + 250.0 * blend;
                    b = b * (1.0 - blend) + 235.0 * blend;
                } else if ((adx * adx + ady * ady).sqrt()) < 2.2 {
                    r = 255.0;
                    g = 252.0;
                    b = 240.0;
                }

                rgba[idx] = r.round().clamp(0.0, 255.0) as u8;
                rgba[idx + 1] = g.round().clamp(0.0, 255.0) as u8;
                rgba[idx + 2] = b.round().clamp(0.0, 255.0) as u8;
                rgba[idx + 3] = alpha;
            }
        }
    }

    rgba
}

fn build_dib_entry(size: u32) -> Vec<u8> {
    let rgba = render_brand_rgba(size);
    let xor_len = (size * size * 4) as usize;
    let and_stride = (((size + 31) / 32) * 4) as usize;
    let and_len = and_stride * (size as usize);

    let mut out = Vec::with_capacity(40 + xor_len + and_len);
    // BITMAPINFOHEADER (40 bytes)
    out.extend_from_slice(&40u32.to_le_bytes()); // biSize
    out.extend_from_slice(&(size as i32).to_le_bytes()); // biWidth
    out.extend_from_slice(&((size * 2) as i32).to_le_bytes()); // biHeight (XOR + AND)
    out.extend_from_slice(&1u16.to_le_bytes()); // biPlanes
    out.extend_from_slice(&32u16.to_le_bytes()); // biBitCount
    out.extend_from_slice(&0u32.to_le_bytes()); // biCompression (BI_RGB)
    out.extend_from_slice(&((xor_len + and_len) as u32).to_le_bytes()); // biSizeImage
    out.extend_from_slice(&0i32.to_le_bytes()); // biXPelsPerMeter
    out.extend_from_slice(&0i32.to_le_bytes()); // biYPelsPerMeter
    out.extend_from_slice(&0u32.to_le_bytes()); // biClrUsed
    out.extend_from_slice(&0u32.to_le_bytes()); // biClrImportant

    // XOR bitmap: bottom-up BGRA
    for y in (0..size).rev() {
        for x in 0..size {
            let idx = ((y * size + x) * 4) as usize;
            out.push(rgba[idx + 2]); // B
            out.push(rgba[idx + 1]); // G
            out.push(rgba[idx]); // R
            out.push(rgba[idx + 3]); // A
        }
    }

    // AND mask: bottom-up 1-bpp (1 = transparent, 0 = opaque)
    for y in (0..size).rev() {
        let mut row = vec![0u8; and_stride];
        for x in 0..size {
            let idx = ((y * size + x) * 4) as usize;
            if rgba[idx + 3] < 128 {
                let byte_i = (x / 8) as usize;
                let bit_i = 7 - (x % 8);
                row[byte_i] |= 1u8 << bit_i;
            }
        }
        out.extend_from_slice(&row);
    }

    out
}

fn generate_multi_res_ico(out_path: &Path) -> Result<(), String> {
    let sizes: &[u32] = &[16, 32, 48, 64, 128];
    let images: Vec<(u32, Vec<u8>)> = sizes.iter().map(|&s| (s, build_dib_entry(s))).collect();

    let mut ico = Vec::new();
    // ICONDIR
    ico.extend_from_slice(&0u16.to_le_bytes()); // idReserved
    ico.extend_from_slice(&1u16.to_le_bytes()); // idType = ICON
    ico.extend_from_slice(&(images.len() as u16).to_le_bytes()); // idCount

    let mut offset: u32 = 6 + (images.len() as u32) * 16;
    for (size, data) in &images {
        let dim = if *size >= 256 { 0u8 } else { *size as u8 };
        ico.push(dim); // bWidth
        ico.push(dim); // bHeight
        ico.push(0u8); // bColorCount
        ico.push(0u8); // bReserved
        ico.extend_from_slice(&1u16.to_le_bytes()); // wPlanes
        ico.extend_from_slice(&32u16.to_le_bytes()); // wBitCount
        ico.extend_from_slice(&(data.len() as u32).to_le_bytes()); // dwBytesInRes
        ico.extend_from_slice(&offset.to_le_bytes()); // dwImageOffset
        offset += data.len() as u32;
    }

    for (_, data) in &images {
        ico.extend_from_slice(data);
    }

    fs::write(out_path, &ico).map_err(|e| format!("Failed to write {}: {}", out_path.display(), e))
}

fn find_rc_exe() -> Option<PathBuf> {
    if let Ok(env_rc) = std::env::var("RC") {
        let p = PathBuf::from(env_rc.trim());
        if p.is_file() {
            return Some(p);
        }
    }
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let cand = dir.join("rc.exe");
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    let kits_root = PathBuf::from(r"C:\Program Files (x86)\Windows Kits\10\bin");
    if let Ok(entries) = fs::read_dir(&kits_root) {
        let mut versions: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect();
        versions.sort();
        versions.reverse();
        for ver in versions {
            for arch in ["x64", "x86"] {
                let cand = ver.join(arch).join("rc.exe");
                if cand.is_file() {
                    return Some(cand);
                }
            }
        }
    }
    None
}

fn compile_win32_resources(out_dir: &Path) -> Option<PathBuf> {
    let rc_exe = find_rc_exe()?;
    let ico_path = out_dir.join("autogakumas.ico");
    if let Err(e) = generate_multi_res_ico(&ico_path) {
        println!("cargo:warning={}", e);
        return None;
    }

    let escaped_ico = ico_path.display().to_string().replace('\\', "\\\\");
    let rc_content = format!(
        r#"1 ICON "{ico}"

1 VERSIONINFO
FILEVERSION 0,2,0,2
PRODUCTVERSION 0,2,0,2
FILEFLAGSMASK 0x3fL
FILEFLAGS 0x0L
FILEOS 0x40004L
FILETYPE 0x1L
FILESUBTYPE 0x0L
BEGIN
    BLOCK "StringFileInfo"
    BEGIN
        BLOCK "040904b0"
        BEGIN
            VALUE "CompanyName", "AutoGakumas"
            VALUE "FileDescription", "AutoGakumas H.I.F Desktop & Installer"
            VALUE "FileVersion", "0.2.0.2"
            VALUE "InternalName", "AutoGakumas"
            VALUE "OriginalFilename", "AutoGakumas.exe"
            VALUE "ProductName", "AutoGakumas"
            VALUE "ProductVersion", "0.2.0-preview.2"
        END
    END
    BLOCK "VarFileInfo"
    BEGIN
        VALUE "Translation", 0x0409, 1200
    END
END
"#,
        ico = escaped_ico
    );

    let rc_path = out_dir.join("app_resources.rc");
    if let Err(e) = fs::write(&rc_path, rc_content.as_bytes()) {
        println!("cargo:warning=Failed to write {}: {}", rc_path.display(), e);
        return None;
    }

    let res_path = out_dir.join("app_resources.res");
    let output = Command::new(&rc_exe)
        .args([
            "/nologo",
            "/fo",
            &res_path.to_string_lossy(),
            &rc_path.to_string_lossy(),
        ])
        .output();

    match output {
        Ok(out) if out.status.success() && res_path.is_file() => Some(res_path),
        Ok(out) => {
            println!(
                "cargo:warning=rc.exe failed (code {:?}): {} {}",
                out.status.code(),
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            None
        }
        Err(e) => {
            println!("cargo:warning=Failed to invoke rc.exe ({}): {}", rc_exe.display(), e);
            None
        }
    }
}

fn main() {
    println!("cargo:rerun-if-changed=AutoGakumas.manifest");
    println!("cargo:rerun-if-changed=build.rs");

    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_env = std::env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    if target_os == "windows" && target_env == "msvc" {
        let manifest_dir = PathBuf::from(
            std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR not set"),
        );
        let out_dir = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR not set"));
        let manifest = manifest_dir.join("AutoGakumas.manifest");
        let res_opt = compile_win32_resources(&out_dir);

        for bin_name in ["AutoGakumas", "AutoGakumasSetup"] {
            if manifest.exists() {
                println!("cargo:rustc-link-arg-bin={}=/MANIFEST:EMBED", bin_name);
                println!(
                    "cargo:rustc-link-arg-bin={}=/MANIFESTINPUT:{}",
                    bin_name,
                    manifest.display()
                );
            }
            if let Some(ref res_path) = res_opt {
                println!(
                    "cargo:rustc-link-arg-bin={}={}",
                    bin_name,
                    res_path.display()
                );
            }
        }
    }
}
