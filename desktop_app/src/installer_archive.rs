use crc32fast::Hasher as Crc32Hasher;
use flate2::read::DeflateDecoder;
use flate2::write::DeflateEncoder;
use flate2::Compression;
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub const TRAILER_MAGIC: [u8; 8] = *b"AGKMSET1";
pub const TRAILER_SIZE: usize = 32;
pub const APP_VERSION: &str = "0.2.0-preview.1";

const COMP_STORE: u8 = 0;
const COMP_DEFLATE: u8 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrailerFooter {
    pub stub_len: u64,
    pub payload_len: u64,
    pub payload_crc32: u32,
    pub file_count: u32,
}

impl TrailerFooter {
    pub fn to_bytes(&self) -> [u8; TRAILER_SIZE] {
        let mut buf = [0u8; TRAILER_SIZE];
        buf[0..8].copy_from_slice(&TRAILER_MAGIC);
        buf[8..16].copy_from_slice(&self.stub_len.to_le_bytes());
        buf[16..24].copy_from_slice(&self.payload_len.to_le_bytes());
        buf[24..28].copy_from_slice(&self.payload_crc32.to_le_bytes());
        buf[28..32].copy_from_slice(&self.file_count.to_le_bytes());
        buf
    }

    #[allow(dead_code)]
    pub fn from_bytes(buf: &[u8; TRAILER_SIZE]) -> Option<Self> {
        if buf[0..8] != TRAILER_MAGIC {
            return None;
        }
        let stub_len = u64::from_le_bytes(buf[8..16].try_into().ok()?);
        let payload_len = u64::from_le_bytes(buf[16..24].try_into().ok()?);
        let payload_crc32 = u32::from_le_bytes(buf[24..28].try_into().ok()?);
        let file_count = u32::from_le_bytes(buf[28..32].try_into().ok()?);
        Some(Self {
            stub_len,
            payload_len,
            payload_crc32,
            file_count,
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PackSummary {
    pub file_count: u32,
    pub stub_bytes: u64,
    pub uncompressed_bytes: u64,
    pub payload_bytes: u64,
    pub total_exe_bytes: u64,
    pub payload_crc32: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InstallManifest {
    pub version: String,
    pub installed_at_unix: u64,
    pub installed_files: Vec<String>,
}

#[allow(dead_code)]
pub fn inspect_exe_trailer(exe_path: &Path) -> Result<Option<TrailerFooter>, String> {
    let mut file = File::open(exe_path)
        .map_err(|e| format!("无法打开可执行文件 {}: {}", exe_path.display(), e))?;
    let total_len = file
        .metadata()
        .map_err(|e| format!("读取文件大小失败: {}", e))?
        .len();
    if total_len < TRAILER_SIZE as u64 {
        return Ok(None);
    }
    file.seek(SeekFrom::End(-(TRAILER_SIZE as i64)))
        .map_err(|e| format!("定位安装包尾部失败: {}", e))?;
    let mut buf = [0u8; TRAILER_SIZE];
    file.read_exact(&mut buf)
        .map_err(|e| format!("读取安装包尾部失败: {}", e))?;
    let Some(footer) = TrailerFooter::from_bytes(&buf) else {
        return Ok(None);
    };
    let expected_total = footer
        .stub_len
        .checked_add(footer.payload_len)
        .and_then(|v| v.checked_add(TRAILER_SIZE as u64));
    if expected_total != Some(total_len) {
        return Err(format!(
            "安装包结构校验失败: stub={} payload={} total={}",
            footer.stub_len, footer.payload_len, total_len
        ));
    }
    Ok(Some(footer))
}

pub fn validate_relative_archive_path(rel: &str) -> Result<PathBuf, String> {
    if rel.is_empty() {
        return Err("归档路径为空".to_string());
    }
    if rel.contains('\0') || rel.contains(':') || rel.starts_with('/') || rel.starts_with('\\') {
        return Err(format!("检测到非法归档路径: {}", rel));
    }
    let mut clean = PathBuf::new();
    for seg in rel.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." || seg.contains('\\') {
            return Err(format!("检测到越界或非法归档路径段: {}", rel));
        }
        let p = Path::new(seg);
        let mut comps = p.components();
        match (comps.next(), comps.next()) {
            (Some(Component::Normal(c)), None) => clean.push(c),
            _ => return Err(format!("检测到非法路径组件: {}", rel)),
        }
    }
    if clean.as_os_str().is_empty() {
        return Err(format!("归档路径解析为空: {}", rel));
    }
    Ok(clean)
}

fn should_store_uncompressed(rel_path: &str) -> bool {
    let lower = rel_path.to_ascii_lowercase();
    lower.ends_with(".png")
        || lower.ends_with(".whl")
        || lower.ends_with(".jpg")
        || lower.ends_with(".jpeg")
        || lower.ends_with(".webp")
        || lower.ends_with(".zip")
        || lower.ends_with(".gz")
        || lower.ends_with(".7z")
}

fn should_skip_source_rel(rel_path: &str) -> bool {
    let lower = rel_path.to_ascii_lowercase();
    if lower == "demo/state" || lower.starts_with("demo/state/") {
        return true;
    }
    if lower.contains("/__pycache__/") || lower.starts_with("__pycache__/") {
        return true;
    }
    if lower.ends_with(".pyc") || lower.ends_with(".pyo") {
        return true;
    }
    false
}

fn collect_files_recursive(
    base: &Path,
    cur: &Path,
    out: &mut Vec<(String, PathBuf)>,
) -> Result<(), String> {
    let entries = fs::read_dir(cur)
        .map_err(|e| format!("读取源目录失败 ({}): {}", cur.display(), e))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("遍历目录项失败: {}", e))?;
        let path = entry.path();
        let meta = entry
            .metadata()
            .map_err(|e| format!("读取元数据失败 ({}): {}", path.display(), e))?;
        let rel = path
            .strip_prefix(base)
            .map_err(|e| format!("计算相对路径失败: {}", e))?;
        let rel_str = rel
            .components()
            .map(|c| c.as_os_str().to_string_lossy().into_owned())
            .collect::<Vec<_>>()
            .join("/");
        if should_skip_source_rel(&rel_str) {
            continue;
        }
        if meta.is_dir() {
            collect_files_recursive(base, &path, out)?;
        } else if meta.is_file() {
            validate_relative_archive_path(&rel_str)?;
            out.push((rel_str, path));
        }
    }
    Ok(())
}

struct HashingWriter<W: Write> {
    inner: W,
    hasher: Crc32Hasher,
    written: u64,
}

impl<W: Write> HashingWriter<W> {
    fn new(inner: W) -> Self {
        Self {
            inner,
            hasher: Crc32Hasher::new(),
            written: 0,
        }
    }

    fn write_all_hashed(&mut self, data: &[u8]) -> io::Result<()> {
        self.inner.write_all(data)?;
        self.hasher.update(data);
        self.written += data.len() as u64;
        Ok(())
    }

    fn finish(self) -> (W, u64, u32) {
        (self.inner, self.written, self.hasher.finalize())
    }
}

#[allow(dead_code)]
pub fn pack_directory_to_installer(
    stub_exe: &Path,
    source_dir: &Path,
    output_exe: &Path,
) -> Result<PackSummary, String> {
    if !stub_exe.is_file() {
        return Err(format!("安装器 stub 不存在: {}", stub_exe.display()));
    }
    if !source_dir.is_dir() {
        return Err(format!("打包源目录不存在: {}", source_dir.display()));
    }
    if let Some(parent) = output_exe.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("创建输出目录失败 ({}): {}", parent.display(), e))?;
        }
    }

    let mut files: Vec<(String, PathBuf)> = Vec::new();
    collect_files_recursive(source_dir, source_dir, &mut files)?;
    files.sort_by(|a, b| a.0.cmp(&b.0));

    let stub_bytes = fs::read(stub_exe)
        .map_err(|e| format!("读取 stub 文件失败 ({}): {}", stub_exe.display(), e))?;
    let stub_len = stub_bytes.len() as u64;

    let tmp_out = output_exe.with_extension("exe.tmp");
    let out_file = File::create(&tmp_out)
        .map_err(|e| format!("创建临时安装包失败 ({}): {}", tmp_out.display(), e))?;
    let mut writer = BufWriter::with_capacity(1024 * 1024, out_file);

    writer
        .write_all(&stub_bytes)
        .map_err(|e| format!("写入 stub 失败: {}", e))?;

    let mut payload_writer = HashingWriter::new(writer);
    let mut uncompressed_total: u64 = 0;

    for (rel_str, full_path) in &files {
        let raw = fs::read(full_path)
            .map_err(|e| format!("读取文件失败 ({}): {}", full_path.display(), e))?;
        let uncomp_len = raw.len() as u64;
        uncompressed_total += uncomp_len;

        let mut file_hasher = Crc32Hasher::new();
        file_hasher.update(&raw);
        let file_crc32 = file_hasher.finalize();

        let (comp_mode, stored_bytes): (u8, Vec<u8>) = if should_store_uncompressed(rel_str) {
            (COMP_STORE, raw)
        } else {
            let mut enc = DeflateEncoder::new(Vec::new(), Compression::new(6));
            enc.write_all(&raw)
                .map_err(|e| format!("压缩 {} 失败: {}", rel_str, e))?;
            let compressed = enc
                .finish()
                .map_err(|e| format!("完成压缩 {} 失败: {}", rel_str, e))?;
            if compressed.len() < raw.len() {
                (COMP_DEFLATE, compressed)
            } else {
                (COMP_STORE, raw)
            }
        };

        let path_bytes = rel_str.as_bytes();
        if path_bytes.len() > u16::MAX as usize {
            return Err(format!("文件路径过长: {}", rel_str));
        }

        payload_writer
            .write_all_hashed(&(path_bytes.len() as u16).to_le_bytes())
            .map_err(|e| format!("写入归档头失败: {}", e))?;
        payload_writer
            .write_all_hashed(path_bytes)
            .map_err(|e| format!("写入路径失败: {}", e))?;
        payload_writer
            .write_all_hashed(&[comp_mode])
            .map_err(|e| format!("写入压缩标记失败: {}", e))?;
        payload_writer
            .write_all_hashed(&uncomp_len.to_le_bytes())
            .map_err(|e| format!("写入原始长度失败: {}", e))?;
        payload_writer
            .write_all_hashed(&(stored_bytes.len() as u64).to_le_bytes())
            .map_err(|e| format!("写入压缩长度失败: {}", e))?;
        payload_writer
            .write_all_hashed(&file_crc32.to_le_bytes())
            .map_err(|e| format!("写入文件 CRC32 失败: {}", e))?;
        payload_writer
            .write_all_hashed(&stored_bytes)
            .map_err(|e| format!("写入文件数据失败: {}", e))?;
    }

    let (mut writer, payload_len, payload_crc32) = payload_writer.finish();
    let footer = TrailerFooter {
        stub_len,
        payload_len,
        payload_crc32,
        file_count: files.len() as u32,
    };
    writer
        .write_all(&footer.to_bytes())
        .map_err(|e| format!("写入安装包尾部失败: {}", e))?;
    writer
        .flush()
        .map_err(|e| format!("刷新输出缓冲失败: {}", e))?;
    drop(writer);

    if output_exe.exists() {
        let _ = fs::remove_file(output_exe);
    }
    fs::rename(&tmp_out, output_exe).map_err(|e| {
        let _ = fs::remove_file(&tmp_out);
        format!("重命名最终安装包失败 ({}): {}", output_exe.display(), e)
    })?;

    Ok(PackSummary {
        file_count: files.len() as u32,
        stub_bytes: stub_len,
        uncompressed_bytes: uncompressed_total,
        payload_bytes: payload_len,
        total_exe_bytes: stub_len + payload_len + TRAILER_SIZE as u64,
        payload_crc32,
    })
}

fn verify_payload_crc32(exe_path: &Path, footer: &TrailerFooter) -> Result<(), String> {
    let mut file = File::open(exe_path)
        .map_err(|e| format!("打开安装包校验失败: {}", e))?;
    file.seek(SeekFrom::Start(footer.stub_len))
        .map_err(|e| format!("定位数据区失败: {}", e))?;
    let mut reader = BufReader::with_capacity(1024 * 1024, file.take(footer.payload_len));
    let mut hasher = Crc32Hasher::new();
    let mut buf = vec![0u8; 256 * 1024];
    let mut total_read: u64 = 0;
    loop {
        let n = reader
            .read(&mut buf)
            .map_err(|e| format!("校验安装包数据失败: {}", e))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total_read += n as u64;
    }
    if total_read != footer.payload_len {
        return Err(format!(
            "安装包数据长度不完整: expected={}, actual={}",
            footer.payload_len, total_read
        ));
    }
    let actual_crc = hasher.finalize();
    if actual_crc != footer.payload_crc32 {
        return Err(format!(
            "安装包完整性校验失败 (CRC32 不匹配: expected={:#010x}, actual={:#010x})，文件可能已损坏",
            footer.payload_crc32, actual_crc
        ));
    }
    Ok(())
}

fn read_u16_le<R: Read>(r: &mut R) -> Result<u16, String> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)
        .map_err(|e| format!("读取归档字段失败: {}", e))?;
    Ok(u16::from_le_bytes(b))
}

fn read_u32_le<R: Read>(r: &mut R) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)
        .map_err(|e| format!("读取归档字段失败: {}", e))?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64_le<R: Read>(r: &mut R) -> Result<u64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)
        .map_err(|e| format!("读取归档字段失败: {}", e))?;
    Ok(u64::from_le_bytes(b))
}

#[allow(dead_code)]
pub fn extract_installer_payload<F>(
    exe_path: &Path,
    footer: &TrailerFooter,
    target_dir: &Path,
    mut on_progress: F,
) -> Result<(Vec<String>, u64), String>
where
    F: FnMut(u32, u32, &str),
{
    on_progress(0, footer.file_count, "正在校验安装包完整性 (CRC32)...");
    verify_payload_crc32(exe_path, footer)?;

    fs::create_dir_all(target_dir)
        .map_err(|e| format!("创建安装目录失败 ({}): {}", target_dir.display(), e))?;

    let mut file = File::open(exe_path)
        .map_err(|e| format!("打开安装包读取失败: {}", e))?;
    file.seek(SeekFrom::Start(footer.stub_len))
        .map_err(|e| format!("定位数据包失败: {}", e))?;
    let mut reader = BufReader::with_capacity(1024 * 1024, file.take(footer.payload_len));

    let mut installed_files: Vec<String> = Vec::with_capacity(footer.file_count as usize);
    let mut total_uncompressed: u64 = 0;

    for idx in 0..footer.file_count {
        let path_len = read_u16_le(&mut reader)? as usize;
        let mut path_buf = vec![0u8; path_len];
        reader
            .read_exact(&mut path_buf)
            .map_err(|e| format!("读取归档文件名失败: {}", e))?;
        let rel_str = String::from_utf8(path_buf)
            .map_err(|e| format!("归档文件名不是合法 UTF-8: {}", e))?;
        let safe_rel = validate_relative_archive_path(&rel_str)?;

        let mut mode_buf = [0u8; 1];
        reader
            .read_exact(&mut mode_buf)
            .map_err(|e| format!("读取压缩模式失败: {}", e))?;
        let comp_mode = mode_buf[0];

        let uncomp_len = read_u64_le(&mut reader)?;
        let comp_len = read_u64_le(&mut reader)?;
        let expected_crc = read_u32_le(&mut reader)?;

        let mut comp_data = vec![0u8; comp_len as usize];
        reader
            .read_exact(&mut comp_data)
            .map_err(|e| format!("读取归档文件 {} 数据失败: {}", rel_str, e))?;

        let raw_data: Vec<u8> = match comp_mode {
            COMP_STORE => comp_data,
            COMP_DEFLATE => {
                let mut dec = DeflateDecoder::new(&comp_data[..]);
                let mut out = Vec::with_capacity(uncomp_len as usize);
                dec.read_to_end(&mut out)
                    .map_err(|e| format!("解压文件 {} 失败: {}", rel_str, e))?;
                out
            }
            other => return Err(format!("不支持的压缩方式 {} ({})", other, rel_str)),
        };

        if raw_data.len() as u64 != uncomp_len {
            return Err(format!(
                "文件 {} 解压长度不一致: expected={}, actual={}",
                rel_str,
                uncomp_len,
                raw_data.len()
            ));
        }
        let mut hasher = Crc32Hasher::new();
        hasher.update(&raw_data);
        let actual_crc = hasher.finalize();
        if actual_crc != expected_crc {
            return Err(format!(
                "文件 {} CRC32 校验失败: expected={:#010x}, actual={:#010x}",
                rel_str, expected_crc, actual_crc
            ));
        }

        let dst_path = target_dir.join(&safe_rel);
        if let Some(parent) = dst_path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("创建目录失败 ({}): {}", parent.display(), e))?;
        }
        fs::write(&dst_path, &raw_data)
            .map_err(|e| format!("写入文件失败 ({}): {}", dst_path.display(), e))?;

        total_uncompressed += uncomp_len;
        installed_files.push(rel_str.clone());

        if idx == 0 || (idx + 1) % 25 == 0 || idx + 1 == footer.file_count {
            on_progress(idx + 1, footer.file_count, &rel_str);
        }
    }

    // Write standalone Uninstall.exe (pure PE stub without appended payload)
    let uninstall_path = target_dir.join("Uninstall.exe");
    let mut stub_in = File::open(exe_path)
        .map_err(|e| format!("读取卸载程序存根失败: {}", e))?;
    let mut stub_out = File::create(&uninstall_path)
        .map_err(|e| format!("创建 Uninstall.exe 失败 ({}): {}", uninstall_path.display(), e))?;
    let mut limited = std::io::Read::by_ref(&mut stub_in).take(footer.stub_len);
    let copied = io::copy(&mut limited, &mut stub_out)
        .map_err(|e| format!("写入 Uninstall.exe 失败: {}", e))?;
    if copied != footer.stub_len {
        return Err(format!(
            "Uninstall.exe 写入不完整: expected={}, copied={}",
            footer.stub_len, copied
        ));
    }

    // Ensure dedicated writable logs/ and configs/ subfolders exist
    let _ = fs::create_dir_all(target_dir.join("logs"));
    let _ = fs::create_dir_all(target_dir.join("configs"));

    let now_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let manifest = InstallManifest {
        version: APP_VERSION.to_string(),
        installed_at_unix: now_unix,
        installed_files: installed_files.clone(),
    };
    let manifest_json = serde_json::to_string_pretty(&manifest)
        .map_err(|e| format!("序列化安装清单失败: {}", e))?;
    fs::write(target_dir.join(".install_manifest.json"), manifest_json.as_bytes())
        .map_err(|e| format!("写入 .install_manifest.json 失败: {}", e))?;

    Ok((installed_files, total_uncompressed + footer.stub_len))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unique_tmp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "autogakumas_archive_test_{}_{}_{}",
            tag,
            std::process::id(),
            nanos
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn pack_inspect_extract_roundtrip_and_stub_size_parity() {
        let root = unique_tmp_dir("roundtrip");
        let stub = root.join("stub.exe");
        let src = root.join("src");
        let out_exe = root.join("AutoGakumas-Setup-test.exe");
        let install_dir = root.join("installed");

        let fake_stub = b"MZ_FAKE_PE_STUB_BINARY_CONTENT_0123456789ABCDEF".to_vec();
        fs::write(&stub, &fake_stub).unwrap();

        fs::create_dir_all(src.join("demo")).unwrap();
        fs::create_dir_all(src.join("cards")).unwrap();
        fs::create_dir_all(src.join("demo").join("state")).unwrap(); // must be skipped!
        fs::write(src.join("demo").join("hello.py"), "print('AutoGakumas你好')\n".repeat(40)).unwrap();
        fs::write(src.join("cards").join("icon.png"), vec![0x89, 0x50, 0x4E, 0x47, 1, 2, 3, 4]).unwrap();
        fs::write(src.join("demo").join("state").join("forbidden.json"), "{}").unwrap();

        let summary = pack_directory_to_installer(&stub, &src, &out_exe).expect("pack installer");
        assert_eq!(summary.file_count, 2);
        assert_eq!(summary.stub_bytes, fake_stub.len() as u64);

        let footer = inspect_exe_trailer(&out_exe)
            .expect("inspect trailer")
            .expect("footer present");
        assert_eq!(footer.file_count, 2);
        assert_eq!(footer.stub_len, fake_stub.len() as u64);

        // Plain stub has no trailer
        assert!(inspect_exe_trailer(&stub).unwrap().is_none());

        let (files, _bytes) =
            extract_installer_payload(&out_exe, &footer, &install_dir, |_, _, _| {})
                .expect("extract payload");
        assert_eq!(files.len(), 2);
        assert_eq!(
            fs::read_to_string(install_dir.join("demo").join("hello.py")).unwrap(),
            "print('AutoGakumas你好')\n".repeat(40)
        );
        assert_eq!(
            fs::read(install_dir.join("cards").join("icon.png")).unwrap(),
            vec![0x89, 0x50, 0x4E, 0x47, 1, 2, 3, 4]
        );
        assert!(!install_dir.join("demo").join("state").exists());
        assert_eq!(fs::read(install_dir.join("Uninstall.exe")).unwrap(), fake_stub);
        assert!(install_dir.join("logs").is_dir());
        assert!(install_dir.join("configs").is_dir());
        assert!(install_dir.join(".install_manifest.json").is_file());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn corrupted_payload_rejected_by_crc32() {
        let root = unique_tmp_dir("corrupt");
        let stub = root.join("stub.exe");
        let src = root.join("src");
        let out_exe = root.join("corrupt.exe");
        let install_dir = root.join("installed");

        fs::write(&stub, b"MZ_STUB_TEST").unwrap();
        fs::create_dir_all(&src).unwrap();
        fs::write(src.join("a.txt"), "hello world".repeat(10)).unwrap();

        pack_directory_to_installer(&stub, &src, &out_exe).unwrap();
        let footer = inspect_exe_trailer(&out_exe).unwrap().unwrap();

        // Flip 1 byte in the payload region
        let mut bytes = fs::read(&out_exe).unwrap();
        let flip_idx = (footer.stub_len as usize) + 5;
        bytes[flip_idx] ^= 0xFF;
        fs::write(&out_exe, &bytes).unwrap();

        let err = extract_installer_payload(&out_exe, &footer, &install_dir, |_, _, _| {})
            .expect_err("corrupted archive must fail CRC32");
        assert!(err.contains("CRC32"));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn path_traversal_rejected() {
        for bad in [
            "",
            "../evil.dll",
            "demo/../../evil.dll",
            "/etc/passwd",
            "\\Windows\\System32\\x.dll",
            "C:/evil.exe",
            "a\\b.txt",
            "demo/./x.py",
        ] {
            assert!(
                validate_relative_archive_path(bad).is_err(),
                "expected rejection for {:?}",
                bad
            );
        }
        assert!(validate_relative_archive_path("demo/web/app.js").is_ok());
    }
}
