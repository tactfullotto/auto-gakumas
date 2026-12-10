use serde::{Deserialize, Serialize};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::win_lifecycle::{
    decode_process_bytes, generate_hex_token, sanitize_env_path_str, JobObject, CREATE_NO_WINDOW,
};

const MAX_ROOT_PARENT_LEVELS: usize = 4;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthResponse {
    pub ok: bool,
    #[serde(default)]
    pub pid: Option<u64>,
    #[serde(default)]
    pub python_version: Option<String>,
    #[serde(default)]
    pub db_ok: Option<bool>,
    #[serde(default)]
    pub rust_ppo_available: Option<bool>,
    #[serde(default)]
    pub rust_ismcts_available: Option<bool>,
    #[serde(default)]
    pub logs_dir: Option<String>,
    #[serde(default)]
    pub configs_dir: Option<String>,
    #[serde(default)]
    pub mumu_instances: serde_json::Value,
}

pub fn allocate_free_port() -> Result<u16, String> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .map_err(|e| format!("Failed to bind ephemeral localhost port: {}", e))?;
    let port = listener
        .local_addr()
        .map_err(|e| format!("Failed to inspect bound localhost port: {}", e))?
        .port();
    drop(listener);
    if port == 0 {
        return Err("OS returned port 0 for ephemeral localhost binding".to_string());
    }
    Ok(port)
}

pub fn is_valid_app_root(dir: &Path) -> bool {
    dir.join("demo").is_dir() && dir.join("gakumas_library.db").is_file()
}

pub fn resolve_app_root_from(start_dir: &Path) -> Option<PathBuf> {
    let mut current: Option<&Path> = Some(start_dir);
    for _ in 0..=MAX_ROOT_PARENT_LEVELS {
        if let Some(dir) = current {
            if is_valid_app_root(dir) {
                return Some(dir.to_path_buf());
            }
            current = dir.parent();
        } else {
            break;
        }
    }
    None
}

pub fn resolve_app_root() -> Result<PathBuf, String> {
    let mut searched: Vec<PathBuf> = Vec::new();

    if let Ok(exe_path) = std::env::current_exe() {
        if let Some(exe_dir) = exe_path.parent() {
            searched.push(exe_dir.to_path_buf());
            if let Some(root) = resolve_app_root_from(exe_dir) {
                return Ok(root);
            }
        }
    }

    if let Ok(cwd) = std::env::current_dir() {
        if !searched.iter().any(|p| p == &cwd) {
            searched.push(cwd.clone());
            if let Some(root) = resolve_app_root_from(&cwd) {
                return Ok(root);
            }
        }
    }

    let searched_str = searched
        .iter()
        .map(|p| p.display().to_string())
        .collect::<Vec<_>>()
        .join("; ");
    Err(format!(
        "无法定位 AutoGakumas 根目录（需同时包含 demo/ 目录与 gakumas_library.db）。已检查起点及最多 {} 级父目录: {}",
        MAX_ROOT_PARENT_LEVELS, searched_str
    ))
}

fn query_python_version(python_exe: &Path) -> Option<(u32, u32)> {
    let output = Command::new(python_exe)
        .args(["-c", "import sys; print(sys.version_info[0], sys.version_info[1])"])
        .creation_flags(CREATE_NO_WINDOW)
        .stdin(Stdio::null())
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let mut parts = text.split_whitespace();
    let major: u32 = parts.next()?.parse().ok()?;
    let minor: u32 = parts.next()?.parse().ok()?;
    Some((major, minor))
}

fn query_py_launcher(ver_flag: &str) -> Option<PathBuf> {
    let output = Command::new("py.exe")
        .args([ver_flag, "-c", "import sys; print(sys.executable)"])
        .creation_flags(CREATE_NO_WINDOW)
        .stdin(Stdio::null())
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if text.is_empty() {
        return None;
    }
    let p = PathBuf::from(text);
    if p.is_file() { Some(p) } else { None }
}

/// Fast check (<150ms) verifying whether `python_exe` already has all required runtime
/// dependencies and an up-to-date native `gakumas_sim_rs` extension importable (when a
/// compatible prebuilt wheel exists for this Python ABI or `gakumas_sim_rs` is installed).
pub fn is_python_env_ready(python_exe: &Path, app_root: &Path) -> bool {
    let probe = "\
import importlib.metadata as m, pathlib, sys, pydantic, numpy, PIL, cv2, rich, maa
p = lambda s: tuple(int(x) for x in str(s).split('.') if x.isdigit())
abi = f'cp{sys.version_info[0]}{sys.version_info[1]}'
wdir = pathlib.Path('wheels')
whls = [
    w for w in (wdir.glob('gakumas_sim_rs-*.whl') if wdir.is_dir() else ())
    if (abi in w.name.lower() or 'abi3' in w.name.lower()) and 'win_amd64' in w.name.lower()
]
try:
    import gakumas_sim_rs
    assert hasattr(gakumas_sim_rs, 'RustISMCTSSearcher')
    try:
        ver = getattr(gakumas_sim_rs, '__version__', '') or m.version('gakumas_sim_rs')
    except Exception:
        ver = getattr(gakumas_sim_rs, '__version__', '0.0.0')
    iv = p(ver)
    assert not any(len(w.name.split('-')) > 2 and p(w.name.split('-')[1]) > iv for w in whls)
except ImportError:
    assert not whls
";
    let output = Command::new(python_exe)
        .args(["-c", probe])
        .current_dir(app_root)
        .creation_flags(CREATE_NO_WINDOW)
        .stdin(Stdio::null())
        .output();
    match output {
        Ok(o) => o.status.success(),
        Err(_) => false,
    }
}

fn collect_python_candidates(app_root: &Path) -> Vec<PathBuf> {
    let mut raw: Vec<PathBuf> = Vec::new();

    if let Ok(env_py) = std::env::var("AUTOGAKUMAS_PYTHON") {
        let cleaned = sanitize_env_path_str(&env_py);
        if !cleaned.is_empty() {
            raw.push(PathBuf::from(cleaned));
        }
    }

    raw.push(app_root.join("runtime").join("python").join("python.exe"));
    raw.push(app_root.join(".venv").join("Scripts").join("python.exe"));
    raw.push(
        crate::window_state::app_data_dir()
            .join(".venv")
            .join("Scripts")
            .join("python.exe"),
    );

    if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
        let cleaned = sanitize_env_path_str(&local_app_data);
        if !cleaned.is_empty() {
            let base = PathBuf::from(cleaned).join("Programs").join("Python");
            for ver_dir in ["Python312", "Python313", "Python311"] {
                raw.push(base.join(ver_dir).join("python.exe"));
            }
        }
    }

    for flag in ["-3.12", "-3.13", "-3.11"] {
        if let Some(p) = query_py_launcher(flag) {
            raw.push(p);
        }
    }

    if let Ok(user_profile) = std::env::var("USERPROFILE") {
        let cleaned = sanitize_env_path_str(&user_profile);
        if !cleaned.is_empty() {
            raw.push(
                PathBuf::from(cleaned)
                    .join(".local")
                    .join("bin")
                    .join("python.exe"),
            );
        }
    }

    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let cleaned = sanitize_env_path_str(&dir.to_string_lossy());
            if cleaned.is_empty() || cleaned.starts_with(r"\\") {
                continue;
            }
            let lower = cleaned.to_ascii_lowercase();
            if lower.contains("windowsapps") {
                continue;
            }
            raw.push(PathBuf::from(cleaned).join("python.exe"));
        }
    }

    let mut deduped: Vec<PathBuf> = Vec::new();
    for cand in raw {
        if !cand.is_file() {
            continue;
        }
        let lower = cand.to_string_lossy().to_ascii_lowercase();
        if deduped.iter().any(|p| p.to_string_lossy().to_ascii_lowercase() == lower) {
            continue;
        }
        deduped.push(cand);
    }
    deduped
}

/// Discovers Python interpreter in strict priority order:
/// 1. `--python <path>` CLI argument
/// 2. `AUTOGAKUMAS_PYTHON` environment variable
/// 3. `<app_root>\runtime\python\python.exe`
/// 4. `<app_root>\.venv\Scripts\python.exe`
/// 5. `%LOCALAPPDATA%\Programs\Python\Python312\python.exe` (and 313/311)
/// 6. `py.exe -3.12` (Windows Python Launcher)
/// 7. `%USERPROFILE%\.local\bin\python.exe` & `python.exe` on `PATH` (skipping WindowsApps stub)
///
/// Among candidates 2..7, prefers the first interpreter that already has all runtime packages
/// and `gakumas_sim_rs` ready; otherwise prefers exact CPython 3.12 (matching prebuilt cp312 wheel)
/// before 3.13+ or 3.10+.
pub fn discover_python(cli_python: Option<&Path>, app_root: &Path) -> Result<PathBuf, String> {
    if let Some(explicit) = cli_python {
        if explicit.is_file() {
            return Ok(explicit.to_path_buf());
        }
        return Err(format!(
            "命令行 --python 指定的 Python 解释器不存在: {}",
            explicit.display()
        ));
    }

    let candidates = collect_python_candidates(app_root);
    let mut best_exact_312: Option<PathBuf> = None;
    let mut best_312_plus: Option<PathBuf> = None;
    let mut first_valid: Option<PathBuf> = None;

    for cand in candidates {
        if let Some((major, minor)) = query_python_version(&cand) {
            if (major, minor) < (3, 10) {
                continue;
            }
            if is_python_env_ready(&cand, app_root) {
                return Ok(cand);
            }
            if (major, minor) == (3, 12) && best_exact_312.is_none() {
                best_exact_312 = Some(cand.clone());
            }
            if (major, minor) >= (3, 12) && best_312_plus.is_none() {
                best_312_plus = Some(cand.clone());
            }
            if first_valid.is_none() {
                first_valid = Some(cand);
            }
        }
    }

    if let Some(py) = best_exact_312.or(best_312_plus).or(first_valid) {
        return Ok(py);
    }

    Err(format!(
        "未找到可用的 Python 3.10+ 解释器。\n\
         已按优先级检查：\n\
         1. --python 参数 / AUTOGAKUMAS_PYTHON 环境变量\n\
         2. {}\n\
         3. {}\n\
         4. %LOCALAPPDATA%\\Programs\\Python\\Python312\\python.exe\n\
         5. py.exe -3.12 与 PATH 中的 python.exe",
        app_root.join("runtime").join("python").join("python.exe").display(),
        app_root.join(".venv").join("Scripts").join("python.exe").display(),
    ))
}

fn read_tail_of_file(path: &Path, max_lines: usize) -> String {
    let mut f = match File::open(path) {
        Ok(f) => f,
        Err(_) => return String::new(),
    };
    let mut content = String::new();
    if f.read_to_string(&mut content).is_err() {
        return String::new();
    }
    let lines: Vec<&str> = content.lines().collect();
    let start = lines.len().saturating_sub(max_lines);
    lines[start..].join("\n")
}

/// Ensures the Python runtime environment, required packages, Rust wheel, and `logs/` + `configs/`
/// subfolders are ready. Instant fast-path (<150ms) when already configured; automatically
/// provisions missing dependencies (or installs Python via `scripts/setup_env.ps1`) otherwise.
pub fn ensure_runtime_environment<F>(
    cli_python: Option<&Path>,
    app_root: &Path,
    logs_dir: &Path,
    configs_dir: &Path,
    on_status: F,
) -> Result<PathBuf, String>
where
    F: Fn(&str),
{
    let _ = fs::create_dir_all(logs_dir);
    let _ = fs::create_dir_all(configs_dir);

    if let Ok(py) = discover_python(cli_python, app_root) {
        if is_python_env_ready(&py, app_root) {
            return Ok(py);
        }

        // Explicit --python or existing Python found, but packages or Rust wheel missing:
        // run `python -m demo.env_bootstrap --setup` directly if cli_python was specified,
        // else prefer `scripts/setup_env.ps1` (which also creates `.venv` to avoid polluting global Python).
        on_status("检测到缺少依赖或加速模块，正在自动配置运行环境（首次运行可能需要 1~3 分钟）...");
        let setup_script = app_root.join("scripts").join("setup_env.ps1");
        if cli_python.is_none() && setup_script.is_file() {
            let output = Command::new("powershell.exe")
                .args([
                    "-NoProfile",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    &setup_script.to_string_lossy(),
                    "-NonInteractive",
                ])
                .current_dir(app_root)
                .env("AUTOGAKUMAS_LOGS_DIR", logs_dir)
                .env("AUTOGAKUMAS_CONFIGS_DIR", configs_dir)
                .creation_flags(CREATE_NO_WINDOW)
                .stdin(Stdio::null())
                .output();
            match output {
                Ok(out) if out.status.success() => {
                    if let Ok(ready_py) = discover_python(None, app_root) {
                        return Ok(ready_py);
                    }
                }
                Ok(out) => {
                    let tail = read_tail_of_file(&logs_dir.join("env_setup.log"), 20);
                    let stderr = decode_process_bytes(&out.stderr);
                    return Err(format!(
                        "自动配置运行环境失败 (setup_env.ps1 退出码 {:?})。\n{}\n--- env_setup.log ---\n{}",
                        out.status.code(),
                        stderr.trim(),
                        tail
                    ));
                }
                Err(e) => {
                    return Err(format!("无法启动 setup_env.ps1 自动配置脚本: {}", e));
                }
            }
        }

        let out = Command::new(&py)
            .args([
                "-m",
                "demo.env_bootstrap",
                "--setup",
                "--app-root",
                &app_root.to_string_lossy(),
                "--log-dir",
                &logs_dir.to_string_lossy(),
                "--configs-dir",
                &configs_dir.to_string_lossy(),
            ])
            .current_dir(app_root)
            .env("PYTHONUTF8", "1")
            .creation_flags(CREATE_NO_WINDOW)
            .stdin(Stdio::null())
            .output()
            .map_err(|e| format!("无法执行 demo.env_bootstrap: {}", e))?;
        if !out.status.success() {
            let tail = read_tail_of_file(&logs_dir.join("env_setup.log"), 20);
            let combined = format!(
                "{}\n{}",
                decode_process_bytes(&out.stdout).trim(),
                decode_process_bytes(&out.stderr).trim()
            );
            return Err(format!(
                "自动安装 Python 依赖失败 (退出码 {:?}):\n{}\n--- env_setup.log ---\n{}",
                out.status.code(),
                combined.trim(),
                tail
            ));
        }
        return Ok(py);
    }

    // No usable Python found at all -> invoke setup_env.ps1 to install Python 3.12 + .venv + packages
    let setup_script = app_root.join("scripts").join("setup_env.ps1");
    if !setup_script.is_file() {
        return discover_python(cli_python, app_root);
    }

    on_status("未检测到 Python 3.12，正在自动下载并配置运行环境（首次可能需要 2~5 分钟）...");
    let out = Command::new("powershell.exe")
        .args([
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            &setup_script.to_string_lossy(),
            "-NonInteractive",
        ])
        .current_dir(app_root)
        .env("AUTOGAKUMAS_LOGS_DIR", logs_dir)
        .env("AUTOGAKUMAS_CONFIGS_DIR", configs_dir)
        .creation_flags(CREATE_NO_WINDOW)
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("启动自动环境配置脚本失败: {}", e))?;

    if !out.status.success() {
        let tail = read_tail_of_file(&logs_dir.join("env_setup.log"), 20);
        let stderr = decode_process_bytes(&out.stderr);
        return Err(format!(
            "自动安装 Python 运行环境失败 (退出码 {:?})。\n{}\n--- env_setup.log ---\n{}",
            out.status.code(),
            stderr.trim(),
            tail
        ));
    }

    discover_python(cli_python, app_root)
}

pub struct BackendHandle {
    pub port: u16,
    pub token: String,
    pub pid: u32,
    pub log_file: PathBuf,
    child: Mutex<Option<Child>>,
    job: JobObject,
    shut_down: AtomicBool,
}

impl BackendHandle {
    pub fn spawn(
        app_root: PathBuf,
        python_exe: PathBuf,
        log_dir: &Path,
        configs_dir: &Path,
    ) -> Result<Self, String> {
        fs::create_dir_all(log_dir).map_err(|e| {
            format!(
                "创建日志目录失败 ({}): {}",
                log_dir.display(),
                e
            )
        })?;
        fs::create_dir_all(configs_dir).map_err(|e| {
            format!(
                "创建配置目录失败 ({}): {}",
                configs_dir.display(),
                e
            )
        })?;
        let log_file = log_dir.join("backend.log");
        let stdout_file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&log_file)
            .map_err(|e| format!("无法打开后端日志文件 ({}): {}", log_file.display(), e))?;
        let stderr_file = stdout_file
            .try_clone()
            .map_err(|e| format!("无法复制后端日志文件句柄: {}", e))?;

        let port = allocate_free_port()?;
        let token = generate_hex_token(16);
        let job = JobObject::new()?;

        let log_dir_str = log_dir.to_string_lossy().into_owned();
        let configs_dir_str = configs_dir.to_string_lossy().into_owned();

        let mut cmd = Command::new(&python_exe);
        cmd.args([
            "-m",
            "demo.desktop_main",
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
            "--desktop-token",
            &token,
            "--log-dir",
            &log_dir_str,
            "--configs-dir",
            &configs_dir_str,
        ])
        .current_dir(&app_root)
        .env("PYTHONUTF8", "1")
        .env("PYTHONIOENCODING", "utf-8")
        .env("NO_PROXY", "127.0.0.1,localhost")
        .env("no_proxy", "127.0.0.1,localhost")
        .env("AUTOGAKUMAS_LOGS_DIR", &log_dir_str)
        .env("AUTOGAKUMAS_CONFIGS_DIR", &configs_dir_str)
        .creation_flags(CREATE_NO_WINDOW)
        .stdin(Stdio::null())
        .stdout(Stdio::from(stdout_file))
        .stderr(Stdio::from(stderr_file));

        let mut child = cmd.spawn().map_err(|e| {
            format!(
                "启动 Python 后端失败 ({} -m demo.desktop_main): {}",
                python_exe.display(),
                e
            )
        })?;

        if let Err(err) = job.assign_child(&child) {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!("将后端进程绑定到 Win32 Job Object 失败: {}", err));
        }

        let pid = child.id();

        Ok(Self {
            port,
            token,
            pid,
            log_file,
            child: Mutex::new(Some(child)),
            job,
            shut_down: AtomicBool::new(false),
        })
    }

    pub fn main_url(&self) -> String {
        format!("http://127.0.0.1:{}/?desktop=1&token={}", self.port, self.token)
    }

    pub fn read_log_tail(&self, max_lines: usize) -> String {
        let mut f = match File::open(&self.log_file) {
            Ok(f) => f,
            Err(_) => return String::new(),
        };
        let mut content = String::new();
        if f.read_to_string(&mut content).is_err() {
            return String::new();
        }
        let lines: Vec<&str> = content.lines().collect();
        let start = lines.len().saturating_sub(max_lines);
        lines[start..].join("\n")
    }

    fn check_child_exited(&self) -> Option<String> {
        let mut guard = match self.child.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        if let Some(child) = guard.as_mut() {
            if let Ok(Some(status)) = child.try_wait() {
                return Some(format!("Python 后端提前退出 ({})", status));
            }
        }
        None
    }

    pub fn poll_health(
        &self,
        timeout: Duration,
    ) -> Result<(HealthResponse, serde_json::Value), String> {
        let deadline = Instant::now() + timeout;
        let mut last_err = String::from("未收到健康检查响应");

        while Instant::now() < deadline {
            if let Some(exit_msg) = self.check_child_exited() {
                let tail = self.read_log_tail(25);
                if tail.is_empty() {
                    return Err(exit_msg);
                }
                return Err(format!("{}\n--- backend.log ---\n{}", exit_msg, tail));
            }

            match http_request_local(
                self.port,
                "GET",
                "/api/desktop/health",
                &self.token,
                Duration::from_millis(800),
            ) {
                Ok((200, body)) => {
                    match serde_json::from_str::<serde_json::Value>(&body) {
                        Ok(raw_json) => {
                            match serde_json::from_value::<HealthResponse>(raw_json.clone()) {
                                Ok(parsed) if parsed.ok => return Ok((parsed, raw_json)),
                                Ok(parsed) => {
                                    last_err = format!("健康检查 ok=false: {:?}", parsed);
                                }
                                Err(e) => {
                                    last_err = format!("健康检查 JSON 结构解析失败: {}", e);
                                }
                            }
                        }
                        Err(e) => {
                            last_err = format!("健康检查 JSON 无效: {} (body={})", e, body);
                        }
                    }
                }
                Ok((status, body)) => {
                    last_err = format!("HTTP {} (body={})", status, body);
                }
                Err(e) => {
                    last_err = e;
                }
            }

            std::thread::sleep(Duration::from_millis(150));
        }

        let tail = self.read_log_tail(25);
        if tail.is_empty() {
            Err(format!(
                "等待后端健康检查超时 ({}s): {}",
                timeout.as_secs(),
                last_err
            ))
        } else {
            Err(format!(
                "等待后端健康检查超时 ({}s): {}\n--- backend.log ---\n{}",
                timeout.as_secs(),
                last_err,
                tail
            ))
        }
    }

    pub fn stop_all(&self) -> Result<(u16, String), String> {
        http_request_local(
            self.port,
            "POST",
            "/api/desktop/stop-all",
            &self.token,
            Duration::from_millis(2000),
        )
    }

    pub fn terminate_job(&self) {
        self.job.terminate_and_close();
    }

    pub fn wait_exit(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        loop {
            let done = {
                let mut guard = match self.child.lock() {
                    Ok(g) => g,
                    Err(p) => p.into_inner(),
                };
                match guard.as_mut() {
                    Some(child) => match child.try_wait() {
                        Ok(Some(_)) => {
                            *guard = None;
                            true
                        }
                        Ok(None) => false,
                        Err(_) => true,
                    },
                    None => true,
                }
            };
            if done {
                return true;
            }
            if Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(Duration::from_millis(40));
        }
    }

    /// Cleanly stops any active run via `/api/desktop/stop-all`, then closes & terminates the
    /// Win32 Job Object so zero orphan Python/PPO subprocesses survive. Idempotent.
    pub fn shutdown(&self) {
        if self.shut_down.swap(true, Ordering::SeqCst) {
            return;
        }
        let _ = http_request_local(
            self.port,
            "POST",
            "/api/desktop/stop-all",
            &self.token,
            Duration::from_millis(1200),
        );
        self.job.terminate_and_close();
        let _ = self.wait_exit(Duration::from_millis(1500));
    }
}

impl Drop for BackendHandle {
    fn drop(&mut self) {
        self.job.terminate_and_close();
        let _ = self.wait_exit(Duration::from_millis(500));
    }
}

fn http_request_local(
    port: u16,
    method: &str,
    path: &str,
    token: &str,
    timeout: Duration,
) -> Result<(u16, String), String> {
    let addr: SocketAddr = ([127, 0, 0, 1], port).into();
    let mut stream = TcpStream::connect_timeout(&addr, timeout)
        .map_err(|e| format!("connect 127.0.0.1:{} failed: {}", port, e))?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));

    let extra_header = if method == "POST" {
        "Content-Length: 0\r\n"
    } else {
        ""
    };
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nX-Desktop-Token: {token}\r\nAccept: application/json\r\n{extra_header}Connection: close\r\n\r\n"
    );
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("write HTTP request failed: {}", e))?;

    let mut raw = Vec::new();
    stream
        .read_to_end(&mut raw)
        .map_err(|e| format!("read HTTP response failed: {}", e))?;

    let header_end = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| "Malformed HTTP response (missing header terminator)".to_string())?;

    let header_str = String::from_utf8_lossy(&raw[..header_end]);
    let status_line = header_str
        .lines()
        .next()
        .ok_or_else(|| "Empty HTTP status line".to_string())?;
    let status_code: u16 = status_line
        .split_whitespace()
        .nth(1)
        .ok_or_else(|| format!("Malformed HTTP status line: {}", status_line))?
        .parse()
        .map_err(|e| format!("Invalid HTTP status code: {}", e))?;

    let is_chunked = header_str.lines().any(|line| {
        let lower = line.to_ascii_lowercase();
        lower.starts_with("transfer-encoding:") && lower.contains("chunked")
    });

    let body_bytes = &raw[header_end + 4..];
    let decoded = if is_chunked {
        decode_chunked_body(body_bytes)?
    } else {
        body_bytes.to_vec()
    };

    let body = String::from_utf8_lossy(&decoded).into_owned();
    Ok((status_code, body))
}

fn decode_chunked_body(mut data: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    loop {
        let line_end = data
            .windows(2)
            .position(|w| w == b"\r\n")
            .ok_or_else(|| "Malformed chunked body (missing size CRLF)".to_string())?;
        let size_str = std::str::from_utf8(&data[..line_end])
            .map_err(|e| format!("Invalid UTF-8 in chunk size: {}", e))?
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let size = usize::from_str_radix(size_str, 16)
            .map_err(|e| format!("Invalid hex chunk size '{}': {}", size_str, e))?;
        data = &data[line_end + 2..];
        if size == 0 {
            break;
        }
        if data.len() < size + 2 {
            return Err("Truncated HTTP chunk body".to_string());
        }
        out.extend_from_slice(&data[..size]);
        data = &data[size + 2..];
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn free_port_allocation_is_nonzero_and_bindable() {
        let port = allocate_free_port().expect("allocate free port");
        assert!(port > 0);
        let listener = TcpListener::bind(("127.0.0.1", port))
            .expect("allocated port should be immediately bindable");
        assert_eq!(listener.local_addr().unwrap().port(), port);
    }

    #[test]
    fn resolve_app_root_walks_up_to_4_levels() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "autogakumas_root_test_{}_{}",
            std::process::id(),
            nanos
        ));

        fs::create_dir_all(root.join("demo")).unwrap();
        fs::write(root.join("gakumas_library.db"), b"sqlite").unwrap();

        let lvl2 = root.join("desktop_app").join("target");
        let lvl4 = lvl2.join("release").join("deps");
        let lvl5 = lvl4.join("too_deep");
        fs::create_dir_all(&lvl5).unwrap();

        assert_eq!(resolve_app_root_from(&root), Some(root.clone()));
        assert_eq!(resolve_app_root_from(&lvl2), Some(root.clone()));
        assert_eq!(resolve_app_root_from(&lvl4), Some(root.clone()));
        assert_eq!(resolve_app_root_from(&lvl5), None);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn decode_chunked_body_decodes_multi_chunk_json() {
        let raw = b"a\r\n{\"ok\":true\r\n1\r\n}\r\n0\r\n\r\n";
        let decoded = decode_chunked_body(raw).expect("decode chunked");
        assert_eq!(decoded, br#"{"ok":true}"#);
    }
}
