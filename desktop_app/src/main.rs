#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod backend;
mod tray;
mod win_lifecycle;
mod window_state;

use std::fs;
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::json;
use tao::dpi::{LogicalSize, PhysicalPosition};
use tao::event::{Event, WindowEvent};
use tao::event_loop::{ControlFlow, EventLoopBuilder};
use tao::window::WindowBuilder;
use tray_icon::menu::MenuEvent;
use tray_icon::{MouseButton, MouseButtonState, TrayIconEvent};
use wry::{WebContext, WebViewBuilder};

use crate::backend::{
    discover_python, ensure_runtime_environment, resolve_app_root, BackendHandle,
};
use crate::tray::{build_window_icon, create_tray_icon, TrayAction};
use crate::win_lifecycle::{
    acquire_single_instance, attach_parent_console_if_needed, show_error_dialog, SingletonOutcome,
    CREATE_NO_WINDOW, WINDOW_TITLE,
};
use crate::window_state::{
    resolve_configs_dir, resolve_logs_dir, webview2_data_dir, WindowState, MIN_HEIGHT, MIN_WIDTH,
};

const SPLASH_HTML: &str = r#"<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>AutoGakumas</title>
<style>
  :root {
    color-scheme: dark;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 100%;
    height: 100%;
    background: radial-gradient(circle at 20% 20%, #1d2238 0%, #0f121e 55%, #090b12 100%);
    color: #eef1ff;
    font-family: "Segoe UI", "Microsoft YaHei UI", system-ui, -apple-system, sans-serif;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
    user-select: none;
  }
  .card {
    width: min(560px, 90vw);
    padding: 36px 40px;
    border-radius: 18px;
    background: rgba(20, 24, 40, 0.86);
    border: 1px solid rgba(132, 148, 255, 0.22);
    box-shadow: 0 24px 64px rgba(0, 0, 0, 0.55);
    text-align: center;
  }
  .badge {
    width: 64px;
    height: 64px;
    margin: 0 auto 20px;
    border-radius: 16px;
    background: linear-gradient(135deg, #ff5e7e 0%, #5c6cff 100%);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 30px;
    font-weight: 700;
    color: #fffdf5;
    box-shadow: 0 10px 28px rgba(108, 108, 255, 0.35);
  }
  h1 {
    font-size: 22px;
    font-weight: 600;
    letter-spacing: 0.4px;
    margin-bottom: 10px;
  }
  .status {
    font-size: 14px;
    color: #b7c2ea;
    line-height: 1.6;
    margin-bottom: 24px;
  }
  .spinner {
    width: 36px;
    height: 36px;
    margin: 0 auto 14px;
    border: 3px solid rgba(130, 145, 255, 0.22);
    border-top-color: #ff6b8b;
    border-right-color: #6b7cff;
    border-radius: 50%;
    animation: spin 0.9s linear infinite;
  }
  .error-box {
    display: none;
    margin-top: 16px;
    padding: 12px 14px;
    border-radius: 10px;
    background: rgba(239, 68, 68, 0.14);
    border: 1px solid rgba(248, 113, 113, 0.38);
    color: #fecaca;
    font-family: Consolas, "Cascadia Mono", monospace;
    font-size: 12px;
    text-align: left;
    white-space: pre-wrap;
    word-break: break-word;
    max-height: 220px;
    overflow: auto;
    user-select: text;
  }
  @keyframes spin {
    to { transform: rotate(360deg); }
  }
</style>
</head>
<body>
  <div class="card">
    <div class="badge">★</div>
    <h1>AutoGakumas · H.I.F 桌面端</h1>
    <div id="spinner" class="spinner"></div>
    <p id="status" class="status">正在启动 AutoGakumas 引擎 (Rust PPO + SO-ISMCTS)...</p>
    <pre id="error-box" class="error-box"></pre>
  </div>
  <script>
    window.__setSplashStatus = function(msg) {
      var st = document.getElementById('status');
      if (st) st.textContent = String(msg || '');
    };
    window.__setSplashError = function(msg) {
      var sp = document.getElementById('spinner');
      var st = document.getElementById('status');
      var eb = document.getElementById('error-box');
      if (sp) sp.style.display = 'none';
      if (st) st.textContent = 'AutoGakumas 后端引擎启动失败，请查看错误详情或通过托盘菜单打开日志目录：';
      if (eb) {
        eb.style.display = 'block';
        eb.textContent = String(msg || 'Unknown error');
      }
    };
  </script>
</body>
</html>
"#;

#[derive(Debug, Default)]
struct CliArgs {
    smoke_test: bool,
    setup_env: bool,
    smoke_out: Option<PathBuf>,
    python: Option<PathBuf>,
    log_dir: Option<PathBuf>,
    configs_dir: Option<PathBuf>,
    show_help: bool,
}

fn parse_cli_args() -> Result<CliArgs, String> {
    let mut parsed = CliArgs::default();
    let mut args = std::env::args().skip(1);

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--smoke-test" => parsed.smoke_test = true,
            "--setup-env" => parsed.setup_env = true,
            "--help" | "-h" => parsed.show_help = true,
            "--smoke-out" => {
                let val = args
                    .next()
                    .ok_or_else(|| "Missing path after --smoke-out".to_string())?;
                parsed.smoke_out = Some(PathBuf::from(val));
            }
            "--python" => {
                let val = args
                    .next()
                    .ok_or_else(|| "Missing path after --python".to_string())?;
                parsed.python = Some(PathBuf::from(val));
            }
            "--log-dir" => {
                let val = args
                    .next()
                    .ok_or_else(|| "Missing path after --log-dir".to_string())?;
                parsed.log_dir = Some(PathBuf::from(val));
            }
            "--configs-dir" => {
                let val = args
                    .next()
                    .ok_or_else(|| "Missing path after --configs-dir".to_string())?;
                parsed.configs_dir = Some(PathBuf::from(val));
            }
            other if other.starts_with("--smoke-out=") => {
                parsed.smoke_out = Some(PathBuf::from(&other["--smoke-out=".len()..]));
            }
            other if other.starts_with("--python=") => {
                parsed.python = Some(PathBuf::from(&other["--python=".len()..]));
            }
            other if other.starts_with("--log-dir=") => {
                parsed.log_dir = Some(PathBuf::from(&other["--log-dir=".len()..]));
            }
            other if other.starts_with("--configs-dir=") => {
                parsed.configs_dir = Some(PathBuf::from(&other["--configs-dir=".len()..]));
            }
            unknown => {
                return Err(format!("Unknown argument: {}", unknown));
            }
        }
    }

    Ok(parsed)
}

#[derive(Debug)]
enum UserEvent {
    SplashStatus(String),
    BackendReady(String),
    BackendFailed(String),
    TrayIcon(TrayIconEvent),
    Menu(MenuEvent),
}

fn write_smoke_output(path: Option<&PathBuf>, value: &serde_json::Value) {
    let text = serde_json::to_string_pretty(value).unwrap_or_else(|_| value.to_string());
    if let Some(out_path) = path {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        let _ = fs::write(out_path, text.as_bytes());
    }
    println!("{}", text);
}

fn run_setup_env_cli(args: &CliArgs) -> ExitCode {
    attach_parent_console_if_needed();

    let app_root = match resolve_app_root() {
        Ok(root) => root,
        Err(err) => {
            eprintln!("AutoGakumas setup error: {}", err);
            return ExitCode::FAILURE;
        }
    };
    let logs_path = resolve_logs_dir(Some(&app_root), args.log_dir.as_deref());
    let configs_path = resolve_configs_dir(Some(&app_root), args.configs_dir.as_deref());

    match ensure_runtime_environment(
        args.python.as_deref(),
        &app_root,
        &logs_path,
        &configs_path,
        |msg| println!("[AutoGakumas Setup] {}", msg),
    ) {
        Ok(py) => {
            println!(
                "{}",
                json!({
                    "ok": true,
                    "python": py.display().to_string(),
                    "logs_dir": logs_path.display().to_string(),
                    "configs_dir": configs_path.display().to_string(),
                })
            );
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("AutoGakumas environment setup failed: {}", err);
            ExitCode::FAILURE
        }
    }
}

fn run_smoke_test(args: &CliArgs) -> ExitCode {
    attach_parent_console_if_needed();

    let app_root = match resolve_app_root() {
        Ok(root) => root,
        Err(err) => {
            write_smoke_output(args.smoke_out.as_ref(), &json!({ "ok": false, "error": err }));
            return ExitCode::FAILURE;
        }
    };

    let logs_path = resolve_logs_dir(Some(&app_root), args.log_dir.as_deref());
    let configs_path = resolve_configs_dir(Some(&app_root), args.configs_dir.as_deref());

    let python_exe = match discover_python(args.python.as_deref(), &app_root) {
        Ok(py) => py,
        Err(err) => {
            write_smoke_output(args.smoke_out.as_ref(), &json!({ "ok": false, "error": err }));
            return ExitCode::FAILURE;
        }
    };

    let backend = match BackendHandle::spawn(app_root, python_exe, &logs_path, &configs_path) {
        Ok(b) => b,
        Err(err) => {
            write_smoke_output(args.smoke_out.as_ref(), &json!({ "ok": false, "error": err }));
            return ExitCode::FAILURE;
        }
    };

    let (health, raw_health) = match backend.poll_health(Duration::from_secs(12)) {
        Ok(pair) => pair,
        Err(err) => {
            backend.terminate_job();
            let _ = backend.wait_exit(Duration::from_secs(2));
            write_smoke_output(
                args.smoke_out.as_ref(),
                &json!({
                    "ok": false,
                    "port": backend.port,
                    "backend_pid": backend.pid,
                    "error": err,
                }),
            );
            return ExitCode::FAILURE;
        }
    };

    let backend_pid = health.pid.unwrap_or(backend.pid as u64);
    let mut errors: Vec<String> = Vec::new();
    if !health.ok {
        errors.push("health.ok != true".to_string());
    }
    if health.rust_ppo_available != Some(true) {
        errors.push(format!(
            "health.rust_ppo_available != true ({:?})",
            health.rust_ppo_available
        ));
    }
    if health.rust_ismcts_available != Some(true) {
        errors.push(format!(
            "health.rust_ismcts_available != true ({:?})",
            health.rust_ismcts_available
        ));
    }

    match backend.stop_all() {
        Ok((status, body)) if (200..300).contains(&status) => {
            let _ = body;
        }
        Ok((status, body)) => {
            errors.push(format!("POST /api/desktop/stop-all returned HTTP {}: {}", status, body));
        }
        Err(e) => {
            errors.push(format!("POST /api/desktop/stop-all failed: {}", e));
        }
    }

    backend.terminate_job();
    let backend_exited = backend.wait_exit(Duration::from_secs(3));
    if !backend_exited {
        errors.push("Backend process did not exit within 3s after Job Object close".to_string());
    }

    let ok = errors.is_empty();
    let summary = if ok {
        json!({
            "ok": true,
            "port": backend.port,
            "backend_pid": backend_pid,
            "health": raw_health,
        })
    } else {
        json!({
            "ok": false,
            "port": backend.port,
            "backend_pid": backend_pid,
            "health": raw_health,
            "error": errors.join("; "),
        })
    };

    write_smoke_output(args.smoke_out.as_ref(), &summary);
    if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn open_directory_in_explorer(dir: &Path) {
    let _ = fs::create_dir_all(dir);
    let _ = Command::new("explorer.exe")
        .arg(dir)
        .creation_flags(CREATE_NO_WINDOW)
        .spawn();
}

fn save_current_window_state(
    window: &tao::window::Window,
    tracked: &mut WindowState,
    app_root: &Path,
    configs_override: Option<&Path>,
) {
    let maximized = window.is_maximized();
    let minimized = window.is_minimized();
    tracked.maximized = maximized;

    if !maximized && !minimized {
        let scale = window.scale_factor();
        let size = window.inner_size().to_logical::<u32>(scale);
        if size.width >= MIN_WIDTH && size.height >= MIN_HEIGHT {
            tracked.width = size.width;
            tracked.height = size.height;
        }
        if let Ok(pos) = window.outer_position() {
            if (-16_000..=16_000).contains(&pos.x) && (-16_000..=16_000).contains(&pos.y) {
                tracked.x = Some(pos.x);
                tracked.y = Some(pos.y);
            }
        }
    }

    let _ = tracked.save_for_root(app_root, configs_override);
}

fn shutdown_backend_slot(slot: &Arc<Mutex<Option<Arc<BackendHandle>>>>) {
    let handle = match slot.lock() {
        Ok(guard) => guard.clone(),
        Err(poisoned) => poisoned.into_inner().clone(),
    };
    if let Some(b) = handle {
        b.shutdown();
    }
}

fn run_gui(args: &CliArgs) -> ExitCode {
    let _singleton_guard = match acquire_single_instance() {
        Ok(SingletonOutcome::Acquired(guard)) => guard,
        Ok(SingletonOutcome::AlreadyRunning) => return ExitCode::SUCCESS,
        Err(err) => {
            show_error_dialog("AutoGakumas 启动失败", &err);
            return ExitCode::FAILURE;
        }
    };

    let app_root = match resolve_app_root() {
        Ok(root) => root,
        Err(err) => {
            show_error_dialog("AutoGakumas 启动失败", &err);
            return ExitCode::FAILURE;
        }
    };

    let logs_path = resolve_logs_dir(Some(&app_root), args.log_dir.as_deref());
    let configs_path = resolve_configs_dir(Some(&app_root), args.configs_dir.as_deref());
    let _ = fs::create_dir_all(&logs_path);
    let _ = fs::create_dir_all(&configs_path);

    let mut tracked_state = WindowState::load_for_root(&app_root, args.configs_dir.as_deref());
    let event_loop = EventLoopBuilder::<UserEvent>::with_user_event().build();

    let mut win_builder = WindowBuilder::new()
        .with_title(WINDOW_TITLE)
        .with_inner_size(LogicalSize::new(
            tracked_state.width as f64,
            tracked_state.height as f64,
        ))
        .with_min_inner_size(LogicalSize::new(MIN_WIDTH as f64, MIN_HEIGHT as f64))
        .with_maximized(tracked_state.maximized)
        .with_window_icon(build_window_icon());

    if let (Some(x), Some(y)) = (tracked_state.x, tracked_state.y) {
        win_builder = win_builder.with_position(PhysicalPosition::new(x, y));
    }

    let window = match win_builder.build(&event_loop) {
        Ok(w) => w,
        Err(err) => {
            show_error_dialog(
                "AutoGakumas 窗口初始化失败",
                &format!("无法创建主窗口: {}", err),
            );
            return ExitCode::FAILURE;
        }
    };

    // Wire tray and menu events directly into the tao event loop proxy.
    let tray_proxy = event_loop.create_proxy();
    TrayIconEvent::set_event_handler(Some(move |event| {
        let _ = tray_proxy.send_event(UserEvent::TrayIcon(event));
    }));

    let menu_proxy = event_loop.create_proxy();
    MenuEvent::set_event_handler(Some(Arc::new(move |event| {
        let _ = menu_proxy.send_event(UserEvent::Menu(event));
    })));

    let tray_icon = create_tray_icon().ok();

    let wv2_dir = webview2_data_dir();
    let _ = fs::create_dir_all(&wv2_dir);
    let mut web_context = WebContext::new(Some(wv2_dir));

    let webview = match WebViewBuilder::new_with_web_context(&mut web_context)
        .with_html(SPLASH_HTML)
        .with_devtools(cfg!(debug_assertions))
        .build(&window)
    {
        Ok(wv) => wv,
        Err(err) => {
            show_error_dialog(
                "AutoGakumas WebView2 初始化失败",
                &format!(
                    "无法初始化 Microsoft Edge WebView2 控件: {}\n\
                     请确认系统已安装 Microsoft Edge WebView2 Runtime。",
                    err
                ),
            );
            return ExitCode::FAILURE;
        }
    };

    let backend_slot: Arc<Mutex<Option<Arc<BackendHandle>>>> = Arc::new(Mutex::new(None));
    let closing_flag = Arc::new(std::sync::atomic::AtomicBool::new(false));

    // Background thread ensures Python environment (auto-provisioning if missing), spawns backend,
    // and polls /api/desktop/health while the splash screen displays live status.
    let boot_slot = Arc::clone(&backend_slot);
    let boot_closing = Arc::clone(&closing_flag);
    let boot_proxy = event_loop.create_proxy();
    let boot_root = app_root.clone();
    let boot_logs = logs_path.clone();
    let boot_configs = configs_path.clone();
    let boot_cli_py = args.python.clone();

    std::thread::spawn(move || {
        let status_proxy = boot_proxy.clone();
        let python_exe = match ensure_runtime_environment(
            boot_cli_py.as_deref(),
            &boot_root,
            &boot_logs,
            &boot_configs,
            |msg| {
                let _ = status_proxy.send_event(UserEvent::SplashStatus(msg.to_string()));
            },
        ) {
            Ok(py) => py,
            Err(err) => {
                let _ = boot_proxy.send_event(UserEvent::BackendFailed(err));
                return;
            }
        };

        if boot_closing.load(std::sync::atomic::Ordering::SeqCst) {
            return;
        }

        let _ = boot_proxy.send_event(UserEvent::SplashStatus(
            "正在启动 AutoGakumas 引擎 (Rust PPO + SO-ISMCTS)...".to_string(),
        ));

        let handle = match BackendHandle::spawn(boot_root, python_exe, &boot_logs, &boot_configs) {
            Ok(h) => Arc::new(h),
            Err(err) => {
                let _ = boot_proxy.send_event(UserEvent::BackendFailed(err));
                return;
            }
        };

        {
            let mut guard = match boot_slot.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            *guard = Some(Arc::clone(&handle));
        }

        if boot_closing.load(std::sync::atomic::Ordering::SeqCst) {
            handle.shutdown();
            return;
        }

        match handle.poll_health(Duration::from_secs(25)) {
            Ok(_) => {
                let _ = boot_proxy.send_event(UserEvent::BackendReady(handle.main_url()));
            }
            Err(err) => {
                let _ = boot_proxy.send_event(UserEvent::BackendFailed(err));
            }
        }
    });

    let _keep_singleton = _singleton_guard;
    let _keep_tray = tray_icon;
    let _keep_web_context = web_context;
    let configs_override = args.configs_dir.clone();

    event_loop.run(move |event, _, control_flow| {
        *control_flow = ControlFlow::Wait;

        match event {
            Event::UserEvent(UserEvent::SplashStatus(msg)) => {
                if let Ok(js_arg) = serde_json::to_string(&msg) {
                    let _ = webview.evaluate_script(&format!("window.__setSplashStatus({});", js_arg));
                }
            }
            Event::UserEvent(UserEvent::BackendReady(url)) => {
                if let Err(err) = webview.load_url(&url) {
                    show_error_dialog(
                        "AutoGakumas 页面加载失败",
                        &format!("无法加载后端界面 ({}): {}", url, err),
                    );
                }
            }
            Event::UserEvent(UserEvent::BackendFailed(err)) => {
                if let Ok(js_arg) = serde_json::to_string(&err) {
                    let _ = webview.evaluate_script(&format!("window.__setSplashError({});", js_arg));
                }
                show_error_dialog("AutoGakumas 后端引擎启动失败", &err);
            }
            Event::UserEvent(UserEvent::TrayIcon(tray_ev)) => {
                let should_show = matches!(
                    tray_ev,
                    TrayIconEvent::Click {
                        button: MouseButton::Left,
                        button_state: MouseButtonState::Up,
                        ..
                    } | TrayIconEvent::DoubleClick {
                        button: MouseButton::Left,
                        ..
                    }
                );
                if should_show {
                    window.set_visible(true);
                    window.set_minimized(false);
                    window.set_focus();
                }
            }
            Event::UserEvent(UserEvent::Menu(menu_ev)) => {
                if let Some(action) = TrayAction::from_menu_id(&menu_ev.id) {
                    match action {
                        TrayAction::ToggleWindow => {
                            if window.is_visible() && !window.is_minimized() {
                                save_current_window_state(
                                    &window,
                                    &mut tracked_state,
                                    &app_root,
                                    configs_override.as_deref(),
                                );
                                window.set_visible(false);
                            } else {
                                window.set_visible(true);
                                window.set_minimized(false);
                                window.set_focus();
                            }
                        }
                        TrayAction::StopRun => {
                            let slot_clone = Arc::clone(&backend_slot);
                            std::thread::spawn(move || {
                                let handle = match slot_clone.lock() {
                                    Ok(g) => g.clone(),
                                    Err(p) => p.into_inner().clone(),
                                };
                                if let Some(b) = handle {
                                    let _ = b.stop_all();
                                }
                            });
                        }
                        TrayAction::OpenConfigs => {
                            open_directory_in_explorer(&configs_path);
                        }
                        TrayAction::OpenLogs => {
                            open_directory_in_explorer(&logs_path);
                        }
                        TrayAction::Quit => {
                            closing_flag.store(true, std::sync::atomic::Ordering::SeqCst);
                            save_current_window_state(
                                &window,
                                &mut tracked_state,
                                &app_root,
                                configs_override.as_deref(),
                            );
                            shutdown_backend_slot(&backend_slot);
                            *control_flow = ControlFlow::Exit;
                        }
                    }
                }
            }
            Event::WindowEvent {
                event: WindowEvent::Resized(new_size),
                ..
            } => {
                if !window.is_maximized() && !window.is_minimized() {
                    let logical = new_size.to_logical::<u32>(window.scale_factor());
                    if logical.width >= MIN_WIDTH && logical.height >= MIN_HEIGHT {
                        tracked_state.width = logical.width;
                        tracked_state.height = logical.height;
                    }
                }
                tracked_state.maximized = window.is_maximized();
            }
            Event::WindowEvent {
                event: WindowEvent::Moved(new_pos),
                ..
            } => {
                if !window.is_maximized() && !window.is_minimized() {
                    if (-16_000..=16_000).contains(&new_pos.x)
                        && (-16_000..=16_000).contains(&new_pos.y)
                    {
                        tracked_state.x = Some(new_pos.x);
                        tracked_state.y = Some(new_pos.y);
                    }
                }
            }
            Event::WindowEvent {
                event: WindowEvent::CloseRequested,
                ..
            } => {
                closing_flag.store(true, std::sync::atomic::Ordering::SeqCst);
                save_current_window_state(
                    &window,
                    &mut tracked_state,
                    &app_root,
                    configs_override.as_deref(),
                );
                shutdown_backend_slot(&backend_slot);
                *control_flow = ControlFlow::Exit;
            }
            Event::LoopDestroyed => {
                closing_flag.store(true, std::sync::atomic::Ordering::SeqCst);
                shutdown_backend_slot(&backend_slot);
            }
            _ => {}
        }
    });
}

fn main() -> ExitCode {
    let args = match parse_cli_args() {
        Ok(a) => a,
        Err(err) => {
            attach_parent_console_if_needed();
            eprintln!("AutoGakumas argument error: {}", err);
            return ExitCode::FAILURE;
        }
    };

    if args.show_help {
        attach_parent_console_if_needed();
        println!(
            "AutoGakumas Desktop Launcher\n\
             Usage:\n\
               AutoGakumas.exe [--python <path>] [--log-dir <dir>] [--configs-dir <dir>]\n\
               AutoGakumas.exe --setup-env [--python <path>] [--log-dir <dir>] [--configs-dir <dir>]\n\
               AutoGakumas.exe --smoke-test [--smoke-out <json_path>] [--python <path>] [--log-dir <dir>] [--configs-dir <dir>]"
        );
        return ExitCode::SUCCESS;
    }

    if args.setup_env {
        run_setup_env_cli(&args)
    } else if args.smoke_test {
        run_smoke_test(&args)
    } else {
        run_gui(&args)
    }
}
