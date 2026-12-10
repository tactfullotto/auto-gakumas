#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

#[path = "../installer_archive.rs"]
mod installer_archive;

use std::ffi::OsStr;
use std::fs;
use std::mem::{size_of, zeroed};
use std::os::windows::ffi::OsStrExt;
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::ptr::{null, null_mut};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use serde_json::json;

use windows_sys::Win32::Foundation::{
    CloseHandle, HWND, INVALID_HANDLE_VALUE, LPARAM, LRESULT, MAX_PATH, RECT, WPARAM,
};
use windows_sys::Win32::Graphics::Gdi::{
    BeginPaint, CreateFontW, CreateSolidBrush, DeleteObject, DrawTextW, EndPaint, FillRect,
    GetStockObject, InvalidateRect, SelectObject, SetBkMode, SetTextColor, CLEARTYPE_QUALITY,
    CLIP_DEFAULT_PRECIS, DEFAULT_CHARSET, DEFAULT_PITCH, DT_LEFT, DT_SINGLELINE, DT_VCENTER,
    FF_SWISS, FW_BOLD, FW_NORMAL, HBRUSH, HFONT, OUT_DEFAULT_PRECIS, PAINTSTRUCT, TRANSPARENT,
    WHITE_BRUSH,
};
use windows_sys::Win32::System::Com::{
    CoInitializeEx, CoTaskMemFree, CoUninitialize, COINIT_APARTMENTTHREADED,
};
use windows_sys::Win32::System::Console::{
    AttachConsole, GetStdHandle, ATTACH_PARENT_PROCESS, STD_OUTPUT_HANDLE,
};
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::System::Registry::{
    RegCloseKey, RegCreateKeyExW, RegDeleteTreeW, RegSetValueExW, HKEY, HKEY_CURRENT_USER,
    KEY_WRITE, REG_DWORD, REG_OPTION_NON_VOLATILE, REG_SZ,
};
use windows_sys::Win32::System::Threading::{OpenProcess, WaitForSingleObject, PROCESS_SYNCHRONIZE};
use windows_sys::Win32::UI::Controls::{
    InitCommonControlsEx, ICC_PROGRESS_CLASS, ICC_STANDARD_CLASSES, INITCOMMONCONTROLSEX,
    PBM_SETPOS, PBM_SETRANGE32, PROGRESS_CLASSW,
};
use windows_sys::Win32::UI::HiDpi::GetDpiForSystem;
use windows_sys::Win32::UI::Input::KeyboardAndMouse::EnableWindow;
use windows_sys::Win32::UI::Shell::{
    SHBrowseForFolderW, SHGetPathFromIDListW, BIF_NEWDIALOGSTYLE, BIF_RETURNONLYFSDIRS, BROWSEINFOW,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, FindWindowW,
    GetClientRect, GetMessageW, GetSystemMetrics, GetWindowLongPtrW, GetWindowTextLengthW,
    GetWindowTextW, LoadCursorW, LoadIconW, MessageBoxW, PostMessageW, PostQuitMessage,
    RegisterClassExW, SendMessageW, SetWindowLongPtrW, SetWindowTextW, ShowWindow,
    TranslateMessage, BM_GETCHECK, BM_SETCHECK, BN_CLICKED, BS_AUTOCHECKBOX, BS_DEFPUSHBUTTON,
    BS_PUSHBUTTON, CS_HREDRAW, CS_VREDRAW, CW_USEDEFAULT, ES_AUTOHSCROLL, GWLP_USERDATA, IDC_ARROW,
    IDYES, MB_ICONERROR, MB_ICONINFORMATION, MB_ICONQUESTION, MB_OK, MB_SETFOREGROUND, MB_YESNO,
    SM_CXSCREEN, SM_CYSCREEN, SW_SHOW, WM_APP, WM_CLOSE, WM_COMMAND, WM_CTLCOLORSTATIC,
    WM_DESTROY, WM_PAINT, WM_SETFONT, WNDCLASSEXW, WS_BORDER, WS_CAPTION, WS_CHILD,
    WS_EX_CLIENTEDGE, WS_MINIMIZEBOX, WS_SYSMENU, WS_TABSTOP, WS_VISIBLE,
};

const SS_LEFT: u32 = 0x0000;

use installer_archive::{
    extract_installer_payload, inspect_exe_trailer, InstallManifest, TrailerFooter, APP_VERSION,
};

const CREATE_NO_WINDOW: u32 = 0x0800_0000;
const DESKTOP_WINDOW_TITLE: &str = "AutoGakumas — 学园偶像大师 H.I.F 桌面端";
const UNINSTALL_REG_SUBKEY: &str =
    r"Software\Microsoft\Windows\CurrentVersion\Uninstall\AutoGakumas";

const BST_UNCHECKED: usize = 0;
const BST_CHECKED: usize = 1;

const ID_EDIT_DIR: usize = 101;
const ID_BTN_BROWSE: usize = 102;
const ID_CHK_DESKTOP: usize = 103;
const ID_CHK_STARTMENU: usize = 104;
const ID_CHK_SETUP_ENV: usize = 105;
const ID_CHK_LAUNCH: usize = 106;
const ID_CHK_PURGE: usize = 107;
const ID_PROGRESS: usize = 108;
const ID_LBL_STATUS: usize = 109;
const ID_BTN_ACTION: usize = 110;
const ID_BTN_CANCEL: usize = 111;

const WM_WORKER_TICK: u32 = WM_APP + 10;

#[link(name = "kernel32")]
extern "system" {
    fn MultiByteToWideChar(
        code_page: u32,
        dw_flags: u32,
        lp_multi_byte_str: *const u8,
        cb_multi_byte: i32,
        lp_wide_char_str: *mut u16,
        cch_wide_char: i32,
    ) -> i32;
}

#[link(name = "shell32")]
extern "system" {
    fn SHGetFolderPathW(
        hwnd: *mut core::ffi::c_void,
        csidl: i32,
        htoken: *mut core::ffi::c_void,
        dwflags: u32,
        pszpath: *mut u16,
    ) -> i32;
}

fn decode_process_bytes(bytes: &[u8]) -> String {
    if bytes.is_empty() {
        return String::new();
    }
    if let Ok(text) = std::str::from_utf8(bytes) {
        return text.to_string();
    }
    const CP_ACP: u32 = 0;
    unsafe {
        let len = MultiByteToWideChar(
            CP_ACP,
            0,
            bytes.as_ptr(),
            bytes.len() as i32,
            null_mut(),
            0,
        );
        if len > 0 {
            let mut wide = vec![0u16; len as usize];
            let written = MultiByteToWideChar(
                CP_ACP,
                0,
                bytes.as_ptr(),
                bytes.len() as i32,
                wide.as_mut_ptr(),
                len,
            );
            if written > 0 {
                wide.truncate(written as usize);
                return String::from_utf16_lossy(&wide);
            }
        }
    }
    String::from_utf8_lossy(bytes).into_owned()
}

fn query_shell_folder(csidl: i32) -> Option<PathBuf> {
    let mut buf = vec![0u16; (MAX_PATH as usize) + 1];
    let hr = unsafe { SHGetFolderPathW(null_mut(), csidl, null_mut(), 0, buf.as_mut_ptr()) };
    if hr != 0 {
        return None;
    }
    let nul_pos = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    let path_str = String::from_utf16_lossy(&buf[..nul_pos]).trim().to_string();
    if path_str.is_empty() {
        None
    } else {
        Some(PathBuf::from(path_str))
    }
}

fn to_wide_null(s: &str) -> Vec<u16> {
    OsStr::new(s)
        .encode_wide()
        .chain(std::iter::once(0))
        .collect()
}

fn attach_parent_console_if_needed() {
    unsafe {
        let stdout_handle = GetStdHandle(STD_OUTPUT_HANDLE);
        if stdout_handle.is_null() || stdout_handle == INVALID_HANDLE_VALUE {
            let _ = AttachConsole(ATTACH_PARENT_PROCESS);
        }
    }
}

#[derive(Debug, Clone)]
struct CliOptions {
    silent: bool,
    dir: Option<PathBuf>,
    desktop_shortcut: bool,
    start_menu_shortcut: bool,
    register_uninstall: bool,
    setup_env: bool,
    launch_after: bool,
    uninstall: bool,
    uninstall_target: Option<PathBuf>,
    wait_pid: Option<u32>,
    purge_user_data: bool,
    report_out: Option<PathBuf>,
    show_help: bool,
}

impl Default for CliOptions {
    fn default() -> Self {
        Self {
            silent: false,
            dir: None,
            desktop_shortcut: true,
            start_menu_shortcut: true,
            register_uninstall: true,
            setup_env: false,
            launch_after: false,
            uninstall: false,
            uninstall_target: None,
            wait_pid: None,
            purge_user_data: false,
            report_out: None,
            show_help: false,
        }
    }
}

fn parse_cli_options() -> Result<CliOptions, String> {
    let mut opts = CliOptions::default();
    let mut args = std::env::args().skip(1);

    while let Some(arg) = args.next() {
        let lower = arg.to_ascii_lowercase();
        match lower.as_str() {
            "--silent" | "/s" | "/silent" | "/verysilent" => opts.silent = true,
            "--no-shortcuts" => {
                opts.desktop_shortcut = false;
                opts.start_menu_shortcut = false;
            }
            "--no-desktop-shortcut" => opts.desktop_shortcut = false,
            "--no-start-menu-shortcut" => opts.start_menu_shortcut = false,
            "--no-registry" => opts.register_uninstall = false,
            "--setup-env" => opts.setup_env = true,
            "--launch" => opts.launch_after = true,
            "--no-launch" => opts.launch_after = false,
            "--uninstall" | "/uninstall" => opts.uninstall = true,
            "--purge-user-data" => opts.purge_user_data = true,
            "--help" | "-h" | "/?" => opts.show_help = true,
            "--dir" => {
                let v = args
                    .next()
                    .ok_or_else(|| "Missing path after --dir".to_string())?;
                opts.dir = Some(PathBuf::from(v));
            }
            "--uninstall-target" => {
                let v = args
                    .next()
                    .ok_or_else(|| "Missing path after --uninstall-target".to_string())?;
                opts.uninstall_target = Some(PathBuf::from(v));
                opts.uninstall = true;
            }
            "--wait-pid" => {
                let v = args
                    .next()
                    .ok_or_else(|| "Missing pid after --wait-pid".to_string())?;
                opts.wait_pid = Some(
                    v.parse::<u32>()
                        .map_err(|_| format!("Invalid --wait-pid value: {}", v))?,
                );
            }
            "--report-out" => {
                let v = args
                    .next()
                    .ok_or_else(|| "Missing path after --report-out".to_string())?;
                opts.report_out = Some(PathBuf::from(v));
            }
            _ if lower.starts_with("--dir=") => {
                opts.dir = Some(PathBuf::from(&arg["--dir=".len()..]));
            }
            _ if lower.starts_with("/d=") => {
                opts.dir = Some(PathBuf::from(&arg["/d=".len()..]));
            }
            _ if lower.starts_with("/dir=") => {
                opts.dir = Some(PathBuf::from(&arg["/dir=".len()..]));
            }
            _ if lower.starts_with("--report-out=") => {
                opts.report_out = Some(PathBuf::from(&arg["--report-out=".len()..]));
            }
            _ if lower.starts_with("--uninstall-target=") => {
                opts.uninstall_target = Some(PathBuf::from(&arg["--uninstall-target=".len()..]));
                opts.uninstall = true;
            }
            other => {
                return Err(format!("Unknown argument: {}", other));
            }
        }
    }

    Ok(opts)
}

fn default_install_dir() -> PathBuf {
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        let trimmed = local.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed).join("Programs").join("AutoGakumas");
        }
    }
    if let Ok(profile) = std::env::var("USERPROFILE") {
        let trimmed = profile.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed).join("AutoGakumas");
        }
    }
    PathBuf::from(r"C:\AutoGakumas")
}

fn app_data_dir() -> PathBuf {
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        let trimmed = local.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed).join("AutoGakumas");
        }
    }
    std::env::temp_dir().join("AutoGakumas")
}

fn desktop_shortcut_path() -> Option<PathBuf> {
    const CSIDL_DESKTOPDIRECTORY: i32 = 0x0010;
    if let Some(desk) = query_shell_folder(CSIDL_DESKTOPDIRECTORY) {
        return Some(desk.join("AutoGakumas.lnk"));
    }
    let profile = std::env::var("USERPROFILE").ok()?;
    let trimmed = profile.trim();
    if trimmed.is_empty() {
        return None;
    }
    Some(PathBuf::from(trimmed).join("Desktop").join("AutoGakumas.lnk"))
}

fn start_menu_folder_path() -> Option<PathBuf> {
    const CSIDL_PROGRAMS: i32 = 0x0002;
    if let Some(programs) = query_shell_folder(CSIDL_PROGRAMS) {
        return Some(programs.join("AutoGakumas"));
    }
    let appdata = std::env::var("APPDATA").ok()?;
    let trimmed = appdata.trim();
    if trimmed.is_empty() {
        return None;
    }
    Some(
        PathBuf::from(trimmed)
            .join("Microsoft")
            .join("Windows")
            .join("Start Menu")
            .join("Programs")
            .join("AutoGakumas"),
    )
}

fn write_report(path: Option<&PathBuf>, value: &serde_json::Value) {
    let text = serde_json::to_string_pretty(value).unwrap_or_else(|_| value.to_string());
    if let Some(p) = path {
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        let _ = fs::write(p, text.as_bytes());
    }
    println!("{}", text);
}

fn is_path_inside_dir(path: &Path, dir: &Path) -> bool {
    let p_norm = fs::canonicalize(path)
        .unwrap_or_else(|_| path.to_path_buf())
        .to_string_lossy()
        .to_ascii_lowercase()
        .replace('/', "\\");
    let d_norm = fs::canonicalize(dir)
        .unwrap_or_else(|_| dir.to_path_buf())
        .to_string_lossy()
        .to_ascii_lowercase()
        .replace('/', "\\");
    let d_prefix = if d_norm.ends_with('\\') {
        d_norm
    } else {
        format!("{}\\", d_norm)
    };
    p_norm.starts_with(&d_prefix)
}

fn stop_running_app_in_dir(target_dir: &Path) {
    let exe_path = target_dir.join("AutoGakumas.exe");
    if !exe_path.exists() {
        return;
    }
    // Try polite WM_CLOSE if main desktop window is open
    let wide_title = to_wide_null(DESKTOP_WINDOW_TITLE);
    unsafe {
        let hwnd = FindWindowW(null(), wide_title.as_ptr());
        if !hwnd.is_null() {
            PostMessageW(hwnd, WM_CLOSE, 0, 0);
        }
    }
    let deadline = Instant::now() + Duration::from_secs(2);
    while Instant::now() < deadline {
        if fs::OpenOptions::new().write(true).open(&exe_path).is_ok() {
            return;
        }
        thread::sleep(Duration::from_millis(120));
    }

    // If still locked, terminate only AutoGakumas processes executing from this exact target_dir
    let ps_cmd = r#"$t = $env:AG_TARGET_EXE; Get-CimInstance Win32_Process -Filter "Name='AutoGakumas.exe'" -ErrorAction SilentlyContinue | Where-Object { $_.ExecutablePath -and ($_.ExecutablePath -ieq $t) } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }"#;
    let _ = Command::new("powershell.exe")
        .args(["-NoProfile", "-NonInteractive", "-Command", ps_cmd])
        .env("AG_TARGET_EXE", &exe_path)
        .creation_flags(CREATE_NO_WINDOW)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .output();
    thread::sleep(Duration::from_millis(250));
}

fn create_shortcuts(
    target_dir: &Path,
    create_desktop: bool,
    create_start_menu: bool,
) -> Result<Vec<String>, String> {
    let mut created = Vec::new();
    let target_exe = target_dir.join("AutoGakumas.exe");
    let uninstall_exe = target_dir.join("Uninstall.exe");

    let desktop_lnk = if create_desktop {
        desktop_shortcut_path()
    } else {
        None
    };
    let (start_lnk, start_unins_lnk) = if create_start_menu {
        if let Some(dir) = start_menu_folder_path() {
            let _ = fs::create_dir_all(&dir);
            (
                Some(dir.join("AutoGakumas.lnk")),
                Some(dir.join("卸载 AutoGakumas.lnk")),
            )
        } else {
            (None, None)
        }
    } else {
        (None, None)
    };

    if desktop_lnk.is_none() && start_lnk.is_none() {
        return Ok(created);
    }

    let script = r#"
$ErrorActionPreference = 'Stop'
$ws = New-Object -ComObject WScript.Shell
function Make-Lnk($lnkPath, $target, $argsStr, $workDir, $iconLoc, $desc) {
    if ([string]::IsNullOrWhiteSpace($lnkPath)) { return }
    $parent = Split-Path -Parent $lnkPath
    if ($parent -and -not (Test-Path $parent)) { New-Item -ItemType Directory -Path $parent -Force | Out-Null }
    $sc = $ws.CreateShortcut($lnkPath)
    $sc.TargetPath = $target
    if ($argsStr) { $sc.Arguments = $argsStr }
    $sc.WorkingDirectory = $workDir
    $sc.IconLocation = $iconLoc
    $sc.Description = $desc
    $sc.Save()
}
Make-Lnk $env:AG_DESKTOP_LNK $env:AG_TARGET_EXE '' $env:AG_WORK_DIR "$($env:AG_TARGET_EXE),0" 'AutoGakumas — 学园偶像大师 H.I.F 桌面端'
Make-Lnk $env:AG_START_LNK $env:AG_TARGET_EXE '' $env:AG_WORK_DIR "$($env:AG_TARGET_EXE),0" 'AutoGakumas — 学园偶像大师 H.I.F 桌面端'
Make-Lnk $env:AG_START_UNINS_LNK $env:AG_UNINSTALL_EXE '--uninstall' $env:AG_WORK_DIR "$($env:AG_UNINSTALL_EXE),0" '卸载 AutoGakumas'
"#;

    let mut cmd = Command::new("powershell.exe");
    cmd.args(["-NoProfile", "-NonInteractive", "-Command", script])
        .env("AG_TARGET_EXE", &target_exe)
        .env("AG_UNINSTALL_EXE", &uninstall_exe)
        .env("AG_WORK_DIR", target_dir)
        .env(
            "AG_DESKTOP_LNK",
            desktop_lnk
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_default(),
        )
        .env(
            "AG_START_LNK",
            start_lnk
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_default(),
        )
        .env(
            "AG_START_UNINS_LNK",
            start_unins_lnk
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_default(),
        )
        .creation_flags(CREATE_NO_WINDOW)
        .stdin(Stdio::null());

    let out = cmd
        .output()
        .map_err(|e| format!("调用 PowerShell 创建快捷方式失败: {}", e))?;
    if !out.status.success() {
        return Err(format!(
            "创建快捷方式失败: {}",
            decode_process_bytes(&out.stderr).trim()
        ));
    }

    for p in [desktop_lnk, start_lnk, start_unins_lnk].into_iter().flatten() {
        if p.is_file() {
            created.push(p.display().to_string());
        }
    }
    Ok(created)
}

fn remove_shortcuts() {
    if let Some(desk) = desktop_shortcut_path() {
        let _ = fs::remove_file(&desk);
    }
    if let Ok(profile) = std::env::var("USERPROFILE") {
        let trimmed = profile.trim();
        if !trimmed.is_empty() {
            let legacy_desk = PathBuf::from(trimmed).join("Desktop").join("AutoGakumas.lnk");
            let _ = fs::remove_file(legacy_desk);
        }
    }
    if let Some(start_dir) = start_menu_folder_path() {
        let _ = fs::remove_dir_all(start_dir);
    }
}

fn reg_set_sz(hkey: HKEY, name: &str, value: &str) -> Result<(), String> {
    let w_name = to_wide_null(name);
    let w_val = to_wide_null(value);
    let byte_len = (w_val.len() * size_of::<u16>()) as u32;
    let rc = unsafe {
        RegSetValueExW(
            hkey,
            w_name.as_ptr(),
            0,
            REG_SZ,
            w_val.as_ptr().cast(),
            byte_len,
        )
    };
    if rc != 0 {
        return Err(format!("RegSetValueExW({}) failed with code {}", name, rc));
    }
    Ok(())
}

fn reg_set_dword(hkey: HKEY, name: &str, value: u32) -> Result<(), String> {
    let w_name = to_wide_null(name);
    let bytes = value.to_le_bytes();
    let rc = unsafe {
        RegSetValueExW(
            hkey,
            w_name.as_ptr(),
            0,
            REG_DWORD,
            bytes.as_ptr(),
            bytes.len() as u32,
        )
    };
    if rc != 0 {
        return Err(format!("RegSetValueExW({}) failed with code {}", name, rc));
    }
    Ok(())
}

fn register_uninstall_entry(target_dir: &Path, estimated_bytes: u64) -> Result<(), String> {
    let w_subkey = to_wide_null(UNINSTALL_REG_SUBKEY);
    let mut hkey: HKEY = null_mut();
    let rc = unsafe {
        RegCreateKeyExW(
            HKEY_CURRENT_USER,
            w_subkey.as_ptr(),
            0,
            null(),
            REG_OPTION_NON_VOLATILE,
            KEY_WRITE,
            null(),
            &mut hkey,
            null_mut(),
        )
    };
    if rc != 0 {
        return Err(format!(
            "写入卸载注册表项失败 (RegCreateKeyExW code={})",
            rc
        ));
    }

    let exe_icon = format!("{},0", target_dir.join("AutoGakumas.exe").display());
    let unins_cmd = format!("\"{}\" --uninstall", target_dir.join("Uninstall.exe").display());
    let quiet_unins_cmd = format!(
        "\"{}\" --uninstall --silent",
        target_dir.join("Uninstall.exe").display()
    );
    let est_kb = ((estimated_bytes / 1024).max(1)) as u32;

    let res = (|| {
        reg_set_sz(hkey, "DisplayName", DESKTOP_WINDOW_TITLE)?;
        reg_set_sz(hkey, "DisplayVersion", APP_VERSION)?;
        reg_set_sz(hkey, "Publisher", "AutoGakumas")?;
        reg_set_sz(hkey, "InstallLocation", &target_dir.display().to_string())?;
        reg_set_sz(hkey, "DisplayIcon", &exe_icon)?;
        reg_set_sz(hkey, "UninstallString", &unins_cmd)?;
        reg_set_sz(hkey, "QuietUninstallString", &quiet_unins_cmd)?;
        reg_set_dword(hkey, "EstimatedSize", est_kb)?;
        reg_set_dword(hkey, "NoModify", 1)?;
        reg_set_dword(hkey, "NoRepair", 1)?;
        Ok(())
    })();

    unsafe {
        RegCloseKey(hkey);
    }
    res
}

fn unregister_uninstall_entry() {
    let w_subkey = to_wide_null(UNINSTALL_REG_SUBKEY);
    unsafe {
        let _ = RegDeleteTreeW(HKEY_CURRENT_USER, w_subkey.as_ptr());
    }
}

fn perform_install<F>(
    exe_path: &Path,
    footer: &TrailerFooter,
    target_dir: &Path,
    desktop_shortcut: bool,
    start_menu_shortcut: bool,
    register_uninstall: bool,
    run_setup_env: bool,
    mut on_progress: F,
) -> Result<serde_json::Value, String>
where
    F: FnMut(u32, &str),
{
    on_progress(20, "正在检查目标安装目录与运行中进程...");
    stop_running_app_in_dir(target_dir);

    let (installed_files, total_bytes) =
        extract_installer_payload(exe_path, footer, target_dir, |done, total, rel| {
            let pct = if total == 0 {
                800
            } else {
                50 + ((done as u64 * 780) / (total as u64)) as u32
            };
            on_progress(
                pct.min(830),
                &format!("正在解压文件 ({}/{}) : {}", done, total, rel),
            );
        })?;

    let mut created_shortcuts: Vec<String> = Vec::new();
    if desktop_shortcut || start_menu_shortcut {
        on_progress(860, "正在创建桌面 / 开始菜单快捷方式...");
        created_shortcuts = create_shortcuts(target_dir, desktop_shortcut, start_menu_shortcut)?;
    }

    if register_uninstall {
        on_progress(910, "正在写入 Windows 应用卸载信息...");
        register_uninstall_entry(target_dir, total_bytes)?;
    }

    let mut env_setup_ran = false;
    if run_setup_env {
        on_progress(940, "正在自动配置 Python 运行环境（首次可能需要 1~3 分钟）...");
        let setup_ps1 = target_dir.join("scripts").join("setup_env.ps1");
        if setup_ps1.is_file() {
            let out = Command::new("powershell.exe")
                .args([
                    "-NoProfile",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    &setup_ps1.to_string_lossy(),
                    "-NonInteractive",
                ])
                .current_dir(target_dir)
                .creation_flags(CREATE_NO_WINDOW)
                .stdin(Stdio::null())
                .output()
                .map_err(|e| format!("启动 setup_env.ps1 失败: {}", e))?;
            if !out.status.success() {
                return Err(format!(
                    "自动配置运行环境失败 (exit={:?}): {}",
                    out.status.code(),
                    decode_process_bytes(&out.stderr).trim()
                ));
            }
            env_setup_ran = true;
        }
    }

    on_progress(1000, "安装完成！");
    Ok(json!({
        "ok": true,
        "action": "install",
        "version": APP_VERSION,
        "install_dir": target_dir.display().to_string(),
        "file_count": installed_files.len(),
        "installed_bytes": total_bytes,
        "uninstall_exe": target_dir.join("Uninstall.exe").display().to_string(),
        "shortcuts": created_shortcuts,
        "registered_uninstall": register_uninstall,
        "env_setup_ran": env_setup_ran,
    }))
}

fn remove_dir_if_empty_recursive(dir: &Path) {
    if let Ok(entries) = fs::read_dir(dir) {
        let mut has_any = false;
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                remove_dir_if_empty_recursive(&p);
            }
            if p.exists() {
                has_any = true;
            }
        }
        if !has_any {
            let _ = fs::remove_dir(dir);
        }
    }
}

fn schedule_delayed_delete_file(path: &Path) {
    let p_str = path.display().to_string();
    let cmd_str = format!(
        "ping 127.0.0.1 -n 2 >nul & del /f /q \"{}\"",
        p_str.replace('"', "")
    );
    let _ = Command::new("cmd.exe")
        .args(["/C", &cmd_str])
        .creation_flags(CREATE_NO_WINDOW)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();
}

fn perform_uninstall<F>(
    target_dir: &Path,
    remove_shortcuts_flag: bool,
    unregister_flag: bool,
    purge_user_data: bool,
    mut on_progress: F,
) -> Result<serde_json::Value, String>
where
    F: FnMut(u32, &str),
{
    on_progress(50, "正在停止运行中的 AutoGakumas...");
    stop_running_app_in_dir(target_dir);

    // Move CWD out of target_dir so our own process never holds a directory lock
    let _ = std::env::set_current_dir(std::env::temp_dir());

    let mut removed_files: usize = 0;
    let manifest_path = target_dir.join(".install_manifest.json");
    if let Ok(raw) = fs::read_to_string(&manifest_path) {
        if let Ok(manifest) = serde_json::from_str::<InstallManifest>(&raw) {
            let total = manifest.installed_files.len().max(1);
            for (idx, rel) in manifest.installed_files.iter().enumerate() {
                if let Ok(safe_rel) = installer_archive::validate_relative_archive_path(rel) {
                    let fp = target_dir.join(&safe_rel);
                    if fp.is_file() && fs::remove_file(&fp).is_ok() {
                        removed_files += 1;
                    }
                }
                if idx % 50 == 0 || idx + 1 == total {
                    let pct = 100 + (((idx + 1) * 550) / total) as u32;
                    on_progress(pct.min(650), &format!("正在删除程序文件 ({}/{})...", idx + 1, total));
                }
            }
        }
    }

    on_progress(700, "正在清理应用目录与运行环境...");
    for single in [
        "AutoGakumas.exe",
        "Uninstall.exe",
        ".install_manifest.json",
        "gakumas_library.db",
        "gakumas_library.db-shm",
        "gakumas_library.db-wal",
        "manifest.json",
        "setup_env.bat",
    ] {
        let p = target_dir.join(single);
        if p.is_file() && fs::remove_file(&p).is_ok() {
            removed_files += 1;
        }
    }

    for app_dir in [
        "demo",
        "cards",
        "drinks",
        "p_items",
        "reference",
        "wheels",
        "scripts",
        ".venv",
        "runtime",
    ] {
        let p = target_dir.join(app_dir);
        if p.is_dir() {
            let _ = fs::remove_dir_all(&p);
        }
    }

    if remove_shortcuts_flag {
        on_progress(820, "正在移除桌面与开始菜单快捷方式...");
        remove_shortcuts();
    }

    if unregister_flag {
        on_progress(880, "正在移除 Windows 卸载注册表项...");
        unregister_uninstall_entry();
    }

    let mut preserved_user_data = false;
    if purge_user_data {
        on_progress(930, "正在清理个人配置与运行日志...");
        let _ = fs::remove_dir_all(target_dir.join("configs"));
        let _ = fs::remove_dir_all(target_dir.join("logs"));
        let _ = fs::remove_dir_all(target_dir);
        if unregister_flag {
            let _ = fs::remove_dir_all(app_data_dir());
        }
    } else {
        on_progress(930, "正在保留 configs/ 与 logs/ 并清理空目录...");
        remove_dir_if_empty_recursive(target_dir);
        preserved_user_data =
            target_dir.join("configs").exists() || target_dir.join("logs").exists();
    }

    on_progress(1000, "卸载完成！");
    Ok(json!({
        "ok": true,
        "action": "uninstall",
        "install_dir": target_dir.display().to_string(),
        "removed_files": removed_files,
        "purge_user_data": purge_user_data,
        "preserved_user_data": preserved_user_data,
        "dir_still_exists": target_dir.exists(),
    }))
}

fn launch_installed_app(target_dir: &Path) {
    let exe = target_dir.join("AutoGakumas.exe");
    if exe.is_file() {
        let _ = Command::new(&exe)
            .current_dir(target_dir)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn();
    }
}

fn wait_for_pid_exit(pid: u32) {
    unsafe {
        let h = OpenProcess(PROCESS_SYNCHRONIZE, 0, pid);
        if !h.is_null() {
            WaitForSingleObject(h, 5000);
            CloseHandle(h);
        }
    }
}

/// Ensures an uninstaller running from inside `target_dir` does not hold a file lock on
/// `<target_dir>\Uninstall.exe`.
/// Returns `Ok(Some(temp_exe_to_delete_later))` if we renamed ourselves out-of-place synchronously,
/// `Ok(None)` if we are already outside `target_dir`,
/// or exits early via `Err(ExitCode)` when a relocated child process was spawned across volumes.
fn prepare_self_unlocked_for_uninstall(
    current_exe: &Path,
    target_dir: &Path,
    opts: &CliOptions,
) -> Result<Option<PathBuf>, ExitCode> {
    if !is_path_inside_dir(current_exe, target_dir) {
        return Ok(None);
    }

    let temp_name = format!("AutoGakumas-Uninstall-{}.exe", std::process::id());
    let temp_exe = std::env::temp_dir().join(&temp_name);

    // Try same-volume atomic rename first (%TEMP%, then target_dir's parent for non-C: drives like D:\)
    // so <target_dir>\Uninstall.exe is unlocked immediately and --silent finishes synchronously.
    let mut rename_candidates = vec![temp_exe.clone()];
    if let Some(parent) = target_dir.parent() {
        if !parent.as_os_str().is_empty() && parent != target_dir {
            rename_candidates.push(parent.join(&temp_name));
        }
    }
    for cand in &rename_candidates {
        if !is_path_inside_dir(cand, target_dir) && fs::rename(current_exe, cand).is_ok() {
            let _ = std::env::set_current_dir(std::env::temp_dir());
            return Ok(Some(cand.clone()));
        }
    }

    // Cross-volume fallback (e.g., target_dir on D:\ and %TEMP% on C:\): copy & spawn relocated child
    if fs::copy(current_exe, &temp_exe).is_err() {
        return Ok(None);
    }
    let mut cmd = Command::new(&temp_exe);
    cmd.arg("--uninstall")
        .arg("--uninstall-target")
        .arg(target_dir)
        .arg("--wait-pid")
        .arg(std::process::id().to_string());
    if opts.silent {
        cmd.arg("--silent");
    }
    if opts.purge_user_data {
        cmd.arg("--purge-user-data");
    }
    if !opts.desktop_shortcut && !opts.start_menu_shortcut {
        cmd.arg("--no-shortcuts");
    }
    if !opts.register_uninstall {
        cmd.arg("--no-registry");
    }
    if let Some(ref rep) = opts.report_out {
        cmd.arg("--report-out").arg(rep);
    }
    let _ = cmd.spawn();
    Err(ExitCode::SUCCESS)
}

// ===========================================================================
// Native Win32 Setup & Uninstall GUI Wizard
// ===========================================================================

enum WorkerMsg {
    Progress(u32, String),
    Done(Result<serde_json::Value, String>),
}

struct GuiState {
    is_uninstall: bool,
    exe_path: PathBuf,
    footer: Option<TrailerFooter>,
    target_dir: PathBuf,
    register_uninstall: bool,
    dpi: u32,
    font_title: HFONT,
    font_sub: HFONT,
    font_body: HFONT,
    font_bold: HFONT,
    bg_brush: HBRUSH,
    hwnd_dir: HWND,
    hwnd_browse: HWND,
    hwnd_chk_desktop: HWND,
    hwnd_chk_start: HWND,
    hwnd_chk_env: HWND,
    hwnd_chk_launch: HWND,
    hwnd_chk_purge: HWND,
    hwnd_progress: HWND,
    hwnd_status: HWND,
    hwnd_action: HWND,
    hwnd_cancel: HWND,
    running: bool,
    finished: bool,
    rx: Option<mpsc::Receiver<WorkerMsg>>,
    temp_self_delete: Option<PathBuf>,
}

impl GuiState {
    fn sc(&self, px: i32) -> i32 {
        (px * self.dpi as i32 + 48) / 96
    }
}

fn create_ui_font(dpi: u32, pt: i32, bold: bool) -> HFONT {
    let height = -((pt * dpi as i32) / 72);
    let face = to_wide_null("Microsoft YaHei UI");
    unsafe {
        CreateFontW(
            height,
            0,
            0,
            0,
            if bold { FW_BOLD as i32 } else { FW_NORMAL as i32 },
            0,
            0,
            0,
            DEFAULT_CHARSET as u32,
            OUT_DEFAULT_PRECIS as u32,
            CLIP_DEFAULT_PRECIS as u32,
            CLEARTYPE_QUALITY as u32,
            (DEFAULT_PITCH | FF_SWISS) as u32,
            face.as_ptr(),
        )
    }
}

fn set_ctrl_font(hwnd: HWND, font: HFONT) {
    unsafe {
        SendMessageW(hwnd, WM_SETFONT, font as WPARAM, 1);
    }
}

fn get_edit_text(hwnd: HWND) -> String {
    unsafe {
        let len = GetWindowTextLengthW(hwnd);
        if len <= 0 {
            return String::new();
        }
        let mut buf = vec![0u16; (len as usize) + 1];
        let copied = GetWindowTextW(hwnd, buf.as_mut_ptr(), buf.len() as i32);
        String::from_utf16_lossy(&buf[..copied.max(0) as usize])
    }
}

fn set_ctrl_text(hwnd: HWND, text: &str) {
    let w = to_wide_null(text);
    unsafe {
        SetWindowTextW(hwnd, w.as_ptr());
    }
}

fn is_checked(hwnd: HWND) -> bool {
    if hwnd.is_null() {
        return false;
    }
    unsafe { SendMessageW(hwnd, BM_GETCHECK, 0, 0) as usize == BST_CHECKED }
}

fn browse_for_folder(owner: HWND) -> Option<PathBuf> {
    unsafe {
        let _ = CoInitializeEx(null(), COINIT_APARTMENTTHREADED as u32);
        let title = to_wide_null("请选择 AutoGakumas 安装目录");
        let mut bi: BROWSEINFOW = zeroed();
        bi.hwndOwner = owner;
        bi.lpszTitle = title.as_ptr();
        bi.ulFlags = BIF_RETURNONLYFSDIRS | BIF_NEWDIALOGSTYLE;
        let pidl = SHBrowseForFolderW(&mut bi);
        let result = if !pidl.is_null() {
            let mut path_buf = [0u16; MAX_PATH as usize];
            let ok = SHGetPathFromIDListW(pidl, path_buf.as_mut_ptr());
            CoTaskMemFree(pidl.cast());
            if ok != 0 {
                let nul = path_buf
                    .iter()
                    .position(|&c| c == 0)
                    .unwrap_or(path_buf.len());
                let s = String::from_utf16_lossy(&path_buf[..nul]);
                if !s.trim().is_empty() {
                    Some(PathBuf::from(s))
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        CoUninitialize();
        result
    }
}

fn show_msg_box(owner: HWND, title: &str, msg: &str, flags: u32) -> i32 {
    let wt = to_wide_null(title);
    let wm = to_wide_null(msg);
    unsafe { MessageBoxW(owner, wm.as_ptr(), wt.as_ptr(), flags | MB_SETFOREGROUND) }
}

fn start_worker_operation(hwnd: HWND, st: &mut GuiState) {
    if st.running {
        return;
    }

    if !st.is_uninstall {
        let dir_txt = get_edit_text(st.hwnd_dir).trim().to_string();
        if dir_txt.is_empty() {
            show_msg_box(hwnd, "AutoGakumas 安装向导", "请选择有效的安装目录。", MB_OK | MB_ICONERROR);
            return;
        }
        st.target_dir = PathBuf::from(&dir_txt);
    }

    st.running = true;
    unsafe {
        EnableWindow(st.hwnd_action, 0);
        EnableWindow(st.hwnd_cancel, 0);
        if !st.hwnd_dir.is_null() {
            EnableWindow(st.hwnd_dir, 0);
        }
        if !st.hwnd_browse.is_null() {
            EnableWindow(st.hwnd_browse, 0);
        }
        for chk in [
            st.hwnd_chk_desktop,
            st.hwnd_chk_start,
            st.hwnd_chk_env,
            st.hwnd_chk_launch,
            st.hwnd_chk_purge,
        ] {
            if !chk.is_null() {
                EnableWindow(chk, 0);
            }
        }
    }

    let (tx, rx) = mpsc::channel::<WorkerMsg>();
    st.rx = Some(rx);

    let hwnd_raw = hwnd as usize;
    let is_uninstall = st.is_uninstall;
    let exe_path = st.exe_path.clone();
    let footer = st.footer;
    let target_dir = st.target_dir.clone();
    let desk = is_checked(st.hwnd_chk_desktop);
    let startm = is_checked(st.hwnd_chk_start);
    let setup_env = is_checked(st.hwnd_chk_env);
    let purge = is_checked(st.hwnd_chk_purge);
    let reg_flag = st.register_uninstall;

    thread::spawn(move || {
        let tx_prog = tx.clone();
        let notify = move |pct: u32, msg: &str| {
            let _ = tx_prog.send(WorkerMsg::Progress(pct, msg.to_string()));
            unsafe {
                PostMessageW(hwnd_raw as HWND, WM_WORKER_TICK, 0, 0);
            }
        };

        let result = if is_uninstall {
            perform_uninstall(&target_dir, true, reg_flag, purge, notify)
        } else if let Some(ft) = footer {
            perform_install(
                &exe_path, &ft, &target_dir, desk, startm, reg_flag, setup_env, notify,
            )
        } else {
            Err("未找到安装包数据段，无法安装。".to_string())
        };

        let _ = tx.send(WorkerMsg::Done(result));
        unsafe {
            PostMessageW(hwnd_raw as HWND, WM_WORKER_TICK, 0, 0);
        }
    });
}

unsafe extern "system" fn wizard_wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    let ptr = GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *mut GuiState;

    match msg {
        WM_PAINT => {
            let mut ps: PAINTSTRUCT = zeroed();
            let hdc = BeginPaint(hwnd, &mut ps);
            if !ptr.is_null() {
                let st = &*ptr;
                let mut rc: RECT = zeroed();
                GetClientRect(hwnd, &mut rc);

                // White main body background
                FillRect(hdc, &rc, st.bg_brush);

                // Deep navy Gakumas header banner (#141828)
                let banner_h = st.sc(84);
                let banner_rc = RECT {
                    left: 0,
                    top: 0,
                    right: rc.right,
                    bottom: banner_h,
                };
                let banner_br = CreateSolidBrush(0x0028_1814); // COLORREF = 0x00BBGGRR
                FillRect(hdc, &banner_rc, banner_br);
                DeleteObject(banner_br);

                // Coral-pink accent stripe (#FF5E7E)
                let accent_rc = RECT {
                    left: 0,
                    top: banner_h,
                    right: rc.right,
                    bottom: banner_h + st.sc(4),
                };
                let accent_br = CreateSolidBrush(0x007E_5EFF);
                FillRect(hdc, &accent_rc, accent_br);
                DeleteObject(accent_br);

                SetBkMode(hdc, TRANSPARENT as i32);

                let old_font = SelectObject(hdc, st.font_title);
                SetTextColor(hdc, 0x00FF_F1EE);
                let mut title_rc = RECT {
                    left: st.sc(24),
                    top: st.sc(14),
                    right: rc.right - st.sc(24),
                    bottom: st.sc(48),
                };
                let title_str = if st.is_uninstall {
                    format!("卸载 AutoGakumas v{}", APP_VERSION)
                } else {
                    format!("AutoGakumas 安装向导 v{}", APP_VERSION)
                };
                let mut w_title = to_wide_null(&title_str);
                DrawTextW(
                    hdc,
                    w_title.as_mut_ptr(),
                    -1,
                    &mut title_rc,
                    DT_LEFT | DT_SINGLELINE | DT_VCENTER,
                );

                SelectObject(hdc, st.font_sub);
                SetTextColor(hdc, 0x00EA_C2B7);
                let mut sub_rc = RECT {
                    left: st.sc(24),
                    top: st.sc(48),
                    right: rc.right - st.sc(24),
                    bottom: st.sc(74),
                };
                let sub_str = if st.is_uninstall {
                    "学园偶像大师 H.I.F 本地 AI 培育桌面端 · 安全卸载向导"
                } else {
                    "学园偶像大师 H.I.F 桌面端 (Rust PPO + SO-ISMCTS 加速引擎)"
                };
                let mut w_sub = to_wide_null(sub_str);
                DrawTextW(
                    hdc,
                    w_sub.as_mut_ptr(),
                    -1,
                    &mut sub_rc,
                    DT_LEFT | DT_SINGLELINE | DT_VCENTER,
                );
                SelectObject(hdc, old_font);
            }
            EndPaint(hwnd, &ps);
            0
        }
        WM_CTLCOLORSTATIC => {
            if !ptr.is_null() {
                let st = &*ptr;
                let hdc = wparam as windows_sys::Win32::Graphics::Gdi::HDC;
                SetBkMode(hdc, TRANSPARENT as i32);
                SetTextColor(hdc, 0x0028_201C);
                return st.bg_brush as LRESULT;
            }
            DefWindowProcW(hwnd, msg, wparam, lparam)
        }
        WM_COMMAND => {
            if !ptr.is_null() {
                let st = &mut *ptr;
                let ctrl_id = (wparam & 0xFFFF) as usize;
                let code = ((wparam >> 16) & 0xFFFF) as u32;
                if code == BN_CLICKED {
                    match ctrl_id {
                        ID_BTN_BROWSE => {
                            if let Some(chosen) = browse_for_folder(hwnd) {
                                let final_dir = if chosen
                                    .file_name()
                                    .map(|n| n.to_string_lossy().eq_ignore_ascii_case("AutoGakumas"))
                                    .unwrap_or(false)
                                {
                                    chosen
                                } else {
                                    chosen.join("AutoGakumas")
                                };
                                set_ctrl_text(st.hwnd_dir, &final_dir.display().to_string());
                            }
                        }
                        ID_BTN_ACTION => {
                            if st.finished {
                                if !st.is_uninstall && is_checked(st.hwnd_chk_launch) {
                                    launch_installed_app(&st.target_dir);
                                }
                                DestroyWindow(hwnd);
                            } else {
                                start_worker_operation(hwnd, st);
                            }
                        }
                        ID_BTN_CANCEL => {
                            if !st.running {
                                DestroyWindow(hwnd);
                            }
                        }
                        _ => {}
                    }
                }
            }
            0
        }
        WM_WORKER_TICK => {
            if !ptr.is_null() {
                let st = &mut *ptr;
                let mut msgs = Vec::new();
                if let Some(ref rx) = st.rx {
                    while let Ok(m) = rx.try_recv() {
                        msgs.push(m);
                    }
                }
                for m in msgs {
                    match m {
                        WorkerMsg::Progress(pct, text) => {
                            SendMessageW(st.hwnd_progress, PBM_SETPOS, pct as WPARAM, 0);
                            set_ctrl_text(st.hwnd_status, &text);
                        }
                        WorkerMsg::Done(res) => {
                            st.running = false;
                            st.rx = None;
                            match res {
                                Ok(_) => {
                                    st.finished = true;
                                    SendMessageW(st.hwnd_progress, PBM_SETPOS, 1000, 0);
                                    let done_msg = if st.is_uninstall {
                                        "AutoGakumas 已成功卸载。"
                                    } else {
                                        "安装已完成！可点击“完成”立即启动 AutoGakumas。"
                                    };
                                    set_ctrl_text(st.hwnd_status, done_msg);
                                    set_ctrl_text(st.hwnd_action, "完成");
                                    EnableWindow(st.hwnd_action, 1);
                                    if !st.is_uninstall {
                                        EnableWindow(st.hwnd_chk_launch, 1);
                                    }
                                    EnableWindow(st.hwnd_cancel, 1);
                                    set_ctrl_text(st.hwnd_cancel, "关闭");
                                }
                                Err(err) => {
                                    set_ctrl_text(st.hwnd_status, &format!("失败: {}", err));
                                    EnableWindow(st.hwnd_action, 1);
                                    EnableWindow(st.hwnd_cancel, 1);
                                    if !st.hwnd_dir.is_null() {
                                        EnableWindow(st.hwnd_dir, 1);
                                    }
                                    if !st.hwnd_browse.is_null() {
                                        EnableWindow(st.hwnd_browse, 1);
                                    }
                                    show_msg_box(
                                        hwnd,
                                        if st.is_uninstall {
                                            "卸载失败"
                                        } else {
                                            "安装失败"
                                        },
                                        &err,
                                        MB_OK | MB_ICONERROR,
                                    );
                                }
                            }
                            InvalidateRect(hwnd, null(), 0);
                        }
                    }
                }
            }
            0
        }
        WM_CLOSE => {
            if !ptr.is_null() {
                let st = &*ptr;
                if st.running {
                    show_msg_box(
                        hwnd,
                        "请稍候",
                        "正在执行文件写入操作，请等待当前进度完成。",
                        MB_OK | MB_ICONINFORMATION,
                    );
                    return 0;
                }
                if !st.finished {
                    let ans = show_msg_box(
                        hwnd,
                        "确认退出",
                        if st.is_uninstall {
                            "确定取消卸载 AutoGakumas 吗？"
                        } else {
                            "确定取消安装 AutoGakumas 吗？"
                        },
                        MB_YESNO | MB_ICONQUESTION,
                    );
                    if ans != IDYES {
                        return 0;
                    }
                }
            }
            DestroyWindow(hwnd);
            0
        }
        WM_DESTROY => {
            if !ptr.is_null() {
                let st = &*ptr;
                if let Some(ref tmp) = st.temp_self_delete {
                    schedule_delayed_delete_file(tmp);
                }
            }
            PostQuitMessage(0);
            0
        }
        _ => DefWindowProcW(hwnd, msg, wparam, lparam),
    }
}

fn run_gui_wizard(
    is_uninstall: bool,
    exe_path: PathBuf,
    footer: Option<TrailerFooter>,
    target_dir: PathBuf,
    opts: &CliOptions,
    temp_self_delete: Option<PathBuf>,
) -> ExitCode {
    unsafe {
        let icc = INITCOMMONCONTROLSEX {
            dwSize: size_of::<INITCOMMONCONTROLSEX>() as u32,
            dwICC: ICC_PROGRESS_CLASS | ICC_STANDARD_CLASSES,
        };
        InitCommonControlsEx(&icc);

        let hinst = GetModuleHandleW(null());
        let dpi = GetDpiForSystem().max(96);
        let sc = |px: i32| (px * dpi as i32 + 48) / 96;

        let class_name = to_wide_null("AutoGakumasSetupWizardClass");
        let hicon = LoadIconW(hinst, 1usize as *const u16);
        let hcursor = LoadCursorW(null_mut(), IDC_ARROW);
        let bg_brush = GetStockObject(WHITE_BRUSH) as HBRUSH;

        let wc = WNDCLASSEXW {
            cbSize: size_of::<WNDCLASSEXW>() as u32,
            style: CS_HREDRAW | CS_VREDRAW,
            lpfnWndProc: Some(wizard_wnd_proc),
            cbClsExtra: 0,
            cbWndExtra: 0,
            hInstance: hinst,
            hIcon: hicon,
            hCursor: hcursor,
            hbrBackground: bg_brush,
            lpszMenuName: null(),
            lpszClassName: class_name.as_ptr(),
            hIconSm: hicon,
        };
        RegisterClassExW(&wc);

        let win_w = sc(580);
        let win_h = if is_uninstall { sc(350) } else { sc(430) };
        let screen_w = GetSystemMetrics(SM_CXSCREEN);
        let screen_h = GetSystemMetrics(SM_CYSCREEN);
        let pos_x = ((screen_w - win_w) / 2).max(CW_USEDEFAULT);
        let pos_y = ((screen_h - win_h) / 2).max(CW_USEDEFAULT);

        let win_title = to_wide_null(if is_uninstall {
            "卸载 AutoGakumas"
        } else {
            "AutoGakumas 安装程序"
        });
        let hwnd = CreateWindowExW(
            0,
            class_name.as_ptr(),
            win_title.as_ptr(),
            WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX | WS_VISIBLE,
            pos_x,
            pos_y,
            win_w,
            win_h,
            null_mut(),
            null_mut(),
            hinst,
            null(),
        );
        if hwnd.is_null() {
            return ExitCode::FAILURE;
        }

        let font_title = create_ui_font(dpi, 15, true);
        let font_sub = create_ui_font(dpi, 9, false);
        let font_body = create_ui_font(dpi, 10, false);
        let font_bold = create_ui_font(dpi, 10, true);

        let w_static = to_wide_null("STATIC");
        let w_edit = to_wide_null("EDIT");
        let w_button = to_wide_null("BUTTON");

        let pad_x = sc(24);
        let content_w = win_w - sc(64);
        let mut y = sc(106);

        let mut hwnd_dir: HWND = null_mut();
        let mut hwnd_browse: HWND = null_mut();
        let mut hwnd_chk_desktop: HWND = null_mut();
        let mut hwnd_chk_start: HWND = null_mut();
        let mut hwnd_chk_env: HWND = null_mut();
        let mut hwnd_chk_launch: HWND = null_mut();
        let mut hwnd_chk_purge: HWND = null_mut();

        if is_uninstall {
            let lbl_txt = to_wide_null(&format!("即将从以下目录卸载 AutoGakumas：\n{}", target_dir.display()));
            let lbl = CreateWindowExW(
                0,
                w_static.as_ptr(),
                lbl_txt.as_ptr(),
                WS_CHILD | WS_VISIBLE | SS_LEFT,
                pad_x,
                y,
                content_w,
                sc(44),
                hwnd,
                null_mut(),
                hinst,
                null(),
            );
            set_ctrl_font(lbl, font_body);
            y += sc(52);

            let chk_txt = to_wide_null("同时删除个人配置文件与运行日志 (configs/ 与 logs/)");
            hwnd_chk_purge = CreateWindowExW(
                0,
                w_button.as_ptr(),
                chk_txt.as_ptr(),
                WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_AUTOCHECKBOX as u32,
                pad_x,
                y,
                content_w,
                sc(24),
                hwnd,
                ID_CHK_PURGE as _,
                hinst,
                null(),
            );
            set_ctrl_font(hwnd_chk_purge, font_body);
            if opts.purge_user_data {
                SendMessageW(hwnd_chk_purge, BM_SETCHECK, BST_CHECKED, 0);
            }
            y += sc(36);
        } else {
            let lbl_dir_txt = to_wide_null("安装目录（默认用户目录，无需管理员权限，所需空间约 215 MB）：");
            let lbl_dir = CreateWindowExW(
                0,
                w_static.as_ptr(),
                lbl_dir_txt.as_ptr(),
                WS_CHILD | WS_VISIBLE | SS_LEFT,
                pad_x,
                y,
                content_w,
                sc(22),
                hwnd,
                null_mut(),
                hinst,
                null(),
            );
            set_ctrl_font(lbl_dir, font_bold);
            y += sc(26);

            let btn_w = sc(86);
            let dir_val = to_wide_null(&target_dir.display().to_string());
            hwnd_dir = CreateWindowExW(
                WS_EX_CLIENTEDGE,
                w_edit.as_ptr(),
                dir_val.as_ptr(),
                WS_CHILD | WS_VISIBLE | WS_TABSTOP | WS_BORDER | ES_AUTOHSCROLL as u32,
                pad_x,
                y,
                content_w - btn_w - sc(8),
                sc(28),
                hwnd,
                ID_EDIT_DIR as _,
                hinst,
                null(),
            );
            set_ctrl_font(hwnd_dir, font_body);

            let browse_txt = to_wide_null("浏览...");
            hwnd_browse = CreateWindowExW(
                0,
                w_button.as_ptr(),
                browse_txt.as_ptr(),
                WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_PUSHBUTTON as u32,
                pad_x + content_w - btn_w,
                y,
                btn_w,
                sc(28),
                hwnd,
                ID_BTN_BROWSE as _,
                hinst,
                null(),
            );
            set_ctrl_font(hwnd_browse, font_body);
            y += sc(40);

            let make_chk = |id: usize, text: &str, checked: bool, cy: i32| -> HWND {
                let wt = to_wide_null(text);
                let h = CreateWindowExW(
                    0,
                    w_button.as_ptr(),
                    wt.as_ptr(),
                    WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_AUTOCHECKBOX as u32,
                    pad_x,
                    cy,
                    content_w,
                    sc(24),
                    hwnd,
                    id as _,
                    hinst,
                    null(),
                );
                set_ctrl_font(h, font_body);
                SendMessageW(
                    h,
                    BM_SETCHECK,
                    if checked { BST_CHECKED } else { BST_UNCHECKED },
                    0,
                );
                h
            };

            hwnd_chk_desktop = make_chk(ID_CHK_DESKTOP, "创建桌面快捷方式 (AutoGakumas)", opts.desktop_shortcut, y);
            y += sc(28);
            hwnd_chk_start = make_chk(ID_CHK_STARTMENU, "创建开始菜单快捷方式与卸载入口", opts.start_menu_shortcut, y);
            y += sc(28);
            hwnd_chk_env = make_chk(
                ID_CHK_SETUP_ENV,
                "安装时立即配置 Python 运行环境（不勾选则在首次启动时自动配置）",
                opts.setup_env,
                y,
            );
            y += sc(28);
            hwnd_chk_launch = make_chk(ID_CHK_LAUNCH, "安装完成后立即启动 AutoGakumas", true, y);
            y += sc(36);
        }

        let hwnd_progress = CreateWindowExW(
            0,
            PROGRESS_CLASSW,
            null(),
            WS_CHILD | WS_VISIBLE,
            pad_x,
            y,
            content_w,
            sc(20),
            hwnd,
            ID_PROGRESS as _,
            hinst,
            null(),
        );
        SendMessageW(hwnd_progress, PBM_SETRANGE32, 0, 1000);
        y += sc(26);

        let status_init = to_wide_null(if is_uninstall {
            "准备就绪，点击“立即卸载”开始移除程序文件（默认保留您的配置文件与日志）。"
        } else {
            "准备就绪，点击“立即安装”开始安装 AutoGakumas。"
        });
        let hwnd_status = CreateWindowExW(
            0,
            w_static.as_ptr(),
            status_init.as_ptr(),
            WS_CHILD | WS_VISIBLE | SS_LEFT,
            pad_x,
            y,
            content_w,
            sc(22),
            hwnd,
            ID_LBL_STATUS as _,
            hinst,
            null(),
        );
        set_ctrl_font(hwnd_status, font_sub);
        y += sc(34);

        let btn_act_w = sc(116);
        let btn_can_w = sc(92);
        let btn_h = sc(32);

        let act_txt = to_wide_null(if is_uninstall { "立即卸载" } else { "立即安装" });
        let hwnd_action = CreateWindowExW(
            0,
            w_button.as_ptr(),
            act_txt.as_ptr(),
            WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_DEFPUSHBUTTON as u32,
            pad_x + content_w - btn_act_w - btn_can_w - sc(10),
            y,
            btn_act_w,
            btn_h,
            hwnd,
            ID_BTN_ACTION as _,
            hinst,
            null(),
        );
        set_ctrl_font(hwnd_action, font_bold);

        let can_txt = to_wide_null("取消");
        let hwnd_cancel = CreateWindowExW(
            0,
            w_button.as_ptr(),
            can_txt.as_ptr(),
            WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_PUSHBUTTON as u32,
            pad_x + content_w - btn_can_w,
            y,
            btn_can_w,
            btn_h,
            hwnd,
            ID_BTN_CANCEL as _,
            hinst,
            null(),
        );
        set_ctrl_font(hwnd_cancel, font_body);

        let state = Box::new(GuiState {
            is_uninstall,
            exe_path,
            footer,
            target_dir,
            register_uninstall: opts.register_uninstall,
            dpi,
            font_title,
            font_sub,
            font_body,
            font_bold,
            bg_brush,
            hwnd_dir,
            hwnd_browse,
            hwnd_chk_desktop,
            hwnd_chk_start,
            hwnd_chk_env,
            hwnd_chk_launch,
            hwnd_chk_purge,
            hwnd_progress,
            hwnd_status,
            hwnd_action,
            hwnd_cancel,
            running: false,
            finished: false,
            rx: None,
            temp_self_delete,
        });
        let raw_state = Box::into_raw(state);
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, raw_state as isize);

        ShowWindow(hwnd, SW_SHOW);

        let mut msg = zeroed();
        while GetMessageW(&mut msg, null_mut(), 0, 0) > 0 {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }

        let boxed = Box::from_raw(raw_state);
        DeleteObject(boxed.font_title);
        DeleteObject(boxed.font_sub);
        DeleteObject(boxed.font_body);
        DeleteObject(boxed.font_bold);
    }
    ExitCode::SUCCESS
}

fn main() -> ExitCode {
    let opts = match parse_cli_options() {
        Ok(o) => o,
        Err(err) => {
            attach_parent_console_if_needed();
            eprintln!("AutoGakumas Setup argument error: {}", err);
            return ExitCode::FAILURE;
        }
    };

    if opts.show_help {
        attach_parent_console_if_needed();
        println!(
            "AutoGakumas Windows Setup & Uninstaller v{ver}\n\
             Installer options:\n\
               --silent | /S | /VERYSILENT   Headless unattended installation\n\
               --dir <path> | /D=<path>      Target directory (default: %LOCALAPPDATA%\\Programs\\AutoGakumas)\n\
               --no-shortcuts                Skip Desktop and Start Menu shortcuts\n\
               --no-desktop-shortcut         Skip Desktop shortcut\n\
               --no-start-menu-shortcut      Skip Start Menu shortcut\n\
               --no-registry                 Skip HKCU Uninstall registry entry\n\
               --setup-env                   Run scripts/setup_env.ps1 immediately after extraction\n\
               --launch                      Launch AutoGakumas after silent installation\n\
               --report-out <json>           Write structured JSON install/uninstall report\n\
             Uninstaller options:\n\
               --uninstall                   Uninstall from current folder (or --dir)\n\
               --purge-user-data             Also delete configs/ and logs/ folders\n",
            ver = APP_VERSION
        );
        return ExitCode::SUCCESS;
    }

    if let Some(pid) = opts.wait_pid {
        wait_for_pid_exit(pid);
    }

    let current_exe = match std::env::current_exe() {
        Ok(p) => p,
        Err(e) => {
            attach_parent_console_if_needed();
            eprintln!("Failed to locate current executable: {}", e);
            return ExitCode::FAILURE;
        }
    };

    let footer = match inspect_exe_trailer(&current_exe) {
        Ok(f) => f,
        Err(err) => {
            if opts.silent {
                attach_parent_console_if_needed();
                write_report(opts.report_out.as_ref(), &json!({ "ok": false, "error": err }));
            } else {
                show_msg_box(null_mut(), "安装包损坏", &err, MB_OK | MB_ICONERROR);
            }
            return ExitCode::FAILURE;
        }
    };

    let is_uninstall = opts.uninstall || opts.uninstall_target.is_some() || footer.is_none();

    if is_uninstall {
        let target_dir = opts
            .uninstall_target
            .clone()
            .or_else(|| opts.dir.clone())
            .or_else(|| current_exe.parent().map(Path::to_path_buf))
            .unwrap_or_else(default_install_dir);

        let temp_self_delete = match prepare_self_unlocked_for_uninstall(&current_exe, &target_dir, &opts) {
            Ok(tmp) => tmp,
            Err(code) => return code,
        };

        if opts.silent {
            attach_parent_console_if_needed();
            let res = perform_uninstall(
                &target_dir,
                opts.desktop_shortcut || opts.start_menu_shortcut,
                opts.register_uninstall,
                opts.purge_user_data,
                |_, _| {},
            );
            if let Some(ref tmp) = temp_self_delete {
                schedule_delayed_delete_file(tmp);
            } else if opts.uninstall_target.is_some() {
                schedule_delayed_delete_file(&current_exe);
            }
            return match res {
                Ok(report) => {
                    write_report(opts.report_out.as_ref(), &report);
                    ExitCode::SUCCESS
                }
                Err(err) => {
                    write_report(opts.report_out.as_ref(), &json!({ "ok": false, "error": err }));
                    ExitCode::FAILURE
                }
            };
        }

        let delete_later = temp_self_delete.or_else(|| {
            if opts.uninstall_target.is_some() {
                Some(current_exe.clone())
            } else {
                None
            }
        });
        return run_gui_wizard(true, current_exe, None, target_dir, &opts, delete_later);
    }

    // Installer mode
    let ft = footer.expect("installer footer verified");
    let target_dir = opts.dir.clone().unwrap_or_else(default_install_dir);

    if opts.silent {
        attach_parent_console_if_needed();
        return match perform_install(
            &current_exe,
            &ft,
            &target_dir,
            opts.desktop_shortcut,
            opts.start_menu_shortcut,
            opts.register_uninstall,
            opts.setup_env,
            |_, _| {},
        ) {
            Ok(report) => {
                if opts.launch_after {
                    launch_installed_app(&target_dir);
                }
                write_report(opts.report_out.as_ref(), &report);
                ExitCode::SUCCESS
            }
            Err(err) => {
                write_report(opts.report_out.as_ref(), &json!({ "ok": false, "error": err }));
                ExitCode::FAILURE
            }
        };
    }

    run_gui_wizard(false, current_exe, Some(ft), target_dir, &opts, None)
}
