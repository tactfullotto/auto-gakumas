use std::ffi::OsStr;
use std::mem::{size_of, zeroed};
use std::os::windows::ffi::OsStrExt;
use std::os::windows::io::AsRawHandle;
use std::process::Child;
use std::ptr::{null, null_mut};
use std::sync::Mutex;

use windows_sys::Win32::Foundation::{
    CloseHandle, GetLastError, ERROR_ALREADY_EXISTS, HANDLE, INVALID_HANDLE_VALUE,
};
use windows_sys::Win32::Security::Cryptography::{
    BCryptGenRandom, BCRYPT_USE_SYSTEM_PREFERRED_RNG,
};
use windows_sys::Win32::System::Console::{
    AttachConsole, GetStdHandle, ATTACH_PARENT_PROCESS, STD_OUTPUT_HANDLE,
};
use windows_sys::Win32::System::JobObjects::{
    AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
    SetInformationJobObject, TerminateJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
};
use windows_sys::Win32::System::Threading::CreateMutexW;
use windows_sys::Win32::UI::WindowsAndMessaging::{
    FindWindowW, MessageBoxW, SetForegroundWindow, ShowWindow, MB_ICONERROR, MB_OK,
    MB_SETFOREGROUND, SW_RESTORE, SW_SHOW,
};

pub const WINDOW_TITLE: &str = "AutoGakumas — 学园偶像大师 H.I.F 桌面端";
pub const SINGLETON_MUTEX_NAME: &str = "Local\\AutoGakumasDesktopSingleton";
pub const CREATE_NO_WINDOW: u32 = 0x0800_0000;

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

/// Decodes subprocess stdout/stderr bytes: prefers UTF-8, and falls back to the Windows
/// system ANSI codepage (`CP_ACP`, e.g. GBK/CP936 or Shift-JIS/CP932) to prevent mojibake.
pub fn decode_process_bytes(bytes: &[u8]) -> String {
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

/// Strips invisible Unicode format/bidi/control characters (such as U+202A copied from
/// Windows Explorer's Security tab or U+FEFF BOM) and wrapping quotes from env path strings.
pub fn sanitize_env_path_str(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .filter(|&c| {
            !c.is_control()
                && !matches!(
                    c,
                    '\u{feff}' | '\u{200b}'..='\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}'
                )
        })
        .collect();
    cleaned
        .trim()
        .trim_matches('"')
        .trim_matches('\'')
        .trim()
        .to_string()
}

fn to_wide_null(s: &str) -> Vec<u16> {
    OsStr::new(s)
        .encode_wide()
        .chain(std::iter::once(0))
        .collect()
}

pub struct SingleInstanceGuard {
    handle: usize,
}

impl Drop for SingleInstanceGuard {
    fn drop(&mut self) {
        if self.handle != 0 {
            unsafe {
                CloseHandle(self.handle as HANDLE);
            }
            self.handle = 0;
        }
    }
}

pub enum SingletonOutcome {
    Acquired(SingleInstanceGuard),
    AlreadyRunning,
}

/// Acquires the per-session single-instance mutex.
/// If another instance is already running, focuses its main window and returns `AlreadyRunning`.
pub fn acquire_single_instance() -> Result<SingletonOutcome, String> {
    let wide_name = to_wide_null(SINGLETON_MUTEX_NAME);
    unsafe {
        let handle = CreateMutexW(null(), 0, wide_name.as_ptr());
        if handle.is_null() {
            return Err(format!(
                "CreateMutexW({}) failed with Win32 error {}",
                SINGLETON_MUTEX_NAME,
                GetLastError()
            ));
        }

        if GetLastError() == ERROR_ALREADY_EXISTS {
            CloseHandle(handle);
            focus_existing_window(WINDOW_TITLE);
            return Ok(SingletonOutcome::AlreadyRunning);
        }

        Ok(SingletonOutcome::Acquired(SingleInstanceGuard {
            handle: handle as usize,
        }))
    }
}

pub fn focus_existing_window(title: &str) -> bool {
    let wide_title = to_wide_null(title);
    unsafe {
        let hwnd = FindWindowW(null(), wide_title.as_ptr());
        if hwnd.is_null() {
            return false;
        }
        ShowWindow(hwnd, SW_SHOW);
        ShowWindow(hwnd, SW_RESTORE);
        SetForegroundWindow(hwnd);
        true
    }
}

/// Win32 Job Object configured with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`.
/// Guarantees every assigned child process and its descendants terminate when this object closes
/// or if the desktop host process exits abnormally.
pub struct JobObject {
    handle: Mutex<Option<usize>>,
}

impl JobObject {
    pub fn new() -> Result<Self, String> {
        unsafe {
            let handle = CreateJobObjectW(null(), null());
            if handle.is_null() {
                return Err(format!(
                    "CreateJobObjectW failed with Win32 error {}",
                    GetLastError()
                ));
            }

            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = zeroed();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;

            let ok = SetInformationJobObject(
                handle,
                JobObjectExtendedLimitInformation,
                (&info as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast(),
                size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            );
            if ok == 0 {
                let err = GetLastError();
                CloseHandle(handle);
                return Err(format!(
                    "SetInformationJobObject(KILL_ON_JOB_CLOSE) failed with Win32 error {}",
                    err
                ));
            }

            Ok(Self {
                handle: Mutex::new(Some(handle as usize)),
            })
        }
    }

    pub fn assign_child(&self, child: &Child) -> Result<(), String> {
        let guard = self
            .handle
            .lock()
            .map_err(|_| "JobObject mutex poisoned".to_string())?;
        let raw_job = guard
            .ok_or_else(|| "JobObject has already been closed".to_string())?
            as HANDLE;
        let proc_handle = child.as_raw_handle() as HANDLE;

        unsafe {
            let ok = AssignProcessToJobObject(raw_job, proc_handle);
            if ok == 0 {
                return Err(format!(
                    "AssignProcessToJobObject failed with Win32 error {}",
                    GetLastError()
                ));
            }
        }
        Ok(())
    }

    pub fn terminate_and_close(&self) {
        let raw_opt = match self.handle.lock() {
            Ok(mut guard) => guard.take(),
            Err(poisoned) => poisoned.into_inner().take(),
        };
        if let Some(raw) = raw_opt {
            unsafe {
                let h = raw as HANDLE;
                TerminateJobObject(h, 0);
                CloseHandle(h);
            }
        }
    }
}

impl Drop for JobObject {
    fn drop(&mut self) {
        let raw_opt = match self.handle.lock() {
            Ok(mut guard) => guard.take(),
            Err(poisoned) => poisoned.into_inner().take(),
        };
        if let Some(raw) = raw_opt {
            unsafe {
                CloseHandle(raw as HANDLE);
            }
        }
    }
}

pub fn show_error_dialog(title: &str, message: &str) {
    let wide_title = to_wide_null(title);
    let wide_msg = to_wide_null(message);
    unsafe {
        MessageBoxW(
            null_mut(),
            wide_msg.as_ptr(),
            wide_title.as_ptr(),
            MB_OK | MB_ICONERROR | MB_SETFOREGROUND,
        );
    }
}

/// For CLI modes (`--smoke-test`, `--help`) when built with `windows_subsystem = "windows"`:
/// attaches to the parent console only if stdout is not already redirected to a pipe/file.
pub fn attach_parent_console_if_needed() {
    unsafe {
        let stdout_handle = GetStdHandle(STD_OUTPUT_HANDLE);
        if stdout_handle.is_null() || stdout_handle == INVALID_HANDLE_VALUE {
            let _ = AttachConsole(ATTACH_PARENT_PROCESS);
        }
    }
}

pub fn generate_hex_token(num_bytes: usize) -> String {
    let mut buf = vec![0u8; num_bytes];
    let status = unsafe {
        BCryptGenRandom(
            null_mut(),
            buf.as_mut_ptr(),
            buf.len() as u32,
            BCRYPT_USE_SYSTEM_PREFERRED_RNG,
        )
    };
    if status != 0 {
        // Fallback entropy if BCryptGenRandom were ever unavailable
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let pid = std::process::id() as u128;
        let mut seed = nanos ^ (pid << 64) ^ 0x9e37_79b9_7f4a_7c15_u128;
        for byte in &mut buf {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *byte = (seed >> 56) as u8;
        }
    }
    let mut out = String::with_capacity(num_bytes * 2);
    for b in buf {
        out.push_str(&format!("{:02x}", b));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::windows::process::CommandExt;
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};

    #[test]
    fn job_object_kills_dummy_subprocess_on_close() {
        let job = JobObject::new().expect("create JobObject");
        let mut child = Command::new("ping.exe")
            .args(["-n", "30", "127.0.0.1"])
            .creation_flags(CREATE_NO_WINDOW)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn dummy ping subprocess");

        job.assign_child(&child)
            .expect("assign dummy subprocess to JobObject");

        // Confirm child is still running before JobObject closes.
        assert!(
            child.try_wait().expect("try_wait before close").is_none(),
            "dummy subprocess exited prematurely"
        );

        // Dropping the JobObject closes the handle, triggering JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE.
        drop(job);

        let deadline = Instant::now() + Duration::from_secs(4);
        let mut exited = false;
        while Instant::now() < deadline {
            if child.try_wait().expect("try_wait after drop").is_some() {
                exited = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(40));
        }

        if !exited {
            let _ = child.kill();
            let _ = child.wait();
        }
        assert!(
            exited,
            "JobObject close did not terminate assigned dummy subprocess within 4s"
        );
    }

    #[test]
    fn generate_hex_token_produces_unique_hex() {
        let a = generate_hex_token(16);
        let b = generate_hex_token(16);
        assert_eq!(a.len(), 32);
        assert_eq!(b.len(), 32);
        assert!(a.chars().all(|c| c.is_ascii_hexdigit()));
        assert_ne!(a, b);
    }

    #[test]
    fn sanitize_env_path_str_strips_bidi_bom_and_quotes() {
        assert_eq!(
            sanitize_env_path_str("\u{202a}D:\\Python312\u{202c}"),
            r"D:\Python312"
        );
        assert_eq!(
            sanitize_env_path_str("  \u{feff}\"C:\\Program Files\\Python312\"  "),
            r"C:\Program Files\Python312"
        );
        assert_eq!(sanitize_env_path_str("\u{200b}  "), "");
    }

    #[test]
    fn decode_process_bytes_handles_utf8_and_non_utf8() {
        assert_eq!(decode_process_bytes("中文 UTF-8 OK".as_bytes()), "中文 UTF-8 OK");
        // Non-UTF-8 bytes must decode cleanly without panicking or returning empty
        let non_utf8: &[u8] = &[0xD5, 0xD2, 0xB2, 0xBB, 0xB5, 0xBD];
        let decoded = decode_process_bytes(non_utf8);
        assert!(!decoded.is_empty());
    }
}
