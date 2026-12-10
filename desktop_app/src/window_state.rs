use serde::{Deserialize, Serialize};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use crate::win_lifecycle::sanitize_env_path_str;

pub const DEFAULT_WIDTH: u32 = 1360;
pub const DEFAULT_HEIGHT: u32 = 880;
pub const MIN_WIDTH: u32 = 900;
pub const MIN_HEIGHT: u32 = 640;
const MAX_WIDTH: u32 = 3840;
const MAX_HEIGHT: u32 = 2160;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WindowState {
    pub width: u32,
    pub height: u32,
    #[serde(default)]
    pub x: Option<i32>,
    #[serde(default)]
    pub y: Option<i32>,
    #[serde(default)]
    pub maximized: bool,
}

impl Default for WindowState {
    fn default() -> Self {
        Self {
            width: DEFAULT_WIDTH,
            height: DEFAULT_HEIGHT,
            x: None,
            y: None,
            maximized: false,
        }
    }
}

impl WindowState {
    pub fn sanitized(mut self) -> Self {
        self.width = self.width.clamp(MIN_WIDTH, MAX_WIDTH);
        self.height = self.height.clamp(MIN_HEIGHT, MAX_HEIGHT);

        let valid_pos = match (self.x, self.y) {
            (Some(x), Some(y)) => (-16_000..=16_000).contains(&x) && (-16_000..=16_000).contains(&y),
            _ => false,
        };
        if !valid_pos {
            self.x = None;
            self.y = None;
        }
        self
    }

    pub fn load_from_path(path: &Path) -> Self {
        match fs::read_to_string(path) {
            Ok(raw) => serde_json::from_str::<WindowState>(&raw)
                .map(WindowState::sanitized)
                .unwrap_or_default(),
            Err(_) => Self::default(),
        }
    }

    pub fn save_to_path(&self, path: &Path) -> io::Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let clean = self.clone().sanitized();
        let json = serde_json::to_string_pretty(&clean)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

        let tmp = path.with_extension("json.tmp");
        fs::write(&tmp, json.as_bytes())?;
        if let Err(_) = fs::rename(&tmp, path) {
            // Fallback on Windows if destination exists and rename fails
            let _ = fs::remove_file(path);
            fs::rename(&tmp, path)?;
        }
        Ok(())
    }

    #[allow(dead_code)]
    pub fn load_default() -> Self {
        Self::load_from_path(&window_state_path())
    }

    #[allow(dead_code)]
    pub fn save_default(&self) -> io::Result<()> {
        self.save_to_path(&window_state_path())
    }

    pub fn load_for_root(app_root: &Path, configs_override: Option<&Path>) -> Self {
        let cfg_dir = resolve_configs_dir(Some(app_root), configs_override);
        let primary = cfg_dir.join("window.json");
        if primary.is_file() {
            return Self::load_from_path(&primary);
        }
        let legacy = window_state_path();
        if legacy.is_file() {
            return Self::load_from_path(&legacy);
        }
        Self::default()
    }

    pub fn save_for_root(&self, app_root: &Path, configs_override: Option<&Path>) -> io::Result<()> {
        let cfg_dir = resolve_configs_dir(Some(app_root), configs_override);
        self.save_to_path(&cfg_dir.join("window.json"))
    }
}

pub fn app_data_dir() -> PathBuf {
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        let cleaned = sanitize_env_path_str(&local);
        if !cleaned.is_empty() {
            return PathBuf::from(cleaned).join("AutoGakumas");
        }
    }
    if let Ok(profile) = std::env::var("USERPROFILE") {
        let cleaned = sanitize_env_path_str(&profile);
        if !cleaned.is_empty() {
            return PathBuf::from(cleaned)
                .join("AppData")
                .join("Local")
                .join("AutoGakumas");
        }
    }
    std::env::temp_dir().join("AutoGakumas")
}

pub fn webview2_data_dir() -> PathBuf {
    app_data_dir().join("webview2")
}

fn is_dir_writable(dir: &Path) -> bool {
    if fs::create_dir_all(dir).is_err() {
        return false;
    }
    let probe = dir.join(format!(".write_probe_{}", std::process::id()));
    match fs::write(&probe, b"ok") {
        Ok(_) => {
            let _ = fs::remove_file(&probe);
            true
        }
        Err(_) => false,
    }
}

pub fn resolve_logs_dir(app_root: Option<&Path>, explicit_override: Option<&Path>) -> PathBuf {
    if let Some(ov) = explicit_override {
        if !ov.as_os_str().is_empty() {
            return ov.to_path_buf();
        }
    }
    if let Ok(env_dir) = std::env::var("AUTOGAKUMAS_LOGS_DIR") {
        let cleaned = sanitize_env_path_str(&env_dir);
        if !cleaned.is_empty() {
            return PathBuf::from(cleaned);
        }
    }
    if let Some(root) = app_root {
        let primary = root.join("logs");
        if is_dir_writable(&primary) {
            return primary;
        }
    }
    app_data_dir().join("logs")
}

pub fn resolve_configs_dir(app_root: Option<&Path>, explicit_override: Option<&Path>) -> PathBuf {
    if let Some(ov) = explicit_override {
        if !ov.as_os_str().is_empty() {
            return ov.to_path_buf();
        }
    }
    if let Ok(env_dir) = std::env::var("AUTOGAKUMAS_CONFIGS_DIR") {
        let cleaned = sanitize_env_path_str(&env_dir);
        if !cleaned.is_empty() {
            return PathBuf::from(cleaned);
        }
    }
    if let Some(root) = app_root {
        let primary = root.join("configs");
        if is_dir_writable(&primary) {
            return primary;
        }
    }
    app_data_dir().join("configs")
}

#[allow(dead_code)]
pub fn logs_dir() -> PathBuf {
    resolve_logs_dir(None, None)
}

pub fn window_state_path() -> PathBuf {
    app_data_dir().join("window.json")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_temp_file(name: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir()
            .join(format!("autogakumas_test_{}_{}", std::process::id(), nanos))
            .join(name)
    }

    #[test]
    fn window_state_json_roundtrip() {
        let path = unique_temp_file("window.json");
        let state = WindowState {
            width: 1440,
            height: 920,
            x: Some(120),
            y: Some(80),
            maximized: true,
        };
        state.save_to_path(&path).expect("save window state");
        let loaded = WindowState::load_from_path(&path);
        assert_eq!(loaded, state);

        // Cleanup
        let _ = fs::remove_file(&path);
        if let Some(parent) = path.parent() {
            let _ = fs::remove_dir_all(parent);
        }
    }

    #[test]
    fn window_state_sanitizes_minimized_and_extreme_bounds() {
        let state = WindowState {
            width: 100,
            height: 99999,
            x: Some(-32000),
            y: Some(-32000),
            maximized: false,
        }
        .sanitized();

        assert_eq!(state.width, MIN_WIDTH);
        assert_eq!(state.height, MAX_HEIGHT);
        assert_eq!(state.x, None);
        assert_eq!(state.y, None);
    }

    #[test]
    fn window_state_missing_file_returns_default() {
        let path = unique_temp_file("does_not_exist.json");
        let loaded = WindowState::load_from_path(&path);
        assert_eq!(loaded, WindowState::default());
    }

    #[test]
    fn resolve_logs_and_configs_use_app_root_subfolders() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "autogakumas_subdirs_{}_{}",
            std::process::id(),
            nanos
        ));
        fs::create_dir_all(&root).unwrap();

        let logs = resolve_logs_dir(Some(&root), None);
        let configs = resolve_configs_dir(Some(&root), None);
        assert_eq!(logs, root.join("logs"));
        assert_eq!(configs, root.join("configs"));
        assert!(logs.is_dir());
        assert!(configs.is_dir());

        let override_logs = root.join("custom_logs");
        assert_eq!(resolve_logs_dir(Some(&root), Some(&override_logs)), override_logs);

        let _ = fs::remove_dir_all(&root);
    }
}
