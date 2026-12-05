use tray_icon::menu::{Menu, MenuId, MenuItem, PredefinedMenuItem};
use tray_icon::{Icon as TrayIconImage, TrayIcon, TrayIconBuilder};

use crate::win_lifecycle::WINDOW_TITLE;

pub const MENU_ID_TOGGLE_WINDOW: &str = "toggle_window";
pub const MENU_ID_STOP_RUN: &str = "stop_run";
pub const MENU_ID_OPEN_CONFIGS: &str = "open_configs";
pub const MENU_ID_OPEN_LOGS: &str = "open_logs";
pub const MENU_ID_QUIT: &str = "quit_app";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrayAction {
    ToggleWindow,
    StopRun,
    OpenConfigs,
    OpenLogs,
    Quit,
}

impl TrayAction {
    pub fn from_menu_id(id: &MenuId) -> Option<Self> {
        match id.0.as_str() {
            MENU_ID_TOGGLE_WINDOW => Some(Self::ToggleWindow),
            MENU_ID_STOP_RUN => Some(Self::StopRun),
            MENU_ID_OPEN_CONFIGS => Some(Self::OpenConfigs),
            MENU_ID_OPEN_LOGS => Some(Self::OpenLogs),
            MENU_ID_QUIT => Some(Self::Quit),
            _ => None,
        }
    }
}

/// Generates a clean 32x32 RGBA rounded badge icon with a vibrant Gakumas-inspired gradient
/// and bright star emblem so the app has a crisp tray & window icon without external asset files.
pub fn generate_brand_icon_rgba() -> (Vec<u8>, u32, u32) {
    let size: u32 = 32;
    let mut rgba = vec![0u8; (size * size * 4) as usize];
    let center = (size as f32 - 1.0) * 0.5;
    let radius = 14.2_f32;

    for y in 0..size {
        for x in 0..size {
            let dx = x as f32 - center;
            let dy = y as f32 - center;
            // Rounded-square SDF (superellipse)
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

                // Diagonal gradient: warm coral-pink (#FF5E7E) -> indigo-violet (#5C6CFF)
                let t = ((x + y) as f32 / (2.0 * (size - 1) as f32)).clamp(0.0, 1.0);
                let mut r = (255.0 * (1.0 - t) + 92.0 * t) as f32;
                let mut g = (94.0 * (1.0 - t) + 108.0 * t) as f32;
                let mut b = (126.0 * (1.0 - t) + 255.0 * t) as f32;

                // Inner crisp 4-point idol sparkle star in pure white/gold
                let adx = dx.abs();
                let ady = dy.abs();
                let star = (adx * 0.36 + ady).min(ady * 0.36 + adx);
                if star < 3.6 && (adx + ady) < 10.5 {
                    let blend = (1.0 - (star / 3.6)).clamp(0.0, 1.0);
                    r = r * (1.0 - blend) + 255.0 * blend;
                    g = g * (1.0 - blend) + 250.0 * blend;
                    b = b * (1.0 - blend) + 235.0 * blend;
                } else if (dx * dx + dy * dy).sqrt() < 2.2 {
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

    (rgba, size, size)
}

pub fn build_window_icon() -> Option<tao::window::Icon> {
    let (rgba, w, h) = generate_brand_icon_rgba();
    tao::window::Icon::from_rgba(rgba, w, h).ok()
}

pub fn create_tray_icon() -> Result<TrayIcon, String> {
    let menu = Menu::new();
    let toggle_item = MenuItem::with_id(MENU_ID_TOGGLE_WINDOW, "隐藏/显示主窗口", true, None);
    let stop_item = MenuItem::with_id(MENU_ID_STOP_RUN, "停止当前培育", true, None);
    let configs_item = MenuItem::with_id(MENU_ID_OPEN_CONFIGS, "打开配置目录", true, None);
    let logs_item = MenuItem::with_id(MENU_ID_OPEN_LOGS, "打开日志目录", true, None);
    let sep = PredefinedMenuItem::separator();
    let quit_item = MenuItem::with_id(MENU_ID_QUIT, "退出 AutoGakumas", true, None);

    menu.append_items(&[&toggle_item, &stop_item, &configs_item, &logs_item, &sep, &quit_item])
        .map_err(|e| format!("Failed to populate tray menu: {}", e))?;

    let (rgba, w, h) = generate_brand_icon_rgba();
    let icon = TrayIconImage::from_rgba(rgba, w, h)
        .map_err(|e| format!("Failed to construct tray icon: {}", e))?;

    TrayIconBuilder::new()
        .with_tooltip(WINDOW_TITLE)
        .with_icon(icon)
        .with_menu(Box::new(menu))
        .build()
        .map_err(|e| format!("Failed to create tray icon: {}", e))
}
