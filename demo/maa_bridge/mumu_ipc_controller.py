"""
MuMu Player Native Host IPC Controller (external_renderer_ipc.dll / nemu_ipc).

Communicates directly with the MuMu Player host renderer process via shared memory
and native host-side touch injection (`nemu_capture_display` / `nemu_input_event_touch_*`),
completely bypassing `adb shell input`, MaaTouch/Minitouch binaries, and Android `adbd`.
Supports MuMu Player 5 (MuMu NX: `nx_main/sdk/external_renderer_ipc.dll` and
`nx_device/*/shell/sdk/external_renderer_ipc.dll`) as well as MuMu Player 12 / Global 12,
with optional humanized coordinate jitter, press duration jitter, and eased swipe curves.
"""

from __future__ import annotations

from dataclasses import dataclass
import ctypes
import json
import logging
import math
import os
from pathlib import Path
import random
import subprocess
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from demo.maa_bridge.base_controller import (
    BaseController,
    ControllerExecutionError,
)

logger = logging.getLogger(__name__)


DEFAULT_GAKUMAS_APP_PKG: str = "com.bandainamcoent.idolmaster_gakuen"
CANDIDATE_GAKUMAS_APP_PKGS: Tuple[str, ...] = (
    DEFAULT_GAKUMAS_APP_PKG,
)


@dataclass
class MuMuIpcConfig:
    """Configuration for MuMu Player host-side IPC controller."""

    mumu_path: Optional[str] = None
    instance_index: int = 0
    display_id: int = 0
    app_pkg: Optional[str] = DEFAULT_GAKUMAS_APP_PKG
    app_index: int = 0
    auto_display_id: bool = True
    display_refresh_interval_s: float = 0.8
    humanize: bool = True
    click_jitter_px: float = 3.0
    tap_hold_ms_min: int = 45
    tap_hold_ms_max: int = 95
    swipe_step_interval_ms: int = 12
    long_press_jitter_px: float = 1.5
    flip_vertical: bool = True
    pixel_format: str = "rgba"  # 'rgba' | 'bgra'
    retry_count: int = 1
    fallback_to_mock: bool = False


KNOWN_MUMU_ROOTS: Tuple[str, ...] = (
    r"C:\Program Files\Netease\MuMu",
    r"C:\Program Files\Netease\MuMuPlayer-12.0",
    r"C:\Program Files\Netease\MuMuPlayerGlobal-12.0",
    r"C:\Program Files\MuMuPlayer-12.0",
    r"D:\Program Files\Netease\MuMu",
    r"D:\Program Files\Netease\MuMuPlayer-12.0",
    r"D:\Program Files\Netease\MuMuPlayerGlobal-12.0",
    r"D:\MuMu",
    r"D:\MuMuPlayer-12.0",
    r"E:\Program Files\Netease\MuMu",
    r"E:\Program Files\Netease\MuMuPlayer-12.0",
)


def _query_registry_mumu_roots() -> List[Path]:
    """Best-effort lookup of MuMu installation roots from Windows Registry."""
    if os.name != "nt":
        return []
    found: List[Path] = []
    try:
        import winreg  # type: ignore[import-not-found]
    except ImportError:
        return found

    uninstall_paths = (
        (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"),
        (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall"),
        (winreg.HKEY_CURRENT_USER, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"),
    )
    for hive, subkey_path in uninstall_paths:
        try:
            with winreg.OpenKey(hive, subkey_path) as root_key:
                idx = 0
                while True:
                    try:
                        name = winreg.EnumKey(root_key, idx)
                        idx += 1
                    except OSError:
                        break
                    if "mumu" not in name.lower() and "nemu" not in name.lower():
                        continue
                    try:
                        with winreg.OpenKey(root_key, name) as item_key:
                            for val_name in ("InstallLocation", "UninstallString", "DisplayIcon"):
                                try:
                                    raw_val, _ = winreg.QueryValueEx(item_key, val_name)
                                except OSError:
                                    continue
                                if not isinstance(raw_val, str) or not raw_val.strip():
                                    continue
                                cleaned = raw_val.strip().strip('"').split(",")[0].strip().strip('"')
                                p = Path(cleaned)
                                cand = p if p.is_dir() else p.parent
                                # Normalize nx_main / shell / nx_device subdirs up to root if needed
                                if cand.name.lower() in ("nx_main", "shell", "sdk"):
                                    cand = cand.parent
                                if cand.exists() and cand not in found:
                                    found.append(cand)
                    except OSError:
                        continue
        except OSError:
            continue
    return found


def _expand_root_to_candidates(root: Path) -> List[Tuple[Path, Path]]:
    """
    Given a MuMu install directory (or direct DLL path), yield ordered
    `(dll_path, connect_root)` pairs to try with `nemu_connect`.
    """
    candidates: List[Tuple[Path, Path]] = []

    def _add(dll_p: Path, conn_p: Path) -> None:
        if dll_p.is_file():
            pair = (dll_p.resolve(), conn_p.resolve())
            if pair not in candidates:
                candidates.append(pair)

    if root.is_file() and root.name.lower().endswith(".dll"):
        dll_p = root.resolve()
        # Infer connect root candidates from DLL layout:
        #   <root>/nx_main/sdk/external_renderer_ipc.dll -> <root>, <root>/nx_main
        #   <root>/shell/sdk/external_renderer_ipc.dll   -> <root>
        parent2 = dll_p.parent.parent if dll_p.parent.name.lower() == "sdk" else dll_p.parent
        parent3 = parent2.parent if parent2.name.lower() in ("nx_main", "shell") else parent2
        _add(dll_p, parent3)
        _add(dll_p, parent2)
        return candidates

    if not root.exists():
        return candidates

    # Normalize if user pointed directly at nx_main or shell
    base_root = root.parent if root.name.lower() in ("nx_main", "shell") else root

    # 1. MuMu 5 / MuMu NX primary layout: <root>/nx_main/sdk/external_renderer_ipc.dll
    nx_main_dll = base_root / "nx_main" / "sdk" / "external_renderer_ipc.dll"
    _add(nx_main_dll, base_root)
    _add(nx_main_dll, base_root / "nx_main")

    # 2. MuMu 5 / MuMu NX device layout: <root>/nx_device/<ver>/shell/sdk/external_renderer_ipc.dll
    nx_dev_dir = base_root / "nx_device"
    if nx_dev_dir.is_dir():
        try:
            ver_dirs = sorted(
                (d for d in nx_dev_dir.iterdir() if d.is_dir()),
                key=lambda p: p.name,
                reverse=True,
            )
        except OSError:
            ver_dirs = []
        for vd in ver_dirs:
            dev_dll = vd / "shell" / "sdk" / "external_renderer_ipc.dll"
            _add(dev_dll, vd)
            _add(dev_dll, base_root)

    # 3. MuMu 12 / Global 12 classic layout: <root>/shell/sdk/external_renderer_ipc.dll
    classic_dll = base_root / "shell" / "sdk" / "external_renderer_ipc.dll"
    _add(classic_dll, base_root)
    _add(classic_dll, base_root / "shell")

    # 4. Direct sdk child if user pointed at nx_device/<ver>/shell or similar
    direct_dll = root / "sdk" / "external_renderer_ipc.dll"
    _add(direct_dll, root.parent if root.name.lower() in ("nx_main", "shell") else root)
    _add(direct_dll, root)

    return candidates


def resolve_mumu_candidates(user_path: Optional[str] = None) -> List[Tuple[Path, Path]]:
    """
    Resolve all valid `(external_renderer_ipc.dll, connect_root)` candidates on this machine
    in priority order: explicit user path -> env vars -> known roots -> Windows registry.
    """
    roots: List[Path] = []
    seen_roots: set[str] = set()

    def _push(raw: Optional[str | Path]) -> None:
        if not raw:
            return
        p = Path(str(raw).strip().strip('"'))
        key = str(p).lower()
        if key not in seen_roots:
            seen_roots.add(key)
            roots.append(p)

    _push(user_path)
    _push(os.getenv("MUMU_IPC_DLL"))
    _push(os.getenv("MUMU_PATH"))
    for known in KNOWN_MUMU_ROOTS:
        _push(known)
    for reg_root in _query_registry_mumu_roots():
        _push(reg_root)

    out: List[Tuple[Path, Path]] = []
    for r in roots:
        for pair in _expand_root_to_candidates(r):
            if pair not in out:
                out.append(pair)
    return out


def resolve_mumu_manager_path(user_path: Optional[str] = None) -> Optional[Path]:
    """Locate `MuMuManager.exe` (MuMu NX `nx_main/` or MuMu 12 `shell/`)."""
    search_roots: List[Path] = []
    if user_path:
        p = Path(str(user_path).strip().strip('"'))
        if p.is_file():
            p = p.parent
        if p.name.lower() in ("sdk",):
            p = p.parent
        if p.name.lower() in ("nx_main", "shell"):
            p = p.parent
        search_roots.append(p)
    for env_k in ("MUMU_PATH",):
        v = os.getenv(env_k)
        if v:
            search_roots.append(Path(v.strip().strip('"')))
    for known in KNOWN_MUMU_ROOTS:
        search_roots.append(Path(known))
    search_roots.extend(_query_registry_mumu_roots())

    for root in search_roots:
        for rel in (
            Path("nx_main") / "MuMuManager.exe",
            Path("shell") / "MuMuManager.exe",
            Path("MuMuManager.exe"),
        ):
            cand = root / rel
            if cand.is_file():
                return cand.resolve()
    return None


def query_mumu_instance_app_keptlive(
    instance_index: int = 0,
    *,
    mumu_path: Optional[str] = None,
    mgr_path: Optional[Path] = None,
    timeout: float = 1.8,
) -> Optional[bool]:
    """
    Query `MuMuManager.exe setting -v <index> -k app_keptlive` to detect whether
    MuMu's multi-tab background keep-alive mode ("后台挂机时保活运行") is enabled.
    When enabled, Android Desktop stays on `display_id=0` while opened app tabs
    render on independent VirtualDisplays (`display_id >= 1`).
    """
    resolved_mgr = mgr_path if mgr_path is not None else resolve_mumu_manager_path(mumu_path)
    if resolved_mgr is None or not resolved_mgr.is_file():
        return None
    try:
        creationflags = int(getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)) if os.name == "nt" else 0
        res = subprocess.run(
            [str(resolved_mgr), "setting", "-v", str(int(instance_index)), "-k", "app_keptlive"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            creationflags=creationflags,
        )
        raw = (res.stdout or "").strip()
        if not raw:
            return None
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            val = parsed.get("app_keptlive")
            if isinstance(val, dict):
                val = val.get("value")
            if isinstance(val, bool):
                return val
            if isinstance(val, str):
                low = val.strip().lower()
                if low in ("true", "1", "yes", "on"):
                    return True
                if low in ("false", "0", "no", "off"):
                    return False
    except Exception:
        return None
    return None


def discover_mumu_instances(mumu_path: Optional[str] = None, timeout: float = 3.5) -> Dict[str, Any]:
    """
    Inspect local MuMu Player installation and query `MuMuManager.exe info -v all`
    to list available emulator instances without requiring ADB.
    """
    candidates = resolve_mumu_candidates(mumu_path)
    dll_path = str(candidates[0][0]) if candidates else ""
    mumu_root = str(candidates[0][1]) if candidates else ""
    mgr_path = resolve_mumu_manager_path(mumu_path)

    instances: List[Dict[str, Any]] = []
    error_msg = ""

    if mgr_path is not None:
        try:
            creationflags = int(getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)) if os.name == "nt" else 0
            res = subprocess.run(
                [str(mgr_path), "info", "-v", "all"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                creationflags=creationflags,
            )
            raw_out = (res.stdout or "").strip()
            if raw_out:
                parsed = json.loads(raw_out)
                if isinstance(parsed, dict):
                    # Single-instance flat dict vs multi-instance map keyed by index
                    if "index" in parsed and not any(isinstance(v, dict) for v in parsed.values()):
                        items = [parsed]
                    else:
                        items = [v for v in parsed.values() if isinstance(v, dict)]
                    for item in items:
                        try:
                            idx_i = int(item.get("index", 0))
                        except (TypeError, ValueError):
                            idx_i = 0
                        adb_port_raw = item.get("adb_port")
                        try:
                            adb_port_val = int(adb_port_raw) if adb_port_raw not in (None, "", 0) else None
                        except (TypeError, ValueError):
                            adb_port_val = None
                        keptlive = query_mumu_instance_app_keptlive(
                            idx_i, mgr_path=mgr_path, timeout=min(1.5, timeout)
                        )
                        instances.append(
                            {
                                "index": idx_i,
                                "name": str(item.get("name") or f"MuMu #{idx_i}"),
                                "is_android_started": bool(item.get("is_android_started", False)),
                                "is_process_started": bool(item.get("is_process_started", False)),
                                "android_version": str(item.get("android_version") or ""),
                                "adb_host": str(item.get("adb_host_ip") or "127.0.0.1"),
                                "adb_port": adb_port_val,
                                "app_keptlive": keptlive,
                            }
                        )
                    instances.sort(key=lambda x: x["index"])
        except Exception as exc:
            error_msg = str(exc)

    return {
        "ok": bool(dll_path),
        "mumu_root": mumu_root,
        "dll_path": dll_path,
        "manager_path": str(mgr_path) if mgr_path else "",
        "instances": instances,
        "error": error_msg,
    }


def _bind_dll_signatures(lib: Any) -> None:
    """Declare strict ctypes argtypes/restype for external_renderer_ipc.dll functions."""
    if not isinstance(lib, ctypes.CDLL):
        return

    if hasattr(lib, "nemu_connect"):
        lib.nemu_connect.argtypes = [ctypes.c_wchar_p, ctypes.c_int]
        lib.nemu_connect.restype = ctypes.c_int
    if hasattr(lib, "nemu_disconnect"):
        lib.nemu_disconnect.argtypes = [ctypes.c_int]
        lib.nemu_disconnect.restype = None
    if hasattr(lib, "nemu_get_display_id"):
        lib.nemu_get_display_id.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
        lib.nemu_get_display_id.restype = ctypes.c_int
    if hasattr(lib, "nemu_capture_display"):
        lib.nemu_capture_display.argtypes = [
            ctypes.c_int,
            ctypes.c_uint,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_void_p,
        ]
        lib.nemu_capture_display.restype = ctypes.c_int
    if hasattr(lib, "nemu_input_event_touch_down"):
        lib.nemu_input_event_touch_down.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.nemu_input_event_touch_down.restype = ctypes.c_int
    if hasattr(lib, "nemu_input_event_touch_up"):
        lib.nemu_input_event_touch_up.argtypes = [ctypes.c_int, ctypes.c_int]
        lib.nemu_input_event_touch_up.restype = ctypes.c_int
    if hasattr(lib, "nemu_input_event_finger_touch_down"):
        lib.nemu_input_event_finger_touch_down.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.nemu_input_event_finger_touch_down.restype = ctypes.c_int
    if hasattr(lib, "nemu_input_event_finger_touch_up"):
        lib.nemu_input_event_finger_touch_up.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.nemu_input_event_finger_touch_up.restype = ctypes.c_int


def _ease_in_out_quad(t: float) -> float:
    if t < 0.5:
        return 2.0 * t * t
    return 1.0 - math.pow(-2.0 * t + 2.0, 2.0) / 2.0


class MuMuIpcController(BaseController):
    """
    Direct host-side IPC controller for MuMu Player (`external_renderer_ipc.dll`).

    Provides zero-ADB shared-memory frame capture and host virtual touchscreen injection,
    with built-in optional humanization (micro coordinate jitter, randomized press hold,
    and eased multi-point swipe trajectories).
    """

    def __init__(
        self,
        mumu_path: Optional[Any] = None,
        instance_index: Optional[int] = None,
        config: Optional[MuMuIpcConfig] = None,
        *,
        dll_loader: Optional[Callable[[str], Any]] = None,
        rng: Optional[random.Random] = None,
        sleep_fn: Optional[Callable[[float], None]] = None,
        **kwargs: Any,
    ):
        if isinstance(mumu_path, MuMuIpcConfig) and config is None:
            config = mumu_path
            mumu_path = None
        if config is not None:
            self.config = config
        else:
            self.config = MuMuIpcConfig(
                mumu_path=str(mumu_path) if mumu_path else kwargs.pop("mumu_path", None),
                instance_index=int(instance_index if instance_index is not None else kwargs.pop("instance_index", 0)),
                **kwargs,
            )

        self._dll_loader = dll_loader or ctypes.CDLL
        self._rng = rng or random.Random()
        self._sleep = sleep_fn or time.sleep
        self._lock = threading.RLock()

        self._lib: Optional[Any] = None
        self._handle: int = 0
        self._display_id: int = int(self.config.display_id)
        self._display_source: str = "init"
        self._last_display_check_ts: float = 0.0
        self._instance_app_keptlive: Optional[bool] = None
        self._dll_path: Optional[str] = None
        self._connect_root: Optional[str] = None
        self._connected: bool = False
        self._last_frame_size: Optional[Tuple[int, int]] = None
        self._rgba_buf: Optional[np.ndarray] = None
        self._mock_delegate: Optional[Any] = None
        self._last_error: str = ""

    @property
    def display_id(self) -> int:
        return self._display_id

    @property
    def display_source(self) -> str:
        return self._display_source

    @property
    def app_keptlive(self) -> Optional[bool]:
        return self._instance_app_keptlive

    @property
    def is_live_controller(self) -> bool:
        return self._mock_delegate is None

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def resolution(self) -> Tuple[int, int]:
        return self._last_frame_size or (1080, 1920)

    @property
    def target_label(self) -> str:
        return f"mumu-ipc://instance-{self.config.instance_index}/display-{self._display_id}"

    @property
    def last_error(self) -> str:
        return self._last_error

    @property
    def dll_path(self) -> Optional[str]:
        return self._dll_path

    @property
    def connect_root(self) -> Optional[str]:
        return self._connect_root

    def _activate_mock_fallback(self) -> bool:
        from demo.maa_bridge.mock_controller import MockController

        self._mock_delegate = MockController()
        self._mock_delegate.connect()
        self._connected = True
        return True

    def connect(self) -> bool:
        """Load `external_renderer_ipc.dll` and connect to the configured MuMu instance."""
        with self._lock:
            self._last_error = ""
            if self._connected and self._handle > 0 and self._lib is not None:
                return True

            candidates = resolve_mumu_candidates(self.config.mumu_path)
            if not candidates and self._dll_loader is not ctypes.CDLL and self.config.mumu_path:
                # Allow synthetic paths in unit tests with custom dll_loader
                p = Path(self.config.mumu_path)
                candidates = [(p, p.parent)]

            if not candidates:
                self._last_error = (
                    "未找到 MuMu 模拟器 IPC 组件 (external_renderer_ipc.dll)，"
                    "请确认已安装 MuMu 5 (NX) 或 MuMu 12，或在配置中手动填写安装目录"
                )
                logger.warning("MuMuIpcController: %s", self._last_error)
                if self.config.fallback_to_mock:
                    return self._activate_mock_fallback()
                self._connected = False
                return False

            attempted: List[str] = []
            for dll_p, conn_root in candidates:
                try:
                    lib = self._dll_loader(str(dll_p))
                    _bind_dll_signatures(lib)
                except Exception as exc:
                    attempted.append(f"{dll_p}: load failed ({exc})")
                    continue

                if not hasattr(lib, "nemu_connect") or not hasattr(lib, "nemu_capture_display"):
                    attempted.append(f"{dll_p}: missing nemu_connect/nemu_capture_display exports")
                    continue

                try:
                    handle = int(lib.nemu_connect(str(conn_root), int(self.config.instance_index)))
                except Exception as exc:
                    attempted.append(f"{dll_p} ({conn_root}): nemu_connect raised ({exc})")
                    continue

                if handle > 0:
                    self._lib = lib
                    self._handle = handle
                    self._dll_path = str(dll_p)
                    self._connect_root = str(conn_root)
                    self._display_id = int(self.config.display_id)
                    self._display_source = "config"
                    self._last_display_check_ts = 0.0
                    if self._dll_loader is ctypes.CDLL:
                        self._instance_app_keptlive = query_mumu_instance_app_keptlive(
                            self.config.instance_index,
                            mumu_path=self.config.mumu_path or str(conn_root),
                        )
                    else:
                        self._instance_app_keptlive = None
                    self._connected = True
                    self._last_frame_size = None
                    self._rgba_buf = None
                    self.refresh_display_id(force=True)
                    logger.info(
                        "MuMuIpcController connected: instance=%d display=%d (src=%s, keptlive=%s) handle=%d root=%s dll=%s",
                        self.config.instance_index,
                        self._display_id,
                        self._display_source,
                        self._instance_app_keptlive,
                        self._handle,
                        self._connect_root,
                        self._dll_path,
                    )
                    return True

                attempted.append(f"nemu_connect({conn_root!r}, {self.config.instance_index}) -> {handle}")

            self._last_error = (
                f"无法通过 MuMu IPC 连接到实例 #{self.config.instance_index}（请确认 MuMu 模拟器已完全启动并进入桌面）。"
                + (f" 详情: {'; '.join(attempted[:3])}" if attempted else "")
            )
            logger.warning("MuMuIpcController connect failed: %s", self._last_error)
            if self.config.fallback_to_mock:
                return self._activate_mock_fallback()
            self._connected = False
            self._handle = 0
            return False

    def disconnect(self) -> None:
        with self._lock:
            self._connected = False
            if self._lib is not None and self._handle > 0 and hasattr(self._lib, "nemu_disconnect"):
                try:
                    self._lib.nemu_disconnect(self._handle)
                except Exception:
                    pass
            self._handle = 0
            self._last_display_check_ts = 0.0
            self._last_frame_size = None
            self._rgba_buf = None
            if self._mock_delegate is not None:
                try:
                    self._mock_delegate.disconnect()
                except Exception:
                    pass
                self._mock_delegate = None

    def _reconnect_once(self) -> bool:
        self.disconnect()
        return self.connect()

    def _probe_display_size(self, display_id: int) -> Optional[Tuple[int, int]]:
        """Return `(width, height)` if `display_id` currently exists and is capturable, else `None`."""
        if self._lib is None or self._handle <= 0:
            return None
        w = ctypes.c_int(0)
        h = ctypes.c_int(0)
        try:
            ret = int(
                self._lib.nemu_capture_display(
                    self._handle,
                    int(display_id),
                    0,
                    ctypes.byref(w),
                    ctypes.byref(h),
                    None,
                )
            )
        except Exception:
            return None
        if ret == 0 and w.value > 0 and h.value > 0:
            return int(w.value), int(h.value)
        return None

    def _candidate_app_packages(self) -> List[str]:
        pkgs: List[str] = []
        raw = str(self.config.app_pkg or "").strip()
        if raw:
            for part in raw.replace(";", ",").split(","):
                cleaned = part.strip()
                if cleaned and cleaned not in pkgs:
                    pkgs.append(cleaned)
        return pkgs

    def _probe_secondary_displays(self, max_display_id: int = 4) -> Optional[Tuple[int, str]]:
        """
        Probe non-zero VirtualDisplays (`1..max_display_id`) created by MuMu's
        multi-tab `app_keptlive` mode. Prefers portrait game displays (`h > w`).
        """
        portrait_hits: List[Tuple[int, int, int]] = []
        other_hits: List[Tuple[int, int, int]] = []
        for cand_did in range(1, max_display_id + 1):
            sz = self._probe_display_size(cand_did)
            if sz is None:
                continue
            w, h = sz
            if h > w:
                portrait_hits.append((cand_did, w, h))
            else:
                other_hits.append((cand_did, w, h))
        if portrait_hits:
            did, w, h = portrait_hits[-1]
            return did, f"probe:portrait-{w}x{h}"
        if other_hits:
            did, w, h = other_hits[-1]
            return did, f"probe:{w}x{h}"
        return None

    def _apply_display_id(self, new_did: int, source: str) -> int:
        new_did_i = max(0, int(new_did))
        prev = self._display_id
        self._display_source = source
        if new_did_i != prev:
            self._display_id = new_did_i
            self._last_frame_size = None
            self._rgba_buf = None
            logger.info(
                "MuMuIpcController switched display_id: %d -> %d (instance=%d, source=%s)",
                prev,
                new_did_i,
                self.config.instance_index,
                source,
            )
        return self._display_id

    def refresh_display_id(self, *, force: bool = False) -> int:
        """
        Resolve the active MuMu VirtualDisplay ID for Gakumas.

        In MuMu 12 / MuMu 5 (NX) with "后台挂机时保活运行" (`app_keptlive=true`),
        the Android Launcher Desktop stays permanently on `display_id=0` while each
        opened app tab renders on its own VirtualDisplay (`display_id >= 1`).
        """
        with self._lock:
            if self._lib is None or self._handle <= 0 or self._mock_delegate is not None:
                return self._display_id

            configured_did = max(0, int(self.config.display_id))
            if configured_did > 0:
                if self._probe_display_size(configured_did) is not None:
                    self._last_display_check_ts = time.monotonic()
                    return self._apply_display_id(configured_did, f"manual:{configured_did}")
                # Explicit display_id closed or invalid -> fall through to auto recovery

            if configured_did == 0 and not self.config.auto_display_id:
                self._last_display_check_ts = time.monotonic()
                return self._apply_display_id(0, "fixed:0")

            now = time.monotonic()
            interval = max(0.0, float(self.config.display_refresh_interval_s))
            if not force and self._last_display_check_ts > 0.0 and (now - self._last_display_check_ts) < interval:
                return self._display_id
            self._last_display_check_ts = now

            # Tier 1: Official nemu_get_display_id(handle, pkg, app_index)
            saw_zero_source: Optional[str] = None
            pkgs = self._candidate_app_packages()
            if pkgs and hasattr(self._lib, "nemu_get_display_id"):
                base_aidx = max(0, int(self.config.app_index))
                app_indices = [base_aidx] + [i for i in (0, 1, 2) if i != base_aidx]
                for pkg in pkgs:
                    pkg_bytes = pkg.encode("utf-8")
                    for aidx in app_indices:
                        try:
                            did = int(self._lib.nemu_get_display_id(self._handle, pkg_bytes, int(aidx)))
                        except Exception:
                            continue
                        if did > 0 and self._probe_display_size(did) is not None:
                            return self._apply_display_id(did, f"pkg:{pkg}#{aidx}")
                        if did == 0 and saw_zero_source is None:
                            saw_zero_source = f"pkg:{pkg}#{aidx}"

            # If nemu_get_display_id returned 0 and app_keptlive is NOT enabled, Gakumas is on main display 0.
            # (If app_keptlive IS explicitly True, Android Desktop owns display 0 so we still check 1..4 first!)
            if saw_zero_source is not None and self._instance_app_keptlive is not True:
                return self._apply_display_id(0, saw_zero_source)

            # Tier 2: Probe active secondary VirtualDisplays (1..4) for custom/cloned package names
            # or older MuMu builds with app_keptlive=true.
            probed = self._probe_secondary_displays(max_display_id=4)
            if probed is not None:
                return self._apply_display_id(probed[0], probed[1])

            if saw_zero_source is not None:
                return self._apply_display_id(0, saw_zero_source)
            return self._apply_display_id(0, "default:0")

    def _query_display_size(self) -> Tuple[int, int]:
        assert self._lib is not None
        w = ctypes.c_int(0)
        h = ctypes.c_int(0)
        ret = int(
            self._lib.nemu_capture_display(
                self._handle,
                int(self._display_id),
                0,
                ctypes.byref(w),
                ctypes.byref(h),
                None,
            )
        )
        if ret != 0 or w.value <= 0 or h.value <= 0:
            raise ControllerExecutionError(
                f"nemu_capture_display resolution query failed on display={self._display_id} (ret={ret}, size={w.value}x{h.value})"
            )
        return int(w.value), int(h.value)

    def _capture_once(self) -> np.ndarray:
        assert self._lib is not None
        if self._last_frame_size is None or self._rgba_buf is None:
            w, h = self._query_display_size()
            self._last_frame_size = (w, h)
            self._rgba_buf = np.empty((h, w, 4), dtype=np.uint8)
        else:
            w, h = self._last_frame_size

        w_c = ctypes.c_int(w)
        h_c = ctypes.c_int(h)
        buf = self._rgba_buf
        ret = int(
            self._lib.nemu_capture_display(
                self._handle,
                int(self._display_id),
                int(buf.nbytes),
                ctypes.byref(w_c),
                ctypes.byref(h_c),
                ctypes.c_void_p(buf.ctypes.data),
            )
        )
        if ret != 0:
            # Display resolution or orientation may have changed; re-query and retry once immediately
            nw, nh = self._query_display_size()
            self._last_frame_size = (nw, nh)
            buf = np.empty((nh, nw, 4), dtype=np.uint8)
            self._rgba_buf = buf
            w_c = ctypes.c_int(nw)
            h_c = ctypes.c_int(nh)
            ret = int(
                self._lib.nemu_capture_display(
                    self._handle,
                    int(self._display_id),
                    int(buf.nbytes),
                    ctypes.byref(w_c),
                    ctypes.byref(h_c),
                    ctypes.c_void_p(buf.ctypes.data),
                )
            )
            if ret != 0:
                raise ControllerExecutionError(f"nemu_capture_display failed (ret={ret})")
            w, h = nw, nh

        if (w_c.value > 0 and h_c.value > 0) and (w_c.value != w or h_c.value != h):
            # Resolution changed mid-capture; re-capture with updated buffer
            nw, nh = int(w_c.value), int(h_c.value)
            self._last_frame_size = (nw, nh)
            buf = np.empty((nh, nw, 4), dtype=np.uint8)
            self._rgba_buf = buf
            ret2 = int(
                self._lib.nemu_capture_display(
                    self._handle,
                    int(self._display_id),
                    int(buf.nbytes),
                    ctypes.byref(w_c),
                    ctypes.byref(h_c),
                    ctypes.c_void_p(buf.ctypes.data),
                )
            )
            if ret2 != 0:
                raise ControllerExecutionError(f"nemu_capture_display resize retry failed (ret={ret2})")

        frame_4c = buf[::-1] if self.config.flip_vertical else buf
        if (self.config.pixel_format or "rgba").lower() == "bgra":
            rgb = frame_4c[:, :, [2, 1, 0]]
        else:
            rgb = frame_4c[:, :, :3]
        return np.ascontiguousarray(rgb, dtype=np.uint8)

    def screencap(self) -> np.ndarray:
        with self._lock:
            if not self._connected:
                raise ControllerExecutionError("MuMuIpcController is not connected")
            if self._mock_delegate is not None:
                return self._mock_delegate.screencap()
            if self._lib is None or self._handle <= 0:
                raise ControllerExecutionError("MuMu IPC handle is invalid")

            self.refresh_display_id(force=False)
            last_err: Optional[Exception] = None
            attempts = max(1, int(self.config.retry_count) + 1)
            for attempt in range(attempts):
                try:
                    return self._capture_once()
                except Exception as exc:
                    last_err = exc
                    # Tab may have closed/reopened on a different display_id; force display refresh before reconnect
                    prev_did = self._display_id
                    if self.refresh_display_id(force=True) != prev_did:
                        try:
                            return self._capture_once()
                        except Exception as exc2:
                            last_err = exc2
                    if attempt + 1 < attempts and self._reconnect_once():
                        continue
                    break

            if self.config.fallback_to_mock:
                logger.warning("MuMu IPC screencap failed (%s); falling back to mock.", last_err)
                self._activate_mock_fallback()
                return self._mock_delegate.screencap()

            raise ControllerExecutionError(f"MuMu IPC screencap failed: {last_err}") from last_err

    def _normalize_point(self, x: int, y: int) -> Tuple[int, int]:
        ix = int(round(float(x)))
        iy = int(round(float(y)))
        if self._last_frame_size is not None:
            fw, fh = self._last_frame_size
            if (fw, fh) != (1080, 1920) and (ix > fw or iy > fh):
                ix = int(round(ix * fw / 1080.0))
                iy = int(round(iy * fh / 1920.0))
            ix = max(0, min(fw - 1, ix))
            iy = max(0, min(fh - 1, iy))
        return ix, iy

    def _jitter_point(self, x: int, y: int, max_radius: float) -> Tuple[int, int]:
        if not self.config.humanize or max_radius <= 0.0:
            return x, y
        sigma = max_radius * 0.5
        dx = max(-max_radius, min(max_radius, self._rng.gauss(0.0, sigma)))
        dy = max(-max_radius, min(max_radius, self._rng.gauss(0.0, sigma)))
        nx = int(round(x + dx))
        ny = int(round(y + dy))
        if self._last_frame_size is not None:
            fw, fh = self._last_frame_size
            nx = max(0, min(fw - 1, nx))
            ny = max(0, min(fh - 1, ny))
        return nx, ny

    def _touch_down(self, x: int, y: int) -> bool:
        assert self._lib is not None
        if hasattr(self._lib, "nemu_input_event_touch_down"):
            ret = int(self._lib.nemu_input_event_touch_down(self._handle, int(self._display_id), int(x), int(y)))
            return ret == 0
        if hasattr(self._lib, "nemu_input_event_finger_touch_down"):
            ret = int(
                self._lib.nemu_input_event_finger_touch_down(self._handle, int(self._display_id), 1, int(x), int(y))
            )
            return ret == 0
        raise ControllerExecutionError("Loaded MuMu IPC DLL does not export touch_down")

    def _touch_up(self) -> bool:
        assert self._lib is not None
        if hasattr(self._lib, "nemu_input_event_touch_up"):
            ret = int(self._lib.nemu_input_event_touch_up(self._handle, int(self._display_id)))
            return ret == 0
        if hasattr(self._lib, "nemu_input_event_finger_touch_up"):
            ret = int(self._lib.nemu_input_event_finger_touch_up(self._handle, int(self._display_id), 1))
            return ret == 0
        raise ControllerExecutionError("Loaded MuMu IPC DLL does not export touch_up")

    def _run_with_reconnect(self, fn: Callable[[], bool]) -> bool:
        attempts = max(1, int(self.config.retry_count) + 1)
        for attempt in range(attempts):
            try:
                if fn():
                    return True
            except Exception as exc:
                logger.warning("MuMu IPC input error (attempt %d/%d): %s", attempt + 1, attempts, exc)
            if attempt + 1 < attempts and self._reconnect_once():
                continue
            break
        return False

    def click(self, x: int, y: int, *, jitter: bool = True) -> bool:
        with self._lock:
            if not self._connected:
                raise ControllerExecutionError("MuMuIpcController is not connected")
            if self._mock_delegate is not None:
                return self._mock_delegate.click(int(x), int(y))

            if self._last_display_check_ts == 0.0:
                self.refresh_display_id(force=True)
            nx, ny = self._normalize_point(x, y)
            if jitter:
                jx, jy = self._jitter_point(nx, ny, float(self.config.click_jitter_px))
            else:
                jx, jy = nx, ny

            def _do_click() -> bool:
                if not self._touch_down(jx, jy):
                    return False
                try:
                    if self.config.humanize:
                        lo = max(10, int(self.config.tap_hold_ms_min))
                        hi = max(lo, int(self.config.tap_hold_ms_max))
                        hold_s = self._rng.uniform(lo, hi) / 1000.0
                    else:
                        hold_s = 0.035
                    self._sleep(hold_s)
                finally:
                    up_ok = self._touch_up()
                return up_ok

            return self._run_with_reconnect(_do_click)

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 200) -> bool:
        with self._lock:
            if not self._connected:
                raise ControllerExecutionError("MuMuIpcController is not connected")
            if self._mock_delegate is not None:
                return self._mock_delegate.swipe(int(x1), int(y1), int(x2), int(y2), int(duration_ms))

            if self._last_display_check_ts == 0.0:
                self.refresh_display_id(force=True)
            sx, sy = self._normalize_point(x1, y1)
            ex, ey = self._normalize_point(x2, y2)

            if sx == ex and sy == ey:
                return self.long_press(sx, sy, duration_ms=duration_ms)

            dur_ms = max(40, int(duration_ms))
            if self.config.humanize:
                dur_ms = max(40, int(round(dur_ms * self._rng.uniform(0.92, 1.12))))
                sx, sy = self._jitter_point(sx, sy, min(2.5, float(self.config.click_jitter_px)))
                ex, ey = self._jitter_point(ex, ey, min(2.5, float(self.config.click_jitter_px)))

            step_ms = max(8, int(self.config.swipe_step_interval_ms))
            steps = max(6, min(40, int(round(dur_ms / step_ms))))
            dt = (dur_ms / 1000.0) / steps

            # Mild perpendicular arc offset in the middle of the swipe for natural finger curve
            dx_total = ex - sx
            dy_total = ey - sy
            dist = math.hypot(dx_total, dy_total) or 1.0
            perp_x = -dy_total / dist
            perp_y = dx_total / dist
            arc_amp = self._rng.uniform(-4.0, 4.0) if self.config.humanize else 0.0

            def _do_swipe() -> bool:
                if not self._touch_down(sx, sy):
                    return False
                try:
                    for i in range(1, steps + 1):
                        self._sleep(dt)
                        t = i / steps
                        eased = _ease_in_out_quad(t) if self.config.humanize else t
                        arc = math.sin(math.pi * t) * arc_amp
                        px = int(round(sx + dx_total * eased + perp_x * arc))
                        py = int(round(sy + dy_total * eased + perp_y * arc))
                        if self._last_frame_size is not None:
                            fw, fh = self._last_frame_size
                            px = max(0, min(fw - 1, px))
                            py = max(0, min(fh - 1, py))
                        if not self._touch_down(px, py):
                            return False
                    if self.config.humanize:
                        self._sleep(self._rng.uniform(0.015, 0.030))
                finally:
                    up_ok = self._touch_up()
                return up_ok

            return self._run_with_reconnect(_do_swipe)

    def long_press(self, x: int, y: int, duration_ms: int = 900, *, jitter: bool = True) -> bool:
        with self._lock:
            if not self._connected:
                raise ControllerExecutionError("MuMuIpcController is not connected")
            if self._mock_delegate is not None:
                return self._mock_delegate.long_press(int(x), int(y), int(duration_ms))

            if self._last_display_check_ts == 0.0:
                self.refresh_display_id(force=True)
            nx, ny = self._normalize_point(x, y)
            if jitter:
                jx, jy = self._jitter_point(nx, ny, min(2.0, float(self.config.click_jitter_px)))
            else:
                jx, jy = nx, ny
            dur_ms = max(100, int(duration_ms))
            if self.config.humanize:
                dur_ms = max(100, int(round(dur_ms * self._rng.uniform(0.95, 1.08))))

            def _do_long_press() -> bool:
                if not self._touch_down(jx, jy):
                    return False
                try:
                    total_s = dur_ms / 1000.0
                    if self.config.humanize and total_s >= 0.35 and self.config.long_press_jitter_px > 0:
                        # Subtle sub-slop micro-tremor mid-hold (<= 1.5px, never triggers drag cancel)
                        half = total_s * self._rng.uniform(0.42, 0.58)
                        self._sleep(half)
                        tx, ty = self._jitter_point(jx, jy, min(1.5, float(self.config.long_press_jitter_px)))
                        self._touch_down(tx, ty)
                        self._sleep(max(0.02, total_s - half))
                    else:
                        self._sleep(total_s)
                finally:
                    up_ok = self._touch_up()
                return up_ok

            return self._run_with_reconnect(_do_long_press)
