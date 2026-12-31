"""
Local HTTP/SSE Web Server for the Gakumas MFAAvalonia-style Frontend UI.

Uses Python standard library http.server.ThreadingHTTPServer (zero extra pip dependencies)
so the dual-mode Mock/ADB/Win32 card-playing workbench runs immediately out-of-the-box.
Keeps root assets (cards/, drinks/, gakumas_library.db, etc.) 100% read-only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from functools import partial
import hmac
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import logging
import mimetypes
import os
from pathlib import Path
import platform
import queue
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np
from PIL import Image

from demo.agent.fallback import LocalDecisionAgent
from demo.agent.local_agent import LocalHybridDecisionAgent
from demo.core.db import GakumasDB
from demo.core.prompt import PromptBuilder
from demo.core.scenarios import SCENARIO_REGISTRY, get_scenario_spec
from demo.core.tracker import GameStateTracker
from demo.core.updater import (
    DEFAULT_DATA_TAG,
    DEFAULT_MIRROR_URL,
    HotUpdateManager,
)
from demo.env_bootstrap import (
    check_environment,
    ensure_environment,
    get_configs_dir,
    get_logs_dir,
)
from demo.maa_bridge.adb_controller import AdbConfig, AdbController
from demo.maa_bridge.mock_controller import MockController
from demo.maa_bridge.mumu_ipc_controller import (
    MuMuIpcConfig,
    MuMuIpcController,
    discover_mumu_instances,
)
from demo.maa_bridge.runner import GakumasRunner, StepResult
from demo.maa_bridge.win32_controller import Win32Config, Win32Controller
from demo.schemas import (
    BoundingBox,
    DecisionResult,
    LegalAction,
    ScreenObservation,
)
from demo.sim.live_battle_planner import (
    LiveBattlePlannerConfig,
    VALID_ISMCTS_BACKENDS,
    VALID_PPO_BACKENDS,
    get_default_ppo_backend_status,
    normalize_ismcts_backend,
    normalize_ppo_backend,
)
from demo.sim.rust_bridge import is_rust_available, is_rust_ismcts_available
from demo.vision.mock_generator import MockFrameGenerator
from demo.vision.recognizer import recognize_screen
from demo.web.hif_session import HifWorkbenchSession

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WEB_DIR = Path(__file__).resolve().parent
STATIC_DIR = WEB_DIR / "static"
ALLOWED_ASSET_ROOTS = (
    (PROJECT_ROOT / "cards").resolve(),
    (PROJECT_ROOT / "drinks").resolve(),
    (PROJECT_ROOT / "p_items").resolve(),
)
_LOCALHOST_CLIENTS = frozenset({"127.0.0.1", "::1", "::ffff:127.0.0.1", "localhost"})
_DIALOG_LOCK = threading.Lock()

# Explicit MIME map so Windows registry pollution (e.g. HKCU\Software\Classes\.js
# Content Type=text/plain) never causes WebView2/browsers to block ES module scripts
# or stylesheets under strict MIME type checking.
_STATIC_CONTENT_TYPES: Dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".htm": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".cjs": "text/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".map": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".avif": "image/avif",
    ".ico": "image/x-icon",
    ".woff": "font/woff",
    ".woff2": "font/woff2",
    ".ttf": "font/ttf",
    ".otf": "font/otf",
    ".wasm": "application/wasm",
    ".txt": "text/plain; charset=utf-8",
}


def _guess_static_content_type(path: Path) -> str:
    """Resolve static/asset Content-Type without trusting polluted OS MIME registries."""
    explicit = _STATIC_CONTENT_TYPES.get(path.suffix.lower())
    if explicit:
        return explicit
    ctype, _ = mimetypes.guess_type(str(path))
    return ctype or "application/octet-stream"


def get_default_desktop_logs_dir() -> Path:
    """Return `<PROJECT_ROOT>/logs` (or AUTOGAKUMAS_LOGS_DIR / LocalAppData fallback)."""
    return get_logs_dir(app_root=PROJECT_ROOT, create=False)


def get_default_desktop_configs_dir() -> Path:
    """Return `<PROJECT_ROOT>/configs` (or AUTOGAKUMAS_CONFIGS_DIR / LocalAppData fallback)."""
    return get_configs_dir(app_root=PROJECT_ROOT, create=False)


def _has_unsafe_path_syntax(raw_path: str) -> bool:
    """Reject null bytes, UNC paths, or any explicit parent traversal segment."""
    if "\x00" in raw_path:
        return True
    stripped = raw_path.strip()
    if stripped.startswith("\\\\") or stripped.startswith("//"):
        return True
    parts = [p for p in stripped.replace("\\", "/").split("/") if p]
    return any(part == ".." for part in parts)


def _open_native_win32_json_dialog(
    *,
    save: bool,
    title: str,
    initial_dir: Optional[Path] = None,
    default_name: str = "",
) -> Tuple[bool, str]:
    """
    Show a native Windows file open/save dialog via ctypes comdlg32.dll
    (GetOpenFileNameW / GetSaveFileNameW) without spawning a tkinter mainloop.
    Returns (selected, selected_path).
    """
    if sys.platform != "win32":
        raise RuntimeError("Native Win32 file dialogs are only supported on Windows")

    import ctypes
    from ctypes import wintypes

    class OPENFILENAMEW(ctypes.Structure):
        _fields_ = [
            ("lStructSize", wintypes.DWORD),
            ("hwndOwner", wintypes.HWND),
            ("hInstance", wintypes.HINSTANCE),
            ("lpstrFilter", wintypes.LPCWSTR),
            ("lpstrCustomFilter", wintypes.LPWSTR),
            ("nMaxCustFilter", wintypes.DWORD),
            ("nFilterIndex", wintypes.DWORD),
            ("lpstrFile", wintypes.LPWSTR),
            ("nMaxFile", wintypes.DWORD),
            ("lpstrFileTitle", wintypes.LPWSTR),
            ("nMaxFileTitle", wintypes.DWORD),
            ("lpstrInitialDir", wintypes.LPCWSTR),
            ("lpstrTitle", wintypes.LPCWSTR),
            ("Flags", wintypes.DWORD),
            ("nFileOffset", wintypes.WORD),
            ("nFileExtension", wintypes.WORD),
            ("lpstrDefExt", wintypes.LPCWSTR),
            ("lCustData", wintypes.LPARAM),
            ("lpfnHook", ctypes.c_void_p),
            ("lpTemplateName", wintypes.LPCWSTR),
            ("pvReserved", ctypes.c_void_p),
            ("dwReserved", wintypes.DWORD),
            ("FlagsEx", wintypes.DWORD),
        ]

    OFN_OVERWRITEPROMPT = 0x00000002
    OFN_NOCHANGEDIR = 0x00000008
    OFN_PATHMUSTEXIST = 0x00000800
    OFN_FILEMUSTEXIST = 0x00001000
    OFN_EXPLORER = 0x00080000

    comdlg32 = ctypes.WinDLL("comdlg32", use_last_error=True)
    fn = comdlg32.GetSaveFileNameW if save else comdlg32.GetOpenFileNameW
    fn.argtypes = [ctypes.POINTER(OPENFILENAMEW)]
    fn.restype = wintypes.BOOL
    comdlg32.CommDlgExtendedError.argtypes = []
    comdlg32.CommDlgExtendedError.restype = wintypes.DWORD

    filter_buf = ctypes.create_unicode_buffer(
        "JSON 配置文件 (*.json)\0*.json\0所有文件 (*.*)\0*.*\0\0"
    )
    max_file = 32768
    clean_default = os.path.basename(default_name.strip()) if default_name else ""
    file_buf = ctypes.create_unicode_buffer(clean_default, max_file)
    init_dir_str = str(initial_dir) if initial_dir and initial_dir.exists() else str(PROJECT_ROOT)
    init_dir_buf = ctypes.create_unicode_buffer(init_dir_str)
    title_buf = ctypes.create_unicode_buffer(title)
    def_ext_buf = ctypes.create_unicode_buffer("json")

    ofn = OPENFILENAMEW()
    ofn.lStructSize = ctypes.sizeof(OPENFILENAMEW)
    ofn.hwndOwner = None
    ofn.lpstrFilter = ctypes.cast(filter_buf, wintypes.LPCWSTR)
    ofn.nFilterIndex = 1
    ofn.lpstrFile = ctypes.cast(file_buf, wintypes.LPWSTR)
    ofn.nMaxFile = max_file
    ofn.lpstrInitialDir = ctypes.cast(init_dir_buf, wintypes.LPCWSTR)
    ofn.lpstrTitle = ctypes.cast(title_buf, wintypes.LPCWSTR)
    ofn.lpstrDefExt = ctypes.cast(def_ext_buf, wintypes.LPCWSTR)
    if save:
        ofn.Flags = OFN_EXPLORER | OFN_NOCHANGEDIR | OFN_PATHMUSTEXIST | OFN_OVERWRITEPROMPT
    else:
        ofn.Flags = OFN_EXPLORER | OFN_NOCHANGEDIR | OFN_PATHMUSTEXIST | OFN_FILEMUSTEXIST

    with _DIALOG_LOCK:
        ok = bool(fn(ctypes.byref(ofn)))
        if ok:
            return True, file_buf.value
        err_code = int(comdlg32.CommDlgExtendedError())
        if err_code == 0:
            return False, ""
        raise RuntimeError(f"Win32 file dialog failed (CommDlgExtendedError=0x{err_code:04X})")


def _now_hms() -> str:
    return datetime.now().strftime("%H:%M:%S")


def _to_asset_url(raw_path: Optional[str]) -> Optional[str]:
    """Convert a card/drink local path into a safe read-only /assets/... URL."""
    if not raw_path:
        return None
    candidate = Path(raw_path)
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    try:
        resolved = candidate.resolve()
    except OSError:
        return None
    for root in ALLOWED_ASSET_ROOTS:
        if resolved.is_relative_to(root) and resolved.is_file():
            rel = resolved.relative_to(PROJECT_ROOT.resolve())
            return f"/assets/{rel.as_posix()}"
    return None


def _encode_png(frame_rgb: np.ndarray) -> Tuple[bytes, int, int]:
    """Encode an RGB uint8 numpy frame as PNG bytes and return (bytes, width, height)."""
    if frame_rgb.ndim == 2:
        img = Image.fromarray(frame_rgb, mode="L").convert("RGB")
    else:
        img = Image.fromarray(frame_rgb[:, :, :3].astype(np.uint8), mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    w, h = img.size
    return buf.getvalue(), w, h


@dataclass
class InstanceConfig:
    mode: str = "mock"  # 'mock' | 'mumu_ipc' | 'adb' | 'win32'
    plan: str = "sense"  # 'sense' | 'logic' | 'anomaly'
    scenario_id: str = "hajime_regular"  # 'hajime_regular' | 'hajime_pro' | 'hajime_master' | 'nia_master'
    p_idol_id: Optional[int] = None
    current_week: int = 1
    scenario_preset: str = "hajime_regular"  # 'hajime_regular' | 'sequence' | 'battle_turn' | 'produce_schedule' | 'card_reward' | 'shop' | 'popup'
    steps: int = 5
    delay: float = 0.5
    auto_progress: bool = True
    fallback_to_mock: bool = True
    mumu_path: str = ""
    mumu_instance_index: int = 0
    mumu_display_id: int = 0
    humanize_input: bool = True
    adb_host: str = "192.168.0.115"
    adb_port: int = 5555
    adb_root_pwd: str = "root/114514"
    win32_title: str = "学园偶像大师"
    engine_mode: str = "heuristic"  # 'heuristic' | 'hybrid'
    ppo_episodes: int = 400
    ppo_backend: str = "auto"  # 'auto' | 'rust' | 'python'
    ismcts_backend: str = "auto"  # 'auto' | 'rust' | 'python'
    ismcts_sims: int = 32
    tasks_enabled: Dict[str, bool] = field(
        default_factory=lambda: {
            "produce_schedule": True,
            "card_reward": True,
            "battle_turn": True,
            "shop": True,
            "popup": True,
        }
    )

    def to_public_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "plan": self.plan,
            "scenario_id": self.scenario_id,
            "p_idol_id": self.p_idol_id,
            "current_week": self.current_week,
            "scenario_preset": self.scenario_preset,
            "steps": self.steps,
            "delay": self.delay,
            "auto_progress": self.auto_progress,
            "fallback_to_mock": self.fallback_to_mock,
            "adb_host": self.adb_host,
            "adb_port": self.adb_port,
            "adb_root_pwd": self.adb_root_pwd,
            "mumu_path": self.mumu_path,
            "mumu_instance_index": self.mumu_instance_index,
            "mumu_display_id": self.mumu_display_id,
            "humanize_input": self.humanize_input,
            "win32_title": self.win32_title,
            "engine_mode": self.engine_mode,
            "ppo_episodes": self.ppo_episodes,
            "ppo_backend": normalize_ppo_backend(self.ppo_backend),
            "ismcts_backend": normalize_ismcts_backend(self.ismcts_backend),
            "ismcts_sims": self.ismcts_sims,
            "offline_only": True,
            "tasks_enabled": dict(self.tasks_enabled),
        }


class InstanceSession:
    """Isolated runtime state for a single MFAAvalonia-style instance tab."""

    def __init__(self, instance_id: str, name: str, config: InstanceConfig, db: GakumasDB):
        self.id = instance_id
        self.name = name
        self.config = config
        self.db = db
        self.lock = threading.RLock()

        resolved_pid = config.p_idol_id if config.p_idol_id is not None else (
            126 if (config.plan or "").lower() == "logic" else None
        )
        self.tracker = GameStateTracker(plan=config.plan, p_idol_id=resolved_pid)
        self.prompt_builder = PromptBuilder(db=db)

        self.running: bool = False
        self.stop_event = threading.Event()
        self.worker_thread: Optional[threading.Thread] = None

        self.step_count: int = 0
        self.frame_seq: int = 0
        self.frame_png_bytes: bytes = b""
        self.frame_width: int = 1080
        self.frame_height: int = 1920
        self.frame_source: str = "mock"
        self.last_raw_frame: Optional[np.ndarray] = None
        self._last_gt_obs: Optional[ScreenObservation] = None

        self.observation: Optional[ScreenObservation] = None
        self.prompt_text: str = ""
        self.legal_actions: List[LegalAction] = []
        self.decision: Optional[DecisionResult] = None
        self.click_coords: Optional[Tuple[int, int]] = None
        self.last_error: str = ""

        self.logs: List[Dict[str, Any]] = []
        self.snapshots: List[Dict[str, Any]] = []
        self._controller: Optional[Any] = None
        self._agent: Optional[Any] = None
        self._agent_sig: Optional[Tuple[Any, ...]] = None
        self._runner: Optional[GakumasRunner] = None
        self._custom_battle_overrides: Optional[Dict[str, Any]] = None

    def add_log(self, level: str, message: str, meta: Optional[Dict[str, Any]] = None) -> None:
        entry = {
            "id": f"{int(time.time() * 1000)}-{len(self.logs)}",
            "time": _now_hms(),
            "level": level,
            "message": message,
            "meta": meta or {},
        }
        self.logs.append(entry)
        if len(self.logs) > 200:
            self.logs = self.logs[-200:]

    def _build_local_agent(self) -> Tuple[Any, Tuple[Any, ...]]:
        if self.config.engine_mode == "hybrid":
            pb = normalize_ppo_backend(self.config.ppo_backend)
            ib = normalize_ismcts_backend(self.config.ismcts_backend)
            agent = LocalHybridDecisionAgent(
                db=self.db,
                planner_cfg=LiveBattlePlannerConfig(
                    ppo_episodes=int(self.config.ppo_episodes),
                    ppo_backend=pb,
                    ismcts_backend=ib,
                    ismcts_simulations=int(self.config.ismcts_sims),
                ),
            )
            sig = ("hybrid", int(self.config.ppo_episodes), int(self.config.ismcts_sims), ib, pb)
            return agent, sig
        return LocalDecisionAgent(), ("heuristic",)

    def get_ppo_engine_status(self) -> Dict[str, Any]:
        pb = normalize_ppo_backend(self.config.ppo_backend)
        ib = normalize_ismcts_backend(self.config.ismcts_backend)
        bp = getattr(self._agent, "battle_planner", None) if self._agent is not None else None
        if bp is not None and hasattr(bp, "get_ppo_backend_status"):
            try:
                st = bp.get_ppo_backend_status()
                st["configured_backend"] = pb
                st["ismcts_configured_backend"] = ib
                return st
            except Exception:
                pass
        return get_default_ppo_backend_status(pb, ismcts_configured_backend=ib)

    def _checkpoint_file(self) -> Optional[Path]:
        # Web UI runs keep state in-memory so demo/state/ is never created on disk.
        return None

    def reset_controller(self, clear_checkpoint: bool = False) -> None:
        if self._controller is not None:
            try:
                self._controller.disconnect()
            except Exception:
                pass
            self._controller = None
        self._runner = None
        if self._agent is not None and hasattr(self._agent, "reset_session"):
            self._agent.reset_session()
            self._agent = None
        self._agent_sig = None
        if clear_checkpoint:
            ckpt = self._checkpoint_file()
            if ckpt is not None and ckpt.exists():
                try:
                    ckpt.unlink()
                except Exception:
                    pass
        if self.config.mode != "mock":
            self.frame_source = "disconnected"

    def _build_controller(self) -> Any:
        if self.config.mode == "mumu_ipc":
            return MuMuIpcController(
                config=MuMuIpcConfig(
                    mumu_path=self.config.mumu_path or None,
                    instance_index=int(self.config.mumu_instance_index),
                    display_id=int(self.config.mumu_display_id),
                    humanize=bool(self.config.humanize_input),
                    fallback_to_mock=bool(self.config.fallback_to_mock),
                )
            )
        if self.config.mode == "adb":
            return AdbController(
                config=AdbConfig(
                    host=self.config.adb_host,
                    port=int(self.config.adb_port),
                    root_pwd=self.config.adb_root_pwd,
                    connect_timeout=2.5,
                    command_timeout=3.5,
                    retry_count=1,
                    fallback_to_mock=bool(self.config.fallback_to_mock),
                )
            )
        if self.config.mode == "win32":
            return Win32Controller(
                config=Win32Config(
                    window_title=self.config.win32_title,
                    headless_fallback=bool(self.config.fallback_to_mock),
                )
            )
        ctrl = MockController(
            plan=self.config.plan,
            auto_progress=bool(self.config.auto_progress),
            db=self.db,
        )
        ctrl.connect()
        self._apply_preset_to_mock_controller(ctrl)
        return ctrl

    def _default_battle_kwargs(self) -> Dict[str, Any]:
        default_buffs = {
            "sense": {"good_condition": 4, "concentration": 2},
            "logic": {"good_impression": 5, "motivation": 3},
            "anomaly": {"strong_spirit": 2, "full_effort": 4},
        }.get(self.config.plan, {"good_condition": 3})
        return {
            "stamina": 24,
            "max_stamina": 30,
            "genki": 6,
            "turn": 3,
            "turns_remaining": 7,
            "score": 1450,
            "target_score": 5000,
            "buffs": default_buffs,
        }

    def _apply_preset_to_mock_controller(self, ctrl: MockController) -> None:
        preset = self.config.scenario_preset
        if preset == "hajime_regular":
            ctrl.set_week(week=self.config.current_week, scenario_id=self.config.scenario_id)
            return
        if preset == "sequence":
            # Full produce loop: schedule -> card reward -> shop -> popup -> battle (then natural turn progression)
            ctrl.set_scenario("produce_schedule")
            ctrl.queue_scenarios(
                [
                    "card_reward",
                    "shop",
                    "popup",
                    {"scene_type": "battle_turn", **self._default_battle_kwargs()},
                ]
            )
            return
        if preset == "battle_turn":
            kwargs: Dict[str, Any] = self._default_battle_kwargs()
            if self._custom_battle_overrides:
                kwargs.update(self._custom_battle_overrides)
            ctrl.set_scenario("battle_turn", **kwargs)
        elif preset in ("produce_schedule", "card_reward", "shop", "popup"):
            ctrl.set_scenario(preset)

    def _wrap_controller_screencap(self, ctrl: Any) -> Any:
        if getattr(ctrl, "_web_wrapped", False):
            return ctrl
        orig_screencap = ctrl.screencap

        def _tracked_screencap() -> np.ndarray:
            arr = orig_screencap()
            gt = getattr(ctrl, "current_obs", None)
            self._last_gt_obs = gt.model_copy(deep=True) if gt is not None else None
            self.last_raw_frame = arr
            png_bytes, w, h = _encode_png(arr)
            self.frame_png_bytes = png_bytes
            self.frame_width = w
            self.frame_height = h
            self.frame_seq += 1
            if getattr(ctrl, "_mock_delegate", None) is not None:
                self.frame_source = f"{self.config.mode}_fallback"
            else:
                self.frame_source = self.config.mode
            return arr

        ctrl.screencap = _tracked_screencap  # type: ignore[method-assign]
        ctrl._web_wrapped = True
        return ctrl

    def ensure_runner(self) -> GakumasRunner:
        if self._controller is None:
            self._controller = self._wrap_controller_screencap(self._build_controller())
            if not self._controller.is_connected:
                if not self._controller.connect():
                    self.frame_source = "disconnected"
                    detail = getattr(self._controller, "last_error", "")
                    if detail:
                        raise RuntimeError(detail)
                    raise RuntimeError(
                        f"无法连接 {self.config.mode.upper()} 控制器 "
                        f"({self.config.adb_host}:{self.config.adb_port})"
                    )
        want_sig = (
            (
                "hybrid",
                int(self.config.ppo_episodes),
                int(self.config.ismcts_sims),
                normalize_ismcts_backend(self.config.ismcts_backend),
                normalize_ppo_backend(self.config.ppo_backend),
            )
            if self.config.engine_mode == "hybrid"
            else ("heuristic",)
        )
        if self._agent is None or self._agent_sig != want_sig:
            if self._agent is not None and hasattr(self._agent, "close"):
                try:
                    self._agent.close()
                except Exception:
                    pass
            self._agent, self._agent_sig = self._build_local_agent()
            self._runner = None

        if (
            self._runner is not None
            and self._runner.controller is self._controller
            and self._runner.agent is self._agent
            and self._runner.plan == self.config.plan
            and self._runner.scenario_id == self.config.scenario_id
        ):
            return self._runner

        def on_obs(obs: ScreenObservation) -> None:
            gt = self._last_gt_obs
            if gt is not None and gt.scene_type == obs.scene_type:
                if gt.options:
                    obs.options = [dict(o) for o in gt.options]
                if gt.buffs and not obs.buffs:
                    obs.buffs = dict(gt.buffs)
            self.observation = obs

        def on_prompt(prompt: str, actions: List[LegalAction]) -> None:
            self.prompt_text = prompt
            self.legal_actions = list(actions)

        def on_decision(dec: DecisionResult, chosen: Optional[LegalAction]) -> None:
            self.decision = dec

        def on_action(chosen: Optional[LegalAction], coords: Tuple[int, int]) -> None:
            self.click_coords = coords

        ckpt_file = self._checkpoint_file()
        self._runner = GakumasRunner(
            mode=self.config.mode,
            controller=self._controller,
            agent=self._agent,
            db=self.db,
            tracker=self.tracker,
            prompt_builder=self.prompt_builder,
            plan=self.config.plan,
            scenario_id=self.config.scenario_id,
            p_idol_id=self.tracker.p_idol_id,
            session_mode=False,
            checkpoint_path=ckpt_file,
            auto_resume=True,
            on_observation=on_obs,
            on_prompt_built=on_prompt,
            on_decision=on_decision,
            on_action_executed=on_action,
        )
        if ckpt_file is not None and ckpt_file.exists():
            if self._runner.load_checkpoint():
                self.step_count = max(self.step_count, self._runner.current_step)
        return self._runner

    def capture_preview(self) -> Dict[str, Any]:
        """Capture current screen and update observation + summary without executing a click."""
        with self.lock:
            try:
                runner = self.ensure_runner()
                frame = runner.controller.screencap()
                gt_obs = getattr(runner.controller, "current_obs", None)
                if gt_obs is not None:
                    obs = gt_obs.model_copy(update={"plan": self.config.plan})
                else:
                    obs = recognize_screen(frame, plan=self.config.plan, db=self.db)

                prompt, actions = self.prompt_builder.build_prompt(obs, tracker=self.tracker)
                self.observation = obs
                self.prompt_text = prompt
                self.legal_actions = actions
                self.decision = None
                self.click_coords = None
                self.last_error = ""
                self.add_log(
                    "info",
                    f"已捕获预览帧 ({self.frame_width}x{self.frame_height}, source={self.frame_source}) | 场景: {obs.scene_type} | 合法动作: {len(actions)}",
                )
                return {"ok": True, "scene_type": obs.scene_type, "frame_seq": self.frame_seq, "frame_source": self.frame_source}
            except Exception as exc:
                self.frame_source = "disconnected"
                self.last_error = str(exc)
                self.add_log("error", f"抓取预览失败: {exc}")
                raise

    def execute_step(self) -> StepResult:
        """Execute one full recognize -> prompt -> decide -> click cycle."""
        with self.lock:
            runner = self.ensure_runner()
            result = runner.run_once()
            self.step_count += 1
            if getattr(runner.controller, "week_mode", False):
                self.config.current_week = int(getattr(runner.controller, "current_week", self.config.current_week))
            if result.observation is not None:
                self.observation = result.observation
            self.legal_actions = list(result.legal_actions)
            self.decision = result.decision
            self.click_coords = result.click_coords
            self.last_error = result.error or ""

            if not result.success:
                self.add_log("error", f"Step #{self.step_count} 执行失败: {result.error or 'unknown error'}")
                return result

            dec = result.decision
            if dec is None:
                self.add_log("info", f"Step #{self.step_count} 完成 (无决策返回)")
                return result

            chosen_desc = ""
            for act in result.legal_actions:
                if act.choice_id == dec.choice_id:
                    chosen_desc = act.description
                    break

            src_tag = dec.source.upper()
            scene_name = result.observation.scene_type if result.observation else result.scene_type
            self.add_log(
                dec.source,
                f"Step #{self.step_count} [{scene_name}] -> [{dec.choice_id}] {chosen_desc} "
                f"({dec.latency_ms:.0f}ms) | {dec.reason}",
                meta={
                    "source": src_tag,
                    "choice_id": dec.choice_id,
                    "latency_ms": round(dec.latency_ms, 1),
                    "click": list(result.click_coords) if result.click_coords else None,
                },
            )

            obs = result.observation
            self.snapshots.append(
                {
                    "step": self.step_count,
                    "time": _now_hms(),
                    "scene_type": scene_name,
                    "turn": obs.turn if obs else 0,
                    "stamina": obs.stamina if obs else 0,
                    "max_stamina": obs.max_stamina if obs else 0,
                    "genki": obs.genki if obs else 0,
                    "score": obs.score if obs else 0,
                    "choice_id": dec.choice_id,
                    "source": dec.source,
                    "reason": dec.reason,
                    "latency_ms": round(dec.latency_ms, 1),
                }
            )
            if len(self.snapshots) > 24:
                self.snapshots = self.snapshots[-24:]
            return result

    def _enrich_cards_and_drinks(self, obs: Optional[ScreenObservation]) -> Optional[Dict[str, Any]]:
        if obs is None:
            return None
        obs_dict = obs.model_dump()
        for card in obs_dict.get("cards", []):
            row = self.db.get_card_by_id(card["card_id"])
            card["icon_url"] = _to_asset_url(row.get("icon_path")) if row else None
            card["details_url"] = _to_asset_url(row.get("details_path")) if row else None
            card["limit_count"] = row.get("limit_count", 0) if row else 0
            card["description"] = row.get("description", card.get("dsl_summary", "")) if row else ""
        for drink in obs_dict.get("drinks", []):
            row = self.db.get_drink_by_id(drink["drink_id"])
            drink["icon_url"] = _to_asset_url(row.get("icon_path")) if row else None
            drink["details_url"] = _to_asset_url(row.get("details_path")) if row else None
            drink["description"] = row.get("description", drink.get("dsl_summary", "")) if row else ""
        for opt in obs_dict.get("options", []):
            if "card_id" in opt and opt["card_id"]:
                row = self.db.get_card_by_id(int(opt["card_id"]))
                opt["icon_url"] = _to_asset_url(row.get("icon_path")) if row else None
                opt["details_url"] = _to_asset_url(row.get("details_path")) if row else None
            elif "drink_id" in opt and opt["drink_id"]:
                row = self.db.get_drink_by_id(int(opt["drink_id"]))
                opt["icon_url"] = _to_asset_url(row.get("icon_path")) if row else None
                opt["details_url"] = _to_asset_url(row.get("details_path")) if row else None
        return obs_dict

    def _enrich_actions(self, actions: List[LegalAction]) -> List[Dict[str, Any]]:
        enriched: List[Dict[str, Any]] = []
        for act in actions:
            item = act.model_dump()
            payload = item.get("payload") or {}
            icon_url = None
            details_url = None
            card_id = payload.get("card_id")
            drink_id = payload.get("drink_id")
            if card_id:
                row = self.db.get_card_by_id(int(card_id))
                if row:
                    icon_url = _to_asset_url(row.get("icon_path"))
                    details_url = _to_asset_url(row.get("details_path"))
            elif drink_id:
                row = self.db.get_drink_by_id(int(drink_id))
                if row:
                    icon_url = _to_asset_url(row.get("icon_path"))
                    details_url = _to_asset_url(row.get("details_path"))
            item["icon_url"] = icon_url
            item["details_url"] = details_url
            enriched.append(item)
        return enriched

    def to_summary_dict(self) -> Dict[str, Any]:
        with self.lock:
            spec = get_scenario_spec(self.config.scenario_id)
            roadmap = [
                {
                    "week": wn.week,
                    "phase_key": wn.phase_key,
                    "title": wn.title,
                    "scene_type": wn.scene_type,
                    "activities": list(wn.activities),
                    "recommended_action": wn.recommended_action,
                    "operation_guide": wn.operation_guide,
                    "target_score": wn.target_score,
                }
                for wn in spec.weeks.values()
            ]
            return {
                "id": self.id,
                "name": self.name,
                "running": self.running,
                "step_count": self.step_count,
                "frame_seq": self.frame_seq,
                "frame_source": self.frame_source,
                "frame_meta": {"width": self.frame_width, "height": self.frame_height},
                "config": self.config.to_public_dict(),
                "ppo_engine": self.get_ppo_engine_status(),
                "scenario_roadmap": {
                    "scenario_id": spec.scenario_id,
                    "name": spec.name,
                    "short_name": spec.short_name,
                    "total_weeks": spec.total_weeks,
                    "stat_cap": spec.stat_cap,
                    "description": spec.description,
                    "weeks": roadmap,
                },
                "observation": self._enrich_cards_and_drinks(self.observation),
                "prompt_text": self.prompt_text,
                "legal_actions": self._enrich_actions(self.legal_actions),
                "decision": self.decision.model_dump() if self.decision else None,
                "click_coords": list(self.click_coords) if self.click_coords else None,
                "tracker": {
                    "played_limit_cards": sorted(self.tracker.used_limit_cards),
                    "turn_history_count": len(self.tracker.cards_played_history),
                    "engine_mode": self.config.engine_mode,
                },
                "last_error": self.last_error,
                "logs": list(self.logs[-80:]),
                "snapshots": list(self.snapshots[-12:]),
            }


class WebSessionManager:
    """Manages multiple MFAAvalonia-style instances, SSE notifications, and DB library queries."""

    def __init__(
        self,
        db_path: Optional[str] = None,
        auto_preview: bool = True,
        desktop_token: str = "",
        desktop_mode: bool = False,
        logs_dir: Optional[str | Path] = None,
        configs_dir: Optional[str | Path] = None,
        persist_runtime_settings: bool = False,
        app_root: Optional[str | Path] = None,
    ):
        self.app_root: Path = Path(app_root).resolve() if app_root else PROJECT_ROOT.resolve()
        self.db = GakumasDB(db_path=db_path or str(self.app_root / "gakumas_library.db"))
        self.lock = threading.RLock()
        self._subscribers: List[queue.Queue] = []
        self.desktop_token: str = (desktop_token or "").strip()
        self.desktop_mode: bool = bool(desktop_mode)
        self.logs_dir: Path = get_logs_dir(logs_dir, app_root=self.app_root, create=False)
        self.configs_dir: Path = get_configs_dir(configs_dir, app_root=self.app_root, create=False)
        self.persist_runtime_settings: bool = bool(persist_runtime_settings)
        self._mumu_health_cache: Optional[Tuple[float, Dict[str, Any]]] = None

        self.instances: Dict[str, InstanceSession] = {
            "default": InstanceSession(
                "default",
                "Default · Sense 感性流",
                InstanceConfig(mode="mock", plan="sense", scenario_id="hajime_regular", current_week=1, scenario_preset="hajime_regular"),
                self.db,
            ),
            "logic": InstanceSession(
                "logic",
                "Logic · 理性好印象",
                InstanceConfig(mode="mock", plan="logic", scenario_id="hajime_regular", current_week=6, scenario_preset="hajime_regular"),
                self.db,
            ),
            "anomaly": InstanceSession(
                "anomaly",
                "Anomaly · 异常爆发",
                InstanceConfig(mode="mock", plan="anomaly", scenario_id="hajime_regular", current_week=13, scenario_preset="hajime_regular"),
                self.db,
            ),
        }
        self.active_id: str = "default"
        self._next_custom_idx: int = 1
        self.hif = HifWorkbenchSession(
            self.db,
            broadcast_fn=self.broadcast,
            logs_dir=self.logs_dir,
            configs_dir=self.configs_dir,
            persist_settings=self.persist_runtime_settings,
        )
        self.updater = HotUpdateManager(
            app_root=self.app_root,
            mirror_url=DEFAULT_MIRROR_URL,
            data_tag=DEFAULT_DATA_TAG,
            is_busy_fn=self.is_automation_running,
            before_db_swap_fn=self._before_db_swap,
            after_db_swap_fn=self._after_db_swap,
            on_status_change=self._on_update_status_change,
        )
        if self.persist_runtime_settings:
            self._load_app_settings()

        if auto_preview:
            for inst in self.instances.values():
                try:
                    inst.capture_preview()
                except Exception as exc:
                    logger.warning("Initial preview capture failed for %s: %s", inst.id, exc)

    def _app_settings_path(self) -> Path:
        return self.configs_dir / "app_settings.json"

    def _save_app_settings(self) -> None:
        if not self.persist_runtime_settings:
            return
        try:
            self.configs_dir.mkdir(parents=True, exist_ok=True)
            active = self.get_active()
            with active.lock:
                cfg = active.config
                data = {
                    "mumu_path": cfg.mumu_path,
                    "mumu_instance_index": cfg.mumu_instance_index,
                    "mumu_display_id": cfg.mumu_display_id,
                    "adb_host": cfg.adb_host,
                    "adb_port": cfg.adb_port,
                    "adb_root_pwd": cfg.adb_root_pwd,
                    "win32_title": cfg.win32_title,
                    "engine_mode": cfg.engine_mode,
                    "ppo_episodes": cfg.ppo_episodes,
                    "ppo_backend": normalize_ppo_backend(cfg.ppo_backend),
                    "ismcts_backend": normalize_ismcts_backend(cfg.ismcts_backend),
                    "ismcts_sims": cfg.ismcts_sims,
                    "update_mirror_url": self.updater.mirror_url,
                    "update_data_tag": self.updater.data_tag,
                    "update_github_fallback": self.updater.enable_github_fallback,
                }
            target = self._app_settings_path()
            tmp = target.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(target)
        except Exception as exc:
            logger.debug("App settings autosave skipped: %s", exc)

    def _load_app_settings(self) -> None:
        target = self._app_settings_path()
        if not target.is_file():
            return
        try:
            data = json.loads(target.read_text(encoding="utf-8-sig"))
            if not isinstance(data, dict):
                return
            for inst in self.instances.values():
                with inst.lock:
                    cfg = inst.config
                    if isinstance(data.get("mumu_path"), str):
                        cfg.mumu_path = data["mumu_path"].strip()
                    if data.get("mumu_instance_index") is not None:
                        cfg.mumu_instance_index = max(0, min(64, int(data["mumu_instance_index"])))
                    if data.get("mumu_display_id") is not None:
                        cfg.mumu_display_id = max(0, min(16, int(data["mumu_display_id"])))
                    if isinstance(data.get("adb_host"), str) and data["adb_host"].strip():
                        cfg.adb_host = data["adb_host"].strip()
                    if data.get("adb_port") is not None:
                        cfg.adb_port = max(1, min(65535, int(data["adb_port"])))
                    if isinstance(data.get("adb_root_pwd"), str):
                        cfg.adb_root_pwd = data["adb_root_pwd"].strip()
                    if isinstance(data.get("win32_title"), str):
                        cfg.win32_title = data["win32_title"]
                    if data.get("engine_mode") in ("heuristic", "hybrid"):
                        cfg.engine_mode = str(data["engine_mode"])
                    if data.get("ppo_episodes") is not None:
                        cfg.ppo_episodes = max(16, min(10000, int(data["ppo_episodes"])))
                    if data.get("ppo_backend") in VALID_PPO_BACKENDS:
                        cfg.ppo_backend = normalize_ppo_backend(data["ppo_backend"])
                    if data.get("ismcts_backend") in VALID_ISMCTS_BACKENDS:
                        cfg.ismcts_backend = normalize_ismcts_backend(data["ismcts_backend"])
                    if data.get("ismcts_sims") is not None:
                        cfg.ismcts_sims = max(4, min(512, int(data["ismcts_sims"])))
            if isinstance(data.get("update_mirror_url"), str) and data["update_mirror_url"].strip():
                try:
                    self.updater.configure(
                        mirror_url=data["update_mirror_url"],
                        data_tag=data.get("update_data_tag") if isinstance(data.get("update_data_tag"), str) else None,
                        enable_github_fallback=data.get("update_github_fallback") if data.get("update_github_fallback") is not None else None,
                    )
                except Exception as exc:
                    logger.warning("Ignoring invalid saved update_mirror_url: %s", exc)
        except Exception as exc:
            logger.warning("Failed to restore app_settings.json: %s", exc)

    def get_active(self) -> InstanceSession:
        with self.lock:
            return self.instances[self.active_id]

    def get_instance(self, instance_id: Optional[str] = None) -> InstanceSession:
        with self.lock:
            target = instance_id or self.active_id
            if target not in self.instances:
                raise KeyError(f"Unknown instance: {target}")
            return self.instances[target]

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=32)
        with self.lock:
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self.lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def broadcast(self, event_name: str, payload: Optional[Dict[str, Any]] = None) -> None:
        data = payload if payload is not None else {"active_id": self.active_id, "ts": time.time()}
        with self.lock:
            dead: List[queue.Queue] = []
            for q in self._subscribers:
                try:
                    q.put_nowait((event_name, data))
                except queue.Full:
                    dead.append(q)
            for d in dead:
                if d in self._subscribers:
                    self._subscribers.remove(d)

    def get_full_state(self) -> Dict[str, Any]:
        with self.lock:
            active = self.instances[self.active_id]
            tabs = [
                {
                    "id": inst.id,
                    "name": inst.name,
                    "plan": inst.config.plan,
                    "mode": inst.config.mode,
                    "running": inst.running,
                    "step_count": inst.step_count,
                    "scene_type": inst.observation.scene_type if inst.observation else "idle",
                }
                for inst in self.instances.values()
            ]
            monitors = []
            for inst in self.instances.values():
                obs = inst.observation
                dec = inst.decision
                monitors.append(
                    {
                        "id": inst.id,
                        "name": inst.name,
                        "plan": inst.config.plan,
                        "mode": inst.config.mode,
                        "running": inst.running,
                        "step_count": inst.step_count,
                        "frame_seq": inst.frame_seq,
                        "frame_meta": {"width": inst.frame_width, "height": inst.frame_height},
                        "scene_type": obs.scene_type if obs else "idle",
                        "turn": obs.turn if obs else 0,
                        "stamina": obs.stamina if obs else 0,
                        "max_stamina": obs.max_stamina if obs else 0,
                        "score": obs.score if obs else 0,
                        "last_choice": dec.choice_id if dec else None,
                        "last_source": dec.source if dec else None,
                        "last_reason": dec.reason if dec else "等待执行...",
                        "latency_ms": round(dec.latency_ms, 1) if dec else 0.0,
                    }
                )
        active_summary = active.to_summary_dict()
        return {
            "active_id": self.active_id,
            "instances": tabs,
            "monitors": monitors,
            "active": active_summary,
            "ppo_engine": active_summary["ppo_engine"],
        }

    def select_instance(self, instance_id: str) -> Dict[str, Any]:
        with self.lock:
            if instance_id not in self.instances:
                raise KeyError(f"Unknown instance: {instance_id}")
            self.active_id = instance_id
        self.broadcast("state")
        return {"ok": True, "active_id": self.active_id}

    def create_instance(self, name: Optional[str] = None, plan: str = "sense") -> Dict[str, Any]:
        with self.lock:
            idx = self._next_custom_idx
            self._next_custom_idx += 1
            inst_id = f"custom-{idx}"
            label = (name or f"配置 #{idx} ({plan})").strip()
            inst = InstanceSession(
                inst_id,
                label,
                InstanceConfig(mode="mock", plan=plan if plan in ("sense", "logic", "anomaly") else "sense"),
                self.db,
            )
            inst.capture_preview()
            self.instances[inst_id] = inst
            self.active_id = inst_id
        self.broadcast("state")
        return {"ok": True, "id": inst_id}

    def update_config(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        inst = self.get_instance(payload.get("instance_id"))
        valid_enums = {
            "mode": ("mock", "mumu_ipc", "adb", "win32"),
            "plan": ("sense", "logic", "anomaly"),
            "scenario_id": ("hajime_regular", "hajime_pro", "hajime_master", "nia_master", "hif_honsen"),
            "scenario_preset": ("hajime_regular", "sequence", "battle_turn", "produce_schedule", "card_reward", "shop", "popup"),
            "engine_mode": ("heuristic", "hybrid"),
            "ppo_backend": VALID_PPO_BACKENDS,
            "ismcts_backend": VALID_ISMCTS_BACKENDS,
        }
        for ek, allowed in valid_enums.items():
            if ek in payload and payload[ek] is not None:
                val = (
                    str(payload[ek]).strip().lower()
                    if ek in ("ppo_backend", "ismcts_backend")
                    else str(payload[ek]).strip()
                )
                if val not in allowed:
                    raise ValueError(f"Invalid {ek}: {val!r} (expected one of {allowed})")

        port_val: Optional[int] = None
        if "adb_port" in payload and payload["adb_port"] is not None:
            port_val = max(1, min(65535, int(payload["adb_port"])))
        steps_val: Optional[int] = None
        if "steps" in payload and payload["steps"] is not None:
            steps_val = max(1, min(50, int(payload["steps"])))
        delay_val: Optional[float] = None
        if "delay" in payload and payload["delay"] is not None:
            delay_val = max(0.0, min(10.0, float(payload["delay"])))
        week_val: Optional[int] = None
        if "current_week" in payload and payload["current_week"] is not None:
            week_val = max(1, min(25, int(payload["current_week"])))
        ppo_val: Optional[int] = None
        if "ppo_episodes" in payload and payload["ppo_episodes"] is not None:
            ppo_val = max(16, min(10000, int(payload["ppo_episodes"])))
        ismcts_val: Optional[int] = None
        if "ismcts_sims" in payload and payload["ismcts_sims"] is not None:
            ismcts_val = max(4, min(512, int(payload["ismcts_sims"])))

        mumu_idx_val: Optional[int] = None
        if "mumu_instance_index" in payload and payload["mumu_instance_index"] is not None:
            mumu_idx_val = max(0, min(64, int(payload["mumu_instance_index"])))
        mumu_disp_val: Optional[int] = None
        if "mumu_display_id" in payload and payload["mumu_display_id"] is not None:
            mumu_disp_val = max(0, min(16, int(payload["mumu_display_id"])))

        rebuild_needed = False
        with inst.lock:
            cfg = inst.config
            for key in ("mode", "plan", "scenario_id", "scenario_preset", "adb_host", "adb_root_pwd", "mumu_path", "win32_title", "engine_mode", "ppo_backend", "ismcts_backend"):
                if key in payload and payload[key] is not None:
                    if key == "win32_title":
                        val = str(payload[key])
                    elif key in ("ppo_backend", "ismcts_backend"):
                        val = str(payload[key]).strip().lower()
                    else:
                        val = str(payload[key]).strip()
                    if getattr(cfg, key) != val:
                        setattr(cfg, key, val)
                        if key in ("mode", "plan", "scenario_id", "scenario_preset", "adb_host", "adb_root_pwd", "mumu_path", "win32_title"):
                            rebuild_needed = True
                        elif key in ("engine_mode", "ppo_backend", "ismcts_backend"):
                            if inst._agent is not None and hasattr(inst._agent, "close"):
                                try:
                                    inst._agent.close()
                                except Exception:
                                    pass
                            inst._agent = None
                            inst._agent_sig = None
                            inst._runner = None
            if mumu_idx_val is not None and cfg.mumu_instance_index != mumu_idx_val:
                cfg.mumu_instance_index = mumu_idx_val
                rebuild_needed = True
            if mumu_disp_val is not None and cfg.mumu_display_id != mumu_disp_val:
                cfg.mumu_display_id = mumu_disp_val
                rebuild_needed = True
            if "humanize_input" in payload and payload["humanize_input"] is not None:
                new_hum = bool(payload["humanize_input"])
                if cfg.humanize_input != new_hum:
                    cfg.humanize_input = new_hum
                    rebuild_needed = True
            if week_val is not None:
                spec = get_scenario_spec(cfg.scenario_id)
                clamped_w = max(1, min(spec.total_weeks, week_val))
                if cfg.current_week != clamped_w:
                    cfg.current_week = clamped_w
                    rebuild_needed = True
            if ppo_val is not None:
                cfg.ppo_episodes = ppo_val
            if ismcts_val is not None:
                cfg.ismcts_sims = ismcts_val
            if port_val is not None and cfg.adb_port != port_val:
                cfg.adb_port = port_val
                rebuild_needed = True
            if steps_val is not None:
                cfg.steps = steps_val
            if delay_val is not None:
                cfg.delay = delay_val
            if "auto_progress" in payload and payload["auto_progress"] is not None:
                new_ap = bool(payload["auto_progress"])
                if cfg.auto_progress != new_ap:
                    cfg.auto_progress = new_ap
                    rebuild_needed = True
            if "fallback_to_mock" in payload and payload["fallback_to_mock"] is not None:
                new_fb = bool(payload["fallback_to_mock"])
                if cfg.fallback_to_mock != new_fb:
                    cfg.fallback_to_mock = new_fb
                    rebuild_needed = True
            if isinstance(payload.get("tasks_enabled"), dict):
                for tk, tv in payload["tasks_enabled"].items():
                    if tk in cfg.tasks_enabled:
                        cfg.tasks_enabled[tk] = bool(tv)

            if "p_idol_id" in payload:
                raw_pid = payload.get("p_idol_id")
                new_pid = int(raw_pid) if raw_pid not in (None, "", 0) else None
                if cfg.p_idol_id != new_pid:
                    cfg.p_idol_id = new_pid
                    rebuild_needed = True

            if rebuild_needed:
                resolved_pid = cfg.p_idol_id if cfg.p_idol_id is not None else (
                    126 if (cfg.plan or "").lower() == "logic" else None
                )
                if inst.tracker.plan != cfg.plan or inst.tracker.p_idol_id != resolved_pid:
                    inst.tracker = GameStateTracker(plan=cfg.plan, p_idol_id=resolved_pid)
                inst.reset_controller()
                inst.add_log("info", f"配置已更新 -> mode={cfg.mode}, plan={cfg.plan}, preset={cfg.scenario_preset}")
                if cfg.mode == "mock":
                    inst.capture_preview()

        with inst.lock:
            out_cfg = inst.config.to_public_dict()
            out_engine = inst.get_ppo_engine_status()
        self._save_app_settings()
        self.broadcast("state")
        return {"ok": True, "config": out_cfg, "ppo_engine": out_engine}

    def inject_scenario(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        inst = self.get_instance(payload.get("instance_id"))
        preset = str(payload.get("scenario_preset") or "hajime_regular")
        if preset not in ("hajime_regular", "sequence", "battle_turn", "produce_schedule", "card_reward", "shop", "popup"):
            raise ValueError(f"Unsupported scenario_preset: {preset}")

        with inst.lock:
            if payload.get("plan") in ("sense", "logic", "anomaly"):
                inst.config.plan = payload["plan"]
                inst.tracker = GameStateTracker(plan=inst.config.plan)
            if payload.get("scenario_id") in SCENARIO_REGISTRY:
                inst.config.scenario_id = str(payload["scenario_id"])
            if payload.get("week") is not None:
                spec = get_scenario_spec(inst.config.scenario_id)
                inst.config.current_week = max(1, min(spec.total_weeks, int(payload["week"])))
            inst.config.mode = "mock"
            inst.config.scenario_preset = preset
            overrides = payload.get("battle_overrides")
            if isinstance(overrides, dict):
                cleaned: Dict[str, Any] = {}
                for num_key in ("stamina", "max_stamina", "genki", "turn", "turns_remaining", "score", "target_score"):
                    if num_key in overrides and overrides[num_key] is not None:
                        cleaned[num_key] = int(overrides[num_key])
                if isinstance(overrides.get("buffs"), dict):
                    cleaned["buffs"] = {str(k): int(v) for k, v in overrides["buffs"].items()}
                inst._custom_battle_overrides = cleaned
            else:
                inst._custom_battle_overrides = None
            inst.reset_controller()
            res = inst.capture_preview()
        self.broadcast("state")
        return res

    def run_step(self, instance_id: Optional[str] = None) -> Dict[str, Any]:
        inst = self.get_instance(instance_id)
        with inst.lock:
            if inst.running:
                return {"ok": False, "error": "自动任务队列正在运行中，请先停止再单步执行"}
        try:
            result = inst.execute_step()
            self.broadcast("state")
            dec = result.decision
            return {
                "ok": bool(result.success),
                "step": inst.step_count,
                "choice_id": dec.choice_id if dec else None,
                "source": dec.source if dec else None,
                "reason": dec.reason if dec else (result.error or ""),
                "error": result.error,
            }
        except Exception as exc:
            with inst.lock:
                inst.last_error = str(exc)
                inst.add_log("error", f"执行单步失败: {exc}")
            self.broadcast("state")
            return {"ok": False, "error": str(exc)}

    def start_loop(self, instance_id: Optional[str] = None) -> Dict[str, Any]:
        inst = self.get_instance(instance_id)
        prev_thread = inst.worker_thread
        if prev_thread is not None and prev_thread.is_alive() and not inst.running:
            prev_thread.join(timeout=2.0)
        with inst.lock:
            if inst.running:
                return {"ok": True, "already_running": True}
            inst.running = True
            inst.stop_event.clear()
            inst.last_error = ""
            max_steps = inst.config.steps
            delay = inst.config.delay
            inst.add_log("info", f"开始自动任务队列 (plan={inst.config.plan}, mode={inst.config.mode}, steps={max_steps})")

        def _worker() -> None:
            try:
                for i in range(max_steps):
                    if inst.stop_event.is_set():
                        inst.add_log("info", "任务队列已手动停止")
                        break
                    try:
                        inst.execute_step()
                    except Exception as exc:
                        with inst.lock:
                            inst.last_error = str(exc)
                            inst.add_log("error", f"任务循环异常中止: {exc}")
                        break
                    self.broadcast("state")
                    if i < max_steps - 1 and delay > 0:
                        if inst.stop_event.wait(delay):
                            inst.add_log("info", "任务队列已手动停止")
                            break
            finally:
                with inst.lock:
                    inst.running = False
                self.broadcast("state")

        thread = threading.Thread(target=_worker, name=f"gakumas-loop-{inst.id}", daemon=True)
        inst.worker_thread = thread
        thread.start()
        with inst.lock:
            out_cfg = inst.config.to_public_dict()
            out_engine = inst.get_ppo_engine_status()
        self._save_app_settings()
        self.broadcast("state")
        return {"ok": True, "config": out_cfg, "ppo_engine": out_engine}

    def stop_loop(self, instance_id: Optional[str] = None) -> Dict[str, Any]:
        inst = self.get_instance(instance_id)
        with inst.lock:
            inst.stop_event.set()
            inst.running = False
        with inst.lock:
            out_cfg = inst.config.to_public_dict()
            out_engine = inst.get_ppo_engine_status()
        self._save_app_settings()
        self.broadcast("state")
        return {"ok": True, "config": out_cfg, "ppo_engine": out_engine}

    def stop_all(self) -> Dict[str, Any]:
        with self.hif.lock:
            stopped_hif = bool(self.hif.running)
        self.hif.stop()
        stopped_instances = 0
        with self.lock:
            for inst in self.instances.values():
                with inst.lock:
                    if inst.running:
                        stopped_instances += 1
                    inst.stop_event.set()
                    inst.running = False
                    inst.reset_controller()
        self.broadcast("state")
        return {
            "ok": True,
            "stopped_hif": stopped_hif,
            "stopped_instances": stopped_instances,
        }

    def close(self) -> None:
        """Stop all active sessions and cleanly close the read-only SQLite DB."""
        try:
            self.stop_all()
        except Exception:
            pass
        try:
            self.db.close()
        except Exception:
            pass

    def _get_cached_mumu_instances(self, force_refresh: bool = False) -> Dict[str, Any]:
        now = time.monotonic()
        if not force_refresh and self._mumu_health_cache is not None:
            ts, cached = self._mumu_health_cache
            if (now - ts) < 5.0:
                return cached
        try:
            # Keep timeout well under AutoGakumas.exe's 800ms health-poll read timeout.
            info = discover_mumu_instances(timeout=0.4)
        except Exception as exc:
            info = {"ok": False, "mumu_root": "", "dll_path": "", "manager_path": "", "instances": [], "error": str(exc)}
        self._mumu_health_cache = (now, info)
        return info

    def get_desktop_health(self, force_refresh: bool = False) -> Dict[str, Any]:
        db_ok = False
        try:
            cur = self.db.connection.cursor()
            cur.execute("SELECT 1")
            row = cur.fetchone()
            db_ok = bool(row is not None and row[0] == 1)
        except Exception:
            db_ok = False

        try:
            rust_ppo = bool(is_rust_available())
        except Exception:
            rust_ppo = False

        try:
            rust_ismcts = bool(is_rust_ismcts_available())
        except Exception:
            rust_ismcts = False

        mumu_info = self._get_cached_mumu_instances(force_refresh=force_refresh)
        return {
            "ok": True,
            "pid": os.getpid(),
            "python_version": platform.python_version(),
            "db_ok": db_ok,
            "rust_ppo_available": rust_ppo,
            "rust_ismcts_available": rust_ismcts,
            "mumu_instances": mumu_info,
            "desktop_mode": self.desktop_mode,
            "logs_dir": str(self.logs_dir),
            "configs_dir": str(self.configs_dir),
        }

    def get_env_status(self) -> Dict[str, Any]:
        status = check_environment(
            PROJECT_ROOT,
            log_dir=self.logs_dir,
            configs_dir=self.configs_dir,
        )
        status["mumu_instances"] = self._get_cached_mumu_instances(force_refresh=False)
        return status

    def run_env_setup(self, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        _ = payload
        return ensure_environment(
            self.app_root,
            log_dir=self.logs_dir,
            configs_dir=self.configs_dir,
            force_reinstall_wheel=False,
        )

    def is_automation_running(self) -> bool:
        with self.hif.lock:
            if self.hif.running:
                return True
        with self.lock:
            for inst in self.instances.values():
                with inst.lock:
                    if inst.running:
                        return True
        return False

    def _before_db_swap(self) -> None:
        with self.lock:
            with self.hif.lock:
                self.db.close()

    def _after_db_swap(self) -> None:
        with self.lock:
            with self.hif.lock:
                self.db.close()
                _ = self.db.connection
                self.hif._catalog_cache = None
                if hasattr(self.hif, "_generated_token_base_ids_cache"):
                    self.hif._generated_token_base_ids_cache = None
            for inst in self.instances.values():
                with inst.lock:
                    if inst._agent is not None and hasattr(inst._agent, "close"):
                        try:
                            inst._agent.close()
                        except Exception:
                            pass
                    inst._agent = None
                    inst._agent_sig = None
                    inst._runner = None
        self.broadcast("catalog_updated", {"ts": time.time()})
        self.broadcast("hif_state", {"ts": time.time()})
        self.broadcast("state")

    def _on_update_status_change(self, snapshot: Dict[str, Any]) -> None:
        self.broadcast("update_status", snapshot)

    def get_update_status(self) -> Dict[str, Any]:
        return self.updater.get_status()

    def update_updater_config(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        cfg = self.updater.configure(
            mirror_url=payload.get("mirror_url") if "mirror_url" in payload else None,
            data_tag=payload.get("data_tag") if "data_tag" in payload else None,
            enable_github_fallback=(
                bool(payload["enable_github_fallback"])
                if "enable_github_fallback" in payload and payload["enable_github_fallback"] is not None
                else None
            ),
        )
        self._save_app_settings()
        return {"ok": True, "config": cfg, "status": self.updater.get_status()}

    def check_updates(self, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        body = payload or {}
        if body.get("mirror_url"):
            self.updater.configure(mirror_url=str(body["mirror_url"]))
            self._save_app_settings()
        return self.updater.check_for_updates(
            verify_all_hashes=bool(body.get("verify_all_hashes", False)),
            refresh=bool(body.get("refresh", True)),
        )

    def apply_updates(self, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        body = payload or {}
        return self.updater.start_apply(
            apply_db=bool(body.get("apply_db", True)),
            apply_assets=bool(body.get("apply_assets", True)),
            apply_code=bool(body.get("apply_code", True)),
            apply_wheel=bool(body.get("apply_wheel", True)),
            blocking=bool(body.get("blocking", False)),
        )

    def rollback_update(self) -> Dict[str, Any]:
        return self.updater.rollback_last_update()

    def open_desktop_path(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        target = str(payload.get("target") or "").strip().lower()
        raw_path = str(payload.get("path") or "").strip()
        dry_run = bool(payload.get("dry_run", False))

        if target not in ("project_root", "logs", "configs", "cache", "debug_dir"):
            raise ValueError(f"Unsupported open-path target: {target!r}")

        if raw_path and _has_unsafe_path_syntax(raw_path):
            raise PermissionError("Path traversal or unsafe path syntax is forbidden")

        project_root = PROJECT_ROOT.resolve()
        forbidden_state_dir = (project_root / "demo" / "state").resolve()
        fallback_used = False

        if target == "project_root":
            base = project_root
            if raw_path:
                cand_in = Path(raw_path)
                candidate = (cand_in if cand_in.is_absolute() else base / cand_in).resolve()
                if not candidate.is_relative_to(base):
                    raise PermissionError("Path is outside allowed project_root directory")
                if candidate == forbidden_state_dir or candidate.is_relative_to(forbidden_state_dir):
                    raise PermissionError("Access to demo/state is forbidden")
                if not candidate.exists():
                    raise ValueError(f"Target path does not exist: {raw_path}")
                resolved = candidate
            else:
                resolved = base
        elif target == "logs":
            base = self.logs_dir.resolve()
            if not dry_run:
                base.mkdir(parents=True, exist_ok=True)
            if raw_path:
                cand_in = Path(raw_path)
                candidate = (cand_in if cand_in.is_absolute() else base / cand_in).resolve()
                if not candidate.is_relative_to(base):
                    raise PermissionError("Path is outside allowed logs directory")
                resolved = candidate
            else:
                resolved = base
        elif target == "configs":
            base = self.configs_dir.resolve()
            if not dry_run:
                base.mkdir(parents=True, exist_ok=True)
            if raw_path:
                cand_in = Path(raw_path)
                candidate = (cand_in if cand_in.is_absolute() else base / cand_in).resolve()
                if not candidate.is_relative_to(base):
                    raise PermissionError("Path is outside allowed configs directory")
                resolved = candidate
            else:
                resolved = base
        elif target == "cache":
            base = (project_root / "demo" / "cache").resolve()
            if not dry_run:
                base.mkdir(parents=True, exist_ok=True)
            if raw_path:
                cand_in = Path(raw_path)
                candidate = (cand_in if cand_in.is_absolute() else base / cand_in).resolve()
                if not candidate.is_relative_to(base):
                    raise PermissionError("Path is outside allowed cache directory")
                resolved = candidate
            else:
                resolved = base
        else:  # target == "debug_dir"
            if raw_path:
                cand_in = Path(raw_path)
                candidate = (cand_in if cand_in.is_absolute() else project_root / cand_in).resolve()
                if candidate.parent != project_root or not candidate.name.startswith("debug_live_"):
                    raise PermissionError(
                        "debug_dir must be a debug_live_* directory directly inside PROJECT_ROOT"
                    )
                if not candidate.is_dir():
                    raise ValueError(f"debug_dir does not exist: {candidate.name}")
                resolved = candidate
            else:
                resolved_debug: Optional[Path] = None
                cfg_debug = str(self.hif.run_config.get("debug_dir") or "").strip()
                if cfg_debug and not _has_unsafe_path_syntax(cfg_debug):
                    c_in = Path(cfg_debug)
                    c_res = (c_in if c_in.is_absolute() else project_root / c_in).resolve()
                    if (
                        c_res.parent == project_root
                        and c_res.name.startswith("debug_live_")
                        and c_res.is_dir()
                    ):
                        resolved_debug = c_res
                if resolved_debug is None:
                    debug_dirs = [
                        p
                        for p in project_root.iterdir()
                        if p.is_dir() and p.name.startswith("debug_live_")
                    ]
                    if debug_dirs:
                        resolved_debug = max(debug_dirs, key=lambda p: p.stat().st_mtime).resolve()
                if resolved_debug is not None:
                    resolved = resolved_debug
                else:
                    resolved = project_root
                    fallback_used = True

        if not dry_run:
            if sys.platform == "win32":
                creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                subprocess.Popen(
                    ["explorer.exe", str(resolved)],
                    creationflags=creationflags,
                )
            else:
                raise RuntimeError("Opening directories in Explorer is only supported on Windows")

        return {
            "ok": True,
            "target": target,
            "path": str(resolved),
            "dry_run": dry_run,
            "opened": not dry_run,
            "fallback_to_project_root": fallback_used,
        }

    def pick_desktop_json(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        title = str(payload.get("title") or "导入 H.I.F 配置 JSON").strip() or "导入 H.I.F 配置 JSON"
        self.configs_dir.mkdir(parents=True, exist_ok=True)
        selected, selected_path = _open_native_win32_json_dialog(
            save=False,
            title=title,
            initial_dir=self.configs_dir,
        )
        if not selected or not selected_path:
            return {"ok": True, "cancelled": True, "path": "", "data": None}

        try:
            text = Path(selected_path).read_text(encoding="utf-8-sig")
            parsed = json.loads(text)
            if not isinstance(parsed, dict):
                raise ValueError("JSON root must be an object")
        except Exception as exc:
            raise ValueError(f"无法解析 JSON 文件 ({selected_path}): {exc}") from exc

        return {
            "ok": True,
            "cancelled": False,
            "path": selected_path,
            "data": parsed,
        }

    def save_desktop_json(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        data = payload.get("data")
        if data is None:
            data = self.hif.build_library_payload()
        if not isinstance(data, dict):
            raise ValueError("save-json 'data' must be a JSON object")

        plan_name = str(data.get("plan") or self.hif.selected_plan or "logic").strip() or "logic"
        pid_part = data.get("p_idol_id") or self.hif.selected_p_idol_id or "custom"
        default_name = str(
            payload.get("default_name") or f"hif_config_{plan_name}_{pid_part}.json"
        ).strip()
        if not default_name.lower().endswith(".json"):
            default_name += ".json"
        title = str(payload.get("title") or "导出 H.I.F 配置 JSON").strip() or "导出 H.I.F 配置 JSON"

        self.configs_dir.mkdir(parents=True, exist_ok=True)
        selected, selected_path = _open_native_win32_json_dialog(
            save=True,
            title=title,
            initial_dir=self.configs_dir,
            default_name=default_name,
        )
        if not selected or not selected_path:
            return {"ok": True, "cancelled": True, "path": ""}

        out_path = Path(selected_path)
        serialized = json.dumps(data, ensure_ascii=False, indent=2)
        out_path.write_text(serialized, encoding="utf-8")
        return {
            "ok": True,
            "cancelled": False,
            "path": str(out_path),
        }

    def test_mumu_ipc_connection(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        mumu_path = str(payload.get("mumu_path") or "").strip() or None
        idx = max(0, min(64, int(payload.get("mumu_instance_index") or 0)))
        did = max(0, min(16, int(payload.get("mumu_display_id") or 0)))
        t0 = time.perf_counter()
        ctrl = MuMuIpcController(
            config=MuMuIpcConfig(
                mumu_path=mumu_path,
                instance_index=idx,
                display_id=did,
                fallback_to_mock=False,
            )
        )
        try:
            connected = ctrl.connect()
            if not connected:
                return {
                    "ok": False,
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                    "message": ctrl.last_error or f"无法连接 MuMu IPC 实例 #{idx}",
                }
            frame = ctrl.screencap()
            h, w = frame.shape[:2]
            resolved_did = int(getattr(ctrl, "display_id", did))
            disp_src = str(getattr(ctrl, "display_source", ""))
            return {
                "ok": True,
                "width": w,
                "height": h,
                "display_id": resolved_did,
                "display_source": disp_src,
                "app_keptlive": getattr(ctrl, "app_keptlive", None),
                "dll_path": ctrl.dll_path or "",
                "connect_root": ctrl.connect_root or "",
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                "message": f"MuMu IPC 连接成功 (实例 #{idx}, display #{resolved_did})，截图分辨率 {w}x{h}",
            }
        except Exception as exc:
            return {
                "ok": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                "message": f"MuMu IPC 连接探测失败: {exc}",
            }
        finally:
            try:
                ctrl.disconnect()
            except Exception:
                pass

    def test_adb_connection(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if str(payload.get("mode") or "").strip().lower() == "mumu_ipc":
            return self.test_mumu_ipc_connection(payload)
        host = str(payload.get("adb_host") or "192.168.0.115").strip()
        port = int(payload.get("adb_port") or 5555)
        root_pwd = str(payload.get("adb_root_pwd") or "root/114514").strip()
        t0 = time.perf_counter()
        ctrl = AdbController(
            config=AdbConfig(
                host=host,
                port=port,
                root_pwd=root_pwd,
                connect_timeout=2.5,
                command_timeout=3.5,
                retry_count=1,
                fallback_to_mock=False,
            )
        )
        try:
            connected = ctrl.connect()
            if not connected:
                return {
                    "ok": False,
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                    "message": f"无法连接到 ADB 设备 {host}:{port}",
                }
            frame = ctrl.screencap()
            h, w = frame.shape[:2]
            return {
                "ok": True,
                "width": w,
                "height": h,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                "message": f"ADB 连接成功 ({host}:{port})，截图分辨率 {w}x{h}",
            }
        except Exception as exc:
            return {
                "ok": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                "message": f"ADB 连接探测失败: {exc}",
            }
        finally:
            try:
                ctrl.disconnect()
            except Exception:
                pass

    def test_local_engine(self, instance_id: Optional[str] = None) -> Dict[str, Any]:
        inst = self.get_instance(instance_id)
        t0 = time.perf_counter()
        with inst.lock:
            agent, _ = inst._build_local_agent()
            probe_plan = inst.config.plan
        probe_actions = [
            LegalAction(
                choice_id=0,
                action_type="pick_option",
                description="Vo.SPレッスン (+35)",
                bbox=BoundingBox(xmin=100, ymin=400, xmax=500, ymax=600),
                payload={"name": "Vo.SPレッスン", "is_sp": True},
            ),
            LegalAction(
                choice_id=1,
                action_type="pick_option",
                description="休む (+20 体力)",
                bbox=BoundingBox(xmin=580, ymin=400, xmax=980, ymax=600),
                payload={"name": "休む", "is_sp": False},
            ),
        ]
        probe_obs = ScreenObservation(scene_type="produce_schedule", stamina=18, max_stamina=30, plan=probe_plan)
        dec = agent.decide(prompt="", legal_actions=probe_actions, obs=probe_obs)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "ok": True,
            "engine_mode": inst.config.engine_mode,
            "source": dec.source,
            "choice_id": dec.choice_id,
            "latency_ms": elapsed_ms,
            "message": f"本地离线引擎 ({inst.config.engine_mode}) 自检通过: source={dec.source}, choice={dec.choice_id}, {elapsed_ms}ms | {dec.reason}",
        }

    def query_library_cards(
        self,
        plan: str = "all",
        category: str = "all",
        query: str = "",
        limit: int = 80,
    ) -> Dict[str, Any]:
        plans = ("sense", "logic", "anomaly") if plan == "all" else (plan,)
        seen_ids = set()
        results: List[Dict[str, Any]] = []
        q_lower = query.strip().lower()
        for p in plans:
            for row in self.db.get_cards_for_plan(p):
                cid = row["id"]
                if cid in seen_ids:
                    continue
                if category != "all" and row.get("category") != category:
                    continue
                name = row.get("name") or ""
                desc = row.get("description") or ""
                if q_lower and q_lower not in name.lower() and q_lower not in desc.lower() and q_lower not in str(cid):
                    continue
                seen_ids.add(cid)
                item = dict(row)
                item["base_id"] = int(row.get("base_id") or cid)
                item["is_unique"] = bool(
                    row.get("is_unique_in_deck")
                    or row.get("is_unique")
                    or ("重複不可" in str(desc))
                )
                raw_avail = row.get("available_customization_ids_json")
                try:
                    item["available_customization_ids"] = [int(x) for x in json.loads(raw_avail or "[]")]
                except Exception:
                    item["available_customization_ids"] = []
                item["icon_url"] = _to_asset_url(row.get("icon_path"))
                item["details_url"] = _to_asset_url(row.get("details_path"))
                results.append(item)

        results.sort(key=lambda x: (x.get("id", 0), x.get("upgraded", 0)))
        total = len(results)
        return {"total": total, "items": results[:limit]}

    def query_library_drinks(self, plan: str = "all", query: str = "", limit: int = 80) -> Dict[str, Any]:
        plans = ("sense", "logic", "anomaly") if plan == "all" else (plan,)
        seen_ids = set()
        results: List[Dict[str, Any]] = []
        q_lower = query.strip().lower()
        for p in plans:
            for row in self.db.get_drinks_for_plan(p):
                did = row["id"]
                if did in seen_ids:
                    continue
                name = row.get("name") or ""
                desc = row.get("description") or ""
                if q_lower and q_lower not in name.lower() and q_lower not in desc.lower() and q_lower not in str(did):
                    continue
                seen_ids.add(did)
                item = dict(row)
                raw_avail = row.get("available_customization_ids_json")
                try:
                    item["available_customization_ids"] = [int(x) for x in json.loads(raw_avail or "[]")]
                except Exception:
                    item["available_customization_ids"] = []
                item["icon_url"] = _to_asset_url(row.get("icon_path"))
                item["details_url"] = _to_asset_url(row.get("details_path"))
                results.append(item)
        results.sort(key=lambda x: x.get("id", 0))
        return {"total": len(results), "items": results[:limit]}


class GakumasWebHandler(BaseHTTPRequestHandler):
    """HTTP Request handler serving MFAAvalonia UI static assets, read-only game art, and REST/SSE APIs."""

    server_version = "GakumasWebUI/1.0"

    def __init__(self, *args: Any, session_manager: WebSessionManager, **kwargs: Any):
        self.manager = session_manager
        super().__init__(*args, **kwargs)

    def log_message(self, format: str, *args: Any) -> None:
        logger.debug("HTTP %s - %s", self.address_string(), format % args)

    def _send_json(self, data: Any, status: int = HTTPStatus.OK) -> None:
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_bytes(self, data: bytes, content_type: str, cache_control: str = "no-store") -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", cache_control)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _read_json_body(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        if not raw:
            return {}
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    def _serve_safe_file(
        self,
        rel_path: str,
        base_dir: Path,
        allowed_roots: Tuple[Path, ...],
        cache_control: str,
    ) -> None:
        clean_parts = [p for p in unquote(rel_path).split("/") if p]
        if not clean_parts or any(p in (".", "..") for p in clean_parts):
            self.send_error(HTTPStatus.FORBIDDEN, "Invalid path")
            return
        candidate = (base_dir / Path(*clean_parts)).resolve()
        if not any(candidate.is_relative_to(root.resolve()) for root in allowed_roots):
            self.send_error(HTTPStatus.FORBIDDEN, "Access denied")
            return
        if not candidate.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return
        ctype = _guess_static_content_type(candidate)
        self._send_bytes(candidate.read_bytes(), ctype, cache_control=cache_control)

    def _verify_desktop_access(self, qs: Dict[str, List[str]]) -> bool:
        """Enforce localhost-only access + X-Desktop-Token (or ?token=) when configured."""
        client_host = str(self.client_address[0] if self.client_address else "")
        if client_host not in _LOCALHOST_CLIENTS:
            self._send_json(
                {"ok": False, "error": "Desktop API is restricted to localhost"},
                status=HTTPStatus.FORBIDDEN,
            )
            return False

        expected = self.manager.desktop_token
        if expected:
            provided = (self.headers.get("X-Desktop-Token") or "").strip()
            if not provided:
                provided = (qs.get("token", [""])[0] or "").strip()
            if not provided or not hmac.compare_digest(provided, expected):
                self._send_json(
                    {"ok": False, "error": "Invalid or missing desktop token"},
                    status=HTTPStatus.FORBIDDEN,
                )
                return False
        return True

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path.startswith("/api/desktop/"):
            if not self._verify_desktop_access(qs):
                return
            if path == "/api/desktop/health":
                force_refresh = (qs.get("refresh", ["0"])[0] or "0").lower() in ("1", "true", "yes")
                self._send_json(self.manager.get_desktop_health(force_refresh=force_refresh))
                return
            self._send_json({"ok": False, "error": f"Endpoint not found: {path}"}, status=HTTPStatus.NOT_FOUND)
            return

        if path == "/" or path == "/index.html":
            index_file = STATIC_DIR / "index.html"
            if not index_file.is_file():
                self.send_error(HTTPStatus.NOT_FOUND, "index.html missing")
                return
            self._send_bytes(index_file.read_bytes(), "text/html; charset=utf-8", cache_control="no-store")
            return

        if path == "/favicon.ico":
            favicon_file = STATIC_DIR / "favicon.ico"
            if favicon_file.is_file():
                self._send_bytes(
                    favicon_file.read_bytes(),
                    _guess_static_content_type(favicon_file),
                    cache_control="public, max-age=86400",
                )
            else:
                self.send_response(HTTPStatus.NO_CONTENT)
                self.send_header("Cache-Control", "public, max-age=86400")
                self.send_header("Content-Length", "0")
                self.end_headers()
            return

        if path.startswith("/static/"):
            rel = path[len("/static/"):]
            static_root = STATIC_DIR.resolve()
            self._serve_safe_file(rel, static_root, (static_root,), cache_control="no-store")
            return

        if path.startswith("/assets/"):
            rel = path[len("/assets/"):]
            self._serve_safe_file(rel, PROJECT_ROOT.resolve(), ALLOWED_ASSET_ROOTS, cache_control="public, max-age=3600")
            return

        if path == "/api/state":
            self._send_json(self.manager.get_full_state())
            return

        if path == "/api/config":
            inst_id = qs.get("instance_id", [None])[0]
            try:
                inst = self.manager.get_instance(inst_id)
            except KeyError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
                return
            with inst.lock:
                self._send_json({
                    "config": inst.config.to_public_dict(),
                    "ppo_engine": inst.get_ppo_engine_status(),
                })
            return

        if path == "/api/scenarios":
            catalog = {}
            for sid, spec in SCENARIO_REGISTRY.items():
                catalog[sid] = {
                    "scenario_id": spec.scenario_id,
                    "name": spec.name,
                    "short_name": spec.short_name,
                    "difficulty": spec.difficulty,
                    "total_weeks": spec.total_weeks,
                    "stat_cap": spec.stat_cap,
                    "midterm_week": spec.midterm_week,
                    "final_week": spec.final_week,
                    "description": spec.description,
                    "weeks": [
                        {
                            "week": wn.week,
                            "phase_key": wn.phase_key,
                            "title": wn.title,
                            "scene_type": wn.scene_type,
                            "activities": list(wn.activities),
                            "recommended_action": wn.recommended_action,
                            "operation_guide": wn.operation_guide,
                            "target_score": wn.target_score,
                        }
                        for wn in spec.weeks.values()
                    ],
                }
            self._send_json(catalog)
            return

        if path == "/api/frame":
            inst_id = qs.get("instance_id", [None])[0]
            try:
                inst = self.manager.get_instance(inst_id)
            except KeyError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
                return
            with inst.lock:
                png = inst.frame_png_bytes
            if not png:
                inst.capture_preview()
                with inst.lock:
                    png = inst.frame_png_bytes
            self._send_bytes(png, "image/png", cache_control="no-store")
            return

        if path == "/api/events":
            self._handle_sse()
            return

        if path == "/api/library/cards":
            plan = qs.get("plan", ["all"])[0]
            category = qs.get("category", ["all"])[0]
            q = qs.get("q", [""])[0]
            try:
                limit = max(1, min(1500, int(qs.get("limit", ["120"])[0])))
            except ValueError:
                self._send_json({"ok": False, "error": "Invalid limit parameter"}, status=HTTPStatus.BAD_REQUEST)
                return
            self._send_json(self.manager.query_library_cards(plan=plan, category=category, query=q, limit=limit))
            return

        if path == "/api/library/drinks":
            plan = qs.get("plan", ["all"])[0]
            q = qs.get("q", [""])[0]
            try:
                limit = max(1, min(500, int(qs.get("limit", ["120"])[0])))
            except ValueError:
                self._send_json({"ok": False, "error": "Invalid limit parameter"}, status=HTTPStatus.BAD_REQUEST)
                return
            self._send_json(self.manager.query_library_drinks(plan=plan, query=q, limit=limit))
            return

        if path == "/api/hif/catalog":
            self._send_json(self.manager.hif.build_catalog())
            return

        if path == "/api/hif/state":
            self._send_json(self.manager.hif.get_state())
            return

        if path == "/api/hif/frame":
            self._send_bytes(self.manager.hif.get_frame_png(), "image/png", cache_control="no-store")
            return

        if path == "/api/hif/export-library":
            self._send_json(self.manager.hif.build_library_payload())
            return

        if path == "/api/env/status":
            self._send_json(self.manager.get_env_status())
            return

        if path == "/api/update/status":
            self._send_json(self.manager.get_update_status())
            return

        if path in ("/api/hif/mumu-instances", "/api/mumu-instances"):
            m_path = qs.get("mumu_path", [None])[0]
            self._send_json(self.manager.hif.discover_mumu(mumu_path=m_path))
            return

        if path.startswith("/api/"):
            self._send_json({"ok": False, "error": f"Endpoint not found: {path}"}, status=HTTPStatus.NOT_FOUND)
            return
        self.send_error(HTTPStatus.NOT_FOUND, "Endpoint not found")

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)
        if path.startswith("/api/desktop/"):
            if not self._verify_desktop_access(qs):
                return
        try:
            body = self._read_json_body()
        except Exception as exc:
            self._send_json({"ok": False, "error": f"Invalid JSON: {exc}"}, status=HTTPStatus.BAD_REQUEST)
            return

        try:
            if path == "/api/desktop/open-path":
                self._send_json(self.manager.open_desktop_path(body))
                return
            if path == "/api/desktop/pick-json":
                self._send_json(self.manager.pick_desktop_json(body))
                return
            if path == "/api/desktop/save-json":
                self._send_json(self.manager.save_desktop_json(body))
                return
            if path == "/api/desktop/stop-all":
                self._send_json(self.manager.stop_all())
                return
            if path == "/api/instance/select":
                self._send_json(self.manager.select_instance(str(body.get("instance_id") or "")))
                return
            if path == "/api/instance/create":
                self._send_json(self.manager.create_instance(name=body.get("name"), plan=str(body.get("plan") or "sense")))
                return
            if path == "/api/config":
                self._send_json(self.manager.update_config(body))
                return
            if path == "/api/scenario":
                self._send_json(self.manager.inject_scenario(body))
                return
            if path == "/api/preview":
                if body.get("all"):
                    refreshed = []
                    for inst_obj in list(self.manager.instances.values()):
                        if inst_obj.config.mode == "mock" or inst_obj.id == self.manager.active_id:
                            inst_obj.capture_preview()
                            refreshed.append(inst_obj.id)
                    self.manager.broadcast("state")
                    self._send_json({"ok": True, "refreshed": refreshed})
                    return
                inst = self.manager.get_instance(body.get("instance_id"))
                res = inst.capture_preview()
                self.manager.broadcast("state")
                self._send_json(res)
                return
            if path == "/api/step":
                self._send_json(self.manager.run_step(body.get("instance_id")))
                return
            if path == "/api/start":
                self._send_json(self.manager.start_loop(body.get("instance_id")))
                return
            if path == "/api/stop":
                self._send_json(self.manager.stop_loop(body.get("instance_id")))
                return
            if path == "/api/reset":
                inst = self.manager.get_instance(body.get("instance_id"))
                with inst.lock:
                    inst.stop_event.set()
                    inst.running = False
                    inst.tracker.reset()
                    inst.step_count = 0
                    inst.snapshots.clear()
                    inst.decision = None
                    inst.click_coords = None
                    inst.reset_controller(clear_checkpoint=True)
                    inst.add_log("info", "状态追踪器与控制器已重设")
                    if inst.config.mode == "mock":
                        inst.capture_preview()
                self.manager.broadcast("state")
                self._send_json({"ok": True})
                return
            if path == "/api/logs/clear":
                inst = self.manager.get_instance(body.get("instance_id"))
                with inst.lock:
                    inst.logs.clear()
                self.manager.broadcast("state")
                self._send_json({"ok": True})
                return
            if path == "/api/test-adb":
                self._send_json(self.manager.test_adb_connection(body))
                return
            if path == "/api/test-mumu-ipc":
                self._send_json(self.manager.test_mumu_ipc_connection(body))
                return
            if path in ("/api/hif/mumu-instances", "/api/mumu-instances"):
                m_path = body.get("mumu_path")
                self._send_json(self.manager.hif.discover_mumu(mumu_path=m_path))
                return
            if path == "/api/test-engine":
                self._send_json(self.manager.test_local_engine(body.get("instance_id")))
                return
            if path == "/api/hif/select-idol":
                self._send_json(self.manager.hif.select_idol(body))
                return
            if path == "/api/hif/config":
                self._send_json(self.manager.hif.update_config(body))
                return
            if path == "/api/hif/loadout":
                self._send_json(self.manager.hif.update_loadout(body))
                return
            if path == "/api/hif/memories":
                self._send_json(self.manager.hif.update_memories(body))
                return
            if path == "/api/hif/preferences":
                self._send_json(self.manager.hif.update_preferences(body))
                return
            if path == "/api/hif/import-library":
                self._send_json(self.manager.hif.import_library(body))
                return
            if path == "/api/hif/save-config-file":
                self._send_json(self.manager.hif.save_library_to_configs(body))
                return
            if path == "/api/env/setup":
                self._send_json(self.manager.run_env_setup(body))
                return
            if path == "/api/update/config":
                self._send_json(self.manager.update_updater_config(body))
                return
            if path == "/api/update/check":
                self._send_json(self.manager.check_updates(body))
                return
            if path == "/api/update/apply":
                self._send_json(self.manager.apply_updates(body))
                return
            if path == "/api/update/rollback":
                self._send_json(self.manager.rollback_update())
                return
            if path == "/api/hif/preview":
                self._send_json(self.manager.hif.capture_preview())
                return
            if path == "/api/hif/start":
                self._send_json(self.manager.hif.start())
                return
            if path == "/api/hif/stop":
                self._send_json(self.manager.hif.stop())
                return
            if path == "/api/hif/logs/clear":
                self._send_json(self.manager.hif.clear_logs())
                return
        except PermissionError as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.FORBIDDEN)
            return
        except KeyError as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.NOT_FOUND)
            return
        except ValueError as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return
        except Exception as exc:
            logger.exception("API error on %s", path)
            self.manager.broadcast("state")
            self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        self._send_json({"ok": False, "error": f"Endpoint not found: {path}"}, status=HTTPStatus.NOT_FOUND)

    def _handle_sse(self) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()

        q = self.manager.subscribe()
        try:
            init_payload = json.dumps({"active_id": self.manager.active_id, "ts": time.time()})
            self.wfile.write(f"event: connected\ndata: {init_payload}\n\n".encode("utf-8"))
            self.wfile.flush()
            while True:
                try:
                    event_name, data = q.get(timeout=15.0)
                    msg = f"event: {event_name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
                    self.wfile.write(msg.encode("utf-8"))
                    self.wfile.flush()
                except queue.Empty:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            self.manager.unsubscribe(q)


def create_web_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    db_path: Optional[str] = None,
    auto_preview: bool = True,
    desktop_token: str = "",
    desktop_mode: bool = False,
    logs_dir: Optional[str | Path] = None,
    configs_dir: Optional[str | Path] = None,
    persist_runtime_settings: bool = False,
    app_root: Optional[str | Path] = None,
) -> Tuple[ThreadingHTTPServer, WebSessionManager]:
    manager = WebSessionManager(
        db_path=db_path,
        auto_preview=auto_preview,
        desktop_token=desktop_token,
        desktop_mode=desktop_mode,
        logs_dir=logs_dir,
        configs_dir=configs_dir,
        persist_runtime_settings=persist_runtime_settings,
        app_root=app_root,
    )
    handler_cls = partial(GakumasWebHandler, session_manager=manager)
    httpd = ThreadingHTTPServer((host, port), handler_cls)
    httpd.daemon_threads = True
    return httpd, manager


def run_web_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    db_path: Optional[str] = None,
    open_browser: bool = False,
) -> None:
    httpd, manager = create_web_server(
        host=host,
        port=port,
        db_path=db_path,
        auto_preview=True,
        persist_runtime_settings=True,
    )
    actual_port = httpd.server_address[1]
    url = f"http://{host}:{actual_port}/"
    print(f"[Gakumas Web UI] Running MFAAvalonia-style workbench at {url}")
    print("[Gakumas Web UI] Press Ctrl+C to stop.")
    if open_browser:
        import webbrowser
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        manager.stop_all()
        httpd.server_close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run Gakumas MFAAvalonia-style Web UI Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    run_web_server(host=args.host, port=args.port, open_browser=args.open)
