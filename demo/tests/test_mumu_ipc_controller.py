"""Unit & API tests for MuMu native host IPC controller and WebUI mode switching."""

from __future__ import annotations

import ctypes
import json
from pathlib import Path
import random
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest

from demo.core.db import GakumasDB
from demo.maa_bridge.adb_controller import AdbController
from demo.maa_bridge.mumu_ipc_controller import (
    MuMuIpcConfig,
    MuMuIpcController,
    discover_mumu_instances,
    resolve_mumu_candidates,
)
from demo.maa_bridge.runner import GakumasRunner
from demo.run_hif_local import build_local_hif_runner
from demo.web.hif_session import HifWorkbenchSession
from demo.web.server import create_web_server


class _FakeNemuDll:
    """In-memory mock of MuMu's `external_renderer_ipc.dll` C exports."""

    def __init__(self, width: int = 720, height: int = 1600, fail_connect: bool = False):
        self.width = width
        self.height = height
        self.fail_connect = fail_connect
        self.connected_handles: dict[int, tuple[str, int]] = {}
        self.next_handle = 101
        self.events: list[tuple] = []
        self.capture_calls = 0
        self.fail_touch_down_on_call: int | None = None
        self._touch_down_count = 0

        # Build deterministic top-down RGB pattern, then store bottom-up RGBA
        top_rgb = np.zeros((height, width, 3), dtype=np.uint8)
        top_rgb[: height // 2, :, 0] = 220  # Red top half
        top_rgb[height // 2 :, :, 2] = 180  # Blue bottom half
        top_rgb[10:20, 30:40, :] = [12, 234, 56]
        rgba_top = np.concatenate(
            [top_rgb, np.full((height, width, 1), 255, dtype=np.uint8)], axis=2
        )
        self.bottom_up_rgba = np.ascontiguousarray(rgba_top[::-1])
        self.expected_rgb = top_rgb

    def nemu_connect(self, path: str, index: int) -> int:
        self.events.append(("connect", path, index))
        if self.fail_connect:
            return 0
        h = self.next_handle
        self.next_handle += 1
        self.connected_handles[h] = (path, index)
        return h

    def nemu_disconnect(self, handle: int) -> None:
        self.events.append(("disconnect", handle))
        self.connected_handles.pop(handle, None)

    def nemu_get_display_id(self, handle: int, pkg: bytes, app_index: int) -> int:
        self.events.append(("get_display_id", handle, pkg, app_index))
        return 0

    def nemu_capture_display(self, handle, display_id, buffer_size, w_ptr, h_ptr, pixels_ptr) -> int:
        self.capture_calls += 1
        if handle not in self.connected_handles:
            return -1
        # Extract underlying c_int from byref
        w_obj = w_ptr._obj
        h_obj = h_ptr._obj
        w_obj.value = self.width
        h_obj.value = self.height
        if buffer_size == 0 or pixels_ptr is None:
            return 0
        expected_bytes = self.width * self.height * 4
        if buffer_size < expected_bytes:
            return -2
        addr = pixels_ptr.value if isinstance(pixels_ptr, ctypes.c_void_p) else int(pixels_ptr)
        ctypes.memmove(addr, self.bottom_up_rgba.ctypes.data, expected_bytes)
        return 0

    def nemu_input_event_touch_down(self, handle: int, display_id: int, x: int, y: int) -> int:
        self._touch_down_count += 1
        self.events.append(("down", handle, display_id, x, y))
        if handle not in self.connected_handles:
            return -1
        if self.fail_touch_down_on_call is not None and self._touch_down_count == self.fail_touch_down_on_call:
            return -1
        return 0

    def nemu_input_event_touch_up(self, handle: int, display_id: int) -> int:
        self.events.append(("up", handle, display_id))
        if handle not in self.connected_handles:
            return -1
        return 0


def test_resolve_mumu_candidates_supports_nx_and_mumu12_layouts(tmp_path: Path):
    # MuMu 5 / NX layout
    nx_root = tmp_path / "MuMu"
    nx_main_dll = nx_root / "nx_main" / "sdk" / "external_renderer_ipc.dll"
    nx_dev_dll = nx_root / "nx_device" / "15.0" / "shell" / "sdk" / "external_renderer_ipc.dll"
    nx_main_dll.parent.mkdir(parents=True)
    nx_dev_dll.parent.mkdir(parents=True)
    nx_main_dll.write_bytes(b"MZ")
    nx_dev_dll.write_bytes(b"MZ")

    cands_nx = resolve_mumu_candidates(str(nx_root))
    assert cands_nx[0] == (nx_main_dll.resolve(), nx_root.resolve())
    assert any(d == nx_dev_dll.resolve() for d, _ in cands_nx)

    # MuMu 12 classic layout
    m12_root = tmp_path / "MuMuPlayer-12.0"
    m12_dll = m12_root / "shell" / "sdk" / "external_renderer_ipc.dll"
    m12_dll.parent.mkdir(parents=True)
    m12_dll.write_bytes(b"MZ")

    cands_12 = resolve_mumu_candidates(str(m12_root))
    assert cands_12[0] == (m12_dll.resolve(), m12_root.resolve())


def test_mumu_ipc_screencap_and_exact_click(tmp_path: Path):
    fake_dll = _FakeNemuDll(width=720, height=1600)
    dll_file = tmp_path / "MuMu" / "nx_main" / "sdk" / "external_renderer_ipc.dll"
    dll_file.parent.mkdir(parents=True)
    dll_file.write_bytes(b"MZ")

    sleeps: list[float] = []
    ctrl = MuMuIpcController(
        config=MuMuIpcConfig(
            mumu_path=str(tmp_path / "MuMu"),
            instance_index=0,
            humanize=False,
        ),
        dll_loader=lambda _p: fake_dll,
        sleep_fn=sleeps.append,
    )
    assert ctrl.connect() is True
    assert ctrl.is_connected is True
    assert ctrl.is_live_controller is True

    frame = ctrl.screencap()
    assert frame.shape == (1600, 720, 3)
    assert frame.dtype == np.uint8
    assert np.array_equal(frame, fake_dll.expected_rgb)
    assert ctrl.resolution == (720, 1600)

    # Click in native coords (720x1600)
    assert ctrl.click(360, 800) is True
    downs = [e for e in fake_dll.events if e[0] == "down"]
    ups = [e for e in fake_dll.events if e[0] == "up"]
    assert downs[-1] == ("down", 101, 0, 360, 800)
    assert ups[-1] == ("up", 101, 0)

    # Click in logical 1080x1920 coords automatically rescales onto 720x1600
    assert ctrl.click(1080, 1920) is True
    downs = [e for e in fake_dll.events if e[0] == "down"]
    assert downs[-1][3:] == (719, 1599)

    ctrl.disconnect()
    assert ctrl.is_connected is False
    assert ("disconnect", 101) in fake_dll.events


def test_mumu_ipc_humanized_click_swipe_and_long_press(tmp_path: Path):
    fake_dll = _FakeNemuDll(width=720, height=1600)
    dll_file = tmp_path / "MuMu" / "nx_main" / "sdk" / "external_renderer_ipc.dll"
    dll_file.parent.mkdir(parents=True)
    dll_file.write_bytes(b"MZ")

    sleeps: list[float] = []
    ctrl = MuMuIpcController(
        config=MuMuIpcConfig(
            mumu_path=str(tmp_path / "MuMu"),
            instance_index=1,
            humanize=True,
            click_jitter_px=3.0,
            tap_hold_ms_min=45,
            tap_hold_ms_max=95,
            long_press_jitter_px=1.5,
        ),
        dll_loader=lambda _p: fake_dll,
        rng=random.Random(42),
        sleep_fn=sleeps.append,
    )
    assert ctrl.connect() is True
    ctrl.screencap()

    # 1. Humanized click: bounded jitter + hold time in [45ms, 95ms]
    assert ctrl.click(300, 900) is True
    down_ev = [e for e in fake_dll.events if e[0] == "down"][-1]
    assert abs(down_ev[3] - 300) <= 3
    assert abs(down_ev[4] - 900) <= 3
    assert 0.045 <= sleeps[-1] <= 0.095

    # 2. Humanized swipe: multi-point interpolated move + touch_up
    fake_dll.events.clear()
    sleeps.clear()
    assert ctrl.swipe(360, 1200, 360, 400, duration_ms=240) is True
    swipe_downs = [e for e in fake_dll.events if e[0] == "down"]
    swipe_ups = [e for e in fake_dll.events if e[0] == "up"]
    assert len(swipe_downs) >= 7
    assert len(swipe_ups) == 1
    assert abs(swipe_downs[0][4] - 1200) <= 3
    assert abs(swipe_downs[-1][4] - 400) <= 3

    # 3. Humanized long press: stays within <= 2px of anchor and releases cleanly
    fake_dll.events.clear()
    sleeps.clear()
    assert ctrl.long_press(200, 1100, duration_ms=900) is True
    lp_downs = [e for e in fake_dll.events if e[0] == "down"]
    lp_ups = [e for e in fake_dll.events if e[0] == "up"]
    assert len(lp_downs) == 2
    assert len(lp_ups) == 1
    for ev in lp_downs:
        assert abs(ev[3] - 200) <= 4
        assert abs(ev[4] - 1100) <= 4
    assert 0.80 <= sum(sleeps) <= 1.05


def test_runner_and_cli_default_to_mumu_ipc_and_allow_adb_switch():
    r_default = build_local_hif_runner(
        plan="logic",
        scenario_id="hif_honsen",
        loadout_mode="manual",
        ppo_episodes=100,
        ismcts_sims=8,
    )
    try:
        assert r_default.mode == "mumu_ipc"
        assert isinstance(r_default.controller, MuMuIpcController)
        assert r_default._is_live_controller() is True
    finally:
        r_default.agent.close()
        r_default.db.close()

    r_adb = build_local_hif_runner(
        controller_mode="adb",
        adb_addr="127.0.0.1:16384",
        plan="logic",
        scenario_id="hif_honsen",
        loadout_mode="manual",
        ppo_episodes=100,
        ismcts_sims=8,
    )
    try:
        assert r_adb.mode == "adb"
        assert isinstance(r_adb.controller, AdbController)
        assert r_adb._is_live_controller() is True
    finally:
        r_adb.agent.close()
        r_adb.db.close()


def _http_get_json(url: str):
    with urlopen(url, timeout=5.0) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def _http_post_json(url: str, body: dict):
    raw = json.dumps(body).encode("utf-8")
    req = Request(url, data=raw, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urlopen(req, timeout=5.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def test_webui_defaults_to_mumu_ipc_and_switches_modes():
    httpd, manager = create_web_server(host="127.0.0.1", port=0, auto_preview=False)
    port = httpd.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        # 1. Default H.I.F state uses mumu_ipc
        st_code, hif_state = _http_get_json(f"{base_url}/api/hif/state")
        assert st_code == 200
        rc = hif_state["run_config"]
        assert rc["controller_mode"] == "mumu_ipc"
        assert rc["mumu_instance_index"] == 0
        assert rc["mumu_display_id"] == 0
        assert rc["humanize_input"] is True

        # 2. Switch H.I.F mode to ADB and back to MuMu IPC with custom params
        code_adb, res_adb = _http_post_json(
            f"{base_url}/api/hif/config",
            {"controller_mode": "adb", "adb_host": "127.0.0.1", "adb_port": 16384},
        )
        assert code_adb == 200
        assert res_adb["state"]["run_config"]["controller_mode"] == "adb"

        code_ipc, res_ipc = _http_post_json(
            f"{base_url}/api/hif/config",
            {
                "controller_mode": "mumu_ipc",
                "mumu_instance_index": 2,
                "mumu_display_id": 0,
                "humanize_input": False,
            },
        )
        assert code_ipc == 200
        rc2 = res_ipc["state"]["run_config"]
        assert rc2["controller_mode"] == "mumu_ipc"
        assert rc2["mumu_instance_index"] == 2
        assert rc2["humanize_input"] is False

        # 3. Reject unknown controller_mode
        bad_code, bad_res = _http_post_json(
            f"{base_url}/api/hif/config",
            {"controller_mode": "unknown_backend"},
        )
        assert bad_code == 400
        assert bad_res["ok"] is False

        # 4. MuMu instance discovery endpoint responds cleanly
        disc_code, disc_res = _http_get_json(f"{base_url}/api/hif/mumu-instances")
        assert disc_code == 200
        assert "instances" in disc_res
        assert isinstance(disc_res["instances"], list)

        # 5. Classic workbench accepts mumu_ipc mode too
        cls_code, cls_res = _http_post_json(
            f"{base_url}/api/config",
            {"mode": "mumu_ipc", "mumu_instance_index": 1, "humanize_input": True},
        )
        assert cls_code == 200
        assert cls_res["ok"] is True
        _, full_state = _http_get_json(f"{base_url}/api/state")
        assert full_state["active"]["config"]["mode"] == "mumu_ipc"
        assert full_state["active"]["config"]["mumu_instance_index"] == 1

        # 6. Static index.html exposes the radio switcher defaulting to MuMu IPC
        with urlopen(f"{base_url}/", timeout=5.0) as resp:
            html = resp.read().decode("utf-8")
        assert 'id="hif-ctrl-mumu-ipc"' in html
        assert 'id="hif-ctrl-adb"' in html
        assert 'value="mumu_ipc" checked' in html
        assert 'id="btn-hif-detect-mumu"' in html
        assert '<option value="mumu_ipc">' in html
    finally:
        manager.stop_all()
        httpd.shutdown()
        httpd.server_close()
        th.join(timeout=2.0)


class _MultiDisplayNemuDll:
    """Simulates MuMu 12 / MuMu 5 (NX) with `app_keptlive=true` (Desktop on display 0, app tabs on display >= 1)."""

    def __init__(self):
        self.connected_handles: dict[int, tuple[str, int]] = {}
        self.next_handle = 201
        self.events: list[tuple] = []
        self.pkg_display_map: dict[tuple[bytes, int], int] = {}
        self.displays: dict[int, tuple[int, int, np.ndarray, np.ndarray]] = {}

    def set_display(self, display_id: int, width: int, height: int, rgb_color: tuple[int, int, int]) -> np.ndarray:
        top_rgb = np.empty((height, width, 3), dtype=np.uint8)
        top_rgb[:, :, 0] = rgb_color[0]
        top_rgb[:, :, 1] = rgb_color[1]
        top_rgb[:, :, 2] = rgb_color[2]
        rgba_top = np.concatenate(
            [top_rgb, np.full((height, width, 1), 255, dtype=np.uint8)],
            axis=2,
        )
        bottom_up = np.ascontiguousarray(rgba_top[::-1])
        self.displays[int(display_id)] = (width, height, bottom_up, top_rgb)
        return top_rgb

    def remove_display(self, display_id: int) -> None:
        self.displays.pop(int(display_id), None)

    def nemu_connect(self, path: str, index: int) -> int:
        h = self.next_handle
        self.next_handle += 1
        self.connected_handles[h] = (path, index)
        self.events.append(("connect", path, index))
        return h

    def nemu_disconnect(self, handle: int) -> None:
        self.connected_handles.pop(handle, None)
        self.events.append(("disconnect", handle))

    def nemu_get_display_id(self, handle: int, pkg: bytes, app_index: int) -> int:
        self.events.append(("get_display_id", handle, pkg, app_index))
        return int(self.pkg_display_map.get((pkg, int(app_index)), -1))

    def nemu_capture_display(self, handle, display_id, buffer_size, w_ptr, h_ptr, pixels_ptr) -> int:
        if handle not in self.connected_handles:
            return -1
        did = int(display_id)
        if did not in self.displays:
            return -1
        w, h, bottom_up, _ = self.displays[did]
        w_ptr._obj.value = w
        h_ptr._obj.value = h
        if buffer_size == 0 or pixels_ptr is None:
            return 0
        expected_bytes = w * h * 4
        if buffer_size < expected_bytes:
            return -2
        addr = pixels_ptr.value if isinstance(pixels_ptr, ctypes.c_void_p) else int(pixels_ptr)
        ctypes.memmove(addr, bottom_up.ctypes.data, expected_bytes)
        return 0

    def nemu_input_event_touch_down(self, handle: int, display_id: int, x: int, y: int) -> int:
        self.events.append(("down", handle, int(display_id), int(x), int(y)))
        return 0 if (handle in self.connected_handles and int(display_id) in self.displays) else -1

    def nemu_input_event_touch_up(self, handle: int, display_id: int) -> int:
        self.events.append(("up", handle, int(display_id)))
        return 0 if (handle in self.connected_handles and int(display_id) in self.displays) else -1


def test_mumu_ipc_multi_tab_keepalive_auto_selects_game_display_and_self_heals(tmp_path: Path, monkeypatch):
    """
    Reproduce the multi-tab `app_keptlive=true` bug where Android Desktop stays on display 0
    while Gakumas runs in its own tab on display 1 (or reopens on display 2):
    - Default MuMuIpcConfig(display_id=0) must capture & click display 1 (Gakumas), NEVER display 0 (Desktop).
    - Dynamic launch (0 -> 1) with landscape-to-portrait resolution switch reallocates buffer cleanly.
    - Tab close/reopen (1 -> 2) self-heals on screencap without raising errors.
    - Custom/cloned APK package (nemu_get_display_id == -1) falls back to probing active portrait VirtualDisplay.
    """
    dll_file = tmp_path / "MuMu" / "nx_main" / "sdk" / "external_renderer_ipc.dll"
    dll_file.parent.mkdir(parents=True)
    dll_file.write_bytes(b"MZ")

    multi = _MultiDisplayNemuDll()
    # Display 0 = Android Launcher Desktop (landscape 1600x900, gray)
    desktop_rgb = multi.set_display(0, 1600, 900, (40, 50, 65))

    ctrl = MuMuIpcController(
        config=MuMuIpcConfig(
            mumu_path=str(tmp_path / "MuMu"),
            instance_index=0,
            display_id=0,
            humanize=False,
            display_refresh_interval_s=0.0,
        ),
        dll_loader=lambda _p: multi,
        sleep_fn=lambda _s: None,
    )

    # 1. Before Gakumas opens: stays on display 0 (Desktop)
    assert ctrl.connect() is True
    assert ctrl.display_id == 0
    f0 = ctrl.screencap()
    assert f0.shape == (900, 1600, 3)
    assert np.array_equal(f0, desktop_rgb)

    # 2. User opens Gakumas in Tab 2 -> MuMu allocates portrait display 1 (720x1600)
    game_rgb_1 = multi.set_display(1, 720, 1600, (245, 110, 155))
    multi.pkg_display_map[(b"com.bandainamcoent.idolmaster_gakuen", 0)] = 1

    f1 = ctrl.screencap()
    assert ctrl.display_id == 1
    assert "pkg:com.bandainamcoent.idolmaster_gakuen#0" in ctrl.display_source
    assert f1.shape == (1600, 720, 3)
    assert np.array_equal(f1, game_rgb_1)

    assert ctrl.click(360, 1200) is True
    last_down = [e for e in multi.events if e[0] == "down"][-1]
    assert last_down == ("down", 201, 1, 360, 1200)

    # 3. Tab 1 closes and Gakumas reopens on display 2 mid-session -> self-heals immediately
    multi.remove_display(1)
    game_rgb_2 = multi.set_display(2, 720, 1600, (120, 210, 250))
    multi.pkg_display_map[(b"com.bandainamcoent.idolmaster_gakuen", 0)] = 2

    f2 = ctrl.screencap()
    assert ctrl.display_id == 2
    assert np.array_equal(f2, game_rgb_2)

    # 4. Custom/modded package name (nemu_get_display_id returns -1) -> Tier 2 portrait VirtualDisplay probe
    multi.pkg_display_map.clear()
    multi.set_display(1, 1600, 900, (80, 80, 80))  # e.g. landscape browser tab on display 1
    ctrl.refresh_display_id(force=True)
    assert ctrl.display_id == 2
    assert ctrl.display_source == "probe:portrait-720x1600"

    # 5. Old MuMu quirk where app_keptlive=True yet nemu_get_display_id returned 0 -> still prefers portrait display 2
    multi.pkg_display_map[(b"com.bandainamcoent.idolmaster_gakuen", 0)] = 0
    ctrl._instance_app_keptlive = True
    ctrl.refresh_display_id(force=True)
    assert ctrl.display_id == 2

    ctrl.disconnect()

    # 6. Verify HifWorkbenchSession.capture_preview reports resolved display #2 in frame_source & logs
    multi.pkg_display_map[(b"com.bandainamcoent.idolmaster_gakuen", 0)] = 2
    orig_init = MuMuIpcController.__init__

    def _patched_init(self_ctrl, *a, **kw):
        kw.setdefault("dll_loader", lambda _p: multi)
        orig_init(self_ctrl, *a, **kw)

    monkeypatch.setattr(MuMuIpcController, "__init__", _patched_init)
    db = GakumasDB("gakumas_library.db")
    try:
        sess = HifWorkbenchSession(db=db, broadcast_fn=lambda *_a, **_kw: None)
        sess.run_config["mumu_path"] = str(tmp_path / "MuMu")
        sess.run_config["mumu_display_id"] = 0
        res = sess.capture_preview()
        assert res["ok"] is True
        assert res["display_id"] == 2
        assert sess.frame_source == "mumu-ipc://instance-0/display-2"
        assert any("display #2" in lg["message"] for lg in sess.logs)
    finally:
        db.close()

