"""Stage 3 Verification Suite for Native Windows Desktop App (`AutoGakumas.exe` + `demo/desktop_main.py`).

Verifies:
1. Windowless stdio safety (`sys.stdout = None`, `sys.stderr = None`) in `demo/desktop_main.py`,
   writing logs under `%LOCALAPPDATA%\\AutoGakumas\\logs\\` (or `--log-dir`) without creating `demo/state`.
2. `/api/desktop/health` payload (`ok`, `db_ok`, `rust_ppo_available`, `rust_ismcts_available`, `pid > 0`)
   and `X-Desktop-Token` / `?token=` auth enforcement (HTTP 403 on missing/wrong token).
3. `/api/desktop/open-path` strict allowlist (`dry_run=True`) & traversal rejection (`../`, `C:\\Windows`, `demo/state`).
4. `/api/desktop/stop-all` graceful stop response.
5. Frontend `index.html`, `app.js`, `hif_workbench.js`, `styles.css` desktop toolbar IDs & `/api/desktop/*` contract parity.
6. End-to-end native `AutoGakumas.exe --smoke-test` execution: exit code 0, healthy Rust PPO + SO-ISMCTS JSON report,
   and 0 orphan backend processes (`backend_pid` dead within 2 seconds of `.exe` exit).
"""

from __future__ import annotations

import ctypes
from html.parser import HTMLParser
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

import pytest

from demo.desktop_main import (
    _HANDLER_MARKER_ATTR,
    configure_windowless_io_and_logging,
    get_default_configs_dir,
    get_default_logs_dir,
)
from demo.env_bootstrap import check_environment, ensure_environment, get_configs_dir, get_logs_dir
from demo.web.server import create_web_server


REPO_ROOT = Path(__file__).resolve().parents[2]
DESKTOP_EXE = REPO_ROOT / "AutoGakumas.exe"
DESKTOP_TOKEN = "test-desktop-token-9f8e7d6c5b4a"


def _is_pid_alive(pid: int) -> bool:
    """Return True if a Windows process with `pid` is still active (`STILL_ACTIVE == 259`)."""
    if pid <= 0:
        return False
    if os.name == "nt":
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong(0)
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return False
            return int(exit_code.value) == STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _http_get(url: str, headers: dict | None = None):
    req = urllib.request.Request(url, headers=headers or {}, method="GET")
    with urllib.request.urlopen(req, timeout=10.0) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def _http_get_text(url: str):
    with urllib.request.urlopen(url, timeout=5.0) as resp:
        return resp.status, resp.read().decode("utf-8")


def _http_post(url: str, payload: dict, headers: dict | None = None):
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=hdrs,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10.0) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


@pytest.fixture(scope="module")
def desktop_server(tmp_path_factory):
    logs_dir = tmp_path_factory.mktemp("desktop_logs")
    configs_dir = tmp_path_factory.mktemp("desktop_configs")
    httpd, manager = create_web_server(
        host="127.0.0.1",
        port=0,
        auto_preview=False,
        desktop_token=DESKTOP_TOKEN,
        desktop_mode=True,
        logs_dir=logs_dir,
        configs_dir=configs_dir,
    )
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{port}"
    try:
        yield base_url, manager, logs_dir, configs_dir
    finally:
        manager.stop_all()
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=3.0)
        if hasattr(manager, "close"):
            manager.close()


# ---------------------------------------------------------------------------
# 1. Windowless stdio & logging safety (`sys.stdout = None`, `sys.stderr = None`)
# ---------------------------------------------------------------------------


def test_desktop_main_windowless_none_stdio_and_default_logs_dir(tmp_path, monkeypatch):
    """Verify default `<REPO_ROOT>/{logs,configs}` resolution, env overrides, and windowless None stdio safety."""
    monkeypatch.delenv("AUTOGAKUMAS_LOGS_DIR", raising=False)
    monkeypatch.delenv("AUTOGAKUMAS_CONFIGS_DIR", raising=False)
    assert get_default_logs_dir().resolve() == (REPO_ROOT / "logs").resolve()
    assert get_default_configs_dir().resolve() == (REPO_ROOT / "configs").resolve()

    override_logs = (tmp_path / "custom_logs").resolve()
    override_configs = (tmp_path / "custom_configs").resolve()
    monkeypatch.setenv("AUTOGAKUMAS_LOGS_DIR", str(override_logs))
    monkeypatch.setenv("AUTOGAKUMAS_CONFIGS_DIR", str(override_configs))
    assert get_logs_dir(create=False).resolve() == override_logs
    assert get_configs_dir(create=False).resolve() == override_configs

    orig_stdout = sys.stdout
    orig_stderr = sys.stderr
    root_logger = logging.getLogger()
    created_streams = []
    try:
        sys.stdout = None  # type: ignore[assignment]
        sys.stderr = None  # type: ignore[assignment]

        resolved = configure_windowless_io_and_logging(log_dir=None)
        assert resolved == override_logs
        assert sys.stdout is not None and sys.stderr is not None
        created_streams.extend([sys.stdout, sys.stderr])

        # Writing to stdout, stderr, and logging must NOT raise under None stdio
        print("autogakumas_windowless_stdout_probe")
        print("autogakumas_windowless_stderr_probe", file=sys.stderr)
        logging.getLogger("test.desktop.windowless").info("autogakumas_windowless_log_probe")
        sys.stdout.flush()
        sys.stderr.flush()

        log_file = override_logs / "backend.log"
        assert log_file.exists()
        content = log_file.read_text(encoding="utf-8")
        assert "autogakumas_windowless_stdout_probe" in content
        assert "autogakumas_windowless_stderr_probe" in content
        assert "autogakumas_windowless_log_probe" in content
    finally:
        sys.stdout = orig_stdout
        sys.stderr = orig_stderr
        for h in list(root_logger.handlers):
            if getattr(h, _HANDLER_MARKER_ATTR, False):
                root_logger.removeHandler(h)
                try:
                    h.close()
                except Exception:
                    pass
        for st in created_streams:
            try:
                st.close()
            except Exception:
                pass

    assert not (REPO_ROOT / "demo" / "state").exists()


def test_env_bootstrap_check_and_idempotent_ensure(tmp_path):
    """Verify check_environment and ensure_environment are healthy, idempotent, and write logs/env_setup.log."""
    logs_dir = tmp_path / "logs"
    configs_dir = tmp_path / "configs"

    st = check_environment(REPO_ROOT, log_dir=logs_dir, configs_dir=configs_dir)
    assert st["ready"] is True
    assert st["accelerated_ready"] is True
    assert st["rust_ppo_available"] is True
    assert st["rust_ismcts_available"] is True
    assert Path(st["logs_dir"]).resolve() == logs_dir.resolve()
    assert Path(st["configs_dir"]).resolve() == configs_dir.resolve()

    res = ensure_environment(REPO_ROOT, log_dir=logs_dir, configs_dir=configs_dir)
    assert res["ok"] is True
    assert res["ready"] is True
    assert res["accelerated_ready"] is True
    assert res["actions_taken"] == []
    assert Path(res["log_path"]).is_file()
    assert not (REPO_ROOT / "demo" / "state").exists()


# ---------------------------------------------------------------------------
# 2. `/api/desktop/health`, Token Auth, `/api/desktop/open-path`, `/api/desktop/stop-all`
# ---------------------------------------------------------------------------


def test_desktop_health_and_token_auth_enforcement(desktop_server):
    base_url, _, logs_dir, configs_dir = desktop_server
    auth_hdr = {"X-Desktop-Token": DESKTOP_TOKEN}

    # Missing or wrong token -> HTTP 403
    for bad_hdrs in ({}, {"X-Desktop-Token": "wrong-token"}):
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            _http_get(f"{base_url}/api/desktop/health", headers=bad_hdrs)
        assert exc_info.value.code == 403

    # Valid header token -> HTTP 200 with full contract
    st, data = _http_get(f"{base_url}/api/desktop/health", headers=auth_hdr)
    assert st == 200
    assert data["ok"] is True
    assert isinstance(data["pid"], int) and data["pid"] > 0
    assert data["db_ok"] is True
    assert data["rust_ppo_available"] is True
    assert data["rust_ismcts_available"] is True
    assert data["desktop_mode"] is True
    assert Path(data["logs_dir"]).resolve() == logs_dir.resolve()
    assert Path(data["configs_dir"]).resolve() == configs_dir.resolve()
    assert "python_version" in data and data["python_version"]
    assert "mumu_instances" in data

    # Valid query ?token= also accepted
    st_q, data_q = _http_get(f"{base_url}/api/desktop/health?token={DESKTOP_TOKEN}")
    assert st_q == 200 and data_q["ok"] is True

    # Environment status & idempotent setup endpoints
    st_env, env_data = _http_get(f"{base_url}/api/env/status")
    assert st_env == 200 and env_data["ready"] is True and env_data["accelerated_ready"] is True
    st_setup, setup_data = _http_post(f"{base_url}/api/env/setup", {})
    assert st_setup == 200 and setup_data["ok"] is True and setup_data["ready"] is True


def test_desktop_open_path_allowlist_and_traversal_rejection(desktop_server):
    base_url, _, logs_dir, configs_dir = desktop_server
    auth_hdr = {"X-Desktop-Token": DESKTOP_TOKEN}

    # Allowlisted targets with dry_run=True succeed cleanly without spawning explorer.exe
    for target in ("project_root", "logs", "configs", "cache"):
        st, res = _http_post(
            f"{base_url}/api/desktop/open-path",
            {"target": target, "dry_run": True},
            headers=auth_hdr,
        )
        assert st == 200 and res["ok"] is True
        assert res["dry_run"] is True
        assert res["path"]
        if target == "logs":
            assert Path(res["path"]).resolve() == logs_dir.resolve()
        elif target == "configs":
            assert Path(res["path"]).resolve() == configs_dir.resolve()

    # Path traversal, outside absolute paths, unknown targets, and demo/state must be rejected (HTTP 400/403)
    bad_payloads = [
        {"target": "debug_dir", "path": "../", "dry_run": True},
        {"target": "debug_dir", "path": "..\\..\\Windows", "dry_run": True},
        {"target": "debug_dir", "path": r"C:\Windows", "dry_run": True},
        {"target": "debug_dir", "path": "demo/state", "dry_run": True},
        {"target": "configs", "path": "../manifest.json", "dry_run": True},
        {"target": "unknown_target", "dry_run": True},
    ]
    for bad in bad_payloads:
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            _http_post(f"{base_url}/api/desktop/open-path", bad, headers=auth_hdr)
        assert exc_info.value.code in (400, 403), f"Expected 400/403 for {bad}, got {exc_info.value.code}"

    # Wrong token on POST /api/desktop/open-path -> HTTP 403
    with pytest.raises(urllib.error.HTTPError) as exc_tok:
        _http_post(f"{base_url}/api/desktop/open-path", {"target": "logs", "dry_run": True}, headers={"X-Desktop-Token": "bad"})
    assert exc_tok.value.code == 403


def test_desktop_stop_all_endpoint(desktop_server):
    base_url, _, _, _ = desktop_server
    auth_hdr = {"X-Desktop-Token": DESKTOP_TOKEN}

    with pytest.raises(urllib.error.HTTPError) as exc_tok:
        _http_post(f"{base_url}/api/desktop/stop-all", {}, headers={})
    assert exc_tok.value.code == 403

    st, res = _http_post(f"{base_url}/api/desktop/stop-all", {}, headers=auth_hdr)
    assert st == 200
    assert res["ok"] is True
    assert isinstance(res["stopped_hif"], bool)
    assert isinstance(res["stopped_instances"], int)


# ---------------------------------------------------------------------------
# 3. Frontend Desktop Toolbar DOM / JS / CSS & `/api/desktop/*` Contract Parity
# ---------------------------------------------------------------------------


def test_desktop_frontend_toolbar_dom_js_css_contract(desktop_server):
    base_url, _, _, _ = desktop_server

    h_st, html_text = _http_get_text(f"{base_url}/")
    a_st, app_js = _http_get_text(f"{base_url}/static/app.js")
    w_st, wb_js = _http_get_text(f"{base_url}/static/hif_workbench.js")
    c_st, css_text = _http_get_text(f"{base_url}/static/styles.css")
    assert h_st == 200 and a_st == 200 and w_st == 200 and c_st == 200

    class _IdParser(HTMLParser):
        def __init__(self):
            super().__init__()
            self.els = {}

        def handle_starttag(self, tag, attrs):
            am = dict(attrs)
            if am.get("id"):
                self.els[am["id"]] = (tag, am)

    parser = _IdParser()
    parser.feed(html_text)

    assert "desktop-toolbar" in parser.els
    assert "hidden" in parser.els["desktop-toolbar"][1], "#desktop-toolbar must be hidden by default in browser mode"
    for el_id in (
        "desktop-pill-mumu",
        "desktop-pill-rust-ppo",
        "desktop-pill-rust-ismcts",
        "btn-desktop-import-json",
        "btn-desktop-export-json",
        "btn-desktop-open-configs",
        "btn-desktop-open-logs",
        "btn-desktop-open-debug",
        "btn-hif-save-to-configs",
        "env-status-summary",
        "btn-repair-env",
    ):
        assert el_id in parser.els, f"Missing desktop toolbar/env element #{el_id} in index.html"

    for token in (
        "desktop-toolbar",
        "desktop-pill-mumu",
        "desktop-pill-rust-ppo",
        "desktop-pill-rust-ismcts",
        "btn-desktop-import-json",
        "btn-desktop-export-json",
        "btn-desktop-open-configs",
        "btn-desktop-open-logs",
        "btn-desktop-open-debug",
        "X-Desktop-Token",
        "/api/desktop/health",
        "/api/desktop/pick-json",
        "/api/desktop/save-json",
        "/api/desktop/open-path",
        "/api/env/status",
        "/api/env/setup",
    ):
        assert token in app_js, f"Missing desktop/env token {token!r} in app.js"

    assert "/api/desktop/save-json" in wb_js
    assert "/api/hif/save-config-file" in wb_js
    assert ".desktop-toolbar" in css_text and ".desktop-pill--ok" in css_text

    node_bin = shutil.which("node")
    if node_bin:
        for js_name in ("app.js", "hif_workbench.js"):
            proc = subprocess.run(
                [node_bin, "--check", str(REPO_ROOT / "demo" / "web" / "static" / js_name)],
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, f"node --check failed on {js_name}: {proc.stderr}"


# ---------------------------------------------------------------------------
# 4. End-to-End Native `AutoGakumas.exe --smoke-test` + Zero-Orphan Process Verification
# ---------------------------------------------------------------------------


def test_native_exe_smoke_test_and_zero_orphan_process(tmp_path):
    """Launch native AutoGakumas.exe --smoke-test, verify healthy JSON report, and confirm backend_pid exits <= 2s."""
    assert DESKTOP_EXE.exists(), f"AutoGakumas.exe missing at {DESKTOP_EXE}; run build_windows_portable.ps1 first"
    smoke_out = tmp_path / "desktop_smoke_report.json"

    t0 = time.perf_counter()
    proc = subprocess.run(
        [
            str(DESKTOP_EXE),
            "--smoke-test",
            "--smoke-out",
            str(smoke_out),
            "--python",
            sys.executable,
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    elapsed_s = time.perf_counter() - t0
    assert proc.returncode == 0, (
        f"AutoGakumas.exe --smoke-test failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert smoke_out.exists(), f"Smoke report JSON was not written to {smoke_out}"

    report = json.loads(smoke_out.read_text(encoding="utf-8"))
    assert report["ok"] is True
    assert isinstance(report["port"], int) and report["port"] > 0
    backend_pid = int(report["backend_pid"])
    assert backend_pid > 0

    health = report["health"]
    assert health["ok"] is True
    assert health["db_ok"] is True
    assert health["rust_ppo_available"] is True
    assert health["rust_ismcts_available"] is True
    assert Path(health["logs_dir"]).resolve() == (REPO_ROOT / "logs").resolve()
    assert Path(health["configs_dir"]).resolve() == (REPO_ROOT / "configs").resolve()
    assert int(health["pid"]) == backend_pid

    # Confirm Win32 Job Object + stop-all left ZERO orphan backend processes within 2 seconds
    deadline = time.perf_counter() + 2.0
    alive = _is_pid_alive(backend_pid)
    while alive and time.perf_counter() < deadline:
        time.sleep(0.05)
        alive = _is_pid_alive(backend_pid)
    assert not alive, f"Orphan backend process pid={backend_pid} still alive 2s after AutoGakumas.exe exited!"

    assert not (REPO_ROOT / "demo" / "state").exists()
    print(
        f"\n[SMOKE AutoGakumas.exe] rc=0 elapsed={elapsed_s:.2f}s port={report['port']} "
        f"backend_pid={backend_pid} orphan_alive={alive} "
        f"rust_ppo={health['rust_ppo_available']} rust_ismcts={health['rust_ismcts_available']}"
    )
