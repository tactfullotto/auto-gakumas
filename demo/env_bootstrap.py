"""
Automatic Runtime Environment Bootstrapper & Directory Resolver for AutoGakumas.

Uses 100% Python standard library so it can run safely on a bare Python 3.10+
installation before third-party packages are installed.

Key responsibilities:
1. Resolve dedicated subfolders under the application root:
   - Runtime logs: `<app_root>/logs/` (override: `AUTOGAKUMAS_LOGS_DIR`, fallback: `%LOCALAPPDATA%\\AutoGakumas\\logs`)
   - Config files: `<app_root>/configs/` (override: `AUTOGAKUMAS_CONFIGS_DIR`, fallback: `%LOCALAPPDATA%\\AutoGakumas\\configs`)
   - Never creates or touches `demo/state/`.
2. Inspect runtime environment (`check_environment`):
   - Python interpreter version & venv status
   - Required runtime pip packages (`pydantic`, `numpy`, `Pillow`, `opencv-python`, `rich`, `maafw`)
   - Native Rust PyO3 accelerator (`gakumas_sim_rs`: `train_ppo_from_ir`, `RustBattleEnv`, `RustISMCTSSearcher`)
   - Compatible prebuilt `.whl` files under `<app_root>/wheels/` and `<app_root>/rust_sim/target/wheels/`
   - Windows host capabilities (`Edge WebView2 Runtime`, `cargo`, `logs/` & `configs/` writability)
3. Automatically configure / repair missing components (`ensure_environment`):
   - Idempotent & Windows-safe: never force-reinstalls already-loaded `.pyd` extensions in-process.
   - Automatic PyPI mirror fallback (default PyPI -> Tsinghua TUNA -> Aliyun) for pip installs.
   - Installs matching prebuilt `gakumas_sim_rs-*.whl` if available, or compiles via `maturin` if `cargo` is available.
   - Logs all actions with timestamps to `<logs_dir>/env_setup.log`.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import importlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import unicodedata

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RUNTIME_REQUIREMENTS: Tuple[Tuple[str, str], ...] = (
    ("pydantic", "pydantic>=2.0.0"),
    ("numpy", "numpy>=1.24.0"),
    ("PIL", "Pillow>=10.0.0"),
    ("cv2", "opencv-python>=4.8.0"),
    ("rich", "rich>=13.0.0"),
    ("maa", "maafw>=5.0.0"),
)

DEV_REQUIREMENTS: Tuple[Tuple[str, str], ...] = (
    ("pytest", "pytest>=8.0.0"),
)

PYPI_FALLBACK_MIRRORS: Tuple[Tuple[str, str], ...] = (
    ("https://pypi.tuna.tsinghua.edu.cn/simple", "pypi.tuna.tsinghua.edu.cn"),
    ("https://mirrors.aliyun.com/pypi/simple/", "mirrors.aliyun.com"),
)

_WEBVIEW2_GUID = "{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"


def _creation_flags() -> int:
    if sys.platform == "win32":
        return int(getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000))
    return 0


def _sanitize_path_str(raw: Optional[str | Path]) -> str:
    """Strip invisible Unicode format/control chars (e.g. U+202A LRE, U+FEFF BOM) and wrapping quotes."""
    if raw is None:
        return ""
    cleaned = "".join(ch for ch in str(raw) if unicodedata.category(ch) not in ("Cf", "Cc"))
    return cleaned.strip().strip('"').strip("'").strip()


def _fallback_appdata_subdir(subdir: str) -> Path:
    local_app_data = _sanitize_path_str(os.environ.get("LOCALAPPDATA", ""))
    if local_app_data:
        return (Path(local_app_data) / "AutoGakumas" / subdir).resolve()
    user_profile = _sanitize_path_str(os.environ.get("USERPROFILE", ""))
    if user_profile:
        return (Path(user_profile) / "AppData" / "Local" / "AutoGakumas" / subdir).resolve()
    return (Path(tempfile.gettempdir()) / "AutoGakumas" / subdir).resolve()


def _is_dir_writable(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / f".write_probe_{os.getpid()}"
        probe.write_text("ok", encoding="utf-8")
        try:
            probe.unlink()
        except OSError:
            pass
        return True
    except OSError:
        return False


def get_logs_dir(
    override: Optional[str | Path] = None,
    *,
    app_root: Optional[str | Path] = None,
    create: bool = True,
) -> Path:
    """Return the dedicated runtime logs directory (`<app_root>/logs` by default)."""
    clean_override = _sanitize_path_str(override)
    if clean_override:
        resolved = Path(clean_override).expanduser().resolve()
        if create:
            resolved.mkdir(parents=True, exist_ok=True)
        return resolved

    env_override = _sanitize_path_str(os.environ.get("AUTOGAKUMAS_LOGS_DIR", ""))
    if env_override:
        resolved = Path(env_override).expanduser().resolve()
        if create:
            resolved.mkdir(parents=True, exist_ok=True)
        return resolved

    clean_root = _sanitize_path_str(app_root)
    base_root = Path(clean_root).resolve() if clean_root else PROJECT_ROOT.resolve()
    primary = (base_root / "logs").resolve()
    if create:
        if _is_dir_writable(primary):
            return primary
        fallback = _fallback_appdata_subdir("logs")
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback
    return primary


def get_configs_dir(
    override: Optional[str | Path] = None,
    *,
    app_root: Optional[str | Path] = None,
    create: bool = True,
) -> Path:
    """Return the dedicated configuration files directory (`<app_root>/configs` by default)."""
    clean_override = _sanitize_path_str(override)
    if clean_override:
        resolved = Path(clean_override).expanduser().resolve()
        if create:
            resolved.mkdir(parents=True, exist_ok=True)
        return resolved

    env_override = _sanitize_path_str(os.environ.get("AUTOGAKUMAS_CONFIGS_DIR", ""))
    if env_override:
        resolved = Path(env_override).expanduser().resolve()
        if create:
            resolved.mkdir(parents=True, exist_ok=True)
        return resolved

    clean_root = _sanitize_path_str(app_root)
    base_root = Path(clean_root).resolve() if clean_root else PROJECT_ROOT.resolve()
    primary = (base_root / "configs").resolve()
    if create:
        if _is_dir_writable(primary):
            return primary
        fallback = _fallback_appdata_subdir("configs")
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback
    return primary


def _current_abi_tag() -> str:
    return f"cp{sys.version_info.major}{sys.version_info.minor}"


def _is_externally_managed(in_venv: bool) -> bool:
    """Return True if the active interpreter carries a PEP 668 EXTERNALLY-MANAGED marker."""
    if in_venv:
        return False
    try:
        stdlib_dir = sysconfig.get_path("stdlib")
        if stdlib_dir and (Path(stdlib_dir) / "EXTERNALLY-MANAGED").is_file():
            return True
    except Exception:
        pass
    for cand in (
        Path(sys.prefix) / "EXTERNALLY-MANAGED",
        Path(sys.prefix) / "Lib" / "EXTERNALLY-MANAGED",
    ):
        if cand.is_file():
            return True
    return False


def _is_pep668_error(output: str) -> bool:
    low = (output or "").lower()
    return "externally-managed-environment" in low or "externally managed" in low


def _find_cargo_exe() -> Optional[str]:
    found = shutil.which("cargo")
    if found:
        return found
    user_profile = os.environ.get("USERPROFILE", "").strip()
    if user_profile:
        cand = Path(user_profile) / ".cargo" / "bin" / "cargo.exe"
        if cand.is_file():
            return str(cand)
    return None


def _check_webview2_installed() -> Tuple[bool, str]:
    if sys.platform != "win32":
        return False, ""
    try:
        import winreg  # stdlib on Windows

        reg_locations = (
            (winreg.HKEY_LOCAL_MACHINE, rf"SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{_WEBVIEW2_GUID}"),
            (winreg.HKEY_LOCAL_MACHINE, rf"SOFTWARE\Microsoft\EdgeUpdate\Clients\{_WEBVIEW2_GUID}"),
            (winreg.HKEY_CURRENT_USER, rf"Software\Microsoft\EdgeUpdate\Clients\{_WEBVIEW2_GUID}"),
        )
        for root_key, subkey in reg_locations:
            try:
                with winreg.OpenKey(root_key, subkey) as k:
                    pv, _ = winreg.QueryValueEx(k, "pv")
                    pv_str = str(pv or "").strip()
                    if pv_str and pv_str != "0.0.0.0":
                        return True, pv_str
            except OSError:
                continue
    except Exception:
        pass

    program_files_x86 = os.environ.get("ProgramFiles(x86)", "").strip()
    if program_files_x86:
        wv2_dir = Path(program_files_x86) / "Microsoft" / "EdgeWebView" / "Application"
        if wv2_dir.is_dir():
            return True, "installed"
    return False, ""


def _extract_wheel_version(wheel_path: Path) -> str:
    """Extract PEP 427 version segment from a wheel filename (e.g. `gakumas_sim_rs-0.1.2-...whl`)."""
    parts = wheel_path.name.split("-")
    if len(parts) >= 3:
        return parts[1].strip()
    return ""


def _parse_version_tuple(ver: str) -> Tuple[int, ...]:
    """Parse leading numeric dot-separated version segments (e.g. `0.1.2` -> `(0, 1, 2)`)."""
    out: List[int] = []
    for seg in str(ver or "").strip().split("."):
        digits = ""
        for ch in seg:
            if ch.isdigit():
                digits += ch
            else:
                break
        if not digits:
            break
        out.append(int(digits))
    return tuple(out)


def _installed_rust_dist_version() -> str:
    """Read installed `gakumas_sim_rs` distribution version without importing the `.pyd`."""
    try:
        return str(importlib.metadata.version("gakumas_sim_rs") or "").strip()
    except Exception:
        return ""


def find_compatible_rust_wheels(app_root: Optional[str | Path] = None) -> List[Path]:
    """Return compatible prebuilt `gakumas_sim_rs-*.whl` paths sorted highest-version then newest-first."""
    clean_root = _sanitize_path_str(app_root)
    base_root = Path(clean_root).resolve() if clean_root else PROJECT_ROOT.resolve()
    abi_tag = _current_abi_tag().lower()
    plat_tag = "win_amd64" if (sys.platform == "win32" and platform.machine().lower() in ("amd64", "x86_64")) else ""

    search_dirs = [
        base_root / "wheels",
        base_root / "rust_sim" / "target" / "wheels",
    ]
    matches: List[Path] = []
    seen: set[Path] = set()
    for d in search_dirs:
        if not d.is_dir():
            continue
        for whl in d.glob("gakumas_sim_rs-*.whl"):
            if not whl.is_file():
                continue
            name_l = whl.name.lower()
            if plat_tag and plat_tag not in name_l:
                continue
            if abi_tag not in name_l and "abi3" not in name_l:
                continue
            resolved = whl.resolve()
            if resolved not in seen:
                seen.add(resolved)
                matches.append(resolved)
    matches.sort(
        key=lambda p: (_parse_version_tuple(_extract_wheel_version(p)), p.stat().st_mtime, p.name),
        reverse=True,
    )
    return matches


def _probe_rust_extension() -> Dict[str, Any]:
    try:
        mod = importlib.import_module("gakumas_sim_rs")
        ppo_ok = hasattr(mod, "train_ppo_from_ir") and hasattr(mod, "RustBattleEnv")
        ismcts_ok = hasattr(mod, "RustISMCTSSearcher")
        ver = str(getattr(mod, "__version__", "") or _installed_rust_dist_version() or "").strip()
        return {
            "installed": True,
            "ppo_available": bool(ppo_ok),
            "ismcts_available": bool(ismcts_ok),
            "version": ver,
            "module_file": str(getattr(mod, "__file__", "") or ""),
            "error": "",
        }
    except Exception as exc:
        return {
            "installed": False,
            "ppo_available": False,
            "ismcts_available": False,
            "version": "",
            "module_file": "",
            "error": str(exc),
        }


def _probe_rust_extension_subprocess() -> Dict[str, Any]:
    """Probe `gakumas_sim_rs` in a short-lived child process so Windows never locks `.pyd` in-process."""
    probe_code = (
        "import importlib.metadata as m, json\n"
        "try:\n"
        "    import gakumas_sim_rs as mod\n"
        "    try:\n"
        "        dist_v = m.version('gakumas_sim_rs')\n"
        "    except Exception:\n"
        "        dist_v = ''\n"
        "    print(json.dumps({\n"
        "        'installed': True,\n"
        "        'ppo_available': bool(hasattr(mod, 'train_ppo_from_ir') and hasattr(mod, 'RustBattleEnv')),\n"
        "        'ismcts_available': bool(hasattr(mod, 'RustISMCTSSearcher')),\n"
        "        'version': str(getattr(mod, '__version__', '') or dist_v or '').strip(),\n"
        "        'module_file': str(getattr(mod, '__file__', '') or ''),\n"
        "        'error': '',\n"
        "    }))\n"
        "except Exception as exc:\n"
        "    print(json.dumps({\n"
        "        'installed': False,\n"
        "        'ppo_available': False,\n"
        "        'ismcts_available': False,\n"
        "        'version': '',\n"
        "        'module_file': '',\n"
        "        'error': str(exc),\n"
        "    }))\n"
    )
    try:
        rc, out = _run_subprocess([sys.executable, "-c", probe_code], timeout=20)
        if rc == 0 and out:
            for line in reversed(out.splitlines()):
                line = line.strip()
                if line.startswith("{") and line.endswith("}"):
                    parsed = json.loads(line)
                    if isinstance(parsed, dict) and "installed" in parsed:
                        return parsed
    except Exception as exc:
        return {
            "installed": False,
            "ppo_available": False,
            "ismcts_available": False,
            "version": "",
            "module_file": "",
            "error": str(exc),
        }
    return {
        "installed": False,
        "ppo_available": False,
        "ismcts_available": False,
        "version": "",
        "module_file": "",
        "error": "subprocess probe failed",
    }


def check_environment(
    app_root: Optional[str | Path] = None,
    *,
    log_dir: Optional[str | Path] = None,
    configs_dir: Optional[str | Path] = None,
    _subprocess_probe: bool = False,
) -> Dict[str, Any]:
    """Inspect Python, runtime packages, Rust acceleration, WebView2, and logs/configs paths."""
    clean_root = _sanitize_path_str(app_root)
    base_root = Path(clean_root).resolve() if clean_root else PROJECT_ROOT.resolve()
    resolved_logs = get_logs_dir(log_dir, app_root=base_root, create=False)
    resolved_configs = get_configs_dir(configs_dir, app_root=base_root, create=False)

    python_ok = sys.version_info >= (3, 10)
    in_venv = bool(
        getattr(sys, "base_prefix", sys.prefix) != sys.prefix
        or hasattr(sys, "real_prefix")
    )
    externally_managed = _is_externally_managed(in_venv)
    local_venv_py = base_root / ".venv" / "Scripts" / "python.exe"
    bundled_py = base_root / "runtime" / "python" / "python.exe"

    packages: Dict[str, Dict[str, Any]] = {}
    missing_packages: List[str] = []
    missing_pip_specs: List[str] = []
    for mod_name, pip_spec in RUNTIME_REQUIREMENTS:
        spec = importlib.util.find_spec(mod_name)
        ok = spec is not None
        packages[mod_name] = {"installed": ok, "spec": pip_spec}
        if not ok:
            missing_packages.append(mod_name)
            missing_pip_specs.append(pip_spec)

    dev_packages: Dict[str, Dict[str, Any]] = {}
    for mod_name, pip_spec in DEV_REQUIREMENTS:
        dev_packages[mod_name] = {
            "installed": importlib.util.find_spec(mod_name) is not None,
            "spec": pip_spec,
        }

    if _subprocess_probe and "gakumas_sim_rs" not in sys.modules:
        rust_info = _probe_rust_extension_subprocess()
    else:
        rust_info = _probe_rust_extension()
    wheels = find_compatible_rust_wheels(base_root)
    cargo_exe = _find_cargo_exe()
    webview2_ok, webview2_ver = _check_webview2_installed()

    bundled_wheel_version = _extract_wheel_version(wheels[0]) if wheels else ""
    installed_rust_version = (
        str(rust_info.get("version") or _installed_rust_dist_version() or "").strip()
        if rust_info.get("installed")
        else ""
    )
    rust_wheel_outdated = bool(
        rust_info.get("installed")
        and bundled_wheel_version
        and installed_rust_version
        and _parse_version_tuple(installed_rust_version) < _parse_version_tuple(bundled_wheel_version)
    )

    ready = bool(python_ok and not missing_packages)
    accelerated_ready = bool(
        ready
        and rust_info["ppo_available"]
        and rust_info["ismcts_available"]
        and not rust_wheel_outdated
    )

    warnings: List[str] = []
    if sys.version_info < (3, 12):
        warnings.append(
            f"当前 Python 版本为 {platform.python_version()}，推荐使用 CPython 3.12+ 以获得完整语法与 Rust 预编译包兼容。"
        )
    if not rust_info["ppo_available"] or not rust_info["ismcts_available"]:
        if wheels:
            warnings.append(f"Rust 原生加速模块未安装，可从本地预编译 wheel 自动安装 ({wheels[0].name})。")
        elif cargo_exe:
            warnings.append("Rust 原生加速模块未安装，检测到本机 cargo，可自动编译安装。")
        else:
            warnings.append("Rust 原生加速模块未安装，当前将回退至纯 Python 引擎。")
    elif rust_wheel_outdated and wheels:
        warnings.append(
            f"检测到新版 Rust 加速模块 wheel ({wheels[0].name})，当前已安装版本为 {installed_rust_version}，可自动升级。"
        )
    if externally_managed and (not ready or not accelerated_ready):
        warnings.append(
            "当前 Python 环境受 PEP 668 外部管理保护 (EXTERNALLY-MANAGED)，请通过 setup_env.bat / scripts/setup_env.ps1 自动创建隔离 .venv 虚拟环境。"
        )
    if sys.platform == "win32" and not webview2_ok:
        warnings.append("未检测到 Microsoft Edge WebView2 Runtime，桌面端窗口需要安装 WebView2。")

    return {
        "ok": ready,
        "ready": ready,
        "accelerated_ready": accelerated_ready,
        "app_root": str(base_root),
        "python_exe": sys.executable,
        "python_version": platform.python_version(),
        "python_ok": python_ok,
        "abi_tag": _current_abi_tag(),
        "in_venv": in_venv,
        "externally_managed": externally_managed,
        "local_venv_exists": local_venv_py.is_file(),
        "local_venv_python": str(local_venv_py),
        "bundled_python_exists": bundled_py.is_file(),
        "packages": packages,
        "dev_packages": dev_packages,
        "missing_packages": missing_packages,
        "missing_pip_specs": missing_pip_specs,
        "rust_ppo_available": rust_info["ppo_available"],
        "rust_ismcts_available": rust_info["ismcts_available"],
        "rust_version": installed_rust_version,
        "bundled_wheel_version": bundled_wheel_version,
        "rust_wheel_outdated": rust_wheel_outdated,
        "rust_extension": rust_info,
        "compatible_wheels": [str(w) for w in wheels],
        "cargo_available": bool(cargo_exe),
        "cargo_exe": cargo_exe or "",
        "webview2_installed": webview2_ok,
        "webview2_version": webview2_ver,
        "logs_dir": str(resolved_logs),
        "logs_dir_writable": _is_dir_writable(resolved_logs),
        "configs_dir": str(resolved_configs),
        "configs_dir_writable": _is_dir_writable(resolved_configs),
        "warnings": warnings,
    }


def _append_setup_log(log_file: Path, message: str, callback: Optional[Callable[[str], None]] = None) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"{ts} [env_bootstrap] {message}"
    try:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with open(log_file, "a", encoding="utf-8", errors="replace") as fh:
            fh.write(line + "\n")
    except OSError:
        pass
    if callback is not None:
        try:
            callback(message)
        except Exception:
            pass


def _run_subprocess(
    cmd: Sequence[str],
    *,
    cwd: Optional[Path] = None,
    env: Optional[Dict[str, str]] = None,
    timeout: int = 300,
) -> Tuple[int, str]:
    proc = subprocess.run(
        list(cmd),
        cwd=str(cwd) if cwd else None,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        creationflags=_creation_flags(),
        check=False,
    )
    combined = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
    return int(proc.returncode), combined


def _pip_subprocess_env(*, bypass_proxy: bool = False) -> Dict[str, str]:
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    env["PIP_NO_INPUT"] = "1"
    # Prevent user-level PIP_USER / PIP_REQUIRE_VIRTUALENV from breaking venv or wheel installs
    for k in list(env.keys()):
        if k.upper() in ("PIP_USER", "PIP_REQUIRE_VIRTUALENV"):
            env.pop(k, None)
    if bypass_proxy:
        for k in list(env.keys()):
            if k.upper() in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "PIP_PROXY"):
                env.pop(k, None)
        env["NO_PROXY"] = "*"
        env["no_proxy"] = "*"
    return env


def _is_proxy_or_pip_config_error(output: str) -> bool:
    low = (output or "").lower()
    markers = (
        "proxyerror",
        "cannot connect to proxy",
        "can not perform a '--user' install",
        "configuration file could not be loaded",
        "unicodedecodeerror",
        "require-virtualenv",
    )
    return any(m in low for m in markers)


def _pip_install_with_mirrors(
    pip_args: Sequence[str],
    *,
    cwd: Path,
    log_file: Path,
    callback: Optional[Callable[[str], None]] = None,
    break_system_packages: bool = False,
) -> Tuple[bool, str]:
    extra_flags = ["--break-system-packages"] if break_system_packages else []
    base_cmd = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--no-input",
        "--disable-pip-version-check",
        "--timeout",
        "25",
        "--retries",
        "2",
        *extra_flags,
        *pip_args,
    ]
    _append_setup_log(log_file, f"Running: {' '.join(base_cmd)}", callback)
    rc, out = _run_subprocess(base_cmd, cwd=cwd, env=_pip_subprocess_env(bypass_proxy=False), timeout=360)
    if rc == 0:
        return True, out
    if _is_pep668_error(out) and not break_system_packages:
        return False, out

    last_out = out
    direct_isolated = _is_proxy_or_pip_config_error(out)
    for index_url, trusted_host in PYPI_FALLBACK_MIRRORS:
        iso_flags = ["--isolated"] if direct_isolated else []
        mirror_cmd = [
            sys.executable,
            "-m",
            "pip",
            "install",
            *iso_flags,
            "--no-input",
            "--disable-pip-version-check",
            "--timeout",
            "30",
            "--retries",
            "2",
            "-i",
            index_url,
            "--trusted-host",
            trusted_host,
            *extra_flags,
            *pip_args,
        ]
        mode_note = " (direct isolated, bypassing proxy/pip.ini)" if direct_isolated else ""
        _append_setup_log(
            log_file,
            f"Default PyPI failed (rc={rc}); retrying mirror {trusted_host}{mode_note}...",
            callback,
        )
        rc, out = _run_subprocess(
            mirror_cmd,
            cwd=cwd,
            env=_pip_subprocess_env(bypass_proxy=direct_isolated),
            timeout=360,
        )
        if rc == 0:
            return True, out
        last_out = out
        if not direct_isolated and _is_proxy_or_pip_config_error(out):
            direct_isolated = True

    if not direct_isolated and PYPI_FALLBACK_MIRRORS:
        index_url, trusted_host = PYPI_FALLBACK_MIRRORS[0]
        direct_cmd = [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--isolated",
            "--no-input",
            "--disable-pip-version-check",
            "--timeout",
            "30",
            "--retries",
            "2",
            "-i",
            index_url,
            "--trusted-host",
            trusted_host,
            *extra_flags,
            *pip_args,
        ]
        _append_setup_log(
            log_file,
            f"Mirrors failed; retrying {trusted_host} in direct isolated mode (NO_PROXY=*)...",
            callback,
        )
        rc, out = _run_subprocess(
            direct_cmd,
            cwd=cwd,
            env=_pip_subprocess_env(bypass_proxy=True),
            timeout=360,
        )
        if rc == 0:
            return True, out
        last_out = out

    return False, last_out


def ensure_environment(
    app_root: Optional[str | Path] = None,
    *,
    log_dir: Optional[str | Path] = None,
    configs_dir: Optional[str | Path] = None,
    force_reinstall_wheel: bool = False,
    break_system_packages: bool = False,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """
    Idempotently verify & auto-configure Python runtime dependencies, Rust wheel,
    and dedicated `logs/` + `configs/` subfolders.

    Windows safety: never reinstalls an already-loaded `gakumas_sim_rs` `.pyd`
    in-process unless `force_reinstall_wheel=True` is explicitly requested offline.
    """
    clean_root = _sanitize_path_str(app_root)
    base_root = Path(clean_root).resolve() if clean_root else PROJECT_ROOT.resolve()
    resolved_logs = get_logs_dir(log_dir, app_root=base_root, create=True)
    resolved_configs = get_configs_dir(configs_dir, app_root=base_root, create=True)
    setup_log = resolved_logs / "env_setup.log"

    actions_taken: List[str] = []
    errors: List[str] = []

    _append_setup_log(
        setup_log,
        f"Environment check started (python={sys.executable}, version={platform.python_version()}, "
        f"logs={resolved_logs}, configs={resolved_configs})",
        progress_callback,
    )

    pyd_loaded_in_caller = "gakumas_sim_rs" in sys.modules
    status = check_environment(
        base_root,
        log_dir=resolved_logs,
        configs_dir=resolved_configs,
        _subprocess_probe=not pyd_loaded_in_caller,
    )
    if not status["python_ok"]:
        msg = f"Python 版本过低 ({status['python_version']})，需要 Python 3.10+（推荐 3.12）。"
        errors.append(msg)
        _append_setup_log(setup_log, f"ERROR: {msg}", progress_callback)
        return {
            "ok": False,
            "ready": False,
            "accelerated_ready": False,
            "actions_taken": actions_taken,
            "errors": errors,
            "log_path": str(setup_log),
            "status": status,
        }

    extra_pip_flags = ["--break-system-packages"] if break_system_packages else []
    missing_specs: List[str] = list(status["missing_pip_specs"])
    need_rust = (not (status["rust_ppo_available"] and status["rust_ismcts_available"])) or (
        (bool(status.get("rust_wheel_outdated")) or force_reinstall_wheel) and not pyd_loaded_in_caller
    )
    wheels_for_rust = find_compatible_rust_wheels(base_root) if need_rust else []
    rust_manifest = base_root / "rust_sim" / "Cargo.toml"
    cargo_exe = _find_cargo_exe() if need_rust else None
    need_pip = bool(missing_specs or (need_rust and (bool(wheels_for_rust) or bool(cargo_exe and rust_manifest.is_file()))))

    if need_pip and importlib.util.find_spec("pip") is None:
        _append_setup_log(setup_log, "pip not found; bootstrapping via ensurepip...", progress_callback)
        rc_ep, out_ep = _run_subprocess(
            [sys.executable, "-m", "ensurepip", "--upgrade"],
            cwd=base_root,
            env=_pip_subprocess_env(bypass_proxy=True),
            timeout=180,
        )
        if rc_ep == 0:
            actions_taken.append("ensurepip")
        else:
            errors.append(f"ensurepip failed: {out_ep[-400:]}")
            _append_setup_log(setup_log, f"ERROR: ensurepip failed: {out_ep[-400:]}", progress_callback)

    # 1. Install any missing runtime pip packages (never touches already-installed packages)
    if missing_specs and not errors:
        ok_pip, out_pip = _pip_install_with_mirrors(
            missing_specs,
            cwd=base_root,
            log_file=setup_log,
            callback=progress_callback,
            break_system_packages=break_system_packages,
        )
        if ok_pip:
            actions_taken.append(f"pip_install({','.join(status['missing_packages'])})")
            _append_setup_log(setup_log, f"Installed missing packages: {missing_specs}", progress_callback)
        else:
            err_tail = out_pip[-600:] if out_pip else "unknown pip error"
            if _is_pep668_error(out_pip) and not break_system_packages:
                err_tail = (
                    f"{err_tail}\nHint: Detected PEP 668 externally-managed Python (e.g. uv). "
                    "Run scripts/setup_env.ps1 (or setup_env.bat) to provision an isolated .venv automatically, "
                    "or pass --break-system-packages."
                )
            errors.append(f"pip install failed: {err_tail}")
            _append_setup_log(setup_log, f"ERROR: pip install failed: {err_tail}", progress_callback)

    # 2. Ensure Rust native accelerator (`gakumas_sim_rs`) ONLY when missing (or explicitly forced offline)
    if need_rust and not errors:
        wheels = wheels_for_rust
        installed_rust = False
        if wheels:
            target_whl = wheels[0]
            _append_setup_log(setup_log, f"Installing prebuilt Rust wheel: {target_whl.name}", progress_callback)
            rc_w, out_w = _run_subprocess(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "--isolated",
                    "--no-input",
                    "--no-deps",
                    "--force-reinstall",
                    *extra_pip_flags,
                    str(target_whl),
                ],
                cwd=base_root,
                env=_pip_subprocess_env(bypass_proxy=True),
                timeout=180,
            )
            if rc_w == 0:
                actions_taken.append(f"install_wheel({target_whl.name})")
                installed_rust = True
            else:
                err_tail = out_w[-500:] if out_w else "wheel install failed"
                if _is_pep668_error(out_w) and not break_system_packages:
                    err_tail = (
                        f"{err_tail}\nHint: Detected PEP 668 externally-managed Python (e.g. uv). "
                        "Run scripts/setup_env.ps1 (or setup_env.bat) to provision an isolated .venv automatically, "
                        "or pass --break-system-packages."
                    )
                errors.append(f"Rust wheel install failed: {err_tail}")
                _append_setup_log(setup_log, f"WARN: Rust wheel install failed: {err_tail}", progress_callback)

        if not installed_rust and cargo_exe and rust_manifest.is_file():
            if importlib.util.find_spec("maturin") is None:
                _append_setup_log(setup_log, "Installing maturin for Rust extension build...", progress_callback)
                ok_mat, out_mat = _pip_install_with_mirrors(
                    ["maturin>=1.7"],
                    cwd=base_root,
                    log_file=setup_log,
                    callback=progress_callback,
                    break_system_packages=break_system_packages,
                )
                if ok_mat:
                    actions_taken.append("pip_install(maturin)")
                else:
                    _append_setup_log(setup_log, f"WARN: maturin install failed: {out_mat[-400:]}", progress_callback)

            if importlib.util.find_spec("maturin") is not None:
                wheels_dir = base_root / "wheels"
                wheels_dir.mkdir(parents=True, exist_ok=True)
                env_cargo = dict(os.environ)
                cargo_bin = str(Path(cargo_exe).parent)
                if cargo_bin not in env_cargo.get("PATH", ""):
                    env_cargo["PATH"] = f"{cargo_bin}{os.pathsep}{env_cargo.get('PATH', '')}"
                _append_setup_log(setup_log, "Building gakumas_sim_rs release wheel via maturin...", progress_callback)
                rc_b, out_b = _run_subprocess(
                    [
                        sys.executable,
                        "-m",
                        "maturin",
                        "build",
                        "--release",
                        "-i",
                        sys.executable,
                        "--out",
                        str(wheels_dir),
                    ],
                    cwd=base_root / "rust_sim",
                    env=env_cargo,
                    timeout=600,
                )
                if rc_b == 0:
                    new_wheels = find_compatible_rust_wheels(base_root)
                    if new_wheels:
                        rc_i, out_i = _run_subprocess(
                            [
                                sys.executable,
                                "-m",
                                "pip",
                                "install",
                                "--isolated",
                                "--no-input",
                                "--no-deps",
                                "--force-reinstall",
                                *extra_pip_flags,
                                str(new_wheels[0]),
                            ],
                            cwd=base_root,
                            env=_pip_subprocess_env(bypass_proxy=True),
                            timeout=180,
                        )
                        if rc_i == 0:
                            actions_taken.append(f"build_and_install_wheel({new_wheels[0].name})")
                        else:
                            errors.append(f"Built wheel install failed: {out_i[-400:]}")
                            _append_setup_log(setup_log, f"WARN: built wheel install failed: {out_i[-400:]}", progress_callback)
                else:
                    _append_setup_log(setup_log, f"WARN: maturin build failed: {out_b[-500:]}", progress_callback)

    importlib.invalidate_caches()
    final_status = check_environment(base_root, log_dir=resolved_logs, configs_dir=resolved_configs)
    ok_overall = bool(final_status["ready"] and not errors)

    if errors:
        _append_setup_log(
            setup_log,
            f"ERROR: Environment setup failed (errors={len(errors)}, actions={actions_taken}, "
            f"ready={final_status['ready']}, accelerated={final_status['accelerated_ready']}).",
            progress_callback,
        )
    elif not actions_taken:
        _append_setup_log(
            setup_log,
            f"Environment already healthy (ready={final_status['ready']}, accelerated={final_status['accelerated_ready']}).",
            progress_callback,
        )
    else:
        _append_setup_log(
            setup_log,
            f"Environment setup finished: actions={actions_taken}, ready={final_status['ready']}, "
            f"accelerated={final_status['accelerated_ready']}",
            progress_callback,
        )

    return {
        "ok": ok_overall,
        "ready": bool(final_status["ready"]),
        "accelerated_ready": bool(final_status["accelerated_ready"]),
        "actions_taken": actions_taken,
        "errors": errors,
        "log_path": str(setup_log),
        "status": final_status,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="demo.env_bootstrap",
        description="AutoGakumas automatic runtime environment checker & provisioner",
    )
    parser.add_argument("--check", action="store_true", help="Check runtime environment status without installing")
    parser.add_argument(
        "--require-accelerated",
        action="store_true",
        help="With --check, require gakumas_sim_rs Rust acceleration in addition to base Python packages",
    )
    parser.add_argument("--setup", "--repair", dest="setup", action="store_true", help="Install missing runtime deps and Rust wheel")
    parser.add_argument("--force-wheel", action="store_true", help="Force reinstall compatible gakumas_sim_rs wheel (offline CLI only)")
    parser.add_argument(
        "--break-system-packages",
        action="store_true",
        help="Forward --break-system-packages to pip (only for explicit system-Python installs)",
    )
    parser.add_argument("--json", dest="as_json", action="store_true", help="Print structured JSON output")
    parser.add_argument("--app-root", default=None, help="Application root directory override")
    parser.add_argument("--log-dir", default=None, help="Logs directory override")
    parser.add_argument("--configs-dir", default=None, help="Configs directory override")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    do_setup = bool(args.setup) or not bool(args.check)
    if args.check and not args.setup:
        report = check_environment(
            args.app_root,
            log_dir=args.log_dir,
            configs_dir=args.configs_dir,
        )
        ok = bool(report["ready"] and (report["accelerated_ready"] or not args.require_accelerated))
    else:
        report = ensure_environment(
            args.app_root,
            log_dir=args.log_dir,
            configs_dir=args.configs_dir,
            force_reinstall_wheel=bool(args.force_wheel),
            break_system_packages=bool(args.break_system_packages),
        )
        ok = bool(report["ok"])

    if args.as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        st = report.get("status", report)
        print(
            f"[AutoGakumas Env] python={st.get('python_version')} ({st.get('python_exe')}) | "
            f"ready={st.get('ready')} | rust_ppo={st.get('rust_ppo_available')} | "
            f"rust_ismcts={st.get('rust_ismcts_available')}"
        )
        print(f"[AutoGakumas Env] logs_dir    = {st.get('logs_dir')}")
        print(f"[AutoGakumas Env] configs_dir = {st.get('configs_dir')}")
        if report.get("actions_taken"):
            print(f"[AutoGakumas Env] actions     = {', '.join(report['actions_taken'])}")
        for warn in st.get("warnings") or ():
            print(f"[AutoGakumas Env] WARN: {warn}")
        for err in report.get("errors") or ():
            print(f"[AutoGakumas Env] ERROR: {err}")

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
