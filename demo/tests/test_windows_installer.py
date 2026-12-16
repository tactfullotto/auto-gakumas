"""End-to-end verification suite for the standalone Windows installer (`dist/AutoGakumas-Setup-0.2.0-preview.2-x64.exe`).

Verifies:
1. Installer binary exists, has valid PE header (`MZ`), valid 32-byte `AGKMSET1` trailer footer,
   and embedded Win32 icon (`RT_GROUP_ICON`) & version (`RT_VERSION`) resources.
2. Unattended silent installation (`--silent --dir <tmp> --no-shortcuts --no-registry --report-out ...`)
   extracts all required runtime files, creates compact stub `Uninstall.exe` (< 5 MB), creates `logs/`
   and `configs/`, and strictly excludes `demo/state`, `demo/tests`, and `demo/cache`.
3. Installed `<tmp>/AutoGakumas.exe --smoke-test` exits 0 with healthy Rust PPO + SO-ISMCTS status
   and leaves zero orphan backend processes.
4. Default silent uninstallation (`Uninstall.exe --uninstall --silent --no-shortcuts --no-registry`)
   removes app binaries/assets/Uninstall.exe while preserving user files in `configs/`.
5. Full purge uninstallation (`--purge-user-data`) completely removes the installation directory.
"""

from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time


REPO_ROOT = Path(__file__).resolve().parents[2]
INSTALLER_EXE = REPO_ROOT / "dist" / "AutoGakumas-Setup-0.2.0-preview.2-x64.exe"


def _is_pid_alive(pid: int) -> bool:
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
    return False


def _has_win32_resource(exe_path: Path, res_type: int, res_id: int) -> bool:
    if os.name != "nt":
        return True
    LOAD_LIBRARY_AS_DATAFILE = 0x00000002
    kernel32 = ctypes.windll.kernel32
    kernel32.LoadLibraryExW.argtypes = [ctypes.c_wchar_p, ctypes.c_void_p, ctypes.c_uint32]
    kernel32.LoadLibraryExW.restype = ctypes.c_void_p
    kernel32.FindResourceW.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    kernel32.FindResourceW.restype = ctypes.c_void_p
    kernel32.FreeLibrary.argtypes = [ctypes.c_void_p]
    kernel32.FreeLibrary.restype = ctypes.c_int

    hmod = kernel32.LoadLibraryExW(str(exe_path), None, LOAD_LIBRARY_AS_DATAFILE)
    if not hmod:
        return False
    try:
        hres = kernel32.FindResourceW(hmod, ctypes.c_void_p(res_id), ctypes.c_void_p(res_type))
        return bool(hres)
    finally:
        kernel32.FreeLibrary(hmod)


def test_installer_pe_trailer_and_embedded_resources():
    """Verify installer binary has MZ header, valid AGKMSET1 trailer, and embedded icon + version resources."""
    assert INSTALLER_EXE.is_file(), (
        f"Installer missing at {INSTALLER_EXE}; run scripts/build_windows_installer.ps1 first"
    )
    total_size = INSTALLER_EXE.stat().st_size
    assert total_size > 10 * 1024 * 1024, f"Installer unexpectedly small: {total_size} bytes"

    with INSTALLER_EXE.open("rb") as fh:
        header = fh.read(2)
        assert header == b"MZ", f"Invalid PE header: {header!r}"
        fh.seek(-32, os.SEEK_END)
        trailer = fh.read(32)

    magic = trailer[:8]
    stub_len, payload_len, payload_crc32, file_count = struct.unpack("<QQII", trailer[8:])
    assert magic == b"AGKMSET1", f"Invalid trailer magic: {magic!r}"
    assert stub_len < 5 * 1024 * 1024, f"Stub unexpectedly large: {stub_len} bytes"
    assert stub_len + payload_len + 32 == total_size
    assert file_count >= 1000, f"Expected full asset payload, got file_count={file_count}"
    assert payload_crc32 != 0

    # RT_GROUP_ICON = 14, RT_VERSION = 16, resource ID = 1
    assert _has_win32_resource(INSTALLER_EXE, 14, 1), "Embedded RT_GROUP_ICON (id=1) missing from installer"
    assert _has_win32_resource(INSTALLER_EXE, 16, 1), "Embedded RT_VERSION (id=1) missing from installer"


def test_silent_install_smoke_test_and_uninstall_lifecycle(tmp_path):
    """End-to-end test: silent install -> smoke-test installed AutoGakumas.exe -> default uninstall -> purge uninstall."""
    assert INSTALLER_EXE.is_file(), f"Installer missing at {INSTALLER_EXE}"

    install_dir = tmp_path / "AutoGakumasApp"
    install_report = tmp_path / "install_report.json"

    # 1. Silent install into isolated temp directory (no Desktop/Registry side effects)
    t0 = time.perf_counter()
    res_inst = subprocess.run(
        [
            str(INSTALLER_EXE),
            "--silent",
            "--dir",
            str(install_dir),
            "--no-shortcuts",
            "--no-registry",
            "--report-out",
            str(install_report),
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    inst_elapsed = time.perf_counter() - t0
    assert res_inst.returncode == 0, (
        f"Silent install failed (rc={res_inst.returncode}):\nSTDOUT:\n{res_inst.stdout}\nSTDERR:\n{res_inst.stderr}"
    )
    assert install_report.is_file()
    rep_data = json.loads(install_report.read_text(encoding="utf-8"))
    assert rep_data["ok"] is True
    assert rep_data["action"] == "install"
    assert int(rep_data["file_count"]) >= 1000

    # 2. Verify installed tree integrity & exclusions
    installed_exe = install_dir / "AutoGakumas.exe"
    uninstall_exe = install_dir / "Uninstall.exe"
    assert installed_exe.is_file()
    assert uninstall_exe.is_file()
    assert uninstall_exe.stat().st_size < 5 * 1024 * 1024, (
        f"Uninstall.exe must be pure stub without duplicated payload (got {uninstall_exe.stat().st_size} bytes)"
    )
    assert _has_win32_resource(installed_exe, 14, 1), "Installed AutoGakumas.exe missing embedded icon"
    assert (install_dir / "gakumas_library.db").is_file()
    assert (install_dir / "manifest.json").is_file()
    assert (install_dir / "setup_env.bat").is_file()
    assert (install_dir / "scripts" / "setup_env.ps1").is_file()
    assert list((install_dir / "wheels").glob("gakumas_sim_rs-*.whl")), "Prebuilt Rust wheel missing"
    for req_dir in ("demo", "cards", "drinks", "p_items", "reference", "logs", "configs"):
        assert (install_dir / req_dir).is_dir(), f"Missing installed directory: {req_dir}"

    # Strictly excluded dev/forbidden directories
    assert not (install_dir / "demo" / "state").exists()
    assert not (install_dir / "demo" / "tests").exists()
    assert not (install_dir / "demo" / "cache").exists()

    # 3. Smoke-test the INSTALLED AutoGakumas.exe end-to-end
    smoke_report = tmp_path / "installed_smoke.json"
    res_smoke = subprocess.run(
        [
            str(installed_exe),
            "--smoke-test",
            "--smoke-out",
            str(smoke_report),
            "--python",
            sys.executable,
        ],
        cwd=str(install_dir),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert res_smoke.returncode == 0, (
        f"Installed AutoGakumas.exe --smoke-test failed (rc={res_smoke.returncode}):\n"
        f"STDOUT:\n{res_smoke.stdout}\nSTDERR:\n{res_smoke.stderr}"
    )
    smoke_data = json.loads(smoke_report.read_text(encoding="utf-8"))
    assert smoke_data["ok"] is True
    assert smoke_data["health"]["ok"] is True
    assert smoke_data["health"]["db_ok"] is True
    assert smoke_data["health"]["rust_ppo_available"] is True
    assert smoke_data["health"]["rust_ismcts_available"] is True
    assert Path(smoke_data["health"]["logs_dir"]).resolve() == (install_dir / "logs").resolve()
    assert Path(smoke_data["health"]["configs_dir"]).resolve() == (install_dir / "configs").resolve()

    backend_pid = int(smoke_data["backend_pid"])
    deadline = time.perf_counter() + 2.0
    while _is_pid_alive(backend_pid) and time.perf_counter() < deadline:
        time.sleep(0.05)
    assert not _is_pid_alive(backend_pid), f"Orphan backend pid={backend_pid} still alive after smoke-test!"
    assert not (install_dir / "demo" / "state").exists()

    # 4. Default uninstall preserves user files in configs/
    user_cfg = install_dir / "configs" / "my_user_config.json"
    user_cfg.write_text('{"keep": true}', encoding="utf-8")
    unins_report = tmp_path / "uninstall_report.json"
    res_unins = subprocess.run(
        [
            str(uninstall_exe),
            "--uninstall",
            "--silent",
            "--no-shortcuts",
            "--no-registry",
            "--report-out",
            str(unins_report),
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert res_unins.returncode == 0, (
        f"Silent uninstall failed (rc={res_unins.returncode}):\nSTDOUT:\n{res_unins.stdout}\nSTDERR:\n{res_unins.stderr}"
    )
    unins_data = json.loads(unins_report.read_text(encoding="utf-8"))
    assert unins_data["ok"] is True
    assert unins_data["preserved_user_data"] is True
    assert not installed_exe.exists()
    assert not uninstall_exe.exists()
    assert not (install_dir / "demo").exists()
    assert not (install_dir / "cards").exists()
    assert user_cfg.is_file() and json.loads(user_cfg.read_text(encoding="utf-8")) == {"keep": True}

    # 5. Re-install and verify --purge-user-data removes the entire installation directory
    purge_dir = tmp_path / "AutoGakumasPurge"
    res_inst2 = subprocess.run(
        [
            str(INSTALLER_EXE),
            "--silent",
            "--dir",
            str(purge_dir),
            "--no-shortcuts",
            "--no-registry",
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert res_inst2.returncode == 0
    (purge_dir / "configs" / "temp_cfg.json").write_text("{}", encoding="utf-8")

    res_purge = subprocess.run(
        [
            str(purge_dir / "Uninstall.exe"),
            "--uninstall",
            "--silent",
            "--purge-user-data",
            "--no-shortcuts",
            "--no-registry",
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert res_purge.returncode == 0, (
        f"Purge uninstall failed (rc={res_purge.returncode}):\nSTDOUT:\n{res_purge.stdout}\nSTDERR:\n{res_purge.stderr}"
    )
    assert not purge_dir.exists(), f"Expected purge directory to be completely removed: {purge_dir}"
    assert not (REPO_ROOT / "demo" / "state").exists()
    print(f"\n[INSTALLER E2E] installed in {inst_elapsed:.2f}s, smoke-test OK, default+purge uninstall OK")
