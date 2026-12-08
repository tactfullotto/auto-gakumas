"""Regression tests for PEP 668 (EXTERNALLY-MANAGED) handling and `--require-accelerated` checks."""

from __future__ import annotations

from pathlib import Path
import sys
import sysconfig

from demo import env_bootstrap


def test_is_externally_managed_detection(tmp_path, monkeypatch):
    stdlib_dir = tmp_path / "Lib"
    stdlib_dir.mkdir(parents=True)
    monkeypatch.setattr(sysconfig, "get_path", lambda name, *a, **kw: str(stdlib_dir) if name == "stdlib" else "")
    monkeypatch.setattr(sys, "prefix", str(tmp_path))

    # No EXTERNALLY-MANAGED marker -> False
    assert env_bootstrap._is_externally_managed(in_venv=False) is False

    # Create PEP 668 marker in stdlib
    (stdlib_dir / "EXTERNALLY-MANAGED").write_text("[externally-managed]\nError=managed by uv\n", encoding="utf-8")
    assert env_bootstrap._is_externally_managed(in_venv=False) is True
    # Inside an isolated virtual environment, PEP 668 does not apply
    assert env_bootstrap._is_externally_managed(in_venv=True) is False


def test_check_environment_reports_externally_managed_warning(tmp_path, monkeypatch):
    logs_dir = tmp_path / "logs"
    configs_dir = tmp_path / "configs"
    monkeypatch.setattr(env_bootstrap, "_is_externally_managed", lambda in_venv: True)
    monkeypatch.setattr(
        env_bootstrap,
        "_probe_rust_extension",
        lambda: {
            "installed": False,
            "ppo_available": False,
            "ismcts_available": False,
            "module_file": "",
            "error": "No module named 'gakumas_sim_rs'",
        },
    )

    st = env_bootstrap.check_environment(tmp_path, log_dir=logs_dir, configs_dir=configs_dir)
    assert st["externally_managed"] is True
    assert st["accelerated_ready"] is False
    assert any("PEP 668" in w or "EXTERNALLY-MANAGED" in w for w in st["warnings"])


def test_cli_check_vs_require_accelerated_exit_codes(tmp_path, monkeypatch):
    fake_unaccelerated = {
        "ok": True,
        "ready": True,
        "accelerated_ready": False,
        "python_version": "3.12.14",
        "python_exe": sys.executable,
        "rust_ppo_available": False,
        "rust_ismcts_available": False,
        "logs_dir": str(tmp_path / "logs"),
        "configs_dir": str(tmp_path / "configs"),
        "warnings": [],
    }
    monkeypatch.setattr(env_bootstrap, "check_environment", lambda *a, **kw: dict(fake_unaccelerated))

    # Default --check remains backward-compatible (returns 0 when base packages are ready)
    assert env_bootstrap.main(["--check", "--app-root", str(tmp_path)]) == 0
    # --check --require-accelerated returns 1 so setup_env.ps1 provisions .venv instead of mutating base Python
    assert env_bootstrap.main(["--check", "--require-accelerated", "--app-root", str(tmp_path)]) == 1

    fake_accelerated = dict(fake_unaccelerated, accelerated_ready=True, rust_ppo_available=True, rust_ismcts_available=True)
    monkeypatch.setattr(env_bootstrap, "check_environment", lambda *a, **kw: dict(fake_accelerated))
    assert env_bootstrap.main(["--check", "--require-accelerated", "--app-root", str(tmp_path)]) == 0


def test_ensure_environment_pep668_failure_logs_error_not_healthy(tmp_path, monkeypatch):
    logs_dir = tmp_path / "logs"
    configs_dir = tmp_path / "configs"
    wheels_dir = tmp_path / "wheels"
    wheels_dir.mkdir(parents=True)
    fake_whl = wheels_dir / f"gakumas_sim_rs-0.1.0-{env_bootstrap._current_abi_tag()}-{env_bootstrap._current_abi_tag()}-win_amd64.whl"
    fake_whl.write_bytes(b"PK\x05\x06" + b"\x00" * 18)

    fake_status = {
        "ok": True,
        "ready": True,
        "accelerated_ready": False,
        "python_ok": True,
        "python_version": "3.12.14",
        "python_exe": sys.executable,
        "in_venv": False,
        "externally_managed": True,
        "missing_packages": [],
        "missing_pip_specs": [],
        "rust_ppo_available": False,
        "rust_ismcts_available": False,
        "warnings": [],
        "logs_dir": str(logs_dir),
        "configs_dir": str(configs_dir),
    }
    monkeypatch.setattr(env_bootstrap, "check_environment", lambda *a, **kw: dict(fake_status))
    monkeypatch.setattr(env_bootstrap, "_find_cargo_exe", lambda: None)

    captured_cmds = []

    def fake_run(cmd, **kw):
        captured_cmds.append(list(cmd))
        return 1, "error: externally-managed-environment\nThis Python installation is managed by uv."

    monkeypatch.setattr(env_bootstrap, "_run_subprocess", fake_run)

    res = env_bootstrap.ensure_environment(tmp_path, log_dir=logs_dir, configs_dir=configs_dir)
    assert res["ok"] is False
    assert res["actions_taken"] == []
    assert len(res["errors"]) == 1
    assert "PEP 668" in res["errors"][0]
    assert "setup_env.ps1" in res["errors"][0]
    assert captured_cmds and "--break-system-packages" not in captured_cmds[0]

    log_text = Path(res["log_path"]).read_text(encoding="utf-8")
    assert "Environment already healthy" not in log_text
    assert "ERROR: Environment setup failed" in log_text


def test_ensure_environment_forwards_break_system_packages_flag(tmp_path, monkeypatch):
    logs_dir = tmp_path / "logs"
    configs_dir = tmp_path / "configs"
    wheels_dir = tmp_path / "wheels"
    wheels_dir.mkdir(parents=True)
    fake_whl = wheels_dir / f"gakumas_sim_rs-0.1.0-{env_bootstrap._current_abi_tag()}-{env_bootstrap._current_abi_tag()}-win_amd64.whl"
    fake_whl.write_bytes(b"PK\x05\x06" + b"\x00" * 18)

    call_count = {"n": 0}

    def fake_check(*a, **kw):
        call_count["n"] += 1
        if call_count["n"] == 1:
            return {
                "ok": False,
                "ready": False,
                "accelerated_ready": False,
                "python_ok": True,
                "python_version": "3.12.14",
                "python_exe": sys.executable,
                "in_venv": False,
                "externally_managed": True,
                "missing_packages": ["rich"],
                "missing_pip_specs": ["rich>=13.0.0"],
                "rust_ppo_available": False,
                "rust_ismcts_available": False,
                "warnings": [],
                "logs_dir": str(logs_dir),
                "configs_dir": str(configs_dir),
            }
        return {
            "ok": True,
            "ready": True,
            "accelerated_ready": True,
            "python_ok": True,
            "python_version": "3.12.14",
            "python_exe": sys.executable,
            "in_venv": False,
            "externally_managed": True,
            "missing_packages": [],
            "missing_pip_specs": [],
            "rust_ppo_available": True,
            "rust_ismcts_available": True,
            "warnings": [],
            "logs_dir": str(logs_dir),
            "configs_dir": str(configs_dir),
        }

    monkeypatch.setattr(env_bootstrap, "check_environment", fake_check)
    monkeypatch.setattr(env_bootstrap, "_find_cargo_exe", lambda: None)

    captured_cmds = []

    def fake_run(cmd, **kw):
        captured_cmds.append(list(cmd))
        return 0, "Successfully installed"

    monkeypatch.setattr(env_bootstrap, "_run_subprocess", fake_run)

    res = env_bootstrap.ensure_environment(
        tmp_path,
        log_dir=logs_dir,
        configs_dir=configs_dir,
        break_system_packages=True,
    )
    assert res["ok"] is True
    assert res["accelerated_ready"] is True
    assert len(captured_cmds) == 2
    assert "--break-system-packages" in captured_cmds[0]
    assert "--break-system-packages" in captured_cmds[1]


def test_find_compatible_rust_wheels_prefers_higher_version_over_mtime(tmp_path):
    import os

    wheels_dir = tmp_path / "wheels"
    wheels_dir.mkdir(parents=True)
    abi = env_bootstrap._current_abi_tag()
    whl_old = wheels_dir / f"gakumas_sim_rs-0.1.0-{abi}-{abi}-win_amd64.whl"
    whl_new = wheels_dir / f"gakumas_sim_rs-0.1.2-{abi}-{abi}-win_amd64.whl"
    whl_new.write_bytes(b"PK\x05\x06" + b"\x00" * 18)
    whl_old.write_bytes(b"PK\x05\x06" + b"\x00" * 18)
    # Force old wheel to have a strictly newer mtime
    os.utime(whl_new, (1_700_000_000, 1_700_000_000))
    os.utime(whl_old, (1_800_000_000, 1_800_000_000))

    found = env_bootstrap.find_compatible_rust_wheels(tmp_path)
    assert len(found) == 2
    assert found[0].name == whl_new.name


def test_check_and_ensure_upgrade_outdated_rust_wheel(tmp_path, monkeypatch):
    logs_dir = tmp_path / "logs"
    configs_dir = tmp_path / "configs"
    wheels_dir = tmp_path / "wheels"
    wheels_dir.mkdir(parents=True)
    abi = env_bootstrap._current_abi_tag()
    whl_new = wheels_dir / f"gakumas_sim_rs-0.1.2-{abi}-{abi}-win_amd64.whl"
    whl_new.write_bytes(b"PK\x05\x06" + b"\x00" * 18)

    monkeypatch.setattr(
        env_bootstrap,
        "_probe_rust_extension",
        lambda: {
            "installed": True,
            "ppo_available": True,
            "ismcts_available": True,
            "version": "0.1.0",
            "module_file": "fake.pyd",
            "error": "",
        },
    )
    st = env_bootstrap.check_environment(tmp_path, log_dir=logs_dir, configs_dir=configs_dir)
    assert st["rust_version"] == "0.1.0"
    assert st["bundled_wheel_version"] == "0.1.2"
    assert st["rust_wheel_outdated"] is True
    assert st["accelerated_ready"] is False
    assert any("0.1.2" in w for w in st["warnings"])

    # Simulate offline CLI ensure_environment (gakumas_sim_rs NOT loaded in sys.modules)
    monkeypatch.delitem(sys.modules, "gakumas_sim_rs", raising=False)
    calls = {"n": 0}

    def fake_check(*a, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            assert kw.get("_subprocess_probe") is True
            return {
                "ok": True,
                "ready": True,
                "accelerated_ready": False,
                "python_ok": True,
                "python_version": "3.12.14",
                "python_exe": sys.executable,
                "in_venv": True,
                "externally_managed": False,
                "missing_packages": [],
                "missing_pip_specs": [],
                "rust_ppo_available": True,
                "rust_ismcts_available": True,
                "rust_version": "0.1.0",
                "bundled_wheel_version": "0.1.2",
                "rust_wheel_outdated": True,
                "warnings": [],
                "logs_dir": str(logs_dir),
                "configs_dir": str(configs_dir),
            }
        return {
            "ok": True,
            "ready": True,
            "accelerated_ready": True,
            "python_ok": True,
            "python_version": "3.12.14",
            "python_exe": sys.executable,
            "in_venv": True,
            "externally_managed": False,
            "missing_packages": [],
            "missing_pip_specs": [],
            "rust_ppo_available": True,
            "rust_ismcts_available": True,
            "rust_version": "0.1.2",
            "bundled_wheel_version": "0.1.2",
            "rust_wheel_outdated": False,
            "warnings": [],
            "logs_dir": str(logs_dir),
            "configs_dir": str(configs_dir),
        }

    monkeypatch.setattr(env_bootstrap, "check_environment", fake_check)
    monkeypatch.setattr(env_bootstrap, "_find_cargo_exe", lambda: None)
    captured_cmds = []

    def fake_run(cmd, **kw):
        captured_cmds.append(list(cmd))
        return 0, "Successfully installed gakumas-sim-rs-0.1.2"

    monkeypatch.setattr(env_bootstrap, "_run_subprocess", fake_run)

    res = env_bootstrap.ensure_environment(tmp_path, log_dir=logs_dir, configs_dir=configs_dir)
    assert res["ok"] is True
    assert res["accelerated_ready"] is True
    assert len(captured_cmds) == 1
    assert str(whl_new) in captured_cmds[0]
    assert f"install_wheel({whl_new.name})" in res["actions_taken"]

    # When gakumas_sim_rs IS already loaded in-process, never overwrite the locked .pyd
    monkeypatch.setitem(sys.modules, "gakumas_sim_rs", object())
    calls["n"] = 0
    captured_cmds.clear()

    def fake_check_loaded(*a, **kw):
        calls["n"] += 1
        assert kw.get("_subprocess_probe", False) is False
        return {
            "ok": True,
            "ready": True,
            "accelerated_ready": False,
            "python_ok": True,
            "python_version": "3.12.14",
            "python_exe": sys.executable,
            "in_venv": True,
            "externally_managed": False,
            "missing_packages": [],
            "missing_pip_specs": [],
            "rust_ppo_available": True,
            "rust_ismcts_available": True,
            "rust_version": "0.1.0",
            "bundled_wheel_version": "0.1.2",
            "rust_wheel_outdated": True,
            "warnings": [],
            "logs_dir": str(logs_dir),
            "configs_dir": str(configs_dir),
        }

    monkeypatch.setattr(env_bootstrap, "check_environment", fake_check_loaded)
    res_loaded = env_bootstrap.ensure_environment(tmp_path, log_dir=logs_dir, configs_dir=configs_dir)
    assert res_loaded["ok"] is True
    assert captured_cmds == []
    assert res_loaded["actions_taken"] == []
