"""
Tests for Plan B Layered Incremental Hot-Update Packager, Client Engine & WebUI APIs.
"""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import threading
from typing import Any, Dict, List, Tuple
from urllib.parse import unquote, urlparse
from urllib.request import Request, urlopen
import zipfile

import pytest

from demo.core.updater import HotUpdateManager, sha256_bytes, sha256_file
from demo.web.server import create_web_server
from scripts.build_update_pack import build_update_pack


def _create_mini_db(db_path: Path, *, extra_card: bool = False) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(str(db_path))
    try:
        cur = conn.cursor()
        cur.executescript(
            """
            CREATE TABLE cards (
                id INTEGER PRIMARY KEY,
                base_id INTEGER,
                upgraded_id INTEGER,
                name TEXT,
                rarity TEXT,
                type TEXT,
                plan TEXT,
                category TEXT,
                scope TEXT,
                source_type TEXT,
                unlock_plv INTEGER,
                upgraded INTEGER,
                is_unique INTEGER,
                is_unique_in_deck INTEGER,
                is_signature INTEGER,
                p_idol_id INTEGER,
                related_p_idol_id INTEGER,
                generated_by_card_ids_json TEXT,
                force_initial_hand INTEGER,
                limit_count INTEGER,
                contest_power INTEGER,
                hidden INTEGER DEFAULT 0,
                description TEXT,
                dsl_conditions TEXT,
                dsl_cost TEXT,
                dsl_actions TEXT,
                dsl_effects TEXT,
                parsed_effects_json TEXT,
                available_customization_ids_json TEXT,
                raw_json TEXT
            );
            CREATE TABLE plan_cards (
                plan TEXT,
                card_id INTEGER,
                icon_path TEXT,
                details_path TEXT,
                icon_variants_json TEXT
            );
            CREATE TABLE drinks (
                id INTEGER PRIMARY KEY,
                name TEXT,
                rarity TEXT,
                plan TEXT,
                scope TEXT,
                unlock_plv INTEGER,
                description TEXT,
                dsl_actions TEXT,
                parsed_effects_json TEXT,
                raw_json TEXT
            );
            CREATE TABLE plan_drinks (
                plan TEXT,
                drink_id INTEGER,
                icon_path TEXT,
                details_path TEXT
            );
            CREATE TABLE p_idols (
                id INTEGER PRIMARY KEY,
                idol_id INTEGER,
                name TEXT,
                title TEXT,
                plan TEXT,
                rarity TEXT,
                recommended_effect TEXT
            );
            CREATE TABLE customizations (
                id INTEGER PRIMARY KEY,
                alias TEXT,
                name TEXT,
                type TEXT,
                max_level INTEGER,
                prices_json TEXT,
                force_initial_hand INTEGER,
                limit_count INTEGER,
                dsl_text TEXT
            );
            """
        )
        cur.execute(
            "INSERT INTO p_idols (id, idol_id, name, title, plan, rarity, recommended_effect) "
            "VALUES (101, 1, '花海咲季', 'Test Idol', 'logic', 'SSR', 'goodImpression')"
        )
        cur.execute(
            "INSERT INTO cards (id, base_id, name, rarity, type, plan, category, upgraded, hidden, description) "
            "VALUES (1001, 1001, '基础卡', 'R', 'active', 'logic', 'normal', 0, 0, '好印象+2')"
        )
        cur.execute(
            "INSERT INTO plan_cards (plan, card_id, icon_path, details_path) "
            "VALUES ('logic', 1001, 'cards/logic/1001/icon.png', 'cards/logic/1001/details.png')"
        )
        if extra_card:
            cur.execute(
                "INSERT INTO p_idols (id, idol_id, name, title, plan, rarity, recommended_effect) "
                "VALUES (176, 2, '新角色测试', 'New Release', 'anomaly', 'SSR', 'fullPower')"
            )
            cur.execute(
                "INSERT INTO cards (id, base_id, name, rarity, type, plan, category, upgraded, hidden, description) "
                "VALUES (1999, 1999, '新角色固有卡', 'SSR', 'active', 'logic', 'signature', 0, 0, '好印象+10')"
            )
            cur.execute(
                "INSERT INTO plan_cards (plan, card_id, icon_path, details_path) "
                "VALUES ('logic', 1999, 'cards/logic/1999/icon.png', 'cards/logic/1999/details.png')"
            )
        cur.execute(
            "INSERT INTO drinks (id, name, rarity, plan, description) VALUES (1, '测试饮料', 'R', 'free', '元気+5')"
        )
        cur.execute("INSERT INTO plan_drinks (plan, drink_id, icon_path) VALUES ('logic', 1, 'drinks/1/icon.png')")
        cur.execute(
            "INSERT INTO customizations (id, alias, name, type, max_level, prices_json, force_initial_hand, dsl_text) "
            "VALUES (1, 'c1', '強化1', 'score', 1, '[50]', 0, 'g.score+=5')"
        )
        conn.commit()
    finally:
        conn.close()


def _populate_mini_repo(root: Path, *, version_tag: str = "v1", extra_card: bool = False) -> None:
    root.mkdir(parents=True, exist_ok=True)
    _create_mini_db(root / "gakumas_library.db", extra_card=extra_card)

    (root / "desktop_app").mkdir(parents=True, exist_ok=True)
    (root / "desktop_app" / "Cargo.toml").write_text(
        '[package]\nname = "autogakumas"\nversion = "0.2.3"\n', encoding="utf-8"
    )
    (root / "rust_sim").mkdir(parents=True, exist_ok=True)
    (root / "rust_sim" / "Cargo.toml").write_text(
        '[package]\nname = "gakumas_sim_rs"\nversion = "0.2.2"\n', encoding="utf-8"
    )

    (root / "manifest.json").write_text(
        json.dumps({"schemaVersion": "1.0.0", "ver": version_tag}), encoding="utf-8"
    )
    (root / "reference").mkdir(parents=True, exist_ok=True)
    (root / "reference" / "p_idols.json").write_text(
        json.dumps([{"id": 101, "v": version_tag}]), encoding="utf-8"
    )

    # Identical assets across versions
    (root / "cards" / "logic" / "1001").mkdir(parents=True, exist_ok=True)
    (root / "cards" / "logic" / "1001" / "icon.png").write_bytes(b"\x89PNG-SAME-ICON-1001")
    (root / "drinks" / "1").mkdir(parents=True, exist_ok=True)
    (root / "drinks" / "1" / "icon.png").write_bytes(b"\x89PNG-SAME-DRINK-1")

    # Changed asset between v1 and v2
    (root / "p_items" / "icons").mkdir(parents=True, exist_ok=True)
    if extra_card:
        (root / "p_items" / "icons" / "500.png").write_bytes(b"\x89PNG-UPDATED-V2-LONGER-BYTES")
        (root / "cards" / "logic" / "1999").mkdir(parents=True, exist_ok=True)
        (root / "cards" / "logic" / "1999" / "icon.png").write_bytes(b"\x89PNG-BRAND-NEW-CARD-1999")
    else:
        (root / "p_items" / "icons" / "500.png").write_bytes(b"\x89PNG-OLD-V1")

    # Runtime demo files
    (root / "demo" / "core").mkdir(parents=True, exist_ok=True)
    (root / "demo" / "__init__.py").write_text(f"VERSION = {version_tag!r}\n", encoding="utf-8")
    (root / "demo" / "core" / "guide.py").write_text(
        f"IDOL_VERSION = {version_tag!r}\n", encoding="utf-8"
    )
    if extra_card:
        (root / "demo" / "core" / "new_idol_176.py").write_text("IDOL_176 = True\n", encoding="utf-8")
    else:
        (root / "demo" / "core" / "legacy_only.py").write_text("LEGACY = True\n", encoding="utf-8")


class _MockWorkerServer:
    """Local HTTP test double mimicking Cloudflare Worker /v1/* endpoints."""

    def __init__(self, pack_dir: Path, repo_root: Path) -> None:
        self.pack_dir = pack_dir.resolve()
        self.repo_root = repo_root.resolve()
        self.requests_log: List[str] = []
        self._lock = threading.Lock()

        server_outer = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                pass

            def do_GET(self) -> None:
                parsed = urlparse(self.path)
                path = unquote(parsed.path)
                with server_outer._lock:
                    server_outer.requests_log.append(path)

                if path == "/v1/health":
                    body = json.dumps({"ok": True, "service": "mock-cf-worker"}).encode("utf-8")
                    self._reply(HTTPStatus.OK, body, "application/json")
                    return
                if path == "/v1/manifest.json":
                    f = server_outer.pack_dir / "update_manifest.json"
                    if not f.is_file():
                        self._reply(HTTPStatus.NOT_FOUND, b'{"ok":false}', "application/json")
                        return
                    self._reply(HTTPStatus.OK, f.read_bytes(), "application/json")
                    return
                if path.startswith("/v1/pack/"):
                    fname = path[len("/v1/pack/"):]
                    f = (server_outer.pack_dir / fname).resolve()
                    if not f.is_file() or not f.is_relative_to(server_outer.pack_dir):
                        self._reply(HTTPStatus.NOT_FOUND, b'{"ok":false}', "application/json")
                        return
                    self._reply(HTTPStatus.OK, f.read_bytes(), "application/octet-stream")
                    return
                if path.startswith("/v1/asset/"):
                    rest = path[len("/v1/asset/"):]
                    slash = rest.find("/")
                    if slash <= 0:
                        self._reply(HTTPStatus.BAD_REQUEST, b'{"ok":false}', "application/json")
                        return
                    rel = rest[slash + 1:]
                    f = (server_outer.repo_root / Path(*rel.split("/"))).resolve()
                    if not f.is_file() or not f.is_relative_to(server_outer.repo_root):
                        self._reply(HTTPStatus.NOT_FOUND, b'{"ok":false}', "application/json")
                        return
                    self._reply(HTTPStatus.OK, f.read_bytes(), "application/octet-stream")
                    return
                self._reply(HTTPStatus.NOT_FOUND, b'{"ok":false}', "application/json")

            def _reply(self, status: int, body: bytes, ctype: str) -> None:
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


def test_build_update_pack_excludes_forbidden_dirs(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _populate_mini_repo(repo, version_tag="v2", extra_card=True)
    # Plant forbidden / non-runtime files under demo/
    (repo / "demo" / "state").mkdir(parents=True, exist_ok=True)
    (repo / "demo" / "state" / "secret.json").write_text("{}", encoding="utf-8")
    (repo / "demo" / "tests").mkdir(parents=True, exist_ok=True)
    (repo / "demo" / "tests" / "test_dummy.py").write_text("pass\n", encoding="utf-8")
    (repo / "demo" / "cache").mkdir(parents=True, exist_ok=True)
    (repo / "demo" / "cache" / "cached.bin").write_bytes(b"123")
    (repo / "demo" / "__pycache__").mkdir(parents=True, exist_ok=True)
    (repo / "demo" / "__pycache__" / "x.pyc").write_bytes(b"abc")
    (repo / "demo" / "README_HANDOVER.md").write_text("private", encoding="utf-8")

    out_dir = tmp_path / "pack"
    manifest = build_update_pack(
        repo,
        out_dir,
        git_sha="a" * 40,
        changelog=["Added idol #176"],
        include_wheels=False,
    )

    assert manifest["schema_version"] == 1
    assert manifest["db"]["counts"]["cards"] == 2
    assert manifest["db"]["counts"]["p_idols"] == 2
    assert (out_dir / "gakumas_library.db.gz").is_file()
    assert (out_dir / "assets_index.json.gz").is_file()
    assert (out_dir / "demo_bundle.zip").is_file()
    assert (out_dir / "update_manifest.json").is_file()

    with zipfile.ZipFile(out_dir / "demo_bundle.zip", "r") as zf:
        names = set(zf.namelist())
    assert "demo/__init__.py" in names
    assert "demo/core/guide.py" in names
    assert "demo/core/new_idol_176.py" in names
    for forbidden in (
        "demo/state/secret.json",
        "demo/tests/test_dummy.py",
        "demo/cache/cached.bin",
        "demo/__pycache__/x.pyc",
        "demo/README_HANDOVER.md",
    ):
        assert forbidden not in names


def test_incremental_apply_delta_only_and_rollback(tmp_path: Path) -> None:
    remote_repo = tmp_path / "remote_repo"
    client_root = tmp_path / "client_app"
    pack_dir = tmp_path / "pack"

    _populate_mini_repo(client_root, version_tag="v1", extra_card=False)
    _populate_mini_repo(remote_repo, version_tag="v2", extra_card=True)

    # User personal files + cache that MUST survive updates & rollbacks untouched
    (client_root / "configs").mkdir(parents=True, exist_ok=True)
    (client_root / "configs" / "my_hif.json").write_text('{"keep": 1}', encoding="utf-8")
    (client_root / "logs").mkdir(parents=True, exist_ok=True)
    (client_root / "logs" / "backend.log").write_text("user log line\n", encoding="utf-8")
    (client_root / "demo" / "cache").mkdir(parents=True, exist_ok=True)
    (client_root / "demo" / "cache" / "ocr.bin").write_bytes(b"cache-keep")

    build_update_pack(remote_repo, pack_dir, git_sha="b" * 40, include_wheels=False)
    srv = _MockWorkerServer(pack_dir, remote_repo)
    swap_events: List[str] = []

    try:
        updater = HotUpdateManager(
            app_root=client_root,
            mirror_url=srv.base_url,
            enable_github_fallback=False,
            before_db_swap_fn=lambda: swap_events.append("before"),
            after_db_swap_fn=lambda: swap_events.append("after"),
        )

        chk = updater.check_for_updates(refresh=True)
        assert chk["has_updates"] is True
        assert chk["requires_full_installer"] is False
        assert chk["layers"]["db"]["needed"] is True
        assert chk["layers"]["code"]["needed"] is True
        # Only changed JSONs (manifest.json, reference/p_idols.json), changed 500.png, and missing 1999/icon.png
        # NOT the 2 unchanged PNGs (cards/logic/1001/icon.png and drinks/1/icon.png)!
        assert chk["layers"]["assets"]["missing_count"] == 4

        srv.requests_log.clear()
        apply_res = updater.start_apply(blocking=True)
        assert apply_res["ok"] is True
        assert swap_events == ["before", "after"]

        # Verify unchanged PNGs were NEVER downloaded
        asset_hits = [p for p in srv.requests_log if p.startswith("/v1/asset/")]
        assert len(asset_hits) == 4
        assert not any("1001/icon.png" in p for p in asset_hits)
        assert not any("drinks/1/icon.png" in p for p in asset_hits)
        assert any("1999/icon.png" in p for p in asset_hits)
        assert any("p_items/icons/500.png" in p for p in asset_hits)

        # Verify updated files on disk
        assert (client_root / "cards" / "logic" / "1999" / "icon.png").read_bytes() == b"\x89PNG-BRAND-NEW-CARD-1999"
        assert (client_root / "p_items" / "icons" / "500.png").read_bytes() == b"\x89PNG-UPDATED-V2-LONGER-BYTES"
        assert (client_root / "demo" / "core" / "new_idol_176.py").is_file()
        assert not (client_root / "demo" / "core" / "legacy_only.py").exists()
        assert not (client_root / "demo" / "state").exists()

        # Verify user data preserved
        assert (client_root / "configs" / "my_hif.json").read_text(encoding="utf-8") == '{"keep": 1}'
        assert (client_root / "logs" / "backend.log").read_text(encoding="utf-8") == "user log line\n"
        assert (client_root / "demo" / "cache" / "ocr.bin").read_bytes() == b"cache-keep"

        # Verify DB contains new card #1999
        conn = sqlite3.connect(str(client_root / "gakumas_library.db"))
        try:
            cnt = conn.execute("SELECT COUNT(*) FROM cards WHERE id = 1999").fetchone()[0]
            assert cnt == 1
        finally:
            conn.close()

        # Second check should report completely up to date
        chk2 = updater.check_for_updates(refresh=True)
        assert chk2["has_updates"] is False
        assert chk2["total_download_bytes"] == 0

        # Rollback restores v1 cleanly while preserving configs/ & logs/
        rb = updater.rollback_last_update()
        assert rb["ok"] is True
        assert set(rb["restored_layers"]) >= {"db", "assets", "code"}
        assert not (client_root / "cards" / "logic" / "1999" / "icon.png").exists()
        assert (client_root / "p_items" / "icons" / "500.png").read_bytes() == b"\x89PNG-OLD-V1"
        assert (client_root / "demo" / "core" / "legacy_only.py").is_file()
        assert not (client_root / "demo" / "core" / "new_idol_176.py").exists()
        assert (client_root / "configs" / "my_hif.json").read_text(encoding="utf-8") == '{"keep": 1}'
        assert (client_root / "logs" / "backend.log").read_text(encoding="utf-8") == "user log line\n"
        conn = sqlite3.connect(str(client_root / "gakumas_library.db"))
        try:
            cnt = conn.execute("SELECT COUNT(*) FROM cards WHERE id = 1999").fetchone()[0]
            assert cnt == 0
        finally:
            conn.close()
    finally:
        srv.close()


def test_rejects_tampered_sha256_corrupt_sqlite_and_unsafe_zip(tmp_path: Path) -> None:
    remote_repo = tmp_path / "remote"
    client_root = tmp_path / "client"
    pack_dir = tmp_path / "pack"
    _populate_mini_repo(client_root, version_tag="v1", extra_card=False)
    _populate_mini_repo(remote_repo, version_tag="v2", extra_card=True)
    orig_db_sha, _ = sha256_file(client_root / "gakumas_library.db")

    build_update_pack(remote_repo, pack_dir, git_sha="c" * 40, include_wheels=False)

    # 1) Corrupt gzip bytes -> SHA-256 mismatch MUST fail before touching live DB
    gz_file = pack_dir / "gakumas_library.db.gz"
    orig_gz = gz_file.read_bytes()
    gz_file.write_bytes(orig_gz + b"TAMPERED")

    srv = _MockWorkerServer(pack_dir, remote_repo)
    try:
        updater = HotUpdateManager(
            app_root=client_root,
            mirror_url=srv.base_url,
            enable_github_fallback=False,
        )
        updater.check_for_updates(refresh=True)
        with pytest.raises(RuntimeError, match="SHA-256"):
            updater.start_apply(apply_db=True, apply_assets=False, apply_code=False, blocking=True)
        assert sha256_file(client_root / "gakumas_library.db")[0] == orig_db_sha

        # 2) Non-SQLite garbage WITH matching SHA-256 -> SQLite integrity check MUST reject
        garbage = b"NOT A REAL SQLITE DATABASE FILE AT ALL"
        garbage_gz = gzip.compress(garbage)
        gz_file.write_bytes(garbage_gz)
        manifest_path = pack_dir / "update_manifest.json"
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        m["db"]["raw_sha256"] = sha256_bytes(garbage)
        m["db"]["gz_sha256"] = sha256_bytes(garbage_gz)
        m["db"]["gz_size"] = len(garbage_gz)
        manifest_path.write_text(json.dumps(m), encoding="utf-8")

        updater.check_for_updates(refresh=True)
        with pytest.raises(RuntimeError):
            updater.start_apply(apply_db=True, apply_assets=False, apply_code=False, blocking=True)
        assert sha256_file(client_root / "gakumas_library.db")[0] == orig_db_sha

        # 3) Zip traversal / forbidden demo/state entry -> MUST reject
        bad_zip = pack_dir / "demo_bundle.zip"
        with zipfile.ZipFile(bad_zip, "w") as zf:
            zf.writestr("demo/state/illegal.json", "{}")
        m["code_pack"]["sha256"] = sha256_file(bad_zip)[0]
        m["code_pack"]["size"] = bad_zip.stat().st_size
        manifest_path.write_text(json.dumps(m), encoding="utf-8")

        updater.check_for_updates(refresh=True)
        with pytest.raises(RuntimeError, match="禁止路径"):
            updater.start_apply(apply_db=False, apply_assets=False, apply_code=True, blocking=True)
        assert not (client_root / "demo" / "state").exists()
    finally:
        srv.close()


def test_active_automation_guard_and_min_app_version_floor(tmp_path: Path) -> None:
    remote_repo = tmp_path / "remote"
    client_root = tmp_path / "client"
    pack_dir = tmp_path / "pack"
    _populate_mini_repo(client_root, version_tag="v1", extra_card=False)
    _populate_mini_repo(remote_repo, version_tag="v2", extra_card=True)
    build_update_pack(
        remote_repo,
        pack_dir,
        git_sha="d" * 40,
        app_min_version="9.9.9",
        include_wheels=False,
    )

    srv = _MockWorkerServer(pack_dir, remote_repo)
    try:
        busy_updater = HotUpdateManager(
            app_root=client_root,
            mirror_url=srv.base_url,
            enable_github_fallback=False,
            is_busy_fn=lambda: True,
        )
        with pytest.raises(RuntimeError, match="运行中"):
            busy_updater.start_apply(blocking=True)
        with pytest.raises(RuntimeError, match="运行中"):
            busy_updater.rollback_last_update()

        idle_updater = HotUpdateManager(
            app_root=client_root,
            mirror_url=srv.base_url,
            enable_github_fallback=False,
            is_busy_fn=lambda: False,
        )
        chk = idle_updater.check_for_updates(refresh=True)
        assert chk["requires_full_installer"] is True
        assert "/v1/release/" in chk["remote"]["full_installer"]["mirror_url"]
        with pytest.raises(RuntimeError, match="完整安装包"):
            idle_updater.start_apply(blocking=True)
    finally:
        srv.close()


def test_web_server_update_api_hot_reloads_db_live(tmp_path: Path) -> None:
    remote_repo = tmp_path / "remote"
    client_root = tmp_path / "client"
    pack_dir = tmp_path / "pack"
    _populate_mini_repo(client_root, version_tag="v1", extra_card=False)
    _populate_mini_repo(remote_repo, version_tag="v2", extra_card=True)
    build_update_pack(remote_repo, pack_dir, git_sha="e" * 40, include_wheels=False)

    mock_cf = _MockWorkerServer(pack_dir, remote_repo)
    httpd, manager = create_web_server(
        host="127.0.0.1",
        port=0,
        db_path=str(client_root / "gakumas_library.db"),
        auto_preview=False,
        logs_dir=client_root / "logs",
        configs_dir=client_root / "configs",
        persist_runtime_settings=True,
        app_root=client_root,
    )
    web_port = httpd.server_address[1]
    web_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    web_thread.start()

    def _req(method: str, path: str, body: Dict[str, Any] | None = None) -> Dict[str, Any]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = Request(f"http://127.0.0.1:{web_port}{path}", data=data, headers=headers, method=method)
        with urlopen(req, timeout=15) as resp:
            return json.loads(resp.read().decode("utf-8"))

    try:
        # Before update: card #1999 does NOT exist in /api/library/cards
        before_cards = _req("GET", "/api/library/cards?plan=logic&q=1999")
        assert before_cards["total"] == 0

        # Configure mirror to local mock CF Worker
        cfg_res = _req(
            "POST",
            "/api/update/config",
            {"mirror_url": mock_cf.base_url, "enable_github_fallback": False},
        )
        assert cfg_res["ok"] is True
        assert cfg_res["config"]["mirror_url"] == mock_cf.base_url

        # Check updates
        chk = _req("POST", "/api/update/check", {"refresh": True})
        assert chk["ok"] is True
        assert chk["has_updates"] is True

        # Apply ONLY DB + assets (zero restart hot reload!)
        app_res = _req(
            "POST",
            "/api/update/apply",
            {"apply_db": True, "apply_assets": True, "apply_code": False, "blocking": True},
        )
        assert app_res["ok"] is True
        assert app_res["status"]["job"]["state"] == "completed"
        assert app_res["status"]["job"]["requires_restart"] is False

        # Immediately query /api/library/cards -> new card #1999 is LIVE without restart!
        after_cards = _req("GET", "/api/library/cards?plan=logic&q=1999")
        assert after_cards["total"] == 1
        assert after_cards["items"][0]["id"] == 1999

        # Rollback via API -> card #1999 disappears again!
        rb = _req("POST", "/api/update/rollback", {})
        assert rb["ok"] is True
        after_rb = _req("GET", "/api/library/cards?plan=logic&q=1999")
        assert after_rb["total"] == 0
    finally:
        manager.close()
        httpd.shutdown()
        httpd.server_close()
        mock_cf.close()
