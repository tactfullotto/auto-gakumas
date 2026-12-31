"""
Layered Incremental Hot-Update Engine for AutoGakumas (Plan B).

Supports 4 independent update layers from a Cloudflare Worker acceleration endpoint
(default: https://gakumas-update.wanggeji.xyz) with automatic fallback to GitHub Releases:

  Layer 1: SQLite database (`gakumas_library.db.gz`, ~330 KB)
  Layer 2: Incremental game assets (`assets_index.json.gz`, ~270 KB -> downloads ONLY
           missing or changed PNG/JSON files under cards/, p_items/, drinks/, reference/)
  Layer 3: Python runtime & WebUI code pack (`demo_bundle.zip`, ~920 KB)
  Layer 4: Optional Rust PyO3 wheel (`gakumas_sim_rs-*.whl`, staged into `wheels/`
           so `AutoGakumas.exe` / `env_bootstrap.py` upgrades it safely on next launch)

Hard safety guarantees:
  - 100% Python stdlib (zero extra pip dependencies).
  - Refuses to apply or rollback while any automation run is active.
  - Verifies SHA-256 of EVERY downloaded pack, decompressed DB, and incremental asset
    PLUS runs SQLite `PRAGMA integrity_check` & schema checks BEFORE touching live files.
  - Strictly rejects path traversal, foreign directories, or `demo/state/`.
  - NEVER touches or deletes user `configs/` or `logs/`.
  - Creates `.update_backup/` before swap and rolls back automatically on any failure.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import gzip
import hashlib
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import platform
import re
import shutil
import sqlite3
import sys
import threading
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlparse
from urllib.request import ProxyHandler, Request, build_opener, urlopen
import zipfile

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CURRENT_APP_VERSION = "0.2.3"
DEFAULT_MIRROR_URL = "https://gakumas-update.wanggeji.xyz"
DEFAULT_GITHUB_REPO = "tactfullotto/auto-gakumas"
DEFAULT_DATA_TAG = "data-latest"

UPDATE_STATE_FILENAME = "update_state.json"
UPDATE_TMP_DIRNAME = ".update_tmp"
UPDATE_BACKUP_DIRNAME = ".update_backup"

# Keep in lockstep with `scripts/build_update_pack.py` and `cloudflare_worker/src/worker.js`
_SAFE_ASSET_RE = re.compile(
    r"^(manifest\.json|reference/[A-Za-z0-9_./-]+\.json|"
    r"(?:cards|p_items|drinks)/[A-Za-z0-9_./-]+\.(?:png|webp|jpg|jpeg|json))$"
)
_SAFE_REF_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_SAFE_WHEEL_RE = re.compile(r"^gakumas_sim_rs-[A-Za-z0-9._-]+\.whl$")

_EXCLUDED_DEMO_DIRS = frozenset({
    "state",
    "tests",
    "cache",
    "__pycache__",
    ".pytest_cache",
})
_EXCLUDED_DEMO_FILES = frozenset({
    "README_HANDOVER.md",
})
_EXCLUDED_DEMO_SUFFIXES = frozenset({
    ".pyc",
    ".pyo",
    ".log",
    ".csv",
    ".tmp",
    ".bak",
    ".db-shm",
    ".db-wal",
})

_REQUIRED_SQLITE_TABLES = (
    "cards",
    "p_idols",
    "drinks",
    "plan_cards",
    "plan_drinks",
    "customizations",
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def parse_version_tuple(ver: str) -> Tuple[int, ...]:
    out: List[int] = []
    for seg in str(ver or "").strip().lstrip("vV").split("."):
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


def sha256_file(path: Path) -> Tuple[str, int]:
    h = hashlib.sha256()
    total = 0
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
            total += len(chunk)
    return h.hexdigest(), total


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalize_mirror_url(raw: Optional[str]) -> str:
    val = str(raw or "").strip().rstrip("/")
    if not val:
        return DEFAULT_MIRROR_URL
    parsed = urlparse(val)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"无效的更新镜像地址（需为 http:// 或 https:// URL）: {val!r}")
    return val


def _is_safe_rel_path(rel: str) -> bool:
    if not rel or "\x00" in rel or "\\" in rel:
        return False
    if rel.startswith("/") or "//" in rel:
        return False
    parts = rel.split("/")
    return all(seg and seg not in (".", "..") for seg in parts)


def _is_safe_demo_rel_path(rel: str) -> bool:
    if not _is_safe_rel_path(rel):
        return False
    parts = rel.split("/")
    if len(parts) < 2 or parts[0] != "demo":
        return False
    sub_dirs = parts[1:-1]
    fname = parts[-1]
    if any(d in _EXCLUDED_DEMO_DIRS or d.startswith("debug_live_") for d in sub_dirs):
        return False
    if fname in _EXCLUDED_DEMO_FILES:
        return False
    if Path(fname).suffix.lower() in _EXCLUDED_DEMO_SUFFIXES:
        return False
    return True


def validate_sqlite_database(db_path: Path) -> Dict[str, int]:
    """Validate SQLite file integrity and required core tables before swapping live DB."""
    if not db_path.is_file():
        raise FileNotFoundError(f"SQLite 数据库文件不存在: {db_path}")
    uri = db_path.resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        cur = conn.cursor()
        cur.execute("PRAGMA integrity_check")
        row = cur.fetchone()
        if not row or str(row[0]).lower() != "ok":
            raise RuntimeError(f"SQLite 完整性校验失败: {row}")

        cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = {str(r[0]) for r in cur.fetchall()}
        missing = [t for t in _REQUIRED_SQLITE_TABLES if t not in tables]
        if missing:
            raise RuntimeError(f"SQLite 数据库缺少核心数据表: {missing}")

        counts: Dict[str, int] = {}
        for tbl in _REQUIRED_SQLITE_TABLES:
            cur.execute(f"SELECT COUNT(*) FROM [{tbl}]")
            counts[tbl] = int(cur.fetchone()[0])
        if counts["cards"] <= 0 or counts["p_idols"] <= 0:
            raise RuntimeError(f"SQLite 核心数据表为空: {counts}")
        return counts
    finally:
        conn.close()


def collect_local_demo_files(app_root: Path) -> List[Tuple[str, Path]]:
    demo_dir = (app_root / "demo").resolve()
    if not demo_dir.is_dir():
        return []
    out: List[Tuple[str, Path]] = []
    for f in sorted(demo_dir.rglob("*")):
        if not f.is_file():
            continue
        rel_posix = f.relative_to(app_root.resolve()).as_posix()
        if not _is_safe_demo_rel_path(rel_posix):
            continue
        out.append((rel_posix, f))
    out.sort(key=lambda item: item[0])
    return out


def compute_local_demo_fingerprint(app_root: Path) -> Tuple[str, int]:
    files = collect_local_demo_files(app_root)
    h = hashlib.sha256()
    for rel_posix, path in files:
        file_sha, _ = sha256_file(path)
        h.update(f"{rel_posix}:{file_sha}\n".encode("utf-8"))
    return h.hexdigest(), len(files)


def detect_local_app_version(app_root: Path) -> str:
    cargo_toml = app_root / "desktop_app" / "Cargo.toml"
    if cargo_toml.is_file():
        in_pkg = False
        for line in cargo_toml.read_text(encoding="utf-8", errors="replace").splitlines():
            s = line.strip()
            if s.startswith("["):
                in_pkg = s == "[package]"
                continue
            if in_pkg:
                m = re.match(r'^version\s*=\s*"([^"]+)"', s)
                if m:
                    return m.group(1).strip()
    return CURRENT_APP_VERSION


def detect_installed_rust_version() -> str:
    try:
        mod = sys.modules.get("gakumas_sim_rs")
        if mod is not None:
            v = str(getattr(mod, "__version__", "") or "").strip()
            if v:
                return v
    except Exception:
        pass
    try:
        return str(importlib.metadata.version("gakumas_sim_rs") or "").strip()
    except Exception:
        return ""


def _current_abi_and_platform() -> Tuple[str, str]:
    abi = f"cp{sys.version_info.major}{sys.version_info.minor}"
    plat = (
        "win_amd64"
        if (sys.platform == "win32" and platform.machine().lower() in ("amd64", "x86_64"))
        else ""
    )
    return abi, plat


def _select_compatible_wheel(wheels: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not wheels:
        return None
    abi, plat = _current_abi_and_platform()
    matches: List[Dict[str, Any]] = []
    for w in wheels:
        if not isinstance(w, dict):
            continue
        fname = str(w.get("filename") or "").strip()
        if not _SAFE_WHEEL_RE.match(fname):
            continue
        name_l = fname.lower()
        if plat and plat not in name_l:
            continue
        if abi not in name_l and "abi3" not in name_l:
            continue
        matches.append(w)
    if not matches:
        return None
    matches.sort(key=lambda item: parse_version_tuple(str(item.get("version") or "")), reverse=True)
    return matches[0]


def _http_fetch_bytes(
    urls: Sequence[str],
    *,
    timeout: float = 20.0,
    retries: int = 2,
    expected_sha256: Optional[str] = None,
) -> Tuple[bytes, str]:
    """
    Fetch bytes from the first working URL in `urls`, with retries, optional proxy-bypass
    fallback, and optional SHA-256 verification. Returns (bytes, used_url).
    """
    errors: List[str] = []
    headers = {
        "User-Agent": f"AutoGakumas-Updater/{CURRENT_APP_VERSION}",
        "Accept": "*/*",
    }

    for url in urls:
        if not url:
            continue
        for attempt in range(max(1, retries)):
            bypass_proxy = attempt > 0
            req = Request(url, headers=headers, method="GET")
            try:
                if bypass_proxy:
                    opener = build_opener(ProxyHandler({}))
                    resp_ctx = opener.open(req, timeout=timeout)
                else:
                    resp_ctx = urlopen(req, timeout=timeout)
                with resp_ctx as resp:
                    status = int(getattr(resp, "status", 200))
                    if status < 200 or status >= 300:
                        raise RuntimeError(f"HTTP {status}")
                    data = resp.read()
                if expected_sha256:
                    actual = sha256_bytes(data)
                    if actual.lower() != expected_sha256.lower():
                        raise RuntimeError(
                            f"SHA-256 校验失败: 期望 {expected_sha256[:12]}..., 实际 {actual[:12]}..."
                        )
                return data, url
            except HTTPError as exc:
                errors.append(f"{url} -> HTTP {exc.code}")
                if exc.code in (400, 403, 404):
                    break  # Don't retry permanent client/not-found errors on same URL
            except (URLError, TimeoutError, OSError, RuntimeError) as exc:
                errors.append(f"{url} -> {exc}")
                if attempt + 1 < retries:
                    time.sleep(0.4 * (attempt + 1))

    raise RuntimeError("所有更新源均下载失败: " + " | ".join(errors[-4:]))


def _http_download_to_file(
    urls: Sequence[str],
    dest_path: Path,
    *,
    timeout: float = 45.0,
    retries: int = 2,
    expected_sha256: Optional[str] = None,
    on_bytes: Optional[Callable[[int, int], None]] = None,
) -> Tuple[Path, str, int]:
    """Stream-download from the first working URL to `dest_path` with SHA-256 verification."""
    errors: List[str] = []
    headers = {
        "User-Agent": f"AutoGakumas-Updater/{CURRENT_APP_VERSION}",
        "Accept": "*/*",
    }
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    for url in urls:
        if not url:
            continue
        for attempt in range(max(1, retries)):
            bypass_proxy = attempt > 0
            req = Request(url, headers=headers, method="GET")
            tmp_part = dest_path.with_suffix(dest_path.suffix + ".part")
            try:
                if bypass_proxy:
                    opener = build_opener(ProxyHandler({}))
                    resp_ctx = opener.open(req, timeout=timeout)
                else:
                    resp_ctx = urlopen(req, timeout=timeout)
                with resp_ctx as resp:
                    status = int(getattr(resp, "status", 200))
                    if status < 200 or status >= 300:
                        raise RuntimeError(f"HTTP {status}")
                    total_hdr = resp.headers.get("Content-Length")
                    total_bytes = int(total_hdr) if (total_hdr and total_hdr.isdigit()) else 0
                    h = hashlib.sha256()
                    written = 0
                    with open(tmp_part, "wb") as out_fh:
                        while True:
                            chunk = resp.read(256 * 1024)
                            if not chunk:
                                break
                            out_fh.write(chunk)
                            h.update(chunk)
                            written += len(chunk)
                            if on_bytes is not None:
                                on_bytes(written, total_bytes)
                actual_sha = h.hexdigest()
                if expected_sha256 and actual_sha.lower() != expected_sha256.lower():
                    raise RuntimeError(
                        f"SHA-256 校验失败: 期望 {expected_sha256[:12]}..., 实际 {actual_sha[:12]}..."
                    )
                os.replace(tmp_part, dest_path)
                return dest_path, url, written
            except HTTPError as exc:
                errors.append(f"{url} -> HTTP {exc.code}")
                if tmp_part.exists():
                    try:
                        tmp_part.unlink()
                    except OSError:
                        pass
                if exc.code in (400, 403, 404):
                    break
            except (URLError, TimeoutError, OSError, RuntimeError) as exc:
                errors.append(f"{url} -> {exc}")
                if tmp_part.exists():
                    try:
                        tmp_part.unlink()
                    except OSError:
                        pass
                if attempt + 1 < retries:
                    time.sleep(0.5 * (attempt + 1))

    raise RuntimeError("所有更新源均下载失败: " + " | ".join(errors[-4:]))


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.upd.{os.getpid()}.tmp"
    try:
        tmp.write_bytes(data)
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _atomic_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.upd.{os.getpid()}.tmp"
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


class HotUpdateManager:
    """
    Stateful coordinator for checking, downloading, verifying, applying, and rolling back
    layered AutoGakumas hot-updates.
    """

    def __init__(
        self,
        app_root: Optional[Path] = None,
        *,
        mirror_url: str = DEFAULT_MIRROR_URL,
        repo: str = DEFAULT_GITHUB_REPO,
        data_tag: str = DEFAULT_DATA_TAG,
        enable_github_fallback: bool = True,
        is_busy_fn: Optional[Callable[[], bool]] = None,
        before_db_swap_fn: Optional[Callable[[], None]] = None,
        after_db_swap_fn: Optional[Callable[[], None]] = None,
        on_status_change: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        self.app_root = (app_root or PROJECT_ROOT).resolve()
        self.mirror_url = normalize_mirror_url(mirror_url)
        self.repo = repo
        self.data_tag = data_tag
        self.enable_github_fallback = bool(enable_github_fallback)

        self._is_busy_fn = is_busy_fn
        self._before_db_swap_fn = before_db_swap_fn
        self._after_db_swap_fn = after_db_swap_fn
        self._on_status_change = on_status_change

        self.lock = threading.RLock()
        self._db_hash_cache: Optional[Tuple[int, int, str]] = None
        self._last_check_result: Optional[Dict[str, Any]] = None
        self._last_manifest: Optional[Dict[str, Any]] = None
        self._last_assets_index: Optional[Dict[str, Any]] = None
        self._worker_thread: Optional[threading.Thread] = None

        self._job: Dict[str, Any] = {
            "state": "idle",  # idle | checking | downloading | verifying | applying | completed | error
            "phase": "",
            "message": "尚未检查更新",
            "percent": 0,
            "current": 0,
            "total": 0,
            "error": "",
            "requires_restart": False,
            "updated_layers": [],
            "started_at": "",
            "finished_at": "",
        }

    @property
    def state_path(self) -> Path:
        return self.app_root / UPDATE_STATE_FILENAME

    @property
    def backup_dir(self) -> Path:
        return self.app_root / UPDATE_BACKUP_DIRNAME

    @property
    def tmp_dir(self) -> Path:
        return self.app_root / UPDATE_TMP_DIRNAME

    def configure(
        self,
        *,
        mirror_url: Optional[str] = None,
        data_tag: Optional[str] = None,
        enable_github_fallback: Optional[bool] = None,
    ) -> Dict[str, Any]:
        with self.lock:
            if mirror_url is not None:
                self.mirror_url = normalize_mirror_url(mirror_url)
            if data_tag is not None:
                clean_tag = str(data_tag).strip() or DEFAULT_DATA_TAG
                if not _SAFE_REF_RE.match(clean_tag):
                    raise ValueError(f"无效的更新通道标签: {clean_tag!r}")
                self.data_tag = clean_tag
            if enable_github_fallback is not None:
                self.enable_github_fallback = bool(enable_github_fallback)
            return self.get_config()

    def get_config(self) -> Dict[str, Any]:
        with self.lock:
            return {
                "mirror_url": self.mirror_url,
                "default_mirror_url": DEFAULT_MIRROR_URL,
                "repo": self.repo,
                "data_tag": self.data_tag,
                "enable_github_fallback": self.enable_github_fallback,
            }

    def _read_local_state(self) -> Dict[str, Any]:
        if not self.state_path.is_file():
            return {}
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8-sig"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _write_local_state(self, data: Dict[str, Any]) -> None:
        raw = (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        _atomic_write_bytes(self.state_path, raw)

    def _get_local_db_sha256(self) -> Tuple[str, int]:
        db_path = self.app_root / "gakumas_library.db"
        if not db_path.is_file():
            return "", 0
        st = db_path.stat()
        cached = self._db_hash_cache
        if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
            return cached[2], st.st_size
        h, sz = sha256_file(db_path)
        self._db_hash_cache = (st.st_mtime_ns, sz, h)
        return h, sz

    def _has_backup(self) -> bool:
        return (self.backup_dir / "backup_meta.json").is_file()

    def _read_backup_meta(self) -> Optional[Dict[str, Any]]:
        meta_file = self.backup_dir / "backup_meta.json"
        if not meta_file.is_file():
            return None
        try:
            data = json.loads(meta_file.read_text(encoding="utf-8-sig"))
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    def get_local_info(self) -> Dict[str, Any]:
        local_state = self._read_local_state()
        db_sha, db_size = self._get_local_db_sha256()
        code_sha, code_count = compute_local_demo_fingerprint(self.app_root)
        app_ver = detect_local_app_version(self.app_root)
        rust_ver = detect_installed_rust_version()
        backup_meta = self._read_backup_meta()
        return {
            "app_version": app_ver,
            "data_version": str(local_state.get("data_version") or "本地内置版本"),
            "code_version": str(local_state.get("code_version") or app_ver),
            "rust_wheel_version": rust_ver,
            "db_sha256": db_sha,
            "db_size": db_size,
            "code_content_sha256": code_sha,
            "code_file_count": code_count,
            "last_updated_at": str(local_state.get("updated_at") or ""),
            "backup_available": backup_meta is not None,
            "backup_created_at": str((backup_meta or {}).get("created_at") or ""),
        }

    def get_status(self) -> Dict[str, Any]:
        with self.lock:
            return {
                "ok": True,
                "config": self.get_config(),
                "local": self.get_local_info(),
                "job": dict(self._job),
                "last_check": dict(self._last_check_result) if self._last_check_result else None,
            }

    def _set_job(self, **updates: Any) -> None:
        with self.lock:
            self._job.update(updates)
            snapshot = self.get_status()
        if self._on_status_change is not None:
            try:
                self._on_status_change(snapshot)
            except Exception:
                pass

    def _manifest_urls(self, tag: str, refresh: bool = True) -> List[str]:
        q_tag = quote(tag, safe="")
        refresh_part = "&refresh=1" if refresh else ""
        urls = [f"{self.mirror_url}/v1/manifest.json?tag={q_tag}{refresh_part}"]
        if self.enable_github_fallback:
            urls.append(f"https://github.com/{self.repo}/releases/download/{q_tag}/update_manifest.json")
        return urls

    def _pack_urls(self, filename: str, tag: str) -> List[str]:
        q_tag = quote(tag, safe="")
        q_file = quote(filename, safe="")
        urls = [f"{self.mirror_url}/v1/pack/{q_file}?tag={q_tag}"]
        if self.enable_github_fallback:
            urls.append(f"https://github.com/{self.repo}/releases/download/{q_tag}/{q_file}")
        return urls

    def _asset_urls(self, git_ref: str, rel_path: str) -> List[str]:
        q_ref = quote(git_ref, safe="")
        q_rel = "/".join(quote(seg, safe="") for seg in rel_path.split("/"))
        urls = [f"{self.mirror_url}/v1/asset/{q_ref}/{q_rel}"]
        if self.enable_github_fallback:
            urls.append(f"https://raw.githubusercontent.com/{self.repo}/{q_ref}/{q_rel}")
        return urls

    def _installer_urls(self, tag: str, filename: str) -> List[str]:
        q_tag = quote(tag, safe="")
        q_file = quote(filename, safe="")
        urls = [f"{self.mirror_url}/v1/release/{q_tag}/{q_file}"]
        if self.enable_github_fallback:
            urls.append(f"https://github.com/{self.repo}/releases/download/{q_tag}/{q_file}")
        return urls

    def _diff_assets(
        self,
        assets_index: Dict[str, Any],
        *,
        verify_all_hashes: bool = False,
    ) -> Tuple[List[Dict[str, Any]], int]:
        files_map = assets_index.get("files")
        if not isinstance(files_map, dict):
            return [], 0

        delta: List[Dict[str, Any]] = []
        total_bytes = 0
        for rel_path, meta in files_map.items():
            if not isinstance(meta, dict):
                continue
            rel_s = str(rel_path).strip()
            if not _is_safe_rel_path(rel_s) or not _SAFE_ASSET_RE.match(rel_s):
                continue
            exp_sha = str(meta.get("sha256") or "").strip().lower()
            exp_size = int(meta.get("size") or 0)
            local_file = (self.app_root / Path(*rel_s.split("/"))).resolve()
            if not local_file.is_relative_to(self.app_root):
                continue

            needs_download = False
            reason = ""
            if not local_file.is_file():
                needs_download = True
                reason = "missing"
            else:
                st = local_file.stat()
                if st.st_size != exp_size:
                    needs_download = True
                    reason = "size_changed"
                elif verify_all_hashes or rel_s.endswith(".json"):
                    local_sha, _ = sha256_file(local_file)
                    if exp_sha and local_sha.lower() != exp_sha:
                        needs_download = True
                        reason = "hash_changed"

            if needs_download:
                delta.append({
                    "path": rel_s,
                    "sha256": exp_sha,
                    "size": exp_size,
                    "reason": reason,
                })
                total_bytes += exp_size

        return delta, total_bytes

    def check_for_updates(
        self,
        *,
        verify_all_hashes: bool = False,
        refresh: bool = True,
    ) -> Dict[str, Any]:
        """Fetch remote manifest & diff all 4 layers against local installation."""
        with self.lock:
            if self._job["state"] in ("downloading", "verifying", "applying"):
                raise RuntimeError("热更新正在执行中，请等待当前任务完成")

        self._set_job(
            state="checking",
            phase="manifest",
            message="正在连接 Cloudflare 更新源检查最新版本...",
            percent=10,
            error="",
        )

        try:
            tag = self.data_tag
            raw_manifest, manifest_src = _http_fetch_bytes(
                self._manifest_urls(tag, refresh=refresh),
                timeout=18.0,
                retries=2,
            )
            manifest = json.loads(raw_manifest.decode("utf-8"))
            if not isinstance(manifest, dict) or int(manifest.get("schema_version") or 0) < 1:
                raise RuntimeError("远程 update_manifest.json 格式无效")

            effective_tag = str(manifest.get("data_tag") or tag).strip() or tag
            local_info = self.get_local_info()

            # Compatibility check against running AutoGakumas.exe
            app_min_ver = str(manifest.get("app_min_version") or "0.0.0").strip()
            requires_full_installer = (
                bool(app_min_ver)
                and parse_version_tuple(local_info["app_version"]) < parse_version_tuple(app_min_ver)
            )

            # Layer 1: DB diff
            db_meta = manifest.get("db") if isinstance(manifest.get("db"), dict) else {}
            db_raw_sha = str(db_meta.get("raw_sha256") or "").strip().lower()
            db_needed = bool(db_raw_sha) and (local_info["db_sha256"].lower() != db_raw_sha)
            db_download_bytes = int(db_meta.get("gz_size") or 0) if db_needed else 0

            # Layer 2: Incremental assets diff
            assets_meta = manifest.get("assets_index") if isinstance(manifest.get("assets_index"), dict) else {}
            assets_index_obj: Optional[Dict[str, Any]] = None
            asset_delta: List[Dict[str, Any]] = []
            asset_download_bytes = 0
            if assets_meta.get("filename"):
                self._set_job(
                    phase="assets_index",
                    message="正在比对增量卡面与数据资源索引...",
                    percent=45,
                )
                idx_gz_bytes, _ = _http_fetch_bytes(
                    self._pack_urls(str(assets_meta["filename"]), effective_tag),
                    timeout=25.0,
                    retries=2,
                    expected_sha256=str(assets_meta.get("gz_sha256") or "") or None,
                )
                idx_raw = gzip.decompress(idx_gz_bytes)
                exp_raw_sha = str(assets_meta.get("raw_sha256") or "").strip().lower()
                if exp_raw_sha and sha256_bytes(idx_raw).lower() != exp_raw_sha:
                    raise RuntimeError("assets_index.json 解压后 SHA-256 校验失败")
                assets_index_obj = json.loads(idx_raw.decode("utf-8"))
                asset_delta, asset_download_bytes = self._diff_assets(
                    assets_index_obj,
                    verify_all_hashes=verify_all_hashes,
                )

            # Layer 3: Python runtime & WebUI code pack diff
            code_meta = manifest.get("code_pack") if isinstance(manifest.get("code_pack"), dict) else {}
            code_content_sha = str(code_meta.get("content_sha256") or "").strip().lower()
            code_needed = bool(code_content_sha) and (
                local_info["code_content_sha256"].lower() != code_content_sha
            )
            code_download_bytes = int(code_meta.get("size") or 0) if code_needed else 0

            # Layer 4: Optional Rust PyO3 wheel diff
            wheels_list = manifest.get("rust_wheels") if isinstance(manifest.get("rust_wheels"), list) else []
            compat_wheel = _select_compatible_wheel(wheels_list)
            wheel_needed = False
            wheel_download_bytes = 0
            if compat_wheel is not None:
                remote_w_ver = str(compat_wheel.get("version") or "").strip()
                local_w_ver = local_info["rust_wheel_version"]
                if not local_w_ver or parse_version_tuple(local_w_ver) < parse_version_tuple(remote_w_ver):
                    wheel_needed = True
                    wheel_download_bytes = int(compat_wheel.get("size") or 0)

            has_updates = bool(db_needed or asset_delta or code_needed or wheel_needed)
            total_download_bytes = (
                db_download_bytes + asset_download_bytes + code_download_bytes + wheel_download_bytes
            )

            full_inst = manifest.get("full_installer") if isinstance(manifest.get("full_installer"), dict) else {}
            inst_tag = str(full_inst.get("tag") or f"v{manifest.get('app_version') or CURRENT_APP_VERSION}")
            inst_file = str(full_inst.get("filename") or "")
            installer_download_urls = (
                self._installer_urls(inst_tag, inst_file) if inst_file else []
            )

            result: Dict[str, Any] = {
                "ok": True,
                "checked_at": _utc_now_iso(),
                "source_url": manifest_src,
                "has_updates": has_updates,
                "requires_full_installer": requires_full_installer,
                "requires_restart": bool(code_needed or wheel_needed),
                "total_download_bytes": total_download_bytes,
                "local": local_info,
                "remote": {
                    "data_version": str(manifest.get("data_version") or ""),
                    "code_version": str(manifest.get("code_version") or ""),
                    "app_version": str(manifest.get("app_version") or ""),
                    "app_min_version": app_min_ver,
                    "rust_wheel_version": str(manifest.get("rust_wheel_version") or ""),
                    "git_sha": str(manifest.get("git_sha") or ""),
                    "published_at": str(manifest.get("published_at") or ""),
                    "changelog": list(manifest.get("changelog") or []),
                    "db_counts": dict(db_meta.get("counts") or {}),
                    "full_installer": {
                        "tag": inst_tag,
                        "filename": inst_file,
                        "release_url": str(full_inst.get("release_url") or ""),
                        "mirror_url": installer_download_urls[0] if installer_download_urls else "",
                    },
                },
                "layers": {
                    "db": {
                        "needed": db_needed,
                        "download_bytes": db_download_bytes,
                        "raw_size": int(db_meta.get("raw_size") or 0),
                        "filename": str(db_meta.get("filename") or ""),
                        "counts": dict(db_meta.get("counts") or {}),
                    },
                    "assets": {
                        "needed": len(asset_delta) > 0,
                        "missing_count": len(asset_delta),
                        "download_bytes": asset_download_bytes,
                        "total_indexed": int(assets_meta.get("total_files") or 0),
                        "sample_paths": [item["path"] for item in asset_delta[:8]],
                    },
                    "code": {
                        "needed": code_needed,
                        "download_bytes": code_download_bytes,
                        "file_count": int(code_meta.get("file_count") or 0),
                        "filename": str(code_meta.get("filename") or ""),
                    },
                    "rust_wheel": {
                        "needed": wheel_needed,
                        "download_bytes": wheel_download_bytes,
                        "filename": str(compat_wheel.get("filename") or "") if compat_wheel else "",
                        "version": str(compat_wheel.get("version") or "") if compat_wheel else "",
                    },
                },
                "_asset_delta_count": len(asset_delta),
            }

            with self.lock:
                self._last_manifest = manifest
                self._last_assets_index = assets_index_obj
                self._last_check_result = result
                self._asset_delta_cache = asset_delta
                self._compat_wheel_cache = compat_wheel

            summary_msg = (
                "当前已是最新版本，无需更新"
                if not has_updates
                else (
                    f"检测到新版基础程序要求 (>={app_min_ver})，请下载完整安装包"
                    if requires_full_installer
                    else f"发现可热更新内容（预计下载 {total_download_bytes / 1024:.1f} KB）"
                )
            )
            self._set_job(
                state="idle",
                phase="checked",
                message=summary_msg,
                percent=100,
                error="",
            )
            return result
        except Exception as exc:
            logger.warning("Hot-update check failed: %s", exc)
            self._set_job(
                state="error",
                phase="check_failed",
                message=f"检查更新失败: {exc}",
                percent=0,
                error=str(exc),
            )
            raise

    def start_apply(
        self,
        *,
        apply_db: bool = True,
        apply_assets: bool = True,
        apply_code: bool = True,
        apply_wheel: bool = True,
        blocking: bool = False,
    ) -> Dict[str, Any]:
        """Start applying updates in background (or synchronously when `blocking=True`)."""
        if self._is_busy_fn is not None and self._is_busy_fn():
            raise RuntimeError("自动化任务正在运行中，请先停止任务后再执行热更新")

        with self.lock:
            if self._job["state"] in ("downloading", "verifying", "applying"):
                return {"ok": True, "already_running": True, "status": self.get_status()}
            if self._last_manifest is None or self._last_check_result is None:
                need_check = True
            else:
                need_check = False

        if need_check:
            self.check_for_updates(refresh=True)

        with self.lock:
            chk = self._last_check_result or {}
            if chk.get("requires_full_installer"):
                raise RuntimeError(
                    f"远程更新要求基础客户端 >= {chk.get('remote', {}).get('app_min_version')}，"
                    "请先下载最新完整安装包升级 AutoGakumas.exe"
                )
            if not chk.get("has_updates"):
                self._set_job(
                    state="completed",
                    phase="up_to_date",
                    message="当前已是最新版本，无需更新",
                    percent=100,
                    requires_restart=False,
                    updated_layers=[],
                    error="",
                )
                return {"ok": True, "up_to_date": True, "status": self.get_status()}

        opts = {
            "apply_db": bool(apply_db),
            "apply_assets": bool(apply_assets),
            "apply_code": bool(apply_code),
            "apply_wheel": bool(apply_wheel),
        }

        if blocking:
            self._run_apply_worker(opts)
            st = self.get_status()
            if st["job"]["state"] == "error":
                raise RuntimeError(st["job"]["error"] or "热更新应用失败")
            return {"ok": True, "status": st}

        self._set_job(
            state="downloading",
            phase="starting",
            message="正在准备增量热更新...",
            percent=2,
            error="",
            requires_restart=False,
            updated_layers=[],
            started_at=_utc_now_iso(),
            finished_at="",
        )
        t = threading.Thread(
            target=self._run_apply_worker,
            args=(opts,),
            name="autogakumas-hot-updater",
            daemon=True,
        )
        self._worker_thread = t
        t.start()
        return {"ok": True, "started": True, "status": self.get_status()}

    def _run_apply_worker(self, opts: Dict[str, bool]) -> None:
        job_id = f"upd_{int(time.time() * 1000)}_{os.getpid()}"
        stage_dir = self.tmp_dir / job_id
        backup_created = False
        db_closed = False

        try:
            if self._is_busy_fn is not None and self._is_busy_fn():
                raise RuntimeError("自动化任务正在运行中，已取消热更新")

            with self.lock:
                manifest = dict(self._last_manifest or {})
                chk = dict(self._last_check_result or {})
                asset_delta = list(getattr(self, "_asset_delta_cache", []) or [])
                compat_wheel = getattr(self, "_compat_wheel_cache", None)

            if not manifest:
                raise RuntimeError("缺少更新清单，请先重新检查更新")

            effective_tag = str(manifest.get("data_tag") or self.data_tag).strip() or self.data_tag
            layers_chk = chk.get("layers") or {}

            do_db = opts["apply_db"] and bool((layers_chk.get("db") or {}).get("needed"))
            do_assets = opts["apply_assets"] and len(asset_delta) > 0
            do_code = opts["apply_code"] and bool((layers_chk.get("code") or {}).get("needed"))
            do_wheel = opts["apply_wheel"] and bool((layers_chk.get("rust_wheel") or {}).get("needed")) and compat_wheel is not None

            if not (do_db or do_assets or do_code or do_wheel):
                self._set_job(
                    state="completed",
                    phase="up_to_date",
                    message="所选更新层均已是最新状态",
                    percent=100,
                    finished_at=_utc_now_iso(),
                )
                return

            stage_dir.mkdir(parents=True, exist_ok=True)
            staged_db_path: Optional[Path] = None
            staged_assets: List[Tuple[str, Path]] = []
            staged_demo_files: List[Tuple[str, Path]] = []
            staged_wheel_path: Optional[Path] = None

            # ---------- STAGE 1: Download & verify Layer 1 (DB) ----------
            if do_db:
                db_meta = manifest["db"]
                self._set_job(
                    state="downloading",
                    phase="db",
                    message=f"正在下载数据库 ({db_meta['filename']}, {db_meta['gz_size'] / 1024:.0f} KB)...",
                    percent=10,
                )
                gz_path = stage_dir / db_meta["filename"]
                _http_download_to_file(
                    self._pack_urls(db_meta["filename"], effective_tag),
                    gz_path,
                    expected_sha256=db_meta.get("gz_sha256"),
                )
                self._set_job(
                    state="verifying",
                    phase="db_verify",
                    message="正在解压并校验 SQLite 数据库完整性...",
                    percent=22,
                )
                staged_db_path = stage_dir / "gakumas_library.db"
                with gzip.open(gz_path, "rb") as gz_in, open(staged_db_path, "wb") as db_out:
                    shutil.copyfileobj(gz_in, db_out, length=1024 * 1024)
                actual_db_sha, _ = sha256_file(staged_db_path)
                exp_db_sha = str(db_meta.get("raw_sha256") or "").strip().lower()
                if exp_db_sha and actual_db_sha.lower() != exp_db_sha:
                    raise RuntimeError("解压后的 gakumas_library.db SHA-256 校验失败")
                validate_sqlite_database(staged_db_path)

            # ---------- STAGE 2: Download & verify Layer 2 (Delta Assets) ----------
            if do_assets:
                git_ref = str(
                    (manifest.get("assets_index") or {}).get("git_ref")
                    or manifest.get("git_sha")
                    or "main"
                ).strip()
                if not _SAFE_REF_RE.match(git_ref):
                    raise RuntimeError(f"无效的资源 git_ref: {git_ref!r}")

                total_assets = len(asset_delta)
                completed_assets = 0
                progress_lock = threading.Lock()
                assets_stage_root = stage_dir / "assets"
                assets_stage_root.mkdir(parents=True, exist_ok=True)

                self._set_job(
                    state="downloading",
                    phase="assets",
                    message=f"正在增量下载缺失/更新资源 (0/{total_assets})...",
                    percent=28,
                    current=0,
                    total=total_assets,
                )

                def _fetch_one_asset(item: Dict[str, Any]) -> Tuple[str, Path]:
                    rel = str(item["path"])
                    if not _is_safe_rel_path(rel) or not _SAFE_ASSET_RE.match(rel):
                        raise RuntimeError(f"拒绝非法资源路径: {rel!r}")
                    dst = (assets_stage_root / Path(*rel.split("/"))).resolve()
                    if not dst.is_relative_to(assets_stage_root.resolve()):
                        raise RuntimeError(f"资源路径越界: {rel!r}")
                    data, _ = _http_fetch_bytes(
                        self._asset_urls(git_ref, rel),
                        timeout=25.0,
                        retries=2,
                        expected_sha256=str(item.get("sha256") or "") or None,
                    )
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(data)
                    return rel, dst

                max_workers = min(6, max(1, total_assets))
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    futs = [pool.submit(_fetch_one_asset, item) for item in asset_delta]
                    for fut in as_completed(futs):
                        rel_done, dst_done = fut.result()
                        staged_assets.append((rel_done, dst_done))
                        with progress_lock:
                            completed_assets += 1
                            pct = 28 + int(34 * completed_assets / max(1, total_assets))
                            self._set_job(
                                state="downloading",
                                phase="assets",
                                message=f"正在增量下载资源 ({completed_assets}/{total_assets})...",
                                percent=pct,
                                current=completed_assets,
                                total=total_assets,
                            )

            # ---------- STAGE 3: Download & verify Layer 3 (Python Code Pack) ----------
            if do_code:
                code_meta = manifest["code_pack"]
                self._set_job(
                    state="downloading",
                    phase="code",
                    message=f"正在下载核心逻辑与界面热更新包 ({code_meta['size'] / 1024:.0f} KB)...",
                    percent=66,
                )
                zip_path = stage_dir / code_meta["filename"]
                _http_download_to_file(
                    self._pack_urls(code_meta["filename"], effective_tag),
                    zip_path,
                    expected_sha256=code_meta.get("sha256"),
                )
                self._set_job(
                    state="verifying",
                    phase="code_verify",
                    message="正在校验代码更新包路径安全与内容哈希...",
                    percent=74,
                )
                code_stage_root = stage_dir / "code_root"
                code_stage_root.mkdir(parents=True, exist_ok=True)
                content_hash = hashlib.sha256()

                with zipfile.ZipFile(zip_path, "r") as zf:
                    members = sorted(
                        (info for info in zf.infolist() if not info.is_dir()),
                        key=lambda i: i.filename,
                    )
                    if not members:
                        raise RuntimeError("demo_bundle.zip 内容为空")
                    for info in members:
                        rel_posix = info.filename.replace("\\", "/")
                        if not _is_safe_demo_rel_path(rel_posix):
                            raise RuntimeError(f"demo_bundle.zip 包含禁止路径: {rel_posix!r}")
                        raw_bytes = zf.read(info)
                        f_sha = sha256_bytes(raw_bytes)
                        content_hash.update(f"{rel_posix}:{f_sha}\n".encode("utf-8"))
                        dst = (code_stage_root / Path(*rel_posix.split("/"))).resolve()
                        if not dst.is_relative_to(code_stage_root.resolve()):
                            raise RuntimeError(f"demo_bundle.zip 解压路径越界: {rel_posix!r}")
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        dst.write_bytes(raw_bytes)
                        staged_demo_files.append((rel_posix, dst))

                exp_content_sha = str(code_meta.get("content_sha256") or "").strip().lower()
                if exp_content_sha and content_hash.hexdigest().lower() != exp_content_sha:
                    raise RuntimeError("demo_bundle.zip 解压后内容指纹校验失败")

            # ---------- STAGE 4: Download & verify Layer 4 (Rust Wheel) ----------
            if do_wheel and compat_wheel is not None:
                whl_name = str(compat_wheel["filename"])
                self._set_job(
                    state="downloading",
                    phase="wheel",
                    message=f"正在下载新版 Rust 加速模块 ({whl_name})...",
                    percent=80,
                )
                staged_wheel_path = stage_dir / whl_name
                _http_download_to_file(
                    self._pack_urls(whl_name, effective_tag),
                    staged_wheel_path,
                    expected_sha256=compat_wheel.get("sha256"),
                )

            # Re-verify no active automation started during download
            if self._is_busy_fn is not None and self._is_busy_fn():
                raise RuntimeError("检测到自动化任务已启动，为保证安全已中止写入阶段")

            # ---------- STAGE 5: Backup existing files & atomic swap ----------
            self._set_job(
                state="applying",
                phase="backup",
                message="正在创建回滚备份并执行原子替换（保留全部 configs/ 与 logs/）...",
                percent=86,
            )

            prev_state = self._read_local_state()
            backup_meta = self._create_backup(
                include_db=do_db,
                asset_rels=[rel for rel, _ in staged_assets],
                include_code=do_code,
                prev_state=prev_state,
            )
            backup_created = True
            updated_layers: List[str] = []

            try:
                if do_db and staged_db_path is not None:
                    if self._before_db_swap_fn is not None:
                        self._before_db_swap_fn()
                        db_closed = True
                    _atomic_copy_file(staged_db_path, self.app_root / "gakumas_library.db")
                    self._db_hash_cache = None
                    updated_layers.append("db")

                if do_assets and staged_assets:
                    added_assets: List[str] = []
                    for rel_posix, src_file in staged_assets:
                        target_file = (self.app_root / Path(*rel_posix.split("/"))).resolve()
                        if not target_file.is_relative_to(self.app_root):
                            raise RuntimeError(f"资源写入路径越界: {rel_posix}")
                        if not target_file.exists():
                            added_assets.append(rel_posix)
                        _atomic_copy_file(src_file, target_file)
                    backup_meta["added_assets"] = added_assets
                    updated_layers.append("assets")

                if do_code and staged_demo_files:
                    prev_demo_set = set(backup_meta.get("previous_demo_files") or [])
                    new_demo_set = {rel for rel, _ in staged_demo_files}
                    added_demo = sorted(new_demo_set - prev_demo_set)
                    removed_demo = sorted(prev_demo_set - new_demo_set)
                    for rel_posix, src_file in staged_demo_files:
                        target_file = (self.app_root / Path(*rel_posix.split("/"))).resolve()
                        if not target_file.is_relative_to((self.app_root / "demo").resolve()):
                            raise RuntimeError(f"代码写入路径越界: {rel_posix}")
                        _atomic_copy_file(src_file, target_file)
                    for obsolete_rel in removed_demo:
                        if not _is_safe_demo_rel_path(obsolete_rel):
                            continue
                        obs_path = (self.app_root / Path(*obsolete_rel.split("/"))).resolve()
                        if obs_path.is_file() and obs_path.is_relative_to((self.app_root / "demo").resolve()):
                            try:
                                obs_path.unlink()
                            except OSError:
                                pass
                    backup_meta["added_demo_files"] = added_demo
                    updated_layers.append("code")

                if do_wheel and staged_wheel_path is not None:
                    wheels_dir = self.app_root / "wheels"
                    wheels_dir.mkdir(parents=True, exist_ok=True)
                    _atomic_copy_file(staged_wheel_path, wheels_dir / staged_wheel_path.name)
                    updated_layers.append("rust_wheel")

                # Persist final backup metadata with newly added file lists for clean rollback
                _atomic_write_bytes(
                    self.backup_dir / "backup_meta.json",
                    (json.dumps(backup_meta, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
                )
            except Exception as swap_exc:
                logger.exception("Hot-update swap failed; triggering automatic rollback")
                if backup_created:
                    try:
                        self._restore_from_backup_internal(db_already_closed=db_closed)
                    except Exception:
                        logger.exception("Automatic rollback also encountered an error")
                raise RuntimeError(f"写入更新失败（已自动回滚原版本）: {swap_exc}") from swap_exc
            finally:
                if db_closed and self._after_db_swap_fn is not None:
                    try:
                        self._after_db_swap_fn()
                    except Exception:
                        logger.exception("Failed to reopen DB after swap")

            # Even if only assets changed, reload catalog caches so new icons appear immediately
            if not db_closed and do_assets and self._after_db_swap_fn is not None:
                try:
                    self._after_db_swap_fn()
                except Exception:
                    logger.debug("Post-asset catalog reload skipped", exc_info=True)

            # Update local state file
            new_state = dict(prev_state)
            new_state.update({
                "schema_version": 1,
                "updated_at": _utc_now_iso(),
                "data_version": str(manifest.get("data_version") or prev_state.get("data_version") or ""),
                "code_version": str(manifest.get("code_version") or prev_state.get("code_version") or ""),
                "git_sha": str(manifest.get("git_sha") or prev_state.get("git_sha") or ""),
                "updated_layers": updated_layers,
            })
            if do_code and staged_demo_files:
                new_state["installed_demo_files"] = [rel for rel, _ in staged_demo_files]
            self._write_local_state(new_state)

            requires_restart = bool("code" in updated_layers or "rust_wheel" in updated_layers)
            done_msg = (
                "热更新完成！已更新核心代码/加速模块，请重启 AutoGakumas 使最新逻辑生效。"
                if requires_restart
                else "数据与资源热更新完成，已自动热重载生效，无需重启！"
            )

            with self.lock:
                self._last_check_result = None

            self._set_job(
                state="completed",
                phase="done",
                message=done_msg,
                percent=100,
                requires_restart=requires_restart,
                updated_layers=updated_layers,
                error="",
                finished_at=_utc_now_iso(),
            )
        except Exception as exc:
            logger.warning("Hot-update apply failed: %s", exc)
            self._set_job(
                state="error",
                phase="apply_failed",
                message=f"热更新失败: {exc}",
                percent=0,
                error=str(exc),
                finished_at=_utc_now_iso(),
            )
        finally:
            if stage_dir.exists():
                shutil.rmtree(stage_dir, ignore_errors=True)
            # Ensure demo/state was never created
            forbidden_state = self.app_root / "demo" / "state"
            if forbidden_state.exists():
                shutil.rmtree(forbidden_state, ignore_errors=True)

    def _create_backup(
        self,
        *,
        include_db: bool,
        asset_rels: Sequence[str],
        include_code: bool,
        prev_state: Dict[str, Any],
    ) -> Dict[str, Any]:
        if self.backup_dir.exists():
            shutil.rmtree(self.backup_dir)
        self.backup_dir.mkdir(parents=True, exist_ok=True)

        meta: Dict[str, Any] = {
            "created_at": _utc_now_iso(),
            "has_db": False,
            "backed_up_assets": [],
            "added_assets": [],
            "has_code": False,
            "previous_demo_files": [],
            "added_demo_files": [],
            "previous_state": prev_state,
        }

        if include_db:
            live_db = self.app_root / "gakumas_library.db"
            if live_db.is_file():
                shutil.copy2(live_db, self.backup_dir / "gakumas_library.db")
                meta["has_db"] = True

        backed_assets: List[str] = []
        for rel in asset_rels:
            live_file = (self.app_root / Path(*rel.split("/"))).resolve()
            if live_file.is_file() and live_file.is_relative_to(self.app_root):
                dst = self.backup_dir / "assets" / Path(*rel.split("/"))
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(live_file, dst)
                backed_assets.append(rel)
        meta["backed_up_assets"] = backed_assets

        if include_code:
            local_demo = collect_local_demo_files(self.app_root)
            prev_demo_rels: List[str] = []
            for rel, src in local_demo:
                dst = self.backup_dir / "code" / Path(*rel.split("/"))
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                prev_demo_rels.append(rel)
            meta["has_code"] = True
            meta["previous_demo_files"] = prev_demo_rels

        _atomic_write_bytes(
            self.backup_dir / "backup_meta.json",
            (json.dumps(meta, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
        )
        return meta

    def _restore_from_backup_internal(self, *, db_already_closed: bool = False) -> Dict[str, Any]:
        meta = self._read_backup_meta()
        if meta is None:
            raise RuntimeError("没有可用的历史更新备份可回滚")

        restored_layers: List[str] = []
        closed_here = False

        try:
            if meta.get("has_db"):
                bak_db = self.backup_dir / "gakumas_library.db"
                if bak_db.is_file():
                    if not db_already_closed and self._before_db_swap_fn is not None:
                        self._before_db_swap_fn()
                        closed_here = True
                    _atomic_copy_file(bak_db, self.app_root / "gakumas_library.db")
                    self._db_hash_cache = None
                    restored_layers.append("db")

            for rel in meta.get("backed_up_assets") or []:
                if not _is_safe_rel_path(rel) or not _SAFE_ASSET_RE.match(rel):
                    continue
                bak_f = self.backup_dir / "assets" / Path(*rel.split("/"))
                if bak_f.is_file():
                    _atomic_copy_file(bak_f, self.app_root / Path(*rel.split("/")))
            for added_rel in meta.get("added_assets") or []:
                if not _is_safe_rel_path(added_rel) or not _SAFE_ASSET_RE.match(added_rel):
                    continue
                live_f = (self.app_root / Path(*added_rel.split("/"))).resolve()
                if live_f.is_file() and live_f.is_relative_to(self.app_root):
                    try:
                        live_f.unlink()
                    except OSError:
                        pass
            if meta.get("backed_up_assets") or meta.get("added_assets"):
                restored_layers.append("assets")

            if meta.get("has_code"):
                for rel in meta.get("previous_demo_files") or []:
                    if not _is_safe_demo_rel_path(rel):
                        continue
                    bak_f = self.backup_dir / "code" / Path(*rel.split("/"))
                    if bak_f.is_file():
                        _atomic_copy_file(bak_f, self.app_root / Path(*rel.split("/")))
                for added_rel in meta.get("added_demo_files") or []:
                    if not _is_safe_demo_rel_path(added_rel):
                        continue
                    live_f = (self.app_root / Path(*added_rel.split("/"))).resolve()
                    if live_f.is_file() and live_f.is_relative_to((self.app_root / "demo").resolve()):
                        try:
                            live_f.unlink()
                        except OSError:
                            pass
                restored_layers.append("code")

            prev_state = meta.get("previous_state")
            if isinstance(prev_state, dict) and prev_state:
                self._write_local_state(prev_state)
            elif self.state_path.is_file():
                try:
                    self.state_path.unlink()
                except OSError:
                    pass
        finally:
            if closed_here and self._after_db_swap_fn is not None:
                self._after_db_swap_fn()
            elif not db_already_closed and not closed_here and self._after_db_swap_fn is not None:
                self._after_db_swap_fn()

        return {
            "ok": True,
            "restored_layers": restored_layers,
            "requires_restart": "code" in restored_layers,
        }

    def rollback_last_update(self) -> Dict[str, Any]:
        """Restore the previous snapshot captured right before the last hot-update."""
        if self._is_busy_fn is not None and self._is_busy_fn():
            raise RuntimeError("自动化任务正在运行中，请先停止任务后再执行回滚")

        with self.lock:
            if self._job["state"] in ("downloading", "verifying", "applying"):
                raise RuntimeError("热更新正在执行中，无法同时回滚")

        res = self._restore_from_backup_internal(db_already_closed=False)
        with self.lock:
            self._last_check_result = None
        msg = (
            "已成功回滚至更新前备份（含代码回滚，请重启 AutoGakumas 生效）"
            if res["requires_restart"]
            else "已成功回滚至更新前备份并自动重载数据库"
        )
        self._set_job(
            state="completed",
            phase="rolled_back",
            message=msg,
            percent=100,
            requires_restart=res["requires_restart"],
            updated_layers=res["restored_layers"],
            error="",
            finished_at=_utc_now_iso(),
        )
        return {
            **res,
            "message": msg,
            "status": self.get_status(),
        }
