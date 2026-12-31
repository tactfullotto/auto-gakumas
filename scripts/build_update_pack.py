"""
Build Layered Incremental Hot-Update Pack for AutoGakumas (Plan B).

Generates a self-contained directory (`dist/update_pack/` by default) ready to upload
to the rolling GitHub Release tag `data-latest` (and served via Cloudflare Worker
`https://gakumas-update.wanggeji.xyz`):

  1. `gakumas_library.db.gz`  - Deterministic gzip of validated SQLite knowledge base
  2. `assets_index.json.gz`   - Deterministic gzip map of relative asset path -> {sha256, size}
  3. `demo_bundle.zip`        - Deterministic zip of runtime `demo/` code & static WebUI
                                (strictly excludes demo/state, demo/tests, demo/cache,
                                __pycache__, *.pyc, *.log, *.csv, README_HANDOVER.md)
  4. `gakumas_sim_rs-*.whl`   - Optional compatible prebuilt Rust PyO3 wheel(s)
  5. `update_manifest.json`   - Master manifest with versions, SHA-256 checksums, sizes,
                                compatibility floor (`app_min_version`), and changelog

Uses 100% Python standard library so it works in any local or CI environment.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple
import zipfile

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_REPO = "tactfullotto/auto-gakumas"
DEFAULT_MIRROR = "https://gakumas-update.wanggeji.xyz"
DEFAULT_DATA_TAG = "data-latest"

# Must stay in lockstep with `cloudflare_worker/src/worker.js` RE_SAFE_ASSET_PATH
_ASSET_EXTS = frozenset({".png", ".webp", ".jpg", ".jpeg", ".json"})
_SAFE_ASSET_RE = re.compile(
    r"^(manifest\.json|reference/[A-Za-z0-9_./-]+\.json|"
    r"(?:cards|p_items|drinks)/[A-Za-z0-9_./-]+\.(?:png|webp|jpg|jpeg|json))$"
)

# Directories / files strictly excluded from demo_bundle.zip and local code fingerprinting
EXCLUDED_DEMO_DIRS = frozenset({
    "state",
    "tests",
    "cache",
    "__pycache__",
    ".pytest_cache",
})
EXCLUDED_DEMO_FILES = frozenset({
    "README_HANDOVER.md",
})
EXCLUDED_DEMO_SUFFIXES = frozenset({
    ".pyc",
    ".pyo",
    ".log",
    ".csv",
    ".tmp",
    ".bak",
    ".db-shm",
    ".db-wal",
})

_DETERMINISTIC_ZIP_DATE = (2026, 1, 1, 0, 0, 0)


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


def parse_cargo_version(cargo_toml: Path, default: str = "0.0.0") -> str:
    if not cargo_toml.is_file():
        return default
    text = cargo_toml.read_text(encoding="utf-8", errors="replace")
    in_pkg = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("["):
            in_pkg = stripped == "[package]"
            continue
        if in_pkg:
            m = re.match(r'^version\s*=\s*"([^"]+)"', stripped)
            if m:
                return m.group(1).strip()
    return default


def detect_git_info(repo_root: Path) -> Tuple[str, List[str]]:
    git_sha = ""
    recent_subjects: List[str] = []
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        )
        if proc.returncode == 0:
            git_sha = proc.stdout.strip()
    except Exception:
        pass

    try:
        proc = subprocess.run(
            ["git", "log", "-n", "5", "--pretty=format:%s"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        )
        if proc.returncode == 0:
            recent_subjects = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    except Exception:
        pass

    return git_sha, recent_subjects


def validate_sqlite_db(db_path: Path) -> Dict[str, int]:
    """Verify SQLite integrity and required core tables; return table row counts."""
    if not db_path.is_file():
        raise FileNotFoundError(f"SQLite database not found: {db_path}")

    uri = db_path.resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        cur = conn.cursor()
        cur.execute("PRAGMA integrity_check")
        row = cur.fetchone()
        if not row or str(row[0]).lower() != "ok":
            raise RuntimeError(f"SQLite integrity_check failed: {row}")

        cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = {str(r[0]) for r in cur.fetchall()}
        required = ("cards", "p_idols", "drinks", "plan_cards", "plan_drinks", "customizations")
        missing = [t for t in required if t not in tables]
        if missing:
            raise RuntimeError(f"SQLite DB missing required tables: {missing}")

        counts: Dict[str, int] = {}
        for tbl in required:
            cur.execute(f"SELECT COUNT(*) FROM {tbl}")
            counts[tbl] = int(cur.fetchone()[0])
        if counts["cards"] <= 0 or counts["p_idols"] <= 0:
            raise RuntimeError(f"SQLite DB has empty core tables: {counts}")
        return counts
    finally:
        conn.close()


def collect_demo_runtime_files(repo_root: Path) -> List[Tuple[str, Path]]:
    """
    Collect all runtime files under `demo/` in sorted POSIX relative path order
    (relative to `repo_root`, e.g. `demo/web/server.py`), excluding forbidden/test/cache files.
    """
    demo_dir = (repo_root / "demo").resolve()
    if not demo_dir.is_dir():
        raise FileNotFoundError(f"demo/ directory not found under {repo_root}")

    collected: List[Tuple[str, Path]] = []
    for path in sorted(demo_dir.rglob("*")):
        if not path.is_file():
            continue
        rel_from_demo = path.relative_to(demo_dir)
        parts = rel_from_demo.parts
        if any(p in EXCLUDED_DEMO_DIRS or p.startswith("debug_live_") for p in parts[:-1]):
            continue
        if path.name in EXCLUDED_DEMO_FILES:
            continue
        if path.suffix.lower() in EXCLUDED_DEMO_SUFFIXES:
            continue
        rel_posix = Path("demo", *parts).as_posix()
        collected.append((rel_posix, path))

    collected.sort(key=lambda item: item[0])
    return collected


def compute_demo_content_sha256(repo_root: Path) -> Tuple[str, int]:
    """Compute a deterministic fingerprint of all runtime files in `demo/`."""
    files = collect_demo_runtime_files(repo_root)
    h = hashlib.sha256()
    for rel_posix, path in files:
        file_sha, _ = sha256_file(path)
        h.update(f"{rel_posix}:{file_sha}\n".encode("utf-8"))
    return h.hexdigest(), len(files)


def build_db_pack(repo_root: Path, out_dir: Path) -> Dict[str, Any]:
    db_path = repo_root / "gakumas_library.db"
    counts = validate_sqlite_db(db_path)
    raw_sha, raw_size = sha256_file(db_path)

    gz_name = "gakumas_library.db.gz"
    gz_path = out_dir / gz_name
    with open(db_path, "rb") as src, open(gz_path, "wb") as raw_out:
        with gzip.GzipFile(
            filename="gakumas_library.db",
            mode="wb",
            fileobj=raw_out,
            compresslevel=9,
            mtime=0,
        ) as gz:
            shutil.copyfileobj(src, gz, length=1024 * 1024)

    gz_sha, gz_size = sha256_file(gz_path)
    return {
        "filename": gz_name,
        "raw_sha256": raw_sha,
        "raw_size": raw_size,
        "gz_sha256": gz_sha,
        "gz_size": gz_size,
        "counts": counts,
    }


def collect_asset_files(repo_root: Path) -> Dict[str, Dict[str, Any]]:
    """Scan allowlisted game assets (`manifest.json`, `reference/*.json`, `cards/`, `p_items/`, `drinks/`)."""
    entries: Dict[str, Dict[str, Any]] = {}

    manifest_file = repo_root / "manifest.json"
    if manifest_file.is_file():
        h, sz = sha256_file(manifest_file)
        entries["manifest.json"] = {"sha256": h, "size": sz}

    for folder in ("reference", "cards", "p_items", "drinks"):
        base = repo_root / folder
        if not base.is_dir():
            continue
        for f in sorted(base.rglob("*")):
            if not f.is_file():
                continue
            if f.suffix.lower() not in _ASSET_EXTS:
                continue
            rel = f.relative_to(repo_root).as_posix()
            if not _SAFE_ASSET_RE.match(rel):
                continue
            h, sz = sha256_file(f)
            entries[rel] = {"sha256": h, "size": sz}

    return dict(sorted(entries.items(), key=lambda kv: kv[0]))


def build_assets_index_pack(repo_root: Path, out_dir: Path, git_ref: str) -> Dict[str, Any]:
    files_map = collect_asset_files(repo_root)
    total_bytes = sum(int(v["size"]) for v in files_map.values())
    index_obj = {
        "schema_version": 1,
        "git_ref": git_ref,
        "total_files": len(files_map),
        "total_bytes": total_bytes,
        "files": files_map,
    }
    raw_bytes = json.dumps(index_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    raw_sha = sha256_bytes(raw_bytes)

    gz_name = "assets_index.json.gz"
    gz_path = out_dir / gz_name
    with open(gz_path, "wb") as raw_out:
        with gzip.GzipFile(
            filename="assets_index.json",
            mode="wb",
            fileobj=raw_out,
            compresslevel=9,
            mtime=0,
        ) as gz:
            gz.write(raw_bytes)

    gz_sha, gz_size = sha256_file(gz_path)
    return {
        "filename": gz_name,
        "git_ref": git_ref,
        "raw_sha256": raw_sha,
        "raw_size": len(raw_bytes),
        "gz_sha256": gz_sha,
        "gz_size": gz_size,
        "total_files": len(files_map),
        "total_bytes": total_bytes,
    }


def build_code_pack(repo_root: Path, out_dir: Path) -> Dict[str, Any]:
    files = collect_demo_runtime_files(repo_root)
    zip_name = "demo_bundle.zip"
    zip_path = out_dir / zip_name

    content_hash = hashlib.sha256()
    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for rel_posix, path in files:
            data = path.read_bytes()
            file_sha = sha256_bytes(data)
            content_hash.update(f"{rel_posix}:{file_sha}\n".encode("utf-8"))
            info = zipfile.ZipInfo(filename=rel_posix, date_time=_DETERMINISTIC_ZIP_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, data)

    zip_sha, zip_size = sha256_file(zip_path)
    return {
        "filename": zip_name,
        "sha256": zip_sha,
        "size": zip_size,
        "content_sha256": content_hash.hexdigest(),
        "file_count": len(files),
    }


def parse_wheel_metadata(wheel_path: Path) -> Dict[str, Any]:
    # Standard PEP 427: {dist}-{version}(-{build})?-{python}-{abi}-{platform}.whl
    stem = wheel_path.stem
    parts = stem.split("-")
    version = parts[1] if len(parts) >= 5 else ""
    py_tag = parts[-3] if len(parts) >= 5 else ""
    abi_tag = parts[-2] if len(parts) >= 5 else ""
    plat_tag = parts[-1] if len(parts) >= 5 else ""
    sha, size = sha256_file(wheel_path)
    return {
        "filename": wheel_path.name,
        "version": version,
        "python_tag": py_tag,
        "abi_tag": abi_tag,
        "platform_tag": plat_tag,
        "sha256": sha,
        "size": size,
    }


def collect_rust_wheels(repo_root: Path, out_dir: Path, include_wheels: bool) -> List[Dict[str, Any]]:
    if not include_wheels:
        return []
    found: Dict[str, Path] = {}
    for d in (repo_root / "wheels", repo_root / "rust_sim" / "target" / "wheels"):
        if not d.is_dir():
            continue
        for whl in sorted(d.glob("gakumas_sim_rs-*.whl")):
            if whl.is_file() and whl.name not in found:
                found[whl.name] = whl

    results: List[Dict[str, Any]] = []
    for name in sorted(found.keys()):
        src = found[name]
        dst = out_dir / name
        shutil.copy2(src, dst)
        results.append(parse_wheel_metadata(dst))
    return results


def build_update_pack(
    repo_root: Path,
    out_dir: Path,
    *,
    repo: str = DEFAULT_REPO,
    mirror_url: str = DEFAULT_MIRROR,
    data_tag: str = DEFAULT_DATA_TAG,
    app_min_version: Optional[str] = None,
    data_version: Optional[str] = None,
    code_version: Optional[str] = None,
    git_sha: Optional[str] = None,
    changelog: Optional[List[str]] = None,
    include_wheels: bool = True,
) -> Dict[str, Any]:
    repo_root = repo_root.resolve()
    out_dir = out_dir.resolve()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    detected_sha, recent_commits = detect_git_info(repo_root)
    resolved_sha = (git_sha or detected_sha or "main").strip()
    short_sha = resolved_sha[:7] if len(resolved_sha) >= 7 else resolved_sha
    now_utc = datetime.now(timezone.utc)

    app_version = parse_cargo_version(repo_root / "desktop_app" / "Cargo.toml", default="0.2.3")
    rust_version = parse_cargo_version(repo_root / "rust_sim" / "Cargo.toml", default="0.2.2")
    min_app_ver = (app_min_version or app_version).strip()

    resolved_data_ver = (data_version or f"{now_utc.strftime('%Y.%m.%d')}+{short_sha}").strip()
    resolved_code_ver = (code_version or f"{app_version}+{short_sha}").strip()
    resolved_changelog = [c.strip() for c in (changelog or recent_commits) if c and c.strip()]

    db_meta = build_db_pack(repo_root, out_dir)
    assets_meta = build_assets_index_pack(repo_root, out_dir, git_ref=resolved_sha)
    code_meta = build_code_pack(repo_root, out_dir)
    wheels_meta = collect_rust_wheels(repo_root, out_dir, include_wheels=include_wheels)

    manifest: Dict[str, Any] = {
        "schema_version": 1,
        "published_at": now_utc.isoformat().replace("+00:00", "Z"),
        "repo": repo,
        "data_tag": data_tag,
        "default_mirror": mirror_url.rstrip("/"),
        "git_sha": resolved_sha,
        "app_version": app_version,
        "app_min_version": min_app_ver,
        "rust_wheel_version": rust_version,
        "data_version": resolved_data_ver,
        "code_version": resolved_code_ver,
        "changelog": resolved_changelog,
        "db": db_meta,
        "assets_index": assets_meta,
        "code_pack": code_meta,
        "rust_wheels": wheels_meta,
        "full_installer": {
            "tag": f"v{app_version}",
            "filename": f"AutoGakumas-Setup-{app_version}-x64.exe",
            "release_url": f"https://github.com/{repo}/releases/tag/v{app_version}",
        },
    }

    manifest_path = out_dir / "update_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build AutoGakumas layered hot-update pack")
    parser.add_argument("--repo-root", default=str(PROJECT_ROOT), help="Repository root path")
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "dist" / "update_pack"), help="Output directory")
    parser.add_argument("--repo", default=DEFAULT_REPO, help="GitHub owner/repo")
    parser.add_argument("--mirror-url", default=DEFAULT_MIRROR, help="Primary Cloudflare Worker mirror URL")
    parser.add_argument("--data-tag", default=DEFAULT_DATA_TAG, help="GitHub Release tag hosting update packs")
    parser.add_argument("--app-min-version", default=None, help="Minimum compatible AutoGakumas.exe version")
    parser.add_argument("--data-version", default=None, help="Override data_version string")
    parser.add_argument("--code-version", default=None, help="Override code_version string")
    parser.add_argument("--git-sha", default=None, help="Override git SHA / ref for asset downloads")
    parser.add_argument("--changelog", default=None, help="Semicolon- or newline-separated changelog notes")
    parser.add_argument("--no-wheels", action="store_true", help="Do not bundle gakumas_sim_rs-*.whl files")
    args = parser.parse_args(argv)

    notes: Optional[List[str]] = None
    if args.changelog:
        notes = [s.strip() for s in re.split(r"[\r\n;]+", args.changelog) if s.strip()]

    manifest = build_update_pack(
        Path(args.repo_root),
        Path(args.out_dir),
        repo=args.repo,
        mirror_url=args.mirror_url,
        data_tag=args.data_tag,
        app_min_version=args.app_min_version,
        data_version=args.data_version,
        code_version=args.code_version,
        git_sha=args.git_sha,
        changelog=notes,
        include_wheels=not args.no_wheels,
    )

    print(
        json.dumps(
            {
                "ok": True,
                "out_dir": str(Path(args.out_dir).resolve()),
                "data_version": manifest["data_version"],
                "code_version": manifest["code_version"],
                "app_version": manifest["app_version"],
                "app_min_version": manifest["app_min_version"],
                "rust_wheel_version": manifest["rust_wheel_version"],
                "db_gz_bytes": manifest["db"]["gz_size"],
                "assets_index_gz_bytes": manifest["assets_index"]["gz_size"],
                "assets_total_files": manifest["assets_index"]["total_files"],
                "code_pack_bytes": manifest["code_pack"]["size"],
                "code_pack_files": manifest["code_pack"]["file_count"],
                "wheels": [w["filename"] for w in manifest["rust_wheels"]],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
