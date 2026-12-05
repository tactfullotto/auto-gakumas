"""
Windowless Desktop Backend Entry Point for AutoGakumas.exe (Stage 3).

Invoked by the native Rust WebView2 launcher (`desktop_app/src/backend.rs`):
    python -m demo.desktop_main --host 127.0.0.1 --port <port> --desktop-token <hex>

Key guarantees:
- Safe under Windows `CREATE_NO_WINDOW` / `pythonw.exe` where `sys.stdout` or `sys.stderr`
  may be `None` or raise `OSError`: redirects stdio and Python logging to a rotating UTF-8
  log file under `%LOCALAPPDATA%\\AutoGakumas\\logs\\backend.log` BEFORE importing the server.
- Never creates or writes to `demo/state/`.
- Handles `SIGINT` / `SIGTERM` gracefully by stopping all active H.I.F / instance sessions
  and closing the read-only SQLite database cleanly.
"""

from __future__ import annotations

import argparse
import io
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import signal
import sys
import tempfile
import threading
from typing import Any, Optional, Sequence, TextIO

from demo.env_bootstrap import get_configs_dir, get_logs_dir

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_HANDLER_MARKER_ATTR = "_autogakumas_desktop_log_handler"


def get_default_logs_dir() -> Path:
    """Return `<PROJECT_ROOT>/logs` (or AUTOGAKUMAS_LOGS_DIR / LocalAppData fallback)."""
    return get_logs_dir(app_root=PROJECT_ROOT, create=False)


def get_default_configs_dir() -> Path:
    """Return `<PROJECT_ROOT>/configs` (or AUTOGAKUMAS_CONFIGS_DIR / LocalAppData fallback)."""
    return get_configs_dir(app_root=PROJECT_ROOT, create=False)


class _SafeRotatingFileHandler(RotatingFileHandler):
    """RotatingFileHandler that tolerates Windows sharing errors during rollover."""

    def doRollover(self) -> None:
        try:
            super().doRollover()
        except OSError:
            # On Windows, if the parent process holds an open stdout handle to backend.log,
            # os.rename during rollover can fail with PermissionError. Keep appending safely.
            if self.stream is None or getattr(self.stream, "closed", False):
                self.stream = self._open()


class _SafeFileStream:
    """Thread-safe, OSError-tolerant UTF-8 stream wrapper for windowless stdio redirection."""

    def __init__(self, file_obj: TextIO) -> None:
        self._file = file_obj
        self._lock = threading.Lock()
        self.encoding = getattr(file_obj, "encoding", "utf-8") or "utf-8"

    def write(self, s: Any) -> int:
        text = s if isinstance(s, str) else str(s)
        with self._lock:
            try:
                if getattr(self._file, "closed", False):
                    return len(text)
                written = self._file.write(text)
                self._file.flush()
                return written
            except (OSError, ValueError):
                return len(text)

    def writelines(self, lines: Sequence[Any]) -> None:
        for line in lines:
            self.write(line)

    def flush(self) -> None:
        with self._lock:
            try:
                if not getattr(self._file, "closed", False):
                    self._file.flush()
            except (OSError, ValueError):
                pass

    def isatty(self) -> bool:
        return False

    @property
    def closed(self) -> bool:
        return bool(getattr(self._file, "closed", False))

    def close(self) -> None:
        with self._lock:
            try:
                if not getattr(self._file, "closed", False):
                    self._file.flush()
                    self._file.close()
            except (OSError, ValueError):
                pass


def _stream_is_usable(stream: Any) -> bool:
    if stream is None:
        return False
    if getattr(stream, "closed", False):
        return False
    try:
        stream.write("")
        stream.flush()
        return True
    except (OSError, ValueError, AttributeError, io.UnsupportedOperation):
        return False


def configure_windowless_io_and_logging(log_dir: Optional[str | Path] = None) -> Path:
    """
    Ensure `sys.stdout`, `sys.stderr`, and Python root logging are safe in windowless mode.

    Must be called BEFORE importing or starting `demo.web.server`.
    Writes only under `log_dir` (default `%LOCALAPPDATA%\\AutoGakumas\\logs\\backend.log`)
    and never creates `demo/state/`.
    """
    resolved_dir = Path(log_dir).resolve() if log_dir else get_default_logs_dir().resolve()
    resolved_dir.mkdir(parents=True, exist_ok=True)
    log_file = resolved_dir / "backend.log"

    need_stdout = not _stream_is_usable(sys.stdout)
    need_stderr = not _stream_is_usable(sys.stderr)
    if need_stdout or need_stderr:
        raw_fp = open(log_file, mode="a", encoding="utf-8", errors="replace", buffering=1)
        safe_stream = _SafeFileStream(raw_fp)
        if need_stdout:
            sys.stdout = safe_stream  # type: ignore[assignment]
        if need_stderr:
            sys.stderr = safe_stream  # type: ignore[assignment]

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)

    # Remove any previously attached AutoGakumas desktop handler or broken StreamHandler
    for existing in list(root_logger.handlers):
        if getattr(existing, _HANDLER_MARKER_ATTR, False):
            root_logger.removeHandler(existing)
            try:
                existing.close()
            except Exception:
                pass
        elif isinstance(existing, logging.StreamHandler) and not isinstance(existing, logging.FileHandler):
            if not _stream_is_usable(getattr(existing, "stream", None)):
                root_logger.removeHandler(existing)

    file_handler = _SafeRotatingFileHandler(
        filename=str(log_file),
        mode="a",
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    setattr(file_handler, _HANDLER_MARKER_ATTR, True)
    root_logger.addHandler(file_handler)

    return resolved_dir


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="demo.desktop_main",
        description="AutoGakumas Desktop Backend Server (windowless ThreadingHTTPServer)",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host address (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Bind TCP port (default: 8765)",
    )
    parser.add_argument(
        "--desktop-token",
        default=None,
        help="Shared secret for X-Desktop-Token auth (defaults to AUTOGAKUMAS_DESKTOP_TOKEN env var)",
    )
    parser.add_argument(
        "--log-dir",
        default=None,
        help="Optional override for runtime logs directory (default: <PROJECT_ROOT>\\logs)",
    )
    parser.add_argument(
        "--configs-dir",
        default=None,
        help="Optional override for config files directory (default: <PROJECT_ROOT>\\configs)",
    )
    return parser


def run_desktop_backend(
    host: str = "127.0.0.1",
    port: int = 8765,
    desktop_token: Optional[str] = None,
    log_dir: Optional[str | Path] = None,
    configs_dir: Optional[str | Path] = None,
) -> int:
    # Step 1: Make stdio and logging windowless-safe BEFORE importing demo.web.server
    resolved_logs_dir = configure_windowless_io_and_logging(log_dir=log_dir)
    resolved_configs_dir = get_configs_dir(configs_dir, app_root=PROJECT_ROOT, create=True)
    logger = logging.getLogger("demo.desktop_main")

    root_str = str(PROJECT_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)

    token = (
        desktop_token
        if desktop_token is not None
        else os.environ.get("AUTOGAKUMAS_DESKTOP_TOKEN", "")
    ).strip()

    from demo.web.server import create_web_server

    httpd, manager = create_web_server(
        host=host,
        port=int(port),
        auto_preview=True,
        desktop_token=token,
        desktop_mode=True,
        logs_dir=resolved_logs_dir,
        configs_dir=resolved_configs_dir,
        persist_runtime_settings=True,
    )
    actual_port = httpd.server_address[1]
    shutdown_started = threading.Event()

    def _trigger_shutdown(signum: int, _frame: Any) -> None:
        if shutdown_started.is_set():
            return
        shutdown_started.set()
        logger.info("Received signal %s; shutting down AutoGakumas desktop backend...", signum)
        threading.Thread(
            target=httpd.shutdown,
            name="autogakumas-desktop-shutdown",
            daemon=True,
        ).start()

    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, _trigger_shutdown)
            except (ValueError, OSError):
                pass

    logger.info(
        "AutoGakumas desktop backend ready on http://%s:%d/ (pid=%d, token_configured=%s, logs=%s)",
        host,
        actual_port,
        os.getpid(),
        bool(token),
        resolved_logs_dir,
    )

    try:
        httpd.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        logger.info("KeyboardInterrupt received; stopping desktop backend...")
    finally:
        try:
            manager.stop_all()
        except Exception:
            logger.exception("Error while stopping sessions during desktop shutdown")
        try:
            manager.close()
        except Exception:
            logger.exception("Error while closing DB during desktop shutdown")
        try:
            httpd.server_close()
        except Exception:
            pass
        logger.info("AutoGakumas desktop backend stopped cleanly.")
        logging.shutdown()

    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    return run_desktop_backend(
        host=args.host,
        port=args.port,
        desktop_token=args.desktop_token,
        log_dir=args.log_dir,
        configs_dir=args.configs_dir,
    )


if __name__ == "__main__":
    raise SystemExit(main())
