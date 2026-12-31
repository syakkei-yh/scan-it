#!/usr/bin/env python3
"""Scan It! Cross-Platform Desktop App (Windows & macOS fallback via pywebview + local HTTP/NDJSON API).

Serves a self-contained Swiss Precision UI from ui/index.html inside a native Edge WebView2
window (Windows) or system browser fallback if WebView2 runtime is unavailable.
"""
from __future__ import annotations

import io
import json
import mimetypes
import multiprocessing
import os
import secrets
import subprocess
import sys
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

# Ensure repository root is importable when running as a script
APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent
if not getattr(sys, "frozen", False) and str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _resolve_ui_html() -> Path:
    candidates = [
        APP_DIR / "ui" / "index.html",
    ]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.insert(0, Path(meipass) / "ui" / "index.html")
        candidates.insert(1, Path(meipass) / "desktop-app" / "ui" / "index.html")
    for p in candidates:
        if p.is_file():
            return p
    return candidates[0]


def _resolve_icon_path() -> Path | None:
    candidates = [APP_DIR / "assets" / "icon.ico"]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.insert(0, Path(meipass) / "assets" / "icon.ico")
    for p in candidates:
        if p.is_file():
            return p
    return None


def _run_smoke_test() -> int:
    from engine.hybrid_ocr import is_ndlocr_available
    from engine.ipc_server import BookEngineHandler
    from engine.vision_ocr import is_vision_available

    ui_path = _resolve_ui_html()
    if not ui_path.is_file():
        print(json.dumps({"smoke_test": "fail", "error": f"UI not found: {ui_path}"}), flush=True)
        return 1

    handler = BookEngineHandler()
    health = handler.dispatch("health", {}, lambda _ev: None)
    print(
        json.dumps(
            {
                "smoke_test": "ok",
                "platform": sys.platform,
                "ui_html": str(ui_path),
                "ui_bytes": ui_path.stat().st_size,
                "ndlocr_available": is_ndlocr_available(),
                "vision_available": is_vision_available(),
                "health": health,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0


class DesktopAppState:
    def __init__(self) -> None:
        from engine.ipc_server import BookEngineHandler

        self.handler = BookEngineHandler()
        self.rpc_lock = threading.Lock()
        self.session_token = secrets.token_urlsafe(24)
        self.allowed_roots: set[Path] = {self.handler.projects_root.resolve()}
        self.allowed_files: set[Path] = set()
        self.ui_html_path = _resolve_ui_html()
        self.webview_window: Any = None
        self.last_dialog_dir: str = str(Path.home() / "Pictures")

    def allow_paths(self, paths: list[str]) -> None:
        for raw in paths:
            try:
                p = Path(raw).resolve()
                if p.is_dir():
                    self.allowed_roots.add(p)
                elif p.is_file():
                    self.allowed_files.add(p)
                    self.allowed_roots.add(p.parent)
            except Exception:
                pass

    def is_path_allowed(self, target: Path) -> bool:
        try:
            resolved = target.resolve()
        except Exception:
            return False
        if resolved in self.allowed_files:
            return True
        for root in list(self.allowed_roots):
            try:
                resolved.relative_to(root)
                return True
            except ValueError:
                continue
        return False

    def pick_files(self, *, multiple: bool = True) -> list[str]:
        exts = ("*.heic;*.heif;*.jpg;*.jpeg;*.png;*.tif;*.tiff;*.webp;*.bmp",)
        if self.webview_window is not None:
            try:
                import webview

                res = self.webview_window.create_file_dialog(
                    webview.OPEN_DIALOG,
                    directory=self.last_dialog_dir,
                    allow_multiple=multiple,
                    file_types=(f"Image Files ({';'.join(exts)})", "All Files (*.*)"),
                )
                if res:
                    paths = [str(p) for p in res]
                    self.last_dialog_dir = str(Path(paths[0]).parent)
                    self.allow_paths(paths)
                    return paths
                return []
            except Exception:
                pass
        try:
            import tkinter as tk
            from tkinter import filedialog

            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            filetypes = [
                ("Image files", "*.heic *.heif *.jpg *.jpeg *.png *.tif *.tiff *.webp *.bmp"),
                ("All files", "*.*"),
            ]
            if multiple:
                res = filedialog.askopenfilenames(initialdir=self.last_dialog_dir, filetypes=filetypes)
                paths = list(res) if res else []
            else:
                res = filedialog.askopenfilename(initialdir=self.last_dialog_dir, filetypes=filetypes)
                paths = [res] if res else []
            root.destroy()
            if paths:
                self.last_dialog_dir = str(Path(paths[0]).parent)
                self.allow_paths(paths)
            return paths
        except Exception:
            return []

    def pick_folder(self, title: str = "フォルダを選択") -> str:
        if self.webview_window is not None:
            try:
                import webview

                res = self.webview_window.create_file_dialog(
                    webview.FOLDER_DIALOG,
                    directory=self.last_dialog_dir,
                )
                if res and len(res) > 0:
                    folder = str(res[0])
                    self.last_dialog_dir = folder
                    self.allow_paths([folder])
                    return folder
                return ""
            except Exception:
                pass
        try:
            import tkinter as tk
            from tkinter import filedialog

            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            folder = filedialog.askdirectory(initialdir=self.last_dialog_dir, title=title)
            root.destroy()
            if folder:
                self.last_dialog_dir = folder
                self.allow_paths([folder])
            return folder or ""
        except Exception:
            return ""

    def reveal_path(self, raw_path: str) -> bool:
        try:
            p = Path(raw_path).resolve()
            if not p.exists():
                return False
            if sys.platform == "win32":
                if p.is_file():
                    subprocess.Popen(["explorer", "/select,", str(p)])
                else:
                    os.startfile(str(p))  # type: ignore[attr-defined]
                return True
            if sys.platform == "darwin":
                cmd = ["open", "-R", str(p)] if p.is_file() else ["open", str(p)]
                subprocess.Popen(cmd)
                return True
            target = str(p.parent if p.is_file() else p)
            subprocess.Popen(["xdg-open", target])
            return True
        except Exception:
            return False


def _read_image_for_browser(path: Path) -> tuple[bytes, str]:
    ext = path.suffix.lower()
    if ext in {".jpg", ".jpeg"}:
        return path.read_bytes(), "image/jpeg"
    if ext == ".png":
        return path.read_bytes(), "image/png"
    if ext == ".webp":
        return path.read_bytes(), "image/webp"
    if ext == ".bmp":
        return path.read_bytes(), "image/bmp"

    # HEIC/HEIF/TIFF cannot always be rendered natively by WebView2; decode via engine & encode JPEG
    import cv2
    from engine.image_io import load_image_bgr

    bgr = load_image_bgr(path, max_dim=2048)
    ok, enc = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError(f"Failed to encode preview image: {path}")
    return enc.tobytes(), "image/jpeg"


def make_handler(state: DesktopAppState):
    class ScanItRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            # Keep desktop console clean
            return

        def _check_token(self, query: dict[str, list[str]]) -> bool:
            hdr = self.headers.get("X-ScanIt-Token", "")
            qtok = (query.get("token") or [""])[0]
            return secrets.compare_digest(hdr or qtok, state.session_token)

        def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or "0")
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            query = parse_qs(parsed.query)

            if parsed.path in ("/", "/index.html"):
                html = state.ui_html_path.read_text(encoding="utf-8")
                injected = html.replace(
                    "__SCAN_IT_TOKEN__",
                    state.session_token,
                ).replace(
                    "__SCAN_IT_PLATFORM__",
                    sys.platform,
                )
                body = injected.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/api/image":
                if not self._check_token(query):
                    self._send_json({"ok": False, "error": "Unauthorized"}, 401)
                    return
                raw_path = (query.get("path") or [""])[0]
                if not raw_path:
                    self._send_json({"ok": False, "error": "Missing path"}, 400)
                    return
                p = Path(raw_path)
                if not state.is_path_allowed(p) or not p.is_file():
                    self._send_json({"ok": False, "error": "File not accessible"}, 404)
                    return
                try:
                    data, content_type = _read_image_for_browser(p)
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", content_type)
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    self.wfile.write(data)
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, 500)
                return

            self._send_json({"ok": False, "error": "Not Found"}, 404)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            query = parse_qs(parsed.query)
            if not self._check_token(query):
                self._send_json({"ok": False, "error": "Unauthorized"}, 401)
                return

            try:
                body = self._read_json_body()
            except Exception as exc:
                self._send_json({"ok": False, "error": f"Invalid JSON: {exc}"}, 400)
                return

            if parsed.path == "/api/dialog/open-files":
                multiple = bool(body.get("multiple", True))
                self._send_json({"ok": True, "paths": state.pick_files(multiple=multiple)})
                return

            if parsed.path == "/api/dialog/open-folder":
                folder = state.pick_folder(str(body.get("title") or "書籍写真フォルダを選択"))
                self._send_json({"ok": True, "path": folder})
                return

            if parsed.path == "/api/dialog/select-output-dir":
                folder = state.pick_folder(str(body.get("title") or "出力先フォルダを選択"))
                self._send_json({"ok": True, "path": folder})
                return

            if parsed.path == "/api/reveal-path":
                ok = state.reveal_path(str(body.get("path") or ""))
                self._send_json({"ok": ok})
                return

            if parsed.path == "/api/rpc":
                method = str(body.get("method") or "")
                params = dict(body.get("params") or {})
                if isinstance(params.get("paths"), list):
                    state.allow_paths([str(x) for x in params["paths"]])
                if params.get("new_source_path"):
                    state.allow_paths([str(params["new_source_path"])])
                try:
                    with state.rpc_lock:
                        result = state.handler.dispatch(method, params, lambda _ev: None)
                    self._send_json({"ok": True, "result": result})
                except Exception as exc:
                    self._send_json({"ok": False, "error": str(exc)}, 500)
                return

            if parsed.path == "/api/rpc-stream":
                method = str(body.get("method") or "")
                params = dict(body.get("params") or {})
                if params.get("output_dir"):
                    state.allow_paths([str(params["output_dir"])])

                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True

                write_lock = threading.Lock()

                def _emit_line(payload: dict[str, Any]) -> None:
                    raw = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
                    with write_lock:
                        try:
                            self.wfile.write(raw)
                            self.wfile.flush()
                        except OSError:
                            pass

                try:
                    with state.rpc_lock:
                        result = state.handler.dispatch(method, params, _emit_line)
                    _emit_line({"ok": True, "result": result})
                except Exception as exc:
                    _emit_line({"ok": False, "error": str(exc)})
                return

            self._send_json({"ok": False, "error": "Not Found"}, 404)

    return ScanItRequestHandler


def _configure_safe_stdio() -> None:
    """Prevent UnicodeEncodeError on Japanese Windows (cp932) when stdout/stderr prints UTF-8 text."""
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def main() -> None:
    multiprocessing.freeze_support()
    _configure_safe_stdio()
    if "--smoke-test" in sys.argv:
        sys.exit(_run_smoke_test())

    state = DesktopAppState()
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
    port = server.server_address[1]
    url = f"http://127.0.0.1:{port}/"

    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()

    try:
        import webview

        icon = _resolve_icon_path()
        win = webview.create_window(
            "Scan It!",
            url,
            width=1320,
            height=840,
            min_size=(980, 660),
            background_color="#F5F5F4",
        )
        state.webview_window = win
        kwargs: dict[str, Any] = {}
        if sys.platform == "win32":
            kwargs["gui"] = "edgechromium"
        if icon is not None and sys.platform == "win32":
            # pywebview accepts icon on some backends; safe fallback if ignored
            try:
                webview.start(**kwargs)
            except Exception:
                webview.start()
        else:
            webview.start(**kwargs)
    except Exception as exc:
        # Log startup fallback reason without ever crashing on cp932 consoles or console=False
        try:
            log_path = state.handler.projects_root.parent / "startup_fallback.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text(f"pywebview fallback: {type(exc).__name__}: {exc}\n", encoding="utf-8")
        except Exception:
            pass
        # Fallback: open in default browser and keep server alive until interrupted
        webbrowser.open(url)
        try:
            print(f"Scan It! running at {url} - Close window or press Ctrl+C to quit.", flush=True)
        except Exception:
            pass
        try:
            server_thread.join()
        except KeyboardInterrupt:
            pass
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
