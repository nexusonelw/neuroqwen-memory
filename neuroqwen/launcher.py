"""
Single entry point for every way this program gets started.

    NeuroQwen.app / NeuroQwen.exe   double-clicked  -> desktop mode (tray + browser)
    ./neuroqwen --headless                          -> server mode (systemd / Docker)
    python -m neuroqwen.launcher                    -> whichever fits the host

Desktop mode has four hard constraints, each of which caused a real failure in the
dual-engine tree and is handled explicitly below.

**1. The tray must own the main thread.** On macOS, AppKit refuses to run its event
loop anywhere but thread 0. So the main thread runs *only* the tray, and never
touches an ``mx.*`` object.

**2. All MLX work must stay on one thread.** Model load, layer surgery and every
inference request all happen on the single server thread, which owns its own
asyncio loop. Metal command buffers created on one thread and submitted from
another is what used to crash FastAPI under load.

**3. Starting up must not look like a hang.** Loading 5.6 GB of weights takes
20-30s, during which a double-clicked app would otherwise show nothing at all. A
stdlib bootstrap server answers on the port immediately with a progress page, then
hands the port to Uvicorn once the engine is up.

**4. Quitting must actually quit.** An open SSE stream (``/api/chat/stream`` or
``/api/ingest/stream``) keeps Uvicorn's graceful shutdown waiting forever, leaving
a zombie holding port 8765. Quit therefore cancels in-flight work, asks Uvicorn to
exit, waits a bounded time, releases the lock and then hard-exits.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import socket
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional

from . import runtime_paths

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
SHUTDOWN_GRACE_SECONDS = 3.0


# --------------------------------------------------------------------------- #
# Windows --noconsole: sys.stdout / sys.stderr are None
# --------------------------------------------------------------------------- #

def redirect_std_streams() -> Optional[Path]:
    """
    Give the process real stdout/stderr when it was started without a console.

    In a PyInstaller ``--noconsole`` build on Windows both streams are ``None``.
    Uvicorn's default logger calls ``sys.stdout.isatty()`` during startup, so the
    process dies with ``AttributeError: 'NoneType' object has no attribute
    'isatty'`` before it ever binds a port — the app appears to do nothing at all.
    """
    if sys.stdout is not None and sys.stderr is not None:
        return None
    path = runtime_paths.log_path()
    try:
        stream = open(path, "a", encoding="utf-8", buffering=1)
    except OSError:
        import io

        stream = io.StringIO()  # type: ignore[assignment]
        return None
    if sys.stdout is None:
        sys.stdout = stream  # type: ignore[assignment]
    if sys.stderr is None:
        sys.stderr = stream  # type: ignore[assignment]
    return path


def uvicorn_log_config(log_file: Optional[Path]) -> Optional[Dict[str, Any]]:
    """A `logging` config that never assumes a TTY, for windowed builds."""
    if log_file is None:
        return None
    return {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {"plain": {"format": "%(asctime)s %(levelname)s %(name)s %(message)s"}},
        "handlers": {
            "file": {
                "class": "logging.handlers.RotatingFileHandler",
                "filename": str(log_file),
                "maxBytes": 2 * 1024 * 1024,
                "backupCount": 2,
                "encoding": "utf-8",
                "formatter": "plain",
            }
        },
        "loggers": {
            "uvicorn": {"handlers": ["file"], "level": "INFO", "propagate": False},
            "uvicorn.error": {"handlers": ["file"], "level": "INFO", "propagate": False},
            "uvicorn.access": {"handlers": ["file"], "level": "WARNING", "propagate": False},
        },
    }


# --------------------------------------------------------------------------- #
# Single instance
# --------------------------------------------------------------------------- #

def _port_is_live(host: str, port: int, timeout: float = 0.4) -> bool:
    with contextlib.closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as sock:
        sock.settimeout(timeout)
        return sock.connect_ex((host, port)) == 0


class SingleInstance:
    """
    One process per data directory.

    Loading a second copy of a multi-gigabyte model because the user
    double-clicked the icon again is the fastest way to exhaust unified memory, so
    a second launch raises the existing window instead. Liveness is decided by
    whether the recorded port actually accepts a connection, not by the PID alone:
    a stale lock left behind by a crash must not block the next start.
    """

    def __init__(self, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> None:
        self.path = runtime_paths.lock_path()
        self.host = host
        self.port = port
        self.acquired = False

    def existing_url(self) -> Optional[str]:
        """The URL of a live sibling instance, or None."""
        try:
            info = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        host = str(info.get("host") or DEFAULT_HOST)
        port = int(info.get("port") or DEFAULT_PORT)
        if info.get("pid") == os.getpid():
            return None
        if _port_is_live(host, port):
            return f"http://{host}:{port}"
        return None

    def acquire(self) -> None:
        self.path.write_text(
            json.dumps({"pid": os.getpid(), "host": self.host, "port": self.port}),
            encoding="utf-8",
        )
        self.acquired = True

    def release(self) -> None:
        if not self.acquired:
            return
        with contextlib.suppress(OSError):
            info = json.loads(self.path.read_text(encoding="utf-8"))
            if info.get("pid") == os.getpid():
                self.path.unlink(missing_ok=True)
        self.acquired = False


# --------------------------------------------------------------------------- #
# Bootstrap server — holds the port while the engine loads
# --------------------------------------------------------------------------- #

_BOOT_HTML = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>NeuroQwen 正在启动</title>
<style>
  :root { color-scheme: dark; }
  body { margin:0; height:100vh; display:grid; place-items:center; background:#0b1120;
         color:#e2e8f0; font:15px/1.6 -apple-system,"PingFang SC","Microsoft YaHei",sans-serif; }
  .card { text-align:center; width:min(460px,88vw); }
  h1 { font-size:19px; margin:0 0 8px; }
  p { color:#94a3b8; margin:4px 0; font-size:13.5px; }
  .bar { margin:22px 0 10px; height:6px; border-radius:99px; background:#1e293b; overflow:hidden; }
  .bar i { display:block; height:100%; width:40%; border-radius:99px;
           background:linear-gradient(90deg,#38bdf8,#818cf8);
           animation:slide 1.25s ease-in-out infinite; }
  @keyframes slide { 0%{transform:translateX(-100%)} 100%{transform:translateX(250%)} }
  code { font-size:12px; color:#64748b; }
</style></head><body><div class="card">
  <h1>🧠 正在植入持久突触层…</h1>
  <p id="stage">正在加载模型权重（约 20–30 秒）</p>
  <div class="bar"><i></i></div>
  <p><code id="where"></code></p>
</div><script>
// The port changes hands from the bootstrap server to Uvicorn mid-load, so a
// failed fetch is expected and must not stop the polling.
async function poll() {
  try {
    const r = await fetch('/api/status', { cache: 'no-store' });
    if (r.ok) {
      const s = await r.json();
      if (!s.booting) { location.reload(); return; }
      if (s.stage) document.getElementById('stage').textContent = s.stage;
      if (s.data_dir) document.getElementById('where').textContent = '数据目录: ' + s.data_dir;
    }
  } catch (e) { /* port handover in progress */ }
  setTimeout(poll, 700);
}
poll();
</script></body></html>
"""


class BootstrapServer:
    """
    A stdlib HTTP server that answers on the real port during model load.

    Deliberately not FastAPI and deliberately not on the server thread: it must
    stay responsive while the engine thread is blocked inside ``mlx_lm.load``, and
    it must never import or touch MLX.
    """

    def __init__(self, host: str, port: int) -> None:
        self.host, self.port = host, port
        self.stage = "正在加载模型权重（约 20–30 秒）"
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def start(self) -> bool:
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"  # no keep-alive, so the port frees fast

            def do_GET(self) -> None:  # noqa: N802
                if self.path.startswith("/api/status"):
                    body = json.dumps(
                        {
                            "ok": True,
                            "booting": True,
                            "stage": outer.stage,
                            "data_dir": str(runtime_paths.data_dir()),
                        },
                        ensure_ascii=False,
                    ).encode()
                    ctype = "application/json; charset=utf-8"
                else:
                    body, ctype = _BOOT_HTML.encode(), "text/html; charset=utf-8"
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_: Any) -> None:
                pass

        try:
            self._httpd = ThreadingHTTPServer((self.host, self.port), Handler)
        except OSError:
            return False
        self._httpd.daemon_threads = True
        self._thread = threading.Thread(
            target=self._httpd.serve_forever, name="neuroqwen-bootstrap", daemon=True
        )
        self._thread.start()
        return True

    def stop(self) -> None:
        if self._httpd is None:
            return
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._httpd = None
        # Give the OS a moment to release the listening socket before Uvicorn binds.
        for _ in range(40):
            if not _port_is_live(self.host, self.port):
                return
            time.sleep(0.05)


# --------------------------------------------------------------------------- #
# Engine thread
# --------------------------------------------------------------------------- #

class EngineThread:
    """
    Owns the asyncio loop, the Uvicorn server, and every MLX object in the process.

    `build_app` (model load + layer surgery) and all later inference requests run
    on this one thread. The main thread may only read `self.state`.
    """

    def __init__(
        self,
        *,
        host: str,
        port: int,
        model: Optional[str],
        log_config: Optional[Dict[str, Any]],
        bootstrap: Optional[BootstrapServer] = None,
    ) -> None:
        self.host, self.port, self.model = host, port, model
        self.log_config = log_config
        self.bootstrap = bootstrap
        self.state: str = "starting"
        self.error: Optional[str] = None
        self.model_name: str = "—"
        self.ready = threading.Event()
        self._server: Any = None
        self._engine: Any = None
        self._thread = threading.Thread(target=self._run, name="neuroqwen-engine", daemon=True)

    # -- main-thread API ---------------------------------------------------- #

    def start(self) -> None:
        self._thread.start()

    def request_stop(self) -> bool:
        """
        Cancel in-flight work, then ask Uvicorn to stop accepting and exit.

        Returns whether a running server was actually signalled, so
        ``/api/shutdown`` can report the truth rather than assuming.
        """
        engine = self._engine
        if engine is not None:
            with contextlib.suppress(Exception):
                engine.request_cancel_ingest()
        if self._server is None:
            return False
        self._server.should_exit = True
        self._server.force_exit = True
        return True

    def join(self, timeout: float) -> None:
        self._thread.join(timeout=timeout)

    # -- engine thread ------------------------------------------------------ #

    def _run(self) -> None:
        import uvicorn

        from .server import build_app

        try:
            app = build_app(
                model=self.model,
                state_root=runtime_paths.state_dir(),
                on_shutdown=self.request_stop,
            )
            # Hold a reference to the live engine so Quit can cancel its streams.
            self._engine = getattr(app.state, "v9_engine", None)
            self.model_name = getattr(app.state, "model_name", "—") or "—"
            self.state = "setup" if getattr(app.state, "needs_model", False) else "ready"
        except Exception as exc:  # pragma: no cover - surfaced in the tray
            self.state, self.error = "error", str(exc)
            self.ready.set()
            print(f"❌ 引擎启动失败: {exc}", flush=True)
            return

        config = uvicorn.Config(
            app,
            host=self.host,
            port=self.port,
            log_config=self.log_config,
            # Never wait on a half-open SSE connection during shutdown.
            timeout_graceful_shutdown=2,
        )
        self._server = uvicorn.Server(config)
        if self.bootstrap is not None:
            self.bootstrap.stop()
        self.ready.set()
        try:
            self._server.run()
        except Exception as exc:  # pragma: no cover
            self.state, self.error = "error", str(exc)
            print(f"❌ HTTP 服务异常退出: {exc}", flush=True)
        finally:
            self.state = "stopped"


# --------------------------------------------------------------------------- #
# Tray
# --------------------------------------------------------------------------- #

def _open_data_dir() -> None:
    path = str(runtime_paths.data_dir())
    if sys.platform == "darwin":
        os.system(f'open "{path}"')
    elif os.name == "nt":
        os.startfile(path)  # type: ignore[attr-defined]
    else:
        os.system(f'xdg-open "{path}" >/dev/null 2>&1 &')


def _copy_to_clipboard(text: str) -> bool:
    try:
        if sys.platform == "darwin":
            import subprocess

            subprocess.run(["pbcopy"], input=text.encode(), check=True)
            return True
        if os.name == "nt":
            import subprocess

            subprocess.run(["clip"], input=text.encode("utf-16le"), check=True)
            return True
    except Exception:
        pass
    return False


def _status_label(engine: EngineThread) -> str:
    return {
        "starting": "状态：正在加载模型…",
        "ready": f"状态：就绪 · {engine.model_name}",
        "setup": "状态：就绪 · 未加载模型（请在界面中选择）",
        "error": f"状态：启动失败 · {engine.error or ''}"[:60],
        "stopped": "状态：已停止",
    }.get(engine.state, "状态：未知")


def run_tray(engine: EngineThread, url: str, instance: SingleInstance) -> None:
    """Run the platform tray on the main thread until the user quits."""

    def do_open() -> None:
        webbrowser.open(url)

    def do_copy() -> None:
        _copy_to_clipboard(f"{url}/v1")

    def do_quit() -> None:
        engine.request_stop()
        engine.join(SHUTDOWN_GRACE_SECONDS)
        instance.release()
        # Uvicorn can still be unwinding a cancelled SSE generator here. The work is
        # already finished and flushed, so a hard exit is the correct end state
        # rather than leaving the port held by a lingering thread.
        os._exit(0)

    if sys.platform == "darwin":
        import rumps

        class Tray(rumps.App):
            def __init__(self) -> None:
                icon = runtime_paths.bundle_dir() / "packaging" / "assets" / "tray.png"
                super().__init__(
                    "NeuroQwen",
                    title="🧠",
                    icon=str(icon) if icon.is_file() else None,
                    template=True,  # adapts to light/dark menu bar automatically
                    quit_button=None,
                )
                self.status_item = rumps.MenuItem(_status_label(engine))
                self.status_item.set_callback(None)  # greyed out, informational
                self.menu = [
                    rumps.MenuItem("打开 NeuroQwen 工作台", callback=lambda _: do_open()),
                    self.status_item,
                    None,
                    rumps.MenuItem("复制 API 地址", callback=lambda _: do_copy()),
                    rumps.MenuItem("打开数据目录", callback=lambda _: _open_data_dir()),
                    None,
                    rumps.MenuItem("退出", callback=lambda _: do_quit()),
                ]

            @rumps.timer(2)
            def _refresh(self, _) -> None:
                self.status_item.title = _status_label(engine)

        Tray().run()
        return

    import pystray
    from PIL import Image, ImageDraw

    def icon_image() -> "Image.Image":
        path = runtime_paths.bundle_dir() / "packaging" / "assets" / "tray.png"
        if path.is_file():
            return Image.open(path)
        img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        draw.ellipse((6, 6, 58, 58), fill=(56, 189, 248, 255))
        draw.ellipse((22, 22, 42, 42), fill=(11, 17, 32, 255))
        return img

    tray: Any = None

    def on_quit(*_: Any) -> None:
        if tray is not None:
            tray.stop()
        do_quit()

    menu = pystray.Menu(
        pystray.MenuItem("打开 NeuroQwen 工作台", lambda *_: do_open(), default=True),
        pystray.MenuItem(lambda _: _status_label(engine), None, enabled=False),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("复制 API 地址", lambda *_: do_copy()),
        pystray.MenuItem("打开数据目录", lambda *_: _open_data_dir()),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("退出", on_quit),
    )
    tray = pystray.Icon("NeuroQwen", icon_image(), "NeuroQwen v9", menu)
    tray.run()


# --------------------------------------------------------------------------- #
# Mode selection
# --------------------------------------------------------------------------- #

def has_desktop_session() -> bool:
    """Whether a tray can plausibly be shown on this host."""
    if sys.platform == "darwin" or os.name == "nt":
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def tray_backend_available() -> bool:
    try:
        if sys.platform == "darwin":
            import rumps  # noqa: F401
        else:
            import PIL  # noqa: F401
            import pystray  # noqa: F401
        return True
    except ImportError:
        return False


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="neuroqwen", description="NeuroQwen v9 潜意识 engram 突触记忆引擎"
    )
    parser.add_argument("--model", default=None, help="本地 MLX 模型目录绝对路径")
    parser.add_argument("--data-dir", default=None, help="可写数据根目录（含 brain_state_v9/）")
    parser.add_argument("--host", default=None, help="监听地址（桌面默认 127.0.0.1，无头默认 0.0.0.0）")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--headless", action="store_true", help="不加载托盘，前台运行 HTTP 服务")
    parser.add_argument("--no-browser", action="store_true", help="启动后不自动打开浏览器")
    parser.add_argument("--threads", type=int, default=None, help="CPU 后端线程数")
    parser.add_argument("--device", choices=["auto", "cpu", "gpu"], default=None,
                        help="强制 MLX 后端（等价于 NEURO_DEVICE 环境变量）")
    parser.add_argument("--print-paths", action="store_true", help="打印运行时目录后退出")
    args = parser.parse_args(argv)

    # Before any MLX import: `platform_compat` picks the device at import time and
    # derives its dequantise thresholds from it.
    if args.device:
        os.environ[runtime_paths.ENV_DEVICE_HINT] = args.device

    log_file = redirect_std_streams()
    if args.data_dir:
        runtime_paths.set_data_dir(args.data_dir)

    if args.print_paths:
        print(json.dumps(runtime_paths.describe(), ensure_ascii=False, indent=2))
        return 0

    # MLX backend tuning must happen before the first array is created, which means
    # before anything imports the engine.
    from .platform_compat import configure_backend

    tuning = configure_backend(threads=args.threads)

    headless = args.headless or not has_desktop_session() or not tray_backend_available()
    host = args.host or ("0.0.0.0" if headless else DEFAULT_HOST)

    if headless:
        from .server import main as server_main

        argv_server = ["--host", host, "--port", str(args.port)]
        if args.model:
            argv_server += ["--model", args.model]
        if args.data_dir:
            argv_server += ["--data-dir", args.data_dir]
        if args.threads is not None:
            argv_server += ["--threads", str(args.threads)]
        server_main(argv_server)
        return 0

    instance = SingleInstance(host=host, port=args.port)
    existing = instance.existing_url()
    if existing:
        print(f"ℹ️  已有实例在运行，正在唤起 {existing}", flush=True)
        if not args.no_browser:
            webbrowser.open(existing)
        return 0
    instance.acquire()

    url = f"http://{host}:{args.port}"
    bootstrap = BootstrapServer(host, args.port)
    if not bootstrap.start():
        instance.release()
        print(f"❌ 端口 {args.port} 已被占用，请用 --port 指定其他端口。", flush=True)
        return 1

    if tuning.get("backend") == "cpu":
        print(f"🖥️  CPU 后端：{tuning}", flush=True)

    engine = EngineThread(
        host=host,
        port=args.port,
        model=args.model,
        log_config=uvicorn_log_config(log_file),
        bootstrap=bootstrap,
    )
    engine.start()
    if not args.no_browser:
        webbrowser.open(url)

    try:
        run_tray(engine, url, instance)
    finally:
        engine.request_stop()
        engine.join(SHUTDOWN_GRACE_SECONDS)
        instance.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
