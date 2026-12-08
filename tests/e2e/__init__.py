"""Shared opaque-box E2E test helpers for Voice_On_Linux.

All helpers avoid importing `voice_on_linux.*` at module import time so that
`unittest discover` remains safe during parallel milestone implementation.
"""

from __future__ import annotations

import contextlib
import hashlib
import http.server
import inspect
import json
import os
import signal
import socketserver
import stat
import struct
import sys
import threading
import time
import unittest
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]

EXPECTED_MODEL_SPECS = {
    "config.json": (
        "onnx/config.json",
        346,
        "ad3c6efbb0a0620ddd8106989271c510b9633b360d9e381a4db5ca255b7a8797",
    ),
    "tokens.txt": (
        "onnx/tokens.txt",
        11392,
        "8b8aec0cd917e25a7c3111f62130435a00b43e9780e250339d2c5fff5fca1868",
    ),
    "encoder.int8.onnx": (
        "onnx/encoder.int8.onnx",
        136958296,
        "319369ab0948639a666dacb747c8b153582b2a1fc4db125ac8ecca4afb490b02",
    ),
    "decoder.int8.onnx": (
        "onnx/decoder.int8.onnx",
        3955863,
        "bdbc0a2d1c281cf03d7e3972b82bb81b297acb0bd28b0f91cc440c63bb50c00c",
    ),
    "joiner.int8.onnx": (
        "onnx/joiner.int8.onnx",
        1421410,
        "cf9ece336eb7a3d236571645eac155abdc0582bfd25395f26698b9654b72104b",
    ),
}

EXPECTED_AUX_MODEL_FILES = {
    "LICENSE": ("LICENSE", 18657),
    "NOTICE": ("NOTICE", 536),
}

SAMPLE_CONFIG_JSON = {
    "model": "qitv-asr-tr-conformer",
    "kind": "sherpa-onnx online transducer (cache-aware streaming FastConformer)",
    "sample_rate": 16000,
    "lookahead_ms": 1040,
    "normalize_samples": False,
    "decoding_method": "modified_beam_search",
    "max_active_paths": 4,
    "blank_penalty": 0.5,
    "silence_before_s": 0.16,
    "silence_after_s": 3.0,
}


def ensure_repo_on_syspath() -> None:
    root_str = str(REPO_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


def isolated_env(tmp_dir: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    """Return a clean environment dict isolated inside tmp_dir."""
    home_dir = tmp_dir / "home"
    xdg_data = tmp_dir / "xdg_data"
    xdg_config = tmp_dir / "xdg_config"
    xdg_runtime = tmp_dir / "xdg_runtime"
    for d in (home_dir, xdg_data, xdg_config, xdg_runtime):
        d.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    for var in ("IBUS_VOICE_MODEL_DIR", "IBUS_VOICE_KEY", "IBUS_VOICE_THREADS"):
        env.pop(var, None)
    env["HOME"] = str(home_dir)
    env["XDG_DATA_HOME"] = str(xdg_data)
    env["XDG_CONFIG_HOME"] = str(xdg_config)
    env["XDG_RUNTIME_DIR"] = str(xdg_runtime)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(REPO_ROOT)
    if extra:
        env.update(extra)
    return env


def load_gi_ibus() -> tuple[Any, Any]:
    """Lazily import GLib and IBus or skip if GI/IBus typelib is unavailable."""
    try:
        import gi

        gi.require_version("IBus", "1.0")
        from gi.repository import GLib, IBus

        IBus.init()
        return GLib, IBus
    except Exception as exc:  # pragma: no cover - environment dependent
        raise unittest.SkipTest(f"PyGObject / IBus typelib unavailable: {exc}") from exc


def pump_glib(GLib: Any, predicate: Callable[[], bool], timeout: float = 2.0) -> bool:
    """Iterate the default GLib MainContext until predicate() is True or timeout."""
    ctx = GLib.MainContext.default()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        while ctx.pending():
            ctx.iteration(False)
        if predicate():
            return True
        time.sleep(0.01)
    while ctx.pending():
        ctx.iteration(False)
    return bool(predicate())


@dataclass
class FakeOnlineStream:
    accepted: list[tuple[int, int]] = field(default_factory=list)
    finished: bool = False
    ready_steps: int = 0
    chunk_calls: int = 0
    step_cursor: int = 0
    current_result: str = ""
    endpoint_flag: bool = False
    reset_count: int = 0

    def accept_waveform(self, sample_rate: int, samples: Any) -> None:
        self.accepted.append((int(sample_rate), len(samples)))
        self.ready_steps += 1
        self.chunk_calls += 1

    def input_finished(self) -> None:
        self.finished = True
        self.ready_steps += 1


class FakeOnlineRecognizer:
    """Scriptable fake sherpa_onnx.OnlineRecognizer for opaque-box E2E tests."""

    def __init__(
        self,
        step_outputs: list[tuple[str, bool]] | None = None,
        flush_text: str | None = None,
    ) -> None:
        self.step_outputs = list(step_outputs or [])
        self.flush_text = flush_text
        self.streams: list[FakeOnlineStream] = []

    def create_stream(self) -> FakeOnlineStream:
        stream = FakeOnlineStream()
        self.streams.append(stream)
        return stream

    def is_ready(self, stream: FakeOnlineStream) -> bool:
        return stream.ready_steps > 0

    def decode_stream(self, stream: FakeOnlineStream) -> None:
        if stream.ready_steps <= 0:
            return
        stream.ready_steps -= 1
        if stream.finished:
            if self.flush_text is not None:
                stream.current_result = self.flush_text
            return
        # Wait until queued waveforms in this decode batch (e.g. silence_before + chunk) finish draining
        if stream.ready_steps > 0:
            return
        idx = stream.step_cursor
        stream.step_cursor += 1
        if 0 <= idx < len(self.step_outputs):
            text, is_ep = self.step_outputs[idx]
            stream.current_result = text
            stream.endpoint_flag = is_ep

    def get_result(self, stream: FakeOnlineStream) -> str:
        return stream.current_result

    def is_endpoint(self, stream: FakeOnlineStream) -> bool:
        return stream.endpoint_flag

    def reset(self, stream: FakeOnlineStream) -> None:
        stream.reset_count += 1
        stream.current_result = ""
        stream.endpoint_flag = False


class DummyBus:
    def get_connection(self) -> None:
        return None


@dataclass
class EngineSpyHandle:
    engine: Any
    commits: list[str]
    preedits: list[tuple[str, int, bool, Any]]
    registered_props: list[Any]
    updated_props: list[tuple[str, int]]
    stack: contextlib.ExitStack

    def close(self) -> None:
        self.stack.close()


def make_engine_with_spies(
    config: Any,
    recognizer_provider: Callable[[], Any] | None = None,
    audio_capture_factory: Callable[..., Any] | None = None,
    object_path: str = "/org/freedesktop/IBus/Engine/E2ETest",
) -> EngineSpyHandle:
    """Instantiate VoiceEngine headlessly with GI method spies."""
    ensure_repo_on_syspath()
    load_gi_ibus()
    from voice_on_linux import engine as engine_mod

    sig = inspect.signature(engine_mod.VoiceEngine.__init__)
    kwargs: dict[str, Any] = {}
    if "recognizer_provider" in sig.parameters and recognizer_provider is not None:
        kwargs["recognizer_provider"] = recognizer_provider
    if "audio_capture_factory" in sig.parameters and audio_capture_factory is not None:
        kwargs["audio_capture_factory"] = audio_capture_factory

    bus = DummyBus()
    eng = engine_mod.VoiceEngine(bus, object_path, config, **kwargs)

    commits: list[str] = []
    preedits: list[tuple[str, int, bool, Any]] = []
    registered_props: list[Any] = []
    updated_props: list[tuple[str, int]] = []

    stack = contextlib.ExitStack()
    stack.enter_context(
        mock.patch.object(
            eng,
            "commit_text",
            side_effect=lambda ib_text: commits.append(ib_text.get_text()),
        )
    )
    stack.enter_context(
        mock.patch.object(
            eng,
            "update_preedit_text",
            side_effect=lambda ib_text, cursor, visible: preedits.append(
                (ib_text.get_text(), int(cursor), bool(visible), ib_text)
            ),
        )
    )
    stack.enter_context(
        mock.patch.object(
            eng,
            "register_properties",
            side_effect=lambda prop_list: registered_props.append(prop_list),
        )
    )
    stack.enter_context(
        mock.patch.object(
            eng,
            "update_property",
            side_effect=lambda prop: updated_props.append((prop.get_key(), int(prop.get_state()))),
        )
    )
    return EngineSpyHandle(
        engine=eng,
        commits=commits,
        preedits=preedits,
        registered_props=registered_props,
        updated_props=updated_props,
        stack=stack,
    )


class _ReusableThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class LocalMockHFServer:
    """Local HTTP server mimicking Hugging Face resolve URLs & Range behavior."""

    def __init__(self, files: dict[str, bytes]) -> None:
        self.files = dict(files)
        self.modes: dict[str, str] = {}
        self.requests: list[tuple[str, str, dict[str, str]]] = []
        self._one_shot_used: set[str] = set()
        self._lock = threading.Lock()
        self._server: _ReusableThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        assert self._server is not None
        return int(self._server.server_address[1])

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def set_mode(self, path: str, mode: str) -> None:
        self.modes[path] = mode
        self._one_shot_used.discard(path)

    def __enter__(self) -> "LocalMockHFServer":
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _handle(self, send_body: bool) -> None:
                req_path = self.path.split("?", 1)[0]
                hdrs = {k.lower(): v for k, v in self.headers.items()}
                with parent._lock:
                    parent.requests.append((self.command, req_path, hdrs))

                mode = parent.modes.get(req_path, "normal")
                if mode == "404" or req_path not in parent.files:
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if mode == "500":
                    self.send_response(500)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if mode == "416_once" and req_path not in parent._one_shot_used:
                    parent._one_shot_used.add(req_path)
                    self.send_response(416)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return

                data = parent.files[req_path]
                if mode == "truncate":
                    payload = data[: max(1, len(data) // 2)]
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    if send_body:
                        self.wfile.write(payload)
                    return

                range_hdr = hdrs.get("range")
                if range_hdr and range_hdr.startswith("bytes=") and mode != "ignore_range":
                    spec = range_hdr[len("bytes=") :]
                    start_str = spec.split("-", 1)[0]
                    start = int(start_str) if start_str else 0
                    if start >= len(data):
                        self.send_response(416)
                        self.send_header("Content-Range", f"bytes */{len(data)}")
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    chunk = data[start:]
                    self.send_response(206)
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
                    self.send_header("Content-Length", str(len(chunk)))
                    self.end_headers()
                    if send_body:
                        self.wfile.write(chunk)
                    return

                self.send_response(200)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                if send_body:
                    self.wfile.write(data)

            def do_HEAD(self) -> None:  # noqa: N802
                self._handle(send_body=False)

            def do_GET(self) -> None:  # noqa: N802
                self._handle(send_body=True)

        self._server = _ReusableThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


@contextlib.contextmanager
def route_huggingface_to_local(server: LocalMockHFServer):
    """Redirect urllib requests targeting huggingface.co to LocalMockHFServer over HTTP."""
    orig_open = urllib.request.OpenerDirector.open

    def _rewriting_open(self_opener: Any, fullurl: Any, data: Any = None, timeout: Any = None):
        if isinstance(fullurl, urllib.request.Request):
            url = fullurl.full_url
            if url.startswith("https://huggingface.co/"):
                new_url = server.base_url + "/" + url[len("https://huggingface.co/") :]
                new_req = urllib.request.Request(
                    new_url,
                    data=fullurl.data,
                    headers=dict(fullurl.header_items()),
                    method=fullurl.get_method(),
                )
                return orig_open(self_opener, new_req, data=data, timeout=timeout)
        elif isinstance(fullurl, str) and fullurl.startswith("https://huggingface.co/"):
            new_url = server.base_url + "/" + fullurl[len("https://huggingface.co/") :]
            return orig_open(self_opener, new_url, data=data, timeout=timeout)
        return orig_open(self_opener, fullurl, data=data, timeout=timeout)

    with mock.patch.object(urllib.request.OpenerDirector, "open", _rewriting_open):
        yield


def build_small_manifest_payloads(repo_id: str = "ozankaraali/qitv-asr-tr-conformer", revision: str | None = None):
    """Build compact ModelFileSpec list and matching HTTP route bytes for mock tests."""
    ensure_repo_on_syspath()
    from voice_on_linux.downloader import DEFAULT_REVISION, ModelFileSpec

    if revision is None:
        revision = DEFAULT_REVISION

    cfg_bytes = json.dumps(SAMPLE_CONFIG_JSON, indent=2).encode("utf-8")
    raw_items = [
        ("onnx/config.json", "config.json", cfg_bytes, True),
        ("onnx/tokens.txt", "tokens.txt", b"<unk> 0\na 1\n<blk> 2\n", True),
        ("onnx/encoder.int8.onnx", "encoder.int8.onnx", b"ENC_DATA_" * 64, True),
        ("onnx/decoder.int8.onnx", "decoder.int8.onnx", b"DEC_DATA_" * 32, True),
        ("onnx/joiner.int8.onnx", "joiner.int8.onnx", b"JOI_DATA_" * 16, True),
        ("LICENSE", "LICENSE", b"CC BY 4.0 License Text\n", False),
        ("NOTICE", "NOTICE", b"NVIDIA FastConformer Notice\n", False),
    ]
    specs = []
    routes: dict[str, bytes] = {}
    for remote_path, local_name, payload, required in raw_items:
        digest = hashlib.sha256(payload).hexdigest()
        specs.append(
            ModelFileSpec(
                remote_path=remote_path,
                local_name=local_name,
                expected_size=len(payload),
                sha256=digest,
                required=required,
            )
        )
        routes[f"/{repo_id}/resolve/{revision}/{remote_path}"] = payload
    return tuple(specs), routes


def create_fake_parec_bin(
    tmp_dir: Path,
    argv_log: Path,
    mode: str = "stream",
    chunk_bytes: int = 10240,
    num_chunks: int = 2,
    exit_code: int = 0,
) -> Path:
    """Create a fake `parec` executable in tmp_dir/bin and return that bin directory."""
    bin_dir = tmp_dir / "fake_bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    parec_path = bin_dir / "parec"
    script = f"""#!/usr/bin/env python3
import json, signal, sys, time
from pathlib import Path

running = True
def _stop(signum, frame):
    global running
    running = False

signal.signal(signal.SIGTERM, _stop)
log_path = Path({str(argv_log)!r})
with log_path.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps(sys.argv[1:]) + "\\n")

mode = {mode!r}
if mode == "fail_immediately":
    sys.exit({exit_code})

chunk = b"\\x00" * {chunk_bytes}
for _ in range({num_chunks}):
    if not running:
        break
    sys.stdout.buffer.write(chunk)
    sys.stdout.buffer.flush()
    time.sleep(0.02)

if mode == "stream_then_fail":
    sys.exit({exit_code})

while running:
    time.sleep(0.02)
sys.exit(0)
"""
    parec_path.write_text(script, encoding="utf-8")
    parec_path.chmod(parec_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return bin_dir


def create_fake_ibus_daemon_bin(bin_dir: Path, sentinel: Path) -> Path:
    """Create a fake `ibus-daemon` that records unexpected invocation and fails."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    daemon_path = bin_dir / "ibus-daemon"
    script = f"""#!/usr/bin/env bash
echo "CALLED $*" >> {str(sentinel)!r}
exit 1
"""
    daemon_path.write_text(script, encoding="utf-8")
    daemon_path.chmod(daemon_path.stat().st_mode | stat.S_IXUSR)
    return bin_dir
