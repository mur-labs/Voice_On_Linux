"""Tier 5 E2E Tests: adversarial coverage hardening (F1-F4, F6-F17).

Abuse and failure-injection cases beyond Tiers 1-4: damaged model directories,
hostile `.part` paths, transport failures, hostile `config.json` values, a
`parec` that ignores SIGTERM, capture stop errors, key autorepeat storms,
destroy during an active session, and malformed component XML.
"""

from __future__ import annotations

from contextlib import contextmanager
import dataclasses
import hashlib
import json
import os
import stat
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

from tests.e2e import (
    REPO_ROOT,
    FakeOnlineRecognizer,
    LocalMockHFServer,
    build_small_manifest_payloads,
    ensure_repo_on_syspath,
    isolated_env,
    load_gi_ibus,
    make_engine_with_spies,
    pump_glib,
    route_huggingface_to_local,
)


def _materialize(tmp: Path, specs, routes, name: str) -> Path:
    """Write every payload into a fresh model dir and return it."""
    model_dir = tmp / name
    model_dir.mkdir()
    for spec in specs:
        route = next(key for key in routes if key.endswith("/" + spec.remote_path))
        (model_dir / spec.local_name).write_bytes(routes[route])
    return model_dir


@contextmanager
def _path_prefixed(bin_dir: Path):
    original = os.environ.get("PATH", "")
    os.environ["PATH"] = f"{bin_dir}{os.pathsep}{original}"
    try:
        yield
    finally:
        os.environ["PATH"] = original


class TestTier5ModelIntegrityAdversarial(unittest.TestCase):
    """F4: verify_model_dir reports every corruption mode; hostile .part paths."""

    def test_tier5_verify_model_dir_reports_every_corruption_mode(self) -> None:
        ensure_repo_on_syspath()
        from voice_on_linux import downloader

        specs, routes = build_small_manifest_payloads()
        cases = {
            "missing": lambda d: (d / "tokens.txt").unlink(),
            "empty": lambda d: (d / "tokens.txt").write_bytes(b""),
            "size": lambda d: (d / "tokens.txt").write_bytes(b"short"),
            "not_a_file": lambda d: (
                (d / "tokens.txt").unlink(),
                (d / "tokens.txt").mkdir(),
            ),
            "bad_json": lambda d: (d / "config.json").write_text("{oops", encoding="utf-8"),
            "json_not_object": lambda d: (d / "config.json").write_text("[]", encoding="utf-8"),
        }
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            with mock.patch.object(downloader, "DEFAULT_MODEL_FILES", specs):
                for name, break_it in cases.items():
                    model_dir = _materialize(tmp, specs, routes, f"model_{name}")
                    self.assertEqual(downloader.verify_model_dir(model_dir), [], name)
                    break_it(model_dir)
                    errors = downloader.verify_model_dir(model_dir, verify_sha256=True)
                    self.assertTrue(errors, f"{name}: expected verification errors")

    def test_tier5_part_path_symlink_is_not_written_through(self) -> None:
        ensure_repo_on_syspath()
        from voice_on_linux import downloader

        specs, routes = build_small_manifest_payloads()
        enc_route = f"/ozankaraali/qitv-asr-tr-conformer/resolve/{downloader.DEFAULT_REVISION}/onnx/encoder.int8.onnx"
        enc_bytes = routes[enc_route]

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            victim = tmp / "victim.bin"
            victim.write_bytes(b"DO_NOT_TOUCH")
            out_dir = tmp / "out"
            out_dir.mkdir()
            (out_dir / "encoder.int8.onnx.part").symlink_to(victim)

            with (
                mock.patch.object(downloader, "DEFAULT_MODEL_FILES", specs),
                LocalMockHFServer(routes) as srv,
                route_huggingface_to_local(srv),
            ):
                downloader.download_model(out_dir, verify_sha256=True)

            self.assertEqual(victim.read_bytes(), b"DO_NOT_TOUCH")
            self.assertEqual((out_dir / "encoder.int8.onnx").read_bytes(), enc_bytes)

    def test_tier5_part_path_directory_is_rejected(self) -> None:
        ensure_repo_on_syspath()
        from voice_on_linux.downloader import DownloadError, ModelFileSpec, download_model

        hostile = ModelFileSpec(
            remote_path="onnx/hostile.bin",
            local_name="hostile.bin",
            expected_size=None,
            sha256=None,
            required=True,
        )
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "out"
            (out_dir / "hostile.bin.part").mkdir(parents=True)

            def must_not_fetch(_req, timeout=None):
                raise AssertionError("must not fetch when .part is a directory")

            with self.assertRaises(DownloadError) as ctx:
                download_model(
                    out_dir,
                    fetcher=must_not_fetch,
                    files=(hostile,),
                    verify_sha256=False,
                )
            self.assertIn("directory", str(ctx.exception))

    def test_tier5_transport_and_head_failures_become_download_errors(self) -> None:
        ensure_repo_on_syspath()
        from voice_on_linux import downloader

        specs, routes = build_small_manifest_payloads()
        route = f"/ozankaraali/qitv-asr-tr-conformer/resolve/{downloader.DEFAULT_REVISION}/onnx/config.json"

        def network_dead(_req, timeout=None):
            raise urllib.error.URLError("connection reset")

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            with mock.patch.object(downloader, "DEFAULT_MODEL_FILES", specs):
                with self.assertRaises(downloader.DownloadError) as ctx:
                    downloader.download_model(
                        tmp / "net", fetcher=network_dead, verify_sha256=False
                    )
                self.assertIn("Network error", str(ctx.exception))

                for mode in ("500", "404"):
                    with (
                        LocalMockHFServer(routes) as srv,
                        route_huggingface_to_local(srv),
                    ):
                        srv.set_mode(route, mode)
                        with self.assertRaises(downloader.DownloadError):
                            downloader.check_remote_urls()

    def test_tier5_lying_server_responses_are_rejected(self) -> None:
        ensure_repo_on_syspath()
        from voice_on_linux.downloader import DownloadError, ModelFileSpec, download_model

        payload = b"abcdefgh"
        digest = hashlib.sha256(payload).hexdigest()
        spec = ModelFileSpec(
            remote_path="onnx/ly.bin",
            local_name="ly.bin",
            expected_size=len(payload),
            sha256=digest,
            required=True,
        )

        class _Resp:
            def __init__(self, status, body, headers=None):
                self.status = status
                self._body = body
                self.headers = dict(headers or {})

            def read(self, n=-1):
                chunk, self._body = self._body[:n], self._body[n:]
                return chunk

            def close(self) -> None:
                self._body = b""

        lies = {
            "unexpected_status": lambda _req, timeout=None: _Resp(201, payload),
            "false_partial": lambda _req, timeout=None: _Resp(206, payload),
            "extra_bytes": lambda _req, timeout=None: _Resp(
                200, payload + b"XXXXXXXX", {"Content-Length": str(len(payload))}
            ),
            "premature_eof": lambda _req, timeout=None: _Resp(
                200, payload, {"Content-Length": "100"}
            ),
        }
        with tempfile.TemporaryDirectory() as td:
            for name, fetcher in lies.items():
                out_dir = Path(td) / name
                with self.assertRaises(DownloadError, msg=name):
                    download_model(out_dir, fetcher=fetcher, files=(spec,), verify_sha256=True)
                # Never leave a corrupt final file; a `.part` may remain for resume.
                self.assertFalse((out_dir / "ly.bin").exists(), name)

    def test_tier5_resolve_output_dir_precedence(self) -> None:
        ensure_repo_on_syspath()
        from voice_on_linux.config import ENV_MODEL_DIR
        from voice_on_linux.downloader import resolve_output_dir

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            explicit = tmp / "explicit"
            env = isolated_env(tmp)
            env[ENV_MODEL_DIR] = str(tmp / "from_env")
            self.assertEqual(resolve_output_dir(explicit, env=env), explicit)
            self.assertEqual(resolve_output_dir(None, env=env), tmp / "from_env")
            env.pop(ENV_MODEL_DIR)
            self.assertEqual(
                resolve_output_dir(None, env=env),
                Path(env["XDG_DATA_HOME"])
                / "voice-on-linux"
                / "models"
                / "qitv-asr-tr-conformer",
            )


class TestTier5ConfigAdversarial(unittest.TestCase):
    """F1, F2: hostile config.json values must never reach the recognizer."""

    def test_tier5_invalid_config_values_warn_and_fall_back(self) -> None:
        ensure_repo_on_syspath()
        from voice_on_linux.config import load_engine_config

        _, IBus = load_gi_ibus()
        hostile = {
            "sample_rate": True,
            "chunk_ms": 10**9,
            "silence_before_s": -5,
            "silence_after_s": 10**6,
            "max_active_paths": 0,
            "blank_penalty": "wide",
            "decoding_method": 42,
            "rule1_min_trailing_silence": None,
            "normalize_samples": "yes",
            "language": 3.5,
        }
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            (tmp / "config.json").write_text(json.dumps(hostile), encoding="utf-8")
            cfg = load_engine_config(model_dir=tmp, env=isolated_env(tmp), ibus_module=IBus)

        self.assertEqual(cfg.sample_rate, 16000)
        self.assertEqual(cfg.chunk_ms, 160)
        self.assertEqual(cfg.max_active_paths, 4)
        self.assertEqual(cfg.decoding_method, "modified_beam_search")
        self.assertGreater(cfg.silence_before_samples, 0)
        self.assertGreaterEqual(cfg.silence_after_samples, 0)
        self.assertGreater(cfg.chunk_bytes, 0)
        self.assertTrue(cfg.language)


def _tracked_capture_factory(chunks, tracker=None, stop_exc=None):
    lock = threading.Lock()

    class _Capture:
        def __init__(self) -> None:
            self._idx = 0
            self._stopped = False
            if tracker is not None:
                with lock:
                    tracker["live"] = tracker.get("live", 0) + 1
                    tracker["max"] = max(tracker.get("max", 0), tracker["live"])

        def read(self, _n: int) -> bytes:
            if self._stopped or self._idx >= len(chunks):
                return b""
            chunk = chunks[self._idx]
            self._idx += 1
            time.sleep(0.01)
            return chunk

        def poll(self):
            return 0 if self._stopped else None

        def stop(self):
            if stop_exc is not None:
                raise stop_exc
            if not self._stopped:
                self._stopped = True
                if tracker is not None:
                    with lock:
                        tracker["live"] -= 1
            return 0

    return lambda _cfg: _Capture()


class TestTier5EngineAdversarial(unittest.TestCase):
    """F12-F15: stubborn parec, capture errors, key storms, destroy mid-session."""

    def test_tier5_parec_ignoring_sigterm_is_killed(self) -> None:
        ensure_repo_on_syspath()
        from voice_on_linux import engine as engine_mod
        from voice_on_linux.config import load_engine_config

        _, IBus = load_gi_ibus()
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            fake_bin = tmp / "fake_bin"
            fake_bin.mkdir()
            parec = fake_bin / "parec"
            parec.write_text(
                f"#!{sys.executable}\n"
                "import signal, sys, time\n"
                "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                "sys.stdout.buffer.write(b'\\x00' * 4096)\n"
                "sys.stdout.buffer.flush()\n"
                "while True:\n"
                "    time.sleep(0.05)\n",
                encoding="utf-8",
            )
            parec.chmod(parec.stat().st_mode | stat.S_IXUSR)

            cfg = load_engine_config(model_dir=tmp, env=isolated_env(tmp), ibus_module=IBus)
            with _path_prefixed(fake_bin):
                cap = engine_mod.ParecCapture(cfg)
                try:
                    self.assertEqual(len(cap.read(64)), 64)
                    cap.stop()
                    deadline = time.monotonic() + 5.0
                    while cap._proc.poll() is None and time.monotonic() < deadline:
                        time.sleep(0.02)
                    self.assertIsNotNone(
                        cap._proc.poll(), "parec survived stop() despite SIGTERM escalation"
                    )
                    self.assertEqual(cap.read(64), b"")
                finally:
                    cap._proc.kill()
                    cap._proc.wait(timeout=5.0)

    def test_tier5_capture_stop_error_does_not_break_stop(self) -> None:
        ensure_repo_on_syspath()
        from voice_on_linux.config import load_engine_config

        GLib, IBus = load_gi_ibus()
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cfg = load_engine_config(model_dir=tmp, env=isolated_env(tmp), ibus_module=IBus)
            handle = make_engine_with_spies(
                cfg,
                recognizer_provider=lambda: FakeOnlineRecognizer(
                    step_outputs=[("merhaba", False)], flush_text="merhaba dünya"
                ),
                audio_capture_factory=_tracked_capture_factory(
                    [b"\x00" * cfg.chunk_bytes] * 3, stop_exc=OSError("boom")
                ),
            )
            eng = handle.engine
            try:
                eng.start_listening()
                self.assertTrue(pump_glib(GLib, lambda: eng._current_text == "merhaba"))
                eng.stop_listening(commit=False)
                self.assertFalse(eng._listening)
            finally:
                eng.do_destroy()
                handle.close()

    def test_tier5_recognizer_is_created_once_and_cached(self) -> None:
        ensure_repo_on_syspath()
        from voice_on_linux import engine as engine_mod
        from voice_on_linux.config import load_engine_config

        _, IBus = load_gi_ibus()
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cfg = load_engine_config(model_dir=tmp, env=isolated_env(tmp), ibus_module=IBus)
            handle = make_engine_with_spies(cfg)
            eng = handle.engine
            calls: list[int] = []
            try:
                with mock.patch.object(
                    engine_mod,
                    "create_recognizer",
                    side_effect=lambda _cfg: calls.append(1) or "REC",
                ):
                    self.assertEqual(eng._get_recognizer(), "REC")
                    self.assertEqual(eng._get_recognizer(), "REC")
                self.assertEqual(len(calls), 1)
            finally:
                eng.do_destroy()
                handle.close()

    def test_tier5_key_autorepeat_storm_keeps_one_capture(self) -> None:
        ensure_repo_on_syspath()
        from voice_on_linux.config import load_engine_config

        GLib, IBus = load_gi_ibus()
        tracker: dict[str, int] = {}
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cfg = load_engine_config(model_dir=tmp, env=isolated_env(tmp), ibus_module=IBus)
            handle = make_engine_with_spies(
                cfg,
                recognizer_provider=lambda: FakeOnlineRecognizer(step_outputs=[("test", False)]),
                audio_capture_factory=_tracked_capture_factory(
                    [b"\x00" * cfg.chunk_bytes] * 5, tracker=tracker
                ),
            )
            eng = handle.engine
            try:
                for _ in range(5):
                    self.assertTrue(eng.do_process_key_event(IBus.KEY_F9, 0, 0))
                    self.assertTrue(
                        eng.do_process_key_event(IBus.KEY_F9, 0, IBus.ModifierType.RELEASE_MASK)
                    )
                self.assertTrue(eng._listening)
                self.assertTrue(pump_glib(GLib, lambda: eng._current_text == "test"))
                before = list(handle.commits)
                self.assertTrue(eng.do_process_key_event(IBus.KEY_Escape, 0, 0))
                self.assertFalse(eng._listening)
                pump_glib(GLib, lambda: False, timeout=0.2)
                self.assertLessEqual(tracker.get("max", 0), 1, tracker)
                # Sessions stopped by a toggle may flush their own text, but a cancel
                # must never add a commit.
                self.assertEqual(handle.commits, before)
                self.assertTrue(all(text == "test" for text in before), before)
            finally:
                eng.do_destroy()
                handle.close()

    def test_tier5_start_stop_are_idempotent_and_stale_errors_dropped(self) -> None:
        ensure_repo_on_syspath()
        from voice_on_linux.config import load_engine_config

        GLib, IBus = load_gi_ibus()
        tracker: dict[str, int] = {}
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cfg = load_engine_config(model_dir=tmp, env=isolated_env(tmp), ibus_module=IBus)
            handle = make_engine_with_spies(
                cfg,
                recognizer_provider=lambda: FakeOnlineRecognizer(step_outputs=[("bir", False)]),
                audio_capture_factory=_tracked_capture_factory(
                    [b"\x00" * cfg.chunk_bytes] * 4, tracker=tracker
                ),
            )
            eng = handle.engine
            try:
                eng.start_listening()
                eng.start_listening()  # must not spawn a second capture
                self.assertTrue(pump_glib(GLib, lambda: eng._current_text == "bir"))
                self.assertLessEqual(tracker.get("live", 0), 1, tracker)

                # A worker error for a stale session must be ignored.
                self.assertFalse(eng._on_worker_error(eng._session_id + 10, "mikrofon"))

                eng.stop_listening(commit=False)
                eng.stop_listening(commit=False)  # must be a no-op
                self.assertFalse(eng._listening)
                self.assertFalse(eng._listening)
                pump_glib(GLib, lambda: False, timeout=0.2)
                self.assertEqual(tracker.get("live", 0), 0, tracker)
            finally:
                eng.do_destroy()
                handle.close()

    def test_tier5_sub_frame_capture_bytes_are_buffered(self) -> None:
        """`parec` may return fewer than 4 bytes; they must not be dropped or crash."""
        ensure_repo_on_syspath()
        from voice_on_linux.config import load_engine_config

        GLib, IBus = load_gi_ibus()
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cfg = load_engine_config(model_dir=tmp, env=isolated_env(tmp), ibus_module=IBus)
            full = b"\x00" * cfg.chunk_bytes
            odd = [b"\x00" * 3, full[:5], full[5:], b"\x01" * 1, full[1:]]
            handle = make_engine_with_spies(
                cfg,
                recognizer_provider=lambda: FakeOnlineRecognizer(step_outputs=[("iki", False)]),
                audio_capture_factory=_tracked_capture_factory(odd + [full] * 4),
            )
            eng = handle.engine
            try:
                eng.start_listening()
                self.assertTrue(pump_glib(GLib, lambda: eng._current_text == "iki"))
                eng.stop_listening(commit=False)
                pump_glib(GLib, lambda: False, timeout=0.2)
                self.assertEqual([t for t in handle.commits if t], [])
            finally:
                eng.do_destroy()
                handle.close()

    def test_tier5_destroy_during_active_session_is_silent(self) -> None:
        ensure_repo_on_syspath()
        from voice_on_linux import engine as engine_mod
        from voice_on_linux.config import load_engine_config

        GLib, IBus = load_gi_ibus()
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cfg = load_engine_config(model_dir=tmp, env=isolated_env(tmp), ibus_module=IBus)
            handle = make_engine_with_spies(
                cfg,
                recognizer_provider=lambda: FakeOnlineRecognizer(
                    step_outputs=[("silinmeyecek", False)], flush_text="silinmeyecek"
                ),
                audio_capture_factory=_tracked_capture_factory(
                    [b"\x00" * cfg.chunk_bytes] * 20
                ),
            )
            eng = handle.engine
            eng.start_listening()
            self.assertTrue(pump_glib(GLib, lambda: eng._current_text == "silinmeyecek"))
            eng.do_destroy()
            self.assertNotIn(eng, engine_mod._ACTIVE_ENGINES)
            pump_glib(GLib, lambda: False, timeout=0.2)
            self.assertEqual(handle.commits, [])
            self.assertFalse(eng._clear_preedit())
            self.assertFalse(eng._show_preedit(1, "x"))
            eng.do_reset()
            eng.do_focus_out()
            handle.close()

    def test_tier5_destroy_while_flushing_drops_pending_commit(self) -> None:
        ensure_repo_on_syspath()
        from voice_on_linux.config import load_engine_config

        GLib, IBus = load_gi_ibus()
        flush_gate = threading.Event()
        flush_entered = threading.Event()

        class _SlowFlush(FakeOnlineRecognizer):
            def decode_stream(self, stream):
                if stream.finished and not flush_entered.is_set():
                    flush_entered.set()
                    flush_gate.wait(2.0)
                super().decode_stream(stream)

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cfg = load_engine_config(model_dir=tmp, env=isolated_env(tmp), ibus_module=IBus)
            handle = make_engine_with_spies(
                cfg,
                recognizer_provider=lambda: _SlowFlush(
                    step_outputs=[("taslak", False)], flush_text="gecikmis metin"
                ),
                audio_capture_factory=_tracked_capture_factory(
                    [b"\x00" * cfg.chunk_bytes] * 3
                ),
            )
            eng = handle.engine
            eng.start_listening()
            self.assertTrue(pump_glib(GLib, lambda: eng._current_text == "taslak"))
            eng.stop_listening(commit=True)
            self.assertTrue(flush_entered.wait(2.0))
            eng.do_destroy()
            flush_gate.set()
            pump_glib(GLib, lambda: False, timeout=0.3)
            self.assertEqual(handle.commits, [])
            handle.close()


class TestTier5DownloaderCli(unittest.TestCase):
    """F3, F4: the CLI exit codes `install.sh` depends on."""

    def test_tier5_cli_exit_codes_and_progress_output(self) -> None:
        ensure_repo_on_syspath()
        from voice_on_linux import downloader
        from voice_on_linux.downloader import main

        specs, routes = build_small_manifest_payloads()
        enc_route = f"/ozankaraali/qitv-asr-tr-conformer/resolve/{downloader.DEFAULT_REVISION}/onnx/encoder.int8.onnx"

        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch("sys.stdout"),
            mock.patch("sys.stderr"),
        ):
            tmp = Path(td)
            complete = _materialize(tmp, specs, routes, "complete")
            with mock.patch.object(downloader, "DEFAULT_MODEL_FILES", specs):
                self.assertEqual(main(["--verify-only", "-o", str(complete)]), 0)
                self.assertEqual(main(["--verify-only", "-o", str(tmp / "absent"), "-q"]), 1)
                (complete / "tokens.txt").write_bytes(b"corrupt")
                self.assertEqual(main(["--verify-only", "-o", str(complete), "-q"]), 1)

            out = tmp / "dl"
            with (
                mock.patch.object(downloader, "DEFAULT_MODEL_FILES", specs),
                LocalMockHFServer(routes) as srv,
                route_huggingface_to_local(srv),
            ):
                self.assertEqual(main(["-o", str(out)]), 0)
                # Second run must skip verified files instead of re-downloading.
                self.assertEqual(main(["-o", str(out), "-q"]), 0)
                self.assertEqual(main(["--check-urls"]), 0)

                lying = [
                    dataclasses.replace(spec, expected_size=(spec.expected_size or 0) + 1)
                    for spec in specs
                ]
                with mock.patch.object(downloader, "DEFAULT_MODEL_FILES", lying):
                    self.assertEqual(main(["--check-urls", "-q"]), 1)

                srv.set_mode(enc_route, "500")
                self.assertEqual(main(["--check-urls", "-q"]), 1)
                self.assertEqual(main(["-o", str(tmp / "dl2"), "-q"]), 1)
                self.assertFalse((tmp / "dl2" / "encoder.int8.onnx").exists())

                (tmp / "dl2").mkdir(exist_ok=True)
                srv.set_mode(enc_route, "normal")
                self.assertEqual(
                    main(["--force", "-o", str(out), "--no-verify-sha256", "-q"]), 0
                )


class TestTier5ComponentXmlAdversarial(unittest.TestCase):
    """F17: malformed XML, hostile exec paths, CLI error exits."""

    def test_tier5_render_rejects_hostile_exec_paths(self) -> None:
        ensure_repo_on_syspath()
        from voice_on_linux.ibus_xml import render_component_xml

        for bad in (None, 123, b"bytes", "", "   ", "with\x00nul"):
            with self.assertRaises(ValueError, msg=repr(bad)):
                render_component_xml(bad)

    def test_tier5_validate_rejects_malformed_component_files(self) -> None:
        ensure_repo_on_syspath()
        from voice_on_linux.ibus_xml import validate_component_xml

        bodies = {
            "not_xml": "definitely not xml <<<",
            "wrong_root": "<engines><engine><name>v</name><language>tr</language></engine></engines>",
            "no_name": "<component><exec>/bin/true</exec>"
            "<engines><engine><name>v</name><language>tr</language></engine></engines></component>",
            "no_exec": "<component><name>org.freedesktop.IBus.VoiceTr</name>"
            "<engines><engine><name>v</name><language>tr</language></engine></engines></component>",
            "no_engine": "<component><name>org.freedesktop.IBus.VoiceTr</name>"
            "<exec>/bin/true</exec></component>",
            "engine_without_name": "<component><name>org.freedesktop.IBus.VoiceTr</name>"
            "<exec>/bin/true</exec><engines><engine><language>tr</language></engine></engines></component>",
            "engine_without_language": "<component><name>org.freedesktop.IBus.VoiceTr</name>"
            "<exec>/bin/true</exec><engines><engine><name>v</name></engine></engines></component>",
        }
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            for name, body in bodies.items():
                path = tmp / f"{name}.xml"
                path.write_text(body, encoding="utf-8")
                self.assertFalse(validate_component_xml(path, check_ibus=False), name)
            self.assertFalse(validate_component_xml(tmp / "missing.xml", check_ibus=False))

    def test_tier5_gi_validation_guards_reject_unusable_components(self) -> None:
        ensure_repo_on_syspath()
        from voice_on_linux import ibus_xml
        from voice_on_linux.ibus_xml import render_component_xml, validate_component_xml

        GLib, IBus = load_gi_ibus()
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            good = tmp / "good.xml"
            good.write_text(render_component_xml("/bin/true"), encoding="utf-8")
            self.assertTrue(validate_component_xml(good, check_ibus=False))
            self.assertTrue(validate_component_xml(good))

            # A GI/IBus that cannot be imported must not fail validation (F17).
            with mock.patch("gi.require_version", side_effect=ValueError("no typelib")):
                self.assertTrue(validate_component_xml(good))

            # Anything GI itself rejects or reports empty must be rejected.
            cases = {
                "parse_error": mock.patch.object(
                    IBus.Component,
                    "new_from_file",
                    side_effect=GLib.Error("malformed"),
                ),
                "none": mock.patch.object(IBus.Component, "new_from_file", return_value=None),
                "no_name": mock.patch.object(
                    IBus.Component,
                    "new_from_file",
                    return_value=types.SimpleNamespace(
                        get_name=lambda: " ",
                        get_exec=lambda: "/bin/true",
                        get_engines=lambda: [object()],
                    ),
                ),
                "no_exec": mock.patch.object(
                    IBus.Component,
                    "new_from_file",
                    return_value=types.SimpleNamespace(
                        get_name=lambda: "org.freedesktop.IBus.VoiceTr",
                        get_exec=lambda: "",
                        get_engines=lambda: [object()],
                    ),
                ),
                "no_engine": mock.patch.object(
                    IBus.Component,
                    "new_from_file",
                    return_value=types.SimpleNamespace(
                        get_name=lambda: "org.freedesktop.IBus.VoiceTr",
                        get_exec=lambda: "/bin/true",
                        get_engines=lambda: [],
                    ),
                ),
            }
            for name, patcher in cases.items():
                with patcher:
                    self.assertFalse(validate_component_xml(good), name)

    def test_tier5_missing_template_falls_back_and_failed_write_leaves_no_temp(self) -> None:
        ensure_repo_on_syspath()
        from voice_on_linux import ibus_xml
        from voice_on_linux.ibus_xml import render_component_xml, write_component_xml

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            with mock.patch.object(ibus_xml, "DEFAULT_TEMPLATE_PATH", tmp / "absent.xml.in"):
                rendered = render_component_xml("/bin/echo hi")
            self.assertIn("<exec>/bin/echo hi</exec>", rendered)

            # Alternative `{{EXEC_COMMAND}}` placeholder templates are supported.
            alt = tmp / "alt.xml.in"
            alt.write_text(
                "<component><exec>{{EXEC_COMMAND}}</exec>"
                "<engines><engine><name>v</name><language>tr</language></engine></engines>"
                "</component>",
                encoding="utf-8",
            )
            self.assertIn(
                "<exec>/bin/true</exec>", render_component_xml("/bin/true", template_path=alt)
            )

            # A failed atomic replace must not leave a temp file behind.
            out = tmp / "nested" / "voice-tr.xml"
            with mock.patch.object(
                ibus_xml.os, "replace", side_effect=OSError("read-only filesystem")
            ):
                with self.assertRaises(OSError):
                    write_component_xml(out, "/bin/true")
            self.assertEqual(list((tmp / "nested").glob(".*.tmp")), [])
            self.assertFalse(out.exists())

    def test_tier5_module_cli_writes_xml_to_stdout(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "voice_on_linux.ibus_xml",
                "--exec-path",
                "/bin/true",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("<component>", proc.stdout)
        self.assertIn("<exec>/bin/true</exec>", proc.stdout)

        broken = subprocess.run(
            [
                sys.executable,
                "-m",
                "voice_on_linux.ibus_xml",
                "--exec-path",
                "/bin/true",
                "--template",
                "/nonexistent/voice-tr.xml.in",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(broken.returncode, 1)
        self.assertIn("Error:", broken.stderr)

    def test_tier5_cli_error_exit_codes(self) -> None:
        ensure_repo_on_syspath()
        from voice_on_linux.ibus_xml import main

        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch("sys.stderr"),
            mock.patch("sys.stdout") as out,
        ):
            tmp = Path(td)
            good = tmp / "good.xml"
            self.assertEqual(main(["--exec-path", "/bin/true", "--output", str(good)]), 0)
            self.assertEqual(main(["--validate", str(good)]), 0)
            self.assertEqual(main(["--validate", "--output", str(good)]), 0)
            self.assertEqual(main(["--validate", "--output", str(tmp / "absent.xml")]), 1)
            self.assertEqual(main(["--validate", str(tmp / "absent.xml"), "-q"]), 1)

            # A template that renders structurally invalid XML must fail validation.
            bad_tmpl = tmp / "bad.xml.in"
            bad_tmpl.write_text(
                "<component><exec>@EXEC_COMMAND@</exec></component>", encoding="utf-8"
            )
            self.assertEqual(
                main(
                    [
                        "--exec-path",
                        "/bin/true",
                        "--output",
                        str(tmp / "bad.xml"),
                        "--template",
                        str(bad_tmpl),
                        "--validate",
                    ]
                ),
                1,
            )

            # Render to stdout, then fail on a missing template.
            self.assertEqual(main(["--exec-path", "/bin/true"]), 0)
            self.assertEqual(
                main(["--exec-path", "/bin/true", "--template", str(tmp / "nope.xml.in")]), 1
            )

            self.assertEqual(main(["--validate", "-q"]), 1)
            with self.assertRaises(SystemExit):
                main(["-q"])
            self.assertTrue(any("OK:" in str(c) for c in out.write.call_args_list))
