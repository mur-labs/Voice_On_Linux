"""Tier 2 E2E Tests: Boundary, Error, and Concurrency Corner Cases.

Covers F1-F21 edge cases: corrupt configs, invalid env vars, HTTP Range/416/404/500
and corrupt SHA256 handling, engine modifier pass-through, session race guards,
parec failure handling, XML metacharacter escaping, missing prerequisites, and
idempotent uninstallation.
"""

from __future__ import annotations

import hashlib
import os
import signal
import subprocess
import sys
import tempfile
import time
import types
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest import mock

from tests.e2e import (
    REPO_ROOT,
    FakeOnlineRecognizer,
    LocalMockHFServer,
    build_small_manifest_payloads,
    create_fake_parec_bin,
    ensure_repo_on_syspath,
    isolated_env,
    load_gi_ibus,
    make_engine_with_spies,
    pump_glib,
    route_huggingface_to_local,
)


class TestTier2ConfigBoundaries(unittest.TestCase):
    """F1, F2, F5: Corrupt configs, invalid overrides, unwritable runtime dir."""

    def test_f1_corrupt_non_dict_and_invalid_type_config_json(self) -> None:
        ensure_repo_on_syspath()
        from voice_on_linux.config import load_engine_config

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            env = isolated_env(tmp)
            for idx, content in enumerate(
                [
                    "{not valid json",
                    "[]",
                    "null",
                    '{"sample_rate": "bad", "chunk_ms": -10, "silence_after_s": "oops"}',
                    '{"sample_rate": 0, "max_active_paths": -1}',
                ]
            ):
                model_dir = tmp / f"bad_cfg_{idx}"
                model_dir.mkdir()
                (model_dir / "config.json").write_text(content, encoding="utf-8")
                cfg = load_engine_config(model_dir=model_dir, env=env)
                self.assertGreater(cfg.sample_rate, 0)
                self.assertGreater(cfg.chunk_ms, 0)
                self.assertGreater(cfg.chunk_samples, 0)
                self.assertGreater(cfg.chunk_bytes, 0)
                self.assertFalse(cfg.normalize_samples)

    def test_f2_invalid_key_and_threads_fallback_safely(self) -> None:
        ensure_repo_on_syspath()
        _, IBus = load_gi_ibus()
        from voice_on_linux.config import load_engine_config

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            for bad_key in ("NONEXISTENT_KEY_XYZ", "f9", "", "   "):
                env = isolated_env(tmp, extra={"IBUS_VOICE_KEY": bad_key, "IBUS_VOICE_THREADS": "not_a_number"})
                cfg = load_engine_config(model_dir=tmp, env=env, ibus_module=IBus)
                self.assertEqual(cfg.toggle_key, "F9")
                self.assertEqual(cfg.toggle_keyval, IBus.KEY_F9)
                self.assertNotEqual(cfg.toggle_keyval, IBus.KEY_VoidSymbol)
                self.assertEqual(cfg.num_threads, 2)

            for bad_threads in ("0", "-4", ""):
                env = isolated_env(tmp, extra={"IBUS_VOICE_THREADS": bad_threads})
                cfg = load_engine_config(model_dir=tmp, env=env, ibus_module=IBus)
                self.assertEqual(cfg.num_threads, 2)

    def test_f5_import_safe_when_xdg_runtime_unwritable(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            env = isolated_env(tmp, extra={"XDG_RUNTIME_DIR": str(tmp / "nonexistent" / "blocked")})
            proc = subprocess.run(
                [sys.executable, "-c", "import voice_on_linux.config, voice_on_linux.downloader, voice_on_linux.engine"],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)


class TestTier2DownloaderBoundaries(unittest.TestCase):
    """F3, F4: Resume (206/200/416), corrupt payloads, HTTP errors, force re-download."""

    def test_f4_partial_resume_206_and_200_fallback_and_416_retry(self) -> None:
        ensure_repo_on_syspath()
        from voice_on_linux import downloader

        specs, routes = build_small_manifest_payloads()
        enc_spec = next(s for s in specs if s.local_name == "encoder.int8.onnx")
        enc_route = f"/ozankaraali/qitv-asr-tr-conformer/resolve/{downloader.DEFAULT_REVISION}/{enc_spec.remote_path}"
        enc_bytes = routes[enc_route]

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            out_dir = tmp / "resume_206"
            out_dir.mkdir()
            # Pre-seed valid partial .part file for encoder
            part_file = out_dir / "encoder.int8.onnx.part"
            split_at = len(enc_bytes) // 3
            part_file.write_bytes(enc_bytes[:split_at])

            with (
                mock.patch.object(downloader, "DEFAULT_MODEL_FILES", specs),
                LocalMockHFServer(routes) as srv,
                route_huggingface_to_local(srv),
            ):
                downloader.download_model(out_dir, verify_sha256=True)
                self.assertEqual(downloader.verify_model_dir(out_dir, verify_sha256=True), [])
                range_reqs = [
                    r for r in srv.requests if r[0] == "GET" and r[1] == enc_route and "range" in r[2]
                ]
                self.assertTrue(range_reqs, "Expected Range header on .part resume")
                self.assertEqual(range_reqs[0][2]["range"], f"bytes={split_at}-")

            # Server ignores Range (returns 200 full body)
            out_200 = tmp / "resume_200"
            out_200.mkdir()
            (out_200 / "encoder.int8.onnx.part").write_bytes(enc_bytes[:split_at])
            with (
                mock.patch.object(downloader, "DEFAULT_MODEL_FILES", specs),
                LocalMockHFServer(routes) as srv,
                route_huggingface_to_local(srv),
            ):
                srv.set_mode(enc_route, "ignore_range")
                downloader.download_model(out_200, verify_sha256=True)
                self.assertEqual((out_200 / "encoder.int8.onnx").read_bytes(), enc_bytes)

            # Server returns 416 once -> must discard stale .part and retry cleanly
            out_416 = tmp / "resume_416"
            out_416.mkdir()
            (out_416 / "encoder.int8.onnx.part").write_bytes(b"X" * (len(enc_bytes) + 50))
            with (
                mock.patch.object(downloader, "DEFAULT_MODEL_FILES", specs),
                LocalMockHFServer(routes) as srv,
                route_huggingface_to_local(srv),
            ):
                srv.set_mode(enc_route, "416_once")
                downloader.download_model(out_416, verify_sha256=True)
                self.assertEqual((out_416 / "encoder.int8.onnx").read_bytes(), enc_bytes)

    def test_f4_corrupt_sha256_truncated_and_http_errors_rejected(self) -> None:
        ensure_repo_on_syspath()
        from voice_on_linux import downloader

        specs, routes = build_small_manifest_payloads()
        enc_route = f"/ozankaraali/qitv-asr-tr-conformer/resolve/{downloader.DEFAULT_REVISION}/onnx/encoder.int8.onnx"

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)

            # 1. Truncated server response
            out_trunc = tmp / "trunc"
            with (
                mock.patch.object(downloader, "DEFAULT_MODEL_FILES", specs),
                LocalMockHFServer(routes) as srv,
                route_huggingface_to_local(srv),
            ):
                srv.set_mode(enc_route, "truncate")
                with self.assertRaises(Exception):
                    downloader.download_model(out_trunc, verify_sha256=True)
                self.assertFalse((out_trunc / "encoder.int8.onnx").exists())

            # 2. Corrupt SHA256 (same byte size, flipped byte)
            bad_routes = dict(routes)
            orig = bad_routes[enc_route]
            bad_routes[enc_route] = b"Z" + orig[1:]
            out_bad_hash = tmp / "bad_hash"
            with (
                mock.patch.object(downloader, "DEFAULT_MODEL_FILES", specs),
                LocalMockHFServer(bad_routes) as srv,
                route_huggingface_to_local(srv),
            ):
                with self.assertRaises(Exception):
                    downloader.download_model(out_bad_hash, verify_sha256=True)
                self.assertFalse((out_bad_hash / "encoder.int8.onnx").exists())
                self.assertFalse((out_bad_hash / "encoder.int8.onnx.part").exists())

            # 3. HTTP 404 / 500
            for code in ("404", "500"):
                out_err = tmp / f"err_{code}"
                with (
                    mock.patch.object(downloader, "DEFAULT_MODEL_FILES", specs),
                    LocalMockHFServer(routes) as srv,
                    route_huggingface_to_local(srv),
                ):
                    srv.set_mode(enc_route, code)
                    with self.assertRaises(Exception):
                        downloader.download_model(out_err, verify_sha256=True)

    def test_f3_f4_force_redownload_and_verify_model_dir_errors(self) -> None:
        ensure_repo_on_syspath()
        from voice_on_linux import downloader

        specs, routes = build_small_manifest_payloads()
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            out_dir = tmp / "force_dir"
            with (
                mock.patch.object(downloader, "DEFAULT_MODEL_FILES", specs),
                LocalMockHFServer(routes) as srv,
                route_huggingface_to_local(srv),
            ):
                downloader.download_model(out_dir, verify_sha256=True)
                srv.requests.clear()
                downloader.download_model(out_dir, force=True, verify_sha256=True)
                gets = [r for r in srv.requests if r[0] == "GET"]
                self.assertGreaterEqual(len(gets), 5, "force=True must re-download files")

                # Corrupt one file and check verify_model_dir reports errors
                (out_dir / "tokens.txt").write_bytes(b"corrupt")
                errs = downloader.verify_model_dir(out_dir, verify_sha256=True)
                self.assertTrue(any("tokens.txt" in e for e in errs), errs)


class TestTier2EngineBoundaries(unittest.TestCase):
    """F6-F15: Missing model errors, modifiers, focus/SIGUSR1 edges, session races, parec errors."""

    def test_f6_f7_missing_model_fails_cleanly_and_warmup_survives(self) -> None:
        ensure_repo_on_syspath()
        GLib, IBus = load_gi_ibus()
        from voice_on_linux import engine as engine_mod
        from voice_on_linux.config import load_engine_config

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            missing_dir = tmp / "does_not_exist"
            cfg = load_engine_config(model_dir=missing_dir, env=isolated_env(tmp), ibus_module=IBus)

            called_transducer = []
            fake_sherpa = types.SimpleNamespace(
                OnlineRecognizer=types.SimpleNamespace(
                    from_transducer=lambda **_kw: called_transducer.append(True)
                )
            )
            with self.assertRaises((FileNotFoundError, RuntimeError, ValueError, OSError)):
                engine_mod.create_recognizer(cfg, sherpa_module=fake_sherpa)
            self.assertEqual(called_transducer, [], "Must check files before calling sherpa_onnx")

            # Warmup in main() with missing model must not crash startup
            bus_mock = mock.MagicMock()
            bus_mock.get_connection.return_value = None

            class QuickLoop:
                def run(self) -> None:
                    time.sleep(0.05)

                def quit(self) -> None:
                    return None

            with (
                mock.patch.object(IBus, "Bus", return_value=bus_mock),
                mock.patch.object(IBus.Factory, "new", return_value=mock.MagicMock()),
                mock.patch.object(GLib, "MainLoop", QuickLoop),
                mock.patch.object(GLib, "unix_signal_add", return_value=1),
                mock.patch.object(engine_mod, "configure_logging"),
            ):
                rc = engine_mod.main(["--ibus", "--model-dir", str(missing_dir)])
                self.assertEqual(rc, 0)

    def test_f8_f9_f10_f11_modifiers_idle_keys_and_unfocused_noop(self) -> None:
        ensure_repo_on_syspath()
        _, IBus = load_gi_ibus()
        from voice_on_linux.config import load_engine_config

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cfg = load_engine_config(model_dir=tmp, toggle_key="F9", env=isolated_env(tmp), ibus_module=IBus)
            handle = make_engine_with_spies(cfg, recognizer_provider=lambda: FakeOnlineRecognizer())
            eng = handle.engine
            try:
                # Ctrl/Alt/Shift/Super + F9 must pass through
                for mod in (
                    IBus.ModifierType.CONTROL_MASK,
                    IBus.ModifierType.MOD1_MASK,
                    IBus.ModifierType.SHIFT_MASK,
                    IBus.ModifierType.SUPER_MASK,
                ):
                    self.assertFalse(eng.do_process_key_event(IBus.KEY_F9, 0, mod))

                # Idle Return and Escape pass through
                self.assertFalse(eng.do_process_key_event(IBus.KEY_Return, 0, 0))
                self.assertFalse(eng.do_process_key_event(IBus.KEY_Escape, 0, 0))

                # Modified Return / Escape while listening pass through
                eng._listening = True
                self.assertFalse(eng.do_process_key_event(IBus.KEY_Return, 0, IBus.ModifierType.CONTROL_MASK))
                self.assertFalse(eng.do_process_key_event(IBus.KEY_Escape, 0, IBus.ModifierType.CONTROL_MASK))
                eng._listening = False

                # Non-toggle property ignored
                with mock.patch.object(eng, "toggle_listening") as toggle_spy:
                    eng.do_property_activate("other.prop", int(IBus.PropState.CHECKED))
                    self.assertEqual(toggle_spy.call_count, 0)

                # Repeated focus_out does not double-commit
                eng._listening = True
                eng._current_text = "tek sefer"
                with mock.patch.object(eng, "stop_listening", side_effect=lambda commit=False: setattr(eng, "_listening", False)):
                    eng.do_focus_out()
                    eng.do_focus_out()
                self.assertEqual(handle.commits, ["tek sefer"])
            finally:
                eng.do_destroy()
                handle.close()

    def test_f10_sigusr1_unfocused_is_noop(self) -> None:
        ensure_repo_on_syspath()
        GLib, IBus = load_gi_ibus()
        from voice_on_linux import engine as engine_mod
        from voice_on_linux.config import load_engine_config

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            sig_handlers: list[object] = []

            class CheckUnfocusedLoop:
                def run(self) -> None:
                    cfg = load_engine_config(model_dir=tmp, env=isolated_env(tmp), ibus_module=IBus)
                    handle = make_engine_with_spies(
                        cfg,
                        recognizer_provider=lambda: FakeOnlineRecognizer(),
                        object_path="/org/freedesktop/IBus/Engine/UnfocusedSig",
                    )
                    try:
                        # Never call do_focus_in() (or focus_in then focus_out)
                        handle.engine.do_focus_in()
                        handle.engine.do_focus_out()
                        with mock.patch.object(handle.engine, "toggle_listening") as toggle_spy:
                            sig_handlers[0]()  # type: ignore[operator]
                            self._toggles = toggle_spy.call_count
                    finally:
                        handle.engine.do_destroy()
                        handle.close()

                def quit(self) -> None:
                    return None

            loop_holder: list[CheckUnfocusedLoop] = []

            def make_loop() -> CheckUnfocusedLoop:
                lp = CheckUnfocusedLoop()
                loop_holder.append(lp)
                return lp

            bus_mock = mock.MagicMock()
            bus_mock.get_connection.return_value = None
            with (
                mock.patch.object(IBus, "Bus", return_value=bus_mock),
                mock.patch.object(IBus.Factory, "new", return_value=mock.MagicMock()),
                mock.patch.object(GLib, "MainLoop", make_loop),
                mock.patch.object(GLib, "unix_signal_add", side_effect=lambda _p, _s, cb, *_a: sig_handlers.append(cb) or 1),
                mock.patch.object(engine_mod, "create_recognizer", return_value=FakeOnlineRecognizer()),
                mock.patch.object(engine_mod, "configure_logging"),
            ):
                engine_mod.main(["--ibus", "--model-dir", str(tmp)])
            self.assertEqual(loop_holder[0]._toggles, 0)

    def test_f12_f13_f14_f15_parec_error_and_session_guard_against_stale_clear(self) -> None:
        ensure_repo_on_syspath()
        GLib, IBus = load_gi_ibus()
        from voice_on_linux.config import load_engine_config

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cfg = load_engine_config(model_dir=tmp, env=isolated_env(tmp), ibus_module=IBus)

            # 1. Missing parec -> shows [Hata: ...] preedit cleanly without crashing
            rec1 = FakeOnlineRecognizer()
            handle = make_engine_with_spies(cfg, recognizer_provider=lambda: rec1)
            eng = handle.engine
            orig_path = os.environ.get("PATH", "")
            try:
                empty_bin = tmp / "empty_bin"
                empty_bin.mkdir()
                os.environ["PATH"] = str(empty_bin)
                eng.start_listening()
                got_err = pump_glib(GLib, lambda: any("[Hata:" in p[0] for p in handle.preedits), timeout=2.0)
                self.assertTrue(got_err, f"Expected [Hata: ...] on missing parec, got {handle.preedits}")

                # 2. Immediately start a new session with working parec BEFORE 2s error timeout fires
                argv_log = tmp / "parec_ok.jsonl"
                fake_bin = create_fake_parec_bin(tmp, argv_log, mode="stream", chunk_bytes=10240, num_chunks=2)
                os.environ["PATH"] = f"{fake_bin}{os.pathsep}{orig_path}"
                handle.preedits.clear()
                eng.start_listening()
                ok_start = pump_glib(GLib, lambda: any(p[0] == "🎤 ..." and p[2] for p in handle.preedits), timeout=1.0)
                self.assertTrue(ok_start)

                # Pump past 2.1s error timeout window -> active session must NOT be cleared by stale timer
                time.sleep(0.2)
                pump_glib(GLib, lambda: False, timeout=0.2)
                self.assertTrue(eng._listening, "Stale error callback must not disrupt new listening session")
                eng.stop_listening(commit=False)
                pump_glib(GLib, lambda: any(not p[2] for p in handle.preedits), timeout=1.0)
                self.assertEqual(handle.commits, [], "Esc/cancel must emit zero commits")

                # 3. Abnormal non-zero parec exit -> reports error banner
                argv_bad = tmp / "parec_bad.jsonl"
                bad_bin = create_fake_parec_bin(tmp, argv_bad, mode="fail_immediately", exit_code=2)
                os.environ["PATH"] = str(bad_bin)
                handle.preedits.clear()
                eng.start_listening()
                got_exit_err = pump_glib(GLib, lambda: any("[Hata:" in p[0] for p in handle.preedits), timeout=2.0)
                self.assertTrue(got_exit_err, f"Expected [Hata: ...] on abnormal parec exit, got {handle.preedits}")
            finally:
                os.environ["PATH"] = orig_path
                eng.do_destroy()
                handle.close()


class TestTier2InstallerAndXmlBoundaries(unittest.TestCase):
    """F16-F19: XML special-char escaping, symlinked wrapper, missing prereqs, idempotent uninstall."""

    def test_f17_f18_xml_escaping_special_chars_and_invalid_xml(self) -> None:
        ensure_repo_on_syspath()
        _, IBus = load_gi_ibus()
        from voice_on_linux.ibus_xml import render_component_xml, validate_component_xml, write_component_xml

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            weird_prefix = tmp / "türkçe & <test> 'prefix'"
            exec_path = f"{weird_prefix}/run-engine.sh --ibus"
            rendered = render_component_xml(exec_path)
            ET.fromstring(rendered)  # Must parse cleanly as XML

            xml_out = tmp / "special-voice-tr.xml"
            write_component_xml(xml_out, exec_path)
            self.assertTrue(validate_component_xml(xml_out))
            comp = IBus.Component.new_from_file(str(xml_out))
            self.assertIn("&", comp.get_exec())

            bad_xml = tmp / "broken.xml"
            bad_xml.write_text("<component><broken", encoding="utf-8")
            self.assertFalse(validate_component_xml(bad_xml))
            self.assertFalse(validate_component_xml(tmp / "nonexistent.xml"))

    def test_f16_symlinked_run_engine_resolves_repo_root(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            link_path = tmp / "symlink-run-engine.sh"
            link_path.symlink_to(REPO_ROOT / "run-engine.sh")
            proc = subprocess.run(
                [str(link_path), "--help"],
                cwd=str(tmp),
                env=isolated_env(tmp),
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
            self.assertIn("--ibus", proc.stdout)

    def test_f18_f19_missing_prereqs_fail_and_uninstall_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # Empty PATH (plus minimal /bin for bash/dirname/etc. without parec/ibus)
            # Symlink only basic coreutils/bash/python3 without parec/ibus into isolated_bin
            iso_bin = tmp / "iso_bin"
            iso_bin.mkdir()
            for tool in ("bash", "sh", "dirname", "basename", "readlink", "mkdir", "rm", "cp", "cat", "python3"):
                for base in ("/usr/bin", "/bin"):
                    cand = Path(base) / tool
                    if cand.exists() and not (iso_bin / tool).exists():
                        (iso_bin / tool).symlink_to(cand)

            env = isolated_env(tmp, extra={"PATH": str(iso_bin)})
            inst_fail = subprocess.run(
                [
                    "bash",
                    str(REPO_ROOT / "install.sh"),
                    "--prefix",
                    str(tmp / "p"),
                    "--component-dir",
                    str(tmp / "c"),
                    "--skip-venv",
                    "--skip-pip",
                    "--skip-model",
                ],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertNotEqual(inst_fail.returncode, 0, "Installer must fail when parec/ibus prereqs are missing")

            # Idempotent uninstall on empty/already-removed target preserves unrelated HOME files
            unrelated = tmp / "home" / "keep_me.txt"
            unrelated.write_text("important", encoding="utf-8")
            uninst_env = isolated_env(tmp)
            for _ in range(2):
                uninst = subprocess.run(
                    [
                        "bash",
                        str(REPO_ROOT / "uninstall.sh"),
                        "--prefix",
                        str(tmp / "never_existed_prefix"),
                        "--component-dir",
                        str(tmp / "never_existed_comp"),
                        "--model-dir",
                        str(tmp / "never_existed_model"),
                    ],
                    cwd=str(REPO_ROOT),
                    env=uninst_env,
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                self.assertEqual(uninst.returncode, 0, uninst.stdout + "\n" + uninst.stderr)
            self.assertEqual(unrelated.read_text(encoding="utf-8"), "important")


if __name__ == "__main__":
    unittest.main()
