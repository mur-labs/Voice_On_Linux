"""Tier 1 E2E Tests: Primary Feature Coverage (F1-F22).

Opaque-box tests validating documented public APIs, CLI interfaces,
configuration schemas, downloader behavior, engine lifecycle, scripts,
XML generation, packaging, documentation, and hygiene.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import tomllib
import types
import unittest
from pathlib import Path
from unittest import mock

from tests.e2e import (
    EXPECTED_AUX_MODEL_FILES,
    EXPECTED_MODEL_SPECS,
    REPO_ROOT,
    SAMPLE_CONFIG_JSON,
    FakeOnlineRecognizer,
    LocalMockHFServer,
    build_small_manifest_payloads,
    create_fake_ibus_daemon_bin,
    create_fake_parec_bin,
    ensure_repo_on_syspath,
    isolated_env,
    load_gi_ibus,
    make_engine_with_spies,
    pump_glib,
    route_huggingface_to_local,
)


class TestTier1ConfigAndPackaging(unittest.TestCase):
    """F1, F2, F5: Config loading, runtime overrides, and packaging hygiene."""

    def test_f1_default_engine_config_and_derived_properties(self) -> None:
        ensure_repo_on_syspath()
        from voice_on_linux.config import load_engine_config

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            env = isolated_env(tmp)
            model_dir = tmp / "empty_model"
            model_dir.mkdir()

            cfg = load_engine_config(model_dir=model_dir, env=env)
            self.assertEqual(cfg.model_dir, model_dir)
            self.assertEqual(cfg.toggle_key, "F9")
            self.assertEqual(cfg.num_threads, 2)
            self.assertEqual(cfg.sample_rate, 16000)
            self.assertFalse(cfg.normalize_samples)
            self.assertEqual(cfg.decoding_method, "modified_beam_search")
            self.assertEqual(cfg.max_active_paths, 4)
            self.assertAlmostEqual(cfg.blank_penalty, 0.5)
            self.assertAlmostEqual(cfg.silence_before_s, 0.16)
            self.assertAlmostEqual(cfg.silence_after_s, 3.0)
            self.assertTrue(cfg.enable_endpoint_detection)
            self.assertEqual(cfg.chunk_ms, 160)
            self.assertEqual(cfg.language, "tr")

            # Derived properties
            self.assertEqual(cfg.chunk_samples, 2560)
            self.assertEqual(cfg.chunk_bytes, 10240)
            self.assertEqual(cfg.silence_before_samples, 2560)
            self.assertEqual(cfg.silence_after_samples, 48000)
            self.assertEqual(cfg.tokens_path, model_dir / "tokens.txt")
            self.assertEqual(cfg.encoder_path, model_dir / "encoder.int8.onnx")
            self.assertEqual(cfg.decoder_path, model_dir / "decoder.int8.onnx")
            self.assertEqual(cfg.joiner_path, model_dir / "joiner.int8.onnx")

    def test_f1_config_json_overrides_defaults(self) -> None:
        ensure_repo_on_syspath()
        from voice_on_linux.config import load_engine_config

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            env = isolated_env(tmp)
            model_dir = tmp / "custom_model"
            model_dir.mkdir()
            (model_dir / "config.json").write_text(
                json.dumps(
                    {
                        "sample_rate": 8000,
                        "normalize_samples": True,
                        "decoding_method": "greedy_search",
                        "max_active_paths": 8,
                        "blank_penalty": 0.25,
                        "silence_before_s": 0.2,
                        "silence_after_s": 1.5,
                        "enable_endpoint_detection": False,
                        "rule1_min_trailing_silence": 1.2,
                        "rule2_min_trailing_silence": 0.9,
                        "rule3_min_utterance_length": 15.0,
                        "chunk_ms": 100,
                        "tokens_file": "custom_tokens.txt",
                        "encoder_file": "enc.onnx",
                        "decoder_file": "dec.onnx",
                        "joiner_file": "join.onnx",
                        "language": "en",
                    }
                ),
                encoding="utf-8",
            )

            cfg = load_engine_config(model_dir=model_dir, env=env)
            self.assertEqual(cfg.sample_rate, 8000)
            self.assertTrue(cfg.normalize_samples)
            self.assertEqual(cfg.decoding_method, "greedy_search")
            self.assertEqual(cfg.max_active_paths, 8)
            self.assertAlmostEqual(cfg.blank_penalty, 0.25)
            self.assertAlmostEqual(cfg.silence_before_s, 0.2)
            self.assertAlmostEqual(cfg.silence_after_s, 1.5)
            self.assertFalse(cfg.enable_endpoint_detection)
            self.assertEqual(cfg.chunk_ms, 100)
            self.assertEqual(cfg.language, "en")
            self.assertEqual(cfg.chunk_samples, 800)
            self.assertEqual(cfg.chunk_bytes, 3200)
            self.assertEqual(cfg.silence_before_samples, 1600)
            self.assertEqual(cfg.silence_after_samples, 12000)
            self.assertEqual(cfg.tokens_path, model_dir / "custom_tokens.txt")
            self.assertEqual(cfg.encoder_path, model_dir / "enc.onnx")

    def test_f2_runtime_env_overrides_and_portable_default_dir(self) -> None:
        ensure_repo_on_syspath()
        _, IBus = load_gi_ibus()
        from voice_on_linux.config import default_model_dir, load_engine_config

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            env = isolated_env(tmp)
            xdg_default = default_model_dir(env=env, base_dir=tmp / "no_local_models")
            self.assertIn("qitv-asr-tr-conformer", str(xdg_default))
            self.assertTrue(str(xdg_default).startswith(str(tmp)))

            env_override_dir = tmp / "env_model"
            env_override_dir.mkdir()
            env.update(
                {
                    "IBUS_VOICE_MODEL_DIR": str(env_override_dir),
                    "IBUS_VOICE_KEY": "F8",
                    "IBUS_VOICE_THREADS": "4",
                }
            )
            cfg_env = load_engine_config(env=env, ibus_module=IBus)
            self.assertEqual(cfg_env.model_dir, env_override_dir)
            self.assertEqual(cfg_env.toggle_key, "F8")
            self.assertEqual(cfg_env.toggle_keyval, IBus.keyval_from_name("F8"))
            self.assertEqual(cfg_env.num_threads, 4)

            arg_dir = tmp / "arg_model"
            arg_dir.mkdir()
            cfg_arg = load_engine_config(
                model_dir=arg_dir,
                toggle_key="F7",
                num_threads=3,
                env=env,
                ibus_module=IBus,
            )
            self.assertEqual(cfg_arg.model_dir, arg_dir)
            self.assertEqual(cfg_arg.toggle_key, "F7")
            self.assertEqual(cfg_arg.toggle_keyval, IBus.keyval_from_name("F7"))
            self.assertEqual(cfg_arg.num_threads, 3)

    def test_f5_packaging_and_no_import_time_log_side_effect(self) -> None:
        pyproject = REPO_ROOT / "pyproject.toml"
        reqs = REPO_ROOT / "requirements.txt"
        pkg_init = REPO_ROOT / "voice_on_linux" / "__init__.py"
        self.assertTrue(pyproject.is_file(), "pyproject.toml missing")
        self.assertTrue(reqs.is_file(), "requirements.txt missing")
        self.assertTrue(pkg_init.is_file(), "voice_on_linux/__init__.py missing")

        parsed = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        self.assertIn("project", parsed)

        req_lines = reqs.read_text(encoding="utf-8").lower()
        self.assertIn("sherpa-onnx", req_lines)
        self.assertIn("numpy", req_lines)

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            env = isolated_env(tmp)
            proc = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import voice_on_linux, voice_on_linux.config, voice_on_linux.downloader, voice_on_linux.ibus_xml",
                ],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(list((tmp / "xdg_runtime").glob("*.log")), [])


class TestTier1Downloader(unittest.TestCase):
    """F3, F4: Manifest, local HTTP download, skip-if-present, verify_model_dir."""

    def test_f3_default_manifest_matches_pinned_spec(self) -> None:
        ensure_repo_on_syspath()
        from voice_on_linux.downloader import DEFAULT_MODEL_FILES

        by_name = {spec.local_name: spec for spec in DEFAULT_MODEL_FILES}
        for local_name, (remote_path, size, sha256) in EXPECTED_MODEL_SPECS.items():
            self.assertIn(local_name, by_name)
            spec = by_name[local_name]
            self.assertEqual(spec.remote_path, remote_path)
            self.assertEqual(spec.expected_size, size)
            self.assertEqual(spec.sha256, sha256)
            self.assertTrue(spec.required)

        for aux_name, (remote_path, size) in EXPECTED_AUX_MODEL_FILES.items():
            self.assertIn(aux_name, by_name)
            self.assertEqual(by_name[aux_name].remote_path, remote_path)
            self.assertEqual(by_name[aux_name].expected_size, size)

    def test_f3_f4_mock_http_download_skip_and_verify(self) -> None:
        ensure_repo_on_syspath()
        from voice_on_linux import downloader

        specs, routes = build_small_manifest_payloads()
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            out_dir = tmp / "nested" / "model_dir"
            with (
                mock.patch.object(downloader, "DEFAULT_MODEL_FILES", specs),
                LocalMockHFServer(routes) as srv,
                route_huggingface_to_local(srv),
            ):
                downloaded = downloader.download_model(out_dir, verify_sha256=True)
                self.assertEqual(len(downloaded), len(specs))
                self.assertFalse((out_dir / "onnx").exists(), "Files must be stored flat")
                self.assertEqual(list(out_dir.glob("*.part")), [])
                self.assertEqual(downloader.verify_model_dir(out_dir, verify_sha256=True), [])

                # Verify skip-if-present performs zero GET requests
                srv.requests.clear()
                downloader.download_model(out_dir, verify_sha256=True)
                get_requests = [r for r in srv.requests if r[0] == "GET"]
                self.assertEqual(get_requests, [], f"Expected skip-if-present, saw GETs: {get_requests}")

    def test_f3_f4_downloader_cli_help_and_verify_only(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            env = isolated_env(tmp)
            help_proc = subprocess.run(
                [sys.executable, "-m", "voice_on_linux.downloader", "--help"],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(help_proc.returncode, 0, help_proc.stderr)
            for flag in ("--output-dir", "--force", "--verify-only", "--check-urls"):
                self.assertIn(flag, help_proc.stdout)

            empty_dir = tmp / "empty"
            empty_dir.mkdir()
            verify_fail = subprocess.run(
                [sys.executable, "-m", "voice_on_linux.downloader", "--output-dir", str(empty_dir), "--verify-only"],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertNotEqual(verify_fail.returncode, 0)


class TestTier1EngineLifecycle(unittest.TestCase):
    """F6-F15: Dual-mode startup, warmup, keys, SIGUSR1, focus, preedit, parec, streaming."""

    def test_f6_engine_cli_help_and_no_import_time_logging(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            env = isolated_env(tmp)
            import_proc = subprocess.run(
                [sys.executable, "-c", "import voice_on_linux.engine"],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(import_proc.returncode, 0, import_proc.stderr)
            self.assertEqual(list((tmp / "xdg_runtime").glob("*.log")), [])

            help_proc = subprocess.run(
                [sys.executable, "-m", "voice_on_linux.engine", "--help"],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(help_proc.returncode, 0, help_proc.stderr)
            for flag in ("--ibus", "--model-dir", "--toggle-key", "--threads"):
                self.assertIn(flag, help_proc.stdout)

    def test_f6_create_recognizer_passes_config_parameters(self) -> None:
        ensure_repo_on_syspath()
        from voice_on_linux.config import load_engine_config
        from voice_on_linux.engine import create_recognizer

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            model_dir = tmp / "model"
            model_dir.mkdir()
            for fname in ("tokens.txt", "encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx"):
                (model_dir / fname).write_bytes(b"stub")
            (model_dir / "config.json").write_text(json.dumps(SAMPLE_CONFIG_JSON), encoding="utf-8")

            cfg = load_engine_config(model_dir=model_dir, num_threads=3, env=isolated_env(tmp))
            captured_kwargs: dict[str, object] = {}

            class FakeOnlineRecognizer:
                @staticmethod
                def from_transducer(**kwargs: object) -> str:
                    captured_kwargs.update(kwargs)
                    return "FAKE_REC"

            fake_sherpa = types.SimpleNamespace(OnlineRecognizer=FakeOnlineRecognizer)
            rec = create_recognizer(cfg, sherpa_module=fake_sherpa)
            self.assertEqual(rec, "FAKE_REC")
            self.assertEqual(captured_kwargs["tokens"], str(model_dir / "tokens.txt"))
            self.assertEqual(captured_kwargs["encoder"], str(model_dir / "encoder.int8.onnx"))
            self.assertEqual(captured_kwargs["decoder"], str(model_dir / "decoder.int8.onnx"))
            self.assertEqual(captured_kwargs["joiner"], str(model_dir / "joiner.int8.onnx"))
            self.assertEqual(captured_kwargs["num_threads"], 3)
            self.assertEqual(captured_kwargs["normalize_samples"], False)
            self.assertEqual(captured_kwargs["decoding_method"], "modified_beam_search")
            self.assertEqual(captured_kwargs["max_active_paths"], 4)
            self.assertAlmostEqual(float(captured_kwargs["blank_penalty"]), 0.5)

    def test_f6_f7_f10_dual_mode_startup_warmup_and_sigusr1(self) -> None:
        ensure_repo_on_syspath()
        GLib, IBus = load_gi_ibus()
        from voice_on_linux import engine as engine_mod

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            model_dir = tmp / "model"
            model_dir.mkdir()
            for fname in ("tokens.txt", "encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx"):
                (model_dir / fname).write_bytes(b"stub")

            for exec_by_ibus in (True, False):
                bus_mock = mock.MagicMock()
                bus_mock.get_connection.return_value = None
                factory_mock = mock.MagicMock()
                added_engines: list[tuple[str, object]] = []
                factory_mock.add_engine.side_effect = lambda name, gtype: added_engines.append((name, gtype))
                sig_handlers: list[tuple[int, object]] = []
                warmup_called = []
                sig_toggle_counts: list[int] = []

                def fake_unix_signal_add(_prio: int, signum: int, cb: object, *_args: object) -> int:
                    sig_handlers.append((signum, cb))
                    return 1

                def fake_create_recognizer(_cfg: object, **_kwargs: object) -> FakeOnlineRecognizer:
                    warmup_called.append(True)
                    return FakeOnlineRecognizer()

                class FakeMainLoop:
                    def run(self) -> None:
                        # Trigger SIGUSR1 handler test on focused engine in --ibus mode
                        if exec_by_ibus and sig_handlers:
                            sig_cb = sig_handlers[0][1]
                            from voice_on_linux.config import load_engine_config

                            cfg = load_engine_config(model_dir=model_dir, env=isolated_env(tmp), ibus_module=IBus)
                            handle = make_engine_with_spies(
                                cfg,
                                recognizer_provider=lambda: FakeOnlineRecognizer(),
                                object_path="/org/freedesktop/IBus/Engine/SigUsr1Test",
                            )
                            try:
                                handle.engine.do_focus_in()
                                with mock.patch.object(handle.engine, "toggle_listening") as toggle_spy:
                                    sig_cb()  # type: ignore[operator]
                                    sig_toggle_counts.append(toggle_spy.call_count)
                            finally:
                                handle.engine.do_destroy()
                                handle.close()

                    def quit(self) -> None:
                        return None

                argv = ["--model-dir", str(model_dir)]
                if exec_by_ibus:
                    argv.insert(0, "--ibus")

                with (
                    mock.patch.object(IBus, "Bus", return_value=bus_mock),
                    mock.patch.object(IBus.Factory, "new", return_value=factory_mock),
                    mock.patch.object(GLib, "MainLoop", FakeMainLoop),
                    mock.patch.object(GLib, "unix_signal_add", side_effect=fake_unix_signal_add),
                    mock.patch.object(engine_mod, "create_recognizer", side_effect=fake_create_recognizer),
                    mock.patch.object(engine_mod, "configure_logging"),
                ):
                    rc = engine_mod.main(argv)
                    self.assertEqual(rc, 0)

                self.assertTrue(any(name == "voice-tr" for name, _ in added_engines))
                self.assertTrue(any(signum == signal.SIGUSR1 for signum, _ in sig_handlers))
                if exec_by_ibus:
                    bus_mock.request_name.assert_called_with("org.freedesktop.IBus.VoiceTr", 0)
                    self.assertEqual(sig_toggle_counts, [1])
                else:
                    bus_mock.register_component.assert_called_once()

    def test_f8_f9_toggle_key_enter_commit_and_esc_cancel(self) -> None:
        ensure_repo_on_syspath()
        _, IBus = load_gi_ibus()
        from voice_on_linux.config import load_engine_config

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            env = isolated_env(tmp)
            cfg = load_engine_config(model_dir=tmp, toggle_key="F9", env=env, ibus_module=IBus)
            handle = make_engine_with_spies(cfg, recognizer_provider=lambda: FakeOnlineRecognizer())
            eng = handle.engine
            try:
                calls: list[str] = []
                with (
                    mock.patch.object(eng, "start_listening", side_effect=lambda: (calls.append("start"), setattr(eng, "_listening", True))),
                    mock.patch.object(eng, "stop_listening", side_effect=lambda commit=True: (calls.append(f"stop:{commit}"), setattr(eng, "_listening", False))),
                ):
                    # Idle normal key passes through
                    self.assertFalse(eng.do_process_key_event(IBus.KEY_a, 0, 0))

                    # F9 with NumLock + CapsLock toggles ON; release consumed without re-toggling
                    num_caps = IBus.ModifierType.MOD2_MASK | IBus.ModifierType.LOCK_MASK
                    self.assertTrue(eng.do_process_key_event(IBus.KEY_F9, 0, num_caps))
                    self.assertTrue(eng.do_process_key_event(IBus.KEY_F9, 0, IBus.ModifierType.RELEASE_MASK))
                    self.assertEqual(calls, ["start"])

                    # Escape cancels (commit=False)
                    self.assertTrue(eng.do_process_key_event(IBus.KEY_Escape, 0, 0))
                    self.assertTrue(eng.do_process_key_event(IBus.KEY_Escape, 0, IBus.ModifierType.RELEASE_MASK))
                    self.assertEqual(calls, ["start", "stop:False"])

                    # Start again -> Return commits (commit=True)
                    self.assertTrue(eng.do_process_key_event(IBus.KEY_F9, 0, 0))
                    self.assertTrue(eng.do_process_key_event(IBus.KEY_Return, 0, 0))
                    self.assertEqual(calls[-1], "stop:True")

                    # Start again -> KP_Enter commits (commit=True)
                    self.assertTrue(eng.do_process_key_event(IBus.KEY_F9, 0, 0))
                    self.assertTrue(eng.do_process_key_event(IBus.KEY_KP_Enter, 0, 0))
                    self.assertEqual(calls[-1], "stop:True")
            finally:
                eng.do_destroy()
                handle.close()

    def test_f11_f12_focus_property_and_cleanup(self) -> None:
        ensure_repo_on_syspath()
        _, IBus = load_gi_ibus()
        from voice_on_linux.config import load_engine_config

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cfg = load_engine_config(model_dir=tmp, env=isolated_env(tmp), ibus_module=IBus)
            handle = make_engine_with_spies(cfg, recognizer_provider=lambda: FakeOnlineRecognizer())
            eng = handle.engine
            try:
                eng.do_focus_in()
                self.assertEqual(len(handle.registered_props), 1)

                # Property toggle ON/OFF
                with mock.patch.object(eng, "toggle_listening") as toggle_spy:
                    eng.do_property_activate("voice.toggle", int(IBus.PropState.CHECKED))
                    self.assertEqual(toggle_spy.call_count, 1)

                # Simulate active listening with pending preedit text -> focus_out commits once
                eng._listening = True
                eng._current_text = "kısmi metin"
                with mock.patch.object(eng, "stop_listening", side_effect=lambda commit=False: setattr(eng, "_listening", False)):
                    eng.do_focus_out()
                self.assertEqual(handle.commits, ["kısmi metin"])

                # Disable / reset / destroy while listening stop without commit
                for method_name in ("do_disable", "do_reset"):
                    eng._listening = True
                    with mock.patch.object(eng, "stop_listening") as stop_spy:
                        getattr(eng, method_name)()
                        stop_spy.assert_called_once_with(commit=False)
            finally:
                eng.do_destroy()
                handle.close()

    def test_f13_f14_f15_preedit_parec_streaming_endpoint_and_flush(self) -> None:
        ensure_repo_on_syspath()
        GLib, IBus = load_gi_ibus()
        from voice_on_linux.config import load_engine_config

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            argv_log = tmp / "parec_argv.jsonl"
            fake_bin = create_fake_parec_bin(tmp, argv_log, mode="stream", chunk_bytes=10240, num_chunks=3)
            cfg = load_engine_config(model_dir=tmp, env=isolated_env(tmp), ibus_module=IBus)

            rec = FakeOnlineRecognizer(
                step_outputs=[
                    ("merhaba ğüşıöç", False),
                    ("merhaba ğüşıöç", True),
                    ("son", False),
                ],
                flush_text="son kelime",
            )
            handle = make_engine_with_spies(cfg, recognizer_provider=lambda: rec)
            eng = handle.engine
            orig_path = os.environ.get("PATH", "")
            try:
                os.environ["PATH"] = f"{fake_bin}{os.pathsep}{orig_path}"
                eng.do_focus_in()
                eng.start_listening()

                # Wait until endpoint commit ("merhaba ğüşıöç ") and post-endpoint audio ("son") arrive
                ok = pump_glib(
                    GLib,
                    lambda: (
                        any("merhaba ğüşıöç " == c for c in handle.commits)
                        and any(p[0] == "son" for p in handle.preedits)
                    ),
                    timeout=3.0,
                )
                self.assertTrue(ok, f"Expected endpoint commit, got commits={handle.commits}, preedits={handle.preedits}")

                # Verify underlined UTF-8 character length on partial preedit
                turkish_preedits = [p for p in handle.preedits if p[0] == "merhaba ğüşıöç"]
                self.assertTrue(turkish_preedits, "Expected Turkish UTF-8 partial preedit")
                text_str, cursor, visible, ib_text = turkish_preedits[0]
                self.assertTrue(visible)
                self.assertEqual(cursor, len(text_str))
                attrs = ib_text.get_attributes()
                self.assertIsNotNone(attrs)
                attr0 = attrs.get(0)
                self.assertEqual(attr0.get_attr_type(), IBus.AttrType.UNDERLINE)
                self.assertEqual(attr0.get_value(), int(IBus.AttrUnderline.SINGLE))
                self.assertEqual(attr0.get_end_index(), len(text_str))

                # Clean stop (Return) flushes trailing silence + input_finished and commits final text
                eng.stop_listening(commit=True)
                ok_flush = pump_glib(GLib, lambda: "son kelime" in handle.commits, timeout=3.0)
                self.assertTrue(ok_flush, f"Expected trailing flush commit, got commits={handle.commits}")

                # Verify parec invocation flags
                logged = [json.loads(line) for line in argv_log.read_text(encoding="utf-8").splitlines() if line.strip()]
                self.assertTrue(logged, "Expected parec to be executed")
                args = logged[0]
                self.assertIn("--format=float32le", args)
                self.assertIn("--rate=16000", args)
                self.assertIn("--channels=1", args)
                self.assertIn("--latency-msec=80", args)

                # Verify silence_before_samples and silence_after_samples + input_finished
                stream = rec.streams[0]
                self.assertEqual(stream.accepted[0], (16000, cfg.silence_before_samples))
                self.assertIn((16000, cfg.silence_after_samples), stream.accepted)
                self.assertTrue(stream.finished)
            finally:
                os.environ["PATH"] = orig_path
                eng.do_destroy()
                handle.close()


class TestTier1InstallerXmlDocsHygiene(unittest.TestCase):
    """F16-F22: Wrapper scripts, dynamic XML, isolated install/uninstall, docs, hygiene."""

    def test_f16_wrapper_scripts_syntax_and_portability(self) -> None:
        for script_name in ("run-engine.sh", "start-ibus.sh"):
            script = REPO_ROOT / script_name
            self.assertTrue(script.is_file(), f"{script_name} missing")
            self.assertTrue(os.access(script, os.X_OK), f"{script_name} must be executable")
            syn = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, timeout=10)
            self.assertEqual(syn.returncode, 0, syn.stderr)

        start_txt = (REPO_ROOT / "start-ibus.sh").read_text(encoding="utf-8")
        self.assertIn("IBUS_COMPONENT_PATH", start_txt)
        run_txt = (REPO_ROOT / "run-engine.sh").read_text(encoding="utf-8")
        self.assertIn("BASH_SOURCE", run_txt)

    def test_f17_ibus_xml_render_write_validate_cli_and_gi_parse(self) -> None:
        ensure_repo_on_syspath()
        _, IBus = load_gi_ibus()
        from voice_on_linux.ibus_xml import render_component_xml, validate_component_xml, write_component_xml

        template = REPO_ROOT / "ibus" / "voice-tr.xml.in"
        self.assertTrue(template.is_file(), "ibus/voice-tr.xml.in missing")

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            exec_cmd = str(tmp / "app" / "run-engine.sh --ibus")
            xml_str = render_component_xml(exec_cmd)
            self.assertIn(exec_cmd, xml_str)

            out_xml = tmp / "voice-tr.xml"
            write_component_xml(out_xml, exec_cmd)
            self.assertTrue(validate_component_xml(out_xml))

            cli_xml = tmp / "cli-voice-tr.xml"
            proc = subprocess.run(
                [sys.executable, "-m", "voice_on_linux.ibus_xml", "--exec-path", exec_cmd, "--output", str(cli_xml)],
                cwd=str(REPO_ROOT),
                env=isolated_env(tmp),
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(validate_component_xml(cli_xml))

            comp = IBus.Component.new_from_file(str(cli_xml))
            self.assertEqual(comp.get_name(), "org.freedesktop.IBus.VoiceTr")
            engines = comp.get_engines()
            self.assertEqual(len(engines), 1)
            self.assertEqual(engines[0].get_name(), "voice-tr")
            self.assertEqual(engines[0].get_language(), "tr")

    def test_f18_f19_isolated_install_and_uninstall(self) -> None:
        install_sh = REPO_ROOT / "install.sh"
        uninstall_sh = REPO_ROOT / "uninstall.sh"
        self.assertTrue(install_sh.is_file(), "install.sh missing")
        self.assertTrue(uninstall_sh.is_file(), "uninstall.sh missing")

        for sc in (install_sh, uninstall_sh):
            syn = subprocess.run(["bash", "-n", str(sc)], capture_output=True, text=True, timeout=10)
            self.assertEqual(syn.returncode, 0, syn.stderr)
            hlp = subprocess.run(["bash", str(sc), "--help"], capture_output=True, text=True, timeout=10)
            self.assertEqual(hlp.returncode, 0, hlp.stderr)

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            sentinel = tmp / "ibus_called.log"
            fake_bin = create_fake_ibus_daemon_bin(tmp / "fake_bin", sentinel)
            env = isolated_env(tmp, extra={"PATH": f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}"})
            prefix = tmp / "prefix"
            comp_dir = tmp / "ibus_comp"
            model_dir = tmp / "models"

            inst = subprocess.run(
                [
                    "bash",
                    str(install_sh),
                    "--prefix",
                    str(prefix),
                    "--component-dir",
                    str(comp_dir),
                    "--model-dir",
                    str(model_dir),
                    "--skip-venv",
                    "--skip-pip",
                    "--skip-model",
                ],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(inst.returncode, 0, inst.stdout + "\n" + inst.stderr)
            self.assertFalse(sentinel.exists(), "install.sh must NOT invoke ibus-daemon by default")

            xml_file = comp_dir / "voice-tr.xml"
            self.assertTrue(xml_file.is_file(), "Generated voice-tr.xml missing")
            xml_text = xml_file.read_text(encoding="utf-8")
            self.assertIn(str(prefix / "run-engine.sh"), xml_text)
            self.assertTrue((prefix / "run-engine.sh").is_file())

            uninst = subprocess.run(
                [
                    "bash",
                    str(uninstall_sh),
                    "--prefix",
                    str(prefix),
                    "--component-dir",
                    str(comp_dir),
                    "--model-dir",
                    str(model_dir),
                ],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(uninst.returncode, 0, uninst.stdout + "\n" + uninst.stderr)
            self.assertFalse(sentinel.exists(), "uninstall.sh must NOT invoke ibus-daemon by default")
            self.assertFalse(xml_file.exists(), "voice-tr.xml should be removed on uninstall")
            self.assertFalse(prefix.exists(), "Installed prefix should be removed on uninstall")

    def test_f20_f21_f22_docs_license_gitignore_and_unit_tests_present(self) -> None:
        license_file = REPO_ROOT / "LICENSE"
        readme_file = REPO_ROOT / "README.md"
        gitignore_file = REPO_ROOT / ".gitignore"
        self.assertTrue(license_file.is_file(), "LICENSE missing")
        self.assertTrue(readme_file.is_file(), "README.md missing")
        self.assertTrue(gitignore_file.is_file(), ".gitignore missing")

        lic_text = license_file.read_text(encoding="utf-8")
        self.assertIn("MIT License", lic_text)
        self.assertIn("Permission is hereby granted, free of charge", lic_text)

        gi_text = gitignore_file.read_text(encoding="utf-8")
        for pat in (".agents/", ".venv/", "__pycache__/", "models/", "*.onnx", "*.part"):
            self.assertIn(pat, gi_text)

        for test_mod in (
            "test_config.py",
            "test_downloader.py",
            "test_engine_lifecycle.py",
            "test_installer.py",
            "test_streaming_integration.py",
        ):
            self.assertTrue((REPO_ROOT / "tests" / test_mod).is_file(), f"Missing tests/{test_mod}")


if __name__ == "__main__":
    unittest.main()
