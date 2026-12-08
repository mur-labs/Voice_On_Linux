"""Offline unit and lifecycle tests for voice_on_linux.engine."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import json
import logging
import os
from pathlib import Path
import signal
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock

import gi

gi.require_version("IBus", "1.0")
from gi.repository import GLib, GObject, IBus

from voice_on_linux import engine as engine_mod
from voice_on_linux.config import EngineConfig, load_engine_config


class _DummyBus:
    def get_connection(self) -> None:
        return None


def _pump_glib(predicate, timeout: float = 2.0) -> bool:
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
class _FakeStream:
    accepted: list[tuple[int, int]] = field(default_factory=list)
    finished: bool = False
    ready_steps: int = 0
    decode_calls: int = 0
    current_result: str = ""
    endpoint_flag: bool = False
    reset_count: int = 0

    def accept_waveform(self, sample_rate: int, samples) -> None:
        self.accepted.append((int(sample_rate), len(samples)))
        self.ready_steps += 1

    def input_finished(self) -> None:
        self.finished = True
        self.ready_steps += 1


class _FakeRecognizer:
    """Fake sherpa_onnx.OnlineRecognizer whose reset() returns None."""

    def __init__(
        self,
        outputs: list[tuple[str, bool]] | None = None,
        flush_text: str = "",
    ) -> None:
        self.outputs = list(outputs or [])
        self.flush_text = flush_text
        self.streams: list[_FakeStream] = []
        self._out_idx = 0

    def create_stream(self) -> _FakeStream:
        s = _FakeStream()
        self.streams.append(s)
        return s

    def is_ready(self, stream: _FakeStream) -> bool:
        return stream.ready_steps > 0

    def decode_stream(self, stream: _FakeStream) -> None:
        if stream.ready_steps <= 0:
            return
        stream.ready_steps -= 1
        stream.decode_calls += 1
        if stream.finished:
            if self.flush_text:
                stream.current_result = self.flush_text
            return
        # decode_calls == 1 corresponds to initial silence_before_samples
        if stream.decode_calls == 1 and len(stream.accepted) == 1:
            return
        if self._out_idx < len(self.outputs):
            text, is_ep = self.outputs[self._out_idx]
            self._out_idx += 1
            stream.current_result = text
            stream.endpoint_flag = is_ep

    def get_result(self, stream: _FakeStream) -> str:
        return stream.current_result

    def is_endpoint(self, stream: _FakeStream) -> bool:
        return stream.endpoint_flag

    def reset(self, stream: _FakeStream) -> None:
        stream.reset_count += 1
        stream.current_result = ""
        stream.endpoint_flag = False
        # Matches sherpa_onnx C++ runtime behavior: returns None!
        return None


class _FakeCapture:
    """Deterministic in-memory audio capture backend."""

    def __init__(
        self,
        chunks: list[bytes],
        exit_code: int | None = 0,
        delay_s: float = 0.0,
        on_start: list[str] | None = None,
        label: str = "cap",
    ) -> None:
        self._chunks = list(chunks)
        self._exit_code = exit_code
        self._delay_s = delay_s
        self._idx = 0
        self._stopped = False
        self.stop_calls = 0
        if on_start is not None:
            on_start.append(label)

    def read(self, n: int) -> bytes:
        if self._delay_s > 0:
            time.sleep(self._delay_s)
        if self._stopped or self._idx >= len(self._chunks):
            return b""
        chunk = self._chunks[self._idx]
        self._idx += 1
        return chunk[:n]

    def poll(self) -> int | None:
        return self._exit_code if self._stopped else None

    def stop(self) -> int | None:
        self._stopped = True
        self.stop_calls += 1
        return self._exit_code


class TestImportAndLogging(unittest.TestCase):
    def test_import_has_no_side_effects_even_with_unwritable_xdg_runtime_dir(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            blocker_file = tmp / "not_a_dir"
            blocker_file.write_text("x", encoding="utf-8")

            env = os.environ.copy()
            env["XDG_RUNTIME_DIR"] = str(blocker_file / "sub")
            proc = subprocess.run(
                [sys.executable, "-c", "import voice_on_linux.engine"],
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)

            writable_rt = tmp / "rt"
            writable_rt.mkdir()
            env["XDG_RUNTIME_DIR"] = str(writable_rt)
            proc2 = subprocess.run(
                [sys.executable, "-c", "import voice_on_linux.engine"],
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(proc2.returncode, 0, proc2.stderr)
            self.assertEqual(list(writable_rt.glob("*.log")), [])

    def test_configure_logging_writes_file_and_falls_back_on_oserror(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            log_path = tmp / "logs" / "engine.log"
            engine_mod.configure_logging(log_file=log_path)
            engine_mod.log.info("test-log-line")
            for h in logging.getLogger().handlers:
                h.flush()
            self.assertTrue(log_path.is_file())
            self.assertIn("test-log-line", log_path.read_text(encoding="utf-8"))

            blocker = tmp / "file_not_dir"
            blocker.write_text("x", encoding="utf-8")
            bad_log = blocker / "cannot_open.log"
            engine_mod.configure_logging(log_file=bad_log)
            handler_types = [type(h) for h in logging.getLogger().handlers]
            self.assertIn(logging.StreamHandler, handler_types)
            self.assertNotIn(logging.FileHandler, handler_types)


class TestCreateRecognizer(unittest.TestCase):
    def _make_stub_model_dir(self, root: Path) -> Path:
        model_dir = root / "model"
        model_dir.mkdir()
        for name in ("tokens.txt", "encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx"):
            (model_dir / name).write_bytes(b"stub")
        return model_dir

    def test_missing_dir_or_files_raises_file_not_found_before_sherpa(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            called = []
            fake_sherpa = SimpleNamespace(
                OnlineRecognizer=SimpleNamespace(
                    from_transducer=lambda **kw: called.append(kw)
                )
            )

            missing_cfg = EngineConfig(model_dir=tmp / "missing", toggle_keyval=IBus.KEY_F9)
            with self.assertRaises(FileNotFoundError):
                engine_mod.create_recognizer(missing_cfg, sherpa_module=fake_sherpa)
            self.assertEqual(called, [])

            for missing_name in ("tokens.txt", "encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx"):
                mdir = tmp / f"partial_{missing_name}"
                mdir.mkdir()
                for name in ("tokens.txt", "encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx"):
                    if name != missing_name:
                        (mdir / name).write_bytes(b"stub")
                cfg = EngineConfig(model_dir=mdir, toggle_keyval=IBus.KEY_F9)
                with self.assertRaises(FileNotFoundError):
                    engine_mod.create_recognizer(cfg, sherpa_module=fake_sherpa)
                self.assertEqual(called, [])

    def test_invalid_parameters_raise_value_error_before_sherpa(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mdir = self._make_stub_model_dir(Path(td))
            called = []
            fake_sherpa = SimpleNamespace(
                OnlineRecognizer=SimpleNamespace(
                    from_transducer=lambda **kw: called.append(kw)
                )
            )

            invalid_configs = [
                EngineConfig(model_dir=mdir, toggle_keyval=IBus.KEY_F9, decoding_method="beam_invalid"),
                EngineConfig(model_dir=mdir, toggle_keyval=IBus.KEY_F9, num_threads=0),
                EngineConfig(model_dir=mdir, toggle_keyval=IBus.KEY_F9, num_threads=-2),
                EngineConfig(model_dir=mdir, toggle_keyval=IBus.KEY_F9, max_active_paths=0),
                EngineConfig(model_dir=mdir, toggle_keyval=IBus.KEY_F9, sample_rate=0),
                EngineConfig(model_dir=mdir, toggle_keyval=IBus.KEY_F9, sample_rate=-16000),
            ]
            for cfg in invalid_configs:
                with self.assertRaises(ValueError):
                    engine_mod.create_recognizer(cfg, sherpa_module=fake_sherpa)
            self.assertEqual(called, [])

    def test_forwards_all_14_config_parameters(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mdir = self._make_stub_model_dir(Path(td))
            (mdir / "config.json").write_text(
                json.dumps(
                    {
                        "sample_rate": 16000,
                        "normalize_samples": False,
                        "decoding_method": "greedy_search",
                        "max_active_paths": 8,
                        "blank_penalty": 0.25,
                        "enable_endpoint_detection": False,
                        "rule1_min_trailing_silence": 3.0,
                        "rule2_min_trailing_silence": 1.5,
                        "rule3_min_utterance_length": 30.0,
                    }
                ),
                encoding="utf-8",
            )
            cfg = load_engine_config(model_dir=mdir, num_threads=4, ibus_module=IBus)
            captured: dict[str, object] = {}

            class FakeRec:
                @staticmethod
                def from_transducer(**kwargs: object) -> str:
                    captured.update(kwargs)
                    return "OK_REC"

            fake_sherpa = SimpleNamespace(OnlineRecognizer=FakeRec)
            res = engine_mod.create_recognizer(cfg, sherpa_module=fake_sherpa)
            self.assertEqual(res, "OK_REC")
            self.assertEqual(
                captured,
                {
                    "tokens": str(mdir / "tokens.txt"),
                    "encoder": str(mdir / "encoder.int8.onnx"),
                    "decoder": str(mdir / "decoder.int8.onnx"),
                    "joiner": str(mdir / "joiner.int8.onnx"),
                    "num_threads": 4,
                    "sample_rate": 16000,
                    "normalize_samples": False,
                    "decoding_method": "greedy_search",
                    "max_active_paths": 8,
                    "blank_penalty": 0.25,
                    "enable_endpoint_detection": False,
                    "rule1_min_trailing_silence": 3.0,
                    "rule2_min_trailing_silence": 1.5,
                    "rule3_min_utterance_length": 30.0,
                },
            )


class TestVoiceEngineLifecycleAndKeys(unittest.TestCase):
    def setUp(self) -> None:
        IBus.init()
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        self.cfg = load_engine_config(
            model_dir=self.tmp_path,
            toggle_key="F9",
            env={"HOME": str(self.tmp_path)},
            ibus_module=IBus,
        )

    def tearDown(self) -> None:
        engine_mod.VoiceEngine.set_defaults()
        self._tmp.cleanup()

    def _make_engine(self, cfg: EngineConfig | None = None, rec=None, cap_factory=None):
        eng = engine_mod.VoiceEngine(
            _DummyBus(),
            "/org/freedesktop/IBus/Engine/UnitTest",
            cfg or self.cfg,
            recognizer_provider=lambda: rec or _FakeRecognizer(),
            audio_capture_factory=cap_factory,
        )
        commits: list[str] = []
        preedits: list[tuple[str, int, bool, IBus.Text]] = []
        props: list[IBus.PropList] = []
        updated: list[tuple[str, int]] = []
        patches = [
            mock.patch.object(eng, "commit_text", side_effect=lambda t: commits.append(t.get_text())),
            mock.patch.object(
                eng,
                "update_preedit_text",
                side_effect=lambda t, cur, vis: preedits.append((t.get_text(), int(cur), bool(vis), t)),
            ),
            mock.patch.object(eng, "register_properties", side_effect=lambda pl: props.append(pl)),
            mock.patch.object(eng, "update_property", side_effect=lambda p: updated.append((p.get_key(), int(p.get_state())))),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(eng.do_destroy)
        return eng, commits, preedits, props, updated

    def test_gobject_new_construction_and_destroy_lifecycle(self) -> None:
        # Zero-arg GObject.new uses class defaults
        engine_mod.VoiceEngine.set_defaults(config=self.cfg)
        g_eng = GObject.new(
            engine_mod.VoiceEngine.__gtype__,
            engine_name="voice-tr",
            object_path="/org/freedesktop/IBus/Engine/GObj",
            connection=None,
        )
        self.assertIsInstance(g_eng, engine_mod.VoiceEngine)
        self.assertIn(g_eng, engine_mod._ACTIVE_ENGINES)
        g_eng.do_destroy()
        self.assertNotIn(g_eng, engine_mod._ACTIVE_ENGINES)
        # Idempotent do_destroy
        g_eng.do_destroy()

    def test_make_preedit_uses_unicode_codepoint_length(self) -> None:
        sample = "🎤 ğüşıöçĞÜŞİÖÇ"
        ib_text = engine_mod._make_preedit(sample)
        self.assertEqual(ib_text.get_text(), sample)
        self.assertEqual(ib_text.get_length(), len(sample))
        attrs = ib_text.get_attributes()
        self.assertIsNotNone(attrs)
        attr0 = attrs.get(0)
        self.assertEqual(attr0.get_attr_type(), IBus.AttrType.UNDERLINE)
        self.assertEqual(attr0.get_value(), int(IBus.AttrUnderline.SINGLE))
        self.assertEqual(attr0.get_start_index(), 0)
        self.assertEqual(attr0.get_end_index(), len(sample))

    def test_key_handling_toggle_modifiers_enter_escape_and_idle(self) -> None:
        custom_cfg = load_engine_config(
            model_dir=self.tmp_path,
            toggle_key="F8",
            env={"HOME": str(self.tmp_path)},
            ibus_module=IBus,
        )
        eng, *_ = self._make_engine(cfg=custom_cfg)
        events: list[str] = []

        with (
            mock.patch.object(eng, "start_listening", side_effect=lambda: (events.append("start"), setattr(eng, "_listening", True))),
            mock.patch.object(eng, "stop_listening", side_effect=lambda commit=True: (events.append(f"stop:{commit}"), setattr(eng, "_listening", False))),
        ):
            # Idle keys pass through
            self.assertFalse(eng.do_process_key_event(IBus.KEY_a, 0, 0))
            self.assertFalse(eng.do_process_key_event(IBus.KEY_Return, 0, 0))
            self.assertFalse(eng.do_process_key_event(IBus.KEY_Escape, 0, 0))
            self.assertFalse(eng.do_process_key_event(IBus.KEY_Escape, 0, IBus.ModifierType.RELEASE_MASK))
            self.assertFalse(eng.do_process_key_event(IBus.KEY_F9, 0, 0))

            # Ctrl/Alt/Shift/Super + F8 pass through
            for mod in (
                IBus.ModifierType.CONTROL_MASK,
                IBus.ModifierType.MOD1_MASK,
                IBus.ModifierType.SHIFT_MASK,
                IBus.ModifierType.SUPER_MASK,
            ):
                self.assertFalse(eng.do_process_key_event(IBus.KEY_F8, 0, mod))

            # F8 + NumLock + CapsLock toggles ON and consumes release
            num_caps = IBus.ModifierType.MOD2_MASK | IBus.ModifierType.LOCK_MASK
            self.assertTrue(eng.do_process_key_event(IBus.KEY_F8, 0, num_caps))
            self.assertTrue(eng.do_process_key_event(IBus.KEY_F8, 0, IBus.ModifierType.RELEASE_MASK | num_caps))
            self.assertEqual(events, ["start"])

            # Normal & modified keys pass through while listening
            self.assertFalse(eng.do_process_key_event(IBus.KEY_a, 0, 0))
            self.assertFalse(eng.do_process_key_event(IBus.KEY_Return, 0, IBus.ModifierType.CONTROL_MASK))
            self.assertFalse(eng.do_process_key_event(IBus.KEY_Escape, 0, IBus.ModifierType.MOD1_MASK))

            # Escape cancels and consumes BOTH press and release
            self.assertTrue(eng.do_process_key_event(IBus.KEY_Escape, 0, 0))
            self.assertTrue(eng.do_process_key_event(IBus.KEY_Escape, 0, IBus.ModifierType.RELEASE_MASK))
            self.assertEqual(events, ["start", "stop:False"])
            # Subsequent idle Escape release passes through
            self.assertFalse(eng.do_process_key_event(IBus.KEY_Escape, 0, IBus.ModifierType.RELEASE_MASK))

            # F8 -> Return commits and consumes release
            self.assertTrue(eng.do_process_key_event(IBus.KEY_F8, 0, 0))
            self.assertTrue(eng.do_process_key_event(IBus.KEY_Return, 0, 0))
            self.assertTrue(eng.do_process_key_event(IBus.KEY_Return, 0, IBus.ModifierType.RELEASE_MASK))
            self.assertEqual(events[-1], "stop:True")

            # F8 -> KP_Enter commits and consumes release
            self.assertTrue(eng.do_process_key_event(IBus.KEY_F8, 0, 0))
            self.assertTrue(eng.do_process_key_event(IBus.KEY_KP_Enter, 0, 0))
            self.assertTrue(eng.do_process_key_event(IBus.KEY_KP_Enter, 0, IBus.ModifierType.RELEASE_MASK))
            self.assertEqual(events[-1], "stop:True")

    def test_focus_property_sigusr1_and_cleanup_lifecycle(self) -> None:
        eng1, commits1, _, props1, _ = self._make_engine()
        eng2, _, _, _, _ = self._make_engine()

        # Unfocused SIGUSR1 is no-op
        with mock.patch.object(eng1, "toggle_listening") as t1, mock.patch.object(eng2, "toggle_listening") as t2:
            self.assertTrue(engine_mod._on_sigusr1())
            self.assertEqual(t1.call_count, 0)
            self.assertEqual(t2.call_count, 0)

        # Focus eng2 -> SIGUSR1 toggles eng2 only
        eng2.do_focus_in()
        with mock.patch.object(eng1, "toggle_listening") as t1, mock.patch.object(eng2, "toggle_listening") as t2:
            self.assertTrue(engine_mod._on_sigusr1())
            self.assertEqual(t1.call_count, 0)
            self.assertEqual(t2.call_count, 1)

        eng2.do_focus_out()
        eng1.do_focus_in()
        self.assertEqual(len(props1), 1)

        with mock.patch.object(eng1, "toggle_listening") as t1:
            eng1.do_property_activate("voice.toggle", int(IBus.PropState.CHECKED))
            eng1.do_property_activate("unrelated.prop", int(IBus.PropState.CHECKED))
            self.assertEqual(t1.call_count, 1)

        # Focus out commits pending text synchronously once
        eng1._listening = True
        eng1._current_text = "bekleyen metin"
        with mock.patch.object(eng1, "stop_listening", side_effect=lambda commit=False: setattr(eng1, "_listening", False)):
            eng1.do_focus_out()
            eng1.do_focus_out()
        self.assertEqual(commits1, ["bekleyen metin"])

        # Disable and reset stop with commit=False
        for fn in (eng1.do_disable, eng1.do_reset):
            eng1._listening = True
            with mock.patch.object(eng1, "stop_listening") as stop_spy:
                fn()
                stop_spy.assert_called_once_with(commit=False)

    def test_streaming_endpoint_flush_cancel_and_reset_none(self) -> None:
        rec = _FakeRecognizer(
            outputs=[("merhaba dünya", False), ("merhaba dünya", True), ("son", False)],
            flush_text="son söz",
        )
        chunk = b"\x00" * self.cfg.chunk_bytes
        cap = _FakeCapture([chunk, chunk, chunk, chunk], delay_s=0.02)
        eng, commits, preedits, _, updated = self._make_engine(rec=rec, cap_factory=lambda _c: cap)

        eng.do_focus_in()
        eng.start_listening()
        self.assertTrue(any(p[0] == "🎤 ..." and p[2] for p in preedits))

        ok_ep = _pump_glib(
            lambda: "merhaba dünya " in commits and any(p[0] == "son" for p in preedits),
            timeout=2.0,
        )
        self.assertTrue(ok_ep, f"Expected endpoint commit, got commits={commits}, preedits={preedits}")
        self.assertEqual(rec.streams[0].reset_count, 1)

        eng.stop_listening(commit=True)
        ok_flush = _pump_glib(lambda: "son söz" in commits, timeout=2.0)
        self.assertTrue(ok_flush, f"Expected flush commit, got commits={commits}")
        self.assertEqual(rec.streams[0].accepted[0], (16000, self.cfg.silence_before_samples))
        self.assertIn((16000, self.cfg.silence_after_samples), rec.streams[0].accepted)
        self.assertTrue(rec.streams[0].finished)
        self.assertEqual(updated[-1], ("voice.toggle", int(IBus.PropState.UNCHECKED)))

        # Cancel path skips flush and commits nothing
        rec2 = _FakeRecognizer(outputs=[("iptal metni", False)], flush_text="asla")
        cap2 = _FakeCapture([chunk, chunk], delay_s=0.05)
        eng2, commits2, preedits2, _, _ = self._make_engine(rec=rec2, cap_factory=lambda _c: cap2)
        eng2.start_listening()
        self.assertTrue(_pump_glib(lambda: any(p[0] == "iptal metni" for p in preedits2), timeout=2.0))
        eng2.stop_listening(commit=False)
        _pump_glib(lambda: not cap2.poll() is None or any(not p[2] for p in preedits2), timeout=1.0)
        self.assertEqual(commits2, [])

    def test_rapid_retoggle_preserves_flush_and_serializes_workers(self) -> None:
        rec1 = _FakeRecognizer(outputs=[("birinci", False)], flush_text="birinci son")
        rec2 = _FakeRecognizer(outputs=[("ikinci", False)], flush_text="ikinci son")
        recs = iter([rec1, rec2])
        start_order: list[str] = []
        chunk = b"\x00" * self.cfg.chunk_bytes
        caps = iter(
            [
                _FakeCapture([chunk, chunk], delay_s=0.02, on_start=start_order, label="cap1"),
                _FakeCapture([chunk, chunk], delay_s=0.02, on_start=start_order, label="cap2"),
            ]
        )

        eng, commits, preedits, _, _ = self._make_engine(
            rec=None,
            cap_factory=lambda _c: next(caps),
        )
        eng._recognizer_provider = lambda: next(recs)

        eng.start_listening()
        self.assertTrue(_pump_glib(lambda: any(p[0] == "birinci" for p in preedits), timeout=2.0))

        # Rapid stop(commit=True) followed immediately by start_listening()
        eng.stop_listening(commit=True)
        preedits.clear()
        eng.start_listening()

        # Both Session 1 flush commit and Session 2 partial/flush must succeed without wiping Session 2 preedit
        ok = _pump_glib(
            lambda: "birinci son" in commits and any(p[0] == "ikinci" for p in preedits),
            timeout=3.0,
        )
        self.assertTrue(ok, f"commits={commits}, preedits={preedits}")
        self.assertEqual(start_order, ["cap1", "cap2"])
        # Ensure Session 2's preedit was never hidden by Session 1's stale flush
        start_idx = next(i for i, p in enumerate(preedits) if p[0] == "🎤 ...")
        hidden_after_start = [p for p in preedits[start_idx + 1 :] if not p[2]]
        self.assertEqual(hidden_after_start, [])

        eng.stop_listening(commit=True)
        self.assertTrue(_pump_glib(lambda: "ikinci son" in commits, timeout=2.0))

    def test_stale_clear_preedit_and_error_timer_isolated(self) -> None:
        eng, commits, preedits, _, _ = self._make_engine(
            cap_factory=lambda _c: (_ for _ in ()).throw(FileNotFoundError("no parec")),
        )
        scheduled_timers: list[tuple[int, object, tuple[object, ...]]] = []

        def fake_timeout_add(ms: int, cb, *args):
            scheduled_timers.append((ms, cb, args))
            return 99

        with mock.patch.object(GLib, "timeout_add", side_effect=fake_timeout_add):
            eng.start_listening()
            self.assertTrue(_pump_glib(lambda: any("[Hata:" in p[0] for p in preedits), timeout=2.0))

        self.assertEqual(len(scheduled_timers), 1)
        _ms, timer_cb, timer_args = scheduled_timers[0]

        # Start new working session before stale timer fires
        chunk = b"\x00" * self.cfg.chunk_bytes
        eng._audio_capture_factory = lambda _c: _FakeCapture([chunk], delay_s=0.05)
        preedits.clear()
        eng.start_listening()
        self.assertTrue(eng._listening)
        self.assertEqual(preedits[0][0], "🎤 ...")

        # Firing stale timer callback must be a complete no-op on Session 2
        res = timer_cb(*timer_args)
        self.assertFalse(res)
        self.assertTrue(eng._listening)
        self.assertFalse(any(not p[2] for p in preedits))
        eng.stop_listening(commit=False)
        self.assertEqual(commits, [])

    def test_parec_capture_flags_and_abnormal_exit_reported(self) -> None:
        argv_log = self.tmp_path / "parec_args.jsonl"
        fake_bin = self.tmp_path / "fake_bin"
        fake_bin.mkdir()
        parec_script = fake_bin / "parec"
        parec_script.write_text(
            f"""#!{sys.executable}
import json, sys
from pathlib import Path
Path({str(argv_log)!r}).write_text(json.dumps(sys.argv[1:]), encoding="utf-8")
sys.exit(2)
""",
            encoding="utf-8",
        )
        parec_script.chmod(parec_script.stat().st_mode | stat.S_IXUSR)

        eng, commits, preedits, _, _ = self._make_engine(cap_factory=engine_mod.ParecCapture)
        orig_path = os.environ.get("PATH", "")
        try:
            os.environ["PATH"] = f"{fake_bin}{os.pathsep}{orig_path}"
            eng.start_listening()
            ok = _pump_glib(lambda: any("[Hata: Mikrofon hatası]" in p[0] for p in preedits), timeout=2.0)
            self.assertTrue(ok, f"Expected abnormal exit banner, got {preedits}")
            self.assertEqual(commits, [])
            recorded_args = json.loads(argv_log.read_text(encoding="utf-8"))
            self.assertEqual(
                recorded_args,
                ["--format=float32le", "--rate=16000", "--channels=1", "--latency-msec=80"],
            )
        finally:
            os.environ["PATH"] = orig_path

    def test_recognizer_load_error_reports_banner(self) -> None:
        eng, commits, preedits, _, _ = self._make_engine(
            rec=None,
            cap_factory=lambda _c: _FakeCapture([]),
        )
        eng._recognizer_provider = lambda: (_ for _ in ()).throw(RuntimeError("boom"))
        eng.start_listening()
        ok = _pump_glib(lambda: any("[Hata: Model yüklenemedi]" in p[0] for p in preedits), timeout=2.0)
        self.assertTrue(ok, f"Expected model error banner, got {preedits}")
        self.assertEqual(commits, [])


    def _install_fake_parec(self, name: str, script: str) -> Path:
        fake_bin = self.tmp_path / name
        fake_bin.mkdir()
        parec = fake_bin / "parec"
        parec.write_text(f"#!{sys.executable}\n{script}", encoding="utf-8")
        parec.chmod(parec.stat().st_mode | stat.S_IXUSR)
        return fake_bin

    @contextmanager
    def _path_with(self, fake_bin: Path):
        orig_path = os.environ.get("PATH", "")
        os.environ["PATH"] = f"{fake_bin}{os.pathsep}{orig_path}"
        try:
            yield
        finally:
            os.environ["PATH"] = orig_path

    def test_set_defaults_plain_functions_survive_gobject_new(self) -> None:
        rec = _FakeRecognizer(outputs=[("merhaba", False)], flush_text="dünya")
        chunk = b"\x00" * self.cfg.chunk_bytes
        cap = _FakeCapture([chunk, chunk], delay_s=0.02)

        def plain_rec():
            return rec

        def plain_cap(_cfg):
            return cap

        engine_mod.VoiceEngine.set_defaults(
            config=self.cfg,
            recognizer_provider=plain_rec,
            audio_capture_factory=plain_cap,
        )
        g_eng = GObject.new(
            engine_mod.VoiceEngine.__gtype__,
            engine_name="voice-tr",
            object_path="/org/freedesktop/IBus/Engine/GObjPlain",
            connection=None,
        )
        self.addCleanup(g_eng.do_destroy)
        commits: list[str] = []
        preedits: list[tuple[str, int, bool]] = []
        with (
            mock.patch.object(g_eng, "commit_text", side_effect=lambda t: commits.append(t.get_text())),
            mock.patch.object(
                g_eng,
                "update_preedit_text",
                side_effect=lambda t, cur, vis: preedits.append((t.get_text(), int(cur), bool(vis))),
            ),
        ):
            g_eng.start_listening()
            self.assertTrue(_pump_glib(lambda: any(p[0] == "merhaba" for p in preedits), timeout=2.0))
            g_eng.stop_listening(commit=True)
            ok = _pump_glib(lambda: "dünya" in commits, timeout=2.0)
        self.assertTrue(ok, f"commits={commits}, preedits={preedits}")
        self.assertEqual(commits, ["dünya"])
        self.assertFalse(any("[Hata:" in p[0] for p in preedits))

    def test_parec_read_after_stop_returns_empty_and_preserves_flush(self) -> None:
        script = (
            "import sys, time\n"
            f"sys.stdout.buffer.write(b'\\x00' * {self.cfg.chunk_bytes})\n"
            "sys.stdout.buffer.flush()\n"
            "time.sleep(30)\n"
        )
        fake_bin = self._install_fake_parec("parec_read_after_stop", script)
        with self._path_with(fake_bin):
            cap = engine_mod.ParecCapture(self.cfg)
            self.assertEqual(cap.read(self.cfg.chunk_bytes), b"\x00" * self.cfg.chunk_bytes)
            cap.stop()
            self.assertEqual(cap.read(self.cfg.chunk_bytes), b"")
            cap.stop()

        # Stop-before-read race: closing stdout mid-loop must still flush trailing text.
        entered = threading.Event()
        proceed = threading.Event()

        class _GatedParec(engine_mod.ParecCapture):
            def __init__(self, cfg):
                super().__init__(cfg)
                self._reads = 0

            def read(self, n):
                self._reads += 1
                if self._reads == 2:
                    entered.set()
                    proceed.wait(2.0)
                return super().read(n)

        fake_bin = self._install_fake_parec("parec_race", script)
        eng, commits, preedits, _, _ = self._make_engine(
            rec=_FakeRecognizer(outputs=[("devam", False)], flush_text="must_flush"),
            cap_factory=_GatedParec,
        )
        errors: list[BaseException] = []
        original_loop = eng._audio_loop

        def guarded(session, prev_worker=None):
            try:
                original_loop(session, prev_worker)
            except BaseException as exc:  # noqa: BLE001 - asserted empty below
                errors.append(exc)

        eng._audio_loop = guarded
        with self._path_with(fake_bin):
            eng.start_listening()
            self.assertTrue(
                _pump_glib(
                    lambda: entered.is_set() and any(p[0] == "devam" for p in preedits),
                    timeout=2.0,
                ),
                f"preedits={preedits}",
            )
            eng.stop_listening(commit=True)
            proceed.set()
            ok = _pump_glib(lambda: "must_flush" in commits, timeout=2.0)
        self.assertTrue(ok, f"commits={commits}, errors={errors}")
        self.assertEqual(errors, [])
        self.assertEqual(commits, ["must_flush"])
        self.assertEqual(preedits[-1][:3], ("", 0, False))

    def test_early_stop_during_slow_prev_worker_clears_preedit(self) -> None:
        flush_entered = threading.Event()
        flush_gate = threading.Event()

        class _SlowFlushRecognizer(_FakeRecognizer):
            def decode_stream(self, stream):
                if stream.finished and not flush_entered.is_set():
                    flush_entered.set()
                    flush_gate.wait(2.0)
                super().decode_stream(stream)

        rec1 = _SlowFlushRecognizer(outputs=[], flush_text="s1_done")
        recs = iter([rec1])
        chunk = b"\x00" * self.cfg.chunk_bytes
        eng, commits, preedits, _, _ = self._make_engine(
            cap_factory=lambda _c: _FakeCapture([chunk], delay_s=0.02)
        )
        eng._recognizer_provider = lambda: next(recs)
        eng.start_listening()
        self.assertTrue(flush_entered.wait(2.0))
        eng.stop_listening(commit=True)

        eng.start_listening()
        w2 = eng._worker
        self.assertTrue(any(p[0] == "🎤 ..." for p in preedits))
        eng.stop_listening(commit=True)
        flush_gate.set()

        assert w2 is not None
        w2.join(3.0)
        self.assertFalse(w2.is_alive())
        _pump_glib(lambda: False, timeout=0.1)
        self.assertEqual(commits, ["s1_done"])
        self.assertFalse(eng._listening)
        self.assertEqual(preedits[-1][:3], ("", 0, False))

    def test_focus_out_during_endpoint_does_not_double_commit(self) -> None:
        entered = threading.Event()
        release = threading.Event()

        class _BlockingEndpointRecognizer(_FakeRecognizer):
            def is_endpoint(self, stream):
                is_ep = super().is_endpoint(stream)
                if is_ep and not entered.is_set():
                    entered.set()
                    release.wait(2.0)
                return is_ep

        rec = _BlockingEndpointRecognizer(outputs=[("merhaba", True)], flush_text="")
        chunk = b"\x00" * self.cfg.chunk_bytes
        eng, commits, preedits, _, _ = self._make_engine(
            rec=rec,
            cap_factory=lambda _c: _FakeCapture([chunk, chunk], delay_s=0.02),
        )
        eng.start_listening()
        self.assertTrue(entered.wait(2.0))
        self.assertEqual(eng._current_text, "merhaba")

        eng.do_focus_out()
        release.set()
        assert eng._worker is not None
        eng._worker.join(2.0)
        _pump_glib(lambda: False, timeout=0.1)
        self.assertEqual(commits, ["merhaba"])

    def test_escape_cancel_blocks_queued_endpoint_commit(self) -> None:
        queued = threading.Event()

        class _QueuedEndpointRecognizer(_FakeRecognizer):
            def reset(self, stream):
                queued.set()
                return super().reset(stream)

        rec = _QueuedEndpointRecognizer(outputs=[("iptal_edilecek", True)], flush_text="")
        chunk = b"\x00" * self.cfg.chunk_bytes
        eng, commits, preedits, _, _ = self._make_engine(
            rec=rec,
            cap_factory=lambda _c: _FakeCapture([chunk, chunk], delay_s=0.02),
        )
        eng.start_listening()
        self.assertTrue(queued.wait(2.0))
        self.assertTrue(eng._listening)

        self.assertTrue(eng.do_process_key_event(IBus.KEY_Escape, 0, 0))
        assert eng._worker is not None
        eng._worker.join(2.0)
        _pump_glib(lambda: False, timeout=0.1)
        self.assertEqual(commits, [])
        self.assertEqual(preedits[-1][:3], ("", 0, False))

    def test_slow_recognizer_load_during_retoggle_does_not_overlap_captures(self) -> None:
        rec1_entered = threading.Event()
        rec1_release = threading.Event()
        cap2_started = threading.Event()
        tracker = {"active": 0, "max": 0, "labels": []}
        lock = threading.Lock()
        chunk = b"\x00" * self.cfg.chunk_bytes

        class _TrackingCapture(_FakeCapture):
            def __init__(self, label: str) -> None:
                super().__init__([chunk] * 200, delay_s=0.02)
                with lock:
                    tracker["active"] += 1
                    tracker["max"] = max(tracker["max"], tracker["active"])
                    tracker["labels"].append(label)

            def stop(self):
                with lock:
                    if not self._stopped:
                        tracker["active"] -= 1
                return super().stop()

        state = {"rec_calls": 0, "cap_calls": 0}

        def provide_recognizer():
            state["rec_calls"] += 1
            if state["rec_calls"] == 1:
                rec1_entered.set()
                rec1_release.wait(5.0)
                return _FakeRecognizer(outputs=[], flush_text="")
            return _FakeRecognizer(outputs=[("ikinci", False)], flush_text="ikinci son")

        def make_capture(_cfg):
            state["cap_calls"] += 1
            if state["cap_calls"] == 1:
                # Session 1 never reaches capture creation, so the first one is Session 2's.
                cap2_started.set()
            return _TrackingCapture(f"cap{state['cap_calls']}")

        eng, commits, preedits, _, _ = self._make_engine(rec=None, cap_factory=make_capture)
        eng._recognizer_provider = provide_recognizer
        eng.start_listening()
        self.assertTrue(rec1_entered.wait(2.0))
        w1 = eng._worker

        eng.stop_listening(commit=True)
        eng.start_listening()
        self.assertTrue(cap2_started.wait(4.0), f"tracker={tracker}")
        cap2_ref = eng._capture
        rec1_release.set()
        assert w1 is not None
        w1.join(3.0)

        self.assertFalse(w1.is_alive())
        self.assertEqual(tracker["labels"], ["cap1"])
        self.assertEqual(tracker["max"], 1)
        self.assertIs(eng._capture, cap2_ref)
        self.assertTrue(eng._listening)
        self.assertTrue(_pump_glib(lambda: any(p[0] == "ikinci" for p in preedits), timeout=2.0))
        eng.stop_listening(commit=True)
        ok = _pump_glib(lambda: "ikinci son" in commits, timeout=2.0)
        self.assertTrue(ok, f"commits={commits}")
        self.assertEqual(commits, ["ikinci son"])

    def test_unaligned_midstream_pcm_chunks_buffered_into_float32_samples(self) -> None:
        class _SampleRecordingStream(_FakeStream):
            def __init__(self) -> None:
                super().__init__()
                self.samples: list[float] = []

            def accept_waveform(self, sample_rate, samples) -> None:
                super().accept_waveform(sample_rate, samples)
                self.samples.extend(float(v) for v in samples)

        class _SampleRecognizer(_FakeRecognizer):
            def create_stream(self):
                s = _SampleRecordingStream()
                self.streams.append(s)
                return s

        zero_silence_cfg = EngineConfig(
            model_dir=self.tmp_path,
            toggle_keyval=IBus.KEY_F9,
            silence_before_s=0.0,
            silence_after_s=0.0,
        )
        raw = struct.pack("<ff", 1.0, 2.0)
        rec = _SampleRecognizer(outputs=[], flush_text="")
        eng, _, _, _, _ = self._make_engine(
            cfg=zero_silence_cfg,
            rec=rec,
            cap_factory=lambda _c: _FakeCapture([raw[:5], raw[5:]], delay_s=0.01),
        )
        eng.start_listening()
        self.assertTrue(
            _pump_glib(lambda: bool(rec.streams) and rec.streams[0].finished, timeout=2.0)
        )
        self.assertEqual(rec.streams[0].samples, [1.0, 2.0])


class TestMainAndVoiceApp(unittest.TestCase):
    def test_cli_help(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "voice_on_linux.engine", "--help"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for flag in ("--ibus", "--model-dir", "--toggle-key", "--threads"):
            self.assertIn(flag, proc.stdout)

    def test_main_ibus_and_standalone_registration_with_warmup_failure(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            missing_dir = Path(td) / "no_model"
            for exec_by_ibus in (True, False):
                bus_mock = mock.MagicMock()
                bus_mock.get_connection.return_value = None
                factory_mock = mock.MagicMock()
                sig_calls = []

                class InstantLoop:
                    def run(self) -> None:
                        time.sleep(0.03)

                    def quit(self) -> None:
                        return None

                argv = ["--model-dir", str(missing_dir)]
                if exec_by_ibus:
                    argv.insert(0, "--ibus")

                with (
                    mock.patch.object(IBus, "Bus", return_value=bus_mock),
                    mock.patch.object(IBus.Factory, "new", return_value=factory_mock),
                    mock.patch.object(GLib, "MainLoop", InstantLoop),
                    mock.patch.object(
                        GLib,
                        "unix_signal_add",
                        side_effect=lambda _p, signum, cb: sig_calls.append((signum, cb)) or 1,
                    ),
                    mock.patch.object(engine_mod, "configure_logging"),
                ):
                    rc = engine_mod.main(argv)

                self.assertEqual(rc, 0)
                factory_mock.add_engine.assert_called_once_with(
                    "voice-tr", engine_mod.VoiceEngine.__gtype__
                )
                self.assertEqual(len(sig_calls), 1)
                self.assertEqual(sig_calls[0][0], signal.SIGUSR1)
                if exec_by_ibus:
                    bus_mock.request_name.assert_called_once_with(
                        "org.freedesktop.IBus.VoiceTr", 0
                    )
                else:
                    bus_mock.register_component.assert_called_once()


class TestQualityAuditEngineFixes(TestVoiceEngineLifecycleAndKeys):
    """Regression tests for R2, R3 logging, and R4 engine fixes."""

    def test_focus_out_after_queued_endpoint_idle_commits_once(self) -> None:
        entered_reset = threading.Event()
        release_reset = threading.Event()

        class _ResetBlockingRecognizer(_FakeRecognizer):
            def reset(self, stream):
                if not entered_reset.is_set():
                    entered_reset.set()
                    release_reset.wait(2.0)
                return super().reset(stream)

        rec = _ResetBlockingRecognizer(outputs=[("cümle bir", True)], flush_text="")
        chunk = b"\x00" * self.cfg.chunk_bytes
        eng, commits, preedits, _, _ = self._make_engine(
            rec=rec,
            cap_factory=lambda _c: _FakeCapture([chunk, chunk], delay_s=0.01),
        )
        eng.start_listening()
        # Wait until worker queued _commit_and_clear via GLib.idle_add and cleared _current_text,
        # BEFORE pumping GLib main loop.
        self.assertTrue(entered_reset.wait(2.0))
        self.assertEqual(eng._current_text, "")

        eng.do_focus_out()
        release_reset.set()
        assert eng._worker is not None
        eng._worker.join(2.0)
        _pump_glib(lambda: False, timeout=0.1)
        self.assertEqual(commits, ["cümle bir "])
        self.assertFalse(eng._listening)
        self.assertEqual(preedits[-1][:3], ("", 0, False))

    def test_stop_listening_stubborn_capture_does_not_hang_or_deadlock(self) -> None:
        read_entered = threading.Event()
        read_release = threading.Event()
        close_called = threading.Event()

        class _DeadlockingStdout:
            closed = False

            def read(self, _n: int) -> bytes:
                read_entered.set()
                read_release.wait(5.0)
                return b""

            def close(self) -> None:
                close_called.set()
                raise AssertionError("stdout.close() must not be called while reader/proc is hung")

        class _StubbornPopen:
            def __init__(self, *_a, **_kw) -> None:
                self.stdout = _DeadlockingStdout()
                self.returncode = None

            def poll(self):
                return None

            def terminate(self) -> None:
                return None

            def kill(self) -> None:
                return None

            def wait(self, timeout=None):
                raise subprocess.TimeoutExpired("parec", timeout or 0.25)

        with mock.patch.object(subprocess, "Popen", _StubbornPopen):
            eng, _, _, _, _ = self._make_engine(
                rec=_FakeRecognizer(),
                cap_factory=engine_mod.ParecCapture,
            )
            eng.start_listening()
            self.assertTrue(read_entered.wait(2.0))

            t0 = time.monotonic()
            eng.stop_listening(commit=False)
            elapsed = time.monotonic() - t0

        read_release.set()
        if eng._worker is not None:
            eng._worker.join(2.0)
        self.assertLess(elapsed, 3.0)
        self.assertFalse(close_called.is_set())
        self.assertFalse(eng._listening)

        # Real OS pipe backed stubborn Popen (exercises select.poll path in ParecCapture.read)
        r_fd, w_fd = os.pipe()
        pipe_reader = os.fdopen(r_fd, "rb", buffering=0)
        self.addCleanup(lambda: (pipe_reader.close() if not pipe_reader.closed else None))

        class _PipeStubbornPopen:
            def __init__(self, *_a, **_kw) -> None:
                self.stdout = pipe_reader
                self.returncode = None

            def poll(self):
                return None

            def terminate(self) -> None:
                return None

            def kill(self) -> None:
                return None

            def wait(self, timeout=None):
                raise subprocess.TimeoutExpired("parec", timeout or 0.25)

        try:
            with mock.patch.object(subprocess, "Popen", _PipeStubbornPopen):
                eng2, _, _, _, _ = self._make_engine(
                    rec=_FakeRecognizer(),
                    cap_factory=engine_mod.ParecCapture,
                )
                eng2.start_listening()
                time.sleep(0.05)
                t1 = time.monotonic()
                eng2.stop_listening(commit=False)
                pipe_elapsed = time.monotonic() - t1
                assert eng2._worker is not None
                eng2._worker.join(2.0)
            self.assertLess(pipe_elapsed, 3.0)
            self.assertFalse(eng2._worker.is_alive())
            self.assertFalse(eng2._listening)
        finally:
            try:
                os.close(w_fd)
            except OSError:
                pass

    def test_stop_during_capture_factory_stops_capture_without_leaking(self) -> None:
        factory_entered = threading.Event()
        factory_release = threading.Event()
        created_captures: list[_FakeCapture] = []

        def slow_capture_factory(_cfg):
            factory_entered.set()
            factory_release.wait(2.0)
            cap = _FakeCapture([], delay_s=0.01)
            created_captures.append(cap)
            return cap

        eng, _, _, _, _ = self._make_engine(
            rec=_FakeRecognizer(),
            cap_factory=slow_capture_factory,
        )
        eng.start_listening()
        self.assertTrue(factory_entered.wait(2.0))
        eng.stop_listening(commit=False)
        factory_release.set()
        assert eng._worker is not None
        eng._worker.join(2.0)
        _pump_glib(lambda: False, timeout=0.05)
        self.assertEqual(len(created_captures), 1)
        self.assertTrue(created_captures[0]._stopped)
        self.assertIsNone(eng._capture)

    def test_midstream_read_oserror_and_decoder_runtime_error_recover_cleanly(self) -> None:
        for mode in ("read_oserror", "decode_runtime_error"):
            with self.subTest(mode=mode):
                chunk = b"\x00" * self.cfg.chunk_bytes
                if mode == "read_oserror":
                    class _ErrorCapture(_FakeCapture):
                        def read(self, n: int) -> bytes:
                            raise OSError("broken pipe")

                    cap_factory = lambda _c: _ErrorCapture([])
                    rec = _FakeRecognizer()
                else:
                    class _ErrorRecognizer(_FakeRecognizer):
                        def decode_stream(self, stream):
                            raise RuntimeError("onnx runtime boom")

                    cap_factory = lambda _c: _FakeCapture([chunk, chunk], delay_s=0.01)
                    rec = _ErrorRecognizer()

                eng, _, preedits, _, updated = self._make_engine(
                    rec=rec,
                    cap_factory=cap_factory,
                )
                eng.start_listening()
                ok = _pump_glib(
                    lambda: (not eng._listening) and any("[Hata:" in p[0] for p in preedits),
                    timeout=2.0,
                )
                self.assertTrue(ok, f"mode={mode}, preedits={preedits}")
                self.assertFalse(eng._listening)
                self.assertEqual(updated[-1], ("voice.toggle", int(IBus.PropState.UNCHECKED)))
                # Enter and Esc must no longer be swallowed
                self.assertFalse(eng.do_process_key_event(IBus.KEY_Return, 0, 0))
                self.assertFalse(eng.do_process_key_event(IBus.KEY_Escape, 0, 0))

    def test_abnormal_mid_utterance_exit_commits_recognized_text_before_banner(self) -> None:
        chunk = b"\x00" * self.cfg.chunk_bytes
        rec = _FakeRecognizer(outputs=[("tanınan kısım", False)])
        cap = _FakeCapture([chunk], exit_code=2, delay_s=0.01)

        eng = engine_mod.VoiceEngine(
            _DummyBus(),
            "/org/freedesktop/IBus/Engine/OrderTest",
            self.cfg,
            recognizer_provider=lambda: rec,
            audio_capture_factory=lambda _c: cap,
        )
        self.addCleanup(eng.do_destroy)
        timeline: list[tuple[str, str]] = []
        with (
            mock.patch.object(
                eng,
                "commit_text",
                side_effect=lambda t: timeline.append(("commit", t.get_text())),
            ),
            mock.patch.object(
                eng,
                "update_preedit_text",
                side_effect=lambda t, _c, _v: timeline.append(("preedit", t.get_text())),
            ),
            mock.patch.object(eng, "update_property"),
        ):
            eng.start_listening()
            ok = _pump_glib(
                lambda: any(kind == "preedit" and "[Hata: Mikrofon hatası]" in val for kind, val in timeline),
                timeout=2.0,
            )
            self.assertTrue(ok, f"timeline={timeline}")

        commit_idx = next(i for i, (k, v) in enumerate(timeline) if k == "commit" and v == "tanınan kısım")
        banner_idx = next(i for i, (k, v) in enumerate(timeline) if k == "preedit" and "[Hata: Mikrofon hatası]" in v)
        self.assertLess(commit_idx, banner_idx)
        self.assertFalse(eng._listening)

    def test_modified_toggle_chord_release_passes_through(self) -> None:
        eng, *_ = self._make_engine()
        # Press Ctrl+F9 -> passed through
        self.assertFalse(eng.do_process_key_event(IBus.KEY_F9, 0, IBus.ModifierType.CONTROL_MASK))
        # Release Ctrl -> passed through
        self.assertFalse(
            eng.do_process_key_event(
                IBus.KEY_Control_L,
                0,
                IBus.ModifierType.RELEASE_MASK,
            )
        )
        # Release F9 with mods==0 after Ctrl was released -> must pass through, NOT swallow
        self.assertFalse(
            eng.do_process_key_event(
                IBus.KEY_F9,
                0,
                IBus.ModifierType.RELEASE_MASK,
            )
        )
        self.assertFalse(eng._listening)

    def test_zero_audio_samples_skips_trailing_silence_flush(self) -> None:
        # Case 1: zero captured samples since startup
        rec1 = _FakeRecognizer()
        cap1 = _FakeCapture([], delay_s=0.0)
        eng1, commits1, preedits1, _, _ = self._make_engine(rec=rec1, cap_factory=lambda _c: cap1)
        eng1.start_listening()
        assert eng1._worker is not None
        eng1._worker.join(2.0)
        _pump_glib(lambda: False, timeout=0.05)
        self.assertEqual(len(rec1.streams), 1)
        self.assertNotIn((16000, self.cfg.silence_after_samples), rec1.streams[0].accepted)
        self.assertFalse(rec1.streams[0].finished)
        self.assertEqual(commits1, [])
        self.assertEqual(preedits1[-1][:3], ("", 0, False))

        # Case 2: endpoint reset occurred, then stop_listening(commit=True) with zero new samples after reset
        chunk = b"\x00" * self.cfg.chunk_bytes
        rec2 = _FakeRecognizer(outputs=[("ilk cümle", False), ("ilk cümle", True)], flush_text="hayalet")

        class _OneChunkThenWaitCapture(_FakeCapture):
            def __init__(self, c: bytes) -> None:
                super().__init__([c], delay_s=0.0)
                self._gate = threading.Event()

            def read(self, n: int) -> bytes:
                data = super().read(n)
                if data:
                    return data
                self._gate.wait(2.0)
                return b""

            def stop(self) -> int | None:
                self._gate.set()
                return super().stop()

        eng2, commits2, _, _, _ = self._make_engine(
            rec=rec2,
            cap_factory=lambda _c: _OneChunkThenWaitCapture(chunk),
        )
        eng2.start_listening()
        ok = _pump_glib(lambda: "ilk cümle " in commits2, timeout=2.0)
        self.assertTrue(ok)
        eng2.stop_listening(commit=True)
        assert eng2._worker is not None
        eng2._worker.join(2.0)
        _pump_glib(lambda: False, timeout=0.05)
        self.assertNotIn((16000, self.cfg.silence_after_samples), rec2.streams[0].accepted)
        self.assertEqual(commits2, ["ilk cümle "])

    def test_configure_logging_without_xdg_runtime_dir_is_private_and_rotating(self) -> None:
        import logging.handlers

        root_logger = logging.getLogger()
        orig_handlers = list(root_logger.handlers)
        orig_level = root_logger.level

        def _restore_logging() -> None:
            for h in list(root_logger.handlers):
                if h not in orig_handlers:
                    try:
                        h.close()
                    except Exception:
                        pass
            root_logger.handlers[:] = orig_handlers
            root_logger.setLevel(orig_level)

        self.addCleanup(_restore_logging)

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            state_home = tmp / "state_home"
            env_patch = {
                "HOME": str(tmp / "home"),
                "XDG_STATE_HOME": str(state_home),
            }
            with mock.patch.dict(os.environ, env_patch, clear=False):
                os.environ.pop("XDG_RUNTIME_DIR", None)
                engine_mod.configure_logging()
                engine_mod.log.info("private-rotating-check")
                handlers = list(logging.getLogger().handlers)
                for h in handlers:
                    h.flush()

            rotating = [h for h in handlers if isinstance(h, logging.handlers.RotatingFileHandler)]
            self.assertEqual(len(rotating), 1)
            log_path = Path(rotating[0].baseFilename)
            self.assertNotEqual(log_path, Path("/tmp/ibus-voice-tr.log"))
            self.assertEqual(log_path.parent, state_home / "voice-on-linux")
            self.assertEqual(stat.S_IMODE(log_path.parent.stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE(log_path.stat().st_mode), 0o600)
            self.assertGreater(rotating[0].maxBytes, 0)
            self.assertGreater(rotating[0].backupCount, 0)

            # Symlink at target log path must be refused cleanly
            victim = tmp / "victim.txt"
            victim.write_text("KEEP", encoding="utf-8")
            sym_log = tmp / "sym.log"
            sym_log.symlink_to(victim)
            engine_mod.configure_logging(log_file=sym_log)
            engine_mod.log.info("must-not-write-victim")
            self.assertEqual(victim.read_text(encoding="utf-8"), "KEEP")

            # Symlinked state log directory must be refused without chmodding target
            target_dir = tmp / "target_dir"
            target_dir.mkdir(mode=0o755)
            sym_state = tmp / "sym_state"
            (sym_state / "voice-on-linux").parent.mkdir(parents=True)
            (sym_state / "voice-on-linux").symlink_to(target_dir)
            with mock.patch.dict(
                os.environ,
                {"HOME": str(tmp / "home"), "XDG_STATE_HOME": str(sym_state)},
                clear=False,
            ):
                os.environ.pop("XDG_RUNTIME_DIR", None)
                engine_mod.configure_logging()
            self.assertEqual(stat.S_IMODE(target_dir.stat().st_mode), 0o755)
            self.assertFalse((target_dir / engine_mod.DEFAULT_LOG_FILENAME).exists())

    def test_modified_escape_return_chord_and_flush_decode_error_recovery(self) -> None:
        eng, *_ = self._make_engine()
        eng._listening = True
        # Ctrl+Return -> release Ctrl -> release Return must pass through while listening
        self.assertFalse(eng.do_process_key_event(IBus.KEY_Return, 0, IBus.ModifierType.CONTROL_MASK))
        self.assertFalse(eng.do_process_key_event(IBus.KEY_Return, 0, IBus.ModifierType.RELEASE_MASK))
        self.assertTrue(eng._listening)
        # Ctrl+Escape -> release Ctrl -> release Escape must pass through while listening
        self.assertFalse(eng.do_process_key_event(IBus.KEY_Escape, 0, IBus.ModifierType.CONTROL_MASK))
        self.assertFalse(eng.do_process_key_event(IBus.KEY_Escape, 0, IBus.ModifierType.RELEASE_MASK))
        self.assertTrue(eng._listening)

        # Mid-flush decoder exception after clean capture EOF resets _listening and shows error banner
        chunk = b"\x00" * self.cfg.chunk_bytes

        class _FlushFailRecognizer(_FakeRecognizer):
            def decode_stream(self, stream):
                if stream.finished:
                    raise RuntimeError("flush decode boom")
                super().decode_stream(stream)

        rec = _FlushFailRecognizer(outputs=[("kısmi", False)])
        cap = _FakeCapture([chunk], exit_code=0, delay_s=0.01)
        eng2, commits2, preedits2, _, updated2 = self._make_engine(
            rec=rec,
            cap_factory=lambda _c: cap,
        )
        eng2.start_listening()
        ok = _pump_glib(
            lambda: (not eng2._listening) and any("[Hata:" in p[0] for p in preedits2),
            timeout=2.0,
        )
        self.assertTrue(ok, f"preedits={preedits2}, commits={commits2}")
        self.assertIn("kısmi", commits2)
        self.assertEqual(updated2[-1], ("voice.toggle", int(IBus.PropState.UNCHECKED)))
        self.assertFalse(eng2.do_process_key_event(IBus.KEY_Return, 0, 0))
        self.assertFalse(eng2.do_process_key_event(IBus.KEY_Escape, 0, 0))

    def test_dead_factory_removed_and_recognizer_provider_deduplicated(self) -> None:
        self.assertFalse(hasattr(engine_mod, "VoiceEngineFactory"))
        self.assertFalse(hasattr(engine_mod.VoiceEngine, "_default_create_recognizer"))
        self.assertTrue(hasattr(engine_mod, "_CachedRecognizerProvider"))


if __name__ == "__main__":
    unittest.main()
