#!/usr/bin/env python3
"""IBus Turkish streaming voice typing engine (FastConformer RNN-T via sherpa-onnx)."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass, field
import logging
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
from typing import Any

import gi
import numpy as np

gi.require_version("IBus", "1.0")
from gi.repository import GLib, IBus

from voice_on_linux.config import (
    EngineConfig,
    VALID_DECODING_METHODS,
    load_engine_config,
    resolve_toggle_keyval,
)

ENGINE_NAME = "voice-tr"
BUS_NAME = "org.freedesktop.IBus.VoiceTr"
DEFAULT_LOG_FILENAME = "ibus-voice-tr.log"

log = logging.getLogger("ibus-voice-tr")

MOD_MASK = (
    IBus.ModifierType.CONTROL_MASK
    | IBus.ModifierType.MOD1_MASK
    | IBus.ModifierType.SUPER_MASK
    | IBus.ModifierType.SHIFT_MASK
)

_ACTIVE_ENGINES: set[VoiceEngine] = set()


def configure_logging(log_file: Path | None = None) -> None:
    """Configure runtime logging with safe stderr fallback on OSError.

    Must NOT be called at module import time so importing `voice_on_linux.engine`
    never touches `$XDG_RUNTIME_DIR` or configures root handlers implicitly.
    """
    if log_file is None:
        runtime_dir = (os.environ.get("XDG_RUNTIME_DIR") or "").strip() or "/tmp"
        target_path = Path(runtime_dir) / DEFAULT_LOG_FILENAME
    else:
        target_path = Path(log_file)

    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stderr)]
    file_error: OSError | None = None
    try:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        handlers.insert(0, logging.FileHandler(target_path, encoding="utf-8"))
    except OSError as exc:
        file_error = exc

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=handlers,
        force=True,
    )
    if file_error is not None:
        log.warning(
            "Unable to open log file %s (%s); logging to stderr only.",
            target_path,
            file_error,
        )


def create_recognizer(config: EngineConfig, sherpa_module: Any = None) -> Any:
    """Validate model paths/params and construct a sherpa-onnx OnlineRecognizer."""
    if not config.model_dir.is_dir():
        raise FileNotFoundError(f"Model directory not found: {config.model_dir}")

    required_files = (
        config.tokens_path,
        config.encoder_path,
        config.decoder_path,
        config.joiner_path,
    )
    for path in required_files:
        if not path.is_file():
            raise FileNotFoundError(f"Required model file not found: {path}")

    if config.decoding_method not in VALID_DECODING_METHODS:
        raise ValueError(
            f"Unsupported decoding_method {config.decoding_method!r}; "
            f"expected one of {sorted(VALID_DECODING_METHODS)}."
        )
    if isinstance(config.num_threads, bool) or config.num_threads < 1:
        raise ValueError(f"num_threads must be >= 1, got {config.num_threads!r}.")
    if isinstance(config.max_active_paths, bool) or config.max_active_paths < 1:
        raise ValueError(
            f"max_active_paths must be >= 1, got {config.max_active_paths!r}."
        )
    if isinstance(config.sample_rate, bool) or config.sample_rate <= 0:
        raise ValueError(f"sample_rate must be > 0, got {config.sample_rate!r}.")

    if sherpa_module is None:
        import sherpa_onnx

        sherpa_module = sherpa_onnx

    log.info("Loading FastConformer model from %s", config.model_dir)
    recognizer = sherpa_module.OnlineRecognizer.from_transducer(
        tokens=str(config.tokens_path),
        encoder=str(config.encoder_path),
        decoder=str(config.decoder_path),
        joiner=str(config.joiner_path),
        num_threads=int(config.num_threads),
        sample_rate=int(config.sample_rate),
        normalize_samples=bool(config.normalize_samples),
        decoding_method=str(config.decoding_method),
        max_active_paths=int(config.max_active_paths),
        blank_penalty=float(config.blank_penalty),
        enable_endpoint_detection=bool(config.enable_endpoint_detection),
        rule1_min_trailing_silence=float(config.rule1_min_trailing_silence),
        rule2_min_trailing_silence=float(config.rule2_min_trailing_silence),
        rule3_min_utterance_length=float(config.rule3_min_utterance_length),
    )
    log.info("Model loaded successfully")
    return recognizer


class ParecCapture:
    """Subprocess audio capture backend using PulseAudio/PipeWire `parec`."""

    def __init__(self, config: EngineConfig) -> None:
        cmd = [
            "parec",
            "--format=float32le",
            f"--rate={int(config.sample_rate)}",
            "--channels=1",
            "--latency-msec=80",
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        self._stop_lock = threading.Lock()

    def read(self, n: int) -> bytes:
        stdout = self._proc.stdout
        if stdout is None or stdout.closed:
            return b""
        try:
            return stdout.read(n)
        except ValueError:
            # `stop()` may close the pipe between the check above and this read.
            return b""

    def poll(self) -> int | None:
        return self._proc.poll()

    def stop(self) -> int | None:
        with self._stop_lock:
            if self._proc.poll() is None:
                try:
                    self._proc.terminate()
                except OSError:
                    pass
                try:
                    self._proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    try:
                        self._proc.kill()
                        self._proc.wait(timeout=1.0)
                    except (OSError, subprocess.TimeoutExpired):
                        pass
            if self._proc.stdout is not None and not self._proc.stdout.closed:
                try:
                    self._proc.stdout.close()
                except OSError:
                    pass
            return self._proc.returncode


def _make_preedit(text: str) -> IBus.Text:
    ib_text = IBus.Text.new_from_string(text)
    attrs = IBus.AttrList()
    attrs.append(
        IBus.Attribute.new(
            IBus.AttrType.UNDERLINE,
            IBus.AttrUnderline.SINGLE,
            0,
            len(text),
        )
    )
    ib_text.set_attributes(attrs)
    return ib_text


def _on_sigusr1() -> bool:
    for eng in list(_ACTIVE_ENGINES):
        if eng._focused:
            eng.toggle_listening()
            break
    return True


@dataclass
class _SessionState:
    session_id: int
    stop_event: threading.Event = field(default_factory=threading.Event)
    cancel: bool = False


class VoiceEngine(IBus.Engine):
    """IBus Engine subclass providing streaming voice dictation."""

    __gtype_name__ = "VoiceTrEngine"

    _default_config: EngineConfig | None = None
    _default_recognizer_provider: Callable[[], Any] | None = None
    _default_audio_capture_factory: Callable[[EngineConfig], Any] | None = None

    @classmethod
    def set_defaults(
        cls,
        config: EngineConfig | None = None,
        recognizer_provider: Callable[[], Any] | None = None,
        audio_capture_factory: Callable[[EngineConfig], Any] | None = None,
    ) -> None:
        """Configure class-level defaults used by zero-arg `GObject.new()`."""
        # `staticmethod` keeps plain functions unbound: a bare function stored as a
        # class attribute would become a method and receive `self` on lookup.
        cls._default_config = config
        cls._default_recognizer_provider = (
            staticmethod(recognizer_provider) if recognizer_provider is not None else None
        )
        cls._default_audio_capture_factory = (
            staticmethod(audio_capture_factory)
            if audio_capture_factory is not None
            else None
        )

    def __init__(
        self,
        bus: Any = None,
        object_path: str | None = None,
        config: EngineConfig | None = None,
        recognizer_provider: Callable[[], Any] | None = None,
        audio_capture_factory: Callable[[EngineConfig], Any] | None = None,
    ) -> None:
        conn = (
            bus.get_connection()
            if bus is not None and hasattr(bus, "get_connection")
            else None
        )
        init_kwargs: dict[str, Any] = {}
        if conn is not None:
            init_kwargs["connection"] = conn
        if object_path is not None:
            init_kwargs["object_path"] = object_path
        super().__init__(**init_kwargs)

        resolved_config = (
            config
            if config is not None
            else (
                self._default_config
                if self._default_config is not None
                else load_engine_config(ibus_module=IBus)
            )
        )
        self._config = resolved_config

        if resolved_config.toggle_keyval is None:
            resolved_key, resolved_keyval = resolve_toggle_keyval(
                resolved_config.toggle_key,
                ibus_module=IBus,
            )
        else:
            resolved_key = resolved_config.toggle_key
            resolved_keyval = int(resolved_config.toggle_keyval)
        self._toggle_key_name = resolved_key
        self._toggle_keyval = resolved_keyval

        self._recognizer_lock = threading.Lock()
        self._recognizer_cache: Any = None
        if recognizer_provider is not None:
            self._recognizer_provider = recognizer_provider
        elif self._default_recognizer_provider is not None:
            self._recognizer_provider = self._default_recognizer_provider
        else:
            self._recognizer_provider = self._default_create_recognizer

        if audio_capture_factory is not None:
            self._audio_capture_factory = audio_capture_factory
        elif self._default_audio_capture_factory is not None:
            self._audio_capture_factory = self._default_audio_capture_factory
        else:
            self._audio_capture_factory = ParecCapture

        self._listening = False
        self._focused = False
        self._destroyed = False
        self._session_id = 0
        self._active_session: _SessionState | None = None
        self._worker: threading.Thread | None = None
        self._capture: Any = None
        self._current_text = ""
        self._consumed_release_keyvals: set[int] = set()

        self._prop_list = IBus.PropList()
        self._toggle_prop = IBus.Property(
            key="voice.toggle",
            prop_type=IBus.PropType.TOGGLE,
            label=IBus.Text.new_from_string(f"Sesle Yazma ({self._toggle_key_name})"),
            icon="audio-input-microphone",
            tooltip=IBus.Text.new_from_string(
                f"Sesle yazmayı aç/kapat ({self._toggle_key_name})"
            ),
            sensitive=True,
            visible=True,
            state=IBus.PropState.UNCHECKED,
        )
        self._prop_list.append(self._toggle_prop)
        _ACTIVE_ENGINES.add(self)

    def _default_create_recognizer(self) -> Any:
        with self._recognizer_lock:
            if self._recognizer_cache is None:
                self._recognizer_cache = create_recognizer(self._config)
            return self._recognizer_cache

    def _get_recognizer(self) -> Any:
        return self._recognizer_provider()

    def do_focus_in(self) -> None:
        self._focused = True
        self._toggle_prop.set_state(
            IBus.PropState.CHECKED if self._listening else IBus.PropState.UNCHECKED
        )
        self.register_properties(self._prop_list)

    def do_focus_out(self) -> None:
        self._focused = False
        if self._listening:
            pending = self._current_text
            self.stop_listening(commit=False)
            if pending:
                self.commit_text(IBus.Text.new_from_string(pending))

    def do_disable(self) -> None:
        self._focused = False
        if self._listening:
            self.stop_listening(commit=False)

    def do_reset(self) -> None:
        if self._listening:
            self.stop_listening(commit=False)

    def do_destroy(self) -> None:
        _ACTIVE_ENGINES.discard(self)
        if getattr(self, "_destroyed", False):
            return
        self._focused = False
        if getattr(self, "_listening", False):
            self.stop_listening(commit=False)
        self._destroyed = True
        IBus.Engine.do_destroy(self)

    def do_property_activate(self, prop_name: str, state: int) -> None:
        if prop_name == "voice.toggle":
            self.toggle_listening()

    def do_process_key_event(self, keyval: int, keycode: int, state: int) -> bool:
        is_release = bool(state & IBus.ModifierType.RELEASE_MASK)
        mods = state & MOD_MASK

        if keyval == self._toggle_keyval and mods == 0:
            if not is_release:
                self.toggle_listening()
            return True

        if is_release and keyval in self._consumed_release_keyvals:
            self._consumed_release_keyvals.discard(keyval)
            return True

        if not self._listening:
            return False

        if keyval == IBus.KEY_Escape and mods == 0:
            if not is_release:
                self._consumed_release_keyvals.add(keyval)
                self.stop_listening(commit=False)
            return True

        if keyval in (IBus.KEY_Return, IBus.KEY_KP_Enter) and mods == 0:
            if not is_release:
                self._consumed_release_keyvals.add(keyval)
                self.stop_listening(commit=True)
            return True

        return False

    def toggle_listening(self) -> None:
        if self._listening:
            self.stop_listening(commit=True)
        else:
            self.start_listening()

    def start_listening(self) -> None:
        if self._listening or self._destroyed:
            return
        self._session_id += 1
        session = _SessionState(session_id=self._session_id)
        prev_worker = self._worker
        self._active_session = session
        self._listening = True
        self._current_text = ""
        self._set_prop_state(True)
        self._show_preedit(session.session_id, "🎤 ...")

        worker = threading.Thread(
            target=self._audio_loop,
            args=(session, prev_worker),
            daemon=True,
        )
        self._worker = worker
        worker.start()

    def stop_listening(self, commit: bool) -> None:
        if not self._listening:
            return
        self._listening = False
        session = self._active_session
        if session is not None:
            session.cancel = not commit
            session.stop_event.set()
        capture = self._capture
        if capture is not None:
            try:
                capture.stop()
            except OSError:
                pass
        self._set_prop_state(False)
        if not commit:
            sid = session.session_id if session is not None else self._session_id
            self._clear_preedit(sid)

    def _set_prop_state(self, active: bool) -> None:
        self._toggle_prop.set_state(
            IBus.PropState.CHECKED if active else IBus.PropState.UNCHECKED
        )
        self.update_property(self._toggle_prop)

    def _show_preedit(self, session_id: int, text: str) -> bool:
        if self._destroyed or session_id != self._session_id or not self._listening:
            return False
        ib_text = _make_preedit(text)
        self.update_preedit_text(ib_text, len(text), True)
        return False

    def _clear_preedit(self, session_id: int | None = None) -> bool:
        if self._destroyed:
            return False
        if session_id is not None and session_id != self._session_id:
            return False
        self._current_text = ""
        self.update_preedit_text(IBus.Text.new_from_string(""), 0, False)
        return False

    def _commit_and_clear(
        self,
        session: _SessionState,
        text: str,
        keep_indicator: bool,
        allow_stale_flush: bool = False,
    ) -> bool:
        if self._destroyed:
            return False
        session_id = session.session_id
        if session_id != self._session_id:
            if not allow_stale_flush or keep_indicator:
                return False
            if text:
                self.commit_text(IBus.Text.new_from_string(text))
            return False
        if session.cancel:
            # Escape / focus-out / reset cancelled this session; drop queued endpoint
            # commits so they cannot double-commit after the caller's own commit.
            return False

        self.update_preedit_text(IBus.Text.new_from_string(""), 0, False)
        if text:
            self.commit_text(IBus.Text.new_from_string(text))
        self._current_text = ""
        if keep_indicator and self._listening:
            self._show_preedit(session_id, "🎤 ...")
        return False

    def _decode_available(self, recognizer: Any, stream: Any) -> str:
        while recognizer.is_ready(stream):
            recognizer.decode_stream(stream)
        return recognizer.get_result(stream).strip()

    def _stopped(self, session: _SessionState) -> bool:
        """True when `session` was cancelled, stopped or superseded by a newer one."""
        return (
            session.cancel
            or session.stop_event.is_set()
            or session.session_id != self._session_id
        )

    def _audio_loop(
        self,
        session: _SessionState,
        prev_worker: threading.Thread | None = None,
    ) -> None:
        if prev_worker is not None and prev_worker is not threading.current_thread():
            prev_worker.join(timeout=2.0)

        if self._stopped(session):
            GLib.idle_add(self._clear_preedit, session.session_id)
            return

        try:
            recognizer = self._get_recognizer()
        except Exception:
            log.exception("Failed to load recognizer")
            GLib.idle_add(
                self._on_worker_error,
                session.session_id,
                "Model yüklenemedi",
            )
            return

        if self._stopped(session):
            # Model loading takes seconds; a stop or re-toggle meanwhile must not
            # spawn a second capture or clobber the newer session's `self._capture`.
            GLib.idle_add(self._clear_preedit, session.session_id)
            return

        stream = recognizer.create_stream()
        if self._config.silence_before_samples > 0:
            stream.accept_waveform(
                self._config.sample_rate,
                np.zeros(self._config.silence_before_samples, dtype=np.float32),
            )

        try:
            capture = self._audio_capture_factory(self._config)
        except OSError:
            log.exception("Failed to start parec")
            GLib.idle_add(
                self._on_worker_error,
                session.session_id,
                "Mikrofon açılamadı",
            )
            return

        self._capture = capture
        last_text = ""
        abnormal_exit = False
        pending = b""

        try:
            while not self._stopped(session):
                buf = capture.read(self._config.chunk_bytes)
                if not buf:
                    if not self._stopped(session):
                        exit_code = capture.stop()
                        if exit_code not in (0, None):
                            abnormal_exit = True
                            log.error("Audio capture exited unexpectedly with %s", exit_code)
                            GLib.idle_add(
                                self._on_worker_error,
                                session.session_id,
                                "Mikrofon hatası",
                            )
                    break

                pending += buf
                usable = len(pending) - (len(pending) % 4)
                if usable == 0:
                    continue
                samples = np.frombuffer(pending[:usable], dtype=np.float32)
                pending = pending[usable:]
                stream.accept_waveform(self._config.sample_rate, samples)
                text = self._decode_available(recognizer, stream)

                if text != last_text:
                    last_text = text
                    if session.session_id == self._session_id:
                        self._current_text = text
                    if text and not session.stop_event.is_set():
                        GLib.idle_add(self._show_preedit, session.session_id, text)

                if recognizer.is_endpoint(stream):
                    if last_text:
                        committed = last_text + " "
                        last_text = ""
                        if session.session_id == self._session_id:
                            self._current_text = ""
                        GLib.idle_add(
                            self._commit_and_clear,
                            session,
                            committed,
                            True,
                        )
                    recognizer.reset(stream)
                    if self._config.silence_before_samples > 0:
                        stream.accept_waveform(
                            self._config.sample_rate,
                            np.zeros(
                                self._config.silence_before_samples,
                                dtype=np.float32,
                            ),
                        )
        finally:
            try:
                capture.stop()
            except OSError:
                pass
            if self._capture is capture:
                self._capture = None

        if abnormal_exit:
            return

        if session.cancel:
            GLib.idle_add(self._clear_preedit, session.session_id)
            return

        if self._config.silence_after_samples > 0:
            stream.accept_waveform(
                self._config.sample_rate,
                np.zeros(self._config.silence_after_samples, dtype=np.float32),
            )
        stream.input_finished()
        final_text = self._decode_available(recognizer, stream) or last_text
        GLib.idle_add(
            self._commit_and_clear,
            session,
            final_text,
            False,
            True,
        )

    def _on_worker_error(self, session_id: int, msg: str) -> bool:
        if self._destroyed or session_id != self._session_id:
            return False
        self._listening = False
        self._set_prop_state(False)
        err = f"[Hata: {msg}]"
        self.update_preedit_text(_make_preedit(err), len(err), True)
        GLib.timeout_add(2000, self._clear_preedit, session_id)
        return False


class VoiceEngineFactory(IBus.Factory):
    """Explicit IBus.Factory subclass supporting dependency injection."""

    __gtype_name__ = "VoiceTrEngineFactory"

    def __init__(
        self,
        bus: Any,
        config: EngineConfig,
        recognizer_provider: Callable[[], Any] | None = None,
        audio_capture_factory: Callable[[EngineConfig], Any] | None = None,
    ) -> None:
        conn = (
            bus.get_connection()
            if bus is not None and hasattr(bus, "get_connection")
            else None
        )
        init_kwargs: dict[str, Any] = {"object_path": IBus.PATH_FACTORY}
        if conn is not None:
            init_kwargs["connection"] = conn
        super().__init__(**init_kwargs)
        self._bus = bus
        self._config = config
        self._recognizer_provider = recognizer_provider
        self._audio_capture_factory = audio_capture_factory
        self._counter = 0

    def do_create_engine(self, engine_name: str) -> IBus.Engine | None:
        if engine_name != ENGINE_NAME:
            return None
        self._counter += 1
        path = f"/org/freedesktop/IBus/Engine/{self._counter}"
        return VoiceEngine(
            self._bus,
            path,
            self._config,
            recognizer_provider=self._recognizer_provider,
            audio_capture_factory=self._audio_capture_factory,
        )


class VoiceApp:
    """Application runner managing IBus registration, warmup, and SIGUSR1."""

    def __init__(
        self,
        exec_by_ibus: bool = False,
        config: EngineConfig | None = None,
        recognizer_provider: Callable[[], Any] | None = None,
        audio_capture_factory: Callable[[EngineConfig], Any] | None = None,
    ) -> None:
        IBus.init()
        self._config = (
            config if config is not None else load_engine_config(ibus_module=IBus)
        )
        self._recognizer_lock = threading.Lock()
        self._recognizer: Any = None
        self._external_recognizer_provider = recognizer_provider

        self._mainloop = GLib.MainLoop()
        self._bus = IBus.Bus()
        self._bus.connect("disconnected", self._on_disconnected)

        VoiceEngine.set_defaults(
            config=self._config,
            recognizer_provider=self._get_recognizer,
            audio_capture_factory=audio_capture_factory,
        )

        self._factory = IBus.Factory.new(self._bus.get_connection())
        self._factory.add_engine(ENGINE_NAME, VoiceEngine.__gtype__)

        if exec_by_ibus:
            self._bus.request_name(BUS_NAME, 0)
        else:
            component = IBus.Component.new(
                BUS_NAME,
                "Türkçe Sesle Yazma (FastConformer RNN-T)",
                "0.1.0",
                "MIT",
                "local",
                "",
                "",
                "ibus-voice-tr",
            )
            engine_desc = IBus.EngineDesc.new(
                ENGINE_NAME,
                "Türkçe (Sesle Yazma)",
                "Gboard tarzı gerçek zamanlı FastConformer sesle yazma",
                self._config.language,
                "MIT",
                "local",
                "audio-input-microphone",
                self._config.language,
            )
            component.add_engine(engine_desc)
            self._bus.register_component(component)

        threading.Thread(target=self._warmup, daemon=True).start()
        GLib.unix_signal_add(GLib.PRIORITY_DEFAULT, signal.SIGUSR1, _on_sigusr1)

    def _get_recognizer(self) -> Any:
        if self._external_recognizer_provider is not None:
            return self._external_recognizer_provider()
        with self._recognizer_lock:
            if self._recognizer is None:
                self._recognizer = create_recognizer(self._config)
            return self._recognizer

    def _warmup(self) -> None:
        try:
            self._get_recognizer()
        except Exception:
            log.exception("Warmup failed")

    def _on_disconnected(self, _bus: IBus.Bus) -> None:
        self._mainloop.quit()

    def run(self) -> None:
        try:
            self._mainloop.run()
        finally:
            VoiceEngine.set_defaults()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Voice On Linux IBus Turkish streaming voice typing engine",
    )
    parser.add_argument(
        "--ibus",
        action="store_true",
        help="Launched by ibus-daemon",
    )
    parser.add_argument(
        "--model-dir",
        default=None,
        help="Path to the sherpa-onnx model directory",
    )
    parser.add_argument(
        "--toggle-key",
        default=None,
        help="IBus key name used to toggle dictation (default: F9)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Number of CPU inference threads (>= 1)",
    )
    args = parser.parse_args(argv)

    configure_logging()
    config = load_engine_config(
        model_dir=args.model_dir,
        toggle_key=args.toggle_key,
        num_threads=args.threads,
        ibus_module=IBus,
    )
    VoiceApp(exec_by_ibus=args.ibus, config=config).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
