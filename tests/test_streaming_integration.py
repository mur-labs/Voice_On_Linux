"""Environment-gated streaming ASR and parec integration tests."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import threading
import time
import unittest

import numpy as np

from voice_on_linux.config import EngineConfig, load_engine_config
from voice_on_linux.downloader import verify_model_dir
from voice_on_linux.engine import ParecCapture, create_recognizer


class TestStreamingIntegration(unittest.TestCase):
    """Real-model streaming ASR (RTF < 1.0) and parec integration tests."""

    def test_streaming_asr_rtf_and_reset_returns_none(self) -> None:
        raw_model_dir = os.environ.get("IBUS_VOICE_MODEL_DIR", "").strip()
        if not raw_model_dir:
            self.skipTest(
                "IBUS_VOICE_MODEL_DIR is not set; skipping external-model streaming ASR test."
            )

        model_dir = Path(raw_model_dir)
        if not model_dir.is_dir():
            self.fail(f"IBUS_VOICE_MODEL_DIR does not exist: {model_dir}")

        try:
            import sherpa_onnx  # noqa: F401
        except ImportError as exc:
            self.skipTest(f"sherpa_onnx unavailable in current Python: {exc}")

        errs = verify_model_dir(model_dir, verify_sha256=False)
        self.assertEqual(errs, [], f"Model directory validation errors: {errs}")

        cfg = load_engine_config(model_dir=model_dir)
        self.assertEqual(cfg.sample_rate, 16000)
        self.assertFalse(cfg.normalize_samples)
        self.assertAlmostEqual(cfg.silence_after_s, 3.0)

        rec = create_recognizer(cfg)
        stream = rec.create_stream()

        stream.accept_waveform(
            cfg.sample_rate,
            np.zeros(cfg.silence_before_samples, dtype=np.float32),
        )
        chunk = np.zeros(cfg.chunk_samples, dtype=np.float32)

        t0 = time.perf_counter()
        num_chunks = 12  # 1.92 s @ 160 ms per chunk
        for _ in range(num_chunks):
            stream.accept_waveform(cfg.sample_rate, chunk)
            while rec.is_ready(stream):
                rec.decode_stream(stream)
        stream.accept_waveform(
            cfg.sample_rate,
            np.zeros(cfg.silence_after_samples, dtype=np.float32),
        )
        stream.input_finished()
        while rec.is_ready(stream):
            rec.decode_stream(stream)
        elapsed_s = time.perf_counter() - t0

        audio_s = num_chunks * (cfg.chunk_samples / cfg.sample_rate)
        rtf = elapsed_s / audio_s
        self.assertLess(rtf, 1.0, f"Streaming ASR RTF must be < 1.0, got {rtf:.3f}")

        # Verify sherpa-onnx reset() returns None and clears stream state
        reset_result = rec.reset(stream)
        self.assertIsNone(reset_result)
        self.assertFalse(rec.is_endpoint(stream))

    def test_parec_capture_produces_finite_float32_samples(self) -> None:
        if shutil.which("parec") is None:
            self.skipTest("parec executable not found on PATH; skipping audio capture test.")

        cfg = EngineConfig(model_dir=Path("."), toggle_key="F9")
        capture = ParecCapture(cfg)
        result_box: list[bytes] = []

        def _reader() -> None:
            result_box.append(capture.read(cfg.chunk_bytes))

        reader_thread = threading.Thread(target=_reader, daemon=True)
        reader_thread.start()
        reader_thread.join(timeout=2.0)

        exit_code = capture.stop()
        if reader_thread.is_alive():
            reader_thread.join(timeout=1.0)

        if not result_box or not result_box[0]:
            self.skipTest(
                f"parec emitted no audio in this environment (exit_code={exit_code})."
            )

        buf = result_box[0]
        self.assertEqual(len(buf), cfg.chunk_bytes)
        samples = np.frombuffer(buf, dtype=np.float32)
        self.assertEqual(len(samples), cfg.chunk_samples)
        self.assertTrue(np.all(np.isfinite(samples)))


if __name__ == "__main__":
    unittest.main()
