"""Tier 4 E2E Tests: Real-World Application Scenarios & Release Readiness.

Validates full isolated user lifecycle (venv creation, model download, IBus
registration, keep-model & full uninstall), external-model streaming ASR
RTF < 1.0 (gated on IBUS_VOICE_MODEL_DIR), live Hugging Face URL reachability,
and Turkish documentation / CC BY 4.0 / repository hygiene compliance.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from tests.e2e import (
    EXPECTED_MODEL_SPECS,
    REPO_ROOT,
    LocalMockHFServer,
    build_small_manifest_payloads,
    create_fake_ibus_daemon_bin,
    ensure_repo_on_syspath,
    isolated_env,
    load_gi_ibus,
    route_huggingface_to_local,
)


class TestTier4Scenarios(unittest.TestCase):
    """Real-world E2E scenarios and release acceptance checks."""

    def test_e2e_user_lifecycle_install_venv_download_keep_model_uninstall(self) -> None:
        _, IBus = load_gi_ibus()
        ensure_repo_on_syspath()
        from voice_on_linux import downloader

        specs, routes = build_small_manifest_payloads()

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            sentinel = tmp / "ibus_called.log"
            fake_bin = create_fake_ibus_daemon_bin(tmp / "fake_bin", sentinel)
            env = isolated_env(tmp, extra={"PATH": f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}"})

            prefix = tmp / "user_install"
            comp_dir = tmp / "xdg_data" / "ibus" / "component"
            model_dir = tmp / "user_models" / "qitv-asr-tr-conformer"

            # 1. Install with real --system-site-packages .venv (skipping PyPI pip & HF network)
            inst = subprocess.run(
                [
                    "bash",
                    str(REPO_ROOT / "install.sh"),
                    "--prefix",
                    str(prefix),
                    "--component-dir",
                    str(comp_dir),
                    "--model-dir",
                    str(model_dir),
                    "--skip-pip",
                    "--skip-model",
                ],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(inst.returncode, 0, inst.stdout + "\n" + inst.stderr)
            self.assertFalse(sentinel.exists(), "install.sh must not disturb ibus-daemon by default")

            # Verify created .venv inherits system PyGObject (IBus) and numpy
            venv_python = prefix / ".venv" / "bin" / "python"
            self.assertTrue(venv_python.is_file(), "Expected .venv/bin/python to be created")
            venv_check = subprocess.run(
                [
                    str(venv_python),
                    "-c",
                    "import gi; gi.require_version('IBus','1.0'); from gi.repository import IBus; import numpy; print('OK')",
                ],
                cwd=str(tmp),
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(venv_check.returncode, 0, venv_check.stderr)
            self.assertEqual(venv_check.stdout.strip(), "OK")

            # 2. Download & verify model into model_dir using local mock HF server
            with (
                mock.patch.object(downloader, "DEFAULT_MODEL_FILES", specs),
                LocalMockHFServer(routes) as srv,
                route_huggingface_to_local(srv),
            ):
                downloader.download_model(model_dir, verify_sha256=True)
                self.assertEqual(downloader.verify_model_dir(model_dir, verify_sha256=True), [])

            # 3. Validate IBus component XML via libibus
            xml_path = comp_dir / "voice-tr.xml"
            self.assertTrue(xml_path.is_file())
            comp = IBus.Component.new_from_file(str(xml_path))
            self.assertEqual(comp.get_name(), "org.freedesktop.IBus.VoiceTr")
            self.assertIn(str(prefix / "run-engine.sh"), comp.get_exec())

            # 4. Uninstall with --keep-model -> removes prefix/.venv/XML, preserves model_dir
            uninst_keep = subprocess.run(
                [
                    "bash",
                    str(REPO_ROOT / "uninstall.sh"),
                    "--prefix",
                    str(prefix),
                    "--component-dir",
                    str(comp_dir),
                    "--model-dir",
                    str(model_dir),
                    "--keep-model",
                ],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(uninst_keep.returncode, 0, uninst_keep.stdout + "\n" + uninst_keep.stderr)
            self.assertFalse(xml_path.exists())
            self.assertFalse(prefix.exists())
            self.assertTrue((model_dir / "encoder.int8.onnx").is_file(), "--keep-model must preserve model files")

            # 5. Full uninstall removes model_dir cleanly
            uninst_full = subprocess.run(
                [
                    "bash",
                    str(REPO_ROOT / "uninstall.sh"),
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
            self.assertEqual(uninst_full.returncode, 0, uninst_full.stdout + "\n" + uninst_full.stderr)
            self.assertFalse(model_dir.exists())

    def test_e2e_external_model_streaming_asr_rtf_and_parec(self) -> None:
        raw_model_dir = os.environ.get("IBUS_VOICE_MODEL_DIR", "").strip()
        if not raw_model_dir:
            self.skipTest("IBUS_VOICE_MODEL_DIR is not set; skipping external-model streaming ASR RTF test")

        model_dir = Path(raw_model_dir)
        if not model_dir.is_dir():
            self.fail(f"IBUS_VOICE_MODEL_DIR does not exist: {model_dir}")

        ensure_repo_on_syspath()
        from voice_on_linux.config import load_engine_config
        from voice_on_linux.downloader import verify_model_dir

        errs = verify_model_dir(model_dir, verify_sha256=False)
        self.assertEqual(errs, [], f"External model dir failed verify_model_dir: {errs}")

        cfg = load_engine_config(model_dir=model_dir)
        self.assertEqual(cfg.sample_rate, 16000)
        self.assertFalse(cfg.normalize_samples)
        self.assertAlmostEqual(cfg.silence_after_s, 3.0)

        # Pick python interpreter with sherpa_onnx available (current or repo .venv)
        py_exec: str | None = None
        try:
            import sherpa_onnx  # noqa: F401

            py_exec = sys.executable
        except ImportError:
            cand = REPO_ROOT / ".venv" / "bin" / "python"
            if cand.is_file():
                probe = subprocess.run(
                    [str(cand), "-c", "import sherpa_onnx"],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                if probe.returncode == 0:
                    py_exec = str(cand)

        if py_exec is None:
            self.skipTest("sherpa_onnx not available in current Python or .venv")

        script = """
import json, time
import numpy as np
from pathlib import Path
from voice_on_linux.config import load_engine_config
from voice_on_linux.engine import create_recognizer

cfg = load_engine_config(model_dir=Path({model_dir!r}))
t0 = time.perf_counter()
rec = create_recognizer(cfg)
load_s = time.perf_counter() - t0

stream = rec.create_stream()
stream.accept_waveform(cfg.sample_rate, np.zeros(cfg.silence_before_samples, dtype=np.float32))
chunk = np.zeros(cfg.chunk_samples, dtype=np.float32)

t1 = time.perf_counter()
for _ in range(12):  # 1.92s audio @ 160ms/chunk
    stream.accept_waveform(cfg.sample_rate, chunk)
    while rec.is_ready(stream):
        rec.decode_stream(stream)
stream.accept_waveform(cfg.sample_rate, np.zeros(cfg.silence_after_samples, dtype=np.float32))
stream.input_finished()
while rec.is_ready(stream):
    rec.decode_stream(stream)
decode_s = time.perf_counter() - t1
rtf = decode_s / 1.92
res = rec.get_result(stream).strip()
print(json.dumps({{"load_s": load_s, "decode_s": decode_s, "rtf": rtf, "result": res}}))
""".format(model_dir=str(model_dir))

        proc = subprocess.run(
            [py_exec, "-c", script],
            cwd=str(REPO_ROOT),
            env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + "\n" + proc.stderr)
        metrics = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertLess(metrics["rtf"], 1.0, f"Streaming ASR too slow: RTF={metrics['rtf']:.3f}")

        # Real parec audio capture smoke check (skips gracefully if headless audio daemon unavailable)
        if shutil.which("parec"):
            import numpy as np

            parec_proc = subprocess.Popen(
                ["parec", "--format=float32le", f"--rate={cfg.sample_rate}", "--channels=1", "--latency-msec=80"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            try:
                assert parec_proc.stdout is not None
                buf = parec_proc.stdout.read(cfg.chunk_bytes)
                if not buf:
                    stderr_txt = parec_proc.stderr.read().decode("utf-8", errors="replace") if parec_proc.stderr else ""
                    self.skipTest(f"parec emitted no audio in this environment: {stderr_txt.strip()}")
                self.assertEqual(len(buf), cfg.chunk_bytes)
                samples = np.frombuffer(buf, dtype=np.float32)
                self.assertTrue(np.all(np.isfinite(samples)))
            finally:
                parec_proc.terminate()
                try:
                    parec_proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    parec_proc.kill()

    def test_e2e_huggingface_urls_reachable(self) -> None:
        gate = os.environ.get("VOICE_RUN_NETWORK_TESTS", "").strip().lower()
        if gate in ("0", "false", "no"):
            self.skipTest("VOICE_RUN_NETWORK_TESTS disabled")

        ensure_repo_on_syspath()
        from voice_on_linux.downloader import DownloadError, check_remote_urls

        strict = gate in ("1", "true", "yes")
        try:
            results = check_remote_urls(timeout=20.0)
        except DownloadError as exc:
            if not strict and exc.status_code is None:
                self.skipTest(f"Network unreachable for default HF HEAD check: {exc}")
            raise

        by_url = {url: (status, length) for url, status, length in results}
        for local_name, (remote_path, expected_size, _sha) in EXPECTED_MODEL_SPECS.items():
            matched = [(u, st, ln) for u, (st, ln) in by_url.items() if u.endswith(f"/{remote_path}")]
            self.assertTrue(matched, f"Missing {remote_path} in check_remote_urls() output: {results}")
            _url, status, content_length = matched[0]
            self.assertEqual(status, 200, f"Expected HTTP 200 for {local_name}, got {status}")
            if content_length is not None:
                self.assertEqual(content_length, expected_size, f"Size mismatch for {local_name}")

    def test_e2e_release_readiness_docs_license_and_hygiene(self) -> None:
        # 1. MIT LICENSE
        lic_text = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
        self.assertIn("MIT License", lic_text)
        self.assertIn("Permission is hereby granted, free of charge", lic_text)

        # 2. Turkish README.md completeness & CC BY 4.0 attribution
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        readme_lower = readme.lower()
        for required_term in (
            "kurulum",
            "kaldırma",
            "kısayol",
            "yapılandırma",
            "sorun giderme",
            "yol haritası",
            "ibus",
            "python3-gi",
            "gir1.2-ibus-1.0",
            "parec",
            "f9",
            "enter",
            "esc",
            "sigusr1",
            "ibus_voice_model_dir",
            "ibus_voice_key",
            "ibus_voice_threads",
            "ibus_component_path",
            "cc by 4.0",
            "ozankaraali/qitv-asr-tr-conformer",
            "nvidia",
            "fastconformer",
        ):
            self.assertIn(required_term, readme_lower, f"README.md missing required Turkish/attribution term: {required_term}")

        # 3. Repo hygiene: zero personal home paths, zero .onnx or >1MB deliverables
        user_home = str(Path.home())
        user_name = Path.home().name
        leak_tokens = [user_home]
        if len(user_name) >= 3 and user_name not in ("root", "user", "runner"):
            leak_tokens.append(f"/home/{user_name}")

        scan_paths: list[Path] = []
        for rel in (
            "README.md",
            "LICENSE",
            ".gitignore",
            "pyproject.toml",
            "requirements.txt",
            "install.sh",
            "uninstall.sh",
            "run-engine.sh",
            "start-ibus.sh",
            "TEST_INFRA.md",
        ):
            p = REPO_ROOT / rel
            if p.is_file():
                scan_paths.append(p)
        for folder in ("voice_on_linux", "tests", "ibus"):
            d = REPO_ROOT / folder
            if d.is_dir():
                for item in d.rglob("*"):
                    if item.is_file() and "__pycache__" not in item.parts:
                        scan_paths.append(item)

        for fpath in scan_paths:
            self.assertNotEqual(fpath.suffix, ".onnx", f"Model binary must not exist in source tree: {fpath}")
            self.assertLessEqual(fpath.stat().st_size, 1_000_000, f"Repo file exceeds 1MB: {fpath}")
            if fpath.suffix in {".py", ".sh", ".md", ".txt", ".toml", ".in", ".xml", ""}:
                content = fpath.read_text(encoding="utf-8", errors="replace")
                for tok in leak_tokens:
                    self.assertNotIn(tok, content, f"Personal path leak {tok!r} found in {fpath}")

        # 4. If git is initialized, verify git ls-files cleanliness
        if (REPO_ROOT / ".git").exists():
            ls = subprocess.run(
                ["git", "ls-files"],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(ls.returncode, 0, ls.stderr)
            tracked = [line for line in ls.stdout.splitlines() if line.strip()]
            for rel in tracked:
                self.assertFalse(rel.startswith(".agents/"), f"Tracked .agents file: {rel}")
                self.assertFalse(rel.startswith(".venv/"), f"Tracked .venv file: {rel}")
                self.assertNotIn("__pycache__", rel, f"Tracked __pycache__: {rel}")
                self.assertFalse(rel.endswith(".onnx"), f"Tracked .onnx: {rel}")
                self.assertNotIn(rel, {"PROJECT.md", "TEST_INFRA.md", "TEST_READY.md", "DEAD_ENDS.md"})
                full = REPO_ROOT / rel
                if full.is_file():
                    self.assertLessEqual(full.stat().st_size, 1_000_000, f"Tracked file >1MB: {rel}")


if __name__ == "__main__":
    unittest.main()
