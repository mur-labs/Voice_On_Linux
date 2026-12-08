"""Tier 3 E2E Tests: Cross-Feature Combinations.

Exercises multi-module integration across Config + Downloader + Engine startup,
Installer + XML + GI IBus.Registry discovery + Uninstaller, and the full
key-event -> parec -> streaming decode -> preedit -> endpoint/flush/focus-out
pipeline.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from tests.e2e import (
    REPO_ROOT,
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


class TestTier3Combinations(unittest.TestCase):
    """Cross-feature integration scenarios (Tiers 3)."""

    def test_combo_config_downloader_and_engine_startup(self) -> None:
        ensure_repo_on_syspath()
        _, IBus = load_gi_ibus()
        from voice_on_linux import downloader
        from voice_on_linux.config import load_engine_config
        from voice_on_linux.downloader import ModelFileSpec
        from voice_on_linux.engine import create_recognizer

        custom_cfg = {
            "sample_rate": 16000,
            "normalize_samples": False,
            "decoding_method": "greedy_search",
            "max_active_paths": 6,
            "blank_penalty": 0.25,
            "silence_before_s": 0.25,
            "silence_after_s": 3.5,
        }
        base_specs, routes = build_small_manifest_payloads()
        cfg_bytes = json.dumps(custom_cfg).encode("utf-8")
        cfg_sha = hashlib.sha256(cfg_bytes).hexdigest()

        specs = tuple(
            ModelFileSpec(
                remote_path=s.remote_path,
                local_name=s.local_name,
                expected_size=len(cfg_bytes) if s.local_name == "config.json" else s.expected_size,
                sha256=cfg_sha if s.local_name == "config.json" else s.sha256,
                required=s.required,
            )
            for s in base_specs
        )
        routes[f"/ozankaraali/qitv-asr-tr-conformer/resolve/{downloader.DEFAULT_REVISION}/onnx/config.json"] = cfg_bytes

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            model_dir = tmp / "downloaded_model"
            with (
                mock.patch.object(downloader, "DEFAULT_MODEL_FILES", specs),
                LocalMockHFServer(routes) as srv,
                route_huggingface_to_local(srv),
            ):
                downloader.download_model(model_dir, verify_sha256=True)
                self.assertEqual(downloader.verify_model_dir(model_dir, verify_sha256=True), [])

            env = isolated_env(
                tmp,
                extra={
                    "IBUS_VOICE_MODEL_DIR": str(model_dir),
                    "IBUS_VOICE_KEY": "F8",
                    "IBUS_VOICE_THREADS": "3",
                },
            )
            cfg = load_engine_config(env=env, ibus_module=IBus)
            self.assertEqual(cfg.toggle_key, "F8")
            self.assertEqual(cfg.num_threads, 3)
            self.assertEqual(cfg.decoding_method, "greedy_search")
            self.assertEqual(cfg.max_active_paths, 6)
            self.assertAlmostEqual(cfg.blank_penalty, 0.25)
            self.assertAlmostEqual(cfg.silence_before_s, 0.25)
            self.assertAlmostEqual(cfg.silence_after_s, 3.5)

            recorded: dict[str, object] = {}

            class SpyRecognizer:
                @staticmethod
                def from_transducer(**kwargs: object) -> str:
                    recorded.update(kwargs)
                    return "REC_OK"

            rec = create_recognizer(cfg, sherpa_module=types.SimpleNamespace(OnlineRecognizer=SpyRecognizer))
            self.assertEqual(rec, "REC_OK")
            self.assertEqual(recorded["num_threads"], 3)
            self.assertEqual(recorded["decoding_method"], "greedy_search")
            self.assertEqual(recorded["max_active_paths"], 6)
            self.assertAlmostEqual(float(recorded["blank_penalty"]), 0.25)
            self.assertEqual(recorded["normalize_samples"], False)

    def test_combo_installer_xml_ibus_registry_wrapper_and_uninstaller(self) -> None:
        load_gi_ibus()
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            sentinel = tmp / "ibus_called.log"
            fake_bin = create_fake_ibus_daemon_bin(tmp / "fake_bin", sentinel)
            prefix = tmp / "opt" / "voice-on-linux"
            comp_dir = tmp / "xdg_data" / "ibus" / "component"
            model_dir = tmp / "models" / "qitv-asr-tr-conformer"

            env = isolated_env(tmp, extra={"PATH": f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}"})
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

            # Verify GI IBus.Registry discovers the isolated component when IBUS_COMPONENT_PATH is set
            reg_env = dict(env)
            reg_env["IBUS_COMPONENT_PATH"] = f"{comp_dir}:/usr/share/ibus/component"
            probe = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    (
                        "import json, gi; gi.require_version('IBus','1.0'); from gi.repository import IBus; "
                        "reg = IBus.Registry.new(); reg.load(); "
                        "comps = [c for c in reg.get_components() if c.get_name() == 'org.freedesktop.IBus.VoiceTr']; "
                        "print(json.dumps({'count': len(comps), 'exec': comps[0].get_exec() if comps else None, "
                        "'engines': [e.get_name() for e in comps[0].get_engines()] if comps else []}))"
                    ),
                ],
                cwd=str(tmp),
                env=reg_env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(probe.returncode, 0, probe.stderr)
            info = json.loads(probe.stdout)
            self.assertEqual(info["count"], 1, info)
            self.assertEqual(info["engines"], ["voice-tr"])
            self.assertIn(str(prefix / "run-engine.sh"), info["exec"])

            # Verify installed run-engine.sh executes --help from isolated prefix
            wrapper_help = subprocess.run(
                [str(prefix / "run-engine.sh"), "--help"],
                cwd=str(tmp),
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(wrapper_help.returncode, 0, wrapper_help.stdout + "\n" + wrapper_help.stderr)
            self.assertIn("--ibus", wrapper_help.stdout)

            # Uninstall and verify registry no longer discovers component
            uninst = subprocess.run(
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
            self.assertEqual(uninst.returncode, 0, uninst.stdout + "\n" + uninst.stderr)
            self.assertFalse((comp_dir / "voice-tr.xml").exists())
            self.assertFalse(sentinel.exists())

            probe_after = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    (
                        "import gi; gi.require_version('IBus','1.0'); from gi.repository import IBus; "
                        "reg = IBus.Registry.new(); reg.load(); "
                        "print(any(c.get_name() == 'org.freedesktop.IBus.VoiceTr' for c in reg.get_components()))"
                    ),
                ],
                cwd=str(tmp),
                env=reg_env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(probe_after.returncode, 0, probe_after.stderr)
            self.assertEqual(probe_after.stdout.strip(), "False")

    def test_combo_engine_key_capture_endpoint_flush_and_focus_out(self) -> None:
        ensure_repo_on_syspath()
        GLib, IBus = load_gi_ibus()
        from voice_on_linux.config import load_engine_config

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            argv_log = tmp / "parec_combo.jsonl"
            fake_bin = create_fake_parec_bin(tmp, argv_log, mode="stream", chunk_bytes=10240, num_chunks=3)
            cfg = load_engine_config(model_dir=tmp, env=isolated_env(tmp), ibus_module=IBus)

            session_recs = [
                FakeOnlineRecognizer(
                    step_outputs=[("ilk cümle", True), ("ikinci parça", False)],
                    flush_text="ikinci parça son",
                ),
                FakeOnlineRecognizer(
                    step_outputs=[("odak dışı metin", False)],
                    flush_text="unused",
                ),
            ]
            rec_iter = iter(session_recs)
            handle = make_engine_with_spies(cfg, recognizer_provider=lambda: next(rec_iter))
            eng = handle.engine
            orig_path = os.environ.get("PATH", "")
            try:
                os.environ["PATH"] = f"{fake_bin}{os.pathsep}{orig_path}"
                eng.do_focus_in()

                # Session 1: F9 starts listening -> endpoint commit -> partial -> Return flush commit
                self.assertTrue(eng.do_process_key_event(IBus.KEY_F9, 0, 0))
                self.assertTrue(
                    pump_glib(GLib, lambda: "ilk cümle " in handle.commits and any(p[0] == "ikinci parça" for p in handle.preedits), timeout=3.0)
                )
                self.assertTrue(eng.do_process_key_event(IBus.KEY_Return, 0, 0))
                self.assertTrue(
                    pump_glib(GLib, lambda: "ikinci parça son" in handle.commits, timeout=3.0)
                )

                # Session 2: F9 starts listening -> partial arrives -> focus_out commits pending text synchronously
                self.assertTrue(eng.do_process_key_event(IBus.KEY_F9, 0, 0))
                self.assertTrue(
                    pump_glib(GLib, lambda: any(p[0] == "odak dışı metin" for p in handle.preedits), timeout=3.0)
                )
                eng.do_focus_out()
                self.assertIn("odak dışı metin", handle.commits)
                self.assertEqual(handle.commits.count("odak dışı metin"), 1)
            finally:
                os.environ["PATH"] = orig_path
                eng.do_destroy()
                handle.close()


if __name__ == "__main__":
    unittest.main()
