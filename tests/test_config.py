"""Offline unit tests for voice_on_linux.config."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import json
import logging
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import voice_on_linux
from voice_on_linux import config as cfg


class _FakeIBus:
    """Minimal offline IBus stub for keyval resolution tests."""

    KEY_VoidSymbol = 0xFFFFFF
    _KEYMAP = {
        "F9": 0xFFC6,
        "Pause": 0xFF13,
        "Return": 0xFF0D,
        "Escape": 0xFF1B,
        "ZeroKey": 0,
    }

    @classmethod
    def keyval_from_name(cls, name: str) -> int:
        if not isinstance(name, str):
            raise TypeError("Argument 0 must be str")
        return cls._KEYMAP.get(name, cls.KEY_VoidSymbol)


def _has_gi_ibus() -> bool:
    try:
        import gi

        gi.require_version("IBus", "1.0")
        from gi.repository import IBus  # noqa: F401

        return True
    except (ImportError, ValueError):
        return False


class TestDefaultModelDir(unittest.TestCase):
    def test_uses_xdg_data_home_when_set(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            xdg_root = Path(tmp) / "xdg_data"
            base_dir = Path(tmp) / "repo"
            resolved = cfg.default_model_dir(
                env={"XDG_DATA_HOME": str(xdg_root), "HOME": str(Path(tmp) / "home")},
                base_dir=base_dir,
            )
            self.assertEqual(
                resolved,
                xdg_root / "voice-on-linux" / "models" / cfg.DEFAULT_MODEL_NAME,
            )

    def test_empty_xdg_data_home_falls_back_to_home_local_share(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home_dir = Path(tmp) / "home"
            base_dir = Path(tmp) / "repo"
            resolved = cfg.default_model_dir(
                env={"XDG_DATA_HOME": "   ", "HOME": str(home_dir)},
                base_dir=base_dir,
            )
            self.assertEqual(
                resolved,
                home_dir
                / ".local"
                / "share"
                / "voice-on-linux"
                / "models"
                / cfg.DEFAULT_MODEL_NAME,
            )

    def test_falls_back_to_local_repo_models_dir_when_present(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home_dir = Path(tmp) / "home"
            base_dir = Path(tmp) / "repo"
            local_model = base_dir / "models" / cfg.DEFAULT_MODEL_NAME
            local_model.mkdir(parents=True)

            resolved = cfg.default_model_dir(
                env={"HOME": str(home_dir)},
                base_dir=base_dir,
            )
            self.assertEqual(resolved, local_model)

    def test_prefers_xdg_model_dir_when_both_exist(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            xdg_root = Path(tmp) / "xdg_data"
            xdg_model = xdg_root / "voice-on-linux" / "models" / cfg.DEFAULT_MODEL_NAME
            xdg_model.mkdir(parents=True)
            base_dir = Path(tmp) / "repo"
            local_model = base_dir / "models" / cfg.DEFAULT_MODEL_NAME
            local_model.mkdir(parents=True)

            resolved = cfg.default_model_dir(
                env={"XDG_DATA_HOME": str(xdg_root)},
                base_dir=base_dir,
            )
            self.assertEqual(resolved, xdg_model)


class TestLoadModelConfig(unittest.TestCase):
    def test_missing_config_returns_empty_dict_and_logs_warning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertLogs(cfg.__name__, level="WARNING") as cm:
                data = cfg.load_model_config(Path(tmp))
            self.assertEqual(data, {})
            self.assertTrue(any("not found" in msg for msg in cm.output))

    def test_malformed_json_returns_empty_dict_and_logs_warning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp)
            (model_dir / "config.json").write_text("{bad json", encoding="utf-8")
            with self.assertLogs(cfg.__name__, level="WARNING") as cm:
                data = cfg.load_model_config(model_dir)
            self.assertEqual(data, {})
            self.assertTrue(any("Failed to read" in msg for msg in cm.output))

    def test_non_dict_json_returns_empty_dict_and_logs_warning(self) -> None:
        for payload in ("[]", '"hello"', "123", "null"):
            with self.subTest(payload=payload):
                with tempfile.TemporaryDirectory() as tmp:
                    model_dir = Path(tmp)
                    (model_dir / "config.json").write_text(payload, encoding="utf-8")
                    with self.assertLogs(cfg.__name__, level="WARNING") as cm:
                        data = cfg.load_model_config(model_dir)
                    self.assertEqual(data, {})
                    self.assertTrue(
                        any("expected JSON object" in msg for msg in cm.output)
                    )

    def test_valid_qitv_config_preserves_extra_metadata_keys(self) -> None:
        payload = {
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
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp)
            (model_dir / "config.json").write_text(
                json.dumps(payload), encoding="utf-8"
            )
            loaded = cfg.load_model_config(model_dir)
            self.assertEqual(loaded, payload)

    def test_overlong_json_integer_returns_empty_dict_and_logs_warning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp)
            (model_dir / "config.json").write_text(
                '{"sample_rate": ' + ("9" * 5000) + "}",
                encoding="utf-8",
            )
            with self.assertLogs(cfg.__name__, level="WARNING") as cm:
                data = cfg.load_model_config(model_dir)
            self.assertEqual(data, {})
            self.assertTrue(any("Failed to read" in msg for msg in cm.output))


class TestEngineConfigAndDerivedProperties(unittest.TestCase):
    def test_engine_config_is_frozen(self) -> None:
        ec = cfg.EngineConfig(model_dir=Path("/tmp/model"))
        with self.assertRaises(FrozenInstanceError):
            ec.num_threads = 4  # type: ignore[misc]

    def test_default_derived_properties(self) -> None:
        model_dir = Path("/tmp/test-model")
        ec = cfg.EngineConfig(model_dir=model_dir)
        self.assertEqual(ec.chunk_samples, 2560)
        self.assertEqual(ec.chunk_bytes, 10240)
        self.assertEqual(ec.silence_before_samples, 2560)
        self.assertEqual(ec.silence_after_samples, 48000)
        self.assertEqual(ec.tokens_path, model_dir / "tokens.txt")
        self.assertEqual(ec.encoder_path, model_dir / "encoder.int8.onnx")
        self.assertEqual(ec.decoder_path, model_dir / "decoder.int8.onnx")
        self.assertEqual(ec.joiner_path, model_dir / "joiner.int8.onnx")

    def test_custom_derived_properties(self) -> None:
        ec = cfg.EngineConfig(
            model_dir=Path("/tmp/custom"),
            sample_rate=8000,
            chunk_ms=100,
            silence_before_s=0.25,
            silence_after_s=1.5,
        )
        self.assertEqual(ec.chunk_samples, 800)
        self.assertEqual(ec.chunk_bytes, 3200)
        self.assertEqual(ec.silence_before_samples, 2000)
        self.assertEqual(ec.silence_after_samples, 12000)

    def test_derived_sample_properties_guard_against_extreme_direct_values(self) -> None:
        ec1 = cfg.EngineConfig(
            model_dir=Path("/tmp/extreme1"),
            sample_rate=16000,
            silence_before_s=1e308,
            silence_after_s=1e308,
        )
        with self.assertLogs(cfg.__name__, level="WARNING"):
            before_samples = ec1.silence_before_samples
            after_samples = ec1.silence_after_samples
        self.assertEqual(before_samples, int(16000 * cfg.DEFAULT_SILENCE_BEFORE_S))
        self.assertEqual(after_samples, int(16000 * cfg.DEFAULT_SILENCE_AFTER_S))

        ec2 = cfg.EngineConfig(
            model_dir=Path("/tmp/extreme2"),
            sample_rate=10**308,
            chunk_ms=10**308,
        )
        self.assertEqual(ec2.chunk_samples, 2560)
        self.assertEqual(ec2.chunk_bytes, 10240)


class TestLoadEngineConfigValidationAndOverrides(unittest.TestCase):
    def test_loads_qitv_config_values(self) -> None:
        payload = {
            "model": "qitv-asr-tr-conformer",
            "kind": "sherpa-onnx online transducer",
            "sample_rate": 16000,
            "lookahead_ms": 1040,
            "normalize_samples": False,
            "decoding_method": "modified_beam_search",
            "max_active_paths": 4,
            "blank_penalty": 0.5,
            "silence_before_s": 0.16,
            "silence_after_s": 3.0,
        }
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp)
            (model_dir / "config.json").write_text(
                json.dumps(payload), encoding="utf-8"
            )
            ec = cfg.load_engine_config(
                model_dir=model_dir,
                env={},
                ibus_module=_FakeIBus,
            )
            self.assertEqual(ec.model_dir, model_dir)
            self.assertEqual(ec.sample_rate, 16000)
            self.assertIs(ec.normalize_samples, False)
            self.assertEqual(ec.decoding_method, "modified_beam_search")
            self.assertEqual(ec.max_active_paths, 4)
            self.assertEqual(ec.blank_penalty, 0.5)
            self.assertEqual(ec.silence_before_s, 0.16)
            self.assertEqual(ec.silence_after_s, 3.0)
            self.assertEqual(ec.toggle_key, "F9")
            self.assertEqual(ec.toggle_keyval, _FakeIBus.keyval_from_name("F9"))
            self.assertEqual(ec.num_threads, 2)

    def test_missing_config_uses_safe_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp)
            with self.assertLogs(cfg.__name__, level="WARNING"):
                ec = cfg.load_engine_config(
                    model_dir=model_dir,
                    env={},
                    ibus_module=_FakeIBus,
                )
            self.assertEqual(ec.sample_rate, 16000)
            self.assertIs(ec.normalize_samples, False)
            self.assertEqual(ec.decoding_method, "modified_beam_search")
            self.assertEqual(ec.max_active_paths, 4)
            self.assertEqual(ec.blank_penalty, 0.5)
            self.assertEqual(ec.silence_before_s, 0.16)
            self.assertEqual(ec.silence_after_s, 3.0)
            self.assertIs(ec.enable_endpoint_detection, True)
            self.assertEqual(ec.rule1_min_trailing_silence, 2.4)
            self.assertEqual(ec.rule2_min_trailing_silence, 1.8)
            self.assertEqual(ec.rule3_min_utterance_length, 25.0)
            self.assertEqual(ec.chunk_ms, 160)
            self.assertEqual(ec.language, "tr")

    def test_decoding_method_validation_prevents_invalid_methods(self) -> None:
        self.assertEqual(
            cfg.VALID_DECODING_METHODS,
            frozenset({"greedy_search", "modified_beam_search"}),
        )
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp)
            (model_dir / "config.json").write_text(
                json.dumps({"decoding_method": "greedy_search"}), encoding="utf-8"
            )
            ec = cfg.load_engine_config(
                model_dir=model_dir, env={}, ibus_module=_FakeIBus
            )
            self.assertEqual(ec.decoding_method, "greedy_search")

            for bad_method in ("invalid_method", "", "   ", 123, None):
                with self.subTest(bad_method=bad_method):
                    (model_dir / "config.json").write_text(
                        json.dumps({"decoding_method": bad_method}), encoding="utf-8"
                    )
                    with self.assertLogs(cfg.__name__, level="WARNING"):
                        ec_bad = cfg.load_engine_config(
                            model_dir=model_dir, env={}, ibus_module=_FakeIBus
                        )
                    self.assertEqual(ec_bad.decoding_method, "modified_beam_search")

    def test_invalid_fields_fall_back_individually_without_breaking_siblings(self) -> None:
        bad_payload = {
            "sample_rate": True,  # bool-is-int trap
            "max_active_paths": 0,  # non-positive int
            "chunk_ms": -50,
            "normalize_samples": "false",  # string instead of JSON bool
            "enable_endpoint_detection": 1,
            "blank_penalty": -0.1,
            "silence_before_s": True,
            "silence_after_s": "3.0",
            "rule1_min_trailing_silence": 0.0,  # <= 0 disallowed for endpoint rules
            "rule2_min_trailing_silence": -1.5,
            "rule3_min_utterance_length": 0,
            "decoding_method": "beam_search_typo",
            "tokens_file": "   ",
            "language": "tr",  # valid sibling
            "encoder_file": "custom_enc.onnx",  # valid sibling
        }
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp)
            (model_dir / "config.json").write_text(
                json.dumps(bad_payload), encoding="utf-8"
            )
            with self.assertLogs(cfg.__name__, level="WARNING"):
                ec = cfg.load_engine_config(
                    model_dir=model_dir, env={}, ibus_module=_FakeIBus
                )

            self.assertEqual(ec.sample_rate, 16000)
            self.assertEqual(ec.max_active_paths, 4)
            self.assertEqual(ec.chunk_ms, 160)
            self.assertIs(ec.normalize_samples, False)
            self.assertIs(ec.enable_endpoint_detection, True)
            self.assertEqual(ec.blank_penalty, 0.5)
            self.assertEqual(ec.silence_before_s, 0.16)
            self.assertEqual(ec.silence_after_s, 3.0)
            self.assertEqual(ec.rule1_min_trailing_silence, 2.4)
            self.assertEqual(ec.rule2_min_trailing_silence, 1.8)
            self.assertEqual(ec.rule3_min_utterance_length, 25.0)
            self.assertEqual(ec.decoding_method, "modified_beam_search")
            self.assertEqual(ec.tokens_file, "tokens.txt")
            self.assertEqual(ec.language, "tr")
            self.assertEqual(ec.encoder_file, "custom_enc.onnx")

    def test_non_finite_floats_fall_back_safely(self) -> None:
        for bad_val in (math.nan, math.inf, -math.inf):
            with self.subTest(bad_val=bad_val):
                with mock.patch.object(
                    cfg,
                    "load_model_config",
                    return_value={"blank_penalty": bad_val, "silence_after_s": bad_val},
                ):
                    with self.assertLogs(cfg.__name__, level="WARNING"):
                        ec = cfg.load_engine_config(
                            model_dir="/tmp/m", env={}, ibus_module=_FakeIBus
                        )
                    self.assertEqual(ec.blank_penalty, 0.5)
                    self.assertEqual(ec.silence_after_s, 3.0)

    def test_zero_values_accepted_for_allow_zero_float_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp)
            (model_dir / "config.json").write_text(
                json.dumps(
                    {
                        "blank_penalty": 0,
                        "silence_before_s": 0.0,
                        "silence_after_s": 0.0,
                    }
                ),
                encoding="utf-8",
            )
            ec = cfg.load_engine_config(
                model_dir=model_dir, env={}, ibus_module=_FakeIBus
            )
            self.assertEqual(ec.blank_penalty, 0.0)
            self.assertIsInstance(ec.blank_penalty, float)
            self.assertEqual(ec.silence_before_s, 0.0)
            self.assertEqual(ec.silence_after_s, 0.0)

    def test_model_dir_override_precedence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_dir = Path(tmp) / "from_env"
            cli_dir = Path(tmp) / "from_cli"
            env_dir.mkdir()
            cli_dir.mkdir()
            with self.assertLogs(cfg.__name__, level="WARNING"):
                ec_env = cfg.load_engine_config(
                    env={cfg.ENV_MODEL_DIR: str(env_dir)},
                    ibus_module=_FakeIBus,
                )
                ec_cli = cfg.load_engine_config(
                    model_dir=cli_dir,
                    env={cfg.ENV_MODEL_DIR: str(env_dir)},
                    ibus_module=_FakeIBus,
                )
            self.assertEqual(ec_env.model_dir, env_dir)
            self.assertEqual(ec_cli.model_dir, cli_dir)

    def test_num_threads_validation_and_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp)
            (model_dir / "config.json").write_text("{}", encoding="utf-8")

            ec_ok = cfg.load_engine_config(
                model_dir=model_dir,
                env={cfg.ENV_NUM_THREADS: "4"},
                ibus_module=_FakeIBus,
            )
            self.assertEqual(ec_ok.num_threads, 4)

            ec_blank = cfg.load_engine_config(
                model_dir=model_dir,
                env={cfg.ENV_NUM_THREADS: "   "},
                ibus_module=_FakeIBus,
            )
            self.assertEqual(ec_blank.num_threads, 2)

            for bad_env in ("abc", "2.5", "0", "-2"):
                with self.subTest(bad_env=bad_env):
                    with self.assertLogs(cfg.__name__, level="WARNING"):
                        ec_bad = cfg.load_engine_config(
                            model_dir=model_dir,
                            env={cfg.ENV_NUM_THREADS: bad_env},
                            ibus_module=_FakeIBus,
                        )
                    self.assertEqual(ec_bad.num_threads, 2)

            for bad_arg in (0, -1, True, "bad"):
                with self.subTest(bad_arg=bad_arg):
                    with self.assertLogs(cfg.__name__, level="WARNING"):
                        ec_bad_arg = cfg.load_engine_config(
                            model_dir=model_dir,
                            num_threads=bad_arg,  # type: ignore[arg-type]
                            env={},
                            ibus_module=_FakeIBus,
                        )
                    self.assertEqual(ec_bad_arg.num_threads, 2)

    def test_resolve_toggle_keyval_with_fake_ibus(self) -> None:
        self.assertEqual(
            cfg.resolve_toggle_keyval("Pause", ibus_module=_FakeIBus),
            ("Pause", 0xFF13),
        )
        for bad_key in ("f9", "NONEXISTENT", "", "  ", "ZeroKey", None, 123):
            with self.subTest(bad_key=bad_key):
                with self.assertLogs(cfg.__name__, level="WARNING"):
                    name, keyval = cfg.resolve_toggle_keyval(
                        bad_key, ibus_module=_FakeIBus
                    )
                self.assertEqual((name, keyval), ("F9", 0xFFC6))

    def test_env_toggle_key_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp)
            (model_dir / "config.json").write_text("{}", encoding="utf-8")
            ec = cfg.load_engine_config(
                model_dir=model_dir,
                env={cfg.ENV_TOGGLE_KEY: "Pause"},
                ibus_module=_FakeIBus,
            )
            self.assertEqual(ec.toggle_key, "Pause")
            self.assertEqual(ec.toggle_keyval, 0xFF13)

    @unittest.skipUnless(_has_gi_ibus(), "gi.repository.IBus unavailable")
    def test_resolve_toggle_keyval_with_real_gi_ibus(self) -> None:
        name_ok, kv_ok = cfg.resolve_toggle_keyval("F9")
        self.assertEqual((name_ok, kv_ok), ("F9", 0xFFC6))

        for bad in ("f9", "NONEXISTENT_KEY_XYZ", "", None):
            with self.subTest(bad=bad):
                with self.assertLogs(cfg.__name__, level="WARNING"):
                    name_fb, kv_fb = cfg.resolve_toggle_keyval(bad)
                self.assertEqual((name_fb, kv_fb), ("F9", 0xFFC6))

    def test_missing_gi_defers_keyval_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp)
            (model_dir / "config.json").write_text("{}", encoding="utf-8")
            with mock.patch.object(
                cfg,
                "_import_ibus_module",
                side_effect=ImportError("No module named 'gi'"),
            ):
                with self.assertLogs(cfg.__name__, level="WARNING"):
                    ec = cfg.load_engine_config(model_dir=model_dir, env={})
            self.assertEqual(ec.toggle_key, "F9")
            self.assertIsNone(ec.toggle_keyval)

    def test_huge_json_integers_in_float_fields_fall_back_safely(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp)
            huge_int = str(10**500)
            raw_json = (
                "{"
                f'"blank_penalty": {huge_int}, '
                f'"silence_before_s": {huge_int}, '
                f'"silence_after_s": {huge_int}, '
                f'"rule1_min_trailing_silence": {huge_int}, '
                '"language": "tr"'
                "}"
            )
            (model_dir / "config.json").write_text(raw_json, encoding="utf-8")
            with self.assertLogs(cfg.__name__, level="WARNING"):
                ec = cfg.load_engine_config(
                    model_dir=model_dir, env={}, ibus_module=_FakeIBus
                )
            self.assertEqual(ec.blank_penalty, 0.5)
            self.assertEqual(ec.silence_before_s, 0.16)
            self.assertEqual(ec.silence_after_s, 3.0)
            self.assertEqual(ec.rule1_min_trailing_silence, 2.4)
            self.assertEqual(ec.language, "tr")

    def test_extreme_floats_and_oversized_rates_fall_back_within_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp)
            (model_dir / "config.json").write_text(
                json.dumps(
                    {
                        "sample_rate": 10**20,
                        "chunk_ms": 10**9,
                        "silence_before_s": 1e308,
                        "silence_after_s": 1e308,
                    }
                ),
                encoding="utf-8",
            )
            with self.assertLogs(cfg.__name__, level="WARNING"):
                ec = cfg.load_engine_config(
                    model_dir=model_dir, env={}, ibus_module=_FakeIBus
                )
            self.assertEqual(ec.sample_rate, 16000)
            self.assertEqual(ec.chunk_ms, 160)
            self.assertEqual(ec.silence_before_s, 0.16)
            self.assertEqual(ec.silence_after_s, 3.0)
            self.assertEqual(ec.silence_before_samples, 2560)
            self.assertEqual(ec.silence_after_samples, 48000)
            self.assertEqual(ec.chunk_samples, 2560)

            # Legitimate upper values remain accepted
            (model_dir / "config.json").write_text(
                json.dumps(
                    {
                        "sample_rate": 48000,
                        "chunk_ms": 500,
                        "silence_before_s": 1.0,
                        "silence_after_s": 30.0,
                    }
                ),
                encoding="utf-8",
            )
            ec_legit = cfg.load_engine_config(
                model_dir=model_dir, env={}, ibus_module=_FakeIBus
            )
            self.assertEqual(ec_legit.sample_rate, 48000)
            self.assertEqual(ec_legit.chunk_ms, 500)
            self.assertEqual(ec_legit.silence_before_s, 1.0)
            self.assertEqual(ec_legit.silence_after_s, 30.0)

    def test_unsafe_model_file_paths_rejected_with_defaults_and_valid_relpaths_kept(
        self,
    ) -> None:
        unsafe_values = (
            "/etc/passwd",
            "../secret.onnx",
            "sub/../../secret.onnx",
            "..\\secret.onnx",
            ".",
            "./",
            "subdir/",
            "tokens.txt\x00.bak",
            "   ",
        )
        fields = (
            ("tokens_file", cfg.DEFAULT_TOKENS_FILE, "tokens_path"),
            ("encoder_file", cfg.DEFAULT_ENCODER_FILE, "encoder_path"),
            ("decoder_file", cfg.DEFAULT_DECODER_FILE, "decoder_path"),
            ("joiner_file", cfg.DEFAULT_JOINER_FILE, "joiner_path"),
        )
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp)
            for field_name, default_val, path_prop in fields:
                for bad_val in unsafe_values:
                    with self.subTest(field=field_name, bad_val=bad_val):
                        (model_dir / "config.json").write_text(
                            json.dumps({field_name: bad_val}), encoding="utf-8"
                        )
                        with self.assertLogs(cfg.__name__, level="WARNING"):
                            ec = cfg.load_engine_config(
                                model_dir=model_dir, env={}, ibus_module=_FakeIBus
                            )
                        self.assertEqual(getattr(ec, field_name), default_val)
                        self.assertEqual(getattr(ec, path_prop), model_dir / default_val)

            (model_dir / "config.json").write_text(
                json.dumps(
                    {
                        "tokens_file": "./sub/tokens.txt",
                        "encoder_file": "onnx/encoder.int8.onnx",
                    }
                ),
                encoding="utf-8",
            )
            ec_ok = cfg.load_engine_config(
                model_dir=model_dir, env={}, ibus_module=_FakeIBus
            )
            self.assertEqual(ec_ok.tokens_file, "./sub/tokens.txt")
            self.assertEqual(ec_ok.encoder_file, "onnx/encoder.int8.onnx")

    def test_embedded_nul_in_toggle_key_rejected(self) -> None:
        for bad_key in ("F9\x00", "\x00F9"):
            with self.subTest(bad_key=bad_key):
                with self.assertLogs(cfg.__name__, level="WARNING"):
                    name, keyval = cfg.resolve_toggle_keyval(
                        bad_key, ibus_module=_FakeIBus
                    )
                self.assertEqual((name, keyval), ("F9", 0xFFC6))

        if _has_gi_ibus():
            with self.assertLogs(cfg.__name__, level="WARNING"):
                real_name, real_kv = cfg.resolve_toggle_keyval("F9\x00")
            self.assertEqual((real_name, real_kv), ("F9", 0xFFC6))

        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp)
            (model_dir / "config.json").write_text("{}", encoding="utf-8")
            with mock.patch.object(
                cfg,
                "_import_ibus_module",
                side_effect=ImportError("No module named 'gi'"),
            ):
                with self.assertLogs(cfg.__name__, level="WARNING"):
                    ec = cfg.load_engine_config(
                        model_dir=model_dir,
                        toggle_key="F9\x00",
                        env={},
                    )
            self.assertEqual(ec.toggle_key, "F9")
            self.assertIsNone(ec.toggle_keyval)

    def test_invalid_and_nul_model_dir_falls_back_while_dot_path_preserved(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_dir = Path(tmp) / "env_model"
            env_dir.mkdir()
            xdg_root = Path(tmp) / "xdg"
            expected_xdg = (
                xdg_root / "voice-on-linux" / "models" / cfg.DEFAULT_MODEL_NAME
            )

            for bad_arg in ("", "   ", "\x00", "/tmp/\x00bad", Path("/tmp/\x00bad")):
                with self.subTest(bad_arg=bad_arg):
                    ec_env = cfg.load_engine_config(
                        model_dir=bad_arg,
                        env={cfg.ENV_MODEL_DIR: str(env_dir)},
                        ibus_module=_FakeIBus,
                    )
                    self.assertEqual(ec_env.model_dir, env_dir)

                    ec_xdg = cfg.load_engine_config(
                        model_dir=bad_arg,
                        env={"XDG_DATA_HOME": str(xdg_root)},
                        ibus_module=_FakeIBus,
                    )
                    self.assertEqual(ec_xdg.model_dir, expected_xdg)

            ec_bad_env = cfg.load_engine_config(
                model_dir=None,
                env={
                    cfg.ENV_MODEL_DIR: "/tmp/\x00bad",
                    "XDG_DATA_HOME": str(xdg_root),
                },
                ibus_module=_FakeIBus,
            )
            self.assertEqual(ec_bad_env.model_dir, expected_xdg)

            ec_dot = cfg.load_engine_config(
                model_dir=Path("."),
                env={cfg.ENV_MODEL_DIR: str(env_dir)},
                ibus_module=_FakeIBus,
            )
            self.assertEqual(ec_dot.model_dir, Path("."))


class TestPackageImportHygiene(unittest.TestCase):
    def test_imports_have_no_root_logging_handlers_or_heavy_deps(self) -> None:
        self.assertEqual(voice_on_linux.__version__, "0.1.0")
        self.assertEqual(voice_on_linux.__app_name__, "voice-on-linux")
        self.assertEqual(logging.getLogger().handlers, [])
        # Fresh interpreter: another test module in this process may already have
        # imported `sherpa_onnx` legitimately.
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, voice_on_linux; "
                "sys.exit(1 if 'sherpa_onnx' in sys.modules else 0)",
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)


if __name__ == "__main__":
    unittest.main()
