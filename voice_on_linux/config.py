"""Configuration loader and validation for Voice On Linux."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
import logging
import math
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_MODEL_REPO = "ozankaraali/qitv-asr-tr-conformer"
DEFAULT_MODEL_NAME = "qitv-asr-tr-conformer"
DEFAULT_TOGGLE_KEY = "F9"
DEFAULT_NUM_THREADS = 2

ENV_MODEL_DIR = "IBUS_VOICE_MODEL_DIR"
ENV_TOGGLE_KEY = "IBUS_VOICE_KEY"
ENV_NUM_THREADS = "IBUS_VOICE_THREADS"

KEY_VOID_SYMBOL = 0xFFFFFF

VALID_DECODING_METHODS = frozenset({"greedy_search", "modified_beam_search"})

DEFAULT_SAMPLE_RATE = 16000
DEFAULT_NORMALIZE_SAMPLES = False
DEFAULT_DECODING_METHOD = "modified_beam_search"
DEFAULT_MAX_ACTIVE_PATHS = 4
DEFAULT_BLANK_PENALTY = 0.5
DEFAULT_SILENCE_BEFORE_S = 0.16
DEFAULT_SILENCE_AFTER_S = 3.0
DEFAULT_ENABLE_ENDPOINT_DETECTION = True
DEFAULT_RULE1_MIN_TRAILING_SILENCE = 2.4
DEFAULT_RULE2_MIN_TRAILING_SILENCE = 1.8
DEFAULT_RULE3_MIN_UTTERANCE_LENGTH = 25.0
DEFAULT_CHUNK_MS = 160
DEFAULT_TOKENS_FILE = "tokens.txt"
DEFAULT_ENCODER_FILE = "encoder.int8.onnx"
DEFAULT_DECODER_FILE = "decoder.int8.onnx"
DEFAULT_JOINER_FILE = "joiner.int8.onnx"
DEFAULT_LANGUAGE = "tr"

MAX_SAMPLE_RATE = 1_000_000
MAX_CHUNK_MS = 60_000
MAX_SILENCE_S = 3600.0


def _safe_chunk_samples(sample_rate: int, chunk_ms: int) -> int:
    sr = (
        sample_rate
        if isinstance(sample_rate, int)
        and not isinstance(sample_rate, bool)
        and 1 <= sample_rate <= MAX_SAMPLE_RATE
        else DEFAULT_SAMPLE_RATE
    )
    cm = (
        chunk_ms
        if isinstance(chunk_ms, int)
        and not isinstance(chunk_ms, bool)
        and 1 <= chunk_ms <= MAX_CHUNK_MS
        else DEFAULT_CHUNK_MS
    )
    return max(1, int(sr * cm / 1000))


def _seconds_to_samples(
    sample_rate: int,
    seconds: float,
    default_seconds: float,
) -> int:
    sr = (
        sample_rate
        if isinstance(sample_rate, int)
        and not isinstance(sample_rate, bool)
        and 1 <= sample_rate <= MAX_SAMPLE_RATE
        else DEFAULT_SAMPLE_RATE
    )
    if (
        isinstance(seconds, (int, float))
        and not isinstance(seconds, bool)
        and math.isfinite(seconds)
        and 0.0 <= seconds <= MAX_SILENCE_S
    ):
        return int(sr * float(seconds))
    logger.warning(
        "Out-of-range silence duration %r; using default %r s for sample calculation.",
        seconds,
        default_seconds,
    )
    return int(sr * default_seconds)


@dataclass(frozen=True)
class EngineConfig:
    """Validated runtime and model configuration for VoiceEngine."""

    model_dir: Path
    toggle_key: str = DEFAULT_TOGGLE_KEY
    toggle_keyval: int | None = None
    num_threads: int = DEFAULT_NUM_THREADS
    sample_rate: int = DEFAULT_SAMPLE_RATE
    normalize_samples: bool = DEFAULT_NORMALIZE_SAMPLES
    decoding_method: str = DEFAULT_DECODING_METHOD
    max_active_paths: int = DEFAULT_MAX_ACTIVE_PATHS
    blank_penalty: float = DEFAULT_BLANK_PENALTY
    silence_before_s: float = DEFAULT_SILENCE_BEFORE_S
    silence_after_s: float = DEFAULT_SILENCE_AFTER_S
    enable_endpoint_detection: bool = DEFAULT_ENABLE_ENDPOINT_DETECTION
    rule1_min_trailing_silence: float = DEFAULT_RULE1_MIN_TRAILING_SILENCE
    rule2_min_trailing_silence: float = DEFAULT_RULE2_MIN_TRAILING_SILENCE
    rule3_min_utterance_length: float = DEFAULT_RULE3_MIN_UTTERANCE_LENGTH
    chunk_ms: int = DEFAULT_CHUNK_MS
    tokens_file: str = DEFAULT_TOKENS_FILE
    encoder_file: str = DEFAULT_ENCODER_FILE
    decoder_file: str = DEFAULT_DECODER_FILE
    joiner_file: str = DEFAULT_JOINER_FILE
    language: str = DEFAULT_LANGUAGE

    @property
    def chunk_samples(self) -> int:
        """Number of audio samples per capture read chunk."""
        return _safe_chunk_samples(self.sample_rate, self.chunk_ms)

    @property
    def chunk_bytes(self) -> int:
        """Byte size per float32le mono capture chunk (4 bytes/sample)."""
        return self.chunk_samples * 4

    @property
    def silence_before_samples(self) -> int:
        """Number of leading silence samples prepended to a stream."""
        return _seconds_to_samples(
            self.sample_rate,
            self.silence_before_s,
            DEFAULT_SILENCE_BEFORE_S,
        )

    @property
    def silence_after_samples(self) -> int:
        """Number of trailing silence samples appended on clean stop."""
        return _seconds_to_samples(
            self.sample_rate,
            self.silence_after_s,
            DEFAULT_SILENCE_AFTER_S,
        )

    @property
    def tokens_path(self) -> Path:
        """Full path to the model tokens file."""
        return self.model_dir / self.tokens_file

    @property
    def encoder_path(self) -> Path:
        """Full path to the encoder ONNX file."""
        return self.model_dir / self.encoder_file

    @property
    def decoder_path(self) -> Path:
        """Full path to the decoder ONNX file."""
        return self.model_dir / self.decoder_file

    @property
    def joiner_path(self) -> Path:
        """Full path to the joiner ONNX file."""
        return self.model_dir / self.joiner_file


def default_model_dir(
    env: Mapping[str, str] | None = None,
    base_dir: str | Path | None = None,
) -> Path:
    """Resolve the portable default model directory.

    Prefers `$XDG_DATA_HOME/voice-on-linux/models/qitv-asr-tr-conformer` (or
    `$HOME/.local/share/voice-on-linux/models/qitv-asr-tr-conformer`), falling
    back to `<base_dir>/models/qitv-asr-tr-conformer` when that local
    directory exists and the XDG directory does not.
    """
    active_env = os.environ if env is None else env
    xdg_data_home = (active_env.get("XDG_DATA_HOME") or "").strip()
    if xdg_data_home:
        data_root = Path(xdg_data_home).expanduser()
    else:
        home_raw = (active_env.get("HOME") or "").strip()
        home_path = Path(home_raw).expanduser() if home_raw else Path.home()
        data_root = home_path / ".local" / "share"

    xdg_model_dir = data_root / "voice-on-linux" / "models" / DEFAULT_MODEL_NAME
    root_dir = (
        Path(base_dir).expanduser()
        if base_dir is not None
        else Path(__file__).resolve().parent.parent
    )
    local_model_dir = root_dir / "models" / DEFAULT_MODEL_NAME

    if xdg_model_dir.is_dir():
        return xdg_model_dir
    if local_model_dir.is_dir():
        return local_model_dir
    return xdg_model_dir


def load_model_config(model_dir: str | Path) -> dict[str, Any]:
    """Load `<model_dir>/config.json`, returning `{}` on missing or corrupt files."""
    config_path = Path(model_dir) / "config.json"
    if not config_path.is_file():
        logger.warning("Model config not found at %s; using defaults.", config_path)
        return {}

    try:
        raw_text = config_path.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except (OSError, UnicodeDecodeError, ValueError, RecursionError) as exc:
        logger.warning(
            "Failed to read model config %s (%s); using defaults.",
            config_path,
            exc,
        )
        return {}

    if not isinstance(data, dict):
        logger.warning(
            "Invalid model config %s: expected JSON object, got %s; using defaults.",
            config_path,
            type(data).__name__,
        )
        return {}

    return data


def _import_ibus_module() -> Any:
    """Lazily import `gi.repository.IBus` without requiring a running daemon."""
    import gi

    gi.require_version("IBus", "1.0")
    from gi.repository import IBus

    return IBus


def resolve_toggle_keyval(
    key_name: Any,
    ibus_module: Any | None = None,
) -> tuple[str, int]:
    """Resolve an IBus key name to `(normalized_name, keyval)`.

    Falls back to `("F9", IBus.keyval_from_name("F9"))` if `key_name` is
    non-string, blank, or resolves to `IBus.KEY_VoidSymbol` / `0`.
    """
    ibus = _import_ibus_module() if ibus_module is None else ibus_module
    void_symbol = int(getattr(ibus, "KEY_VoidSymbol", KEY_VOID_SYMBOL))

    if not isinstance(key_name, str) or "\x00" in key_name or not key_name.strip():
        logger.warning(
            "Invalid toggle key %r; falling back to %r.",
            key_name,
            DEFAULT_TOGGLE_KEY,
        )
        candidate = DEFAULT_TOGGLE_KEY
    else:
        candidate = key_name.strip()

    raw_keyval = ibus.keyval_from_name(candidate)
    keyval = void_symbol if raw_keyval is None else int(raw_keyval)

    if keyval in (void_symbol, 0):
        logger.warning(
            "Unknown IBus toggle key %r (keyval=%s); falling back to %r.",
            candidate,
            keyval,
            DEFAULT_TOGGLE_KEY,
        )
        fallback_raw = ibus.keyval_from_name(DEFAULT_TOGGLE_KEY)
        fallback_keyval = (
            void_symbol if fallback_raw is None else int(fallback_raw)
        )
        return (DEFAULT_TOGGLE_KEY, fallback_keyval)

    return (candidate, keyval)


def resolve_model_dir(
    model_dir: str | Path | None = None,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Resolve model directory from explicit path, env var, or portable default."""
    active_env = os.environ if env is None else env
    if model_dir is not None:
        if isinstance(model_dir, Path):
            raw = str(model_dir).strip()
            if raw and "\x00" not in raw:
                return model_dir.expanduser()
        elif (
            isinstance(model_dir, str)
            and "\x00" not in model_dir
            and model_dir.strip()
        ):
            return Path(model_dir.strip()).expanduser()

    env_dir = (active_env.get(ENV_MODEL_DIR) or "").strip()
    if env_dir and "\x00" not in env_dir:
        return Path(env_dir).expanduser()

    return default_model_dir(env=active_env)


_resolve_model_dir = resolve_model_dir


def _resolve_num_threads(
    num_threads: int | str | None,
    env: Mapping[str, str],
) -> int:
    if num_threads is not None:
        if isinstance(num_threads, bool):
            logger.warning(
                "Invalid num_threads %r (bool); falling back to %d.",
                num_threads,
                DEFAULT_NUM_THREADS,
            )
            return DEFAULT_NUM_THREADS
        parsed: int | None = None
        if isinstance(num_threads, int):
            parsed = num_threads
        elif isinstance(num_threads, str) and num_threads.strip():
            try:
                parsed = int(num_threads.strip())
            except ValueError:
                parsed = None
        if parsed is None or parsed < 1:
            logger.warning(
                "Invalid num_threads %r; falling back to %d.",
                num_threads,
                DEFAULT_NUM_THREADS,
            )
            return DEFAULT_NUM_THREADS
        return parsed

    raw_env = env.get(ENV_NUM_THREADS)
    if raw_env is None or not str(raw_env).strip():
        return DEFAULT_NUM_THREADS

    try:
        parsed_env = int(str(raw_env).strip())
    except ValueError:
        logger.warning(
            "Invalid %s=%r; falling back to %d.",
            ENV_NUM_THREADS,
            raw_env,
            DEFAULT_NUM_THREADS,
        )
        return DEFAULT_NUM_THREADS

    if parsed_env < 1:
        logger.warning(
            "Invalid %s=%r (< 1); falling back to %d.",
            ENV_NUM_THREADS,
            raw_env,
            DEFAULT_NUM_THREADS,
        )
        return DEFAULT_NUM_THREADS

    return parsed_env


def _resolve_toggle_key_candidate(
    toggle_key: str | None,
    env: Mapping[str, str],
) -> str:
    if toggle_key is not None:
        if (
            isinstance(toggle_key, str)
            and "\x00" not in toggle_key
            and toggle_key.strip()
        ):
            return toggle_key.strip()
        logger.warning(
            "Invalid toggle_key override %r; falling back to %r.",
            toggle_key,
            DEFAULT_TOGGLE_KEY,
        )
        return DEFAULT_TOGGLE_KEY

    env_key = env.get(ENV_TOGGLE_KEY)
    if env_key is None:
        return DEFAULT_TOGGLE_KEY
    if isinstance(env_key, str) and "\x00" not in env_key and env_key.strip():
        return env_key.strip()

    if env_key != "":
        logger.warning(
            "Invalid %s=%r; falling back to %r.",
            ENV_TOGGLE_KEY,
            env_key,
            DEFAULT_TOGGLE_KEY,
        )
    return DEFAULT_TOGGLE_KEY


def _get_positive_int(
    cfg: Mapping[str, Any],
    key: str,
    default: int,
    *,
    max_value: int | None = None,
) -> int:
    if key not in cfg:
        return default
    val = cfg[key]
    if (
        isinstance(val, int)
        and not isinstance(val, bool)
        and val >= 1
        and (max_value is None or val <= max_value)
    ):
        return val
    logger.warning(
        "Invalid %s=%r in model config; using default %d.",
        key,
        val,
        default,
    )
    return default


def _get_bool(cfg: Mapping[str, Any], key: str, default: bool) -> bool:
    if key not in cfg:
        return default
    val = cfg[key]
    if isinstance(val, bool):
        return val
    logger.warning(
        "Invalid %s=%r in model config; using default %r.",
        key,
        val,
        default,
    )
    return default


def _get_float(
    cfg: Mapping[str, Any],
    key: str,
    default: float,
    *,
    allow_zero: bool,
    max_value: float | None = None,
) -> float:
    if key not in cfg:
        return default
    val = cfg[key]
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        try:
            fval = float(val)
        except OverflowError:
            fval = math.nan
        if (
            math.isfinite(fval)
            and (fval >= 0.0 if allow_zero else fval > 0.0)
            and (max_value is None or fval <= max_value)
        ):
            return fval
    logger.warning(
        "Invalid %s=%r in model config; using default %r.",
        key,
        val,
        default,
    )
    return default


def _get_non_empty_str(cfg: Mapping[str, Any], key: str, default: str) -> str:
    if key not in cfg:
        return default
    val = cfg[key]
    if isinstance(val, str) and "\x00" not in val and val.strip():
        return val.strip()
    logger.warning(
        "Invalid %s=%r in model config; using default %r.",
        key,
        val,
        default,
    )
    return default


def _get_safe_rel_path(cfg: Mapping[str, Any], key: str, default: str) -> str:
    if key not in cfg:
        return default
    val = cfg[key]
    if isinstance(val, str) and "\x00" not in val:
        candidate = val.strip()
        if candidate and not candidate.endswith(("/", "\\")):
            path = Path(candidate)
            slash_parts = candidate.replace("\\", "/").split("/")
            if (
                not path.is_absolute()
                and not candidate.startswith(("/", "\\"))
                and path.parts
                and ".." not in path.parts
                and ".." not in slash_parts
            ):
                return candidate
    logger.warning(
        "Invalid or unsafe relative path %s=%r in model config; using default %r.",
        key,
        val,
        default,
    )
    return default


def _get_decoding_method(cfg: Mapping[str, Any], key: str, default: str) -> str:
    if key not in cfg:
        return default
    val = cfg[key]
    if isinstance(val, str) and val.strip() in VALID_DECODING_METHODS:
        return val.strip()
    logger.warning(
        "Invalid %s=%r in model config (allowed: %s); using default %r.",
        key,
        val,
        ", ".join(sorted(VALID_DECODING_METHODS)),
        default,
    )
    return default


def load_engine_config(
    model_dir: str | Path | None = None,
    toggle_key: str | None = None,
    num_threads: int | str | None = None,
    env: Mapping[str, str] | None = None,
    ibus_module: Any | None = None,
) -> EngineConfig:
    """Load, merge, and validate model `config.json` and runtime overrides."""
    active_env = os.environ if env is None else env

    resolved_model_dir = _resolve_model_dir(model_dir, active_env)
    resolved_threads = _resolve_num_threads(num_threads, active_env)
    candidate_key = _resolve_toggle_key_candidate(toggle_key, active_env)

    resolved_key: str
    resolved_keyval: int | None
    try:
        resolved_key, resolved_keyval = resolve_toggle_keyval(
            candidate_key,
            ibus_module=ibus_module,
        )
    except (ImportError, ValueError) as exc:
        logger.warning(
            "IBus unavailable while resolving toggle key %r (%s); deferring keyval.",
            candidate_key,
            exc,
        )
        resolved_key = candidate_key
        resolved_keyval = None

    model_cfg = load_model_config(resolved_model_dir)

    return EngineConfig(
        model_dir=resolved_model_dir,
        toggle_key=resolved_key,
        toggle_keyval=resolved_keyval,
        num_threads=resolved_threads,
        sample_rate=_get_positive_int(
            model_cfg,
            "sample_rate",
            DEFAULT_SAMPLE_RATE,
            max_value=MAX_SAMPLE_RATE,
        ),
        normalize_samples=_get_bool(
            model_cfg,
            "normalize_samples",
            DEFAULT_NORMALIZE_SAMPLES,
        ),
        decoding_method=_get_decoding_method(
            model_cfg,
            "decoding_method",
            DEFAULT_DECODING_METHOD,
        ),
        max_active_paths=_get_positive_int(
            model_cfg,
            "max_active_paths",
            DEFAULT_MAX_ACTIVE_PATHS,
        ),
        blank_penalty=_get_float(
            model_cfg,
            "blank_penalty",
            DEFAULT_BLANK_PENALTY,
            allow_zero=True,
        ),
        silence_before_s=_get_float(
            model_cfg,
            "silence_before_s",
            DEFAULT_SILENCE_BEFORE_S,
            allow_zero=True,
            max_value=MAX_SILENCE_S,
        ),
        silence_after_s=_get_float(
            model_cfg,
            "silence_after_s",
            DEFAULT_SILENCE_AFTER_S,
            allow_zero=True,
            max_value=MAX_SILENCE_S,
        ),
        enable_endpoint_detection=_get_bool(
            model_cfg,
            "enable_endpoint_detection",
            DEFAULT_ENABLE_ENDPOINT_DETECTION,
        ),
        rule1_min_trailing_silence=_get_float(
            model_cfg,
            "rule1_min_trailing_silence",
            DEFAULT_RULE1_MIN_TRAILING_SILENCE,
            allow_zero=False,
        ),
        rule2_min_trailing_silence=_get_float(
            model_cfg,
            "rule2_min_trailing_silence",
            DEFAULT_RULE2_MIN_TRAILING_SILENCE,
            allow_zero=False,
        ),
        rule3_min_utterance_length=_get_float(
            model_cfg,
            "rule3_min_utterance_length",
            DEFAULT_RULE3_MIN_UTTERANCE_LENGTH,
            allow_zero=False,
        ),
        chunk_ms=_get_positive_int(
            model_cfg,
            "chunk_ms",
            DEFAULT_CHUNK_MS,
            max_value=MAX_CHUNK_MS,
        ),
        tokens_file=_get_safe_rel_path(
            model_cfg,
            "tokens_file",
            DEFAULT_TOKENS_FILE,
        ),
        encoder_file=_get_safe_rel_path(
            model_cfg,
            "encoder_file",
            DEFAULT_ENCODER_FILE,
        ),
        decoder_file=_get_safe_rel_path(
            model_cfg,
            "decoder_file",
            DEFAULT_DECODER_FILE,
        ),
        joiner_file=_get_safe_rel_path(
            model_cfg,
            "joiner_file",
            DEFAULT_JOINER_FILE,
        ),
        language=_get_non_empty_str(model_cfg, "language", DEFAULT_LANGUAGE),
    )
