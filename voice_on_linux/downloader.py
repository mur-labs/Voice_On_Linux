"""On-demand Hugging Face model downloader and integrity verifier."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
import contextlib
from dataclasses import dataclass
import hashlib
import http.client
import json
import logging
import os
from pathlib import Path
import re
import sys
from typing import Any
import urllib.error
import urllib.request

from voice_on_linux.config import (
    DEFAULT_MODEL_REPO,
    ENV_MODEL_DIR,
    default_model_dir,
    resolve_model_dir,
)

logger = logging.getLogger(__name__)

DEFAULT_REVISION = "00f99bf6fb020575ec42a0842f18019e0c6c171b"
DEFAULT_CHUNK_SIZE = 65536
DEFAULT_TIMEOUT_S = 30.0
HF_RESOLVE_URL_TEMPLATE = (
    "https://huggingface.co/{repo_id}/resolve/{revision}/{remote_path}"
)

_CONTENT_RANGE_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$", re.IGNORECASE)


class DownloadError(RuntimeError):
    """Raised when downloading or validating a model file fails."""

    def __init__(
        self,
        message: str,
        *,
        url: str | None = None,
        local_name: str | None = None,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.url = url
        self.local_name = local_name
        self.status_code = status_code


@dataclass(frozen=True)
class ModelFileSpec:
    """Manifest specification for a single model artifact."""

    remote_path: str
    local_name: str
    expected_size: int | None = None
    sha256: str | None = None
    required: bool = True


DEFAULT_MODEL_FILES: tuple[ModelFileSpec, ...] = (
    ModelFileSpec(
        remote_path="onnx/config.json",
        local_name="config.json",
        expected_size=346,
        sha256="ad3c6efbb0a0620ddd8106989271c510b9633b360d9e381a4db5ca255b7a8797",
        required=True,
    ),
    ModelFileSpec(
        remote_path="onnx/tokens.txt",
        local_name="tokens.txt",
        expected_size=11392,
        sha256="8b8aec0cd917e25a7c3111f62130435a00b43e9780e250339d2c5fff5fca1868",
        required=True,
    ),
    ModelFileSpec(
        remote_path="onnx/encoder.int8.onnx",
        local_name="encoder.int8.onnx",
        expected_size=136958296,
        sha256="319369ab0948639a666dacb747c8b153582b2a1fc4db125ac8ecca4afb490b02",
        required=True,
    ),
    ModelFileSpec(
        remote_path="onnx/decoder.int8.onnx",
        local_name="decoder.int8.onnx",
        expected_size=3955863,
        sha256="bdbc0a2d1c281cf03d7e3972b82bb81b297acb0bd28b0f91cc440c63bb50c00c",
        required=True,
    ),
    ModelFileSpec(
        remote_path="onnx/joiner.int8.onnx",
        local_name="joiner.int8.onnx",
        expected_size=1421410,
        sha256="cf9ece336eb7a3d236571645eac155abdc0582bfd25395f26698b9654b72104b",
        required=True,
    ),
    ModelFileSpec(
        remote_path="LICENSE",
        local_name="LICENSE",
        expected_size=18657,
        sha256="9ba9550ad48438d0836ddab3da480b3b69ffa0aac7b7878b5a0039e7ab429411",
        required=False,
    ),
    ModelFileSpec(
        remote_path="NOTICE",
        local_name="NOTICE",
        expected_size=536,
        sha256="0d7a4a3d77fe3727c7450d31dc90f76ca41199231bd5f75bba458cda52323eef",
        required=False,
    ),
)

Fetcher = Callable[..., Any]


class _PreserveHeadRedirectHandler(urllib.request.HTTPRedirectHandler):
    """HTTP redirect handler that keeps `HEAD` method across 301/302/307/308."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Mapping[str, str],
        newurl: str,
    ) -> urllib.request.Request | None:
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None and req.get_method() == "HEAD" and code != 303:
            return urllib.request.Request(
                new_req.full_url,
                headers=dict(new_req.headers),
                origin_req_host=new_req.origin_req_host,
                unverifiable=True,
                method="HEAD",
            )
        return new_req


_DEFAULT_OPENER = urllib.request.build_opener(_PreserveHeadRedirectHandler)


def default_fetcher(
    req: urllib.request.Request,
    timeout: float = DEFAULT_TIMEOUT_S,
) -> Any:
    """Execute an HTTP request using an opener that preserves HEAD on redirects."""
    return _DEFAULT_OPENER.open(req, timeout=timeout)


def _as_context_manager(resp: Any) -> Any:
    if hasattr(resp, "__enter__") and hasattr(resp, "__exit__"):
        return resp
    return contextlib.closing(resp)


def _get_header(headers: Any, name: str) -> str | None:
    if headers is None:
        return None
    if hasattr(headers, "get"):
        direct = headers.get(name)
        if direct is not None:
            return str(direct)
    target = name.lower()
    if hasattr(headers, "items"):
        for key, value in headers.items():
            if str(key).lower() == target:
                return str(value)
    return None


def _parse_int_header(headers: Any, *names: str) -> int | None:
    for name in names:
        raw = _get_header(headers, name)
        if raw is None:
            continue
        text = raw.strip()
        if not text:
            continue
        try:
            value = int(text)
        except ValueError:
            continue
        if value >= 0:
            return value
    return None


def _parse_content_range(value: str | None) -> tuple[int, int, int | None] | None:
    if not value:
        return None
    match = _CONTENT_RANGE_RE.match(value.strip())
    if not match:
        return None
    start = int(match.group(1))
    end = int(match.group(2))
    total_raw = match.group(3)
    total = None if total_raw == "*" else int(total_raw)
    if end < start:
        return None
    return (start, end, total)


def build_resolve_url(
    repo_id: str,
    revision: str,
    remote_path: str,
) -> str:
    """Build a Hugging Face `resolve` URL for a model repository artifact."""
    return HF_RESOLVE_URL_TEMPLATE.format(
        repo_id=repo_id.strip("/"),
        revision=revision.strip("/"),
        remote_path=remote_path.lstrip("/"),
    )


def sha256_file(path: Path, chunk_size: int = DEFAULT_CHUNK_SIZE) -> str:
    """Compute lowercase hexadecimal SHA256 digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def resolve_output_dir(
    output_dir: Path | str | None = None,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Resolve destination directory from explicit path, env, or portable default."""
    return resolve_model_dir(output_dir, env=env)


def files_for_source(
    repo_id: str,
    revision: str,
    files: Sequence[ModelFileSpec] | None = None,
) -> tuple[ModelFileSpec, ...]:
    """Return file manifest for the given repo/revision.

    Pinned size/SHA256 digests apply only to the default repo and pinned
    revision; custom `--repo-id` or `--revision` downloads verify completeness
    from HTTP `Content-Length` / `Content-Range` headers instead.
    """
    if files is not None:
        return tuple(files)
    if repo_id == DEFAULT_MODEL_REPO and revision == DEFAULT_REVISION:
        return DEFAULT_MODEL_FILES
    return tuple(
        ModelFileSpec(
            remote_path=spec.remote_path,
            local_name=spec.local_name,
            expected_size=None,
            sha256=None,
            required=spec.required,
        )
        for spec in DEFAULT_MODEL_FILES
    )


def _validate_single_file(
    path: Path,
    spec: ModelFileSpec,
    *,
    verify_sha256: bool = True,
) -> list[str]:
    errors: list[str] = []
    if not path.exists():
        return [f"Missing model file: {spec.local_name} ({path})"]
    if not path.is_file():
        return [f"Model path is not a regular file: {spec.local_name} ({path})"]

    try:
        size = path.stat().st_size
    except OSError as exc:
        return [f"Cannot stat model file {spec.local_name} ({path}): {exc}"]

    if size <= 0:
        errors.append(f"Empty model file (0 bytes): {spec.local_name} ({path})")
        return errors

    if spec.expected_size is not None and size != spec.expected_size:
        errors.append(
            f"Size mismatch for {spec.local_name}: expected {spec.expected_size} B, got {size} B"
        )
        return errors

    if verify_sha256 and spec.sha256:
        try:
            actual_hash = sha256_file(path)
        except OSError as exc:
            errors.append(f"Cannot hash model file {spec.local_name}: {exc}")
            return errors
        if actual_hash.lower() != spec.sha256.lower():
            errors.append(
                f"SHA256 mismatch for {spec.local_name}: expected {spec.sha256.lower()}, got {actual_hash.lower()}"
            )
            return errors

    if spec.local_name == "config.json":
        try:
            parsed = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            errors.append(f"Invalid JSON in {spec.local_name}: {exc}")
            return errors
        if not isinstance(parsed, dict):
            errors.append(
                f"Invalid {spec.local_name}: expected JSON object, got {type(parsed).__name__}"
            )

    return errors


def verify_model_dir(
    model_dir: Path | str,
    verify_sha256: bool = True,
    files: Sequence[ModelFileSpec] | None = None,
    require_optional: bool = False,
) -> list[str]:
    """Verify completeness and integrity of a downloaded model directory.

    Returns a list of human-readable error strings; an empty list means valid.
    Optional files (`spec.required == False`) are skipped when absent unless
    `require_optional=True`, but are validated if present on disk.
    """
    root = Path(model_dir).expanduser()
    if not root.exists():
        return [f"Model directory does not exist: {root}"]
    if not root.is_dir():
        return [f"Model path is not a directory: {root}"]

    active_files = DEFAULT_MODEL_FILES if files is None else files
    errors: list[str] = []
    for spec in active_files:
        try:
            _validate_local_name(spec.local_name)
        except DownloadError as exc:
            errors.append(str(exc))
            continue
        file_path = root / spec.local_name
        if not file_path.exists():
            if spec.required or require_optional:
                errors.append(
                    f"Missing required model file: {spec.local_name} ({file_path})"
                )
            continue
        errors.extend(
            _validate_single_file(file_path, spec, verify_sha256=verify_sha256)
        )
    return errors


def _validate_local_name(local_name: str) -> None:
    if (
        not local_name
        or local_name in (".", "..")
        or Path(local_name).name != local_name
    ):
        raise DownloadError(
            f"Unsafe local_name in ModelFileSpec: {local_name!r}",
            local_name=local_name,
        )


def _sanitize_part_path(
    part_path: Path,
    *,
    url: str,
    local_name: str,
) -> None:
    if part_path.is_symlink():
        part_path.unlink(missing_ok=True)
        return
    if part_path.is_dir():
        raise DownloadError(
            f"Partial download path is a directory: {part_path}",
            url=url,
            local_name=local_name,
        )
    if part_path.exists() and not part_path.is_file():
        raise DownloadError(
            f"Partial download path is not a regular file: {part_path}",
            url=url,
            local_name=local_name,
        )


def _open_part_no_follow(part_path: Path, file_mode: str) -> Any:
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    return open(
        part_path,
        file_mode,
        opener=lambda path, flags: os.open(path, flags | nofollow, 0o666),
    )


def _atomic_replace(
    part_path: Path,
    target_path: Path,
    *,
    url: str,
    local_name: str,
) -> None:
    if part_path.is_symlink():
        raise DownloadError(
            f"Partial download path is a symlink (possible race): {part_path}",
            url=url,
            local_name=local_name,
        )
    try:
        os.replace(part_path, target_path)
    except OSError as exc:
        raise DownloadError(
            f"Cannot replace target model file {target_path}: {exc}",
            url=url,
            local_name=local_name,
        ) from exc


def _download_file(
    spec: ModelFileSpec,
    target_dir: Path,
    *,
    repo_id: str,
    revision: str,
    force: bool,
    verify_sha256: bool,
    fetcher: Fetcher,
    progress_cb: Callable[[str, int, int | None, str], None] | None,
    timeout: float,
) -> Path:
    _validate_local_name(spec.local_name)
    url = build_resolve_url(repo_id, revision, spec.remote_path)
    target_path = target_dir / spec.local_name
    part_path = target_dir / f"{spec.local_name}.part"

    if target_path.is_dir():
        raise DownloadError(
            f"Target model path is a directory: {target_path}",
            url=url,
            local_name=spec.local_name,
        )
    _sanitize_part_path(part_path, url=url, local_name=spec.local_name)

    if not force and target_path.exists():
        existing_errors = _validate_single_file(
            target_path,
            spec,
            verify_sha256=verify_sha256,
        )
        if not existing_errors:
            part_path.unlink(missing_ok=True)
            if progress_cb is not None:
                size = spec.expected_size or target_path.stat().st_size
                progress_cb(spec.local_name, size, spec.expected_size, "skipped")
            return target_path

    if force:
        part_path.unlink(missing_ok=True)
    elif part_path.exists():
        try:
            part_size = part_path.stat().st_size
        except OSError:
            part_size = 0
        if spec.expected_size is not None:
            if part_size == spec.expected_size:
                if not _validate_single_file(
                    part_path,
                    spec,
                    verify_sha256=verify_sha256,
                ):
                    _atomic_replace(
                        part_path,
                        target_path,
                        url=url,
                        local_name=spec.local_name,
                    )
                    if progress_cb is not None:
                        progress_cb(
                            spec.local_name,
                            spec.expected_size,
                            spec.expected_size,
                            "verified",
                        )
                    return target_path
                part_path.unlink(missing_ok=True)
            elif part_size > spec.expected_size:
                part_path.unlink(missing_ok=True)

    for attempt in range(2):
        _sanitize_part_path(part_path, url=url, local_name=spec.local_name)
        resume_offset = 0
        if not force and part_path.exists():
            try:
                resume_offset = part_path.stat().st_size
            except OSError:
                resume_offset = 0

        headers = {"Range": f"bytes={resume_offset}-"} if resume_offset > 0 else {}
        req = urllib.request.Request(url, headers=headers, method="GET")

        try:
            raw_resp = fetcher(req, timeout=timeout)
        except urllib.error.HTTPError as exc:
            code = exc.code
            reason = exc.reason
            try:
                exc.close()
            except Exception:
                pass
            if code == 416 and attempt == 0:
                part_path.unlink(missing_ok=True)
                continue
            raise DownloadError(
                f"HTTP {code} while downloading {url}: {reason}",
                url=url,
                local_name=spec.local_name,
                status_code=code,
            ) from exc
        except (
            urllib.error.URLError,
            http.client.HTTPException,
            TimeoutError,
            OSError,
        ) as exc:
            raise DownloadError(
                f"Network error while downloading {url}: {exc}",
                url=url,
                local_name=spec.local_name,
            ) from exc

        with _as_context_manager(raw_resp) as resp:
            status = getattr(resp, "status", None)
            if status is None and hasattr(resp, "getcode"):
                status = resp.getcode()
            resp_headers = getattr(resp, "headers", None)

            if status == 206:
                if resume_offset <= 0:
                    raise DownloadError(
                        f"Unexpected HTTP 206 without Range request for {url}",
                        url=url,
                        local_name=spec.local_name,
                        status_code=206,
                    )
                content_range = _parse_content_range(
                    _get_header(resp_headers, "Content-Range")
                )
                if content_range is None:
                    part_path.unlink(missing_ok=True)
                    if attempt == 0:
                        continue
                    raise DownloadError(
                        f"Missing or invalid Content-Range header on HTTP 206 for {url}",
                        url=url,
                        local_name=spec.local_name,
                        status_code=206,
                    )
                start, end, total = content_range
                if (
                    start != resume_offset
                    or (total is not None and end >= total)
                    or (
                        total is not None
                        and spec.expected_size is not None
                        and total != spec.expected_size
                    )
                ):
                    part_path.unlink(missing_ok=True)
                    if attempt == 0:
                        continue
                    raise DownloadError(
                        f"Mismatched Content-Range for {url}: start={start}, expected={resume_offset}",
                        url=url,
                        local_name=spec.local_name,
                        status_code=206,
                    )
                range_length = end - start + 1
                response_content_length = _parse_int_header(
                    resp_headers,
                    "Content-Length",
                )
                if (
                    response_content_length is not None
                    and response_content_length != range_length
                ):
                    part_path.unlink(missing_ok=True)
                    if attempt == 0:
                        continue
                    raise DownloadError(
                        f"Mismatched Content-Length on HTTP 206 for {url}: Content-Length={response_content_length}, Content-Range length={range_length}",
                        url=url,
                        local_name=spec.local_name,
                        status_code=206,
                    )
                expected_resp_bytes: int | None = (
                    response_content_length
                    if response_content_length is not None
                    else range_length
                )
                file_mode = "ab"
                downloaded = resume_offset
                stage = "resuming"
                expected_total = (
                    spec.expected_size if spec.expected_size is not None else total
                )
            elif status == 200:
                file_mode = "wb"
                downloaded = 0
                stage = "downloading"
                response_content_length = _parse_int_header(
                    resp_headers,
                    "Content-Length",
                )
                expected_resp_bytes = response_content_length
                header_total = _parse_int_header(
                    resp_headers,
                    "Content-Length",
                    "X-Linked-Size",
                )
                expected_total = (
                    spec.expected_size
                    if spec.expected_size is not None
                    else header_total
                )
            elif status == 416:
                if attempt == 0:
                    part_path.unlink(missing_ok=True)
                    continue
                raise DownloadError(
                    f"HTTP 416 while downloading {url}: Range Not Satisfiable",
                    url=url,
                    local_name=spec.local_name,
                    status_code=416,
                )
            else:
                raise DownloadError(
                    f"Unexpected HTTP status {status} for {url}",
                    url=url,
                    local_name=spec.local_name,
                    status_code=status,
                )

            if progress_cb is not None:
                progress_cb(spec.local_name, downloaded, expected_total, stage)

            bytes_read_this_resp = 0
            try:
                with _open_part_no_follow(part_path, file_mode) as fh:
                    while True:
                        chunk = resp.read(DEFAULT_CHUNK_SIZE)
                        if not chunk:
                            break
                        fh.write(chunk)
                        bytes_read_this_resp += len(chunk)
                        downloaded += len(chunk)
                        if progress_cb is not None:
                            progress_cb(
                                spec.local_name,
                                downloaded,
                                expected_total,
                                "downloading",
                            )
            except (
                urllib.error.URLError,
                http.client.HTTPException,
                TimeoutError,
                OSError,
            ) as exc:
                raise DownloadError(
                    f"Interrupted while reading {url}: {exc}",
                    url=url,
                    local_name=spec.local_name,
                ) from exc

            if expected_resp_bytes is not None:
                if bytes_read_this_resp < expected_resp_bytes:
                    raise DownloadError(
                        f"Premature EOF while reading {url}: expected {expected_resp_bytes} B, got {bytes_read_this_resp} B",
                        url=url,
                        local_name=spec.local_name,
                    )
                if bytes_read_this_resp > expected_resp_bytes:
                    part_path.unlink(missing_ok=True)
                    raise DownloadError(
                        f"Unexpected extra bytes while reading {url}: expected {expected_resp_bytes} B, got {bytes_read_this_resp} B",
                        url=url,
                        local_name=spec.local_name,
                    )

        validation_errors = _validate_single_file(
            part_path,
            spec,
            verify_sha256=verify_sha256,
        )
        if (
            not validation_errors
            and spec.expected_size is None
            and expected_total is not None
        ):
            actual_size = part_path.stat().st_size
            if actual_size != expected_total:
                validation_errors.append(
                    f"Size mismatch for {spec.local_name}: expected {expected_total} B, got {actual_size} B"
                )

        if validation_errors:
            part_path.unlink(missing_ok=True)
            raise DownloadError(
                "; ".join(validation_errors),
                url=url,
                local_name=spec.local_name,
            )

        _atomic_replace(
            part_path,
            target_path,
            url=url,
            local_name=spec.local_name,
        )
        if progress_cb is not None:
            progress_cb(
                spec.local_name,
                target_path.stat().st_size,
                expected_total if expected_total is not None else spec.expected_size,
                "verified",
            )
        return target_path

    raise DownloadError(
        f"Failed to download {spec.local_name} after retry",
        url=url,
        local_name=spec.local_name,
    )


def download_model(
    output_dir: Path | str | None = None,
    repo_id: str = DEFAULT_MODEL_REPO,
    revision: str = DEFAULT_REVISION,
    force: bool = False,
    verify_sha256: bool = True,
    fetcher: Fetcher | None = None,
    progress_cb: Callable[[str, int, int | None, str], None] | None = None,
    files: Sequence[ModelFileSpec] | None = None,
    timeout: float = DEFAULT_TIMEOUT_S,
) -> dict[str, Path]:
    """Download and verify all model files into a flat directory."""
    target_dir = resolve_output_dir(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    active_fetcher = default_fetcher if fetcher is None else fetcher
    active_files = files_for_source(repo_id, revision, files=files)

    downloaded: dict[str, Path] = {}
    for spec in active_files:
        try:
            downloaded[spec.local_name] = _download_file(
                spec,
                target_dir,
                repo_id=repo_id,
                revision=revision,
                force=force,
                verify_sha256=verify_sha256,
                fetcher=active_fetcher,
                progress_cb=progress_cb,
                timeout=timeout,
            )
        except DownloadError as exc:
            is_http_failure = exc.status_code is not None and exc.status_code >= 400
            is_pinned_modified = (
                spec.expected_size is not None or spec.sha256 is not None
            ) and (
                "Size mismatch" in str(exc) or "SHA256 mismatch" in str(exc)
            )
            if spec.required or not (is_http_failure or is_pinned_modified):
                raise
            logger.warning(
                "Optional model file %s unavailable or modified (%s); continuing.",
                spec.local_name,
                exc,
            )
    return downloaded


def check_remote_urls(
    repo_id: str = DEFAULT_MODEL_REPO,
    revision: str = DEFAULT_REVISION,
    fetcher: Fetcher | None = None,
    timeout: float = 15.0,
    files: Sequence[ModelFileSpec] | None = None,
) -> list[tuple[str, int, int | None]]:
    """Send HEAD requests to verify upstream model URLs and reported sizes."""
    active_fetcher = default_fetcher if fetcher is None else fetcher
    active_files = files_for_source(repo_id, revision, files=files)
    results: list[tuple[str, int, int | None]] = []

    for spec in active_files:
        url = build_resolve_url(repo_id, revision, spec.remote_path)
        req = urllib.request.Request(url, method="HEAD")
        try:
            raw_resp = active_fetcher(req, timeout=timeout)
        except urllib.error.HTTPError as exc:
            code = exc.code
            reason = exc.reason
            try:
                exc.close()
            except Exception:
                pass
            if not spec.required:
                logger.warning(
                    "Optional model file %s HEAD failed (HTTP %s: %s); continuing.",
                    spec.local_name,
                    code,
                    reason,
                )
                results.append((url, int(code), None))
                continue
            raise DownloadError(
                f"HTTP {code} for HEAD {url}: {reason}",
                url=url,
                local_name=spec.local_name,
                status_code=code,
            ) from exc
        except (
            urllib.error.URLError,
            http.client.HTTPException,
            TimeoutError,
            OSError,
        ) as exc:
            raise DownloadError(
                f"Network error for HEAD {url}: {exc}",
                url=url,
                local_name=spec.local_name,
            ) from exc

        with _as_context_manager(raw_resp) as resp:
            status = getattr(resp, "status", None)
            if status is None and hasattr(resp, "getcode"):
                status = resp.getcode()
            if status is None or status >= 400:
                if not spec.required and status is not None:
                    logger.warning(
                        "Optional model file %s HEAD returned HTTP %s; continuing.",
                        spec.local_name,
                        status,
                    )
                    results.append((url, int(status), None))
                    continue
                raise DownloadError(
                    f"Unexpected HTTP status {status} for HEAD {url}",
                    url=url,
                    local_name=spec.local_name,
                    status_code=status,
                )
            content_length = _parse_int_header(
                getattr(resp, "headers", None),
                "Content-Length",
                "X-Linked-Size",
            )
            results.append((url, int(status), content_length))

    return results


def _format_bytes(num_bytes: int) -> str:
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.1f} MiB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.1f} KiB"
    return f"{num_bytes} B"


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="voice_on_linux.downloader",
        description="Download and verify Voice On Linux ASR model files.",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        default=None,
        help="Target model directory (default: IBUS_VOICE_MODEL_DIR or portable XDG path).",
    )
    parser.add_argument(
        "--repo-id",
        default=DEFAULT_MODEL_REPO,
        help=f"Hugging Face repository ID (default: {DEFAULT_MODEL_REPO}).",
    )
    parser.add_argument(
        "--revision",
        default=DEFAULT_REVISION,
        help=f"Repository revision/branch (default: {DEFAULT_REVISION}).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download all files even if valid copies already exist.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify an existing model directory without downloading.",
    )
    parser.add_argument(
        "--check-urls",
        action="store_true",
        help="Verify upstream Hugging Face URLs with HEAD requests.",
    )
    parser.add_argument(
        "--no-verify-sha256",
        action="store_true",
        help="Skip SHA256 digest verification (size and JSON checks still run).",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress progress output.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for model downloading and verification."""
    parser = _build_cli_parser()
    args = parser.parse_args(argv)
    verify_sha256 = not args.no_verify_sha256
    active_files = files_for_source(args.repo_id, args.revision)

    if args.check_urls:
        try:
            results = check_remote_urls(
                repo_id=args.repo_id,
                revision=args.revision,
                files=active_files,
            )
        except DownloadError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

        mismatch = False
        for spec, (url, status, content_length) in zip(active_files, results):
            size_ok = (
                content_length is None
                or spec.expected_size is None
                or content_length == spec.expected_size
            )
            if status != 200 or not size_ok:
                if spec.required:
                    mismatch = True
                else:
                    logger.warning(
                        "Optional model file %s check mismatch (status=%s, size=%s).",
                        spec.local_name,
                        status,
                        content_length,
                    )
            if not args.quiet:
                size_str = (
                    f"{content_length} B"
                    if content_length is not None
                    else "unknown size"
                )
                print(f"[{status}] {url} ({size_str})")
        return 1 if mismatch else 0

    target_dir = resolve_output_dir(args.output_dir)

    if args.verify_only:
        errors = verify_model_dir(
            target_dir,
            verify_sha256=verify_sha256,
            files=active_files,
        )
        if errors:
            for err in errors:
                print(f"Error: {err}", file=sys.stderr)
            return 1
        if not args.quiet:
            print(f"OK: {target_dir}")
        return 0

    last_stage: dict[str, str] = {}

    def _cli_progress(
        name: str,
        downloaded: int,
        total: int | None,
        stage: str,
    ) -> None:
        if args.quiet:
            return
        if stage in ("skipped", "verified", "resuming"):
            if stage == "skipped":
                print(f"[skip] {name} ({_format_bytes(downloaded)})")
            elif stage == "verified":
                print(f"[ok]   {name} ({_format_bytes(downloaded)})")
            elif stage == "resuming":
                total_str = _format_bytes(total) if total else "unknown"
                print(f"[resume] {name} from {_format_bytes(downloaded)} / {total_str}")
            last_stage[name] = stage
        elif stage == "downloading" and last_stage.get(name) not in (
            "downloading",
            "resuming",
        ):
            total_str = _format_bytes(total) if total else "unknown"
            print(f"[get]  {name} ({total_str})")
            last_stage[name] = stage

    try:
        download_model(
            output_dir=target_dir,
            repo_id=args.repo_id,
            revision=args.revision,
            force=args.force,
            verify_sha256=verify_sha256,
            progress_cb=_cli_progress,
            files=active_files,
        )
        required_files = tuple(spec for spec in active_files if spec.required)
        errors = verify_model_dir(
            target_dir,
            verify_sha256=False,
            files=required_files,
        )
    except (DownloadError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if errors:
        for err in errors:
            print(f"Error: {err}", file=sys.stderr)
        return 1

    if not args.quiet:
        print(f"Model ready at {target_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
