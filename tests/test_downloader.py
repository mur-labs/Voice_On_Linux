"""Offline unit tests and env-gated live HF URL tests for voice_on_linux.downloader."""

from __future__ import annotations

import errno
import hashlib
import http.client
import http.server
import io
import json
import os
from pathlib import Path
import re
import tempfile
import threading
import unittest
from unittest import mock
import urllib.error
import urllib.request

from voice_on_linux import downloader as dl


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class _FakeResponse:
    """Minimal HTTP response double supporting read(), headers, status, close()."""

    def __init__(
        self,
        body: bytes = b"",
        *,
        status: int = 200,
        headers: dict[str, str] | None = None,
        chunks: list[bytes] | None = None,
        fail_after_chunks: Exception | None = None,
    ) -> None:
        self.status = status
        self.headers = headers or {}
        self._chunks = (
            list(chunks) if chunks is not None else ([body] if body else [])
        )
        self._index = 0
        self._fail_after_chunks = fail_after_chunks
        self.closed = False

    def getcode(self) -> int:
        return self.status

    def read(self, amt: int = -1) -> bytes:
        if self._index >= len(self._chunks):
            if self._fail_after_chunks is not None:
                exc = self._fail_after_chunks
                self._fail_after_chunks = None
                raise exc
            return b""
        chunk = self._chunks[self._index]
        self._index += 1
        return chunk

    def close(self) -> None:
        self.closed = True


class _FakeFetcher:
    """Configurable request recorder + response dispatcher for downloader tests."""

    def __init__(self, handler) -> None:
        self._handler = handler
        self.requests: list[tuple[str, str, dict[str, str]]] = []

    def __call__(self, req: urllib.request.Request, timeout: float = 30.0):
        headers = {k: v for k, v in req.header_items()}
        self.requests.append((req.get_method(), req.full_url, headers))
        return self._handler(req, timeout)


def _make_sample_specs() -> tuple[dict[str, bytes], tuple[dl.ModelFileSpec, ...]]:
    payloads = {
        "config.json": json.dumps(
            {
                "sample_rate": 16000,
                "normalize_samples": False,
                "decoding_method": "modified_beam_search",
            }
        ).encode("utf-8"),
        "tokens.txt": b"<blk> 0\na 1\nb 2\n",
        "encoder.int8.onnx": b"ENC" * 400,
        "decoder.int8.onnx": b"DEC" * 200,
        "joiner.int8.onnx": b"JOI" * 100,
        "LICENSE": b"CC BY 4.0 License Text\n",
        "NOTICE": b"Upstream Notice\n",
    }
    specs = (
        dl.ModelFileSpec(
            "onnx/config.json",
            "config.json",
            len(payloads["config.json"]),
            _sha256(payloads["config.json"]),
            True,
        ),
        dl.ModelFileSpec(
            "onnx/tokens.txt",
            "tokens.txt",
            len(payloads["tokens.txt"]),
            _sha256(payloads["tokens.txt"]),
            True,
        ),
        dl.ModelFileSpec(
            "onnx/encoder.int8.onnx",
            "encoder.int8.onnx",
            len(payloads["encoder.int8.onnx"]),
            _sha256(payloads["encoder.int8.onnx"]),
            True,
        ),
        dl.ModelFileSpec(
            "onnx/decoder.int8.onnx",
            "decoder.int8.onnx",
            len(payloads["decoder.int8.onnx"]),
            _sha256(payloads["decoder.int8.onnx"]),
            True,
        ),
        dl.ModelFileSpec(
            "onnx/joiner.int8.onnx",
            "joiner.int8.onnx",
            len(payloads["joiner.int8.onnx"]),
            _sha256(payloads["joiner.int8.onnx"]),
            True,
        ),
        dl.ModelFileSpec(
            "LICENSE",
            "LICENSE",
            len(payloads["LICENSE"]),
            _sha256(payloads["LICENSE"]),
            False,
        ),
        dl.ModelFileSpec(
            "NOTICE",
            "NOTICE",
            len(payloads["NOTICE"]),
            _sha256(payloads["NOTICE"]),
            False,
        ),
    )
    return payloads, specs


class TestDefaultManifest(unittest.TestCase):
    def test_manifest_has_seven_pinned_entries(self) -> None:
        self.assertEqual(len(dl.DEFAULT_MODEL_FILES), 7)
        required = [s for s in dl.DEFAULT_MODEL_FILES if s.required]
        optional = [s for s in dl.DEFAULT_MODEL_FILES if not s.required]
        self.assertEqual(len(required), 5)
        self.assertEqual(len(optional), 2)
        self.assertEqual(
            [s.local_name for s in optional],
            ["LICENSE", "NOTICE"],
        )
        self.assertEqual(
            sum(s.expected_size or 0 for s in required),
            142_347_307,
        )
        for spec in dl.DEFAULT_MODEL_FILES:
            self.assertIsNotNone(spec.expected_size)
            self.assertIsNotNone(spec.sha256)
            self.assertRegex(spec.sha256 or "", r"^[0-9a-f]{64}$")

    def test_build_resolve_url_normalizes_slashes(self) -> None:
        url = dl.build_resolve_url(
            "ozankaraali/qitv-asr-tr-conformer/",
            "/main/",
            "/onnx/config.json",
        )
        self.assertEqual(
            url,
            "https://huggingface.co/ozankaraali/qitv-asr-tr-conformer/resolve/main/onnx/config.json",
        )


class TestDownloadModelOffline(unittest.TestCase):
    def test_fresh_download_skip_if_present_and_force(self) -> None:
        payloads, specs = _make_sample_specs()
        spec_by_remote = {s.remote_path: payloads[s.local_name] for s in specs}

        def handler(req: urllib.request.Request, timeout: float):
            for remote, body in spec_by_remote.items():
                if req.full_url.endswith("/" + remote):
                    return _FakeResponse(
                        body,
                        status=200,
                        headers={"Content-Length": str(len(body))},
                    )
            raise AssertionError(f"Unexpected URL: {req.full_url}")

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "nested" / "model"
            events: list[tuple[str, int, int | None, str]] = []
            fetcher = _FakeFetcher(handler)

            result = dl.download_model(
                out_dir,
                fetcher=fetcher,
                files=specs,
                progress_cb=lambda n, d, t, s: events.append((n, d, t, s)),
            )
            self.assertEqual(len(result), 7)
            self.assertEqual(len(fetcher.requests), 7)
            self.assertEqual(list(out_dir.glob("*.part")), [])
            for spec in specs:
                self.assertEqual(
                    (out_dir / spec.local_name).read_bytes(),
                    payloads[spec.local_name],
                )
            self.assertEqual(
                dl.verify_model_dir(out_dir, files=specs, require_optional=True),
                [],
            )

            # Second run skips everything with zero HTTP calls.
            fetcher2 = _FakeFetcher(handler)
            skip_events: list[tuple[str, int, int | None, str]] = []
            dl.download_model(
                out_dir,
                fetcher=fetcher2,
                files=specs,
                progress_cb=lambda n, d, t, s: skip_events.append((n, d, t, s)),
            )
            self.assertEqual(len(fetcher2.requests), 0)
            self.assertTrue(all(ev[3] == "skipped" for ev in skip_events))
            self.assertEqual(len(skip_events), 7)

            # Force run ignores valid files and fetches without Range header.
            fetcher3 = _FakeFetcher(handler)
            dl.download_model(out_dir, force=True, fetcher=fetcher3, files=specs)
            self.assertEqual(len(fetcher3.requests), 7)
            for method, _url, hdrs in fetcher3.requests:
                self.assertEqual(method, "GET")
                self.assertNotIn("Range", hdrs)

    def test_resume_206_partial_content(self) -> None:
        payload = b"0123456789ABCDEF" * 20
        spec = dl.ModelFileSpec(
            "onnx/encoder.int8.onnx",
            "encoder.int8.onnx",
            len(payload),
            _sha256(payload),
            True,
        )
        prefix_len = 100

        def handler(req: urllib.request.Request, timeout: float):
            self.assertEqual(req.headers.get("Range"), f"bytes={prefix_len}-")
            remainder = payload[prefix_len:]
            return _FakeResponse(
                remainder,
                status=206,
                headers={
                    "Content-Length": str(len(remainder)),
                    "Content-Range": f"bytes {prefix_len}-{len(payload) - 1}/{len(payload)}",
                },
            )

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            (out_dir / "encoder.int8.onnx.part").write_bytes(payload[:prefix_len])
            fetcher = _FakeFetcher(handler)
            dl.download_model(out_dir, fetcher=fetcher, files=(spec,))
            self.assertEqual((out_dir / "encoder.int8.onnx").read_bytes(), payload)
            self.assertFalse((out_dir / "encoder.int8.onnx.part").exists())

    def test_resume_200_fallback_truncates_stale_part(self) -> None:
        payload = b"CLEAN_PAYLOAD_BYTES" * 10
        spec = dl.ModelFileSpec(
            "onnx/decoder.int8.onnx",
            "decoder.int8.onnx",
            len(payload),
            _sha256(payload),
            True,
        )

        def handler(req: urllib.request.Request, timeout: float):
            self.assertEqual(req.headers.get("Range"), "bytes=12-")
            return _FakeResponse(
                payload,
                status=200,
                headers={"Content-Length": str(len(payload))},
            )

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            (out_dir / "decoder.int8.onnx.part").write_bytes(b"GARBAGE_1234")
            fetcher = _FakeFetcher(handler)
            dl.download_model(out_dir, fetcher=fetcher, files=(spec,))
            self.assertEqual((out_dir / "decoder.int8.onnx").read_bytes(), payload)

    def test_resume_416_clears_part_and_retries_from_zero(self) -> None:
        payload = b"RETRY_AFTER_416" * 8
        spec = dl.ModelFileSpec(
            "onnx/joiner.int8.onnx",
            "joiner.int8.onnx",
            len(payload),
            _sha256(payload),
            True,
        )

        def handler(req: urllib.request.Request, timeout: float):
            if "Range" in req.headers:
                raise urllib.error.HTTPError(
                    req.full_url,
                    416,
                    "Range Not Satisfiable",
                    hdrs={"Content-Range": f"bytes */{len(payload)}"},  # type: ignore[arg-type]
                    fp=io.BytesIO(b""),
                )
            return _FakeResponse(
                payload,
                status=200,
                headers={"Content-Length": str(len(payload))},
            )

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            (out_dir / "joiner.int8.onnx.part").write_bytes(b"STALE_PART")
            fetcher = _FakeFetcher(handler)
            dl.download_model(out_dir, fetcher=fetcher, files=(spec,))
            self.assertEqual(len(fetcher.requests), 2)
            self.assertIn("Range", fetcher.requests[0][2])
            self.assertNotIn("Range", fetcher.requests[1][2])
            self.assertEqual((out_dir / "joiner.int8.onnx").read_bytes(), payload)

    def test_complete_part_promoted_and_oversized_part_replaced(self) -> None:
        payload = b"COMPLETE_PART_DATA"
        spec = dl.ModelFileSpec(
            "NOTICE",
            "NOTICE",
            len(payload),
            _sha256(payload),
            False,
        )

        def fail_if_called(req: urllib.request.Request, timeout: float):
            raise AssertionError("Should not make HTTP request when .part is valid")

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            (out_dir / "NOTICE.part").write_bytes(payload)
            dl.download_model(
                out_dir,
                fetcher=_FakeFetcher(fail_if_called),
                files=(spec,),
            )
            self.assertEqual((out_dir / "NOTICE").read_bytes(), payload)
            self.assertFalse((out_dir / "NOTICE.part").exists())

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            (out_dir / "NOTICE.part").write_bytes(payload + b"EXTRA_BYTES")
            fetcher = _FakeFetcher(
                lambda req, timeout: _FakeResponse(payload, status=200)
            )
            dl.download_model(out_dir, fetcher=fetcher, files=(spec,))
            self.assertEqual(len(fetcher.requests), 1)
            self.assertNotIn("Range", fetcher.requests[0][2])
            self.assertEqual((out_dir / "NOTICE").read_bytes(), payload)

    def test_truncated_sha_mismatch_and_bad_json_clean_up_part(self) -> None:
        payload = b"EXPECTED_BYTES_12345"
        spec = dl.ModelFileSpec(
            "onnx/tokens.txt",
            "tokens.txt",
            len(payload),
            _sha256(payload),
            True,
        )
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            fetcher_short = _FakeFetcher(
                lambda req, timeout: _FakeResponse(payload[:5], status=200)
            )
            with self.assertRaises(dl.DownloadError):
                dl.download_model(out_dir, fetcher=fetcher_short, files=(spec,))
            self.assertFalse((out_dir / "tokens.txt").exists())
            self.assertFalse((out_dir / "tokens.txt.part").exists())

        # SHA256 mismatch with existing valid target under force=True preserves target
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            (out_dir / "tokens.txt").write_bytes(payload)
            wrong_same_len = b"X" * len(payload)
            fetcher_bad_sha = _FakeFetcher(
                lambda req, timeout: _FakeResponse(wrong_same_len, status=200)
            )
            with self.assertRaises(dl.DownloadError):
                dl.download_model(
                    out_dir, force=True, fetcher=fetcher_bad_sha, files=(spec,)
                )
            self.assertEqual((out_dir / "tokens.txt").read_bytes(), payload)
            self.assertFalse((out_dir / "tokens.txt.part").exists())

        # Corrupt config.json (JSON list instead of object)
        bad_json = b"[1, 2, 3]"
        cfg_spec = dl.ModelFileSpec(
            "onnx/config.json",
            "config.json",
            len(bad_json),
            _sha256(bad_json),
            True,
        )
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            fetcher_bad_json = _FakeFetcher(
                lambda req, timeout: _FakeResponse(bad_json, status=200)
            )
            with self.assertRaises(dl.DownloadError):
                dl.download_model(out_dir, fetcher=fetcher_bad_json, files=(cfg_spec,))
            self.assertFalse((out_dir / "config.json").exists())
            self.assertFalse((out_dir / "config.json.part").exists())

    def test_http_error_and_incomplete_read_handling(self) -> None:
        payload = b"ABCD" * 10
        spec = dl.ModelFileSpec(
            "onnx/tokens.txt",
            "tokens.txt",
            len(payload),
            _sha256(payload),
            True,
        )

        def not_found(req: urllib.request.Request, timeout: float):
            raise urllib.error.HTTPError(
                req.full_url, 404, "Not Found", hdrs=None, fp=io.BytesIO(b"")  # type: ignore[arg-type]
            )

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(dl.DownloadError) as ctx:
                dl.download_model(
                    Path(tmp), fetcher=_FakeFetcher(not_found), files=(spec,)
                )
            self.assertEqual(ctx.exception.status_code, 404)

        def incomplete(req: urllib.request.Request, timeout: float):
            return _FakeResponse(
                status=200,
                chunks=[payload[:16]],
                fail_after_chunks=http.client.IncompleteRead(payload[:16], 24),
            )

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            with self.assertRaises(dl.DownloadError):
                dl.download_model(
                    out_dir, fetcher=_FakeFetcher(incomplete), files=(spec,)
                )
            # Partial data is preserved in .part for subsequent Range resume.
            self.assertEqual(
                (out_dir / "tokens.txt.part").read_bytes(), payload[:16]
            )

    def test_preserve_head_redirect_handler_keeps_head_on_302_and_307(self) -> None:
        handler = dl._PreserveHeadRedirectHandler()
        orig_req = urllib.request.Request(
            "https://huggingface.co/repo/resolve/main/onnx/encoder.int8.onnx",
            method="HEAD",
            headers={"X-Test": "1"},
        )
        for code in (301, 302, 307, 308):
            with self.subTest(code=code):
                redirected = handler.redirect_request(
                    orig_req,
                    io.BytesIO(b""),
                    code,
                    "Redirect",
                    {},
                    "https://cdn.example.invalid/blob",
                )
                self.assertIsNotNone(redirected)
                assert redirected is not None
                self.assertEqual(redirected.get_method(), "HEAD")
                self.assertEqual(redirected.headers.get("X-test") or redirected.headers.get("X-Test"), "1")

        # 303 See Other converts HEAD to GET per HTTP spec
        redirected_303 = handler.redirect_request(
            orig_req,
            io.BytesIO(b""),
            303,
            "See Other",
            {},
            "https://cdn.example.invalid/other",
        )
        self.assertIsNotNone(redirected_303)
        assert redirected_303 is not None
        self.assertEqual(redirected_303.get_method(), "GET")

    def test_patched_default_model_files_respected_at_call_time(self) -> None:
        payload = b"<blk> 0\na 1\n"
        spec = dl.ModelFileSpec(
            "onnx/tokens.txt",
            "tokens.txt",
            len(payload),
            _sha256(payload),
            True,
        )

        def handler(req: urllib.request.Request, timeout: float):
            if req.get_method() == "HEAD":
                return _FakeResponse(
                    b"",
                    status=200,
                    headers={"Content-Length": str(len(payload))},
                )
            return _FakeResponse(
                payload,
                status=200,
                headers={"Content-Length": str(len(payload))},
            )

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            with mock.patch.object(dl, "DEFAULT_MODEL_FILES", (spec,)):
                dl_fetcher = _FakeFetcher(handler)
                res = dl.download_model(out_dir, fetcher=dl_fetcher)
                self.assertEqual(list(res.keys()), ["tokens.txt"])
                self.assertEqual(len(dl_fetcher.requests), 1)

                self.assertEqual(dl.verify_model_dir(out_dir), [])

                head_fetcher = _FakeFetcher(handler)
                head_res = dl.check_remote_urls(fetcher=head_fetcher)
                self.assertEqual(len(head_res), 1)
                self.assertEqual(len(head_fetcher.requests), 1)

    def test_real_socket_premature_eof_preserves_part_and_resumes_206(self) -> None:
        payload = os.urandom(140_000)
        spec = dl.ModelFileSpec(
            "onnx/encoder.int8.onnx",
            "encoder.int8.onnx",
            len(payload),
            _sha256(payload),
            True,
        )
        state: dict[str, object] = {"mode": "drop_200", "ranges": []}

        class _Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:
                return

            def do_GET(self) -> None:
                mode = state["mode"]
                rng = self.headers.get("Range")
                cast_ranges = state["ranges"]
                assert isinstance(cast_ranges, list)
                cast_ranges.append(rng)

                if mode == "drop_200":
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload[:65536])
                    self.wfile.flush()
                    self.close_connection = True
                elif mode == "drop_206":
                    self.send_response(206)
                    self.send_header(
                        "Content-Range",
                        f"bytes 65536-{len(payload) - 1}/{len(payload)}",
                    )
                    self.send_header("Content-Length", str(len(payload) - 65536))
                    self.end_headers()
                    self.wfile.write(payload[65536:75536])
                    self.wfile.flush()
                    self.close_connection = True
                elif mode == "resume_206":
                    self.send_response(206)
                    self.send_header(
                        "Content-Range",
                        f"bytes 75536-{len(payload) - 1}/{len(payload)}",
                    )
                    self.send_header("Content-Length", str(len(payload) - 75536))
                    self.end_headers()
                    self.wfile.write(payload[75536:])
                    self.wfile.flush()
                    self.close_connection = True
                else:
                    self.send_response(500)
                    self.end_headers()
                    self.close_connection = True

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        server.daemon_threads = True
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        base_url = f"http://127.0.0.1:{port}"

        def local_fetcher(req: urllib.request.Request, timeout: float = 10.0):
            local_url = req.full_url.replace("https://huggingface.co", base_url, 1)
            new_req = urllib.request.Request(
                local_url,
                headers=dict(req.header_items()),
                method=req.get_method(),
            )
            return dl.default_fetcher(new_req, timeout=timeout)

        try:
            with tempfile.TemporaryDirectory() as tmp:
                out_dir = Path(tmp)
                part_path = out_dir / "encoder.int8.onnx.part"
                target_path = out_dir / "encoder.int8.onnx"

                # Call 1: 200 premature EOF -> raises DownloadError, preserves .part
                with self.assertRaises(dl.DownloadError):
                    dl.download_model(out_dir, fetcher=local_fetcher, files=(spec,))
                self.assertFalse(target_path.exists())
                self.assertEqual(part_path.read_bytes(), payload[:65536])

                # Call 2: 206 premature EOF -> raises DownloadError, preserves .part
                state["mode"] = "drop_206"
                with self.assertRaises(dl.DownloadError):
                    dl.download_model(out_dir, fetcher=local_fetcher, files=(spec,))
                self.assertFalse(target_path.exists())
                self.assertEqual(part_path.read_bytes(), payload[:75536])

                # Call 3: 206 resume completes -> matches SHA256, removes .part
                state["mode"] = "resume_206"
                dl.download_model(out_dir, fetcher=local_fetcher, files=(spec,))
                self.assertEqual(target_path.read_bytes(), payload)
                self.assertFalse(part_path.exists())
                self.assertEqual(
                    state["ranges"],
                    [None, "bytes=65536-", "bytes=75536-"],
                )
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_part_symlink_and_directory_collisions(self) -> None:
        payload = b"SAFE_CONTENT_12345"
        spec = dl.ModelFileSpec(
            "onnx/tokens.txt",
            "tokens.txt",
            len(payload),
            _sha256(payload),
            True,
        )

        # 1. Broken symlink .part is unlinked before download; target untouched
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_dir = tmp_path / "model"
            out_dir.mkdir()
            victim_broken = tmp_path / "victim_broken.txt"
            (out_dir / "tokens.txt.part").symlink_to(victim_broken)

            fetcher = _FakeFetcher(
                lambda req, timeout: _FakeResponse(
                    payload, status=200, headers={"Content-Length": str(len(payload))}
                )
            )
            dl.download_model(out_dir, fetcher=fetcher, files=(spec,))
            self.assertEqual((out_dir / "tokens.txt").read_bytes(), payload)
            self.assertFalse(victim_broken.exists())

        # 2. Valid symlink .part is unlinked before Range check; target untouched
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_dir = tmp_path / "model"
            out_dir.mkdir()
            victim_existing = tmp_path / "victim_existing.txt"
            victim_existing.write_bytes(b"KEEP_ME")
            (out_dir / "tokens.txt.part").symlink_to(victim_existing)

            fetcher = _FakeFetcher(
                lambda req, timeout: _FakeResponse(
                    payload, status=200, headers={"Content-Length": str(len(payload))}
                )
            )
            dl.download_model(out_dir, fetcher=fetcher, files=(spec,))
            self.assertNotIn("Range", fetcher.requests[0][2])
            self.assertEqual((out_dir / "tokens.txt").read_bytes(), payload)
            self.assertEqual(victim_existing.read_bytes(), b"KEEP_ME")

            # Direct O_NOFOLLOW helper verification
            direct_sym = tmp_path / "direct_sym.part"
            direct_sym.symlink_to(victim_existing)
            with self.assertRaises(OSError) as ctx:
                dl._open_part_no_follow(direct_sym, "wb")
            self.assertEqual(ctx.exception.errno, errno.ELOOP)
            self.assertEqual(victim_existing.read_bytes(), b"KEEP_ME")

        # 3. Directory collision on .part path raises DownloadError
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            (out_dir / "tokens.txt.part").mkdir()
            with self.assertRaises(dl.DownloadError):
                dl.download_model(
                    out_dir,
                    fetcher=_FakeFetcher(lambda r, t: _FakeResponse(payload)),
                    files=(spec,),
                )

        # 4. Directory collision on target path raises DownloadError
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            (out_dir / "tokens.txt").mkdir()
            with self.assertRaises(dl.DownloadError):
                dl.download_model(
                    out_dir,
                    fetcher=_FakeFetcher(lambda r, t: _FakeResponse(payload)),
                    files=(spec,),
                )

    def test_206_missing_or_invalid_content_range_and_mock_416(self) -> None:
        payload = b"CLEAN_206_RECOVERY_DATA" * 4
        spec = dl.ModelFileSpec(
            "onnx/tokens.txt",
            "tokens.txt",
            len(payload),
            _sha256(payload),
            True,
        )

        for bad_headers in (
            {"Content-Length": str(len(payload))},
            {"Content-Range": "invalid", "Content-Length": str(len(payload))},
        ):
            with self.subTest(bad_headers=bad_headers):
                with tempfile.TemporaryDirectory() as tmp:
                    out_dir = Path(tmp)
                    (out_dir / "tokens.txt.part").write_bytes(b"STALE")

                    def handler(req: urllib.request.Request, timeout: float):
                        if "Range" in req.headers:
                            return _FakeResponse(
                                payload, status=206, headers=bad_headers
                            )
                        return _FakeResponse(
                            payload,
                            status=200,
                            headers={"Content-Length": str(len(payload))},
                        )

                    fetcher = _FakeFetcher(handler)
                    dl.download_model(out_dir, fetcher=fetcher, files=(spec,))
                    self.assertEqual(len(fetcher.requests), 2)
                    self.assertIn("Range", fetcher.requests[0][2])
                    self.assertNotIn("Range", fetcher.requests[1][2])
                    self.assertEqual((out_dir / "tokens.txt").read_bytes(), payload)

        # Mock response returning status=416 (rather than raising HTTPError)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            (out_dir / "tokens.txt.part").write_bytes(b"STALE")

            def mock_416_then_200(req: urllib.request.Request, timeout: float):
                if "Range" in req.headers:
                    return _FakeResponse(b"", status=416)
                return _FakeResponse(
                    payload,
                    status=200,
                    headers={"Content-Length": str(len(payload))},
                )

            fetcher = _FakeFetcher(mock_416_then_200)
            dl.download_model(out_dir, fetcher=fetcher, files=(spec,))
            self.assertEqual(len(fetcher.requests), 2)
            self.assertEqual((out_dir / "tokens.txt").read_bytes(), payload)

        # Repeated status=416 raises DownloadError with status_code == 416
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            (out_dir / "tokens.txt.part").write_bytes(b"STALE")
            with self.assertRaises(dl.DownloadError) as ctx:
                dl.download_model(
                    out_dir,
                    fetcher=_FakeFetcher(lambda r, t: _FakeResponse(b"", status=416)),
                    files=(spec,),
                )
            self.assertEqual(ctx.exception.status_code, 416)

    def test_unpinned_206_truncation_and_subrange_rejected(self) -> None:
        payload = b"A" * 1000
        spec = dl.ModelFileSpec(
            "NOTICE",
            "NOTICE",
            expected_size=None,
            sha256=None,
            required=False,
        )

        # Subtest A: premature EOF on 206 preserves .part and raises DownloadError
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            part_path = out_dir / "NOTICE.part"
            part_path.write_bytes(payload[:100])
            fetcher = _FakeFetcher(
                lambda r, t: _FakeResponse(
                    status=206,
                    headers={
                        "Content-Range": "bytes 100-999/1000",
                        "Content-Length": "900",
                    },
                    chunks=[payload[100:300]],
                )
            )
            with self.assertRaises(dl.DownloadError):
                dl.download_model(out_dir, fetcher=fetcher, files=(spec,))
            self.assertFalse((out_dir / "NOTICE").exists())
            self.assertEqual(part_path.read_bytes(), payload[:300])

        # Subtest B: complete subrange (actual_size=300 != total=1000) fails validation
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            part_path = out_dir / "NOTICE.part"
            part_path.write_bytes(payload[:100])
            fetcher = _FakeFetcher(
                lambda r, t: _FakeResponse(
                    payload[100:300],
                    status=206,
                    headers={
                        "Content-Range": "bytes 100-299/1000",
                        "Content-Length": "200",
                    },
                )
            )
            with self.assertRaises(dl.DownloadError) as ctx:
                dl.download_model(out_dir, fetcher=fetcher, files=(spec,))
            self.assertIn("Size mismatch", str(ctx.exception))
            self.assertFalse((out_dir / "NOTICE").exists())
            self.assertFalse(part_path.exists())

        # Subtest C: mismatched Content-Length vs Content-Range length on 206
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            part_path = out_dir / "NOTICE.part"
            part_path.write_bytes(payload[:100])
            fetcher = _FakeFetcher(
                lambda r, t: _FakeResponse(
                    payload[100:200],
                    status=206,
                    headers={
                        "Content-Range": "bytes 100-999/1000",
                        "Content-Length": "100",
                    },
                )
            )
            with self.assertRaises(dl.DownloadError):
                dl.download_model(out_dir, fetcher=fetcher, files=(spec,))
            self.assertFalse((out_dir / "NOTICE").exists())
            self.assertFalse(part_path.exists())


class TestVerifyModelDir(unittest.TestCase):
    def test_missing_dir_or_file_instead_of_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "does-not-exist"
            self.assertTrue(dl.verify_model_dir(missing))
            not_a_dir = Path(tmp) / "plain.txt"
            not_a_dir.write_text("hi", encoding="utf-8")
            self.assertTrue(dl.verify_model_dir(not_a_dir))

    def test_valid_five_runtime_files_without_optional_license_notice(self) -> None:
        payloads, specs = _make_sample_specs()
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp)
            for spec in specs:
                if spec.required:
                    (model_dir / spec.local_name).write_bytes(payloads[spec.local_name])

            self.assertEqual(
                dl.verify_model_dir(model_dir, files=specs, require_optional=False),
                [],
            )
            errs = dl.verify_model_dir(model_dir, files=specs, require_optional=True)
            self.assertEqual(len(errs), 2)

    def test_detects_missing_zero_byte_wrong_size_bad_sha_and_bad_optional(self) -> None:
        payloads, specs = _make_sample_specs()
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp)
            for spec in specs:
                if spec.required:
                    (model_dir / spec.local_name).write_bytes(payloads[spec.local_name])

            # 0-byte file
            (model_dir / "tokens.txt").write_bytes(b"")
            self.assertTrue(
                any("Empty" in e for e in dl.verify_model_dir(model_dir, files=specs))
            )

            # Wrong size
            (model_dir / "tokens.txt").write_bytes(b"short")
            self.assertTrue(
                any(
                    "Size mismatch" in e
                    for e in dl.verify_model_dir(model_dir, files=specs)
                )
            )

            # Wrong SHA256 (same size)
            same_len_bad = b"Z" * len(payloads["tokens.txt"])
            (model_dir / "tokens.txt").write_bytes(same_len_bad)
            self.assertTrue(
                any(
                    "SHA256 mismatch" in e
                    for e in dl.verify_model_dir(
                        model_dir, verify_sha256=True, files=specs
                    )
                )
            )
            self.assertEqual(
                dl.verify_model_dir(model_dir, verify_sha256=False, files=specs),
                [],
            )

            # Restore tokens.txt, corrupt optional LICENSE on disk
            (model_dir / "tokens.txt").write_bytes(payloads["tokens.txt"])
            (model_dir / "LICENSE").write_bytes(b"corrupt")
            self.assertTrue(
                any("LICENSE" in e for e in dl.verify_model_dir(model_dir, files=specs))
            )

    def test_rejects_traversal_local_name(self) -> None:
        data = b"secret"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "outside_secret.txt").write_bytes(data)
            model_dir = root / "model"
            model_dir.mkdir()
            bad_spec = dl.ModelFileSpec(
                "secret.txt",
                "../outside_secret.txt",
                len(data),
                _sha256(data),
                True,
            )
            errs = dl.verify_model_dir(model_dir, files=(bad_spec,))
            self.assertTrue(errs)
            self.assertTrue(any("Unsafe local_name" in e for e in errs))


class TestCheckRemoteUrlsAndCli(unittest.TestCase):
    def test_check_remote_urls_uses_head_and_reports_errors(self) -> None:
        payloads, specs = _make_sample_specs()

        def head_handler(req: urllib.request.Request, timeout: float):
            self.assertEqual(req.get_method(), "HEAD")
            for spec in specs:
                if req.full_url.endswith("/" + spec.remote_path):
                    return _FakeResponse(
                        b"",
                        status=200,
                        headers={"Content-Length": str(spec.expected_size)},
                    )
            raise AssertionError(f"Unexpected URL {req.full_url}")

        res = dl.check_remote_urls(fetcher=_FakeFetcher(head_handler), files=specs)
        self.assertEqual(len(res), 7)
        for (_url, status, cl), spec in zip(res, specs):
            self.assertEqual(status, 200)
            self.assertEqual(cl, spec.expected_size)

        def fail_url(req: urllib.request.Request, timeout: float):
            raise urllib.error.URLError("offline")

        with self.assertRaises(dl.DownloadError):
            dl.check_remote_urls(fetcher=_FakeFetcher(fail_url), files=specs)

    def test_cli_verify_only_download_and_check_urls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            empty_dir = Path(tmp) / "empty"
            empty_dir.mkdir()
            stderr_buf = io.StringIO()
            with mock.patch("sys.stderr", new=stderr_buf):
                code = dl.main(
                    ["--verify-only", "--output-dir", str(empty_dir), "--quiet"]
                )
            self.assertEqual(code, 1)
            self.assertIn("Missing required model file", stderr_buf.getvalue())

        with mock.patch.object(
            dl,
            "check_remote_urls",
            return_value=[
                (
                    dl.build_resolve_url(
                        dl.DEFAULT_MODEL_REPO, dl.DEFAULT_REVISION, s.remote_path
                    ),
                    200,
                    s.expected_size,
                )
                for s in dl.DEFAULT_MODEL_FILES
            ],
        ):
            self.assertEqual(dl.main(["--check-urls", "--quiet"]), 0)

        stderr_buf = io.StringIO()
        with (
            mock.patch.object(
                dl,
                "check_remote_urls",
                side_effect=dl.DownloadError("network down"),
            ),
            mock.patch("sys.stderr", new=stderr_buf),
        ):
            self.assertEqual(dl.main(["--check-urls", "--quiet"]), 1)
        self.assertIn("network down", stderr_buf.getvalue())

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "dl"
            with (
                mock.patch.object(dl, "download_model", return_value={}),
                mock.patch.object(dl, "verify_model_dir", return_value=[]),
            ):
                self.assertEqual(
                    dl.main(["--output-dir", str(target), "--force", "--quiet"]),
                    0,
                )


class TestQualityAuditDownloaderFixes(unittest.TestCase):
    """Regression tests for R3 downloader fixes."""

    def test_default_revision_is_pinned_40_char_commit_sha(self) -> None:
        self.assertRegex(dl.DEFAULT_REVISION, r"^[0-9a-f]{40}$")
        self.assertNotEqual(dl.DEFAULT_REVISION, "main")

    def test_custom_repo_and_revision_accept_different_file_sizes_and_check_content_length(self) -> None:
        custom_payloads = {
            "onnx/config.json": b'{"sample_rate": 16000, "custom": true}',
            "onnx/tokens.txt": b"<blk> 0\nx 1\n",
            "onnx/encoder.int8.onnx": b"CUSTOM_ENC" * 50,
            "onnx/decoder.int8.onnx": b"CUSTOM_DEC" * 20,
            "onnx/joiner.int8.onnx": b"CUSTOM_JOI" * 10,
            "LICENSE": b"Custom License\n",
            "NOTICE": b"Custom Notice\n",
        }

        def handler(req: urllib.request.Request, timeout: float):
            for remote_path, body in custom_payloads.items():
                if req.full_url == dl.build_resolve_url("other/model", "v2", remote_path):
                    return _FakeResponse(
                        body,
                        status=200,
                        headers={"Content-Length": str(len(body))},
                    )
            raise AssertionError(f"Unexpected URL: {req.full_url}")

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "custom"
            fetcher = _FakeFetcher(handler)
            res = dl.download_model(
                out_dir,
                repo_id="other/model",
                revision="v2",
                fetcher=fetcher,
            )
            self.assertEqual(len(res), 7)
            self.assertEqual(
                (out_dir / "encoder.int8.onnx").read_bytes(),
                custom_payloads["onnx/encoder.int8.onnx"],
            )

        # Premature EOF against HTTP Content-Length still fails on custom repo/revision
        def truncated_handler(req: urllib.request.Request, timeout: float):
            return _FakeResponse(
                b"PARTIAL",
                status=200,
                headers={"Content-Length": "500"},
            )

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(dl.DownloadError):
                dl.download_model(
                    Path(tmp),
                    repo_id="other/model",
                    revision="v2",
                    fetcher=_FakeFetcher(truncated_handler),
                )

    def test_optional_file_http_failures_and_modified_optional_do_not_abort(self) -> None:
        payloads, specs = _make_sample_specs()
        spec_by_remote = {s.remote_path: payloads[s.local_name] for s in specs}

        def handler_missing_optional(req: urllib.request.Request, timeout: float):
            if req.full_url.endswith("/LICENSE"):
                raise urllib.error.HTTPError(
                    req.full_url, 404, "Not Found", hdrs=None, fp=io.BytesIO(b"")  # type: ignore[arg-type]
                )
            if req.full_url.endswith("/NOTICE"):
                modified = b"Modified notice text with different hash and size"
                return _FakeResponse(
                    modified,
                    status=200,
                    headers={"Content-Length": str(len(modified))},
                )
            for remote, body in spec_by_remote.items():
                if req.full_url.endswith("/" + remote):
                    return _FakeResponse(
                        body,
                        status=200,
                        headers={"Content-Length": str(len(body))},
                    )
            raise AssertionError(f"Unexpected URL: {req.full_url}")

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "opt_warn"
            with self.assertLogs(dl.logger, level="WARNING") as logs:
                res = dl.download_model(
                    out_dir,
                    fetcher=_FakeFetcher(handler_missing_optional),
                    files=specs,
                )
            self.assertIn("encoder.int8.onnx", res)
            self.assertNotIn("LICENSE", res)
            self.assertNotIn("NOTICE", res)
            self.assertTrue(any("LICENSE" in msg for msg in logs.output))
            self.assertTrue(any("NOTICE" in msg for msg in logs.output))

    def test_cli_download_hashes_each_file_at_most_once(self) -> None:
        payloads, specs = _make_sample_specs()
        spec_by_remote = {s.remote_path: payloads[s.local_name] for s in specs}

        def handler(req: urllib.request.Request, timeout: float):
            for remote, body in spec_by_remote.items():
                if req.full_url.endswith("/" + remote):
                    return _FakeResponse(
                        body,
                        status=200,
                        headers={"Content-Length": str(len(body))},
                    )
            raise AssertionError(f"Unexpected URL: {req.full_url}")

        hashed_names: list[str] = []
        orig_sha256 = dl.sha256_file

        def counting_sha256(path: Path, chunk_size: int = dl.DEFAULT_CHUNK_SIZE) -> str:
            hashed_names.append(Path(path).name.removesuffix(".part"))
            return orig_sha256(path, chunk_size=chunk_size)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "single_hash"
            with (
                mock.patch.object(dl, "files_for_source", return_value=specs),
                mock.patch.object(dl, "default_fetcher", side_effect=_FakeFetcher(handler)),
                mock.patch.object(dl, "sha256_file", side_effect=counting_sha256),
            ):
                rc = dl.main(["--output-dir", str(out_dir), "--quiet"])
            self.assertEqual(rc, 0)

        self.assertEqual(len(hashed_names), 7)
        self.assertEqual(len(set(hashed_names)), 7)

    def test_resolve_output_dir_ignores_blank_and_empty_values(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            env = {
                "HOME": str(tmp_path / "home"),
                "XDG_DATA_HOME": str(tmp_path / "xdg_data"),
                "IBUS_VOICE_MODEL_DIR": "",
            }
            expected_default = dl.default_model_dir(env=env)
            for blank in ("", "   ", "\t\n"):
                resolved = dl.resolve_output_dir(blank, env=env)
                self.assertEqual(resolved, expected_default)
                self.assertNotEqual(resolved, Path("."))

            # CLI --output-dir "" must not resolve to "."
            env_cli = os.environ.copy()
            env_cli["HOME"] = str(tmp_path / "home")
            env_cli["XDG_DATA_HOME"] = str(tmp_path / "xdg_data")
            env_cli.pop("IBUS_VOICE_MODEL_DIR", None)
            with mock.patch.dict(os.environ, env_cli, clear=True):
                with mock.patch.object(dl, "verify_model_dir", return_value=[]) as verify_spy:
                    rc = dl.main(["--verify-only", "--output-dir", "", "--quiet"])
            self.assertEqual(rc, 0)
            verify_spy.assert_called_once()
            self.assertEqual(verify_spy.call_args.args[0], expected_default)


@unittest.skipUnless(
    os.environ.get("VOICE_RUN_NETWORK_TESTS") == "1",
    "Set VOICE_RUN_NETWORK_TESTS=1 to verify live Hugging Face URLs",
)
class TestLiveHuggingFaceUrls(unittest.TestCase):
    def test_all_seven_huggingface_urls_return_200_with_expected_sizes(self) -> None:
        results = dl.check_remote_urls(timeout=20.0)
        self.assertEqual(len(results), len(dl.DEFAULT_MODEL_FILES))
        for spec, (url, status, content_length) in zip(
            dl.DEFAULT_MODEL_FILES, results
        ):
            with self.subTest(url=url):
                self.assertEqual(status, 200)
                self.assertEqual(content_length, spec.expected_size)


if __name__ == "__main__":
    unittest.main()
