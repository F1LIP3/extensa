#!/usr/bin/env python3
"""Offline unit & mock-integration tests for tools/bench_vs_nimblechonk.py (zero GPU, stdlib only)."""

from __future__ import annotations

import base64
import contextlib
import http.server
import io
import json
import math
import os
from pathlib import Path
import socketserver
import stat
import struct
import sys
import tempfile
import threading
import time
import unittest
import zlib

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import bench_vs_nimblechonk as bvn  # noqa: E402


# ---------------------------------------------------------------------------
# Reusable in-process mock OpenAI SSE server (simulates both Extensa & NimbleChonk)
# ---------------------------------------------------------------------------


class _MockServerState:
    def __init__(
        self,
        engine: str,
        *,
        prefill_delay_s: float = 0.005,
        token_delay_s: float = 0.001,
        spec_enabled: bool = True,
        emit_keepalive: bool = True,
        fail_in_stream: bool = False,
        disable_vision: bool = False,
    ) -> None:
        self.engine = engine
        self.prefill_delay_s = prefill_delay_s
        self.token_delay_s = token_delay_s
        self.spec_enabled = spec_enabled
        self.emit_keepalive = emit_keepalive
        self.fail_in_stream = fail_in_stream
        self.disable_vision = disable_vision
        self.lock = threading.Lock()
        self.requests_total = 0
        self.seen_prefix_tokens: List[List[str]] = []
        self.vision_seen: set[str] = set()
        self.vision_images_encoded = 0
        self.vision_cache_hits = 0
        self.vision_last_ms = 0.0
        self.spec_rounds = 0
        self.spec_drafted = 0
        self.spec_accepted = 0
        self.radix_hits = 0
        self.radix_misses = 0
        self.radix_tokens_saved = 0
        self.recent_requests: List[Dict[str, Any]] = []
        self.last_req: Dict[str, Any] = {}
        self.active_expert_slots = 1350


def _tokenize_simple(text: str) -> List[int]:
    # Deterministic stable word/punctuation IDs for offline tests.
    out: List[int] = []
    for tok in text.split():
        h = zlib.crc32(tok.encode("utf-8")) & 0xFFFF
        out.append(10 + h)
    return out or [10]


def _normalize_messages_for_prefix(messages: List[Dict[str, Any]]) -> Tuple[List[str], List[str]]:
    """Return (canonical_tokens, image_hashes) ignoring stripped reasoning and JSON key order."""
    tokens: List[str] = []
    img_hashes: List[str] = []
    for m in messages:
        role = str(m.get("role", ""))
        tokens.append(f"<{role}>")
        content = m.get("content")
        if isinstance(content, str):
            tokens.extend(content.split())
        elif isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "text":
                    tokens.extend(str(part.get("text", "")).split())
                elif part.get("type") == "image_url":
                    url = ""
                    iu = part.get("image_url")
                    if isinstance(iu, dict):
                        url = str(iu.get("url", ""))
                    elif isinstance(iu, str):
                        url = iu
                    if not url.startswith("data:image/png;base64,"):
                        raise ValueError("expected base64 PNG data URI")
                    raw = base64.b64decode(url.split(",", 1)[1])
                    if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
                        raise ValueError("invalid PNG signature in image_url")
                    img_h = f"img_{zlib.crc32(raw):08x}"
                    img_hashes.append(img_h)
                    tokens.extend([img_h] * 16)
        tcs = m.get("tool_calls")
        if isinstance(tcs, list):
            for tc in tcs:
                fn = tc.get("function") if isinstance(tc, dict) else None
                if isinstance(fn, dict):
                    name = str(fn.get("name", ""))
                    raw_args = str(fn.get("arguments", "{}"))
                    try:
                        canon_args = json.dumps(json.loads(raw_args), sort_keys=True, separators=(",", ":"))
                    except ValueError:
                        canon_args = raw_args
                    tokens.append(f"tool:{name}:{canon_args}")
    return tokens, img_hashes


class _ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _make_handler(state: _MockServerState) -> type[http.server.BaseHTTPRequestHandler]:
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:  # noqa: D401
            return

        def _send_json(self, code: int, obj: Dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                if state.engine == "extensa":
                    self._send_json(200, {"status": "ok", "model": "mock-mistral5"})
                else:
                    self._send_json(200, {"status": "ok", "state": "ready", "model": "mock-mistral5", "vision": not state.disable_vision})
                return
            if self.path == "/metrics":
                with state.lock:
                    avg_al = (
                        1.0 + state.spec_accepted / state.spec_rounds
                        if state.spec_rounds > 0
                        else 0.0
                    )
                    payload = {
                        "status": "awake",
                        "model": "mock-mistral5",
                        "cuda_healthy": True,
                        "max_ctx": 131072,
                        "active_expert_slots": state.active_expert_slots,
                        "requests_total": state.requests_total,
                        "expert_cache": {"decode_hit_rate_pct": 88.5},
                        "speculative": {
                            "enabled": state.spec_enabled,
                            "rounds": state.spec_rounds,
                            "drafted": state.spec_drafted,
                            "accepted": state.spec_accepted,
                            "avg_tokens_per_round": round(avg_al, 3),
                        },
                        "radix_prefix_cache": {
                            "hits": state.radix_hits,
                            "misses": state.radix_misses,
                            "tokens_saved": state.radix_tokens_saved,
                            "disk_mib": 0.0,
                        },
                        "kv_pager": {
                            "vram_kv_pages": 8,
                            "host_kv_pages": 4,
                            "nvme_kv_pages": 0,
                            "vram_idx_pages": 12,
                        },
                        "vision": {
                            "enabled": not state.disable_vision,
                            "device_mode": "gpu_borrowed",
                            "last_device": "gpu_borrowed",
                            "images_encoded": state.vision_images_encoded,
                            "cache_hits": state.vision_cache_hits,
                            "last_encode_ms": state.vision_last_ms,
                        },
                        "gpu": {"vram_phys_used_mib": 6800.0},
                        "recent_requests": state.recent_requests[-10:],
                    }
                self._send_json(200, payload)
                return
            if self.path in ("/api/stats", "/api/metrics"):
                with state.lock:
                    payload = {
                        "state": "ready",
                        "model": "mock-mistral5",
                        "last": state.last_req or {
                            "decode_tps": 0.0,
                            "prefill_tps": 0.0,
                            "prompt_tokens": 0,
                            "cached_tokens": 0,
                            "gen_tokens": 0,
                            "prefill_s": 0.0,
                            "gen_s": 0.0,
                            "cache_mode": "cold",
                            "finish_reason": "stop",
                        },
                        "totals": {"cached_tokens": state.radix_tokens_saved},
                        "tiers": {
                            "vram_slots": state.active_expert_slots,
                            "ram_slots": 8000,
                            "vram_hit_pct": 82.0,
                            "vram_used_gb": 6.9,
                        },
                        "cache": {"disk_used_mb": 0.0},
                        "vision": {
                            "enabled": not state.disable_vision,
                            "kernel": "avx2",
                            "encoded_total": state.vision_images_encoded,
                            "cache_entries": state.vision_cache_hits,
                            "last_ms": state.vision_last_ms,
                        },
                    }
                self._send_json(200, payload)
                return
            self._send_json(404, {"error": {"message": "not found"}})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length)
            try:
                body = json.loads(raw_body.decode("utf-8"))
            except ValueError:
                self._send_json(400, {"error": {"message": "invalid JSON"}})
                return

            if self.path in ("/v1/cache/clear", "/api/cache/clear"):
                with state.lock:
                    state.seen_prefix_tokens.clear()
                self._send_json(200, {"ok": True})
                return

            if self.path == "/v1/tokenize":
                if state.engine == "extensa":
                    # Mirror real src/server/openai_handlers.cpp: requires 'prompt', returns {'tokens', 'count'}.
                    if not isinstance(body.get("prompt"), str):
                        self._send_json(400, {"error": {"message": "tokenize requires 'prompt' (string)"}})
                        return
                    toks = _tokenize_simple(body["prompt"])
                    self._send_json(200, {"tokens": toks, "count": len(toks)})
                    return
                # Mirror real NimbleChonk: requires 'text', returns {'token_count', 'tokens'}.
                if not isinstance(body.get("text"), str):
                    self._send_json(400, {"error": {"message": "provide either 'text' or 'messages'"}})
                    return
                toks = _tokenize_simple(body["text"])
                self._send_json(200, {"token_count": len(toks), "tokens": toks})
                return

            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": {"message": "unknown route"}})
                return

            messages = body.get("messages") or []
            try:
                toks, img_hashes = _normalize_messages_for_prefix(messages)
            except ValueError as exc:
                self._send_json(400, {"error": {"message": str(exc)}})
                return
            if img_hashes and state.disable_vision:
                self._send_json(400, {"error": {"message": "no vision_encoder weights loaded"}})
                return

            max_tokens = int(body.get("max_tokens", 16))
            temp = float(body.get("temperature", 0.0))
            seed = int(body.get("seed", 42))
            include_usage = bool((body.get("stream_options") or {}).get("include_usage", True))

            # Prefix match against previous canonical token streams.
            with state.lock:
                best_match = 0
                for prev in state.seen_prefix_tokens:
                    m = 0
                    for a, b in zip(prev, toks):
                        if a == b:
                            m += 1
                        else:
                            break
                    if m > best_match:
                        best_match = m
                # Keep at least 1 uncached token so prefill > 0 when prompt grows.
                cached_tokens = min(best_match, max(0, len(toks) - 1))
                prompt_tokens = len(toks)
                if cached_tokens > 0:
                    state.radix_hits += 1
                    state.radix_tokens_saved += cached_tokens
                    cache_mode = "radix_hit"
                else:
                    state.radix_misses += 1
                    cache_mode = "cold"

                vis_ms = 0.0
                for ih in img_hashes:
                    if ih in state.vision_seen:
                        state.vision_cache_hits += 1
                        vis_ms = 0.05
                    else:
                        state.vision_seen.add(ih)
                        state.vision_images_encoded += 1
                        vis_ms = 12.5
                if img_hashes:
                    state.vision_last_ms = vis_ms

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            def send_sse(line: str) -> None:
                self.wfile.write(line.encode("utf-8"))
                self.wfile.flush()

            # NimbleChonk sends delta.role BEFORE prefill; Extensa sends it AFTER prefill.
            role_chunk = json.dumps(
                {
                    "id": "chatcmpl-mock",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                }
            )
            if state.engine == "nimblechonk":
                send_sse(f"data: {role_chunk}\n\n")

            if state.emit_keepalive:
                comment = ": prefilling 10/100\n\n" if state.engine == "nimblechonk" else ": keepalive\n\n"
                send_sse(comment)

            t_pf0 = time.perf_counter()
            if state.prefill_delay_s > 0.0:
                time.sleep(state.prefill_delay_s)
            t_pf_s = max(time.perf_counter() - t_pf0, 1e-6)

            if state.fail_in_stream:
                err_ev = json.dumps({"error": {"message": "synthetic stream failure", "type": "server_error"}})
                send_sse(f"data: {err_ev}\n\n")
                send_sse("data: [DONE]\n\n")
                return

            if state.engine == "extensa":
                send_sse(f"data: {role_chunk}\n\n")

            # Deterministic token vocabulary; varies by seed when temp > 0.
            vocab_words = [
                "alpha", "buffer", "cache", "delta", "epoch", "frame", "guard", "index",
                "journal", "kernel", "latch", "matrix", "nvme", "offset", "pager", "queue",
                "radix", "stride", "tensor", "uring", "vector", "window", "yield", "zero",
            ]
            t_gen0 = time.perf_counter()
            emitted_words: List[str] = []
            for ti in range(max_tokens):
                if ti > 0 and state.token_delay_s > 0.0:
                    time.sleep(state.token_delay_s)
                if temp > 0.0:
                    w = vocab_words[(ti * 5 + seed * 7) % len(vocab_words)]
                else:
                    w = vocab_words[(ti * 3 + (prompt_tokens % 5)) % len(vocab_words)]
                piece = w if ti == 0 else (" " + w)
                emitted_words.append(w)
                chunk = json.dumps(
                    {
                        "id": "chatcmpl-mock",
                        "object": "chat.completion.chunk",
                        "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                    }
                )
                send_sse(f"data: {chunk}\n\n")
            t_gen_s = max(time.perf_counter() - t_gen0, 1e-6)

            usage = {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": max_tokens,
                "total_tokens": prompt_tokens + max_tokens,
                "prompt_tokens_details": {"cached_tokens": cached_tokens},
                "completion_tokens_details": {"reasoning_tokens": 0},
            }

            if state.engine == "extensa":
                final_obj: Dict[str, Any] = {
                    "id": "chatcmpl-mock",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
                }
                if include_usage:
                    final_obj["usage"] = usage
                send_sse(f"data: {json.dumps(final_obj)}\n\n")
            else:
                end_obj = {
                    "id": "chatcmpl-mock",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
                }
                send_sse(f"data: {json.dumps(end_obj)}\n\n")
                if include_usage:
                    usage_obj = {
                        "id": "chatcmpl-mock",
                        "object": "chat.completion.chunk",
                        "choices": [],
                        "usage": usage,
                    }
                    send_sse(f"data: {json.dumps(usage_obj)}\n\n")
            send_sse("data: [DONE]\n\n")

            dec_tps = round(max_tokens / t_gen_s, 2)
            pf_tps = round(max(1, prompt_tokens - cached_tokens) / t_pf_s, 2)
            with state.lock:
                state.requests_total += 1
                state.seen_prefix_tokens.append(toks + ["<assistant>"] + emitted_words)
                if state.spec_enabled and max_tokens >= 2:
                    rounds = max(1, max_tokens // 3)
                    state.spec_rounds += rounds
                    state.spec_drafted += rounds * 4
                    state.spec_accepted += rounds * 2
                state.recent_requests.append(
                    {
                        "prompt_toks": prompt_tokens,
                        "cached_toks": cached_tokens,
                        "cache_mode": cache_mode,
                        "gen_toks": max_tokens,
                        "ttft_ms": round(t_pf_s * 1000.0, 2),
                        "decode_tps": dec_tps,
                    }
                )
                state.last_req = {
                    "decode_tps": dec_tps,
                    "prefill_tps": pf_tps,
                    "prompt_tokens": prompt_tokens,
                    "cached_tokens": cached_tokens,
                    "gen_tokens": max_tokens,
                    "prefill_s": round(t_pf_s, 4),
                    "gen_s": round(t_gen_s, 4),
                    "cache_mode": cache_mode,
                    "finish_reason": "length",
                }

    return Handler


class _RunningMockServer:
    def __init__(self, state: _MockServerState) -> None:
        self.state = state
        self.httpd = _ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(state))
        self.port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self) -> "_RunningMockServer":
        self.thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=2.0)


def _write_mock_cli_shim(shim_path: Path, engine: str, log_path: Path) -> None:
    """Create a standalone executable Python shim mimicking `extensa` or `nimblechonk` CLI."""
    script = f"""#!{sys.executable}
import json, signal, struct, sys, time
from pathlib import Path
sys.path.insert(0, {str(TOOLS_DIR)!r})
import test_bench_vs_nimblechonk as harness

LOG_PATH = Path({str(log_path)!r})
ENGINE = {engine!r}

def record_invocation(argv):
    with LOG_PATH.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps({{"engine": ENGINE, "argv": argv}}) + "\\n")

def main():
    argv = sys.argv[1:]
    record_invocation(argv)
    if not argv:
        sys.exit(2)
    cmd = argv[0]
    if cmd == "dump-logits":
        out = None
        dense_mode = "default"
        for i, a in enumerate(argv):
            if a == "--out" and i + 1 < len(argv):
                out = Path(argv[i + 1])
            elif a == "--dense-mode" and i + 1 < len(argv):
                dense_mode = argv[i + 1]
        assert out is not None
        vocab = 16
        rows = []
        for r in range(6):
            for v in range(vocab):
                base = 4.0 if v == (r % vocab) else 0.0
                delta = 0.0 if dense_mode == "hybrid" else (0.04 if v == ((r + 1) % vocab) else 0.0)
                rows.append(base + delta)
        out.write_bytes(struct.pack(f"={{len(rows)}}f", *rows))
        sys.exit(0)
    if cmd == "serve":
        port = 0
        disable_spec = ("--spec-draft-k" in argv and argv[argv.index("--spec-draft-k") + 1] == "0") or (
            "--mtp-spec" in argv and argv[argv.index("--mtp-spec") + 1] == "off"
        )
        for i, a in enumerate(argv):
            if a == "--port" and i + 1 < len(argv):
                port = int(argv[i + 1])
        state = harness._MockServerState(
            ENGINE,
            prefill_delay_s=0.004,
            token_delay_s=0.0005,
            spec_enabled=not disable_spec,
        )
        httpd = harness._ThreadingHTTPServer(("127.0.0.1", port), harness._make_handler(state))
        def on_sig(_s, _f):
            raise SystemExit(0)
        signal.signal(signal.SIGTERM, on_sig)
        signal.signal(signal.SIGINT, on_sig)
        try:
            httpd.serve_forever(poll_interval=0.05)
        except SystemExit:
            pass
        finally:
            httpd.server_close()
        sys.exit(0)
    sys.exit(2)

if __name__ == "__main__":
    main()
"""
    shim_path.write_text(script, encoding="utf-8")
    shim_path.chmod(shim_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


# ---------------------------------------------------------------------------
# Unit Tests
# ---------------------------------------------------------------------------


class TestStdlibPngGenerator(unittest.TestCase):
    def _verify_png(self, data: bytes, expected_w: int, expected_h: int) -> None:
        self.assertTrue(data.startswith(b"\x89PNG\r\n\x1a\n"))
        pos = 8
        chunks: List[Tuple[bytes, bytes]] = []
        while pos < len(data):
            length = struct.unpack(">I", data[pos : pos + 4])[0]
            ctype = data[pos + 4 : pos + 8]
            cdata = data[pos + 8 : pos + 8 + length]
            crc_read = struct.unpack(">I", data[pos + 8 + length : pos + 12 + length])[0]
            crc_calc = zlib.crc32(cdata, zlib.crc32(ctype)) & 0xFFFFFFFF
            self.assertEqual(crc_read, crc_calc, f"CRC mismatch on chunk {ctype!r}")
            chunks.append((ctype, cdata))
            pos += 12 + length
        self.assertEqual(pos, len(data))
        self.assertEqual(chunks[0][0], b"IHDR")
        self.assertEqual(chunks[-1][0], b"IEND")
        w, h, depth, ctype, comp, flt, inter = struct.unpack(">IIBBBBB", chunks[0][1])
        self.assertEqual((w, h, depth, ctype, comp, flt, inter), (expected_w, expected_h, 8, 2, 0, 0, 0))
        idat = b"".join(cd for ct, cd in chunks if ct == b"IDAT")
        raw = zlib.decompress(idat)
        stride = 1 + expected_w * 3
        self.assertEqual(len(raw), stride * expected_h)
        # Verify filter byte is 0 and image has rich non-uniform RGB colors.
        colors = set()
        for y in range(0, expected_h, max(1, expected_h // 40)):
            row_off = y * stride
            self.assertEqual(raw[row_off], 0)
            for x in range(0, expected_w, max(1, expected_w // 40)):
                px = row_off + 1 + x * 3
                colors.add((raw[px], raw[px + 1], raw[px + 2]))
        self.assertGreaterEqual(len(colors), 6, "PNG screenshot must contain rich visual texture")

    def test_png_resolutions_and_speed(self) -> None:
        for idx, (w, h) in enumerate(((560, 560), (1008, 1008))):
            t0 = time.perf_counter()
            png = bvn.generate_screenshot_png(w, h, variant=idx)
            elapsed = time.perf_counter() - t0
            self._verify_png(png, w, h)
            self.assertLess(elapsed, 2.0, f"{w}x{h} PNG generation too slow: {elapsed:.3f}s")

    def test_png_rejects_invalid_dims(self) -> None:
        with self.assertRaises(ValueError):
            bvn.generate_screenshot_png(0, 560)
        with self.assertRaises(ValueError):
            bvn.generate_screenshot_png(560, -1)


class TestProcfsAndTelemetry(unittest.TestCase):
    def test_proc_io_parse_and_diff(self) -> None:
        before = bvn.parse_proc_io_text(
            "rchar: 1000\nwchar: 500\nsyscr: 10\nsyscw: 5\n"
            "read_bytes: 4096\nwrite_bytes: 8192\ncancelled_write_bytes: 0\n"
        )
        after = bvn.parse_proc_io_text(
            "rchar: 2500\nwchar: 900\nsyscr: 18\nsyscw: 9\n"
            "read_bytes: 12288\nwrite_bytes: 8192\ncancelled_write_bytes: 0\n"
        )
        diff = bvn.diff_proc_io(before, after)
        self.assertEqual(diff["rchar"], 1500)
        self.assertEqual(diff["wchar"], 400)
        self.assertEqual(diff["read_bytes"], 8192)
        self.assertEqual(diff["write_bytes"], 0)
        self.assertIsNone(bvn.diff_proc_io(None, after))

    def test_meminfo_and_status_rss(self) -> None:
        mem = bvn.parse_proc_meminfo_text(
            "MemTotal:       32768000 kB\n"
            "MemFree:         2048000 kB\n"
            "MemAvailable:   20480000 kB\n"
            "SwapTotal:       8192000 kB\n"
            "SwapFree:        8191000 kB\n"
        )
        self.assertIsNotNone(mem)
        self.assertAlmostEqual(mem.mem_total_mib, 32000.0, places=1)
        self.assertAlmostEqual(mem.mem_available_mib, 20000.0, places=1)
        self.assertAlmostEqual(mem.swap_used_mib, 1000.0 / 1024.0, places=2)

        rss, hwm = bvn.parse_proc_status_rss_text("Name:\textensa\nVmHWM:\t 1024000 kB\nVmRSS:\t  512000 kB\n")
        self.assertAlmostEqual(rss, 500.0, places=1)
        self.assertAlmostEqual(hwm, 1000.0, places=1)

    def test_nvidia_smi_csv_float_temp_and_na(self) -> None:
        sample = bvn.parse_nvidia_smi_csv_line("6842, 8151, 47.78, 92.45, 2475, 14001")
        self.assertIsNotNone(sample)
        self.assertAlmostEqual(sample.vram_used_mib, 6842.0)
        self.assertAlmostEqual(sample.temp_c, 47.78)
        self.assertEqual(sample.sm_clock_mhz, 2475)
        na_sample = bvn.parse_nvidia_smi_csv_line("512, 8151, [N/A], N/A, ERR, 1000")
        self.assertIsNotNone(na_sample)
        self.assertIsNone(na_sample.temp_c)
        self.assertIsNone(na_sample.power_w)
        self.assertEqual(na_sample.mem_clock_mhz, 1000)

    def test_resource_window_tracks_peaks_and_deltas(self) -> None:
        gpu_seq = iter(
            [
                bvn.GpuSample(vram_used_mib=2000.0, vram_total_mib=8151.0, temp_c=50.0, power_w=30.0, source="mock"),
                bvn.GpuSample(vram_used_mib=7400.0, vram_total_mib=8151.0, temp_c=68.0, power_w=112.0, source="mock"),
                bvn.GpuSample(vram_used_mib=6900.0, vram_total_mib=8151.0, temp_c=62.0, power_w=85.0, source="mock"),
            ]
        )

        class FakeNvml:
            def sample(self) -> bvn.GpuSample:
                try:
                    return next(gpu_seq)
                except StopIteration:
                    return bvn.GpuSample(vram_used_mib=6900.0, vram_total_mib=8151.0, temp_c=62.0, power_w=85.0, source="mock")

        mem_seq = iter(
            [
                bvn.MemInfoSnapshot(32000.0, 24000.0, 8000.0, 8000.0, 0.0),
                bvn.MemInfoSnapshot(32000.0, 20500.0, 8000.0, 7990.0, 10.0),
                bvn.MemInfoSnapshot(32000.0, 21000.0, 8000.0, 7995.0, 5.0),
            ]
        )
        last_mem = [bvn.MemInfoSnapshot(32000.0, 21000.0, 8000.0, 7995.0, 5.0)]

        def read_mem() -> bvn.MemInfoSnapshot:
            try:
                v = next(mem_seq)
                last_mem[0] = v
                return v
            except StopIteration:
                return last_mem[0]

        io_calls = [
            bvn.ProcIoSnapshot(read_bytes=100, write_bytes=0),
            bvn.ProcIoSnapshot(read_bytes=4196, write_bytes=4096),
        ]
        io_idx = [0]

        def read_io(_pid: int) -> bvn.ProcIoSnapshot:
            v = io_calls[min(io_idx[0], len(io_calls) - 1)]
            io_idx[0] += 1
            return v

        with bvn.ResourceWindow(
            pid=99999,
            nvml=FakeNvml(),  # type: ignore[arg-type]
            interval_s=0.02,
            meminfo_reader=read_mem,
            io_reader=read_io,
            rss_reader=lambda _pid: (1200.0, 1800.0),
        ) as win:
            time.sleep(0.06)

        s = win.summary
        self.assertEqual(s.peak_vram_used_mib, 7400.0)
        self.assertEqual(s.peak_gpu_temp_c, 68.0)
        self.assertEqual(s.min_mem_available_mib, 20500.0)
        self.assertEqual(s.peak_swap_used_mib, 10.0)
        self.assertEqual(s.peak_rss_mib, 1800.0)
        self.assertEqual(s.proc_io_delta["write_bytes"], 4096)
        self.assertEqual(s.proc_io_delta["read_bytes"], 4096)


class TestSseStreamingFairness(unittest.TestCase):
    def test_ttft_ignores_early_role_chunk_and_keepalives(self) -> None:
        # Both engines sleep 45ms during prefill; NimbleChonk emits delta.role BEFORE prefill,
        # Extensa emits delta.role AFTER prefill. Client TTFT must measure >= 40ms for BOTH!
        for eng in ("extensa", "nimblechonk"):
            state = _MockServerState(eng, prefill_delay_s=0.045, token_delay_s=0.002, emit_keepalive=True)
            with _RunningMockServer(state) as srv:
                res = bvn.stream_chat_completion(
                    srv.url,
                    {
                        "messages": [{"role": "user", "content": "Measure fair TTFT."}],
                        "temperature": 0.0,
                        "max_tokens": 6,
                        "seed": 42,
                    },
                )
                self.assertGreaterEqual(res.ttft_ms, 38.0, f"{eng} TTFT was fooled by early role/keepalive")
                self.assertEqual(res.completion_tokens, 6)
                self.assertIsNotNone(res.tpot_ms)
                self.assertIsNotNone(res.client_decode_tps)
                self.assertGreater(res.client_decode_tps, 0.0)
                if eng == "nimblechonk":
                    self.assertIsNotNone(res.role_chunk_ms)
                    self.assertLess(res.role_chunk_ms, res.ttft_ms)

                # Single-token generation must return None for TPOT and client_decode_tps (N >= 2 guard).
                res1 = bvn.stream_chat_completion(
                    srv.url,
                    {
                        "messages": [{"role": "user", "content": "One token."}],
                        "temperature": 0.0,
                        "max_tokens": 1,
                    },
                )
                self.assertEqual(res1.completion_tokens, 1)
                self.assertIsNone(res1.tpot_ms)
                self.assertIsNone(res1.client_decode_tps)

    def test_sse_in_stream_error_raises(self) -> None:
        state = _MockServerState("extensa", prefill_delay_s=0.001, fail_in_stream=True)
        with _RunningMockServer(state) as srv:
            with self.assertRaises(RuntimeError):
                bvn.stream_chat_completion(
                    srv.url,
                    {"messages": [{"role": "user", "content": "trigger error"}], "max_tokens": 4},
                )


class TestKldMathAndMetricsHelpers(unittest.TestCase):
    def test_pure_python_kld_matches_analytic_formula(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            g = Path(tmp) / "gold.f32"
            c = Path(tmp) / "cand.f32"
            # Identical rows -> KLD == 0, top1 == 100%
            g.write_bytes(struct.pack("=12f", *([0.0] * 12)))
            res_same = bvn.compute_kld_f32_pure_python(g, g, vocab=6)
            self.assertEqual(res_same["kld"], 0.0)
            self.assertEqual(res_same["top1_pct"], 100.0)
            self.assertEqual(res_same["top5_pct"], 100.0)

            # Analytic two-row check matching tools/eval_kld.py self_test
            shifts = (0.1, 3.0)
            exact = [math.log((1.0 + 5.0 * math.exp(s)) / 6.0) - 5.0 * s / 6.0 for s in shifts]
            vals = [0.0, 0.1, 0.1, 0.1, 0.1, 0.1, 0.0, 3.0, 3.0, 3.0, 3.0, 3.0]
            c.write_bytes(struct.pack("=12f", *vals))
            res = bvn.compute_kld_f32_pure_python(g, c, vocab=6)
            self.assertAlmostEqual(res["kld"], sum(exact) / 2.0, places=6)
            self.assertAlmostEqual(res["max"], exact[1], places=6)
            self.assertAlmostEqual(res["p95"], exact[0] + 0.95 * (exact[1] - exact[0]), places=6)
            self.assertEqual(res["top5_pct"], 0.0)

    def test_abba_quad_cancels_linear_drift(self) -> None:
        # True advantage: A = 100, B = 110 (A - B = -10), plus linear thermal drift -2.0 per arm.
        # Arms: A1=100, B1=108, B2=106, A2=94 -> pairs (100, 108) -> -8 and (94, 106) -> -12; median = -10!
        summary = bvn.summarize_abba_quad([("A", 100.0), ("B", 108.0), ("B", 106.0), ("A", 94.0)])
        self.assertIsNotNone(summary)
        self.assertEqual(summary["n_pairs"], 2)
        self.assertAlmostEqual(summary["delta_a_minus_b_median"], -10.0, places=3)

    def test_agentic_plan_and_json_key_reorder(self) -> None:
        full_plan = bvn.build_agentic_turn_plan(50, quick=False)
        self.assertEqual(len(full_plan), 50)
        kinds = [t["kind"] for t in full_plan]
        self.assertEqual(kinds.count("last_turn_tool_rewrite"), 5)
        for req in ("unified_diff", "write_file_edit", "stripped_think", "reordered_tool_args"):
            self.assertIn(req, kinds)

        quick_plan = bvn.build_agentic_turn_plan(50, quick=True)
        self.assertEqual(len(quick_plan), 8)
        for req in ("unified_diff", "write_file_edit", "stripped_think", "reordered_tool_args", "last_turn_tool_rewrite"):
            self.assertIn(req, [t["kind"] for t in quick_plan])

        raw = '{"path":"src/a.hpp","content":"int x;","mode":"atomic"}'
        reordered = bvn.reorder_json_object_keys(raw, rotate_by=1)
        self.assertNotEqual(raw, reordered)
        self.assertEqual(json.loads(raw), json.loads(reordered))
        self.assertEqual(bvn.reorder_json_object_keys("{truncated"), "{truncated")

        # Truncated/invalid streamed tool_calls must be filtered cleanly so replay never HTTP-400s.
        sanitized = bvn.sanitize_streamed_tool_calls(
            [
                {"id": "c1", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"a.hpp"}'}},
                {"id": "c2", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"cut'}},
                {"id": "c3", "type": "function", "function": {"name": "write_file", "arguments": "[1,2,3]"}},
                {"id": "c4", "type": "function", "function": {"name": "", "arguments": "{}"}},
            ]
        )
        self.assertEqual(len(sanitized), 1)
        self.assertEqual(sanitized[0]["id"], "c1")

    def test_nvml_probe_zero_gpu_fallback(self) -> None:
        probe = bvn.NvmlProbe(allow_nvml=False, allow_smi=False)
        self.assertIsNone(probe.sample())
        self.assertIsNone(probe.gpu_name())
        probe.close()

    def test_tokenize_via_api_matches_both_server_schemas(self) -> None:
        for eng in ("extensa", "nimblechonk"):
            with _RunningMockServer(_MockServerState(eng)) as srv:
                res = bvn.tokenize_via_api(srv.url, "hello world from extensa")
                self.assertIsNotNone(res)
                self.assertEqual(res["token_count"], 4)
                self.assertEqual(len(res["tokens"]), 4)

    def test_greedy_parity_fallback_without_token_ids_does_not_report_zero(self) -> None:
        r1 = bvn.SseRequestResult(
            1.0, 0.1, 0.05, 2.0, 500.0, 320.0, 100.0, 10, 0, 32, 0, 0.0, 32, None, "length", "abc def", "", []
        )
        r2 = bvn.SseRequestResult(
            1.0, 0.1, 0.05, 2.0, 500.0, 320.0, 100.0, 10, 0, 32, 0, 0.0, 32, None, "length", "abc xyz", "", []
        )
        cmp_none = bvn._compare_greedy_parity(r1, r2, None, None, 32)
        self.assertFalse(cmp_none["passed"])
        self.assertIsNone(cmp_none["matched_tokens"])
        self.assertEqual(cmp_none["first_char_diff"], 4)
        cmp_tok = bvn._compare_greedy_parity(r1, r2, [1, 2, 3], [1, 2, 9], 3)
        self.assertEqual(cmp_tok["matched_tokens"], 2)
        self.assertEqual(cmp_tok["first_token_diff"], 2)

    def test_unseen_code_corpus_unique_slices(self) -> None:
        corpus = bvn.generate_unseen_code_corpus(15000)
        self.assertGreaterEqual(len(corpus), 15000)
        s1, s2 = corpus[:5000], corpus[5000:10000]
        self.assertNotEqual(s1, s2)
        self.assertIn("Module 00000", s1)
        self.assertNotIn("Module 00000", s2)

    def test_cli_flags_and_repack_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            m5_dir = Path(tmp) / "m5"
            m5_dir.mkdir()
            (m5_dir / "config.json").write_text(json.dumps({"model_type": "mistral5", "vocab_size": 262144}))
            (m5_dir / "model-00001.safetensors").write_bytes(b"0" * 1024)
            self.assertEqual(bvn.detect_model_arch_and_vocab(str(m5_dir)), ("mistral5", 262144))
            audit = bvn.inspect_repack_artifacts(str(m5_dir))
            self.assertEqual(audit["repack_bytes"], 0)
            self.assertEqual(audit["safetensors_bytes"], 1024)

            nc_dir = Path(tmp) / "nc"
            nc_dir.mkdir()
            (nc_dir / "experts2.ncx").write_bytes(b"x" * 4096)
            nc_audit = bvn.inspect_repack_artifacts(str(nc_dir))
            self.assertEqual(nc_audit["repack_bytes"], 4096)

            cfg = bvn.BenchConfig(
                engine="both",
                extensa_bin="/fake/extensa",
                nimblechonk_bin="/fake/nc",
                model=str(m5_dir),
                nimblechonk_model=str(nc_dir),
                dflash="/fake/df2",
                dfly2="/fake/dfly2",
                extensa_env={"EXTENSA_TEST_FLAG": "1"},
            )
            os.environ["EXTENSA_LEAK_GUARD"] = "bad"
            try:
                cmd_e, env_e = bvn.build_serve_command("extensa", cfg, 9001, Path(tmp), ctx=16384, disable_spec=True)
            finally:
                os.environ.pop("EXTENSA_LEAK_GUARD", None)
            self.assertIn("--spec-draft-k", cmd_e)
            self.assertIn("--no-mtp", cmd_e)
            self.assertNotIn("--dflash", cmd_e)
            self.assertIn("--expert-profile", cmd_e)
            self.assertIn("--min-p", cmd_e)
            self.assertNotIn("EXTENSA_LEAK_GUARD", env_e)
            self.assertEqual(env_e.get("EXTENSA_TEST_FLAG"), "1")

            cmd_nc, _ = bvn.build_serve_command("nimblechonk", cfg, 9002, Path(tmp), ctx=16384, disable_spec=True)
            self.assertIn("--usage", cmd_nc)
            self.assertIn("--no-disk-spillover", cmd_nc)
            self.assertIn("--offline", cmd_nc)
            self.assertIn("--mtp-spec", cmd_nc)
            self.assertEqual(cmd_nc[cmd_nc.index("--dflash") + 1], "off")

    def test_suite_spec_parsing(self) -> None:
        self.assertEqual(bvn.parse_suites_spec("all"), (1, 2, 3, 4, 5, 6, 7))
        self.assertEqual(bvn.parse_suites_spec("1, 3, 6, 3"), (1, 3, 6))
        with self.assertRaises(ValueError):
            bvn.parse_suites_spec("8")
        with self.assertRaises(ValueError):
            bvn.parse_suites_spec("foo")


class TestEndToEndOfflineSuites(unittest.TestCase):
    def test_all_seven_suites_both_engines_quick_with_mock_shims(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test-bvn-e2e-") as tmp:
            tmp_p = Path(tmp)
            model_ext = tmp_p / "hf_m5"
            model_ext.mkdir()
            (model_ext / "config.json").write_text(json.dumps({"model_type": "mistral5", "vocab_size": 16}))
            (model_ext / "model.safetensors").write_bytes(b"s" * 2048)

            model_nc = tmp_p / "nc_m5"
            model_nc.mkdir()
            (model_nc / "config.json").write_text(json.dumps({"model_type": "mistral5", "vocab_size": 16}))
            (model_nc / "experts2.ncx").write_bytes(b"r" * 8192)

            inv_log = tmp_p / "invocations.jsonl"
            shim_ext = tmp_p / "mock_extensa.py"
            shim_nc = tmp_p / "mock_nimblechonk.py"
            _write_mock_cli_shim(shim_ext, "extensa", inv_log)
            _write_mock_cli_shim(shim_nc, "nimblechonk", inv_log)

            json_out = tmp_p / "out" / "receipt.json"
            md_out = tmp_p / "out" / "receipt.md"

            with contextlib.redirect_stdout(io.StringIO()):
                rc = bvn.main(
                    [
                        "--engine", "both",
                        "--extensa-bin", str(shim_ext),
                        "--nimblechonk-bin", str(shim_nc),
                        "--model", str(model_ext),
                        "--nimblechonk-model", str(model_nc),
                        "--dflash", "/fake/tlwu-dflash2",
                        "--dfly2", "/fake/sharar-dfly2",
                        "--suites", "1,2,3,4,5,6,7",
                        "--quick",
                        "--no-gpu-wait",
                        "--json-out", str(json_out),
                        "--md-out", str(md_out),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertTrue(json_out.is_file())
            self.assertTrue(md_out.is_file())

            report = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(report["mode"], "quick")
            self.assertEqual(report["engines"], ["extensa", "nimblechonk"])
            self.assertTrue(report["summary_verdict"]["all_passed"])

            suites = report["suites"]
            for num in range(1, 8):
                self.assertIn(f"suite_{num}", suites)

            # Suite 1: cold pass-1 & warm median for all 3 workloads on both engines
            for eng in ("extensa", "nimblechonk"):
                w = suites["suite_1"][eng]["workloads"]
                self.assertEqual(set(w.keys()), {"math", "code", "text"})
                self.assertGreater(w["code"]["cold_pass_1"]["client_decode_tps"], 0.0)
                self.assertGreater(w["code"]["warm_client_decode_tps_median"], 0.0)

            # Suite 2: interleaved ABBA with both T=1.0 min_p and T=0 greedy
            s2 = suites["suite_2"]
            self.assertEqual(s2["interleaved"], "ABBA")
            self.assertEqual([a["abba_label"] for a in s2["arms"]], ["A", "B", "B", "A"])
            self.assertIn("t1_minp", s2["paired_abba"])
            self.assertIn("t0_greedy", s2["paired_abba"])

            # Suite 3: agentic coding replay exercises all edge cases with positive prefix cache hit
            s3_ext = suites["suite_3"]["extensa"]
            self.assertEqual(s3_ext["total_turns"], 8)
            self.assertGreater(s3_ext["aggregate"]["warm_prefix_hit_pct"], 0.0)
            self.assertGreaterEqual(s3_ext["edge_cases_exercised"]["stripped_think_turns"], 1)
            self.assertGreaterEqual(s3_ext["edge_cases_exercised"]["reordered_tool_arg_turns"], 1)
            self.assertGreaterEqual(s3_ext["edge_cases_exercised"]["last_turn_tool_rewrites"], 1)

            # Suite 4: Extensa used dfly2 drafter and recorded cold + repeat decode
            s4_ext = suites["suite_4"]["extensa"]
            self.assertEqual(s4_ext["drafter"], "dfly2")
            self.assertEqual(len(s4_ext["points"]), 2)
            self.assertGreater(s4_ext["points"][0]["repeat_prefix_hit_pct"], 0.0)

            # Suite 5: 560x560 & 1008x1008 PNGs, repeat LRU hit >= 1 (Extensa) / encoded_delta == 0 (NimbleChonk), 0 slots lost
            s5_ext = suites["suite_5"]["extensa"]
            self.assertEqual([c["resolution"] for c in s5_ext["cases"]], ["560x560", "1008x1008"])
            for case in s5_ext["cases"]:
                self.assertEqual(case["status"], "ok")
                self.assertEqual(case["permanent_vram_slots_lost"], 0)
                self.assertGreaterEqual(case["repeat_turn_2"]["vision_lru_hit_delta"], 1)
                self.assertTrue(case["repeat_turn_2"]["vision_cache_hit_observed"])
            s5_nc = suites["suite_5"]["nimblechonk"]
            for case in s5_nc["cases"]:
                self.assertEqual(case["status"], "ok")
                self.assertEqual(case["repeat_turn_2"]["vision_encoded_delta"], 0)
                self.assertTrue(case["repeat_turn_2"]["vision_cache_hit_observed"])

            # Suite 6: KLD <= 0.025, greedy parity passed (including DFly2 arm), stochastic sanity passed
            s6_ext = suites["suite_6"]["extensa"]
            self.assertTrue(s6_ext["passed"])
            self.assertLessEqual(s6_ext["kld_receipts"]["gate_26"]["kld"], 0.025)
            self.assertTrue(s6_ext["greedy_parity"]["passed"])
            self.assertEqual(s6_ext["greedy_parity"]["baseline_spec_rounds"], 0)
            self.assertGreater(s6_ext["greedy_parity"]["spec_rounds"], 0)
            self.assertIn("dfly2_greedy_parity", s6_ext)
            self.assertTrue(s6_ext["dfly2_greedy_parity"]["passed"])
            self.assertTrue(s6_ext["stochastic_min_p_sanity"]["passed"])
            self.assertGreaterEqual(s6_ext["stochastic_min_p_sanity"]["distinct_outputs"], 2)

            # Suite 7: Zero-repack verified on Extensa raw HF dir, False on NimbleChonk .ncx dir
            self.assertTrue(suites["suite_7"]["extensa"]["zero_repack_verified"])
            self.assertEqual(suites["suite_7"]["extensa"]["offline_repack_bytes"], 0)
            self.assertFalse(suites["suite_7"]["nimblechonk"]["zero_repack_verified"])
            self.assertEqual(suites["suite_7"]["nimblechonk"]["offline_repack_bytes"], 8192)

            # Verify CLI invocations: Suite 4 used --dflash /fake/sharar-dfly2 and Suite 6 baseline used --spec-draft-k 0 --no-mtp --vram-headroom 320
            invocations = [json.loads(line) for line in inv_log.read_text(encoding="utf-8").splitlines() if line.strip()]
            ext_serve_argvs = [inv["argv"] for inv in invocations if inv["engine"] == "extensa" and inv["argv"][0] == "serve"]
            self.assertTrue(any("--dflash" in a and "/fake/sharar-dfly2" in a for a in ext_serve_argvs))
            self.assertTrue(
                any(
                    "--spec-draft-k" in a
                    and "--no-mtp" in a
                    and "--vram-headroom" in a
                    and "--dflash" not in a
                    for a in ext_serve_argvs
                )
            )

            # Verify Markdown report includes all 7 sections
            md = md_out.read_text(encoding="utf-8")
            for num in range(1, 8):
                self.assertIn(f"## Suite {num}", md)
            self.assertIn("**Overall Verdict:** PASS", md)
            self.assertEqual(len(bvn._ACTIVE_PROCS), 0)


if __name__ == "__main__":
    unittest.main()
