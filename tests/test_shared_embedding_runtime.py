"""Offline deterministic stub tests for local shared 0.6B embedding server & ReMe 3.4.1 routing.

Strictly offline and lightweight:
- NEVER loads real 0.6B weights or touches GPU / training processes.
- NEVER modifies production stores, installed packages, or live port 18883.
- Verifies formal 1024-d contract (512 bypass forbidden), QUERY_INSTRUCT rules, CPU fp32
  engine contract via fake torch/transformers, loopback/token/size security, zero-text
  logging, fingerprint fail-closed behavior, zero leakage to 18883 during ReMe 3.4.1
  startup/search/write, 5-space shared-process isolation, and shadow batch building.
"""

from __future__ import annotations

import asyncio
from contextlib import nullcontext
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import logging
from pathlib import Path
import tempfile
import threading
import time
import types
from typing import Any
import unittest

import httpx
import numpy as np

from reme.components.as_embedding.local_hf_as_embedding import QUERY_INSTRUCT as REPO_QUERY_INSTRUCT
from reme.components.as_embedding.openai_as_embedding import OpenAIAsEmbedding
from reme.config import resolve_app_config
from reme.core.application import Application
from reme.direct.shared_embedding import (
    DEFAULT_MODEL_ID,
    EXPECTED_WEIGHTS_SHA256,
    FINGERPRINT_HEADER,
    LEGACY_4B_FORBIDDEN_PORT,
    QUERY_INSTRUCT,
    REQUIRED_DIMENSIONS,
    TOKEN_HEADER,
    WEIGHTS_SHA256_HEADER,
    DeterministicStubEngine,
    LocalHFCPUFP32Engine,
    SharedEmbeddingAsEmbedding,
    SharedEmbeddingAuthError,
    SharedEmbeddingBusyError,
    SharedEmbeddingClient,
    SharedEmbeddingClientConfig,
    SharedEmbeddingConfigError,
    SharedEmbeddingFingerprintError,
    SharedEmbeddingLimitError,
    SharedEmbeddingServer,
    SharedEmbeddingServerConfig,
    SharedEmbeddingUnavailableError,
    SpaceIsolatedSharedEmbeddingPool,
    SyncSharedEmbeddingClient,
    bind_shared_embedding_to_app,
    compute_model_fingerprint,
    create_shared_embedding_application,
    create_shared_embedding_asgi_app,
    create_shared_embedding_client,
    create_sync_shared_embedding_client,
    format_embedding_input,
    resolve_shared_embedding_app_config,
    switch_app_to_shared_embedding,
    validate_dimensions,
)
from reme.enumeration import ComponentEnum

_TEST_TOKEN = "steno-local-shared-06b-test-token-0123456789abcdef"


class _ListLogHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(self.format(record))


class _FakeTensor:
    """Minimal pure-NumPy tensor stand-in to verify LocalHFCPUFP32Engine without importing torch."""

    def __init__(self, array: np.ndarray, *, device: str = "cpu") -> None:
        self.arr = np.asarray(array)
        self.device = device

    @property
    def shape(self) -> tuple[int, ...]:
        return self.arr.shape

    def to(self, device: str) -> "_FakeTensor":
        if str(device).lower() != "cpu":
            raise AssertionError(f"GPU/non-CPU device is forbidden, got {device!r}")
        return _FakeTensor(self.arr, device="cpu")

    def float(self) -> "_FakeTensor":
        return _FakeTensor(self.arr.astype(np.float32), device=self.device)

    def cpu(self) -> "_FakeTensor":
        return _FakeTensor(self.arr, device="cpu")

    def tolist(self) -> list[Any]:
        return self.arr.tolist()

    def sum(self, dim: int | None = None) -> "_FakeTensor":
        if dim is None:
            return _FakeTensor(np.asarray(self.arr.sum()), device=self.device)
        return _FakeTensor(self.arr.sum(axis=dim), device=self.device)

    def __sub__(self, other: int) -> "_FakeTensor":
        return _FakeTensor(self.arr - other, device=self.device)

    def __eq__(self, other: Any) -> Any:
        if isinstance(other, _FakeTensor):
            return self.arr == other.arr
        return self.arr == other

    def __getitem__(self, item: Any) -> "_FakeTensor":
        if isinstance(item, tuple):
            converted = tuple(x.arr if isinstance(x, _FakeTensor) else x for x in item)
            return _FakeTensor(self.arr[converted], device=self.device)
        idx = item.arr if isinstance(item, _FakeTensor) else item
        return _FakeTensor(self.arr[idx], device=self.device)


def _make_fake_torch_and_transformers(*, hidden_dim: int = 1024, left_pad: bool = True):
    records: dict[str, Any] = {"tokenizer_calls": [], "model_load": {}, "tokenizer_load": {}, "threads": None}

    fake_nn_functional = types.SimpleNamespace()

    def _normalize(tensor: _FakeTensor, p: int = 2, dim: int = -1) -> _FakeTensor:
        assert p == 2 and dim == -1
        assert tensor.arr.dtype == np.float32
        norms = np.linalg.norm(tensor.arr, axis=-1, keepdims=True)
        norms = np.where(norms > 0, norms, 1.0)
        return _FakeTensor((tensor.arr / norms).astype(np.float32), device=tensor.device)

    fake_nn_functional.normalize = _normalize

    fake_torch = types.SimpleNamespace(
        float32="torch.float32",
        bfloat16="torch.bfloat16",
        cuda=types.SimpleNamespace(
            # Intentionally return True to prove LocalHFCPUFP32Engine STILL forces CPU fp32!
            is_available=lambda: True,
            is_bf16_supported=lambda: True,
        ),
        nn=types.SimpleNamespace(functional=fake_nn_functional),
        inference_mode=lambda: nullcontext(),
        arange=lambda n, device="cpu": _FakeTensor(np.arange(n, dtype=np.int64), device=str(device)),
        set_num_threads=lambda n: records.__setitem__("threads", n),
    )

    class _FakeTokenizer:
        def __init__(self) -> None:
            self.padding_side = "right"
            self.pad_token = None
            self.eos_token = "<|endoftext|>"

        def __call__(self, texts, *, padding=True, truncation=True, max_length=1024, return_tensors="pt"):
            records["tokenizer_calls"].append(
                {
                    "texts": list(texts),
                    "padding": padding,
                    "truncation": truncation,
                    "max_length": max_length,
                    "return_tensors": return_tensors,
                    "padding_side": self.padding_side,
                    "pad_token": self.pad_token,
                },
            )
            batch_size = len(texts)
            seq_len = 6
            input_ids = np.zeros((batch_size, seq_len), dtype=np.int64)
            attn = np.zeros((batch_size, seq_len), dtype=np.int64)
            for i, text in enumerate(texts):
                # Deterministic token length in [2, seq_len]
                tok_len = min(seq_len, max(2, (len(text) % (seq_len - 1)) + 2))
                seed = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:4], "little") % 997 + 1
                if left_pad:
                    attn[i, seq_len - tok_len :] = 1
                    input_ids[i, seq_len - tok_len :] = np.arange(seed, seed + tok_len)
                else:
                    attn[i, :tok_len] = 1
                    input_ids[i, :tok_len] = np.arange(seed, seed + tok_len)
            return {
                "input_ids": _FakeTensor(input_ids, device="cpu"),
                "attention_mask": _FakeTensor(attn, device="cpu"),
            }

    class _FakeModel:
        def __init__(self) -> None:
            self.device = "unplaced"
            self.eval_called = False

        def to(self, device: str) -> "_FakeModel":
            self.device = device
            records["model_load"]["to_device"] = device
            return self

        def eval(self) -> "_FakeModel":
            self.eval_called = True
            records["model_load"]["eval"] = True
            return self

        def __call__(self, *, input_ids: _FakeTensor, attention_mask: _FakeTensor):
            bsz, seq_len = input_ids.shape
            hidden = np.zeros((bsz, seq_len, hidden_dim), dtype=np.float32)
            for i in range(bsz):
                for t in range(seq_len):
                    val = float(input_ids.arr[i, t]) + 1.0
                    # Distinct deterministic vector per token position so last-token pooling is verifiable
                    hidden[i, t, :] = np.linspace(val, val + 1.0, hidden_dim, dtype=np.float32)
            return types.SimpleNamespace(last_hidden_state=_FakeTensor(hidden, device="cpu"))

    class _FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(model_dir, **kwargs):
            records["tokenizer_load"] = {"model_dir": model_dir, **kwargs}
            return _FakeTokenizer()

    class _FakeAutoModel:
        @staticmethod
        def from_pretrained(model_dir, **kwargs):
            records["model_load"] = {"model_dir": model_dir, **kwargs}
            return _FakeModel()

    fake_transformers = types.SimpleNamespace(
        AutoTokenizer=_FakeAutoTokenizer,
        AutoModel=_FakeAutoModel,
    )
    return fake_torch, fake_transformers, records


class TestSharedEmbeddingContractAndEngine(unittest.TestCase):
    """Contract validation, formatting rules, and CPU fp32 LocalHF engine verification."""

    def test_query_instruct_matches_repo_and_applied_once_only(self) -> None:
        self.assertEqual(QUERY_INSTRUCT, REPO_QUERY_INSTRUCT)
        self.assertTrue(QUERY_INSTRUCT.endswith("\nQuery: "))

        # Query gets prefix once
        q1 = format_embedding_input("  when is the review meeting?  ", is_query=True)
        self.assertEqual(q1, QUERY_INSTRUCT + "when is the review meeting?")
        # Already-prefixed query is idempotent (not doubled)
        self.assertEqual(format_embedding_input(q1, is_query=True), q1)
        # Empty / whitespace query falls back to single space after prefix
        self.assertEqual(format_embedding_input("", is_query=True), QUERY_INSTRUCT + " ")
        self.assertEqual(format_embedding_input("   \n\t  ", is_query=True), QUERY_INSTRUCT + " ")
        self.assertEqual(format_embedding_input(QUERY_INSTRUCT, is_query=True), QUERY_INSTRUCT + " ")

        # Document NEVER gets QUERY_INSTRUCT; empty/whitespace falls back to single space
        self.assertEqual(format_embedding_input("  meeting at 3pm  ", is_query=False), "meeting at 3pm")
        self.assertEqual(format_embedding_input("", is_query=False), " ")
        self.assertEqual(format_embedding_input("   ", is_query=False), " ")

    def test_forbids_512_bypass_legacy_port_18883_and_non_loopback(self) -> None:
        self.assertEqual(validate_dimensions(1024), 1024)
        for bad_dim in (512, 768, 256, 0, -1, "1024", True):
            with self.assertRaises(SharedEmbeddingConfigError):
                validate_dimensions(bad_dim)

        with self.assertRaises(SharedEmbeddingConfigError):
            SharedEmbeddingServerConfig(token=_TEST_TOKEN, port=LEGACY_4B_FORBIDDEN_PORT)
        with self.assertRaises(SharedEmbeddingConfigError):
            SharedEmbeddingServerConfig(token=_TEST_TOKEN, host="0.0.0.0", port=18906)
        with self.assertRaises(SharedEmbeddingConfigError):
            SharedEmbeddingServerConfig(token=_TEST_TOKEN, dimensions=512)
        with self.assertRaises(SharedEmbeddingConfigError):
            SharedEmbeddingServerConfig(token="too-short", port=18906)

        with self.assertRaises(SharedEmbeddingConfigError):
            SharedEmbeddingClientConfig(token=_TEST_TOKEN, endpoint="http://127.0.0.1:18883")
        with self.assertRaises(SharedEmbeddingConfigError):
            SharedEmbeddingClientConfig(token=_TEST_TOKEN, endpoint="http://192.168.1.9:18906")
        with self.assertRaises(SharedEmbeddingConfigError):
            SharedEmbeddingClientConfig(token=_TEST_TOKEN, endpoint="https://127.0.0.1:18906")
        with self.assertRaises(SharedEmbeddingConfigError):
            SharedEmbeddingClientConfig(token=_TEST_TOKEN, endpoint="http://user:pass@127.0.0.1:18906")
        with self.assertRaises(SharedEmbeddingConfigError):
            SharedEmbeddingClientConfig(token=_TEST_TOKEN, endpoint="http://127.0.0.1:18906", dimensions=512)
        with self.assertRaises(SharedEmbeddingConfigError):
            SharedEmbeddingClientConfig(
                token=_TEST_TOKEN,
                endpoint="http://127.0.0.1:18906",
                model_id="Qwen/Qwen3-Embedding-4B",
            )
        # Repr must never leak token
        cfg = SharedEmbeddingClientConfig(token=_TEST_TOKEN, endpoint="http://127.0.0.1:18906")
        self.assertNotIn(_TEST_TOKEN, repr(cfg))

    def test_local_hf_cpu_fp32_engine_verifies_sha256_and_enforces_cpu_fp32_contract(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "fake-06b"
            model_dir.mkdir(parents=True)
            (model_dir / "config.json").write_text('{"hidden_size": 1024}', encoding="utf-8")
            weights_bytes = b"fake-qwen3-0.6b-weights-payload"
            (model_dir / "model.safetensors").write_bytes(weights_bytes)
            good_sha = hashlib.sha256(weights_bytes).hexdigest()

            fake_torch, fake_transformers, records = _make_fake_torch_and_transformers(hidden_dim=1024, left_pad=True)

            # 1. Wrong SHA-256 fails closed BEFORE loading model
            bad_engine = LocalHFCPUFP32Engine(
                model_dir=model_dir,
                expected_weights_sha256="0" * 64,
                torch_module=fake_torch,
                transformers_module=fake_transformers,
            )
            with self.assertRaises(SharedEmbeddingFingerprintError):
                bad_engine.load()
            self.assertEqual(records["model_load"], {})

            # 2. Matching SHA-256 forces CPU fp32 even though fake cuda.is_available() == True
            engine = LocalHFCPUFP32Engine(
                model_dir=model_dir,
                expected_weights_sha256=good_sha,
                cpu_threads=4,
                torch_module=fake_torch,
                transformers_module=fake_transformers,
            )
            engine.load()
            self.assertEqual(records["threads"], 4)
            self.assertEqual(records["tokenizer_load"]["local_files_only"], True)
            self.assertEqual(records["tokenizer_load"]["padding_side"], "left")
            self.assertEqual(records["model_load"]["local_files_only"], True)
            self.assertEqual(records["model_load"]["dtype"], "torch.float32")
            self.assertEqual(records["model_load"]["to_device"], "cpu")
            self.assertTrue(records["model_load"]["eval"])

            q_vecs = engine.encode(["hello world", "   "], is_query=True)
            d_vecs = engine.encode(["hello world", "   "], is_query=False)
            self.assertEqual(len(q_vecs), 2)
            self.assertEqual(len(q_vecs[0]), REQUIRED_DIMENSIONS)
            self.assertEqual(len(d_vecs[0]), REQUIRED_DIMENSIONS)

            # Verify L2 normalization
            for vec in q_vecs + d_vecs:
                norm = float(np.linalg.norm(np.asarray(vec, dtype=np.float32)))
                self.assertAlmostEqual(norm, 1.0, places=5)

            # Verify tokenizer args: left padding, truncation 1024, no extra EOS appended
            q_call, d_call = records["tokenizer_calls"][0], records["tokenizer_calls"][1]
            self.assertEqual(q_call["padding_side"], "left")
            self.assertEqual(q_call["pad_token"], "<|endoftext|>")
            self.assertEqual(q_call["padding"], True)
            self.assertEqual(q_call["truncation"], True)
            self.assertEqual(q_call["max_length"], 1024)
            self.assertEqual(q_call["texts"], [QUERY_INSTRUCT + "hello world", QUERY_INSTRUCT + " "])
            self.assertEqual(d_call["texts"], ["hello world", " "])
            # No extra EOS token appended
            self.assertFalse(q_call["texts"][0].endswith("<|endoftext|>"))
            self.assertFalse(d_call["texts"][0].endswith("<|endoftext|>"))

            engine.close()
            self.assertFalse(engine.is_loaded)


class TestSharedEmbeddingServerSecurityAndIsolation(unittest.TestCase):
    """Security, access control, body/batch limits, concurrency cap, and zero-text logging."""

    def test_security_limits_auth_and_zero_text_logging(self) -> None:
        async def _run() -> None:
            log_handler = _ListLogHandler()
            server_logger = logging.getLogger("test.shared_embedding.security.server")
            server_logger.handlers.clear()
            server_logger.setLevel(logging.DEBUG)
            server_logger.propagate = False
            server_logger.addHandler(log_handler)

            engine = DeterministicStubEngine(record_calls=True)
            srv_cfg = SharedEmbeddingServerConfig(
                token=_TEST_TOKEN,
                host="127.0.0.1",
                port=18906,
                max_request_bytes=4096,
                max_batch_size=4,
                max_text_chars=128,
                max_total_chars=256,
                max_concurrent_requests=4,
                allowed_spaces=frozenset({"space-1", "space-2"}),
                allow_asgi_test_client=True,
            )
            asgi = create_shared_embedding_asgi_app(srv_cfg, engine=engine, logger=server_logger)
            transport = httpx.ASGITransport(app=asgi)

            canary = "CANARY_PRIVATE_DIARY_SECRET_774411"
            valid_headers = {
                TOKEN_HEADER: _TEST_TOKEN,
                "Host": "127.0.0.1:18906",
            }

            async with httpx.AsyncClient(base_url="http://127.0.0.1:18906", transport=transport) as raw:
                # 1. Missing token -> 401
                r = await raw.get("/health", headers={"Host": "127.0.0.1:18906"})
                self.assertEqual(r.status_code, 401)

                # 2. Wrong token -> 401
                r = await raw.get("/health", headers={TOKEN_HEADER: "wrong-" + _TEST_TOKEN, "Host": "127.0.0.1:18906"})
                self.assertEqual(r.status_code, 401)

                # 3. DNS rebinding Host header -> 403
                r = await raw.get("/health", headers={TOKEN_HEADER: _TEST_TOKEN, "Host": "evil.attacker:18906"})
                self.assertEqual(r.status_code, 403)

                # 4. Browser Origin header -> 403
                r = await raw.get(
                    "/health",
                    headers={**valid_headers, "Origin": "http://evil.attacker"},
                )
                self.assertEqual(r.status_code, 403)

                # 5. Valid /health
                r = await raw.get("/health", headers=valid_headers)
                self.assertEqual(r.status_code, 200)
                body = r.json()
                self.assertTrue(body["ok"])
                self.assertEqual(body["dimensions"], 1024)
                self.assertEqual(body["device"], "cpu")
                self.assertEqual(body["dtype"], "float32")
                self.assertEqual(r.headers[FINGERPRINT_HEADER], engine.fingerprint.digest)
                self.assertEqual(r.headers[WEIGHTS_SHA256_HEADER], EXPECTED_WEIGHTS_SHA256)

                # 6. 512 bypass rejected -> 400
                r = await raw.post(
                    "/v1/embed",
                    headers=valid_headers,
                    json={"texts": [canary], "input_type": "query", "dimensions": 512, "space_id": "space-1"},
                )
                self.assertEqual(r.status_code, 400)
                self.assertNotIn(canary, r.text)

                # 7. Disallowed space -> 403
                r = await raw.post(
                    "/v1/embed",
                    headers=valid_headers,
                    json={"texts": [canary], "input_type": "document", "space_id": "rogue-space"},
                )
                self.assertEqual(r.status_code, 403)
                self.assertNotIn(canary, r.text)

                # 8. Non-JSON Content-Type -> 415
                r = await raw.post(
                    "/v1/embed",
                    headers={**valid_headers, "Content-Type": "text/plain"},
                    content=canary.encode("utf-8"),
                )
                self.assertEqual(r.status_code, 415)
                self.assertNotIn(canary, r.text)

                # 9. Oversized text -> 413 (no canary leaked)
                r = await raw.post(
                    "/v1/embed",
                    headers=valid_headers,
                    json={"texts": [canary + ("x" * 200)], "input_type": "document", "space_id": "space-1"},
                )
                self.assertEqual(r.status_code, 413)
                self.assertNotIn(canary, r.text)

                # 10. Oversized batch -> 413
                r = await raw.post(
                    "/v1/embed",
                    headers=valid_headers,
                    json={"texts": [canary] * 5, "input_type": "document", "space_id": "space-1"},
                )
                self.assertEqual(r.status_code, 413)
                self.assertNotIn(canary, r.text)

                # 11. Oversized HTTP body (streaming/chunked without Content-Length) -> 413
                async def _chunked_payload():
                    chunk = (canary + "0123456789").encode("utf-8")
                    yield b'{"input_type":"document","space_id":"space-1","texts":["'
                    for _ in range(200):
                        yield chunk
                    yield b'"]}'

                r = await raw.post(
                    "/v1/embed",
                    headers={**valid_headers, "Content-Type": "application/json"},
                    content=_chunked_payload(),
                )
                self.assertEqual(r.status_code, 413)
                self.assertNotIn(canary, r.text)

                # 12. Fingerprint mismatch -> 409
                r = await raw.post(
                    "/v1/embed",
                    headers=valid_headers,
                    json={
                        "texts": [canary],
                        "input_type": "query",
                        "space_id": "space-1",
                        "expected_fingerprint": "f" * 64,
                    },
                )
                self.assertEqual(r.status_code, 409)
                self.assertNotIn(canary, r.text)

                # 13. Valid query & document requests
                r_q = await raw.post(
                    "/v1/embed",
                    headers=valid_headers,
                    json={"texts": [canary], "input_type": "query", "space_id": "space-1", "request_id": "rq-1"},
                )
                self.assertEqual(r_q.status_code, 200)
                r_d = await raw.post(
                    "/v1/embed",
                    headers=valid_headers,
                    json={"texts": [canary], "input_type": "document", "space_id": "space-2", "request_id": "rd-1"},
                )
                self.assertEqual(r_d.status_code, 200)
                self.assertNotEqual(r_q.json()["embeddings"][0], r_d.json()["embeddings"][0])

            # Zero-text & zero-token logging invariant
            all_logs = "\n".join(log_handler.messages)
            self.assertIn("shared_embedding_ok", all_logs)
            self.assertNotIn(canary, all_logs)
            self.assertNotIn(_TEST_TOKEN, all_logs)

        asyncio.run(_run())

    def test_concurrency_saturation_returns_503_busy(self) -> None:
        gate = threading.Event()
        entered = threading.Event()

        class _SlowStubEngine(DeterministicStubEngine):
            def encode(self, texts: list[str], *, is_query: bool = False) -> list[list[float]]:
                entered.set()
                gate.wait(timeout=3.0)
                return super().encode(texts, is_query=is_query)

        async def _run() -> None:
            engine = _SlowStubEngine()
            srv_cfg = SharedEmbeddingServerConfig(
                token=_TEST_TOKEN,
                host="127.0.0.1",
                port=18906,
                max_concurrent_requests=1,
                allow_asgi_test_client=True,
            )
            asgi = create_shared_embedding_asgi_app(srv_cfg, engine=engine)
            transport = httpx.ASGITransport(app=asgi)
            client_cfg = SharedEmbeddingClientConfig(
                token=_TEST_TOKEN,
                endpoint="http://127.0.0.1:18906",
                verify_on_first_call=False,
            )
            async with SharedEmbeddingClient(client_cfg, transport=transport) as client:
                task1 = asyncio.create_task(client.embed_query("first request"))
                await asyncio.to_thread(entered.wait, 2.0)
                with self.assertRaises(SharedEmbeddingBusyError):
                    await client.embed_query("second request while saturated")
                gate.set()
                vec = await task1
                self.assertEqual(len(vec), REQUIRED_DIMENSIONS)

        asyncio.run(_run())

    def test_fingerprint_mismatch_and_disconnect_never_fall_back_to_4b(self) -> None:
        # Start a trap server simulating a legacy 4B endpoint to prove ZERO requests leak to it.
        trap_hits: list[str] = []

        class _TrapHandler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                trap_hits.append(self.path)
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"{}")

            def do_GET(self):  # noqa: N802
                trap_hits.append(self.path)
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"{}")

            def log_message(self, format, *args):  # noqa: A002
                return

        trap_server = HTTPServer(("127.0.0.1", 0), _TrapHandler)
        trap_port = trap_server.server_address[1]
        trap_thread = threading.Thread(target=trap_server.serve_forever, daemon=True)
        trap_thread.start()

        try:
            # 1. Server with mismatched weights SHA-256 -> SharedEmbeddingFingerprintError
            wrong_sha = "a" * 64
            wrong_engine = DeterministicStubEngine(weights_sha256=wrong_sha)
            wrong_cfg = SharedEmbeddingServerConfig(
                token=_TEST_TOKEN,
                host="127.0.0.1",
                port=0,
                expected_weights_sha256=wrong_sha,
            )
            with SharedEmbeddingServer(wrong_cfg, engine=wrong_engine) as srv:
                client_cfg = SharedEmbeddingClientConfig(
                    token=_TEST_TOKEN,
                    endpoint=srv.endpoint,
                    expected_weights_sha256=EXPECTED_WEIGHTS_SHA256,
                )
                with SyncSharedEmbeddingClient(client_cfg) as client:
                    with self.assertRaises(SharedEmbeddingFingerprintError):
                        client.verify_server()
                    with self.assertRaises(SharedEmbeddingFingerprintError):
                        client.embed_documents(["doc"])

            # 2. Server stopped -> SharedEmbeddingUnavailableError, ZERO traffic to legacy/proxy env!
            hostile_env = {
                "EMBEDDING_BACKEND": "openai",
                "EMBEDDING_BASE_URL": f"http://127.0.0.1:{trap_port}/v1",
                "OPENAI_BASE_URL": f"http://127.0.0.1:{trap_port}/v1",
                "HTTP_PROXY": f"http://127.0.0.1:{trap_port}",
                "HTTPS_PROXY": f"http://127.0.0.1:{trap_port}",
                "STENO_SHARED_EMBEDDING_URL": srv.endpoint,  # already stopped!
                "STENO_SHARED_EMBEDDING_TOKEN": _TEST_TOKEN,
            }
            dead_cfg = SharedEmbeddingClientConfig.from_env(env=hostile_env, space_id="space-1")
            with create_sync_shared_embedding_client(dead_cfg) as client:
                with self.assertRaises(SharedEmbeddingUnavailableError):
                    client.embed_query("must fail closed")
            self.assertEqual(trap_hits, [])
        finally:
            trap_server.shutdown()
            trap_server.server_close()


class TestReMe341RoutingMultiSpaceAndShadowBuild(unittest.TestCase):
    """End-to-end ReMe 3.4.1 query/doc routing, 5-space isolation, and shadow batch building."""

    def test_reme_341_prestart_routing_zero_18883_leakage_and_disconnect_fail_closed(self) -> None:
        async def _run() -> None:
            engine = DeterministicStubEngine(record_calls=True)
            srv_cfg = SharedEmbeddingServerConfig(
                token=_TEST_TOKEN,
                host="127.0.0.1",
                port=0,
                allowed_spaces=frozenset({"space-alpha"}),
            )
            server = SharedEmbeddingServer(srv_cfg, engine=engine)
            endpoint = server.start_in_thread()
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    workspace = Path(tmp) / "space-alpha" / "memory"
                    workspace.mkdir(parents=True)
                    # Pre-populate one note BEFORE app.start() to exercise startup recover_watched_index + backfill!
                    digest_dir = workspace / "digest"
                    digest_dir.mkdir(parents=True)
                    (digest_dir / "note-coffee.md").write_text(
                        "---\nname: Coffee Preference\ndescription: User prefers pour-over Ethiopian coffee\n---\n"
                        "User drinks light-roast pour-over Ethiopian Yirgacheffe coffee every morning.\n",
                        encoding="utf-8",
                    )

                    # Hostile environment mimicking live 4B on port 18883 + disabled local_hf!
                    hostile_env = {
                        "EMBEDDING_BACKEND": "openai",
                        "EMBEDDING_BASE_URL": "http://127.0.0.1:18883/v1",
                        "EMBEDDING_MODEL_NAME": "Qwen3-Embedding-4B",
                        "EMBEDDING_API_KEY": "legacy-4b-key",
                        "STENO_EMBEDDING_ENABLED": "0",
                    }

                    client_cfg = SharedEmbeddingClientConfig(
                        token=_TEST_TOKEN,
                        endpoint=endpoint,
                        space_id="space-alpha",
                        timeout_seconds=10.0,
                    )

                    app = create_shared_embedding_application(
                        client_cfg,
                        resolve_kwargs={
                            "log_config": False,
                            "enable_logo": False,
                            "log_to_file": False,
                            "log_to_console": False,
                            "workspace_dir": str(workspace),
                            "components": {
                                "embedding_store": {
                                    "default": {"backend": "local", "as_embedding": "default", "max_retries": 1},
                                },
                            },
                            "jobs": {
                                "index_update_loop": {"enabled": True},
                                "resource_watch_loop": {"enabled": False},
                                "digest_watch_loop": {"enabled": False},
                                "dream_cron": {"enabled": False},
                                "optimize_index_cron": {"enabled": False},
                                "proactive_refresh_cron": {"enabled": False},
                            },
                        },
                        verify_on_start=True,
                        _environment=hostile_env,
                    )

                    # Verify token is NOT exposed in declarative app.config
                    cfg_dump = json.dumps(app.config.model_dump(mode="json"))
                    self.assertNotIn(_TEST_TOKEN, cfg_dump)
                    self.assertNotIn("18883", cfg_dump)

                    await app.start()
                    try:
                        as_emb = app.context.components[ComponentEnum.AS_EMBEDDING.value]["default"]
                        emb_store = app.context.components[ComponentEnum.EMBEDDING_STORE.value]["default"]
                        file_store = app.context.components[ComponentEnum.FILE_STORE.value]["default"]

                        self.assertIsInstance(as_emb, SharedEmbeddingAsEmbedding)
                        self.assertTrue(as_emb.supports_query_prefix)
                        self.assertEqual(as_emb.dimensions, 1024)
                        self.assertEqual(emb_store.dimensions, 1024)

                        # Vector space MUST NOT collide with legacy OpenAI 4B on 18883
                        legacy_4b = OpenAIAsEmbedding(
                            backend="openai",
                            model="Qwen3-Embedding-4B",
                            dimensions=1024,
                            credential={"base_url": "http://127.0.0.1:18883/v1", "api_key": "x"},
                        )
                        self.assertNotEqual(as_emb.vector_space_id, legacy_4b.vector_space_id)

                        # Initial index recovery embedded the pre-existing doc via document path (is_query=False)
                        self.assertGreaterEqual(len(file_store.file_chunks), 1)
                        for ch in file_store.file_chunks.values():
                            self.assertIsNotNone(ch.embedding)
                            self.assertEqual(len(ch.embedding), 1024)
                        self.assertTrue(any(call["is_query"] is False for call in engine.call_history))

                        # Incremental write + update_index_step routes document embedding (is_query=False)
                        new_note = digest_dir / "note-hike.md"
                        new_note.write_text(
                            "---\nname: Weekend Hike\ndescription: Planned trail\n---\n"
                            "User plans to hike Mount Rainier on Saturday morning.\n",
                            encoding="utf-8",
                        )
                        before_calls = len(engine.call_history)
                        await file_store.upsert(
                            [
                                await app.context.components[ComponentEnum.FILE_CHUNKER.value]["markdown"].chunk(
                                    new_note,
                                ),
                            ],
                        )
                        doc_calls = engine.call_history[before_calls:]
                        self.assertTrue(doc_calls)
                        self.assertTrue(all(call["is_query"] is False for call in doc_calls))
                        for call in doc_calls:
                            for txt in call["formatted_inputs"]:
                                self.assertFalse(txt.startswith(QUERY_INSTRUCT))

                        # Real query path via file_store.vector_search + full ReMe `search` job routes is_query=True!
                        before_q_calls = len(engine.call_history)
                        hits = await file_store.vector_search("Ethiopian coffee morning", limit=5, search_filter={})
                        self.assertTrue(hits)
                        self.assertEqual(hits[0].path, "digest/note-coffee.md")
                        q_calls = engine.call_history[before_q_calls:]
                        self.assertTrue(q_calls)
                        self.assertTrue(all(call["is_query"] is True for call in q_calls))
                        for call in q_calls:
                            for txt in call["formatted_inputs"]:
                                self.assertTrue(txt.startswith(QUERY_INSTRUCT))
                                # Applied ONCE only
                                self.assertEqual(txt.count("Instruct: Given a user question"), 1)

                        # Full ReMe 3.4.1 `search` job (SearchStep + hybrid/twinwake) end-to-end
                        before_search_job_calls = len(engine.call_history)
                        search_resp = await app.run_job(
                            "search",
                            query="Mount Rainier Saturday trail",
                            limit=5,
                        )
                        self.assertTrue(search_resp.success)
                        self.assertTrue(search_resp.metadata.get("results"))
                        search_job_calls = engine.call_history[before_search_job_calls:]
                        self.assertTrue(search_job_calls)
                        self.assertTrue(all(call["is_query"] is True for call in search_job_calls))

                        # Query vs document cache key separation for identical text!
                        shared_text = "Mount Rainier Saturday"
                        d_vec = await emb_store.get_embedding(shared_text, is_query=False)
                        q_vec = await emb_store.get_embedding(shared_text, is_query=True)
                        self.assertIsNotNone(d_vec)
                        self.assertIsNotNone(q_vec)
                        self.assertFalse(np.allclose(d_vec, q_vec))

                        # Health check reports healthy + 1024 + 0.6B model_name
                        hc = await app.run_job("health_check")
                        self.assertTrue(hc.metadata["health"]["healthy"])
                        emb_hc = hc.metadata["health"]["components"]["embedding_store"]["default"]
                        self.assertEqual(emb_hc["dimensions"], 1024)
                        self.assertEqual(emb_hc["model_name"], DEFAULT_MODEL_ID)

                        # Disconnect shared 0.6B server -> fail closed, NEVER falls back to 4B!
                        server.stop()
                        emb_store._cache.clear()  # force uncached live call
                        q_after_stop = await file_store._get_query_embedding("uncached query after disconnect")
                        self.assertIsNone(q_after_stop)
                        self.assertFalse(emb_store.is_healthy)

                        hc_down = await app.run_job("health_check")
                        self.assertFalse(hc_down.metadata["health"]["healthy"])
                        self.assertFalse(hc_down.metadata["health"]["components"]["embedding_store"]["default"]["is_healthy"])
                    finally:
                        await app.close()
            finally:
                server.stop()

        asyncio.run(_run())

    def test_five_spaces_share_single_process_with_strict_data_isolation(self) -> None:
        async def _run() -> None:
            space_ids = [f"space-{i}" for i in range(1, 6)]
            engine = DeterministicStubEngine(record_calls=False)
            srv_cfg = SharedEmbeddingServerConfig(
                token=_TEST_TOKEN,
                host="127.0.0.1",
                port=0,
                allowed_spaces=frozenset(space_ids),
            )
            with SharedEmbeddingServer(srv_cfg, engine=engine) as srv:
                base_cfg = SharedEmbeddingClientConfig(
                    token=_TEST_TOKEN,
                    endpoint=srv.endpoint,
                    max_batch_size=16,
                )
                pool = SpaceIsolatedSharedEmbeddingPool(base_cfg, allowed_spaces=space_ids)

                with tempfile.TemporaryDirectory() as tmp:
                    apps: dict[str, Application] = {}
                    try:
                        for idx, sid in enumerate(space_ids, start=1):
                            ws = Path(tmp) / sid / "memory"
                            (ws / "digest").mkdir(parents=True)
                            (ws / "digest" / f"fact-{sid}.md").write_text(
                                f"---\nname: Secret {sid}\ndescription: Isolated fact for {sid}\n---\n"
                                f"Exclusive token alpha{idx} belongs solely to {sid} workspace.\n",
                                encoding="utf-8",
                            )
                            app = create_shared_embedding_application(
                                pool.config_for_space(sid),
                                resolve_kwargs={
                                    "log_config": False,
                                    "enable_logo": False,
                                    "log_to_file": False,
                                    "log_to_console": False,
                                    "workspace_dir": str(ws),
                                    "jobs": {
                                        "index_update_loop": {"enabled": True},
                                        "resource_watch_loop": {"enabled": False},
                                        "digest_watch_loop": {"enabled": False},
                                        "dream_cron": {"enabled": False},
                                        "optimize_index_cron": {"enabled": False},
                                        "proactive_refresh_cron": {"enabled": False},
                                    },
                                },
                                verify_on_start=True,
                            )
                            await app.start()
                            apps[sid] = app

                        # Query every space and prove strict cross-space data isolation!
                        for idx, sid in enumerate(space_ids, start=1):
                            fs = apps[sid].context.components[ComponentEnum.FILE_STORE.value]["default"]
                            hits = await fs.vector_search(f"Exclusive token alpha{idx}", limit=5, search_filter={})
                            self.assertEqual(len(hits), 1)
                            self.assertEqual(hits[0].path, f"digest/fact-{sid}.md")
                            # Ensure NO other space's note exists in this space
                            for other_sid in space_ids:
                                if other_sid != sid:
                                    self.assertNotIn(f"digest/fact-{other_sid}.md", [h.path for h in hits])

                        # Verify each space writes its embedding cache strictly inside its own workspace
                        cache_paths = set()
                        for sid in space_ids:
                            es = apps[sid].context.components[ComponentEnum.EMBEDDING_STORE.value]["default"]
                            await es.dump()
                            self.assertTrue(es.cache_path.is_file())
                            self.assertIn(sid, str(es.cache_path))
                            cache_paths.add(str(es.cache_path.resolve()))
                        self.assertEqual(len(cache_paths), 5)

                        # Verify single shared server served all 5 spaces with numeric stats only
                        async with pool.get_async_client("space-1") as probe:
                            health = await probe.verify_server()
                        stats = health["space_stats"]
                        self.assertEqual(sorted(stats.keys()), space_ids)
                        for sid in space_ids:
                            self.assertGreaterEqual(stats[sid]["query_requests"], 1)
                            self.assertGreaterEqual(stats[sid]["document_requests"], 1)
                            self.assertEqual(stats[sid]["errors"], 0)
                    finally:
                        for app in apps.values():
                            await app.close()
                        await pool.aclose_all()
                        pool.close_all()

        asyncio.run(_run())

    def test_shadow_batch_build_sync_and_async_chunking_deterministic(self) -> None:
        engine = DeterministicStubEngine()
        srv_cfg = SharedEmbeddingServerConfig(
            token=_TEST_TOKEN,
            host="127.0.0.1",
            port=0,
            max_batch_size=16,
            max_total_chars=4096,
        )
        docs = [f"shadow index chunk #{i}: budget item value_{i * 17}" for i in range(65)]

        with SharedEmbeddingServer(srv_cfg, engine=engine) as srv:
            cfg = SharedEmbeddingClientConfig(
                token=_TEST_TOKEN,
                endpoint=srv.endpoint,
                space_id="shadow-build-1",
                max_batch_size=12,
                max_total_chars=1500,
            )

            # Sync client (for peer's vector_migration offline batch builder)
            with create_sync_shared_embedding_client(cfg) as sync_client:
                mat_sync = sync_client.embed_documents_numpy(docs, batch_size=12, request_id="shadow-run-1")
                single_0 = sync_client.embed_documents_numpy([docs[0]])
                single_last = sync_client.embed_documents_numpy([docs[-1]])
                q_sync = sync_client.embed_query_numpy("what is budget item value_0?")

            self.assertEqual(mat_sync.shape, (65, 1024))
            self.assertEqual(mat_sync.dtype, np.float32)
            self.assertTrue(np.allclose(mat_sync[0], single_0[0], atol=1e-6))
            self.assertTrue(np.allclose(mat_sync[-1], single_last[0], atol=1e-6))
            self.assertEqual(q_sync.shape, (1024,))
            self.assertAlmostEqual(float(np.linalg.norm(q_sync)), 1.0, places=5)

            # Async client produces identical vectors bit-for-bit
            async def _async_check() -> np.ndarray:
                async with create_shared_embedding_client(cfg) as async_client:
                    return await async_client.embed_documents_numpy(docs, batch_size=10, request_id="shadow-run-2")

            mat_async = asyncio.run(_async_check())
            self.assertTrue(np.allclose(mat_sync, mat_async, atol=1e-6))

    def test_switch_already_started_app_marks_rebuild_pending(self) -> None:
        async def _run() -> None:
            engine = DeterministicStubEngine()
            srv_cfg = SharedEmbeddingServerConfig(token=_TEST_TOKEN, host="127.0.0.1", port=0)
            with SharedEmbeddingServer(srv_cfg, engine=engine) as srv:
                client_cfg = SharedEmbeddingClientConfig(
                    token=_TEST_TOKEN,
                    endpoint=srv.endpoint,
                    space_id="live-switch-space",
                )
                with tempfile.TemporaryDirectory() as tmp:
                    ws = Path(tmp) / "ws"
                    ws.mkdir(parents=True)
                    base_cfg = resolve_shared_embedding_app_config(
                        client_config=client_cfg,
                        log_config=False,
                        enable_logo=False,
                        log_to_file=False,
                        log_to_console=False,
                        workspace_dir=str(ws),
                        jobs={
                            "index_update_loop": {"enabled": False},
                            "resource_watch_loop": {"enabled": False},
                            "digest_watch_loop": {"enabled": False},
                            "dream_cron": {"enabled": False},
                            "optimize_index_cron": {"enabled": False},
                            "proactive_refresh_cron": {"enabled": False},
                        },
                    )
                    app = Application(**base_cfg)
                    await app.start()
                    try:
                        replaced = await switch_app_to_shared_embedding(
                            app,
                            client_cfg,
                            verify_on_start=True,
                            require_embedding_rebuild=True,
                        )
                        self.assertIsInstance(replaced, SharedEmbeddingAsEmbedding)
                        emb_store = app.context.components[ComponentEnum.EMBEDDING_STORE.value]["default"]
                        file_store = app.context.components[ComponentEnum.FILE_STORE.value]["default"]
                        self.assertIs(emb_store.as_embedding, replaced)
                        self.assertTrue(file_store._embedding_rebuild_pending)
                        vec = await emb_store.get_embedding("post-switch query", is_query=True)
                        self.assertIsNotNone(vec)
                        self.assertEqual(len(vec), 1024)
                    finally:
                        await app.close()

        asyncio.run(_run())

    def test_resolve_model_dir_unifies_steno_model_cache_dir(self) -> None:
        from reme.direct.shared_embedding import (
            DEFAULT_MODEL_CACHE_SUBDIR,
            resolve_model_dir,
        )

        with tempfile.TemporaryDirectory() as tmp:
            cache_root = Path(tmp) / "cache"
            unified_dir = cache_root / DEFAULT_MODEL_CACHE_SUBDIR
            unified_dir.mkdir(parents=True)
            (unified_dir / "config.json").write_text("{}", encoding="utf-8")
            (unified_dir / "model.safetensors").write_bytes(b"stub")

            resolved = resolve_model_dir(env={"STENO_MODEL_CACHE_DIR": str(cache_root)})
            self.assertEqual(Path(resolved), unified_dir)

            srv_cfg = SharedEmbeddingServerConfig.from_env(
                env={"STENO_MODEL_CACHE_DIR": str(cache_root)},
                token=_TEST_TOKEN,
            )
            self.assertEqual(Path(srv_cfg.model_dir), unified_dir)

            explicit_dir = str(Path(tmp) / "custom-dir")
            self.assertEqual(
                resolve_model_dir(explicit_dir, env={"STENO_MODEL_CACHE_DIR": str(cache_root)}),
                explicit_dir,
            )


if __name__ == "__main__":
    unittest.main()
