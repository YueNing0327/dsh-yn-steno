"""Regression tests for 3.5.1 audit fixes F3 (read-side revocation/policy) and F4 (load/find gate)."""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from reme.core.context import RuntimeContext as Context  # noqa: E402
from reme.steps.file_io.load import LoadStep  # noqa: E402
from reme.twinwake.steno_v3.l0_auth import (  # noqa: E402
    build_authorized_view,
    build_direct_policy_live_checker,
    load_direct_policy,
)
from reme.twinwake.steno_v3.reme_adapter import (  # noqa: E402
    evidence_map_to_records,
    run_reme_with_steno_v3,
)


def _make_evidence(
    eid: str,
    *,
    path: str,
    text: str,
    meta: dict | None = None,
    ts: str = "2026-05-01T10:00:00+00:00",
):
    chunk = SimpleNamespace(
        path=path,
        start_line=1,
        end_line=10,
        metadata=dict(meta or {}),
        embedding=None,
    )
    source = {
        "source_id": eid,
        "path": path,
        "start_line": 1,
        "end_line": 10,
        "time": ts,
        "utterances": [{"speaker": None, "text": text}],
    }
    return SimpleNamespace(
        source=source,
        chunk=chunk,
        body=text,
        first_time=datetime.fromisoformat(ts),
        last_time=datetime.fromisoformat(ts),
    )


def _make_load_step(workspace: Path, *, enforce_memory_gate: bool | None = None) -> LoadStep:
    app_config = SimpleNamespace(
        workspace_dir=str(workspace),
        language="",
        metadata_dir="metadata",
        session_dir="session",
        daily_dir="daily",
        digest_dir="digest",
        mem_session_dir="mem_session",
    )
    app_context = SimpleNamespace(app_config=app_config, metadata={})
    kwargs = {}
    if enforce_memory_gate is not None:
        kwargs["enforce_memory_gate"] = enforce_memory_gate
    return LoadStep(app_context=app_context, **kwargs)


class TestF3RevocationAndPolicyGate(unittest.TestCase):
    def test_status_revoked_rejected_in_adapter_and_l0(self) -> None:
        ev_map = {
            "ev_revoked": _make_evidence(
                "ev_revoked",
                path="digest/personal/revoked.md",
                text="Orchid launch code AZURE817",
                meta={"status": "revoked"},
            ),
            "ev_active": _make_evidence(
                "ev_active",
                path="digest/personal/active.md",
                text="Orchid launch code EMERALD999",
                meta={"status": "active"},
            ),
        }
        records = evidence_map_to_records(ev_map)
        by_id = {r["id"]: r for r in records}
        self.assertEqual(by_id["ev_revoked"].get("status"), "revoked")

        view = build_authorized_view(
            query="Orchid launch code",
            raw_records=records,
            now="2026-05-02T00:00:00+00:00",
        )
        admitted_ids = {r.record_id for r in view.records}
        self.assertNotIn("ev_revoked", admitted_ids)
        self.assertEqual(view.rejected_by_l0.get("ev_revoked"), "revoked")
        self.assertIn("ev_active", admitted_ids)

    def test_policy_json_absent_is_zero_overhead_and_mtime_reload_works(self) -> None:
        with TemporaryDirectory() as tmp:
            ws = Path(tmp)
            note_rel = "digest/direct/2026-05-01/orchid.md"
            note_abs = ws / note_rel
            note_abs.parent.mkdir(parents=True, exist_ok=True)
            note_abs.write_text(
                "---\n"
                "record_id: rec_1\n"
                "session_id: audit\n"
                "status: active\n"
                "revoked: false\n"
                "known_at: 2026-05-01T10:00:00+00:00\n"
                "src:\n"
                "  - session_id: audit\n"
                "    msg_id: m1\n"
                "---\n"
                "Orchid launch code AZURE817\n",
                encoding="utf-8",
            )
            note2_rel = "digest/direct/2026-05-01/other.md"
            note2_abs = ws / note2_rel
            note2_abs.write_text(
                "---\n"
                "record_id: rec_2\n"
                "session_id: audit\n"
                "status: active\n"
                "revoked: false\n"
                "known_at: 2026-05-01T10:00:00+00:00\n"
                "src:\n"
                "  - session_id: audit\n"
                "    msg_id: m2\n"
                "---\n"
                "Orchid launch code RUBY222\n",
                encoding="utf-8",
            )

            # 1. Absent policy.json -> zero-overhead None
            self.assertIsNone(load_direct_policy(ws))
            tokens, checker = build_direct_policy_live_checker(ws)
            self.assertEqual(tokens, frozenset())
            self.assertIsNone(checker)

            # 2. Write policy.json revoking m1 (note markdown still says revoked: false)
            pol_path = ws / "metadata" / "direct_memory" / "policy.json"
            pol_path.parent.mkdir(parents=True, exist_ok=True)
            pol_path.write_text(
                json.dumps(
                    {
                        "revoked_sessions": [],
                        "revoked_msg_ids": ["m1"],
                        "revoked_turn_keys": [],
                        "revoked_record_ids": [],
                    }
                ),
                encoding="utf-8",
            )

            tokens, checker = build_direct_policy_live_checker(ws)
            self.assertIsNotNone(checker)
            ev_map = {
                "ev1": _make_evidence("ev1", path=note_rel, text="Orchid launch code AZURE817"),
                "ev2": _make_evidence("ev2", path=note2_rel, text="Orchid launch code RUBY222"),
            }
            receipt = run_reme_with_steno_v3(
                query="Orchid launch code",
                evidence_map=ev_map,
                now="2026-05-02T00:00:00+00:00",
                revoked_ids=tokens,
                live_auth_checker=checker,
            )
            self.assertNotIn("AZURE817", receipt.text)
            self.assertIn("RUBY222", receipt.text)

            # 3. Update policy.json with bumped mtime -> m2 now also revoked
            pol_path.write_text(
                json.dumps(
                    {
                        "revoked_sessions": [],
                        "revoked_msg_ids": ["m1", "m2"],
                        "revoked_turn_keys": [],
                        "revoked_record_ids": [],
                    }
                ),
                encoding="utf-8",
            )
            st = os.stat(pol_path)
            os.utime(pol_path, ns=(st.st_atime_ns, st.st_mtime_ns + 10_000_000))

            tokens2, checker2 = build_direct_policy_live_checker(ws)
            self.assertIsNotNone(checker2)
            receipt2 = run_reme_with_steno_v3(
                query="Orchid launch code",
                evidence_map=ev_map,
                now="2026-05-02T00:00:00+00:00",
                revoked_ids=tokens2,
                live_auth_checker=checker2,
            )
            self.assertNotIn("AZURE817", receipt2.text)
            self.assertNotIn("RUBY222", receipt2.text)


class TestF4LoadAndFindMemoryGate(unittest.TestCase):
    def test_load_step_blocks_revoked_future_and_policy_and_cannot_be_spoofed(self) -> None:
        with TemporaryDirectory() as tmp:
            ws = Path(tmp)
            digest = ws / "digest" / "direct" / "2026-05-01"
            digest.mkdir(parents=True, exist_ok=True)

            ok_file = digest / "ok.md"
            ok_file.write_text(
                "---\nstatus: active\nrevoked: false\nknown_at: 2026-05-01T10:00:00+00:00\n---\nSafe body SAFE100\n",
                encoding="utf-8",
            )
            rev_flag_file = digest / "rev_flag.md"
            rev_flag_file.write_text(
                "---\nrevoked: true\nknown_at: 2026-05-01T10:00:00+00:00\n---\nSecret AZURE817\n",
                encoding="utf-8",
            )
            rev_status_file = digest / "rev_status.md"
            rev_status_file.write_text(
                "---\nstatus: revoked\nknown_at: 2026-05-01T10:00:00+00:00\n---\nSecret AZURE818\n",
                encoding="utf-8",
            )
            future_file = digest / "future.md"
            future_file.write_text(
                "---\nstatus: active\nknown_at: 2099-01-01T00:00:00+00:00\n---\nFuture FUTURE999\n",
                encoding="utf-8",
            )
            pol_rev_file = digest / "pol_rev.md"
            pol_rev_file.write_text(
                "---\n"
                "record_id: rec_pol_1\n"
                "status: active\n"
                "revoked: false\n"
                "known_at: 2026-05-01T10:00:00+00:00\n"
                "src:\n"
                "  - session_id: s1\n"
                "    msg_id: m_pol_1\n"
                "---\n"
                "Policy revoked POL817\n",
                encoding="utf-8",
            )
            pol_path = ws / "metadata" / "direct_memory" / "policy.json"
            pol_path.parent.mkdir(parents=True, exist_ok=True)
            pol_path.write_text(
                json.dumps({"revoked_msg_ids": ["m_pol_1"]}),
                encoding="utf-8",
            )

            async def _run(step: LoadStep, rel: str, extra_ctx: dict | None = None):
                ctx = Context(path=rel, **(extra_ctx or {}))
                step.context = ctx
                return await step.execute()

            # Default agent-facing LoadStep
            agent_step = _make_load_step(ws)
            r_ok = asyncio.run(_run(agent_step, "digest/direct/2026-05-01/ok.md"))
            self.assertTrue(r_ok.success)
            self.assertIn("SAFE100", r_ok.answer)

            for rel, expected_code, leak_token in (
                ("digest/direct/2026-05-01/rev_flag.md", "memory_revoked", "AZURE817"),
                ("digest/direct/2026-05-01/rev_status.md", "memory_revoked", "AZURE818"),
                ("digest/direct/2026-05-01/future.md", "future_memory", "FUTURE999"),
                ("digest/direct/2026-05-01/pol_rev.md", "memory_revoked", "POL817"),
            ):
                # Attempt to spoof panel/editor exemption via request context params -> MUST still fail
                res = asyncio.run(
                    _run(
                        _make_load_step(ws),
                        rel,
                        extra_ctx={
                            "enforce_memory_gate": False,
                            "allow_revoked": True,
                            "panel": True,
                            "editor": True,
                        },
                    )
                )
                self.assertFalse(res.success, msg=f"{rel} should be blocked")
                self.assertEqual(res.metadata.get("code"), expected_code)
                self.assertNotIn(leak_token, res.answer)

            # Server-configured panel/editor exemption via kwargs -> allowed
            for rel, expected_token in (
                ("digest/direct/2026-05-01/rev_flag.md", "AZURE817"),
                ("digest/direct/2026-05-01/future.md", "FUTURE999"),
                ("digest/direct/2026-05-01/pol_rev.md", "POL817"),
            ):
                res = asyncio.run(_run(_make_load_step(ws, enforce_memory_gate=False), rel))
                self.assertTrue(res.success, msg=f"editor view of {rel} should succeed")
                self.assertIn(expected_token, res.answer)

    def test_default_yaml_separates_load_and_editor_load(self) -> None:
        cfg = yaml.safe_load((REPO_ROOT / "reme" / "config" / "default.yaml").read_text(encoding="utf-8"))
        jobs = cfg["jobs"]
        self.assertTrue(jobs["load"]["steps"][0]["enforce_memory_gate"])
        self.assertFalse(jobs["editor_load"]["steps"][0]["enforce_memory_gate"])

    def test_steno_core_find_skips_revoked_and_future_files(self) -> None:
        node_bin = os.environ.get("NODE_BIN") or shutil.which("node")
        if not node_bin:
            self.skipTest("node binary unavailable")
        client_url = (REPO_ROOT / "integrations" / "steno-core" / "client.mjs").resolve().as_uri()
        script = f"""
import {{ StenoClient }} from {json.dumps(client_url)};
const files = {{
  'digest/revoked.md': {{ ok: false, status: 200, answer: 'Error: memory file is revoked', metadata: {{ code: 'memory_revoked' }} }},
  'digest/future.md': {{ ok: false, status: 200, answer: 'Error: future', metadata: {{ code: 'future_memory' }} }},
  'digest/ok.md': {{ ok: true, status: 200, answer: 'Orchid launch code SAFE817\\n', metadata: {{ path: 'digest/ok.md' }} }},
}};
const fetchImpl = async (url, init) => {{
  const endpoint = String(url).split('/').pop();
  const body = JSON.parse(init.body || '{{}}');
  if (endpoint === 'list') {{
    return {{
      ok: true,
      status: 200,
      json: async () => ({{ success: true, metadata: {{ items: Object.keys(files) }} }}),
    }};
  }}
  if (endpoint === 'load') {{
    const entry = files[body.path];
    return {{
      ok: true,
      status: 200,
      json: async () => ({{ success: entry.ok, answer: entry.answer, metadata: entry.metadata }}),
    }};
  }}
  throw new Error('unexpected endpoint ' + endpoint);
}};
const client = new StenoClient(() => ({{ endpoint: 'http://127.0.0.1:1', requestTimeoutMs: 5000 }}), {{ fetchImpl }});
const res = await client.findInFiles('Orchid');
console.log(JSON.stringify(res));
"""
        proc = subprocess.run(
            [node_bin, "--input-type=module", "-e", script],
            capture_output=True,
            text=True,
            check=True,
        )
        out = json.loads(proc.stdout.strip())
        self.assertTrue(out["ok"])
        self.assertEqual(out["scannedFiles"], 3)
        self.assertEqual(len(out["matches"]), 1)
        self.assertEqual(out["matches"][0]["path"], "digest/ok.md")
        self.assertIn("SAFE817", out["matches"][0]["snippet"])


if __name__ == "__main__":
    unittest.main()
