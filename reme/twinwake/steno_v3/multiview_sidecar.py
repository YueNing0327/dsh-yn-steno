"""Steno 3.5.0 P0-B2 v2: Clean Zero-Plaintext Multi-View Sidecar, Calibrated mv_* Features,
and Budget-Guarded Post-Pack Additive RB-10.1 Unfolding.

All 4 Round-1 P0-B2 fixes integrated natively:
  - Fix #1: Clean non-duplicate `[date | session]` header (never duplicates when
            `session_id == date_tag` or `date_tag in session_id`), and omits verbose
            metadata prefix on `V_U` for short turns (`len(user_text.strip()) < 40`)
            so ultra-short turns never suffer rank collapse.
  - Fix #2: Strict substantive assistant gate (`len(assistant_text) >= 150` chars).
            `V_A` / `V_A_sub` are emitted ONLY for substantive assistant turns; turns
            below threshold get `mv_s_a_sub_valid=0`, `mv_s_a_sub_raw=mv_s_a_sub_z=None`,
            `mv_win_span=None`.
  - Fix #3: Calibrated independent `mv_*` feature contract (`schema_version=2`,
            `model_space_id="local_hf:qwen3-0.6b-v2-mt-mrl:mrl512:bf16:prefix_eos:v2"`),
            NEVER overwriting R4's `dense_cos`. `mv_s_a_sub_z` is computed strictly over
            visible turns with `mv_s_a_sub_valid == 1`, eliminating max-of-8 bias.
  - Fix #4: Budget-guarded post-pack additive RB-10.1 unfolding layered AFTER `v3.4.1`
            packing — strictly preserves 100% of baseline delivered evidence (`<= TOTAL_BUDGET`
            tokens, zero eviction) while unfolding high-z `mv_win_span` sentences into
            unused/bijectively-reclaimed token slack.

ABSOLUTE ZERO-PLAINTEXT SCHEMA GUARANTEE:
  - `mv_views` contains ONLY 15 numeric/hash/vector columns:
    `(view_id, chunk_id, turn_id, session_id, path, view_kind, sub_idx, role,
      char_start, char_end, start_line, end_line, source_sha256, vec_scale, vec_blob)`.
  - Zero raw user/assistant/formatted text columns exist in SQLite.
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
import hashlib
import math
from pathlib import Path
import re
import sqlite3
from typing import Any, Mapping, Sequence

import numpy as np

SCHEMA_VERSION = 2
MODEL_SPACE_ID_V2 = "local_hf:qwen3-0.6b-v2-mt-mrl:mrl512:bf16:prefix_eos:v2"
VALID_VIEW_KINDS = ("V_U", "V_A", "V_A_sub", "V_QA", "V_Seg")
VALID_ROLES = ("user", "assistant", "pair", "segment")
MIN_SUBSTANTIVE_ASST_CHARS = 150
SHORT_USER_HEADER_OMIT_CHARS = 40

EXPECTED_MV_VIEWS_COLUMNS = (
    "view_id",
    "chunk_id",
    "turn_id",
    "session_id",
    "path",
    "view_kind",
    "sub_idx",
    "role",
    "char_start",
    "char_end",
    "start_line",
    "end_line",
    "source_sha256",
    "vec_scale",
    "vec_blob",
)

MV_FEATURE_KEYS: tuple[str, ...] = (
    "mv_present",
    "mv_s_u",
    "mv_s_qa",
    "mv_s_a_sub_valid",
    "mv_s_a_sub_raw",
    "mv_s_a_sub_z",
    "mv_a_sub_hit_count",
    "mv_s_seg",
)

# Deterministic boilerplate prefix stripper (<= 40 chars) for assistant replies.
# Never mutates raw text: only advances `strip_start` offset into raw assistant_text.
_BOILERPLATE_PREFIX_RE = re.compile(
    r"^(?:\s*)"
    r"(?:"
    r"(?:好的|当然|没问题|明白了|收到|您好|你好|太好了|很高兴为您解答|非常乐意帮忙)"
    r"(?:[，,！!。.\s]*(?:没问题|我来帮您|我来帮你|下面为您|以下是|这是|为您整理|帮你整理|让我来)?)?"
    r"[：:，,！!。.\s]*"
    r"|"
    r"(?:sure|certainly|of\s+course|absolutely|great|happy\s+to\s+help|here(?:'s|\s+is|\s+are))"
    r"(?:[,!.\s]+(?:here(?:'s|\s+is|\s+are)|i(?:'d|\s+would)\s+be\s+happy\s+to|let\s+me))?"
    r"[:,\s!.-]*"
    r")",
    re.IGNORECASE,
)

_STRUCT_BOUNDARY_RE = re.compile(
    r"(?=\n\s*#{1,4}\s+)"
    r"|(?=\n\s*(?:\d{1,2}[.、)）]|[-*•])\s+)"
    r"|(?<=\n\n)"
)
_SENT_END_RE = re.compile(r"(?:[。！？!?]+|\.(?=\s|$)|\n+)")
_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]")
_WORD_RE = re.compile(r"[A-Za-z0-9_./:-]+")


# ---------------------------------------------------------------------------
# Data Structures & Feature Contracts
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TurnInput:
    """Canonical L0-verified dialogue turn input."""

    chunk_id: str
    turn_id: int
    session_id: str
    path: str
    user_text: str
    assistant_text: str
    start_line: int = 1
    end_line: int = 1
    date_tag: str = ""
    spoken_at_s: float = 0.0


@dataclass(frozen=True)
class MicroChunk:
    """Verbatim micro-chunk span pointing directly into raw immutable text."""

    sub_idx: int
    role: str
    char_start: int
    char_end: int
    text: str
    prev_sent_tail: str
    approx_tokens: int


@dataclass(frozen=True)
class ViewRecord:
    """In-memory multi-view unit ready for encoding; `formatted_text` is NEVER persisted."""

    chunk_id: str
    turn_id: int
    session_id: str
    path: str
    view_kind: str
    sub_idx: int
    role: str
    char_start: int
    char_end: int
    start_line: int
    end_line: int
    source_sha256: str
    formatted_text: str
    member_chunk_ids: tuple[tuple[str, int], ...] = ()


@dataclass(frozen=True)
class WinningSpan:
    """Exact verbatim provenance handoff for R4 re-centering & post-pack unfolding."""

    view_kind: str
    role: str
    char_start: int
    char_end: int
    start_line: int
    end_line: int
    sub_idx: int = 0
    view_score: float = 0.0


@dataclass(frozen=True)
class MultiViewTurnFeatures:
    """Fix #3: Calibrated independent `mv_*` feature contract per visible turn.

    NEVER overwrites R4's `dense_cos`.
    """

    turn_id: int
    mv_present: int
    mv_s_u: float | None
    mv_s_qa: float | None
    mv_s_a_sub_valid: int
    mv_s_a_sub_raw: float | None
    mv_s_a_sub_z: float | None
    mv_a_sub_hit_count: int
    mv_win_span: WinningSpan | None
    mv_s_seg: float | None

    def as_feature_dict(self) -> dict[str, Any]:
        return {
            "mv_present": self.mv_present,
            "mv_s_u": self.mv_s_u,
            "mv_s_qa": self.mv_s_qa,
            "mv_s_a_sub_valid": self.mv_s_a_sub_valid,
            "mv_s_a_sub_raw": self.mv_s_a_sub_raw,
            "mv_s_a_sub_z": self.mv_s_a_sub_z,
            "mv_a_sub_hit_count": self.mv_a_sub_hit_count,
            "mv_win_span": (
                {
                    "view_kind": self.mv_win_span.view_kind,
                    "role": self.mv_win_span.role,
                    "char_start": self.mv_win_span.char_start,
                    "char_end": self.mv_win_span.char_end,
                    "start_line": self.mv_win_span.start_line,
                    "end_line": self.mv_win_span.end_line,
                    "sub_idx": self.mv_win_span.sub_idx,
                    "view_score": round(float(self.mv_win_span.view_score), 6),
                }
                if self.mv_win_span is not None
                else None
            ),
            "mv_s_seg": self.mv_s_seg,
        }


@dataclass(frozen=True)
class MultiViewScoreResult:
    """Output of `score_multiview_features_v2` strictly over visible turns."""

    features_by_turn: dict[int, MultiViewTurnFeatures]
    fresh_turn_ids: set[int]
    stale_turn_ids: set[int]
    fallback_turn_ids: set[int]
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass
class LoadedViewMatrix:
    """In-memory compact INT8 view matrix for one view_kind."""

    view_kind: str
    dim: int
    view_ids: np.ndarray
    turn_ids: np.ndarray
    chunk_ids: tuple[str, ...]
    session_ids: tuple[str, ...]
    roles: tuple[str, ...]
    sub_idxs: np.ndarray
    char_starts: np.ndarray
    char_ends: np.ndarray
    start_lines: np.ndarray
    end_lines: np.ndarray
    source_sha256s: tuple[str, ...]
    q_mat: np.ndarray
    scales: np.ndarray


# ---------------------------------------------------------------------------
# Provenance Hashing, MRL Query Slicing, Clean Header & INT8 Quantization
# ---------------------------------------------------------------------------

def compute_source_sha256(user_text: str, assistant_text: str) -> str:
    """Deterministic SHA-256 over immutable raw `(user_text + \\x1f + assistant_text)`."""
    payload = f"{user_text or ''}\x1f{assistant_text or ''}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def derive_mrl_qvec_512(q_vec: Any, *, dim: int = 512) -> np.ndarray | None:
    """Derive a unit-normalized `dim`-d query vector via Matryoshka prefix slice (zero re-encoding)."""
    if q_vec is None or dim <= 0:
        return None
    try:
        arr = np.asarray(q_vec, dtype=np.float32).ravel()
    except (TypeError, ValueError):
        return None
    if arr.size < dim:
        return None
    sub = arr[:dim].astype(np.float32, copy=True)
    if not bool(np.all(np.isfinite(sub))):
        return None
    nrm = float(np.linalg.norm(sub))
    if not math.isfinite(nrm) or nrm <= 1e-12:
        return None
    return (sub / np.float32(nrm)).astype(np.float32, copy=False)


def build_clean_header(date_tag: str, session_id: str) -> str:
    """Fix #1: Build non-duplicate `[date | session] ` header prefix.

    Eliminates duplicate `[tag | tag] ` when `session_id == date_tag`
    or `date_tag in session_id` (or vice-versa).
    """
    d = (date_tag or "").strip()
    s = (session_id or "").strip()
    if d and s:
        if s == d or d in s:
            return f"[{s}] "
        if s in d:
            return f"[{d}] "
        return f"[{d} | {s}] "
    if d:
        return f"[{d}] "
    if s:
        return f"[{s}] "
    return ""


def estimate_bilingual_tokens(text: str) -> int:
    if not text:
        return 0
    n_cjk = len(_CJK_RE.findall(text))
    n_words = len(_WORD_RE.findall(text))
    rem = max(0, len(text) - n_cjk - n_words * 4)
    return max(1, int(math.ceil(n_cjk * 1.05 + n_words * 1.35 + rem * 0.25)))


def quantize_sym_int8(vec: np.ndarray) -> tuple[bytes, float]:
    v = np.asarray(vec, dtype=np.float32).ravel()
    if v.size == 0:
        return b"", 1.0
    max_abs = float(np.max(np.abs(v)))
    scale = max_abs / 127.0
    if scale <= 1e-12:
        return np.zeros(v.shape, dtype=np.int8).tobytes(), 1.0
    q = np.clip(np.rint(v / scale), -127.0, 127.0).astype(np.int8)
    return q.tobytes(), scale


def quantize_matrix_sym_int8(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = np.asarray(mat, dtype=np.float32)
    if m.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {m.shape}")
    max_abs = np.max(np.abs(m), axis=1)
    scales = np.where(max_abs > 1e-12, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(m / scales[:, None]), -127.0, 127.0).astype(np.int8)
    q[max_abs <= 1e-12] = 0
    return q, scales


def dequantize_sym_int8(blob: bytes, scale: float, dim: int) -> np.ndarray:
    arr = np.frombuffer(blob, dtype=np.int8)
    if arr.size != dim:
        raise ValueError(f"INT8 blob length mismatch: got {arr.size}, expected {dim}")
    return arr.astype(np.float32) * np.float32(scale)


def int8_dot_query(
    q_mat: np.ndarray,
    scales: np.ndarray,
    query_vec: np.ndarray,
    *,
    batch_rows: int = 8192,
) -> np.ndarray:
    n = q_mat.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float32)
    q_f32 = np.asarray(query_vec, dtype=np.float32).ravel()
    if n <= batch_rows:
        return (q_mat.astype(np.float32) @ q_f32) * scales
    out = np.empty(n, dtype=np.float32)
    for start in range(0, n, batch_rows):
        end = min(n, start + batch_rows)
        out[start:end] = (q_mat[start:end].astype(np.float32) @ q_f32) * scales[start:end]
    return out


# ---------------------------------------------------------------------------
# Deterministic Bilingual Micro-Chunking & Clean v2 View Construction
# ---------------------------------------------------------------------------

def detect_boilerplate_strip_start(assistant_text: str, *, max_strip_chars: int = 40) -> int:
    if not assistant_text or len(assistant_text) < 20:
        return 0
    m = _BOILERPLATE_PREFIX_RE.match(assistant_text)
    if not m:
        return 0
    end = m.end()
    if end <= 0 or end > max_strip_chars:
        return 0
    if len(assistant_text) - end < 12:
        return 0
    return end


def _split_spans_sentences(text: str, base_start: int, base_end: int) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    cur = base_start
    for m in _SENT_END_RE.finditer(text, base_start, base_end):
        seg_end = m.end()
        s, e = cur, seg_end
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if e > s:
            spans.append((s, e))
        cur = seg_end
    if cur < base_end:
        s, e = cur, base_end
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if e > s:
            spans.append((s, e))
    return spans


def _split_long_span(text: str, cs: int, ce: int, max_chars: int) -> list[tuple[int, int]]:
    if ce - cs <= max_chars:
        return [(cs, ce)]
    out: list[tuple[int, int]] = []
    cur = cs
    while cur < ce:
        target = min(ce, cur + max_chars)
        if target < ce:
            win_lo = cur + int(max_chars * 0.70)
            best = -1
            for sep in (" ", "\t", "，", ",", "；", ";", "、"):
                pos = text.rfind(sep, win_lo, target)
                if pos > best:
                    best = pos + 1
            if best > cur:
                target = best
        s, e = cur, target
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if e > s:
            out.append((s, e))
        cur = target
    return out


def micro_chunk_assistant(
    assistant_text: str,
    *,
    short_char_threshold: int = 450,
    short_tok_threshold: int = 150,
    target_chars: int = 320,
    target_tokens: int = 160,
    max_subchunks: int = 8,
    overlap_sentences: int = 1,
    prev_tail_chars: int = 90,
) -> tuple[bool, list[MicroChunk]]:
    """Deterministically chunk a long assistant reply with exact verbatim char spans."""
    if not assistant_text:
        return False, []
    n_raw = len(assistant_text)
    strip_start = detect_boilerplate_strip_start(assistant_text)
    eff_end = n_raw
    while eff_end > strip_start and assistant_text[eff_end - 1].isspace():
        eff_end -= 1
    while strip_start < eff_end and assistant_text[strip_start].isspace():
        strip_start += 1
    if eff_end - strip_start < 12:
        return False, []

    eff_text = assistant_text[strip_start:eff_end]
    eff_toks = estimate_bilingual_tokens(eff_text)
    if (eff_end - strip_start) <= short_char_threshold and eff_toks <= short_tok_threshold:
        return False, [
            MicroChunk(
                sub_idx=0,
                role="assistant",
                char_start=strip_start,
                char_end=eff_end,
                text=eff_text,
                prev_sent_tail="",
                approx_tokens=eff_toks,
            )
        ]

    struct_cuts = [strip_start]
    for m in _STRUCT_BOUNDARY_RE.finditer(assistant_text, strip_start, eff_end):
        pos = m.start()
        if strip_start < pos < eff_end:
            struct_cuts.append(pos)
    struct_cuts.append(eff_end)
    struct_cuts = sorted(set(struct_cuts))

    units: list[tuple[int, int, bool]] = []
    for b_idx in range(len(struct_cuts) - 1):
        bs, be = struct_cuts[b_idx], struct_cuts[b_idx + 1]
        sents = _split_spans_sentences(assistant_text, bs, be)
        first_in_block = True
        for ss, se in sents:
            for ps, pe in _split_long_span(assistant_text, ss, se, max(target_chars, 360)):
                units.append((ps, pe, first_in_block and b_idx > 0))
                first_in_block = False

    if not units:
        return False, [
            MicroChunk(
                sub_idx=0,
                role="assistant",
                char_start=strip_start,
                char_end=eff_end,
                text=eff_text,
                prev_sent_tail="",
                approx_tokens=eff_toks,
            )
        ]

    overlap_factor = 1.15 if overlap_sentences > 0 else 1.0
    chunk_unit_ranges: list[tuple[int, int]] = []
    i = 0
    n_u = len(units)
    while i < n_u:
        start_i = i
        slots_left = max_subchunks - len(chunk_unit_ranges)
        if slots_left <= 1:
            chunk_unit_ranges.append((start_i, n_u))
            break
        cur_cs = units[start_i][0]
        rem_chars = eff_end - cur_cs
        eff_target_chars = max(target_chars, int(math.ceil(rem_chars * overlap_factor / slots_left)))
        rem_toks = estimate_bilingual_tokens(assistant_text[cur_cs:eff_end])
        eff_target_toks = max(target_tokens, int(math.ceil(rem_toks * overlap_factor / slots_left)))
        need_balance = rem_chars > (target_chars * slots_left)
        heading_min_ratio = 0.78 if need_balance else 0.55

        j = start_i + 1
        while j < n_u:
            cand_ce = units[j][1]
            cand_chars = cand_ce - cur_cs
            if units[j][2] and cand_chars >= int(eff_target_chars * heading_min_ratio):
                break
            if cand_chars > eff_target_chars:
                break
            if estimate_bilingual_tokens(assistant_text[cur_cs:cand_ce]) > eff_target_toks:
                break
            j += 1
        chunk_unit_ranges.append((start_i, j))
        if j >= n_u:
            break
        next_i = j - overlap_sentences if (overlap_sentences > 0 and (j - start_i) >= 2) else j
        if next_i <= start_i:
            next_i = j
        i = next_i

    chunks: list[MicroChunk] = []
    for k, (u_lo, u_hi) in enumerate(chunk_unit_ranges):
        cs = units[u_lo][0]
        ce = units[u_hi - 1][1]
        span_text = assistant_text[cs:ce]
        prev_tail = ""
        if u_lo > 0:
            p_cs, p_ce, _ = units[u_lo - 1]
            raw_prev = assistant_text[p_cs:p_ce].replace("\n", " ").strip()
            prev_tail = raw_prev[-prev_tail_chars:] if len(raw_prev) > prev_tail_chars else raw_prev
        chunks.append(
            MicroChunk(
                sub_idx=k,
                role="assistant",
                char_start=cs,
                char_end=ce,
                text=span_text,
                prev_sent_tail=prev_tail,
                approx_tokens=estimate_bilingual_tokens(span_text),
            )
        )
    return True, chunks


def format_prefix_eos_subchunk(
    *,
    date_tag: str,
    session_tag: str,
    user_text: str,
    micro_chunk: MicroChunk,
    max_user_chars: int = 180,
) -> str:
    """Prefix-Conditioned EOS formatting using Fix #1 clean non-duplicate header."""
    hdr = build_clean_header(date_tag, session_tag)
    u_clean = (user_text or "").replace("\n", " ").strip()[:max_user_chars]
    tail = f"{micro_chunk.prev_sent_tail} " if micro_chunk.prev_sent_tail else ""
    return f"{hdr}用户:{u_clean}\n助手片段:{tail}{micro_chunk.text}"


def build_turn_views_v2(
    turn: TurnInput,
    *,
    min_substantive_asst_chars: int = MIN_SUBSTANTIVE_ASST_CHARS,
    short_user_omit_header_chars: int = SHORT_USER_HEADER_OMIT_CHARS,
    short_char_threshold: int = 450,
    short_tok_threshold: int = 150,
    max_subchunks: int = 8,
) -> list[ViewRecord]:
    """Emit clean v2 decoupled multi-view records (`V_U`, gated `V_A`/`V_A_sub`, `V_QA`).

    Enforces:
      - Fix #1: Clean non-duplicate header; short `V_U` (`len < 40`) encoded verbatim without header.
      - Fix #2: `V_A` / `V_A_sub` emitted ONLY when `len(assistant_text) >= 150`.
    """
    sha = compute_source_sha256(turn.user_text, turn.assistant_text)
    hdr = build_clean_header(turn.date_tag, turn.session_id)
    views: list[ViewRecord] = []

    # 1. V_U (clean user turn; verbatim when short < 40 chars)
    u_raw = turn.user_text or ""
    u_clean = u_raw.strip()
    if len(u_clean) >= 2:
        u_formatted = u_clean if len(u_clean) < short_user_omit_header_chars else f"{hdr}{u_clean}"
        views.append(
            ViewRecord(
                chunk_id=turn.chunk_id,
                turn_id=turn.turn_id,
                session_id=turn.session_id,
                path=turn.path,
                view_kind="V_U",
                sub_idx=0,
                role="user",
                char_start=0,
                char_end=len(u_raw),
                start_line=turn.start_line,
                end_line=turn.end_line,
                source_sha256=sha,
                formatted_text=u_formatted,
            )
        )

    # 2. V_A / V_A_sub — Fix #2 strict substantive assistant gate (`len(assistant_text) >= 150`)
    a_raw = turn.assistant_text or ""
    if len(a_raw) >= min_substantive_asst_chars:
        is_sub, mchunks = micro_chunk_assistant(
            a_raw,
            short_char_threshold=short_char_threshold,
            short_tok_threshold=short_tok_threshold,
            max_subchunks=max_subchunks,
        )
        if mchunks:
            if not is_sub:
                mc = mchunks[0]
                views.append(
                    ViewRecord(
                        chunk_id=turn.chunk_id,
                        turn_id=turn.turn_id,
                        session_id=turn.session_id,
                        path=turn.path,
                        view_kind="V_A",
                        sub_idx=0,
                        role="assistant",
                        char_start=mc.char_start,
                        char_end=mc.char_end,
                        start_line=turn.start_line,
                        end_line=turn.end_line,
                        source_sha256=sha,
                        formatted_text=f"{hdr}{mc.text}",
                    )
                )
            else:
                for mc in mchunks:
                    views.append(
                        ViewRecord(
                            chunk_id=turn.chunk_id,
                            turn_id=turn.turn_id,
                            session_id=turn.session_id,
                            path=turn.path,
                            view_kind="V_A_sub",
                            sub_idx=mc.sub_idx,
                            role="assistant",
                            char_start=mc.char_start,
                            char_end=mc.char_end,
                            start_line=turn.start_line,
                            end_line=turn.end_line,
                            source_sha256=sha,
                            formatted_text=format_prefix_eos_subchunk(
                                date_tag=turn.date_tag,
                                session_tag=turn.session_id,
                                user_text=u_raw,
                                micro_chunk=mc,
                            ),
                        )
                    )

    # 3. V_QA (paired turn binding — clean single date/session header, never duplicate)
    a_clean = a_raw.strip()
    if u_clean and a_clean:
        d = (turn.date_tag or "").strip()
        s = (turn.session_id or "").strip()
        qa_hdr = f"[{d}] " if d else (f"[{s}] " if s else "")
        qa_text = f"{qa_hdr}U: {u_clean[:400]}\nA: {a_clean[:500]}"
        views.append(
            ViewRecord(
                chunk_id=turn.chunk_id,
                turn_id=turn.turn_id,
                session_id=turn.session_id,
                path=turn.path,
                view_kind="V_QA",
                sub_idx=0,
                role="pair",
                char_start=0,
                char_end=len(u_raw) + len(a_raw),
                start_line=turn.start_line,
                end_line=turn.end_line,
                source_sha256=sha,
                formatted_text=qa_text,
            )
        )

    return views


def build_topic_segments_v2(
    turns: Sequence[TurnInput],
    turn_vecs: Mapping[str, np.ndarray],
    *,
    max_gap_s: float = 1800.0,
    min_adj_cos: float = 0.42,
    max_turns_per_seg: int = 8,
    min_turns_per_seg: int = 2,
    seg_u_chars: int = 120,
    seg_a_chars: int = 140,
    atomic_u_chars: int = 140,
) -> list[ViewRecord]:
    """Zero-LLM incremental topic-coherent segment builder (`V_Seg`).

    Works seamlessly on both paired turns (`V_QA` vectors) and atomic user-only streams
    (`V_U` vectors), with clean formatting and no dangling `A:` on user-only turns.
    """
    if not turns:
        return []

    groups: list[list[TurnInput]] = []
    cur: list[TurnInput] = [turns[0]]
    for prev, nxt in zip(turns, turns[1:]):
        split = False
        if nxt.session_id != prev.session_id:
            split = True
        elif (
            prev.spoken_at_s > 0.0
            and nxt.spoken_at_s > 0.0
            and abs(nxt.spoken_at_s - prev.spoken_at_s) > max_gap_s
        ):
            split = True
        elif len(cur) >= max_turns_per_seg:
            split = True
        else:
            vp = turn_vecs.get(prev.chunk_id)
            vn = turn_vecs.get(nxt.chunk_id)
            if vp is not None and vn is not None:
                if float(np.dot(vp, vn)) < min_adj_cos:
                    split = True
        if split:
            groups.append(cur)
            cur = [nxt]
        else:
            cur.append(nxt)
    if cur:
        groups.append(cur)

    seg_views: list[ViewRecord] = []
    for seg_ord, grp in enumerate(groups):
        if len(grp) < min_turns_per_seg:
            continue
        first = grp[0]
        last = grp[-1]
        members = tuple((t.chunk_id, t.turn_id) for t in grp)
        seg_sha = hashlib.sha256(
            "|".join(compute_source_sha256(t.user_text, t.assistant_text) for t in grp).encode("utf-8")
        ).hexdigest()
        snippets: list[str] = []
        for t in grp:
            uc = (t.user_text or "").strip()
            ac = (t.assistant_text or "").strip()
            if ac:
                snippets.append(f"U:{uc[:seg_u_chars]} A:{ac[:seg_a_chars]}")
            else:
                snippets.append(f"U:{uc[:atomic_u_chars]}")
        seg_views.append(
            ViewRecord(
                chunk_id=f"{first.path}:seg:{first.session_id}:{seg_ord}:{first.turn_id}-{last.turn_id}",
                turn_id=first.turn_id,
                session_id=first.session_id,
                path=first.path,
                view_kind="V_Seg",
                sub_idx=0,
                role="segment",
                char_start=0,
                char_end=0,
                start_line=first.start_line,
                end_line=last.end_line,
                source_sha256=seg_sha,
                formatted_text="\n".join(snippets),
                member_chunk_ids=members,
            )
        )
    return seg_views


# ---------------------------------------------------------------------------
# Zero-Plaintext SQLite WAL Sidecar Store (Schema v2)
# ---------------------------------------------------------------------------

_SCHEMA_SQL_V2 = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS mv_meta (
    singleton          INTEGER PRIMARY KEY CHECK (singleton = 1),
    schema_version     INTEGER NOT NULL DEFAULT 2,
    model_space_id     TEXT NOT NULL,
    model_name         TEXT NOT NULL,
    embed_dim          INTEGER NOT NULL,
    quant_kind         TEXT NOT NULL,
    late_chunk_mode    TEXT NOT NULL,
    journal_generation INTEGER NOT NULL DEFAULT 0,
    updated_at         TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS mv_views (
    view_id            INTEGER PRIMARY KEY AUTOINCREMENT,
    chunk_id           TEXT NOT NULL,
    turn_id            INTEGER NOT NULL,
    session_id         TEXT NOT NULL,
    path               TEXT NOT NULL,
    view_kind          TEXT NOT NULL CHECK (view_kind IN ('V_U', 'V_A', 'V_A_sub', 'V_QA', 'V_Seg')),
    sub_idx            INTEGER NOT NULL DEFAULT 0,
    role               TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'pair', 'segment')),
    char_start         INTEGER NOT NULL DEFAULT 0,
    char_end           INTEGER NOT NULL DEFAULT 0,
    start_line         INTEGER NOT NULL DEFAULT 0,
    end_line           INTEGER NOT NULL DEFAULT 0,
    source_sha256      TEXT NOT NULL,
    vec_scale          REAL NOT NULL,
    vec_blob           BLOB NOT NULL,
    UNIQUE(chunk_id, view_kind, sub_idx)
);

CREATE INDEX IF NOT EXISTS idx_mv_views_chunk   ON mv_views(chunk_id);
CREATE INDEX IF NOT EXISTS idx_mv_views_session ON mv_views(session_id, view_kind);
CREATE INDEX IF NOT EXISTS idx_mv_views_path    ON mv_views(path);
CREATE INDEX IF NOT EXISTS idx_mv_views_kind    ON mv_views(view_kind);

CREATE TABLE IF NOT EXISTS mv_segment_members (
    seg_view_id        INTEGER NOT NULL REFERENCES mv_views(view_id) ON DELETE CASCADE,
    chunk_id           TEXT NOT NULL,
    turn_id            INTEGER NOT NULL,
    ord_in_seg         INTEGER NOT NULL,
    PRIMARY KEY (seg_view_id, ord_in_seg)
) WITHOUT ROWID;

CREATE INDEX IF NOT EXISTS idx_mv_seg_chunk ON mv_segment_members(chunk_id);
"""


def verify_sidecar_zero_plaintext_schema(db_path: str | Path) -> dict[str, Any]:
    """Verify `mv_views` strictly contains ONLY the allowed 15 zero-text columns and schema v2."""
    p = Path(db_path)
    with closing(sqlite3.connect(f"file:{p.as_posix()}?mode=ro", uri=True)) as conn:
        cols = tuple(r[1] for r in conn.execute("PRAGMA table_info(mv_views)").fetchall())
        meta_row = conn.execute("SELECT * FROM mv_meta WHERE singleton = 1").fetchone()
        meta_cols = [r[1] for r in conn.execute("PRAGMA table_info(mv_meta)").fetchall()]
        meta = dict(zip(meta_cols, meta_row)) if meta_row is not None else {}
        n_rows = int(conn.execute("SELECT COUNT(*) FROM mv_views").fetchone()[0])
        kind_counts = dict(conn.execute("SELECT view_kind, COUNT(*) FROM mv_views GROUP BY view_kind").fetchall())
    forbidden = [c for c in cols if any(tok in c.lower() for tok in ("text", "content", "snippet", "body", "quote"))]
    ok = (
        cols == EXPECTED_MV_VIEWS_COLUMNS
        and not forbidden
        and int(meta.get("schema_version", -1)) == SCHEMA_VERSION
        and meta.get("model_space_id") == MODEL_SPACE_ID_V2
    )
    return dict(
        ok=ok,
        columns=list(cols),
        forbidden_columns=forbidden,
        schema_version=meta.get("schema_version"),
        model_space_id=meta.get("model_space_id"),
        embed_dim=meta.get("embed_dim"),
        n_rows=n_rows,
        view_kind_counts=kind_counts,
    )


class MultiViewSidecarStoreV2:
    """Zero-plaintext, zero-migration SQLite WAL sidecar (schema_version=2)."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)

    def init_schema(
        self,
        *,
        model_space_id: str = MODEL_SPACE_ID_V2,
        model_name: str = "qwen3-0.6b-v2-mt-mrl",
        embed_dim: int = 512,
        quant_kind: str = "int8_sym",
        late_chunk_mode: str = "prefix_eos",
        journal_generation: int = 0,
    ) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        now_iso = datetime.now(timezone.utc).isoformat()
        with closing(sqlite3.connect(str(self.db_path))) as conn:
            conn.executescript(_SCHEMA_SQL_V2)
            conn.execute(
                """
                INSERT INTO mv_meta (
                    singleton, schema_version, model_space_id, model_name,
                    embed_dim, quant_kind, late_chunk_mode, journal_generation, updated_at
                ) VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(singleton) DO UPDATE SET
                    schema_version=excluded.schema_version,
                    model_space_id=excluded.model_space_id,
                    model_name=excluded.model_name,
                    embed_dim=excluded.embed_dim,
                    quant_kind=excluded.quant_kind,
                    late_chunk_mode=excluded.late_chunk_mode,
                    journal_generation=excluded.journal_generation,
                    updated_at=excluded.updated_at
                """,
                (
                    SCHEMA_VERSION,
                    model_space_id,
                    model_name,
                    int(embed_dim),
                    quant_kind,
                    late_chunk_mode,
                    int(journal_generation),
                    now_iso,
                ),
            )
            conn.commit()

    def upsert_views(
        self,
        records: Sequence[ViewRecord],
        vectors: np.ndarray,
        *,
        journal_generation: int | None = None,
    ) -> int:
        n = len(records)
        if n == 0:
            return 0
        vecs = np.asarray(vectors, dtype=np.float32)
        if vecs.shape[0] != n:
            raise ValueError(f"Record/vector count mismatch: {n} vs {vecs.shape[0]}")
        q_mat, scales = quantize_matrix_sym_int8(vecs)
        return self.upsert_prequantized(
            records,
            [q_mat[i].tobytes() for i in range(n)],
            [float(scales[i]) for i in range(n)],
            journal_generation=journal_generation,
        )

    def upsert_prequantized(
        self,
        records: Sequence[ViewRecord],
        vec_blobs: Sequence[bytes],
        vec_scales: Sequence[float],
        *,
        journal_generation: int | None = None,
    ) -> int:
        """Upsert pre-quantized INT8 blobs (enables exact lossless copy of unchanged views)."""
        n = len(records)
        if n == 0:
            return 0
        now_iso = datetime.now(timezone.utc).isoformat()
        with closing(sqlite3.connect(str(self.db_path))) as conn:
            conn.execute("PRAGMA foreign_keys = ON;")
            cur = conn.cursor()
            for i, rec in enumerate(records):
                cur.execute(
                    """
                    INSERT INTO mv_views (
                        chunk_id, turn_id, session_id, path, view_kind, sub_idx,
                        role, char_start, char_end, start_line, end_line,
                        source_sha256, vec_scale, vec_blob
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(chunk_id, view_kind, sub_idx) DO UPDATE SET
                        turn_id=excluded.turn_id,
                        session_id=excluded.session_id,
                        path=excluded.path,
                        role=excluded.role,
                        char_start=excluded.char_start,
                        char_end=excluded.char_end,
                        start_line=excluded.start_line,
                        end_line=excluded.end_line,
                        source_sha256=excluded.source_sha256,
                        vec_scale=excluded.vec_scale,
                        vec_blob=excluded.vec_blob
                    """,
                    (
                        rec.chunk_id,
                        int(rec.turn_id),
                        rec.session_id,
                        rec.path,
                        rec.view_kind,
                        int(rec.sub_idx),
                        rec.role,
                        int(rec.char_start),
                        int(rec.char_end),
                        int(rec.start_line),
                        int(rec.end_line),
                        rec.source_sha256,
                        float(vec_scales[i]),
                        sqlite3.Binary(vec_blobs[i]),
                    ),
                )
                if rec.view_kind == "V_Seg" and rec.member_chunk_ids:
                    row_id = cur.execute(
                        "SELECT view_id FROM mv_views WHERE chunk_id=? AND view_kind='V_Seg' AND sub_idx=?",
                        (rec.chunk_id, int(rec.sub_idx)),
                    ).fetchone()[0]
                    cur.execute("DELETE FROM mv_segment_members WHERE seg_view_id = ?", (row_id,))
                    cur.executemany(
                        "INSERT INTO mv_segment_members (seg_view_id, chunk_id, turn_id, ord_in_seg) VALUES (?, ?, ?, ?)",
                        [(row_id, mc_id, int(mt_id), ord_i) for ord_i, (mc_id, mt_id) in enumerate(rec.member_chunk_ids)],
                    )
            if journal_generation is not None:
                cur.execute(
                    "UPDATE mv_meta SET journal_generation = ?, updated_at = ? WHERE singleton = 1",
                    (int(journal_generation), now_iso),
                )
            conn.commit()
        return n

    def checkpoint_truncate(self) -> None:
        with closing(sqlite3.connect(str(self.db_path))) as conn:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")


def load_sidecar_for_path(
    db_path: str | Path,
    path_key: str,
    *,
    expected_model_space_id: str | None = MODEL_SPACE_ID_V2,
    expected_dim: int = 512,
) -> tuple[dict[str, LoadedViewMatrix], dict[int, list[tuple[str, int]]]] | None:
    """Read-only loader for one `path` partition from a schema v2 SQLite sidecar.

    Validates `schema_version == 2`, exact 15 zero-text columns, `embed_dim == expected_dim`,
    and INT8 blob integrity; returns `None` cleanly on any missing/corrupt/mismatched DB.
    """
    p = Path(db_path)
    if not p.is_file():
        return None
    try:
        with closing(sqlite3.connect(f"file:{p.as_posix()}?mode=ro", uri=True)) as conn:
            conn.row_factory = sqlite3.Row
            cols = tuple(r[1] for r in conn.execute("PRAGMA table_info(mv_views)").fetchall())
            if cols != EXPECTED_MV_VIEWS_COLUMNS:
                return None
            meta = conn.execute("SELECT * FROM mv_meta WHERE singleton = 1").fetchone()
            if meta is None or int(meta["schema_version"]) != SCHEMA_VERSION:
                return None
            if expected_model_space_id is not None and meta["model_space_id"] != expected_model_space_id:
                return None
            dim = int(meta["embed_dim"])
            if expected_dim > 0 and dim != expected_dim:
                return None

            rows_by_kind: dict[str, list[tuple[Any, ...]]] = defaultdict(list)
            seg_vids: list[int] = []
            for row in conn.execute(
                """
                SELECT view_id, chunk_id, turn_id, session_id, view_kind, sub_idx,
                       role, char_start, char_end, start_line, end_line,
                       source_sha256, vec_scale, vec_blob
                FROM mv_views
                WHERE path = ?
                ORDER BY view_kind, turn_id, sub_idx
                """,
                (path_key,),
            ):
                vk = str(row[4])
                rows_by_kind[vk].append(tuple(row))
                if vk == "V_Seg":
                    seg_vids.append(int(row[0]))

            seg_members: dict[int, list[tuple[str, int]]] = defaultdict(list)
            if seg_vids:
                for s0 in range(0, len(seg_vids), 900):
                    chunk_ids = seg_vids[s0 : s0 + 900]
                    placeholders = ",".join("?" for _ in chunk_ids)
                    for seg_vid, c_id, t_id, _ord in conn.execute(
                        f"""
                        SELECT seg_view_id, chunk_id, turn_id, ord_in_seg
                        FROM mv_segment_members
                        WHERE seg_view_id IN ({placeholders})
                        ORDER BY seg_view_id, ord_in_seg
                        """,
                        chunk_ids,
                    ):
                        seg_members[int(seg_vid)].append((str(c_id), int(t_id)))
    except (sqlite3.DatabaseError, OSError, ValueError, TypeError):
        return None

    matrices: dict[str, LoadedViewMatrix] = {}
    for vk, rows in rows_by_kind.items():
        m = len(rows)
        q_mat = np.empty((m, dim), dtype=np.int8)
        scales = np.empty(m, dtype=np.float32)
        view_ids = np.empty(m, dtype=np.int64)
        turn_ids = np.empty(m, dtype=np.int64)
        sub_idxs = np.empty(m, dtype=np.int32)
        char_starts = np.empty(m, dtype=np.int32)
        char_ends = np.empty(m, dtype=np.int32)
        start_lines = np.empty(m, dtype=np.int32)
        end_lines = np.empty(m, dtype=np.int32)
        chunk_ids_l: list[str] = []
        session_ids: list[str] = []
        roles: list[str] = []
        shas: list[str] = []
        for idx, r in enumerate(rows):
            if not isinstance(r[13], (bytes, bytearray, memoryview)):
                return None
            arr = np.frombuffer(r[13], dtype=np.int8)
            if arr.size != dim:
                return None
            sc_v = float(r[12])
            if not math.isfinite(sc_v):
                return None
            q_mat[idx] = arr
            scales[idx] = sc_v
            view_ids[idx] = int(r[0])
            chunk_ids_l.append(str(r[1]))
            turn_ids[idx] = int(r[2])
            session_ids.append(str(r[3]))
            sub_idxs[idx] = int(r[5])
            roles.append(str(r[6]))
            char_starts[idx] = int(r[7])
            char_ends[idx] = int(r[8])
            start_lines[idx] = int(r[9])
            end_lines[idx] = int(r[10])
            shas.append(str(r[11]))
        matrices[vk] = LoadedViewMatrix(
            view_kind=vk,
            dim=dim,
            view_ids=view_ids,
            turn_ids=turn_ids,
            chunk_ids=tuple(chunk_ids_l),
            session_ids=tuple(session_ids),
            roles=tuple(roles),
            sub_idxs=sub_idxs,
            char_starts=char_starts,
            char_ends=char_ends,
            start_lines=start_lines,
            end_lines=end_lines,
            source_sha256s=tuple(shas),
            q_mat=q_mat,
            scales=scales,
        )
    return matrices, dict(seg_members)


load_sidecar_v2_for_path = load_sidecar_for_path


def is_valid_loaded_sidecar(obj: Any, *, expected_dim: int = 512) -> bool:
    """Validate an in-memory `(matrices, seg_members)` loaded sidecar tuple."""
    if not isinstance(obj, tuple) or len(obj) != 2:
        return False
    matrices, seg_members = obj
    if not isinstance(matrices, Mapping) or not isinstance(seg_members, Mapping):
        return False
    for vk, lm in matrices.items():
        if not isinstance(lm, LoadedViewMatrix):
            return False
        if expected_dim > 0 and lm.dim != expected_dim:
            return False
        if lm.q_mat.ndim != 2 or lm.q_mat.shape[1] != lm.dim:
            return False
    return True


# ---------------------------------------------------------------------------
# Fix #3: Calibrated Independent `mv_*` Feature Extraction (Strict L0 Isolation)
# ---------------------------------------------------------------------------

def score_multiview_features_v2(
    *,
    visible_turns: Sequence[TurnInput],
    query_vec_512: np.ndarray,
    loaded_sidecar: tuple[dict[str, LoadedViewMatrix], dict[int, list[tuple[str, int]]]] | None,
    min_substantive_asst_chars: int = MIN_SUBSTANTIVE_ASST_CHARS,
    sub_hit_z_thresh: float = 1.5,
    strict_seg_all_visible: bool = True,
    precomputed_sha_by_tid: Mapping[int, str] | None = None,
) -> MultiViewScoreResult:
    """Compute calibrated independent `mv_*` features strictly over visible turns.

    Guarantees:
      - NEVER modifies or overwrites `dense_cos`.
      - Fix #2 enforced both at index time AND at read time (`len(assistant_text) >= 150`).
      - Fix #3: `mv_s_a_sub_z` is computed strictly over visible turns with
        `mv_s_a_sub_valid == 1` to eliminate max-of-8 inflation.
      - Strict L0 isolation: `V_Seg` segments with any non-visible constituent turn are
        ignored when `strict_seg_all_visible=True`.
    """
    if not visible_turns:
        return MultiViewScoreResult({}, set(), set(), set(), {"n_visible": 0})

    vis_by_tid: dict[int, TurnInput] = {}
    vis_sha_by_tid: dict[int, str] = {}
    for t in visible_turns:
        vis_by_tid[t.turn_id] = t
        if precomputed_sha_by_tid is not None and t.turn_id in precomputed_sha_by_tid:
            vis_sha_by_tid[t.turn_id] = precomputed_sha_by_tid[t.turn_id]
        else:
            vis_sha_by_tid[t.turn_id] = compute_source_sha256(t.user_text, t.assistant_text)

    vis_tids = list(vis_by_tid.keys())
    vis_tid_set = set(vis_tids)

    q_f32 = np.asarray(query_vec_512, dtype=np.float32).ravel()
    qn = float(np.linalg.norm(q_f32))
    if qn > 1e-12:
        q_f32 = q_f32 / qn

    matrices: dict[str, LoadedViewMatrix] = loaded_sidecar[0] if loaded_sidecar is not None else {}
    seg_members: dict[int, list[tuple[str, int]]] = loaded_sidecar[1] if loaded_sidecar is not None else {}

    fresh_tids: set[int] = set()
    stale_tids: set[int] = set()

    raw_u: dict[int, float] = {}
    raw_qa: dict[int, float] = {}
    a_sub_list: dict[int, list[tuple[float, WinningSpan]]] = defaultdict(list)
    raw_seg: dict[int, float] = {}

    def _valid_indices(lm: LoadedViewMatrix, *, require_substantive_asst: bool = False) -> np.ndarray:
        idx_list: list[int] = []
        for i in range(lm.q_mat.shape[0]):
            tid = int(lm.turn_ids[i])
            if tid not in vis_tid_set:
                continue
            if lm.source_sha256s[i] != vis_sha_by_tid[tid]:
                stale_tids.add(tid)
                continue
            if require_substantive_asst and len(vis_by_tid[tid].assistant_text or "") < min_substantive_asst_chars:
                continue
            idx_list.append(i)
            fresh_tids.add(tid)
        return np.asarray(idx_list, dtype=np.int64)

    # 1. V_U and V_QA
    for vk, dst in (("V_U", raw_u), ("V_QA", raw_qa)):
        lm = matrices.get(vk)
        if lm is None or lm.q_mat.shape[0] == 0:
            continue
        v_idx = _valid_indices(lm)
        if v_idx.size == 0:
            continue
        dots = int8_dot_query(lm.q_mat[v_idx], lm.scales[v_idx], q_f32)
        for pos, row_i in enumerate(v_idx):
            tid = int(lm.turn_ids[row_i])
            sc = float(dots[pos])
            if math.isfinite(sc) and sc > dst.get(tid, -1e9):
                dst[tid] = sc

    # 2. V_A and V_A_sub (strictly gated by len(assistant_text) >= 150)
    all_sub_raw_vals: list[float] = []
    for vk in ("V_A", "V_A_sub"):
        lm = matrices.get(vk)
        if lm is None or lm.q_mat.shape[0] == 0:
            continue
        v_idx = _valid_indices(lm, require_substantive_asst=True)
        if v_idx.size == 0:
            continue
        dots = int8_dot_query(lm.q_mat[v_idx], lm.scales[v_idx], q_f32)
        all_sub_raw_vals.extend(float(x) for x in dots if math.isfinite(float(x)))
        for pos, row_i in enumerate(v_idx):
            tid = int(lm.turn_ids[row_i])
            sc = float(dots[pos])
            if not math.isfinite(sc):
                continue
            a_sub_list[tid].append(
                (
                    sc,
                    WinningSpan(
                        view_kind=vk,
                        role=lm.roles[row_i],
                        char_start=int(lm.char_starts[row_i]),
                        char_end=int(lm.char_ends[row_i]),
                        start_line=int(lm.start_lines[row_i]),
                        end_line=int(lm.end_lines[row_i]),
                        sub_idx=int(lm.sub_idxs[row_i]),
                        view_score=sc,
                    ),
                )
            )

    if len(all_sub_raw_vals) >= 2:
        sub_arr = np.asarray(all_sub_raw_vals, dtype=np.float64)
        sub_mu = float(sub_arr.mean())
        sub_sd = float(sub_arr.std())
        sub_hit_cut = sub_mu + sub_hit_z_thresh * sub_sd if sub_sd > 1e-9 else (sub_mu + 0.05)
    else:
        sub_hit_cut = 1.0

    # Collapse V_A/V_A_sub per visible turn & compute `mv_s_a_sub_z` STRICTLY over `mv_s_a_sub_valid == 1`
    a_max_raw: dict[int, float] = {}
    a_win_span: dict[int, WinningSpan] = {}
    a_hit_cnt: dict[int, int] = {}
    for tid, entries in a_sub_list.items():
        if tid in stale_tids:
            continue
        entries.sort(key=lambda kv: (-kv[0], kv[1].sub_idx))
        a_max_raw[tid] = entries[0][0]
        a_win_span[tid] = entries[0][1]
        a_hit_cnt[tid] = sum(1 for sc, _ in entries if sc >= sub_hit_cut)

    a_z_map: dict[int, float] = {}
    if a_max_raw:
        a_tids = list(a_max_raw.keys())
        a_vals = np.asarray([a_max_raw[t] for t in a_tids], dtype=np.float64)
        if a_vals.size >= 2:
            mu_a = float(a_vals.mean())
            sd_a = float(a_vals.std())
            if sd_a > 1e-9:
                for tid, v in zip(a_tids, a_vals):
                    a_z_map[tid] = float((v - mu_a) / sd_a)
            else:
                for tid in a_tids:
                    a_z_map[tid] = 0.0
        else:
            a_z_map[a_tids[0]] = 0.0

    # 3. V_Seg (strict L0 visibility isolation)
    lm_seg = matrices.get("V_Seg")
    if lm_seg is not None and lm_seg.q_mat.shape[0] > 0:
        vis_seg_idx: list[int] = []
        vis_seg_mems: list[list[int]] = []
        for i in range(lm_seg.q_mat.shape[0]):
            svid = int(lm_seg.view_ids[i])
            raw_mems = seg_members.get(svid, ())
            if not raw_mems:
                continue
            if strict_seg_all_visible:
                if not all(mt in vis_tid_set and mt not in stale_tids for _mc, mt in raw_mems):
                    continue
                mems = [mt for _mc, mt in raw_mems]
            else:
                mems = [mt for _mc, mt in raw_mems if mt in vis_tid_set and mt not in stale_tids]
                if not mems:
                    continue
            vis_seg_idx.append(i)
            vis_seg_mems.append(mems)
        if vis_seg_idx:
            idx_arr = np.asarray(vis_seg_idx, dtype=np.int64)
            seg_dots = int8_dot_query(lm_seg.q_mat[idx_arr], lm_seg.scales[idx_arr], q_f32)
            for pos, mems in enumerate(vis_seg_mems):
                sc = float(seg_dots[pos])
                if not math.isfinite(sc):
                    continue
                for mt in mems:
                    if sc > raw_seg.get(mt, -1e9):
                        raw_seg[mt] = sc

    # 4. Assemble exact Fix #3 feature records per visible turn
    fallback_tids: set[int] = set()
    feats_by_tid: dict[int, MultiViewTurnFeatures] = {}
    for tid in vis_tids:
        is_fresh = (tid in fresh_tids) and (tid not in stale_tids)
        if not is_fresh:
            fallback_tids.add(tid)
            feats_by_tid[tid] = MultiViewTurnFeatures(
                turn_id=tid,
                mv_present=0,
                mv_s_u=None,
                mv_s_qa=None,
                mv_s_a_sub_valid=0,
                mv_s_a_sub_raw=None,
                mv_s_a_sub_z=None,
                mv_a_sub_hit_count=0,
                mv_win_span=None,
                mv_s_seg=None,
            )
            continue

        a_valid = 1 if tid in a_max_raw else 0
        feats_by_tid[tid] = MultiViewTurnFeatures(
            turn_id=tid,
            mv_present=1,
            mv_s_u=raw_u.get(tid),
            mv_s_qa=raw_qa.get(tid),
            mv_s_a_sub_valid=a_valid,
            mv_s_a_sub_raw=a_max_raw.get(tid) if a_valid else None,
            mv_s_a_sub_z=a_z_map.get(tid) if a_valid else None,
            mv_a_sub_hit_count=a_hit_cnt.get(tid, 0) if a_valid else 0,
            mv_win_span=a_win_span.get(tid) if a_valid else None,
            mv_s_seg=raw_seg.get(tid),
        )

    return MultiViewScoreResult(
        features_by_turn=feats_by_tid,
        fresh_turn_ids=fresh_tids - stale_tids,
        stale_turn_ids=stale_tids,
        fallback_turn_ids=fallback_tids,
        diagnostics={
            "n_visible": len(vis_tids),
            "n_fresh": len(fresh_tids - stale_tids),
            "n_stale": len(stale_tids),
            "n_fallback": len(fallback_tids),
            "n_asst_valid": len(a_max_raw),
            "n_seg_scored": len(raw_seg),
        },
    )


score_multiview_features = score_multiview_features_v2


def build_mv_seg_top2_order(
    mv_res: MultiViewScoreResult,
    *,
    base_rel_by_tid: Mapping[int, float] | None = None,
    limit: int = 400,
) -> tuple[list[int], dict[int, float]]:
    """Build top-2-per-segment `mv_seg_top2` turn nomination list and score map strictly over visible turns."""
    seg_buckets: dict[float, list[int]] = defaultdict(list)
    feats = mv_res.features_by_turn
    for tid, f in feats.items():
        if f.mv_present == 1 and f.mv_s_seg is not None and math.isfinite(f.mv_s_seg):
            seg_buckets[round(float(f.mv_s_seg), 6)].append(int(tid))
    if not seg_buckets:
        return [], {}

    def _tie_key(tid: int) -> tuple[float, float, int]:
        f = feats[tid]
        primary = (
            float(f.mv_s_qa)
            if (f.mv_s_qa is not None and math.isfinite(f.mv_s_qa))
            else (float(f.mv_s_u) if (f.mv_s_u is not None and math.isfinite(f.mv_s_u)) else -1e9)
        )
        br = float(base_rel_by_tid.get(tid, 0.0)) if base_rel_by_tid is not None else 0.0
        return (-primary, -br, tid)

    out: list[int] = []
    score_map: dict[int, float] = {}
    for s_sc in sorted(seg_buckets.keys(), reverse=True):
        mems = sorted(seg_buckets[s_sc], key=_tie_key)
        for tid in mems[:2]:
            out.append(tid)
            score_map[tid] = float(feats[tid].mv_s_seg or s_sc)
            if len(out) >= limit:
                return out[:limit], score_map
    return out[:limit], score_map


# ---------------------------------------------------------------------------
# Downstream Handoff Helpers & Fix #4 Budget-Guarded Post-Pack Additive Unfolding
# ---------------------------------------------------------------------------

def recenter_assistant_window(
    assistant_text: str,
    winning_span: WinningSpan | None,
    *,
    window_chars: int = 800,
    lead_context_chars: int = 200,
) -> tuple[int, int, str]:
    """Re-center an assistant display window around `winning_span` without mutating raw text."""
    if not assistant_text:
        return 0, 0, ""
    n = len(assistant_text)
    if (
        winning_span is None
        or winning_span.role != "assistant"
        or winning_span.char_end <= window_chars
        or n <= window_chars
    ):
        end = min(n, window_chars)
        return 0, end, assistant_text[:end]

    cs = max(0, min(n, winning_span.char_start))
    ce = max(cs, min(n, winning_span.char_end))
    span_len = ce - cs
    if span_len <= window_chars:
        slack = window_chars - span_len
        lead = min(lead_context_chars, slack)
        win_start = max(0, cs - lead)
        win_end = min(n, win_start + window_chars)
        if ce > win_end:
            win_end = min(n, ce)
            win_start = max(0, win_end - window_chars)
        elif win_end - win_start < window_chars:
            win_start = max(0, win_end - window_chars)
    else:
        mid = (cs + ce) // 2
        win_start = max(0, min(n - window_chars, mid - window_chars // 2))
        win_end = min(n, win_start + window_chars)
    return win_start, win_end, assistant_text[win_start:win_end]


def find_locked_anchor_sentence_indices(
    sentence_spans: Sequence[tuple[int, int]],
    winning_span: WinningSpan | None,
) -> list[int]:
    if winning_span is None or winning_span.role != "assistant":
        return []
    cs, ce = winning_span.char_start, winning_span.char_end
    if ce <= cs:
        return []
    return [
        idx
        for idx, (s_start, s_end) in enumerate(sentence_spans)
        if s_end > cs and s_start < ce
    ]


def _extract_current_kept_indices(
    item: Any,
    observation: Any,
    text_overrides: Mapping[str, str],
    render_kept_spans_fn: Any,
    verify_fidelity_fn: Any,
) -> tuple[int, ...] | None:
    """Recover exact sentence indices currently rendered in `text_overrides[item.item_id]`."""
    cur_ovr = text_overrides.get(item.item_id)
    if cur_ovr is None:
        return None
    spans = observation.spans
    asst_marker = "\n助手："
    if asst_marker in cur_ovr:
        body = cur_ovr.split(asst_marker, 1)[1]
    elif cur_ovr.startswith("助手："):
        body = cur_ovr[len("助手：") :]
    else:
        return None

    def _fold(indices: tuple[int, ...]) -> str:
        txt, segs = render_kept_spans_fn(item.assistant_text, spans, indices)
        if not verify_fidelity_fn(item.assistant_text, segs):
            raise ValueError("Sentence fidelity mismatch")
        return f"用户：{item.user_text}\n助手：{txt}" if item.user_text else f"助手：{txt}"

    base_kept = tuple(sorted(set(observation.kept_indices)))
    if _fold(base_kept) == cur_ovr:
        return base_kept

    raw_asst = item.assistant_text
    chunks = [c for c in body.split(" [...] ") if c]
    matched: set[int] = set(base_kept)
    cursor = 0
    for ch in chunks:
        ch_clean = ch.strip()
        if not ch_clean:
            continue
        pos = raw_asst.find(ch_clean, cursor)
        if pos == -1:
            pos = raw_asst.find(ch_clean)
        if pos != -1:
            c_end = pos + len(ch_clean)
            for idx, sp in enumerate(spans):
                if sp.start >= pos - 2 and sp.end <= c_end + 2:
                    matched.add(idx)
            cursor = c_end
    cand_kept = tuple(sorted(matched))
    if cand_kept and _fold(cand_kept) == cur_ovr:
        return cand_kept
    return None


def _audit_additive_unfold_receipt(
    base: Any,
    final: Any,
    ctx: Any,
    *,
    touched_items: Mapping[str, tuple[tuple[int, ...], tuple[int, ...]]],
    budget_cap: int | None = None,
) -> dict[str, int]:
    """Fail-closed verifier for Fix #4 strictly additive post-pack unfolding."""
    from .contracts import TOTAL_BUDGET
    from .l4_renderer import DisplayOverrides, _format_item_block
    from .rc1_postpack import _plan_items, decode_block_l1

    cap = TOTAL_BUDGET if budget_cap is None else min(TOTAL_BUDGET, int(budget_cap))
    base_items = {it.item_id: it for it in _plan_items(base.plan)}
    base_ovr = dict(base.plan.text_overrides)
    base_spans = base.trace.delivered_spans
    final_spans = final.trace.delivered_spans

    final_pos: dict[str, list[tuple[int, Any]]] = {}
    for idx, sp in enumerate(final_spans):
        final_pos.setdefault(sp.item_id, []).append((idx, sp))

    old_missing = old_inv = old_dup = illegal_change = non_monotone_unfold = 0
    prev_idx = -1
    seen_counts: dict[str, int] = {}
    base_counts: dict[str, int] = {}
    for sp in base_spans:
        base_counts[sp.item_id] = base_counts.get(sp.item_id, 0) + 1
    for iid, cnt in base_counts.items():
        if len(final_pos.get(iid, [])) < cnt:
            old_dup += cnt - len(final_pos.get(iid, []))

    for sp_b in base_spans:
        iid = sp_b.item_id
        occ = seen_counts.get(iid, 0)
        seen_counts[iid] = occ + 1
        entries = final_pos.get(iid, [])
        if occ >= len(entries):
            old_missing += 1
            continue
        f_idx, sp_f = entries[occ]
        if f_idx <= prev_idx:
            old_inv += 1
        prev_idx = f_idx
        if sp_f.root_id != sp_b.root_id or sp_f.source_version != sp_b.source_version:
            old_missing += 1
            continue
        if iid in touched_items:
            orig_k, new_k = touched_items[iid]
            if not (set(orig_k) <= set(new_k)):
                non_monotone_unfold += 1
            continue
        raw_b = base.text[sp_b.char_start : sp_b.char_end]
        raw_f = final.text[sp_f.char_start : sp_f.char_end]
        if raw_f != raw_b:
            it_b = base_items[iid]
            canonical_full = _format_item_block(it_b, base_ovr)
            short_330 = _format_item_block(it_b, DisplayOverrides(base_ovr, frozenset({iid})))
            if raw_f not in (canonical_full, short_330):
                if decode_block_l1(it_b, base_ovr, raw_f, ctx) != canonical_full:
                    illegal_change += 1

    return dict(
        old_block_missing=old_missing,
        old_order_inversion=old_inv,
        old_duplicate_count_loss=old_dup,
        illegal_change=illegal_change,
        non_monotone_unfold=non_monotone_unfold,
        budget_overflow=int(final.final_tokens > cap),
    )


def apply_p0b2_postpack_unfold(
    view: Any,
    rec_base: Any,
    *,
    observations: Mapping[str, Any],
    mv_spans_by_root: Mapping[str, tuple[float, WinningSpan]],
    z_threshold: float = 2.0,
    max_sents_per_item: int = 12,
    allow_bijective_compact: bool = False,
    allow_additive_turn_append: bool = False,
    append_z_threshold: float = 2.5,
    append_max_turns: int = 2,
    append_max_sents: int = 4,
) -> tuple[Any, dict[str, int]]:
    """Fix #4: Budget-guarded, strictly additive post-pack RB-10.1 unfolding on a `v3.4.1` receipt.

    Guarantees by construction (verified by fail-closed additive audit + frame preservation):
      - NEVER evicts any baseline sentence, turn, user line, assistant line, or conflict frame.
      - ONLY unfolds missing sentences overlapping high-z (`>= z_threshold`) `mv_win_span`
        within unused token room (optionally reclaiming lossless bijective L1A/L1B slack first).
      - Fails closed to `rec_base` on any commit, budget (`<= cap`), frame, or audit check.
    """
    from ..rb_v10_distill_bala.bala_packer import render_kept_spans, verify_substring_fidelity
    from . import l1_channels as l1, l3_arbiter as l3, l4_renderer as l4
    from .contracts import ChannelKind, EvidenceItem, TOTAL_BUDGET
    from .l4_renderer import ANTI_FABRICATION_CONTRACT, DisplayOverrides, _format_item_block, count_tokens
    from .rc1_postpack import (
        build_package_l1_context,
        compact_bijective_l1,
        infer_stream_schema,
    )
    from .refill_checks import DIALOGUE_CHANNELS, delivered_items, only_replacements

    stats = dict(
        unfolded_items=0,
        unfolded_sents=0,
        appended_turns=0,
        l1_tokens_reclaimed=0,
        tokens_added=0,
        rolled_back=0,
    )
    if (
        not rec_base.commit_ok
        or rec_base.commit_reject_reason
        or not rec_base.text
        or not mv_spans_by_root
        or not view.profile.include_contract
        or not rec_base.text.endswith(ANTI_FABRICATION_CONTRACT)
    ):
        return rec_base, stats

    cap = min(TOTAL_BUDGET, view.profile.total_budget)
    base_pairs = l4._detect_self_contradictions(rec_base.plan.p1_primary, view.query)
    frame_overflow = bool(base_pairs and rec_base.final_tokens == rec_base.plan.ledger.final_tokens)

    old_items = delivered_items(rec_base)
    if old_items is None:
        return rec_base, stats
    dlg_old = [it for it in old_items if it.channel in DIALOGUE_CHANNELS]
    if not dlg_old:
        return rec_base, stats
    schema = infer_stream_schema(view, dlg_old)
    is_atomic = schema["is_atomic_stream"]

    cur_rec = rec_base
    compacted = False
    cur_ctx = build_package_l1_context(rec_base.plan, rec_base.trace.delivered_spans, "off", is_atomic_stream=is_atomic)

    def _ensure_slack(needed_toks: int) -> None:
        nonlocal cur_rec, compacted, cur_ctx
        if not allow_bijective_compact or compacted:
            return
        if cur_rec.final_tokens + needed_toks <= cap:
            return
        comp, c_aud, c_ctx = compact_bijective_l1(view, cur_rec, "bijective", is_atomic_stream=is_atomic)
        if c_aud["tokens_reclaimed"] > 0 and comp.final_tokens < cur_rec.final_tokens:
            cur_rec = comp
            compacted = True
            cur_ctx = c_ctx
            stats["l1_tokens_reclaimed"] += int(c_aud["tokens_reclaimed"])

    # Phase 1: Unfold missing sentences overlapping high-z `mv_win_span` on ALREADY-FOLDED p1_primary items
    unfold_candidates: list[tuple[float, float, int, int, Any, tuple[int, ...]]] = []
    selected_by_item: dict[str, tuple[int, ...]] = {}
    if not frame_overflow and observations:
        for rank, item in enumerate(cur_rec.plan.p1_primary):
            entry = mv_spans_by_root.get(item.span.root_id)
            if entry is None:
                continue
            z_val, wsp = entry
            if z_val < z_threshold or wsp.role != "assistant":
                continue
            obs = observations.get(item.item_id)
            if obs is None or not item.allow_assistant_compress or not item.assistant_text:
                continue
            if "```" in item.assistant_text or "[...]" in item.assistant_text:
                continue
            cur_kept = _extract_current_kept_indices(
                item, obs, cur_rec.plan.text_overrides, render_kept_spans, verify_substring_fidelity
            )
            if cur_kept is None:
                continue
            selected_by_item[item.item_id] = cur_kept
            sent_spans = [(sp.start, sp.end) for sp in obs.spans]
            overlap = find_locked_anchor_sentence_indices(sent_spans, wsp)
            cur_kept_set = set(cur_kept)
            missing = [idx for idx in overlap if idx not in cur_kept_set]
            if not missing:
                continue
            missing.sort(key=lambda idx: (-(float(obs.scores[idx]) if idx < len(obs.scores) else 0.0), idx))
            for idx in missing[:max_sents_per_item]:
                s_sc = float(obs.scores[idx]) if idx < len(obs.scores) else 0.0
                unfold_candidates.append((float(z_val), s_sc, rank, idx, obs, cur_kept))

    unfold_candidates.sort(key=lambda row: (-row[0], -row[1], row[2], row[3]))
    orig_kept_by_item: dict[str, tuple[int, ...]] = dict(selected_by_item)
    touched_items: set[str] = set()

    for _z_val, _s_sc, rank, sent_idx, obs, _orig_kept in unfold_candidates:
        plan = cur_rec.plan
        item = plan.p1_primary[rank]
        key = item.item_id
        cur_kept = selected_by_item[key]
        if sent_idx in cur_kept:
            continue
        sp = obs.spans[sent_idx]
        est_tok = max(8, count_tokens(item.assistant_text[sp.start : sp.end]))
        _ensure_slack(est_tok)
        if cur_rec.final_tokens >= cap:
            break
        new_indices = tuple(sorted((*cur_kept, sent_idx)))
        txt, segs = render_kept_spans(item.assistant_text, obs.spans, new_indices)
        if not verify_substring_fidelity(item.assistant_text, segs):
            continue
        folded_str = f"用户：{item.user_text}\n助手：{txt}" if item.user_text else f"助手：{txt}"
        overrides = plan.text_overrides
        updated = {**overrides, key: folded_str}
        if isinstance(overrides, DisplayOverrides):
            updated = DisplayOverrides(updated, overrides.compact_ids, overrides.ts_overrides)
        draft = replace(plan, text_overrides=updated)
        trial = l4.commit_and_render(
            view,
            draft,
            l1_counts=cur_rec.trace.l1_channel_counts,
            l2_primary_ids=cur_rec.trace.l2_primary_ids,
            l2_dropped=cur_rec.trace.l2_dropped,
            elapsed_ms=cur_rec.trace.elapsed_ms,
        )
        if (
            trial.commit_ok
            and not trial.commit_reject_reason
            and trial.final_tokens <= cap
            and trial.text.count("【作答契约】") == 1
            and trial.text.endswith(ANTI_FABRICATION_CONTRACT)
            and l4._detect_self_contradictions(draft.p1_primary, view.query) == base_pairs
            and only_replacements(cur_rec, trial, {key: _format_item_block(item, updated)})
        ):
            cur_rec = trial
            selected_by_item[key] = new_indices
            stats["unfolded_sents"] += 1
            touched_items.add(key)

    stats["unfolded_items"] = len(touched_items)

    # Phase 2 (Optional): Strictly additive append of undelivered high-z `mv_win_span` turns into remaining room
    if allow_additive_turn_append and not frame_overflow and append_max_turns > 0:
        delivered_roots = {sp.root_id for sp in cur_rec.trace.delivered_spans}
        rec_map = {r.record_id: r for r in view.records}
        used: set[str] = set()
        coords: list[Any] = []
        quoted: set[str] = set()
        for it in (
            *cur_rec.plan.p1_primary,
            *cur_rec.plan.p1_anchored,
            *cur_rec.plan.p2_verbatim,
            *cur_rec.plan.p2_events,
            *cur_rec.plan.p2_broad,
            *cur_rec.plan.p3_neighbors,
            *cur_rec.plan.p3_recent,
        ):
            l3._register_packed(it, used, coords, quoted)

        rb10 = l3._load_rb10_pruner()
        cand_roots = [
            (z_val, rid, wsp)
            for rid, (z_val, wsp) in mv_spans_by_root.items()
            if z_val >= append_z_threshold and wsp.role == "assistant" and rid not in delivered_roots and rid in rec_map
        ]
        cand_roots.sort(key=lambda x: (-x[0], x[1]))

        appended = 0
        for z_val, rid, wsp in cand_roots[: append_max_turns * 3]:
            if appended >= append_max_turns:
                break
            r = rec_map[rid]
            c_item = EvidenceItem(
                item_id=r.record_id,
                channel=ChannelKind.DIALOGUE,
                text=l1._format_dialogue_text(r, pair_enabled=view.profile.enable_dialogue_pairing),
                score=float(z_val),
                span=l1._make_span(r),
                timestamp=r.timestamp,
                known_at=r.known_at,
                turn=r.turn,
                session_id=r.session_id,
                user_text=r.user_text,
                assistant_text=r.assistant_text,
                supersedes_ids=r.supersedes_ids,
                allow_assistant_compress=bool(r.assistant_text),
                embedding=r.embedding,
                date_clue_text=r.extra.get("date_clue_text", ""),
                entity_keys=r.entity_keys,
            )
            if l3._is_duplicate_of_packed(c_item, used, coords, quoted):
                continue

            plan = cur_rec.plan
            overrides = plan.text_overrides
            full_est = count_tokens(_format_item_block(c_item, {}))
            _ensure_slack(min(full_est, 220))
            room = cap - cur_rec.final_tokens
            if room < 40:
                break

            draft_ovr = overrides
            if full_est > room and c_item.assistant_text and rb10 is not None:
                _, _, split_fn, _, _ = rb10
                spans = split_fn(c_item.assistant_text)
                if spans:
                    sent_spans = [(sp.start, sp.end) for sp in spans]
                    ov_idxs = find_locked_anchor_sentence_indices(sent_spans, wsp)[:append_max_sents]
                    if ov_idxs:
                        kept = tuple(sorted(set(ov_idxs)))
                        txt, segs = render_kept_spans(c_item.assistant_text, spans, kept)
                        if verify_substring_fidelity(c_item.assistant_text, segs):
                            folded_str = f"用户：{c_item.user_text}\n助手：{txt}" if c_item.user_text else f"助手：{txt}"
                            upd = {**overrides, c_item.item_id: folded_str}
                            if isinstance(overrides, DisplayOverrides):
                                upd = DisplayOverrides(upd, overrides.compact_ids, overrides.ts_overrides)
                            draft_ovr = upd

            if compacted and cur_ctx.l1b_eligible:
                re_ctx = build_package_l1_context(
                    rec_base.plan,
                    rec_base.trace.delivered_spans,
                    "bijective",
                    is_atomic_stream=is_atomic,
                    extra_items=(c_item,),
                )
                if not re_ctx.l1b_eligible:
                    continue

            draft = replace(plan, p1_primary=(*plan.p1_primary, c_item), text_overrides=draft_ovr)
            trial = l4.commit_and_render(
                view,
                draft,
                l1_counts=cur_rec.trace.l1_channel_counts,
                l2_primary_ids=cur_rec.trace.l2_primary_ids,
                l2_dropped=cur_rec.trace.l2_dropped,
                elapsed_ms=cur_rec.trace.elapsed_ms,
            )
            if (
                trial.commit_ok
                and not trial.commit_reject_reason
                and trial.final_tokens <= cap
                and trial.text.count("【作答契约】") == 1
                and trial.text.endswith(ANTI_FABRICATION_CONTRACT)
                and l4._detect_self_contradictions(draft.p1_primary, view.query) == base_pairs
            ):
                cur_rec = trial
                delivered_roots.add(c_item.span.root_id)
                l3._register_packed(c_item, used, coords, quoted)
                appended += 1
                stats["appended_turns"] += 1

    if stats["unfolded_sents"] == 0 and stats["appended_turns"] == 0:
        return rec_base, stats

    touched_map = {k: (orig_kept_by_item[k], selected_by_item[k]) for k in touched_items}
    da = _audit_additive_unfold_receipt(rec_base, cur_rec, cur_ctx, touched_items=touched_map, budget_cap=cap)
    if any(da.values()):
        stats["rolled_back"] = 1
        stats["unfolded_items"] = 0
        stats["unfolded_sents"] = 0
        stats["appended_turns"] = 0
        return rec_base, stats

    stats["tokens_added"] = int(cur_rec.final_tokens - rec_base.final_tokens)
    return cur_rec, stats


__all__ = [
    "EXPECTED_MV_VIEWS_COLUMNS",
    "MIN_SUBSTANTIVE_ASST_CHARS",
    "MODEL_SPACE_ID_V2",
    "MV_FEATURE_KEYS",
    "LoadedViewMatrix",
    "MicroChunk",
    "MultiViewScoreResult",
    "MultiViewSidecarStoreV2",
    "MultiViewTurnFeatures",
    "SCHEMA_VERSION",
    "SHORT_USER_HEADER_OMIT_CHARS",
    "TurnInput",
    "VALID_ROLES",
    "VALID_VIEW_KINDS",
    "ViewRecord",
    "WinningSpan",
    "apply_p0b2_postpack_unfold",
    "build_clean_header",
    "build_mv_seg_top2_order",
    "build_topic_segments_v2",
    "build_turn_views_v2",
    "compute_source_sha256",
    "dequantize_sym_int8",
    "derive_mrl_qvec_512",
    "detect_boilerplate_strip_start",
    "estimate_bilingual_tokens",
    "find_locked_anchor_sentence_indices",
    "format_prefix_eos_subchunk",
    "int8_dot_query",
    "is_valid_loaded_sidecar",
    "load_sidecar_for_path",
    "load_sidecar_v2_for_path",
    "micro_chunk_assistant",
    "quantize_matrix_sym_int8",
    "quantize_sym_int8",
    "recenter_assistant_window",
    "score_multiview_features",
    "score_multiview_features_v2",
    "verify_sidecar_zero_plaintext_schema",
]
