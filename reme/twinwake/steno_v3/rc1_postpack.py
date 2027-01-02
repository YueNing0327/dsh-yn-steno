"""Steno 3.4 Stage 1 (RC1.2) — Bijective L1A/L1B Lossless Expansion & Supplementary S1 Post-Pack.

Pure native production module inside `reme.twinwake.steno_v3` (zero external harness dependencies).
Env-gated, fail-closed, strictly append-only, and byte-reversibly audited:
  - STENO_34_ENABLED     = 1 | 0                 (default 1; 0 -> exact 3.3.0 bypass)
  - STENO_34_L1_MODE     = bijective | strict | off  (default bijective)
  - STENO_34_TT_MODE     = standard | soft_bridge | off  (default standard)
  - STENO_34_TT_CAP      = 0..8                  (default 4)
  - STENO_34_P2_MONOTONE = 1 | 0                 (default 1; handled in balanced_refill.py)
"""
from __future__ import annotations

from .diagnostic_events import Stage, observed

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import math
import os
import re
from typing import Any, Mapping, Sequence

from . import l1_channels as l1, l3_arbiter as l3, l4_renderer as l4
from .contracts import AuthorizedView, ChannelKind, EvidenceItem, RenderReceipt, TOTAL_BUDGET
from .p1_display import original_block
from .l4_renderer import ANTI_FABRICATION_CONTRACT, DisplayOverrides, _format_item_block, count_tokens
from .refill_checks import DIALOGUE_CHANNELS, delivered_items

EXACT_MIDNIGHT_Z_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})T00:00:00Z$")
EXACT_MIDNIGHT_PLUS00_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})T00:00:00\+00:00$")
EXACT_MIN_TZ_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2}):00(Z|[+-]\d{2}:\d{2})$")
SHORT_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
SHORT_MIN_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}) (\d{2}:\d{2})$")

UPDATE_NEG_RE = re.compile(
    r"(?:取消|作废|改期|改为|改成|改到|换成|改交|改回|交接|转交|免交|不用交|不用再|不要再|不再|已经交|已交|回执|完成|做完|恢复|最后确认|确认|最新|新增|增加|顺延|推迟|提前|截止|报到|开船|前夕|没有|并非|不是|否认|改口|其实|实际上|cancel|reschedul|postpon|replac|switch|instead|no longer|never|not |already|updat|chang|confirm|complet|done|revok|waiv)",
    re.I,
)
NUM_DATE_RE = re.compile(r"(?:\d{1,4}[-/年]\d{1,2}(?:[-/月]\d{1,2})?|\b\d+(?:\.\d+)?\b)")
_COMPACT_MIN = 3900


@dataclass(frozen=True)
class RC1Flags:
    enabled: bool = True
    l1_mode: str = "bijective"
    tt_mode: str = "standard"
    tt_cap: int = 4
    tt_min_score: float = 0.60
    soft_bridge_bonus: float = 0.12
    soft_bridge_max_gap: int = 6
    p2_monotone: bool = True

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "RC1Flags":
        e = os.environ if env is None else env
        raw_en = str(e.get("STENO_34_ENABLED", "1")).strip().lower()
        enabled = raw_en in ("1", "true", "on", "yes")
        raw_l1 = str(e.get("STENO_34_L1_MODE", "bijective")).strip().lower()
        l1_mode = raw_l1 if raw_l1 in ("bijective", "strict", "off") else "strict"
        raw_tt = str(e.get("STENO_34_TT_MODE", "standard")).strip().lower()
        tt_mode = raw_tt if raw_tt in ("standard", "soft_bridge", "off") else "standard"
        try:
            tt_cap = max(0, min(8, int(str(e.get("STENO_34_TT_CAP", "4")).strip())))
        except ValueError:
            tt_cap = 4
        raw_p2 = str(e.get("STENO_34_P2_MONOTONE", "1")).strip().lower()
        p2_monotone = raw_p2 in ("1", "true", "on", "yes")
        return cls(
            enabled=enabled,
            l1_mode=l1_mode,
            tt_mode=tt_mode,
            tt_cap=tt_cap,
            p2_monotone=p2_monotone,
        )


@dataclass(frozen=True)
class PackageL1Context:
    mode: str
    l1a_suffix: str | None
    l1b_tz: str | None
    l1b_anchor_item_id: str | None
    l1b_eligible: bool
    l1a_eligible: bool


def _plan_items(plan: Any) -> tuple[EvidenceItem, ...]:
    return (
        *plan.p1_primary,
        *plan.p1_anchored,
        *plan.p2_verbatim,
        *plan.p2_events,
        *plan.p2_broad,
        *plan.p3_neighbors,
        *plan.p3_recent,
    )


def infer_stream_schema(view: AuthorizedView, delivered: Sequence[EvidenceItem]) -> dict[str, bool]:
    if not delivered:
        return dict(is_paired_stream=True, is_atomic_stream=False, is_coarse_date_stream=False, has_all_ts=False)

    def _has_asst(obj: Any) -> bool:
        a = getattr(obj, "assistant_text", None)
        return isinstance(a, str) and bool(a.strip())

    deliv_has_asst = any(_has_asst(it) for it in delivered)
    src_has_asst = False
    if not deliv_has_asst and view.records:
        deliv_ids = {it.item_id for it in delivered}
        for r in view.records:
            if r.record_id in deliv_ids and _has_asst(r):
                src_has_asst = True
                break
        if not src_has_asst:
            sample = list(view.records[:64]) + list(view.records[-64:])
            src_has_asst = any(_has_asst(r) for r in sample)

    is_paired = deliv_has_asst or src_has_asst
    is_atomic = not is_paired
    dlg_ts = [it.timestamp for it in delivered]
    has_all_ts = bool(dlg_ts) and all(isinstance(t, str) and bool(t.strip()) for t in dlg_ts)
    if has_all_ts:
        all_z = all(bool(EXACT_MIDNIGHT_Z_RE.match(t)) for t in dlg_ts)
        all_p0 = all(bool(EXACT_MIDNIGHT_PLUS00_RE.match(t)) for t in dlg_ts)
        is_coarse = all_z or all_p0
    else:
        is_coarse = False
    return dict(
        is_paired_stream=is_paired,
        is_atomic_stream=is_atomic,
        is_coarse_date_stream=is_coarse,
        has_all_ts=has_all_ts,
    )


def build_package_l1_context(
    plan: Any,
    delivered_spans: tuple[Any, ...],
    mode: str,
    *,
    is_atomic_stream: bool,
    extra_items: tuple[EvidenceItem, ...] = (),
) -> PackageL1Context:
    if mode not in ("off", "strict", "bijective"):
        mode = "off"
    if mode == "off":
        return PackageL1Context("off", None, None, None, False, False)

    by_id = {it.item_id: it for it in _plan_items(plan)}
    ordered_dlg = [
        by_id[sp.item_id]
        for sp in delivered_spans
        if sp.item_id in by_id and by_id[sp.item_id].channel in DIALOGUE_CHANNELS
    ]
    all_dlg = ordered_dlg + [it for it in extra_items if it.channel in DIALOGUE_CHANNELS]
    ts_list = [it.timestamp for it in all_dlg if isinstance(it.timestamp, str) and it.timestamp]

    if not ts_list or len(ts_list) != len(all_dlg):
        return PackageL1Context(mode, None, None, None, False, False)

    l1a_suffix = None
    if all(bool(EXACT_MIDNIGHT_Z_RE.match(t)) for t in ts_list):
        l1a_suffix = "T00:00:00Z"
    elif all(bool(EXACT_MIDNIGHT_PLUS00_RE.match(t)) for t in ts_list):
        l1a_suffix = "T00:00:00+00:00"
    l1a_eligible = (l1a_suffix is not None) and (is_atomic_stream or mode == "bijective")

    l1b_tz = None
    l1b_anchor = None
    l1b_eligible = False
    if mode == "bijective" and not l1a_eligible:
        tzs: set[str] = set()
        ok = True
        for t in ts_list:
            m = EXACT_MIN_TZ_RE.match(t)
            if not m:
                ok = False
                break
            tzs.add(m.group(3))
        if ok and len(tzs) == 1 and ordered_dlg:
            # RC1.2 fix: exact l4_renderer chronology key `(timestamp or "", turn if turn is not None else 0, item_id)`
            min_ts_item = min(
                all_dlg,
                key=lambda x: (x.timestamp or "", x.turn if x.turn is not None else 0, x.item_id),
            )
            l1b_tz = tzs.pop()
            l1b_anchor = min_ts_item.item_id
            l1b_eligible = True

    return PackageL1Context(mode, l1a_suffix, l1b_tz, l1b_anchor, l1b_eligible, l1a_eligible)


def _split_status_suffix(item: EvidenceItem) -> str:
    st_tag = item.metadata.get("status_tag") if isinstance(item.metadata, Mapping) else None
    if st_tag in l4._STATUS_LABELS:
        return f" | {l4._STATUS_LABELS[st_tag]}"
    return ""


def _shortened_ts(item: EvidenceItem, ctx: PackageL1Context) -> str | None:
    if item.channel not in DIALOGUE_CHANNELS or not item.timestamp:
        return None
    ts = item.timestamp
    if ctx.l1a_eligible and ctx.l1a_suffix and ts.endswith(ctx.l1a_suffix):
        date_part = ts[: -len(ctx.l1a_suffix)]
        if SHORT_DATE_RE.match(date_part):
            return date_part
    elif ctx.l1b_eligible and ctx.l1b_tz and item.item_id != ctx.l1b_anchor_item_id:
        m = EXACT_MIN_TZ_RE.match(ts)
        if m and m.group(3) == ctx.l1b_tz:
            return f"{m.group(1)} {m.group(2)}"
    return None


def decode_block_l1(item: EvidenceItem, base_overrides: Mapping[str, str], encoded_block: str, ctx: PackageL1Context) -> str:
    """Deterministically invert an L1A/L1B + 3.3.0-shortened block back to its canonical uncompacted L4 block."""
    if item.channel not in DIALOGUE_CHANNELS:
        return encoded_block

    st_suffix = _split_status_suffix(item)
    cur = encoded_block
    recovered_ts: str | None = None

    if item.item_id in base_overrides:
        body = base_overrides[item.item_id]
        if cur.endswith("] " + body) and cur.startswith("["):
            inner = cur[1 : len(cur) - len("] " + body)]
            ts_part = inner[: -len(st_suffix)] if (st_suffix and inner.endswith(st_suffix)) else inner
            if ctx.l1a_eligible and ctx.l1a_suffix and SHORT_DATE_RE.match(ts_part):
                recovered_ts = ts_part + ctx.l1a_suffix
                cur = f"[{recovered_ts}{st_suffix}] " + body
            elif ctx.l1b_eligible and ctx.l1b_tz and SHORT_MIN_RE.match(ts_part):
                m = SHORT_MIN_RE.match(ts_part)
                assert m is not None
                recovered_ts = f"{m.group(1)}T{m.group(2)}:00{ctx.l1b_tz}"
                cur = f"[{recovered_ts}{st_suffix}] " + body
    else:
        if item.user_text and cur.startswith("[user @ "):
            if item.assistant_text:
                a_short_sep = "\n[assistant] " + item.assistant_text
                if cur.endswith(a_short_sep):
                    u_line = cur[: -len(a_short_sep)]
                    a_part = a_short_sep
                    had_short330 = True
                else:
                    idx_nl = cur.rfind("\n[assistant @ ", 0, len(cur) - len(item.assistant_text))
                    u_line = cur[:idx_nl] if idx_nl != -1 else cur
                    a_part = cur[idx_nl:] if idx_nl != -1 else ""
                    had_short330 = False
            else:
                u_line = cur
                a_part = ""
                had_short330 = False

            u_tail = f"{st_suffix}] {item.user_text}"
            if u_line.endswith(u_tail):
                ts_part = u_line[len("[user @ ") : len(u_line) - len(u_tail)]
                if ctx.l1a_eligible and ctx.l1a_suffix and SHORT_DATE_RE.match(ts_part):
                    recovered_ts = ts_part + ctx.l1a_suffix
                    u_line = f"[user @ {recovered_ts}{u_tail}"
                elif ctx.l1b_eligible and ctx.l1b_tz and SHORT_MIN_RE.match(ts_part):
                    m = SHORT_MIN_RE.match(ts_part)
                    assert m is not None
                    recovered_ts = f"{m.group(1)}T{m.group(2)}:00{ctx.l1b_tz}"
                    u_line = f"[user @ {recovered_ts}{u_tail}"
                else:
                    recovered_ts = ts_part
                if had_short330 and recovered_ts:
                    a_part = f"\n[assistant @ {recovered_ts}] {item.assistant_text}"
                cur = u_line + a_part
        elif item.assistant_text and not item.user_text and cur.startswith("[assistant @ "):
            a_tail = f"] {item.assistant_text}"
            if cur.endswith(a_tail):
                ts_part = cur[len("[assistant @ ") : len(cur) - len(a_tail)]
                if ctx.l1a_eligible and ctx.l1a_suffix and SHORT_DATE_RE.match(ts_part):
                    recovered_ts = ts_part + ctx.l1a_suffix
                    cur = f"[assistant @ {recovered_ts}{a_tail}"
                elif ctx.l1b_eligible and ctx.l1b_tz and SHORT_MIN_RE.match(ts_part):
                    m = SHORT_MIN_RE.match(ts_part)
                    assert m is not None
                    recovered_ts = f"{m.group(1)}T{m.group(2)}:00{ctx.l1b_tz}"
                    cur = f"[assistant @ {recovered_ts}{a_tail}"
    return cur


def compact_bijective_l1(
    view: AuthorizedView,
    base: RenderReceipt,
    mode: str,
    *,
    is_atomic_stream: bool,
    extra_items: tuple[EvidenceItem, ...] = (),
) -> tuple[RenderReceipt, dict[str, int], PackageL1Context]:
    audit = dict(l1a_blocks=0, l1b_blocks=0, short330_blocks=0, roundtrip_fail=0, tokens_reclaimed=0)
    ctx = build_package_l1_context(
        base.plan, base.trace.delivered_spans, mode, is_atomic_stream=is_atomic_stream, extra_items=extra_items
    )
    if mode == "off" or not base.commit_ok or base.commit_reject_reason:
        return base, audit, ctx

    plan = base.plan
    base_ovr = dict(plan.text_overrides)
    compact_ids = set(plan.text_overrides.compact_ids) if isinstance(plan.text_overrides, DisplayOverrides) else set()
    ts_ovr = dict(plan.text_overrides.ts_overrides) if isinstance(plan.text_overrides, DisplayOverrides) else {}
    by_id = {it.item_id: it for it in _plan_items(plan)}

    changed = 0
    for sp in base.trace.delivered_spans:
        it = by_id.get(sp.item_id)
        if it is None or it.channel not in DIALOGUE_CHANNELS:
            continue
        canonical_full = _format_item_block(it, base_ovr)
        cand_compact = set(compact_ids)
        cand_ts = dict(ts_ovr)
        if it.user_text and it.assistant_text and it.item_id not in base_ovr and it.timestamp:
            cand_compact.add(it.item_id)
        short_ts = _shortened_ts(it, ctx)
        if short_ts is not None:
            cand_ts[it.item_id] = short_ts
        test_ovr = DisplayOverrides(base_ovr, frozenset(cand_compact), cand_ts)
        enc_blk = _format_item_block(it, test_ovr)
        cur_blk = _format_item_block(it, plan.text_overrides)
        if enc_blk == cur_blk:
            continue
        if decode_block_l1(it, base_ovr, enc_blk, ctx) != canonical_full:
            audit["roundtrip_fail"] += 1
            continue
        compact_ids = cand_compact
        ts_ovr = cand_ts
        changed += 1
        if short_ts is not None:
            if ctx.l1a_eligible:
                audit["l1a_blocks"] += 1
            elif ctx.l1b_eligible:
                audit["l1b_blocks"] += 1
        else:
            audit["short330_blocks"] += 1

    if changed == 0:
        return base, audit, ctx

    new_ovr = DisplayOverrides(base_ovr, frozenset(compact_ids), ts_ovr)
    new_plan = replace(plan, text_overrides=new_ovr)
    res = l4.commit_and_render(
        view,
        new_plan,
        l1_counts=base.trace.l1_channel_counts,
        l2_primary_ids=base.trace.l2_primary_ids,
        l2_dropped=base.trace.l2_dropped,
        elapsed_ms=base.trace.elapsed_ms,
    )
    if (
        res.commit_ok
        and not res.commit_reject_reason
        and res.final_tokens < base.final_tokens
        and len(res.trace.delivered_spans) == len(base.trace.delivered_spans)
        and res.text.count("【作答契约】") == 1
        and res.text.endswith(ANTI_FABRICATION_CONTRACT)
    ):
        audit["tokens_reclaimed"] = base.final_tokens - res.final_tokens
        return res, audit, ctx
    return base, audit, ctx


def dual_audit_receipt(base: RenderReceipt, final: RenderReceipt, ctx: PackageL1Context) -> dict[str, int]:
    base_items = {it.item_id: it for it in _plan_items(base.plan)}
    base_ovr = dict(base.plan.text_overrides)
    base_spans = base.trace.delivered_spans
    final_spans = final.trace.delivered_spans

    final_pos: dict[str, list[tuple[int, Any]]] = {}
    for idx, sp in enumerate(final_spans):
        final_pos.setdefault(sp.item_id, []).append((idx, sp))

    old_missing = old_inv = old_dup = illegal_hdr = rt_fail = 0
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
        raw_b = original_block(base.text[sp_b.char_start : sp_b.char_end], sp_b)
        raw_f = original_block(final.text[sp_f.char_start : sp_f.char_end], sp_f)
        if raw_f != raw_b:
            it_b = base_items[iid]
            canonical_full = _format_item_block(it_b, base_ovr)
            short_330 = _format_item_block(it_b, DisplayOverrides(base_ovr, frozenset({iid})))
            if raw_f not in (canonical_full, short_330):
                if decode_block_l1(it_b, base_ovr, raw_f, ctx) != canonical_full:
                    rt_fail += 1
                    illegal_hdr += 1

    return dict(
        old_block_missing=old_missing,
        old_order_inversion=old_inv,
        old_duplicate_count_loss=old_dup,
        illegal_header_change=illegal_hdr,
        header_roundtrip_fail=rt_fail,
        budget_overflow=int(final.final_tokens > TOTAL_BUDGET),
    )


def _utc(ts: str | None) -> datetime | None:
    if not isinstance(ts, str) or not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts)
        return dt.astimezone(timezone.utc) if dt.tzinfo is not None else None
    except (ValueError, OverflowError):
        return None


def _make_dialogue_item(rec: Any, vec_score: float, pair_enabled: bool) -> EvidenceItem:
    return EvidenceItem(
        item_id=rec.record_id,
        channel=ChannelKind.DIALOGUE,
        text=l1._format_dialogue_text(rec, pair_enabled=pair_enabled),
        score=float(vec_score),
        span=l1._make_span(rec),
        timestamp=rec.timestamp,
        known_at=rec.known_at,
        turn=rec.turn,
        session_id=rec.session_id,
        user_text=rec.user_text,
        assistant_text=rec.assistant_text,
        supersedes_ids=rec.supersedes_ids,
        allow_assistant_compress=bool(rec.assistant_text),
        embedding=rec.embedding,
        date_clue_text=rec.extra.get("date_clue_text", ""),
        entity_keys=rec.entity_keys,
    )


def generate_rc1_candidates_from_view(
    view: AuthorizedView,
    vec_scores: Mapping[str, float],
    native_r4: Mapping[str, float],
    refill_vectors: Mapping[str, Sequence[float]] | None,
    flags: RC1Flags,
    *,
    _request_bm25: tuple[AuthorizedView, Sequence[float]] | None = None,
) -> dict[str, tuple[float, str, frozenset[str]]]:
    """Native view-based supplementary S1 candidate generator outside `native_r4` (pure CPU, 0 LLM)."""
    if not flags.enabled or not view.records or not native_r4 or len(native_r4) >= len(view.records):
        return {}
    records = view.records
    n_docs = len(records)
    id_to_idx = {r.record_id: i for i, r in enumerate(records)}
    native_set = set(native_r4.keys())

    bm25 = (
        _request_bm25[1]
        if _request_bm25 is not None and _request_bm25[0] is view
        else l1._bm25f_scores(view.query, records)
    )
    dense = [float(vec_scores.get(r.record_id, 0.0)) for r in records]
    lex_order = sorted((i for i in range(n_docs) if bm25[i] > 0.0), key=lambda i: (-bm25[i], i))

    def _rec_vec(idx: int) -> Sequence[float] | None:
        r = records[idx]
        if refill_vectors and r.record_id in refill_vectors:
            return refill_vectors[r.record_id]
        return r.embedding

    r4_order = sorted(
        (rid for rid in native_r4 if rid in id_to_idx),
        key=lambda rid: (-float(native_r4[rid]), id_to_idx[rid]),
    )
    r4_top15 = [id_to_idx[rid] for rid in r4_order[:15]]
    out: dict[str, tuple[float, str, frozenset[str]]] = {}

    def put(idx: int, sc: float, tag: str, anchors: frozenset[str] = frozenset()) -> None:
        rid = records[idx].record_id
        if rid in native_set:
            return
        if rid not in out:
            out[rid] = (float(sc), tag, anchors)
        else:
            osc, otag, oanc = out[rid]
            merged = oanc | anchors
            out[rid] = (float(sc), tag, merged) if sc > osc else (osc, otag, merged)

    # Track 1: BM25F floor rescue (up to 16 outside native_r4)
    b_added = 0
    for rk, idx in enumerate(lex_order[:60], 1):
        if records[idx].record_id not in native_set:
            put(idx, 0.70 * (1.0 - rk / 61.0) + 0.30 * max(0.0, dense[idx]), "bm25_floor")
            b_added += 1
            if b_added >= 16:
                break

    # Track 2: Asymmetric same-session TextTiling around R4 Top-15 (up to 36)
    if flags.tt_mode != "off" and r4_top15:
        tt_scores: dict[int, tuple[float, str]] = {}
        tt_anchors: dict[int, set[str]] = defaultdict(set)
        for rk_a, ai in enumerate(r4_top15, 1):
            w_a = 1.0 / math.log2(rk_a + 1.0)
            a_sess = records[ai].session_id
            a_vec = _rec_vec(ai)
            a_rid = records[ai].record_id
            for direction, max_step, decay in ((-1, 8, 0.14), (+1, 16, 0.09)):
                low_streak = 0
                for step in range(1, max_step + 1):
                    j = ai + direction * step
                    if j < 0 or j >= n_docs or records[j].session_id != a_sess:
                        break
                    cos_a = l1.cosine_sim(a_vec, _rec_vec(j))
                    u_j = records[j].user_text or ""
                    has_upd = bool(UPDATE_NEG_RE.search(u_j))
                    is_short = len(u_j) < 12 and not has_upd
                    if cos_a < 0.28 and not (direction > 0 and has_upd):
                        if not is_short:
                            low_streak += 1
                        if low_streak >= 2:
                            break
                        continue
                    low_streak = 0
                    if records[j].record_id in native_set or is_short:
                        continue
                    eff_d = decay * (0.5 if (direction > 0 and has_upd) else 1.0)
                    cue_b = 0.22 if (direction > 0 and has_upd) else 0.0
                    sc = w_a * (0.50 * math.exp(-eff_d * step) + 0.30 * max(0.0, cos_a) + 0.20 * max(0.0, dense[j]) + cue_b)
                    tag = "tt_fwd" if direction > 0 else "tt_bwd"
                    tt_anchors[j].add(a_rid)
                    if j not in tt_scores or sc > tt_scores[j][0]:
                        tt_scores[j] = (sc, tag)
        ranked_tt = sorted(
            ((sc + (0.14 if len(tt_anchors[j]) >= 2 else 0.0), j, tag, frozenset(tt_anchors[j]))
             for j, (sc, tag) in tt_scores.items()),
            key=lambda x: (-x[0], x[1]),
        )
        for sc_tot, j, tag, ancs in ranked_tt[:36]:
            put(j, sc_tot, tag, ancs)

    # Track 3: R4-anchored latest-turn guard (last 3 turns, vec >= 0.54)
    if r4_top15 and n_docs >= 2:
        top10 = r4_top15[:10]
        anchor_toks: set[str] = set()
        for ai in top10:
            anchor_toks.update(l1.bilingual_tokens(records[ai].user_text or ""))
        for j in range(max(0, n_docs - 3), n_docs):
            if records[j].record_id in native_set or dense[j] < 0.54:
                continue
            vj = _rec_vec(j)
            max_cos = max((l1.cosine_sim(_rec_vec(ai), vj) for ai in top10), default=0.0)
            toks_j = set(l1.bilingual_tokens(records[j].user_text or ""))
            if max_cos >= 0.65 or len(toks_j & anchor_toks) >= 2:
                put(j, 0.55 + 0.30 * max_cos, "latest_r4")

    return out


@observed(Stage.POSTPACK)
def apply_rc1_postpack(
    view: AuthorizedView,
    rec_base: RenderReceipt,
    *,
    vec_scores: Mapping[str, float],
    native_r4: Mapping[str, float] | None,
    refill_vectors: Mapping[str, Sequence[float]] | None = None,
    flags: RC1Flags | None = None,
    _request_bm25: tuple[AuthorizedView, Sequence[float]] | None = None,
) -> RenderReceipt:
    """Fail-closed, byte-reversibly audited Steno 3.4 RC1.2 post-pack.

    Returns `rec_base` untouched whenever disabled, no candidates accepted, or any dual-audit check fails.
    """
    fl = flags if flags is not None else RC1Flags.from_env()
    if (
        not fl.enabled
        or not rec_base.commit_ok
        or rec_base.commit_reject_reason
        or not rec_base.text
        or not native_r4
        or not view.profile.include_contract
        or not rec_base.text.endswith(ANTI_FABRICATION_CONTRACT)
    ):
        return rec_base

    try:
        old = delivered_items(rec_base)
        if old is None:
            return rec_base
        dlg_old = [it for it in old if it.channel in DIALOGUE_CHANNELS]
        if not dlg_old:
            return rec_base

        s1_cands = generate_rc1_candidates_from_view(
            view, vec_scores, native_r4, refill_vectors, fl, _request_bm25=_request_bm25,
        )
        if not s1_cands:
            return rec_base

        schema = infer_stream_schema(view, dlg_old)
        is_atomic = schema["is_atomic_stream"]
        is_coarse = schema["is_coarse_date_stream"]

        delivered_roots = {sp.root_id for sp in rec_base.trace.delivered_spans}
        delivered_p1_ids = {it.item_id for it in rec_base.plan.p1_primary}
        base_pairs = l4._detect_self_contradictions(rec_base.plan.p1_primary, view.query)
        rec_map = {r.record_id: r for r in view.records}
        cap = min(TOTAL_BUDGET, view.profile.total_budget)

        cand_items: list[tuple[EvidenceItem, float, str, frozenset[str]]] = []
        for rid, (sc, tag, ancs) in sorted(s1_cands.items(), key=lambda kv: (-kv[1][0], kv[0])):
            if rid in delivered_roots or rid not in rec_map:
                continue
            cand_items.append(
                (_make_dialogue_item(rec_map[rid], vec_scores.get(rid, 0.0), view.profile.enable_dialogue_pairing), sc, tag, ancs)
            )
        if not cand_items:
            return rec_base

        cur_rec = rec_base
        compacted_here = False
        cur_ctx = build_package_l1_context(rec_base.plan, rec_base.trace.delivered_spans, "off", is_atomic_stream=is_atomic)
        used: set[str] = set()
        coords: list[EvidenceItem] = []
        quoted: set[str] = set()
        for it in _plan_items(cur_rec.plan):
            l3._register_packed(it, used, coords, quoted)

        accepted = 0

        def _try_append(c_item: EvidenceItem) -> bool:
            nonlocal cur_rec, compacted_here, cur_ctx, accepted
            if l3._is_duplicate_of_packed(c_item, used, coords, quoted):
                return False
            est = count_tokens(_format_item_block(c_item, {}))
            trial_base = cur_rec
            if trial_base.final_tokens + est > cap and not compacted_here and trial_base.final_tokens >= _COMPACT_MIN:
                if fl.l1_mode in ("bijective", "strict"):
                    comp, c_aud, c_ctx = compact_bijective_l1(
                        view, trial_base, fl.l1_mode, is_atomic_stream=is_atomic, extra_items=(c_item,)
                    )
                    if c_aud["tokens_reclaimed"] > 0:
                        trial_base = comp
                        compacted_here = True
                        cur_ctx = c_ctx
            if trial_base.final_tokens + est > cap:
                return False
            if compacted_here and cur_ctx.l1b_eligible:
                re_ctx = build_package_l1_context(
                    rec_base.plan, rec_base.trace.delivered_spans, fl.l1_mode, is_atomic_stream=is_atomic, extra_items=(c_item,)
                )
                if not re_ctx.l1b_eligible:
                    return False

            cand_plan = replace(trial_base.plan, p1_primary=(*trial_base.plan.p1_primary, c_item))
            trial_rec = l4.commit_and_render(
                view,
                cand_plan,
                l1_counts=trial_base.trace.l1_channel_counts,
                l2_primary_ids=trial_base.trace.l2_primary_ids,
                l2_dropped=trial_base.trace.l2_dropped,
                elapsed_ms=trial_base.trace.elapsed_ms,
            )
            if (
                trial_rec.commit_ok
                and not trial_rec.commit_reject_reason
                and trial_rec.final_tokens <= cap
                and l4._detect_self_contradictions(cand_plan.p1_primary, view.query) == base_pairs
            ):
                cur_rec = trial_rec
                delivered_roots.add(c_item.span.root_id)
                l3._register_packed(c_item, used, coords, quoted)
                accepted += 1
                return True
            return False

        # Atomic TextTiling append
        if is_atomic and fl.tt_mode != "off" and len(rec_base.plan.p1_primary) >= 10 and fl.tt_cap > 0:
            tt_cands = []
            for c_item, sc, tag, ancs in cand_items:
                if c_item.span.root_id in delivered_roots or tag not in ("tt_fwd", "tt_bwd"):
                    continue
                if not (ancs & delivered_p1_ids) or sc < fl.tt_min_score:
                    continue
                cost = max(24, count_tokens(_format_item_block(c_item, {})))
                tt_cands.append((sc / (cost ** 0.55), sc, c_item))
            tt_cands.sort(key=lambda x: (-x[0], -x[1], x[2].item_id))
            added_tt = 0
            for _, _, c_item in tt_cands[: fl.tt_cap * 3]:
                if added_tt >= fl.tt_cap:
                    break
                if _try_append(c_item):
                    added_tt += 1

        # Strictly-later frontier append (only when all delivered dialogue timestamps carry explicit timezone!)
        dates = [_utc(it.timestamp) for it in dlg_old if it.user_text]
        if dates and None not in dates:
            cutoff = max(d for d in dates if d is not None)
            seed_toks = [(set(l1.bilingual_tokens(it.user_text or "")), it) for it in dlg_old]
            qualified = []
            for c_item, prio_sc, _tag, _ancs in cand_items:
                if c_item.span.root_id in delivered_roots:
                    continue
                ct = _utc(c_item.timestamp)
                if ct is None or ct <= cutoff:
                    continue
                c_toks = set(l1.bilingual_tokens(c_item.user_text or ""))
                c_vec = refill_vectors.get(c_item.item_id) if refill_vectors is not None else None
                if c_vec is None:
                    c_vec = c_item.embedding
                best_lex = best_cos = 0.0
                for s_toks, s_item in seed_toks:
                    if c_item.span.root_id == s_item.span.root_id:
                        continue
                    if c_item.user_text and c_item.user_text == s_item.user_text:
                        continue
                    if c_toks and s_toks:
                        jac = len(c_toks & s_toks) / max(1, min(len(c_toks), len(s_toks)))
                        if jac > best_lex:
                            best_lex = jac
                    s_vec = refill_vectors.get(s_item.item_id) if refill_vectors is not None else None
                    if s_vec is None:
                        s_vec = s_item.embedding
                    cos = l1.cosine_sim(c_vec, s_vec)
                    if cos > best_cos:
                        best_cos = cos
                u_c = c_item.user_text or ""
                has_upd = bool(UPDATE_NEG_RE.search(u_c) or NUM_DATE_RE.search(u_c))
                passes = (best_lex >= 0.42 and has_upd) if is_coarse else (
                    best_lex >= 0.30 or best_cos >= 0.76 or (has_upd and best_cos >= 0.62)
                )
                if passes:
                    cost = max(24, count_tokens(_format_item_block(c_item, {})))
                    edge = max(best_lex, max(0.0, (best_cos - 0.58) / 0.30))
                    dens = (0.15 + edge + (0.12 if has_upd else 0.0)) / (cost ** 0.65)
                    qualified.append((dens, edge, prio_sc, c_item))
            qualified.sort(key=lambda x: (-x[0], -x[1], x[3].item_id))
            added_f = 0
            for _, _, _, c_item in qualified[:4]:
                if added_f >= 2:
                    break
                if _try_append(c_item):
                    added_f += 1

        if accepted == 0:
            return rec_base

        da = dual_audit_receipt(rec_base, cur_rec, cur_ctx)
        if any(da.values()):
            return rec_base
        return cur_rec
    except Exception:
        return rec_base
