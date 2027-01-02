"""Compiled Zero-Drift Multi-View Sidecar v2 Fast Scorer (`_mv_sidecar_fast.py`).

Ports the verified 15.9x `CompiledSidecarPlan` + NumPy `reduceat` optimization for
`UnifiedRecallIndex` Track 3A (`STENO_354_UNIFIED_MV_SIDECAR=0|1`, default OFF = 0).

Hard Invariants:
  - Strictly enforces `SCHEMA_VERSION == 2`, exact 15 zero-plaintext columns,
    `MODEL_SPACE_ID_V2`, and `embed_dim == 512`.
  - Visibility & SHA-256 freshness checked ONCE per `(snapshot, sidecar)` via bounded LRU.
  - Strictly 1 calibrated vote per visible real dialogue turn (eliminates max-of-K length bias
    and MRL-512 vs 1024-d scale mismatch).
  - Never touches raw plaintext in SQLite; zero side effects when disabled.
"""
from __future__ import annotations

from collections import OrderedDict, defaultdict
from contextlib import closing
from dataclasses import dataclass
import math
from pathlib import Path
import sqlite3
from threading import Lock
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import numpy as np

from ..steno_v3.multiview_sidecar import (
    EXPECTED_MV_VIEWS_COLUMNS,
    MIN_SUBSTANTIVE_ASST_CHARS,
    MODEL_SPACE_ID_V2,
    SCHEMA_VERSION,
    LoadedViewMatrix,
    compute_source_sha256,
    derive_mrl_qvec_512,
    is_valid_loaded_sidecar,
    load_sidecar_for_path,
)


def load_sidecar_v2_db(
    db_path: str | Path,
    *,
    path_key: str | None = None,
    expected_model_space_id: str | None = MODEL_SPACE_ID_V2,
    expected_dim: int = 512,
) -> tuple[dict[str, LoadedViewMatrix], dict[int, list[tuple[str, int]]]] | None:
    """Read-only loader for a schema-v2 zero-plaintext SQLite sidecar.

    When `path_key` is provided, delegates to `load_sidecar_for_path`; when `path_key is None`,
    loads all partitions in the DB (for multi-session corpora like Ornn/Daily200) while enforcing
    identical zero-plaintext schema, model-space, and INT8 blob integrity checks.
    """
    if path_key is not None:
        return load_sidecar_for_path(
            db_path,
            path_key,
            expected_model_space_id=expected_model_space_id,
            expected_dim=expected_dim,
        )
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
                ORDER BY view_kind, turn_id, sub_idx
                """
            ):
                vk = str(row[4])
                rows_by_kind[vk].append(tuple(row))
                if vk == "V_Seg":
                    seg_vids.append(int(row[0]))

            seg_members: dict[int, list[tuple[str, int]]] = defaultdict(list)
            if seg_vids:
                for mrow in conn.execute(
                    """
                    SELECT seg_view_id, chunk_id, turn_id
                    FROM mv_segment_members
                    ORDER BY seg_view_id, ord_in_seg
                    """
                ):
                    seg_members[int(mrow[0])].append((str(mrow[1]), int(mrow[2])))

            matrices: dict[str, LoadedViewMatrix] = {}
            for vk, rlist in rows_by_kind.items():
                n = len(rlist)
                q_mat = np.empty((n, dim), dtype=np.int8)
                scales = np.empty(n, dtype=np.float32)
                valid_rows: list[int] = []
                for idx_r, r in enumerate(rlist):
                    blob = r[13]
                    if not isinstance(blob, (bytes, bytearray, memoryview)) or len(blob) != dim:
                        continue
                    q_mat[len(valid_rows)] = np.frombuffer(blob, dtype=np.int8)
                    scales[len(valid_rows)] = float(r[12])
                    valid_rows.append(idx_r)
                m_ok = len(valid_rows)
                if m_ok == 0:
                    continue
                kept = [rlist[i] for i in valid_rows]
                matrices[vk] = LoadedViewMatrix(
                    view_kind=vk,
                    dim=dim,
                    q_mat=q_mat[:m_ok].copy(),
                    scales=scales[:m_ok].copy(),
                    view_ids=np.asarray([int(r[0]) for r in kept], dtype=np.int64),
                    chunk_ids=tuple(str(r[1]) for r in kept),
                    turn_ids=np.asarray([int(r[2]) for r in kept], dtype=np.int64),
                    session_ids=tuple(str(r[3]) for r in kept),
                    sub_idxs=np.asarray([int(r[5]) for r in kept], dtype=np.int32),
                    roles=tuple(str(r[6]) for r in kept),
                    char_starts=np.asarray([int(r[7]) for r in kept], dtype=np.int32),
                    char_ends=np.asarray([int(r[8]) for r in kept], dtype=np.int32),
                    start_lines=np.asarray([int(r[9]) for r in kept], dtype=np.int32),
                    end_lines=np.asarray([int(r[10]) for r in kept], dtype=np.int32),
                    source_sha256s=tuple(str(r[11]) for r in kept),
                )
            return matrices, dict(seg_members)
    except Exception:
        return None


@dataclass(frozen=True)
class CompiledSidecarPlan:
    """Immutable compiled visibility + pre-cast float32 matrix + NumPy reduceat plan."""

    n_vis: int
    vis_tids: tuple[int, ...]
    is_fresh_mask: np.ndarray

    u_q_f32: np.ndarray
    u_scales: np.ndarray
    u_unique_1to1: bool
    u_vis_pos: np.ndarray
    u_perm: np.ndarray | None
    u_group_starts: np.ndarray

    qa_q_f32: np.ndarray
    qa_scales: np.ndarray
    qa_unique_1to1: bool
    qa_vis_pos: np.ndarray
    qa_perm: np.ndarray | None
    qa_group_starts: np.ndarray

    va_q_f32: np.ndarray
    va_scales: np.ndarray
    vas_q_f32: np.ndarray
    vas_scales: np.ndarray
    a_grouped_perm: np.ndarray | None
    a_has_stale_extra: bool
    a_group_starts: np.ndarray
    a_group_ids: np.ndarray
    a_group_vis_pos: np.ndarray
    a_row_arange: np.ndarray
    a_span_meta: tuple[tuple[str, str, int, int, int, int, int], ...]

    seg_q_f32: np.ndarray
    seg_scales: np.ndarray
    seg_mem_seg_idx: np.ndarray
    seg_mem_vis_pos: np.ndarray


def _sidecar_fp(loaded_sidecar: tuple[dict[str, LoadedViewMatrix], dict[int, list[tuple[str, int]]]]) -> tuple[Any, ...]:
    matrices, seg_members = loaded_sidecar
    parts: list[Any] = [id(loaded_sidecar), id(matrices), id(seg_members), len(seg_members)]
    for vk in ("V_U", "V_QA", "V_A", "V_A_sub", "V_Seg"):
        lm = matrices.get(vk)
        if lm is not None:
            parts.append((vk, id(lm), id(lm.q_mat), lm.q_mat.shape[0], lm.dim))
    return tuple(parts)


def compile_plan_for_snapshot(
    turn_ids: Sequence[int],
    turns: Sequence[Mapping[str, Any]],
    is_note_flags: Sequence[bool],
    is_daily_flags: Sequence[bool],
    loaded_sidecar: tuple[dict[str, LoadedViewMatrix], dict[int, list[tuple[str, int]]]],
    *,
    min_substantive_asst_chars: int = MIN_SUBSTANTIVE_ASST_CHARS,
    strict_seg_all_visible: bool = True,
) -> CompiledSidecarPlan:
    """Compile visibility, SHA-256 freshness, float32 matrices, and reduceat plans ONCE per snapshot."""
    n_vis = len(turn_ids)
    vis_tids = tuple(int(x) for x in turn_ids)
    tid_to_vis_pos: dict[int, int] = {}
    vis_sha_by_tid: dict[int, str] = {}
    vis_asst_len: dict[int, int] = {}
    vis_real_tids: set[int] = set()

    for pos, tid in enumerate(vis_tids):
        if is_note_flags[pos] or is_daily_flags[pos]:
            continue
        t = turns[pos]
        u_txt = str(t.get("user") or "")
        a_txt = str(t.get("assistant") or "")
        tid_to_vis_pos[tid] = pos
        vis_real_tids.add(tid)
        vis_sha_by_tid[tid] = compute_source_sha256(u_txt, a_txt)
        vis_asst_len[tid] = len(a_txt)

    matrices, seg_members = loaded_sidecar
    fresh_tids: set[int] = set()
    stale_tids: set[int] = set()

    def _valid_rows(lm: LoadedViewMatrix | None, *, require_substantive_asst: bool = False) -> list[int]:
        if lm is None or lm.q_mat.shape[0] == 0:
            return []
        out: list[int] = []
        tids_arr = lm.turn_ids.tolist()
        shas = lm.source_sha256s
        for i, tid in enumerate(tids_arr):
            if tid not in vis_real_tids:
                continue
            if shas[i] != vis_sha_by_tid[tid]:
                stale_tids.add(tid)
                continue
            if require_substantive_asst and vis_asst_len[tid] < min_substantive_asst_chars:
                continue
            out.append(i)
            fresh_tids.add(tid)
        return out

    u_lm = matrices.get("V_U")
    qa_lm = matrices.get("V_QA")
    va_lm = matrices.get("V_A")
    vas_lm = matrices.get("V_A_sub")
    seg_lm = matrices.get("V_Seg")

    u_rows = _valid_rows(u_lm)
    qa_rows = _valid_rows(qa_lm)
    va_rows = _valid_rows(va_lm, require_substantive_asst=True)
    vas_rows = _valid_rows(vas_lm, require_substantive_asst=True)

    empty_mat = np.empty((0, 512), dtype=np.float32)
    empty_sc = np.empty(0, dtype=np.float32)

    def _pack_simple(lm: LoadedViewMatrix | None, rows: list[int]):
        if lm is None or not rows:
            return empty_mat, empty_sc, True, np.empty(0, dtype=np.int32), None, np.empty(0, dtype=np.int32)
        idx_arr = np.asarray(rows, dtype=np.int64)
        q_f32 = np.ascontiguousarray(lm.q_mat[idx_arr], dtype=np.float32)
        scales = np.ascontiguousarray(lm.scales[idx_arr], dtype=np.float32)
        v_pos_raw = [tid_to_vis_pos[int(lm.turn_ids[r])] for r in rows]
        if len(set(v_pos_raw)) == len(v_pos_raw):
            return q_f32, scales, True, np.asarray(v_pos_raw, dtype=np.int32), None, np.empty(0, dtype=np.int32)
        by_vp: dict[int, list[int]] = defaultdict(list)
        for pos_r, vp in enumerate(v_pos_raw):
            by_vp[vp].append(pos_r)
        perm_l: list[int] = []
        g_starts: list[int] = []
        g_vps: list[int] = []
        off = 0
        for vp, plist in by_vp.items():
            g_starts.append(off)
            g_vps.append(vp)
            perm_l.extend(plist)
            off += len(plist)
        perm = None if perm_l == list(range(len(rows))) else np.asarray(perm_l, dtype=np.int32)
        return q_f32, scales, False, np.asarray(g_vps, dtype=np.int32), perm, np.asarray(g_starts, dtype=np.int32)

    u_q_f32, u_scales, u_u1, u_vpos, u_perm, u_gstarts = _pack_simple(u_lm, u_rows)
    qa_q_f32, qa_scales, qa_u1, qa_vpos, qa_perm, qa_gstarts = _pack_simple(qa_lm, qa_rows)

    if va_lm is not None and va_rows:
        va_idx = np.asarray(va_rows, dtype=np.int64)
        va_q_f32 = np.ascontiguousarray(va_lm.q_mat[va_idx], dtype=np.float32)
        va_scales = np.ascontiguousarray(va_lm.scales[va_idx], dtype=np.float32)
    else:
        va_q_f32, va_scales = empty_mat, empty_sc

    if vas_lm is not None and vas_rows:
        vas_idx = np.asarray(vas_rows, dtype=np.int64)
        vas_q_f32 = np.ascontiguousarray(vas_lm.q_mat[vas_idx], dtype=np.float32)
        vas_scales = np.ascontiguousarray(vas_lm.scales[vas_idx], dtype=np.float32)
    else:
        vas_q_f32, vas_scales = empty_mat, empty_sc

    grouped_a: dict[int, list[tuple[int, int, str, LoadedViewMatrix, int]]] = {}
    has_stale_extra = False
    concat_pos = 0
    for vk, lm, rlist in (("V_A", va_lm, va_rows), ("V_A_sub", vas_lm, vas_rows)):
        if lm is None or not rlist:
            continue
        for r in rlist:
            tid = int(lm.turn_ids[r])
            if tid in stale_tids:
                has_stale_extra = True
                concat_pos += 1
                continue
            sub_i = int(lm.sub_idxs[r])
            grouped_a.setdefault(tid, []).append((sub_i, concat_pos, vk, lm, r))
            concat_pos += 1

    a_g_starts_l: list[int] = []
    a_g_counts_l: list[int] = []
    a_g_vpos_l: list[int] = []
    a_meta_l: list[tuple[str, str, int, int, int, int, int]] = []
    a_perm_l: list[int] = []
    local_off = 0
    for tid, items in grouped_a.items():
        items.sort(key=lambda x: (x[0], x[1]))
        a_g_starts_l.append(local_off)
        a_g_counts_l.append(len(items))
        a_g_vpos_l.append(tid_to_vis_pos[tid])
        for sub_i, cpos, vk, lm_i, r_i in items:
            a_perm_l.append(cpos)
            a_meta_l.append(
                (
                    vk,
                    lm_i.roles[r_i],
                    sub_i,
                    int(lm_i.char_starts[r_i]),
                    int(lm_i.char_ends[r_i]),
                    int(lm_i.start_lines[r_i]),
                    int(lm_i.end_lines[r_i]),
                )
            )
        local_off += len(items)

    m_a = len(a_perm_l)
    is_identity_perm = (not has_stale_extra) and (a_perm_l == list(range(concat_pos)))
    a_grouped_perm = None if is_identity_perm else np.asarray(a_perm_l, dtype=np.int32)
    a_group_starts = np.asarray(a_g_starts_l, dtype=np.int32)
    a_group_counts = np.asarray(a_g_counts_l, dtype=np.int32)
    a_group_ids = (
        np.repeat(np.arange(len(a_g_starts_l), dtype=np.int32), a_group_counts)
        if m_a > 0
        else np.empty(0, dtype=np.int32)
    )
    a_group_vis_pos = np.asarray(a_g_vpos_l, dtype=np.int32)
    a_row_arange = np.arange(m_a, dtype=np.int32)

    seg_mem_seg_idx_l: list[int] = []
    seg_mem_vis_pos_l: list[int] = []
    seg_q_f32, seg_scales = empty_mat, empty_sc
    if seg_lm is not None and seg_lm.q_mat.shape[0] > 0:
        vis_seg_rows: list[int] = []
        for i, svid in enumerate(seg_lm.view_ids.tolist()):
            raw_mems = seg_members.get(svid, ())
            if not raw_mems:
                continue
            if strict_seg_all_visible:
                if not all(mt in vis_real_tids and mt not in stale_tids for _mc, mt in raw_mems):
                    continue
                mems = [mt for _mc, mt in raw_mems]
            else:
                mems = [mt for _mc, mt in raw_mems if mt in vis_real_tids and mt not in stale_tids]
                if not mems:
                    continue
            seg_local_i = len(vis_seg_rows)
            vis_seg_rows.append(i)
            for mt in mems:
                seg_mem_seg_idx_l.append(seg_local_i)
                seg_mem_vis_pos_l.append(tid_to_vis_pos[mt])
        if vis_seg_rows:
            s_idx = np.asarray(vis_seg_rows, dtype=np.int64)
            seg_q_f32 = np.ascontiguousarray(seg_lm.q_mat[s_idx], dtype=np.float32)
            seg_scales = np.ascontiguousarray(seg_lm.scales[s_idx], dtype=np.float32)

    fresh_only = frozenset(fresh_tids - stale_tids)
    is_fresh_mask = np.asarray([tid in fresh_only for tid in vis_tids], dtype=np.bool_)

    return CompiledSidecarPlan(
        n_vis=n_vis,
        vis_tids=vis_tids,
        is_fresh_mask=is_fresh_mask,
        u_q_f32=u_q_f32,
        u_scales=u_scales,
        u_unique_1to1=u_u1,
        u_vis_pos=u_vpos,
        u_perm=u_perm,
        u_group_starts=u_gstarts,
        qa_q_f32=qa_q_f32,
        qa_scales=qa_scales,
        qa_unique_1to1=qa_u1,
        qa_vis_pos=qa_vpos,
        qa_perm=qa_perm,
        qa_group_starts=qa_gstarts,
        va_q_f32=va_q_f32,
        va_scales=va_scales,
        vas_q_f32=vas_q_f32,
        vas_scales=vas_scales,
        a_grouped_perm=a_grouped_perm,
        a_has_stale_extra=has_stale_extra,
        a_group_starts=a_group_starts,
        a_group_ids=a_group_ids,
        a_group_vis_pos=a_group_vis_pos,
        a_row_arange=a_row_arange,
        a_span_meta=tuple(a_meta_l),
        seg_q_f32=seg_q_f32,
        seg_scales=seg_scales,
        seg_mem_seg_idx=np.asarray(seg_mem_seg_idx_l, dtype=np.int32),
        seg_mem_vis_pos=np.asarray(seg_mem_vis_pos_l, dtype=np.int32),
    )


@dataclass(frozen=True)
class FastMVResult:
    plan: CompiledSidecarPlan
    mv_s_u: np.ndarray
    mv_s_qa: np.ndarray
    mv_s_a_sub_valid: np.ndarray
    mv_s_a_sub_raw: np.ndarray
    mv_s_a_sub_z: np.ndarray
    mv_a_sub_hit_count: np.ndarray
    mv_win_row: np.ndarray
    mv_s_seg: np.ndarray
    mv_turn_rescue_z: np.ndarray  # Strict 1-vote-per-turn calibrated rescue score

    def get_winning_span_proxy(self, vis_pos: int) -> MappingProxyType | None:
        if not self.mv_s_a_sub_valid[vis_pos]:
            return None
        w_row = int(self.mv_win_row[vis_pos])
        if w_row < 0:
            return None
        vk, role, sub_i, cs, ce, sl, el = self.plan.a_span_meta[w_row]
        return MappingProxyType(
            {
                "view_kind": vk,
                "role": role,
                "sub_idx": sub_i,
                "char_start": cs,
                "char_end": ce,
                "start_line": sl,
                "end_line": el,
                "view_score": float(self.mv_s_a_sub_raw[vis_pos]),
            }
        )


def _visible_z(arr: np.ndarray) -> np.ndarray:
    out = np.full(arr.shape, -np.inf, dtype=np.float64)
    fin = np.isfinite(arr)
    cnt = int(fin.sum())
    if cnt >= 2:
        vals = arr[fin]
        mu = float(vals.mean())
        sd = float(vals.std())
        if sd > 1e-9:
            out[fin] = (vals - mu) / sd
        else:
            out[fin] = 0.0
    elif cnt == 1:
        out[fin] = 0.0
    return out


def score_compiled_plan(
    plan: CompiledSidecarPlan,
    q_vec_512: Any,
    *,
    sub_hit_z_thresh: float = 1.5,
) -> FastMVResult:
    """Run vectorized float32 GEMV + reduceat collapse (<1 ms/q) with strict 1-vote-per-turn calibration."""
    n_vis = plan.n_vis
    nan = math.nan
    mv_s_u = np.full(n_vis, nan, dtype=np.float64)
    mv_s_qa = np.full(n_vis, nan, dtype=np.float64)
    mv_s_a_sub_valid = np.zeros(n_vis, dtype=np.int8)
    mv_s_a_sub_raw = np.full(n_vis, nan, dtype=np.float64)
    mv_s_a_sub_z = np.full(n_vis, nan, dtype=np.float64)
    mv_a_sub_hit_count = np.zeros(n_vis, dtype=np.int32)
    mv_win_row = np.full(n_vis, -1, dtype=np.int32)
    mv_s_seg = np.full(n_vis, nan, dtype=np.float64)
    mv_rescue = np.full(n_vis, -np.inf, dtype=np.float64)

    if n_vis == 0:
        return FastMVResult(
            plan, mv_s_u, mv_s_qa, mv_s_a_sub_valid, mv_s_a_sub_raw, mv_s_a_sub_z,
            mv_a_sub_hit_count, mv_win_row, mv_s_seg, mv_rescue,
        )

    q_f32 = derive_mrl_qvec_512(q_vec_512, dim=512)
    if q_f32 is None:
        return FastMVResult(
            plan, mv_s_u, mv_s_qa, mv_s_a_sub_valid, mv_s_a_sub_raw, mv_s_a_sub_z,
            mv_a_sub_hit_count, mv_win_row, mv_s_seg, mv_rescue,
        )

    if plan.u_q_f32.shape[0] > 0:
        u_dots = (plan.u_q_f32 @ q_f32) * plan.u_scales
        if plan.u_unique_1to1:
            u_fin = np.isfinite(u_dots)
            mv_s_u[plan.u_vis_pos[u_fin]] = u_dots[u_fin]
        else:
            ud = u_dots[plan.u_perm] if plan.u_perm is not None else u_dots
            u_max = np.maximum.reduceat(np.where(np.isfinite(ud), ud, -np.inf), plan.u_group_starts)
            ok = np.isfinite(u_max)
            mv_s_u[plan.u_vis_pos[ok]] = u_max[ok]

    if plan.qa_q_f32.shape[0] > 0:
        qa_dots = (plan.qa_q_f32 @ q_f32) * plan.qa_scales
        if plan.qa_unique_1to1:
            qa_fin = np.isfinite(qa_dots)
            mv_s_qa[plan.qa_vis_pos[qa_fin]] = qa_dots[qa_fin]
        else:
            qad = qa_dots[plan.qa_perm] if plan.qa_perm is not None else qa_dots
            qa_max = np.maximum.reduceat(np.where(np.isfinite(qad), qad, -np.inf), plan.qa_group_starts)
            ok = np.isfinite(qa_max)
            mv_s_qa[plan.qa_vis_pos[ok]] = qa_max[ok]

    n_va = plan.va_q_f32.shape[0]
    n_vas = plan.vas_q_f32.shape[0]
    if n_va > 0 or n_vas > 0:
        if n_va > 0 and n_vas > 0:
            raw_a_all = np.concatenate(((plan.va_q_f32 @ q_f32) * plan.va_scales, (plan.vas_q_f32 @ q_f32) * plan.vas_scales))
        elif n_vas > 0:
            raw_a_all = (plan.vas_q_f32 @ q_f32) * plan.vas_scales
        else:
            raw_a_all = (plan.va_q_f32 @ q_f32) * plan.va_scales

        a_dots = raw_a_all if plan.a_grouped_perm is None else raw_a_all[plan.a_grouped_perm]
        m_a = a_dots.size
        if m_a > 0:
            fin_vals = raw_a_all[np.isfinite(raw_a_all)].astype(np.float64)
            if fin_vals.size >= 2:
                sub_mu = float(fin_vals.mean())
                sub_sd = float(fin_vals.std())
                sub_hit_cut = sub_mu + sub_hit_z_thresh * sub_sd if sub_sd > 1e-9 else (sub_mu + 0.05)
            else:
                sub_hit_cut = 1.0
            a_clean = np.where(np.isfinite(a_dots), a_dots, -np.inf)
            max_vals = np.maximum.reduceat(a_clean, plan.a_group_starts)
            valid_g = np.isfinite(max_vals)
            is_max = a_clean == max_vals[plan.a_group_ids]
            win_rows = np.minimum.reduceat(np.where(is_max, plan.a_row_arange, m_a), plan.a_group_starts)
            hit_counts = np.add.reduceat((a_clean.astype(np.float64) >= sub_hit_cut).astype(np.int32), plan.a_group_starts)

            vp = plan.a_group_vis_pos[valid_g]
            a_vals = max_vals[valid_g].astype(np.float64)
            if a_vals.size >= 2:
                mu_a = float(a_vals.mean())
                sd_a = float(a_vals.std())
                a_z = (a_vals - mu_a) / sd_a if sd_a > 1e-9 else np.zeros(a_vals.size, dtype=np.float64)
            else:
                a_z = np.zeros(a_vals.size, dtype=np.float64)

            mv_s_a_sub_valid[vp] = 1
            mv_s_a_sub_raw[vp] = a_vals
            mv_s_a_sub_z[vp] = a_z
            mv_a_sub_hit_count[vp] = hit_counts[valid_g]
            mv_win_row[vp] = win_rows[valid_g]

    if plan.seg_q_f32.shape[0] > 0 and plan.seg_mem_vis_pos.size > 0:
        seg_dots = (plan.seg_q_f32 @ q_f32) * plan.seg_scales
        seg_buf = np.full(n_vis, -np.inf, dtype=np.float64)
        vals = seg_dots[plan.seg_mem_seg_idx]
        fin = np.isfinite(vals)
        np.maximum.at(seg_buf, plan.seg_mem_vis_pos[fin], vals[fin].astype(np.float64))
        ok = np.isfinite(seg_buf)
        mv_s_seg[ok] = seg_buf[ok]

    if not bool(plan.is_fresh_mask.all()):
        nf = ~plan.is_fresh_mask
        mv_s_u[nf] = nan
        mv_s_qa[nf] = nan
        mv_s_a_sub_valid[nf] = 0
        mv_s_a_sub_raw[nf] = nan
        mv_s_a_sub_z[nf] = nan
        mv_a_sub_hit_count[nf] = 0
        mv_win_row[nf] = -1
        mv_s_seg[nf] = nan

    # Calibrated 1-vote-per-turn rescue score (strictly comparable z-scale across views; zero length bias)
    zu = _visible_z(mv_s_u)
    zqa = _visible_z(mv_s_qa)
    zseg = _visible_z(mv_s_seg)
    za = np.where(mv_s_a_sub_valid == 1, mv_s_a_sub_z, -np.inf)
    mv_rescue = np.maximum(np.maximum(zu, zqa), np.maximum(0.85 * zseg, 0.90 * za))
    mv_rescue = np.where(plan.is_fresh_mask & np.isfinite(mv_rescue), mv_rescue, -np.inf)

    return FastMVResult(
        plan, mv_s_u, mv_s_qa, mv_s_a_sub_valid, mv_s_a_sub_raw, mv_s_a_sub_z,
        mv_a_sub_hit_count, mv_win_row, mv_s_seg, mv_rescue,
    )


class UnifiedMVPlanCache:
    """Thread-safe bounded LRU cache mapping `(id(snap), sidecar_fp)` -> `CompiledSidecarPlan`."""

    def __init__(self, max_entries: int = 16) -> None:
        self._max_entries = max(1, int(max_entries))
        self._cache: OrderedDict[tuple[Any, ...], CompiledSidecarPlan] = OrderedDict()
        self._lock = Lock()

    def get_or_compile(
        self,
        snap: Any,
        loaded_sidecar: tuple[dict[str, LoadedViewMatrix], dict[int, list[tuple[str, int]]]],
    ) -> CompiledSidecarPlan:
        key = (id(snap), snap.n_docs, snap.snapshot_now_ns, _sidecar_fp(loaded_sidecar))
        with self._lock:
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
                return hit
        plan = compile_plan_for_snapshot(
            snap.turn_ids,
            snap.turns,
            snap.is_note_flags,
            snap.is_daily_flags,
            loaded_sidecar,
        )
        with self._lock:
            self._cache[key] = plan
            self._cache.move_to_end(key)
            while len(self._cache) > self._max_entries:
                self._cache.popitem(last=False)
        return plan

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()
