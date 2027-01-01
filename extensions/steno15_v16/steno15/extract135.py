from __future__ import annotations
import hashlib, json, math, re, weakref
from collections import Counter
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any
import numpy as np
from reme.twinwake.nextgen_v12 import _reranker_features as rf
from reme.twinwake.nextgen_v12._recall_utils import tokenize_lexical
from reme.twinwake.steno_v3.r5_d2.features import Pool, QueryFeatureCache, require, EMBED_DIM, REGULAR, _REAL_INDICES, term_features
from reme.twinwake.steno_v3.r5_d2.scorer import _verify_single_pool_and_hash
FEATURE_NAMES = ('sp_dense_z', 'sp_dense_minmax', 'sp_dense_rr', 'sp_bm25f_z', 'sp_bm25f_minmax', 'sp_bm25f_rr', 'sp_q_content_cov', 'sp_q_idf_cov', 'sp_max_sent_cov', 'sp_min_span_prox', 'sp_num_year_hit_rate', 'sp_channel_hit_count', 'sp_dense_dbsf', 'sp_bm25f_dbsf', 'sp_dbsf_fusion_z', 'sp_sa_rrf_norm', 'ctx_atom_hits_z', 'ctx_atom_cov_ratio', 'ctx_atom_df08_z', 'ctx_atom_df22_z', 'ctx_atom_logdf_z', 'ctx_atom_len3_z', 'ctx_aff_y_z', 'ctx_ridge_y_z', 'ctx_norm_y_z', 'ctx_has_neg', 'ctx_neg_query_align', 'ctx_has_qmark', 'disc_bigram_cov', 'disc_old_cue', 'disc_new_cue', 'disc_old_x_ask_past', 'disc_new_x_ask_past', 'disc_new_x_ask_new', 'disc_old_x_ask_new', 'disc_prev_ref_0', 'disc_prev_ref_1', 'disc_prev_ref_2', 'disc_prev_ref_3', 'disc_prev_ref_4', 'term_bigram_cov', 'term_best_sent_cov', 'term_num_cov', 'term_ge2_hit', 'term_ge3_hit', 'term_named_match', 'term_match_old', 'term_match_new', 'term_match_uncertain', 'term_rare_idf_cov', 'sem_rsa_z', 'sem_rsa_lift', 'in_rsa_top80', 'rsa_q_cos_above_floor', 'uni_dense_cos', 'uni_dense_top1_gap', 'uni_bm25f_top1_gap', 'uni_bm25f_rank_pct', 'asst_tail_hit_z', 'asst_tail_num_match', 'user_lex_coverage_z', 'entity_2hop_z', 'strong_anchor_2hop_z', 'v4_ev_degree_norm', 'in_entity_2hop', 'temp_kernel_z', 'explicit_date_hit', 'ordering_cue_match', 'session_recency_rank_norm', 'is_cross_session_diff_day', 'ctx5_cos', 'ctx9_cos', 'ctx_lift_z', 'sess_cent_z', 'episode_spine_z', 'session_broad_z', 't5_family_vote', 'has_numeric_fact', 'has_correction_cue', 'has_commitment_cue', 'f78_match_cos', 'match_1g_unw', 'match_1g_idf', 'match_1g_idf2', 'match_1g_idf_mid', 'match_2g_unw', 'match_2g_idf', 'match_2g_idf2', 'match_2g_idf_mid', 'match_3g_unw', 'match_3g_idf', 'match_3g_idf2', 'match_3g_idf_mid', 'term_idf_r0', 'term_idf_r1', 'term_idf_r2', 'term_idf_r3', 'term_idf_r4', 'term_idf_r5', 'z_ctx5_cos', 'z_ctx9_cos', 'z_neg_log_dense_rank', 'z_neg_log_bm25f_rank', 'z_fusion_score', 'same_session_share', 'same_day_share', 'in_dense', 'in_bm25f', 'in_temporal', 'in_ctx_ep', 'in_broad', 't1_t2_dual_hit', 'non_dense_only_hit', 'track_rank_disagreement', 'channel_consensus_norm', 'fusion_rank_pct', 'in_fusion_top120', 'raw_temp_kernel', 'raw_ctx_lift', 'raw_ep_cluster', 'raw_sess_spine', 'z_ep_cluster', 'z_sess_spine', 'z_recency', 'entry_base_core', 'entry_base_backfill', 'entry_temporal', 'entry_ctx_ep', 'entry_sess_spine', 'entry_broad', 'entry_graph', 'dense_only_inter_mm', 'lex_only_inter_mm', 'entry_recency_tail', 'novel_x_ortho')
SOURCE_COLS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 80, 81, 82, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153)
SCHEMA_HASH = hashlib.sha256(json.dumps(FEATURE_NAMES, separators=(',', ':')).encode()).hexdigest()
_NUM_OR_CODE_RE = re.compile('(?:\\b[A-Z]{2,5}-\\d[\\w-]*\\b|\\b\\d{4}-\\d{2}-\\d{2}\\b|\\b\\d+(?:\\.\\d+)?\\b)')
_CORRECTION_RE = re.compile('(?:改[成到为期]|更新|不再|取消|撤销|取代|切换|推迟|延后|更正|更名为|换成|\\b(?:update[ds]?|chang(?:e[ds]?|ing)|replac(?:e[ds]?|ing)|supersed(?:e[ds]?|ing)|cancel(?:l?ed)?|retract(?:ed)?|reschedul(?:e[ds]?|ing)|postpon(?:e[ds]?|ing)|instead|no longer)\\b)', re.IGNORECASE)
_COMMITMENT_RE = re.compile('(?:提醒|日程|计划|到期|截止|复查|提交|续签|寄回|验收|预约|千万别忘|\\b(?:remind|due|deadline|schedul(?:e[ds]?|ing)|commit(?:ment)?|appointment|plan(?:ned)?|renew|submit)\\b)', re.IGNORECASE)

def _zscore_1d(arr: np.ndarray, min_std: float=0.0001, clip: float=4.0) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if a.size < 2:
        return np.zeros_like(a)
    mu = float(a.mean())
    std = float(a.std())
    if not math.isfinite(std) or std <= 1e-07:
        return np.zeros_like(a)
    return np.clip((a - mu) / max(std, min_std), -clip, clip).astype(np.float32)
_IDX_DENSE_MM = 1
_IDX_BM25F_MM = 4
_IDX_Z_CTX5 = 112
_IDX_Z_CTX9 = 113
_IDX_CTX_LIFT_Z = 73
_IDX_TEMP_Z = 66
_IDX_SESS_CENT_Z = 74
_IDX_NON_DENSE = 131
_EMPTY_FSET: frozenset[str] = frozenset()
_SNAPSHOT_TURN_CACHE: 'weakref.WeakKeyDictionary[Any, dict[str, tuple[frozenset[str], frozenset[str], frozenset[str], float, float, float, str]]]' = weakref.WeakKeyDictionary()

def _extract_day_iso(entry: Any, cand: Any) -> str:
    """Extract canonical `YYYY-MM-DD` date from `evidence_map[cid].first_time` (fixing dead same_day_share)."""
    if entry is not None:
        ft = getattr(entry, 'first_time', None)
        if isinstance(ft, datetime):
            return ft.strftime('%Y-%m-%d')
        if isinstance(ft, str) and len(ft) >= 10:
            return ft[:10]
        lt = getattr(entry, 'last_time', None)
        if isinstance(lt, datetime):
            return lt.strftime('%Y-%m-%d')
        if isinstance(lt, str) and len(lt) >= 10:
            return lt[:10]
    tr = cand.turn_record if isinstance(cand.turn_record, Mapping) else {}
    d = str(tr.get('date') or str(tr.get('spoken_at', ''))[:10])
    return d[:10] if len(d) >= 10 else d

def _get_snapshot_turn_cache(snapshot: Any) -> dict[str, tuple[frozenset[str], frozenset[str], frozenset[str], float, float, float, str]]:
    try:
        cache = _SNAPSHOT_TURN_CACHE.get(snapshot)
        if cache is None:
            cache = {}
            _SNAPSHOT_TURN_CACHE[snapshot] = cache
        return cache
    except TypeError:
        cache = getattr(snapshot, '_v35_turn_cache', None)
        if cache is None:
            cache = {}
            try:
                setattr(snapshot, '_v35_turn_cache', cache)
            except Exception:
                pass
        return cache

def extract_native135(*, snapshot, mp, evidence_map, query, q_vec, now, cutoff_turn=None):
    pool_hash = _verify_single_pool_and_hash((snapshot, mp), now, evidence_map, q_vec, cutoff_turn=cutoff_turn)
    require(len(mp.candidates) > 0, 'empty retrieval')
    rows = rf.build_reranker_candidates(mp, None, mp.elig_global_indices)
    keys = [snapshot.tid_to_cid[int(c['tid'])] for c in rows]
    n = len(rows)
    eff_ref_k = None
    joint, _ = rf.extract_joint_pool_features(query, rows, mp.visible_idfs, len(mp.elig_global_indices), feature_names=rf.FEATURE_NAMES_V3_FULL, ref_stat_k=eff_ref_k)
    vecs = np.asarray(snapshot.mp_index.turn_vecs, dtype=np.float32) if snapshot.has_dense_vecs else None
    pool_obj = Pool(rows, keys, vecs, joint)
    shared_cache = QueryFeatureCache(query)
    inputs = pool_obj.inputs(query, evidence_map, q_vec, cache=shared_cache, ref_stat_k=0)
    terms = term_features(pool_obj, query, cache=shared_cache, ref_stat_k=0)
    f72 = np.concatenate([inputs[:, _REAL_INDICES], inputs[:, len(REGULAR):], terms], axis=1)
    require(f72.shape == (n, 72) and np.isfinite(f72).all(), 'bad deterministic inputs')
    feats = np.zeros((n, 156), dtype=np.float32)
    feats[:, 0:16] = np.clip(f72[:, 0:16], -4.5, 4.5)
    cf12 = f72[:, 29:41].copy()
    for col in (0, 2, 3, 4, 5):
        cf12[:, col] = _zscore_1d(cf12[:, col])
    feats[:, 16:28] = np.clip(cf12, -4.5, 4.5)
    feats[:, 28:40] = np.clip(f72[:, 41:53], -4.5, 4.5)
    feats[:, 40:50] = np.clip(f72[:, [53, 54, 55, 56, 57, 58, 62, 63, 64, 71]], -4.5, 4.5)
    feats[:, 88:101] = np.clip(f72[:, 16:29], -4.5, 4.5)
    feats[:, 101:107] = np.clip(f72[:, 65:71], -4.5, 4.5)
    q_toks = frozenset(tokenize_lexical(query))
    q_tok_denom = float(max(1, len(q_toks)))
    q_nums = frozenset((m.group(0).lower() for m in _NUM_OR_CODE_RE.finditer(query)))
    cand_by_tid = {int(c.turn_id): c for c in mp.candidates}
    turn_cache = _get_snapshot_turn_cache(snapshot)
    asst_tail_overlap = np.zeros(n, dtype=np.float32)
    asst_tail_num = np.zeros(n, dtype=np.float32)
    user_lex_cov = np.zeros(n, dtype=np.float32)
    graph_act = np.zeros(n, dtype=np.float32)
    bridge_cnt = np.zeros(n, dtype=np.float32)
    temp_raw = np.zeros(n, dtype=np.float32)
    ctx_lift = np.zeros(n, dtype=np.float32)
    sess_cent = np.zeros(n, dtype=np.float32)
    ep_spine = np.zeros(n, dtype=np.float32)
    sess_broad = np.zeros(n, dtype=np.float32)
    c5_arr = np.zeros(n, dtype=np.float32)
    c9_arr = np.zeros(n, dtype=np.float32)
    nld_arr = np.zeros(n, dtype=np.float32)
    nlb_arr = np.zeros(n, dtype=np.float32)
    fus_arr = np.zeros(n, dtype=np.float32)
    ep_arr = np.zeros(n, dtype=np.float32)
    sp_arr = np.zeros(n, dtype=np.float32)
    rec_arr = np.zeros(n, dtype=np.float32)
    sess_ids: list[str] = []
    day_list: list[str] = []
    for i, (row, cid) in enumerate(zip(rows, keys, strict=True)):
        tid = int(row['tid'])
        cand = cand_by_tid[tid]
        fd = cand.features or {}
        srcs = set(cand.sources or ())
        es = str(getattr(cand, 'entry_source', '') or '').lower()
        entry = evidence_map.get(cid)
        cached = turn_cache.get(cid)
        if cached is None:
            u_txt = str(row.get('user') or '')
            a_txt = str(row.get('assistant') or '')
            u_toks = frozenset(tokenize_lexical(u_txt[:1800])) if u_txt else _EMPTY_FSET
            if len(a_txt) >= 900:
                tail = a_txt[-600:]
                tail_toks = frozenset(tokenize_lexical(tail))
                tail_nums = frozenset((m.group(0).lower() for m in _NUM_OR_CODE_RE.finditer(tail)))
            else:
                tail_toks = _EMPTY_FSET
                tail_nums = _EMPTY_FSET
            full_head = (u_txt + ' ' + a_txt).strip()[:2400]
            h_num = 1.0 if _NUM_OR_CODE_RE.search(full_head) else 0.0
            h_corr = 1.0 if _CORRECTION_RE.search(full_head) else 0.0
            h_comm = 1.0 if _COMMITMENT_RE.search(full_head) else 0.0
            d_iso = _extract_day_iso(entry, cand)
            cached = (u_toks, tail_toks, tail_nums, h_num, h_corr, h_comm, d_iso)
            turn_cache[cid] = cached
        u_toks, tail_toks, tail_nums, h_num, h_corr, h_comm, d_iso = cached
        sess_ids.append(str(cand.session or ''))
        day_list.append(d_iso)
        feats[i, 50] = max(-4.0, min(4.0, float(fd.get('sem_rsa_z', 0.0))))
        feats[i, 51] = max(-4.0, min(4.0, float(fd.get('sem_rsa_lift', 0.0))))
        feats[i, 52] = float(fd.get('in_rsa_top80', 0.0))
        d_cos = float(fd.get('dense_cos', 0.0))
        feats[i, 53] = 1.0 if d_cos >= 0.35 else 0.0
        feats[i, 54] = max(-1.0, min(1.0, d_cos))
        feats[i, 55] = max(0.0, min(2.0, float(fd.get('dense_top1_gap', 0.0))))
        feats[i, 56] = max(0.0, min(10.0, float(fd.get('bm25f_top1_gap', 0.0)))) * 0.2
        feats[i, 57] = float(fd.get('bm25f_rank_pct', 0.0))
        if u_toks and q_toks:
            user_lex_cov[i] = len(q_toks & u_toks) / q_tok_denom
        if tail_toks and q_toks:
            asst_tail_overlap[i] = len(q_toks & tail_toks) / q_tok_denom
            if q_nums and q_nums & tail_nums:
                asst_tail_num[i] = 1.0
        graph_act[i] = float(fd.get('graph_2hop_act', 0.0))
        bridge_cnt[i] = float(fd.get('bridge_entity_count', 0.0))
        feats[i, 64] = min(1.0, max(0.0, float(fd.get('entity_temporal_span', 0.0))))
        feats[i, 65] = 1.0 if 'graph_2hop' in srcs or 'entity_event_2hop' in srcs else 0.0
        tk = float(fd.get('temp_kernel', fd.get('temporal_kernel_score', 0.0)))
        temp_raw[i] = tk
        feats[i, 67] = 1.0 if tk > 0.0 else 0.0
        feats[i, 68] = max(-4.0, min(4.0, float(fd.get('seed_to_cand_time_contrast', 0.0))))
        rc = float(fd.get('recency_score', 0.0))
        feats[i, 69] = rc
        feats[i, 70] = float(fd.get('is_entity_latest_mention', 0.0))
        c5_v = float(fd.get('ctx5_cos', 0.0))
        c9_v = float(fd.get('ctx9_cos', 0.0))
        cl_v = float(fd.get('ctx_lift', 0.0))
        sc_v = float(fd.get('sess_centroid_cos', 0.0))
        ep_v = float(fd.get('ep_cluster_score', 0.0))
        sp_v = float(fd.get('sess_spine_score', 0.0))
        sb_v = float(fd.get('session_agg_score', 0.0))
        feats[i, 71] = max(-1.0, min(1.0, c5_v))
        feats[i, 72] = max(-1.0, min(1.0, c9_v))
        ctx_lift[i] = cl_v
        sess_cent[i] = sc_v
        ep_spine[i] = max(ep_v, sp_v)
        sess_broad[i] = sb_v
        feats[i, 77] = min(1.0, float(fd.get('channel_consensus', fd.get('channel_hit_count', 1.0))) / 4.0)
        feats[i, 80] = h_num
        feats[i, 81] = h_corr
        feats[i, 82] = h_comm
        c5_arr[i] = c5_v
        c9_arr[i] = c9_v
        d_rk = max(1.0, float(fd.get('dense_rank', n + 1)))
        b_rk = float(fd.get('bm25f_rank', 0.0))
        nld_arr[i] = -np.log1p(d_rk)
        nlb_arr[i] = -np.log1p(b_rk) if b_rk > 0.0 else -np.log1p(n + 50.0)
        fus_arr[i] = float(fd.get('fusion_score', 0.0))
        feats[i, 119] = 1.0 if 'dense' in srcs else 0.0
        feats[i, 120] = 1.0 if 'bm25f' in srcs else 0.0
        feats[i, 121] = 1.0 if 'temporal' in srcs or 'temporal_due' in srcs or 'ordering_cue' in srcs else 0.0
        feats[i, 122] = 1.0 if 'ctx_episode' in srcs or 'episode_spine' in srcs else 0.0
        feats[i, 123] = 1.0 if 'session_broad' in srcs else 0.0
        feats[i, 136] = max(0.0, min(5.0, tk))
        feats[i, 137] = max(-1.0, min(1.0, cl_v))
        feats[i, 138] = max(0.0, min(5.0, ep_v))
        feats[i, 139] = max(0.0, min(5.0, sp_v))
        ep_arr[i] = ep_v
        sp_arr[i] = sp_v
        rec_arr[i] = rc
        if es in ('base_core', 'dense', 'dense_fallback'):
            feats[i, 143] = 1.0
        elif es in ('base_backfill', 'bm25f'):
            feats[i, 144] = 1.0
        elif es in ('temporal_due', 'ordering_cue', 'temporal', 'temporal_fwd'):
            feats[i, 145] = 1.0
        elif es in ('ctx_episode', 'episode_cluster'):
            feats[i, 146] = 1.0
        elif es in ('episode_spine', 'sess_spine'):
            feats[i, 147] = 1.0
        elif es == 'session_broad':
            feats[i, 148] = 1.0
        elif es in ('entity_event_2hop', 'graph_2hop'):
            feats[i, 149] = 1.0
        elif es == 'recency_tail':
            feats[i, 152] = 1.0
    feats[:, 58] = _zscore_1d(asst_tail_overlap)
    feats[:, 59] = asst_tail_num
    feats[:, 60] = _zscore_1d(user_lex_cov)
    feats[:, 61] = _zscore_1d(graph_act)
    feats[:, 62] = _zscore_1d(bridge_cnt)
    feats[:, 66] = _zscore_1d(temp_raw)
    feats[:, 73] = _zscore_1d(ctx_lift)
    feats[:, 74] = _zscore_1d(sess_cent)
    feats[:, 75] = _zscore_1d(ep_spine)
    feats[:, 76] = _zscore_1d(sess_broad)
    feats[:, 112] = np.clip(_zscore_1d(c5_arr), -4.0, 4.0)
    feats[:, 113] = np.clip(_zscore_1d(c9_arr), -4.0, 4.0)
    feats[:, 114] = np.clip(_zscore_1d(nld_arr), -4.0, 4.0)
    feats[:, 115] = np.clip(_zscore_1d(nlb_arr), -4.0, 4.0)
    feats[:, 116] = np.clip(_zscore_1d(fus_arr), -4.0, 4.0)
    scnt = Counter((s for s in sess_ids if s))
    dcnt = Counter((d for d in day_list if d))
    inv_n = 1.0 / float(max(1, n))
    for i in range(n):
        feats[i, 117] = scnt[sess_ids[i]] * inv_n if sess_ids[i] else 0.0
        feats[i, 118] = dcnt[day_list[i]] * inv_n if day_list[i] else 0.0
    denom_r = float(max(1, n - 1))
    for i, c in enumerate(mp.candidates):
        srcs = set(c.sources or ())
        fd = c.features or {}
        d_rk = float(fd.get('dense_rank', 999.0))
        d_pct = float(fd.get('dense_rank_pct', 0.0))
        b_pct = float(fd.get('bm25f_rank_pct', 0.0))
        cc = float(fd.get('channel_consensus', fd.get('channel_hit_count', 1.0)))
        t1_t2 = 1.0 if 'dense' in srcs and 'bm25f' in srcs else 0.0
        non_dense = 1.0 if d_rk > 48.0 and bool(srcs - {'dense'}) else 0.0
        feats[i, 130] = t1_t2
        feats[i, 131] = non_dense
        feats[i, 132] = abs(d_pct - b_pct)
        feats[i, 133] = min(cc, 5.0) / 5.0
        feats[i, 134] = 1.0 - float(i) / denom_r
        feats[i, 135] = 1.0 if i < 120 else 0.0
    z_ep = np.clip(_zscore_1d(ep_arr), -4.0, 4.0)
    z_sp = np.clip(_zscore_1d(sp_arr), -4.0, 4.0)
    z_rc = np.clip(_zscore_1d(rec_arr), -4.0, 4.0)
    feats[:, 140] = z_ep
    feats[:, 141] = z_sp
    feats[:, 142] = z_rc
    d_mm = np.clip(feats[:, _IDX_DENSE_MM], 0.0, 1.0)
    b_mm = np.clip(feats[:, _IDX_BM25F_MM], 0.0, 1.0)
    feats[:, 150] = (d_mm * (1.0 - b_mm)).astype(np.float32)
    feats[:, 151] = (b_mm * (1.0 - d_mm)).astype(np.float32)
    ortho_mat = np.stack([np.maximum(0.0, feats[:, _IDX_Z_CTX5]), np.maximum(0.0, feats[:, _IDX_Z_CTX9]), np.maximum(0.0, feats[:, _IDX_CTX_LIFT_Z]), np.maximum(0.0, feats[:, _IDX_TEMP_Z]), np.maximum(0.0, z_ep), np.maximum(0.0, z_sp), np.maximum(0.0, feats[:, _IDX_SESS_CENT_Z])], axis=1)
    feats[:, 153] = np.clip(feats[:, _IDX_NON_DENSE] * ortho_mat.mean(axis=1), 0.0, 4.0)
    result = np.ascontiguousarray(feats[:, SOURCE_COLS])
    require(result.shape == (n, 135) and np.isfinite(result).all(), 'invalid candidate features')
    return (pool_obj, keys, result, pool_hash)
