"""Steno 3.5.4 V17 Unified Single-View Reranker & 3-Member Residual Sentence Pruner.

Architectural contract:
  - View 1 (`main`, native frozen `Qwen3-Reranker-0.6B`) is the sole active default view (1 GPU pass).
  - View 2 (`memory` / reserved 3.6 conditional RSA hook) entry is preserved and STRICTLY LOCKED OFF
    by default (`enable_memory_view=False`); attempting to trigger it raises `RuntimeError`.
  - Pure native `doc_logit` ordering is default (`use_cal_rank=False`, proven +10 Qs stronger across
    6 OOD suites while preserving the exact calibrated absolute log-odds scale).
  - 3-member residual-anchored sentence-level pruner head (`weights/sent_pruner_v17_res.pt`, trained
    strictly on 14 external non-benchmark corpora) scores every sentence in the SAME single pass.
  - Ultra-long sliding-window second pass automatically scores clipped tails (`> 1024` tokens) on
    top mega-turns (zero overhead on normal turns, unlocks answers hidden past token 1024).
"""
from __future__ import annotations

import math
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import torch

from .v17_sent_split import split_dialogue_turn, split_sentences_with_spans

DEFAULT_V17_WEIGHTS = Path(__file__).resolve().parent / "weights" / "sent_pruner_v17_res.pt"

MAIN_VIEW_INSTRUCT = (
    "Given a web search query, retrieve relevant passages that answer the query"
)
# Preserved entry point for Steno 3.6 conditional RSA View 2; strictly locked OFF in 3.5.4.
MEMORY_VIEW_INSTRUCT = (
    "Given a personal memory question, retrieve relevant past dialogue turns or notes "
    "that directly state, update, cancel, or provide evidence for the answer"
)


def _build_pruner_head_v17(
    *,
    hidden_dim: int = 1024,
    scalar_dim: int = 8,
    d_model: int = 256,
    nhead: int = 4,
    num_layers: int = 2,
    dropout: float = 0.15,
):
    import torch
    import torch.nn as nn

    class SentencePrunerHeadV17(nn.Module):
        """Single-member bidirectional sentence pruner head (v17 base compatibility)."""

        def __init__(self) -> None:
            super().__init__()
            in_dim = hidden_dim * 3 + scalar_dim
            self.in_norm = nn.LayerNorm(in_dim)
            self.in_proj = nn.Sequential(
                nn.Linear(in_dim, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=d_model * 2,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
            self.out_norm = nn.LayerNorm(d_model)
            self.classifier = nn.Linear(d_model, 1)

        def forward(self, x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
            h = self.encoder(self.in_proj(self.in_norm(x)), src_key_padding_mask=pad_mask)
            return self.classifier(self.out_norm(h)).squeeze(-1)

    return SentencePrunerHeadV17()


def _build_pruner_res_head_v17(
    *,
    hidden_dim: int = 1024,
    scalar_dim: int = 9,
    d_model: int = 256,
    nhead: int = 4,
    num_layers: int = 2,
    dropout: float = 0.15,
    rank_cap: float = 2.0,
):
    import torch
    import torch.nn as nn

    class SentencePrunerResHeadV17(nn.Module):
        """Residual-anchored sentence pruner member with truncation-bit awareness & bounded residual head."""

        def __init__(self) -> None:
            super().__init__()
            self.rank_cap = float(rank_cap)
            in_dim = hidden_dim * 3 + scalar_dim
            self.in_norm = nn.LayerNorm(in_dim)
            self.in_proj = nn.Sequential(
                nn.Dropout(0.10),
                nn.Linear(in_dim, d_model),
                nn.LayerNorm(d_model),
                nn.SiLU(),
                nn.Dropout(dropout),
            )
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=d_model * 2,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
            self.out_norm = nn.LayerNorm(d_model)
            self.sent_mlp = nn.Sequential(nn.Linear(d_model + 2, 64), nn.SiLU(), nn.Linear(64, 1))
            self.sent_linear = nn.Linear(in_dim, 1, bias=False)
            self.rank_mlp = nn.Sequential(nn.Linear(d_model * 2 + 2, 64), nn.SiLU(), nn.Linear(64, 1))
            self.rank_linear = nn.Linear(hidden_dim, 1, bias=False)

        def forward(
            self,
            x: torch.Tensor,
            g_last: torch.Tensor,
            doc_logit: torch.Tensor,
            cut: torch.Tensor,
            pad_mask: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            xn = self.in_norm(x)
            h = self.out_norm(self.encoder(self.in_proj(xn), src_key_padding_mask=pad_mask))
            B, S, _ = h.shape
            dl = doc_logit.clamp(-12.0, 12.0)
            dl_feat = (dl / 4.0).view(B, 1, 1).expand(B, S, 1)
            cut_feat = cut.view(B, 1, 1).expand(B, S, 1)
            s_in = torch.cat([h, dl_feat, cut_feat], dim=-1)
            sent_logits = self.sent_mlp(s_in).squeeze(-1) + 0.25 * self.sent_linear(xn).squeeze(-1) + 0.35 * dl.view(B, 1)
            valid_f = (~pad_mask).float().unsqueeze(-1)
            h_mean = (h * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp_min(1.0)
            h_max = h.masked_fill(pad_mask.unsqueeze(-1), -1e4).max(dim=1).values
            r_in = torch.cat([h_mean, h_max, (dl / 4.0).unsqueeze(-1), cut.unsqueeze(-1)], dim=-1)
            delta = self.rank_mlp(r_in).squeeze(-1) + 0.25 * self.rank_linear(g_last).squeeze(-1)
            cal_rank = doc_logit + self.rank_cap * torch.tanh(delta / 2.0)
            return sent_logits, cal_rank

    return SentencePrunerResHeadV17()


class StenoV17RerankPruner:
    """Thread-safe Single-View 0.6B Reranker + 3-Member Residual Sentence Pruner with Sliding-Window Support."""

    def __init__(
        self,
        backbone_dir: str | Path,
        pruner_ckpt: str | Path | None = None,
        *,
        device: str = "cuda",
        enable_memory_view: bool = False,
        use_cal_rank: bool = False,
        enable_sliding_window: bool = True,
        max_extra_windows: int = 3,
        sliding_top_k: int = 16,
    ) -> None:
        if enable_memory_view:
            raise RuntimeError(
                "View 2 (conditional memory / 3.6 RSA view) entry is preserved, "
                "but strictly locked OFF in Steno 3.5.4."
            )
        self.enable_memory_view = False
        self.use_cal_rank = bool(use_cal_rank)
        self.enable_sliding_window = bool(enable_sliding_window)
        self.max_extra_windows = int(max_extra_windows)
        self.sliding_top_k = int(sliding_top_k)
        self.device = device
        self._lock = threading.Lock()

        ckpt_path = Path(pruner_ckpt) if pruner_ckpt is not None else DEFAULT_V17_WEIGHTS
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"V17 sentence pruner weights not found: {ckpt_path}")

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch

        self.tok = AutoTokenizer.from_pretrained(
            str(backbone_dir),
            local_files_only=True,
            trust_remote_code=False,
            padding_side="left",
        )
        if self.tok.pad_token_id is None:
            self.tok.pad_token_id = self.tok.eos_token_id

        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            str(backbone_dir),
            torch_dtype=dtype,
            local_files_only=True,
            trust_remote_code=False,
        ).to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.yes_id = self.tok.convert_tokens_to_ids("yes")
        self.no_id = self.tok.convert_tokens_to_ids("no")
        self.yesno_w = self.model.lm_head.weight[[self.yes_id, self.no_id]].detach().float().to(device)

        prefix = (
            "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query "
            'and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n'
            "<|im_start|>user\n"
        )
        suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        self.prefix_ids = self.tok.encode(prefix, add_special_tokens=False)
        self.suffix_ids = self.tok.encode(suffix, add_special_tokens=False)
        self.body_lim = 1024 - len(self.prefix_ids) - len(self.suffix_ids)

        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        self.version = str(ckpt.get("version") or "sent_pruner_v17.1")
        self.is_res = self.version.startswith("sent_pruner_v17_res")
        arch = dict(ckpt["arch"])
        self.members: list[Any] = []
        if self.is_res:
            for sd in ckpt["members"]:
                m = _build_pruner_res_head_v17(**arch).to(device).eval()
                m.load_state_dict(sd)
                for p in m.parameters():
                    p.requires_grad_(False)
                self.members.append(m)
        else:
            m = _build_pruner_head_v17(**arch).to(device).eval()
            m.load_state_dict(ckpt["state_dict"])
            for p in m.parameters():
                p.requires_grad_(False)
            self.members.append(m)
        self.recommended_tau = float(ckpt.get("recommended_tau", 0.35))

    def _get_active_instruct(self, use_memory_view: bool = False) -> str:
        """View 2 hook preserved for 3.6 conditional RSA; strictly locked OFF in 3.5.4."""
        if use_memory_view:
            if not self.enable_memory_view:
                raise RuntimeError("View 2 (memory view) is currently locked OFF by policy.")
            return MEMORY_VIEW_INSTRUCT
        return MAIN_VIEW_INSTRUCT

    def _run_gpu_batches(
        self,
        prepared: list[dict[str, Any]],
        *,
        batch_size: int = 32,
    ) -> list[tuple[float, float, dict[int, float]]]:
        """Score prepared `(input_ids, tok_spans, sents, was_cut)` items on GPU in sorted-length batches."""
        torch = self._torch
        pad_id = self.tok.pad_token_id
        feat_dim = 3081 if self.is_res else 3080
        order = sorted(range(len(prepared)), key=lambda i: len(prepared[i]["input_ids"]))
        out_list: list[tuple[float, float, dict[int, float]]] = [(0.0, 0.0, {})] * len(prepared)

        with torch.inference_mode():
            i_pos = 0
            n = len(order)
            while i_pos < n:
                probe_l = len(prepared[order[min(i_pos + batch_size - 1, n - 1)]]["input_ids"])
                bsz = (
                    batch_size
                    if probe_l <= 512
                    else (max(8, batch_size // 2) if probe_l <= 800 else max(4, batch_size // 4))
                )
                b_ord = order[i_pos : i_pos + bsz]
                max_l = max(len(prepared[i]["input_ids"]) for i in b_ord)

                inp = torch.full((len(b_ord), max_l), pad_id, dtype=torch.long)
                mask = torch.zeros((len(b_ord), max_l), dtype=torch.long)
                pad_shifts = []
                for bi, pi in enumerate(b_ord):
                    seq = prepared[pi]["input_ids"]
                    shift = max_l - len(seq)
                    pad_shifts.append(shift)
                    inp[bi, shift:] = torch.tensor(seq, dtype=torch.long)
                    mask[bi, shift:] = 1

                inp = inp.to(self.device, non_blocking=True)
                mask = mask.to(self.device, non_blocking=True)

                out = self.model.model(
                    input_ids=inp,
                    attention_mask=mask,
                    use_cache=False,
                    output_hidden_states=True,
                    return_dict=True,
                )
                h_avg = torch.stack(out.hidden_states[-4:], dim=0).float().mean(dim=0)
                g_last = out.last_hidden_state[:, -1, :].float()
                logits_yn = torch.nn.functional.linear(g_last, self.yesno_w)
                doc_logits_t = logits_yn[:, 0] - logits_yn[:, 1]
                doc_logits = doc_logits_t.cpu().numpy()

                sent_feats_batch: list[Any] = []
                valid_sent_maps: list[list[int]] = []
                cut_t = torch.tensor(
                    [1.0 if prepared[pi]["was_cut"] else 0.0 for pi in b_ord],
                    device=self.device,
                    dtype=torch.float32,
                )

                for bi, pi in enumerate(b_ord):
                    shift = pad_shifts[bi]
                    g_vec = g_last[bi]
                    h_seq = h_avg[bi]
                    d_log = float(doc_logits[bi])
                    was_cut = prepared[pi]["was_cut"]
                    n_tot_s = int(prepared[pi].get("n_tot_sents", len(prepared[pi]["tok_spans"])))
                    feats_c, s_idx_map = [], []
                    for orig_si, ts, te, s in prepared[pi]["tok_spans"]:
                        if ts < 0 or te <= ts:
                            continue
                        seg = h_seq[shift + ts : shift + te]
                        m_vec = seg.mean(dim=0)
                        e_vec = seg[-1]
                        inter = m_vec * g_vec
                        role = str(s.get("role") or "doc")
                        sc_vals = [
                            max(-3.0, min(3.0, d_log / 6.0)),
                            1.0 if was_cut else 0.0,
                            float(s.get("rel_pos", 0.0)),
                            math.log1p(float(s.get("char_len", 1))) / 6.0,
                            1.0 if role == "user" else 0.0,
                            1.0 if role == "assistant" else 0.0,
                            1.0 if (s.get("has_digit") or s.get("has_date_time")) else 0.0,
                            1.0 if s.get("has_update_cue") else 0.0,
                        ]
                        if self.is_res:
                            sc_vals.append(math.log1p(float(n_tot_s)) / 4.0)
                        sc_t = torch.tensor(sc_vals, device=self.device, dtype=torch.float32)
                        feats_c.append(torch.cat([m_vec, e_vec, inter, sc_t], dim=0))
                        s_idx_map.append(orig_si)
                    valid_sent_maps.append(s_idx_map)
                    if feats_c:
                        sent_feats_batch.append(torch.stack(feats_c, dim=0))
                    else:
                        sent_feats_batch.append(torch.zeros((1, feat_dim), device=self.device, dtype=torch.float32))

                max_m = max(t.shape[0] for t in sent_feats_batch)
                X_s = torch.zeros((len(b_ord), max_m, feat_dim), device=self.device, dtype=torch.float32)
                pad_s = torch.ones((len(b_ord), max_m), device=self.device, dtype=torch.bool)
                for bi, t in enumerate(sent_feats_batch):
                    m_len = t.shape[0]
                    X_s[bi, :m_len] = t
                    pad_s[bi, :m_len] = False

                if self.is_res:
                    s_outs, r_outs = [], []
                    for mem in self.members:
                        sl, rl = mem(X_s, g_last, doc_logits_t, cut_t, pad_s)
                        s_outs.append(sl)
                        r_outs.append(rl)
                    s_logits = torch.stack(s_outs, dim=0).mean(dim=0).cpu().numpy()
                    cal_ranks = torch.stack(r_outs, dim=0).mean(dim=0).cpu().numpy()
                else:
                    s_logits = self.members[0](X_s, pad_s).cpu().numpy()
                    cal_ranks = doc_logits

                s_probs = 1.0 / (1.0 + np.exp(-np.clip(s_logits, -30, 30)))

                for bi, pi in enumerate(b_ord):
                    d_log = float(doc_logits[bi])
                    c_rk = float(cal_ranks[bi]) if (self.is_res and self.use_cal_rank) else d_log
                    prob_map: dict[int, float] = {}
                    for local_j, orig_si in enumerate(valid_sent_maps[bi]):
                        prob_map[orig_si] = float(s_probs[bi, local_j])
                    out_list[pi] = (d_log, c_rk, prob_map)

                i_pos += len(b_ord)

        return out_list

    def score_and_prune_candidates(
        self,
        query: str,
        now_iso: str,
        candidates: list[dict[str, Any]],
        *,
        use_memory_view: bool = False,
        batch_size: int = 32,
    ) -> list[dict[str, Any]]:
        """Score candidates with View 1 native 0.6B + 3-member sentence pruner (+ sliding window for mega-turns)."""
        if not candidates:
            return []
        instruct = self._get_active_instruct(use_memory_view=use_memory_view)
        q_prompt = f"[{now_iso}] {query}" if now_iso else query
        q_clean = q_prompt.replace("<|", "< |")
        head_txt = f"<Instruct>: {instruct}\n<Query>: {q_clean}\n<Document>: "
        doc_char_off = len(head_txt)
        pref_len = len(self.prefix_ids)

        prepared: list[dict[str, Any]] = []
        for idx_c, c in enumerate(candidates):
            u = str(c.get("user") or "").strip()
            a = str(c.get("assistant") or "").strip()
            ts = str(c.get("timestamp") or "")
            if u or a:
                doc_body, sents = split_dialogue_turn(u, a, max_sents=128)
            else:
                raw_t = str(c.get("text") or "").strip()
                doc_body = raw_t
                sents = [{**s, "role": "doc"} for s in split_sentences_with_spans(raw_t, max_sents=128)]
            doc_full = f"[{ts}] {doc_body}" if ts else doc_body
            ts_off = len(f"[{ts}] ") if ts else 0
            for s in sents:
                s["start"] += ts_off
                s["end"] += ts_off
            d_safe = doc_full.replace("<|", "< |")
            body_txt = head_txt + d_safe
            enc = self.tok(body_txt, add_special_tokens=False, return_offsets_mapping=True)
            raw_ids = enc["input_ids"]
            was_cut = len(raw_ids) > self.body_lim
            ids_body = raw_ids[: self.body_lim]
            offs_body = enc["offset_mapping"][: self.body_lim]
            full_ids = self.prefix_ids + ids_body + self.suffix_ids

            tok_spans = []
            for si, s in enumerate(sents):
                cs = doc_char_off + int(s["start"])
                ce = doc_char_off + int(s["end"])
                t_start, t_end = -1, -1
                for ti, (oa, ob) in enumerate(offs_body):
                    if ob <= cs:
                        continue
                    if oa >= ce:
                        break
                    if t_start < 0:
                        t_start = pref_len + ti
                    t_end = pref_len + ti + 1
                tok_spans.append((si, t_start, t_end, s))

            prepared.append({
                "orig_idx": idx_c,
                "cand": c,
                "sents": sents,
                "n_tot_sents": len(sents),
                "tok_spans": tok_spans,
                "was_cut": was_cut,
                "input_ids": full_ids,
            })

        with self._lock:
            pass1_out = self._run_gpu_batches(prepared, batch_size=batch_size)

        results: list[dict[str, Any]] = []
        for pi, (d_log, c_rk, prob_map) in enumerate(pass1_out):
            sents = prepared[pi]["sents"]
            n_s = len(sents)
            was_cut = prepared[pi]["was_cut"]
            fallback_p = float(1.0 / (1.0 + math.exp(-max(-10.0, min(10.0, d_log * 0.35)))))
            probs_full = [fallback_p] * n_s
            scored_mask = [False] * n_s
            for orig_si, p_val in prob_map.items():
                probs_full[orig_si] = p_val
                scored_mask[orig_si] = True
            results.append({
                **prepared[pi]["cand"],
                "doc_logit": d_log,
                "rank_score": c_rk,
                "was_cut": was_cut,
                "sents": sents,
                "sent_probs": probs_full,
                "scored_mask": scored_mask,
                "max_sent_prob": max(probs_full) if probs_full else 0.0,
                "_pi": pi,
            })

        # --- FIX #1: Ultra-long sliding-window scoring for clipped mega-turns (> 1024 tokens) ---
        if self.enable_sliding_window and self.max_extra_windows > 0:
            prelim_order = sorted(range(len(results)), key=lambda i: (-results[i]["rank_score"], int(results[i].get("turn") or 0)))
            win_jobs: list[dict[str, Any]] = []
            win_owners: list[int] = []
            for rank_pos, ri in enumerate(prelim_order):
                item = results[ri]
                if not item["was_cut"]:
                    continue
                if rank_pos >= self.sliding_top_k and item["doc_logit"] < -0.5:
                    continue
                unseen = [si for si, sc in enumerate(item["scored_mask"]) if not sc]
                if not unseen:
                    continue
                sents = item["sents"]
                ts = str(item.get("timestamp") or "")
                u_brief = str(item.get("user") or "").strip()[:140].replace("\n", " ")
                ctx_hdr = f"[{ts}] User: {u_brief} [...]\nAssistant (continued): " if u_brief else f"[{ts}] (continued): "

                # Partition unseen sentences into <= max_extra_windows windows that fit within body_lim
                cur_pos = 0
                for _w in range(self.max_extra_windows):
                    if cur_pos >= len(unseen):
                        break
                    chunk_text = ctx_hdr
                    chunk_spans_char: list[tuple[int, int, int, dict[str, Any]]] = []
                    # Greedily add sentences up to ~2200 chars (~650-850 tokens) per window
                    while cur_pos < len(unseen):
                        si = unseen[cur_pos]
                        stxt = sents[si]["text"]
                        if chunk_spans_char and (len(chunk_text) + len(stxt) + 1 > 2100):
                            break
                        c0 = len(chunk_text)
                        chunk_text += stxt + " "
                        c1 = c0 + len(stxt)
                        chunk_spans_char.append((si, c0, c1, sents[si]))
                        cur_pos += 1
                    if not chunk_spans_char:
                        break
                    d_safe = chunk_text.replace("<|", "< |")
                    body_txt = head_txt + d_safe
                    enc = self.tok(body_txt, add_special_tokens=False, return_offsets_mapping=True)
                    ids_body = enc["input_ids"][: self.body_lim]
                    offs_body = enc["offset_mapping"][: self.body_lim]
                    full_ids = self.prefix_ids + ids_body + self.suffix_ids
                    tok_spans = []
                    for orig_si, cs_rel, ce_rel, s_obj in chunk_spans_char:
                        cs = doc_char_off + cs_rel
                        ce = doc_char_off + ce_rel
                        t_start, t_end = -1, -1
                        for ti, (oa, ob) in enumerate(offs_body):
                            if ob <= cs:
                                continue
                            if oa >= ce:
                                break
                            if t_start < 0:
                                t_start = pref_len + ti
                            t_end = pref_len + ti + 1
                        tok_spans.append((orig_si, t_start, t_end, s_obj))
                    win_jobs.append({
                        "input_ids": full_ids,
                        "tok_spans": tok_spans,
                        "n_tot_sents": len(sents),
                        "was_cut": False,
                    })
                    win_owners.append(ri)

            if win_jobs:
                with self._lock:
                    win_out = self._run_gpu_batches(win_jobs, batch_size=max(4, batch_size // 2))
                for owner_ri, (w_dlog, w_crk, w_pmap) in zip(win_owners, win_out):
                    item = results[owner_ri]
                    # Promote doc_logit if a later window contains a stronger direct answer!
                    if w_dlog > item["doc_logit"]:
                        item["doc_logit"] = w_dlog
                        if not self.use_cal_rank:
                            item["rank_score"] = w_dlog
                        elif w_crk > item["rank_score"]:
                            item["rank_score"] = w_crk
                    for orig_si, p_val in w_pmap.items():
                        item["sent_probs"][orig_si] = p_val
                        item["scored_mask"][orig_si] = True
                    item["max_sent_prob"] = max(item["sent_probs"]) if item["sent_probs"] else 0.0

        for item in results:
            item.pop("_pi", None)
        results.sort(key=lambda r: (-r["rank_score"], int(r.get("turn") or 0)))
        return results
