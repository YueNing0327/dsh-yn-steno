"""Pure-PyTorch model architectures and tensor projections for R5 D2_H2 (205-d).

Strict lazy `torch` import: importing this module NEVER imports PyTorch at module import time.
PyTorch is only imported when a model or tensor helper is explicitly invoked.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any

import numpy as np

from .features import (
    BINS,
    CONTEXT,
    DELTA_WIDTH,
    DIRECT_INDEX,
    EDGES,
    EMBED_DIM,
    INPUT_DIM,
    LOCAL,
    N_MV,
    REAL_DIM,
    REGULAR,
    ROLE_INDEX,
    Pool,
    QueryFeatureCache,
    _RANK_IDX,
    _REAL_INDICES,
    linked_inputs,
    require,
    term_features,
)


def _import_torch():
    try:
        import torch  # type: ignore[import-not-found]
        from torch import nn  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "PyTorch (`torch`) is required for Steno 3.5.0 R5 D2_H2 neural reranker inference."
        ) from exc
    return torch, nn


def build_rank_net():
    """Construct `RankNet` backbone matching `prior.pt` (`steno-pu-relevance-5`)."""
    torch, nn = _import_torch()

    class RankNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            n = len(REGULAR)
            self.register_buffer("q_center", torch.zeros(EMBED_DIM))
            self.register_buffer("d_center", torch.zeros(EMBED_DIM))
            self.register_buffer("x_mean", torch.zeros(INPUT_DIM))
            self.register_buffer("x_scale", torch.ones(INPUT_DIM))
            self.register_buffer("cuts", torch.zeros(n, BINS - 1))
            self.register_buffer("biases", torch.arange(n) * BINS)
            self.table = nn.Embedding(n * BINS, 3)
            nn.init.normal_(self.table.weight, std=0.025)
            self.trunk = nn.Sequential(
                nn.Linear(n * 4, 96),
                nn.SiLU(),
                nn.Linear(96, 48),
                nn.SiLU(),
                nn.Linear(48, 24),
                nn.SiLU(),
                nn.Linear(24, 1),
            )
            self.q_proj = nn.Linear(EMBED_DIM, 24, bias=False)
            self.d_proj = nn.Linear(EMBED_DIM, 24, bias=False)
            self.noise = nn.Dropout(0.45)
            self.interact = nn.Sequential(
                nn.Linear(24 + len(DIRECT_INDEX) + CONTEXT, 64),
                nn.SiLU(),
                nn.Dropout(0.2),
                nn.Linear(64, 24),
                nn.SiLU(),
                nn.Linear(24, 1),
            )

        def codes(self, x):
            values = x[..., : len(REGULAR)]
            xt = values.reshape(-1, len(REGULAR)).T.contiguous()
            idx = torch.searchsorted(self.cuts, xt).T + self.biases
            return idx.reshape(values.shape)

        def z(self, x):
            return ((x - self.x_mean) / self.x_scale).clamp(-5.0, 5.0)

        def prior(self, x, idx=None):
            code = self.codes(x) if idx is None else idx
            embed = self.table(code).flatten(-2)
            regular = self.z(x)[..., : len(REGULAR)]
            return self.trunk(torch.cat([regular, embed], dim=-1)).squeeze(-1)

        def pair(self, q, d, x, prior, ref_stat_k: int | None = None):
            u = self.q_proj(self.noise((q - self.q_center) * 32)).tanh()
            v = self.d_proj(self.noise((d - self.d_center) * 32)).tanh()
            z = self.z(x)
            a = torch.cat([0.35 * u[:, None, :] * v, z[..., DIRECT_INDEX], z[..., len(REGULAR) :]], -1)
            delta = (self.interact(a).squeeze(-1) / 2.0).tanh()
            valid = prior > -100
            if ref_stat_k is not None and int(ref_stat_k) > 0 and prior.shape[-1] > int(ref_stat_k):
                stat_mask = valid.clone()
                stat_mask[..., int(ref_stat_k) :] = False
            else:
                stat_mask = valid
            n = stat_mask.sum(-1, keepdim=True).clamp_min(1)
            mu = (prior * stat_mask).sum(-1, keepdim=True) / n
            sigma = (((prior - mu).square() * stat_mask).sum(-1, keepdim=True) / n).sqrt().clamp_min(0.15)
            confidence = ((prior - mu) / sigma).detach()
            damp = 0.25 + 0.75 * torch.sigmoid(3.0 * (1.55 - confidence))
            centered = delta - (delta * stat_mask).sum(-1, keepdim=True) / n
            return centered.clamp(-1.0, 1.0) * damp * valid

    return RankNet()


def build_group_head():
    """Construct `GroupHead` matching `prior.pt` (`four-neighbor-affirmative-v1`)."""
    torch, nn = _import_torch()

    class GroupHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            d = len(_RANK_IDX) + LOCAL
            self.register_buffer("center", torch.zeros(d))
            self.register_buffer("scale", torch.ones(d))
            self.register_buffer("ec", torch.zeros(EDGES))
            self.register_buffer("es", torch.ones(EDGES))
            self.query = nn.Sequential(nn.Linear(d, 40), nn.SiLU(), nn.Dropout(0.15), nn.Linear(40, 20), nn.SiLU())
            self.edges = nn.Sequential(
                nn.Linear(20 + EDGES, 40), nn.SiLU(), nn.Dropout(0.15), nn.Linear(40, 16), nn.SiLU()
            )
            self.link = nn.Linear(16, 1)
            self.status = nn.Sequential(nn.Linear(36, 24), nn.SiLU(), nn.Dropout(0.12), nn.Linear(24, 1))
            self.single = nn.Sequential(nn.Linear(20, 16), nn.SiLU(), nn.Linear(16, 1))

        def forward(self, f, e, mask):
            h = self.query(((f - self.center) / self.scale).clamp(-5, 5))
            g = ((e - self.ec) / self.es).clamp(-5, 5)
            p = self.edges(torch.cat([h.unsqueeze(-2).expand(*g.shape[:-1], 20), g], -1))
            link = self.link(p).squeeze(-1).masked_fill(~mask, -20.0)
            weights = link.sigmoid() * mask
            context = (p * weights.unsqueeze(-1)).sum(-2) / weights.sum(-1, keepdim=True).clamp_min(0.1)
            role = self.status(torch.cat([h, context], -1)).squeeze(-1)
            independent = self.single(h).squeeze(-1)
            return link, role, independent

    return GroupHead()


def build_positive_head():
    """Construct `PositiveHead` matching `prior.pt` (`authorized-positive-bags-only-1`)."""
    torch, nn = _import_torch()

    class PositiveHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("center", torch.zeros(REAL_DIM))
            self.register_buffer("scale", torch.ones(REAL_DIM))
            self.layers = nn.Sequential(
                nn.Linear(REAL_DIM, 48),
                nn.SiLU(),
                nn.Dropout(0.17),
                nn.Linear(48, 24),
                nn.SiLU(),
                nn.Linear(24, 1),
            )

        def forward(self, features):
            z = ((features - self.center) / self.scale).clamp(-4.5, 4.5)
            return self.layers(z).squeeze(-1)

    return PositiveHead()


def build_delta_head():
    """Construct `DeltaHead` matching `delta.pt` (`341-b1-delta-v1`, width=131)."""
    _torch, nn = _import_torch()

    class DeltaHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.Sequential(
                nn.Linear(DELTA_WIDTH, 32),
                nn.SiLU(),
                nn.Linear(32, 16),
                nn.SiLU(),
                nn.Linear(16, 1),
            )
            nn.init.zeros_(self.layers[-1].bias)
            nn.init.zeros_(self.layers[-1].weight)

        def forward(self, inputs):
            return 0.85 * self.layers(inputs).squeeze(-1).tanh()

    return DeltaHead()


def build_residual_head(width: int):
    """Construct residual MLP head matching `full.pt` (177-d) and `d2_h2.pt` (205-d)."""
    _torch, nn = _import_torch()
    net = nn.Sequential(
        nn.Linear(width, 32),
        nn.SiLU(),
        nn.Linear(32, 16),
        nn.SiLU(),
        nn.Linear(16, 1),
    )
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    return net


def adjustments(link, role, single, mode: int):
    torch, _nn = _import_torch()
    confidence = link.sigmoid().amax(-1)
    connected = confidence * role.sigmoid()
    if mode == 1:
        return connected
    if mode == 2:
        return (connected - 0.15).relu() / 0.85
    if mode == 3:
        return connected + 0.15 * single.sigmoid()
    return torch.zeros_like(role)


def calibrated(base, logits, strength: float, kind: str):
    torch, _nn = _import_torch()
    valid = base > -100.0
    confidence = logits.sigmoid()
    if kind == "sparse":
        confidence = (confidence - 0.35).relu() / 0.65
    if kind == "protected":
        t = base.topk(min(4, base.shape[-1]), dim=-1).values[..., -1:] - 1.0e-5
        room = (t - base).relu()
        return base + room * torch.tanh(strength * confidence / (room + 1.0e-6)) * valid
    return base + strength * confidence * valid


def capture(
    net,
    head,
    pool: Pool,
    evidence_map: Mapping[str, Any],
    query: str,
    q_vec: Any,
    now: datetime,
    *,
    cache: QueryFeatureCache | None = None,
    ref_stat_k: int | None = None,
):
    torch, _nn = _import_torch()
    with torch.no_grad():
        dense = pool.vectors is not None and q_vec is not None and len(q_vec) == EMBED_DIM
        x = torch.from_numpy(
            pool.inputs(query, evidence_map, q_vec if dense else None, cache=cache, ref_stat_k=ref_stat_k)
        )[None]
        prior = net.prior(x)
        if not dense:
            return prior, None
        docs = np.asarray(pool.vectors[[int(c["tid"]) - 1 for c in pool.candidates]], dtype=np.float32)
        q = np.array(q_vec, dtype=np.float32)
        raw = prior + 0.34 * net.pair(
            torch.from_numpy(q)[None], torch.from_numpy(docs)[None], x, prior, ref_stat_k=ref_stat_k
        )
        local, edges, mask, _ = linked_inputs(pool, evidence_map, query, q_vec, now, cache=cache)
        f = torch.cat([x[..., _RANK_IDX], torch.from_numpy(local)[None]], -1)
        link, role, single = head(f, torch.from_numpy(edges)[None], torch.from_numpy(mask)[None])
        delta = adjustments(link, role, single, 1)
        if ref_stat_k is not None and int(ref_stat_k) > 0 and len(pool.ids) > int(ref_stat_k):
            ref_n = int(ref_stat_k)
            keep = min(4, ref_n)
            ceiling = raw[:, :ref_n].topk(keep, dim=1).values[:, -1:] - 1e-5
        else:
            keep = min(4, len(pool.ids))
            ceiling = raw.topk(keep, dim=1).values[:, -1:] - 1e-5
        headroom = (ceiling - raw).relu()
        adjusted = (delta - 0.24).relu() / 0.76
        base = raw + headroom * torch.tanh(2.8 * adjusted / (headroom + 1e-6))
        extra = torch.stack([prior, raw, base, link.sigmoid().amax(-1), role.sigmoid(), single.sigmoid()], -1)
        features = torch.cat(
            [
                x[..., _REAL_INDICES],
                x[..., len(REGULAR) :],
                torch.from_numpy(term_features(pool, query, cache=cache, ref_stat_k=ref_stat_k))[None],
                extra,
            ],
            dim=-1,
        )
        if features.shape[-1] != REAL_DIM or not torch.isfinite(features).all():
            raise ValueError("bad independent features")
        return base, features


def background_scores(relevance_head, strength: float, kind: str, x, prior):
    return calibrated(prior, relevance_head(x), strength, kind)


def cutoff(scores, k: int):
    return scores.topk(min(k, scores.shape[1]), dim=1).values[:, -1:].clamp_min(-8.0)


def assemble(relevance_head, current, reference, matches):
    torch, _nn = _import_torch()
    x, score, r = current
    ox, baseline, oroutes = reference
    new = matches < 0
    index = matches.clamp_min(0)
    old_score = baseline.gather(1, index)
    anchor = torch.where(new, score, old_score)
    old_fields = ox[:, :, :6].gather(1, index[..., None].expand(-1, -1, 6))
    old_signals = oroutes[:, :, :9].gather(1, index[..., None].expand(-1, -1, 9))
    member = (~new).float()
    differences = (x[:, :, :6] - old_fields).clamp(-4.0, 4.0)
    extra = torch.stack(
        (
            member,
            score - old_score,
            differences[..., 0],
            differences[..., 3],
            differences[..., 2],
            differences[..., 5],
            old_signals[..., 5],
            old_signals[..., 8],
            oroutes[..., 9].gather(1, index),
            old_score - cutoff(baseline, 18),
            old_signals[..., 7],
        ),
        dim=-1,
    )
    extra = extra.clamp(-5.0, 5.0) * member[..., None]
    valid = score > -100.0
    answer = x[..., ROLE_INDEX]
    gap_18, gap_36 = anchor - cutoff(anchor, 18), anchor - cutoff(anchor, 36)

    def density(gap):
        selected = (gap >= 0.0) & valid
        return ((answer * selected).sum(1, keepdim=True) / selected.sum(1, keepdim=True).clamp_min(1.0)).expand_as(
            score
        )

    common = torch.stack(
        (
            anchor * 0.4,
            gap_18,
            gap_36,
            score - x[..., -4],
            x[..., 2] * (1.0 - x[..., 5]),
            x[..., 5] * (1.0 - x[..., 2]),
            density(gap_18),
            density(gap_36),
            answer * (1.0 - x[..., 7]),
        ),
        dim=-1,
    ).clamp(-4.0, 4.0)
    standardized = ((x - relevance_head.center) / relevance_head.scale).clamp(-4.5, 4.5)
    joined = torch.cat((standardized, common, extra, r.clamp(-5.0, 5.0)), dim=-1)
    require(joined.shape[-1] == DELTA_WIDTH, "feature capacity")
    return joined, anchor


def projected_rc1(extra, mode: str = "full"):
    torch, _nn = _import_torch()
    if mode == "masked":
        return torch.zeros_like(extra)
    if mode not in ("masked", "no_tail", "full"):
        raise ValueError("invalid model")
    aux = extra.clone()
    ranks = extra[..., :2]
    aux[..., :2] = torch.where(ranks > 0.0, torch.log1p(ranks) * 0.25, 0.0)
    aux[..., 2:12] *= aux.new_tensor([1.0, 1.0, 3.0, 3.0, 6.0, 1.0, 1.0, 1.0, 0.33, 5.0])
    if mode == "no_tail":
        aux[..., 24] += aux[..., 25]
        aux[..., [9, 21, 25, 37]] = 0.0
    return aux.clamp(-5.0, 5.0)


def sides(session, mv, valid, enabled: bool = False):
    torch, _nn = _import_torch()
    z = session.clone()
    z[..., :2] *= z[..., 2:4]
    z[..., :2] *= 3.0
    if not enabled:
        return torch.cat((z, z.new_zeros((*z.shape[:2], N_MV))), -1)
    idx = [1, 2, 4, 5, 6, 7]
    signal = mv[..., idx].clone()
    ok = mv[..., [8, 9, 10, 11, 3, 12]] > 0.5
    ok = ok & (mv[..., 0:1] > 0.5) & valid[..., None]
    signal[..., 4] = signal[..., 4].log1p()
    count = ok.sum(dim=1, keepdim=True)
    center = (signal * ok).sum(1, keepdim=True) / count.clamp_min(1)
    residual = (signal - center) * ok
    spread = ((residual.square().sum(1, keepdim=True) / count.clamp_min(1))).sqrt()
    useful = (count >= 2) & (spread > 1.0e-6)
    standard = (residual / spread.clamp_min(0.03)).clamp(-4.0, 4.0) * useful
    return torch.cat((z, standard), dim=-1)


def pool_zscore(vals, valid, min_std: float = 0.02):
    v = valid.unsqueeze(-1).float()
    cnt = v.sum(dim=1, keepdim=True).clamp_min(1.0)
    mu = (vals * v).sum(dim=1, keepdim=True) / cnt
    diff = (vals - mu) * v
    std = (diff.square().sum(dim=1, keepdim=True) / cnt).sqrt()
    useful = (cnt >= 2.0) & (std > 1e-5)
    return (diff / std.clamp_min(min_std)).clamp(-4.0, 4.0) * useful


def align_prior_to_r5(prior, r5, valid):
    torch, _nn = _import_torch()
    v = valid.float()
    cnt = v.sum(dim=1, keepdim=True).clamp_min(1.0)
    mu_p = (prior * v).sum(dim=1, keepdim=True) / cnt
    std_p = (((prior - mu_p).square() * v).sum(dim=1, keepdim=True) / cnt).sqrt().clamp_min(0.15)
    mu_r = (r5 * v).sum(dim=1, keepdim=True) / cnt
    std_r = (((r5 - mu_r).square() * v).sum(dim=1, keepdim=True) / cnt).sqrt().clamp_min(0.15)
    return torch.where(valid, mu_r + std_r * ((prior - mu_p) / std_p).clamp(-4.5, 4.5), r5)


def top_cut(pool: Pool, raw: Sequence[float] | np.ndarray, top_k: int, *, query: str = "", emit_cap: int = 120) -> dict[str, float]:
    all_scores = pool.ordered_scores(raw, top_k, query=query)
    if len(all_scores) <= emit_cap:
        return all_scores
    mapping = {cid: int(c["tid"]) for c, cid in zip(pool.candidates, pool.ids, strict=True)}
    chosen = sorted(all_scores, key=lambda key: (-all_scores[key], mapping[key]))[:emit_cap]
    return {key: all_scores[key] for key in chosen}
