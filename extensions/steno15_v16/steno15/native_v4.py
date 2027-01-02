import collections, hashlib, json, math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
SCHEMA = 'e927a0b17ea513951ae6b354109ec2058cf47324cd16f66bb4dd7bf62c536b9b'
VERSION = 'native135.4'
FLOOR, THRESHOLD = (120, 0.4)

def require(ok, message):
    if not ok:
        raise ValueError(message)

def schema_hash(names):
    return hashlib.sha256(json.dumps(names, separators=(',', ':')).encode()).hexdigest()

class Native(nn.Module):

    def __init__(self, names, joint):
        super().__init__()
        require(schema_hash(names) == SCHEMA, 'feature mismatch')
        self.joint = joint
        self.fr = names.index('fusion_rank_pct')
        self.local = nn.Sequential(nn.Linear(136, 160), nn.SiLU(), nn.Dropout(0.055), nn.Linear(160, 96), nn.SiLU())
        self.context = nn.Sequential(nn.Linear(288, 64), nn.SiLU(), nn.Linear(64, 64))
        self.hidden = nn.Sequential(nn.Linear(160, 96), nn.SiLU(), nn.Dropout(0.045), nn.Linear(96, 64), nn.SiLU())
        self.rank = nn.Linear(64, 1)
        self.admit = nn.Linear(64, 1)
        self.skip = nn.Linear(136, 1)

    def forward(self, x, mask):
        n = mask.sum(1, keepdim=True).float()
        logpos = torch.log1p(((1 - x[..., self.fr]) * (n - 1)).clamp(min=0))
        design = torch.cat((x, (logpos / 3.0 - 1.0).unsqueeze(-1)), -1)
        h = self.local(design)
        avg = (h * mask.unsqueeze(-1)).sum(1) / n
        peak = h.masked_fill(~mask.unsqueeze(-1), -10000.0).amax(1)
        front = F.softmax((-logpos).masked_fill(~mask, -10000.0), dim=1)
        ctx = self.context(torch.cat([avg, peak, (h * front.unsqueeze(-1)).sum(1)], 1))
        hidden = self.hidden(torch.cat([h, ctx[:, None, :].expand(-1, x.size(1), -1)], -1))
        y = (self.rank(hidden) + self.skip(design)).squeeze(-1)
        raw = 6.0 * torch.tanh(y / 6.0)
        gate = self.admit(hidden).squeeze(-1) + 1.2 * raw
        return (raw.masked_fill(~mask, -10000.0), gate.masked_fill(~mask, -10000.0))

def policy(rank, logits, valid, joint):
    if not joint:
        return (valid.float(), valid)
    prob = logits.sigmoid()
    top = torch.argsort(rank, dim=1, descending=True, stable=True)[:, :FLOOR]
    keep = (prob >= THRESHOLD).scatter(1, top, True) & valid
    return (prob, keep)

def load_model(path, device='cpu'):
    pkg = torch.load(path, map_location='cpu', weights_only=True)
    require(pkg['version'] == VERSION and pkg['threshold'] == THRESHOLD and (pkg['floor'] == FLOOR), 'incompatible model')
    m = Native(pkg['feature_names'], pkg['arm'] == 'joint')
    m.load_state_dict(pkg['state'], strict=True)
    return m.to(device).eval()

@torch.no_grad()
def predict(model, numpy_2d_135):
    x = np.asarray(numpy_2d_135, dtype=np.float32)
    require(x.ndim == 2 and x.shape[1] == 135 and (len(x) > 0) and np.isfinite(x).all(), 'bad pool')
    t = torch.as_tensor(x, device=next(model.parameters()).device)[None]
    valid = torch.ones(t.shape[:2], dtype=torch.bool, device=t.device)
    rank, logits = model(t, valid)
    prob, keep = policy(rank, logits, valid, model.joint)
    return tuple((v[0].cpu().numpy() for v in (rank, prob, keep)))
