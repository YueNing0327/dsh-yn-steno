"""Deployment for a frozen Qwen3-Reranker-0.6B text encoder + learned two-head student."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
VERSION='qwen06-native11.1'
MODEL='Qwen/Qwen3-Reranker-0.6B'
def require(v,msg):
    if not v:raise ValueError(msg)

class Head(nn.Module):
    def __init__(self,width=128):
        super().__init__()
        self.width=width
        self.register_buffer('center',torch.zeros(1024))
        self.register_buffer('scale',torch.ones(1024))
        self.proj=nn.Sequential(nn.Dropout(.10),nn.Linear(1024,width),nn.LayerNorm(width),nn.SiLU(),nn.Dropout(.18))
        self.rank=nn.Sequential(nn.Linear(width+2,64),nn.SiLU(),nn.Linear(64,1))
        self.keep=nn.Sequential(nn.Linear(width+2,64),nn.SiLU(),nn.Linear(64,1))
        self.linear=nn.Linear(1024,2,bias=False)
        nn.init.zeros_(self.linear.weight)
        self.register_buffer('mix',torch.ones(()))
    def forward(self,hidden,logit,cut):
        x=((hidden.float()-self.center)/self.scale).clamp(-5,5)
        l=logit.float()
        branches=torch.cat([self.proj(x),l.clamp(-12,12).unsqueeze(-1)/4,cut.float().unsqueeze(-1)],-1)
        linear=self.linear(x)
        delta=self.rank(branches).squeeze(-1)+.25*linear[...,0]
        relevance=l+self.mix*4*torch.tanh(delta/2)
        keep=self.keep(branches).squeeze(-1)+.25*linear[...,1]+.35*l
        return relevance,keep

class Ensemble(nn.Module):
    def __init__(self,members,tau,contract):
        super().__init__();self.members=nn.ModuleList(members)
        self.tau=float(tau);self.threshold=self.tau;self.contract=contract
    def forward(self,h,l,c):
        scores=[member(h,l,c) for member in self.members]
        return tuple(torch.stack(outputs).mean(0) for outputs in zip(*scores))

def load_model(checkpoint,device='cpu'):
    ck=torch.load(Path(checkpoint),map_location='cpu',weights_only=True)
    require(ck['version']==VERSION and ck['encoder']==MODEL,'wrong student')
    members=[]
    for weights in ck['members']:
        net=Head(ck['width']);net.load_state_dict(weights,strict=True);members.append(net)
    require(len(members)>0 and 0<=ck['threshold']<=1,'bad selection parameters')
    return Ensemble(members,ck['threshold'],ck['contract']).to(device).eval()


@torch.inference_mode()
def predict(model,hidden,logit,cut):
    """Unpadded final-normalized last prompt states, original 0.6B log odds, truncation bits."""
    device=next(model.parameters()).device
    h=torch.as_tensor(hidden,dtype=torch.float32,device=device)
    l=torch.as_tensor(logit,dtype=torch.float32,device=device)
    c=torch.as_tensor(cut,dtype=torch.bool,device=device)
    require(len(h)>0 and tuple(h.shape)==(len(l),1024) and tuple(l.shape)==tuple(c.shape)==(len(h),),'bad candidate array shape')
    require(torch.isfinite(h).all().item() and torch.isfinite(l).all().item(),'nonfinite encoder input')
    r,k=model(h,l,c);p=k.sigmoid()
    require(torch.isfinite(r).all().item() and torch.isfinite(p).all().item(),'nonfinite student scores')
    return r.cpu().numpy(),p.cpu().numpy()

def admission(model,rank,prob,cut):
    """Never prune clipped text. Protect strong contenders when a pool contains evidence."""
    r=np.asarray(rank);p=np.asarray(prob);c=np.asarray(cut,dtype=bool)
    require(r.ndim==1 and r.shape==p.shape==c.shape and r.size>0,'bad policy input')
    return c|(p>=model.tau)|((r>=r.max()-1.0)&(p.max()>=model.tau))

