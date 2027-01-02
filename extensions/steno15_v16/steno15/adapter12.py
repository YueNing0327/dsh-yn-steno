"""Qwen3-0.6B student: explicit low-rank branches in final attention blocks, plus two fresh heads."""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
VERSION='qwen06-lora12.1'
BACKBONE='27cd75a405b9c1b46b59abfd88aaa209e6fed2a1972cde9b70e7659537c5e65b'
REVISION='e61197ed45024b0ed8a2d74b80b4d909f1255473'
TARGETS=('q_proj','k_proj','v_proj','o_proj')
def require(condition,msg):
    if not condition:raise ValueError(msg)
class Branch(nn.Module):
    def __init__(self,base,rank,alpha):
        super().__init__()
        self.base=base
        self.A=nn.Parameter(torch.empty(rank,base.in_features,device=base.weight.device,dtype=torch.float32))
        self.B=nn.Parameter(torch.empty(base.out_features,rank,device=base.weight.device,dtype=torch.float32))
        self.factor=float(alpha)/rank
        nn.init.kaiming_uniform_(self.A,a=5**.5)
        # The changed graph never regenerates the legacy encoder snapshot.
        nn.init.normal_(self.B,std=.0003)
    def forward(self,x):
        # FP32 master adapters; projection arithmetic follows the frozen backbone.
        return self.base(x)+F.linear(F.linear(x,self.A.to(x.dtype)),self.B.to(x.dtype))*self.factor

def modules(model,depth):
    stack=model.model.layers
    for i in range(len(stack)-depth,len(stack)):
        for tag in TARGETS:
            block=stack[i].self_attn
            yield f'{i}.{tag}',block,tag,getattr(block,tag)

def inject(model,depth=4,rank=8,alpha=16,test=False):
    require(0<depth<=len(model.model.layers) and 0<rank<=64 and 0<alpha<=128,'bad adapter size')
    if not test:require(model.config.hidden_size==1024 and len(model.model.layers)==28,'requires Qwen3-Reranker-0.6B')
    model.eval().requires_grad_(False)
    for key,block,tag,old in modules(model,depth):
        require(isinstance(old,nn.Linear),'not an unadapted linear')
        setattr(block,tag,Branch(old,rank,alpha))
    return model
def export(model,depth,rank,alpha):
    params={}
    for key,_,_,branch in modules(model,depth):
        for name in ('A','B'):
            params[key+'.'+name]=getattr(branch,name).detach().cpu().clone()
    return dict(version=VERSION,depth=depth,rank=rank,alpha=alpha,weights=params)

@torch.no_grad()
def restore(model,state):
    require(state['version']==VERSION,'wrong adapter')
    values=state['weights'];seen=set()
    for key,_,_,branch in modules(model,state['depth']):
        require(isinstance(branch,Branch) and branch.factor==state['alpha']/state['rank'],'adapter mismatch')
        for name in ('A','B'):
            k=key+'.'+name;src=values[k];dst=getattr(branch,name)
            require(src.shape==dst.shape and torch.isfinite(src).all() and float(src.norm())>0,'invalid adapter')
            dst.copy_(src);seen.add(k)
    require(set(values)==seen,'unexpected LoRA keys')
    return model

def apply_adapter(model,lora):
    """Attach once to a verified Qwen3ForCausalLM. Never merge into its base or modify lm_head."""
    inject(model,lora['depth'],lora['rank'],lora['alpha'])
    return restore(model,lora).eval().requires_grad_(False)

class DualHead(nn.Module):
    def __init__(self,width=128):
        super().__init__()
        self.features=nn.Sequential(nn.LayerNorm(1024),nn.Linear(1024,width),nn.SiLU(),nn.Dropout(.12))
        self.rank=nn.Linear(width+2,1)
        self.keep=nn.Sequential(nn.Linear(width+2,64),nn.SiLU(),nn.Linear(64,1))
        self.tau=0.
    def forward(self,h,l,c):
        v=torch.cat([self.features(h.float()),l.float().clamp(-12,12).unsqueeze(-1)/4,c.float().unsqueeze(-1)],-1)
        return l.float()+2*torch.tanh(self.rank(v).squeeze(-1)),.35*l.float()+self.keep(v).squeeze(-1)

def load_head(weights,device='cpu'):
    require(weights['version']==VERSION and weights['backbone_sha256']==BACKBONE,'model mismatch')
    model=DualHead(weights['width'])
    model.load_state_dict(weights['head'],strict=True);model.tau=float(weights['threshold']);model.threshold=model.tau
    return model.to(device).eval()

@torch.inference_mode()
def predict(head,hidden,logit,cut):
    device=next(head.parameters()).device
    h=torch.as_tensor(hidden,device=device,dtype=torch.float32)
    l=torch.as_tensor(logit,device=device,dtype=torch.float32)
    c=torch.as_tensor(cut,device=device,dtype=torch.bool)
    require(h.shape==(len(h),1024) and l.shape==c.shape==(len(h),),'bad feature shape')
    r,k=head(h,l,c)
    require(torch.isfinite(r).all() and torch.isfinite(k).all(),'nonfinite output')
    return r.cpu().numpy(),k.sigmoid().cpu().numpy()

def admission(head,rank,prob,cut):
    r,p,c=map(np.asarray,(rank,prob,cut))
    return c.astype(bool)|(p>=head.tau)|((r>=r.max()-1.)&(p.max()>=head.tau))

