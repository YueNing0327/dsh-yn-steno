"""One model; activate exactly the trained projections during view three."""
from contextlib import contextmanager
import torch
from . import ROOT,require,adapter12

class Switch:
    def __init__(self,model,device):
        data=torch.load(ROOT/'student12.pt',map_location='cpu',weights_only=True)
        require(data['revision']==adapter12.REVISION and data['version']==adapter12.VERSION,'adapter contract')
        self.head=adapter12.load_head(data,device=device).requires_grad_(False)
        adapter12.apply_adapter(model,data['lora'])
        self.branches=tuple(adapter12.modules(model,data['lora']['depth']))
        require(len(self.branches)==16,'missing branches')
        for key,block,tag,branch in self.branches:
            require(isinstance(branch,adapter12.Branch),'not a trained projection')
            setattr(block,tag,branch.base)
        self.verify_off()

    def verify_off(self):
        require(all(getattr(block,tag) is branch.base for key,block,tag,branch in self.branches),
                'stale or changed projection')
    @contextmanager
    def on(self):
        self.verify_off()
        try:
            for key,block,tag,branch in self.branches:setattr(block,tag,branch)
            yield self.head
        finally:
            for key,block,tag,branch in self.branches:setattr(block,tag,branch.base)
            self.verify_off()
