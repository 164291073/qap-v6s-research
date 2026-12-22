"""Paired, causal CUDA/CPU rollout with delayed feedback and shared latent labels."""
from collections import deque
import numpy as np
import torch

from planning import solve, TOL
from probe import gain, prior, readout, LABEL
from protocol import (cases, METHODS, PREVIEWS, RATES, FEES, RELIABILITY,
                      SWITCH, SEED_BASE, LAG, DEPTH)

def sample(n,T,run):
    rng = np.random.default_rng(SEED_BASE+run)
    shape = (T,n)
    flip = rng.random(shape)<SWITCH
    flip[0] = rng.random(n)<.5
    good = flip.cumsum(0)%2
    cue = np.where(rng.random(shape)<RELIABILITY,good,1-good)
    return dict(preview=rng.integers(8,size=shape),string=rng.integers(32,size=shape),
                omitted=rng.random(shape),regime=good,signal=cue,cost=rng.random(shape),
                coin=rng.random(shape))

def observe(p,like):
    return p*like/(p*like+(1-p)*(1-like))

def predict(p):
    return SWITCH+(1-2*SWITCH)*p

def update(prior,signals,t,pending):
    """The oldest stored prior is before the first unprocessed telemetry.
    pending contains only likelihoods of outcomes, never an unrevealed regime.
    """
    start = max(0,t-LAG)
    if t>=LAG:
        old = observe(prior,signals[start])
        b,g = pending.popleft()
        old = old*g/(old*g+(1-old)*b)
        prior = predict(old)
        start += 1
    p = prior
    for j in range(start,t):
        p = predict(observe(p,signals[j]))
    return observe(p,signals[t]),prior

def pick(x,d):
    return x.gather(-1,d[...,None]).squeeze(-1)

class Batch:
    """One distribution, all fee/noise/budget arms and methods, vectorized."""
    def __init__(self,dist,T,device):
        self.device,self.T,self.dist = device,T,dist
        configs = [v for v in cases() if v[0]==dist]
        self.arms = [(n,f,b) for _,n,f in configs for b in RATES]
        self.tags = [(dist,n,f,b,m) for n,f,b in self.arms for m in METHODS]
        self.beta = self.tensor([b for _,_,b in self.arms])[:,None,None]
        # mode id 0 uses the pure classical future, ids 1..6 the no-signal future.
        plans = [solve(dist,T,record=True)]
        for _,n,f in configs:
            plans.append(solve(dist,T,f,n,record=True))
        for name in ("root","value","pred","spent","reward"):
            setattr(self,name,self.tensor(np.stack([getattr(p,name) for p in plans])))
        self.pid = self.tensor([[configs.index((dist,n,f))+1 if m in ("lookahead","blind_dp")
                                 else 0 for m in METHODS] for n,f,b in self.arms])[:,:,None]
        self.true_gain = self.tensor(np.stack([gain(dist,n).transpose(1,0,2) for n,_,_ in self.arms]))
        self.true_z = self.tensor(np.stack([readout(n) for n,_,_ in self.arms]))
        # shape C x M x preview x regime x depth
        self.model = self.tensor(np.array([[gain(dist,"clean" if m=="ignore_noise" else n)
                            .transpose(1,0,2) for m in METHODS] for n,_,_ in self.arms]))
        self.arm = torch.arange(len(self.arms),device=device)[:,None,None]
        self.method = torch.arange(len(METHODS),device=device)[None,:,None]
        self.depth = self.tensor(DEPTH)
        self.blind = self.method==METHODS.index("blind_dp")
        self.is_c = self.method==METHODS.index("classical")
        self.fixed = self.method==METHODS.index("fixed26")

    def tensor(self,x):
        return torch.as_tensor(x,device=self.device)

    def decide(self,k,r,b,fee,belief):
        """Only public data and filtered history enter this function."""
        table = self.model[self.arm,self.method,r]
        bad,good = table.unbind(-2)
        post = torch.where(self.blind,.5,belief)
        score = bad+(good-bad)*post[...,None]
        best,d = score.max(dim=-1)
        d = torch.where(self.fixed,1,d)
        best = torch.where(self.fixed,score[...,1],best)
        future = self.value[self.pid,k-1,(b-fee).clamp_min(0)]
        cost = self.root[self.pid,k,b,r]-future
        use = (b>=fee)&(~self.is_c)&(best>cost+TOL)
        return use,d,pick(bad,d)+.5,pick(good,d)+.5

    @torch.no_grad()
    def play(self,x,run):
        T = self.T
        n = x["string"].shape[1]
        # Same posterior, random draws and labels across all policies for an item.
        cdf = prior(self.dist).cumsum(1)
        omit = (x["omitted"][...,None]>=cdf[x["preview"]]).sum(-1).clip(max=4)
        label = self.tensor(LABEL[x["string"],omit])
        r,z,h,coin = (self.tensor(x[key]) for key in ("preview","string","regime","coin"))
        signal = self.tensor(np.where(x["signal"],RELIABILITY,1-RELIABILITY))
        quotes = {}
        for _,name,_ in self.arms:
            if name not in quotes:
                fees,ps = zip(*FEES[name])
                quotes[name] = np.array(fees)[np.searchsorted(np.cumsum(ps),x["cost"])]
        fees = self.tensor(np.stack([quotes[f] for _,f,_ in self.arms],axis=1))[:,:,None,:]
        budget = (T*self.beta).expand(-1,len(METHODS),n).clone()
        pr = torch.full_like(budget,.5,dtype=torch.float64)
        pending = deque()
        totals = torch.zeros((*budget.shape[:2],14),device=self.device,dtype=torch.float64)
        for t in range(T):
            k = T-t
            fee = fees[t]
            post,pr = update(pr,signal,t,pending)
            use,d,pbad,pgood = self.decide(k,r[t],budget,fee,post)
            # Everything after the decision is simulation and scoring only.
            key = self.pid,k,budget,r[t]
            charge = torch.where(use,fee,self.spent[(*key,z[t])].long())
            c = self.reward[key]
            truth = self.true_gain[self.arm,r[t],h[t]]
            q = pick(truth.expand(-1,len(METHODS),-1,-1),d)
            expected = .5+torch.where(use,q,c)
            mean_z = self.true_z[self.arm,h[t],z[t],d]
            pred = torch.where(use,mean_z,self.pred[(*key,z[t])].double())
            hit = coin[t]<.5*(1+pred*label[t])
            # Classical outcomes carry no state information. Only incorporate
            # Q2 likelihoods when update() pops this item two rounds later.
            pending.append(tuple(torch.where(use,torch.where(hit,p,1-p),1.) for p in (pbad,pgood)))
            after = budget-charge
            # Q-only innovation omits the classical-subtree correction needed
            # by blind_dp and lookahead. Never use it as their total gain.
            innovation = torch.where(use,q+self.value[0,k-1,after]-self.root[0,k,budget,r[t]],0.)
            flags = [expected,hit,charge,torch.where(use,0,charge),use,use&(fee==2),
                     use&(k<=3),torch.where(use,self.depth[d],0),innovation,
                     innovation*(fee==2),innovation*int(k<=3),use&(d==0),use&(d==1),use&(d==2)]
            totals += torch.stack([v.sum(-1,dtype=torch.float64) for v in flags],dim=-1)
            budget = after
        if bool(((budget<0).any() | (totals[...,2]+budget.sum(-1)!=T*n*self.beta.squeeze(-1)).any()).item()):
            raise ArithmeticError("Budget violation")
        keys = ("accuracy","shot_accuracy","units","reads","q_rate","cheap_rate","last3_rate",
                "depth_per_item","q_increment","cheap_increment","last3_increment",
                "rate18","rate26","rate34")
        rows = []
        for tag,values in zip(self.tags,totals.cpu().numpy().reshape(-1,len(keys)),strict=True):
            dist,noise,price,beta,method = tag
            row = dict(run=run,dist=dist,noise=noise,price=price,beta=beta,method=method,T=T,
                       episodes=n,budget=T*beta,**dict(zip(keys,(values/(n*T)).tolist())))
            row["phase_calls"] = 2*row["q_rate"]
            row["q_count"] = int(values[4])
            row["cheap_count"] = int(values[5])
            row["last3_count"] = int(values[6])
            rows.append(row)
        return rows

def batches(T,device):
    return [Batch(dist,T,device) for dist in PREVIEWS]

def evaluate(groups,cfg,i):
    x = sample(cfg["episodes"],cfg["T"],i)
    return [row for group in groups for row in group.play(x,i)]
