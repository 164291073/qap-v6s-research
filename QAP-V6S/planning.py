"""Finite-horizon values, in expected correct answers above fair guessing."""
from functools import lru_cache
from types import SimpleNamespace
import numpy as np

from probe import SIGNS, LABEL, prior, gain
from protocol import FEES, RATES, SWITCH

P = np.array([[1-SWITCH,SWITCH],[SWITCH,1-SWITCH]])
TOL = 1e-12

def key(k,s,z):
    # Simultaneously negating every sign leaves all four-fold parities invariant.
    return (k,s,z) if (s,z)>=(0,0) else (k,-s,-z)

NODES = sorted({key(k,s,z) for k in range(5) for s in range(-k,k+1,2) for z in (-1,0,1)},
               key=lambda v:(v[0]+bool(v[2]),v))
EDGES = []
for k,s,z in NODES:
    links = []
    if k<4:
        links.append((1,*(NODES.index(key(k+1,s+i,z)) for i in (-1,1))))
    if not z:
        links.append((2,*(NODES.index(key(k,s,i)) for i in (-1,1))))
    EDGES.append(links)

@lru_cache(None)
def terminal(dist):
    # Independent enumeration of completions for a representative of each state.
    label = prior(dist)@LABEL.T
    stop = []
    for k,s,z in NODES:
        obs = np.array([z]+[1]*((k+s)//2)+[-1]*((k-s)//2)+[0]*(4-k))
        keep = np.all((obs==0)|(SIGNS==obs),axis=1)
        stop.append(.5*abs(label[:,keep].mean(axis=1)))
    return np.array(stop)

def backup(prev,stop,policy=None):
    """prev has shape [regime or singleton, budget]. Each paid read reduces b by 1."""
    work = prev[None,:,:,None]+stop[:,None,None,:]
    for i in reversed(range(len(NODES))):
        old = work[i,:,1:]
        for a,l,r in EDGES[i]:
            trial = .5*(work[l,:,:-1]+work[r,:,:-1])
            if policy is None:
                np.maximum(old,trial,out=old)
            else:
                take = trial>old+TOL
                policy[i,1:][take[0]] = a
                np.copyto(old,trial,where=take)
    return work[0].copy()

def offers(root,prev,q,fees):
    """At most one Q2, selected before any classical read."""
    values = np.zeros_like(prev)
    best = q.max(axis=-1)
    for f,mass in fees:
        row = root.copy()
        if f<row.shape[1]:
            np.maximum(row[:,f:],prev[:,:-f,None]+best[:,None,:],out=row[:,f:])
        values += mass*row.mean(axis=-1)
    return values

def expand(plan,dist,policy):
    """Compile adaptive reads into a transition table only for the simulator.
    Decisions see partial signs only. Check all strings against Bellman values.
    """
    t,b,r = np.indices(plan.root.shape,sparse=True)
    t,b,r = t[...,None],b[...,None],r[...,None]
    shape = (*plan.root.shape,32)
    k = np.zeros(shape,np.int8)
    z = np.zeros_like(k)
    cost = np.zeros_like(k)
    ss = np.column_stack([np.zeros(32),SIGNS[:,1:].cumsum(axis=1)]).astype(int)
    node = np.zeros((5,9,3),int)
    for i in range(5):
        for j in range(-i,i+1,2):
            for v in (-1,0,1):
                node[i,j+4,v+1] = NODES.index(key(i,j,v))
    for _ in range(5):
        move = policy[t,node[k,ss[np.arange(32),k]+4,z+1],b-cost,r]
        z = np.where(move==2,SIGNS[:,0].astype(np.int8),z)
        k += (move==1)
        cost += (move>0)
    # Compute conditional MAP on observed bits, including ties.
    obs = np.where(np.arange(5)<=k[...,None],SIGNS,0.)
    obs[...,0] = z
    parities = np.stack([obs[...,np.arange(5)!=i].prod(-1) for i in range(5)],axis=-1)
    mu = (parities*prior(dist)[None,None,:,None,:]).sum(-1)
    pred = np.sign(np.where(abs(mu)<TOL,0.,mu)).astype(np.int8)
    reward = .5*(pred*(prior(dist)@LABEL.T)).mean(axis=-1)
    check = reward + plan.value[np.maximum(t-1,0),b-cost].mean(axis=-1)
    if (cost>b).any() or np.max(abs(check-plan.root))>1e-10:
        raise ArithmeticError("Expanded policy disagrees with DP")
    plan.spent,plan.pred,plan.reward = cost,pred,reward

def solve(dist,horizon,price=None,noise=None,record=False):
    """Classical or no-signal optimum. For hybrid also return a revealed-state upper bound."""
    size = 3*horizon+1
    stop = terminal(dist)
    result = SimpleNamespace(value=np.zeros((horizon+1,size)), upper=np.zeros((horizon+1,size)))
    if record:
        result.root = np.zeros((*result.value.shape,stop.shape[1]))
        policy = np.zeros((horizon+1,len(NODES),size,stop.shape[1]),np.uint8)
    if price:
        # A blind policy ignores telemetry and past Q outcomes. Its funds and
        # decisions are independent of the regime, whose marginal is stationary.
        q = gain(dist,noise)
        qr = np.concatenate([q.mean(0,keepdims=True),q])
        fees = FEES[price]
        full = np.zeros((2,size))
    for t in range(1,horizon+1):
        prev = result.value[t-1:t]
        if price and not record:
            prev = np.vstack([prev,P@full])
        root = backup(prev,stop,policy[t] if record else None)
        if record:
            result.root[t] = root[0]
        if not price:
            result.value[t] = root[0].mean(-1)
        elif record:
            result.value[t] = offers(root,prev,qr[:1],fees)[0]
        else:
            vals = offers(root,prev,qr,fees)
            result.value[t],full = vals[0],vals[1:]
            result.upper[t] = full.mean(0)
    if record:
        expand(result,dist,policy)
    return result

def population(dist,noise,price,grid,base):
    ans = solve(dist,max(grid),price,noise)
    for T in grid:
        for beta in RATES:
            b = beta*T
            c = .5+base.value[T,b]/T
            low = .5+ans.value[T,b]/T
            high = .5+ans.upper[T,b]/T
            if min(high-low,low-c)<-1e-10:
                raise ArithmeticError("Upper/lower ordering error")
            if min(f for f,_ in FEES[price])>=5 and abs(c-high)>1e-10:
                raise ArithmeticError("Classical dominance failed")
            yield dict(dist=dist,noise=noise,price=price,T=T,beta=beta,budget=b,
                       mean_price=sum(f*p for f,p in FEES[price]),classical=c,blind_dp=low,
                       revealed=high,blind_pp=100*(low-c),cap_pp=100*(high-c),
                       cap_correct_per_episode=(high-c)*T)
