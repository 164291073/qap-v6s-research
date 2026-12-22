"""Exact rational one-item optimum and an executable hard-cap witness.
The full ternary tree here does not call the finite-horizon DP.
"""
from fractions import Fraction as F
from functools import lru_cache
from math import prod
import numpy as np

from protocol import PREVIEWS, FEES
from probe import gain

@lru_cache(None)
def tree(percent,lam):
    # Weight denominator 400. Stop advantage denominator 800. At a node
    # integer totals are sums over all 2**unknown completions, not averages.
    weights = (4*percent,)+(100-percent,)*4
    @lru_cache(None)
    def opt(x):
        count = 1<<x.count(0)
        stop = abs(sum(w*prod(x[:i]+x[i+1:]) for i,w in enumerate(weights)))
        rows = [(count*stop*lam.denominator,0,0,-1)]
        for i,s in enumerate(x):
            if s:
                continue
            a,b = (opt(x[:i]+(v,)+x[i+1:]) for v in (-1,1))
            rows.append((a[0]+b[0]-count*800*lam.numerator,
                         count+a[1]+b[1],count+a[2]+b[2],i))
        best = max(v[0] for v in rows)
        ties = [v for v in rows if v[0]==best]
        lo = min(ties,key=lambda v:v[1])
        hi = max(ties,key=lambda v:v[2])
        return best,lo[1],hi[2],lo[3],hi[3],stop
    root = (0,)*5
    v,lo,hi,*_ = opt(root)
    net = F(v,32*800*lam.denominator)
    hist = np.zeros((2,2,6),int)
    def traverse(x,j):
        info = opt(x)
        i = info[3+j]
        if i<0:
            n = 5-x.count(0)
            hist[j,:,n] += np.array([1,info[5]])*(1<<(5-n))
        else:
            for sign in (-1,1):
                traverse(x[:i]+(sign,)+x[i+1:],j)
    for j,spent in enumerate((lo,hi)):
        traverse(root,j)
        if (hist[j,0].sum()!=32 or hist[j,0]@np.arange(6)!=spent or
            F(int(hist[j,1].sum()),32*800)-lam*F(spent,32)!=net):
            raise ArithmeticError("Inconsistent rational policy")
    opt.cache_clear()
    return net,F(lo,32),F(hi,32),hist

def bundle(dist,lam):
    rows = [tree(p,lam) for p in PREVIEWS[dist]]
    return (*[sum(v)/len(rows) for v in list(zip(*rows))[:3]],rows)

@lru_cache(None)
def shadow(dist,beta):
    # Intersect two supporting lines. If optimum skips over beta, add that
    # optimal slope to the bracket. All computations use exact fractions.
    a,b = F(0),F(1)
    for _ in range(100):
        va,la,ha,_ = bundle(dist,a)
        vb,lb,hb,_ = bundle(dist,b)
        if la<=beta<=ha:
            return a
        if lb<=beta<=hb:
            return b
        t = (va+la*a-vb-hb*b)/(la-hb)
        if not a<t<b:
            raise ArithmeticError("Invalid supporting lines")
        _,l,h,_ = bundle(dist,t)
        if l<=beta<=h:
            return t
        if l>beta:
            a=t
        else:
            b=t
    raise ArithmeticError("Shadow price did not converge")

def mixture(dist,beta,noise,price):
    lam = shadow(dist,beta)
    net,lo,hi,rows = bundle(dist,lam)
    U = F(1,2)+net+beta*lam
    q = gain(dist,noise)
    discount = sum(p for f,p in FEES[price] if f==2)
    # hist[j,0,n] = P(cost=n), hist[j,1,n] = E[g * 1{cost=n}].
    hist = np.zeros((2,2,6))
    for i,(_,_,_,counts) in enumerate(rows):
        use = discount if i<4 else 0.
        hist += counts*(1-use)/len(rows)/np.array([32,32*800])[None,:,None]
        hist[:,0,2] += use/len(rows)
        hist[:,1,2] += use*q[:,i,1].mean()/len(rows)
    m = hist[:,0]@np.arange(6)
    delta = hist[:,1].sum(axis=1)-float(lam)*m-float(net)
    if abs(delta[0]-delta[1])>1e-12 or not np.allclose(hist[:,0].sum(1),1):
        raise ArithmeticError("Expected spend or reward mismatch")
    # Conservative sufficient condition on the whole action menu.
    slack = min(f for f,_ in FEES[price])*float(lam)-float(q.max())
    ok = lo<beta<hi
    mixed_ok = m[0]+1e-12<beta<m[1]-1e-12
    rec = dict(dist=dist,noise=noise,price=price,beta=beta,lam=str(lam),
               U_exact=str(U),U=float(U),class_low=float(lo),class_high=float(hi),
               classical_drift=ok,mixed_low=m[0],mixed_high=m[1],mixed_drift=bool(mixed_ok),
               slack=slack,vanishing_sufficient=bool(ok and slack>1e-12),
               delta_pp=100*delta[0],positive_sufficient=bool(mixed_ok and delta[0]>1e-12),
               certified_liminf_pp=100*delta[0] if mixed_ok and delta[0]>1e-12 else 0.)
    return rec,hist

def execute(hist,T,beta):
    """Forward propagation over remaining cash. Overflow => guess forever.
    D = amount spent - beta * elapsed. Choose the low tree before seeing r
    if D>0, otherwise the high one. The policy ignores all regime information.
    """
    B = T*beta
    cash = np.arange(B+1)
    state = np.zeros(B+1)
    state[B] = 1.
    total = over = 0.
    for t in range(T):
        choose_high = cash>=B-beta*t
        step = hist[choose_high.astype(int)]
        nxt = np.zeros_like(state)
        for n in range(6):
            # For a path costing n, only pay and collect reward if n<=cash.
            # An overflow path can be dropped since all later gains are zero.
            if n<=B:
                nxt[:B+1-n] += state[n:]*step[n:,0,n]
            total += state[n:]@step[n:,1,n]
            over += state[:n]@step[:n,0,n]
        state = nxt
    if abs(state.sum()+over-1)>1e-10:
        raise ArithmeticError("Lost probability mass")
    return .5+total/T,over

def rational_rows(dist,beta):
    lam = shadow(dist,beta)
    for pct,(v,lo,hi,counts) in zip(PREVIEWS[dist],bundle(dist,lam)[3]):
        for j,name in enumerate(("low","high")):
            for n in range(6):
                if counts[j,0,n]:
                    yield dict(dist=dist,beta=beta,lam=str(lam),preview=pct/100,tree=name,
                               net=str(v),mean_spend=str((lo,hi)[j]),spend=n,
                               prob=str(F(int(counts[j,0,n]),32)),
                               weighted_gain=str(F(int(counts[j,1,n]),32*800)))
