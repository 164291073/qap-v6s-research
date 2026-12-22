"""Post-hoc constructive lower bound using only contemporaneous telemetry.
Requires trusted QAP-V6S sibling modules. No training or sampled measurements.
"""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'QAP-V6S'))
from protocol import RELIABILITY,PREVIEWS,NOISE,RATES,FEES
from planning import P
from probe import gain
from witness import shadow,bundle,mixture,execute
from fractions import Fraction as F
import numpy as np
import pandas as pd

def build(dist,beta,noise,signals):
    # signals[z] = probability of using depth 26 when fee=2 and r in first four.
    # Constraint: must be executable from the current signal or a constant rule.
    lam=shadow(dist,beta)
    v,lo,hi,rows=bundle(dist,lam)
    frac=next(p for f,p in FEES['variable'] if f==2)
    q=gain(dist,noise)
    hist=np.zeros((2,2,2,6)) # regime,low/high,prob/reward,cost
    for z in (0,1):
        for i,(_,_,_,counts) in enumerate(rows):
            mix=frac*signals[z] if i<4 else 0.
            hist[z]+=counts*(1-mix)/len(rows)/np.array([32,800*32])[None,:,None]
            hist[z,:,0,2]+=mix/len(rows)
            hist[z,:,1,2]+=mix*q[z,i,1]/len(rows)
    assert np.allclose(hist[:,:,0].sum(-1),1)
    m=hist[:,:,0]@np.arange(6)
    net=hist[:,:,1].sum(-1)-m*float(lam)-float(v)
    # Conditional expected net reward is independent of the chosen tree, even
    # when past expenditures are correlated with the current device state.
    assert np.allclose(net[:,0],net[:,1],rtol=0,atol=1e-12)
    delta=net[:,0].mean()
    alt=sum(frac*signals[z]*(q[z,i,1]-2*float(lam)-float(rows[i][0]))/(2*len(rows))
            for z in (0,1) for i in range(4))
    assert abs(alt-delta)<1e-12
    return hist,dict(dist=dist,noise=noise,beta=beta,lam=str(lam),
        U=float(F(1,2)+v+beta*lam),low_bad=m[0,0],low_good=m[1,0],high_bad=m[0,1],high_good=m[1,1],
        slack=min(beta-m[:,0].max(),m[:,1].min()-beta),net_bad=net[0,0],net_good=net[1,0],
        delta_pp=100*delta,q_favorable=.5+np.dot([1-RELIABILITY,RELIABILITY],q[:,:4,1].mean(1)),
        net_first_four=sum(float(r[0]) for r in rows[:4])/4)

def forward(hist,beta,T):
    # Carry the joint law of untruncated remaining cash and regime prior to each
    # round. On overflow, the reward from this and all later rounds is zero
    # above guessing. Keep probability mass in a separate absorbing sink.
    B=T*beta
    x=np.zeros((2,B+1))
    x[:,B]=.5
    gain=0.
    dropped=0.
    for t in range(T):
        cut=B-beta*t
        y=np.zeros_like(x)
        for j,(i0,i1) in enumerate([(0,cut),(cut,B+1)]):
            for cost in range(6):
                if (hist[:,j,0,cost]==0).all():
                    continue
                a=max(cost,i0)
                if i0<min(cost,i1):
                    dropped+=hist[:,j,0,cost]@x[:,i0:min(cost,i1)].sum(1)
                if a<i1:
                    mass=x[:,a:i1]
                    gain+=hist[:,j,1,cost]@mass.sum(axis=1)
                    y[:,a-cost:i1-cost]+=mass*hist[:,j,0,cost,None]
        x=P.T@y
    assert abs(x.sum()+dropped-1)<2e-10
    return .5+gain/T,dropped

def direct(hist,beta,T):
    vals=np.zeros((2,T*beta+1))
    for t in range(T-1,-1,-1):
        fut=P@vals
        for b in range(T*beta+1):
            mode=int(b>=beta*(T-t))
            vals[:,b]=sum(hist[:,mode,1,k]+hist[:,mode,0,k]*fut[:,b-k] for k in range(min(5,b)+1))
    return .5+vals[:,T*beta].mean()/T

def main():
    proof=[]
    results=[]
    for dist in PREVIEWS:
        for beta in RATES:
            for noise in NOISE:
                old,h=mixture(dist,beta,noise,'variable')
                hist0,ref=build(dist,beta,noise,[1,1])
                assert abs(old['delta_pp']-ref['delta_pp'])<1e-10
                assert np.allclose(forward(hist0,beta,32),execute(h,32,beta))
                hist,r=build(dist,beta,noise,[1-RELIABILITY,RELIABILITY])
                assert abs(forward(hist,beta,32)[0]-direct(hist,beta,32))<1e-12
                assert r['slack']>0
                proof.append(dict(**r,original_pp=old['delta_pp']))
                for T in (32,256,1024,2048):
                    acc,overflow=forward(hist,beta,T)
                    results.append(dict(dist=dist,beta=beta,noise=noise,T=T,
                        witness=acc,U=r['U'],minus_U_pp=100*(acc-r['U']),overflow=overflow))
                print(dist,beta,noise,round(r['delta_pp'],6),round(results[-2]['minus_U_pp'],6),round(results[-1]['minus_U_pp'],6),flush=True)
    pd.DataFrame(proof).to_csv(ROOT/'signal_certificate.csv',index=False)
    pd.DataFrame(results).to_csv(ROOT/'signal_finite.csv',index=False)
    thresholds=[]
    for r in proof:
        if r['noise']!='clean':
            continue
        cost=2*float(F(r['lam']))+r['net_first_four']
        for rule,q in [('always',gain(r['dist'],'clean')[:,:4,1].mean()),
                       ('positive_signal',r['q_favorable']-.5)]:
            critical=1-np.sqrt(cost/q)
            thresholds.append(dict(dist=r['dist'],beta=r['beta'],rule=rule,cost=cost,
                                   clean_gain=q,critical_register_error=critical))
    pd.DataFrame(thresholds).to_csv(ROOT/'thresholds.csv',index=False)

if __name__=='__main__':
    main()
