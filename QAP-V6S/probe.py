"""Independent forward simulation of all 32 sign strings. No V6 imports."""
import json
from functools import lru_cache
from itertools import combinations, product
from pathlib import Path

import numpy as np
from protocol import PREVIEWS, GATE_P, NOISE, DEPTH

SIGNS = np.array(list(product((-1.,1.), repeat=5)))
LABEL = SIGNS.prod(axis=1)[:,None]*SIGNS
J = np.arange(16)
ADDR = np.zeros((16,2), int)
ADDR[:10] = list(combinations(range(5),2))
HAM = np.array([[int(i^j).bit_count() for j in J] for i in J])
MODELS = json.loads(Path(__file__).with_name("design.json").read_text(encoding="utf8"))["models"][:3]

def prior(dist):
    r = np.array(PREVIEWS[dist])/100.
    return np.column_stack([r]+[(1-r)/4]*4)

def gates(index):
    m = MODELS[index]
    seq = [("ry",3,2*np.arcsin(1/np.sqrt(5))),("ry",0,np.pi/2)]
    for t in (1,2):
        seq += [("ry",t,np.pi/4),("cx",3,t)]*2
    seq += [("phase",0,0),("phase",1,0)]
    for a,pairs in zip(m["angles"],m["wires"],strict=True):
        seq += [("ry",k,v) for k,v in enumerate(a) if abs(v)>1.e-12]
        seq += [("cx",*pair) for pair in pairs]
    end = np.zeros(4,int)
    for op,i,j in seq:
        wires = [i] if op=="ry" else [i,j] if op=="cx" else list(range(4))
        end[wires] = 1+max(end[wires])
    if max(end)!=DEPTH[index] or sum(g[0]=="cx" for g in seq)!=(12,20,28)[index]:
        raise ValueError("Circuit topology mismatch")
    return seq

def local_channel(rho, wire, p):
    # Apply the three one-qubit channels to each 2 x 2 block, in forward order.
    if p==0:
        return rho
    a = np.moveaxis(rho.reshape((-1,)+(2,)*8),(4-wire,8-wire),(-2,-1)).copy()
    trace = a[...,0,0]+a[...,1,1]
    a *= 1-p
    a[...,0,0] += p*trace/2
    a[...,1,1] += p*trace/2
    a[...,0,0] += p*a[...,1,1]
    a[...,1,1] *= 1-p
    a[...,0,1] *= 1-p  # amplitude and phase damping each contribute sqrt(1-p)
    a[...,1,0] *= 1-p
    return np.moveaxis(a,(-2,-1),(4-wire,8-wire)).reshape(rho.shape)

def forward(index, p, channel, eps):
    if channel not in ("register","wire_z") or not 0<=eps<=1:
        raise ValueError("Invalid noise")
    # Each phase query is followed by a completely positive dephasing map.
    decay = np.where(HAM==0,1.,1-eps) if channel=="register" else (1-2*eps)**HAM
    rho = np.zeros((1,16,16))
    rho[0,0,0] = 1.
    for op,i,j in gates(index):
        if op=="phase":
            phase = SIGNS[:,ADDR[:,i]]
            rho = rho*phase[:,:,None]*phase[:,None,:]*decay
            continue
        if op=="ry":
            c,s = np.cos(j/2),np.sin(j/2)
            u = np.kron(np.eye(2**(3-i)),np.kron([[c,-s],[s,c]],np.eye(2**i)))
            rho = u@rho@u.T
        else:
            ix = J ^ (((J >> i)&1)<<j)
            rho = rho[:,ix][:,:,ix]
        rho = local_channel(rho,i,p)
        if op=="cx":
            rho = local_channel(rho,j,p)
    if (np.max(abs(np.trace(rho,axis1=1,axis2=2)-1))>2e-12
        or np.linalg.eigvalsh(rho).min() < -1e-10):
        raise ArithmeticError("Non-physical density")
    # Z on wire 0. Other independent readout flips leave this marginal unchanged.
    z = np.diagonal(rho,axis1=1,axis2=2)@(1-2*(J&1))*(1-2*p)
    if np.max(abs(z))>1+1e-12:
        raise ArithmeticError("Invalid readout")
    return z

@lru_cache(None)
def readout(noise):
    # regime x string x circuit, expected +/-1 prediction
    return np.stack([np.column_stack([forward(i,p,*NOISE[noise]) for i in range(3)])
                     for p in GATE_P])

@lru_cache(None)
def gain(dist,noise):
    # Average over iid strings and the omitted index, conditional on regime and r.
    return np.einsum("rs,zsd->zrd",prior(dist)@LABEL.T,readout(noise))/64.

def gate_rows():
    for dist,levels in PREVIEWS.items():
        for name,(kind,e) in NOISE.items():
            q = gain(dist,name)
            if kind=="register" and not np.allclose(q,gain(dist,"clean")*(1-e)**2,atol=1e-12,rtol=0):
                raise ArithmeticError("Register dephasing identity failed")
            for z,p in enumerate(GATE_P):
                for r,level in enumerate(levels):
                    for d,dep in enumerate(DEPTH):
                        yield dict(dist=dist,noise=name,channel=kind,epsilon=e,gate_p=p,regime=z,
                                   preview=level/100,depth=dep,cx=(12,20,28)[d],phase_queries=2,
                                   accuracy=.5+q[z,r,d])
