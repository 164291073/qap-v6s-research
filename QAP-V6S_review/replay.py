"""Replay only with trusted sibling code. Extra, post-hoc controls use the paper seeds."""
from pathlib import Path
import sys,zipfile,hashlib,json
from concurrent.futures import ProcessPoolExecutor
ROOT = Path(__file__).resolve().parent
SRC = ROOT.parent/'QAP-V6S'
sys.path.insert(0,str(SRC))
import numpy as np
import pandas as pd
import torch
import rollout as r
from protocol import PRESETS,PREVIEWS,METHODS
KEY=['run','dist','noise','price','beta','method']

class Split(r.Batch):
    """2x2: rule for Q admission vs tree actually used if admitted to classical."""
    names = ['tree_only','bayes','admission_only','lookahead','la_fixed26','la_cheap_only']
    def __init__(self,dist):
        super().__init__(dist,32,'cpu')
        self.is_c[:] = False
        self.blind[:] = False
        self.fixed[:] = False
        self.fixed[:,4] = True
        self.model[:,4] = self.model[:,1]
        hybrid = self.pid[:,3:4].clone()
        self.pid = self.pid[:,1:2].clone().expand(-1,6,-1).clone()
        self.pid[:,[0,3,4,5]] = hybrid
        self.admission = self.pid.clone()
        self.admission[:,0] = 0
        self.admission[:,2] = hybrid[:,0]
        self.tags = [(*x[:-1],self.names[METHODS.index(x[-1])]) for x in self.tags]
    def decide(self,k,ri,b,fee,belief):
        tree = self.pid
        try:
            self.pid = self.admission
            use,d,lo,hi = super().decide(k,ri,b,fee,belief)
        finally:
            self.pid = tree
        use[:,5] &= fee[:,0]==2
        return use,d,lo,hi

def worker(args):
    path,offset,num = args
    torch.set_num_threads(1)
    ids = list(range(3100+offset,3130,num))
    with zipfile.ZipFile(path) as z:
        df = pd.read_csv(z.open('summary.csv'),float_precision='round_trip')
    ref = df[df.run.isin(ids)].set_index(KEY).sort_index()
    original = r.batches(32,'cpu')
    # Restrict the extra controls to variable fees. Also examine the clean price counterfactuals.
    r.cases=lambda:[(d,n,'variable') for d in PREVIEWS for n in ('clean','reg05','reg10')]
    groups=[Split(d) for d in PREVIEWS]
    r.cases=lambda:[(d,'clean',f) for d in PREVIEWS for f in ('same_mean','no2')]
    prices=[r.Batch(d,32,'cpu') for d in PREVIEWS]
    extra,checks,pricing=[],[],[]
    for i in ids:
        x = r.sample(4096,32,i)
        actual = pd.DataFrame([row for g in original for row in g.play(x,i)]).set_index(KEY).sort_index()
        saved = ref.loc[[i]]
        pd.testing.assert_frame_equal(actual,saved,atol=1e-10,rtol=1e-10,check_dtype=False)
        err = (actual-saved).abs().max()
        checks.append(dict(run=i,rows=len(saved),**err.to_dict()))
        contrast = pd.DataFrame([row for g in groups for row in g.play(x,i)]).set_index(KEY).sort_index()
        for method in ['bayes','lookahead']:
            pd.testing.assert_frame_equal(contrast.xs(method,level='method'),
                actual.xs(method,level='method').xs('variable',level='price',drop_level=False),
                atol=1e-11,rtol=1e-11,check_dtype=False)
        extra.append(contrast.reset_index())
        pricing.extend([row for g in prices for row in g.play(x,i) if row['method'] in ('bayes','lookahead')])
        print(i,'reproduced',len(saved),flush=True)
    return pd.DataFrame(checks),pd.concat(extra,ignore_index=True),pd.DataFrame(pricing)

if __name__=='__main__':
    path=sys.argv[1]
    with zipfile.ZipFile(path) as z:
        mf=json.loads(z.read('manifest.json'))
        for f in SRC.glob('*'):
            if f.is_file() and f.suffix in ('.py','.json'):
                assert hashlib.sha256(f.read_bytes()).hexdigest()==mf['sha256'][f.name]
    with ProcessPoolExecutor(3) as pool:
        parts=list(pool.map(worker,[(path,k,3) for k in range(3)]))
    for name,dfs in zip(['replay_max_errors','factorial_runs','pricing_runs'],zip(*parts)):
        pd.concat(dfs,ignore_index=True).sort_values('run',kind='stable').to_csv(ROOT/(name+'.csv'),index=False)
