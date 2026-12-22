"""Fresh simulation after the paper-seed ablation, not an external preregistration.
Locked target: for each of 12 variable-price scenarios, admission-only minus
tree-only expected accuracy is positive for B=64 and negative for B=96.
Use a separate family of 12 two-sided paired t tests + Holm. No selection.
"""
import sys,hashlib,json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy import stats
from replay import ROOT,SRC,torch,r,PREVIEWS,Split
from analysis import holm

def worker(offset):
    torch.set_num_threads(1)
    r.cases=lambda:[(d,n,'variable') for d in PREVIEWS for n in ('clean','reg05','reg10')]
    groups=[Split(d) for d in PREVIEWS]
    rows=[]
    for i in range(5100+offset,5130,3):
        x=r.sample(4096,32,i)
        for group in groups:
            rows.extend(group.play(x,i))
        print('CPU',i,flush=True)
    return rows

def main():
    inputs=list(SRC.glob('*.py'))+[SRC/'design.json',ROOT/'replay.py',ROOT/'confirm.py']
    cfg=dict(start=5100,end=5129,T=32,episodes=4096,seed_base=760000000000,device='cpu',
        endpoint='admission_only.accuracy - tree_only.accuracy',B64='positive',B96='negative',
        paired_t='two-sided Holm 12',torch=str(torch.__version__),numpy=np.__version__,
        source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs})
    (ROOT/'confirm_config.json').write_text(json.dumps(cfg,indent=2),encoding='utf8')
    with ProcessPoolExecutor(3) as pool:
        df=pd.DataFrame([row for part in pool.map(worker,range(3)) for row in part])
    df=df.sort_values(['run','dist','noise','beta','method'])
    assert len(df)==2160 and df.run.nunique()==30 and (df.units<=df.beta).all()
    df.to_csv(ROOT/'confirm_runs.csv',index=False)
    idx=np.random.default_rng(651005).integers(30,size=(20000,30))
    result=[]
    for (dist,noise,beta),g in df.groupby(['dist','noise','beta']):
        v=g.pivot(index='run',columns='method',values='accuracy')*100
        a=v.admission_only-v.bayes
        t=v.tree_only-v.bayes
        y=(a-t).values
        lo,hi=np.quantile(y[idx].mean(1),[.025,.975])
        result.append(dict(dist=dist,noise=noise,beta=beta,admission=a.mean(),tree=t.mean(),
                      diff=y.mean(),low=lo,high=hi,positive=int((y>0).sum()),
                      correct_sign=(y.mean()>0 if beta==2 else y.mean()<0),
                      p=stats.ttest_1samp(y,0).pvalue))
    d=pd.DataFrame(result)
    d['holm12']=holm(d.p)
    d.to_csv(ROOT/'confirm.csv',index=False)
    print(d.to_string(index=False))
if __name__=='__main__':
    main()
