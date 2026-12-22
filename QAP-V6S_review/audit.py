"""Verify both archives. Use the local QAP-V6S only. Export paired effects."""
import sys,hashlib,json,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'QAP-V6S'))
import analysis as qa
from protocol import settings,PRESETS
K=['dist','noise','price','beta']
def read(name):
    return pd.read_csv(ROOT/(name+'.csv'),float_precision='round_trip')
def write(df,name):
    df.to_csv(ROOT/(name+'.csv'),index=False)
    return df
def checksum(x):
    return hashlib.sha256(x).hexdigest()
def check(path,preset):
    with zipfile.ZipFile(path) as z:
        checks=json.loads(z.read('checksums.json'))
        assert not z.testzip() and len(checks)==59 and len(z.namelist())==60
        assert all(checksum(z.read(f))==s for f,s in checks.items())
        m=json.loads(z.read('manifest.json'))
        cfg=m['config']
        assert m['protocol']==json.loads(json.dumps(settings())) and cfg==dict(PRESETS[preset],preset=preset)
        assert len(m['sha256'])==12
        for name,s in m['sha256'].items():
            assert checksum(z.read('source/'+name))==s==checksum((ROOT.parent/'QAP-V6S'/name).read_bytes())
        data=[]
        for i in range(cfg['start'],cfg['start']+30):
            a=json.loads(z.read(f'runs/seed_{i:05d}.json'))
            assert checksum(json.dumps(a['rows'],ensure_ascii=False,indent=2).encode())==a['sha256']
            qa.check_rows(a['rows'],cfg,i)
            data.extend(a['rows'])
        files={f[:-4]:pd.read_csv(z.open(f),float_precision='round_trip') for f in checks if f.endswith('.csv')}
    for name,df in qa.summarize(data,files['population'],cfg).items():
        pd.testing.assert_frame_equal(df,files[name],check_like=True,check_dtype=False,atol=1e-12,rtol=1e-8)
    print('verified',preset,len(data),max(abs(files['mc_check'].error_pp)))
    return files

def effect(x):
    x=np.asarray(x,dtype=float)
    m=x.mean()
    p=stats.ttest_1samp(x,0.).pvalue if np.ptp(x)>1e-13 else 1.
    lo,hi=np.quantile(x[SAMPLES].mean(1),[.025,.975])
    return dict(diff=m,lo=lo,hi=hi,p=p,wins=int((x>0).sum()),ties=int((x==0).sum()))

def effects(g):
    ret={}
    for name,metric in [('acc','accuracy'),('shot','shot_accuracy')]:
        v=g.pivot(index='run',columns='method',values=metric)*100
        assert len(v)==30
        x=v.lookahead-v.bayes
        y=v.lookahead-v.classical
        for k,z in [('lb',x),('lc',y),('bc',v.bayes-v.classical)]:
            ret.update({name+'_'+k+'_'+key:val for key,val in effect(z).items()})
    return ret
SAMPLES=np.random.default_rng(68195163).integers(30,size=(20000,30))
def run():
    gpu=check(sys.argv[1],'paper')
    cpu=check(sys.argv[2],'replica')
    exact=qa.exact_tables(dict(PRESETS['paper'],preset='paper'))
    for f in exact:
        for files in (gpu,cpu):
            pd.testing.assert_frame_equal(exact[f],files[f],check_dtype=False,atol=2e-11,rtol=3e-10)
    primary=pd.concat([f['primary'].assign(batch=b) for b,f in [('GPU',gpu),('CPU',cpu)]])
    write(primary,'primary')
    allrows=[]
    for b,f in [('GPU',gpu),('CPU',cpu)]:
        contrasts=pd.DataFrame([dict(batch=b,**dict(zip(K,k)),**effects(g)) for k,g in f['summary'].groupby(K)])
        for c in ['acc_lb','shot_lb','acc_lc','shot_lc','shot_bc']:
            contrasts[c+'_holm24']=qa.holm(contrasts[c+'_p'])
        allrows.append(contrasts)
    write(pd.concat(allrows),'effects')
    m=write(gpu['means'],'paper_means')
    write(gpu['population'],'population')
    write(gpu['certificates'],'certificates')
    write(gpu['long_witness'],'long_witness')
    write(gpu['exploratory'],'original_exploratory')
    factor=read('factorial_runs')
    mechanism=[]
    for k,g in factor.groupby(K):
        v=g.pivot(index='run',columns='method',values='accuracy')*100
        a=v.admission_only-v.bayes
        t=v.tree_only-v.bayes
        tot=v.lookahead-v.bayes
        inter=tot-a-t
        s=dict(zip(K,k))
        for label,x in [('admission',a),('tree',t),('interaction',inter),('both',tot),
                     ('admission_minus_tree',a-t),('depth',v.lookahead-v.la_fixed26),
                     ('expensive',v.lookahead-v.la_cheap_only)]:
            s.update({label+'_'+key:val for key,val in effect(x).items()})
        s['symmetric_admission_share']=(a.mean()+.5*inter.mean())/tot.mean()
        mechanism.append(s)
    mm=pd.DataFrame(mechanism)
    mm['contrast_holm12']=qa.holm(mm.admission_minus_tree_p)
    write(mm,'mechanism')
    pricing=read('pricing_runs')
    orig=gpu['summary'].query("noise=='clean' and price=='variable'")
    prices=[]
    for k,g in pd.concat([orig,pricing]).groupby(['dist','beta']):
        v=g[g.method=='lookahead'].pivot(index='run',columns='price',values='accuracy')*100
        c=g[g.method=='classical'].set_index('run').accuracy*100
        for col in ['variable','same_mean','no2']:
            d=effect(v[col]-c)
            prices.append(dict(dist=k[0],beta=k[1],price=col,**d))
        prices.append(dict(dist=k[0],beta=k[1],price='variable_minus_same_mean',**effect(v.variable-v.same_mean)))
    write(pd.DataFrame(prices),'price_effects')
    # Crossed conditions, one row per paired seed, never 12x30 independent draws
    totals=[]
    for batch,f in [('GPU',gpu),('CPU',cpu)]:
        v=f['summary'].query("price=='variable'")
        for metric in ['accuracy','shot_accuracy']:
            w=v.pivot(index=['run','dist','noise','beta'],columns='method',values=metric)*100
            x=(w.lookahead-w.bayes).groupby(level='run').mean()
            totals.append(dict(batch=batch,metric=metric,**effect(x)))
    write(pd.DataFrame(totals),'scenario_average')
    print('verified all')
if __name__=='__main__':
    run()
