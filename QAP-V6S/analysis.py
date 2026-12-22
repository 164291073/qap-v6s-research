"""Population checks, planned paired contrasts, exploratory diagnostics."""
import numpy as np
import pandas as pd
from scipy import stats

from protocol import PREVIEWS, METHODS, RATES, PRIMARY, BOOT, SEED_BASE, scan, cases
from probe import gate_rows
from planning import population, solve
from witness import rational_rows, execute, mixture

KEY = ["dist","noise","price","beta"]
FULL = ("paper","replica")

def exact_tables(cfg):
    gates = pd.DataFrame(gate_rows())
    rational = [row for d in PREVIEWS for b in RATES for row in rational_rows(d,b)]
    base = {d:solve(d,max(cfg["grid"])) for d in PREVIEWS}
    results,certs,extended = [],[],[]
    tasks = list(scan(cfg["preset"]))
    for j,((d,n,f),grid) in enumerate(tasks):
        print(f"  DP {j+1:02}/{len(tasks)}  {d} {n} {f}  max T={max(grid)}",flush=True)
        checks = {}
        for beta in RATES:
            cert,h = mixture(d,beta,n,f)
            checks[beta] = (cert,h)
            certs.append(cert)
            if f in ("equal","variable") and cfg["preset"] in FULL:
                w,over = execute(h,1024,beta)
                extended.append(dict(dist=d,noise=n,price=f,beta=beta,T=1024,
                                     witness=w,overflow_probability=over,U=cert["U"],
                                     witness_minus_ceiling_pp=100*(w-cert["U"])))
        for row in population(d,n,f,grid,base[d]):
            cert,h = checks[row["beta"]]
            w,over = execute(h,row["T"],row["beta"])
            if w>row["blind_dp"]+1e-10 or row["classical"]>cert["U"]+1e-10:
                raise ArithmeticError("Witness or classical ceiling violated")
            if cert["vanishing_sufficient"] and row["revealed"]>cert["U"]+1e-10:
                raise ArithmeticError("Hybrid ceiling violated")
            row.update(witness=w,witness_pp=100*(w-row["classical"]),U=cert["U"],
                       overflow_probability=over,witness_minus_ceiling_pp=100*(w-cert["U"]),
                       classical_total_gap=(cert["U"]-row["classical"])*row["T"])
            results.append(row)
    frames = dict(population=pd.DataFrame(results),certificates=pd.DataFrame(certs),
                  trees=pd.DataFrame(rational),circuits=gates)
    if extended:
        frames["long_witness"] = pd.DataFrame(extended)
    return frames

def check_rows(data,cfg,run):
    frame = pd.DataFrame(data)
    keys = set((d,n,f,b,m) for d,n,f in cases() for b in RATES for m in METHODS)
    if len(frame)!=len(keys) or set(frame[KEY+["method"]].itertuples(index=False,name=None))!=keys:
        raise ValueError("Missing or duplicate scenario")
    if not ((frame.run==run)&(frame["T"]==cfg["T"])&
            (frame.episodes==cfg["episodes"])&(frame.budget==frame.beta*cfg["T"])).all():
        raise ValueError("Wrong seed or size")
    if not (np.isfinite(frame.select_dtypes("number")).all().all()
            and frame.accuracy.between(0,1).all() and frame.shot_accuracy.between(0,1).all()
            and (frame.units<=frame.beta+1e-12).all()
            and (frame.units>=frame.reads).all()
            and np.allclose(frame.q_rate,frame.rate18+frame.rate26+frame.rate34)
            and np.allclose(frame.q_rate*cfg["T"]*cfg["episodes"],frame.q_count)
            and np.allclose(frame.units[frame.price=="equal"],
                            (frame.reads+4*frame.q_rate)[frame.price=="equal"])):
        raise ArithmeticError("Invalid resources or accuracy")
    base = frame[frame.method=="classical"]
    if (base.q_count!=0).any() or (base.groupby(["dist","beta"]).accuracy.std()>1e-12).any():
        raise ArithmeticError("Classical stream should not depend on fee or noise")
    clean = frame[(frame.noise=="clean")&frame.method.isin(["bayes","ignore_noise"])]
    if (clean.groupby(KEY).accuracy.std()>1e-12).any():
        raise ArithmeticError("Calibration control mismatch")

def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1.,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    return adjusted

def pair(row,a,b,samples,main=False):
    p = row.pivot(index="run",columns="method",values="accuracy")
    x = (p[a]-p[b]).to_numpy()*100
    shot = row.pivot(index="run",columns="method",values="shot_accuracy")
    y = (shot[a]-shot[b]).to_numpy()*100
    d = dict(lhs=a,rhs=b,runs=len(x),delta_pp=x.mean(),median_pp=np.median(x),
             wins=int((x>0).sum()),ties=int((x==0).sum()),losses=int((x<0).sum()),
             shot_pp=y.mean())
    if samples is not None:
        d["ci_low"],d["ci_high"] = np.quantile(x[samples].mean(1),[.025,.975])
        d["shot_low"],d["shot_high"] = np.quantile(y[samples].mean(1),[.025,.975])
        if main:
            # A degenerate group is conservatively treated as non-rejecting.
            d["degenerate"] = np.ptp(x)<1e-13
            d["p"] = 1. if d["degenerate"] else stats.ttest_1samp(x,0.).pvalue
            nz = d["wins"]+d["losses"]
            d["sign_p"] = stats.binomtest(d["wins"],nz).pvalue if nz else 1.
    return d

def summarize(rows,pop,cfg):
    df = pd.DataFrame(rows)
    if df.run.nunique()!=cfg["runs"] or df.duplicated(["run",*KEY,"method"]).any():
        raise ArithmeticError("Missing or repeated run")
    cols = ["accuracy","shot_accuracy","units","reads","q_rate","phase_calls","depth_per_item",
            "rate18","rate26","rate34","q_increment","cheap_increment","last3_increment"]
    averages = df.groupby(KEY+["method"])[cols].mean().reset_index()
    counts = df.groupby(KEY+["method"])[["q_count","cheap_count","last3_count"]].sum().reset_index()
    averages = averages.merge(counts,on=KEY+["method"],validate="one_to_one")
    for field in ("cheap","last3"):
        averages[field+"_share"] = averages[field+"_count"]/averages.q_count.replace(0,np.nan)
    main,other,mc = [],[],[]
    samples = None
    if cfg["preset"] in FULL:
        samples = np.random.default_rng(SEED_BASE+cfg["start"]+1000000).integers(
            cfg["runs"],size=(BOOT,cfg["runs"]))
    ref = pop[pop["T"]==cfg["T"]].set_index(KEY)
    for tag,group in df.groupby(KEY):
        info = dict(zip(KEY,tag))
        if ((tag[0],tag[1]),tag[2],tag[3]) in PRIMARY:
            main.append(dict(**info,**pair(group,"bayes","classical",samples,True)))
        for a,b in (("bayes","classical"),("blind_dp","classical"),("lookahead","bayes"),
                    ("bayes","blind_dp"),("bayes","ignore_noise"),("bayes","fixed26")):
            other.append(dict(**info,**pair(group,a,b,samples)))
        for method in ("classical","blind_dp"):
            x = group[group.method==method].accuracy
            value = ref.loc[tag,method]
            mc.append(dict(**info,method=method,expected=value,observed=x.mean(),
                           error_pp=100*(x.mean()-value),se_pp=100*x.sem()))
    primary = pd.DataFrame(main)
    if len(primary)!=len(PRIMARY):
        raise ValueError("Incomplete primary family")
    if samples is not None:
        primary["p_holm"] = holm(primary.p)
        primary["sign_holm"] = holm(primary.sign_p)
    return dict(summary=df,means=averages,primary=primary,exploratory=pd.DataFrame(other),
                mc_check=pd.DataFrame(mc))
