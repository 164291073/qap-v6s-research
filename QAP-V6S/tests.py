"""Deterministic regression and independent small-instance checks."""
import unittest
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from collections import deque

import torch
import numpy as np

from probe import gain,gate_rows,forward,prior,SIGNS,LABEL
from planning import solve,population
from protocol import PRESETS,PREVIEWS,FEES,PRIMARY,SWITCH
from witness import mixture,shadow,execute
from rollout import update,batches,evaluate
from analysis import holm,check_rows

torch.set_num_threads(1)

class Check(unittest.TestCase):
    def test_probabilities(self):
        self.assertEqual(len(list(gate_rows())),384)
        self.assertAlmostEqual(gain("v6","clean").max(),.156349703762408,12)
        self.assertAlmostEqual(gain("v6","clean")[:,:4,1].mean(),.0979294215604298,12)

    def test_dephase(self):
        y = forward(2,.012,"register",1.)
        self.assertLess(np.ptp(y),1e-12)
        self.assertLess(abs(y@LABEL).max(),1e-12)
        self.assertLess(np.ptp(forward(0,.0001,"wire_z",.5)),1e-12)

    def test_v6(self):
        c = solve("v6",32)
        for price,cap in (("equal",.6443314012762383),("variable",.6521690878752536)):
            a,b = list(population("v6","clean",price,[32],c))
            self.assertAlmostEqual(a["classical"],.6028177394690627,12)
            self.assertAlmostEqual(b["classical"],.643992703253708,12)
            self.assertAlmostEqual(b["revealed"],cap,12)

    def test_uncompressed(self):
        for d in PREVIEWS:
            u = prior(d)@LABEL.T
            v = solve(d,3,record=True)
            for t in range(1,4):
                @lru_cache(None)
                def full(x,b):
                    use = np.all((np.array(x)==0)|(SIGNS==x),axis=1)
                    best = .5*abs(u[:,use].mean(1))+v.value[t-1,b]
                    if b>0:
                        for i in range(5):
                            if x[i]==0:
                                l,r = (full(x[:i]+(s,)+x[i+1:],b-1) for s in (-1,1))
                                best = np.maximum(best,(l+r)/2)
                    return best
                for b in range(10):
                    np.testing.assert_allclose(full((0,)*5,b),v.root[t,b],atol=1e-12,rtol=0.)
                full.cache_clear()

    def test_hybrid_tables(self):
        for d in PREVIEWS:
            for f in ("variable","equal"):
                a = solve(d,8,f,"reg05",record=True)
                b = solve(d,8,f,"reg05")
                np.testing.assert_allclose(a.value,b.value,atol=1e-11)
                self.assertTrue((b.upper+1e-11>=b.value).all())

    def test_prices(self):
        for f in ("variable","same_mean"):
            self.assertAlmostEqual(sum(p*x for x,p in FEES[f]),3.8)
        c = solve("shift",8)
        for f in ("fixed5","fixed6"):
            for row in population("shift","clean",f,[8],c):
                self.assertAlmostEqual(row["cap_pp"],0.,10)

    def test_shadow(self):
        for b,lam,g in ((2,F(137,3300),.2234867779519025),(3,F(3,74),.25272510719023156)):
            self.assertEqual(shadow("v6",b),lam)
            self.assertAlmostEqual(mixture("v6",b,"clean","variable")[0]["delta_pp"],g,12)
            self.assertTrue(mixture("v6",b,"clean","equal")[0]["vanishing_sufficient"])
            self.assertFalse(mixture("v6",b,"reg10","variable")[0]["positive_sufficient"])

    def test_truncation(self):
        # Independent backward recursion over time and cash, including T=1.
        for T in (1,2,7):
            for b in (2,3):
                _,h = mixture("shift",b,"reg05","variable")
                @lru_cache(None)
                def ref(t,cash):
                    if t==T:
                        return 0.
                    p,g = h[int(cash>=b*(T-t))]
                    return sum(g[k]+p[k]*ref(t+1,cash-k) for k in range(min(cash,5)+1))
                self.assertAlmostEqual(execute(h,T,b)[0],.5+ref(0,T*b)/T,13)
                ref.cache_clear()

    def test_feedback(self):
        signals = np.array([.66,.34,.34,.66,.66])
        outcomes = [(.4,.6),(.61,.47),(1.,1.),(.32,.78),(.2,.3)]
        q = deque()
        belief = .5
        for t in range(len(signals)):
            post,belief = update(belief,signals,t,q)
            mass = np.zeros(2)
            for path in product((0,1),repeat=t+1):
                prob = .5
                for j,z in enumerate(path):
                    if j:
                        prob *= SWITCH if path[j-1]!=z else 1-SWITCH
                    prob *= signals[j] if z else 1-signals[j]
                    if j<=t-2:
                        prob *= outcomes[j][z]
                mass[path[-1]] += prob
            self.assertAlmostEqual(post,mass[1]/mass.sum(),13)
            q.append(outcomes[t])

    def test_protocol(self):
        self.assertEqual(len(set(PRIMARY)),8)
        ids = [i for c in PRESETS.values() for i in range(c["start"],c["start"]+c["runs"])]
        self.assertEqual(len(ids),len(set(ids)))
        np.testing.assert_allclose(holm([.05,.001,.01,.4]),[.10,.004,.03,.4])

    def test_replay(self):
        c = PRESETS["smoke"]
        batch = batches(c["T"],"cpu")
        a = evaluate(batch,c,93000)
        check_rows(a,c,93000)
        self.assertEqual(a,evaluate(batch,c,93000))
        self.assertEqual(len(a),144)
        self.assertTrue(all(r["rate18"]+r["rate34"]==0 for r in a if r["method"]=="fixed26"))
        self.assertTrue(all(r["cheap_count"]==0 for r in a if r["price"]=="equal"))

    def test_device(self):
        if not torch.cuda.is_available():
            self.skipTest("No CUDA on this machine")
        c = PRESETS["smoke"]
        a,b = [evaluate(batches(c["T"],dev),c,93001) for dev in ("cpu","cuda")]
        for x,y in zip(a,b):
            for field in ("accuracy","shot_accuracy","units","q_rate","depth_per_item"):
                self.assertAlmostEqual(x[field],y[field],10)

if __name__=="__main__":
    unittest.main(verbosity=2)
