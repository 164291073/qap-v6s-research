"""Locked settings. The first eight Bayes vs classical comparisons form one family."""
from itertools import product

PREVIEWS = {"v6": (20,22,24,26,29,34,42,55), "shift": (20,23,25,28,32,37,45,60)}
FEES = {
    "equal": ((4,1.),),
    "variable": ((2,.30),(4,.50),(6,.20)),
    "no2": ((4,.80),(6,.20)),
    "same_mean": ((3,.40),(4,.50),(6,.10)),
    **{f"fixed{f}": ((f,1.),) for f in (2,3,5,6)}
}
NOISE = {"clean": ("register",0.), "reg05": ("register",.05), "reg10": ("register",.10),
         "wire02": ("wire_z",.02)}
GATE_P = (.012,.0001)  # bad, good
DEPTH = (18,26,34)
SWITCH, RELIABILITY, LAG = .04,.66,2
RATES = (2,3)
COSTS = ("equal","variable")
METHODS = ("classical","bayes","blind_dp","lookahead","ignore_noise","fixed26")
PRIMARY = tuple(product((("v6","clean"),("shift","reg05")),COSTS,RATES))
PRESETS = {
    "smoke": dict(start=93000, runs=2, episodes=128, T=8, grid=[4,8]),
    "pilot": dict(start=83000, runs=4, episodes=1024, T=32, grid=[8,16,32,64]),
    "paper": dict(start=3100, runs=30, episodes=4096, T=32, grid=[8,16,32,64,128,256]),
    "replica": dict(start=4100, runs=30, episodes=4096, T=32, grid=[8,16,32,64,128,256])
}
BOOT = 10000
SEED_BASE = 760_000_000_000

def cases():
    return list(product(PREVIEWS,("clean","reg05","reg10"),COSTS))

def scan(preset):
    """Unique configurations with their own horizon grid. Other axes fixed."""
    cfg = PRESETS[preset]
    for dist,noise,price in product(PREVIEWS,NOISE,FEES):
        core = price in COSTS and noise in ("clean","reg05")
        if core:
            yield (dist,noise,price), cfg["grid"]
        elif noise=="clean" or price in COSTS:
            yield (dist,noise,price), [cfg["T"]]

def settings():
    return dict(previews_percent=PREVIEWS, fees=FEES, oracle=NOISE, gate_p=GATE_P,
                switch=SWITCH, reliability=RELIABILITY, delay=LAG, depth=DEPTH,
                methods=METHODS, primary=PRIMARY, endpoint="100*(bayes.accuracy - classical.accuracy)",
                primary_test="two-sided paired t, Holm family of 8, alpha=.05",
                bootstrap=BOOT, seed_base=SEED_BASE, cases=cases(), beta=RATES)
