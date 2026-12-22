"""Standalone QAP-V6S supplementary experiments."""
import argparse
import hashlib
import json
import os
import platform
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import torch

from analysis import exact_tables,check_rows,summarize
from protocol import PRESETS,settings
from rollout import batches,evaluate

ROOT = Path(__file__).resolve().parent
FILES = ("run.py","analysis.py","planning.py","probe.py","protocol.py","witness.py",
         "rollout.py","plots.py","tests.py","design.json","requirements.txt","README.md")

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def encode(data):
    return json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)

def write(path,text):
    tmp = path.with_suffix(path.suffix+".part")
    tmp.write_text(text,encoding="utf-8")
    tmp.replace(path)

def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preset",choices=PRESETS,default="smoke")
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--output",type=Path,help="Relative to QAP-V6S, or absolute")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--verify-run",type=int,help="Replay one completed seed in this environment")
    return p.parse_args()

def setup(args):
    cfg = dict(PRESETS[args.preset],preset=args.preset)
    device = args.device
    if device=="cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Check the PyCharm .venv and PyTorch CUDA build or use --device cpu.")
    torch.set_num_threads(1)
    out = (ROOT/(args.output or Path("results")/("v6s_"+args.preset))).resolve()
    out.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR",str(out/".mpl"))
    import matplotlib
    env = dict(python=platform.python_version(),os=platform.platform(),torch=str(torch.__version__),
               numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__,
               matplotlib=matplotlib.__version__,device=device,cuda=torch.version.cuda,
               hardware=torch.cuda.get_device_name(0) if device=="cuda" else "CPU")
    if device=="cuda":
        torch.backends.cuda.matmul.allow_tf32=False
    info = dict(config=cfg,protocol=settings(),environment=env,sha256={k:sha(ROOT/k) for k in FILES})
    mf = out/"manifest.json"
    if any(p.name!=".mpl" for p in out.iterdir()):
        if not (args.resume or args.verify_run is not None) or not mf.is_file():
            raise SystemExit("Folder exists. Use --resume for this run or choose a new --output.")
        if json.loads(mf.read_text(encoding="utf8"))!=json.loads(encode(info)):
            raise SystemExit("Files, setup or device changed. Use a fresh --output directory.")
    if not mf.exists():
        if args.verify_run is not None:
            raise SystemExit("Missing original run")
        write(mf,encode(info))
    print("Device",env["hardware"],"| PyTorch",env["torch"],"| CUDA",env["cuda"],flush=True)
    print(f"{args.preset} | {cfg['runs']} IDs x {cfg['episodes']} episodes x {cfg['T']} rounds",flush=True)
    print("Output",out,flush=True)
    return out,cfg

def store_run(path,rows):
    digest = hashlib.sha256(encode(rows).encode()).hexdigest()
    write(path,encode(dict(rows=rows,sha256=digest)))

def read_run(path,cfg,i):
    rec = json.loads(path.read_text(encoding="utf8"))
    if hashlib.sha256(encode(rec["rows"]).encode()).hexdigest()!=rec["sha256"]:
        raise ValueError(f"Damaged checkpoint {path}. Use a fresh --output.")
    check_rows(rec["rows"],cfg,i)
    return rec["rows"]

def package(out,files):
    target = out.with_name(out.name+"_analysis.zip")
    tmp = target.with_suffix(".zip.part")
    members = {p.relative_to(out).as_posix():p for p in files}
    members.update({"source/"+k:ROOT/k for k in FILES})
    digest = {k:sha(p) for k,p in members.items()}
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for k,p in members.items():
            z.write(p,k)
        z.writestr("checksums.json",encode(digest))
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() or any(hashlib.sha256(z.read(k)).hexdigest()!=v for k,v in digest.items()):
            raise IOError("ZIP verification failed")
    tmp.replace(target)
    print("Analysis package:",target,flush=True)

def main():
    args = options()
    out,cfg = setup(args)
    def path(i):
        return out/"runs"/f"seed_{i:05d}.json"
    ids = range(cfg["start"],cfg["start"]+cfg["runs"])
    if args.verify_run is not None:
        i = args.verify_run
        if i not in ids or not path(i).is_file():
            raise SystemExit("Seed missing from this output.")
        saved = read_run(path(i),cfg,i)
        replay = evaluate(batches(cfg["T"],args.device),cfg,i)
        pd.testing.assert_frame_equal(pd.DataFrame(saved),pd.DataFrame(replay),check_like=True,
                                      check_dtype=False,atol=1e-10,rtol=1e-10)
        print("Replay passed",i)
        return
    (out/"runs").mkdir(exist_ok=True)
    files = [out/"manifest.json"]
    print("Phase 1/3  Circuits, finite-horizon DP and constructive policies on CPU",flush=True)
    tables = exact_tables(cfg)
    print("Phase 2/3  Paired causal rollouts on",args.device,flush=True)
    groups = None
    rows = []
    for j,i in enumerate(ids):
        start = time.perf_counter()
        saved = path(i).is_file()
        if saved:
            part = read_run(path(i),cfg,i)
        else:
            if groups is None:
                groups = batches(cfg["T"],args.device)
            part = evaluate(groups,cfg,i)
            check_rows(part,cfg,i)
            store_run(path(i),part)
        files.append(path(i))
        rows.extend(part)
        print(f"  [{j+1:02}/{len(ids)}] ID {i}  {'restored' if saved else 'saved'}  "
              f"{time.perf_counter()-start:.1f}s",flush=True)
    print("Phase 3/3  Statistics, plots and archive",flush=True)
    tables.update(summarize(rows,tables["population"],cfg))
    for key,df in tables.items():
        f = out/(key+".csv")
        write(f,df.to_csv(index=False,lineterminator="\n"))
        files.append(f)
    print(tables["primary"].to_string(index=False),flush=True)
    from plots import figures
    files.extend(figures(out,tables,cfg))
    package(out,files)

if __name__=="__main__":
    main()
