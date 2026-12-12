import json
from pathlib import Path
import numpy as np

ROOT = Path(".")
VEC = ROOT/"results"/"vectors"
provs = ["openai/text-embedding-3-small","openai/text-embedding-3-large",
         "qwen/qwen3-embedding-8b","baai/bge-m3"]
doms = ["months_Z12","clock_Z12","zodiac_Z12","weekdays_Z7","compass_Z8","moon_Z8",
        "solfege_Z7","hue_Z8","polygons_chain7","sizes_chain6","intensity_chain5",
        "planets_ord7","alphabet_AtoL"]

def load(m,d):
    p = VEC/f"__{m.replace('/','__')}__{d}.npy"
    return np.load(p) if p.exists() else None

print(f"{'domain':<18}" + "".join(f"{m.split('/')[0][:6]:>9}" for m in provs))
out={}
for d in doms:
    row=[]
    for m in provs:
        V=load(m,d)
        if V is None:
            row.append(None); continue
        Vn=V/(np.linalg.norm(V,axis=1,keepdims=True)+1e-12)
        S=Vn@Vn.T; N=len(S)
        wrap=float(S[0,N-1])
        adj=[S[i,i+1] for i in range(N-1)]
        row.append(wrap-float(np.mean(adj)))
    out[d]=row
    signs="".join(f"{('+' if v>0 else '-'):>9}" if v is not None else f"{'?':>9}" for v in row)
    print(f"{d:<18}{signs}   " + " ".join(f"{v:+.3f}" for v in row))
json.dump(out, open("results/closure_gain.json","w"), indent=2)
