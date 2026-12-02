"""Table 3, Monte Carlo columns: mean and second moment of the Moebius function mu(x,y) of a sprinkled
interval with fixed tips, computed in exact integer arithmetic.
Usage: python3 mc_mobius.py d N samples seed [batch]      (exact columns: exact_values.py table3)"""
import numpy as np, sys, time, mpmath as mp
from common_sprinkle import *
d=int(sys.argv[1]); N=float(sys.argv[2]); S=int(sys.argv[3]); seed=int(sys.argv[4])
rng=np.random.default_rng(seed); B=int(sys.argv[5]) if len(sys.argv)>5 else 500
mus=[]; t0=time.time()
while len(mus)<S:
    m=min(B,S-len(mus))
    if d==2:
        P,mask=sprinkle_2d_square(rng,N,m); R=order_2d(P,mask); key=P[...,0]+P[...,1]
    else:
        P,mask=sprinkle_4d(rng,N,m); R=order_4d(P,mask); key=P[...,0]
    M=top_kernel(R,mask,key,1,exact_int=True)
    mu=-(1+M.sum(1))           # mu(x,y), y below all points
    assert np.abs(M).max()<2**60
    mus.extend(mu.tolist())
mu=np.array(mus,dtype=float)
e1=mu.mean(); s1=mu.std(ddof=1)/np.sqrt(S); e2=(mu**2).mean(); s2=(mu**2).std(ddof=1)/np.sqrt(S)
print(f"d={d} N={N} S={S} seed={seed}: Emu={e1:.4f}+-{s1:.4f}  Emu2={e2:.4f}+-{s2:.4f}  t={time.time()-t0:.0f}s")
