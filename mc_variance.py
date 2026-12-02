"""Table 4, Monte Carlo columns.
Modes:  f1  d lam N S seed 0 batch      -> Var O(x), f=1, x = top vertex
        uv  2 lam N S seed 0 batch      -> Var O(x), f=uv on the unit light-cone square
        cov 2 lam N S seed a batch      -> Cov[O(x),O(x')], f=1, x=(1,a), x'=(a,1)
        K2  2 lam N S seed 0 batch      -> E K^2 for Johnston's propagator, K=-M_lambda/(2 lam) between tips
Outputs use O(z) = f(z) - lam*sum_{z'<z} O(z'). Standard errors of (co)variances from 50 batches."""
import numpy as np, sys, time
from common_sprinkle import *
mode=sys.argv[1]; d=int(sys.argv[2]); lam=float(sys.argv[3]); N=float(sys.argv[4]); S=int(sys.argv[5]); seed=int(sys.argv[6])
a=float(sys.argv[7]) if len(sys.argv)>7 else None
B=int(sys.argv[8]) if len(sys.argv)>8 else 500
rng=np.random.default_rng(seed); out=[]; out2=[]; t0=time.time()
while len(out)<S:
    m=min(B,S-len(out))
    if d==2:
        P,mask=sprinkle_2d_square(rng,N,m); R=order_2d(P,mask); key=P[...,0]+P[...,1]
    else:
        P,mask=sprinkle_4d(rng,N,m); R=order_4d(P,mask); key=P[...,0]
    if mode in ('f1','uv'):
        M=top_kernel(R,mask,key,lam)
        f=np.ones_like(key) if mode=='f1' else P[...,0]*P[...,1]
        O=1+np.sum(np.where(mask,M*f,0),axis=1)
        out.extend(O.tolist())
    elif mode=='cov':
        u=P[...,0];v=P[...,1]
        bx=mask&(v<a)          # below x=(1,a)
        bxp=mask&(u<a)         # below x'=(a,1)
        Mx=top_kernel(R,mask,key,lam,below=bx); Mxp=top_kernel(R,mask,key,lam,below=bxp)
        O1=1+Mx.sum(1); O2=1+Mxp.sum(1)
        out.extend(O1.tolist()); out2.extend(O2.tolist())
    elif mode=='K2':   # Johnston: K(x,y)=-M(x,y)/(2 lam) between tips of unit square
        M=top_kernel(R,mask,key,lam)
        Mxy=-lam*(1+M.sum(1))
        out.extend((Mxy**2/(4*lam**2)).tolist())
o=np.array(out)
k=50
if mode=='cov':
    o2=np.array(out2); c=np.cov(o,o2)[0,1]
    bs=[np.cov(x1,x2)[0,1] for x1,x2 in zip(np.array_split(o,k),np.array_split(o2,k))]
    print(f"cov d={d} lam={lam} N={N} a={a} S={S}: Cov={c:.5f} +- {np.std(bs,ddof=1)/np.sqrt(k):.5f} t={time.time()-t0:.0f}s")
elif mode=='K2':
    print(f"K2 lam={lam} N={N} S={S}: E K^2={o.mean():.5f} +- {o.std(ddof=1)/np.sqrt(S):.5f} t={time.time()-t0:.0f}s")
else:
    bs=[x.var(ddof=1) for x in np.array_split(o,k)]
    print(f"{mode} d={d} lam={lam} N={N} S={S}: Var={o.var(ddof=1):.6g} +- {np.std(bs,ddof=1)/np.sqrt(k):.2g}  mean={o.mean():.6g} t={time.time()-t0:.0f}s")
