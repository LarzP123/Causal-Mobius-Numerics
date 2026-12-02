"""Table 6, MC column: direct sprinklings of T(x)=sum_{y<x} w(n_xy) f(y), w=(1,-2,1), f=uv, x=(1,1).
Usage: python3 bd_montecarlo.py rho samples seed"""
import numpy as np, sys, time
rho=float(sys.argv[1]); S=int(sys.argv[2]); seed=int(sys.argv[3])
rng=np.random.default_rng(seed)
w=np.array([1.0,-2.0,1.0])
vals=np.empty(S); t0=time.time()
B=2000 if rho<=60 else 200
done=0
while done<S:
    m=min(B,S-done)
    ns=rng.poisson(rho,m)
    nmax=ns.max()
    P=rng.random((m,nmax,2))
    mask=np.arange(nmax)[None,:]<ns[:,None]
    u=P[...,0]; v=P[...,1]
    # n_y = # points z (valid) with u_z>u_y and v_z>v_y
    dom=(u[:,None,:]>u[:,:,None])&(v[:,None,:]>v[:,:,None])&mask[:,None,:]
    n=dom.sum(2)
    wy=np.where(n<=2,w[np.minimum(n,2)],0.0)
    T=np.sum(np.where(mask,wy*u*v,0.0),axis=1)
    vals[done:done+m]=T; done+=m
mean=vals.mean(); var=vals.var(ddof=1)
# standard error of variance via batch means
k=50; bv=np.array([b.var(ddof=1) for b in np.array_split(vals,k)])
print(f"rho={rho} S={S} seed={seed}: E T={mean:.5f}  Var T={var:.4f} +- {bv.std(ddof=1)/np.sqrt(k):.4f}  time={time.time()-t0:.1f}s")
