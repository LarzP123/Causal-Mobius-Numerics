"""Shared routines: Poisson sprinklings of the 2D unit light-cone square and the 4D Alexandrov interval,
causal matrices, and the downward recursion M(x,i) = -lam*(1 + sum_{i<j<x} M(x,j)) for the chain kernel
M_lambda = (I + lam*C)^{-1} from the top point x (Paper: Sec. 2, App. C)."""
import numpy as np
def sprinkle_2d_square(rng,N,m):
    ns=rng.poisson(N,m); nmax=max(ns.max(),1)
    P=rng.random((m,nmax,2))
    mask=np.arange(nmax)[None,:]<ns[:,None]
    return P,mask
def sprinkle_4d(rng,N,m):
    ns=rng.poisson(N,m); nmax=max(ns.max(),1)
    P=np.zeros((m,nmax,4))
    for s in range(m):
        k=ns[s]; pts=np.empty((0,4))
        while len(pts)<k:
            c=4*(k-len(pts))+16
            t=rng.random(c); x=rng.uniform(-0.5,0.5,(c,3)); r=np.linalg.norm(x,axis=1)
            ok=(r<t)&(r<1-t); pts=np.vstack([pts,np.c_[t[ok],x[ok]]])
        P[s,:k]=pts[:k]
    mask=np.arange(nmax)[None,:]<ns[:,None]
    return P,mask
def order_2d(P,mask):
    u=P[...,0];v=P[...,1]
    R=(u[:,:,None]<u[:,None,:])&(v[:,:,None]<v[:,None,:])   # R[i,j]: i precedes j
    return R&mask[:,:,None]&mask[:,None,:]
def order_4d(P,mask):
    dt=P[:,None,:,0]-P[:,:,None,0]
    dx=np.linalg.norm(P[:,None,:,1:]-P[:,:,None,1:],axis=3)
    return (dt>dx)&mask[:,:,None]&mask[:,None,:]
def top_kernel(R,mask,key,lam,below=None,exact_int=False):
    """M(x,i) for all sprinkled i with x a fixed top point that is preceded by points in 'below' (bool, default all valid).
       Recursion M(x,i) = -lam*(1 + sum_{i<j<x} M(x,j)). Processing in decreasing 'key' (a linear extension)."""
    m,n=mask.shape
    if below is None: below=mask
    order=np.argsort(np.where(mask,key,-np.inf),axis=1)[:,::-1]   # descending
    dtype=np.int64 if exact_int else float
    M=np.zeros((m,n),dtype=dtype)
    Rb=R&below[:,None,:]
    ar=np.arange(m)
    for k in range(n):
        i=order[:,k]
        s=np.einsum('sj,sj->s',Rb[ar,i,:].astype(dtype),M)
        val=-lam*(1+s) if not exact_int else -(1+s)
        M[ar,i]=np.where(below[ar,i],val,0)
    return M
