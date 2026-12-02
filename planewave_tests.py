"""Table 2: exact volume ratio r1 from the one-dimensional formula (5.3) and Monte Carlo two-chain
ratio r2 (exactly uniform sampling of the curved interval, common random numbers for +-eps), homogeneous plane
waves ds^2=-2dudv+(a x^2+b y^2)du^2+dx^2+dy^2, interval (0,0,0,0) -> (1,1,0.5,0).
Usage: python3 planewave_tests.py seed npairs"""
"""Exact r1 and Monte Carlo r2 for the homogeneous plane waves ds^2=-2dudv+(a x^2+b y^2)du^2+dx^2+dy^2,
interval from p=(0,0,0,0) to q=(1,1,0.5,0) in coordinates (u,v,x,y)."""
import numpy as np, sys
XQ=0.5
def kfun(a,s):
    if a>0: r=np.sqrt(a); return r/np.tanh(r*s)
    if a<0: r=np.sqrt(-a); return r/np.tan(r*s)
    return 1.0/s
def hfun(a,s):
    if a>0: r=np.sqrt(a); return r/np.sinh(r*s)
    if a<0: r=np.sqrt(-a); return r/np.sin(r*s)
    return 1.0/s
def S(a,x1,x2,du):   # S_a(x1,x2;du)
    return kfun(a,du)*(x1*x1+x2*x2)-2*x1*x2*hfun(a,du)
def slice_coeffs(a,b,u):
    A=0.5*(kfun(a,u)+kfun(a,1-u)); Bc=XQ*hfun(a,1-u)
    # v-length = 1 - 0.5*[x^2 k_a(u) + S_a(x,XQ;1-u) + y^2 (k_b(u)+k_b(1-u))]
    #          = c0 - A x^2 + XQ*h_a(1-u) x - D y^2,  c0 = 1 - 0.5*XQ^2 k_a(1-u)
    D=0.5*(kfun(b,u)+kfun(b,1-u)); c0=1-0.5*XQ*XQ*kfun(a,1-u)
    x0=Bc/(2*A); cp=c0+Bc*Bc/(4*A)
    return A,D,x0,cp
def vol_density(a,b,u):
    A,D,x0,cp=slice_coeffs(a,b,u)
    return np.where(cp>0,np.pi*np.maximum(cp,0)**2/(2*np.sqrt(A*D)),0.0)
def tau2(a,b): return 2*1*1-S(a,0.0,XQ,1.0)-S(b,0.0,0.0,1.0)
_GL=np.polynomial.legendre.leggauss(4000)
def r1(a,b):
    x,w=_GL; u=0.5*(x+1); w=0.5*w
    vol=np.sum(w*vol_density(a,b,u)); vf=np.pi*tau2(a,b)**2/24
    return vol/vf, vol
def sampler(a,b,U):   # U: (n,4) uniforms -> points (u,v,x,y) uniform in the curved interval
    grid=np.linspace(1e-9,1-1e-9,200001); dens=vol_density(a,b,grid)
    cdf=np.concatenate([[0],np.cumsum(0.5*(dens[1:]+dens[:-1])*np.diff(grid))]); cdf/=cdf[-1]
    u=np.interp(U[:,0],cdf,grid)
    A,D,x0,cp=slice_coeffs(a,b,u)
    R2=1-np.sqrt(1-U[:,1]); ph=2*np.pi*U[:,2]
    x=x0+np.sqrt(cp/A)*np.sqrt(R2)*np.cos(ph); y=np.sqrt(cp/D)*np.sqrt(R2)*np.sin(ph)
    vmin=0.5*(S(a,0.0,x,u)+S(b,0.0,y,u)); vmax=1-0.5*(S(a,x,XQ,1-u)+S(b,y,0.0,1-u))
    v=vmin+U[:,3]*(vmax-vmin)
    return u,v,x,y
def comparable(a,b,P1,P2):
    u1,v1,x1,y1=P1; u2,v2,x2,y2=P2
    du=u2-u1; sgn=np.sign(du); dua=np.abs(du)
    dv=(v2-v1)*sgn
    return dv>0.5*(S(a,x1,x2,dua)+S(b,y1,y2,dua))
def r2_pair(a,b,U1,U2):
    rr1,_=r1(a,b); P1=sampler(a,b,U1); P2=sampler(a,b,U2)  # same CDF table reused within sampler
    return 10*rr1**2*comparable(a,b,P1,P2)   # per-pair estimator of r2
if __name__=="__main__":
    print("flat r1 (should be 1):",r1(0,0)[0])
    fam={'vacuum':(1,-1),'conformally flat':(1,1),'Ricci-x':(1,0)}
    for name,(sa,sb) in fam.items():
        d=[(r1(sa*e,sb*e)[0]-r1(-sa*e,-sb*e)[0])/(2*e) for e in (0.1,0.2,0.4)]
        # Richardson limit e->0 from e=0.1,0.2 (error O(e^2))
        lim=(4*d[0]-d[1])/3
        print(f"r1 {name}: d r1/d eps (sym. diff) at eps=0.1,0.2,0.4: {d[0]:+.6f} {d[1]:+.6f} {d[2]:+.6f}; extrapolated eps->0: {lim:+.6f}")
    seed=int(sys.argv[1]) if len(sys.argv)>1 else 1
    npairs=int(sys.argv[2]) if len(sys.argv)>2 else 4_000_000
    eps=0.3; rng=np.random.default_rng(seed)
    for name,(sa,sb) in fam.items():
        diffs=[]
        for bch in range(40):
            U1=rng.random((npairs//40,4)); U2=rng.random((npairs//40,4))
            ep=r2_pair(sa*eps,sb*eps,U1,U2); em=r2_pair(-sa*eps,-sb*eps,U1,U2)
            diffs.append(np.mean(ep-em)/(2*eps))
        diffs=np.array(diffs)
        print(f"r2 {name} seed={seed}: d r2/d eps at eps={eps}: {diffs.mean():+.4f} +- {diffs.std(ddof=1)/np.sqrt(len(diffs)):.4f}")
