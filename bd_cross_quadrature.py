"""Table 6, cross term X(rho) of the Benincasa-Dowker variance for f=uv, eq. (7.16):
X(rho) = 2 int_{Y<=X} dX dY int dDelta H(X,Y,Delta) Q(X,Y,Delta), H from Lemma 7.2, Q from eq. (7.15).
Composite Gauss-Legendre in (ln X, ln Y, Delta). Prints the value and a refined-grid value.
Usage: python3 bd_cross_quadrature.py 50 200 800 3200 12800"""
import numpy as np, sys
U0=lambda s:1-2*s+0.5*s*s
U1=lambda s:s-2
def Hn(X,Y):  # X>=Y
    return np.exp(-X)*(X-3*Y-2)-np.exp(-X-Y)*U0(X)*U0(Y)
def Hc(X,Y,O):
    return np.exp(-(X+Y-O))*(U0(X-O)*U0(Y-O)+O*U1(X-O)*U1(Y-O)+0.5*O*O)-np.exp(-X-Y)*U0(X)*U0(Y)
def Q(X,Y,D,rho):
    s=np.sqrt(X/rho); sp=np.sqrt(Y/rho)
    LX=0.5*np.log(rho/X); LY=0.5*np.log(rho/Y)
    L=np.maximum(-LY,-LX-D); Uu=np.minimum(LY,LX-D)
    ln=np.maximum(Uu-L,0.0); Uu=np.where(ln>0,Uu,L)
    al=1+s*s; be=1+sp*sp
    val=(al*be*ln-2*al*sp*(np.sinh(Uu)-np.sinh(L))-2*be*s*(np.sinh(Uu+D)-np.sinh(L+D))
         +2*s*sp*(0.5*(np.sinh(2*Uu+D)-np.sinh(2*L+D))+ln*np.cosh(D)))
    return np.where(ln>0,val,0.0)
def gl(a,b,n):
    x,w=np.polynomial.legendre.leggauss(n); return 0.5*(b-a)*x+0.5*(b+a), 0.5*(b-a)*w
def composite(a,b,width,n):
    edges=np.arange(a,b,width).tolist()+[b]
    xs=[];ws=[]
    for lo,hi in zip(edges[:-1],edges[1:]):
        if hi-lo<1e-14: continue
        x,w=gl(lo,hi,n); xs.append(x); ws.append(w)
    return np.concatenate(xs),np.concatenate(ws)
def cross(rho,pmin=-34.0,width=1.0,n=12,nD=16):
    pmax=min(np.log(rho),np.log(110.0))
    qs,wq=composite(pmin,pmax,width,n)
    tot=0.0
    wpan=[(0,0.5),(0.5,1.5),(1.5,3.5),(3.5,7),(7,12),(12,20)]
    for q,wqq in zip(qs,wq):
        if pmax-q<1e-12: continue
        ps,wp=composite(q,pmax,width,n)        # p>=q  (X>=Y)
        X=np.exp(ps); Y=np.exp(q)
        d=0.5*(ps-q); Dmax=np.log(rho)-0.5*(ps+q)
        # nested: Delta in [-d,d]
        t,wt=np.polynomial.legendre.leggauss(nD)
        Dn=d[:,None]*t[None,:]; wn=d[:,None]*wt[None,:]
        nested=Hn(X,Y)*np.sum(wn*Q(X[:,None],Y,Dn,rho),axis=1)
        # non-nested: |Delta| = d + w, both signs
        nn=np.zeros_like(X)
        for lo,hi in wpan:
            x,w=gl(lo,hi,nD)
            W=x[None,:]; Wt=w[None,:]
            Dabs=d[:,None]+W
            valid=Dabs<=Dmax[:,None]
            O=np.sqrt(X*Y)[:,None]*np.exp(-Dabs)
            h=Hc(X[:,None],Y,O)
            qq=Q(X[:,None],Y,Dabs,rho)+Q(X[:,None],Y,-Dabs,rho)
            nn+=np.sum(np.where(valid,Wt*h*qq,0.0),axis=1)
        integrand=(nested+nn)*X*Y
        tot+=wqq*np.sum(wp*integrand)
    return 2*tot   # symmetry X<->Y (f symmetric under (u,v) swap with eta->-eta)
if __name__=="__main__":
    for rho in [float(a) for a in sys.argv[1:]]:
        r1=cross(rho); r2=cross(rho,width=0.5,n=16,nD=24)
        print(f"rho={rho}: cross={r1:.6f}  refined={r2:.6f}")
