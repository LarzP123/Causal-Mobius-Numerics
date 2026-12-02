"""Table 7: reduced Betti numbers over F_2 of order complexes of sprinkled open intervals (GUDHI), with the
per-sample check sum_k (-1)^k b_k = mu = -1 + sum_k (-1)^k #(k-simplices).
Usage: python3 betti_order_complex.py d N seed samples"""
import numpy as np, gudhi, sys, time, mpmath as mp
rng=np.random.default_rng(int(sys.argv[3]) if len(sys.argv)>3 else 12345)
def sprinkle(d,N):
    n=rng.poisson(N)
    if d==2:
        P=rng.random((n,2)); return (P[:,None,0]<P[None,:,0])&(P[:,None,1]<P[None,:,1])
    # 4D Alexandrov interval from (0,0) to (T,0); uniform by rejection in bounding box
    pts=[]
    while len(pts)<n:
        m=4*(n-len(pts))+16
        t=rng.random(m); x=rng.uniform(-0.5,0.5,(m,3))
        r=np.linalg.norm(x,axis=1); ok=(r<t)&(r<1-t)
        pts.extend(np.c_[t[ok],x[ok]].tolist())
    P=np.array(pts[:n]).reshape(n,4)
    dt=P[None,:,0]-P[:,None,0]; dx=np.linalg.norm(P[None,:,1:]-P[:,None,1:],axis=2)
    return dt>dx   # R[i,j]: i precedes j
def reduced_betti(R):
    n=R.shape[0]
    if n==0: return {-1:1}, -1
    st=gudhi.SimplexTree()
    succ=[np.nonzero(R[i])[0] for i in range(n)]
    nsimp=[0]*(n+1)
    def dfs(chain,last):
        st.insert(chain); nsimp[len(chain)-1]+=1
        for j in succ[last]:
            dfs(chain+[int(j)],j)
    for i in range(n): dfs([i],i)
    st.compute_persistence(homology_coeff_field=2,persistence_dim_max=True)
    b=st.betti_numbers()
    rb={k:b[k] for k in range(len(b))}; rb[0]=b[0]-1
    chi_red=-1+sum((-1)**k*nsimp[k] for k in range(n+1))
    assert sum((-1)**k*v for k,v in rb.items())==chi_red, "Euler check failed"
    return rb, chi_red
d=int(sys.argv[1]); N=float(sys.argv[2]); S=int(sys.argv[4]) if len(sys.argv)>4 else 200
t0=time.time(); rows=[]
for s in range(S):
    rb,mu=reduced_betti(sprinkle(d,N)); rows.append((rb,mu))
K=max(max(rb) for rb,_ in rows)+1
B=np.zeros((S,K+1))
for i,(rb,mu) in enumerate(rows):
    for k,v in rb.items(): B[i,k+1]+=v   # column 0 = degree -1
mus=np.array([mu for _,mu in rows])
conc=np.mean([(np.count_nonzero(B[i])<=1) for i in range(S)])
tot=B.sum(1)
print(f"d={d} N={N} S={S} time={time.time()-t0:.1f}s")
print(" mean reduced betti (deg -1,0,1,...):", np.round(B.mean(0),3).tolist())
print(" se:", np.round(B.std(0,ddof=1)/np.sqrt(S),3).tolist())
print(f" frac homology in <=1 degree: {conc:.3f};  E sum b = {tot.mean():.2f} +- {tot.std(ddof=1)/np.sqrt(S):.2f};  E|mu| = {np.abs(mus).mean():.2f} +- {np.abs(mus).std(ddof=1)/np.sqrt(S):.2f}")
alt=sum((-1)**(k-1)*B[:,k] for k in range(K+1))
print(f" sum (-1)^k E b_k = {alt.mean():.3f} +- {alt.std(ddof=1)/np.sqrt(S):.3f}   (E mu sample = {mus.mean():.3f})")
mp.mp.dps=50
if d==2: ex=-mp.besselj(0,2*mp.sqrt(N))
else: ex=-sum((-1)**n*mp.mpf(12)**n/(mp.factorial(2*n)*mp.factorial(2*n+1))*mp.mpf(N)**n for n in range(120))
print(" exact E mu =", mp.nstr(ex,5))
