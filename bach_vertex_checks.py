"""Table 1: checks of Theorem 4.7 with the general-polarization vertices of Lemma 4.5 in 40-digit arithmetic.
Usage: python3 bach_vertex_checks.py"""
"""Table 1: checks of the Bach-tensor form factor using the general-polarization vertices of Lemma 4.5."""
import mpmath as mp, random
mp.mp.dps=40
eta=mp.diag([-1,1,1,1])
def vec(*a): return mp.matrix([mp.mpf(x) for x in a])
def low(p): return eta*p
def dot(p,q): return (p.T*eta*q)[0]
def epsf(E,p,q): return (p.T*E*q)[0]                # E: lower-index eps_{mu nu}, p,q upper vectors
def trace(E): return sum(eta[i,i]*E[i,i] for i in range(4))   # eta^{mu nu} eps_{mu nu}
def D_vertex(E,q,k):
    qp=q+k; tr=trace(E)
    def Vth_int(u):
        P=q+u*k; P2=dot(P,P)
        return -2*tr/P2**2+8*epsf(E,P,P)/P2**3
    Vth=2*mp.pi*mp.quad(Vth_int,[0,1])
    k2=dot(k,k); kl=low(k)
    kE=mp.matrix([sum(k[r]*E[r,n] for r in range(4)) for n in range(4)])   # (k eps)_nu
    dR=mp.matrix(4,4)
    for m in range(4):
        for n in range(4):
            dR[m,n]=0.5*(-kl[m]*kE[n]-kl[n]*kE[m]+k2*E[m,n]+kl[m]*kl[n]*tr)
    dRs=-epsf(E,k,k)+k2*tr
    Qlow=dR-eta*(dRs/3)            # Q_{mu nu} lower
    Qqq=(qp.T*Qlow*q)[0]
    beta=epsf(E,q,q)+epsf(E,k,q)-0.5*dot(k,q)*tr
    q2=dot(q,q); qp2=dot(qp,qp)
    dL=0.5*tr*q2**2-beta*(q2+qp2)-2*Qqq
    VG=-(1/qp2**2)*dL*(1/q2**2)
    return Vth-8*mp.pi*VG
def Phi(a,b,c):
    return 16*mp.pi*mp.quad(lambda u:1/(a+2*b*u+c*u*u)**3,[0,1])-8*mp.pi*(2*a+2*b+2*c)/(a**2*(a+2*b+c)**2)
def TT(E,k):
    k2=dot(k,k); kl=low(k)
    Pi=eta-(kl*kl.T)/k2                     # Pi_{mu nu} lower
    Pu=eta*Pi*eta                           # raised both
    PE=Pi*eta*E*eta*Pi                      # Pi_mu^a eps_ab Pi^b_nu
    trPE=sum((eta*Pi*eta*E)[i,i] for i in range(4))
    return PE-Pi*(trPE/3)
random.seed(7)
q=vec(0.2,1.1,0.4,-0.3); k=vec(0.1,0.3,0.9,0.2)
xi=vec(0.3,-0.7,0.2,0.5); kl=low(k); xil=low(xi)
Eg=kl*xil.T+xil*kl.T
print("pure gauge |D| =",mp.nstr(abs(D_vertex(Eg,q,k)),3))
print("pure conformal |D| =",mp.nstr(abs(D_vertex(eta*mp.mpf('0.6'),q,k)),3))
for t in range(3):
    R=mp.matrix(4,4)
    for i in range(4):
        for j in range(i,4):
            R[i,j]=R[j,i]=mp.mpf(random.uniform(-1,1))
    d1=D_vertex(R,q,k); d2=D_vertex(TT(R,k),q,k)
    print(f"random eps draw {t}: D={mp.nstr(d1,15)}  D(TT)={mp.nstr(d2,15)}  rel.diff={mp.nstr(abs(d1-d2)/abs(d1),3)}")
kn=vec(1,1,0,0); Ett=mp.matrix(4,4); Ett[2,3]=Ett[3,2]=1   # null k, TT polarization
print("on-shell TT |D| =",mp.nstr(abs(D_vertex(Ett,q,kn)),3))
q2=vec(0.1,0.9,0.5,-0.4); Ex=mp.matrix(4,4); Ex[3,3]=1; Ex[0,0]=0
for s in ['0.4','0.2','0.1','0.05','0.025']:
    kk=vec(0.6,0.6,s,0)
    Et=TT(mp.matrix([[0,0,0,0],[0,0,0,0],[0,0,0,1],[0,0,1,0]])+mp.matrix([[0,0,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,1]]),kk)
    a=dot(q2,q2); b=dot(q2,kk); c=dot(kk,kk)
    Dv=D_vertex(Et,q2,kk); ph=Phi(a,b,c)
    print(f"TT family s={s} k^2={mp.nstr(c,4)}: D/eps(q,q)={mp.nstr(Dv/epsf(Et,q2,q2),12)}  Phi={mp.nstr(ph,12)}  Phi/(k^2)^2={mp.nstr(ph/c**2,6)}")
