"""Exact (closed-formula) values used in the paper, in high-precision arithmetic (mpmath).

Sections (run `python3 exact_values.py <section> ...` or `all`):
  table3     exact E mu and E mu^2 (Corollary 3.3, Theorem 6.4)
  table4     exact variances / covariances / Johnston E K^2 (Theorem 6.1, Corollary 6.2, eqs. (6.31), (6.19))
  golden     golden-ratio law check (Theorem 6.5) and sd(mu) at X=160 (Sec. 8)
  noise      Table 5: (sd/mean)^2, R_lambda(z), limit I(z)=(2/pi)sqrt(z)F(z); K(s) closed form check
  bd         Table 6 diagonal D(rho) from eq. (7.13); k(s) closed form; asymptotic constant -47/2+6*gamma
  fourd      4D lemmas: closed form/Stieltjes form of G, tau G(1/4)=sqrt(phi)/4, contour formula (4dcut) vs series,
             Phi_4 integral representation and bounds, mean growth rate
  tube       random check of the tube inequality |P.P| >= -(Im P).(Im P)  (Lemma 4.6)
"""
import sys, random
import mpmath as mp
import numpy as np
from scipy.special import j0

# ---------- chain coefficients and generating functions ----------
def c(d, k):
    if d == 2: return mp.mpf(1) / mp.factorial(k)**2
    return mp.mpf(12)**k / (mp.factorial(2*k) * mp.factorial(2*k+1))

def gcoef(d, K):
    return [sum(c(d, i)*c(d, n-i) for i in range(n+1)) / c(d, n) for n in range(K)]

def shat(d, lam, K):
    """Taylor coefficients of G(t)=sum (-lam)^n g_n t^n and S-hat = G/(1-lam^2 t G)."""
    lam = mp.mpf(lam); g = gcoef(d, K); G = [(-lam)**n*g[n] for n in range(K)]
    S = []
    for n in range(K):
        S.append(G[n] + sum(lam**2*G[j-1]*S[n-j] for j in range(1, n+1)))
    return G, S

def B(d, a, X):
    return sum(a[n]*c(d, n)*mp.mpf(X)**n for n in range(len(a)))

# ---------- Table 3 ----------
def table3():
    mp.mp.dps = 120; K = 260
    for d, Ns in [(2, [5, 10, 20, 40, 80, 120]), (4, [10, 20, 40, 80, 160, 320])]:
        G, S = shat(d, 1, K)
        for N in Ns:
            Emu = -sum((-1)**n*c(d, n)*mp.mpf(N)**n for n in range(K))
            print(f"table3 d={d} N={N}: E mu = {mp.nstr(Emu, 6)}   E mu^2 = {mp.nstr(B(d, S, N), 7)}")

# ---------- Table 4 ----------
def var_f1(d, lam, N, K=260):
    G, S = shat(d, lam, K)
    GS = [sum(G[i]*S[n-i] for i in range(n+1)) for n in range(K)]
    tGS = [mp.mpf(0)] + GS[:-1]
    return mp.mpf(lam)**2 * B(d, tGS, N)

def var_uv(lam, N, K=230):
    """eq. (varseries): Var[(M f)(1,1)], f=uv, unit light-cone square, N points per unit area."""
    lam = mp.mpf(lam); N = mp.mpf(N)
    if N == 0: return mp.mpf(0)
    G, S = shat(2, lam, K)
    p = [None] + [(-lam*N)**(m-1)/mp.factorial(m)**2 for m in range(1, K)]
    q = [mp.mpf(0)]*(2*K)
    for m in range(1, K):
        for mm in range(1, K-m): q[m+mm] += p[m]*p[mm]
    return N*lam**2*sum(S[n]*N**n/mp.factorial(n)**2 * sum(q[j]*mp.beta(n+1, j+1)**2 for j in range(2, K))
                        for n in range(K))

def cov_f1(a, lam, N, K=90, nq=48, ncheb=60):
    """eq. (covexplicit) with f=1, x=(1,a), x'=(a,1)."""
    lam = mp.mpf(lam); Nm = mp.mpf(N); G, S = shat(2, lam, K)
    GS = [sum(G[i]*S[n-i] for i in range(n+1)) for n in range(K)]
    tmax = a*a
    nodes = [tmax*(1-mp.cos(mp.pi*(k+0.5)/ncheb))/2 for k in range(ncheb)]
    vals = [lam**2*sum(GS[n-1]*(Nm*t)**n/mp.factorial(n)**2 for n in range(1, K)) for t in nodes]
    xs = np.array([float(2*t/tmax-1) for t in nodes]); ys = np.array([float(v) for v in vals])
    cf = np.polynomial.chebyshev.chebfit(xs, ys, ncheb-1)
    Vt = lambda t: np.polynomial.chebyshev.chebval(2*t/tmax-1, cf)
    x, w = np.polynomial.legendre.leggauss(nq); u = a*(x+1)/2; wu = a*w/2
    U, V = np.meshgrid(u, u, indexing='ij'); W = np.outer(wu, wu)
    l = float(lam); n = float(N)
    mx = -l*j0(2*np.sqrt(l*n*(1-U)*(a-V))); mxp = -l*j0(2*np.sqrt(l*n*(a-U)*(1-V)))
    psi = j0(2*np.sqrt(l*n*U*V))
    return n*np.sum(W*mx*mxp*(psi**2+Vt(U*V)))

def EK2(lam, N, K=500):
    G, S = shat(2, lam, K)
    return B(2, S, N)/4

def table4():
    mp.mp.dps = 120
    for d, lam, N in [(2, 0.25, 60), (2, 0.5, 60), (2, 0.5, 150), (4, 0.5, 40), (4, 0.5, 100)]:
        print(f"table4 Var O, f=1, d={d} lam={lam} N={N}: {mp.nstr(var_f1(d, lam, N), 7)}")
    for lam, N in [(0.5, 80), (0.2, 200)]:
        print(f"table4 Var O, f=uv, lam={lam} N={N}: {mp.nstr(var_uv(lam, N), 7)}")
    mp.mp.dps = 60
    for a, lam, N in [(0.7, 0.5, 40), (0.6, 0.3, 80), (0.8, 1.0, 30)]:
        print(f"table4 Cov, f=1, a={a} lam={lam} N={N}: {cov_f1(a, lam, N):.6f}")
    mp.mp.dps = 120
    for lam in ['0.25', '0.1']:
        for N in [50, 100, 200, 400]:
            print(f"table4 Johnston E K^2 lam={lam} N={N}: {mp.nstr(EK2(lam, N), 7)}")

# ---------- golden ratio ----------
def golden():
    mp.mp.dps = 100; K = 400
    G, S = shat(2, 1, K); phi3 = 2+mp.sqrt(5)
    for X in [50, 100, 300, 1000, 3000]:
        r = B(2, S, X)/(mp.besseli(0, 2*mp.sqrt(X/phi3))/mp.sqrt(5))
        print(f"golden: E mu^2 / [I0(2 sqrt(X/phi^3))/sqrt5] at X={X}: {mp.nstr(r, 8)}")
    X = mp.mpf(160); m2 = B(2, S[:200], X); m1 = -mp.besselj(0, 2*mp.sqrt(X))
    print(f"golden: X=160: E mu^2 = {mp.nstr(m2, 8)}, sd(mu) = {mp.nstr(mp.sqrt(m2-m1**2), 6)}")

# ---------- Table 5 ----------
def Ilim(z):
    """I(z) of eq. (6.31); the caller sets the working precision (do not reset mp.dps here,
    otherwise mp.diff below loses its internal precision boost)."""
    z = mp.mpf(z)
    return mp.quad(lambda s: mp.besseli(0, mp.sqrt(s))*mp.log(z/s), [0, z])/2 + 1 - mp.besseli(0, mp.sqrt(z)) + mp.struvel(0, mp.sqrt(z))

def zIprime(z):
    """z I'(z) = (1/2) int_0^z I_0(sqrt s) ds + z d/dz[L_0(sqrt z) - I_0(sqrt z)]
    (differentiating under the integral; the boundary term vanishes since log(z/z)=0)."""
    z = mp.mpf(z)
    h = lambda t: mp.struvel(0, mp.sqrt(t)) - mp.besseli(0, mp.sqrt(t))
    return mp.quad(lambda s: mp.besseli(0, mp.sqrt(s)), [0, z])/2 + z*mp.diff(h, z)

def noise():
    mp.mp.dps = 40
    Kc = lambda s: 1/(2*mp.pi*mp.sqrt(s)) + (mp.besseli(0, mp.sqrt(s)) + mp.struvel(0, mp.sqrt(s)))/4
    for s in [0.3, 1.0, 2.5]:
        Kn = mp.diff(zIprime, s)
        Kd = mp.diff(lambda zz: zz*mp.diff(Ilim, zz), s)   # fully numerical cross-check
        print(f"noise: K(s) from (z I')' = {mp.nstr(Kn, 10)} (nested numerical: {mp.nstr(Kd, 10)}), "
              f"closed form = {mp.nstr(Kc(s), 10)}")
    rows = [(0.25, 6.25), (0.25, 25), (0.25, 100), (0.25, 400), (0.5, 50), (0.5, 200),
            (1, 25), (1, 100), (1, 400), (2, 50), (2, 200)]
    for z, lN in rows:
        with mp.workdps(40):
            lim = Ilim(z); F = mp.pi/(2*mp.sqrt(z))*lim
        mp.mp.dps = 150 if lN >= 200 else 110
        lam = mp.sqrt(mp.mpf(z)/lN); N = mp.mpf(lN)/lam
        var = var_uv(lam, N, K=330 if lN >= 200 else 230)
        psi = (1-mp.besselj(0, 2*mp.sqrt(lN)))/(lam*N)
        r2 = var/psi**2; corr = (1-mp.besselj(0, 2*mp.sqrt(lN)))**2
        print(f"noise z={z} lamN={lN} N={mp.nstr(N,6)}: sd/mean={mp.nstr(mp.sqrt(r2),4)} (sd/mean)^2={mp.nstr(r2,4)} "
              f"R_lambda={mp.nstr(r2*corr,4)} I(z)={mp.nstr(lim,4)} F(z)={mp.nstr(F,5)}")

# ---------- Table 6 diagonal ----------
def bd():
    mp.mp.dps = 30
    W2 = lambda X: mp.exp(-X)*(1+4*X+X**2/2)
    k = lambda s: mp.quad(lambda a: (1-a)**2*(1-s/a)**2/a, [s, 1])
    kc = lambda s: (1+4*s+s**2)*mp.log(1/s)-3*(1-s**2)
    print("bd: k(s) closed form check:", [mp.nstr(k(s)-kc(s), 3) for s in [0.01, 0.3, 0.8]])
    for rho in [50, 200, 800, 3200, 12800]:
        D = rho*mp.quad(lambda s: W2(rho*s)*kc(s), [0, 1/mp.mpf(rho), 10/mp.mpf(rho), 100/mp.mpf(rho), 1])
        print(f"bd: D({rho}) = {mp.nstr(D, 10)},  D - 6 ln rho = {mp.nstr(D-6*mp.log(rho), 6)}")
    print("bd: asymptotic constant -47/2 + 6 gamma =", mp.nstr(-mp.mpf(47)/2+6*mp.euler, 8))

# ---------- 4D lemmas ----------
def Gclosed(t):
    t = mp.mpc(t); z = mp.sqrt(-t)
    return (mp.sqrt(1-4*z)+mp.sqrt(1+4*z)-2)/(8*t) + (1-mp.sqrt(1-4*t))/(4*t)

def fourd():
    mp.mp.dps = 30
    from math import comb
    g = [(comb(4*n+2, 2*n+1)+2*(-1)**n*comb(2*n, n))/(4*(n+1)) for n in range(60)]
    print("fourd: g_n closed form equals sum c_i c_j / c_n:",
          all(abs(g[n]-float(gcoef(4, 12)[n])) < 1e-9 for n in range(12)))
    rho = lambda x: mp.sqrt((4-x)/x)
    Gint = lambda t: mp.quad(lambda x: rho(x)*(x/(1+x**2*t)+1/(1-x*t)), [0, 4])/(4*mp.pi)
    for t in [0.02, -0.03, mp.mpc(0.1, 0.2)]:
        ser = sum((-1)**n*g[n]*mp.mpc(t)**n for n in range(60)) if abs(t) < 0.06 else None
        print(f"fourd: G({t}) closed={mp.nstr(Gclosed(t),12)} integral={mp.nstr(Gint(t),12)} series={mp.nstr(ser,12) if ser is not None else '-'}")
    phi = (1+mp.sqrt(5))/2
    print("fourd: tau G(tau) at 1/4 =", mp.nstr(0.25*Gclosed(mp.mpf(1)/4-mp.mpf('1e-25')), 15), " sqrt(phi)/4 =", mp.nstr(mp.sqrt(phi)/4, 15))
    print("fourd: tau G(tau) at -1/16 =", mp.nstr(-Gclosed(-mp.mpf(1)/16+mp.mpf('1e-25'))/16, 15), " (sqrt2-sqrt5)/8 =", mp.nstr((mp.sqrt(2)-mp.sqrt(5))/8, 15))
    print("fourd: lambda_* = 4/sqrt(phi) =", mp.nstr(4/mp.sqrt(phi), 10))
    # contour formula (4dcut) at lambda=1 versus the series
    Phi4 = lambda w: mp.nsum(lambda n: c(4, int(n))*mp.mpc(w)**n, [0, mp.inf])
    S = lambda t: Gclosed(t)/(1-t*Gclosed(t))
    J = lambda t: S(mp.mpc(t, 1e-25))-S(mp.mpc(t, -1e-25))
    for X in [40, 160]:
        f = lambda t: J(t)*Phi4(X/t)/t
        val = (mp.quad(f, [-mp.inf, -1/16.]) + mp.quad(f, [0.25, 1, 10, mp.inf]))/(2j*mp.pi)
        mp.mp.dps = 120; Gs, Ss = shat(4, 1, 260); ser = B(4, Ss, X); mp.mp.dps = 30
        print(f"fourd: X={X}: cut-integral formula = {mp.nstr(val.real, 10)}, series = {mp.nstr(ser, 10)}")
    # Phi_4 representation and bounds
    E4 = lambda y: sum(mp.mpf(y)**n/mp.factorial(4*n+1) for n in range(150))
    Phir = lambda w: mp.quad(lambda p: (1+mp.exp(1j*p))*E4(192*w*mp.cos(p/2)**4), [0, 2*mp.pi])/(2*mp.pi)
    for w in [3.0, -7.0]:
        print(f"fourd: Phi4({w}) series={mp.nstr(Phi4(w).real,12)} integral rep={mp.nstr(Phir(w).real,12)}")
    for s in [10, 100, 1000, 10000]:
        print(f"fourd: |Phi4(-{s})| = {mp.nstr(abs(Phi4(-s)),6)} <= 2e exp((48 s)^(1/4)) = {mp.nstr(2*mp.e*mp.exp((48*s)**0.25),6)}")
    print("fourd: 48^(1/4) =", mp.nstr(mp.mpf(48)**0.25, 8), "  768^(1/4) =", mp.nstr(mp.mpf(768)**0.25, 8))

def tube():
    random.seed(1); worst = 1e9
    for _ in range(20000):
        while True:
            eta = [random.uniform(-1, 1) for _ in range(4)]; eta[0] = abs(eta[0])+0.01
            m = eta[0]**2-sum(e*e for e in eta[1:])
            if m > 0: break
        p = [random.uniform(-3, 3) for _ in range(4)]
        P = [complex(p[i], eta[i]) for i in range(4)]
        PP = -P[0]**2+sum(zz*zz for zz in P[1:])
        worst = min(worst, abs(PP)/m)
    print("tube: min over 20000 random samples of |P.P| / m(Im P) =", worst, "(must be >= 1)")

if __name__ == "__main__":
    secs = {'table3': table3, 'table4': table4, 'golden': golden, 'noise': noise, 'bd': bd, 'fourd': fourd, 'tube': tube}
    args = sys.argv[1:] or ['all']
    for a in (secs if args == ['all'] else args):
        secs[a]()
