"""Symbolic (SymPy) and high-precision checks of algebraic steps in the proofs.
  - Theorem 4.7: Phi(a,b,c) has a double zero at c=0 (coefficients of c^0, c^1 vanish).
  - Corollary 4.8: Park-Woodard integrand W = -(1/3) delta B_00.
  - Lemma 6.6 / eq. (6.13): closed form of g_n and S-hat coefficients in 2D and 4D.
  - Theorem 7.4: I_n = -45/32, I_c = +45/32, and the polynomial R(A,B).
  - Theorem 4.12: plane-wave world function satisfies the eikonal equation; Box sigma; Van Vleck determinant;
    cone coefficient F = chi^4/18 + O(chi^8); evenness in chi; consistency with W(k)/36 of Corollary 4.13.
Usage: python3 symbolic_checks.py"""
import sympy as sp, mpmath as mp

def phi_double_zero():
    a, b, c, u = sp.symbols('a b c u')
    ser = sp.series(1/(a+2*b*u+c*u**2)**3, c, 0, 3).removeO()
    I = sp.integrate(sp.expand(ser), (u, 0, 1))
    Phi = sp.expand(sp.simplify(16*sp.pi*I - sp.series(8*sp.pi*(2*a+2*b+2*c)/(a**2*(a+2*b+c)**2), c, 0, 3).removeO()))
    print("Phi: coefficient of c^0 =", sp.simplify(Phi.coeff(c, 0)), "; of c^1 =", sp.simplify(Phi.coeff(c, 1)))

def pw_bach():
    lapR, boxR00, d0sqR = sp.symbols('lapR boxR00 d0sqR')
    boxR = -d0sqR + lapR
    W = sp.Rational(1, 18)*lapR - sp.Rational(1, 12)*(boxR + 2*boxR00)       # R_ijij = R + 2 R_00
    B00 = sp.Rational(1, 2)*boxR00 - sp.Rational(1, 6)*d0sqR - sp.Rational(1, 12)*(-1)*boxR
    print("Park-Woodard: W + B00/3 =", sp.simplify(W + B00/3))

def gcoefs():
    c4 = lambda k: sp.Integer(12)**k/(sp.factorial(2*k)*sp.factorial(2*k+1))
    c2 = lambda k: sp.Integer(1)/sp.factorial(k)**2
    t = sp.symbols('t')
    for cf, name in [(c2, '2D'), (c4, '4D')]:
        g = [sum(cf(i)*cf(k-i) for i in range(k+1))/cf(k) for k in range(8)]
        G = sum((-1)**k*g[k]*t**k for k in range(8))
        S = sp.series(G/(1-t*G), t, 0, 7).removeO()
        print(name, "g_n:", g, " S-hat:", [S.coeff(t, k) for k in range(7)])
    g4 = [sum(c4(i)*c4(k-i) for i in range(k+1))/c4(k) for k in range(15)]
    ok = all(g4[k] == (sp.binomial(4*k+2, 2*k+1)+2*(-1)**k*sp.binomial(2*k, k))/(4*(k+1)) for k in range(15))
    cat = lambda m: sp.binomial(2*m, m)/(m+1)
    ok2 = all(g4[k] == (cat(2*k+1)+(-1)**k*cat(k))/2 for k in range(15))
    print("4D g_n Vandermonde closed form:", ok, "; Catalan form:", ok2)

def bd_integrals():
    X, Y, O, A, Bv, t, r = sp.symbols('X Y O A B t r', positive=True)
    U0 = lambda s: 1-2*s+s**2/2; U1 = lambda s: s-2
    Hn = sp.exp(-X)*(X-3*Y-2)-sp.exp(-X-Y)*U0(X)*U0(Y)
    inner = sp.simplify(sp.integrate(t*Hn.subs({X: t, Y: r*t}), (t, 0, sp.oo)))
    print("BD: int t H_n(t,rt) dt =", sp.factor(inner))
    print("BD: I_n =", sp.nsimplify(sp.simplify(sp.integrate(sp.expand(inner*sp.log(1/r)), (r, 0, 1)))))
    Hc = sp.exp(-(X+Y-O))*(U0(X-O)*U0(Y-O)+O*U1(X-O)*U1(Y-O)+O**2/2)-sp.exp(-X-Y)*U0(X)*U0(Y)
    f = sp.expand(sp.expand(Hc.subs({X: A+O, Y: Bv+O}))*sp.exp(A+Bv))
    p1 = sp.expand(sp.simplify(f.coeff(sp.exp(-O)))); p2 = sp.expand(sp.simplify(f.coeff(sp.exp(-2*O))))
    c0 = sp.simplify(p1.subs(O, 0))
    Rint = sp.expand(sp.simplify(c0*sp.log(2) + sp.integrate(sp.expand((p1-c0)/O)*sp.exp(-O), (O, 0, sp.oo))
                                 + sp.integrate(sp.expand((p2+c0)/O)*sp.exp(-2*O), (O, 0, sp.oo))))
    print("BD: R(A,B) =", Rint)
    print("BD: I_c =", sp.nsimplify(sp.simplify(sp.integrate(sp.integrate(sp.exp(-A-Bv)*Rint, (A, 0, sp.oo)), (Bv, 0, sp.oo)))))

def plane_wave():
    w = sp.symbols('omega', positive=True)
    U, V, X, Y, x1, y1 = sp.symbols('U V X Y x1 y1', real=True)
    Sa = w*((x1**2+X**2)*sp.cosh(w*U)-2*x1*X)/sp.sinh(w*U)
    Sb = w*((y1**2+Y**2)*sp.cos(w*U)-2*y1*Y)/sp.sin(w*U)
    sigma = -U*V + U/2*(Sa+Sb)
    H = w**2*X**2 - w**2*Y**2
    sU, sV, sX, sY = [sp.diff(sigma, s) for s in (U, V, X, Y)]
    eik = -2*sU*sV - H*sV**2 + sX**2 + sY**2 - 2*sigma
    print("plane wave: eikonal residual =", sp.simplify(sp.expand(eik.rewrite(sp.exp))))
    box = sp.simplify(-2*sp.diff(sigma, U, V) - H*sp.diff(sigma, V, 2) + sp.diff(sigma, X, 2) + sp.diff(sigma, Y, 2))
    print("plane wave: Box sigma =", box)
    # Van Vleck determinant, numerically, from the mixed Hessian
    u0, v0 = sp.symbols('u0 v0', real=True)
    sig2 = sigma.subs(U, U-u0).subs(V, V-v0)
    M = sp.Matrix(4, 4, lambda i, j: -sp.diff(sig2, (U, V, X, Y)[i], (u0, v0, x1, y1)[j]))
    f = sp.lambdify((w, U, V, X, Y, u0, v0, x1, y1), M, 'mpmath')
    mp.mp.dps = 30
    for wv, Uv in [(0.7, 1.0), (1.3, 0.9)]:
        Delta = -mp.det(mp.matrix(f(wv, Uv, 0.3, 0.2, -0.5, 0, 0, 0.1, 0.4)))
        xv = wv*Uv
        print(f"plane wave: chi={xv}: Delta={mp.nstr(Delta,15)} vs chi^2/(sinh chi sin chi)={mp.nstr(xv**2/(mp.sinh(xv)*mp.sin(xv)),15)}")
    chi = sp.symbols('chi', real=True)
    F = 2*sp.sqrt(chi**2/(sp.sinh(chi)*sp.sin(chi))) - chi*sp.coth(chi) - chi*sp.cot(chi)
    print("plane wave: F(chi) series =", sp.series(F, chi, 0, 10))
    print("plane wave: F(-0.5)-F(0.5) =", sp.N(F.subs(chi, -0.5)-F.subs(chi, 0.5)), "(even in chi)")
    # Corollary 4.13: W(k) = (1/4)(k^u)^4 sum_ij (d_i d_j H)^2 = 2 omega^4 (k^u)^4 for H=omega^2(x^2-y^2)
    ku = sp.symbols('k_u'); Wk = sp.Rational(1, 4)*ku**4*((2*w**2)**2+(-2*w**2)**2)
    print("pp-wave: W(k)/36 with chi = omega*lambda*k^u :", sp.simplify((Wk/36).subs(ku, chi/w)), " (should be chi^4/18)")

if __name__ == "__main__":
    phi_double_zero(); pw_bach(); gcoefs(); bd_integrals(); plane_wave()
