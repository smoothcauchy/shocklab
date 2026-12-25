"""Referee check of formula (3.1): X and K for exact cell averages of smooth rho, u with p = S rho^g, expanded in h (SymPy)."""
import sympy as sp
h, x, g, S = sp.symbols('h x g S', positive=True); M = 5   # Taylor degree; terms through h^5 in X-K are then exact
r = sp.symbols('r0:%d' % (M+1)); u = sp.symbols('u0:%d' % (M+1))
P = lambda c: sum(c[k]*x**k/sp.factorial(k) for k in range(M+1)); rho, vel = P(r), P(u)
def trunc(e, n): e = sp.expand(e); return sum(e.coeff(h, k)*h**k for k in range(n+1))
def avg(q, i, n=6):                                  # exact average over cell i, truncated at h^n
    y = sp.Symbol('y'); q = sp.expand(sp.expand(q).subs(x, h*(i+y))); return trunc(sp.integrate(q, (y, -sp.Rational(1, 2), sp.Rational(1, 2))), n)
def inv(e, n=6):                                     # 1/e as a series, e = r0 + O(h)
    d = sp.expand(e/r[0]-1); s, t = 1, 1
    for _ in range(n): t = trunc(-t*d, n); s += t
    return sp.expand(s/r[0])
def power(e, a, n=6):                                # (e/r0)^a
    d = sp.expand(e/r[0]-1); s, t = 1, 1
    for k in range(1, n+1): t = trunc(t*d, n); s += sp.binomial(a, k).expand(func=True)*t
    return trunc(s, n)
R = {i: avg(rho, i) for i in (-1, 0, 1)}; mm = {i: avg(rho*vel, i) for i in (-1, 0, 1)}; v = {i: trunc(mm[i]*inv(R[i]), 6) for i in (-1, 0, 1)}
du, d2 = (v[1]-v[-1])/2, v[1]-2*v[0]+v[-1]
Xk = trunc(avg(rho*vel**2, 0)/2-mm[0]*v[0]/2, 5); Kk = trunc(R[0]*(du**2/24+d2**2/1440), 5); D = sp.expand(Xk-Kk)
print('kinetic   h^2 of X:', sp.factor(Xk.coeff(h, 2)), '| X-K at h^2:', sp.simplify(D.coeff(h, 2)), ' h^3:', sp.simplify(D.coeff(h, 3)))
k4 = sp.factor(D.coeff(h, 4)); print('kinetic   X-K at h^4 =', k4, '| at u_x=0:', sp.simplify(k4.subs(u[1], 0)), '| h^5:', sp.simplify(D.coeff(h, 5)))
# acoustic part in units of S r0^g/(g-1) for energy; p = S rho^g, pa = S Rbar^g
pt = {i: power(R[i], g) for i in (-1, 0, 1)}; point = 1; d = sp.expand(rho/r[0]-1); t = 1
for k in range(1, 7): t = sp.expand(t*d); t = sum(t.coeff(x, j)*x**j for j in range(7)); point += sp.binomial(g, k).expand(func=True)*t
Xa = trunc((avg(point, 0)-pt[0])/(g-1), 5); dp, dd = (pt[1]-pt[-1])/2, pt[1]-2*pt[0]+pt[-1]
ip = sum((-1)**k*trunc((pt[0]-1)**k, 5) for k in range(4)); Ka = trunc(trunc((dp**2/24+dd**2/1440)/g, 5)*ip, 5); DA = sp.expand(Xa-Ka)
print('acoustic, divided by S rho^g, local p in place of p*:')
print('  h^2 of X:', sp.factor(sp.simplify(Xa.coeff(h, 2))), '| X-K at h^2:', sp.simplify(DA.coeff(h, 2)))
a4 = sp.factor(sp.simplify(DA.coeff(h, 4))); print('  X-K at h^4 =', a4, '| at rho_x=0:', sp.simplify(a4.subs(r[1], 0)))
print('  extra from p* = largest of three: h^3 term = + g^2 |rho_x|^3/(24 rho^3) (since 1/p* = (1 - g h |rho_x|/rho + ..)/p)')
# convexity of -(rho p)^(1/(g+1))
a, m, E = sp.symbols('rho m E', positive=True); q = a*E-m**2/2; Q = sp.symbols('Q', positive=True); f = -q**(1/(g+1)); H = sp.hessian(f, (a, m, E))
b = 1/(g+1); hand = [b*(1-b)*a**2*q**(b-2), b**2*(1-b)*a**2*q**(2*b-3), b**3*(1-2*b)*q**(3*b-3)]   # all positive for q > 0 exactly when b < 1/2, i.e. g > 1
mi = [H[2, 2], H[1:, 1:].det(), H.det()]; pt_ = [{a: 1.3, m: .7, E: 2.1, g: 1.4}, {a: .2, m: 1.9, E: 11., g: 5/3}, {a: 4., m: 3., E: 1.7, g: 3.}]
print('entropy -(rho p)^(1/(g+1)): Hessian minors / closed forms b(1-b) rho^2 q^(b-2), b^2 (1-b) rho^2 q^(2b-3), b^3 (1-2b) q^(3b-3):', [[round(float((x/y).subs(p_)), 12) for x, y in zip(mi, hand)] for p_ in pt_])
