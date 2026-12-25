"""Referee test of hypothesis (H) of Theorem 4: closure switched off (C = 1e300), cold flow with exact pressureless reference.
Prints max-norm errors of the averages and the largest |X-K|/K* (the closure acts where this exceeds 1).
usage: review_hypothesis.py V[,V] N[,N] [cfl] [T/caustic] [p0] [weno|linear] [1 = dt proportional to h^(5/4)]"""
import sys, high as H, jax.numpy as jnp, numpy as np
def exact(N, V, T, g, p0, nq=12):
    """Averages of the pressureless solution of u0 = V + sin(2 pi x), rho0 = 1: Lagrangian map x = a + u0(a) T, exact integrals in a."""
    f = np.arange(N+1)/N-V*T; a = f.copy()
    for _ in range(80): a = a-(a+np.sin(2*np.pi*a)*T-f)/(1+2*np.pi*T*np.cos(2*np.pi*a))
    x, w = np.polynomial.legendre.leggauss(nq); L, R = a[:-1, None], a[1:, None]; s = (L+R)/2+(R-L)/2*x; J = (R-L)/2*w; u = V+np.sin(2*np.pi*s)
    r = J.sum(1)*N; return r, (u*J).sum(1)*N, (u*u*J).sum(1)*N/2+p0/(g-1)*r**g
def ratio(A, g):
    r, m, E, R = [np.asarray(q) for q in A]; v = m/r; pa = (R/r)**(g+1)*r**g; L, Rt = (lambda q: np.roll(q, 1)), (lambda q: np.roll(q, -1))
    q2 = lambda q: (.5*(Rt(q)-L(q)))**2/24+(Rt(q)-2*q+L(q))**2/1440; mx = lambda q: np.maximum(q, np.maximum(L(q), Rt(q)))
    K = r*q2(v)+q2(pa)/(g*mx(pa)); return (E-.5*m*v-pa/(g-1)-K)/mx(K), mx(K)
def run(N, V, cfl=.5, frac=.6, p0=1e-14, linear=True, sub=False, C=1e300, g=5/3):
    T = frac/(2*np.pi); A = H.averages(lambda x: (1., V+np.sin(2*np.pi*x), p0, p0**(1/(g+1)), g), N); c = cfl*(50/N)**.25 if sub else cfl
    B, W, k, n, up, dn = H.march(A, 1/N, g, T, c, C, 'interval', H.periodic, linear); ex = exact(N, V, T, g, p0); q, Ks = ratio(B, g); W = np.asarray(W)
    exA = [ex[0], ex[1], ex[2], ex[0]*p0**(1/(g+1))]; qe, _ = ratio(exA, g); S = W[2]/W[0]**g/p0
    return [np.max(abs(np.asarray(B[i])-ex[i])) for i in range(3)], np.max(abs(q)), np.max(abs(qe)), S, int(n)/(10*int(k)*N), int(k)
if __name__ == '__main__':
    a = sys.argv; cfl = float(a[3]) if len(a) > 3 else .5; fr = float(a[4]) if len(a) > 4 else .6; p0 = float(a[5]) if len(a) > 5 else 1e-14; lin = (a[6] if len(a) > 6 else 'weno') == 'linear'; sub = len(a) > 7
    for V in map(float, a[1].split(',')):
        old = None
        for N in map(int, a[2].split(',')):
            e, q, qe, _, _, k = run(N, V, cfl, fr, p0, lin, sub); o = '' if old is None else ' orders '+' '.join('%.2f' % (np.log(x/y)/np.log(N/oN)) for x, y in zip(old, e)); old, oN = e, N
            print(f'V={V:g} N={N:4d} {"linear" if lin else "weno"} cfl={cfl} T={fr} steps {k}: max err rho {e[0]:.2e} m {e[1]:.2e} E {e[2]:.2e}{o} | max|X-K|/K*: exact averages {qe:.3f}, scheme {q:.3f}', flush=True)
