"""Attempted repair of the frame dependence: widen K* to the largest K within m cells (m=1 is the published scheme), and use WENO-Z weights
(Borges et al. 2008), which lose less accuracy at smooth extrema. usage: repair.py boost V p0 Ns | repair.py tubes names Ns"""
import sys, high as H, dual as D, jax, jax.numpy as jnp, numpy as np
J = H.J; js = J.weno5; base = H.closure
def z(a, b, c, d, e):
    q0, q1, q2 = (2*a-7*b+11*c)/6, (-b+5*c+2*d)/6, (2*c+5*d-e)/6
    b0 = 13/12*(a-2*b+c)**2+.25*(a-4*b+3*c)**2; b1 = 13/12*(b-2*c+d)**2+.25*(b-d)**2; b2 = 13/12*(c-2*d+e)**2+.25*(3*c-4*d+e)**2; t = jnp.abs(b0-b2); s = b0+b1+b2; ep = 1e-12*s+1e-300
    a0, a1, a2 = .1*(1+(t/(b0+ep))**2), .6*(1+(t/(b1+ep))**2), .3*(1+(t/(b2+ep))**2); return (a0*q0+a1*q1+a2*q2)/(a0+a1+a2)
def wide(m, c=0.):
    """c > 0 adds the vanishing tolerance c rho (max u - min u)^2 / N^2, taken over the whole domain. Galilean invariant, and it tends to 0 with h."""
    def closure(A, g, C, mode):
        if mode != 'interval': return base(A, g, C, mode)
        r, mo, E, R = A; v = mo/r; top = E-.5*mo*v; sg = R/r; pa = sg**(g+1)*r**g; ea = pa/(g-1); L, Q = (lambda q, k=1: jnp.roll(q, k)), (lambda q, k=1: jnp.roll(q, -k))
        q2 = lambda q: (.5*(Q(q)-L(q)))**2/24+(Q(q)-2*q+L(q))**2/1440; mx = lambda q, w: jnp.stack([jnp.roll(q, k) for k in range(-w, w+1)]).max(0)
        K = r*q2(v)+q2(pa)/(g*mx(pa, 1)); vi = v[H.NG:-H.NG]; Ks = mx(K, m)+c*r*(vi.max()-vi.min())**2/vi.size**2; e = jnp.clip(ea, top-K-C*Ks, jnp.maximum(jnp.maximum(top-K+C*Ks, Ks), 1e-300)); hit = e != ea
        return jnp.stack([r, v, (g-1)*e, jnp.where(hit, ((g-1)*e/r**g)**(1/(g+1)), sg)]), hit
    return closure
def use(w, m, c=0.): J.weno5 = {'js': js, 'z': z}[w]; H.closure = wide(m, c); jax.clear_caches()
CASES = (('js', 1), ('z', 1), ('js', 3), ('z', 3), ('js', 1, 1.), ('z', 1, 1.))
if sys.argv[1] == 'flows':   # repair.py flows <flow> <Ns> <case> [key=value ..], flows of review_flows.py, case = js1 | z1 | js3 | z3 | js1g | z1g, g = with the vanishing tolerance
    import review_flows as F
    q = sys.argv[4]; t = 1. if q[-1] == 'g' else 0.; q = q.rstrip('g'); use(q[:-1], int(q[-1]), t); kw = {k: float(v) for k, v in (q.split('=') for q in sys.argv[5:])}
    for N in map(int, sys.argv[3].split(',')): print(sys.argv[4], end=' '); getattr(F, sys.argv[2])(N, 'interval', **kw)
    sys.exit()
if sys.argv[1] == 'boost':
    V, p0 = float(sys.argv[2]), float(sys.argv[3]); g = 5/3
    for w, m, *t in CASES if len(sys.argv) < 6 else [CASES[int(i)] for i in sys.argv[5].split(',')]:
        use(w, m, *t); o = []
        for N in map(int, sys.argv[4].split(',')):
            A = H.averages(lambda x: (1., V+np.sin(2*np.pi*x), p0, p0**(1/(g+1)), g), N); W = np.asarray(H.march(A, 1/N, g, .6/(2*np.pi), .5, 1., 'interval', H.periodic)[1]); o.append('%.1e' % (np.max(W[2]/W[0]**g)/p0-1))
        print(f'boost V={V:g} p0={p0:.0e} {w:2s} m={m}{'+tol' if t else '    '}: max S/S0-1 =', ' '.join(o), flush=True)
else:
    import shocks as S
    for w, m, *t in CASES if len(sys.argv) < 6 else [CASES[int(i)] for i in sys.argv[5].split(',')]:
        use(w, m, *t)
        for n in sys.argv[2].split(','):
            for N in map(int, sys.argv[3].split(',')):
                o = S.noh(N, 'interval', 'step') if n == 'noh' else S.tube(n, N, 'interval', 'step'); print(f'{w:2s} m={m}{'+tol' if t else '    '} {n:9s} N={N}', 'FAILED' if o is None or not np.isfinite(o[0]) else ('L1 %.2e wall %.2f plateau %.3f' % o[:3] if n == 'noh' else 'E1 %.3e E_GR %.3e x_shock %+.2e' % o[:3]+' TV %.3f' % o[4]), flush=True)
