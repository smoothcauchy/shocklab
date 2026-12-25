"""Attack 6: cost of one right-hand side plus closure (one Runge-Kutta stage) after compilation. `lean` is an ordinary fifth-order scheme written without anything
it does not need: three equations, characteristic WENO-Z, same HLLC. usage: review2_cost.py Ns"""
import sys, time, review2_lib as L, scheme as S, numpy as np, jax, jax.numpy as jnp
g = 1.4; f = lambda x: (1+.2*np.sin(2*np.pi*x), .3*np.sin(2*np.pi*x+1), 1+.2*np.cos(2*np.pi*x), g)
def lean(A, dx):
    G = L.periodic(A, 0.); n = G.shape[1]-5; at = lambda q, i: q[..., i:i+n]; r, m, E = G; v = m/r; p = (g-1)*(E-.5*m*v); ua = .5*(at(v, 2)+at(v, 3)); a = jnp.sqrt(.5*g*(at(p/r, 2)+at(p/r, 3))); b2 = (g-1)/a**2; b1 = .5*ua**2*b2; H = a*a/(g-1)+.5*ua*ua
    Lm = lambda q: jnp.stack([.5*((b1+ua/a)*q[0]-(b2*ua+1/a)*q[1]+b2*q[2]), (1-b1)*q[0]+b2*ua*q[1]-b2*q[2], .5*((b1-ua/a)*q[0]-(b2*ua-1/a)*q[1]+b2*q[2])]); Q = [Lm(at(G, i)) for i in range(6)]
    def st(w, c): U = jnp.stack([w[0]+w[1]+w[2], (ua-a)*w[0]+ua*w[1]+(ua+a)*w[2], (H-ua*a)*w[0]+.5*ua*ua*w[1]+(H+ua*a)*w[2]]); pp = (g-1)*(U[2]-.5*U[1]**2/U[0]); ok = (U[0] > 0) & (pp > 0); return jnp.stack([jnp.where(ok, U[0], at(r, c)), jnp.where(ok, U[1]/U[0], at(v, c)), jnp.where(ok, pp, at(p, c))])
    F = S.hllc(st(S.wenoz(*Q[:5]), 2), st(S.wenoz(*Q[5:0:-1]), 3), g); k = S.NG-3; F = F[:, k:-k]; return A-dx*(F[:, 1:]-F[:, :-1])
def new(A, dx): B = A+dx*dx*S.rhs(L.periodic(A, 0.), dx, g); return B.at[3].set(S.closure(L.periodic(B, 0.), g)[0][S.NG:-S.NG])
def many(fn, k=2000): return jax.jit(lambda A, dx: jax.lax.fori_loop(0, k, lambda i, q: fn(q, dx), A))
for N in map(int, sys.argv[1].split(',')):
    A = L.averages(f, N); o = []
    for name, fn, B in (('lean', lean, A[:3]), ('scheme.py', new, A)):
        F = many(fn); jax.block_until_ready(F(B, 1e-4/N)); ts = []
        for _ in range(7): t = time.perf_counter(); jax.block_until_ready(F(B, 1e-4/N)); ts.append(time.perf_counter()-t)
        o.append(min(ts)/2000*1e6)
    print(f'N={N}: microseconds per stage, lean {o[0]:.1f}, scheme.py {o[1]:.1f}, ratio {o[1]/o[0]:.2f}', flush=True)
