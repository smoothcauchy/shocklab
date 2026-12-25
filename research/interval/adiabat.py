"""Adiabat tests of the interval closure: collapse, boosted pulse, Noh. usage: adiabat.py collapse|pulse|noh"""
import sys; import proto as I
import jax, jax.numpy as jnp, numpy as np
from functools import partial
J, P = I.J, I.P

def collapse(N, p0, mode, bounds='bd', g=5/3, cfl=.5, T=.9):
    dx = 1/N; S = p0**(1/(g+1))
    def ghost(A, t):
        i = jnp.concatenate([jnp.arange(-3, 0), jnp.arange(N, N+3)]); x = (i+.5)*dx; a = 1/(1-t); r = a*jnp.ones(6); u = -x*a
        V = jnp.stack([r, r*u, p0*a**g/(g-1)+.5*r*(u*u+(a*dx)**2/12), r*S]); return jnp.concatenate([V[:, :3], A, V[:, 3:]], 1)
    x = (jnp.arange(N)+.5)*dx; U = jnp.stack([jnp.ones(N), -x, p0/(g-1)+.5*(x*x+dx*dx/12)])
    U, W, k, t = march2(U, jnp.full(N, S), dx, g, T, cfl, mode, bounds, ghost); s = np.asarray(W[2]/W[0]**g)/p0; q = s[N//4:3*N//4]; return np.median(q), np.max(abs(s-1)), float(np.max(abs(np.asarray(W[0])*.1-1)))

@partial(jax.jit, static_argnames=('mode', 'bounds', 'ghost'))
def march2(U, R, dx, g, T, cfl, mode, bounds, ghost):
    """proto.march with a supplied initial entropy (averages hide the sub-cell energy, so it cannot be recovered from U)."""
    pad = ghost; prims = lambda U, R, t: (lambda A: I.closure(A[:3], A[3], g, bounds, mode))(pad(jnp.concatenate([U, R[None]]), t))
    def body(s):
        U, R, t, k = s; W, Rp = prims(U, R, t); r, u, p = W; dt = jnp.minimum(cfl*dx/jnp.max(jnp.abs(u)+jnp.sqrt(g*p/r)), T-t); h = .5*dt/dx
        Q = jnp.concatenate([W, (Rp/r)[None]]); d = J.slopes(Q, (2., 1.)); Q = Q[:, 2:-2]; r, u, p, q = Q; dr, du, dp, dq = d
        H = Q-h*jnp.stack([u*dr+r*du, u*du+dp/r, u*dp+g*p*du, u*dq]); pos = lambda A: A.at[0].max(1e-300).at[2].max(1e-300)
        L, Rr = pos(H+.5*d)[:, :-1], pos(H-.5*d)[:, 1:]; F = J.hllc(L[:3], Rr[:3], g); Fs = F[0]*jnp.where(F[0] > 0, L[3], Rr[3])
        U = U-dt/dx*(F[:, 1:]-F[:, :-1]); R = R-dt/dx*(Fs[1:]-Fs[:-1]); _, R = prims(U, R, t+dt); return U, R[3:-3], t+dt, k+1
    U, R, t, k = jax.lax.while_loop(lambda s: (s[2] < T*(1-1e-13)) & jnp.isfinite(s[0]).all(), body, (U, R, 0., 0)); return U, prims(U, R, t)[0][:, 3:-3], k, t

def pulse(N, M, mode, g=1.4, bounds='bd'):
    x = (np.arange(N)+.5)/N; r = 1+.2*np.exp(-((x-.5)/.08)**2); U = jnp.asarray(P.cons(np.stack([r, np.full(N, M*np.sqrt(g)), r**g]), g)); per = lambda A, t: jnp.pad(A, ((0, 0), (3, 3)), mode='wrap')
    U1, W, k, t = march2(U, jnp.asarray(r), 1/N, g, 1/(M*np.sqrt(g)+3), .8, mode, bounds, per); s = np.asarray(W[2]/W[0]**g); return np.max(abs(s-1)), int(k)

def noh(N, mode, g=5/3, T=.6, bounds='bd'):
    refl = lambda A, t: jnp.concatenate([A[:, :3][:, ::-1]*jnp.array([1., -1., 1., 1.])[:, None], A, jnp.repeat(A[:, -1:], 3, 1)], 1); p0 = 1e-6
    U0 = jnp.asarray(P.cons(np.stack([np.ones(N), -np.ones(N), np.full(N, p0)]), g)); U, W, k, t = march2(U0, jnp.full(N, p0**(1/(g+1))), 1/N, g, T, .8, mode, bounds, refl); W = np.asarray(W); x = (np.arange(N)+.5)/N; xs = T/3; ex = np.where(x < xs, 4., 1.)
    m = (x > .3*xs) & (x < .8*xs); return np.mean(abs(W[0]-ex)), W[0][m].mean(), W[2][m].mean(), W[0][0], x[np.where(W[0] > 2)[0][-1]]+.5/N-xs

if __name__ == '__main__':
    if sys.argv[1] == 'collapse':
        for p0 in (1e-2, 1e-4, 1e-6, 1e-10):
            for N in (50, 100, 200, 400): print(f'collapse p0={p0:.0e} N={N:3d} entropy/exact:', ' | '.join(f'{m} {o[0]:.6g} (max dev {o[1]:.1e}, rho err {o[2]:.1e})' for m in ('standard', 'interval') for o in [collapse(N, p0, m)]), flush=True)
    elif sys.argv[1] == 'pulse':
        for M in (1, 10, 100, 1000):
            for N in (100, 200, 400): print(f'pulse Mach {M:4d} N={N} max|S-1|:', ' | '.join(f'{m} {pulse(N, M, m)[0]:.1e}' for m in ('standard', 'interval')), flush=True)
    else:
        for N in (100, 200, 400, 800):
            for m in ('standard', 'interval'): o = noh(N, m); print(f'Noh N={N} {m:9s} L1(rho) {o[0]:.3e}  plateau rho {o[1]:.4f} (exact 4) p {o[2]:.4f} (exact 1.3333)  wall rho {o[3]:.3f}  shock error {o[4]:+.1e}', flush=True)
