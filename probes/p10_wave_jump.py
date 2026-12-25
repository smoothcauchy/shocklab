"""P10. Checks both protocol additions taken from Zhao et al. (2019) before they are frozen.
(a) Dispersion guard: does it pass sound schemes over the whole range, and what is its round-off floor?
(b) Waves crossing a jump: u_t + (c u)_x = 0, c = 2 for x < 0 and 1 for x > 0, small sine wave (w1 = 2 pi, amplitude 0.1) fed
    from the left. Exact transfer ratio is c1/c2 = 2 with no phase shift. Compared with values read off their Fig. 6."""
import jax; jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp, numpy as np, core_jax as J, io, contextlib
with contextlib.redirect_stdout(io.StringIO()): import p09_dispersion as D

def face(slope):
    """Left-biased face value v_(i+1/2) for cells 2 .. n-4 of a padded array (n-5 values), from a limited slope."""
    def f(v): d = slope(v); k = (v.size-d.size)//2; return (v[k:v.size-k]+.5*d)[2-k:v.size-k-3]
    return f
weno = lambda v: J.weno5(v[:-5], v[1:-4], v[2:-3], v[3:-2], v[4:-1])
minmod = lambda v: jnp.where((v[1:-1]-v[:-2])*(v[2:]-v[1:-1]) > 0, jnp.sign(v[2:]-v[1:-1])*jnp.minimum(jnp.abs(v[1:-1]-v[:-2]), jnp.abs(v[2:]-v[1:-1])), 0.)
F = {'first-order upwind': lambda v: v[2:-3], 'minmod': face(minmod), 'superbee': face(D.superbee), 'PLM default': face(D.plm(2., 1.)), 'PLM tuned on Sod': face(D.plm(2.3, 1.4)), 'PLM tuned on Lax': face(D.plm(2.6, 1.6)), 'WENO5': weno}

def edr(f, N=256, phases=64):
    x = np.arange(N); n = np.arange(1, N//2); s = np.linspace(0, 2*np.pi, phases, endpoint=False); phi = 2*np.pi*n/N
    V = np.sin(phi[:, None, None]*x+s[None, :, None]); P = np.concatenate([V[..., -3:], V, V[..., :3]], -1)
    G = np.asarray(jax.jit(jax.vmap(jax.vmap(f)))(jnp.asarray(P))); dv = G[..., 1:]-G[..., :-1]; e = np.exp(-1j*phi[:, None, None]*x)
    return phi, (((dv*e).sum(-1)/(V*e).sum(-1)).mean(-1)/1j).imag

def jump(f, phi2, split=True, periods=24, keep=4):
    h = phi2/(4*np.pi); N = 2*int(round(2/h)); h = 4/N; w1 = 2*np.pi; om = 2*w1; M = int(np.ceil(.5*2/(.1*h))); dt = .5/M
    x = -2+(np.arange(-3, N+3)+.5)*h; c = jnp.asarray(np.where(x < 0, 2., 1.)); a = 2. if split else 0.
    ex = lambda t: jnp.where(c > 1.5, 1+.1*jnp.sin(w1*(x-2*t)), 2+.2*jnp.sin(2*w1*(x-t)))
    def rhs(u, t):
        g = ex(t); u = jnp.concatenate([g[:3], u, jnp.full(3, u[-1])])
        if split: H = f(.5*(c+a)*u)+f((.5*(c-a)*u)[::-1])[::-1]
        else: H = f(c*u)
        return -(H[1:]-H[:-1])/h
    def step(u, k):
        t = k*dt; r1 = u+dt*rhs(u, t); r2 = .75*u+.25*(r1+dt*rhs(r1, t+dt)); u = u/3+2/3*(r2+dt*rhs(r2, t+.5*dt)); return u, u[jnp.array([N//2-2, N//2+1])]
    _, S = jax.jit(lambda u: jax.lax.scan(step, u, jnp.arange(periods*M)))(ex(0.)[3:-3])
    S = np.asarray(S)[-keep*M:]; t = (np.arange((periods-keep)*M, periods*M)+1)*dt; v = 2*np.mean(S*np.exp(1j*om*t)[:, None], 0)
    chi = (v[1]*np.exp(-2j*w1*1.5*h))/(v[0]*np.exp(1j*w1*1.5*h))/2; return 2*w1*h, abs(chi)-1, np.angle(chi), abs(chi-1)

if __name__ == '__main__':
    central = lambda v: .5*(v[2:-3]+v[3:-2]); print('(a) dispersion guard over 0 < phi < pi. Round-off floor from a scheme with exactly zero diffusion: %.0e' % np.max(np.abs(edr(central)[1])))
    for k, f in F.items(): phi, im = edr(f); bad = phi[im > 1e-12]; print(f'  {k:20s}', f'FAILS for phi {bad[0]:.2f} to {bad[-1]:.2f}, peak {im.max():+.1e}' if bad.size else f'passes, least negative value {im.max():+.1e}')
    print('(b) waves crossing a jump, at phi2 = 0.5: amplitude error, phase error, total | read from their Fig. 6')
    fig = {'first-order upwind': '-0.4, +0.12, 0.40', 'minmod': '-0.16, +0.17, 0.23', 'superbee': '+0.15, -, 0.39', 'WENO5': '+0.02 to 0.04, +0.12 to 0.16, 0.16'}
    for k, f in F.items(): p, A, T, E = jump(f, .5); print(f'  {k:20s} {A:+.3f}, {T:+.3f}, {E:.3f} |', fig.get(k, ''))
    print('    same test with pure upwinding instead of flux splitting:'); [print(f'  {k:20s} %+.3f, %+.3f, %.3f' % jump(F[k], .5, split=False)[1:]) for k in ('first-order upwind', 'WENO5')]
