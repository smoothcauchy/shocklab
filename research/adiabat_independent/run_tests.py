"""Tests for scheme.py against the standard scheme. Usage: python run_tests.py SECTION [args]; tables go to results/SECTION.txt.

std  = PLM of probes/core_jax.py (HLLC, CFL 0.9).  std+fix = same, but pressure from E - m^2/(2 rho) - rho*du^2/24 (du = the PLM slope).
new  = scheme.py with default settings. A = p/rho^g relative to the exact adiabat. E1 = sum|rho-ref|/sum(ref), cell averages."""
import os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.join(H, '..', '..', 'probes')]
import jax, jax.numpy as jnp, numpy as np
if os.environ.get('JAXC'): jax.config.update('jax_compilation_cache_dir', os.environ['JAXC']); jax.config.update('jax_persistent_cache_min_compile_time_secs', .2)
import scheme as K, core_np as P, core_jax as J
from functools import partial
GX, GW = np.polynomial.legendre.leggauss(8); GX, GW = GX/2, GW/2; OUT = None

def say(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True)
    with open(OUT, 'a') as f: f.write(s+'\n')

@partial(jax.jit, static_argnames=('bc', 'fix'))
def _std(U, dx, T, g, bc, cfl, fix):
    th = jnp.array([2., 1.])
    def corr(P4):                                                # sub-cell kinetic energy rho*du^2/24, zero if fix is off
        du = J.slopes((P4[1]/P4[0])[None], th)[0]; return fix*P4[0, 2:-2]*du**2/24
    def body(s):
        U, t, it, f = s; Q = bc(U, 6, t); q = Q[:, 2:-2].at[2].add(-corr(Q)); w = J.prim(q, g); sp = jnp.max(jnp.abs(w[1])+jnp.sqrt(g*jnp.maximum(w[2], 0)/w[0]))
        dt = jnp.minimum(f*cfl*dx/sp, T-t); return U+(J.step_plm(q, dt/dx, g, th)-q)[:, 4:-4], t+dt, it+1, jnp.minimum(1., 1.05*f)
    U, t, it, _ = jax.lax.while_loop(lambda s: (s[1] < T*(1-1e-13)) & jnp.isfinite(s[0]).all(), body, (U, 0., 0, .1)); Q = bc(U, 2, t)
    return U, it, (g-1)*(U[2]-.5*U[1]**2/U[0]-corr(Q))
def std(U4, dx, T, g, bc=K.outflow, cfl=.9, fix=0.):
    V, it, p = _std(jnp.asarray(U4[:3]), dx, T, g, bc, cfl, fix); return np.asarray(V), int(it), np.asarray(p)
def new(U4, dx, T, g, bc=K.outflow, **kw):
    V, d = K.run(U4, dx, T, g, bc=bc, **kw); return np.asarray(V), d, np.asarray(V[3]**g)

def cells(f, N, L=1., x0=0.):
    """Cell averages of (rho, m, E, S) for profiles f(x) = (rho, u, p)."""
    def make(g):
        x = x0+(np.arange(N)+.5)*L/N; o = 0
        for q, w in zip(GX, GW): r, u, p = f(x+q*L/N); o = o+w*np.stack([r+0*x, r*u+0*x, p/(g-1)+.5*r*u*u+0*x, p**(1/g)+0*x])
        return o
    return make
fmt = lambda a: 'FAIL' if not np.isfinite(a).all() else f'{np.max(np.abs(a-1)):.1e}'

# ---------- adiabatic flows ----------
def collapse_bc(p0, dx, x0, g):
    def bc(U, n, t=0.):
        N = U.shape[1]; i = jnp.concatenate([jnp.arange(-n, 0), jnp.arange(N, N+n)]); a = 1/(1-t); r = a+0.*i; u = -(x0+(i+.5)*dx)*a
        V = jnp.stack([r, r*u, p0*a**g/(g-1)+.5*r*(u*u+(a*dx)**2/12), p0**(1/g)*r])[:U.shape[0]]; return jnp.concatenate([V[:, :n], U, V[:, n:]], 1)
    return bc
def collapse():
    g = 5/3; say('Uniform collapse, 10x compression, x in [0,1], exact ghost cells. Median of A over the middle half (1 is exact); max|A-1| for new.')
    say('p0 | N | std | std+fix | new median-1 | new max|A-1| | rho error (max, rel) std, new | releases | theta/theta_max | min k/E | drift')
    for p0 in (1e-2, 1e-4, 1e-6):
        for N in (100, 200, 400, 800):
            dx = 1/N; U = cells(lambda x: (1., -x, p0), N)(g); bc = collapse_bc(p0, dx, 0., g); r = []
            mid = slice(N//4, 3*N//4); A = lambda V, p: p/V[0]**g/p0
            for fx in (0., 1.): V, it, p = std(U, dx, .9, g, bc, fix=fx); r.append(f'{np.median(A(V, p)[mid]):.4g}'); e = np.abs(V[0]/10-1).max() if fx == 0 else e
            V, d, p = new(U, dx, .9, g, bc); say(f'{p0:.0e} | {N} | {r[0]} | {r[1]} | {np.median(A(V, p)[mid])-1:.1e} | {np.abs(A(V, p)-1).max():.1e} | {e:.1e}, {np.abs(V[0]/10-1).max():.1e} | {d["released"]} | {d["theta"]:.3f} | {d["mink"]:.0e} | {d["drift"]:.0e}')
def pulse():
    g = 1.4; f = lambda M: lambda x: ((r := 1+.2*np.exp(-((x-.5)/.08)**2)), M*np.sqrt(g), r**g)
    say('Boosted isentropic pulse, periodic. max|A-1| (std first uses exact cell averages, so its start already contains sub-cell energy)')
    say('Mach | T | N | std | std+fix | new | releases | theta/theta_max | drift')
    for M, T, Ns in ((1, .1, (100, 200, 400)), (10, .1, (100, 200, 400)), (100, .1, (100, 200, 400)), (1000, .01, (100, 200, 400))):
        for N in Ns:
            U = cells(f(M), N)(g); r = []
            for fx in (0., 1.): V, it, p = std(U, 1/N, T, g, K.periodic, fix=fx); r.append(fmt(p/V[0]**g))
            V, d, p = new(U, 1/N, T, g, K.periodic); say(f'{M} | {T} | {N} | {r[0]} | {r[1]} | {fmt(p/V[0]**g)} | {d["released"]} | {d["theta"]:.3f} | {d["drift"]:.0e}')
def cold_setup(seed, N, eps, frac, g=5/3):
    """Random smooth cold flow: u = U0 + 4 modes, rho = 1 + 0.3 sin, p = eps rho^g. Returns U, end time, exact pressureless rho averages."""
    rng = np.random.default_rng(seed); a = rng.normal(size=4)/np.arange(1, 5); ph = rng.uniform(0, 2*np.pi, 4); U0 = rng.uniform(-2, 2); q = rng.uniform(0, 6.28); j = 2*np.pi*np.arange(1, 5)
    u = lambda x: U0+sum(a[m]*np.sin(j[m]*x+ph[m]) for m in range(4)); du = lambda x: sum(j[m]*a[m]*np.cos(j[m]*x+ph[m]) for m in range(4)); r0 = lambda x: 1+.3*np.sin(2*np.pi*x+q)
    T = frac/np.max(-du(np.linspace(0, 1, 4001))); z = np.linspace(-3, 4, 700001); X = z+T*u(z); M = z-.3*np.cos(2*np.pi*z+q)/(2*np.pi)    # mass between characteristics
    return cells(lambda x: (r0(x), u(x), eps*r0(x)**g), N)(g), T, np.diff(np.interp(np.arange(N+1)/N, X, M))*N
def coldwave(eps0='1e-2,1e-4,1e-6,1e-8'):
    """Smooth cold flow with velocity extrema and inflection points; 12 seeds, stopped at a fraction of the caustic time."""
    g = 5/3; say('Random cold waves (cold_setup), periodic, 12 seeds. Worst seed of max|A-1|; rho error = mean over seeds of E1 against exact pressureless flow (meaningful for small eps only)')
    say('eps | time/caustic | N | std (seeds failed) | std+fix (seeds failed) | new | seeds with any release | theta/theta_max | rho E1 std, new')
    for eps in map(float, eps0.split(',')):
        for fr in (.5, .8):
            for N in (64, 128, 256):
                w = [[], [], []]; n = 0; tm = 0; e = [[], []]
                for sd in range(12):
                    U, T, ex = cold_setup(sd, N, eps, fr)
                    for i in range(3):
                        V, d, p = std(U, 1/N, T, g, K.periodic, fix=float(i)) if i < 2 else new(U, 1/N, T, g, K.periodic); w[i].append(np.abs(p/V[0]**g/eps-1).max())
                        if i != 1: e[i//2].append(np.abs(V[0]-ex).sum()/ex.sum())
                    n += d['released'] > 0; tm = max(tm, d['theta'])
                s = [f'{np.nanmax(x) if np.isfinite(x).any() else np.nan:.1e} ({int((~np.isfinite(x)).sum())})' for x in w]; say(f'{eps:.0e} | {fr} | {N} | {s[0]} | {s[1]} | {s[2]} | {n}/12 | {tm:.2f} | {np.nanmean(e[0]):.2e}, {np.mean(e[1]):.2e}')
def simple():
    """Isentropic right-moving simple wave, periodic, exact solution by characteristics."""
    g = 1.4; r0 = lambda x: 1+.1*np.sin(2*np.pi*x); c = lambda r: np.sqrt(g)*r**((g-1)/2); u = lambda r: 2/(g-1)*(c(r)-np.sqrt(g)); T = .5
    say('Isentropic simple wave (subsonic, smooth), T = 0.5, about 0.6 of the shock time. E1 of rho and order; max|A-1|'); say('N | std E1 (order) | new E1 (order) | std A | new A | releases'); o = [0, 0]
    zz = np.linspace(-3, 3, 1200001); rr = r0(zz); X = zz+T*(u(rr)+c(rr)); I = np.concatenate([[0], np.cumsum(.5*(rr[1:]+rr[:-1])*np.diff(X))])
    for N in (32, 64, 128, 256, 512, 1024):
        U = cells(lambda x: (r0(x), u(r0(x)), r0(x)**g), N)(g); ex = np.diff(np.interp(np.arange(N+1)/N, X, I))*N
        V, it, p = std(U, 1/N, T, g, K.periodic); W, d, q = new(U, 1/N, T, g, K.periodic); e = [np.abs(v[0]-ex).sum()/ex.sum() for v in (V, W)]; od = [f'{np.log2(a/b):.2f}' if a else '-' for a, b in zip(o, e)]; o = e
        say(f'{N} | {e[0]:.2e} ({od[0]}) | {e[1]:.2e} ({od[1]}) | {fmt(p/V[0]**g)} | {fmt(q/W[0]**g)} | {d["released"]}')

# ---------- shocks ----------
RP = {'sod': ((1, 0, 1), (.125, 0, .1), 1.4, 1, .5, .2), 'strong': ((1, 0, 1000), (1, 0, .01), 1.4, 1, .5, .012), 'leblanc': ((1, 0, 1/15), (1e-3, 0, 2/3*1e-10), 5/3, 9, 3, 6),
      'collision': ((5.99924, 19.5975, 460.894), (5.99242, -6.19633, 46.095), 1.4, 1, .4, .035)}
def riem_setup(name, N):
    L, R, g, X, x0, T = RP[name]; xf = np.linspace(0, X, N+1); x = .5*(xf[1:]+xf[:-1]); W = np.where(x < x0, np.array(L, float)[:, None], np.array(R, float)[:, None])
    return np.vstack([P.cons(W, g), W[2]**(1/g)]), X/N, T, g, P.cell_avg(L, R, g, xf, x0, T), P.sample(L, R, g, (x-x0)/T)
def errs(V, p, ex, pt): return np.abs(V[0]-ex[0]).sum()/ex[0].sum(), np.mean(np.abs(V[0]-pt[0])/pt[0]), np.abs(p-pt[2]).sum()/pt[2].sum()
def shocks(name, Ns='100,200,400,800', *opt):
    say(f'{name}: E1(rho), E_GR(rho), relative L1(p)'); say('N | std | std+fix | new | new steps | min k/E | drift | L1 of k / L1 of E'); o = None
    for N in map(int, Ns.split(',')):
        U, dx, T, g, ex, pt = riem_setup(name, N); r = []
        for fx in (0., 1.): V, it, p = std(U, dx, T, g, fix=fx); r.append(errs(V, p, ex, pt))
        V, d, p = new(U, dx, T, g); r.append(errs(V, p, ex, pt)); k = np.asarray(K.budget(V, g)); s = [' '.join(f'{x:.2e}' for x in q) if np.isfinite(q).all() else 'FAIL' for q in r]
        say(f'{N} | {s[0]} | {s[1]} | {s[2]} | {d["steps"]} | {d["mink"]:.0e} | {d["drift"]:.0e} | {np.abs(k).sum()/V[2].sum():.1e}')
def wall(U, n, t=0.):
    s = jnp.array([1., -1., 1., 1.])[:U.shape[0], None]; return jnp.concatenate([(s*U[:, :n])[:, ::-1], U, jnp.repeat(U[:, -1:], n, 1)], 1)
def noh_setup(N, p0, g=5/3, T=.6):
    c2 = g*p0; W = (g+1)/4+np.sqrt(((g+1)/4)**2+c2); rs = W/(W-1); xs = (W-1)*T; x = (np.arange(N)+.5)/N      # exact planar solution
    return np.stack([1+0*x, -1+0*x, .5+p0/(g-1)+0*x, p0**(1/g)+0*x]), 1/N, T, g, 1+(rs-1)*np.clip((xs-np.arange(N)/N)*N, 0, 1), rs, xs
def noh_errs(r, ex, rs, xs):
    N = len(r); x = (np.arange(N)+.5)/N
    if not np.isfinite(r).all(): return None
    j = np.where(r > np.sqrt(rs))[0][-1]; pos = x[j]+(r[j]-np.sqrt(rs))/(r[j]-r[j+1])/N; return np.abs(r-ex).sum()/ex.sum(), r[0]/rs, pos/xs-1, np.abs(r[(x > .05) & (x < .15)]/rs-1).max()
def noh():
    say('Planar Noh: rho = 1, u = -1, reflecting wall at x = 0, T = 0.6, gamma 5/3. Each entry: std, std+fix, new')
    say('p0 | N | E1 | rho in wall cell / exact | shock position error | plateau 0.05<x<0.15, max rel. error in rho | min k/E | drift')
    for p0 in (1e-2, 1e-6, 1e-12):
        for N in (100, 200, 400, 800):
            U, dx, T, g, ex, rs, xs = noh_setup(N, p0); o = [noh_errs(std(U, dx, T, g, wall, fix=f)[0][0], ex, rs, xs) for f in (0., 1.)]; V, d, p = new(U, dx, T, g, wall); o.append(noh_errs(V[0], ex, rs, xs))
            c = lambda i, f: ', '.join('FAIL' if q is None else f'{q[i]:{f}}' for q in o); say(f'{p0:.0e} | {N} | {c(0, ".2e")} | {c(1, ".3f")} | {c(2, "+.1e")} | {c(3, ".1e")} | {d["mink"]:.0e} | {d["drift"]:.0e}')

# ---------- ablations ----------
VAR = {'default': {}, 'tmax1': dict(tmax=1.), 'tmax1.1': dict(tmax=1.1), 'tmax1.25': dict(tmax=1.25), 'tmax1.5': dict(tmax=1.5), 'tmax2': dict(tmax=2.), 'tmax3': dict(tmax=3.),
       'koren tmax1 range': dict(ulim='koren', tmax=1., wide=1, mono=False), 'eno tmax2 uniform': dict(ulim='eno', tmax=2., mono=False), 'eno tmax2': dict(ulim='eno', tmax=2.), 'unlimited tmax2 uniform': dict(ulim='none', tmax=2., mono=False),
       'koren tmax2': dict(ulim='koren', tmax=2.), 'no release': dict(heat=False), 'cfl1.8': dict(cfl=1.8), 'cfl2.7': dict(cfl=2.7), 'cfl4.5': dict(cfl=4.5)}
def ablate(names, Ns='100,200,400'):
    say('variant | N | E1: sod, strong, collision, leblanc, noh(1e-6) | noh wall rho / exact | cold waves eps=1e-6, half caustic time, 6 seeds: worst max|A-1|, releases, theta/theta_max | worst min k/E')
    for nm in names.replace('_', ' ').split(';'):
        for N in map(int, Ns.split(',')):
            e = []; mk = 0; kw = VAR[nm]
            for q in ('sod', 'strong', 'collision', 'leblanc'): U, dx, T, g, ex, pt = riem_setup(q, N); V, d, p = new(U, dx, T, g, **kw); e.append(errs(V, p, ex, pt)[0] if d['ok'] else np.nan); mk = min(mk, d['mink'])
            U, dx, T, g, ex, rs, xs = noh_setup(N, 1e-6); V, d, p = new(U, dx, T, g, wall, **kw); o = noh_errs(V[0], ex, rs, xs) or (np.nan, np.nan); mk = min(mk, d['mink']); A = []; n = 0; tm = 0
            for sd in range(6): U, T, ex = cold_setup(sd, N, 1e-6, .5); V, d, p = new(U, 1/N, T, g, K.periodic, **kw); A.append(np.abs(p/V[0]**g*1e6-1).max()); n += d['released']; tm = max(tm, d['theta'])
            say(f'{nm} | {N} | '+' '.join(f'{x:.2e}' for x in e+[o[0]])+f' | {o[1]:.2f} | {max(A):.1e} {n} {tm:.2f} | {mk:.0e}')

if __name__ == '__main__':
    os.makedirs(os.path.join(H, 'results'), exist_ok=True); f, a = sys.argv[1], sys.argv[2:]; tag = '_'.join([f]+a[:1]) if f in ('shocks', 'ablate', 'coldwave') else f
    OUT = os.path.join(H, 'results', ''.join(c if c.isalnum() or c in '_-' else '-' for c in tag)+'.txt'); open(OUT, 'w').close(); globals()[f](*a)
