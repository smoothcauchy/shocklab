"""Conservative Euler scheme with a sub-cell energy budget. 1D, ideal gas, JAX float64. Research code, not for the package.

Cell variables U = (rho, m, E, S) with S = p^(1/g). rho, m, E change only through fluxes. S/rho is constant on an adiabat.
    k(U) = E - m^2/(2 rho) - S^g/(g-1)        energy in the cell that the four averages do not explain
One forward-Euler stage:
  1. profile: three nodes per cell (Simpson weights 1/6, 2/3, 1/6). Koren slopes for rho and S. for u the *shape* is a parabola
     clipped to the monotonicity-preserving (MP) interval, and its *amplitude* theta is fixed by k, so that the nodes carry
     exactly the energy E whenever theta <= theta_max, the largest value <= tmax that keeps both faces in the MP interval
  2. flux: Suliciu relaxation solver with Bouchut's speeds, evaluated on the end nodes; S is upwinded with the mass flux
  3. release: energy that no admissible profile can hold (theta would exceed theta_max) becomes heat, i.e. S rises
Time stepping is SSPRK3. See NOTES.md for what is proved. Ablations: ulim, tmax, mono, wide (see `run`).
"""
import jax; jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from functools import partial
W3 = (1/6, 2/3, 1/6); TINY = 1e-300; ROUND = 4e-16

def eint(S, g): return S**g/(g-1)
def budget(U, g): return U[2]-.5*U[1]**2/U[0]-eint(U[3], g)

def riemann(L, R, g):
    """L, R = (rho, u, S). Returns the (rho, m, E) flux, leftward and rightward signal speeds (>= 0) and the star states."""
    rl, ul, Sl = L; rr, ur, Sr = R; pl, pr = Sl**g, Sr**g; al, ar = jnp.sqrt(g*pl/rl), jnp.sqrt(g*pr/rr); a = .5*(g+1); du = ul-ur
    pos = lambda x: jnp.maximum(x, 0.)
    A = al+a*pos((pr-pl)/(rr*ar+TINY)+du); B = ar+a*pos((pl-pr)/(rl*A+TINY)+du)
    D = ar+a*pos((pl-pr)/(rl*al+TINY)+du); C = al+a*pos((pr-pl)/(rr*D+TINY)+du)
    up = pr >= pl; Cl = jnp.where(up, A, C); Cr = jnp.where(up, B, D); cl, cr = rl*Cl+TINY, rr*Cr+TINY; s = cl+cr
    us = (cl*ul+cr*ur+pl-pr)/s; ps = (cr*pl+cl*pr+cl*cr*du)/s; rls = 1/(1/rl+(us-ul)/cl); rrs = 1/(1/rr+(ur-us)/cr)
    El, Er = eint(Sl, g)/rl, eint(Sr, g)/rr; els, ers = El+(ps*ps-pl*pl)/(2*cl*cl), Er+(ps*ps-pr*pr)/(2*cr*cr)
    s1, s3 = ul-Cl, ur+Cr; F = lambda r, u, e, p: jnp.stack([r*u, r*u*u+p, (r*(e+.5*u*u)+p)*u])
    out = jnp.where(s1 >= 0, F(rl, ul, El, pl), jnp.where(us >= 0, F(rls, us, els, ps), jnp.where(s3 > 0, F(rrs, us, ers, ps), F(rr, ur, Er, pr))))
    return out, pos(-s1), pos(s3), (rls, els, rrs, ers)

def koren(dm, dp):
    """Limited third-order deviations of the right and left face values from the cell mean."""
    def mm(a, b, c):
        lo = jnp.minimum(jnp.minimum(jnp.abs(a), jnp.abs(b)), jnp.abs(c)); return jnp.where((a > 0) & (c > 0), lo, jnp.where((a < 0) & (c < 0), -lo, 0.))
    return .5*mm(2*dm, (dm+2*dp)/3, 2*dp), -.5*mm(2*dp, (dp+2*dm)/3, 2*dm)

def eno3(q):
    """Third-order ENO deviations (right, left) from the mean, for the cells two away from each end of q."""
    a, b, c, d, e = q[:-4], q[1:-3], q[2:-2], q[3:-1], q[4:]; s = [jnp.abs(a-2*b+c), jnp.abs(b-2*c+d), jnp.abs(c-2*d+e)]
    i0 = (s[0] < s[1]) & (s[0] <= s[2]); i2 = (s[2] < s[1]) & (s[2] < s[0]); pick = lambda v: jnp.where(i0, v[0], jnp.where(i2, v[2], v[1]))
    A, B, C, D = b-a, c-b, d-c, e-d                              # written with differences: exact zero for constant data
    return pick([(5*B-2*A)/6, (B+2*C)/6, (4*C-D)/6]), pick([(A-4*B)/6, -(2*B+C)/6, (2*D-5*C)/6])

def mp_interval(q):
    """Suresh-Huynh (1997) monotonicity-preserving interval (alpha = 4, beta = 4/3) for the right face, as deviations from the mean.
    It contains 0, stops at the neighbouring mean next to a flat state, and opens up at a smooth extremum. Same cells as eno3."""
    b, c, d, e = q[1:-3], q[2:-2], q[3:-1], q[4:]; a = q[:-4]; mn, mx = jnp.minimum, jnp.maximum
    dm, d0, dp = a-2*b+c, b-2*c+d, c-2*d+e; B, C = c-b, d-c
    def m4(x, y):
        s = jnp.stack([4*x-y, 4*y-x, x, y]); return jnp.where((s > 0).all(0), s.min(0), jnp.where((s < 0).all(0), s.max(0), 0.))
    md = .5*C-.5*m4(d0, dp); lc = .5*B+4/3*m4(dm, d0); ul = 4*B
    return mx(mn(mn(0., C), md), mn(mn(0., ul), lc)), mn(mx(mx(0., C), md), mx(mx(0., ul), lc))

def profile(P, g, ulim='mp', tmax=1.5, first=False, mono=True):
    """Node states from cells with 2 ghosts. Returns left and right nodes (rho, u, S), leftover energy per mass, theta/theta_max, capacity."""
    r, m, E, S = P; u = m/r; c = slice(2, -2); d = lambda q: (q[2:-2]-q[1:-3], q[3:-1]-q[2:-2]); r0, u0, S0 = r[c], u[c], S[c]
    k = jnp.maximum(budget(P, g), 0.)[c]; eps = ROUND*jnp.abs(E[c]); z = 0. if first else 1.; nodes = lambda a, b: (z*b, -z*(a+b)/4, z*a)
    dm, dp = d(u); cen = ((dm+2*dp)/6, -(2*dm+dp)/6)
    (ar, br), (al, bl) = mp_interval(u), tuple(v[::-1] for v in mp_interval(u[::-1]))
    V = nodes(*((jnp.clip(cen[0], ar, br), jnp.clip(cen[1], al, bl)) if ulim == 'mp' else eno3(u) if ulim == 'eno' else koren(dm, dp) if ulim == 'koren' else cen))
    R, T = nodes(*koren(*d(r))), nodes(*koren(*d(S)))
    # thermal part first: rho and S share one factor te, so S/rho = const and S = const both survive exactly
    qe = lambda t: jnp.maximum(sum(w*eint(S0+t*v, g) for w, v in zip(W3, T))-eint(S0, g), 0.)
    q1 = qe(1.); x = jnp.minimum(k/jnp.where(q1 > 0, q1, 1.), 1.); rt = jnp.sqrt(x); te = jnp.where(q1 <= k+eps, 1., jnp.where(qe(rt) <= k, rt, x))
    q1 = qe(te); kk = jnp.maximum(k-q1, 0.); R, T = tuple(te*v for v in R), tuple(te*v for v in T)      # q1 first: qe reads T
    off = sum(w*a*v for w, a, v in zip(W3, R, V))/r0; V = tuple(v-off for v in V)            # node momenta average to m exactly
    qk = .5*sum(w*(r0+a)*v*v for w, a, v in zip(W3, R, V)); th = jnp.sqrt(kk/jnp.where(qk > 0, qk, 1.))*(qk > 0)
    lim = lambda v, a, b: jnp.where(v > 0, b, -a)/jnp.where(v == 0, 1., jnp.abs(v))     # largest amplitude that keeps a face in [a, b]
    tm = jnp.minimum(tmax, jnp.minimum(jnp.where(V[2] == 0, tmax, lim(V[2], ar, br)), jnp.where(V[0] == 0, tmax, lim(V[0], al, bl)))) if mono else tmax
    t = jnp.minimum(th, tm); rem = jnp.maximum(kk-t*t*qk, 0.)/r0
    lo, hi = (jnp.stack([r0+R[j], u0+t*V[j], S0+T[j]]) for j in (0, 2)); return lo, hi, rem, jnp.where(kk > 1e3*eps, th/tm, 0.), tm**2*qk+q1

def euler(U, dtdx, g, bc, **kw):
    """Forward-Euler stage without release. Returns new U, all fluxes, the largest dt/dx covered by the theorem, theta."""
    lo, hi, rem, th, _ = profile(bc(U, 3), g, **kw); F, sl, sr, _ = riemann(hi[:, :-1], lo[:, 1:], g); f = F[0]; up = f >= 0
    F = F.at[2].add(f*jnp.where(up, rem[:-1], rem[1:])); G = jnp.vstack([F, f*jnp.where(up, hi[2, :-1]/hi[0, :-1], lo[2, 1:]/lo[0, 1:])])
    _, il, ir, _ = riemann(lo, hi, g); big = jnp.maximum(jnp.max(sl[1:]+ir[1:-1]), jnp.max(sr[:-1]+il[1:-1]))   # interior problem: CFL only
    return U-dtdx*(G[:, 1:]-G[:, :-1]), G, (1/jnp.max(sl[1:]+sr[:-1]) if kw.get('first') else 1/6/big), th[1:-1]

def range_bound(P, g, n):
    """Ablation: most energy hidden by any profile whose u and S stay within the largest neighbour difference (n ghosts)."""
    r, m, E, S = P; N = P.shape[1]-2*n; c = slice(n, n+N); u = m/r; S0 = S[c]
    D = lambda q: jnp.max(jnp.stack([jnp.abs(q[n+j:n+j+N]-q[c]) for j in range(-n, n+1) if j]), 0); dS = D(S)
    return .5*r[c]*D(u)**2+jnp.maximum(.5*(eint(S0+dS, g)+eint(jnp.maximum(S0-dS, 0), g))-eint(S0, g), 0)

def release(U, g, bc, wide=0, **kw):
    x = budget(U, g)-(range_bound(bc(U, wide), g, wide) if wide else profile(bc(U, 2), g, **kw)[4]); hot = x > ROUND*jnp.abs(U[2])
    Sn = ((g-1)*(eint(U[3], g)+jnp.where(hot, x, 0.)))**(1/g); return U.at[3].set(jnp.where(hot, jnp.maximum(Sn, U[3]), U[3])), hot

# ghost cells: bc(U, n, t) returns U with n extra cells on each side
def outflow(U, n, t=0.): return jnp.concatenate([jnp.repeat(U[:, :1], n, 1), U, jnp.repeat(U[:, -1:], n, 1)], 1)
def periodic(U, n, t=0.): return jnp.concatenate([U[:, -n:], U, U[:, :n]], 1)

@partial(jax.jit, static_argnames=('bc', 'heat', 'wide', 'maxit', 'ulim', 'tmax', 'first', 'mono'))
def _march(U, dx, T, g, bc, cfl, heat, wide, maxit, ulim, tmax, first, mono):
    kw = dict(ulim=ulim, tmax=tmax, first=first, mono=mono); o = jnp.asarray(0.)
    def stage(U0, a, V, t, tn, dt, st):
        """a*U0 + (1-a)*Euler(V), then release at time tn."""
        mk, nc, hm, thm, ov = st; X, G, lim, th = euler(V, dt/dx, g, partial(bc, t=t), **kw); X = a*U0+(1-a)*X; mk = jnp.minimum(mk, jnp.min(budget(X, g)/X[2]))
        if heat: Y, hot = release(X, g, partial(bc, t=tn), wide, **kw); nc = nc+hot.sum(); hm = jnp.maximum(hm, jnp.max(Y[3]/X[3])-1); X = Y
        return X, G[:3, 0]-G[:3, -1], (mk, nc, hm, jnp.maximum(thm, jnp.max(th)), jnp.maximum(ov, dt/dx/lim))
    def body(s):
        U, t, it, B, st = s; lim = euler(U, 0., g, partial(bc, t=t), **kw)[2]; dt = jnp.minimum(cfl*lim*dx*jnp.where(it < 5, .2, 1.), T-t)
        a, b1, st = stage(U, 0., U, t, t+dt, dt, st); c, b2, st = stage(U, .75, a, t+dt, t+.5*dt, dt, st); V, b3, st = stage(U, 1/3, c, t+.5*dt, t+dt, dt, st)
        return V, t+dt, it+1, B+dt*(b1/6+b2/6+2/3*b3), st
    go = lambda s: (s[1] < T*(1-1e-13)) & (s[2] < maxit) & jnp.isfinite(s[0]).all()
    return jax.lax.while_loop(go, body, (U, o, 0, jnp.zeros(3), (o, 0, o, o, o)))

def run(U, dx, T, g, bc=outflow, cfl=.9, heat=True, wide=0, maxit=10**7, ulim='mp', tmax=1.5, first=False, mono=True):
    """Integrate to time T. cfl=1 is the largest step the positivity theorem covers (Courant number about 1/6).
    The limit is evaluated at the first stage; `cfl` in the diagnostics is the largest dt/limit met at any stage and must stay <= 1.

    mink: most negative k/E met before release. released: cell-stages in which heat was released. jump: largest single relative
    rise of S by release. theta: largest theta/theta_max met at the start of a stage (release acts above 1). drift: conservation error after boundary fluxes, relative."""
    U = jnp.asarray(U); V, t, it, B, (mk, nc, hm, thm, ov) = _march(U, dx, T, g, bc, cfl, heat, wide, maxit, ulim, tmax, first, mono)
    dr = jnp.abs((V[:3]-U[:3]).sum(1)*dx-B)/(jnp.abs(U[:3]).sum(1)*dx+jnp.abs(V[:3]).sum(1)*dx+TINY)
    return V, dict(steps=int(it), mink=float(mk), released=int(nc), jump=float(hm), theta=float(thm), cfl=float(ov), drift=float(dr.max()), ok=bool(float(t) >= T*(1-1e-12)))
