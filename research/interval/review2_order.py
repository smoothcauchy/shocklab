"""Attack 6: why is scheme.py second order on smooth warm flow? Rebuilds S.rhs with one line changed at a time. usage: review2_order.py V Ns kinds [iso]
nolimit : sigma at faces not limited; nopbar : face pressure from top - K_kinetic without the clip to [ea, ea + 2 K_acoustic]; tol0 : C2 = 0
heat : K_acoustic replaced by the full second-order heat of the cell, Hessian of R^(g+1)/rho, which is >= 0 and includes entropy variation
rface : sigma at faces as (R at the face)/(rho at the face). R/rho of cell averages is a mass-weighted mean, not a cell average, so reconstructing it directly costs O(h^2)"""
import sys, inspect, review2_lib as L, scheme as S, numpy as np, jax
V = float(sys.argv[1]); g = 1.4; iso = len(sys.argv) > 4; T = .15
f = (lambda x: ((r := 1+.2*np.sin(2*np.pi*x)), V+.3*np.sin(2*np.pi*x+1), r**g, g)) if iso else (lambda x: (1+.2*np.sin(2*np.pi*x), V+.3*np.sin(2*np.pi*x+1), 1+.2*np.cos(2*np.pi*x), g))
src = inspect.getsource(S.rhs); clip = "(g-1)*jnp.clip(top-kin, ea, ea+2*near_max(ac))"; lim = "limited(sg), limited(bank)"; assert clip in src and lim in src; orig = S.rhs; bsrc = inspect.getsource(S.budget); borig = S.budget; ac = '.5*variance(pa)/(g*near_max(pa))'; assert ac in bsrc
hess = '(lambda dR, dr: (g*(g+1)*R**(g-1)/r*dR**2-2*(g+1)*R**g/r**2*dR*dr+2*R**(g+1)/r**3*dr**2)/(24*(g-1)))(.5*(right(R)-left(R)), .5*(right(r)-left(r)))'
def use(kind):
    s = src.replace(clip, "(g-1)*(top-kin)") if 'nopbar' in kind else src; s = s.replace(lim, "f(sg), limited(bank)") if 'nolimit' in kind else s; s = s.replace(lim, "f(A[3])/rf, f(bank)") if 'rface' in kind else s; S.C2 = 0. if 'tol0' in kind else 1.
    if 'heat' in kind: exec(bsrc.replace(ac, hess), S.__dict__)
    else: S.budget = borig
    if s == src: S.rhs = orig
    else: exec(s, S.__dict__)
    jax.clear_caches()
run = lambda N, m: np.asarray(L.solve(L.averages(f, N), 1/N, g, T, .5, L.periodic, m)[0]); F = run(1600, 'cons'); Ns = [int(v) for v in sys.argv[2].split(',')]
for kind in sys.argv[3].split(','):
    use(kind); e = [np.mean(abs(run(N, 'cons' if kind == 'cons' else 'new')[0]-F[0].reshape(N, -1).mean(1))) for N in Ns]; print(f'{"isentropic" if iso else "varying entropy"} V={V:g} {kind:15s} L1(rho)', ' '.join('%.2e' % v for v in e), ' orders', ' '.join('%.2f' % v for v in np.log2(np.array(e[:-1])/np.array(e[1:]))), flush=True)
