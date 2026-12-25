"""Attack 2: long runs. Follows entropy, bank and energy after shocks have formed, in periodic boxes, and compares with the Lagrangian reference where it applies.
usage: review2_long.py sine p0 N modes [V] | burst N modes"""
import sys, review2_lib as L, scheme as S, numpy as np, jax.numpy as jnp
g = 5/3
def state(A, mode, gh): 
    b = [np.asarray(z)[L.NG:-L.NG] for z in S.budget(gh(A, 0.), g)]; p = L.pressure(A, g, mode, gh); r, v, top, pa, ea, kin, ac, w = b; return r, v, p, top, top-ea-kin-ac, w
if sys.argv[1] == 'sine':
    import lagref; p0, N, modes = float(sys.argv[2]), int(sys.argv[3]), sys.argv[4].split('+'); V = float(sys.argv[5]) if len(sys.argv) > 5 else 0.
    for mode in modes:
        A = L.averages(lambda x: (1., V+np.sin(2*np.pi*x), p0, g), N); t = 0.
        for T in (.12, .3, .5, 1., 2., 4.):
            A, st, ex, _ = L.solve(A, 1/N, g, T-t, .5, L.periodic, mode); t = T; r, v, p, top, bk, w = state(A, mode, L.periodic); s = p/r**g/p0; 
            print(f'sine p0={p0:.0e} V={V:g} N={N} {mode:5s} t={T:4.2f}: S/S0 min {s.min():.3g} median {np.median(s):.3g} max {s.max():.3g} | cells still at S0 {np.mean(s < 1.01):.2f} | thermal {p.mean()/(g-1):.4e} banked (X-K) {bk.mean():+.2e} [{(bk/w).min():+.2f}, {(bk/w).max():+.2f}] widths, kinetic {(.5*r*(v-V)**2).mean():.3e} | min top {top.min():.1e} | u range {np.ptp(v):.3f}', flush=True)
        if V == 0 and len(modes) and mode == modes[-1]:
            for T in (.5, 1., 2.):
                r, p, en = lagref.cell_means(2000, p0, N, T=T); s = p/r**g/p0; print(f'   Lagrangian t={T}: thermal {p.mean()/(g-1):.4e}, S/S0 of cell means min {s.min():.3g} median {np.median(s):.3g} max {s.max():.3g}, cells still at S0 {np.mean(s < 1.01):.2f}', flush=True)
