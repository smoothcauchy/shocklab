"""telescope.slope uses the fourth-order formula only where five neighbouring cell widths are equal bit for bit. Widths are differences of face
positions, so on a uniform mesh of [0, 1] rounding decides which formula each cell gets. Here the same runs are repeated on the domain [0, N],
where dx = 1 and every width is exact, and mirrored (thin gas on the left); an unbiased scheme gives the same number four times."""
import numpy as np, telescope as T, review_scheme as R
g = 1.4; A, B = (1., 0., 1.), (1e-6, 0., 1e-6); S, rs, _, _ = R.front(A, B, g); mid = (rs*1e-6)**.5; c0 = g**.5; Ns = (400, 800, 1600, 3200, 6400)
def share(xf): h = np.diff(xf); e = h[1:] == h[:-1]; return 100*np.mean(e[:-3] & e[1:-2] & e[2:-1] & e[3:])
def run(N, L, size, flip, n0=16):
    a, b = (B, A) if flip else (A, B); U, xf, I = T.run(R.riemann_data(a, b, size/2, g), (0., size), N, size/2, .25*size/S, g, L=L, n0=n0, amax=c0); x = .5*(xf[1:]+xf[:-1])/size; r = U[0]
    if flip: x, r = 1-x[::-1], r[::-1]
    return 100*((R.locate(r, x, mid)-.5)/.25-1)
print('share of cells of the uniform mesh of [0, 1] that get the fourth-order slope: '+' '.join(f'N={N}: {share(np.arange(N+1)*(1/N)):.0f}%' for N in Ns))
for L, n0 in ((0, 16), (12, 8), (12, 16)):
    for size, name in ((1., 'domain [0, 1]'), (0., 'domain [0, N]')):
        for flip in (False, True): e = [run(N, L, size or float(N), flip, n0) for N in Ns]; print(f'L={L:2d} n0={n0:2d} {name} {"mirrored" if flip else "as given":9s}'+' '.join(f'{v:+9.4f}' for v in e)+f'   falls every time: {bool((np.diff(np.abs(e)) < 0).all())}', flush=True)
