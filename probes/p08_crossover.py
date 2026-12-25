"""P8. Which scheme reaches a given error first? Arithmetic only.
If cost ~ k N^(d+1) and error ~ C N^-p, then time-to-error(PLM)/time-to-error(WENO) = r^((d+1)/p) / R,
with r = PLM error / WENO error and R = WENO cost / PLM cost, both at equal N. Above 1, WENO wins."""
for name, r, p in (('Sod (P1: r = 1/1.84, p = 0.9)', 1/1.84, .9), ('Shu-Osher, published r = 1.75', 1.75, 1.5), ('Shu-Osher, our N=1600 r = 1.33', 1.33, 1.5), ('Shu-Osher, our N=3200 r = 1.18', 1.18, 1.5)):
    for R in (2.5, 6.): print(f'{name:34s} cost ratio {R}: ' + '  '.join(f'{d}D {r**((d+1)/p)/R:5.2f}' for d in (1, 2, 3)))
