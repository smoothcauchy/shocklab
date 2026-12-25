"""Run the existing test drivers with scheme.py. usage: v2.py flow <boosted|patch|collide|contact|wave> Ns [key=value ..] | v2.py tubes names Ns"""
import sys, high as H, scheme as S, numpy as np
H.march = S.march
if sys.argv[1] == 'flow':
    import review_flows as F; kw = {k: float(v) for k, v in (q.split('=') for q in sys.argv[4:])}
    for N in map(int, sys.argv[3].split(',')): getattr(F, sys.argv[2])(N, 'interval', **kw)
else:
    import shocks as Q
    for n in sys.argv[2].split(','):
        for N in map(int, sys.argv[3].split(',')):
            o = Q.noh(N, 'interval', 'stage') if n == 'noh' else Q.tube(n, N, 'interval', 'stage'); print(f'{n:9s} N={N:4d}', 'FAILED' if o is None or not np.isfinite(o[0]) else ('L1 %.2e wall %.2f plateau %.3f' % o[:3] if n == 'noh' else 'E1 %.3e E_GR %.3e x_shock %+.2e' % o[:3]+' TV %.3f' % o[4])+f' entropy added {o[-2]:.1e} removed {o[-1]:.1e}', flush=True)
