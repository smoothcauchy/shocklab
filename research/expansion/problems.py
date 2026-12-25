"""Expansions that are not Riemann problems. Each returns left(x), right(x) -> (rho, u, p), the geometry d and the stopping time."""
import numpy as np
from common import Problem
def make(name, M):
    q = Problem(M); e = 10.**-M; full = np.full_like
    if name == 'gradient':     # density varies on both sides, pressure uniform on each: at rest except for the jump
        return (lambda x: (1+.5*np.sin(10*np.pi*x), 0*x, full(x, 1.))), (lambda x: (e*10**(4*(x-.5)), 0*x, full(x, e))), 0, 1.15*q.T
    if name == 'waves':        # the dense gas is already moving and unevenly compressed, so nothing around the jump is at rest
        b = lambda x: (2*x)**4
        return (lambda x: (1+.3*b(x)*np.cos(8*np.pi*x), .5*b(x)*np.sin(6*np.pi*x+.6), 1+.4*b(x)*np.sin(9*np.pi*x))), (lambda x: (e*10**(2*(x-.5)), 0*x, full(x, e))), 0, .95*q.T
    if name in ('sphere', 'cylinder'):
        return (lambda x: (full(x, 1.), 0*x, full(x, 1.))), (lambda x: (full(x, e), 0*x, full(x, e))), 2 if name == 'sphere' else 1, 1.25*q.T
    raise ValueError(name)
def jump(name, M):
    """States on the two sides of the jump at x = 0.5."""
    l, r, d, T = make(name, M); a = np.array([.5]); return tuple(float(v[0]) for v in l(a)), tuple(float(v[0]) for v in r(a)), d, T
