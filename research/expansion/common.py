"""Problem set-up shared by the experiments. Exact solutions come from the planning probe."""
import os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'probes'))
import core_np as P
G = 1.4

class Problem:
    """(rho,u,p) = (1,0,1) | (1e-M,0,1e-M). T = time at which the exact shock has moved 0.25."""
    def __init__(s, M, g=G):
        s.M, s.g, s.L, s.R = M, g, (1., 0., 1.), (10.**-M, 0., 10.**-M)
        s.p, s.u, s.w = P.waves(s.L, s.R, g); s.S = s.w['R'][1]; s.T = .25/s.S; s.rl, s.rr = s.w['L'][3], s.w['R'][3]
        s.tail = s.w['L'][2]; s.c0 = np.sqrt(g); s.cs = np.sqrt(g*s.p/s.rl); s.mid = np.sqrt(s.rr*s.R[0])
        s.N1 = 1/(s.rl*(s.u-s.tail)*s.T)       # cells per unit length at which the left star state holds one initial cell of mass
    def exact(s, xi): return P.sample(s.L, s.R, s.g, xi)
    def grid(s, Nmax, pad=1.35, n0=0.):
        """Cell-index grid big enough for time Nmax*T; the interface sits at index x0."""
        nl = int(1.15*s.c0*s.T*Nmax+8*Nmax**.5)+40; nr = int(pad*.25*Nmax)+40; return nl, nl+nr
    def initial(s, Nmax, t0=0., pad=1.35, tracers=True):
        nl, n = s.grid(Nmax, pad); xf = np.arange(n+1.)-nl
        if t0 > 0: U = P.cell_avg(s.L, s.R, s.g, xf, 0., t0)
        else: x = xf[:-1]+.5; U = P.cons(np.where(x < 0, np.array(s.L)[:, None], np.array(s.R)[:, None]), s.g)
        if tracers:
            x = xf[:-1]+.5; Y = np.clip(s.u*t0-xf[:-1], 0, 1); U = np.vstack([U, U[0]*Y, U[0]*x, P.prim(U, s.g)[2]**(1/s.g)])   # last row: p^(1/gamma)
        # Y: mass fraction of left gas (exact only for t0 = 0)
        return U, nl
