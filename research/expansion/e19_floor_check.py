"""E19. Numerical check of the entropy floor (NOTES, Theorem 3) for first-order Godunov. D = cells with at least half their mass from
the dense gas; m_R = thin gas in disturbed cells. Checks  sum_D(phi - rho) >= (H_k + m_R s_R - 2 m_R s_max)/gamma  with k = 64 steps.
usage: e19_floor_check.py M"""
import sys, numpy as np
from common import Problem; import solver as V
M = float(sys.argv[1]); q = Problem(M); g = q.g; Ns = [400, 1600, 6400]; U, x0 = q.initial(Ns[-1], pad=1.5)
def tot(U): r, p = U[0], (g-1)*(U[2]-.5*U[1]**2/U[0]); return r, p, np.log(p/r**g)
r, p, s = tot(U); h0 = (r*s).sum(); sR = s[-1]; V.march(U, x0, g, 0., np.array([1e9]), q.mid, .9, 0, 1, 1., 64); r, p, s = tot(U); H = (r*s).sum()-h0
U, x0 = q.initial(Ns[-1], pad=1.5); t = 0.
for N in Ns:
    o, c, W, t = V.march(U, x0, g, t, np.array([N*q.T]), q.mid, .9, 0, 1, 1., 10**9); r, p, s = tot(U); Y = U[3]/r; D = Y >= .5; dist = np.abs(U[1]) > 0
    mR = (r*(1-Y))[dist].sum(); lhs = (p**(1/g)-r)[D].sum(); rhs = (H+mR*sR-2*mR*s.max())/g
    print(f'M={M:g} N={N:5d} H_64={H:.4f} m_R={mR:.2e} s_max={s.max():.2f}: excess volume function of the dense gas {lhs:.4f} >= floor {rhs:.4f}: {lhs >= rhs}   shock error {o[0]/(q.S*N*q.T)-1:+.4f}')
