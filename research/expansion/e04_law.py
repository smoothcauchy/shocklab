"""E4. The late-time law. phi = p^(1/gamma) is a conserved density of smooth flow and of contacts, and the dense gas starts with
phi = rho. B = sum(phi - phi_exact) is therefore the excess entropy made by the scheme, in cells of initial dense gas. Once the
pressure has relaxed to p*, the excess occupies B/rho*_L cells and pushes the contact ahead by that much. Mass conservation of the thin gas moves the shock
by S/u* times as much, so the law predicts   error = B / (rho*_L u* T/dx) = (c*/u*) B / K.
usage: e04_law.py M Nmax recon solver"""
import sys, numpy as np
from common import Problem; import solver as V
M, Nmax, recon, sol = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); q = Problem(M); g = q.g
U, x0 = q.initial(Nmax); fac = .1; t = 0.; N = 12.5; sR = q.p**(1/g)/q.rr
print(f'M={M:g} recon={recon} solver={sol} N1={q.N1:.0f} c*/u*={q.cs/q.u:.4f}\n      N        K     B_left  err measured  err from law  err*K   law/measured')
while N <= Nmax*1.0001:
    out, cnt, W, t2 = V.march(U, x0, g, t, np.array([N*q.T]), q.mid, .9, recon, sol, fac, 10**9); t = t2; fac = min(1., fac*1.05**cnt[0])
    r, u, p, Y = U[0], W[1], W[2], U[3]/U[0]; r = np.where(W[0] > 0, W[0], U[0]); i1 = int(x0+out[0]-(.35*(q.S-q.u)*t))
    act = W[0, :i1] > 0; phi = np.where(act, np.abs(W[2, :i1])**(1/g), 1.); B = (phi-r[:i1]*Y[:i1]-r[:i1]*(1-Y[:i1])*sR).sum(); K = N/q.N1; e = out[0]/(q.S*t)-1
    print(f'{N:9.1f} {K:9.2e} {B:+.4f}   {e:+.4f}      {q.cs/q.u*B/K:+.4f}      {e*K:+.5f}   {q.cs/q.u*B/K/e:+.2f}', flush=True); N *= 2
