"""Independent reference: second-order Lagrangian Godunov scheme (moving zones, exact Riemann solver), zones graded in mass towards
the jump. Shares only the Riemann solver with telescope.py. Plane, cylindrical or spherical."""
import numpy as np
from numba import njit
from solver import exact_star
GX, GW = np.polynomial.legendre.leggauss(6)

@njit(cache=True)
def lag(x, dm, tau, u, E, g, d, T, cfl):
    """x: node positions, zone averages tau (specific volume), u, E (specific total energy). Quiet outer boundaries."""
    n = len(dm); t = 0.; fac = .01; k = 0; ps = np.empty(n+1); us = np.empty(n+1); sl = np.empty((3, n)); x = x.copy(); tau = tau.copy(); u = u.copy(); E = E.copy()
    p = (g-1)/tau*(E-.5*u*u); xn = x.copy()
    while t < T*(1-1e-14):
        s = 1e300
        for i in range(n): s = min(s, (x[i+1]-x[i])/np.sqrt(g*p[i]*tau[i]))
        for i in range(n):
            if u[i] > u[min(i+1, n-1)]: s = min(s, .5*(x[i+1]-x[i])/(u[i]-u[min(i+1, n-1)]))
        dt = min(cfl*fac*s, T-t); fac = min(1., fac*1.05)
        for q, v in ((0, tau), (1, u), (2, p)):
            sl[q, 0] = sl[q, n-1] = 0
            for i in range(1, n-1):
                a = v[i]-v[i-1]; b = v[i+1]-v[i]; sl[q, i] = 0.
                if a*b > 0:
                    sa = 2*a*dm[i]/(dm[i]+dm[i-1]); sb = 2*b*dm[i]/(dm[i]+dm[i+1]); w = (dm[i]+dm[i-1])/(dm[i-1]+2*dm[i]+dm[i+1])
                    c = (1-w)*sa+w*sb; sl[q, i] = np.sign(c)*min(abs(c), 2*abs(a), 2*abs(b))
        for i in range(1, n):
            f = np.empty((2, 3))
            for s_, j in ((0, i-1), (1, i)):                   # Hancock half step in mass coordinates, traced to the face
                sg = .5 if s_ == 0 else -.5; h = .5*dt/(dm[j]*1.); xm = .5*(x[j]+x[j+1]); A = xm**d
                r2 = g*p[j]/tau[j]; geo = .5*dt*d*u[j]/xm
                f[s_, 0] = tau[j]+sg*sl[0, j]+h*A*sl[1, j]+geo*tau[j]; f[s_, 1] = u[j]+sg*sl[1, j]-h*A*sl[2, j]; f[s_, 2] = p[j]+sg*sl[2, j]-h*A*r2*sl[1, j]-geo*g*p[j]
                if f[s_, 0] <= 0 or f[s_, 2] <= 0: f[s_, 0] = tau[j]; f[s_, 1] = u[j]; f[s_, 2] = p[j]
            ps[i], us[i] = exact_star(1/f[0, 0], f[0, 1], f[0, 2], 1/f[1, 0], f[1, 1], f[1, 2], g)
        ps[0], us[0], ps[n], us[n] = p[0], 0., p[n-1], 0.
        for i in range(n+1): xn[i] = x[i]+dt*us[i]
        for i in range(n):
            A0 = us[i]*0+(1. if d == 0 else (.5*(x[i]+xn[i]) if d == 1 else (x[i]**2+x[i]*xn[i]+xn[i]**2)/3)); A1 = 1. if d == 0 else (.5*(x[i+1]+xn[i+1]) if d == 1 else (x[i+1]**2+x[i+1]*xn[i+1]+xn[i+1]**2)/3)
            u[i] -= dt*.5*(A0+A1)*(ps[i+1]-ps[i])/dm[i]; E[i] -= dt*(A1*ps[i+1]*us[i+1]-A0*ps[i]*us[i])/dm[i]
            tau[i] = (xn[i+1]**(d+1)-xn[i]**(d+1))/((d+1)*dm[i]); p[i] = (g-1)/tau[i]*(E[i]-.5*u[i]**2)
        x[:] = xn; t += dt; k += 1
    return x, tau, u, p, k

def averages(f, xf, d):
    """Volume averages of conserved quantities of a primitive-variable function f(x) -> (rho, u, p)."""
    a, b = xf[:-1, None], xf[1:, None]; x = .5*(a+b)+.5*(b-a)*GX; w = GW*x**d; w = w/w.sum(1, keepdims=True); r, u, p = f(x); return lambda g: np.array([(w*r).sum(1), (w*r*u).sum(1), (w*(p/(g-1)+.5*r*u*u)).sum(1)])

def reference(left, right, dom, xj, T, g, d, m0, w0, ratio, hmax):
    """Zones: width m0 next to the jump on the dense side, w0 on the thin side, growing by `ratio` up to hmax."""
    def side(h, length):
        e = [0.]
        while e[-1] < length: e.append(e[-1]+h); h = min(h*ratio, hmax)
        e = np.array(e); return e*length/e[-1]
    a, b = side(m0, xj-dom[0]), side(w0, dom[1]-xj); xl, xr = xj-a[::-1], xj+b
    U = np.concatenate([averages(left, xl, d)(g), averages(right, xr, d)(g)], 1); x = np.concatenate([xl, xr[1:]]); vol = np.diff(x**(d+1))/(d+1); r = U[0]; dm = r*vol
    x, tau, u, p, k = lag(x, dm, 1/r, U[1]/r, U[2]/r, g, d, T, .45); return dict(x=x, r=1/tau, u=u, p=p, steps=k, contact=x[len(xl)-1], m=dm)

def p_front(xc, p, level):
    """Rightmost crossing of the pressure through `level`, linear in log p: the shock position used for problems without exact solution."""
    i = np.where(p > level)[0][-1]; f = np.log(p[i]/level)/np.log(p[i]/p[i+1]); return xc[i]+f*(xc[i+1]-xc[i])
