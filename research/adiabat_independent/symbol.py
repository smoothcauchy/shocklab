"""Linearised analysis behind Proposition 7. Advection w_t + w_x = 0 with cell values (w, k), where face value = w + theta*phi,
phi = third-order parabola on a fixed stencil and theta = sqrt(k/q(phi)). Linearise about w = x (h = 1, theta = 1).
Prints the largest growth rate of the 2x2 semi-discrete symbol, the decay rate of the spurious mode, and the SSPRK3 radius."""
import numpy as np
# face deviation * 6 (right face, left face) in terms of the differences w_{-1}-w_{-2}, w_0-w_{-1}, w_1-w_0, w_2-w_1
D = {'left': ((-2, 5, 0, 0), (1, -4, 0, 0)), 'centre': ((0, 1, 2, 0), (0, -2, -1, 0)), 'right': ((0, 0, 4, -1), (0, 0, -5, 2))}
def symbol(z, name):
    """2x2 symbol for (v, t): v = perturbation of w, t = perturbation of theta."""
    s = np.exp(1j*z); phi, phm = (sum(c*(s**(j-1)-s**(j-2)) for j, c in enumerate(C))/6 for C in D[name])
    # base: phi+ = 1/2, phi- = -1/2, mid = 0. k = th^2 q, q = (phi+^2/6 + phi-^2/6 + 2/3 mid^2)/2 -> dq = (phi - phm)/12, q0 = 1/24
    fv, ft = 1+phi, .5                                          # face value perturbation from v and from t
    vdot = np.array([-(1-1/s)*fv, -(1-1/s)*ft])
    # dk/dt = -[ (f_i - w_i)^2/2 - (f_{i-1} - w_i)^2/2 ]; base f_i - w_i = 1/2, f_{i-1} - w_i = -1/2
    kd = np.array([-(.5*phi+.5*(fv/s-1)), -(.5*ft+.5*ft/s)])
    # k' = q0*2 t + dq  ->  tdot = (kdot - dq[vdot])/(2 q0)
    dq = (phi-phm)/12; tdot = (kd-dq*vdot)/(1/12); return np.array([vdot, tdot])
if __name__ == '__main__':
    zz = np.linspace(-np.pi, np.pi, 4001); R = lambda L: 1+L+L**2/2+L**3/6
    print('stencil | max growth rate | slowest decay of the spurious mode | SSPRK3 spectral radius at Courant 1/6, 1/3, 0.4 | phase+damping error order')
    for n in D:
        ev = np.array([np.linalg.eigvals(symbol(z, n)) for z in zz]); spur = np.array([e[np.argmax(abs(e+1j*z))] for e, z in zip(ev, zz)])
        z = np.array([.1, .05]); err = [min(abs(np.linalg.eigvals(symbol(q, n))+1j*q)) for q in z]
        print(f'{n:6s} | {ev.real.max():+.2e} | {-spur.real.max():.3f} | '+' '.join(f'{abs(R(c*ev)).max():.6f}' for c in (1/6, 1/3, .4))+f' | {np.log2(err[0]/err[1])-1:.2f}')
