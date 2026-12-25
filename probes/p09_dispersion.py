"""P9. Can an empirical dispersion relation (EDR) catch an over-sharpened limiter cheaply?
Method of Pirozzoli (2006), as used by Zhao et al. (2019): apply the scheme to one sine wave of reduced wavenumber phi and read
the modified wavenumber Phi from the same Fourier mode. Im(Phi) > 0 means the scheme amplifies the wave: anti-diffusion.
Semi-discrete upwind advection with the PLM slopes of core_jax, averaged over 64 phase shifts. Superbee is the known offender."""
import jax; jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp, numpy as np, core_jax as J
N = 256

def superbee(v):
    l = v[1:-1]-v[:-2]; r = v[2:]-v[1:-1]; s = jnp.sign(l)*(l*r > 0); a, b = jnp.abs(l), jnp.abs(r)
    return s*jnp.maximum(jnp.minimum(2*a, b), jnp.minimum(a, 2*b))

def edr(slope, ghosts, modes):
    x = np.arange(N); out = []
    for n in modes:
        phi = 2*np.pi*n/N; acc = 0
        for shift in np.linspace(0, 2*np.pi/n if n else 0, 64, endpoint=False):
            v = np.sin(phi*x+shift*n); w = jnp.asarray(np.concatenate([v[-ghosts:], v, v[:ghosts]])); d = slope(w)
            k = (w.size-d.size)//2; face = (w[k:-k]+.5*d)[:-1]  # right face of cells -1 .. N-1
            dv = np.asarray(face[1:]-face[:-1]); acc += np.vdot(np.exp(1j*phi*x), dv)/np.vdot(np.exp(1j*phi*x), v)
        out.append(acc/64/1j)
    return np.array(out)

def plm(th, k4):
    # core_jax.slopes needs a leading axis and two extra ghosts on each side
    return lambda w: J.slopes(w[None], (th, k4))[0]

modes = np.arange(1, 82); phi = 2*np.pi*modes/N; at = [np.argmin(abs(phi-q)) for q in (.025, .1, .2, .3, .42)]
cases = {'PLM default (2, 1)': (plm(2., 1.), 3, 1.), 'PLM tuned on Sod (2.3, 1.4)': (plm(2.3, 1.4), 3, 1.4), 'PLM tuned on Lax (2.6, 1.6)': (plm(2.6, 1.6), 3, 1.6), 'superbee': (superbee, 2, None)}
print(f'N={N}, phi from {phi[0]:.3f} to {phi[-1]:.2f}. Im(Phi) > 0 is anti-diffusive. Columns at phi =', ', '.join(f'{phi[i]:.3f}' for i in at))
for name, (s, gh, k4) in cases.items():
    P = edr(s, gh, modes).imag; i = int(np.argmax(P)); bad = phi[P > 0]
    print(f'{name:28s}', ' '.join(f'{P[j]:+.1e}' for j in at), '| anti-diffusive for', f'phi {bad[0]:.3f} to {bad[-1]:.2f}, peak {P[i]:+.1e} at {phi[i]:.2f}' if bad.size else 'no phi')
    if k4: print(f'{"  linear theory":28s}', ' '.join(f'{-phi[j]**4*(3-2*k4)/24:+.1e}' for j in at), '  = -phi^4 (3 - 2 k4) / 24, positive when k4 > 1.5')
