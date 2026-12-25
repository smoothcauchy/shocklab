"""Gate 1: fresh numbers for every criterion in PLAN.md, plus the ungated items. usage: gate1.py > gate1.txt"""
import sys, jax, numpy as np; jax.config.update("jax_enable_x64", True); sys.path.insert(0, "tests")
import jax.numpy as jnp
from solver_api import march, solve
from shocklab.exact.riemann import sample
from shocklab.metrics import E1, E_GR
from shocklab.problems import PROBLEMS
import shocklab.march as M
from shocklab.schemes import SCHEMES, default_params

print("device", jax.devices()[0].device_kind, "JAX", jax.__version__); ref = np.load("tests/reference/shu_osher.npz"); worst = 0.
on = lambda r, n: ref[r].reshape(n, -1).mean(1)
SOD = {"plm": (8.22e-3, 4.48e-3, 2.62e-3), "weno5": (1.58e-2, 8.24e-3, 4.47e-3)}; SO = {"plm": (1.858e-2, 1.837e-2, 1.669e-2, 7.018e-3, 2.423e-3), "weno5": (2.104e-2, 1.959e-2, 1.626e-2, 4.001e-3, 1.358e-3)}
drift = lambda U, V, dx: np.max(abs((np.asarray(V)-U).sum(1)*dx)/np.maximum(abs(U).sum(1)*dx, 1.))
p = PROBLEMS["sod"]
for s in SOD:
    for n, v in zip((100, 200, 400), SOD[s]):
        o, f = solve(s, "sod", n); U = np.asarray(o.U); e = E_GR(U[0], p.point(.5*(f[1:]+f[:-1]), p.t_end)[0]); print(f"sod {s} N={n} E_GR {e:.3e} published {v:.2e} {100*(e/v-1):+.1f}% (limit 10) | E1 {E1(U[0], p.exact(f, p.t_end)[0]):.3e}", flush=True)
for s in SO:
    for n, v in zip((200, 400, 800, 1600, 3200), SO[s]):
        o, f = solve(s, "shu_osher", n); r = np.asarray(o.U)[0]; e = [E_GR(r, on(k, n)) for k in ("muscl", "weno")]; print(f"shu-osher {s} N={n} E_GR {e[0]:.3e} / {e[1]:.3e} (two references) published {v:.3e} {100*(e[0]/v-1):+.1f}% / {100*(e[1]/v-1):+.1f}%", "(limit 10)" if n < 1000 else "(reported, not gated)", flush=True)
w = PROBLEMS["entropy_wave"]
for s, Ns in (("plm", (32, 64, 128, 256, 512)), ("weno5", (32, 64, 128, 256))):
    e = []
    for n in Ns:
        f = w.faces(n)
        if s == "plm": U = w.initial(f); ex = w.exact(f, w.t_end); cfl = None   # cell averages
        else: x = .5*(f[1:]+f[:-1]); g = w.gamma; q = lambda t: np.stack([(r := 1+.2*np.sin(2*np.pi*(x-t))), r, 1/(g-1)+.5*r]); U, ex = q(0.), q(w.t_end); cfl = .6*(32/n)**(2/3)   # point values, dt ~ dx^(5/3)
        o = march(s, U, f[1]-f[0], w.t_end, w.gamma, bc="periodic", cfl=cfl); e.append(np.mean(abs(np.asarray(o.U)[0]-ex[0]))); d = drift(U, o.U, f[1]-f[0]); worst = max(worst, d)
    k = np.log2(np.array(e[:-1])/np.array(e[1:])); print(f"order {s}", " ".join(f"{v:.2f}" for v in k), f"min {k.min():.2f} (limit {1.9 if s == 'plm' else 4.8})", flush=True)
b = PROBLEMS["blast_wave"] if "blast_wave" in PROBLEMS else PROBLEMS["blast"]
for s in SOD:
    o, f = solve(s, b, 400); U = b.initial(f); V = np.asarray(o.U); d = max(abs((V[i]-U[i]).sum()/U[i].sum()) for i in (0, 2)); worst = max(worst, d); print(f"blast wave {s} N=400 ok={bool(o.ok)} max density {V[0].max():.3f} mass/energy drift {d:.1e}", flush=True)
    o, f = solve(s, "sod", 400); U = p.initial(f); V = np.asarray(o.U); d = abs((V-U).sum(1)*(f[1]-f[0])-np.array([0, .9*p.t_end, 0])).max(); worst = max(worst, d); print(f"sod {s} N=400 drift with boundary pressure {d:.1e}")
for s in SOD:   # closed boxes, where no assumption about boundary fluxes is needed. Walls: mass and energy. Periodic: all three.
    for q, n in ((p, 100), (p, 200), (p, 400), (PROBLEMS["shu_osher"], 200), (PROBLEMS["shu_osher"], 800)):
        f = q.faces(n); U = np.asarray(q.initial(f)); d = []
        for bc, comp in (("reflect", (0, 2)), ("periodic", (0, 1, 2))): V = np.asarray(march(s, U, f[1]-f[0], q.t_end, q.gamma, bc=bc).U); d.append(max(abs((V[i]-U[i]).sum())/max(abs(U[i]).sum(), abs(U[0]).sum()) for i in comp))
        worst = max(worst, *d); print(f"closed box {q.name} {s} N={n} drift walls {d[0]:.1e} periodic {d[1]:.1e}", flush=True)
print(f"largest conservation drift {worst:.1e} (limit 1e-12)")
L, R = (.1261192, 8.9047029, 782.92899), (6.591492, 2.2654207, 3.1544874); g = 1.4; T = .0039; cons = lambda W: np.stack([W[0], W[0]*W[1], W[2]/(g-1)+.5*W[0]*W[1]**2])
for n in (100, 200, 400, 800):
    x = (np.arange(n)+.5)/n; U = cons(np.where(x < .5, np.array(L)[:, None], np.array(R)[:, None])); ex = sample(L, R, g, (x-.5)/T)[0]; o = {s: march(s, U, 1/n, T, g) for s in SOD}
    print(f"peak (reported, not gated) N={n}", " ".join(f"{s} E_GR {E_GR(np.asarray(v.U)[0], ex):.3f} ok={bool(v.ok)} steps {int(v.steps)}" for s, v in o.items()))
