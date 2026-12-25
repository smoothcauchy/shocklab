"""Do the results survive a corrected HLLC? The linearised star pressure in scheme.hllc makes the outer waves cross when two streams collide (found on 2026-12-24).
Runs a script of this folder with the wave speeds of Batten et al. 1997 instead. usage: recheck_speeds.py <old|new> script.py [its arguments]"""
import runpy, sys
import jax.numpy as jnp
import scheme as S

def hllc(WL, WR, g):
    (rl, ul, pl), (rr, ur, pr) = WL, WR; cl, cr = jnp.sqrt(g*pl/rl), jnp.sqrt(g*pr/rr); a, b = jnp.sqrt(rl), jnp.sqrt(rr); a, b = a/(a+b), b/(a+b); u = a*ul+b*ur; c = jnp.sqrt(a*cl*cl+b*cr*cr+.5*(g-1)*a*b*(ur-ul)**2)
    sl, sr = jnp.minimum(ul-cl, u-c), jnp.maximum(ur+cr, u+c); ml, mr = rl*(sl-ul), rr*(sr-ur); s = (pr-pl+ml*ul-mr*ur)/(ml-mr)
    lft = s >= 0; r, u, p, S_, M = (jnp.where(lft, x, y) for x, y in ((rl, rr), (ul, ur), (pl, pr), (sl, sr), (ml, mr))); E = p/(g-1)+.5*r*u*u; sup = jnp.where(lft, sl >= 0, sr <= 0)
    gap = jnp.where(S_ == s, 1., S_-s); ps = p+M*(s-u); rs = M/gap; Es = ((S_-u)*E+(s-u)*(M*s+p))/gap
    return jnp.where(sup, jnp.stack([r*u, r*u*u+p, u*(E+p)]), jnp.stack([rs*s, rs*s*s+ps, s*(Es+ps)]))

if sys.argv[1] == "new": S.hllc = hllc
sys.argv = sys.argv[2:]; runpy.run_path(sys.argv[0], run_name="__main__")
