"""P4. Where do adiabat errors come from? Uniform shockless collapse and a boosted isentropic pulse.
Collapse: rho=1/(1-t), u=-x/(1-t), p=p0/(1-t)^g on [0,1], exact ghost states, 10x compression. Exactly isentropic, no forces.
A cell average of total energy contains rho*var(u)/2; subtracting only rho*ubar^2/2 leaves it in the internal energy.
fix=1 also subtracts rho*(du)^2/24, the sub-cell kinetic energy of a linear velocity profile. Printed value = p/rho^g relative to exact (1 is perfect)."""
import jax; jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp, numpy as np, core_np as P, core_jax as J
g=5/3
def ghosts(U,t,x0,dx,p0,avg):
    n=3; N=U.shape[1]; i=jnp.concatenate([jnp.arange(-n,0),jnp.arange(N,N+n)]); x=x0+(i+.5)*dx; a=1/(1-t); r=a*jnp.ones_like(x); u=-x*a
    E=p0*a**g/(g-1)+.5*r*(u*u+(avg*(a*dx)**2/12)); V=jnp.stack([r,r*u,E]).astype(U.dtype); return jnp.concatenate([V[:,:n],U,V[:,n:]],1)
def primfix(P,fix):
    r=P[0]; u=P[1]/r; du=jnp.zeros_like(u).at[1:-1].set(.5*(u[2:]-u[:-2])).at[0].set(u[1]-u[0]).at[-1].set(u[-1]-u[-2])
    return jnp.stack([r,u,(g-1)*(P[2]-.5*r*u*u-fix*r*du*du/24)])
def run(N,p0,dt_,fix,tend=.9,avg=1.):
    dx=1./N; x=(jnp.arange(N)+.5)*dx; U=ghosts(jnp.stack([jnp.ones(N),-x,p0/(g-1)+.5*(x*x+avg*dx*dx/12)]).astype(dt_),0.,0.,dx,p0,avg)[:,3:-3]
    def rhs_step(U,t,dt):
        P=ghosts(U,t,0.,dx,p0,avg); W=primfix(P,fix); d=J.slopes(W,(2.,1.)); Wc=W[:,2:-2]; r,u,p=Wc; dr,du,dp=d
        h=.5*dt/dx; Wh=Wc-h*jnp.stack([u*dr+r*du,u*du+dp/r,u*dp+g*p*du]); L=Wh+.5*d; R=Wh-.5*d
        pos=lambda W:jnp.stack([jnp.maximum(W[0],1e-30),W[1],jnp.maximum(W[2],1e-30)]); F=J.hllc(pos(L[:,:-1]),pos(R[:,1:]),g)
        # energy flux: add sub-cell KE advection consistently (point states at faces already carry it)
        return U-dt/dx*(F[:,1:]-F[:,:-1])
    def body(s):
        U,t,k=s; W=primfix(ghosts(U,t,0.,dx,p0,avg),fix); a=jnp.max(jnp.abs(W[1])+jnp.sqrt(g*jnp.maximum(W[2],0)/W[0])); dt=jnp.minimum(.5*dx/a,tend-t); return rhs_step(U,t,dt).astype(dt_),t+dt,k+1
    U,t,k=jax.lax.while_loop(lambda s:(s[1]<tend*(1-1e-12))&(s[2]<200000)&jnp.isfinite(s[0]).all(),body,(U,jnp.float64(0.),0))
    W=primfix(ghosts(U,t,0.,dx,p0,avg),fix)[:,3:-3]; S=W[2]/W[0]**g/p0; q=slice(N//4,3*N//4); return float(jnp.median(S[q])),int(k)
print('p0 | N | standard f64 | fix f64 | standard f32 | fix f32 | standard f64 with point-value start | 1 + sub-cell KE estimate')
for p0 in (1e-2,1e-4,1e-6):
    for N in (100,200,400,800):
        r=[run(N,p0,d,f)[0] for d in (jnp.float64,jnp.float32) for f in (0.,1.)]; s=run(N,p0,jnp.float64,0.,avg=0.)[0]
        print(f'{p0:.0e} | {N:3d} | '+' | '.join(f'{v:.5g}' for v in r+[s])+f' | {1+(g-1)*N**-2/24*1e3/(p0*10**g):.4g}',flush=True)
print('boosted isentropic pulse, N=400, about 50 steps: max |p/rho^g - 1|')
for M in (1,10,100,1000):
    o=[]
    for d in (jnp.float64,jnp.float32):
        N=400; h=1.4; x=(np.arange(N)+.5)/N; r=1+.2*np.exp(-((x-.5)/.08)**2); c=lambda v:jnp.asarray(v,d); U=c(P.cons(np.stack([r,np.full(N,M*np.sqrt(h)),r**h]),h))
        w=P.prim(np.asarray(J.march(U,c(1/N),c(h),c(.05/(M*np.sqrt(h)+2)),c(.9),c([2.,1.]))[0],float),h); o.append(np.max(abs(w[2]/w[0]**h-1)))
    print(f'  Mach {M:4d}: f64 {o[0]:.1e}  f32 {o[1]:.1e}',flush=True)
