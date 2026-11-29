"""Exact per-entry eps and message size of the corrected channel (clip -> Laplace(2/eps) -> R-bit dithered quantiser)."""
import numpy as np, torch
from scipy.stats import laplace
from src.channels.jopeq_channels import gamma_of, fixed_channel, calibrate
from src.channels import compress_first as CF
from src.experiments import runner as E
for eps,R in [(4,1),(3,2)]:
    g=gamma_of(eps); delta=2*g/2**R; H=2**(R-1); worst=0
    for d in np.linspace(-delta/2,delta/2,2001):
        edges=np.r_[-np.inf, np.arange(-H+1,H)*delta-d, np.inf]
        P=[np.diff(laplace.cdf(edges,loc=h,scale=2/eps)) for h in np.linspace(-1,1,21)]
        L=np.log(np.array(P)); worst=max(worst,(L.max(0)-L.min(0)).max())
    z=torch.randn(500000); torch.manual_seed(1); out=fixed_channel(z,eps,R)
    torch.manual_seed(1); torch.rand(z.shape); d=(torch.rand(z.shape)-0.5)*delta   # replay the dither
    levels=torch.round((out+d)/delta-0.5).unique().numel()
    print(f"eps={eps} R={R}: exact worst-case eps={worst:.4f} (<= {eps}: {worst<=eps+1e-9}); levels={levels} (2^R={2**R})")

# ======================= Compress-Before-Noise checks =======================
import sys, os
from src.privacy.accounting import eps_approx, matched_entry_eps

def log_bin_probs(edges, loc, b):
    """numerically stable log P(bin) for Laplace(loc,b)"""
    lo, hi = (edges[:-1]-loc)/b, (edges[1:]-loc)/b
    out = np.empty(len(lo))
    L = hi<=0; Rr = lo>=0; M = ~(L|Rr)
    with np.errstate(divide='ignore'):
        out[L] = np.log(0.5)+hi[L]+np.log(-np.expm1(lo[L]-hi[L]))
        out[Rr] = np.log(0.5)-lo[Rr]+np.log(-np.expm1(lo[Rr]-hi[Rr]))
        out[M] = np.log1p(-0.5*np.exp(lo[M])-0.5*np.exp(-hi[M]))
    return out

ARMS=[1.0,0.5,0.25]; failures=[]
def check(ok,msg):
    if not ok: failures.append(msg)

print('\n== A. Per-entry channel of each arm: levels and exact worst-case eps')
for p in ARMS:
    eps,R=CF.arm_settings(p); g=gamma_of(eps); delta=2*g/2**R; H=2**(R-1); worst=0
    for d in np.linspace(-delta/2,delta/2,801):
        edges=np.r_[-np.inf,np.arange(-H+1,H)*delta-d,np.inf]
        Lp=np.array([log_bin_probs(edges,h,2/eps) for h in np.linspace(-1,1,21)])
        worst=max(worst,(Lp.max(0)-Lp.min(0)).max())
    z=torch.randn(2_000_000); torch.manual_seed(1); out=fixed_channel(z,eps,R)
    torch.manual_seed(1); torch.rand(z.shape); dd=(torch.rand(z.shape)-0.5)*delta
    idx=torch.round((out+dd)/delta-0.5); lv=idx.unique().numel()
    torch.manual_seed(2); gain,V=calibrate(lambda z:fixed_channel(z,eps,R))
    print(f'p={p:<4} R={R} nominal eps={eps:g} (Laplace b={2/eps:g}): exact worst-case {worst:.4f}; levels used {lv} (2^R={2**R}); channel gain {gain:.3f}')
    check(worst<=eps+1e-6 and lv<=2**R,f'channel p={p}')

print('\n== B. Whole-update budgets per client per round, on the REAL model layer shapes')
repo = sys.argv[1] if len(sys.argv)>1 else 'JoPEQ'
sys.path.append(os.path.abspath(repo)); import models
nets={'linear':models.Linear(784,10),'mlp':models.FC2Layer(784,10),'cnn':models.CNN2Layer(1,10,'mnist')}
for name,net in nets.items():
    sizes={k:v.numel() for k,v in net.state_dict().items()}; D=sum(sizes.values())
    check(D==E.MODEL_D[name],'MODEL_D '+name)
    print(f'{name}: D={D} (D mod 4 = {D%4})')
    for p in ARMS:
        eps,R=CF.arm_settings(p); k=CF.allocate_k(sizes,p)
        # count what the encoder really emits, layer by layer
        sent=sum(CF.client_encode(torch.randn(sizes[n]),k[n],3.0,lambda z:fixed_channel(z,eps,R),0,0,n)[0].numel() for n in sizes)
        bits, ep = sent*R, sent*eps
        db, de = bits-D*CF.BASE_R, ep-D*CF.BASE_EPS
        print(f'   p={p:<4} k={sent:6d} bits={bits:6d} (diff {db:+.0f})  basic whole-update eps={ep:9.0f} (diff {de:+.0f})  ' + ('EXACT' if db==0 and de==0 else 'UNDER budget'))
        check(sent==int(np.floor(p*D)),'count')
        check(db<=0 and de<=1e-9 and -db<R and -de<eps,'budget')
        if p==0.5: check(db==0 and de==0,'p=0.5 must be exact')

print('\n== C. Shared mask: determinism, dependence on (round, client, layer), uniformity')
a=CF.mask_indices(3,4,'fc1.weight',5000,1250)
import subprocess
other=subprocess.check_output([sys.executable,'-c',"import experiment as E;print(CF.mask_indices(3,4,'fc1.weight',5000,1250).tolist())"],env=dict(os.environ,PYTHONHASHSEED='123')).decode()
check(a.tolist()==eval(other),'cross-process'); check(a.unique().numel()==1250,'unique')
for args in [(4,4,'fc1.weight'),(3,5,'fc1.weight'),(3,4,'fc2.weight')]:
    check(not torch.equal(a,CF.mask_indices(*args,5000,1250)),'mask should differ')
cnt=torch.zeros(200)
for t in range(4000): cnt[CF.mask_indices(t,0,'x',200,50)]+=1
print(f'same mask in a separate process: yes if no failure | inclusion frequency over 4000 rounds: mean {cnt.mean()/4000:.4f}, min {cnt.min()/4000:.3f}, max {cnt.max()/4000:.3f} (target 0.25)')

print('\n== D. Server reconstruction: unbiased over the random mask (identity channel, no noise)')
h=torch.randn(200)*0.01+0.003
for p in [0.5,0.25]:
    acc=torch.zeros(200); N=20000
    for t in range(N):
        v,mu,sc=CF.client_encode(h,int(p*200),3.0,lambda z:z,t,1,'u'); acc+=CF.server_decode(v,sc,h.shape,t,1,'u')+mu
    rel=float((acc/N-h).norm()/h.norm()); print(f'p={p}: relative error of the 20000-mask average = {rel:.4f} (shrinks as 1/sqrt(N))'); check(rel<0.03,'unbiased')

print('\n== E. Tighter accounting: approximate whole-update eps at delta=1e-5 (before quantisation, one round)')
for name,D in E.MODEL_D.items():
    base=eps_approx(D,4.0); line=f'{name}: baseline {base:.0f}'
    for p in [0.5,0.25]:
        eps,_=CF.arm_settings(p); k=int(np.floor(p*D)); x=eps_approx(k,eps); m=matched_entry_eps(D,4.0,k)
        line+=f' | p={p}: {x:.0f} ({100*(x/base-1):+.1f}%), matching per-entry eps={m:.2f}'
    print(line)
print('NOTE: basic composition matches (section B). Approximate (eps, delta) does NOT match unless the matching per-entry eps is used.')

if failures: print('FAILED:',sorted(set(failures))); sys.exit(1)
print('\nALL CHECKS PASSED')
