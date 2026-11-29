"""Audit of the released JoPEQ code. Usage: python audit.py /path/to/JoPEQ"""
import sys, argparse, numpy as np, torch
from scipy.stats import laplace
sys.path.append(sys.argv[1])
from quantization import ScalarQuantization, LatticeQuantization
from privacy import Privacy
torch.manual_seed(0); np.random.seed(0)

def code_gamma(eps):  # set_gamma() in configurations.py, lattice_dim=1
    return 1.5*np.sqrt(1+2*(2/eps)**2)

print("== 1. Output levels (nominal R bits allows 2^R)")
for R in (1,2,3):
    a = argparse.Namespace(gamma=code_gamma(4), R=R)
    q = ScalarQuantization(a)
    x = torch.randn(200000)*0.7
    st = torch.get_rng_state(); d = torch.zeros_like(x).uniform_(-q.delta/2,q.delta/2); torch.set_rng_state(st)
    idx = torch.round((q(x)+d)/q.delta).long()
    print(f"R={R}: {idx.unique().numel()} levels, allowed {2**R}, fixed-length bits needed {int(np.ceil(np.log2(idx.unique().numel())))}")

print("== 2. Per-entry LDP against a server that knows the dither (inputs in [-1,1])")
for R in (1,2):
  for eps in (3,3.5,4):
    g = code_gamma(eps); delta = 2*g/(2**R+1)
    a = argparse.Namespace(privacy_noise='jopeq_scalar', epsilon=eps)
    b = float(Privacy(a, delta**2/12).noise.scale)
    K = 2**(R-1); worst = 0
    for d in np.linspace(-delta/2, delta/2, 2001):
        edges = np.r_[-np.inf, (np.arange(-K,K)+0.5)*delta - d, np.inf]
        P = [np.diff(laplace.cdf(edges, loc=h, scale=b)) for h in (-1.0,1.0)]
        worst = max(worst, np.max(np.abs(np.log(P[0])-np.log(P[1]))))
    print(f"R={R} nominal eps={eps}: noise scale {b:.3f} (needed {2/eps:.3f}), exact worst-case eps={worst:.3f}, bound 2/b={2/b:.3f}")

print("== 3. 2-D quantizer error, normalised second moment (lower is better)")
a = argparse.Namespace(gamma=50.0, R=8, device='cpu')   # wide range: no overload
q = LatticeQuantization(a)
x = (torch.rand(2,1000000)-0.5)*20
mse = ((q(x)-x)**2).sum(0).mean().item()
vol = q.delta**2*abs(np.linalg.det(q.gen_mat.numpy()))
print(f"released code: {mse/(2*vol):.4f}")
print(f"square (plain scalar): {1/12:.4f}")
print(f"ideal hexagonal:       {5/(36*np.sqrt(3)):.4f}")
print(f"released vs hexagonal: {10*np.log10((mse/(2*vol))/(5/(36*np.sqrt(3)))):.2f} dB worse")

print("== 4. Vector mode with an odd-length tensor")
from federated_utils import JoPEQ
try:
    m = JoPEQ(argparse.Namespace(vec_normalization=True, quantization=False, privacy=False, lattice_dim=2))
    m(torch.randn(7)); print("ok")
except Exception as e: print("CRASH:", type(e).__name__, e)

print("== 5. Is |normalised entry| <= 1 (the sensitivity assumption)?")
for name, h in [("gaussian",torch.randn(100000)),("heavy-tailed",torch.distributions.StudentT(3.).sample((100000,))),("sparse",torch.randn(100000)*(torch.rand(100000)<0.05))]:
    z = (h-h.mean())/(3*torch.norm(h-h.mean())/len(h)**0.5)
    print(f"{name}: {100*(z.abs()>1).float().mean():.2f}% outside, max |z| = {z.abs().max():.1f}")
