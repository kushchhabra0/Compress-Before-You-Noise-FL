"""Whole-update privacy accounting for k independent Laplace releases, each with per-entry eps = 2/b,
for the worst-case pair of inputs (every released entry differs by 2). Analysis is BEFORE quantisation (an upper bound)."""
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq
from scipy.integrate import quad

def loss_moments(e):
    """mean and variance of the privacy loss of one entry"""
    mean = e-1+np.exp(-e)
    second = 0.5*e*e + 0.5*np.exp(-e)*e*e + quad(lambda u: 0.5*np.exp(-u)*(e-2*u)**2, 0, e)[0]
    return mean, second-mean**2

def eps_basic(k, e):
    return k*e

def eps_approx(k, e, delta=1e-5):
    """(eps, delta) value using a Gaussian approximation of the summed privacy loss (good for thousands of entries, not a certified bound)"""
    m, v = loss_moments(e); mu, sd = k*m, np.sqrt(k*v)
    def f(eps):
        a = norm.logcdf((mu-eps)/sd); b = eps-mu+sd**2/2+norm.logcdf((mu-eps-sd**2)/sd)
        return np.exp(a)*(-np.expm1(min(b-a, 0.0))) - delta
    return brentq(f, mu-2*sd, mu+12*sd)

def matched_entry_eps(D, base_eps, k, delta=1e-5):
    """per-entry eps for k entries whose approximate whole-update (eps, delta) equals that of D entries at base_eps"""
    target = eps_approx(D, base_eps, delta)
    return brentq(lambda e: eps_approx(k, e, delta)-target, base_eps*0.5, base_eps*D/k*1.05)
