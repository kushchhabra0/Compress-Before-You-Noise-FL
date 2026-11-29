"""Scalar privacy and quantization channels (released vs. corrected JoPEQ)."""
import argparse
import numpy as np
import torch


def gamma_of(eps: float) -> float:
    """Compute quantizer range gamma matching the JoPEQ formula (lattice_dim=1)."""
    return 1.5 * np.sqrt(1 + 2 * (2 / eps) ** 2)


def lap(shape, b: float) -> torch.Tensor:
    """Sample zero-mean Laplace noise with scale parameter b."""
    u = torch.rand(shape) - 0.5
    return -b * torch.sign(u) * torch.log1p(-2 * u.abs().clamp(max=0.4999999))


def fixed_channel(z: torch.Tensor, eps: float, R: int) -> torch.Tensor:
    """Corrected scalar channel: clip to [-1, 1] -> Laplace(2/eps) -> 2^R-level dithered quantizer."""
    g = gamma_of(eps)
    delta = 2 * g / (2 ** R)
    half = 2 ** (R - 1)
    x = z.clamp(-1, 1) + lap(z.shape, 2 / eps)
    d = (torch.rand(z.shape) - 0.5) * delta
    idx = torch.floor((x + d) / delta).clamp(-half, half - 1)
    return (idx + 0.5) * delta - d


def released_channel(eps: float, R: int):
    """Wrap authors' original ScalarQuantization and Privacy classes (lattice_dim=1)."""
    from quantization import ScalarQuantization
    from privacy import Privacy
    a = argparse.Namespace(gamma=gamma_of(eps), R=R, privacy_noise='jopeq_scalar', epsilon=eps)
    q = ScalarQuantization(a)
    p = Privacy(a, q.delta ** 2 / 12)
    return lambda z: q(p(z))


def calibrate(ch):
    """Estimate channel gain and residual variance using synthetic Gaussian inputs."""
    z = torch.randn(1_000_000) / 3
    out = ch(z)
    g = float((out * z).mean() / (z * z).mean())
    return g, float(((out - g * z) ** 2).mean())
