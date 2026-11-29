"""Compress-Before-Noise client encoder, shared PRNG masking, and unbiased server decoder."""
import hashlib
import numpy as np
import torch

BASE_EPS = 4.0
BASE_R = 1


def arm_settings(p: float):
    """Compute matched per-entry epsilon and bit-width R for subsampling rate p = k/d."""
    R = BASE_R / p
    if not (0 < p <= 1) or abs(R - round(R)) > 1e-9:
        raise ValueError('subsample_p must be in (0,1] with R_base/p an integer, e.g. 1, 0.5, 0.25')
    return BASE_EPS / p, int(round(R))


def allocate_k(sizes: dict, p: float) -> dict:
    """Allocate coordinates per tensor totaling floor(p*D) using largest-remainder rounding."""
    names = list(sizes)
    total = int(np.floor(p * sum(sizes.values()) + 1e-9))
    k = {n: int(np.floor(p * sizes[n] + 1e-9)) for n in names}
    for n in sorted(names, key=lambda n: -(p * sizes[n] - k[n]))[:total - sum(k.values())]:
        k[n] += 1
    assert sum(k.values()) == total and all(1 <= k[n] <= sizes[n] for n in names)
    return k


def mask_indices(round_idx: int, client_id: int, layer_name: str, d: int, k: int) -> torch.Tensor:
    """Deterministic uniform k-of-d selection without replacement via SHA-256 seed."""
    if k == d:
        return torch.arange(d)
    h = hashlib.sha256(f'{round_idx}|{client_id}|{layer_name}'.encode()).digest()
    g = torch.Generator().manual_seed(int.from_bytes(h[:8], 'little') % (2 ** 63))
    return torch.randperm(d, generator=g)[:k].sort().values


def client_encode(h: torch.Tensor, k: int, c: float, channel, round_idx: int, client_id: int, layer_name: str):
    """Subsample FIRST, then scale, clip, add noise, and quantize."""
    mu = h.mean()
    s = c * torch.norm(h - mu) / (h.numel() ** 0.5)
    if s == 0:
        s = torch.tensor(1.0)
    idx = mask_indices(round_idx, client_id, layer_name, h.numel(), k)
    return channel((h.flatten()[idx] - mu) / s), mu, s


def server_decode(values: torch.Tensor, s: torch.Tensor, shape, round_idx: int, client_id: int, layer_name: str) -> torch.Tensor:
    """Zero-fill missing entries using shared mask and rescale by d/k (= 1/p) for unbiasedness."""
    d = int(np.prod(shape))
    k = values.numel()
    full = torch.zeros(d, dtype=values.dtype)
    full[mask_indices(round_idx, client_id, layer_name, d, k)] = s * values
    return (full * (d / k)).view(shape)
