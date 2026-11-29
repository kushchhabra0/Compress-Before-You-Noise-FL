"""Federated Learning experiment runner on MNIST:
- Released JoPEQ vs. Corrected Baseline vs. Server-Side Wiener Shrinkage
- Compress-Before-Noise (random-k subsampling -> clip -> Laplace -> dithered quantization)

Usage:
  python -m src.experiments.runner --repo JoPEQ --mnist data/mnist --out results/logs/test.jsonl --stage test --tuned results/logs/tune.jsonl
  python -m src.experiments.runner --repo JoPEQ --mnist data/mnist --mode compress_first --subsample_p 0.5 --stage test_c --c_policy own
"""
import sys
import os
import gzip
import json
import argparse
import copy
import itertools
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn.functional as F

from src.channels.jopeq_channels import gamma_of, lap, fixed_channel, released_channel, calibrate
from src.channels.compress_first import (
    BASE_EPS, BASE_R, arm_settings, allocate_k, mask_indices, client_encode, server_decode
)
from src.privacy.accounting import matched_entry_eps

K, ROUNDS, LOCAL_IT, BATCH, LR, MOM = 10, 30, 50, 16, 0.1, 0.5
C_GRID = [3.0, 2.5, 2.0, 1.5, 1.0, 0.5]
MODEL_D = {'linear': 7850, 'mlp': 25818, 'cnn': 6422}
MODELS = ['linear', 'mlp', 'cnn']
KEY = ('seed', 'model', 'method', 'eps', 'R', 'eta', 'c', 'p')


def load_idx(d: str, name: str, off: int) -> np.ndarray:
    return np.frombuffer(gzip.open(os.path.join(d, name)).read(), np.uint8, offset=off).copy()


def load_mnist(d: str):
    X = torch.from_numpy(load_idx(d, 'train-images-idx3-ubyte.gz', 16)).float().view(-1, 1, 28, 28) / 127.5 - 1
    y = torch.from_numpy(load_idx(d, 'train-labels-idx1-ubyte.gz', 8)).long()
    Xt = torch.from_numpy(load_idx(d, 't10k-images-idx3-ubyte.gz', 16)).float().view(-1, 1, 28, 28) / 127.5 - 1
    yt = torch.from_numpy(load_idx(d, 't10k-labels-idx1-ubyte.gz', 8)).long()
    p = torch.randperm(60000, generator=torch.Generator().manual_seed(0))
    return (X[p[:50000]], y[p[:50000]]), (X[p[50000:]], y[p[50000:]]), (Xt, yt)


def run(job):
    cfg, args = job
    torch.set_num_threads(1)
    if args.repo not in sys.path:
        sys.path.append(args.repo)
    import models

    seed, name, method, eps, R = (cfg[k] for k in ('seed', 'model', 'method', 'eps', 'R'))
    p = cfg.get('p', 1.0)
    train, val, test = load_mnist(args.mnist)
    ev = val if args.stage.startswith('tune') else test

    torch.manual_seed(seed)
    np.random.seed(seed)
    net = {
        'linear': lambda: models.Linear(784, 10),
        'mlp': lambda: models.FC2Layer(784, 10),
        'cnn': lambda: models.CNN2Layer(1, 10, 'mnist'),
    }[name]()

    parts = torch.randperm(50000).split(50000 // K)
    users = [copy.deepcopy(net) for _ in range(K)]
    opts = [torch.optim.SGD(u.parameters(), lr=LR, momentum=MOM) for u in users]
    batch_rng = torch.Generator().manual_seed(1000 + seed)

    ch = None
    if method != 'clean':
        ch = released_channel(eps, R) if method.startswith('released') else (lambda z: fixed_channel(z, eps, R))
        torch.manual_seed(5000 + seed)
        gain, V = calibrate(ch)

    torch.manual_seed(9000 + seed)
    err, ref, hist = 0.0, 0.0, []
    sizes = {key: v.numel() for key, v in net.state_dict().items()}
    kk = allocate_k(sizes, p) if method == 'compress_first' else None

    for t in range(ROUNDS):
        for k, u in enumerate(users):
            u.load_state_dict(net.state_dict())
            u.train()
            for _ in range(LOCAL_IT):
                i = parts[k][torch.randint(len(parts[k]), (BATCH,), generator=batch_rng)]
                opts[k].zero_grad()
                F.cross_entropy(u(train[0][i]), train[1][i]).backward()
                opts[k].step()

        sd = net.state_dict()
        new = {}
        states = [u.state_dict() for u in users]
        for key, w in sd.items():
            Y = torch.zeros_like(w)
            M = 0.0
            N = 0.0
            true = torch.zeros_like(w)
            for cid, s_k in enumerate(states):
                h = s_k[key] - w
                true += h / K
                if ch is None:
                    continue
                if method == 'compress_first':
                    vals, mu, s = client_encode(h, kk[key], cfg['c'], ch, t, cid, key)
                    Y += server_decode(vals, s, h.shape, t, cid, key) / K
                    M += mu / K
                    continue
                mu = h.mean()
                s = cfg.get('c', 3.0) * torch.norm(h - mu) / (h.numel() ** 0.5)
                if s == 0:
                    s = torch.tensor(1.0)
                Y += s * ch((h - mu) / s) / K
                M += mu / K
                N += float(s) ** 2 * V / (K ** 2)

            if ch is None:
                est = true
            elif method.endswith('wiener'):
                P = float((Y * Y).mean())
                beta = max(0.0, P - N) / (P * gain) if P > 0 else 0.0
                est = M + beta * Y
            else:
                est = M + cfg.get('eta', 1.0) * Y

            err += float(((est - true) ** 2).sum())
            ref += float((true ** 2).sum())
            new[key] = w + est

        net.load_state_dict(new)
        net.eval()
        with torch.no_grad():
            hist.append(float((net(ev[0]).argmax(1) == ev[1]).float().mean()) * 100)

    out = dict(cfg, stage=args.stage, acc=hist[-1], acc_last5=float(np.mean(hist[-5:])), nmse=err / ref, hist=hist)
    if method == 'compress_first':
        D, kt = sum(sizes.values()), sum(kk.values())
        out.update(
            D=D,
            k_total=kt,
            bits_per_client_round=kt * R,
            bits_baseline=D * BASE_R,
            eps_update_basic=kt * eps,
            eps_update_baseline=D * BASE_EPS,
            channel_gain=gain,
        )
    return out


def best_c(T, model: str, p: float) -> float:
    rows = [r for r in T if r['model'] == model and r['p'] == p]
    assert sorted(r['c'] for r in rows) == sorted(C_GRID), f'incomplete tuning for {model}, p={p}'
    return max(rows, key=lambda r: (r['acc_last5'], r['c']))['c']


def compress_jobs(args):
    p = args.subsample_p
    base_eps, R = arm_settings(p)
    if args.stage == 'tune_c':
        return [
            dict(seed=100, model=m, method='compress_first', p=p, eps=base_eps, R=R, c=c, accounting='basic')
            for m, c in itertools.product(MODELS, C_GRID)
        ]
    assert args.stage == 'test_c', 'compress_first supports --stage tune_c or test_c'
    T = [json.loads(l) for l in open(args.tuned)] if args.c_policy != 'fixed3' else None
    jobs = []
    for seed, m in itertools.product(range(5), MODELS):
        c = 3.0 if args.c_policy == 'fixed3' else best_c(T, m, p if args.c_policy == 'own' else 1.0)
        eps = base_eps
        if args.accounting == 'approx' and p < 1:
            D = MODEL_D[m]
            eps = round(float(matched_entry_eps(D, BASE_EPS, int(np.floor(p * D)))), 4)
        jobs.append(
            dict(
                seed=seed,
                model=m,
                method='compress_first',
                p=p,
                eps=eps,
                R=R,
                c=c,
                accounting=args.accounting if p < 1 else 'basic',
            )
        )
    return jobs


def job_key(r: dict):
    return tuple(r.get(k) for k in KEY)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', required=True)
    ap.add_argument('--mnist', required=True)
    ap.add_argument('--out', help='default for compress_first: results/logs/compress_first.jsonl')
    ap.add_argument('--stage', choices=['tune', 'test', 'tune_c', 'test_c'], required=True)
    ap.add_argument('--tuned', help='tune-stage results (needed for test)')
    ap.add_argument('--procs', type=int, default=2)
    ap.add_argument('--mode', choices=['jopeq', 'compress_first'], default='jopeq')
    ap.add_argument('--subsample_p', type=float, default=1.0)
    ap.add_argument('--c_policy', choices=['own', 'shared', 'fixed3'], default='own')
    ap.add_argument('--accounting', choices=['basic', 'approx'], default='basic')
    args = ap.parse_args()
    args.repo = os.path.abspath(args.repo)

    if args.mode == 'compress_first':
        args.out = args.out or (
            'results/logs/compress_first_tune.jsonl' if args.stage == 'tune_c' else 'results/logs/compress_first.jsonl'
        )
        args.tuned = args.tuned or 'results/logs/compress_first_tune.jsonl'
    elif args.subsample_p != 1.0:
        ap.error('--subsample_p needs --mode compress_first')
    if not args.out:
        ap.error('--out is required')

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    settings = [(4, 1), (3, 2)]
    jobs = []
    if args.mode == 'compress_first':
        jobs = compress_jobs(args)
    elif args.stage == 'tune':
        for m, (e, R), eta in itertools.product(MODELS, settings, [4.0, 2.0, 1.0, 0.5, 0.25, 0.1, 0.05]):
            jobs.append(dict(seed=100, model=m, method='fixed_const', eps=e, R=R, eta=eta))
    elif args.stage == 'tune_c':
        for m, (e, R), c in itertools.product(MODELS, settings, C_GRID):
            jobs.append(dict(seed=100, model=m, method='fixed_clip', eps=e, R=R, c=c))
    elif args.stage == 'test_c':
        T = [json.loads(l) for l in open(args.tuned)]
        for seed, m, (e, R) in itertools.product(range(5), MODELS, settings):
            best = max((r for r in T if (r['model'], r['eps'], r['R']) == (m, e, R)), key=lambda r: r['acc_last5'])['c']
            jobs.append(dict(seed=seed, model=m, method='fixed_clip', eps=e, R=R, c=best))
    else:
        T = [json.loads(l) for l in open(args.tuned)]
        for seed, m in itertools.product(range(5), MODELS):
            jobs.append(dict(seed=seed, model=m, method='clean', eps=0, R=0))
            for e, R in settings:
                best = max((r for r in T if (r['model'], r['eps'], r['R']) == (m, e, R)), key=lambda r: r['acc_last5'])['eta']
                for meth in ['released', 'released_wiener', 'fixed', 'fixed_const', 'fixed_wiener']:
                    jobs.append(dict(seed=seed, model=m, method=meth, eps=e, R=R, eta=best if meth == 'fixed_const' else 1.0))

    done = set()
    if os.path.exists(args.out):
        for l in open(args.out):
            done.add(job_key(json.loads(l)))
    jobs = [j for j in jobs if job_key(j) not in done]

    with Pool(args.procs) as pool, open(args.out, 'a') as f:
        for r in pool.imap_unordered(run, [(j, args) for j in jobs]):
            f.write(json.dumps(r) + '\n')
            f.flush()
    print('done', len(jobs))


if __name__ == '__main__':
    main()
