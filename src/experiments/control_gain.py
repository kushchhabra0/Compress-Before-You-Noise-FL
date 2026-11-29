"""POST-HOC control: corrected JoPEQ baseline (p=1) with channel shrinkage undone (step x 1/gain).
Usage: python -m src.experiments.control_gain JoPEQ data/mnist
"""
import sys
import os
import json
import argparse
import itertools
from multiprocessing import Pool

import torch
import numpy as np
from scipy import stats

from src.channels.jopeq_channels import fixed_channel, calibrate
from src.experiments import runner as E

if __name__ == '__main__':
    repo = sys.argv[1] if len(sys.argv) > 1 else 'JoPEQ'
    mnist = sys.argv[2] if len(sys.argv) > 2 else 'mnist'
    a = argparse.Namespace(repo=os.path.abspath(repo), mnist=mnist, stage='test_c')
    T = [json.loads(l) for l in open('results/logs/compress_first_tune.jsonl')]
    path = 'results/logs/control_gain.jsonl'
    if not os.path.exists(path):
        jobs = []
        for seed, m in itertools.product(range(5), E.MODELS):
            torch.manual_seed(5000 + seed)
            g, _ = calibrate(lambda z: fixed_channel(z, 4.0, 1))
            jobs.append((dict(seed=seed, model=m, method='fixed_clip', eps=4.0, R=1, c=E.best_c(T, m, 1.0), eta=1 / g), a))
        with Pool(2) as pool:
            res = pool.map(E.run, jobs, chunksize=1)
        open(path, 'w').write(''.join(json.dumps(r) + '\n' for r in res))

    G = [json.loads(l) for l in open(path)]
    R = [json.loads(l) for l in open('results/logs/compress_first.jsonl')]

    def acc(rows):
        return np.array([r['acc'] for r in sorted(rows, key=lambda r: r['seed'])])

    def ci(d):
        h = stats.t.ppf(.975, 4) * d.std(ddof=1) / np.sqrt(5)
        return f'{d.mean():+.2f} [{d.mean()-h:+.2f}, {d.mean()+h:+.2f}] p={stats.ttest_1samp(d,0).pvalue:.3f}'

    out = ['## POST-HOC control: baseline with shrinkage undone (server step x 1/gain, about 1.25)', '']
    for m in E.MODELS:
        ctl = acc([r for r in G if r['model'] == m])
        plain = acc([r for r in R if r['model'] == m and r['p'] == 1 and r['c'] == E.best_c(T, m, 1.0)])
        out.append(f'- **{m}**: control accuracy {ctl.mean():.2f}; control minus plain baseline {ci(ctl-plain)}')
        for p in [0.5, 0.25]:
            for acct in ['basic', 'approx']:
                x = acc([r for r in R if (r['model'], r['p'], r['c'], r['accounting']) == (m, p, E.best_c(T, m, p), acct)])
                assert len(x) == 5
                out.append(f'  - CF p={p} ({acct}) minus control: {ci(x-ctl)}, better in {(x>ctl).sum()}/5 seeds')
    summary_text = '\n'.join(out)
    print(summary_text)
    open('results/reports/control_gain_summary.md', 'w').write(summary_text + '\n')
