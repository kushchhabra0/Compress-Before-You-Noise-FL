"""Verify compress_first at p=1 (new code path) reproduces saved corrected-baseline runs exactly.
Usage: python -m src.audit.regression_test JoPEQ data/mnist
"""
import json
import argparse
import sys
from src.experiments import runner as e

repo = sys.argv[1] if len(sys.argv) > 1 else 'JoPEQ'
mnist = sys.argv[2] if len(sys.argv) > 2 else 'mnist'
saved = [json.loads(l) for l in open('results/logs/test_c.jsonl')]
for model in ['linear', 'mlp', 'cnn']:
    r = [x for x in saved if (x['model'], x['eps'], x['seed']) == (model, 4, 0)][0]
    cfg = dict(seed=0, model=model, method='compress_first', p=1.0, eps=4.0, R=1, c=r['c'])
    n = e.run((cfg, argparse.Namespace(repo=repo, mnist=mnist, stage='test_c')))
    same = n['hist'] == r['hist'] and abs(n['nmse'] - r['nmse']) < 1e-12
    print(model, 'c=', r['c'], 'saved', r['acc'], 'new', n['acc'], 'all 30 rounds + nmse identical:', same)
    assert same
