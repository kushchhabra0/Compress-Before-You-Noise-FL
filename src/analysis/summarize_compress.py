"""Summary: final test accuracy (mean +/- 95% CI over 5 seeds) and paired differences vs the corrected JoPEQ baseline."""
import json, numpy as np
from scipy import stats
from src.experiments import runner as E
R=[json.loads(l) for l in open('results/logs/compress_first.jsonl')]; T=[json.loads(l) for l in open('results/logs/compress_first_tune.jsonl')]
def runs(m,p,c,acct):
    x=sorted([r for r in R if (r['model'],r['p'],r['c'],r['accounting'])==(m,p,c,'basic' if p==1 else acct)],key=lambda r:r['seed'])
    assert [r['seed'] for r in x]==list(range(5)),(m,p,c,acct,len(x)); return x
def half(a): return stats.t.ppf(.975,len(a)-1)*a.std(ddof=1)/np.sqrt(len(a))
POL=[('PRIMARY: c tuned per arm, basic composition','own','basic'),('c = 3 for all arms, basic composition','fixed3','basic'),
     ('baseline-tuned c for all arms, basic composition','shared','basic'),('STRICTER: extra noise to match approx (eps,1e-5); c as primary','own','approx')]
out=['# Compress-Before-Noise vs corrected JoPEQ (noise before compression)','',
     'Final-round MNIST test accuracy (%), mean ± 95% CI over 5 seeds. Difference = arm minus baseline, paired by seed.','']
for title,pol,acct in POL:
    out+=[f'## {title}','','| Model | Arm | c | entry ε | R | Accuracy | Difference [95% CI] | Seeds better | p-value | Holm p | Update error (NMSE) |','|---|---|---|---|---|---|---|---|---|---|---|']
    rows=[]
    for m in ['linear','mlp','cnn']:
        cb=3.0 if pol=='fixed3' else E.best_c(T,m,1.0); base=runs(m,1.0,cb,acct); b=np.array([r['acc'] for r in base])
        for p in [1.0,0.5,0.25]:
            c=3.0 if pol=='fixed3' else E.best_c(T,m,p if pol=='own' else 1.0)
            x=runs(m,p,c,acct); a=np.array([r['acc'] for r in x]); d=a-b
            rows.append(dict(m=m,p=p,c=c,x=x,a=a,d=d,pv=None if p==1 else float(stats.ttest_rel(a,b).pvalue)))
    tests=sorted([r for r in rows if r['pv'] is not None],key=lambda r:r['pv']); run=0
    for i,r in enumerate(tests): run=max(run,min(1,(len(tests)-i)*r['pv'])); r['holm']=run
    for r in rows:
        x=r['x'][0]; name={1.0:'Baseline p=1',0.5:'CF p=0.5',0.25:'CF p=0.25'}[r['p']]
        if r['p']==1: tail='— | — | — | —'
        else: tail=f"{r['d'].mean():+.2f} [{r['d'].mean()-half(r['d']):+.2f}, {r['d'].mean()+half(r['d']):+.2f}] | {(r['d']>0).sum()}/5 | {r['pv']:.3f} | {r['holm']:.3f}"
        out.append(f"| {r['m']} | {name} | {r['c']} | {x['eps']:g} | {x['R']} | {r['a'].mean():.2f} ± {half(r['a']):.2f} | {tail} | {np.mean([y['nmse'] for y in r['x']]):.3f} |")
    out.append('')
clean=[json.loads(l) for l in open('results/logs/test.jsonl')]
out+=['No-noise reference (from test.jsonl): '+', '.join(f"{m} {np.mean([r['acc'] for r in clean if r['model']==m and r['method']=='clean']):.2f}" for m in ['linear','mlp','cnn']),'',
 'Notes: bits and basic ε are exact for p=0.5; p=0.25 uses 2 bits and 8 ε LESS per client per round (D mod 4 = 2). Bits count quantised values only; each tensor also sends a mean and scale in every arm.',
 'Under approximate (ε, δ=1e-5) accounting the first three tables give the compress-first arms about 15% (p=0.5) and 22–23% (p=0.25) MORE ε than the baseline; only the last table matches it.']
open('results/reports/compress_first_summary.md','w').write('\n'.join(out)+'\n')
print('\n'.join(out))
