import json, sys, numpy as np
from scipy import stats
R=[json.loads(l) for l in open(sys.argv[1] if len(sys.argv)>1 else 'results/logs/test.jsonl')]
G={}
for r in R: G.setdefault((r['model'],r['eps'],r['R'],r['method']),{})[r['seed']]=r
def v(k,f): return np.array([G[k][s][f] for s in sorted(G[k])])
for m in ['linear','mlp','cnn']:
    c=v((m,0,0,'clean'),'acc'); print(f"\n### {m}: clean FL {c.mean():.2f} +/- {c.std(ddof=1):.2f}")
    for e,b in [(4,1),(3,2)]:
        print(f"eps={e} R={b}")
        for meth in ['released','released_wiener','fixed','fixed_const','fixed_wiener']:
            k=(m,e,b,meth); a=v(k,'acc'); n=v(k,'nmse'); a5=v(k,'acc_last5')
            print(f"  {meth:16s} n={len(a)} acc {a.mean():6.2f} +/- {a.std(ddof=1):4.2f} | last5 {a5.mean():6.2f} | NMSE {n.mean():.3f}")
        for base in ['released','fixed']:
            k1=(m,e,b,base+'_wiener'); k0=(m,e,b,base)
            for f in ['acc','acc_last5','nmse']:
                d=v(k1,f)-v(k0,f); h=stats.t.ppf(.975,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
                extra=f" ({100*(1-v(k1,f).mean()/v(k0,f).mean()):.1f}% lower)" if f=='nmse' else ''
                print(f"  wiener-{base} {f}: {d.mean():+.3f} [95% CI {d.mean()-h:+.3f}, {d.mean()+h:+.3f}] wins {int((d<0).sum() if f=='nmse' else (d>0).sum())}/{len(d)}{extra}")
