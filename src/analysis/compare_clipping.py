import json, numpy as np
from scipy import stats
L=lambda f:[json.loads(l) for l in open(f)]
A=L('results/logs/test.jsonl'); B=L('results/logs/test_c.jsonl')
def get(R,m,e,meth,f='acc'):
    x=sorted([r for r in R if (r['model'],r['eps'],r['method'])==(m,e,meth)],key=lambda r:r['seed']); return np.array([r[f] for r in x])
def ci(d):
    h=stats.t.ppf(.975,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d)); return f"{d.mean():+.2f} [{d.mean()-h:+.2f}, {d.mean()+h:+.2f}] wins {(d>0).sum()}/{len(d)}"
for f in ['acc','acc_last5']:
    print('== metric:',f)
    for m in ['linear','mlp','cnn']:
        for e in [4,3]:
            c=[r for r in B if r['model']==m and r['eps']==e][0]['c']
            a=get(B,m,e,'fixed_clip',f); b=get(A,m,e,'fixed',f); o=get(A,m,e,'released',f)
            print(f"{m:6s} eps={e} c={c}: fixed {b.mean():.2f} -> tuned {a.mean():.2f}±{a.std(ddof=1):.2f} | diff {ci(a-b)} | released {o.mean():.2f}")
    d=[np.mean([get(B,m,e,'fixed_clip',f)[s]-get(A,m,e,'fixed',f)[s] for m in ['linear','mlp','cnn'] for e in [4,3]]) for s in range(5)]
    print('average over 6 settings, per seed:',ci(np.array(d)))
print('NMSE'); 
for m in ['linear','mlp','cnn']:
    for e in [4,3]: print(m,e,round(get(A,m,e,'fixed','nmse').mean(),3),'->',round(get(B,m,e,'fixed_clip','nmse').mean(),3))
