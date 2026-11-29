import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import stats
L=lambda f:[json.loads(l) for l in open(f)]
A=L('results/logs/test.jsonl'); B=L('results/logs/test_c.jsonl')
def get(R,m,e,k): return np.array([r['acc'] for r in sorted(R,key=lambda r:r['seed']) if (r['model'],r['eps'],r['method'])==(m,e,k)])
S=[(m,e,b) for m in ['linear','mlp','cnn'] for e,b in [(4,1),(3,2)]]
names=[f"{ {'linear':'Linear','mlp':'MLP','cnn':'CNN'}[m]}, ε={e}, R={b}" for m,e,b in S]
fig,ax=plt.subplots(1,2,figsize=(11,4.2),sharey=True,facecolor='#fcfcfb')
for a,(R1,k1,title) in zip(ax,[(B,'fixed_clip','Tuned clipping factor (small gain)'),(A,'fixed_wiener','Server shrinkage (hurts accuracy)')]):
    for i,(m,e,b) in enumerate(S):
        d=get(R1,m,e,k1)-get(A,m,e,'fixed'); h=stats.t.ppf(.975,4)*d.std(ddof=1)/np.sqrt(5)
        a.errorbar(d.mean(),i,xerr=h,fmt='o',ms=8,lw=2,capsize=3,color='#2a78d6')
        a.annotate(f"{d.mean():+.2f}",(d.mean(),i),xytext=(0,8),textcoords='offset points',ha='center',fontsize=9,color='#0b0b0b')
    a.axvline(0,color='#52514e',lw=1); a.set_title(title,fontsize=11); a.set_facecolor('#fcfcfb')
    a.set_xlabel('Accuracy change vs corrected baseline (points)'); a.grid(axis='x',color='#e6e5e0',lw=.6); a.set_axisbelow(True)
    for s in ['top','right','left']: a.spines[s].set_visible(False)
ax[0].set_yticks(range(6),names); ax[0].set_ylim(5.6,-.7)
fig.text(.5,.005,'Mean paired difference over 5 seeds, 95% CI, final-round MNIST test accuracy. Note the different x-axis scales.',ha='center',fontsize=9,color='#52514e')
plt.tight_layout(rect=(0,.04,1,1)); plt.savefig('results/figures/results.png',dpi=160)
