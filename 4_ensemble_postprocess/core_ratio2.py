import numpy as np, pandas as pd
from scipy.stats import binom
def ratios(keep, label_share, cs_obs_counts):
    # prior over total N fitted from full train.csv (keep 0.8) — reuse EM
    t=pd.read_csv('/home/claude/data/train.csv'); c=t.item_id.value_counts().values
    Nmax=4000; H=np.bincount(c,minlength=Nmax+1)[:Nmax+1].astype(float); Ns=np.arange(15,Nmax+1); cs=np.nonzero(H)[0]
    L=np.array([binom.pmf(cs,N,0.8) for N in Ns]); prior=np.ones(len(Ns))/len(Ns)
    for _ in range(300):
        post=prior[:,None]*L; post/=post.sum(0,keepdims=True)+1e-300; prior=(post*H[cs][None]).sum(1); prior/=prior.sum()
    cc=np.arange(1,600); L2=np.array([binom.pmf(cc,N,keep) for N in Ns]); post=prior[:,None]*L2; post/=post.sum(0,keepdims=True)+1e-300
    Eh=((Ns[:,None]-cc[None])*post).sum(0)*label_share; naive=cc*(1-keep)/keep*label_share
    r=np.ones(100000); r[cc]=Eh/naive; return r
np.save('core_r_test.npy',ratios(0.8,1.0,None)); np.save('core_r_val.npy',ratios(0.72,0.08/0.28,None))
rt=np.load('core_r_test.npy'); rv=np.load('core_r_val.npy'); print('c ratio_test ratio_val', [(c,round(rt[c],2),round(rv[c],2)) for c in [5,6,7,8,9,10,11,12,13,15,20]])
