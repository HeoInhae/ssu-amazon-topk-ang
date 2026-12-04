import numpy as np, pandas as pd
from scipy.stats import binom
t=pd.read_csv('/home/claude/data/train.csv'); c=t.item_id.value_counts().values
Nmax=4000; H=np.bincount(c,minlength=Nmax+1)[:Nmax+1].astype(float); q=0.8
# EM for prior over total N (N>=15) under binomial thinning keep=q
Ns=np.arange(15,Nmax+1); prior=np.ones(len(Ns))/len(Ns)
cs=np.nonzero(H)[0]
L=np.array([binom.pmf(cs,N,q) for N in Ns])   # [N, c]
for it in range(300):
    post=prior[:,None]*L; post/=post.sum(0,keepdims=True)+1e-300
    prior=(post*H[cs][None]).sum(1); prior/=prior.sum()
pred=(prior[:,None]*L).sum(0)*H.sum()
post=prior[:,None]*L; post/=post.sum(0,keepdims=True)
Eh=((Ns[:,None]-cs[None])*post).sum(0)
naive=cs*(1-q)/q
tab=pd.DataFrame({'c':cs,'n_items':H[cs].astype(int),'fit':pred.round(0),'E_test':Eh.round(2),'naive':naive.round(2),'ratio':(Eh/naive).round(2)})
print(tab[tab.c<=30].to_string(index=False))
np.save('core_ratio.npy',np.c_[cs,Eh/naive])
