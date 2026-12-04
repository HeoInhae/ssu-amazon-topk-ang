import sys, numpy as np, pandas as pd
sys.path.insert(0,'.'); from feats import *; from nbr import nbr_matrix
mode=sys.argv[1]; NC=200
t,tr,va=load_split(); tr=t if mode=='full' else tr; X=mat(tr)
lp=np.log1p(np.asarray(X.sum(0)).ravel()).astype(np.float32)
cd=pd.read_parquet(f'cand7_{mode}.parquet',columns=['user_id','item_id']); nu=len(cd)//NC
U=cd.user_id.values.reshape(nu,NC)[:,0]; C=cd.item_id.values.reshape(nu,NC); out={}
for tau in [3,10,30,100]:
    N=nbr_matrix(tau,K=min(int(tau*5),300)).tocsr(); Xc=X.tocsr(); v=np.empty((nu,NC),np.float32)
    for b in range(0,nu,2048): v[b:b+2048]=np.take_along_axis((N[U[b:b+2048]]@Xc).toarray(),C[b:b+2048],1)
    out[f'nb{tau}']=v.ravel(); out[f'nb{tau}_idf']=(v/np.maximum(lp[C],1)).ravel(); print(tau,flush=True)
np.savez(f'nbrf_{mode}.npz',**out); print('saved',mode)
