import sys, os, numpy as np, pandas as pd
sys.path.insert(0,'.'); from feats import *; from nbr import nbr_matrix
mode=sys.argv[1]; NC=200
t,tr,va=load_split(); tr=t if mode=='full' else tr; Xc=mat(tr).tocsr()
NBn=normalize(nbr_matrix(10,K=50).tocsr(),norm='l1').tocsr(); Xmix=(Xc+1.5*(NBn@Xc)).tocsr()
P=np.load(f'Pc2t_{mode}.npy',mmap_mode='r')
cd=pd.read_parquet(f'cand8_{mode}.parquet',columns=['user_id','item_id']); nu=len(cd)//NC
U=cd.user_id.values.reshape(nu,NC)[:,0]; C=cd.item_id.values.reshape(nu,NC)
z=lambda a:(a-a.mean(1,keepdims=True))/(a.std(1,keepdims=True)+1e-9)
o1=np.empty((nu,NC),np.float32); o2=np.empty((nu,NC),np.float32)
for b in range(0,nu,1024):
    u=U[b:b+1024]; c=C[b:b+1024]
    o1[b:b+1024]=np.take_along_axis(z(np.asarray(Xc[u]@P)),c,1); o2[b:b+1024]=np.take_along_axis(z(np.asarray(Xmix[u]@P)),c,1)
np.savez(f'c2tfx_{mode}.npz',cease2t=o1.ravel(),cease2tmix=o2.ravel()); print('saved',mode)
