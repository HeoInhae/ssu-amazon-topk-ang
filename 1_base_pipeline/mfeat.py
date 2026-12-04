import os
import sys, numpy as np, pandas as pd
mode=sys.argv[1]; tag=sys.argv[2] if len(sys.argv)>2 else mode; NC=200
d=np.load(f'{os.environ.get("MODEL","ctt")}_{tag}.npz'); U,V=d['U'],d['V']
cd=pd.read_parquet(f'cand7_{mode}.parquet',columns=['user_id','item_id']); nu=len(cd)//NC
Us=cd.user_id.values.reshape(nu,NC)[:,0]; C=cd.item_id.values.reshape(nu,NC)
out=np.empty((nu,NC),np.float32)
for b in range(0,nu,2048):
    S=U[Us[b:b+2048]]@V.T; S=(S-S.mean(1,keepdims=True))/(S.std(1,keepdims=True)+1e-9); out[b:b+2048]=np.take_along_axis(S,C[b:b+2048],1)
np.savez(f'{os.environ.get("MODEL","ctt")}f_{mode}.npz',**{os.environ.get('MODEL','ctt'):out.ravel()}); print('saved',mode)
