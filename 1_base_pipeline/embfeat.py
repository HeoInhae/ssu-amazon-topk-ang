"""후보별 임베딩 유사도 특징: 유저 구매상품 평균 벡터와의 cos, 구매상품 중 최대 cos"""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0,'.'); from feats import *
mode=sys.argv[1]; NC=200
t,tr,va=load_split(); tr=t if mode=='full' else tr; X=mat(tr).tocsr()
cd=pd.read_parquet(f'cand7_{mode}.parquet',columns=['user_id','item_id']); nu=len(cd)//NC
U=cd.user_id.values.reshape(nu,NC)[:,0]; C=cd.item_id.values.reshape(nu,NC)
d=np.load(__import__('os').environ.get('EMB_DIR','emb')+'/item_emb.npz'); out={}
for k in ['img','clip_txt','st']:
    E=d[k].astype(np.float32); E/=np.maximum(np.linalg.norm(E,axis=1,keepdims=True),1e-6)
    mean=np.empty((nu,NC),np.float32); mx=np.empty((nu,NC),np.float32)
    for r in range(nu):
        it=X.indices[X.indptr[U[r]]:X.indptr[U[r]+1]]; S=E[C[r]]@E[it].T
        mean[r]=S.mean(1); mx[r]=S.max(1)
    out[f'{k}_mean']=mean.ravel(); out[f'{k}_max']=mx.ravel(); print(k,flush=True)
np.savez(f'embf_{mode}.npz',**out); print('saved',mode)
