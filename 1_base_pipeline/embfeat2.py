"""임베딩 특징 2탄: top3 평균, sharp-sum(sim^8 합), 최근 3개 상품 최대 유사도, 평점 가중 평균, 저평점(<=2) 상품과의 최대 유사도"""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0,'.'); from feats import *
mode=sys.argv[1]; NC=200
t,tr,va=load_split(); tr=t if mode=='full' else tr
tr=tr.sort_values(['user_id','timestamp']); g=tr.groupby('user_id')
items={u:v for u,v in g.item_id.apply(np.array).items()}; rats={u:v for u,v in g.rating.apply(np.array).items()}
cd=pd.read_parquet(f'cand7_{mode}.parquet',columns=['user_id','item_id']); nu=len(cd)//NC
U=cd.user_id.values.reshape(nu,NC)[:,0]; C=cd.item_id.values.reshape(nu,NC)
d=np.load(__import__('os').environ.get('EMB_DIR','emb')+'/item_emb.npz'); out={}
for k in ['img','clip_txt','st']:
    E=d[k].astype(np.float32); E/=np.maximum(np.linalg.norm(E,axis=1,keepdims=True),1e-6)
    F={n:np.empty((nu,NC),np.float32) for n in ['top3','sharp','recent','ratw','neg']}
    for r in range(nu):
        it=items[U[r]]; ra=rats[U[r]].astype(np.float32); S=E[C[r]]@E[it].T
        Ss=np.sort(S,1); F['top3'][r]=Ss[:,-3:].mean(1); F['sharp'][r]=np.log((np.clip(S,0,None)**8).sum(1)+1e-6)
        F['recent'][r]=S[:,-3:].max(1); w=ra-2.5; F['ratw'][r]=(S*w).sum(1)/(np.abs(w).sum()+1e-6)
        neg=ra<=2; F['neg'][r]=S[:,neg].max(1) if neg.any() else 0
    for n,v in F.items(): out[f'{k}_{n}']=v.ravel()
    print(k,flush=True)
np.savez(f'embf2_{mode}.npz',**out); print('saved',mode)
