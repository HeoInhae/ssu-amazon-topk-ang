"""이웃 평점 특징: 앞뒤 30명 중 이 상품 구매자의 평균 평점·고평점 수, 바로 옆 1/2/5명 내 구매자 수"""
import sys, numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0,'.'); from feats import *; from nbr import order_rank
mode=sys.argv[1]; NC=200
t,tr,va=load_split(); tr=t if mode=='full' else tr
R=sp.csr_matrix((tr.rating.values.astype(np.float32),(tr.user_id.values,tr.item_id.values)),shape=(NU,NI))
B=(R>0).astype(np.float32); H=(R>=4).astype(np.float32)
order=order_rank()
def band(K):
    r=[];c=[]
    for d in range(-K,K+1):
        if d==0: continue
        a=np.arange(max(0,-d),min(NU,NU-d)); r.append(order[a]); c.append(order[a+d])
    return sp.csr_matrix((np.ones(sum(len(x) for x in r),np.float32),(np.concatenate(r),np.concatenate(c))),shape=(NU,NU))
cd=pd.read_parquet(f'cand7_{mode}.parquet',columns=['user_id','item_id']); nu=len(cd)//NC
U=cd.user_id.values.reshape(nu,NC)[:,0]; C=cd.item_id.values.reshape(nu,NC); out={}
def take(M):
    v=np.empty((nu,NC),np.float32)
    for b in range(0,nu,2048): v[b:b+2048]=np.take_along_axis((M[U[b:b+2048]]).toarray(),C[b:b+2048],1)
    return v
N30=band(30).tocsr(); cnt=take(N30@B); ssum=take(N30@R); hi=take(N30@H)
out['nbr_rating']=np.where(cnt>0,ssum/np.maximum(cnt,1),0).ravel(); out['nbr_hi']=hi.ravel(); out['nbr_lo']=(cnt-hi).ravel()
for K in [1,2,5]: out[f'nbcnt{K}']=take(band(K).tocsr()@B).ravel()
np.savez(f'nbrate_{mode}.npz',**{k:np.asarray(v,np.float32) for k,v in out.items()}); print('saved',mode)
