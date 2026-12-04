"""추가 특징: 이웃 브랜드/카테고리 취향, 가장 가까운 구매자 거리, (브랜드,카테고리) 조합 일치"""
import sys, numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0,'.'); from feats import *; from nbr import order_rank
mode=sys.argv[1]; NC=200
t,tr,va=load_split(); tr=t if mode=='full' else tr; X=mat(tr).tocsr()
title,store,cats,dept,featx_,rows=item_text()
def codes(lst): return pd.factorize(pd.Series(lst))[0]
cb=codes(store); cl=codes([(m.get('categories') or ['none'])[-1] for m in rows]); cbl=codes([f'{a}|{b}' for a,b in zip(cb,cl)])
oh=lambda c: sp.csr_matrix((np.ones(NI,np.float32),(np.arange(NI),c)),shape=(NI,c.max()+1))
order=order_rank(); rank=np.empty(NU,np.int64); rank[order]=np.arange(NU)
r=[];c=[]
for d in range(-30,31):
    if d==0: continue
    a=np.arange(max(0,-d),min(NU,NU-d)); r.append(order[a]); c.append(order[a+d])
N=sp.csr_matrix((np.ones(sum(len(x) for x in r),np.float32),(np.concatenate(r),np.concatenate(c))),shape=(NU,NU))
NX=(N@X).tocsr(); ncnt=np.maximum(np.asarray(NX.sum(1)).ravel(),1)
cd=pd.read_parquet(f'cand7_{mode}.parquet',columns=['user_id','item_id']); nu=len(cd)//NC
U=cd.user_id.values.reshape(nu,NC)[:,0]; C=cd.item_id.values.reshape(nu,NC); out={}
ucnt=np.maximum(np.asarray(X.sum(1)).ravel(),1)
for nm,cc in [('brand',cb),('leaf',cl),('bl',cbl)]:
    H=oh(cc); NH=(NX@H).tocsr(); UH=(X@H).tocsr(); v=np.empty((nu,NC),np.float32); w=np.empty((nu,NC),np.float32)
    for b in range(0,nu,2048):
        uu=U[b:b+2048]; idx=cc[C[b:b+2048]]
        v[b:b+2048]=np.take_along_axis(NH[uu].toarray(),idx,1)/ncnt[uu][:,None]
        if nm=='bl': w[b:b+2048]=np.take_along_axis(UH[uu].toarray(),idx,1)/ucnt[uu][:,None]
    out[f'nb_{nm}_frac']=v.ravel()
    if nm=='bl': out['user_bl_frac']=w.ravel()
# 가장 가까운 구매자 거리 (파일 순서, 본인 제외)
ui,ii=X.nonzero(); key=ii.astype(np.int64)*(NU+1)+rank[ui]; key.sort()
q_u=np.repeat(U,NC); q_i=C.ravel().astype(np.int64); q=q_i*(NU+1)+rank[q_u]
p=np.searchsorted(key,q)
def dist(pp):
    ok=(pp>=0)&(pp<len(key)); k=key[np.clip(pp,0,len(key)-1)]
    same=ok&(k//(NU+1)==q_i); d=np.abs(k%(NU+1)-rank[q_u]).astype(np.float64); d[~same]=1e6; d[d==0]=1e6; return d
d=np.minimum.reduce([dist(p-1),dist(p),dist(p+1),dist(p+2),dist(p-2)])
out['nearest_buyer_logd']=np.log1p(np.minimum(d,NU)).astype(np.float32)
np.savez(f'featx_{mode}.npz',**{k:np.asarray(v,np.float32) for k,v in out.items()}); print('saved',mode,list(out))
