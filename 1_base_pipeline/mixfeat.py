"""이웃 섞은 프로필 기반 점수 + 이웃 상품 임베딩 유사도 특징"""
import sys, os, numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0,'.'); from feats import *; from nbr import nbr_matrix, order_rank
mode=sys.argv[1]; NC=200; BETA=1.5
t,tr,va=load_split(); tr=t if mode=='full' else tr; X=mat(tr); Xc=X.tocsr()
NB=nbr_matrix(10,K=50).tocsr(); NBn=normalize(NB,norm='l1').tocsr(); Xmix=(Xc+BETA*(NBn@Xc)).tocsr()
# RP3 (candgen과 동일)
du=np.asarray(X.sum(1)).ravel(); di=np.asarray(X.sum(0)).ravel()
Pui=(sp.diags(1/np.maximum(du,1))@X).power(.8); Piu=(sp.diags(1/np.maximum(di,1))@X.T.tocsr()).power(.8)
W=((Piu@Pui).tocsr()@sp.diags(1/np.power(np.maximum(di,1),.2))).tocsr(); W.setdiag(0)
V=content_matrix(*item_text()[:5]).tocsr(); VT=V.T.tocsr()
d=np.load(f'ials_{mode}.npz'); Ui,Vi=d['U'],d['V']; Ui_mix=Ui+BETA*(NBn@Ui)
d=np.load(f'lgcn_{mode}.npz'); Ul,Vl=d['U'],d['V']; Ul_mix=Ul+BETA*(NBn@Ul)
cd=pd.read_parquet(f'cand7_{mode}.parquet',columns=['user_id','item_id']); nu=len(cd)//NC
U=cd.user_id.values.reshape(nu,NC)[:,0]; C=cd.item_id.values.reshape(nu,NC)
z=lambda a:(a-a.mean(1,keepdims=True))/(a.std(1,keepdims=True)+1e-9)
out={k:np.empty((nu,NC),np.float32) for k in ['rp3mix','contmix','ialsmix','lgcnmix']}
for b in range(0,nu,1024):
    u=U[b:b+1024]; c=C[b:b+1024]; tk=lambda a:np.take_along_axis(z(a),c,1)
    out['rp3mix'][b:b+1024]=tk((Xmix[u]@W).toarray()); out['contmix'][b:b+1024]=tk((normalize(Xmix[u]@V)@VT).toarray())
    out['ialsmix'][b:b+1024]=tk(Ui_mix[u]@Vi.T); out['lgcnmix'][b:b+1024]=tk(Ul_mix[u]@Vl.T)
print('mix scores done',flush=True)
# 이웃(앞뒤 5명) 상품과의 임베딩 유사도
order=order_rank(); rank=np.empty(NU,np.int64); rank[order]=np.arange(NU)
E=np.load(__import__('os').environ.get('EMB_DIR','emb')+'/item_emb.npz')
for k in ['img','st']:
    Em=E[k].astype(np.float32); Em/=np.maximum(np.linalg.norm(Em,axis=1,keepdims=True),1e-6)
    mx=np.empty((nu,NC),np.float32); mn=np.empty((nu,NC),np.float32)
    for r in range(nu):
        p=rank[U[r]]; nb=order[max(0,p-5):p+6]; nb=nb[nb!=U[r]]
        it=np.unique(np.concatenate([Xc.indices[Xc.indptr[v]:Xc.indptr[v+1]] for v in nb]))
        S=Em[C[r]]@Em[it].T; mx[r]=S.max(1); mn[r]=np.sort(S,1)[:,-5:].mean(1)
    out[f'nbemb_{k}_max']=mx; out[f'nbemb_{k}_top5']=mn; print(k,flush=True)
np.savez(f'mixf_{mode}.npz',**{k:v.ravel() for k,v in out.items()}); print('saved',mode)
