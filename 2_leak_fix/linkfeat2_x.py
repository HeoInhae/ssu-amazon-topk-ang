"""연결 특징 2탄: 코사인/자카드/시간가중 동시구매 max, 최근 3개 상품과의 max, 이웃(±10) 상품과의 max"""
import sys, numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0,'.'); from feats import *; from nbr import order_rank
mode=sys.argv[1]; NC=200
t,tr,va=load_split(); tr=t if mode=='full' else tr; X=mat(tr).tocsr()
P=np.load(f'Pc2_{mode}.npy',mmap_mode='r')
pop=np.maximum(np.asarray(X.sum(0)).ravel(),1).astype(np.float32)
G=(X.T@X).tocsr(); G.setdiag(0); G.eliminate_zeros()
Gcos=(sp.diags(1/np.sqrt(pop))@G@sp.diags(1/np.sqrt(pop))).tocsr()
Gg=G.tocoo(); jac=Gg.data/(pop[Gg.row]+pop[Gg.col]-Gg.data); Gjac=sp.csr_matrix((jac.astype(np.float32),(Gg.row,Gg.col)),shape=G.shape)
# 시간가중 동시구매 (30일)
day=(tr.timestamp.values//864e5).astype(np.int64); rows=[];cols=[];w=[]
for u,idx in tr.groupby('user_id').indices.items():
    it=tr.item_id.values[idx]; d=day[idx]; a,b=np.triu_indices(len(it),1)
    rows.append(it[a]);cols.append(it[b]);w.append(np.exp(-np.abs(d[a]-d[b])/30))
S30=sp.csr_matrix((np.concatenate(w).astype(np.float32),(np.concatenate(rows),np.concatenate(cols))),shape=(NI,NI)); S30=(S30+S30.T).tocsr()
recent=tr.sort_values('timestamp').groupby('user_id').item_id.apply(lambda s:s.values[-3:])
order=order_rank(); rank=np.empty(NU,np.int64); rank[order]=np.arange(NU)
cd=pd.read_parquet(f'cand8_{mode}.parquet',columns=['user_id','item_id']); nu=len(cd)//NC
U=cd.user_id.values.reshape(nu,NC)[:,0]; C=cd.item_id.values.reshape(nu,NC)
K=['cos_max','jac_max','s30_max','recent_ease_max','recent_co_max','nb_ease_max','nb_co_max','nb_cos_max']
F={k:np.zeros((nu,NC),np.float32) for k in K}
for r in range(nu):
    u=U[r]; it=X.indices[X.indptr[u]:X.indptr[u+1]]; c=C[r]
    F['cos_max'][r]=Gcos[it][:,c].toarray().max(0); F['jac_max'][r]=Gjac[it][:,c].toarray().max(0); F['s30_max'][r]=S30[it][:,c].toarray().max(0)
    rc=recent[u]; F['recent_ease_max'][r]=np.asarray(P[rc][:,c]).max(0); F['recent_co_max'][r]=G[rc][:,c].toarray().max(0)
    p=rank[u]; nb=order[max(0,p-10):p+11]; nb=nb[nb!=u]
    nit=np.setdiff1d(np.unique(X.indices[np.concatenate([np.arange(X.indptr[v],X.indptr[v+1]) for v in nb])]),it)
    if len(nit):
        F['nb_ease_max'][r]=np.asarray(P[nit][:,c]).max(0); F['nb_co_max'][r]=G[nit][:,c].toarray().max(0); F['nb_cos_max'][r]=Gcos[nit][:,c].toarray().max(0)
    if r%8000==0: print(r,flush=True)
np.savez(f'linkf2x_{mode}.npz',**{k:v.ravel() for k,v in F.items()}); print('saved',mode,K)
