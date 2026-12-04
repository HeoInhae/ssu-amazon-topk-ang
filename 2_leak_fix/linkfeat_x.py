"""가장 강한 연결 특징(CEASE2 가중치·동시구매의 max/top3) + 출시일 특징"""
import sys, json, numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0,'.'); from feats import *
mode=sys.argv[1]; NC=200
t,tr,va=load_split(); tr=t if mode=='full' else tr; X=mat(tr).tocsr()
P=np.load(f'Pc2_{mode}.npy',mmap_mode='r')
G=(X.T@X).tocsr(); G.setdiag(0); G.eliminate_zeros(); pop=np.maximum(np.asarray(X.sum(0)).ravel(),1).astype(np.float32)
Gc=(sp.diags(1/pop)@G).tocsr()   # P(i | j)
cd=pd.read_parquet(f'cand8_{mode}.parquet',columns=['user_id','item_id']); nu=len(cd)//NC
U=cd.user_id.values.reshape(nu,NC)[:,0]; C=cd.item_id.values.reshape(nu,NC)
F={k:np.zeros((nu,NC),np.float32) for k in ['ease_max','ease_top3','ease_maxshare','co_max','cond_max','co_nlinks']}
for r in range(nu):
    it=X.indices[X.indptr[U[r]]:X.indptr[U[r]+1]]; c=C[r]
    B=np.asarray(P[it][:,c]); Bs=np.sort(B,0)
    F['ease_max'][r]=Bs[-1]; F['ease_top3'][r]=Bs[-3:].sum(0); tot=np.clip(B,0,None).sum(0); F['ease_maxshare'][r]=np.clip(Bs[-1],0,None)/(tot+1e-6)
    g=G[it][:,c].toarray(); F['co_max'][r]=g.max(0); F['co_nlinks'][r]=(g>0).sum(0); F['cond_max'][r]=Gc[it][:,c].toarray().max(0)
    if r%8000==0: print(r,flush=True)
# 출시일 특징
dfa=np.full(NI,np.nan)
for l in open(D+'item_meta.jsonl'):
    m=json.loads(l); s=(m.get('details') or {}).get('Date First Available')
    if s:
        try: dfa[m['item_id']]=pd.Timestamp(s).value/1e6
        except Exception: pass
ts=tr.groupby('user_id').timestamp.agg(['min','max','median']).reindex(range(NU))
day=864e5; rel=dfa[C]
F['rel_after_ulast']=((rel-ts['max'].values[U][:,None])/day).astype(np.float32)
F['rel_before_ufirst']=((ts['min'].values[U][:,None]-rel)/day).astype(np.float32)
F['rel_vs_umed']=((ts['median'].values[U][:,None]-rel)/day).astype(np.float32)
np.savez(f'linkfx_{mode}.npz',**{k:np.nan_to_num(v,nan=-9999).ravel().astype(np.float32) for k,v in F.items()}); print('saved',mode,list(F))
