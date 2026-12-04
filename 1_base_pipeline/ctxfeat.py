"""맥락 특징(상위 후보들과의 연결) + 계절성 + 가격 상대 위치"""
import sys, json, numpy as np, pandas as pd, scipy.sparse as sp, pyarrow.parquet as pq
sys.path.insert(0,'.'); from feats import *
mode=sys.argv[1]; NC=200
t,tr,va=load_split(); tr=t if mode=='full' else tr; X=mat(tr).tocsr()
pop=np.maximum(np.asarray(X.sum(0)).ravel(),1).astype(np.float32)
G=(X.T@X).tocsr(); G.setdiag(0); G.eliminate_zeros(); Gcos=(sp.diags(1/np.sqrt(pop))@G@sp.diags(1/np.sqrt(pop))).tocsr()
E=np.load(__import__('os').environ.get('EMB_DIR','emb')+'/item_emb.npz')['img'].astype(np.float32); E/=np.maximum(np.linalg.norm(E,axis=1,keepdims=True),1e-6)
col=lambda c: pq.read_table(f'cand7_{mode}.parquet',columns=[c]).column(0).to_numpy()
u=col('user_id'); it=col('item_id'); base=col('base'); nu=len(u)//NC
U=u.reshape(nu,NC)[:,0]; C=it.reshape(nu,NC); B=base.reshape(nu,NC)
F={k:np.zeros((nu,NC),np.float32) for k in ['ctx_co_sum','ctx_co_max','ctx_cos_sum','ctx_cos_max','ctx_img_mean','ctx_img_max']}
for r in range(nu):
    c=C[r]; top=c[np.argsort(-B[r])[:30]]
    g=G[c][:,top].toarray(); F['ctx_co_sum'][r]=g.sum(1); F['ctx_co_max'][r]=g.max(1)
    g=Gcos[c][:,top].toarray(); F['ctx_cos_sum'][r]=g.sum(1); F['ctx_cos_max'][r]=g.max(1)
    S=E[c]@E[top[:10]].T; S[S>0.9999]=np.nan; F['ctx_img_mean'][r]=np.nanmean(S,1); F['ctx_img_max'][r]=np.nanmax(S,1)
    if r%8000==0: print(r,flush=True)
# 계절성 (월 분포)
mo=pd.to_datetime(tr.timestamp,unit='ms').dt.month.values-1
IM=sp.csr_matrix((np.ones(len(tr),np.float32),(tr.item_id.values,mo)),shape=(NI,12)).toarray()+0.5; IM/=IM.sum(1,keepdims=True)
UM=sp.csr_matrix((np.ones(len(tr),np.float32),(tr.user_id.values,mo)),shape=(NU,12)).toarray()+0.2; UM/=UM.sum(1,keepdims=True)
gm=np.bincount(mo,minlength=12)/len(mo)
F['season_dot']=(UM[U][:,None,:]*IM[C]).sum(2)/((UM[U][:,None,:]*gm).sum(2))
F['item_season_conc']=(IM**2).sum(1)[C]
# 가격 상대 위치
price=np.full(NI,np.nan,np.float32)
for l in open(D+'item_meta.jsonl'):
    m=json.loads(l); 
    try: price[m['item_id']]=float(m.get('price'))
    except Exception: pass
lp=np.log1p(price); s=pd.Series(lp[tr.item_id.values]); g=s.groupby(tr.user_id.values)
um=g.mean().reindex(range(NU)).values; us=g.std().reindex(range(NU)).values; umin=g.min().reindex(range(NU)).values; umax=g.max().reindex(range(NU)).values
F['price_z']=np.nan_to_num((lp[C]-um[U][:,None])/(np.nan_to_num(us[U],nan=0.5)[:,None]+0.1),nan=0)
F['price_in_range']=np.nan_to_num(((lp[C]>=umin[U][:,None])&(lp[C]<=umax[U][:,None])).astype(np.float32),nan=0)
np.savez(f'ctxf_{mode}.npz',**{k:np.nan_to_num(np.asarray(v,np.float32)).ravel() for k,v in F.items()}); print('saved',mode,list(F))
