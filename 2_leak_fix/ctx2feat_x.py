"""맥락 특징 2탄: 모델 합의 투표, 상위 후보 내 같은 브랜드/카테고리 수, 상위5 연결, 연결 밀도, 후보 내 인기 순위"""
import sys, numpy as np, pandas as pd, scipy.sparse as sp, pyarrow.parquet as pq
sys.path.insert(0,'.'); from feats import *
mode=sys.argv[1]; NC=200
t,tr,va=load_split(); tr=t if mode=='full' else tr; X=mat(tr).tocsr()
pop=np.maximum(np.asarray(X.sum(0)).ravel(),1).astype(np.float32)
G=(X.T@X).tocsr(); G.setdiag(0); G.eliminate_zeros(); Gcos=(sp.diags(1/np.sqrt(pop))@G@sp.diags(1/np.sqrt(pop))).tocsr()
title,store,cats,dept,fx,rows=item_text(); cb=pd.factorize(pd.Series(store))[0]; cl=pd.factorize(pd.Series([(m.get('categories') or ['none'])[-1] for m in rows]))[0]
col=lambda c: pq.read_table(f'cand8_{mode}.parquet',columns=[c]).column(0).to_numpy()
u=col('user_id'); it=col('item_id'); nu=len(u)//NC; U=u.reshape(nu,NC)[:,0]; C=it.reshape(nu,NC)
_FX=np.load(f'fixc2_{mode}.npz'); S={c:(_FX[c] if c in _FX.files else col(c)).reshape(nu,NC) for c in ['ease','rp3','cont','ials','lgcn','cease2','cease2mix','easemix','nbraw','base']}
S['iknn']=np.load(f'sc7_iknn_{mode}.npy').reshape(nu,NC); S['cease']=np.load(f'sc7_cease_{mode}.npy').reshape(nu,NC)
S['ctt']=np.load(f'cttf_{mode}.npz')['ctt'].reshape(nu,NC); S['freedom']=np.load(f'freedomf_{mode}.npz')['freedom'].reshape(nu,NC)
S['cease2t']=np.load(f'c2tfx_{mode}.npz')['cease2t'].reshape(nu,NC)
R={k:(-v).argsort(1).argsort(1) for k,v in S.items()}
F={}
F['vote10']=sum((r<10) for k,r in R.items() if k!='base').astype(np.float32)
F['vote30']=sum((r<30) for k,r in R.items() if k!='base').astype(np.float32)
F['vote60']=sum((r<60) for k,r in R.items() if k!='base').astype(np.float32)
allr=np.stack([r for k,r in R.items() if k!='base']); F['rank_med']=np.median(allr,0).astype(np.float32); F['rank_min']=allr.min(0).astype(np.float32); F['rank_std']=allr.std(0).astype(np.float32)
del allr
top=np.argsort(-S['base'],1)[:,:30]; topi=np.take_along_axis(C,top,1)
F['top30_same_brand']=(cb[C][:,:,None]==cb[topi][:,None,:]).sum(2).astype(np.float32)
F['top30_same_leaf']=(cl[C][:,:,None]==cl[topi][:,None,:]).sum(2).astype(np.float32)
F['ctx5_cos_sum']=np.zeros((nu,NC),np.float32); F['ctx_dense']=np.zeros((nu,NC),np.float32)
for r in range(nu):
    g=Gcos[C[r]][:,topi[r]].toarray(); F['ctx5_cos_sum'][r]=g[:,:5].sum(1); F['ctx_dense'][r]=(g>0.05).sum(1)
F['pop_rank_in_cand']=(-pop[C]).argsort(1).argsort(1).astype(np.float32)
np.savez(f'ctx2fx_{mode}.npz',**{k:np.asarray(v,np.float32).ravel() for k,v in F.items()}); print('saved',mode,list(F))
