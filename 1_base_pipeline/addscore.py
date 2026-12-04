"""후보에 추가 모델 점수 열을 붙여 npy로 저장: ease 변형, itemknn"""
import sys, os, numpy as np, scipy.sparse as sp, scipy.linalg as sl, pandas as pd
sys.path.insert(0,'.'); sys.path.insert(0,'.'); from feats import *; from make_submission import score_itemknn
mode,name=sys.argv[1],sys.argv[2]; NC=200
t,tr,va=load_split(); tr=t if mode=='full' else tr; X=mat(tr); Xc=X.tocsr()
cd=pd.read_parquet(f'cand{os.environ.get('CAND','5')}_{mode}.parquet',columns=['user_id','item_id']); nu=len(cd)//NC
U=cd.user_id.values.reshape(nu,NC)[:,0]; C=cd.item_id.values.reshape(nu,NC)
if name.startswith('ease'):
    lam=float(name[4:]); G=(X.T@X).toarray().astype(np.float32); G[np.diag_indices(NI)]+=lam
    P=sl.inv(G,overwrite_a=True,check_finite=False); del G; d=np.diag(P).copy(); P/=-d; P[np.diag_indices(NI)]=0
    f=lambda u:np.asarray(Xc[u]@P)
elif name=='cease3':
    P=np.load(f'Pc3_{mode}.npy',mmap_mode='r'); f=lambda u:np.asarray(Xc[u]@P)
elif name=='cease':
    P=np.load(f'Pc_{mode}.npy',mmap_mode='r'); f=lambda u:np.asarray(Xc[u]@P)
elif name=='cease2':
    P=np.load(f'Pc2_{mode}.npy',mmap_mode='r'); f=lambda u:np.asarray(Xc[u]@P)
elif name=='iknn': f=score_itemknn(X,topn=200,shrink=5)
def z(a): return (a-a.mean(1,keepdims=True))/(a.std(1,keepdims=True)+1e-9)
out=np.empty((nu,NC),np.float32)
for b in range(0,nu,1024):
    out[b:b+1024]=np.take_along_axis(z(f(U[b:b+1024])),C[b:b+1024],1)
np.save(f'sc{os.environ.get('CAND','5')}_{name}_{mode}.npy',out.ravel()); print('saved',name,mode,flush=True)
