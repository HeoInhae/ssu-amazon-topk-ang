"""리뷰 특징 (user_id,item_id로 올바르게 연결): 유저 리뷰 vs 상품 리뷰 유사도, LSA 최대 연결, 리뷰어/상품 리뷰 통계"""
import sys, json, numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0,'.'); from feats import *
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
mode=sys.argv[1]; NC=200
t,tr,va=load_split(); tr=t if mode=='full' else tr; X=mat(tr).tocsr()
keep=set(zip(tr.user_id.values,tr.item_id.values))
U_=[];I_=[];T_=[];H_=[];V_=[]
for line in open(D+'train_reviews.jsonl'):
    j=json.loads(line); key=(j['user_id'],j['item_id'])
    if key in keep:
        U_.append(key[0]); I_.append(key[1]); T_.append(((j.get('title') or '')+' '+(j.get('text') or ''))[:2000]); H_.append(j.get('helpful_vote') or 0); V_.append(bool(j.get('verified_purchase')))
U_=np.array(U_); I_=np.array(I_); L=np.array([len(x) for x in T_],np.float32); H_=np.array(H_,np.float32); V_=np.array(V_,np.float32)
print('reviews kept',len(U_),'of train pairs',len(keep),flush=True)
tv=TfidfVectorizer(min_df=5,max_df=0.3,max_features=60000,sublinear_tf=True,stop_words='english',dtype=np.float32)
RV=tv.fit_transform(T_); del T_
Ai=sp.csr_matrix((np.ones(len(U_),np.float32),(I_,np.arange(len(U_)))),shape=(NI,len(U_)))
Au=sp.csr_matrix((np.ones(len(U_),np.float32),(U_,np.arange(len(U_)))),shape=(NU,len(U_)))
IV=normalize(Ai@RV).tocsr(); UV=normalize(Au@RV).tocsr(); IVT=IV.T.tocsr()
lsa=TruncatedSVD(128,random_state=0).fit(IV); IE=normalize(lsa.transform(IV)).astype(np.float32)
UE=normalize(X@IE).astype(np.float32)   # 유저 = 산 상품들의 리뷰-LSA 평균
# 통계
cntu=np.maximum(np.asarray(Au.sum(1)).ravel(),1); cnti=np.maximum(np.asarray(Ai.sum(1)).ravel(),1)
u_len=np.asarray(Au@L).ravel()/cntu; u_help=np.asarray(Au@np.log1p(H_)).ravel()/cntu; u_ver=np.asarray(Au@V_).ravel()/cntu
i_len=np.asarray(Ai@L).ravel()/cnti; i_help=np.asarray(Ai@np.log1p(H_)).ravel()/cnti; i_ver=np.asarray(Ai@V_).ravel()/cnti
cd=pd.read_parquet(f'cand7_{mode}.parquet',columns=['user_id','item_id']); nu=len(cd)//NC
U=cd.user_id.values.reshape(nu,NC)[:,0]; C=cd.item_id.values.reshape(nu,NC)
F={k:np.zeros((nu,NC),np.float32) for k in ['rv_ui','rv_uiv','rv_lsa_prof','rv_lsa_max','rv_lsa_top3']}
for b in range(0,nu,1024):
    u=U[b:b+1024]; c=C[b:b+1024]
    F['rv_ui'][b:b+1024]=np.take_along_axis((UV[u]@IVT).toarray(),c,1)
    F['rv_uiv'][b:b+1024]=np.take_along_axis((normalize(X[u]@IV)@IVT).toarray(),c,1)
    F['rv_lsa_prof'][b:b+1024]=np.take_along_axis(UE[u]@IE.T,c,1)
for r in range(nu):
    it=X.indices[X.indptr[U[r]]:X.indptr[U[r]+1]]; S=IE[C[r]]@IE[it].T; Ss=np.sort(S,1)
    F['rv_lsa_max'][r]=Ss[:,-1]; F['rv_lsa_top3'][r]=Ss[:,-3:].mean(1)
F['u_revlen']=np.repeat(np.log1p(u_len[U])[:,None],NC,1); F['u_help']=np.repeat(u_help[U][:,None],NC,1); F['u_ver']=np.repeat(u_ver[U][:,None],NC,1)
F['i_revlen']=np.log1p(i_len[C]); F['i_help']=i_help[C]; F['i_ver']=i_ver[C]
np.savez(f'revf_{mode}.npz',**{k:np.asarray(v,np.float32).ravel() for k,v in F.items()}); print('saved',mode,list(F))
