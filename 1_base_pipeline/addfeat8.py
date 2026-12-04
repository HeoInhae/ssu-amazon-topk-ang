import sys, os, json, numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from feats import *
mode=sys.argv[1]
t,tr,va=load_split()
if mode=='full': tr=t
tr=tr.reset_index()  # keep original row index -> review row
X=mat(tr); Xc=X.tocsr(); di=np.asarray(X.sum(0)).ravel(); du=np.asarray(X.sum(1)).ravel()
# 1) 시간가중 동시구매 item-item
day=(tr.timestamp.values//864e5).astype(np.int64)
rows=[];cols=[];w3=[];w30=[]
for u,idx in tr.groupby('user_id').indices.items():
    it=tr.item_id.values[idx]; d=day[idx]; n=len(it)
    a,b=np.triu_indices(n,1); dd=np.abs(d[a]-d[b])
    rows.append(it[a]);cols.append(it[b]);w3.append(np.exp(-dd/3));w30.append(np.exp(-dd/30))
r=np.concatenate(rows);c=np.concatenate(cols)
def sym(w):
    S=sp.csr_matrix((np.concatenate(w).astype(np.float32),(r,c)),shape=(NI,NI)); S=S+S.T
    return (sp.diags(1/np.sqrt(np.maximum(di,1)))@S@sp.diags(1/np.sqrt(np.maximum(di,1)))).tocsr()
S3=sym(w3);S30=sym(w30)
Xn=normalize(X).tocsr(); XnT=Xn.T.tocsr()
# 3) 리뷰 텍스트
want=set(tr['index'].values); txt=[]
for k,line in enumerate(open(D+'train_reviews.jsonl')):
    if k in want: j=json.loads(line); txt.append((k,(j.get('title') or '')+' '+(j.get('text') or '')))
txt=dict(txt); docs=[txt[k] for k in tr['index'].values]
tv=TfidfVectorizer(min_df=5,max_features=80000,sublinear_tf=True,stop_words='english',dtype=np.float32)
RV=tv.fit_transform(docs); del docs,txt; print('RV',RV.shape,flush=True)                      # review x vocab
A_i=sp.csr_matrix((np.ones(len(tr),np.float32),(tr.item_id.values,np.arange(len(tr)))),shape=(NI,len(tr)))
A_u=sp.csr_matrix((np.ones(len(tr),np.float32),(tr.user_id.values,np.arange(len(tr)))),shape=(NU,len(tr)))
IV=normalize(A_i@RV); UV=normalize(A_u@RV)    # 아이템=받은 리뷰 합, 유저=쓴 리뷰 합
IVT=IV.T.tocsr()
cd=pd.read_parquet(f'cand7_{mode}.parquet')
u=cd.user_id.values; i=cd.item_id.values
def pair(Ua,Ib,bs=500000):
    out=np.empty(len(u),np.float32)
    for s in range(0,len(u),bs):
        uu=u[s:s+bs]; ii=i[s:s+bs]
        out[s:s+bs]=np.asarray(Ua[uu].multiply(Ib[ii]).sum(1)).ravel()
    return out
def lookup(M,bs=200000):
    out=np.empty(len(u),np.float32); M=M.tocsr()
    for s in range(0,len(u),bs):
        out[s:s+bs]=np.asarray(M[u[s:s+bs],i[s:s+bs]]).ravel()
    return out
NC=200; nu_=len(u)//NC; U2=u.reshape(nu_,NC)[:,0]; C2=i.reshape(nu_,NC)
assert (u.reshape(nu_,NC)==U2[:,None]).all()
co3=np.empty((nu_,NC),np.float32); co30=co3.copy(); uk=co3.copy(); ruv=co3.copy(); ruiv=co3.copy()
for s0 in range(0,nu_,1024):
    uu=U2[s0:s0+1024]; cc=C2[s0:s0+1024]; Xu=Xc[uu]
    co3[s0:s0+1024]=np.take_along_axis((Xu@S3).toarray(),cc,1)
    co30[s0:s0+1024]=np.take_along_axis((Xu@S30).toarray(),cc,1)
    sim=(Xn[uu]@XnT).toarray(); sim[np.arange(len(uu)),uu]=0
    th=-np.partition(-sim,100,1)[:,100:101]; sim[sim<th]=0
    uk[s0:s0+1024]=np.take_along_axis(sp.csr_matrix(sim)@X,cc,1) if False else np.take_along_axis(np.asarray(sp.csr_matrix(sim)@Xc.toarray() if False else (sp.csr_matrix(sim)@Xc).toarray()),cc,1)
    ruv[s0:s0+1024]=np.take_along_axis((UV[uu]@IVT).toarray(),cc,1)
    ruiv[s0:s0+1024]=np.take_along_axis((normalize(Xu@IV)@IVT).toarray(),cc,1)
    if s0%8192==0: print(s0,flush=True)
cd['co3']=co3.ravel(); cd['co30']=co30.ravel(); cd['uknn']=uk.ravel()
cd['rev_uv']=ruv.ravel(); cd['rev_uiv']=ruiv.ravel()
for k in ['co3','co30','uknn','rev_uv','rev_uiv']:
    g=cd.groupby('user_id')[k]; cd[k+'_z']=((cd[k]-g.transform('mean'))/(g.transform('std')+1e-9)).astype(np.float32)
cd.to_parquet(f'cand8_{mode}.parquet'); print('done',cd.shape)
