import sys, json, numpy as np, scipy.sparse as sp, scipy.linalg as sl, pandas as pd
sys.path.insert(0,'.'); sys.path.insert(0,'/home/claude'); from feats import *; from make_submission import recommend, recall_at_k
from sklearn.feature_extraction.text import CountVectorizer
MODE=sys.argv[1]; t_,tr,va=load_split(); tr=t_ if MODE=='full' else tr; X=mat(tr); Xc=X.tocsr(); gt=va.groupby('user_id').item_id.apply(set).to_dict(); vu=np.array(sorted(gt))
title,store,cats,dept,featx,rows=item_text()
kw=dict(a=2,b=.5,c=.5,d=.7,e=0,f=0,g=0,h=0.6,lam=400,i=0,j=0,s=0,k=10); kw.update(i=.3,j=.3,s=.3,k=10)
def oh(lst,minc=2):
    s=pd.Series(lst); vc=s.value_counts(); s=s.where(s.map(vc)>=minc); codes,u=pd.factorize(s)
    m=codes>=0; return sp.csr_matrix((np.ones(m.sum(),np.float32),(codes[m],np.arange(NI)[m])),shape=(len(u),NI))
cv=lambda docs,mn=5,mx=0.05: CountVectorizer(min_df=mn,max_df=mx,binary=True,stop_words='english',dtype=np.float32).fit_transform(docs).T.tocsr()
H={}
H['a']=oh(store); H['b']=oh([(m.get('categories') or ['none'])[-1] for m in rows]); H['c']=oh([' '.join((m.get('categories') or [])[:4]) for m in rows])
H['d']=cv(title)
if kw['e']: H['e']=oh(dept)
if kw['f']:
    p=np.array([m.get('price') or np.nan for m in rows]); q=pd.qcut(np.log1p(p),20,labels=False,duplicates='drop')
    cat2=[' '.join((m.get('categories') or [])[:3]) for m in rows]
    H['f']=oh([f'{c}|{int(x)}' if x==x else None for c,x in zip(cat2,q)])
if kw['g']: H['g']=cv([' '.join(m.get('features') or []) for m in rows])
if kw['h']:
    t=pd.read_csv(D+'train.csv'); docs=['']*NI; keep=set(tr.index)
    txt=[[] for _ in range(NI)]
    keep2=set(zip(tr.user_id.values,tr.item_id.values))
    for line in open(D+'train_reviews.jsonl'):
        j=json.loads(line)
        if (j['user_id'],j['item_id']) in keep2: txt[j['item_id']].append(j.get('text') or '')
    H['h']=cv([' '.join(x) for x in txt],mn=20,mx=0.02)
EMB=np.load('/home/claude/emb/item_emb.npz')
def knn_rows(name,k):
    E=EMB[name].astype(np.float32); E/=np.maximum(np.linalg.norm(E,axis=1,keepdims=True),1e-6)
    R=[];C=[]
    for b0 in range(0,NI,2048):
        S=E[b0:b0+2048]@E.T; S[np.arange(len(S)),np.arange(b0,b0+len(S))]=-1
        nb=np.argpartition(-S,k,1)[:,:k]; R.append(np.repeat(np.arange(b0,b0+len(S)),k+1)); C.append(np.hstack([np.arange(b0,b0+len(S))[:,None],nb]).ravel())
    return sp.csr_matrix((np.ones(sum(len(r) for r in R),np.float32),(np.concatenate(R),np.concatenate(C))),shape=(NI,NI))
K=int(kw['k'])
for key,name in [('i','img'),('j','clip_txt'),('s','st')]:
    if kw[key]: H[key]=knn_rows(name,K)
Xa=sp.vstack([X]+[kw[k]*H[k] for k in H if kw[k]]).tocsr()
G=(Xa.T@Xa).toarray().astype(np.float32); G[np.diag_indices(NI)]+=kw['lam']
P=sl.inv(G,overwrite_a=True,check_finite=False); del G; d=np.diag(P).copy(); P/=-d; P[np.diag_indices(NI)]=0
np.save(f'Pc3_{MODE}.npy',P); print('saved',MODE)
