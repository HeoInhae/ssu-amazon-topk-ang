import os, sys, json, numpy as np, scipy.sparse as sp, scipy.linalg as sl, pandas as pd
sys.path.insert(0,'.'); sys.path.insert(0,'/home/claude'); from feats import *; from make_submission import recommend, recall_at_k
from sklearn.feature_extraction.text import CountVectorizer
MODE=sys.argv[1]; t_,tr,va=load_split(); tr=t_ if MODE=='full' else tr; X=mat(tr); Xc=X.tocsr(); gt=va.groupby('user_id').item_id.apply(set).to_dict(); vu=np.array(sorted(gt))
title,store,cats,dept,featx,rows=item_text()
kw=dict(a=2,b=.5,c=.5,d=.7,e=0,f=0,g=0,h=0.6,lam=400)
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
    keep2=set(zip(tr.user_id.values,tr.item_id.values)); LEAK=os.environ.get('LEAK')=='1'
    for k,line in enumerate(open(D+'train_reviews.jsonl')):
        if LEAK:
            if k in keep: j=json.loads(line); txt[j['item_id']].append(j.get('text') or '')
        else:
            j=json.loads(line)
            if (j['user_id'],j['item_id']) in keep2: txt[j['item_id']].append(j.get('text') or '')
    H['h']=cv([' '.join(x) for x in txt],mn=20,mx=0.02)
Xa=sp.vstack([X]+[kw[k]*H[k] for k in H if kw[k]]).tocsr()
G=(Xa.T@Xa).toarray().astype(np.float32); G[np.diag_indices(NI)]+=kw['lam']
P=sl.inv(G,overwrite_a=True,check_finite=False); del G; d=np.diag(P).copy(); P/=-d; P[np.diag_indices(NI)]=0
Xc=X.tocsr(); h=0; den=0
for b in range(0,len(vu),2048):
    u=vu[b:b+2048]; S=np.asarray(Xc[u]@P); S[Xc[u].toarray()>0]=-1e9; top=np.argpartition(-S,20,1)[:,:20]
    for x,tp in zip(u,top): g=gt[x]; h+=len(g&set(tp.tolist())); den+=min(len(g),20)
print('LEAK',os.environ.get('LEAK'),'CEASE2 Recall@20',round(h/den,5),flush=True)
if os.environ.get('SAVE')=='1': np.save(f'Pc2_{MODE}.npy',P); print('saved',MODE)
