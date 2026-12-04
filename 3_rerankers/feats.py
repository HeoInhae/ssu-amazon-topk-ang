import json, numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
D='/home/claude/data/'; NU,NI=36043,19547
def load_split(seed=None):
    import os; seed=int(os.environ.get('SPLIT_SEED',42)) if seed is None else seed
    t=pd.read_csv(D+'train.csv'); rng=np.random.default_rng(seed); is_val=np.zeros(len(t),bool)
    for _,idx in t.groupby('user_id').indices.items():
        is_val[rng.choice(idx,max(1,round(len(idx)*float(os.environ.get('HOLD',0.1)))),replace=False)]=True
    return t, t[~is_val], t[is_val]
def mat(df): return sp.csr_matrix((np.ones(len(df),np.float32),(df.user_id.values,df.item_id.values)),shape=(NU,NI))
def item_text():
    rows=[None]*NI
    for line in open(D+'item_meta.jsonl'):
        m=json.loads(line); rows[m['item_id']]=m
    title=[(m.get('title') or '') for m in rows]
    store=[('store_'+(m.get('store') or 'none').lower().replace(' ','_')) for m in rows]
    cats=[' '.join('cat_'+c.lower().replace(' ','_').replace(',','') for c in (m.get('categories') or [])) for m in rows]
    dept=[('dept_'+str((m.get('details') or {}).get('Department','none')).lower().replace(' ','_')) for m in rows]
    feats=[' '.join((m.get('features') or [])[:6]) for m in rows]
    return title,store,cats,dept,feats,rows
def content_matrix(title,store,cats,dept,feats,w=(1,1,1,1,0.5)):
    parts=[]
    tv=TfidfVectorizer(min_df=2,ngram_range=(1,2),max_features=100000,sublinear_tf=True,stop_words='english')
    parts.append(w[0]*tv.fit_transform(title))
    tok=TfidfVectorizer(token_pattern=r'\S+',lowercase=False,min_df=1)
    parts.append(w[1]*tok.fit_transform(store))
    parts.append(w[2]*TfidfVectorizer(token_pattern=r'\S+',lowercase=False).fit_transform(cats))
    parts.append(w[3]*TfidfVectorizer(token_pattern=r'\S+',lowercase=False).fit_transform(dept))
    if w[4]: parts.append(w[4]*TfidfVectorizer(min_df=3,max_features=50000,sublinear_tf=True,stop_words='english').fit_transform(feats))
    return normalize(sp.hstack([normalize(p) for p in parts]).tocsr())
