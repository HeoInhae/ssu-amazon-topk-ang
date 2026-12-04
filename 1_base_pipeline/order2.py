import sys, json, numpy as np, pandas as pd
sys.path.insert(0,'.'); from feats import *
t=pd.read_csv(D+'train.csv')
ru=[];ri=[]
for line in open(D+'train_reviews.jsonl'):
    j=json.loads(line); ru.append(j['user_id']); ri.append(j['item_id'])
r=pd.DataFrame({'user_id':ru,'item_id':ri}); r['pos']=np.arange(len(r))
print('same order as train.csv:',(r.user_id.values==t.user_id.values).mean(),(r.item_id.values==t.item_id.values).mean())
print('first 30 users:',r.user_id.values[:30].tolist())
print('user blocks:',(r.user_id!=r.user_id.shift()).sum())
print('item blocks:',(r.item_id!=r.item_id.shift()).sum(),'items',r.item_id.nunique())
r.to_parquet('rev_order.parquet')
