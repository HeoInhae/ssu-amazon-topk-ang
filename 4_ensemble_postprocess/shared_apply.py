"""임의의 기반 제출 파일에 v33(공유 이벤트) + v34(경계) 보정을 적용"""
import sys, pandas as pd
sys.path.insert(0,'/home/claude/v34share/share_v34_lb008551')
from shared_events import retrieve_shared, recommend
from patterns import boundary_candidates, boundary_items, extend
base_path,out=sys.argv[1],sys.argv[2]
full=pd.read_csv('/home/claude/data/train.csv'); test=pd.read_csv('/home/claude/data/test.csv'); base=pd.read_csv(base_path)
base=base.set_index('user_id').loc[test.user_id].reset_index()
trusted,_=retrieve_shared(full); options=boundary_candidates(full); seen=full.groupby('user_id').item_id.apply(set).to_dict()
res=base.copy(); n=0
for idx,(user,text) in enumerate(base.itertuples(index=False,name=None)):
    old=list(map(int,text.split())); mid=recommend(user,old,trusted)
    if set(mid)==set(old): mid=old
    new=extend(mid,trusted.get(user,{}),boundary_items(options.get(user,{}),1))
    assert len(new)==len(set(new))==20 and not seen[user].intersection(new)
    n+=len(set(new)-set(old)); res.iat[idx,1]=' '.join(map(str,new))
res.to_csv(out,index=False,lineterminator='\n'); print(out,'replaced items',n)
