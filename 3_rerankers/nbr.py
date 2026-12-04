"""순서 이웃 점수: 파일 순서상 가까운 유저들이 산 상품을 거리 가중(exp(-|d|/tau))으로 합산"""
import sys, numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0,'.'); from feats import *
def order_rank():
    r=pd.read_parquet('/home/claude/exp/rev_order.parquet'); first=r.groupby('user_id').pos.min().sort_values()
    return first.index.values  # 파일 순서대로 user_id
def nbr_matrix(tau,K=None):
    order=order_rank(); K=K or int(tau*5); rank=np.empty(NU,np.int64); rank[order]=np.arange(NU)
    R=[];C=[];V=[]
    for d in range(-K,K+1):
        if d==0: continue
        a=np.arange(max(0,-d),min(NU,NU-d)); R.append(order[a]); C.append(order[a+d]); V.append(np.full(len(a),np.exp(-abs(d)/tau),np.float32))
    return sp.csr_matrix((np.concatenate(V),(np.concatenate(R),np.concatenate(C))),shape=(NU,NU))
if __name__=='__main__':
    sys.path.insert(0,'/home/claude'); from make_submission import recommend, recall_at_k
    _,tr,va=load_split(42); X=mat(tr); gt=va.groupby('user_id').item_id.apply(set).to_dict(); vu=np.array(sorted(gt))
    for tau in [2,5,10,30]:
        S=(nbr_matrix(tau)@X).tocsr()
        print('tau',tau,'Recall@20',round(recall_at_k(recommend(lambda u:S[u].toarray()+1e-9*np.arange(NI)[None,::-1],X,vu),vu,gt),4),flush=True)
