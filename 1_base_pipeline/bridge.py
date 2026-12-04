import sys, numpy as np, pandas as pd, scipy.sparse as sp, pyarrow.parquet as pq
sys.path.insert(0,'.'); from feats import *; from nbr import order_rank
mode=sys.argv[1]; NC=200
t,tr,va=load_split(); tr=t if mode=='full' else tr; X=mat(tr).tocsr()
order=order_rank(); rank=np.empty(NU,np.int64); rank[order]=np.arange(NU)
def side(lo,hi):   # 유저 u 에 대해 파일 순서 offset lo..hi 이웃들의 구매 합
    r=[];c=[]
    for d in range(lo,hi+1):
        a=np.arange(max(0,-d),min(NU,NU-d)); r.append(order[a]); c.append(order[a+d])
    return (sp.csr_matrix((np.ones(sum(len(x) for x in r),np.float32),(np.concatenate(r),np.concatenate(c))),shape=(NU,NU))@X).tocsr()
cd=pd.read_parquet(f'cand7_{mode}.parquet',columns=['user_id','item_id']); nu=len(cd)//NC
U=cd.user_id.values.reshape(nu,NC)[:,0]; C=cd.item_id.values.reshape(nu,NC)
def take(M):
    v=np.empty((nu,NC),np.float32)
    for b in range(0,nu,2048): v[b:b+2048]=np.take_along_axis(M[U[b:b+2048]].toarray(),C[b:b+2048],1)
    return v
F={}
for k in [1,2,3,5,10]:
    L=take(side(-k,-1)); R=take(side(1,k)); F[f'br{k}']=np.minimum(L,R); F[f'brany{k}']=((L>0)&(R>0)).astype(np.float32)
    if k<=3: F[f'L{k}']=L; F[f'R{k}']=R
np.savez(f'bridgef_{mode}.npz',**{k:v.ravel() for k,v in F.items()}); print('saved',mode)
if mode!='full':
    y=pq.read_table(f'cand8_{mode}.parquet',columns=['label']).column(0).to_numpy().reshape(nu,NC)
    nb=np.load(f'nbrf_{mode}.npz')['nb10'].reshape(nu,NC)
    print('base rate',y.mean().round(4))
    for k in [1,2,3,5,10]:
        m=F[f'brany{k}']>0; print(f'bridge±{k}: cands {m.mean():.4f}  P(label)={y[m].mean():.4f}  vs one-side-only P={y[((F.get(f"L{k}",F[f"br{k}"])>0)^(F.get(f"R{k}",F[f"br{k}"])>0))].mean() if k<=3 else float("nan"):.4f}')
    # 같은 nb10 수준에서 bridge 여부에 따른 차이
    q=np.quantile(nb[nb>0],[.5,.8,.95])
    for lo,hi in [(q[0],q[1]),(q[1],q[2]),(q[2],1e9)]:
        m=(nb>lo)&(nb<=hi); b=F['brany2']>0
        print(f'nb10 in ({lo:.2f},{hi:.2f}]: P(label|bridge2)={y[m&b].mean():.4f} n={int((m&b).sum())}  P(label|no bridge2)={y[m&~b].mean():.4f} n={int((m&~b).sum())}')
