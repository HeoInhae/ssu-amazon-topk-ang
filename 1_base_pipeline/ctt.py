"""콘텐츠 투타워: 상품 = MLP(FashionCLIP 이미지+텍스트+bge) + ID 임베딩, 유저 = 구매상품 벡터 평균. 전체 softmax로 학습"""
import sys, os, time, numpy as np, scipy.sparse as sp, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0,'.'); from feats import *
torch.set_num_threads(2); torch.manual_seed(0)
mode=sys.argv[1]; EP=int(sys.argv[2]) if len(sys.argv)>2 else 40
t,tr,va=load_split(); tr=t if mode=='full' else tr; X=mat(tr).tocsr()
d=np.load(__import__('os').environ.get('EMB_DIR','emb')+'/item_emb.npz'); feat=np.hstack([d['img'],d['clip_txt'],d['st']]).astype(np.float32)
feat=torch.from_numpy(feat)
class Tower(nn.Module):
    def __init__(s,din,h=256,o=128):
        super().__init__(); s.mlp=nn.Sequential(nn.Linear(din,h),nn.GELU(),nn.Dropout(.1),nn.Linear(h,o)); s.id=nn.Embedding(NI,o); nn.init.normal_(s.id.weight,0,.01)
    def forward(s): return F.normalize(s.mlp(feat)+s.id.weight,dim=-1)
m=Tower(feat.shape[1]); opt=torch.optim.AdamW(m.parameters(),2e-3,weight_decay=1e-4); tau=0.07
rng=np.random.default_rng(0); users=np.where(np.diff(X.indptr)>=2)[0]
def batch_ctx(us,drop_target=True):
    rows=[];cols=[];tg=[]
    for k,u in enumerate(us):
        it=X.indices[X.indptr[u]:X.indptr[u+1]]
        if drop_target: j=rng.integers(len(it)); tg.append(it[j]); it=np.delete(it,j)
        rows+= [k]*len(it); cols+=list(it)
    C=sp.csr_matrix((np.ones(len(rows),np.float32),(rows,cols)),shape=(len(us),NI)); C=sp.diags(1/np.maximum(np.asarray(C.sum(1)).ravel(),1))@C
    C=C.tocoo(); Ct=torch.sparse_coo_tensor(np.vstack([C.row,C.col]),C.data.astype(np.float32),C.shape)
    return Ct, torch.tensor(np.array(tg),dtype=torch.long) if tg else None, C
f=f'ctt_{mode}.pt'
if not os.path.exists(f):
    t0=time.time()
    for ep in range(EP):
        m.train(); perm=rng.permutation(users); tot=0
        for b in range(0,len(perm),2048):
            us=perm[b:b+2048]; Ct,tg,C=batch_ctx(us); V=m(); Uv=F.normalize(torch.sparse.mm(Ct,V),dim=-1)
            lo=Uv@V.T/tau; lo[torch.from_numpy(C.row).long(),torch.from_numpy(C.col).long()]=-1e4  # 이미 본 상품 제외
            loss=F.cross_entropy(lo,tg); opt.zero_grad(); loss.backward(); opt.step(); tot+=float(loss)
        print(f'ep {ep} loss {tot:.1f} {time.time()-t0:.0f}s',flush=True)
    torch.save(m.state_dict(),f)
m.load_state_dict(torch.load(f)); m.eval()
with torch.no_grad():
    V=m().numpy(); Uall=normalize(X@V)  # 유저 = 전체 구매상품 평균
np.savez(f'ctt_{mode}.npz',U=Uall.astype(np.float32),V=V.astype(np.float32))
if mode!='full':
    sys.path.insert(0,'.'); from make_submission import recommend, recall_at_k
    gt=va.groupby('user_id').item_id.apply(set).to_dict(); vu=np.array(sorted(gt))
    print('CTT standalone Recall@20',round(recall_at_k(recommend(lambda u:Uall[u]@V.T,mat(tr),vu),vu,gt),4),flush=True)
