"""FREEDOM 계열: LightGCN(유저-상품) + 고정된 멀티모달 상품 kNN 그래프 + 콘텐츠 MLP, 전체 softmax 학습"""
import sys, os, time, numpy as np, scipy.sparse as sp, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0,'.'); from feats import *
torch.set_num_threads(2); torch.manual_seed(0)
mode=sys.argv[1]; EP=int(sys.argv[2]); DIM=int(os.environ.get('DIM',128)); TAU=float(os.environ.get('TAU',0.1)); WMM=float(os.environ.get('WMM',1.0))
t,tr,va=load_split(); tr=t if mode=='full' else tr; X=mat(tr).tocsr(); nu,ni=X.shape
d=np.load(__import__('os').environ.get('EMB_DIR','emb')+'/item_emb.npz')
def knn(E,k=10):
    E=E.astype(np.float32); E/=np.maximum(np.linalg.norm(E,axis=1,keepdims=True),1e-6); R=[];C=[]
    for b in range(0,ni,2048):
        S=E[b:b+2048]@E.T; S[np.arange(len(S)),np.arange(b,b+len(S))]=-1; nb=np.argpartition(-S,k,1)[:,:k]
        R.append(np.repeat(np.arange(b,b+len(S)),k)); C.append(nb.ravel())
    A=sp.csr_matrix((np.ones(ni*k,np.float32),(np.concatenate(R),np.concatenate(C))),shape=(ni,ni)); A=((A+A.T)>0).astype(np.float32)
    dg=np.asarray(A.sum(1)).ravel(); return sp.diags(1/np.sqrt(dg))@A@sp.diags(1/np.sqrt(dg))
S=(0.3*knn(d['img'])+0.3*knn(d['clip_txt'])+0.4*knn(d['st'])).tocoo()
St=torch.sparse_coo_tensor(np.vstack([S.row,S.col]),S.data.astype(np.float32),S.shape).coalesce()
A=sp.bmat([[None,X],[X.T,None]]).tocsr().astype(np.float32); dg=np.asarray(A.sum(1)).ravel(); A=(sp.diags(1/np.sqrt(np.maximum(dg,1)))@A@sp.diags(1/np.sqrt(np.maximum(dg,1)))).tocoo()
At=torch.sparse_coo_tensor(np.vstack([A.row,A.col]),A.data,A.shape).coalesce()
feat=torch.from_numpy(np.hstack([d['img'],d['clip_txt'],d['st']]).astype(np.float32))
class M(nn.Module):
    def __init__(s):
        super().__init__(); s.E=nn.Parameter(torch.randn(nu+ni,DIM)*0.05); s.mlp=nn.Sequential(nn.Linear(feat.shape[1],256),nn.GELU(),nn.Linear(256,DIM))
    def forward(s,drop=0.0):
        h=s.E; out=[h]
        for _ in range(2): h=torch.sparse.mm(At,h); out.append(h)
        H=torch.stack(out).mean(0); Hu,Hi=H[:nu],H[nu:]
        Ii=s.E[nu:]; Hmm=torch.sparse.mm(St,Ii)            # 상품 ID 임베딩을 멀티모달 그래프로 1번 전파
        Hi=Hi+WMM*Hmm+s.mlp(feat)
        return F.normalize(Hu,dim=-1),F.normalize(Hi,dim=-1)
m=M(); opt=torch.optim.Adam(m.parameters(),float(os.environ.get('LR',2e-3)))
rng=np.random.default_rng(0); f=f'freedom_{mode}.npz'; t0=time.time()
uu,ii=X.nonzero()
for ep in range(EP):
    perm=rng.permutation(len(uu)); tot=0; steps=0
    for b in range(0,len(perm),8192):
        p=perm[b:b+8192]; Hu,Hi=m(); lo=Hu[torch.from_numpy(uu[p])]@Hi.T/TAU
        loss=F.cross_entropy(lo,torch.from_numpy(ii[p]).long())+1e-6*m.E.pow(2).sum(); opt.zero_grad(); loss.backward(); opt.step(); tot+=float(loss); steps+=1
        if steps>=int(os.environ.get('STEPS',20)): break   # 에폭당 일부 배치만
    print(f'ep {ep} loss {tot/steps:.3f} {time.time()-t0:.0f}s',flush=True)
m.eval()
with torch.no_grad(): Hu,Hi=m()
U,V=Hu.numpy(),Hi.numpy(); np.savez(f,U=U,V=V)
if mode!='full':
    sys.path.insert(0,'.'); from make_submission import recommend, recall_at_k
    gt=va.groupby('user_id').item_id.apply(set).to_dict(); vu=np.array(sorted(gt))
    print('FREEDOM standalone Recall@20',round(recall_at_k(recommend(lambda u:U[u]@V.T,X,vu),vu,gt),4),flush=True)
