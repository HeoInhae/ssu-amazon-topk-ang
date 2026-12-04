"""후보 생성 + 특징 추출. mode=val: 90% train으로 특징, 10% 라벨 / mode=full: 전체 train으로 test 유저 특징"""
import sys, os, numpy as np, pandas as pd, scipy.sparse as sp, scipy.linalg as sl
from scipy.ndimage import gaussian_filter1d
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from feats import *; from models import ials, multvae, lightgcn, cease2_load
mode=sys.argv[1]; NC=int(sys.argv[2]) if len(sys.argv)>2 else 200
t,tr,va=load_split()
if mode=='full': tr=t
X=mat(tr); Xc=X.tocsr()
Pf=f'P_{mode}.npy'
if not os.path.exists(Pf):
    G=(X.T@X).toarray(); G[np.diag_indices(NI)]+=400; P=sl.inv(G,overwrite_a=True,check_finite=False); del G
    d=np.diag(P).copy(); P/=-d; P[np.diag_indices(NI)]=0; np.save(Pf,P); del P
P=np.load(Pf,mmap_mode='r')
du=np.asarray(X.sum(1)).ravel(); di=np.asarray(X.sum(0)).ravel()
Pui=(sp.diags(1/np.maximum(du,1))@X).power(.8); Piu=(sp.diags(1/np.maximum(di,1))@X.T.tocsr()).power(.8)
W=((Piu@Pui).tocsr()@sp.diags(1/np.power(np.maximum(di,1),.2))).tocsr(); W.setdiag(0)
EXTRA={}
tag=mode
EXTRA['ials']=ials(X,tag+'e' if mode=='val' else tag,factors=128,reg=0.05,alpha=10)
if os.path.exists(f'lgcn_{tag}.npz') or os.environ.get('TRAIN_LGCN'): EXTRA['lgcn']=lightgcn(X,tag,epochs=25,lr=5e-3)
if os.path.exists(f'vae_{tag}.pt') or os.environ.get('TRAIN_VAE'): EXTRA['vae']=multvae(X,tag,epochs=int(os.environ.get('VAE_EP',12)))
EXTRA['cease2']=cease2_load(X,tag)
from nbr import nbr_matrix
NB=nbr_matrix(10,K=50).tocsr(); NBn=normalize(NB,norm='l1').tocsr()
Xmix=(Xc+1.5*(NBn@Xc)).tocsr(); NBX=(NB@Xc).tocsr()
_Pc2=np.load(f'Pc2_{tag}.npy',mmap_mode='r')
EXTRA['cease2mix']=lambda u: np.asarray(Xmix[u]@_Pc2)
EXTRA['easemix']=lambda u: np.asarray(Xmix[u]@P)
EXTRA['nbraw']=lambda u: NBX[u].toarray()
print('extra models',list(EXTRA),flush=True)
WB=dict(ials=.5,lgcn=6,vae=.4,cease2=3,cease2mix=6,easemix=1,nbraw=1)
title,store,cats,dept,featx,rows=item_text()
V=content_matrix(title,store,cats,dept,featx); U=normalize(X@V)
# 시간 히스토그램 (월 단위)
mon=lambda ts:((pd.to_datetime(ts,unit='ms').dt.year-2005)*12+pd.to_datetime(ts,unit='ms').dt.month).values
tm=mon(tr.timestamp); T=tm.max()+13
M=sp.csr_matrix((np.ones(len(tr)),(tr.item_id.values,tm)),shape=(NI,T)).toarray().astype(np.float32)
Mn=M/np.maximum(M.sum(1,keepdims=True),1)
Uh=sp.csr_matrix((np.ones(len(tr)),(tr.user_id.values,tm)),shape=(NU,T)).toarray().astype(np.float32)
Uh/=np.maximum(Uh.sum(1,keepdims=True),1)
U3=gaussian_filter1d(Uh,3,axis=1); U12=gaussian_filter1d(Uh,12,axis=1)
imed=np.array([np.median(np.nonzero(M[i])[0]) if M[i].sum() else 0 for i in range(NI)],np.float32)
umed=pd.Series(tm).groupby(tr.user_id.values).median().reindex(range(NU)).values.astype(np.float32)
umax=pd.Series(tm).groupby(tr.user_id.values).max().reindex(range(NU)).values.astype(np.float32)
# 브랜드/카테고리/부서 일치
def onehot(lst):
    codes,uniq=pd.factorize(pd.Series(lst)); return sp.csr_matrix((np.ones(NI,np.float32),(np.arange(NI),codes)),shape=(NI,len(uniq)))
Hs=onehot(store); Hl=onehot([ (m.get('categories') or ['none'])[-1] for m in rows]); Hd=onehot(dept)
Hc2=onehot([' '.join((m.get('categories') or [])[:3]) for m in rows])
Us,Ul,Ud,Uc2=[(X@H).tocsr() for H in (Hs,Hl,Hd,Hc2)]
price=np.array([m.get('price') or np.nan for m in rows],np.float32); lp=np.log1p(price)
up=np.nan_to_num(pd.Series(lp[tr.item_id.values]).groupby(tr.user_id.values).mean().reindex(range(NU)).values,nan=np.nanmean(lp)).astype(np.float32)
avg=np.array([m.get('average_rating') or 0 for m in rows],np.float32); rn=np.log1p(np.array([m.get('rating_number') or 0 for m in rows],np.float32))
urat=tr.groupby('user_id').rating.mean().reindex(range(NU)).values.astype(np.float32)
lpop=np.log1p(di).astype(np.float32)
def z(a): return (a-a.mean(1,keepdims=True))/(a.std(1,keepdims=True)+1e-9)
users=np.arange(NU)
gt=va.groupby('user_id').item_id.apply(set).to_dict() if mode!='full' else {}
out=[]; hit=den=0
for b in range(0,NU,1024):
    u=users[b:b+1024]; Xu=Xc[u]; seen=Xu.nonzero()
    e=z(np.asarray(Xu@P)); r=z((Xu@W).toarray()); c=z((U[u]@V.T).toarray())
    ex={k:z(f(u)) for k,f in EXTRA.items()}
    base=e+.5*r+3*c+sum(WB[k]*v for k,v in ex.items()); base[seen]=-np.inf
    cand=np.argpartition(-base,NC,1)[:,:NC]
    tk=lambda a:np.take_along_axis(a,cand,1)
    t3=tk(U3[u]@Mn.T); t12=tk(U12[u]@Mn.T)
    cnt=du[u][:,None]
    def match(Uq,H):  # 유저 기록 중 같은 그룹 비율
        idx=np.asarray(H.argmax(1)).ravel()[cand]; Ud_=Uq[u].toarray(); return np.take_along_axis(Ud_,idx,1)/cnt
    F=dict(base=tk(base),ease=tk(e),rp3=tk(r),cont=tk(c),t3=np.log(t3+1e-6),t12=np.log(t12+1e-6),
           dmed=imed[cand]-umed[u][:,None], dmax=imed[cand]-umax[u][:,None],
           brand=match(Us,Hs),leaf=match(Ul,Hl),dept=match(Ud,Hd),cat3=match(Uc2,Hc2),
           dprice=np.nan_to_num(lp[cand]-up[u][:,None]),avg=avg[cand],rn=rn[cand],pop=lpop[cand],
           **{k:tk(v) for k,v in ex.items()},ucnt=np.broadcast_to(np.log(cnt),cand.shape),urat=np.broadcast_to(urat[u][:,None],cand.shape))
    F['rank']=np.argsort(np.argsort(-F['base'],1),1).astype(np.float32)
    df=pd.DataFrame({k:np.asarray(v,np.float32).ravel() for k,v in F.items()})
    df.insert(0,'item_id',cand.ravel().astype(np.int32)); df.insert(0,'user_id',np.repeat(u,NC).astype(np.int32))
    if mode!='full':
        lab=np.array([[i in gt.get(x,()) for i in row] for x,row in zip(u,cand)]); df['label']=lab.ravel().astype(np.int8)
        hit+=lab.sum(); den+=sum(min(len(gt.get(x,())),20) for x in u)
    out.append(df)
    print(b,flush=True) if b%8192==0 else None
df=pd.concat(out,ignore_index=True); df.to_parquet(f'cand7_{mode}.parquet')
if mode!='full': print(f'candidate recall@{NC} (hits/min(gt,20)) = {hit/den:.4f}')
