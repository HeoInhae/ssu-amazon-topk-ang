"""추가 기반 모델: iALS, MultVAE, LightGCN. 각 함수는 X(csr)로 학습 후 scorer(users)->dense 반환, 가중치는 파일로 저장"""
import os, numpy as np, scipy.sparse as sp, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(2)
def ials(X, tag, factors=192, reg=0.05, alpha=20, iters=20):
    f=f'ials_{tag}.npz'
    if not os.path.exists(f):
        from implicit.cpu.als import AlternatingLeastSquares
        m=AlternatingLeastSquares(factors=factors,regularization=reg,alpha=alpha,iterations=iters,random_state=0)
        m.fit(X.tocsr().astype(np.float32),show_progress=False); np.savez(f,U=m.user_factors,V=m.item_factors)
    d=np.load(f); U,V=d['U'],d['V']; return lambda u: U[u]@V.T
class VAE(nn.Module):
    def __init__(s,n,h=600,z=200,drop=.5):
        super().__init__(); s.e=nn.Linear(n,h); s.mu=nn.Linear(h,z); s.lv=nn.Linear(h,z); s.d1=nn.Linear(z,h); s.d2=nn.Linear(h,n); s.drop=nn.Dropout(drop)
    def forward(s,x):
        x=s.drop(F.normalize(x)); h=torch.tanh(s.e(x)); mu,lv=s.mu(h),s.lv(h)
        zz=mu+torch.randn_like(mu)*torch.exp(.5*lv) if s.training else mu
        return s.d2(torch.tanh(s.d1(zz))),mu,lv
def multvae(X, tag, epochs=60, bs=500, beta_max=0.2):
    f=f'vae_{tag}.pt'; X=X.tocsr().astype(np.float32); n=X.shape[1]; m=VAE(n)
    if not os.path.exists(f):
        opt=torch.optim.Adam(m.parameters(),1e-3); step=0; total=epochs*((X.shape[0]+bs-1)//bs)
        for ep in range(epochs):
            m.train(); perm=np.random.default_rng(ep).permutation(X.shape[0])
            for b in range(0,len(perm),bs):
                x=torch.from_numpy(X[perm[b:b+bs]].toarray()); lo,mu,lv=m(x)
                nll=-(F.log_softmax(lo,1)*x).sum(1).mean(); kl=(-.5*(1+lv-mu**2-lv.exp()).sum(1)).mean()
                loss=nll+min(beta_max,beta_max*step/(0.5*total))*kl; opt.zero_grad(); loss.backward(); opt.step(); step+=1
            print('vae ep',ep,float(loss),flush=True)
        torch.save(m.state_dict(),f)
    m.load_state_dict(torch.load(f)); m.eval()
    def sc(u):
        with torch.no_grad(): return m(torch.from_numpy(X[u].toarray()))[0].numpy()
    return sc
def lightgcn(X, tag, dim=64, layers=3, epochs=40, bs=4096, lr=2e-3, reg=1e-4):
    f=f'lgcn_{tag}.npz'
    if not os.path.exists(f):
        X=X.tocsr(); nu,ni=X.shape; A=sp.bmat([[None,X],[X.T,None]]).tocsr().astype(np.float32)
        d=np.asarray(A.sum(1)).ravel(); dinv=1/np.sqrt(np.maximum(d,1)); A=(sp.diags(dinv)@A@sp.diags(dinv)).tocoo()
        At=torch.sparse_coo_tensor(np.vstack([A.row,A.col]),A.data,A.shape).coalesce()
        E=nn.Parameter(torch.randn(nu+ni,dim)*0.1); opt=torch.optim.Adam([E],lr)
        uu,ii=X.nonzero(); rng=np.random.default_rng(0)
        def prop():
            out=[E]; h=E
            for _ in range(layers): h=torch.sparse.mm(At,h); out.append(h)
            return torch.stack(out).mean(0)
        for ep in range(epochs):
            perm=rng.permutation(len(uu))
            for b in range(0,len(perm),bs):
                p=perm[b:b+bs]; u=torch.from_numpy(uu[p]); i=torch.from_numpy(ii[p]); j=torch.from_numpy(rng.integers(0,ni,len(p)))
                H=prop(); eu,ei,ej=H[u],H[nu+i],H[nu+j]
                loss=-F.logsigmoid((eu*ei).sum(1)-(eu*ej).sum(1)).mean()+reg*(E[u].pow(2).sum()+E[nu+i].pow(2).sum()+E[nu+j].pow(2).sum())/len(p)
                opt.zero_grad(); loss.backward(); opt.step()
            print('lgcn ep',ep,float(loss),flush=True)
        with torch.no_grad(): H=prop().numpy()
        np.savez(f,U=H[:nu],V=H[nu:])
    d=np.load(f); U,V=d['U'],d['V']; return lambda u: U[u]@V.T
def cease(X, tag, a=2, b=.5, c=.5, lam=400, dw=.7):
    """EASE + 브랜드/카테고리/제목단어를 가상 유저로 추가 (content-augmented EASE)"""
    import scipy.linalg as sl, pandas as pd
    from feats import item_text, NI
    from sklearn.feature_extraction.text import CountVectorizer
    f=f'Pc_{tag}.npy'
    if not os.path.exists(f):
        title,store,cats,dept,featx,rows=item_text()
        def oh(lst,minc=2):
            s=pd.Series(lst); vc=s.value_counts(); s=s.where(s.map(vc)>=minc); codes,u=pd.factorize(s)
            m=codes>=0; return sp.csr_matrix((np.ones(m.sum(),np.float32),(codes[m],np.arange(NI)[m])),shape=(len(u),NI))
        Hb=oh(store); Hl=oh([(m.get('categories') or ['none'])[-1] for m in rows]); Hc=oh([' '.join((m.get('categories') or [])[:4]) for m in rows])
        Ht=CountVectorizer(min_df=5,max_df=0.05,binary=True,stop_words='english',dtype=np.float32).fit_transform(title).T.tocsr()
        Xa=sp.vstack([X,a*Hb,b*Hl,c*Hc,dw*Ht]).tocsr()
        G=(Xa.T@Xa).toarray().astype(np.float32); G[np.diag_indices(NI)]+=lam
        P=sl.inv(G,overwrite_a=True,check_finite=False); del G; d=np.diag(P).copy(); P/=-d; P[np.diag_indices(NI)]=0
        np.save(f,P); del P
    P=np.load(f,mmap_mode='r'); Xc=X.tocsr()
    return lambda u: np.asarray(Xc[u]@P)
def cease2_load(X, tag):
    P=np.load(f'Pc2_{tag}.npy',mmap_mode='r'); Xc=X.tocsr(); return lambda u: np.asarray(Xc[u]@P)
