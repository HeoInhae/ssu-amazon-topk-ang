import os
import sys, gc, numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0,'.'); from feats import load_split
W={'ease':1.0,'cease':1.5,'cease2':6,'rp3':0.5,'cont':3,'ials':0.5,'lgcn':6,'iknn':0.5,'co30_z':3,'uknn_z':0.5}; NC=200
def load(mode, extra, rowmask=None):
    """메모리 절약형: parquet 열을 하나씩 읽어 미리 잡은 float32 배열에 채움"""
    import pyarrow.parquet as pq
    pf=pq.ParquetFile(f'cand8_{mode}.parquet'); cols=pf.schema_arrow.names
    import os
    _drop=set(c for c in os.environ.get('DROP','').split(',') if c)
    base=[c for c in cols if c not in('user_id','item_id','label') and c not in _drop]
    ex={}
    _fix=os.environ.get('FIX')=='1'
    if _fix: extra=[f+'x' if os.path.exists(f'{f}x_{mode}.npz') else f for f in extra]
    for f in extra:
        E=np.load(f'{f}_{mode}.npz'); ex.update({k:f for k in E.files})
    feats=base+['iknn','cease','lin','lin_rank']+list(ex)
    col=lambda c: pq.read_table(f'cand8_{mode}.parquet',columns=[c]).column(0).to_numpy()
    u=col('user_id'); it=col('item_id'); y=col('label').astype(np.int8) if 'label' in cols else None
    M=rowmask(y) if rowmask is not None else None
    if M is not None:
        u=u[M]; it=it[M]; y=y[M] if y is not None else None; _col=col; col=lambda c: _col(c)[M]
    n=len(u); X=np.empty((n,len(feats)),np.float32); idx={c:j for j,c in enumerate(feats)}
    for c in base: X[:,idx[c]]=col(c)
    _sel=(lambda a:a[M]) if M is not None else (lambda a:a)
    if _fix and os.path.exists(f'fixc2_{mode}.npz'):
        _F=np.load(f'fixc2_{mode}.npz')
        for c in _F.files:
            if c in idx: X[:,idx[c]]=_sel(_F[c])
    if os.environ.get('FIXRN')=='1' and mode!='full':
        X[:,idx['rn']]=X[:,idx['pop']]; X[:,idx['avg']]=_sel(np.load(f'fixavg_{mode}.npy'))
    X[:,idx['iknn']]=_sel(np.load(f'sc7_iknn_{mode}.npy'))
    _QM=os.environ.get('QMAP')=='1' and mode=='full'; X[:,idx['cease']]=_sel(np.load(f'sc7_cease_{mode}.npy'))
    lin=np.zeros(n,np.float32)
    for m,w in W.items(): lin+=w*X[:,idx[m]]
    X[:,idx['lin']]=lin; X[:,idx['lin_rank']]=(-lin.reshape(-1,NC)).argsort(1).argsort(1).ravel()+1
    for k,f in ex.items():
        v=np.load(f'{f}_{mode}.npz')[k]; X[:,idx[k]]=v[M] if M is not None else v
    if _QM:
        _Q=np.load('qmap.npz')
        for _n in _Q.files:
            if _n in feats:
                _j=feats.index(_n); _q=_Q[_n]; _qf,_ui=np.unique(_q[0],return_index=True)
                X[:,_j]=np.interp(X[:,_j],_qf,_q[1][_ui]).astype(X.dtype)
        print('QMAP applied',len(_Q.files),flush=True)
    gc.collect(); return X,y,u,it,feats
if __name__=='__main__':
    extra=sys.argv[1].split(','); ntree=int(sys.argv[2]) if len(sys.argv)>2 else 300
    X,y,u,_,feats=load('val',extra); print(len(feats),'features',flush=True)
    _,_,va=load_split(42); DEN=va.groupby('user_id').size().clip(upper=20).sum()
    nu=len(y)//NC; lab=y.reshape(nu,NC); fold=np.random.default_rng(0).integers(0,2,36043)[u.reshape(nu,NC)[:,0]]
    pos=lab.max(1)>0
    P=dict(n_estimators=ntree,learning_rate=0.05 if ntree<=300 else 0.03,num_leaves=15,min_child_samples=300,subsample=0.8,subsample_freq=1,colsample_bytree=0.35,reg_lambda=20,lambdarank_truncation_level=60)
    pred=np.zeros((nu,NC))
    for f in (0,1):
        trm=np.repeat((fold!=f)&pos,NC)
        m=lgb.LGBMRanker(objective='lambdarank',random_state=int(os.environ.get('SEED',0)),verbose=-1,**P); m.fit(X[trm],y[trm],group=np.full(((fold!=f)&pos).sum(),NC))
        tem=np.repeat(fold==f,NC); pred[fold==f]=m.predict(X[tem]).reshape(-1,NC)
    top=np.argpartition(-pred,20,1)[:,:20]; print(sys.argv[1:],'Recall@20',round(np.take_along_axis(lab,top,1).sum()/DEN,4),flush=True)
