"""큰 트리(잎 63) LightGBM — g 방식(val+val2 메모리 학습). usage: python3 trainL.py <fs:21|22> <lgb_rank63|lgb_bin63> <seeds>"""
import sys, gc, time, numpy as np
sys.path.insert(0,'.'); from ens11 import load, NC
fs, name = sys.argv[1], sys.argv[2]; SEEDS=[int(x) for x in sys.argv[3].split(',')]; t0=time.time()
EX=['embf','embf2','cttf','freedomf','nbrf','c3f','mixf','linkf','bridgef','revf','featx','linkf2','nbrate','c2tf','embfm','embfm2','ctxf']+(['ctx2f'] if fs=='22' else [])
Xs=[];ys=[]
for mode in ['val','val2']:
    X,y,u,_,feats=load(mode,EX,rowmask=lambda y: np.repeat(y.reshape(-1,NC).max(1)>0,NC)); Xs.append(X); ys.append(y); del X; gc.collect()
Xt=np.concatenate(Xs); yt=np.concatenate(ys); del Xs; gc.collect(); ng=len(yt)//NC
import lightgbm as lgb
P=dict(learning_rate=0.02,num_leaves=63,min_data_in_leaf=100,bagging_fraction=0.8,bagging_freq=1,feature_fraction=0.35,lambda_l2=20,verbose=-1,num_threads=2)
ds=lgb.Dataset(Xt,yt.astype(np.float32),group=np.full(ng,NC) if name=='lgb_rank63' else None,params={'max_bin':255}); ds.construct(); del Xt; gc.collect()
print('dataset',f'{time.time()-t0:.0f}s',flush=True)
for s in SEEDS:
    p=dict(P,seed=s,objective='lambdarank' if name=='lgb_rank63' else 'binary')
    if name=='lgb_rank63': p['lambdarank_truncation_level']=60
    lgb.train(p,ds,num_boost_round=1200).save_model(f'L{fs}_{name}_{s}.txt'); print('seed',s,f'{time.time()-t0:.0f}s',flush=True)
