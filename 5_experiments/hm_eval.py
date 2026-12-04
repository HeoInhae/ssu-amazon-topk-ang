"""하네스에서 운영과 같은 종류의 모델 학습 → val2 8,000명 예측 저장. usage: python3 hm_eval.py <name> <seed>"""
import sys, time, numpy as np, gc
sys.path.insert(0,'.'); from feats import load_split
name, seed = sys.argv[1], int(sys.argv[2]); NC=200; t0=time.time()
bi=list(np.load('N_bi.npy'))
def X_of(a,b):
    X=np.load(a).astype(np.float32); X[:,bi]=np.load(b); return X
Xt=X_of('N_Xtr.npy','N_Xtr32.npy'); yt=np.load('N_ytr.npy'); ng=len(yt)//NC; qid=np.repeat(np.arange(ng),NC)
PR=dict(n_estimators=600,learning_rate=0.03,num_leaves=15,min_child_samples=300,subsample=0.8,subsample_freq=1,colsample_bytree=0.35,reg_lambda=20)
if name=='lgb_bin':
    import lightgbm as lgb; m=lgb.LGBMClassifier(objective='binary',random_state=seed,verbose=-1,n_jobs=2,**PR).fit(Xt,yt); del Xt; gc.collect()
    p=m.booster_.predict(X_of('N_Xte.npy','N_Xte32.npy'))
elif name=='lgb_bin63':
    import lightgbm as lgb; P2=dict(PR,num_leaves=63,min_child_samples=100,learning_rate=0.02,n_estimators=1200)
    m=lgb.LGBMClassifier(objective='binary',random_state=seed,verbose=-1,n_jobs=2,**P2).fit(Xt,yt); del Xt; gc.collect()
    p=m.booster_.predict(X_of('N_Xte.npy','N_Xte32.npy'))
elif name in ('lgb_bin127','lgb_rank127','lgb_bin255','lgb_rank255'):
    import lightgbm as lgb; P2=dict(learning_rate=0.02,num_leaves=int(name[-3:]),min_data_in_leaf=100,bagging_fraction=0.8,bagging_freq=1,feature_fraction=0.35,lambda_l2=20,verbose=-1,num_threads=2,seed=seed,objective='binary' if 'bin' in name else 'lambdarank')
    if 'rank' in name: P2['lambdarank_truncation_level']=60
    m=lgb.train(P2,lgb.Dataset(Xt,yt,group=np.full(ng,NC) if 'rank' in name else None),1200); del Xt; gc.collect()
    p=m.predict(X_of('N_Xte.npy','N_Xte32.npy'))
elif name=='xgb':
    import xgboost as xgb
    dt=xgb.QuantileDMatrix(Xt,label=yt,qid=qid,max_bin=128); del Xt; gc.collect()
    m=xgb.train(dict(objective='rank:ndcg',tree_method='hist',eta=0.05,max_depth=6,min_child_weight=20,subsample=0.8,colsample_bytree=0.5,reg_lambda=20,max_bin=128,
          lambdarank_num_pair_per_sample=8,ndcg_exp_gain=False,nthread=2,seed=seed),dt,num_boost_round=500)
    del dt; gc.collect(); p=m.predict(xgb.DMatrix(X_of('N_Xte.npy','N_Xte32.npy')))
elif name=='cat':
    from catboost import CatBoostRanker, Pool
    pool=Pool(Xt,yt,group_id=qid); del Xt; gc.collect()
    m=CatBoostRanker(loss_function='YetiRank',iterations=800,learning_rate=0.08,depth=6,l2_leaf_reg=10,random_seed=seed,thread_count=2,verbose=0).fit(pool)
    del pool; gc.collect(); p=m.predict(X_of('N_Xte.npy','N_Xte32.npy'))
p=np.asarray(p).reshape(-1,NC); np.save(f'HM_{name}_{seed}.npy',p.astype(np.float32))
lab=np.load('N_yte.npy').reshape(-1,NC); ute=np.load('N_ute.npy'); _,_,va=load_split(7)
den=va[va.user_id.isin(ute)].groupby('user_id').size().clip(upper=20).sum()
print('RESULT',name,seed,round(np.take_along_axis(lab,np.argpartition(-p,20,1)[:,:20],1).sum()/den,5),f'{time.time()-t0:.0f}s',flush=True)
