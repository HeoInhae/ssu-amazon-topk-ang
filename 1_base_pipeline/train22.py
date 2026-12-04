"""모델 종류별로 별도 프로세스에서 학습하고 즉시 저장"""
import sys, gc, time, numpy as np
sys.path.insert(0,'.'); from ens11 import load, NC
name=sys.argv[1]; SEEDS=[int(x) for x in sys.argv[2].split(',')]; EX=['embf','embf2','cttf','freedomf','nbrf','c3f','mixf','linkf','bridgef','revf','featx','linkf2','nbrate','c2tf','embfm','embfm2','ctxf','ctx2f']; t0=time.time()
Xs=[];ys=[]
for mode in ['val','val2']:
    X,y,u,_,feats=load(mode,EX,rowmask=lambda y: np.repeat(y.reshape(-1,NC).max(1)>0,NC)); Xs.append(X); ys.append(y); del X; gc.collect()
Xt=np.concatenate(Xs); yt=np.concatenate(ys); del Xs; gc.collect(); ng=len(yt)//NC; qid=np.repeat(np.arange(ng),NC)
PR=dict(n_estimators=600,learning_rate=0.03,num_leaves=15,min_child_samples=300,subsample=0.8,subsample_freq=1,colsample_bytree=0.35,reg_lambda=20)
if name=='lgb_rank':
    import lightgbm as lgb
    for s in SEEDS: lgb.LGBMRanker(objective='lambdarank',lambdarank_truncation_level=60,random_state=s,verbose=-1,**PR).fit(Xt,yt,group=np.full(ng,NC)).booster_.save_model(f'm22_lgb_rank_{s}.txt')
elif name=='lgb_bin':
    import lightgbm as lgb
    for s in SEEDS: lgb.LGBMClassifier(objective='binary',random_state=s,verbose=-1,**PR).fit(Xt,yt).booster_.save_model(f'm22_lgb_bin_{s}.txt')
elif name=='xgb':
    import xgboost as xgb
    dt=xgb.QuantileDMatrix(Xt,label=yt,qid=qid,max_bin=128); del Xt; gc.collect()
    for s in SEEDS: xgb.train(dict(objective='rank:ndcg',tree_method='hist',eta=0.05,max_depth=6,min_child_weight=20,subsample=0.8,colsample_bytree=0.5,reg_lambda=20,max_bin=128,
          lambdarank_num_pair_per_sample=8,ndcg_exp_gain=False,nthread=2,seed=s),dt,num_boost_round=500).save_model(f'm22_xgb_{s}.json')
elif name=='cat':
    from catboost import CatBoostRanker, Pool
    pool=Pool(Xt,yt,group_id=qid); del Xt; gc.collect()
    for s in SEEDS: CatBoostRanker(loss_function='YetiRank',iterations=800,learning_rate=0.08,depth=6,l2_leaf_reg=10,random_seed=s,thread_count=2,verbose=200).fit(pool).save_model(f'm22_cat_{s}.cbm')
print('saved',name,f'{time.time()-t0:.0f}s',flush=True)
