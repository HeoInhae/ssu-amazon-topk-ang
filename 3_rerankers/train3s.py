"""스트리밍 학습: 분할별 학습 행렬을 디스크(.npy)에 저장 → LightGBM Sequence / XGBoost DataIter 로 조금씩 읽어 학습"""
import sys, os, gc, time, numpy as np, pyarrow.parquet as pq
sys.path.insert(0,'.'); from ens11 import load, NC
name=sys.argv[1]; SEEDS=[int(x) for x in sys.argv[2].split(',')]; tag=sys.argv[3]; EX=eval(sys.argv[4]); t0=time.time()
MODES=['val','val2','val4']; parts=[]; ys=[]
BIG=['rel_after_ulast','rel_before_ufirst','rel_vs_umed']
class Part:
    """float16 본체 + float32 큰 값 열을 원래 열 순서로 합쳐 행 단위로 돌려줌"""
    def __init__(s,f16,f32,bi): s.a=np.load(f16,mmap_mode='r'); s.b=np.load(f32,mmap_mode='r') if bi else None; s.bi=bi; s.shape=s.a.shape
    def __len__(s): return s.a.shape[0]
    def __getitem__(s,i):
        x=np.asarray(s.a[i],dtype=np.float32)
        if s.bi: x[...,s.bi]=s.b[i]
        return x
for m in MODES:
    f16,f32,fb=f'tmp_{tag}_{m}_16.npy',f'tmp_{tag}_{m}_32.npy',f'tmp_{tag}_{m}_bi.npy'
    y=pq.read_table(f'cand8_{m}.parquet',columns=['label']).column(0).to_numpy(); mask=np.repeat(y.reshape(-1,NC).max(1)>0,NC)
    if not os.path.exists(f16):
        X,yy,_,_,feats=load(m,EX,rowmask=lambda _y,mm=mask: mm); bi=[feats.index(b) for b in BIG if b in feats]
        np.save(fb,np.array(bi,np.int64)); np.save(f32,X[:,bi] if bi else np.zeros((len(X),0),np.float32))
        X[:,bi]=0; np.save(f16,X.astype(np.float16)); del X; gc.collect()
    bi=list(np.load(fb)); parts.append(Part(f16,f32,bi)); ys.append(y[mask].astype(np.float32)); print('part',m,parts[-1].shape,'big cols',bi,f'{time.time()-t0:.0f}s',flush=True)
yt=np.concatenate(ys); ng=len(yt)//NC
if name.startswith('lgb'):
    import lightgbm as lgb
    class Seq(lgb.Sequence):
        def __init__(s,a): s.a=a; s.batch_size=200000
        def __getitem__(s,i): return np.asarray(s.a[i],dtype=np.float64)
        def __len__(s): return len(s.a)
    P=dict(learning_rate=0.03,num_leaves=15,min_data_in_leaf=300,bagging_fraction=0.8,bagging_freq=1,feature_fraction=0.35,lambda_l2=20,verbose=-1,num_threads=2)
    ds=lgb.Dataset([Seq(p) for p in parts],yt,group=np.full(ng,NC) if name=='lgb_rank' else None,params={'max_bin':255}); ds.construct(); print('dataset built',f'{time.time()-t0:.0f}s',flush=True)
    for s in SEEDS:
        p=dict(P,seed=s,objective='lambdarank' if name=='lgb_rank' else 'binary')
        if name=='lgb_rank': p['lambdarank_truncation_level']=60
        lgb.train(p,ds,num_boost_round=600).save_model(f'{tag}_{name}_{s}.txt'); print('seed',s,f'{time.time()-t0:.0f}s',flush=True)
elif name=='xgb':
    import xgboost as xgb
    class It(xgb.DataIter):
        def __init__(s):
            s.i=0; super().__init__()
        def reset(s): s.i=0
        def next(s,input_data):
            if s.i>=len(parts): return False
            p=parts[s.i]; off=sum(len(q) for q in parts[:s.i])
            input_data(data=p[slice(0,len(p))],label=yt[off:off+len(p)],qid=np.repeat(np.arange(off//NC,(off+len(p))//NC),NC)); s.i+=1; return True
    dt=xgb.QuantileDMatrix(It(),max_bin=128); print('dmatrix built',f'{time.time()-t0:.0f}s',flush=True)
    for s in SEEDS: xgb.train(dict(objective='rank:ndcg',tree_method='hist',eta=0.05,max_depth=6,min_child_weight=20,subsample=0.8,colsample_bytree=0.5,reg_lambda=20,max_bin=128,
          lambdarank_num_pair_per_sample=8,ndcg_exp_gain=False,nthread=2,seed=s),dt,num_boost_round=500).save_model(f'{tag}_xgb_{s}.json')
print('saved',name,f'{time.time()-t0:.0f}s',flush=True)
