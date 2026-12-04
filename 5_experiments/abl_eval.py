"""특징 묶음 제거 실험. usage: python3 abl_eval.py <family|none> <seed>"""
import sys, time, numpy as np, lightgbm as lgb
sys.path.insert(0,'.'); from feats import load_split; from fam import FAM, F
fam, seed = sys.argv[1], int(sys.argv[2]); NC=200; t0=time.time()
keep=[i for i,f in enumerate(F) if fam=='none' or f not in FAM[fam]]
bi=list(np.load('N_bi.npy'))
def X_of(a,b):
    X=np.load(a).astype(np.float32); X[:,bi]=np.load(b); return X[:,keep]
P=dict(objective='lambdarank',learning_rate=0.03,num_leaves=15,min_data_in_leaf=300,bagging_fraction=0.8,bagging_freq=1,feature_fraction=0.35,lambda_l2=20,lambdarank_truncation_level=60,verbose=-1,num_threads=2,seed=seed)
Xt=X_of('N_Xtr.npy','N_Xtr32.npy'); yt=np.load('N_ytr.npy')
m=lgb.train(P,lgb.Dataset(Xt,yt,group=np.full(len(yt)//NC,NC)),600); del Xt
p=m.predict(X_of('N_Xte.npy','N_Xte32.npy')).reshape(-1,NC)
lab=np.load('N_yte.npy').reshape(-1,NC); ute=np.load('N_ute.npy'); _,_,va=load_split(7)
den=va[va.user_id.isin(ute)].groupby('user_id').size().clip(upper=20).sum()
print('RESULT',fam,seed,len(keep),round(np.take_along_axis(lab,np.argpartition(-p,20,1)[:,:20],1).sum()/den,5),f'{time.time()-t0:.0f}s',flush=True)
