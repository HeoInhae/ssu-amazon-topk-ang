"""이웃 특징 가시성 shift 실험. usage: python3 shift_eval.py <trainsrc:cur|full> <testsrc:cur|full> <seed>"""
import sys, os, time, numpy as np, lightgbm as lgb
sys.path.insert(0,'.'); from feats import load_split
trs, tes, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]); NC=200
NAMES={58:'nb3',59:'nb3_idf',60:'nb10',61:'nb10_idf',62:'nb30',63:'nb30_idf',64:'nb100',65:'nb100_idf',85:'br1',86:'brany1',87:'L1',88:'R1',89:'br2',90:'brany2',91:'L2',92:'R2',93:'br3',94:'brany3',95:'L3',96:'R3',97:'br5',98:'brany5',99:'br10',100:'brany10',125:'nbr_rating',126:'nbr_hi',127:'nbr_lo',128:'nbcnt1',129:'nbcnt2',130:'nbcnt5'}
P=dict(objective='lambdarank',learning_rate=0.03,num_leaves=15,min_data_in_leaf=300,bagging_fraction=0.8,bagging_freq=1,feature_fraction=0.35,lambda_l2=20,lambdarank_truncation_level=60,verbose=-1,num_threads=2,seed=seed)
bi=list(np.load('N_bi.npy'))
def X_of(a,b,mode,src):
    X=np.load(a).astype(np.float32); X[:,bi]=np.load(b)
    if src=='full':
        F=np.load(f'nbF_{mode}_full.npz')
        for j,n in NAMES.items(): X[:,j]=F[n].astype(np.float32)
    return X
t0=time.time(); Xtr=X_of('N_Xtr.npy','N_Xtr32.npy','val',trs); ytr=np.load('N_ytr.npy')
m=lgb.train(P,lgb.Dataset(Xtr,ytr,group=np.full(len(ytr)//NC,NC)),600); del Xtr
p=m.predict(X_of('N_Xte.npy','N_Xte32.npy','val2',tes),num_threads=2).reshape(-1,NC)
np.save(f'SH_{trs}_{tes}_{seed}.npy',p.astype(np.float32))
lab=np.load('N_yte.npy').reshape(-1,NC); ute=np.load('N_ute.npy'); _,_,va=load_split(7)
den=va[va.user_id.isin(ute)].groupby('user_id').size().clip(upper=20).sum()
print('RESULT',trs,tes,seed,round(np.take_along_axis(lab,np.argpartition(-p,20,1)[:,:20],1).sum()/den,5),f'{time.time()-t0:.0f}s',flush=True)
