import sys, os, json, numpy as np, pyarrow.parquet as pq
os.environ.update(FIX='1', FIXRN='1', DROP='rev_uv,rev_uiv,rev_uv_z,rev_uiv_z'); os.environ.pop('QMAP', None)
sys.path.insert(0,'.'); from ens11 import load, NC
EX=['embf','embf2','cttf','freedomf','nbrf','c3f','mixf','linkf','bridgef','revf','featx','linkf2','nbrate','c2tf','embfm','embfm2','ctxf']
y=pq.read_table('cand8_val.parquet',columns=['label']).column(0).to_numpy(); m=np.repeat(y.reshape(-1,NC).max(1)>0,NC)
X,yy,_,_,f=load('val',EX,rowmask=lambda _y: m); bi=[f.index(b) for b in ['rel_after_ulast','rel_before_ufirst','rel_vs_umed']]
np.save('N_Xtr32.npy',X[:,bi]); X[:,bi]=0; np.save('N_Xtr.npy',X.astype(np.float16)); np.save('N_ytr.npy',yy); np.save('N_bi.npy',np.array(bi)); del X
u=pq.read_table('cand8_val2.parquet',columns=['user_id']).column(0).to_numpy(); ute=np.sort(np.random.default_rng(3).choice(36043,8000,replace=False)); mm=np.isin(u,ute)
X,yy,_,_,_=load('val2',EX,rowmask=lambda _y: mm); np.save('N_Xte32.npy',X[:,bi]); X[:,bi]=0; np.save('N_Xte.npy',X.astype(np.float16)); np.save('N_yte.npy',yy); np.save('N_ute.npy',ute)
print('saved', len(yy))
