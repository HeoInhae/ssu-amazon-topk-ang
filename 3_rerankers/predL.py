"""usage: python3 predL.py <fs> <type>  → R_L{fs}_{type}.npy (full 모드, 시드별 순위 합)"""
import sys, glob, gc, numpy as np
sys.path.insert(0,'.'); from ens11 import load, NC
fs,t=sys.argv[1],sys.argv[2]; TAG=sys.argv[3] if len(sys.argv)>3 else 'L'
EX=['embf','embf2','cttf','freedomf','nbrf','c3f','mixf','linkf','bridgef','revf','featx','linkf2','nbrate','c2tf','embfm','embfm2','ctxf']+(['ctx2f'] if fs=='22' else [])
XF,_,uF,iF,ff=load('full',EX); nu=len(uF)//NC; u0,i0=np.load('uF_iF21.npy'); assert (u0==uF).all() and (i0==iF).all(); CH=1_000_000
import lightgbm as lgb
rk=lambda p:p.reshape(nu,NC).argsort(1).argsort(1).astype(np.float32)
S=np.zeros((nu,NC),np.float32)
for fn in sorted(glob.glob(f'{TAG}{fs}_{t}_*.txt')):
    b=lgb.Booster(model_file=fn); p=np.concatenate([b.predict(XF[k:k+CH]) for k in range(0,len(XF),CH)])
    S+=rk(p); del p; gc.collect(); print(t,fn,flush=True)
np.save(f'R_{TAG}{fs}_{t}.npy',(S/S.max(1,keepdims=True)).astype(np.float32)); print('saved',fs,t)
