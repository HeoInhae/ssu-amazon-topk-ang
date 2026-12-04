"""모델 종류 하나만 예측해서 R_m22_{type}.npy 저장 (청크 단위 예측으로 메모리 절약)"""
import sys, glob, gc, numpy as np
sys.path.insert(0,'.'); from ens11 import load, NC
t=sys.argv[1]; EX=['embf','embf2','cttf','freedomf','nbrf','c3f','mixf','linkf','bridgef','revf','featx','linkf2','nbrate','c2tf','embfm','embfm2','ctxf','ctx2f']
XF,_,uF,iF,ff=load('full',EX); nu=len(uF)//NC; np.save('uF_iF22.npy',np.stack([uF,iF])); CH=1_000_000
def chunked(f):
    return np.concatenate([f(XF[k:k+CH]) for k in range(0,len(XF),CH)])
rk=lambda p:p.reshape(nu,NC).argsort(1).argsort(1).astype(np.float32)
S=np.zeros((nu,NC),np.float32)
for fn in sorted(glob.glob(f'm22_{t}_*')):
    if t.startswith('lgb'):
        import lightgbm as lgb; b=lgb.Booster(model_file=fn); p=chunked(b.predict)
    elif t=='xgb':
        import xgboost as xgb; b=xgb.Booster(); b.load_model(fn); p=chunked(b.inplace_predict)
    else:
        from catboost import CatBoostRanker; m=CatBoostRanker(); m.load_model(fn); p=chunked(m.predict)
    S+=rk(p); del p; gc.collect(); print(t,fn,flush=True)
np.save(f'R_m22_{t}.npy',(S/S.max(1,keepdims=True)).astype(np.float32)); print('saved',t)
