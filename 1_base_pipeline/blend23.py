import sys, numpy as np, pandas as pd
sys.path.insert(0,'.'); from make_submission import check_submission
NC=200; uF,iF=np.load('uF_iF21.npy'); nu=len(uF)//NC
R=lambda f: np.load(f)
def write(S,out):
    top=np.argsort(-S,1)[:,:20]; items=np.take_along_axis(iF.reshape(nu,NC),top,1)
    sub=pd.DataFrame({'user_id':uF.reshape(nu,NC)[:,0],'item_id':[' '.join(map(str,x)) for x in items]})
    test=pd.read_csv(__import__('os').environ.get('DATA_DIR','data')+'/test.csv'); sub=test.merge(sub,on='user_id',how='left'); sub.to_csv(out,index=False); check_submission(out,test.user_id.values,19547)
T=['lgb_rank','lgb_bin','xgb']
write(sum(R(f'R_m21_{t}.npy') for t in T)+R('R_m21_cat.npy'),'submission_v23b.csv')                                   # v21 4종 모두 최신 특징
write(sum(0.5*R(f'R_m21_{t}.npy')+0.5*R(f'R_m22_{t}.npy') for t in T)+0.5*R('R_m21_cat.npy')+0.5*R('R_m19_cat.npy'),'submission_v23c.csv')  # v21+v22, 새/옛 CatBoost 반반
