"""v27_w0.7 구성 점수에 15-core 보정 배율 적용 → 제출 파일. usage: core_apply.py <beta_resid> <out>"""
import os
import sys, numpy as np, pandas as pd
sys.path.insert(0,'.'); sys.path.insert(0,'/home/claude'); from make_submission import check_submission
from feats import NI
b=float(sys.argv[1]); out=sys.argv[2]; NC=200; WO=float(os.environ.get('WO','0.7'))
POW=float(os.environ.get('POW','1')); pct=lambda s: (s.argsort(1).argsort(1).astype(np.float32)/(s.shape[1]-1))**POW
import os; PF=os.environ.get('PF','m'); uF,iF=np.load('uF_iF21.npy'); nu=len(uF)//NC; R=(lambda f: sum(np.load(f.replace('R_m',f'R_{p}')).argsort(1).argsort(1).astype(np.float32) for p in PF.split(','))) if ',' in PF else (lambda f: np.load(f.replace('R_m',f'R_{PF}')))
WB=0.0 if os.environ.get('LREPL')=='1' else 1.0; nPF=len(PF.split(','))
S=sum(0.5*R(f'R_m21_{t}.npy')+0.5*R(f'R_m22_{t}.npy') for t in ['lgb_rank','xgb'])+WB*(0.5*R('R_m21_lgb_bin.npy')+0.5*R('R_m22_lgb_bin.npy'))+0.5*R('R_m21_cat.npy')+0.5*R('R_m19_cat.npy')
LTAGS=os.environ.get('LTAGS','L').split(',')
def RL(t):
    fs=[f'R_{g}{x}_{t}.npy' for g in LTAGS for x in ('21','22') if os.path.exists(f'R_{g}{x}_{t}.npy')]
    return nPF*sum(np.load(f).argsort(1).argsort(1).astype(np.float32) for f in fs)/len(fs)
if os.environ.get('LONLY')=='1': S=float(os.environ.get('LCAT','0'))*(0.5*R('R_m21_cat.npy')+0.5*R('R_m19_cat.npy')); print('LONLY: old models dropped, cat weight',os.environ.get('LCAT','0'),flush=True)
for _t,_e in [('lgb_bin63','LB63'),('lgb_rank63','LR63'),('lgb_bin127','LB127'),('lgb_rank127','LR127'),('lgb_bin255','LB255'),('lgb_rank255','LR255')]:
    _w=float(os.environ.get(_e,'0'))
    if _w>0: S=S+_w*RL(_t); print('added',_t,_w,flush=True)
ou=uF.reshape(nu,NC)[:,0]; oi=iF.reshape(nu,NC); os_=pct(S.reshape(nu,NC))
if os.environ.get('SAVEOURS'): np.savez(os.environ['SAVEOURS'],user_id=ou.astype(np.int32),item_id=oi.astype(np.uint16),score=(S.reshape(nu,NC).argsort(1).argsort(1)/(NC-1)).astype(np.float32)); print('saved ours',flush=True)
tm=np.load('/home/claude/team/v12_test_scores.npz'); assert (tm['user_id']==ou).all(); ti,ts=tm['item_id'],pct(tm['score'])
tr=pd.read_csv('/home/claude/data/train.csv'); seen=tr.groupby('user_id').item_id.apply(set).to_dict(); c=np.bincount(tr.item_id.values,minlength=NI)
rt=np.load('core_r_test.npy'); rv=np.load('core_r_val.npy'); F=np.ones(NI)
m=c<=13; F[m]=rt[c[m]]/rv[c[m]]**b if b<90 else 1
# 순위→적중확률 곡선 (val2 앙상블에서, 상위 60위까지)
lab=np.load('E_yte.npy').reshape(-1,NC); P=sum(np.load(f'EP_{x}C.npy').reshape(-1,NC).argsort(1).argsort(1) for x in ['lgb_bin','lgb_rank','xgb'])
rk=(-P).argsort(1).argsort(1); curve=np.array([lab[rk==k].mean() for k in range(60)]); curve=np.maximum.accumulate(curve[::-1])[::-1]
curve=curve*(1-1e-3*np.arange(60))
WE=float(os.environ.get('WE','0')); SRC=[(oi,os_,WO*(1-WE)),(ti,ts,(1-WO)*(1-WE))]
if WE>0:
    ez=np.load(os.environ['EXTRA']); assert (ez['user_id']==ou).all(); SRC.append((ez['item_id'],pct(ez['score']),WE))
rows=[]; changed=0; boosted=0; FI=np.zeros((len(ou),20),np.int32); FS=np.zeros((len(ou),20),np.float32)
for k,u in enumerate(ou):
    d={}
    for I,Sc,w in SRC:
        for i,s in zip(I[k],Sc[k]): d[int(i)]=d.get(int(i),0)+w*s
    sv=seen.get(int(u),()); order=[i for i in sorted(d,key=d.get,reverse=True) if i not in sv][:60]
    p={i:curve[j]*F[i] for j,i in enumerate(order)}; top=sorted(p,key=p.get,reverse=True)[:20]; FI[k]=top; FS[k]=[p[i] for i in top]
    changed+=len(set(top)-set(order[:20])); boosted+=sum(c[i]<=13 for i in top)
    rows.append((int(u),' '.join(map(str,top))))
pd.DataFrame(rows,columns=['user_id','item_id']).to_csv(out,index=False)
if os.environ.get('SAVENPZ'): np.savez(os.environ['SAVENPZ'],user_id=ou.astype(np.int32),item_id=FI,score=FS); check_submission(out,ou,NI)
print('beta',b,'changed slots per user',round(changed/len(ou),3),'low-count items in top20 per user',round(boosted/len(ou),3))
print('F', {int(x):round(F[np.argmax(c==x)],2) for x in [7,9,10,11,12,13]})
