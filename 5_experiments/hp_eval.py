"""LightGBM lambdarank 설정 비교 (val로 학습 → val2 8,000명 평가). usage: python3 hp_eval.py <name> <seed>"""
import sys, os, time, numpy as np, lightgbm as lgb
os.environ['SPLIT_SEED'] = '7'; sys.path.insert(0, '.'); from feats import load_split
name, seed = sys.argv[1], int(sys.argv[2]); NC = 200
BASE = dict(objective='lambdarank', learning_rate=0.03, num_leaves=15, min_data_in_leaf=300, bagging_fraction=0.8, bagging_freq=1,
            feature_fraction=0.35, lambda_l2=20, lambdarank_truncation_level=60, verbose=-1, num_threads=2, seed=seed)
V = {'base': ({}, 600), 'leaves31': (dict(num_leaves=31), 900), 'leaves63': (dict(num_leaves=63, min_data_in_leaf=100, learning_rate=0.02), 1200),
     'colsample60': (dict(feature_fraction=0.6), 600), 'trees1500': (dict(learning_rate=0.015), 1500),
     'trunc20': (dict(lambdarank_truncation_level=20), 600), 'xendcg': (dict(objective='rank_xendcg'), 600)}
upd, nt = V[name]; P = {**BASE, **upd}
bi = list(np.load('N_bi.npy'))
def X_of(a, b):
    X = np.load(a).astype(np.float32); X[:, bi] = np.load(b); return X
t0 = time.time()
Xtr = X_of('N_Xtr.npy', 'N_Xtr32.npy'); ytr = np.load('N_ytr.npy'); ng = len(ytr) // NC
m = lgb.train(P, lgb.Dataset(Xtr, ytr, group=np.full(ng, NC)), nt); del Xtr
p = m.predict(X_of('N_Xte.npy', 'N_Xte32.npy'), num_threads=2).reshape(-1, NC)
np.save(f'HP_{name}_{seed}.npy', p.astype(np.float32))
lab = np.load('N_yte.npy').reshape(-1, NC); ute = np.load('N_ute.npy')
_, _, va = load_split(7); den = va[va.user_id.isin(ute)].groupby('user_id').size().clip(upper=20).sum()
print('RESULT', name, seed, round(np.take_along_axis(lab, np.argpartition(-p, 20, 1)[:, :20], 1).sum() / den, 5), f'{time.time()-t0:.0f}s', flush=True)
