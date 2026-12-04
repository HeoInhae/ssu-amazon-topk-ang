"""큰 트리 LightGBM — 3분할(val,val2,val4) 메모리 학습(float16 보관 + Sequence).
usage: python3 trainL3.py <fs:21|22> <lgb_rank|lgb_bin> <leaves> <seeds> <tag>
저장: {tag}{fs}_{name}{leaves}_{seed}.txt"""
import sys, gc, time, numpy as np, pyarrow.parquet as pq
sys.path.insert(0, '.'); from ens11 import load, NC
fs, name, leaves = sys.argv[1], sys.argv[2], int(sys.argv[3]); SEEDS = [int(x) for x in sys.argv[4].split(',')]; tag = sys.argv[5]; t0 = time.time()
EX = ['embf','embf2','cttf','freedomf','nbrf','c3f','mixf','linkf','bridgef','revf','featx','linkf2','nbrate','c2tf','embfm','embfm2','ctxf'] + (['ctx2f'] if fs == '22' else [])
BIG = ['rel_after_ulast', 'rel_before_ufirst', 'rel_vs_umed']
import lightgbm as lgb
class Part(lgb.Sequence):
    def __init__(s, a16, a32, bi): s.a = a16; s.b = a32; s.bi = bi; s.batch_size = 200000
    def __len__(s): return s.a.shape[0]
    def __getitem__(s, i):
        x = np.asarray(s.a[i], dtype=np.float64)
        if s.bi: x[..., s.bi] = s.b[i]
        return x
parts = []; ys = []
import os
for m in os.environ.get('SPLITS','val,val2,val4').split(','):
    y = pq.read_table(f'cand8_{m}.parquet', columns=['label']).column(0).to_numpy(); mask = np.repeat(y.reshape(-1, NC).max(1) > 0, NC)
    X, yy, _, _, feats = load(m, EX, rowmask=lambda _y, mm=mask: mm); bi = [feats.index(b) for b in BIG if b in feats]
    b32 = X[:, bi].copy(); X[:, bi] = 0; a16 = X.astype(np.float16); del X; gc.collect()
    parts.append(Part(a16, b32, bi)); ys.append(yy.astype(np.float32)); print('part', m, a16.shape, f'{time.time()-t0:.0f}s', flush=True)
yt = np.concatenate(ys); ng = len(yt) // NC
ds = lgb.Dataset(parts, yt, group=np.full(ng, NC) if name == 'lgb_rank' else None, params={'max_bin': 255}); ds.construct()
print('dataset', f'{time.time()-t0:.0f}s', flush=True)
P = dict(learning_rate=0.02, num_leaves=leaves, min_data_in_leaf=100, bagging_fraction=0.8, bagging_freq=1, feature_fraction=0.35, lambda_l2=20, verbose=-1, num_threads=2)
for s in SEEDS:
    p = dict(P, seed=s, objective='lambdarank' if name == 'lgb_rank' else 'binary')
    if name == 'lgb_rank': p['lambdarank_truncation_level'] = 60
    lgb.train(p, ds, num_boost_round=1200).save_model(f'{tag}{fs}_{name}{leaves}_{s}.txt'); print('seed', s, f'{time.time()-t0:.0f}s', flush=True)
