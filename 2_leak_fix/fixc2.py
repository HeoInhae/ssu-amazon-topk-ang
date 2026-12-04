"""누출 없는 Pc2로 cand8의 cease2·cease2mix(z점수)와 base·rank를 다시 계산 → fixc2_{mode}.npz"""
import sys, numpy as np, pyarrow.parquet as pq, scipy.sparse as sp
sys.path.insert(0, '.'); from feats import *
from nbr import nbr_matrix
mode = sys.argv[1]; NC = 200
t, tr, va = load_split(); tr = t if mode == 'full' else tr; Xc = mat(tr).tocsr()
NBn = normalize(nbr_matrix(10, K=50).tocsr(), norm='l1').tocsr(); Xmix = (Xc + 1.5 * (NBn @ Xc)).tocsr()
P = np.load(f'Pc2_{mode}.npy', mmap_mode='r')
col = lambda c: pq.read_table(f'cand8_{mode}.parquet', columns=[c]).column(0).to_numpy()
C = col('item_id').reshape(NU, NC).astype(np.int64); assert (col('user_id').reshape(NU, NC)[:, 0] == np.arange(NU)).all()
z = lambda a: (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-9)
c2 = np.zeros((NU, NC), np.float32); c2m = np.zeros((NU, NC), np.float32)
for b in range(0, NU, 1024):
    u = np.arange(b, min(b + 1024, NU))
    c2[u] = np.take_along_axis(z(np.asarray(Xc[u] @ P)), C[u], 1); c2m[u] = np.take_along_axis(z(np.asarray(Xmix[u] @ P)), C[u], 1)
old2, old2m, base = col('cease2').reshape(NU, NC), col('cease2mix').reshape(NU, NC), col('base').reshape(NU, NC)
nb = base - 3 * old2 - 6 * old2m + 3 * c2 + 6 * c2m
rank = np.argsort(np.argsort(-nb, 1), 1).astype(np.float32)
print('corr old/new cease2', np.corrcoef(old2.ravel()[::50], c2.ravel()[::50])[0, 1].round(4), 'base', np.corrcoef(base.ravel()[::50], nb.ravel()[::50])[0, 1].round(4))
np.savez(f'fixc2_{mode}.npz', cease2=c2.ravel(), cease2mix=c2m.ravel(), base=nb.ravel().astype(np.float32), rank=rank.ravel()); print('saved', mode)
