"""순서 이웃 특징을 '이웃은 전체 train' 기준으로 다시 계산 (val 계열 전용, 하네스 유저 행만).
usage: python3 nbfull.py <mode:val|val2> <src:full|cur>
 - src=full : 이웃 행은 전체 train(full 모드와 같은 가시성), 본인 행은 쓰이지 않음(대각 0)
 - src=cur  : 현재 방식(이웃도 val-train) — 저장된 특징과 일치하는지 검증용
idf 분모의 인기도는 누수 방지를 위해 항상 val-train 기준."""
import sys, os, numpy as np, pandas as pd, scipy.sparse as sp, pyarrow.parquet as pq
sys.path.insert(0, '.'); from feats import load_split, mat, NU, NI
from nbr import order_rank, nbr_matrix
mode, src = sys.argv[1], sys.argv[2]; NC = 200
seed = {'val': 42, 'val2': 7}[mode]
t, tr, va = load_split(seed)
Xsrc = (mat(t) if src == 'full' else mat(tr)).tocsr()
lp = np.log1p(np.asarray(mat(tr).sum(0)).ravel()).astype(np.float32)
cd = pq.read_table(f'cand8_{mode}.parquet', columns=['user_id', 'item_id']).to_pandas()
Uall = cd.user_id.values.reshape(-1, NC)[:, 0]; Call = cd.item_id.values.reshape(-1, NC)
if mode == 'val':
    y = pq.read_table('cand8_val.parquet', columns=['label']).column(0).to_numpy().reshape(-1, NC); keep = y.max(1) > 0
else:
    keep = np.isin(Uall, np.load('N_ute.npy'))
U = Uall[keep]; C = Call[keep]; nu = len(U)
order = order_rank();
def take(M):
    M = M.tocsr(); v = np.empty((nu, NC), np.float32)
    for b in range(0, nu, 2048): v[b:b+2048] = np.take_along_axis((M[U[b:b+2048]] @ Xs).toarray(), C[b:b+2048], 1)
    return v
def band(lo, hi):
    r = []; c = []
    for d in range(lo, hi + 1):
        if d == 0: continue
        a = np.arange(max(0, -d), min(NU, NU - d)); r.append(order[a]); c.append(order[a + d])
    return sp.csr_matrix((np.ones(sum(len(x) for x in r), np.float32), (np.concatenate(r), np.concatenate(c))), shape=(NU, NU))
F = {}
Xs = Xsrc
for tau in [3, 10, 30, 100]:
    v = take(nbr_matrix(tau, K=min(int(tau * 5), 300)))
    F[f'nb{tau}'] = v; F[f'nb{tau}_idf'] = v / np.maximum(lp[C], 1)
for k in [1, 2, 3, 5, 10]:
    L = take(band(-k, -1)); R = take(band(1, k)); F[f'br{k}'] = np.minimum(L, R); F[f'brany{k}'] = ((L > 0) & (R > 0)).astype(np.float32)
    if k <= 3: F[f'L{k}'] = L; F[f'R{k}'] = R
tt = t if src == 'full' else tr
Rm = sp.csr_matrix((tt.rating.values.astype(np.float32), (tt.user_id.values, tt.item_id.values)), shape=(NU, NI))
B = (Rm > 0).astype(np.float32).tocsr(); H = (Rm >= 4).astype(np.float32).tocsr()
N30 = band(-30, 30)
Xs = B; cnt = take(N30); Xs = Rm.tocsr(); ssum = take(N30); Xs = H; hi = take(N30)
F['nbr_rating'] = np.where(cnt > 0, ssum / np.maximum(cnt, 1), 0); F['nbr_hi'] = hi; F['nbr_lo'] = cnt - hi
Xs = B
for K in [1, 2, 5]: F[f'nbcnt{K}'] = take(band(-K, K))
np.savez(f'nbF_{mode}_{src}.npz', **{k: v.ravel().astype(np.float16) for k, v in F.items()})
# 검증: src=cur 이면 저장된 특징과 비교
if src == 'cur':
    rows = np.repeat(keep, NC)
    for f, keys in [('nbrf', ['nb3', 'nb30_idf']), ('bridgef', ['L1', 'brany2']), ('nbrate', ['nbr_rating', 'nbcnt5'])]:
        S = np.load(f'{f}_{mode}.npz')
        for k in keys: print(k, 'maxabs diff', float(np.abs(S[k][rows] - F[k].ravel()).max()))
print('saved', mode, src, nu)
