"""
[SSU-DataScience] Amazon top-k recommendation — 제출 파일 생성 + 검증 스크립트

사용법 (train.csv, test.csv 가 있는 폴더에서):
    python make_submission.py                      # EASE(기본값)로 submission.csv 생성
    python make_submission.py --model pop          # 인기도 베이스라인 (itemknn 도 가능)
    python make_submission.py --validate           # train에서 유저별 10% 떼서 Recall@20 측정 후 제출 파일 생성
    python make_submission.py --check submission.csv   # 이미 만든 제출 파일 형식만 검사

Kaggle Notebook에서는 --data /kaggle/input/ssu-data-science-amazon-top-k-recommendation --out /kaggle/working/submission.csv
"""
import argparse
import os

import numpy as np
import pandas as pd
import scipy.sparse as sp

K = 20


# ---------------------------------------------------------------- 모델
def score_pop(R):
    """아이템 인기도(상호작용 수). 모든 유저에게 같은 점수."""
    pop = np.asarray(R.sum(axis=0)).ravel().astype(np.float32)
    return lambda users: np.tile(pop, (len(users), 1))


def score_itemknn(R, topn=100, shrink=10.0):
    """아이템 기반 협업 필터링 (코사인 유사도, 아이템당 상위 topn 이웃만 유지)."""
    Rb = (R > 0).astype(np.float32).tocsc()
    norms = np.sqrt(np.asarray(Rb.multiply(Rb).sum(axis=0)).ravel())
    S = (Rb.T @ Rb).tocsr().astype(np.float32)
    S.setdiag(0)
    S.eliminate_zeros()
    S = S.tocoo()
    S.data = S.data / (norms[S.row] * norms[S.col] + shrink)
    S = S.tocsr()
    # 아이템별 상위 topn 이웃만 남기기
    rows, cols, vals = [], [], []
    for i in range(S.shape[0]):
        s, e = S.indptr[i], S.indptr[i + 1]
        if e == s:
            continue
        d, c = S.data[s:e], S.indices[s:e]
        if len(d) > topn:
            idx = np.argpartition(-d, topn)[:topn]
            d, c = d[idx], c[idx]
        rows.append(np.full(len(d), i)); cols.append(c); vals.append(d)
    S = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=S.shape)
    Ru = R.tocsr().astype(np.float32)
    pop = np.asarray(R.sum(axis=0)).ravel().astype(np.float32)
    pop = 1e-6 * pop / (pop.max() + 1e-9)  # 동점·콜드 유저용 인기도 타이브레이커
    return lambda users: (Ru[users] @ S).toarray() + pop


def score_ease(R, lam=400.0):
    """EASE (Steck, 2019): 아이템-아이템 가중치를 닫힌 해로 구하는 선형 오토인코더.
    아이템 19,547개 기준 RAM 약 3GB, CPU로 1~2분 소요."""
    import scipy.linalg as sl
    X = (R > 0).astype(np.float32).tocsr()
    G = (X.T @ X).toarray().astype(np.float32)
    G[np.diag_indices_from(G)] += lam
    P = sl.inv(G, overwrite_a=True, check_finite=False)
    del G
    d = np.diag(P).copy()
    P /= -d
    P[np.diag_indices_from(P)] = 0
    return lambda users: np.asarray(X[users] @ P)


MODELS = {"pop": score_pop, "itemknn": score_itemknn, "ease": score_ease}


# ---------------------------------------------------------------- 추천 생성
def recommend(score_fn, R, users, k=K, batch=2048):
    """train에서 본 아이템은 제외하고 유저별 top-k 아이템 반환."""
    R = R.tocsr()
    out = np.zeros((len(users), k), dtype=np.int64)
    for b in range(0, len(users), batch):
        u = users[b:b + batch]
        sc = score_fn(u)
        seen = R[u]
        sc[seen.nonzero()] = -np.inf          # 이미 본 아이템 제외
        top = np.argpartition(-sc, k, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(sc, top, axis=1), axis=1)
        out[b:b + batch] = np.take_along_axis(top, order, axis=1)
    return out


def recall_at_k(recs, users, gt, k=K):
    hit = denom = 0
    for u, r in zip(users, recs):
        g = gt.get(u)
        if not g:
            continue
        hit += len(set(r[:k]) & g)
        denom += min(len(g), k)
    return hit / max(denom, 1)


def build_matrix(df, n_users, n_items):
    return sp.csr_matrix((np.ones(len(df), dtype=np.float32), (df.user_id.values, df.item_id.values)),
                         shape=(n_users, n_items))


# ---------------------------------------------------------------- 형식 검사
def check_submission(path, test_users, n_items, k=K):
    sub = pd.read_csv(path, dtype={"item_id": str})
    errs = []
    if list(sub.columns) != ["user_id", "item_id"]:
        errs.append(f"컬럼 이름이 user_id,item_id 가 아님: {list(sub.columns)}")
    else:
        missing = set(test_users) - set(sub.user_id)
        if missing:
            errs.append(f"test.csv 유저 {len(missing)}명 누락 (예: {sorted(missing)[:5]})")
        if sub.user_id.duplicated().any():
            errs.append(f"중복 user_id {sub.user_id.duplicated().sum()}개")
        for u, s in zip(sub.user_id, sub.item_id):
            items = str(s).split()
            if len(items) != k:
                errs.append(f"user {u}: 아이템 {len(items)}개 (정확히 {k}개 필요)"); break
            if len(set(items)) != k:
                errs.append(f"user {u}: 중복 아이템 있음"); break
            if not all(x.isdigit() and int(x) < n_items for x in items):
                errs.append(f"user {u}: 잘못된 item_id 있음"); break
    if errs:
        print("❌ 제출 형식 오류:\n  - " + "\n  - ".join(errs))
        return False
    print(f"✅ 형식 OK: {len(sub)}명, 유저당 {k}개, 컬럼 user_id,item_id")
    return True


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=".", help="train.csv, test.csv 가 있는 폴더")
    ap.add_argument("--out", default="submission.csv")
    ap.add_argument("--model", default="ease", choices=MODELS)
    ap.add_argument("--validate", action="store_true", help="유저별 10% 홀드아웃으로 Recall@20 측정")
    ap.add_argument("--check", metavar="CSV", help="제출 파일 형식만 검사")
    ap.add_argument("--n_items", type=int, default=19547)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    test = pd.read_csv(os.path.join(args.data, "test.csv"))
    test_users = test.user_id.values

    if args.check:
        check_submission(args.check, test_users, args.n_items)
        return

    train = pd.read_csv(os.path.join(args.data, "train.csv"))
    n_users = int(max(train.user_id.max(), test_users.max())) + 1
    n_items = max(int(train.item_id.max()) + 1, args.n_items)
    print(f"train {len(train):,}건 / 유저 {n_users:,} / 아이템 {n_items:,} / test 유저 {len(test_users):,}")

    if args.validate:
        rng = np.random.default_rng(args.seed)
        is_val = np.zeros(len(train), dtype=bool)
        for _, idx in train.groupby("user_id").indices.items():
            if len(idx) >= 2:  # 상호작용 2개 이상인 유저만 10%(최소 1개) 분리
                n = max(1, int(round(len(idx) * 0.1)))
                is_val[rng.choice(idx, n, replace=False)] = True
        tr, va = train[~is_val], train[is_val]
        R_tr = build_matrix(tr, n_users, n_items)
        gt = va.groupby("user_id").item_id.apply(set).to_dict()
        vu = np.array(sorted(gt))
        recs = recommend(MODELS[args.model](R_tr), R_tr, vu)
        print(f"[validation] {args.model} Recall@20 = {recall_at_k(recs, vu, gt):.4f}")

    R = build_matrix(train, n_users, n_items)
    recs = recommend(MODELS[args.model](R), R, test_users)
    sub = pd.DataFrame({"user_id": test_users, "item_id": [" ".join(map(str, r)) for r in recs]})
    sub.to_csv(args.out, index=False)
    print(f"저장: {args.out}")
    check_submission(args.out, test_users, n_items)


if __name__ == "__main__":
    main()
