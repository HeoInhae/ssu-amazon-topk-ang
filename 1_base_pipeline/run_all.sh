#!/bin/bash
# v23c (LB 0.08416) 전체 재현 스크립트
# 사용법: DATA_DIR=대회데이터폴더 EMB_DIR=임베딩폴더 bash run_all.sh
#   DATA_DIR: train.csv, test.csv, item_meta.jsonl, train_reviews.jsonl
#   EMB_DIR : item_emb.npz (kaggle_item_embeddings.py 결과), item_emb_multi.npz (kaggle_multi_image_emb.py 결과)
# 필요: RAM 8GB 이상(16GB 권장), 디스크 약 20GB, CPU 2코어 기준 약 20시간
set -e
export DATA_DIR=${DATA_DIR:-data} EMB_DIR=${EMB_DIR:-emb} CAND=7 TRAIN_LGCN=1
python3 order2.py                                   # train_reviews.jsonl 순서 → rev_order.parquet (Ordering Artifact)

# ---- 1) 분할별 기본 모델 + 후보 + 특징 ----
# val: 유저별 10% 홀드아웃(seed 42), val2: 같은 방식(seed 7), full: 전체 train (test 예측용)
for S in val val2 full; do
  if [ $S = val2 ]; then export SPLIT_SEED=7; else unset SPLIT_SEED; fi
  python3 ctt.py $S 40                              # 콘텐츠 투타워
  LR=3e-3 python3 freedom.py $S 50                  # FREEDOM (LightGCN + 멀티모달 상품 그래프)
  python3 mkcease.py $S                             # CEASE  → Pc_S.npy
  python3 mkcease2.py $S                            # CEASE2 → Pc2_S.npy (리뷰 단어 포함)
  python3 candgen9.py $S 200                        # EASE·RP3·TF-IDF·iALS·LightGCN·CEASE2·이웃 점수 → 후보 200개 (cand7_S)
  [ $S = val ] && cp ials_vale.npz ials_val.npz
  python3 addscore.py $S iknn; python3 addscore.py $S cease
  python3 addfeat8.py $S                            # 동시구매·UserKNN → cand8_S
  python3 embfeat.py $S; python3 embfeat2.py $S     # 이미지·텍스트 임베딩 유사도
  MODEL=ctt python3 mfeat.py $S; MODEL=freedom python3 mfeat.py $S
  python3 nbrfeat.py $S                             # 파일 순서 이웃 점수
  python3 mixfeat.py $S                             # 이웃 섞은 RP3·콘텐츠·iALS·LightGCN
  python3 mkcease3.py $S; python3 c3feat.py $S; rm -f Pc3_$S.npy          # CEASE3 (이미지 kNN 결합)
  python3 linkfeat.py $S; python3 linkfeat2.py $S   # 가장 강한 연결(max-link)·출시일
  python3 bridge.py $S; python3 revfeat.py $S       # 양쪽 이웃 패턴, 리뷰 특징
  python3 featx.py $S; python3 nbrate.py $S
  python3 mkcease2t.py $S; python3 c2tfeat.py $S; rm -f Pc2t_$S.npy       # CEASE2t
  python3 embfeat_m.py $S; python3 embfeat2_m.py $S # 여러 장 이미지
  python3 ctxfeat.py $S; python3 ctx2feat.py $S     # 맥락·계절성·가격, 모델 합의
  rm -f P_$S.npy Pc_$S.npy Pc2_$S.npy
done
unset SPLIT_SEED

# ---- 2) 재정렬기 학습 (val + val2 정답으로) ----
export DROP=rev_uv,rev_uiv,rev_uv_z,rev_uiv_z     # 줄 순서 버그로 잘못 계산된 리뷰 특징 제외
python3 train19.py cat 0                            # v19 특징(112개) CatBoost
python3 train21.py xgb 0,1,2,3; python3 train21.py lgb_bin 0,1,2,3,4,5; python3 train21.py lgb_rank 0,1,2,3,4; python3 train21.py cat 0   # v21 특징(150개)
python3 train22.py xgb 0,1,2,3; python3 train22.py lgb_bin 0,1,2,3,4,5; python3 train22.py lgb_rank 0,1,2,3,4                          # v22 특징(161개)

# ---- 3) 예측 + 섞기 ----
python3 pred19s.py cat
for t in lgb_rank lgb_bin xgb cat; do python3 pred21s.py $t; done
for t in lgb_rank lgb_bin xgb; do python3 pred22s.py $t; done
python3 blend23.py                                  # → submission_v23c.csv (최종), submission_v23b.csv
