# [SSU-DataScience] Amazon top-k recommendation — 팀 ang

Amazon 패션 리뷰 기록으로 유저마다 test 상품 20개를 추천하는 Kaggle 대회 코드입니다.
최종 제출(v46a)의 Recall@20은 **0.08593**(전체 test 기준)입니다.

## 구조: 후보 생성 → 재정렬 → 앙상블 → 후처리

| 단계 | 내용 | 폴더 |
|---|---|---|
| 1. 기본 모델·후보·특징 | EASE, CEASE 계열(리뷰 단어 포함), RP3β, iALS, LightGCN, ItemKNN, TF-IDF, CTT, FREEDOM, 파일 순서 이웃 → 유저당 후보 200개, 후보별 특징 150개 | `1_base_pipeline/` |
| 2. 누출 수정 | 리뷰를 (user_id, item_id)로 연결, rating_number·average_rating을 분할마다 다시 계산, 검증 분할 val4 생성 | `2_leak_fix/` |
| 3. 재정렬기 | LightGBM(잎 15·63·127·255, 순위·이진), XGBoost, CatBoost. 검증 분할 2개(g)·3개(h, L/M)로 학습 | `3_rerankers/` |
| 4. 앙상블·후처리 | 사용자별 순위 평균, 팀원 모델(v12)과 백분위 8제곱 7:3 결합, 15-core 보정, 공유 이벤트 보정 | `4_ensemble_postprocess/` |
| 5. 실험 | 설정 비교·모델 종류 비교·특징 묶음 제거 실험, 보고서 그림 | `5_experiments/` |

## 실행 순서

1. `1_base_pipeline/run_all.sh` — 분할(val, val2, full)별 기본 모델과 특징 생성 (`README_v23c.md` 참고).
   이미지·문장 임베딩은 Kaggle Notebook(GPU)에서 `kaggle_item_embeddings.py`, `kaggle_multi_image_emb.py`로 한 번 만듭니다.
2. `2_leak_fix/runfix.sh`, `runfix2.sh` — 누출 수정 특징 재계산, `runval4.sh` — 세 번째 검증 분할.
3. `3_rerankers/rung.sh`(2분할), `runh.sh`(3분할), `runL.sh`·`runM.sh`·`runM127.sh`·`runM255.sh`(큰 트리).
   모두 `FIX=1 FIXRN=1 DROP=rev_uv,rev_uiv,rev_uv_z,rev_uiv_z` 환경변수가 필요합니다(스크립트 안에 포함).
4. 최종 제출 파일:
   ```
   POW=8 PF=g,h LTAGS=L,M LB63=0.75 LR63=0.75 LB127=0.75 LR127=0.75 python3 core_apply.py 0.5 /tmp/v46a.csv
   python3 shared_apply.py /tmp/v46a.csv submission_v46a.csv
   ```

## 핵심 설정

| 재정렬기 | 설정 |
|---|---|
| LightGBM 잎 15 | lr 0.03, 트리 600, min_data_in_leaf 300, feature_fraction 0.35, lambda_l2 20 |
| LightGBM 잎 63·127·255 | lr 0.02, 트리 1,200, min_data_in_leaf 100 (나머지 같음) |
| XGBoost | rank:ndcg, 깊이 6, eta 0.05, 500 라운드, colsample 0.5 |
| CatBoost | YetiRank, 깊이 6, lr 0.08, 800 반복 |

기본 모델: EASE λ=400, iALS 128차원(reg 0.05, alpha 10), LightGCN 64차원 3층 25 epoch.

## 환경

CPU 2코어, RAM 8GB, Python 3.13, LightGBM 4.7, XGBoost 3.4, CatBoost 1.2, implicit 0.7, PyTorch 2.x.
전체를 처음부터 돌리면 약 30시간 이상 걸립니다.

## 참고

- **대회 데이터는 포함하지 않았습니다**(대회 규정상 재배포 금지). 스크립트의 데이터 경로는 실행 환경에 맞게 바꿔야 합니다.
- `4_ensemble_postprocess/shared_events.py`, `patterns.py`는 팀원이 작성한 공유 이벤트 보정 코드입니다.
- 외부 데이터는 쓰지 않았고, 사전학습 모델은 FashionCLIP과 bge-small을 대회 제공 메타데이터의 특징 추출에만 썼습니다.
- 코드 작성과 실험에 생성형 AI(Claude)를 사용했습니다. 모든 수치는 실행 로그, 오프라인 검증, Kaggle 리더보드로 확인했습니다.
