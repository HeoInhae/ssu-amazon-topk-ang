# v23c 학습 코드 (LB 0.08416)

`DATA_DIR=대회데이터폴더 EMB_DIR=임베딩폴더 bash run_all.sh` 를 실행하면 `submission_v23c.csv` 가 만들어져요.

## 준비물
- **DATA_DIR**: `train.csv`, `test.csv`, `item_meta.jsonl`, `train_reviews.jsonl`
- **EMB_DIR**: Kaggle Notebook(GPU, 인터넷 On)에서 만든 임베딩 파일 2개
  - `item_emb.npz` ← `kaggle_item_embeddings.py` (FashionCLIP 이미지·텍스트, bge-small 문장)
  - `item_emb_multi.npz` ← `kaggle_multi_image_emb.py` (상품당 최대 4장 이미지)
- 패키지: `pip install numpy pandas scipy scikit-learn lightgbm xgboost catboost pyarrow implicit torch`
- 사양: RAM 8GB 이상(16GB 권장), 디스크 약 20GB, CPU 2코어 기준 약 20시간

## 전체 구조
1. **분할 3개**: `val`(유저별 10% 홀드아웃, seed 42), `val2`(seed 7), `full`(전체 train, test 예측용)
2. **기본 모델** (분할마다): EASE, CEASE·CEASE2·CEASE3·CEASE2t, RP3beta, TF-IDF 콘텐츠, iALS, LightGCN, ItemKNN, CTT, FREEDOM, 파일 순서 이웃 점수
3. **후보 생성**: 위 모델 점수의 가중합으로 유저당 200개 (`candgen9.py`)
4. **특징**: 후보마다 약 160개 (`addscore` ~ `ctx2feat`)
5. **재정렬기**: LightGBM 순위(5시드)·이진(6시드), XGBoost(4시드), CatBoost를 val+val2 정답으로 학습
6. **섞기**: v21(특징 150개)·v22(161개) 재정렬기를 반반, CatBoost는 v19(112개)·v21 버전을 반반 순위 평균 (`blend23.py`)

## 파일별 역할
| 단계 | 파일 | 내용 |
|---|---|---|
| 공통 | `feats.py` | 데이터 로드, 분할(`SPLIT_SEED` 환경변수), TF-IDF |
| | `models.py` | iALS, LightGCN, CEASE |
| | `nbr.py`, `order2.py` | 파일 순서 이웃 행렬 (Ordering Artifact) |
| | `make_submission.py` | Recall@20, 제출 형식 검사 |
| 기본 모델 | `ctt.py`, `freedom.py` | 콘텐츠 투타워, FREEDOM |
| | `mkcease.py`, `mkcease2.py`, `mkcease3.py`, `mkcease2t.py` | CEASE 계열 행렬 |
| 후보 | `candgen9.py` | 후보 200개 + 기본 특징 |
| 특징 | `addscore.py`, `addfeat8.py` | ItemKNN·CEASE 점수, 동시구매·UserKNN |
| | `embfeat.py`, `embfeat2.py`, `embfeat_m.py`, `embfeat2_m.py` | 임베딩 유사도 (대표 사진 / 여러 장) |
| | `mfeat.py` | CTT·FREEDOM 점수 |
| | `nbrfeat.py`, `mixfeat.py`, `bridge.py`, `nbrate.py`, `featx.py` | 이웃 관련 특징 |
| | `c3feat.py`, `c2tfeat.py` | CEASE3·CEASE2t 점수 |
| | `linkfeat.py`, `linkfeat2.py` | 가장 강한 연결, 출시일 |
| | `revfeat.py` | 리뷰 특징 ((user_id, item_id)로 올바르게 연결) |
| | `ctxfeat.py`, `ctx2feat.py` | 맥락·계절성·가격, 모델 합의 |
| 재정렬 | `ens11.py` | 특징 로드 (메모리 절약형) |
| | `train19.py`, `train21.py`, `train22.py` | 재정렬기 학습 (특징 구성별) |
| | `pred19s.py`, `pred21s.py`, `pred22s.py` | full 후보 예측 → `R_m*.npy` |
| | `blend23.py` | 최종 섞기 → `submission_v23c.csv` |

## 주의
- 재정렬기 단계에서는 `DROP=rev_uv,rev_uiv,rev_uv_z,rev_uiv_z` 환경변수가 필요해요(`run_all.sh`에 들어 있어요). `addfeat8.py`의 예전 리뷰 특징이 줄 순서 버그로 잘못 계산돼서 제외해요.
- iALS·LightGCN·CTT·FREEDOM·재정렬기는 학습할 때마다 결과가 조금씩 달라서, 처음부터 다시 돌리면 LB가 미세하게 다를 수 있어요.
- 메모리가 8GB면 일부 단계(특히 예측)가 빠듯해요. 예측은 모델 종류별 별도 프로세스·청크 단위로 처리하게 돼 있어요.
