# ============================================================
# [SSU-DataScience] Amazon top-k — 상품 이미지 여러 장 임베딩 (FashionCLIP)
# Kaggle Notebook에서 실행:
#   1) Settings → Accelerator: GPU T4 (강력 추천, CPU면 몇 시간), Internet: On
#   2) 대회 데이터가 Input에 연결된 노트북에서 이 코드를 셀 하나에 붙여넣고 실행
#      (GPU 기준 약 30~50분, 대부분 이미지 다운로드 시간)
#   3) Output(/kaggle/working)에서 item_emb_multi.npz 다운로드 → Claude에게 첨부
# 상품당 최대 MAX_IMG장의 이미지를 임베딩해서 평균(정규화)한 벡터를 저장해요.
# ============================================================
import glob, json, io, os, time
import numpy as np, torch, requests
from PIL import Image
from concurrent.futures import ThreadPoolExecutor

MAX_IMG = 4          # 상품당 최대 이미지 수
CHUNK = 2048         # 한 번에 다운로드+임베딩할 이미지 수 (메모리 절약용)

META = glob.glob('/kaggle/input/**/item_meta.jsonl', recursive=True)[0]
rows = [json.loads(l) for l in open(META)]
rows.sort(key=lambda m: m['item_id'])
N = len(rows); assert rows[-1]['item_id'] == N - 1
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
print('items', N, 'device', dev)

# ---------- 상품별 이미지 URL 목록 (MAIN 먼저, 중복 제거) ----------
def urls_of(m):
    imgs = m.get('images') or []
    imgs = sorted(imgs, key=lambda x: 0 if x.get('variant') == 'MAIN' else 1)
    out = []
    for x in imgs:
        u = x.get('large') or x.get('hi_res') or x.get('thumb')
        if u and u not in out: out.append(u)
        if len(out) >= MAX_IMG: break
    return out

jobs = [(i, k, u) for i, m in enumerate(rows) for k, u in enumerate(urls_of(m))]
print('total images to fetch:', len(jobs))

# ---------- FashionCLIP (transformers 버전과 무관하게 동작) ----------
from transformers import CLIPModel, CLIPProcessor
name = 'patrickjohncyh/fashion-clip'
DT = torch.float16 if dev == 'cuda' else torch.float32
model = CLIPModel.from_pretrained(name).to(dev).eval().to(DT)
proc = CLIPProcessor.from_pretrained(name)
if dev == 'cpu': torch.set_num_threads(os.cpu_count())
def img_feat(px):
    return model.visual_projection(model.vision_model(pixel_values=px).pooler_output)
D = model.config.projection_dim

sess = requests.Session()
def fetch(job):
    i, k, u = job
    for _ in range(3):
        try:
            r = sess.get(u, timeout=10)
            if r.status_code == 200:
                return i, k, Image.open(io.BytesIO(r.content)).convert('RGB').resize((224, 224))
        except Exception:
            time.sleep(0.5)
    return i, k, None

sum_emb = np.zeros((N, D), np.float32)    # 모든 이미지 임베딩 합
main_emb = np.zeros((N, D), np.float32)   # 대표(첫 번째) 이미지
n_img = np.zeros(N, np.int16)
BS = 256 if dev == 'cuda' else 64
t0 = time.time()
with ThreadPoolExecutor(48) as ex:
    for c0 in range(0, len(jobs), CHUNK):
        got = [g for g in ex.map(fetch, jobs[c0:c0 + CHUNK]) if g[2] is not None]
        with torch.no_grad():
            for b in range(0, len(got), BS):
                part = got[b:b + BS]
                px = proc(images=[g[2] for g in part], return_tensors='pt')['pixel_values'].to(dev).to(DT)
                e = torch.nn.functional.normalize(img_feat(px).float(), dim=-1).cpu().numpy()
                for (i, k, _), v in zip(part, e):
                    sum_emb[i] += v; n_img[i] += 1
                    if k == 0: main_emb[i] = v
        print(f'{min(c0 + CHUNK, len(jobs))}/{len(jobs)} images  {time.time() - t0:.0f}s', flush=True)

mean_emb = sum_emb / np.maximum(np.linalg.norm(sum_emb, axis=1, keepdims=True), 1e-6)
print('items with >=1 image:', (n_img > 0).sum(), ' avg images/item:', n_img.mean().round(2))
np.savez_compressed('/kaggle/working/item_emb_multi.npz',
                    img_multi=mean_emb.astype(np.float16), img_main=main_emb.astype(np.float16), n_img=n_img)
print('saved /kaggle/working/item_emb_multi.npz', os.path.getsize('/kaggle/working/item_emb_multi.npz') / 1e6, 'MB')
