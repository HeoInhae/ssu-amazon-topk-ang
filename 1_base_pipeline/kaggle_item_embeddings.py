# ============================================================
# [SSU-DataScience] Amazon top-k — 상품 이미지/텍스트 임베딩 추출
# Kaggle Notebook에서 실행:
#   1) 오른쪽 Settings → Internet: On (GPU T4가 있으면 켜기. 없으면 CPU로도 실행돼요, 30~60분)
#   2) Add Input에서 이 대회 데이터 추가 (Code 탭에서 만들면 자동 추가)
#   3) 이 코드를 셀 하나에 붙여넣고 실행 (약 15~25분)
#   4) Output 탭(/kaggle/working)에서 item_emb.npz 다운로드 → Claude에게 첨부
# 대회 규칙: 공개 사전학습 모델로 제공된 메타데이터에서 feature 추출은 허용됨
# ============================================================
import glob, json, io, os, time
import numpy as np, torch, requests
from PIL import Image
from concurrent.futures import ThreadPoolExecutor

META = glob.glob('/kaggle/input/**/item_meta.jsonl', recursive=True)[0]
print('meta:', META)
rows = [json.loads(l) for l in open(META)]
rows.sort(key=lambda m: m['item_id'])
N = len(rows); assert rows[-1]['item_id'] == N - 1
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
print('items', N, 'device', dev)

def main_url(m):
    imgs = m.get('images') or []
    main = [x for x in imgs if x.get('variant') == 'MAIN'] or imgs
    for x in main:
        u = x.get('large') or x.get('hi_res') or x.get('thumb')
        if u: return u
    return None

def text_of(m):
    t = m.get('title') or ''
    cats = ' > '.join((m.get('categories') or [])[1:])
    store = m.get('store') or ''
    return f'{t}. {store}. {cats}'[:300]

# ---------- 1) 이미지 다운로드 ----------
sess = requests.Session()
def fetch(i):
    u = main_url(rows[i])
    if not u: return i, None
    for _ in range(3):
        try:
            r = sess.get(u, timeout=10)
            if r.status_code == 200:
                return i, Image.open(io.BytesIO(r.content)).convert('RGB').resize((224, 224))
        except Exception:
            time.sleep(0.5)
    return i, None

t0 = time.time()
images = [None] * N
with ThreadPoolExecutor(48) as ex:
    for k, (i, im) in enumerate(ex.map(fetch, range(N))):
        images[i] = im
        if k % 2000 == 0: print(f'download {k}/{N}  {time.time()-t0:.0f}s')
has_img = np.array([im is not None for im in images])
print('images ok:', has_img.sum(), '/', N)

# ---------- 2) FashionCLIP 이미지 + 텍스트 임베딩 ----------
from transformers import CLIPModel, CLIPProcessor
name = 'patrickjohncyh/fashion-clip'
DT = torch.float16 if dev == 'cuda' else torch.float32
model = CLIPModel.from_pretrained(name).to(dev).eval().to(DT)
if dev == 'cpu': torch.set_num_threads(os.cpu_count())
proc = CLIPProcessor.from_pretrained(name)

def img_feat(px):
    # transformers 버전과 무관하게: 비전 인코더 pooled 출력 → projection
    return model.visual_projection(model.vision_model(pixel_values=px).pooler_output)
def txt_feat(tok):
    out = model.text_model(input_ids=tok['input_ids'], attention_mask=tok['attention_mask'])
    return model.text_projection(out.pooler_output)

img_emb = np.zeros((N, model.config.projection_dim), np.float32)
idx = np.where(has_img)[0]
with torch.no_grad():
    BS = 256 if dev == 'cuda' else 64
    for b in range(0, len(idx), BS):
        ii = idx[b:b+BS]
        px = proc(images=[images[i] for i in ii], return_tensors='pt')['pixel_values'].to(dev).to(DT)
        e = img_feat(px)
        img_emb[ii] = torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy()
print('image emb done', time.time() - t0)

texts = [text_of(m) for m in rows]
txt_emb = np.zeros((N, model.config.projection_dim), np.float32)
with torch.no_grad():
    for b in range(0, N, 512):
        tok = proc(text=texts[b:b+512], return_tensors='pt', padding=True, truncation=True, max_length=77).to(dev)
        e = txt_feat(tok)
        txt_emb[b:b+512] = torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy()
print('clip text emb done', time.time() - t0)
del model; torch.cuda.empty_cache()

# ---------- 3) 문장 임베딩 (제목+특징+설명) ----------
os.system('pip -q install sentence-transformers')
from sentence_transformers import SentenceTransformer
st = SentenceTransformer('BAAI/bge-small-en-v1.5', device=dev)
long_texts = [(text_of(m) + ' ' + ' '.join((m.get('features') or [])[:5]))[:1000] for m in rows]
st_emb = st.encode(long_texts, batch_size=256 if dev == 'cuda' else 64, normalize_embeddings=True, show_progress_bar=True).astype(np.float32)
print('sentence emb done', time.time() - t0)

np.savez_compressed('/kaggle/working/item_emb.npz',
                    img=img_emb.astype(np.float16), clip_txt=txt_emb.astype(np.float16),
                    st=st_emb.astype(np.float16), has_img=has_img)
print('saved /kaggle/working/item_emb.npz', os.path.getsize('/kaggle/working/item_emb.npz') / 1e6, 'MB')
