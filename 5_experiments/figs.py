import json, sys, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.ticker
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({'font.family': 'Noto Sans CJK KR', 'font.size': 8.5, 'axes.titlesize': 9.5, 'axes.titleweight': 'bold',
                     'axes.edgecolor': '#bdbdbd', 'axes.linewidth': 0.8, 'axes.labelcolor': '#191919', 'xtick.color': '#666666',
                     'ytick.color': '#666666', 'axes.grid': True, 'grid.color': '#ececec', 'grid.linewidth': 0.8,
                     'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 220, 'axes.unicode_minus': False})
B, O, A, G, T1, T2 = '#257de0', '#f47230', '#00b894', '#9e9e9e', '#191919', '#666666'
D = json.load(open('/home/claude/report/data_stats.json'))
OUT = '/home/claude/report/'

def fig1():
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.35))
    uh = np.array(D['user_hist']); x = np.arange(len(uh)); m = (x >= 12) & (x <= 60)
    ax[0].bar(x[m], uh[m], width=0.8, color=B)
    ax[0].set_title('(a) 유저별 train 상호작용 수'); ax[0].set_xlabel('상호작용 수 (60 이하 표시)'); ax[0].set_ylabel('유저 수')
    ax[0].annotate('최소 12 · 중앙값 14\n평균 17.1 · 최대 387', xy=(0.97, 0.95), xycoords='axes fraction', ha='right', va='top', color=T1, fontsize=8)
    ih = np.array(D['item_hist']); x = np.arange(len(ih)); m = (x >= 7) & (x <= 80)
    ax[1].bar(x[m & (x <= 14)], ih[m & (x <= 14)], width=0.8, color=O, label='train 14회 이하 (15-core 경계)')
    ax[1].bar(x[m & (x > 14)], ih[m & (x > 14)], width=0.8, color=B, label='train 15회 이상')
    ax[1].set_title('(b) 아이템별 train 상호작용 수'); ax[1].set_xlabel('상호작용 수 (80 이하 표시)'); ax[1].set_ylabel('아이템 수')
    ax[1].legend(frameon=False, fontsize=7.5, loc='upper right')
    ax[1].annotate('4,596개(23.5%)는 test에\n최소 11,375건 존재', xy=(11, ih[11]), xytext=(30, ih[11] * 0.75), color=T1, fontsize=8,
                   arrowprops=dict(arrowstyle='->', color=T2, lw=0.8))
    for a in ax: a.grid(axis='x', visible=False)
    fig.tight_layout(); fig.savefig(OUT + 'fig1_data.png'); plt.close(fig)

def fig2():
    sh = {int(k): v for k, v in D['share'].items()}; d = np.array(sorted(sh)); v = np.array([sh[k] for k in d]) * 100
    fig, ax = plt.subplots(figsize=(6.5, 2.25))
    ax.plot(d, v, color=B, lw=2, marker='o', ms=4.5, zorder=3)
    ax.axhline(D['share_rand'] * 100, color=G, lw=1.2, ls='--', zorder=2)
    ax.text(10000, D['share_rand'] * 100 + 0.6, f"무작위 유저 쌍 {D['share_rand']*100:.1f}%", ha='right', color=T2, fontsize=8)
    for k in [1, 10, 30, 100]:
        ax.annotate(f'{sh[k]*100:.1f}%', (k, sh[k] * 100), textcoords='offset points', xytext=(6, 5), color=T1, fontsize=8)
    ax.set_xscale('log'); ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, p: f'{int(v):,}')); ax.set_xlabel('train_reviews.jsonl 안에서 두 유저 블록 사이의 거리 (유저 수, 로그 축)')
    ax.set_ylabel('같은 아이템을 공유할 확률 (%)'); ax.set_ylim(0, 23)
    ax.set_title('유저 등장 순서가 가까울수록 구매 아이템이 겹친다 (거리 1에서 무작위의 4배)')
    fig.tight_layout(); fig.savefig(OUT + 'fig2_order.png'); plt.close(fig)

def box(ax, x, y, w, h, title, lines, fc, ec):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.012,rounding_size=0.018', fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h - 0.05, title, ha='center', va='top', fontsize=8.4, fontweight='bold', color=T1)
    ax.text(x + w / 2, y + h - 0.19, '\n'.join(lines), ha='center', va='top', fontsize=7.3, color=T1, linespacing=1.55)

def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=11, color=T2, lw=1.2))

def fig3():
    fig = plt.figure(figsize=(6.5, 1.8)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
    W, H, Y = 0.170, 0.90, 0.04; gap = 0.030; xs = [0.014 + i * (W + gap) for i in range(5)]
    C = [('#eef4fc', B), ('#eef4fc', B), ('#fff1e8', O), ('#fff1e8', O), ('#e6f7f2', A)]
    S = [('① 입력 데이터', ['train 615,942건', '유저 36,043명', '아이템 19,547개', '리뷰·별점·시각', '상품 메타·이미지', '파일 순서']),
         ('② 후보 생성', ['기본 모델 13종', 'EASE · CEASE', 'RP3β · iALS', 'LightGCN · KNN', '콘텐츠 · 순서 이웃', '→ 유저당 200개']),
         ('③ 재정렬', ['특징 150개 (7묶음)', 'LightGBM 순위·이진', 'XGBoost · CatBoost', '잎 15 → 63 → 127', '재정렬기 76개']),
         ('④ 앙상블', ['사용자별 순위 평균', '기존 57% : 큰 트리 43%', '+ 팀원 모델 v12', '(백분위 8제곱, 7:3)']),
         ('⑤ 후처리 · 제출', ['15-core 보정', '공유 이벤트 보정', '유저별 Top-20', 'LB 0.08593'])]
    for (t, l), x, (fc, ec) in zip(S, xs, C): box(ax, x, Y, W, H, t, l, fc, ec)
    for x in xs[:-1]: arrow(ax, x + W + 0.004, Y + H / 2, x + W + gap - 0.004, Y + H / 2)
    fig.savefig(OUT + 'fig3_pipeline.png'); plt.close(fig)

def fig5():
    steps = [('v23c\n단독', 0.08416), ('+팀원\n모델', 0.08440), ('+15-core\n보정', 0.08454), ('+누출\n수정', 0.08474), ('+백분위\n결합', 0.08487),
             ('+공유\n이벤트', 0.08551), ('+3분할\n재학습', 0.08553), ('+잎 63\n트리', 0.08569), ('+잎 127\n트리', 0.08593)]
    x = np.arange(len(steps)); y = np.array([s[1] for s in steps])
    fig, ax = plt.subplots(figsize=(6.5, 2.45))
    ax.step(x, y, where='mid', color=B, lw=1.2, alpha=0.35); ax.plot(x, y, 'o', color=B, ms=5.5, zorder=3)
    for i, v in enumerate(y):
        d = '' if i == 0 else f'\n(+{(v-y[i-1])*1e4:.1f})'
        ax.annotate(f'{v:.5f}{d}', (i, v), textcoords='offset points', xytext=(0, 7), ha='center', fontsize=7, color=T1)
    ax.set_xticks(x); ax.set_xticklabels([s[0] for s in steps], fontsize=7.4); ax.set_ylim(0.0839, 0.0864)
    ax.set_ylabel('Kaggle Recall@20'); ax.grid(axis='x', visible=False)
    ax.set_title('단계별 리더보드 점수 (괄호: 직전 대비 상승폭, 단위 0.0001)')
    fig.tight_layout(); fig.savefig(OUT + 'fig5_lb.png'); plt.close(fig)

def fig6():
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.45), gridspec_kw={'width_ratios': [1.35, 1]})
    bin_ = {15: [0.07947, 0.08047], 63: [0.08178, 0.08155], 127: [0.08340], 255: [0.08663]}
    rnk = {15: [0.08132, 0.08085], 63: [0.08101, 0.08301]}
    for dct, c, lab, off in [(bin_, B, '이진 분류', 0), (rnk, O, '순위 학습(lambdarank)', 0)]:
        ks = sorted(dct); mu = [np.mean(dct[k]) for k in ks]
        ax[0].plot(ks, mu, color=c, lw=2, marker='o', ms=5, label=lab, zorder=3)
        for k in ks:
            if len(dct[k]) > 1: ax[0].plot([k] * len(dct[k]), dct[k], '_', color=c, ms=9, mew=1.5)
    for k in [15, 63, 127, 255]:
        ax[0].annotate(f'{np.mean(bin_[k]):.4f}', (k, np.mean(bin_[k])), textcoords='offset points', xytext=(4, -13), ha='left', fontsize=7.5, color=T1)
    ax[0].set_xscale('log', base=2); ax[0].set_xticks([15, 63, 127, 255]); ax[0].set_xticklabels(['15', '63', '127', '255'])
    ax[0].set_xlabel('트리당 잎 개수'); ax[0].set_ylabel('오프라인 Recall@20'); ax[0].set_title('(a) 단일 모델 (검증 8,000명)')
    ax[0].legend(frameon=False, fontsize=7.5, loc='upper left'); ax[0].set_ylim(0.078, 0.089)
    lb = [('기존\n(잎 15)', 0.08553), ('+잎 63\n(43%)', 0.08569), ('+잎 63·127\n(43%)', 0.08593)]
    xx = np.arange(3); yy = [v for _, v in lb]
    ax[1].plot(xx, yy, color=B, lw=2, marker='o', ms=5, zorder=3)
    for i, v in enumerate(yy): ax[1].annotate(f'{v:.5f}', (i, v), textcoords='offset points', xytext=(0, 7), ha='center', fontsize=7.5, color=T1)
    ax[1].set_xticks(xx); ax[1].set_xticklabels([s for s, _ in lb], fontsize=7.4); ax[1].set_xlim(-0.4, 2.4); ax[1].set_ylim(0.0854, 0.0862)
    ax[1].set_ylabel('Kaggle Recall@20'); ax[1].set_title('(b) 앙상블에 섞었을 때 (리더보드)'); ax[1].grid(axis='x', visible=False)
    fig.tight_layout(); fig.savefig(OUT + 'fig6_capacity.png'); plt.close(fig)

def fig4(abl):
    g = json.load(open('/home/claude/report/gain.json'))
    fams = ['파일 순서 이웃', '협업 필터링 점수', '리뷰·텍스트', '시간·계절', '속성·통계', '이미지', '멀티모달 모델']
    small = np.array([(g['h21_lgb_rank_0.txt']['fam'][f] + g['h21_lgb_bin_0.txt']['fam'][f]) / 2 for f in fams]) * 100
    big = np.array([(g['M21_lgb_rank127_0.txt']['fam'][f] + g['M21_lgb_bin127_0.txt']['fam'][f]) / 2 for f in fams]) * 100
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.6), gridspec_kw={'width_ratios': [1.25, 1]})
    yy = np.arange(len(fams))[::-1]; h = 0.36
    ax[0].barh(yy + h / 2 + 0.01, small, height=h, color=B, label='잎 15 모델')
    ax[0].barh(yy - h / 2 - 0.01, big, height=h, color=O, label='잎 127 모델')
    for y0, a, b in zip(yy, small, big):
        ax[0].text(a + 0.6, y0 + h / 2, f'{a:.0f}', va='center', fontsize=7, color=T1); ax[0].text(b + 0.6, y0 - h / 2, f'{b:.0f}', va='center', fontsize=7, color=T1)
    ax[0].set_yticks(yy); ax[0].set_yticklabels(fams, fontsize=7.8); ax[0].set_xlabel('분할 이득(gain) 비중 (%)')
    ax[0].set_title('(a) 특징 묶음별 학습 기여'); ax[0].legend(frameon=False, fontsize=7.5, loc='lower right'); ax[0].grid(axis='y', visible=False)
    ax[0].set_xlim(0, max(small.max(), big.max()) + 8)
    if abl:
        names = [k for k in ['파일 순서 이웃', '리뷰·텍스트', '시간·계절', '이미지'] if k in abl]
        dv = np.array([abl[k] for k in names]) * 1e4; y2 = np.arange(len(names))[::-1]
        ax[1].barh(y2, dv, height=0.5, color=B)
        for y0, v in zip(y2, dv): ax[1].text(v - 1 if v < 0 else v + 1, y0, f'{v:+.0f}', va='center', ha='right' if v < 0 else 'left', fontsize=7.5, color=T1)
        ax[1].set_yticks(y2); ax[1].set_yticklabels(names, fontsize=7.8); ax[1].axvline(0, color=T2, lw=0.8)
        ax[1].set_xlabel('제거 시 Recall@20 변화 (단위 0.0001)'); ax[1].set_title('(b) 묶음을 뺐을 때 성능 변화'); ax[1].grid(axis='y', visible=False)
        lo = min(dv.min(), 0); ax[1].set_xlim(lo * 1.25 - 5, max(dv.max(), 0) + 12)
    fig.tight_layout(); fig.savefig(OUT + 'fig4_features.png'); plt.close(fig)

if __name__ == '__main__':
    which = sys.argv[1:] or ['1', '2', '3', '5', '6']
    for w in which:
        if w == '4':
            abl = json.load(open(OUT + 'abl.json')) if len(sys.argv) > 1 else None; fig4(abl)
        else: globals()['fig' + w]()
    print('done', which)
