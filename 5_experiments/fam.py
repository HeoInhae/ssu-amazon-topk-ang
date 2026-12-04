import json
F=json.load(open('/home/claude/exp9/N_feats.json'))
ORD=set(['nbraw','nb3','nb3_idf','nb10','nb10_idf','nb30','nb30_idf','nb100','nb100_idf','cease2mix','easemix','cease3mix','rp3mix','contmix','ialsmix','lgcnmix','cease2tmix',
 'nbemb_img_max','nbemb_img_top5','nbemb_st_max','nbemb_st_top5','nb_brand_frac','nb_leaf_frac','nb_bl_frac','nearest_buyer_logd','nb_ease_max','nb_co_max','nb_cos_max',
 'nbr_rating','nbr_hi','nbr_lo','nbcnt1','nbcnt2','nbcnt5']+[f'{a}{k}' for a in ['br','brany'] for k in [1,2,3,5,10]]+[f'{a}{k}' for a in 'LR' for k in [1,2,3]])
TXT=set(['cease2','cease2t','cease3','cont','rv_ui','rv_uiv','rv_lsa_prof','rv_lsa_max','rv_lsa_top3']+[f for f in F if f.startswith(('st_','clip_txt_'))])
IMG=set([f for f in F if f.startswith(('img_','ctx_img'))])
TIME=set(['t3','t12','dmed','dmax','co3','co30','co3_z','co30_z','rel_after_ulast','rel_before_ufirst','rel_vs_umed','recent_ease_max','recent_co_max','season_dot','item_season_conc'])
MM=set(['ctt','freedom'])
CF=set(['base','ease','rp3','ials','lgcn','rank','uknn','uknn_z','iknn','cease','lin','lin_rank','ease_max','ease_top3','ease_maxshare','co_max','cond_max','co_nlinks','cos_max','jac_max','s30_max'])
ATTR=set(F)-ORD-TXT-IMG-TIME-MM-CF
FAM={'파일 순서 이웃':ORD,'협업 필터링 점수':CF,'리뷰·텍스트':TXT,'이미지':IMG,'시간·계절':TIME,'속성·통계':ATTR,'멀티모달 모델':MM}
